"""Calibrate, measure and compare Frostbite context coverage from recorded batches."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict, dataclass
import hashlib
from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from frostbite_coverage import TRACE_VERSION, write_json


UNKNOWN, UP, NO_UP = range(3)
DEFAULT_PARALLEL_BATCHES = 100
CALIBRATION_VERSION = 2  # Earlier calibrations used randomly initialized model weights.
PERCENTILES = {"q95": 95, "q99": 99, "q995": 99.5}
TRANSITION_KEYS = ("ram77", "reward", "episode", "life", "terminated", "truncated", "life_loss")


class Trace:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory / "manifest.json").read_text())
        if self.metadata["version"] != TRACE_VERSION:
            raise ValueError("Unsupported Frostbite context coverage trace version")
        self.length = self.metadata["context_length"]
        self.parts = [self.directory / part for part in self.metadata["parts"]]
        if not self.parts:
            raise ValueError(f"No recorded transitions in {directory}")
        columns = {key: [] for key in TRANSITION_KEYS}
        size = 0
        for part in self.parts:
            with np.load(part, allow_pickle=False) as data:
                if int(data["start"]) != size:
                    raise ValueError(f"Noncontiguous trace at {part}")
                for key, values in columns.items():
                    values.append(data[key])
                size += len(columns["ram77"][-1])
        if size != self.metadata["recorded_steps"]:
            raise ValueError("Trace parts do not match the published step count")
        self.steps = size
        for key, values in columns.items():
            setattr(self, key, np.concatenate(values))
        self.stage = np.where(self.ram77 == 255, 0, np.where(self.ram77 < 16, self.ram77.astype(int) + 1, -1))
        self.boundary = self.terminated | self.truncated | self.life_loss
        self.valid = ~self.boundary.copy()
        prefix = self.length - 1
        self.valid[:prefix] = False
        self.valid[prefix:] &= self.life[prefix:] == self.life[:-prefix]
        self.anchor = np.zeros(size, dtype=bool)
        self.anchor[:-2] = (self.valid[:-2] & (self.life[:-2] == self.life[2:])
                            & (self.stage[1:-1] >= 0) & (self.stage[2:] > self.stage[1:-1]))

    def batches(self, start, end):
        for part in self.parts:
            with np.load(part, allow_pickle=False) as data:
                steps = data["steps"]
                # The step recorded is the number of collected transitions.
                selected = (start < steps) & (steps <= end)
                if selected.any():
                    yield from zip(steps[selected], data["endpoints"][selected], data["contiguous"][selected])

    def found_success(self, cutoff=50_000):
        total = 0.0
        episode = self.episode[0]
        for idx in range(min(cutoff, self.steps)):
            if self.episode[idx] != episode:
                episode, total = self.episode[idx], 0.0
            total += self.reward[idx]
            if (self.terminated[idx] or self.truncated[idx]) and total >= 800:
                return True
        return False


def replay_outcomes(trace, horizon=16):
    """Return the outcome and the first transition ID that establishes it."""
    codes = np.full(trace.steps, UNKNOWN, dtype=np.uint8)
    known_at = np.full(trace.steps, trace.steps, dtype=np.int64)
    for endpoint in np.flatnonzero(trace.valid):
        all_stages_known = True
        for offset in range(1, horizon + 1):
            action_at = endpoint + offset
            if action_at >= trace.steps or trace.truncated[action_at]:
                break
            all_stages_known &= trace.stage[action_at] >= 0
            if trace.terminated[action_at] or trace.life_loss[action_at]:
                if all_stages_known:
                    codes[endpoint], known_at[endpoint] = NO_UP, action_at
                break
            following = action_at + 1
            if following >= trace.steps or trace.life[following] != trace.life[action_at]:
                break
            before, after = trace.stage[action_at], trace.stage[following]
            all_stages_known &= after >= 0
            if before >= 0 and after > before:
                codes[endpoint], known_at[endpoint] = UP, following
                break
            if offset == horizon and all_stages_known:
                codes[endpoint], known_at[endpoint] = NO_UP, following
    return codes, known_at


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reference_model(checkpoint, config):
    import torch
    from sub_models.world_models import WorldModel
    from utils import load_config

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if config is None:
        # The portable file contains exactly the two components used by encode_obs.
        model = WorldModel(**state["model_args"])
        model.encoder.load_state_dict(state["encoder"])
        model.dist_head.post_head.load_state_dict(state["post_head"])
        return model, state["model_args"]

    settings = load_config(config).Models.WorldModel
    model_args = dict(in_channels=settings.InChannels,
                      action_dim=state["storm_transformer.stem.0.weight"].shape[1] - 1024,
                      transformer_max_length=settings.TransformerMaxLength,
                      transformer_hidden_dim=settings.TransformerHiddenDim,
                      transformer_num_layers=settings.TransformerNumLayers,
                      transformer_num_heads=settings.TransformerNumHeads)
    model = WorldModel(**model_args)
    model.load_state_dict(state)
    return model, model_args


def export_encoder(checkpoint, config, destination):
    import torch

    model, model_args = _reference_model(checkpoint, config)
    bundle = dict(model_args=model_args, encoder=model.encoder.state_dict(),
                  post_head=model.dist_head.post_head.state_dict())
    with TemporaryDirectory(dir=destination.parent) as temporary:
        path = Path(temporary) / "encoder.pt"
        torch.save(bundle, path)
        path.replace(destination)


def encode_trace(trace, checkpoint, config, device_name, batch_size, end=None):
    import torch

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device_name == "auto" else device_name)
    model, _ = _reference_model(checkpoint, config)
    model.to(device).eval()
    model.use_amp = False
    size = trace.steps if end is None else end
    features = np.empty((size, model.stoch_flattened_dim), dtype=np.float32)
    with torch.inference_mode():
        for part in trace.parts:
            with np.load(part, allow_pickle=False) as data:
                start = int(data["start"])
                if start >= size:
                    break
                observations = data["obs"][:size - start]
            for offset in range(0, len(observations), batch_size):
                obs = torch.from_numpy(observations[offset:offset + batch_size]).to(device)
                obs = obs.permute(0, 3, 1, 2).unsqueeze(1).float() / 255.0
                latent = model.encode_obs(obs, sample_mode="probs")[:, 0].float()
                encoded = torch.nn.functional.normalize(latent, dim=-1).cpu().numpy()
                if not np.isfinite(encoded).all() or not np.any(encoded, axis=1).all():
                    raise ValueError("Reference encoder returned an invalid posterior feature")
                features[start + offset:start + offset + len(encoded)] = encoded
    return features


def same_life_overlap(trace, anchors, candidates):
    return ((trace.life[anchors] == trace.life[candidates])
            & (np.abs(anchors - candidates) < trace.length))


def calibrate_thresholds(trace, features, pairs, seed):
    anchors, candidates = np.flatnonzero(trace.anchor), np.flatnonzero(trace.valid)
    if not len(anchors) or not len(candidates):
        raise ValueError("Pilot needs at least one stage-up anchor and eligible candidates")
    rng = np.random.default_rng(seed)
    similarities = []
    remaining = pairs
    for _ in range(100):
        a = rng.choice(anchors, remaining)
        c = rng.choice(candidates, remaining)
        keep = ~same_life_overlap(trace, a, c)
        a, c = a[keep], c[keep]
        # Limit temporary feature arrays while gathering random pairs.
        for start in range(0, len(a), 2048):
            section = slice(start, start + 2048)
            similarities.append(np.einsum("ij,ij->i", features[a[section]], features[c[section]]))
        remaining -= len(a)
        if not remaining:
            values = np.clip(np.concatenate(similarities), -1.0, 1.0)
            return {key: float(np.percentile(values, percentile)) for key, percentile in PERCENTILES.items()}
    raise ValueError("Pilot has too few nonoverlapping anchor/candidate pairs to calibrate the threshold")


def calibrate(pilot, checkpoint, config, device, batch_size, pairs=50_000, seed=2027):
    if pairs < 1:
        raise ValueError("Pilot pair count must be positive")
    trace = Trace(pilot)
    features = encode_trace(trace, checkpoint, config, device, batch_size)
    thresholds = calibrate_thresholds(trace, features, pairs, seed)
    return dict(calibration_version=CALIBRATION_VERSION, pilot=str(pilot.resolve()),
                pilot_seed=trace.metadata["seed"], encoder_checkpoint=str(checkpoint.resolve()),
                encoder_config=str(config.resolve()), checkpoint_sha256=sha256(checkpoint),
                config_sha256=sha256(config), pairs=pairs, random_seed=seed, thresholds=thresholds)


def validate_calibration(calibration):
    if calibration.get("calibration_version") != CALIBRATION_VERSION:
        raise ValueError("Recalibrate with the trained encoder using a new calibration file and a new output dataset")


@dataclass
class Totals:
    anchors: int = 0
    neighbors: int = 0
    anchors_with_neighbor: int = 0
    anchors_with_no_up_neighbor: int = 0
    neighbors_unknown: int = 0
    life_sum: int = 0
    joint_updates: int = 0
    contrasting_updates: int = 0

    def add(self, close, outcomes, life=None):
        contrasting = close & (outcomes == NO_UP)
        pairs = int(close.sum())
        self.anchors += len(close)
        self.neighbors += pairs
        self.joint_updates += int(pairs > 0)
        self.contrasting_updates += int(contrasting.any())
        if life is None:
            return pairs  # Scatter collection only needs the pair and update counts.
        self.anchors_with_neighbor += int(close.any(axis=1).sum())
        self.anchors_with_no_up_neighbor += int(contrasting.any(axis=1).sum())
        self.neighbors_unknown += int((close & (outcomes == UNKNOWN)).sum())
        self.life_sum += sum(len(np.unique(life[row])) for row in close)
        return pairs

    def pair_metrics(self, updates, anchor_updates):
        return dict(anchors=self.anchors, neighbors=self.neighbors, joint_updates=self.joint_updates,
                    contrasting_updates=self.contrasting_updates,
                    pairs_per_batch=ratio(self.neighbors, updates),
                    neighbors_per_anchor=ratio(self.neighbors, self.anchors),
                    joint_update_rate=ratio(self.joint_updates, updates),
                    joint_given_anchor_update_rate=ratio(self.joint_updates, anchor_updates),
                    contrasting_update_rate=ratio(self.contrasting_updates, updates))

    def rates(self, updates, anchor_updates):
        return dict(asdict(self), **self.pair_metrics(updates, anchor_updates),
                    unique_lives_per_anchor=ratio(self.life_sum, self.anchors),
                    contrasting_anchor_rate=ratio(self.anchors_with_no_up_neighbor, self.anchors),
                    unknown_neighbor_rate=ratio(self.neighbors_unknown, self.neighbors))


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _batch_counts():
    return dict(updates=0, slots=0, anchor_updates=0, anchor_slots=0,
                noncontiguous_slots=0, boundary_or_history_excluded_slots=0)


def _anchor_batches(trace, start, end, counts, *, anchors_only=False, pair_start=None):
    for step, ids, contiguous in trace.batches(start, end):
        counts["updates"] += 1
        # Count every batch in the denominator, including batches without anchors.
        if pair_start is not None and step > pair_start:
            counts["pair_window_updates"] += 1
        counts["slots"] += len(ids)
        if np.any((ids < 0) | (ids >= step)):
            raise ValueError("Batch contains an endpoint outside its recorded replay history")
        valid = trace.valid[ids] & contiguous
        counts["noncontiguous_slots"] += int((~contiguous).sum())
        counts["boundary_or_history_excluded_slots"] += int((contiguous & ~trace.valid[ids]).sum())
        anchor_slots = ids[valid & trace.anchor[ids] & (ids + 2 < step)]
        if not len(anchor_slots):
            continue
        counts["anchor_updates"] += 1
        counts["anchor_slots"] += len(anchor_slots)
        yield step, np.unique(anchor_slots), None if anchors_only else np.unique(ids[valid])


def count_batch_anchors(trace, start, end):
    """Recover the denominator of neighbors_per_anchor without loading observations."""
    counts = _batch_counts()
    batches = _anchor_batches(trace, start, end, counts, anchors_only=True)
    counts["anchors"] = sum(len(anchors) for _, anchors, _ in batches)
    return counts


def _batch_matches(trace, features, batches, parallel_batches):
    def match(batch):
        step, anchors, candidates = batch
        # Keep the original per-batch float32 reduction and threshold inputs.
        similarity = np.clip(np.einsum("ij,kj->ik", features[anchors], features[candidates]), -1, 1)
        distinct = anchors[:, None] != candidates
        overlap = distinct & same_life_overlap(trace, anchors[:, None], candidates)
        return step, anchors, candidates, similarity, distinct, overlap

    # NumPy releases the GIL during the dot products. Share the read-only features
    # and bound the number of outstanding matrices, even for long traces.
    if parallel_batches == 1:
        yield from map(match, batches)
        return
    with ThreadPoolExecutor(max_workers=parallel_batches) as executor:
        while group := list(islice(batches, parallel_batches)):
            yield from executor.map(match, group)


def analyze_batches(trace, features, thresholds, start, end, outcome_data=None, *,
                    parallel_batches=1, progress=False, scatter_only=False, pair_start=None):
    if parallel_batches < 1:
        raise ValueError("Parallel batch count must be positive")
    codes, known_at = replay_outcomes(trace) if outcome_data is None else outcome_data
    counts = _batch_counts()
    counts["overlapping_candidate_pairs"] = 0
    if pair_start is not None:
        if not scatter_only or not start <= pair_start < end:
            raise ValueError("The extra pair window must be within the scatter analysis window")
        counts["pair_window_updates"] = 0
        window_pairs = dict.fromkeys(thresholds, 0)
    totals = {key: Totals() for key in thresholds}
    overlap_allowed = Totals()
    strata = [Totals() for _ in range(4)]
    stratum_updates = [0] * len(strata)
    batches = _anchor_batches(trace, start, end, counts, pair_start=pair_start)
    matches = _batch_matches(trace, features, batches, parallel_batches)
    next_progress = start + 1000
    for step, anchors, candidates, similarity, distinct, overlap in matches:
        counts["overlapping_candidate_pairs"] += int(overlap.sum())
        eligible = distinct & ~overlap
        outcomes = np.where(known_at[candidates] < step, codes[candidates], UNKNOWN)
        life = None if scatter_only else trace.life[candidates]
        for key, threshold in thresholds.items():
            pairs = totals[key].add(eligible & (similarity >= threshold), outcomes, life)
            if pair_start is not None and step > pair_start:
                window_pairs[key] += pairs
        if not scatter_only:
            above = similarity >= thresholds["q99"]
            overlap_allowed.add(distinct & above, outcomes, life)
            for index, total in enumerate(strata):
                present = (trace.stage[anchors + 1] // 4) == index
                if present.any():
                    stratum_updates[index] += 1
                    total.add((eligible & above)[present], outcomes, life)
        if progress and step >= next_progress:
            print(f"Imagination batches processed through step {step:,} / {end:,}", flush=True)
            next_progress = step + 1000
    updates, anchor_updates = counts["updates"], counts["anchor_updates"]
    if scatter_only:
        metrics = {key: total.pair_metrics(updates, anchor_updates) for key, total in totals.items()}
        if pair_start is not None:
            for key, pairs in window_pairs.items():
                metrics[key]["window_pairs"] = pairs
        return dict(counts=counts, metrics=metrics)
    rates = {key: total.rates(updates, anchor_updates) for key, total in totals.items()}
    return dict(counts=counts, anchor_update_rate=ratio(anchor_updates, updates),
                stage_up_slots_per_1000=ratio(1000 * counts["anchor_slots"], counts["slots"]),
                metrics=rates, overlap_allowed_q99=overlap_allowed.rates(updates, anchor_updates),
                stage_strata={f"{i * 4}-{i * 4 + 3}": dict(anchor_updates=stratum_updates[i],
                              **total.rates(updates, stratum_updates[i])) for i, total in enumerate(strata)})


def read_metrics(path):
    return json.loads(Path(path).read_text())


def aggregate_runs(spec_path, output):
    spec_path, output = Path(spec_path), Path(output)
    entries = read_metrics(spec_path)
    rows = []
    protocol = None
    for entry in entries:
        metrics_path = spec_path.parent / entry["metrics"]
        data = read_metrics(metrics_path)
        current = (data["calibration_sha256"], data["start_step"], data["end_step"])
        if protocol is not None and current != protocol:
            raise ValueError("All summarized runs must use the same calibration and step window")
        protocol = current
        primary = data["metrics"]["q99"]
        row = dict(run_name=data["run_name"], seed=data["seed"], pre50k_success=data["pre50k_success"],
                   updates=data["counts"]["updates"], anchor_updates=data["counts"]["anchor_updates"],
                   anchor_slots=data["counts"]["anchor_slots"],
                   stage_up_slots_per_1000=data["stage_up_slots_per_1000"],
                   anchor_update_rate=data["anchor_update_rate"], **primary)
        for step in (50_000, 70_000):
            field = f"alignment_{step}"
            if field in entry:
                stats = read_metrics(spec_path.parent / entry[field])
                row[field] = stats["metrics"]["spearman"]["mean"]
            else:
                row[field] = None
        row["alignment_change"] = (row["alignment_70000"] - row["alignment_50000"]
                                   if row["alignment_50000"] is not None and row["alignment_70000"] is not None
                                   else None)
        evaluation = read_metrics(spec_path.parent / entry["final_evaluation"]) if "final_evaluation" in entry else None
        if evaluation and (evaluation["seed"] != data["seed"] or evaluation["run_name"] != data["run_name"]):
            raise ValueError(f"Final evaluation does not match {data['run_name']}")
        row["evaluation_step"] = evaluation["checkpoint_step"] if evaluation else None
        row["evaluation_return"] = evaluation["episode_avg_return"] if evaluation else None
        row["probe_accuracy"] = entry.get("probe_accuracy")
        rows.append(row)
    if not rows or len({row["seed"] for row in rows}) != len(rows):
        raise ValueError("Provide one run per independent training seed")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "seeds.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot_relationships(rows, output)


def plot_relationships(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr

    result = {}
    for field, label in (("alignment_change", "Critic alignment change"), ("evaluation_return", "Evaluation return")):
        fig, axis = plt.subplots(figsize=(6, 4))
        for successful in (False, True):
            valid = [r for r in rows if r["pre50k_success"] == successful
                     and r["neighbors_per_anchor"] is not None and r[field] is not None]
            x, y = [r["neighbors_per_anchor"] for r in valid], [r[field] for r in valid]
            if valid:
                axis.scatter(x, y, label="Pre-50k success" if successful else "Other seeds")
                for row, point in zip(valid, zip(x, y)):
                    axis.annotate(str(row["seed"]), point, xytext=(4, 4), textcoords="offset points", fontsize=8)
        if axis.has_data():
            axis.legend()
        axis.set(xlabel="Visual neighbors per anchor in the same update", ylabel=label)
        fig.tight_layout()
        fig.savefig(output / f"{field}.png", dpi=160)
        plt.close(fig)
        valid = [r for r in rows if r["neighbors_per_anchor"] is not None and r[field] is not None]
        result[field] = {}
        for name, group in (("all", valid), ("pre50k_success", [r for r in valid if r["pre50k_success"]])):
            x, y = [r["neighbors_per_anchor"] for r in group], [r[field] for r in group]
            rho = float(spearmanr(x, y).statistic) if len(group) >= 3 and len(set(x)) > 1 and len(set(y)) > 1 else None
            result[field][name] = dict(n_seeds=len(group), spearman=rho)
    write_json(output / "relationships.json", result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    calibration = sub.add_parser("calibrate")
    calibration.add_argument("--pilot", type=Path, required=True)
    calibration.add_argument("--encoder-checkpoint", type=Path, required=True)
    calibration.add_argument("--encoder-config", type=Path, required=True)
    calibration.add_argument("--pairs", type=int, default=50_000)
    calibration.add_argument("--seed", type=int, default=2027)
    analysis = sub.add_parser("analyze")
    analysis.add_argument("--trace", type=Path, required=True)
    analysis.add_argument("--calibration", type=Path, required=True)
    analysis.add_argument("--parallel-batches", type=int, default=DEFAULT_PARALLEL_BATCHES,
                          help="Concurrent CPU batch comparisons (default: 100, serial: 1)")
    analysis.add_argument("--start-step", type=int, default=0, help="Start at this transition index (default: 0)")
    analysis.add_argument("--end-step", type=int, help="Stop at this transition index (default: end of the trace)")
    for command in (calibration, analysis):
        command.add_argument("--device", default="auto")
        command.add_argument("--encoder-batch-size", type=int, default=128)
    summary = sub.add_parser("summarize")
    summary.add_argument("--input", type=Path, required=True)
    for command in (calibration, analysis, summary):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "summarize":
            aggregate_runs(args.input, args.output)
            return
        if args.encoder_batch_size < 1:
            raise ValueError("Encoder batch size must be positive")
        if args.command == "calibrate":
            result = calibrate(args.pilot, args.encoder_checkpoint, args.encoder_config,
                               args.device, args.encoder_batch_size, args.pairs, args.seed)
        else:
            if args.parallel_batches < 1:
                raise ValueError("Parallel batch count must be positive")
            calibrated = read_metrics(args.calibration)
            validate_calibration(calibrated)
            trace = Trace(args.trace)
            if calibrated["pilot_seed"] == trace.metadata["seed"]:
                raise ValueError("Analyze with an independent pilot seed")
            end_step = trace.steps if args.end_step is None else args.end_step
            if not 0 <= args.start_step < end_step <= trace.steps:
                raise ValueError(f"Analysis window must fit inside the {trace.steps} recorded steps")
            checkpoint, config = calibrated["encoder_checkpoint"], calibrated["encoder_config"]
            if sha256(checkpoint) != calibrated["checkpoint_sha256"] or sha256(config) != calibrated["config_sha256"]:
                raise ValueError("Reference encoder or config changed after calibration")
            features = encode_trace(trace, checkpoint, config, args.device, args.encoder_batch_size, end=end_step)
            result = analyze_batches(trace, features, calibrated["thresholds"], args.start_step, end_step,
                                     parallel_batches=args.parallel_batches, progress=True)
            result.update(run_name=trace.metadata["run_name"], seed=trace.metadata["seed"],
                          calibration_sha256=sha256(args.calibration), thresholds=calibrated["thresholds"],
                          start_step=args.start_step, end_step=end_step,
                          pre50k_success=trace.found_success(), unknown_ram_transitions=int((trace.stage < 0).sum()))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, result)
        print(args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
