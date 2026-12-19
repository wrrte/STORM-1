"""Merge completed local Frostbite runs into a portable scatter-plot dataset."""

import argparse
import math
from pathlib import Path
import re

from frostbite_coverage import TRACE_VERSION, write_json
from frostbite_coverage_analysis import (
    DEFAULT_PARALLEL_BATCHES, Trace, analyze_batches, calibrate, count_batch_anchors, encode_trace, export_encoder,
    ratio, read_metrics, sha256, validate_calibration,
)
from queue_train import locked


FINAL_STEP = 100_000
DEFAULT_PILOT_SEED = 1000074
DEFAULT_THRESHOLDS = (0.8, 0.85, 0.9, 0.95)
REFERENCE_RUN = "Frostbite-life_done-wm_2L512D8H-100k-seed6000_X"
DATASET_VERSION = 1
CALIBRATION_KEYS = ("pilot_seed", "checkpoint_sha256", "config_sha256", "thresholds")


def selected_runs(runs_dir, selectors):
    runs = {}
    for path in sorted(runs_dir.glob("*/context_coverage/manifest.json")):
        manifest = read_metrics(path)
        run = path.parent.parent
        if manifest["run_name"] != run.name:
            raise ValueError(f"Trace run name does not match its directory: {run}")
        runs[run] = manifest
    if not selectors:
        return runs

    selected = {}
    for selector in selectors:
        matches = {run for run, manifest in runs.items()
                   if selector in (run.name, str(manifest["seed"]))}
        if not matches:
            # Resolve local W&B IDs and Frostbite_<id>_<seed>_X display names.
            display = re.fullmatch(r"Frostbite_([a-z0-9]+)_(\d+)_X", selector)
            wandb_id = display[1] if display else selector
            if re.fullmatch(r"[a-z0-9]+", wandb_id):
                for path in (runs_dir.parent / "wandb").glob(f"*-{wandb_id}/files/wandb-metadata.json"):
                    args = read_metrics(path).get("args", [])
                    if "-n" in args and args.index("-n") + 1 < len(args):
                        name = args[args.index("-n") + 1]
                        matches.update(run for run in runs if run.name in (name, name + "_X")
                                       and (not display or str(runs[run]["seed"]) == display[2]))
        if len(matches) > 1:
            raise ValueError(f"Multiple local runs match {selector!r}; specify a run directory name")
        if not matches:
            print(f"{selector}: no local coverage trace", flush=True)
        for run in matches:
            selected[run] = runs[run]
    return selected


def local_result(run, manifest, alignment_step):
    screen_path = run / "seed_screen.json"
    if screen_path.is_file():
        screen = read_metrics(screen_path)
        if (screen["seed"], screen["run_name"]) != (manifest["seed"], run.name):
            raise ValueError(f"Seed screening does not match {run.name}")
        if screen["status"] == "rejected":
            return "screen rejected", None

    evaluation_path = run / "final_evaluation.json"
    if manifest["recorded_steps"] < FINAL_STEP or not evaluation_path.is_file():
        return f"awaiting final evaluation ({manifest['recorded_steps']:,} recorded steps)", None
    evaluation = read_metrics(evaluation_path)
    if (evaluation["seed"], evaluation["run_name"], evaluation["env_name"]) != (
        manifest["seed"], run.name, "ALE/Frostbite-v5"
    ):
        raise ValueError(f"Final evaluation does not match {run.name}")
    if evaluation["checkpoint_step"] != FINAL_STEP or evaluation["sample_max_steps"] != FINAL_STEP:
        return "different final evaluation step or training budget", None

    alignment_dir = run / "value_alignment" / f"step_{alignment_step}"
    stats_path, protocol_path = alignment_dir / "statistics.json", alignment_dir / "protocol.json"
    if not stats_path.is_file() or not protocol_path.is_file():
        return f"awaiting alignment at {alignment_step:,}", None
    stats, protocol = read_metrics(stats_path), read_metrics(protocol_path)
    if (stats["run_name"], stats["checkpoint_step"], protocol["checkpoint_step"]) != (
        run.name, alignment_step, alignment_step
    ):
        raise ValueError(f"Critic alignment does not match {run.name} at {alignment_step:,}")
    mean = stats["metrics"]["spearman"]["mean"]
    kendall = stats["metrics"].get("kendall", {}).get("mean")
    if mean is None:
        return "undefined critic alignment", None
    if not math.isfinite(mean) or not math.isfinite(evaluation["episode_avg_return"]):
        raise ValueError(f"Nonfinite critic alignment or final return for {run.name}")
    row = dict(seed=manifest["seed"], run_name=run.name,
               evaluation_return=evaluation["episode_avg_return"],
               evaluation_episodes=len(evaluation["episode_returns"]),
               evaluation_precision=evaluation["precision"],
               alignment_spearman=mean, alignment_contexts=stats["metrics"]["spearman"]["n"])
    if kendall is not None:
        if not math.isfinite(kendall):
            raise ValueError(f"Nonfinite Kendall alignment for {run.name}")
        row["alignment_kendall"] = kendall
    comparison = dict(alignment_data_sha256=protocol["data_sha256"],
                      alignment_seed=protocol["seed"], trace_version=manifest["version"],
                      batch_size=manifest["batch_size"], context_length=manifest["context_length"])
    return "complete", (row, comparison)


def initial_calibration(args, collected_seeds):
    path = args.calibration or Path("coverage/calibration.json")
    if path.resolve() == args.output.resolve():
        raise ValueError("Choose different files for --calibration and --output")
    if path.is_file():
        return read_metrics(path)

    pilot = args.pilot
    if pilot is None:
        matches = selected_runs(args.runs_dir, [str(DEFAULT_PILOT_SEED)])
        if not matches:
            raise ValueError(f"Missing {path} and pilot seed {DEFAULT_PILOT_SEED}. "
                             "Supply --pilot runs/PILOT_X/context_coverage or a saved calibration")
        pilot = next(iter(matches)) / "context_coverage"
    pilot_seed = read_metrics(pilot / "manifest.json")["seed"]
    if pilot_seed in collected_seeds:
        raise ValueError("Choose an independent --pilot outside the collected seeds")

    checkpoint = args.encoder_checkpoint or args.runs_dir.parent / "ckpt" / REFERENCE_RUN / "world_model_100000.pth"
    config = args.encoder_config or args.runs_dir / REFERENCE_RUN / "config.yaml"
    for source, option in ((checkpoint, "--encoder-checkpoint"), (config, "--encoder-config")):
        if not source.is_file():
            raise ValueError(f"Missing {source}. Supply {option} to initialize {path}")
    print(f"Calibrating {path} with pilot seed {pilot_seed} and {checkpoint}", flush=True)
    calibration = calibrate(pilot, checkpoint, config, args.device, args.encoder_batch_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, calibration)
    print(f"Saved {path} (q99={calibration['thresholds']['q99']:.8g})", flush=True)
    return calibration


def prepare_encoder(dataset, args):
    """Resolve the frozen analysis encoder independently of each server's training runs."""
    bundle = args.output.with_suffix(".encoder.pt")
    expected = dataset.get("encoder_sha256")
    if expected and bundle.is_file() and not (args.encoder_checkpoint or args.encoder_config):
        if sha256(bundle) != expected:
            raise ValueError(f"Encoder checksum mismatch. Pull {bundle} and {args.output} from the same commit")
        return bundle, None

    calibration = dataset["calibration"]
    checkpoint = args.encoder_checkpoint or Path(calibration["encoder_checkpoint"])
    config = args.encoder_config or Path(calibration["encoder_config"])
    for path, option, key in ((checkpoint, "--encoder-checkpoint", "checkpoint_sha256"),
                              (config, "--encoder-config", "config_sha256")):
        if not path.is_file():
            raise ValueError(f"Pull {bundle} and {args.output} together. To export the encoder, run the "
                             f"collector on the source server with {option} pointing to {path}")
        if sha256(path) != calibration[key]:
            raise ValueError(f"{path} differs from the reference file used for calibration")
    if bundle.resolve() in (checkpoint.resolve(), config.resolve()):
        raise ValueError(f"Encoder export would overwrite a reference input: {bundle}")
    if expected and bundle.is_file():
        return checkpoint, config
    export_encoder(checkpoint, config, bundle)
    dataset["encoder_sha256"] = sha256(bundle)
    print(f"Saved portable reference encoder: {bundle}", flush=True)
    return bundle, None


def backfill_pairs(row, trace, start, end):
    """Recover the integer pair count from a legacy row and its recorded batch IDs."""
    recover_pair_count(row, count_batch_anchors(trace, start, end))


def recover_pair_count(row, counts):
    anchors = counts["anchors"]
    mean = row["neighbors_per_anchor"]
    if (counts["updates"] != row["imagination_batches"]
            or ratio(counts["anchor_slots"], counts["slots"]) != row["anchor_slot_rate"]
            or ratio(row["joint_batches"], counts["anchor_updates"]) != row["joint_given_anchor_update_rate"]
            or (mean is None) != (anchors == 0)):
        raise ValueError(f"Recorded batches disagree with saved coverage for seed {row['seed']}")
    # The collector stored the full-precision quotient. Require a unique integer
    # numerator that reproduces it exactly, even after JSON serialization.
    pairs = round(mean * anchors) if anchors else 0
    if (pairs < row["joint_batches"] or ratio(pairs, anchors) != mean
            or (anchors and (pairs - 1) / anchors == mean)
            or (anchors and (pairs + 1) / anchors == mean)):
        raise ValueError(f"Cannot recover an exact pair count for seed {row['seed']}")
    row.update(total_pairs=pairs, pairs_per_batch=pairs / counts["updates"])


def scatter_metrics(metrics):
    return dict(joint_batches=metrics["joint_updates"], total_pairs=metrics["neighbors"],
                pairs_per_batch=metrics["pairs_per_batch"], joint_update_rate=metrics["joint_update_rate"],
                joint_given_anchor_update_rate=metrics["joint_given_anchor_update_rate"],
                contrasting_update_rate=metrics["contrasting_update_rate"],
                neighbors_per_anchor=metrics["neighbors_per_anchor"])


def collect(args):
    if args.list:
        for run, manifest in selected_runs(args.runs_dir, args.run).items():
            status, _ = local_result(run, manifest, args.alignment_step or FINAL_STEP)
            print(f"{manifest['seed']}\t{status}\t{run.name}", flush=True)
        return

    requested = {}
    for value in getattr(args, "threshold", None) or DEFAULT_THRESHOLDS:
        if not -1 <= value <= 1:
            raise ValueError("Cosine similarity thresholds must be between -1 and 1")
        requested[str(value or 0.0)] = value

    with locked(args.output.with_name(args.output.name + ".lock")):
        dataset = read_metrics(args.output) if args.output.is_file() else None
        if dataset is not None and dataset.get("version") != DATASET_VERSION:
            raise ValueError(f"Unsupported scatter dataset: {args.output}")
        if dataset is not None:
            calibration = dataset["calibration"]
            validate_calibration(calibration)
            requested.pop(str(float(calibration["thresholds"]["q99"])), None)
            if args.calibration and args.calibration.is_file():
                supplied = read_metrics(args.calibration)
                validate_calibration(supplied)
                if any(supplied[k] != calibration[k] for k in CALIBRATION_KEYS):
                    raise ValueError("The supplied calibration differs from the existing dataset")
        protocol = dataset["protocol"] if dataset is not None else {}
        settings = dict(start_step=args.start_step, end_step=args.end_step, alignment_step=args.alignment_step)
        defaults = dict(start_step=0, end_step=FINAL_STEP, alignment_step=FINAL_STEP)
        for key, value in settings.items():
            settings[key] = protocol.get(key, defaults[key]) if value is None else value
        start, end, alignment_step = (settings[k] for k in ("start_step", "end_step", "alignment_step"))
        if not 0 <= start < end <= FINAL_STEP or not 0 < alignment_step <= FINAL_STEP:
            raise ValueError("Use a coverage window and an alignment checkpoint within the first 100,000 steps")
        if dataset is not None and any(protocol[k] != v for k, v in settings.items()):
            raise ValueError("The analysis window or alignment step differs from the existing dataset")
        pair_start = end // 2 if start == 0 and end == FINAL_STEP else None

        saved = {row["seed"]: row for row in dataset["runs"]} if dataset is not None else {}
        pending = []
        upgraded = False
        for run, manifest in selected_runs(args.runs_dir, args.run).items():
            status, result = local_result(run, manifest, alignment_step)
            if result is None:
                if args.run:
                    print(f"{run.name}: {status}", flush=True)
                continue
            row, comparison = result
            if manifest["version"] != TRACE_VERSION:
                raise ValueError(f"Unsupported context-coverage trace version for {run.name}")
            if protocol and any(protocol[k] != v for k, v in comparison.items()):
                raise ValueError(f"{run.name} uses a different alignment panel or batch configuration")
            protocol = dict(**settings, **comparison, evaluation_step=FINAL_STEP, similarity_percentile="q99")
            previous = saved.get(row["seed"])
            if previous is not None:
                add_kendall = "alignment_kendall" in row and previous.get("alignment_kendall") is None
                if any(previous.get(key) != value for key, value in row.items()
                       if not (add_kendall and key == "alignment_kendall")):
                    raise ValueError(f"Seed {row['seed']} conflicts with an existing run in {args.output}")
                if add_kendall:
                    previous["alignment_kendall"] = row["alignment_kendall"]
                    upgraded = True
                    print(f"{run.name}: added Kendall τ_b = {row['alignment_kendall']:.6f}", flush=True)
                fixed = previous.get("threshold_metrics", {})
                missing_thresholds = {key: value for key, value in requested.items()
                                      if key not in fixed or (pair_start is not None and "second_half" not in fixed[key])}
                if pair_start is not None and "second_half" not in previous:
                    missing_thresholds["q99"] = calibration["thresholds"]["q99"]
                if missing_thresholds:
                    pending.append((run, previous, missing_thresholds))
                elif "pairs_per_batch" not in previous:
                    print(f"{run.name}: counting anchors from recorded batch IDs", flush=True)
                    backfill_pairs(previous, Trace(run / "context_coverage"), start, end)
                    upgraded = True
                    print(f"{run.name}: {previous['pairs_per_batch']:.6f} pairs per batch", flush=True)
                elif not add_kendall:
                    print(f"{run.name}: already collected", flush=True)
                continue
            saved[row["seed"]] = row
            pending.append((run, row, requested.copy()))

        if dataset is not None:
            pending_seeds = {row["seed"] for _, row, _ in pending}
            missing = [str(row["seed"]) for row in dataset["runs"]
                       if "pairs_per_batch" not in row and row["seed"] not in pending_seeds]
            if missing:
                print("For pairs_per_batch, run the collector on the server with traces for seeds "
                      + ", ".join(missing), flush=True)
        if not pending:
            if dataset is None:
                raise ValueError("No completed local Frostbite coverage run matched; use --list to see run status")
            # Upgrade a pre-bundle result on the original server without reanalyzing any seed.
            if "encoder_sha256" not in dataset and (
                args.encoder_checkpoint or Path(calibration["encoder_checkpoint"]).is_file()
            ):
                prepare_encoder(dataset, args)
                upgraded = True
            if upgraded:
                write_json(args.output, dataset)
            print(f"{args.output}: {len(dataset['runs'])} runs, no new rows", flush=True)
            return

        if dataset is None:
            calibration = initial_calibration(args, saved)
            validate_calibration(calibration)
        if any(row["seed"] == calibration["pilot_seed"] for _, row, _ in pending):
            raise ValueError("The calibration pilot must be independent of the collected seeds")
        if dataset is None:
            dataset = dict(version=DATASET_VERSION, protocol=protocol, calibration=calibration, runs=[])
        checkpoint, config = prepare_encoder(dataset, args)
        q99 = calibration["thresholds"]["q99"]
        for run, row, thresholds in pending:
            new_run = "imagination_batches" not in row
            if new_run:
                thresholds.pop(str(float(q99)), None)
                thresholds["q99"] = q99
            # A legacy dataset may only need the second half. Replay samples
            # can still refer to observations collected before the midpoint.
            fixed = row.get("threshold_metrics", {})
            late_only = (pair_start is not None and "pairs_per_batch" in row
                         and all(key == "q99" or key in fixed for key in thresholds))
            analysis_start = pair_start if late_only else start
            print(f"{run.name}: encoding observations through step {end:,}", flush=True)
            trace = Trace(run / "context_coverage")
            features = encode_trace(trace, checkpoint, config, args.device, args.encoder_batch_size, end=end)
            print(f"Comparing up to {args.parallel_batches} imagination batches in parallel "
                  f"at thresholds {list(thresholds.values())}", flush=True)
            coverage = analyze_batches(trace, features, thresholds, analysis_start, end,
                                       parallel_batches=args.parallel_batches, progress=True,
                                       scatter_only=True, pair_start=pair_start)
            counts = coverage["counts"]
            if not counts["updates"]:
                raise ValueError(f"No recorded imagination batches in the selected window for {run.name}")
            anchor_rate = ratio(counts["anchor_slots"], counts["slots"])
            if not new_run and not late_only and (counts["updates"] != row["imagination_batches"]
                                                  or anchor_rate != row["anchor_slot_rate"]):
                raise ValueError(f"Recorded batches disagree with saved coverage for seed {row['seed']}")
            if not new_run and "pairs_per_batch" not in row:
                # Every threshold uses the same deduplicated anchors.
                anchors = next(iter(coverage["metrics"].values()))["anchors"]
                recover_pair_count(row, dict(counts, anchors=anchors))
            for key, metrics in coverage["metrics"].items():
                target = row if key == "q99" else row.setdefault("threshold_metrics", {}).setdefault(key, {})
                if "pairs_per_batch" not in target:
                    target.update(scatter_metrics(metrics))
                if pair_start is not None:
                    batches = counts["pair_window_updates"]
                    pairs = metrics["window_pairs"]
                    target["second_half"] = dict(imagination_batches=batches, total_pairs=pairs,
                                                 pairs_per_batch=ratio(pairs, batches))
            if new_run:
                row.update(imagination_batches=counts["updates"], anchor_slot_rate=anchor_rate)
                dataset["runs"].append(row)
                dataset["runs"].sort(key=lambda entry: entry["seed"])
            write_json(args.output, dataset)
            print(f"{args.output}: {len(dataset['runs'])} runs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("results/frostbite_scatter.json"))
    parser.add_argument("--run", action="append", default=[],
                        help="Restrict to a local run name, seed or W&B ID. Repeat for multiple runs")
    parser.add_argument("--list", action="store_true", help="Show local coverage run status without analyzing")
    parser.add_argument("--calibration", type=Path,
                        help="Read or create the initial calibration (default: coverage/calibration.json)")
    parser.add_argument("--threshold", type=float, action="append",
                        help="Cosine cutoff in addition to pilot q99. Repeat to select multiple cutoffs "
                             "(default: 0.8, 0.85, 0.9, 0.95)")
    parser.add_argument("--pilot", type=Path,
                        help="Independent context_coverage directory for new calibration (default: seed 1000074)")
    parser.add_argument("--encoder-checkpoint", type=Path, help="Local copy of the calibrated checkpoint")
    parser.add_argument("--encoder-config", type=Path, help="Local copy of the calibrated config")
    parser.add_argument("--start-step", type=int, help="Coverage start; defaults to 0 for a new dataset")
    parser.add_argument("--end-step", type=int, help="Coverage end; defaults to 100000 for a new dataset")
    parser.add_argument("--alignment-step", type=int, help="Alignment checkpoint; defaults to 100000")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--encoder-batch-size", type=int, default=128)
    parser.add_argument("--parallel-batches", type=int, default=DEFAULT_PARALLEL_BATCHES,
                        help="Concurrent CPU batch comparisons (default: 100, serial: 1)")
    args = parser.parse_args()
    if args.encoder_batch_size < 1:
        parser.error("Encoder batch size must be positive")
    if args.parallel_batches < 1:
        parser.error("Parallel batch count must be positive")
    try:
        collect(args)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
