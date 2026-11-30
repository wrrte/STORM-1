"""Combine local warmup evaluations and check the GPU allocation's seed requirements."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
import pickle
import socket
import sqlite3
import sys
from zipfile import BadZipFile

from openpyxl import load_workbook
import yaml

from collect_warmup_scores import TARGET_STEP, inventory, read_json
from enqueue_train import build_specs
from prune_3090_warmups import ALLOCATION
from queue_train import PAIR_PREFIX, ROOT, canonical_game, gpu_type, read_seed_files
from results.hash_target_common import effective_config, local_result, read_jobs, resolved_warmup, stage_config, stage_specs
from select_shared_warmups import (
    FINAL_EVAL_STEP, SEED_COUNTS, Snapshot, WarmupAllocation, candidate_pools, collect_queue_baselines,
    owner_notes, paper_references, read_reports, read_warmup_combinations, tolerance, write_workbook,
)
from warmup_catalog import compatibility, inspect_warmup, source_stamp

REFERENCE = ROOT / "results/converted_results.xlsx"
TEMPLATE = ROOT / "results/shared_warmup_selection.xlsx"
EVALUATION = dict(checkpoint_step=FINAL_EVAL_STEP, episodes=20, seed=0,
                  precision="bf16", sample_max_steps=102_000)


def required_seeds(path, model="3090"):
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = workbook["게임 배정"].iter_rows(max_col=3, values_only=True)
        if next(rows) != ("GPU", "게임", "권장 시드 수"):
            raise ValueError("Unexpected allocation headers")
        assigned = {}
        required = {}
        for gpu, game, count in rows:
            if gpu is None and game is None:
                continue
            game = canonical_game(game)
            if game in assigned:
                raise ValueError(f"Multiple GPU allocations for {game}")
            assigned[game] = gpu_type(str(gpu))
            if assigned[game] == model:
                if type(count) is not int or count not in SEED_COUNTS:
                    raise ValueError(f"Invalid recommended seed count for {game}: {count}")
                required[game] = count
        if not required:
            raise ValueError(f"No games assigned to {model}")
        return required
    finally:
        workbook.close()


def local_warmups(model, required):
    physical, _, _ = inventory(ROOT)
    ownership = defaultdict(set)
    for entry in read_seed_files().values():
        ownership[entry["seed"]].add(entry["gpu_type"])
    database = (ROOT / "training_queue/queue.sqlite3").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(database, uri=True, timeout=10)) as db:
        for seed, owner in db.execute("SELECT seed, gpu_type FROM seeds"):
            ownership[seed].add(owner)
    cache = ROOT / "training_queue/warmup_inventory.json"
    cached = {row["source"]: row for row in read_json(cache)["available"]} if cache.is_file() else {}
    snapshots = {}
    for source, row in physical.items():
        if row["game"] not in required:
            continue
        path = ROOT / source
        origin = path / "queue_origin.json"
        owners = set(ownership[row["seed"]])
        if origin.is_file():
            owners.add(gpu_type(read_json(origin)["gpu_type"]))
        if owners == {model} and path.resolve() == path:
            snapshots[source] = row

    pairs = {(row["game"], row["seed"]) for row in snapshots.values()}
    specs = {(job["game"], job["seed"]): job for job in build_specs(
        sorted(pairs), model, ROOT / "config_files/STORM.yaml",
        {PAIR_PREFIX + "warmup_offset_pairs": [[TARGET_STEP, -2]],
         PAIR_PREFIX + "hash_target_pairs": [], PAIR_PREFIX + "enable": ["retrieval"]}, 0)}
    reusable = {}
    for source, row in snapshots.items():
        path = ROOT / source
        try:
            stamp = [list(item) for item in source_stamp(path)]
            record = cached.get(source)
            if not record or record.get("stamp") != stamp:
                record = inspect_warmup(path)
            reason = compatibility({**record, "gpu_type": model}, specs[row["game"], row["seed"]])
            if reason:
                raise ValueError(reason)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError, BadZipFile, pickle.UnpicklingError) as error:
            print(f"Excluded warmup {source}: {error}", file=sys.stderr)
        else:
            reusable[source] = row
    return reusable


def matched_source(row, snapshots):
    source = row.get("warmup_source")
    if not source:
        return None
    path = (ROOT / source).resolve()
    if not path.is_relative_to(ROOT):
        return None
    name = path.relative_to(ROOT).as_posix()
    snapshot = snapshots.get(name)
    if snapshot and (row["game"], row["seed"]) == (snapshot["game"], snapshot["seed"]):
        return name
    return None


def sweep_scores(job, config, pairs, source, snapshot):
    """Use completed local stages, including stages from a sweep still in progress."""
    try:
        original, resume, step = resolved_warmup(job, ROOT)
        if step != snapshot["warmup_saved_step"]:
            raise ValueError("Queue plan references a different warmup step")
        frozen = dict(job, config=config, warmup_source=original, resume_warmup=resume)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Excluded sweep {job['id']}: {error}", file=sys.stderr)
        return
    for stage in stage_specs(job, pairs):
        key = stage["key"]
        if key not in job["completed_branches"]:
            continue
        try:
            score = local_result(ROOT, frozen, stage, job, {"evaluation": EVALUATION})
            if not score or score["State"] != "completed":
                raise ValueError("Missing final evaluation or stage completion marker")
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
            print(f"Excluded stage {job['id']}:{key}: {error}", file=sys.stderr)
            continue
        yield dict(game=job["game"], seed=job["seed"], gpu_type=job["gpu_type"], machine=socket.gethostname(),
                   warmup_source=source, run_id=f"{job['id']}:{key}", branch="baseline" if key == "baseline" else "retrieval",
                   retrieval_enable=key != "baseline", wandb_config=stage_config(frozen, stage),
                   sample_max_steps=EVALUATION["sample_max_steps"], final_score=score["Eval Return"],
                   eval_episodes=score["Eval Episodes"], eval_seed=score["Eval Seed"],
                   eval_precision=score["Eval Precision"], eval_checkpoint_step=score["Eval Checkpoint Step"])


def queue_scores(model, references, snapshots):
    baseline_jobs, sweeps = [], []
    activity = Counter()
    for job in read_jobs(ROOT / "training_queue/queue.sqlite3").values():
        game = job["game"]
        if job["gpu_type"] != model or game not in references or job["status"] == "held":
            continue
        config = effective_config(job)
        training = config["JointTrainAgent"]
        retrieval = training["Retrieval"]
        if retrieval["warmup_steps"] != TARGET_STEP:
            continue
        pairs = retrieval.get("hash_target_pairs") or []
        if pairs:
            source = matched_source(job, snapshots)
            if source and job["completed_branches"]:
                sweeps.extend(sweep_scores(job, config, pairs, source, snapshots[source]))
        elif retrieval["enable"] in (False, "baseline", ["baseline"]) and not job.get("baseline_evaluation_checkpoint"):
            evaluation = (training.get("FinalEvalStep"), training.get("EvalEpisodes"),
                          training.get("EvalSeed"), training.get("SampleMaxSteps"))
            if (evaluation != (FINAL_EVAL_STEP, 20, 0, 102_000) or training.get("EvalPrecision") not in ("both", "bf16")
                    or training.get("EvalMode") not in ("active", "final_only")
                    or retrieval.get("warmup_offset_pairs") or set(job.get("plan") or ()) - {"baseline"}):
                print(f"Excluded baseline {job['id']}: incompatible evaluation settings", file=sys.stderr)
                continue
            baseline_jobs.append(job)
            if retrieval.get("save_warmup"):
                activity[game, job["status"]] += 1
    runs, progress = collect_queue_baselines(baseline_jobs, references)
    baselines = [{**row, "warmup_source": source} for row in runs
                 if (source := matched_source(row, snapshots))]
    return baselines, sweeps, progress, activity


def export(args):
    required = required_seeds(args.allocation, args.gpu_type)
    references = paper_references(args.reference)
    references = {game: references[game] for game in required}
    snapshots = local_warmups(args.gpu_type, required)
    available_seeds = defaultdict(set)
    for row in snapshots.values():
        available_seeds[row["game"]].add(row["seed"])
    available = {game: len(seeds) for game, seeds in available_seeds.items()}

    reports, _, old = read_reports(args.reports_dir, pattern=f"{args.gpu_type}/*/report.json", allow_empty=True)
    historical = [{**row, "warmup_source": source} for row in old
                  if row["state"] == "finished" and row["gpu_type"] == args.gpu_type
                  and (source := matched_source(row, snapshots))
                  and row["warmup_saved_step"] == snapshots[source]["warmup_saved_step"]]
    baselines, sweeps, progress, activity = queue_scores(args.gpu_type, references, snapshots)
    runs = historical + baselines + sweeps
    notes = owner_notes({Snapshot.from_row(row) for row in runs})
    pools = candidate_pools(runs, references, notes, args.strict_100k, all_methods=True)
    allocation = WarmupAllocation(args.allocation, required, available, args.gpu_type, activity)
    write_workbook(args.output, references, pools, reports, args, progress=progress, allocation=allocation)
    workbook = load_workbook(args.output, read_only=True, data_only=True)
    try:
        allowed, combinations = read_warmup_combinations(workbook, gpu_type=args.gpu_type)
    finally:
        workbook.close()
    passed = sum(combination.passes(allowed) for combination in combinations.values())
    print(f"{args.gpu_type}: {passed}/{len(required)} games meet the seed and HNS criteria.")
    print(f"{len(baselines)} local baseline evaluations, {len(sweeps)} local sweep stages, "
          f"{len(historical)} matching archived runs → {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-type", type=gpu_type, default="A6000")
    parser.add_argument("--allocation", type=Path, default=ALLOCATION)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    latest = ROOT / "training_queue/warmup_scores_post_prune_v2"
    parser.add_argument("--reports-dir", type=Path,
                        default=latest if latest.is_dir() else ROOT / "training_queue/warmup_scores")
    parser.add_argument("--paper-tolerance", type=tolerance, default=0.05)
    parser.add_argument("--strict-100k", action="store_true", help="Require a recorded 100k checkpoint for archived scores")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.output = args.output or ROOT / "results" / f"shared_warmup_selection_{args.gpu_type.lower()}_check.xlsx"
    if args.output.suffix.lower() != ".xlsx" or args.output.resolve() in {
            TEMPLATE.resolve(), args.reference.resolve(), args.allocation.resolve()}:
        parser.error("Choose a separate .xlsx output path")
    try:
        export(args)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        parser.exit(1, f"Cannot create integrated warmup workbook: {error}\n")


if __name__ == "__main__":
    main()
