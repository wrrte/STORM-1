"""Queue baseline screening up to five shared warmups per assigned game."""
import argparse
from collections import defaultdict
import json
import re
import shutil
import sqlite3
from statistics import fmean
import sys
import time
import uuid

from check_shared_warmup_results import ALLOCATION, EVALUATION, required_seeds
from collect_warmup_scores import inventory, saved_warmup, TARGET_STEP
from enqueue_train import build_specs
from queue_status import detect_models
from queue_train import (ROOT, PAIR_PREFIX, TrainingQueue, canonical_game, gpu_type, json_line,
                         locked, pair_key, read_seed_files, save_seed_files, screening_jobs)
from results.hash_target_common import read_jobs
from select_shared_warmups import Reference, collect_queue_baselines

# The reporting scripts import hash_target_common from their script directory.
sys.path.insert(0, str(ROOT / "results"))
from classify_wandb_runs import warmup_reference_scores
from convert_csv_to_excel import REFERENCE_SCORES

TARGET = 5


def individual_minimum(mean, recommended):
    return mean if recommended == 4 else mean - 0.1


def rejected_candidate(candidates, mean, recommended):
    """Select one replacement from a fully evaluated batch, allowing a group rescue."""
    worst = min(candidates, key=lambda job: job["fill_hns"])
    floor = individual_minimum(mean, recommended)
    if (fmean(job["fill_hns"] for job in candidates) + 1e-12 >= mean
            or worst["fill_hns"] + 1e-12 >= floor):
        return None
    return worst


def plan_groups(root, models, games, live):
    assignments = {}
    for model in models:
        for game, count in required_seeds(ALLOCATION, model).items():
            assignments[game] = (model, count)
    if games:
        unknown = set(games) - assignments.keys()
        if unknown:
            raise ValueError(f"Games outside selected GPU allocation: {sorted(unknown)}")
        assignments = {game: assignments[game] for game in dict.fromkeys(games)}

    active = {job["game"]: job["seed_fill"]["group"] for job in live.values()
              if job.get("seed_fill") and not job.get("fill_result") and not job.get("fill_reference")}
    selections = read_seed_files(root / "config_files/game_seeds")
    physical, _, _ = inventory(root)
    snapshots, targets = defaultdict(dict), []
    for game, (model, _) in assignments.items():
        if game in active:
            print(f"{model} {game}: already queued, group {active[game]}")
            for job in live.values():
                if job.get("seed_fill", {}).get("group") == active[game] and job["status"] == "failed":
                    print(f"  retry failed job with python queue_train.py retry {job['id']}")
            continue
        for entry in selections.values():
            if entry["gpu_type"] != model or entry["game"] != game or not entry.get("enabled", True):
                continue
            seed = entry["seed"]
            for source in entry.get("warmups", []):
                row = physical.get(source)
                if not row or (row["game"], row["seed"]) != (game, seed):
                    raise ValueError(f"Check registered local warmup for {model} {game}/{seed}: {source}")
                if seed in snapshots[game]:
                    raise ValueError(f"Multiple warmups registered for {game}/{seed}")
                snapshots[game][seed] = source
        count = len(snapshots[game])
        if count == TARGET:
            print(f"{model} {game}: already has five warmups")
            continue
        if not 0 < count < TARGET:
            raise ValueError(f"{model} {game}: found {count} local warmups, expected 1–4 or an existing set of 5")
        for seed, source in snapshots[game].items():
            targets.append(dict(game=game, gpu_type=model, seed=seed, warmup_source=source,
                                warmup_step=physical[source]["warmup_saved_step"], warmup_id=source,
                                id=source, stages=[]))
    if not targets:
        return []
    scores = warmup_reference_scores(dict(jobs=targets, evaluation=EVALUATION), [], root,
                                     REFERENCE_SCORES, live_jobs=live, include_hash_baselines=True)
    groups = []
    for game, sources in snapshots.items():
        if len(sources) == TARGET:
            continue
        model, recommended = assignments[game]
        reference = Reference(*REFERENCE_SCORES[game])
        originals = []
        for seed, source in sources.items():
            score = scores.get(source)
            hns = reference.normalize(score["score"]) if score and score["method"] == "Baseline" else None
            originals.append(dict(seed=seed, source=source, hns=hns))
        missing = sum(item["hns"] is None for item in originals)
        if missing:
            detail = f"evaluate {missing} missing baseline(s) first"
        else:
            mean = fmean(item["hns"] for item in originals)
            floor = individual_minimum(mean, recommended)
            detail = f"mean={mean:.6f} HNS, individual minimum={floor:.6f}"
        print(f"{model} {game}: keep {list(sources)}, add {TARGET - len(sources)}, {detail}")
        groups.append(dict(group=uuid.uuid4().hex, game=game, gpu_type=model, recommended=recommended,
                           originals=originals, reference=list(REFERENCE_SCORES[game])))
    return groups


def enqueue_groups(queue, groups, priority):
    if not groups:
        return []
    config = queue.directory.parent / "config_files/STORM.yaml"
    overrides = {PAIR_PREFIX + "enable": ["baseline"], PAIR_PREFIX + "hash_target_pairs": [],
                 PAIR_PREFIX + "warmup_offset_pairs": [[TARGET_STEP, -2]],
                 "JointTrainAgent.SeedScreenSteps": 0, "JointTrainAgent.EvalMode": "final_only",
                 "JointTrainAgent.FinalEvalStep": EVALUATION["checkpoint_step"],
                 "JointTrainAgent.SampleMaxSteps": EVALUATION["sample_max_steps"],
                 "JointTrainAgent.EvalEpisodes": EVALUATION["episodes"],
                 "JointTrainAgent.EvalSeed": EVALUATION["seed"], "JointTrainAgent.EvalPrecision": "both"}
    templates = []
    for group in groups:
        spec, = build_specs([(group["game"], 0)], group["gpu_type"], config, overrides, priority)
        templates.append(dict(spec, seed_fill=group))
    added = []
    with queue.connect() as db:
        for entry in read_seed_files(queue.seed_directory).values():
            queue.own_seed(db, entry["game"], entry["seed"], entry["gpu_type"])
        for template in templates:
            group = template["seed_fill"]
            originals = group["originals"]
            backfills = [dict(template, seed=item["seed"], fill_reference=item["source"])
                         for item in originals if item["hns"] is None]
            refs = queue.enqueue_jobs(backfills, db=db)[0] if backfills else []
            seeds = queue.allocate_seeds(group["gpu_type"], TARGET - len(originals), db=db)
            candidates = [dict(template, seed=seed, depends_on=[job["id"] for job in refs]) for seed in seeds]
            jobs, _ = queue.enqueue_jobs(candidates, db=db)
            if len(jobs) != len(candidates) or len(refs) != len(backfills):
                raise ValueError("Duplicate screening jobs")
            added.extend(refs + jobs)
    return added


def candidate_paths(root, job):
    """Only this queue job's generated collector, baseline and request directories."""
    identity = job["id"]
    name = f"{job['game']}-seed{job['seed']}-queue-{identity}"
    if not re.fullmatch(r"[0-9a-f]{32}", identity) or job["name"] != name or job.get("fill_reference"):
        raise ValueError("Unexpected candidate identity")
    collector = name + "_collector_Shared"
    source = root / job["warmup_source"]
    if source.parent != root / "ckpt" / collector or not re.fullmatch(r"shared_warmup_\d+", source.name):
        raise ValueError(f"Candidate does not own {source}")
    paths = [root / parent / run for parent in ("ckpt", "runs") for run in (collector, name + "_baseline")]
    paths.append(root / "training_queue/requests" / identity)
    if any(path.resolve() != path or path.is_symlink() for path in paths) or source.is_symlink():
        raise ValueError("Unexpected symlink in candidate paths")
    return paths


def save_outcome(queue, db, job, outcome):
    job["fill_result"] = outcome
    db.execute("UPDATE jobs SET payload=?, updated=? WHERE id=?", (json_line(job), time.time(), job["id"]))
    queue.event(db, job["id"], "seed_" + outcome, hns=job["fill_hns"])


def decide_group(queue, db, group, root):
    members = [job for job in screening_jobs(db) if job["seed_fill"]["group"] == group["group"]]
    candidates = [job for job in members if not job.get("fill_reference") and not job.get("fill_result")]
    if not candidates or any("fill_hns" not in job for job in candidates):
        return
    if len(candidates) + len(group["originals"]) != TARGET:
        raise ValueError("Incomplete screening group")
    backfills = {job["fill_reference"]: job["fill_hns"] for job in members if job.get("fill_reference")}
    mean = fmean(item["hns"] if item["hns"] is not None else backfills[item["source"]]
                 for item in group["originals"])
    worst = rejected_candidate(candidates, mean, group["recommended"])
    selections = read_seed_files(queue.seed_directory)
    game = group["game"]
    if worst:
        key = pair_key(game, worst["seed"])
        if key in selections or worst["seed"] in {item["seed"] for item in group["originals"]}:
            raise ValueError(f"Refusing to remove registered seed {key}")
        paths = candidate_paths(root, worst)
        seed, = queue.allocate_seeds(group["gpu_type"], 1, db=db)
        replacement = {key: worst[key] for key in ("game", "gpu_type", "config", "config_text", "overrides",
                                                    "priority", "seed_fill", "depends_on")}
        added, _ = queue.enqueue_jobs([dict(replacement, seed=seed)], python=worst["python"], db=db)
        if not added:
            raise ValueError("Duplicate replacement")
        save_outcome(queue, db, worst, "rejected")
        # Scores are durable before cleanup. A retry can finish a partial deletion.
        for path in paths:
            if path.exists():
                shutil.rmtree(path)
        print(f"{game}: rejected {worst['seed']} ({worst['fill_hns']:.6f} HNS), queued {seed}")
        return

    for item in group["originals"]:
        if item["source"] not in selections.get(pair_key(game, item["seed"]), {}).get("warmups", []):
            raise ValueError(f"Original selection changed: {item['source']}")
    expected = {item["seed"] for item in group["originals"]} | {job["seed"] for job in candidates}
    registered = {e["seed"] for e in selections.values() if e["game"] == game and e["gpu_type"] == group["gpu_type"]
                  and e.get("enabled", True) and e.get("warmups")}
    if len(expected) != TARGET or not registered <= expected:
        raise ValueError(f"{game}: seed selection changed during screening")
    for job in candidates:
        candidate_paths(root, job)
        row, _ = saved_warmup(root, root / job["warmup_source"])
        if not row or (row["game"], row["seed"]) != (game, job["seed"]):
            raise ValueError(f"Invalid candidate warmup: {job['warmup_source']}")
        key = pair_key(game, job["seed"])
        entry = dict(game=game, seed=job["seed"], gpu_type=group["gpu_type"], enabled=True,
                     warmups=[job["warmup_source"]])
        if selections.setdefault(key, entry) != entry:
            raise ValueError(f"Conflicting selection for {key}")
        save_outcome(queue, db, job, "accepted")
    save_seed_files({k: v for k, v in selections.items() if v["gpu_type"] == group["gpu_type"]},
                    queue.seed_directory)
    print(f"{game}: accepted {[job['seed'] for job in candidates]}, original mean {mean:.6f} HNS")


def record_baseline(queue, job, *, root=ROOT):
    group = job["seed_fill"]
    if "fill_hns" not in job:
        reference = Reference(*group["reference"])
        runs, progress = collect_queue_baselines([dict(job, status="completed")], {job["game"]: reference}, root=root)
        if not runs:
            raise ValueError(f"Missing or invalid baseline evaluation: {progress[0][-1]}")
        if not job.get("fill_reference"):
            candidate_paths(root, job)
            origin = json.loads((root / job["warmup_source"] / "queue_origin.json").read_text())
            if origin["job_id"] != job["id"] or origin["gpu_type"] != job["gpu_type"]:
                raise ValueError("Unexpected candidate collector")
        job["fill_hns"] = reference.normalize(runs[0]["final_score"])
        print(f"{job['game']}/{job['seed']}: baseline {job['fill_hns']:.6f} HNS", flush=True)
        queue.update_job(job)
    if job.get("fill_reference"):
        return
    with locked(queue.directory / "catalog.lock"), queue.connect() as db:
        decide_group(queue, db, group, root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-type", type=gpu_type, help="Default: detect local GPU models")
    parser.add_argument("--games", nargs="+", type=canonical_game)
    parser.add_argument("--priority", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        models = [args.gpu_type] if args.gpu_type else detect_models()
        directory = ROOT / "training_queue"
        database = directory / "queue.sqlite3"
        if args.dry_run:
            groups = plan_groups(ROOT, models, args.games, read_jobs(database) if database.exists() else {})
            print(f"Preview: {sum(TARGET - len(g['originals']) for g in groups)} new seeds")
            return 0
        queue = TrainingQueue(directory)
        with locked(directory / "catalog.lock"):
            groups = plan_groups(ROOT, models, args.games, read_jobs(database))
            added = enqueue_groups(queue, groups, args.priority)
        print(f"Queued {len(added)} job(s).")
        return 0
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        parser.exit(1, f"Seed setup failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
