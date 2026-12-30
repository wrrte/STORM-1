"""Queue missing PCA-ITQ FLASH and ablation continuations on selected shared warmups."""

import argparse
from collections import Counter, defaultdict
import re
import sqlite3
import sys
import uuid

import yaml

from check_shared_warmup_results import ALLOCATION, EVALUATION, FIVE_SEED_TARGET, required_seeds, screening_blocks
from collect_warmup_scores import TARGET_STEP, path_key, read_json
from enqueue_train import build_specs
from queue_status import detect_models
from queue_train import ROOT, PAIR_PREFIX, TrainingQueue, canonical_game, gpu_type, locked, read_seed_files, screening_overrides
from results.hash_target_common import (
    command_arg, effective_config, evaluation_fields, load_manifest, read_csv_rows, read_jobs, stage_config,
)
from storm_warmup_sweep import experiment_names, hash_target_variants
from warmup_catalog import branch_commands, compatibility, inspect_warmup, resolve_prepared, source_stamp
from training_branches import RETRIEVAL_EXPERIMENTS, parse_retrieval_mode


BRANCHES = ("retrieval", "add", "value", "target1", "randomneighor", "td_error_only", "separate")
ACTIVE = {"pending", "running", "held", "paused"}
SETTINGS = dict(hash_method="pca_itq", use_pca=True, hash_bits=10, target=4, trigger_mode="z_score",
                z_score_threshold=3.5, additive_z_score_threshold=4.0, td_error_z_score_threshold=3.5,
                score_combination="multiply", value_signal="value_diff", neighbor_source="retrieval",
                anchor_offset=-2, anchor_weight_r=1, warmup_steps=TARGET_STEP)
EVAL = dict(SampleMaxSteps=EVALUATION["sample_max_steps"], FinalEvalStep=EVALUATION["checkpoint_step"],
            EvalEpisodes=EVALUATION["episodes"], EvalSeed=EVALUATION["seed"])


def signature(ret):
    """Compare the active scoring rule, ignoring thresholds unused by this branch."""
    mode = ret.get("score_combination", "multiply")
    threshold = {"multiply": "z_score_threshold", "add": "additive_z_score_threshold",
                 "td_error_only": "td_error_z_score_threshold"}.get(mode)
    return (ret.get("hash_method", "pca"), ret.get("use_pca"), ret.get("hash_bits"), ret.get("target"),
            ret.get("trigger_mode"), mode, ret.get(threshold), ret.get("neighbor_source", "retrieval"),
            None if mode == "td_error_only" else ret.get("value_signal", "value_diff"),
            ret.get("anchor_offset"), ret.get("anchor_weight_r"), ret.get("warmup_steps"),
            ret.get("replay_schedule", "immediate"))


VARIANTS = {signature({**SETTINGS, **RETRIEVAL_EXPERIMENTS[name]}): name for name in BRANCHES}


def variant(training, ret):
    if (not ret.get("enable") or training.get("EvalMode") not in ("active", "final_only")
            or training.get("EvalPrecision") not in ("both", "bf16")
            or any(training.get(k) != v for k, v in EVAL.items())):
        return None
    return VARIANTS.get(signature(ret))


def identity(job):
    return job["gpu_type"], job["game"], job["seed"], path_key(job.get("warmup_source"), "ckpt")


def sweep_history(root, targets):
    """Use validated completions only. A pending row in an old CSV is not a live reservation."""
    swept, done = set(), set()
    for path in sorted((root / "results/experiments").glob("*/manifest.json")):
        csv = path.with_name("runs.csv")
        if not csv.is_file():
            continue
        manifest = load_manifest(path)
        if manifest["evaluation"] != EVALUATION or not manifest["pairs"]:
            continue
        rows = read_csv_rows(csv, manifest)
        for job in manifest["jobs"]:
            key = identity(job)
            if key not in targets:
                continue
            for stage in job["stages"]:
                if stage["key"] == "baseline" or rows.get((job["id"], stage["key"]), {}).get("State") != "completed":
                    continue
                swept.add(key)
                training = stage_config(job, stage)["JointTrainAgent"]
                if name := variant(training, training["Retrieval"]):
                    done.add((key, name))
    return swept, done


def queue_stages(job, ret):
    """Expand unplanned jobs too. The last CLI override wins in a pinned sweep."""
    plan = job.get("plan")
    if not plan:
        names = experiment_names(parse_retrieval_mode(ret["enable"], allow_experiments=True))
        if job.get("threshold_target_pairs"):
            for threshold, target in job["threshold_target_pairs"]:
                yield "retrieval_z" + f"{threshold:g}".replace(".", "p") + f"_t{target}", dict(
                    ret, enable=True, target=target, z_score_threshold=threshold)
            return
        for name, suffix, args in hash_target_variants(names, ret.get("hash_target_pairs", [])):
            yield name + suffix, stage_settings(ret, name, args)
        return
    for stage, command in plan.items():
        name = command_arg(command, "--branch_experiment") or re.split(r"_[hz]\d", stage)[0]
        if name in RETRIEVAL_EXPERIMENTS:
            yield stage, stage_settings(ret, name, command)


def stage_settings(ret, name, command):
    settings = dict(ret)
    for key in SETTINGS:
        value = command_arg(command, PAIR_PREFIX + key)
        if value is not None:
            settings[key] = yaml.safe_load(value)
    return {**settings, **RETRIEVAL_EXPERIMENTS[name]}


def queue_history(jobs, targets, overrides=()):
    by_pair = defaultdict(list)
    for key in targets:
        by_pair[key[:3]].append(key)
    swept, done, queued, private = set(), set(), set(), set()
    for job in jobs:
        key = identity(job)
        matches = by_pair.get(key[:3], [])
        if not matches or job.get("context_coverage"):
            continue
        if job.get("seed_fill"):
            private.update(k for k in matches if screening_blocks(job, k, overrides))
            continue
        active = job["status"] in ACTIVE
        if not job.get("warmup_source") and active and len(matches) == 1:
            key = matches[0]
        if key not in targets:
            continue
        training = effective_config(job)["JointTrainAgent"]
        ret = training["Retrieval"]
        for stage, settings in queue_stages(job, ret):
            finished = job["status"] == "completed" or stage in job.get("completed_branches", ())
            if finished and settings["enable"] and (ret.get("hash_target_pairs") or job.get("threshold_target_pairs")):
                swept.add(key)
            if (finished or active) and (name := variant(training, settings)):
                (done if finished else queued).add((key, name))
    return swept, done, queued, private


def local_results(root, records):
    """Recognize completed standalone continuations even without a queue record."""
    sources = {str((root / path).resolve()): key for key, record in records.items()
               for path in (record["source"], record["resume_warmup"])}
    for path in (root / "runs").glob("*/final_evaluation.json"):
        directory = path.parent
        shared = directory / "shared_warmup.json"
        if not shared.is_file():
            continue
        try:
            ref = read_json(shared)
            key = sources.get(str((root / ref["checkpoint_dir"]).resolve()))
            if not key or ref["resume_step"] != records[key]["step"]:
                continue
            result = read_json(path)
            if (result["seed"] != key[2] or result["env_name"] != f"ALE/{key[1]}-v5"
                    or result["run_name"] != directory.name or result["sample_max_steps"] != EVALUATION["sample_max_steps"]):
                continue
            training = yaml.load((directory / "config.yaml").read_text(),
                                 Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))["JointTrainAgent"]
            if name := variant(training, training["Retrieval"]):
                returns = result["episode_returns"]
                evaluation_fields(result["episode_avg_return"], returns, result["precision"],
                                  result["checkpoint_step"], len(returns), training["EvalSeed"], {"evaluation": EVALUATION})
                yield key, name
        except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
            print(f"Unverified local run {directory.name}: {error}", file=sys.stderr)


def selected_warmups(root, models, games, selections=None):
    assigned = {game: model for model in models for game in required_seeds(ALLOCATION, model)}
    if games and (unknown := set(games) - assigned.keys()):
        raise ValueError(f"Games outside selected GPU allocation: {sorted(unknown)}")
    targets = set()
    if selections is None:
        selections = read_seed_files(root / "config_files/game_seeds")
    for entry in selections.values():
        game = entry["game"]
        if (assigned.get(game) != entry["gpu_type"] or not entry.get("enabled", True)
                or (games and game not in games)):
            continue
        for source in entry.get("warmups", []):
            if (not source.startswith("ckpt/") or (root / source).resolve() != root / source
                    or not (root / source).name.startswith("shared_warmup_")):
                raise ValueError(f"Invalid registered warmup path: {source}")
            targets.add((entry["gpu_type"], game, entry["seed"], source))
    return targets


def load_records(root, keys):
    directory = root / "training_queue"
    path = directory / "warmup_inventory.json"
    cached = {r["source"]: r for r in read_json(path)["available"]} if path.exists() else {}
    records = {}
    for key in sorted(keys):
        model, game, seed, source = key
        path = root / source
        try:
            record = cached.get(source)
            if not record or record.get("stamp") != [list(s) for s in source_stamp(path)]:
                record = inspect_warmup(path, root=root, queue_dir=directory)
            resume, metadata = resolve_prepared(path, root=root, queue_dir=directory)
            origin = path / "queue_origin.json"
            owner = gpu_type(read_json(origin)["gpu_type"]) if origin.exists() else record.get("gpu_type", model)
            if ((owner, record["game"], record["seed"], record["source"]) != key
                    or (metadata["env_name"], metadata["seed"], metadata["step"]) !=
                    (f"ALE/{game}-v5", seed, record["step"])):
                raise ValueError("Warmup identity mismatch")
            records[key] = dict(record, gpu_type=model, resume_warmup=str(resume))
        except (OSError, KeyError, ValueError, TypeError, RuntimeError, EOFError) as error:
            print(f"Skipped {model} {game}/{seed} {source}: {error}", file=sys.stderr)
    return records


def make_spec(root, record, name, priority):
    overrides = {PAIR_PREFIX + k: v for k, v in SETTINGS.items()}
    overrides.update({PAIR_PREFIX + "enable": [name], PAIR_PREFIX + "hash_target_pairs": [],
                      PAIR_PREFIX + "warmup_offset_pairs": [[TARGET_STEP, -2]],
                      "JointTrainAgent.SeedScreenSteps": 0, "JointTrainAgent.EvalMode": "final_only",
                      "JointTrainAgent.EvalPrecision": "both", **{"JointTrainAgent." + k: v for k, v in EVAL.items()}})
    game, seed = record["game"], record["seed"]
    spec, = build_specs([(game, seed)], record["gpu_type"], root / "config_files/STORM.yaml", overrides, priority)
    spec["overrides"][PAIR_PREFIX + "save_warmup"] = False
    if reason := compatibility(record, spec):
        raise ValueError(reason)
    job_id = uuid.uuid4().hex
    spec.update(id=job_id, name=f"{game}-seed{seed}-queue-{job_id}", python=sys.executable,
                warmup_source=record["source"], resume_warmup=record["resume_warmup"], flash_branch=name)
    plan = branch_commands(spec, record, root=root)
    if list(plan) != [name]:
        raise ValueError(f"Unexpected FLASH branches: {list(plan)}")
    if "--rebuild_retrieval_on_resume" not in plan[name]:
        plan[name].append("--rebuild_retrieval_on_resume")
    return dict(spec, plan=plan)


def prepare(root, models, games, branches, priority):
    database = root / "training_queue/queue.sqlite3"
    jobs = read_jobs(database).values() if database.exists() else ()
    selections = read_seed_files(root / "config_files/game_seeds")
    targets = selected_warmups(root, models, games, selections)
    swept, done = sweep_history(root, targets)
    previous, completed, queued, private = queue_history(jobs, targets, screening_overrides(selections))
    swept.update(previous)
    done.update(completed)
    targets -= private
    seeds = defaultdict(set)
    for model, game, seed, _ in targets:
        seeds[model, game].add(seed)
    eligible = {key for key in targets if key in swept or len(seeds[key[:2]]) == FIVE_SEED_TARGET}
    records = load_records(root, eligible)
    done.update(local_results(root, records))
    specs = []
    for name in branches:
        counts = Counter()
        for key, record in records.items():
            if (key, name) in done:
                counts["done"] += 1
            elif (key, name) in queued:
                counts["queued"] += 1
            else:
                try:
                    specs.append(make_spec(root, record, name, priority))
                    counts["new"] += 1
                except (ValueError, OSError, KeyError, TypeError, AssertionError) as error:
                    print(f"Skipped {key} {name}: {error}", file=sys.stderr)
                    counts["skipped"] += 1
        print(f"{name:15} completed={counts['done']} queued={counts['queued']} "
              f"new={counts['new']} incompatible={counts['skipped']}")
    print(f"{', '.join(models)}: {len(records)}/{len(eligible)} eligible warmups available, "
          f"{len(targets - eligible)} awaiting selection")
    return specs


def main(argv=None, *, root=ROOT):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-type", type=gpu_type, help="Default: detect local GPU models")
    parser.add_argument("--games", nargs="+", type=canonical_game)
    parser.add_argument("--branches", nargs="+", choices=BRANCHES, default=BRANCHES)
    parser.add_argument("--priority", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="Read-only preview, including command validation")
    args = parser.parse_args(argv)
    try:
        models = [args.gpu_type] if args.gpu_type else detect_models()
        options = (root, models, args.games, list(dict.fromkeys(args.branches)), args.priority)
        if args.dry_run:
            specs = prepare(*options)
            for job in specs:
                print(f"  {job['gpu_type']} {job['game']}/{job['seed']} {job['flash_branch']} {job['warmup_source']}")
            print(f"Preview: {len(specs)} new job(s), no queue changes.")
            return 0
        queue = TrainingQueue(root / "training_queue")
        with locked(queue.directory / "catalog.lock"):
            specs = prepare(*options)
            added, skipped = queue.enqueue_jobs(specs)
        print(f"Added {len(added)} job(s), skipped {skipped} concurrent duplicate(s).")
        return 0
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, yaml.YAMLError) as error:
        parser.exit(1, f"FLASH setup failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
