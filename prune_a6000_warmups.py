"""Preview or prune A6000 warmups outside the combinations selected in a comparison workbook."""

import argparse
from contextlib import closing
from pathlib import Path
import re
import sqlite3

from apply_warmup_prune import apply_deletions, locator_updates
from check_shared_warmup_results import required_seeds, local_warmups
from cleanup_warmups import protected, queue_guard, safe_source
from collect_warmup_scores import read_json
from prune_3090_warmups import ALLOCATION, read_comparison
from queue_train import ROOT, canonical_game, game_seed_owners, gpu_type, locked, pair_key, read_seed_files
from results.hash_target_common import read_jobs
from warmup_catalog import saved_identity, source_stamp, warmup_sources
from warmup_registry import save


MODEL = "A6000"
REGISTRY = Path("config_files/game_seeds/type_A6000.json")
COMPARISON = ROOT / "results/shared_warmup_selection_a6000_check.xlsx"
ACTIVE = {"pending", "running", "failed", "held", "paused"}


def relative_source(root, value):
    path = (root / value).resolve()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)


def in_cleanup_scope(game, games, allocated_games):
    return game in games or (allocated_games is not None and game not in allocated_games)


def registry_update(root, registry, games, keep, *, allocated_games=None):
    entries, removed_seeds, removed_paths = [], [], []
    kept_pairs = set(keep.values())
    for entry in registry["game_seeds"]:
        game, seed = canonical_game(entry["game"]), entry["seed"]
        if not in_cleanup_scope(game, games, allocated_games):
            entries.append(entry)
            continue
        pair = pair_key(game, seed)
        warmups = []
        for raw in entry.get("warmups", []):
            if keep.get(relative_source(root, raw)) == pair:
                warmups.append(raw)
            else:
                removed_paths.append((game, seed, raw))
        if pair in kept_pairs:
            entries.append({**entry, "warmups": warmups} if "warmups" in entry else entry)
        else:
            removed_seeds.append((game, seed))
    return {**registry, "game_seeds": entries}, removed_seeds, removed_paths


def disk_candidates(root, games, keep, selections, owners, *, model=MODEL, allocated_games=None):
    registered = {}
    for entry in selections.values():
        for name in entry.get("warmups", []):
            key = relative_source(root, name)
            registered.setdefault(key, set()).add((entry["game"], entry["seed"], entry["gpu_type"]))

    candidates, issues, unknown = {}, [], []
    for path in warmup_sources(root, include_unpublished=True):
        name = path.relative_to(root).as_posix()
        if name in keep:
            continue
        registrations = registered.get(name, ())
        registered_pairs = {(game, seed) for game, seed, _ in registrations}
        try:
            safe_source(root, name)
            metadata = path / "warmup_metadata.json"
            if metadata.is_file() or (path / "branches.json").is_file():
                identity = read_json(metadata) if metadata.is_file() else saved_identity(path)
                game, seed = canonical_game(identity["env_name"]), identity["seed"]
                pair_key(game, seed)
            elif len(registered_pairs) == 1:
                (game, seed), = registered_pairs
            else:
                raise ValueError("no saved or registered game/seed identity")
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            messages = issues if any(in_cleanup_scope(game, games, allocated_games)
                                     for game, _ in registered_pairs) else unknown
            messages.append(f"{name}: {error}")
            continue
        if not in_cleanup_scope(game, games, allocated_games):
            continue
        origin = path / "queue_origin.json"
        source_owners = {owner for _, _, owner in registrations}
        if game in games:
            source_owners.update(owners.get(pair_key(game, seed), ()))
        # A different GPU can own the same game/seed without owning this local path.
        if origin.is_file():
            source_owners.add(gpu_type(read_json(origin)["gpu_type"]))
        if source_owners - {model} or registered_pairs - {(game, seed)}:
            issues.append(f"{name}: conflicting GPU ownership or registered game/seed")
            continue
        candidates[name] = (game, seed)
    return candidates, issues, unknown


def deletion_plan(root, candidates, audit, jobs, report_mtime):
    started, deleted = set(audit["started"]), set(audit["deleted"])
    operations, issues = [], []
    for name in sorted(candidates.keys() | started):
        source = root / name
        retired = source.with_name(f"{source.name}.{audit['plan_id'][:12]}.retired")
        if (source.parent.parent != root / "ckpt" or not re.fullmatch(r"shared_warmup_\d+", source.name)
                or source.resolve() != source or retired.resolve() != retired):
            raise ValueError(f"Invalid cleanup path: {name}")
        if name in deleted:
            if source.exists() or retired.exists():
                raise ValueError(f"A previously deleted checkpoint reappeared: {name}")
            continue
        if (source.exists() and name not in candidates) or (retired.exists() and (
                name not in started or source.exists() or not retired.is_dir())):
            raise ValueError(f"Conflicting snapshot and deletion journal: {name}")
        if reason := protected(root, name, None, jobs):
            issues.append(f"{name}: {reason}")
            continue
        if unresolved := [job["id"] for job in jobs if job["status"] in ACTIVE
                          and (job["game"], job["seed"]) == candidates.get(name)
                          and not (job.get("warmup_source") or job.get("resume_warmup") or job.get("plan"))]:
            issues.append(f"{name}: queued/retryable job without a pinned source: {', '.join(unresolved)}")
            continue
        stamp = source_stamp(safe_source(root, name)) if source.exists() else None
        if stamp and any(mtime > report_mtime for _, _, mtime in stamp):
            issues.append(f"{name}: snapshot changed after the comparison workbook")
            continue
        locator_updates(root, source)
        directory = source if source.exists() else retired
        size = sum(path.stat().st_size for path in directory.rglob("*") if not path.is_symlink() and path.is_file())
        operations.append((name, source, retired, stamp, size))
    return operations, issues


def prune(comparison=COMPARISON, allocation=ALLOCATION, *, all_selected=False, apply=False, root=ROOT,
          model=MODEL, require_all_confirmed=False, include_unassigned=False):
    root = Path(root).resolve()
    queue = root / "training_queue"
    database = queue / "queue.sqlite3"
    registry_file = REGISTRY.with_name(f"type_{model}.json")
    registry_path = root / registry_file
    if not database.is_file() or not registry_path.is_file() or registry_path.resolve() != registry_path:
        raise ValueError(f"The local SQLite queue and {model} seed registry are required")
    required = required_seeds(allocation, model)
    keep, unconfirmed, plan_id, report_mtime = read_comparison(
        comparison, required, model=model, include_unconfirmed=all_selected, require_all_confirmed=require_all_confirmed)
    games = set(required) if all_selected else required.keys() - unconfirmed
    allocated_games = required.keys() if include_unassigned else None
    with locked(queue / "shared_warmups/sync.lock"), locked(queue / "catalog.lock"), queue_guard(root):
        selections = read_seed_files(registry_path.parent)
        reusable = local_warmups(model, games, selections, root=root)
        for name, pair in keep.items():
            row = reusable.get(name)
            if not row or pair_key(row["game"], row["seed"]) != pair:
                raise ValueError(f"Retained checkpoint is missing or incompatible: {name}")
            if any(mtime > report_mtime for _, _, mtime in source_stamp(safe_source(root, name))):
                raise ValueError(f"Retained checkpoint changed after the comparison workbook: {name}")

        owners = {}
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=10)) as db:
            for pair, owner in game_seed_owners(db).items():
                owners.setdefault(pair, set()).add(owner)
        for pair, entry in selections.items():
            owners.setdefault(pair, set()).add(entry["gpu_type"])
        candidates, issues, unknown = disk_candidates(root, games, keep, selections, owners, model=model,
                                                       allocated_games=allocated_games)
        jobs = [job for job in read_jobs(database).values() if job["status"] in ACTIVE]
        audit_path = queue / "cleanup" / f"{model.lower()}-combinations-{plan_id}.json"
        audit = read_json(audit_path) if audit_path.exists() else dict(plan_id=plan_id, started=[], deleted=[])
        if (audit["plan_id"] != plan_id or not set(audit["deleted"]) <= set(audit["started"])
                or set(audit["started"]) & keep.keys()):
            raise ValueError("Deletion journal does not match the comparison workbook")
        operations, conflicts = deletion_plan(root, candidates, audit, jobs, report_mtime)
        issues.extend(conflicts)
        registry = read_json(registry_path)
        updated, removed_seeds, removed_paths = registry_update(root, registry, games, keep,
                                                               allocated_games=allocated_games)
        if require_all_confirmed:
            registered = {relative_source(root, name): pair_key(entry["game"], entry["seed"])
                          for entry in updated["game_seeds"] if canonical_game(entry["game"]) in games
                          for name in entry.get("warmups", [])}
            if registered != keep:
                raise ValueError(f"Register the retained warmup paths in {registry_file} before pruning")
            retained_pairs = set(keep.values())
            for job in jobs:
                if (job["gpu_type"] == model and in_cleanup_scope(job["game"], games, allocated_games)
                        and pair_key(job["game"], job["seed"]) not in retained_pairs):
                    issues.append(f"{job['game']}/{job['seed']}: unselected seed has a queued/retryable job {job['id']}")

        print(f"Retaining {len(keep)} checkpoints for {len(games)} games: {', '.join(sorted(games))}")
        for name, *_ in operations:
            print(f"DELETE {name}")
        for game, seed in removed_seeds:
            print(f"REMOVE JSON SEED {game}/{seed}")
        for game, seed, name in removed_paths:
            print(f"REMOVE JSON PATH {game}/{seed} {name}")
        for message in unknown:
            print(f"UNIDENTIFIED {message}")
        for message in issues:
            print(f"BLOCKED {message}")
        print(f"{len(operations)} checkpoint deletions ({sum(op[-1] for op in operations) / 2**30:.2f} GiB), "
              f"{len(removed_seeds)} JSON seed removals, {len(removed_paths)} JSON path removals")
        if issues:
            raise ValueError("Resolve the blocked paths before applying this cleanup")
        if not apply:
            print("Preview only. Add --apply to delete the listed checkpoints and registry entries.")
            return
        if operations:
            apply_deletions(root, operations, audit_path, audit, seed_file=registry_file)
        if updated != registry:
            save(registry_path, updated)
        print(f"Applied cleanup to {registry_file}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, default=COMPARISON)
    parser.add_argument("--allocation", type=Path, default=ALLOCATION)
    parser.add_argument("--all-selected", action="store_true",
                        help="Keep the full recommended combination for every A6000 game, regardless of HNS verdict")
    parser.add_argument("--apply", action="store_true", help="Permanently apply the previewed cleanup")
    args = parser.parse_args(argv)
    try:
        prune(args.comparison, args.allocation, all_selected=args.all_selected, apply=args.apply)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, sqlite3.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
