"""Refresh local warmup results and merge five-seed screening reports across GPU models."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from copy import copy
from pathlib import Path
import pickle
import socket
import sqlite3
from statistics import fmean
import sys
from zipfile import BadZipFile
from xml.etree.ElementTree import ParseError

from openpyxl import load_workbook
from openpyxl.styles import Alignment, PatternFill
from openpyxl.utils import get_column_letter
import yaml

from collect_warmup_scores import TARGET_STEP, inventory, path_key, read_json
from enqueue_train import build_specs
from prune_3090_warmups import ALLOCATION
from queue_status import detect_models
from queue_train import PAIR_PREFIX, ROOT, SEED_DIR, canonical_game, game_seed_owners, gpu_type, pair_key, read_seed_files
from queue_train import screening_overrides
from results.hash_target_common import effective_config, local_result, read_jobs, resolved_warmup, stage_config, stage_specs
from select_shared_warmups import (
    FINAL_EVAL_STEP, SEED_COUNTS, Reference, Snapshot, WarmupAllocation, build_workbook, candidate_pools,
    collect_queue_baselines, make_sheet, number_format, owner_notes, paper_references, read_reports,
    read_warmup_combinations, save_workbook, tolerance,
)
from warmup_catalog import compatibility, inspect_warmup, source_stamp
from warmup_registry import DEFAULT_MODELS

# Random, Human, STORM original, and STORM reproduced scores from the supplied Atari 100k table.
DEFAULT_REFERENCES = {
    "Alien": Reference(228, 7128, 984, 748),
    "Amidar": Reference(6, 1720, 205, 144),
    "Assault": Reference(222, 742, 801, 1377),
    "Asterix": Reference(210, 8503, 1028, 1318),
    "BankHeist": Reference(14, 753, 641, 990),
    "BattleZone": Reference(2360, 37188, 13540, 5830),
    "Boxing": Reference(0, 12, 80, 81),
    "Breakout": Reference(2, 30, 16, 41),
    "ChopperCommand": Reference(811, 7388, 1888, 1644),
    "CrazyClimber": Reference(10780, 35829, 66776, 79196),
    "DemonAttack": Reference(152, 1971, 165, 324),
    "Freeway": Reference(0, 30, 0, 0),
    "Frostbite": Reference(65, 4335, 1316, 366),
    "Gopher": Reference(258, 2413, 8240, 5307),
    "Hero": Reference(1027, 30826, 11044, 11434),
    "Jamesbond": Reference(29, 303, 509, 408),
    "Kangaroo": Reference(52, 3035, 4208, 3512),
    "Krull": Reference(1598, 2666, 8413, 6522),
    "KungFuMaster": Reference(256, 22736, 26182, 20046),
    "MsPacman": Reference(307, 6952, 2673, 1490),
    "Pong": Reference(-21, 15, 11, 18),
    "PrivateEye": Reference(25, 69571, 7781, 100),
    "Qbert": Reference(164, 13455, 4522, 2910),
    "RoadRunner": Reference(12, 7845, 17564, 14841),
    "Seaquest": Reference(68, 42055, 525, 557),
    "UpNDown": Reference(533, 11693, 7985, 6128),
}
TEMPLATE = ROOT / "results/shared_warmup_selection.xlsx"
EVALUATION = dict(checkpoint_step=FINAL_EVAL_STEP, episodes=20, seed=0,
                  precision="bf16", sample_max_steps=102_000)
TITAN = "TITAN_RTX"
FIVE_SEED_TARGET = 5
SWEEP_STATES = {
    "pending": "대기", "running": "실행 중", "completed": "완료", "failed": "실패",
    "held": "보류", "paused": "중지", "cancelled": "취소",
}


def individual_minimum(mean, recommended):
    return mean if recommended == 4 else mean - 0.1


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


def warmup_identity(row):
    return row["warmup_source"], row["game"], row["seed"], row["warmup_saved_step"]


def local_warmups(model, required, selections, *, root=ROOT, archived_warmups=()):
    physical, _, _ = inventory(root)
    ownership = defaultdict(set)
    for pair, entry in selections.items():
        ownership[pair].add(entry["gpu_type"])
    queue_dir = root / "training_queue"
    database = queue_dir / "queue.sqlite3"
    if database.is_file():
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=10)) as db:
            for pair, owner in game_seed_owners(db).items():
                ownership[pair].add(owner)
    cache = queue_dir / "warmup_inventory.json"
    cached = {row["source"]: row for row in read_json(cache)["available"]} if cache.is_file() else {}
    snapshots = {}
    for source, row in physical.items():
        if row["game"] not in required:
            continue
        path = root / source
        if path.resolve() != path:
            continue
        origin = path / "queue_origin.json"
        origin_owner = gpu_type(read_json(origin)["gpu_type"]) if origin.is_file() else None
        owners = ownership[pair_key(row["game"], row["seed"])] | ({origin_owner} if origin_owner else set())
        # A same-host archive can establish provenance for legacy snapshots.
        archived = origin_owner in (None, model) and warmup_identity(row) in archived_warmups
        if owners == {model} or archived:
            snapshots[source] = {**row, "queue_owner_conflicts": sorted(owners - {model})}

    pairs = {(row["game"], row["seed"]) for row in snapshots.values()}
    specs = {(job["game"], job["seed"]): job for job in build_specs(
        sorted(pairs), model, root / "config_files/STORM.yaml",
        {PAIR_PREFIX + "warmup_offset_pairs": [[TARGET_STEP, -2]],
         PAIR_PREFIX + "hash_target_pairs": [], PAIR_PREFIX + "enable": ["retrieval"]}, 0)}
    reusable = {}
    for source, row in snapshots.items():
        path = root / source
        try:
            stamp = [list(item) for item in source_stamp(path)]
            record = cached.get(source)
            if not record or record.get("stamp") != stamp:
                record = inspect_warmup(path, root=root, queue_dir=queue_dir)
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
    completed_branches = job["completed_branches"]
    for stage in stage_specs(job, pairs, include_baseline="baseline" in completed_branches):
        key = stage["key"]
        if key not in completed_branches:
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


def local_jobs(model, games):
    database = ROOT / "training_queue/queue.sqlite3"
    jobs = read_jobs(database).values() if database.is_file() else ()
    return [job for job in jobs if job["gpu_type"] == model and job["game"] in games]


def queue_scores(jobs, references, snapshots):
    baseline_jobs, sweeps, sweep_jobs = [], [], []
    activity = Counter()
    for job in jobs:
        game = job["game"]
        # Removed candidates retain their scores only in the screening report.
        if job.get("seed_fill") and job.get("fill_result") == "rejected":
            continue
        config = effective_config(job)
        training = config["JointTrainAgent"]
        retrieval = training["Retrieval"]
        pairs = retrieval.get("hash_target_pairs") or []
        if pairs:
            sweep_jobs.append((job, pairs))
        if retrieval["warmup_steps"] != TARGET_STEP or job["status"] == "held":
            continue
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
    return baselines, sweeps, progress, activity, sweep_jobs


def checkpoint_path(source):
    path = (ROOT / source).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def combination_verdict(combo, tolerance):
    if combo.mean_hns is None:
        return "조합 자료 부족"
    if not combo.passes(tolerance):
        return "미충족"
    if combo.mean_hns >= combo.paper_hns:
        return "논문 이상"
    if combo.mean_hns - combo.paper_hns >= -tolerance:
        return "허용 오차 이내"
    return "재현 성능 이상"


def add_seed_coverage(workbook, combinations, tolerance, model, selections, snapshots, sweep_jobs, pools):
    entries = {(entry["game"], entry["seed"]): entry for entry in selections.values()
               if entry["gpu_type"] == model and entry["game"] in combinations}
    json_paths = {(game, seed, checkpoint_path(path)) for (game, seed), entry in entries.items()
                  for path in entry.get("warmups", [])}
    local_paths = {(row["game"], row["seed"], path): row for path, row in snapshots.items()}
    jobs_by_source = defaultdict(list)
    for job, pairs in sweep_jobs:
        source = job.get("warmup_source")
        key = (job["game"], job["seed"], checkpoint_path(source) if source else None)
        branches = {f"retrieval_h{bits}_t{target}" for bits, target in pairs}
        jobs_by_source[key].append((job, len(branches.intersection(job["completed_branches"])), len(branches)))

    best_scores = {}
    for methods in pools.values():
        candidates = (candidate for settings in methods.values() for group in settings.values() for candidate in group)
        for candidate in candidates:
            snapshot = candidate.snapshot
            key = (snapshot.game, snapshot.seed, snapshot.path)
            best_scores[key] = max(best_scores.get(key, candidate.hns), candidate.hns)

    seed_paths = json_paths | local_paths.keys() | jobs_by_source.keys()
    represented = {(game, seed) for game, seed, _ in seed_paths}
    seed_paths.update((game, seed, None) for game, seed in entries.keys() - represented)
    selected = {(game, seed, path): hns for game, combo in combinations.items() if combo.passes(tolerance)
                for _, seed, path, hns, _ in combo.checkpoints}

    def seed_cells(key):
        game, seed, path = key
        entry = entries.get((game, seed))
        seed_status = "미등록" if entry is None else "등록" if entry.get("enabled", True) else "비활성"
        path_status = ("등록" if key in json_paths else "미등록") if path else None
        jobs = jobs_by_source.get(key, [])
        counts = Counter(SWEEP_STATES.get(job["status"], job["status"]) for job, _, _ in jobs)
        status = " · ".join(f"{state} {count}" if count > 1 else state for state, count in counts.items())
        branches = f"{sum(done for _, done, _ in jobs)}/{sum(total for _, _, total in jobs)}" if jobs else None
        local_status = None
        if path:
            if key in local_paths:
                conflicts = local_paths[key]["queue_owner_conflicts"]
                local_status = f"호환 · 큐 충돌 ({', '.join(conflicts)})" if conflicts else "재사용 가능"
            else:
                local_status = "호환성 미확인" if (ROOT / path).is_dir() else "없음"
        return (seed_status, path_status, status or "미등록", branches, local_status,
                " · ".join(job["id"] for job, _, _ in jobs) or None,
                path or ("경로 미확정" if jobs else None))

    common_headers = ("JSON 시드", "JSON 경로", "스윕 상태", "스윕 완료/전체", "로컬 warmup", "스윕 Job ID", "shared warmup 경로")
    common_widths = (14, 14, 21, 18, 27 if model == TITAN else 20, 39, 115)
    secured = make_sheet(workbook, "확보 조합", (
        "게임", "시드", "게임 조합 판정", "권장 시드 수", "조합 평균 HNS", "시드 HNS", *common_headers,
    ), (21, 14, 21, 15, 17, 15, *common_widths))
    extra = make_sheet(workbook, "조합 외 시드", (
        "게임", "시드", "게임 조합 판정", "경로 최고 HNS", *common_headers,
    ), (21, 14, 21, 17, *common_widths))
    verdicts = {game: combination_verdict(combo, tolerance) for game, combo in combinations.items()}
    for game, combo in combinations.items():
        if not combo.passes(tolerance):
            secured.append((game, None, verdicts[game], combo.required, combo.mean_hns))
            number_format(secured, secured.max_row, "E")
            continue
        for _, seed, path, hns, _ in sorted(combo.checkpoints, key=lambda row: row[1]):
            secured.append((game, seed, verdicts[game], combo.required, combo.mean_hns, hns,
                            *seed_cells((game, seed, path))))
            number_format(secured, secured.max_row, "E", "F")
    for key in sorted(seed_paths - selected.keys(), key=lambda row: (row[0], row[1], row[2] or "")):
        game, seed, _ = key
        extra.append((game, seed, verdicts[game], best_scores.get(key), *seed_cells(key)))
        number_format(extra, extra.max_row, "D")
    for sheet in (secured, extra):
        sheet.auto_filter.ref = f"A1:{get_column_letter(sheet.max_column)}{sheet.max_row}"

    sources = workbook["기준"]
    sources.append(("JSON 등록", f"{SEED_DIR.relative_to(ROOT)}/type_{model}.json의 시드와 해당 경로를 각각 확인합니다."))
    sources.append(("조합 외 시드", "충족 조합에 쓰인 경로를 제외한 로컬 호환 경로, JSON 항목, 스윕 큐 작업을 표시합니다."))
    sources.append(("스윕 상태", "로컬 SQLite의 해시·타겟 스윕 작업을 게임·시드·경로로 대조합니다. 경로 미확정 작업은 조합 외 시드에 표시합니다."))
    sources.append(("조합 시트 갱신", "두 시드 시트는 실행 시점의 판정을 사용합니다. 허용 오차를 바꿀 때는 --paper-tolerance로 다시 실행하세요."))


def screening_stage(job):
    if job.get("fill_result"):
        return {"accepted": "채택", "rejected": "탈락"}[job["fill_result"]]
    if job.get("fill_hns") is not None:
        return "보충 완료" if job.get("fill_reference") else "조합 대기"
    if "baseline" in job.get("completed_branches", ()):
        return "점수 기록 대기"
    if job.get("fill_reference"):
        return "기존 baseline 보충"
    return "baseline 평가" if job.get("warmup_source") or job.get("plan") else "신규 warmup 수집"


def screening_status(members, accepted, needed):
    stages = Counter()
    for job in members:
        scored = job.get("fill_hns") is not None
        if job.get("fill_result") or (job.get("fill_reference") and scored):
            continue
        stage = screening_stage(job)
        if not scored or job["status"] == "failed":
            stage += " " + SWEEP_STATES.get(job["status"], job["status"])
        stages[stage] += 1
    if not stages:
        return "채택 완료" if accepted == needed else "후보 부족"
    return " · ".join(f"{stage} {n}건" for stage, n in stages.items())


def add_screening(workbook, model, required, selections, jobs, baselines=(), references=DEFAULT_REFERENCES):
    """Report the queue's frozen scores, including backfills and removed candidates."""
    summary = make_sheet(workbook, "5시드 선별", (
        "게임", "GPU", "등록/목표", "진행 상황", "신규 평가/필요", "채택", "탈락", "기존 평균 HNS",
        "개별 하한 HNS", "신규 평균 HNS", "5시드 평균 HNS", "등록 시드", "선별 그룹",
    ), (21, 15, 14, 43, 18, 9, 9, 18, 18, 18, 19, 54, 38))
    detail = make_sheet(workbook, "5시드 상세", (
        "게임", "GPU", "시드", "구분", "단계 · 판정", "큐 상태", "Baseline HNS", "환산 원점수",
        "기존 평균 대비", "JSON 경로", "warmup 경로", "큐 Job ID", "선별 그룹",
    ), (21, 15, 14, 15, 24, 13, 18, 16, 18, 14, 115, 38, 38))
    registered = defaultdict(dict)
    for entry in selections.values():
        if entry["gpu_type"] == model and entry.get("enabled", True) and entry.get("warmups"):
            registered[entry["game"]][entry["seed"]] = entry["warmups"]
    groups = defaultdict(dict)
    for job in jobs:
        groups[job["game"]].setdefault(job["seed_fill"]["group"], []).append(job)
    overrides = screening_overrides(selections)
    replacements = defaultdict(dict)
    for run in baselines:
        key = (model, run["game"], run["seed"], run["warmup_source"])
        if key in overrides:
            replacements[run["game"]][run["seed"]] = run

    for game in required:
        paths = registered[game]
        count = f"{len(paths)}/{FIVE_SEED_TARGET}"
        seeds = ", ".join(map(str, sorted(paths)))
        if not groups[game]:
            state = "등록 완료" if len(paths) == FIVE_SEED_TARGET else "선별 기록 없음"
            summary.append((game, model, count, state, None, None, None, None, None, None, None, seeds))
        for identity, members in groups[game].items():
            group = members[0]["seed_fill"]
            random, human, *_ = group["reference"]
            backfills = {job["fill_reference"]: job for job in members if job.get("fill_reference")}
            candidates = [job for job in members if not job.get("fill_reference")]
            current = [job for job in candidates if job.get("fill_result") != "rejected"]
            originals = []
            for item in group["originals"]:
                job = backfills.get(item["source"], {})
                hns = item["hns"] if item["hns"] is not None else job.get("fill_hns")
                originals.append((item["seed"], item["source"], hns, job))
            old = [hns for _, _, hns, _ in originals if hns is not None]
            mean = fmean(old) if old and len(old) == len(originals) else None
            floor = individual_minimum(mean, group["recommended"]) if mean is not None else None
            needed = FIVE_SEED_TARGET - len(originals)
            scores = [job["fill_hns"] for job in current if job.get("fill_hns") is not None]
            accepted = sum(job.get("fill_result") == "accepted" for job in current)
            rejected = len(candidates) - len(current)
            new_mean = fmean(scores) if scores and len(scores) == needed else None
            final_mean = fmean(old + scores) if mean is not None and accepted == needed and new_mean is not None else None
            state = screening_status(members, accepted, needed)
            if replacements[game]:
                state += f" · 예외 등록 {len(replacements[game])}건"
            summary.append((game, model, count, state, f"{len(scores)}/{needed}", accepted, rejected,
                            mean, floor, new_mean, final_mean, seeds, identity))
            number_format(summary, summary.max_row, "H", "I", "J", "K")

            rows = originals + [(j["seed"], j.get("warmup_source"), j.get("fill_hns"), j) for j in candidates]
            for seed, source, hns, job in rows:
                role = "기존" if not job else "기존 보충" if job.get("fill_reference") else "신규"
                stage = screening_stage(job) if job else "기준 확정" if hns is not None else "기준 미확정"
                raw = random + hns * (human - random) if hns is not None else None
                delta = hns - mean if hns is not None and mean is not None else None
                registration = "등록" if source in paths.get(seed, ()) else "미등록"
                detail.append((game, model, seed, role, stage, SWEEP_STATES.get(job.get("status")), hns, raw,
                               delta, registration, source, job.get("id"), identity))
                number_format(detail, detail.max_row, "G", "H", "I")
        # Keep independent reruns separate from the original screening decisions.
        for seed, run in replacements[game].items():
            raw = run["final_score"]
            hns = references[game].normalize(raw)
            detail.append((game, model, seed, "재평가", "예외 등록", "완료", hns, raw, None, "등록",
                           run["warmup_source"], run["run_id"], None))
            number_format(detail, detail.max_row, "G", "H", "I")

    sources = workbook["기준"]
    sources.append(("5시드 선별", "등록 수는 활성 JSON 경로가 있는 시드 수입니다. 신규 평가 수와 평균에서 탈락 후보는 제외하며, 5시드 평균은 채택 완료 후 표시합니다."))
    sources.append(("선별 점수", "기존 점수와 보충·신규 평가 HNS는 큐에 저장된 선별 기준을 사용합니다. 원점수는 그룹의 Random·Human 값으로 역산합니다."))
    sources.append(("채택 기준", "신규 평균이 기존 평균 이상이거나 모든 신규 점수가 개별 하한 이상이면 채택합니다. 탈락 이력은 로컬 파일 정리 후에도 5시드 상세에 남습니다."))
    sources.append(("선별 중인 warmup", "신규 후보는 채택 후에만 기존 권장 시드 조합과 재사용 가능 목록에 포함합니다."))
    return summary


def report_path(model):
    return ROOT / "results" / f"shared_warmup_selection_{model.lower()}_check.xlsx"


def import_model_rows(target, source, model, columns):
    """Only the named GPU's own rows are authoritative, even after repeated Git exchanges."""
    if target.title not in source:
        return 0
    rows = source[target.title].iter_rows(values_only=True)
    if next(rows, None) != tuple(cell.value for cell in target[1]):
        raise ValueError(f"Unexpected headers in {target.title}")
    owned = [row for row in rows if str(row[1]) == model]
    for row in owned:
        target.append(row)
        number_format(target, target.max_row, *columns)
    return len(owned)


def append_combinations(sheet, model, source):
    allowed, combinations = read_warmup_combinations(source, gpu_type=model, include_partial=True)
    for game, combo in combinations.items():
        verdict = combination_verdict(combo, allowed)
        if combo.checkpoints and not combo.has_required_seeds:
            verdict = "권장 시드 수 미달"
        seeds = ", ".join(str(seed) for seed in sorted(row[1] for row in combo.checkpoints))
        sheet.append((game, model, combo.required, len(combo.checkpoints), combo.mean_hns,
                      combo.paper_hns, combo.reproduced_hns, verdict, seeds))
        number_format(sheet, sheet.max_row, "E", "F", "G")


def merge_gpu_results(workbook, model):
    summary, detail, progress = (workbook[name] for name in ("5시드 선별", "5시드 상세", "시드별 진행"))
    comparisons = make_sheet(workbook, "전체 GPU 조합", (
        "게임", "GPU", "권장 시드 수", "사용 시드 수", "조합 평균 HNS", "논문 HNS", "STORM 재현 HNS", "판정", "선택 시드",
    ), (21, 15, 16, 16, 18, 16, 19, 23, 48))
    append_combinations(comparisons, model, workbook)
    sources = workbook["기준"]
    sources.append(("GPU 통합", f"{model}은 로컬에서 갱신했습니다. 앞 네 시트에는 다른 GPU의 전용 파일에서 읽은 해당 GPU 행도 포함합니다."))
    sources.append(("기존 양식", "5시드 시트가 없는 파일에서는 시드별 진행과 기존 권장 시드 조합만 가져옵니다."))
    for other in DEFAULT_MODELS:
        if other == model:
            continue
        path = report_path(other)
        if not path.is_file():
            sources.append((other, f"{path.name} · 파일 없음"))
            continue
        try:
            with closing(load_workbook(path, read_only=True, data_only=True)) as source:
                counts = []
                for sheet, columns in ((summary, "HIJK"), (detail, "GHI"), (progress, "FGHI")):
                    try:
                        n = import_model_rows(sheet, source, other, columns)
                    except ValueError as error:
                        print(f"Skipped {path.name}: {error}", file=sys.stderr)
                        counts.append(f"{sheet.title} 양식 오류")
                    else:
                        counts.append(f"{sheet.title} {n}행" if sheet.title in source else f"{sheet.title} 없음")
                try:
                    append_combinations(comparisons, other, source)
                except (KeyError, TypeError, ValueError) as error:
                    counts.append("조합 읽기 실패")
                    print(f"Skipped combinations from {path.name}: {error}", file=sys.stderr)
                info = " · ".join(counts)
                sources.append((other, f"{path.name} · {source.properties.modified} UTC · {info}"))
                print(f"[{other}] {path.name} · {info}")
        except (BadZipFile, OSError, ValueError, KeyError, ParseError) as error:
            sources.append((other, f"{path.name} · 읽기 실패"))
            print(f"Skipped {path.name}: {error}", file=sys.stderr)

    for index, (sheet, state_column) in enumerate(((summary, 4), (detail, 5), (progress, 4), (comparisons, 8))):
        sheet.auto_filter.ref = sheet.dimensions
        sheet.freeze_panes = "D2"
        workbook.move_sheet(sheet, offset=index - workbook.index(sheet))
        for row in sheet.iter_rows(min_row=2):
            state = str(row[state_column - 1].value)
            if sheet is summary:
                row[3].alignment = Alignment(wrap_text=True, vertical="center")
            if "실패" in state or state in ("탈락", "failed") or (sheet is detail and row[5].value == "실패"):
                color = "FCE3E3"
            elif state in ("채택 완료", "채택", "등록 완료"):
                color = "DCEFE2"
            else:
                color = "F0F5F9" if row[0].row % 2 == 0 else "FFFFFF"
            for cell in row:
                cell.fill = PatternFill("solid", fgColor=color)
    workbook.active = summary


def screening_blocks(job, key, overrides):
    """Check a screening job for the same GPU/game/seed against an exact snapshot."""
    if job.get("fill_reference") or job.get("fill_result") == "accepted":
        return False
    rejected = path_key(job.get("warmup_source"), "ckpt")
    return not (job.get("fill_result") == "rejected" and rejected and rejected != key[3]
                and key in overrides)


def export(args):
    model = args.gpu_type
    required = required_seeds(args.allocation, model)
    references = DEFAULT_REFERENCES if args.reference is None else paper_references(args.reference)
    references = {game: references[game] for game in required}
    selections = read_seed_files()
    reports, _, old = read_reports(args.reports_dir, pattern=f"{model}/*/report.json", allow_empty=True)
    archived_warmups = set()
    if model == TITAN:
        machine = socket.gethostname()
        reports = [(path, report) for path, report in reports
                   if report["gpu_type"] == model and report["machine"] == machine]
        archived_warmups = {warmup_identity(row) for _, report in reports for row in report["warmups"]
                            if row["gpu_type"] == model and row["machine"] == machine
                            and row["warmup_target_step"] == TARGET_STEP}
        old = [row for row in old if warmup_identity(row) in archived_warmups and row["machine"] == machine
               and (not row.get("run_gpu") or gpu_type(row["run_gpu"]) == model)]
    jobs = local_jobs(model, required)
    screening = [job for job in jobs if job.get("seed_fill")]
    # The queue reserves provisional collectors until the whole group is accepted.
    overrides = screening_overrides(selections)
    by_seed = defaultdict(list)
    for job in screening:
        by_seed[job["game"], job["seed"]].append(job)
    snapshots = local_warmups(model, required, selections, archived_warmups=archived_warmups)
    snapshots = {path: row for path, row in snapshots.items()
                 if not any(screening_blocks(job, (model, row["game"], row["seed"], path), overrides)
                            for job in by_seed[row["game"], row["seed"]])}
    available_seeds = defaultdict(set)
    for row in snapshots.values():
        available_seeds[row["game"]].add(row["seed"])
    available = {game: len(seeds) for game, seeds in available_seeds.items()}

    historical = [{**row, "warmup_source": source} for row in old
                  if row["state"] == "finished" and row["gpu_type"] == model
                  and (source := matched_source(row, snapshots))
                  and row["warmup_saved_step"] == snapshots[source]["warmup_saved_step"]]
    baselines, sweeps, progress, activity, sweep_jobs = queue_scores(jobs, references, snapshots)
    runs = historical + baselines + sweeps
    notes = owner_notes({Snapshot.from_row(row) for row in runs})
    for snapshot in notes:
        if conflicts := snapshots[snapshot.path]["queue_owner_conflicts"]:
            notes[snapshot] = f"큐 소유권 충돌 · {', '.join(conflicts)}"
    pools = candidate_pools(runs, references, notes, args.strict_100k, all_methods=True)
    allocation = WarmupAllocation(args.allocation, required, available, model, activity)
    workbook = build_workbook(references, pools, reports, args, progress=progress, allocation=allocation)
    allowed, combinations = read_warmup_combinations(workbook, gpu_type=model)
    add_seed_coverage(workbook, combinations, allowed, model, selections, snapshots, sweep_jobs, pools)
    summary = add_screening(workbook, model, required, selections, screening, baselines, references)
    sources = workbook["기준"]
    if model == TITAN:
        sources.append(("Titan 로컬 출처", "같은 호스트의 평가 아카이브와 경로·게임·시드·저장 스텝이 일치하는 로컬 체크포인트를 포함합니다."))
        sources.append(("큐 소유권 충돌", "충돌 시드의 기존 평가는 성능 판정에 포함됩니다. 해당 시드는 현재 배정으로 Titan 큐에 등록할 수 없습니다."))
    if not (ROOT / "training_queue/queue.sqlite3").is_file():
        sources.append(("로컬 큐", "queue.sqlite3가 없어 평가 아카이브와 로컬 체크포인트를 사용했습니다."))
    merge_gpu_results(workbook, model)
    save_workbook(workbook, args.output)
    passed = sum(combination.passes(allowed) for combination in combinations.values())
    for game, gpu, count, state, _, accepted, rejected in summary.iter_rows(min_row=2, max_col=7, values_only=True):
        if gpu != model:
            continue
        decisions = f" · 채택 {accepted} · 탈락 {rejected}" if accepted is not None else ""
        print(f"[{model}] {game}  등록 {count} · {state}{decisions}")
    print(f"{model}: {passed}/{len(required)} games meet the original allocation and HNS criteria.")
    print(f"{len(baselines)} local baseline evaluations, {len(sweeps)} local sweep stages, "
          f"{len(historical)} matching archived runs → {args.output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-type", type=gpu_type, help="A6000, 3090 or titan (default: detect local GPU models)")
    parser.add_argument("--allocation", type=Path, default=ALLOCATION)
    parser.add_argument("--reference", type=Path, help="Override the built-in Atari 100k scores with an XLSX workbook")
    latest = ROOT / "training_queue/warmup_scores_post_prune_v2"
    parser.add_argument("--reports-dir", type=Path)
    parser.add_argument("--paper-tolerance", type=tolerance, default=0.05)
    parser.add_argument("--strict-100k", action="store_true", help="Require a recorded 100k checkpoint for archived scores")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    protected_paths = {TEMPLATE.resolve(), args.allocation.resolve()}
    if args.reference is not None:
        protected_paths.add(args.reference.resolve())
    try:
        models = [args.gpu_type] if args.gpu_type else detect_models()
        if args.output and len(models) > 1:
            parser.error("Specify --gpu-type when using --output on a multi-model host")
        for model in models:
            reports = args.reports_dir
            if reports is None:
                reports = latest if any((latest / model).glob("*/report.json")) else ROOT / "training_queue/warmup_scores"
            output = args.output or report_path(model)
            if output.suffix.lower() != ".xlsx" or output.resolve() in protected_paths:
                parser.error("Choose a separate .xlsx output path")
            if any(output.resolve() == report_path(other).resolve() for other in DEFAULT_MODELS if other != model):
                parser.error("Choose an output path that does not overwrite another GPU's report")
            options = copy(args)
            options.gpu_type, options.reports_dir, options.output = model, reports, output
            export(options)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        parser.exit(1, f"Cannot create integrated warmup workbook: {error}\n")


if __name__ == "__main__":
    main()
