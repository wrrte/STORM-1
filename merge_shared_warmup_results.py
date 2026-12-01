"""Merge the latest A6000, 3090 and TITAN RTX warmup workbooks and report HNS."""

import argparse
from contextlib import closing
from datetime import timezone
from pathlib import Path
from statistics import fmean, median
from zipfile import BadZipFile
from zoneinfo import ZoneInfo

from openpyxl import Workbook, load_workbook

from check_shared_warmup_results import combination_verdict
from queue_train import ROOT
from select_shared_warmups import make_sheet, number_format, read_warmup_combinations, save_workbook
from warmup_registry import DEFAULT_MODELS


RESULTS = ROOT / "results"
OUTPUT = RESULTS / "shared_warmup_selection_all_check.xlsx"


def source_results(path, model):
    with closing(load_workbook(path, read_only=True, data_only=True)) as workbook:
        tolerance, combinations = read_warmup_combinations(workbook, gpu_type=model, include_partial=True)
        conditions = dict(workbook["기준"].iter_rows(max_col=2, values_only=True))["평가 조건"]
        created = workbook.properties.created
    if not isinstance(conditions, str) or not conditions:
        raise ValueError("Missing evaluation conditions")
    if created is not None:
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        created = created.astimezone(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d %H:%M:%S")
    return tolerance, combinations, conditions, created


def append_summary(sheet, model, game_count, scores):
    mean_score = fmean(scores) if scores else None
    median_score = median(scores) if scores else None
    sheet.append((model, game_count, len(scores), mean_score, median_score))
    number_format(sheet, sheet.max_row, "D", "E")


def merge(output=OUTPUT, *, results_dir=RESULTS):
    inputs = {model: results_dir / f"shared_warmup_selection_{model.lower()}_check.xlsx" for model in DEFAULT_MODELS}
    missing = [str(path) for path in inputs.values() if not path.is_file()]
    if missing:
        raise ValueError(f"Missing input workbooks: {', '.join(missing)}")
    if output.suffix.lower() != ".xlsx" or output.resolve() in {path.resolve() for path in inputs.values()}:
        raise ValueError("Choose a separate .xlsx output path")

    workbook = Workbook()
    workbook.remove(workbook.active)
    summary = make_sheet(workbook, "HNS 요약", (
        "GPU", "배정 게임 수", "집계 게임 수", "Mean HNS", "Median HNS",
    ), (17, 16, 16, 18, 18))
    games = make_sheet(workbook, "게임별 조합", (
        "GPU", "게임", "권장 시드 수", "사용 시드 수", "조합 평균 HNS", "논문 HNS", "STORM 재현 HNS", "판정", "선택 시드",
    ), (16, 22, 16, 16, 19, 15, 19, 23, 48))
    seeds = make_sheet(workbook, "선택 시드", (
        "GPU", "게임", "시드", "HNS", "실제 run 설정", "체크포인트",
    ), (16, 22, 14, 15, 43, 112))
    sources = make_sheet(workbook, "원본 파일", (
        "GPU", "파일명", "생성 시각 (KST)", "논문 하방 허용 오차",
    ), (16, 57, 23, 24))
    model_scores, evaluation_conditions, assigned_games = {}, set(), set()
    for model, path in inputs.items():
        try:
            tolerance, combinations, conditions, created = source_results(path, model)
        except (BadZipFile, KeyError, OSError, TypeError, ValueError) as error:
            raise ValueError(f"{path.name}: {error}") from error
        overlapping = assigned_games.intersection(combinations)
        if overlapping:
            raise ValueError(f"{path.name}: games appear under multiple GPUs: {', '.join(sorted(overlapping))}")
        assigned_games.update(combinations)
        evaluation_conditions.add(conditions)
        sources.append((model, path.name, created, tolerance))
        number_format(sources, sources.max_row, "D")

        scores = []
        for game, combo in combinations.items():
            checkpoints = sorted(combo.checkpoints, key=lambda row: row[1])
            verdict = combination_verdict(combo, tolerance)
            if combo.has_required_seeds:
                scores.append(combo.mean_hns)
            elif checkpoints:
                verdict = "권장 시드 수 미달"
            games.append((model, game, combo.required, len(checkpoints), combo.mean_hns,
                          combo.paper_hns, combo.reproduced_hns, verdict,
                          ", ".join(str(seed) for _, seed, _, _, _ in checkpoints) or None))
            number_format(games, games.max_row, "E", "F", "G")
            for _, seed, checkpoint, hns, method in checkpoints:
                seeds.append((model, game, seed, hns, method, checkpoint))
                number_format(seeds, seeds.max_row, "D")
        model_scores[model] = len(combinations), scores

    if len(evaluation_conditions) != 1:
        raise ValueError("The three input workbooks must use the same evaluation conditions")
    all_scores = [score for _, scores in model_scores.values() for score in scores]
    append_summary(summary, "전체", len(assigned_games), all_scores)
    for model, (game_count, scores) in model_scores.items():
        append_summary(summary, model, game_count, scores)
    last_summary_row = summary.max_row
    for sheet in (games, seeds):
        sheet.auto_filter.ref = sheet.dimensions
    summary.merge_cells("A7:E7")
    summary["A7"] = "권장 시드 수를 채운 게임의 조합 평균 HNS를 게임당 하나씩 집계합니다."
    sources.merge_cells("A6:D6")
    sources["A6"] = next(iter(evaluation_conditions))
    save_workbook(workbook, output)

    for model, assigned, covered, mean, middle in summary.iter_rows(
        min_row=2, max_row=last_summary_row, values_only=True
    ):
        scores = f"Mean HNS {mean:.4f} · Median HNS {middle:.4f}" if covered else "HNS 집계 자료 부족"
        print(f"{model} | {covered}/{assigned}게임 · {scores}")
    print(f"Excel: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    try:
        merge(args.output)
    except (BadZipFile, KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"Cannot merge warmup workbooks: {error}\n")


if __name__ == "__main__":
    main()
