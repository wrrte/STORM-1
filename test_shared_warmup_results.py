"""Exercise five-seed reporting without touching worker queues or checkpoints."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from openpyxl import Workbook, load_workbook

import check_shared_warmup_results as report
from enqueue_flash import queue_history
from enqueue_five_seeds import enqueue_groups
from queue_train import TrainingQueue, screening_overrides


def group(model, game, scores):
    return dict(group=f"group-{game}", gpu_type=model, game=game, recommended=len(scores),
                reference=[10, 110, 50], originals=[
                    dict(seed=i, source=f"ckpt/{game}-{i}", hns=score) for i, score in enumerate(scores)])


class ScreeningReportTests(unittest.TestCase):
    def test_override_only_releases_registered_replacement_after_rejection(self):
        entry = dict(gpu_type="3090", game="Kangaroo", seed=2000217, enabled=True,
                     warmups=["ckpt/new"], screening_override="ckpt/new")
        key = ("3090", "Kangaroo", 2000217, "ckpt/new")
        other = (*key[:3], "ckpt/other")
        job = dict(entry, seed_fill=group("3090", "Kangaroo", [1]*4), id="old",
                   warmup_source="ckpt/old", fill_result="rejected", status="completed", fill_hns=0.5)
        registry = {"seed": entry}
        allowed = screening_overrides(registry)
        self.assertEqual(queue_history([job], {key, other}, allowed)[-1], {other})
        self.assertEqual(queue_history([job], {key})[-1], {key})
        for blocked in (dict(job, fill_result=None), dict(job, warmup_source="ckpt/new")):
            self.assertEqual(queue_history([blocked], {key}, allowed)[-1], {key})
        self.assertFalse(screening_overrides({"seed": dict(entry, enabled=False)}))
        self.assertFalse(screening_overrides({"seed": dict(entry, warmups=["ckpt/other"])}))
        workbook = Workbook()
        workbook.active.title = "기준"
        run = dict(game="Kangaroo", seed=2000217, warmup_source="ckpt/new",
                   run_id="new", final_score=4260)
        report.add_screening(workbook, "3090", ["Kangaroo"], registry, [job], [run])
        old, new = list(workbook["5시드 상세"].values)[-2:]
        self.assertEqual((old[4], old[9], old[10]), ("탈락", "미등록", "ckpt/old"))
        self.assertEqual((new[4], new[7], new[10]), ("예외 등록", 4260, "ckpt/new"))

    def test_backfill_rejection_and_replacement(self):
        info = group("3090", "Alien", [0.4, None])
        jobs = [dict(id=str(seed), seed=seed, seed_fill=info, game="Alien", status="completed",
                     warmup_source=f"ckpt/Alien-{seed}", fill_hns=score)
                for seed, score in enumerate([0, -2, 0.1, 0.2, 0.3], 1)]
        jobs[0]["fill_reference"] = "ckpt/Alien-1"
        jobs[1]["fill_result"] = "rejected"
        registry = {i: dict(game="Alien", gpu_type="3090", seed=i, warmups=[f"ckpt/Alien-{i}"])
                    for i in (0, 1, 3, 4, 5)}
        workbook = Workbook()
        workbook.active.title = "기준"
        for job in jobs[2:]:
            job["fill_result"] = "accepted"
        summary = report.add_screening(workbook, "3090", ["Alien"], registry, jobs)
        row = list(summary.values)[1]
        self.assertEqual(row[2:7], ("5/5", "채택 완료", "3/3", 3, 1))
        for value, expected in zip(row[7:11], (0.2, 0.1, 0.2, 0.2), strict=True):
            self.assertAlmostEqual(value, expected)
        details = list(workbook["5시드 상세"].values)[1:]
        self.assertEqual(len(details), 6)
        self.assertEqual(details[1][3:7], ("기존 보충", "보충 완료", "완료", 0))
        self.assertEqual(details[2][4:8], ("탈락", "완료", -2, -190))
        self.assertEqual(details[2][9], "미등록")

    def test_repeated_exchange_imports_each_models_own_rows_once(self):
        groups = [group("3090", "Alien", [0.1, None]), group("A6000", "Pong", [1] * 4),
                  group("TITAN_RTX", "Gopher", [2] * 4)]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = TrainingQueue(root / "training_queue")
            (root / "config_files").mkdir(exist_ok=True)
            copyfile(report.ROOT / "config_files/STORM.yaml", root / "config_files/STORM.yaml")
            jobs = enqueue_groups(queue, groups, priority=10)
            queue.update_job(dict(jobs[-1], warmup_source="ckpt/Gopher-new"))
            queue.finish(jobs[-1]["id"], "failed", 1)
            models = [g["gpu_type"] for g in groups]
            with (patch.object(report, "ROOT", root), patch.object(report, "SEED_DIR", queue.seed_directory),
                  patch.object(report, "read_seed_files", return_value={}),
                  patch.object(report, "local_warmups", return_value={}),
                  patch.object(report, "detect_models", return_value=models), redirect_stdout(StringIO())):
                report.main([])
                # A6000 and TITAN have cached the old 3090 status. Refresh only
                # 3090, then rebuild TITAN twice from the same checked-out files.
                queue.update_job(dict(jobs[0], fill_hns=0.5))
                queue.finish(jobs[0]["id"], "completed", 0)
                before = queue.jobs(statuses=None)
                report.main(["--gpu-type", "3090"])
                report.main(["--gpu-type", "titan"])
                report.main(["--gpu-type", "titan"])
            self.assertEqual(queue.jobs(statuses=None), before)
            path = root / "results/shared_warmup_selection_titan_rtx_check.xlsx"
            workbook = load_workbook(path)
            self.assertEqual(workbook.active.title, "5시드 선별")
            self.assertIn("게임별 추천", workbook.sheetnames)
            self.assertEqual(workbook["5시드 선별"].max_row, 27)
            self.assertEqual(workbook["전체 GPU 조합"].max_row, 27)
            self.assertEqual(workbook["시드별 진행"].max_row, len(jobs) + 1)
            details = list(workbook["5시드 상세"].values)[1:]
            self.assertEqual(len(details), 15)
            for info in groups:
                model = info["gpu_type"]
                rows = [r for r in details if r[1] == model]
                self.assertEqual({r[:2] for r in rows}, {(info["game"], model)})
                self.assertEqual(len(rows), 5)
                row = next(r for r in workbook.active.values if r[0] == info["game"])
                self.assertIsNone(row[10])
                if model == "3090":
                    self.assertAlmostEqual(row[7], 0.3)
                    self.assertEqual(rows[1][4:7], ("보충 완료", "완료", 0.5))
                elif model == "A6000":
                    self.assertEqual(row[8], 1)
                    self.assertIn("신규 warmup 수집 대기", row[3])
                else:
                    self.assertIn("baseline 평가 실패", row[3])
            workbook.close()

    def test_explicit_gpu_overrides_detection(self):
        with patch.object(report, "detect_models") as detect, patch.object(report, "export") as export:
            report.main(["--gpu-type", "titan"])
            detect.assert_not_called()
            self.assertEqual(export.call_args.args[0].gpu_type, "TITAN_RTX")


if __name__ == "__main__":
    unittest.main()
