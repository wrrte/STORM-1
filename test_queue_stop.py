"""Exercise GPU worker stop and sweep handoff using a temporary queue."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest

from queue_train import ROOT, TrainingQueue, WorkerControl


class QueueStopTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.queue = TrainingQueue(self.root / "training_queue")

    def test_stop_request_is_scoped_to_an_active_worker(self):
        control = WorkerControl(self.queue.directory, "gpu")
        with self.assertRaisesRegex(ValueError, "No active"):
            control.request_stop()
        with control.worker():
            control.request_stop()
            with control.allow_start() as allowed:
                self.assertFalse(allowed)
        with control.worker():
            with control.allow_start() as allowed:
                self.assertTrue(allowed)

    def wait_for_file(self, path, worker):
        deadline = time.monotonic() + 10
        while not path.exists():
            if worker.poll() is not None:
                self.fail(worker.communicate()[0])
            if time.monotonic() >= deadline:
                self.fail(f"Timed out waiting for {path.name}")
            time.sleep(0.05)

    @staticmethod
    def finish_worker(worker):
        if worker.poll() is None:
            worker.terminate()
        worker.communicate(timeout=10)

    def test_stop_finishes_only_active_branch_and_another_worker_takes_the_rest(self):
        for name in ("3_train.sh", "4_train.sh", "queue_train.sh", "queue_train.py",
                     "queue_job.py", "queue_checkpoint.py", "warmup_catalog.py", "stop.py"):
            shutil.copyfile(ROOT / name, self.root / name)
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        (bin_dir / "python").symlink_to(sys.executable)
        nvidia_smi = bin_dir / "nvidia-smi"
        nvidia_smi.write_text('#!/bin/bash\nprintf "NVIDIA RTX A6000, GPU-test-%s\\n" "$4"\n')
        nvidia_smi.chmod(0o755)
        env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "PYTHONDONTWRITEBYTECODE": "1"}
        trainer = self.root / "fake_train.py"
        trainer.write_text("""\
import os
from pathlib import Path
import sys
import time
from queue_checkpoint import stage_complete
from queue_job import stage_run_name

name = sys.argv[sys.argv.index("-n") + 1]
marker = Path(f"{name}.starting")
marker.write_text(os.environ["CUDA_VISIBLE_DEVICES"])
marker.replace(f"{name}.started")
if name == "sweep-first":
    deadline = time.monotonic() + 15
    while not Path("finish-first").is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError("First stage was not released")
        time.sleep(0.05)
stage_complete(stage_run_name(sys.argv))
""")
        sweep_plan = {stage: [sys.executable, str(trainer), "-n", f"sweep-{stage}"]
                      for stage in ("finished", "first", "remaining")}
        sweep, queued = self.queue.enqueue_jobs([
            dict(game="Pong", seed=42, priority=15, plan=sweep_plan, completed_branches=["finished"]),
            dict(game="Pong", seed=43, plan={"only": [sys.executable, str(trainer), "-n", "queued"]}),
        ], "A6000")[0]
        worker = subprocess.Popen(["bash", "3_train.sh"], cwd=self.root, env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.addCleanup(self.finish_worker, worker)
        first = self.root / "sweep-first.started"
        self.wait_for_file(first, worker)
        self.assertEqual(first.read_text(), "GPU-test-3")
        for _ in range(2):
            stop = subprocess.run([sys.executable, "stop.py", "--3"], cwd=self.root, env=env,
                                  capture_output=True, text=True, timeout=10)
            self.assertEqual(stop.returncode, 0, stop.stderr)
        self.assertIsNone(worker.poll())
        self.assertEqual(self.queue.jobs()[0]["status"], "running")
        (self.root / "finish-first").touch()
        output, _ = worker.communicate(timeout=10)
        self.assertEqual(worker.returncode, 0, output)
        remaining, untouched = self.queue.jobs()
        self.assertEqual((remaining["id"], remaining["status"], remaining["worker"], remaining["priority"]),
                         (sweep["id"], "pending", None, 15))
        self.assertEqual(remaining["plan"], sweep_plan)
        self.assertEqual(remaining["completed_branches"], ["finished", "first"])
        self.assertEqual((untouched["id"], untouched["status"], untouched["attempts"]),
                         (queued["id"], "pending", 0))
        self.assertFalse((self.root / "sweep-remaining.started").exists())

        for gpu, option in [(4, ["--max-jobs", "1"]), (3, ["--once"])]:
            completed = subprocess.run(["bash", f"{gpu}_train.sh", *option], cwd=self.root, env=env,
                                       capture_output=True, text=True, timeout=10)
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertEqual((self.root / "sweep-remaining.started").read_text(), "GPU-test-4")
        self.assertEqual((self.root / "queued.started").read_text(), "GPU-test-3")
        self.assertEqual(first.read_text(), "GPU-test-3")
        self.assertFalse((self.root / "sweep-finished.started").exists())
        self.assertEqual([job["status"] for job in self.queue.jobs(statuses=None)], ["completed", "completed"])


if __name__ == "__main__":
    unittest.main()
