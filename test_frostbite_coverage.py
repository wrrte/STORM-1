"""Regression tests for the recorded batches and their queue integration."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from frostbite_coverage import CoverageRecorder, RAM_INFO_KEY, coverage_overrides, sampled_endpoint_ids
from frostbite_coverage_analysis import (
    CALIBRATION_VERSION, NO_UP, UNKNOWN, UP, Trace, analyze_batches, encode_trace, main,
    replay_outcomes, sha256, validate_calibration,
)
from queue_train import ROOT, TrainingQueue


class FrostbiteCoverageTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.options = dict(run_name="test_X", seed=42, context_length=8, batch_size=6, chunk_size=9)

    @staticmethod
    def record(recorder, step, ram=255, terminated=False, life_loss=False):
        recorder.record_transition(step, np.zeros((1, 4, 4, 3), dtype=np.uint8), {RAM_INFO_KEY: [ram]},
                                   [0], [0.0], [terminated], [False], {"life_loss": [life_loss]})

    def test_actual_batch_and_result_invariance(self):
        from frostbite_scatter_data import backfill_pairs

        recorder = CoverageRecorder(self.root, **self.options)
        for step in range(40):
            self.record(recorder, step, ram=0 if step >= 12 else 255, life_loss=(step == 23))
            ids = {10: [10, 9, 9, 8, 8, 7], 12: [10, 9, 9, 8, 8, 7],
                   39: [10, 10, 11, 19, 19, 33]}.get(step)
            if ids:
                replay = SimpleNamespace(last_pointer=step, length=step + 1, max_length=100)
                recorder.record_batch(replay, np.array(ids) - 7, np.zeros(6, dtype=int))
        recorder.flush()
        trace = Trace(self.root)
        self.assertEqual(np.flatnonzero(trace.anchor).tolist(), [10])
        self.assertFalse(trace.valid[24:31].any())
        outcomes, known_at = replay_outcomes(trace)
        self.assertEqual((outcomes[10], known_at[10]), (UP, 12))
        self.assertEqual((outcomes[19], known_at[19]), (NO_UP, 23))
        self.assertEqual(outcomes[33], UNKNOWN)
        thresholds = dict(q95=.9, q99=.9, q995=.9)
        features = np.ones((40, 1), dtype=np.float32)
        report = analyze_batches(trace, features, thresholds, 0, 40)
        totals = report["metrics"]["q99"]
        self.assertEqual(report["counts"]["anchor_updates"], 2)
        self.assertEqual(report["counts"]["anchor_slots"], 3)
        self.assertEqual(totals["anchors"], 2)
        self.assertEqual(totals["neighbors_per_anchor"], 1.0)
        self.assertEqual(totals["pairs_per_batch"], 2 / 3)
        self.assertEqual(totals["joint_update_rate"], 1 / 3)
        self.assertEqual(totals["joint_given_anchor_update_rate"], 1 / 2)
        legacy = dict(seed=42, imagination_batches=3, joint_batches=1, anchor_slot_rate=3 / 18,
                      neighbors_per_anchor=1.0, joint_given_anchor_update_rate=1 / 2)
        backfill_pairs(legacy, trace, 0, 40)
        self.assertEqual(legacy["total_pairs"], totals["neighbors"])
        self.assertEqual(legacy["pairs_per_batch"], totals["pairs_per_batch"])
        with self.assertRaisesRegex(ValueError, "exact pair count"):
            backfill_pairs(dict(legacy, neighbors_per_anchor=1.1), trace, 0, 40)
        no_anchors = dict(seed=42, imagination_batches=1, joint_batches=0, anchor_slot_rate=0,
                          neighbors_per_anchor=None, joint_given_anchor_update_rate=None)
        backfill_pairs(no_anchors, trace, 0, 11)
        self.assertEqual(no_anchors["pairs_per_batch"], 0)
        self.assertEqual(totals["contrasting_anchor_rate"], 1 / 2)
        self.assertGreater(report["overlap_allowed_q99"]["neighbors"], totals["neighbors"])
        for label in (UP, NO_UP, UNKNOWN):
            updated = analyze_batches(trace, features, thresholds, 0, 40,
                                      (np.full(40, label), np.zeros(40)))
            for field in ("neighbors_per_anchor", "pairs_per_batch", "joint_update_rate", "joint_given_anchor_update_rate"):
                self.assertEqual(updated["metrics"]["q99"][field], totals[field])

    def test_second_half_counts_batches_without_anchors_and_excludes_midpoint(self):
        recorder = CoverageRecorder(self.root, **self.options)
        for step in range(40):
            self.record(recorder, step, ram=0 if step >= 12 else 255)
            if step in (19, 20, 39):
                replay = SimpleNamespace(last_pointer=step, length=step + 1, max_length=100)
                ids = [19] * 6 if step == 20 else [10, 19] * 3
                recorder.record_batch(replay, np.array(ids) - 7, np.zeros(6, dtype=int))
        recorder.flush()
        trace = Trace(self.root)
        features = np.ones((40, 1), dtype=np.float32)
        features[19] = 0.8
        thresholds = {"0.8": 0.8, "0.9": 0.9}
        report = analyze_batches(trace, features, thresholds, 0, 40, scatter_only=True,
                                 pair_start=20, parallel_batches=4)
        self.assertEqual(report["metrics"]["0.8"]["pairs_per_batch"], 2 / 3)
        self.assertEqual(report["counts"]["pair_window_updates"], 2)
        self.assertEqual(report["metrics"]["0.8"]["window_pairs"], 1)
        self.assertEqual(report["metrics"]["0.9"]["window_pairs"], 0)

    def test_parallel_batches_match_serial_counts_and_rates_exactly(self):
        rng = np.random.default_rng(2027)
        recorder = CoverageRecorder(self.root, **{**self.options, "batch_size": 64, "chunk_size": 47})
        for step in range(310):
            self.record(recorder, step, ram=(step // 3) % 16, life_loss=step == 161)
            if step >= 32:
                replay = SimpleNamespace(last_pointer=step, length=step + 1, max_length=400)
                starts = rng.integers(0, step - 6, size=64)
                recorder.record_batch(replay, starts, np.zeros(64, dtype=int))
        recorder.flush()
        trace = Trace(self.root)
        features = rng.random((trace.steps, 1024), dtype=np.float32)
        features /= np.linalg.norm(features, axis=1, keepdims=True)
        thresholds = dict(q95=.74, q99=.76, q995=.78)
        serial = analyze_batches(trace, features, thresholds, 33, 306, parallel_batches=1)
        self.assertGreater(serial["counts"]["anchor_updates"], 200)
        for parallel_batches in (7, 100):
            with self.subTest(parallel_batches=parallel_batches):
                report = analyze_batches(trace, features, thresholds, 33, 306,
                                         parallel_batches=parallel_batches)
                self.assertEqual(report, serial)
        scatter = analyze_batches(trace, features, thresholds, 33, 306, parallel_batches=100,
                                  scatter_only=True)
        self.assertEqual(scatter["counts"], serial["counts"])
        for key, metrics in scatter["metrics"].items():
            for field, value in metrics.items():
                self.assertEqual(value, serial["metrics"][key][field])

    def test_ring_buffer_endpoint_is_resolved_when_sampled(self):
        replay = SimpleNamespace(last_pointer=2, length=10, max_length=10)
        ids, contiguous = sampled_endpoint_ids(replay, np.array([0, 3, 7]), np.zeros(3), 3, latest_id=42)
        self.assertEqual(ids.tolist(), [42, 35, 39])
        self.assertTrue(contiguous.all())
        ids, contiguous = sampled_endpoint_ids(replay, np.array([1, 2]), np.zeros(2), 3, latest_id=42)
        self.assertEqual(ids.tolist(), [33, 34])
        self.assertFalse(contiguous.any())

    def test_analysis_defaults_to_all_recorded_updates(self):
        recorder = CoverageRecorder(self.root, **self.options)
        for step in range(16):
            self.record(recorder, step)
            if step in (7, 15):
                replay = SimpleNamespace(last_pointer=step, length=step + 1, max_length=100)
                recorder.record_batch(replay, np.zeros(6, dtype=int), np.zeros(6, dtype=int))
        recorder.flush()

        reference = self.root / "reference"
        reference.touch()
        calibration = self.root / "calibration.json"
        calibration.write_text(json.dumps(dict(calibration_version=CALIBRATION_VERSION, pilot_seed=43,
                                               encoder_checkpoint=str(reference),
                                               encoder_config=str(reference), checkpoint_sha256=sha256(reference),
                                               config_sha256=sha256(reference), thresholds=dict(q99=.9))))
        output = self.root / "metrics.json"
        args = ["analyze", "--trace", str(self.root), "--calibration", str(calibration), "--output", str(output)]
        with patch("frostbite_coverage_analysis.encode_trace", return_value=np.ones((16, 1), dtype=np.float32)):
            for flags, expected in (([], (0, 16, 2)), (["--start-step", "8", "--end-step", "16"], (8, 16, 1))):
                main(args + flags)
                data = json.loads(output.read_text())
                self.assertEqual((data["start_step"], data["end_step"], data["counts"]["updates"]), expected)

    def test_reference_encoder_applies_the_checkpoint(self):
        import torch

        with patch("sub_models.world_models.WorldModel") as model, patch("utils.load_config"), \
                patch("torch.load") as load:
            state = {"storm_transformer.stem.0.weight": torch.zeros(1, 1028)}
            load.return_value = state
            model.return_value.stoch_flattened_dim = 1024
            encode_trace(SimpleNamespace(steps=0, parts=[]), "checkpoint", "config", "cpu", 16)
            model.return_value.load_state_dict.assert_called_once_with(state)
        with self.assertRaisesRegex(ValueError, "Recalibrate"):
            validate_calibration({"thresholds": {"q99": 1.0}})

    def test_scatter_collection_merges_seeds_from_separate_run_directories(self):
        from frostbite_scatter_data import collect

        def make_run(runs, name, seed, panel="shared-panel"):
            run = runs / name
            options = {**self.options, "run_name": name, "seed": seed}
            recorder = CoverageRecorder(run / "context_coverage", **options)
            for step in range(40):
                self.record(recorder, step, ram=0 if step >= 12 else 255)
            replay = SimpleNamespace(last_pointer=39, length=40, max_length=100)
            recorder.record_batch(replay, np.array([10, 10, 19, 19, 33, 33]) - 7, np.zeros(6, dtype=int))
            recorder.flush()
            evaluation = dict(run_name=name, seed=seed, env_name="ALE/Frostbite-v5", checkpoint_step=40,
                              sample_max_steps=40, episode_avg_return=float(seed), episode_returns=[float(seed)],
                              precision="bf16")
            (run / "final_evaluation.json").write_text(json.dumps(evaluation))
            alignment = run / "value_alignment" / "step_40"
            alignment.mkdir(parents=True)
            stats = dict(run_name=name, checkpoint_step=40,
                         metrics={"spearman": {"mean": 0.1, "n": 8}, "kendall": {"mean": 0.06, "n": 8}})
            (alignment / "statistics.json").write_text(json.dumps(stats))
            (alignment / "protocol.json").write_text(json.dumps(dict(checkpoint_step=40, data_sha256=panel, seed=2027)))

        first = self.root / "first" / "runs"
        second = self.root / "second" / "runs"
        make_run(first, "Frostbite-first_X", 41)
        make_run(first, "Frostbite-pilot_X", 1000074)
        make_run(second, "Frostbite-second_X", 42)
        reference = first.parent / "reference"
        reference.write_bytes(b"source reference")
        calibration = self.root / "coverage" / "calibration.json"
        output = self.root / "results" / "frostbite_scatter.json"
        args = SimpleNamespace(list=False, runs_dir=first, output=output, run=["41"], calibration=calibration,
                               pilot=None, encoder_checkpoint=reference, encoder_config=reference,
                               device="cpu", encoder_batch_size=16, parallel_batches=100,
                               start_step=None, end_step=None, alignment_step=None)
        features = np.ones((40, 1), dtype=np.float32)
        features[19] = 0.9
        with patch("frostbite_scatter_data.FINAL_STEP", 40), patch(
            "frostbite_scatter_data.encode_trace", return_value=features
        ) as encoder:
            with patch("frostbite_coverage_analysis.encode_trace",
                       return_value=np.full((40, 1), 0.8, dtype=np.float32)), patch(
                "frostbite_scatter_data.export_encoder",
                side_effect=lambda checkpoint, config, path: path.write_bytes(b"portable weights")
            ):
                collect(args)
            saved = json.loads(calibration.read_text())
            self.assertEqual(saved["pilot_seed"], 1000074)
            self.assertEqual(saved, json.loads(output.read_text())["calibration"])
            args.runs_dir, args.run = second, []
            args.calibration = second.parent / "coverage" / "calibration.json"
            args.encoder_checkpoint, args.encoder_config = None, None
            reference.unlink()
            remote = second.parent / "results" / output.name
            remote.parent.mkdir()
            remote.write_bytes(output.read_bytes())
            bundle = remote.with_suffix(".encoder.pt")
            args.output = remote
            with self.assertRaisesRegex(ValueError, "Pull .*encoder.pt"):
                collect(args)
            bundle.write_bytes(b"wrong weights")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                collect(args)
            self.assertEqual(remote.read_bytes(), output.read_bytes())
            bundle.write_bytes(output.with_suffix(".encoder.pt").read_bytes())
            collect(args)
            self.assertEqual(encoder.call_args.args[1:3], (bundle, None))
            combined = remote.read_bytes()
            collect(args)
            self.assertEqual(remote.read_bytes(), combined)
            self.assertEqual(encoder.call_count, 2)

            runs = json.loads(combined)["runs"]
            self.assertEqual([row["seed"] for row in runs], [41, 42])
            self.assertEqual([row["evaluation_return"] for row in runs], [41.0, 42.0])
            self.assertEqual([row["alignment_spearman"] for row in runs], [0.1, 0.1])
            self.assertEqual([row["alignment_kendall"] for row in runs], [0.06, 0.06])
            self.assertEqual([row["joint_update_rate"] for row in runs], [1.0, 1.0])
            self.assertEqual([row["total_pairs"] for row in runs], [2, 2])
            self.assertEqual([row["pairs_per_batch"] for row in runs], [2.0, 2.0])
            for row in runs:
                self.assertEqual(set(row["threshold_metrics"]), {"0.8", "0.85", "0.9", "0.95"})
                self.assertEqual(row["second_half"], dict(imagination_batches=1, total_pairs=2, pairs_per_batch=2))
                self.assertEqual(row["threshold_metrics"]["0.95"]["second_half"]["pairs_per_batch"], 1)

            # An existing cutoff only needs batches after the midpoint.
            legacy = json.loads(combined)
            del legacy["runs"][1]["threshold_metrics"]["0.8"]["second_half"]
            remote.write_text(json.dumps(legacy))
            with patch("frostbite_scatter_data.analyze_batches", wraps=analyze_batches) as analyze:
                collect(args)
                self.assertEqual(analyze.call_args.args[2:5], ({"0.8": 0.8}, 20, 40))
            self.assertEqual(json.loads(remote.read_text()), json.loads(combined))

            # A partially collected seed only needs the missing cutoffs in one pass.
            partial = json.loads(combined)
            for cutoff in ("0.85", "0.95"):
                del partial["runs"][1]["threshold_metrics"][cutoff]
            remote.write_text(json.dumps(partial))
            with patch("frostbite_scatter_data.analyze_batches", wraps=analyze_batches) as analyze:
                collect(args)
                analyze.assert_called_once()
                self.assertEqual(analyze.call_args.args[2], {"0.85": 0.85, "0.95": 0.95})
                collect(args)
                analyze.assert_called_once()
            self.assertEqual(json.loads(remote.read_text()), json.loads(combined))
            self.assertEqual(encoder.call_count, 4)
            encoder.reset_mock()

            # Upgrade only the local seed. Duplicate anchor slots must count once.
            legacy = json.loads(combined)
            for row in legacy["runs"]:
                del row["total_pairs"], row["pairs_per_batch"], row["alignment_kendall"]
            remote.write_text(json.dumps(legacy))
            bundle.unlink()
            collect(args)
            updated = json.loads(remote.read_text())
            self.assertEqual(updated["runs"][0], legacy["runs"][0])
            self.assertEqual(updated["runs"][1], runs[1])
            args.runs_dir = first
            args.run = ["41"]
            collect(args)
            self.assertEqual(json.loads(remote.read_text()), json.loads(combined))
            encoder.assert_not_called()
            args.runs_dir, args.run = second, []
            combined = remote.read_bytes()

            # An existing pair count only needs the saved alignment summary.
            legacy = json.loads(combined)
            del legacy["runs"][1]["alignment_kendall"]
            remote.write_text(json.dumps(legacy))
            with patch("frostbite_scatter_data.Trace", side_effect=AssertionError("unexpected trace read")):
                collect(args)
            self.assertEqual(json.loads(remote.read_text()), json.loads(combined))
            encoder.assert_not_called()
            combined = remote.read_bytes()

            # One pass for multiple cutoffs, including an inclusive boundary.
            bundle.write_bytes(output.with_suffix(".encoder.pt").read_bytes())
            args.threshold = [0.85, 0.95, 1.0]
            collect(args)
            encoder.assert_called_once()
            custom = json.loads(remote.read_text())
            self.assertEqual(custom["runs"][0], runs[0])
            metrics = custom["runs"][1]["threshold_metrics"]
            self.assertEqual(metrics["0.85"]["pairs_per_batch"], 2.0)
            self.assertEqual(metrics["0.95"]["pairs_per_batch"], 1.0)
            self.assertEqual(metrics.pop("1.0")["pairs_per_batch"], 1.0)
            self.assertEqual(custom, json.loads(combined))
            combined = remote.read_bytes()
            collect(args)
            encoder.assert_called_once()
            self.assertEqual(remote.read_bytes(), combined)

            make_run(second, "Frostbite-other-panel_X", 43, panel="incompatible")
            with self.assertRaisesRegex(ValueError, "different alignment panel"):
                collect(args)
            self.assertEqual(remote.read_bytes(), combined)

    def test_pair_plot_uses_selected_cutoff_in_both_rows(self):
        from plot_frostbite_scatter import plot_dataset, plt

        protocol = dict(start_step=0, end_step=100_000, alignment_step=100_000,
                        evaluation_step=100_000, similarity_percentile="q99")
        rows = [dict(seed=seed, evaluation_return=seed * 10, alignment_spearman=0.2, alignment_kendall=0.1,
                     pairs_per_batch=100, second_half=dict(pairs_per_batch=90),
                     threshold_metrics={"0.8": dict(pairs_per_batch=seed)}) for seed in (1, 2)]
        rows[1]["threshold_metrics"]["0.8"]["second_half"] = dict(pairs_per_batch=0.5)
        with patch.object(plt.Figure, "savefig", autospec=True) as save:
            plot_dataset(dict(protocol=protocol, runs=rows), self.root / "plot.png",
                         "pairs_per_batch", threshold=0.8)
        axes = save.call_args.args[0].axes
        self.assertEqual(len(axes), 6)
        np.testing.assert_array_equal(axes[0].collections[0].get_offsets(), [[1, 10], [2, 20]])
        for axis, y in zip(axes[3:], [20, 0.2, 0.1]):
            np.testing.assert_array_equal(axis.collections[0].get_offsets(), [[0.5, y]])
            self.assertIn("50,000–100,000", axis.get_xlabel())

    def test_trainer_hook_preserves_imagination_inputs_and_rng(self):
        import torch
        from train import world_model_imagine_data

        class Replay:
            def sample(self, batch_size, demonstration_size, length):
                starts = np.random.randint(0, 20, size=batch_size)
                obs = torch.as_tensor(starts)[:, None].expand(batch_size, length)
                return obs, obs + 1, None, None, starts, np.zeros_like(starts)

        world = SimpleNamespace(eval=lambda: None,
                                imagine_data=lambda agent, obs, actions, **_: (obs, actions, None, None))
        hook = SimpleNamespace(record_batch=lambda replay, starts, envs: seen.append(starts.copy()))
        seen = []
        replay = Replay()
        options = dict(replay_buffer=replay, world_model=world, agent=SimpleNamespace(eval=lambda: None),
                       retrieval_manager=None, imagine_batch_size=4, imagine_demonstration_batch_size=0,
                       imagine_context_length=8, imagine_batch_length=16, log_video=False, logger=None)
        np.random.seed(2027)
        plain = world_model_imagine_data(**options)
        next_draw = np.random.randint(100)
        np.random.seed(2027)
        instrumented = world_model_imagine_data(**options, coverage_recorder=hook)
        self.assertEqual(np.random.randint(100), next_draw)
        self.assertTrue(torch.equal(plain[0], instrumented[0]))
        self.assertTrue(torch.equal(plain[1], instrumented[1]))
        self.assertTrue(torch.equal(plain[-1], instrumented[-1]))
        np.testing.assert_array_equal(seen[0], plain[0][:, 0].numpy())

    def test_resume_uses_checkpoint_trace_and_does_not_join_two_lives(self):
        checkpoint = self.root / "checkpoint"
        checkpoint.mkdir()
        recorder = CoverageRecorder(self.root, **self.options)
        for step in range(10):
            self.record(recorder, step)
        recorder.checkpoint(checkpoint, 10)
        self.record(recorder, 10, ram=14)
        recorder.flush()
        resumed = CoverageRecorder(self.root, **self.options, resume_from=checkpoint, resume_step=10)
        self.record(resumed, 10)
        resumed.flush()
        trace = Trace(self.root)
        self.assertEqual(trace.steps, 11)
        self.assertEqual(trace.ram77[-1], 255)
        self.assertEqual(trace.life[-1], 1)

    def test_standalone_job_uses_same_fifo_and_resume_marker(self):
        from enqueue_train import build_specs
        from queue_job import JobRunner, resume_command, stage_run_name

        queue = TrainingQueue(self.root / "queue")
        normal = dict(game="Frostbite", seed=42, gpu_type="3090")
        spec, = build_specs([["Frostbite", 42]], "3090", ROOT / "config_files/STORM.yaml",
                            coverage_overrides({}), 0, context_coverage=True)
        expected, skipped = queue.enqueue_jobs([normal, spec])
        self.assertEqual(skipped, 0)
        device = dict(gpu_type="3090", host="test", uuid="test")
        first, lease = queue.claim(device)
        self.addCleanup(lease.close)
        self.assertEqual(first["id"], expected[0]["id"])
        queue.finish(first["id"], "completed")
        second, lease = queue.claim(device)
        self.addCleanup(lease.close)
        self.assertEqual(second["id"], expected[1]["id"])
        with patch("warmup_catalog.discover", side_effect=AssertionError("unexpected warmup lookup")), \
             patch.object(JobRunner, "execute", return_value=0) as execute:
            self.assertEqual(JobRunner(queue, second, root=self.root).run(), 0)
        command, stage = execute.call_args.args
        self.assertEqual(stage, "baseline")
        self.assertIn("--context-coverage", command)
        self.assertEqual(stage_run_name(command), second["name"] + "_X")
        run = self.root / "ckpt" / stage_run_name(command)
        checkpoint = run / "resume"
        checkpoint.mkdir(parents=True)
        for name in ("training_state.pt", "replay_buffer.npz"):
            (checkpoint / name).touch()
        (run / "queue_resume.json").write_text(json.dumps(dict(checkpoint=str(checkpoint))))
        self.assertEqual(resume_command(command, root=self.root)[-2:], ["--resume_from", str(checkpoint)])


if __name__ == "__main__":
    unittest.main()
