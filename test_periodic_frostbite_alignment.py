"""Regression tests for checkpoint-aligned evaluation of the live critic."""

import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from train import capture_rng_state, restore_rng_state
from probing import periodic_frostbite_alignment as alignment


class PeriodicFrostbiteAlignmentTests(unittest.TestCase):
    def test_schedule_reuses_contexts_and_preserves_training_state(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "contexts.npz"
            ram = np.zeros((10, 128), dtype=np.uint8)
            ram[:, 77] = 255
            np.savez(data, obs=np.zeros((10, 64, 64, 3), dtype=np.uint8), action=np.zeros(10, dtype=int),
                     ram=ram, episode_id=np.zeros(10, dtype=int), episode_step=np.arange(10),
                     episode_end=np.arange(10) == 9)
            world = torch.nn.Module()
            world.storm_transformer = torch.nn.Module()
            world.storm_transformer.eval()
            world.storm_transformer.kv_cache_list = original_cache = []
            agent = torch.nn.Sequential(torch.nn.Linear(1, 1))
            logger = Mock()

            def evaluate(world_model, actor, contexts, templates, blocks, seed):
                self.assertFalse(world_model.training)
                self.assertFalse(actor.training)
                self.assertEqual(contexts["obs"].shape, (10, 64, 64, 3))
                self.assertEqual(len(templates), 17)
                self.assertEqual(blocks, [(0, 10)])
                self.assertEqual(seed, 2027)
                world_model.storm_transformer.kv_cache_list = ["evaluation"]
                world_model.storm_transformer._cache_position = 9
                random.random()
                np.random.random()
                torch.rand(1)
                return np.tile(np.arange(17), (2, 1))

            before = capture_rng_state()
            expected = (random.random(), float(np.random.random()), torch.rand(1))
            restore_rng_state(before)
            run_dir = root / "test_X"
            with patch.object(alignment, "DEFAULT_CONTEXT_DATA", data), \
                 patch.object(alignment, "evaluate_values", side_effect=evaluate) as fn:
                periodic = alignment.PeriodicFrostbiteAlignment(run_dir)
                for step in (0, 9999, 10_000, 10_001, 20_000):
                    periodic.maybe_evaluate(step, world, agent, logger)
                self.assertEqual(fn.call_count, 2)
                self.assertEqual([path.name for path in sorted(periodic.directory.glob("step_*"))],
                                 ["step_10000", "step_20000"])
                first = periodic.directory / "step_10000"
                stats = json.loads((first / "statistics.json").read_text())
                self.assertEqual(stats["checkpoint_step"], 10_000)
                self.assertAlmostEqual(stats["metrics"]["spearman"]["mean"], 1.0)
                self.assertEqual(stats["metrics"]["kendall"]["n"], 2)
                with np.load(first / "model_values.npz", allow_pickle=False) as values:
                    self.assertEqual(values["values"].shape, (2, 17))
                    np.testing.assert_array_equal(values["frame_id"], [8, 9])
                self.assertTrue(world.training)
                self.assertFalse(world.storm_transformer.training)
                self.assertTrue(agent.training)
                self.assertIs(world.storm_transformer.kv_cache_list, original_cache)
                self.assertFalse(hasattr(world.storm_transformer, "_cache_position"))
                self.assertEqual((random.random(), float(np.random.random())), expected[:2])
                self.assertTrue(torch.equal(torch.rand(1), expected[2]))

                resumed = alignment.PeriodicFrostbiteAlignment(run_dir, resume_step=10_000)
                self.assertTrue((first / "statistics.json").exists())
                self.assertFalse((resumed.directory / "step_20000").exists())
                self.assertEqual(len(list(resumed.directory.glob("prior_attempts/*/step_20000/statistics.json"))), 1)
                resumed.maybe_evaluate(20_000, world, agent, logger)
                self.assertTrue((resumed.directory / "step_20000" / "statistics.json").exists())


if __name__ == "__main__":
    unittest.main()
