"""CPU checks for STORM's one-update neighbor exchange and queue presets."""
from collections import Counter
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np
import torch

import enqueue_flash as flash
from replay_buffer import ReplayBuffer
from retrieval import RetrievalContextManager
from separate_replay import SeparateReplay
from training_branches import configure_storm_retrieval_run, parse_storm_training_args
from utils import load_config


class ToyWorld:
    def eval(self):
        pass

    def encode_obs(self, obs, sample_mode):
        # Endpoints 0..9 and 10..19 map to two distinct one-bit buckets.
        return obs[:, :, 0, 0, :1] * 255 - 9.5

    def imagine_data(self, agent, obs, action, **kwargs):
        return obs, action, None, None


class SeparateTests(unittest.TestCase):
    def setUp(self):
        self.replay = ReplayBuffer((1, 1, 1), 1, max_length=20, warmup_length=0, store_on_gpu=False)
        for i in range(20):
            self.replay.append(np.full((1, 1, 1, 1), i, np.uint8), np.array([i]),
                               np.zeros(1), np.zeros(1))
        self.config = dict(enable=True, context_length=2, anchor_weight_r=1,
                           batch_size_reduction="retrieved", target=4, max_anchors=2,
                           max_contexts=8, hash_bits=1, use_pca=False, replay_schedule="separate")
        self.manager = self.make_manager()

    def make_manager(self):
        manager = RetrievalContextManager(1, self.config, 1, device="cpu")
        manager.hash_proj.fill_(1)
        for i in (2, 3, 4, 5, 12, 13, 14, 15):
            manager._insert_into_bucket(i, 0, int(i >= 10))
        # Stale registration keys must not be used to decide which groups pair.
        manager.active_anchors.extend([((2, 0), 0), ((12, 0), 0)])
        return manager

    def fetch(self, manager=None, flush=False):
        return (manager or self.manager).retrieve_contexts(
            self.replay, ToyWorld(), max_anchors=2, target=4, max_contexts=8,
            return_indices=True, flush_separate=flush)

    def test_exchange_snapshot_and_resume_without_fresh_anchors(self):
        first = self.fetch()
        self.assertEqual(self.manager.separate_replay.metrics["separated_neighbors"], 6)
        state = self.manager.state_dict()
        restored = self.make_manager()
        restored.load_state_dict(state, restore_hash=False)
        self.assertEqual(restored.separate_replay.rng.getstate(), self.manager.separate_replay.rng.getstate())
        self.replay.obs_buffer.fill(0)
        self.replay.action_buffer.fill(0)
        second = self.fetch(restored)
        self.assertEqual(restored.separate_replay.metrics['cumulative_separation_rate'], 1.)
        seen = []
        for obs, action, _, _, weights, anchors, indices in (first, second):
            ids = [p for p, env in indices]
            self.assertEqual(anchors, 1)
            self.assertEqual(weights, [.25]*4)
            self.assertIn(ids[0], (2, 12))
            self.assertTrue(all((n < 10) != (ids[0] < 10) for n in ids[1:]))
            self.assertEqual((obs[:, -1, 0, 0, 0]*255).round().tolist(), ids)
            self.assertEqual(action[:, -1].tolist(), ids)
            seen += ids
        self.assertCountEqual(seen, [2, 3, 4, 5, 12, 13, 14, 15])
        self.assertEqual(self.fetch(restored), (None, None, 0, 0., [], 0, []))

    def test_capacity_flush_and_unmodified_full_flash(self):
        self.fetch()
        self.manager.active_anchors.extend([((2, 0), 0), ((12, 0), 1)])
        self.assertEqual(len(self.fetch()[6]), 8)
        self.assertEqual(len(self.manager.active_anchors), 1)
        self.assertEqual(len(self.fetch()[6]), 4)
        self.assertIsNone(self.manager.separate_replay.pending)
        fresh = self.make_manager()
        result = self.fetch(fresh, flush=True)
        self.assertEqual(len(result[6]), 8)
        self.assertIsNone(fresh.separate_replay.pending)
        self.assertEqual(fresh.separate_replay.metrics['cumulative_separation_rate'], 0.)
        self.config.pop("replay_schedule")
        full = self.make_manager()
        self.assertNotIn("separate_replay", full.state_dict())
        original = self.fetch(full)
        self.assertEqual([p // 10 for p, _ in original[6]], [0]*4 + [1]*4)
        self.assertIsNone(self.fetch(full)[0])

    def test_flush_releases_previous_groups_and_keeps_new_groups_immediate(self):
        self.fetch()
        self.manager.active_anchors.extend([((2, 0), 0), ((12, 0), 1)])
        result = self.manager.retrieve_contexts(
            self.replay, ToyWorld(), max_anchors=3, target=4, max_contexts=12,
            return_indices=True, flush_separate=True)
        self.assertEqual(len(result[6]), 12)
        self.assertEqual(result[5], 3)
        self.assertEqual([p // 10 for p, _ in result[6][4:]], [0]*4 + [1]*4)
        self.assertEqual(self.manager.separate_replay.metrics['cumulative_separation_rate'], .5)
        self.assertIsNone(self.manager.separate_replay.pending)

    def test_pair_constraints_and_occurrence_conservation(self):
        schedule = SeparateReplay()
        rng = random.Random(17)
        for specs, ids in [([(0, 2), (0, 2)], [1, 2, 3, 4]),
                           ([(0, 2), (1, 3)], [1, 2, 3, 4, 5]),
                           ([(0, 2), (1, 2)], [1, 2, 2, 3]),
                           ([(0, 1), (1, 1)], [1, 2])]:
            self.assertEqual(schedule._partition(specs, ids, False), (list(range(len(ids))), [], 0))
        state = random.getstate()
        expected, used = Counter(), Counter()
        for t in range(101):
            specs = [(rng.randrange(4), rng.randint(1, 4)) for _ in range(rng.randint(0, 16))]
            weights = [1 / n for _, n in specs for _ in range(n)]
            ids = [(t, i) for i in range(len(weights))]
            expected.update(zip(ids, weights))
            x = torch.arange(len(ids)) if ids else None
            result = schedule.schedule((x, x, len(ids), .5, weights, len(specs), ids), specs, t == 100)
            self.assertTrue(all(0 <= t - stamp <= 1 for stamp, _ in result[6]))
            self.assertAlmostEqual(sum(result[4]), result[5])
            used.update(zip(result[6], result[4]))
        self.assertEqual(expected, used)
        self.assertEqual(state, random.getstate())

    def test_actual_imagination_batch_uses_next_update(self):
        from train import world_model_imagine_data
        def sample(n, demo, length):
            return torch.zeros(n, length, 1, 1, 1), torch.zeros(n, length), None, None, None, None
        self.replay.sample = sample
        for count in (4, 4, 0):
            obs, action, *_, weights = world_model_imagine_data(
                self.replay, ToyWorld(), Mock(), self.manager, 1024, 0, 2, 16, False, Mock())
            self.assertEqual(len(obs), 1024)
            self.assertEqual(len(action), 1024)
            self.assertEqual(weights.tolist(), [1.] * (1024-count) + [.25]*count)


class QueueTests(unittest.TestCase):
    def test_default_pinned_branch_and_deduplication(self):
        self.assertIn('separate', flash.BRANCHES)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = 'ckpt/Frostbite-test/shared_warmup_50100'
            snapshot = root/source
            snapshot.mkdir(parents=True)
            conf = load_config(flash.ROOT/'config_files/STORM.yaml')
            conf.defrost()
            conf.JointTrainAgent.Retrieval.warmup_offset_pairs = []
            (snapshot/'config.yaml').write_text(conf.dump())
            for name in ('training_state.pt', 'replay_buffer.npz'):
                (snapshot/name).touch()
            meta = dict(version=1, step=50100, seed=42, env_name='ALE/Frostbite-v5',
                        trajectory_path='unused', statistics_signals=['td_error', 'value_diff'])
            (snapshot/'warmup_metadata.json').write_text(json.dumps(meta))
            record = dict(meta, source=source, resume_warmup=str(snapshot), game='Frostbite',
                          gpu_type='3090', warmup_steps=[50000], config=conf.dump())
            spec = flash.make_spec(flash.ROOT, record, 'separate', 0)
            cmd = spec['plan']['separate']
            args, extra = parse_storm_training_args(cmd[2:])
            effective = load_config(args.config_path)
            self.assertIsNone(configure_storm_retrieval_run(effective, args, extra, flash.ROOT/'train.py'))
            self.assertTrue(args.n.endswith('_separate'))
            training = effective.JointTrainAgent
            self.assertEqual(flash.variant(training, training.Retrieval), 'separate')
            self.assertEqual(training.Retrieval.target, 4)
            self.assertEqual(training.Retrieval.hash_method, 'pca_itq')
            (root/'saved.yaml').write_text(effective.dump())
            self.assertEqual(load_config(root/'saved.yaml').JointTrainAgent.Retrieval.replay_schedule, 'separate')
            queue = flash.TrainingQueue(root/'training_queue')
            full = flash.make_spec(flash.ROOT, record, 'retrieval', 0)
            self.assertEqual(len(queue.enqueue_jobs([full, spec])[0]), 2)
            self.assertEqual(queue.enqueue_jobs([spec])[1], 1)
            key = flash.identity(spec)
            queued = flash.queue_history(queue.jobs(), {key})[2]
            self.assertEqual(queued, {(key, 'separate'), (key, 'retrieval')})


if __name__ == '__main__':
    unittest.main()
