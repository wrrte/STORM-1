"""Regression tests for game/seed GPU assignments and legacy queue upgrades."""

from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from queue_train import TrainingQueue, game_seed_owners, has_table, pair_key, read_seed_files, save_seed_files
from warmup_catalog import discover


class GameSeedTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.queue = TrainingQueue(self.root / "training_queue")

    def test_distinct_games_share_explicit_seeds_across_models(self):
        bank = dict(game="BankHeist", seed=9997, gpu_type="3090", enabled=True, warmups=[])
        gopher = dict(game="Gopher", seed=9997, gpu_type="TITAN_RTX", enabled=True, warmups=[])
        selections = {pair_key(entry["game"], entry["seed"]): entry for entry in (bank, gopher)}
        save_seed_files(selections, self.queue.seed_directory)
        self.assertEqual(read_seed_files(self.queue.seed_directory), selections)
        self.queue.register_selections(selections)
        jobs, skipped = self.queue.enqueue_jobs([bank, gopher])
        self.assertEqual([(job["game"], job["gpu_type"]) for job in jobs],
                         [("BankHeist", "3090"), ("Gopher", "TITAN_RTX")])
        self.assertEqual(skipped, 0)
        with self.assertRaisesRegex(ValueError, "Gopher/9997 is assigned to TITAN_RTX"):
            self.queue.enqueue_jobs([dict(gopher, gpu_type="3090")])
        save_seed_files({"bank": bank, "gopher": gopher, "duplicate": dict(gopher, gpu_type="3090")},
                        self.queue.seed_directory)
        with self.assertRaisesRegex(ValueError, "Duplicate game/seed gopher:9997"):
            read_seed_files(self.queue.seed_directory)

    def test_legacy_queue_upgrade_preserves_jobs_and_reserved_numbers(self):
        job, = self.queue.enqueue_jobs([dict(game="BankHeist", seed=9998, gpu_type="3090")])[0]
        self.queue.finish(job["id"], "failed", 1)
        with self.queue.connect() as db:
            db.execute("DROP TABLE game_seeds")
            db.execute("DROP TABLE seed_reservations")
            db.execute("CREATE TABLE seeds(seed INTEGER PRIMARY KEY, gpu_type TEXT NOT NULL)")
            db.executemany("INSERT INTO seeds VALUES(?,?)", [(9998, "3090"), (2_000_008, "3090")])
        with closing(sqlite3.connect(self.queue.database.as_uri() + "?mode=ro", uri=True)) as db:
            self.assertFalse(has_table(db, "game_seeds"))
            self.assertEqual(game_seed_owners(db), {"bankheist:9998": "3090"})
            self.assertFalse(has_table(db, "game_seeds"))

        upgraded = TrainingQueue(self.queue.directory)
        upgraded.enqueue_jobs([dict(game="Gopher", seed=9998, gpu_type="TITAN_RTX")])
        reopened = TrainingQueue(self.queue.directory)
        with reopened.connect() as db:
            self.assertEqual(game_seed_owners(db), {"bankheist:9998": "3090", "gopher:9998": "TITAN_RTX"})
            self.assertEqual(db.execute("SELECT event FROM events WHERE job_id=? ORDER BY seq", (job["id"],))
                             .fetchall()[-1][0], "failed")
        self.assertEqual(reopened.jobs("3090", None)[0]["status"], "failed")
        self.assertEqual(reopened.allocate_seeds("3090", 1), [2_000_009])

    def test_generated_seed_numbers_are_reserved_without_owning_the_number(self):
        self.queue.enqueue_jobs([dict(game="BankHeist", seed=3_000_000, gpu_type="3090")])
        self.assertEqual(self.queue.allocate_seeds("titan", 2, reserve=False), [3_000_001, 3_000_002])
        self.assertEqual(self.queue.allocate_seeds("titan", 2), [3_000_001, 3_000_002])
        self.queue.enqueue_jobs([dict(game="Pong", seed=3_000_001, gpu_type="A6000"),
                                 dict(game="Gopher", seed=3_000_001, gpu_type="TITAN_RTX")])
        self.assertEqual(self.queue.allocate_seeds("titan", 1), [3_000_003])

    def test_catalog_registers_untagged_paths_under_the_matching_model(self):
        entries = {}
        records = {}
        for game, model in (("BankHeist", "3090"), ("Gopher", "TITAN_RTX")):
            pair = pair_key(game, 9997)
            entries[pair] = dict(game=game, seed=9997, gpu_type=model, warmups=[])
            path = self.root / "ckpt" / f"{game}-9997_Shared" / "shared_warmup_50000"
            path.mkdir(parents=True)
            (path / "warmup_metadata.json").touch()
            records[path] = dict(game=game, seed=9997, source=path.relative_to(self.root).as_posix(), legacy=False)
        save_seed_files(entries, self.queue.seed_directory)

        with patch("warmup_catalog.inspect_warmup", side_effect=lambda path, **_: records[path].copy()):
            titan = discover("titan", root=self.root, queue_dir=self.queue.directory, seed_dir=self.queue.seed_directory)
            self.assertEqual([(r["game"], r["gpu_type"]) for r in titan["available"]], [("Gopher", "TITAN_RTX")])
            entries = read_seed_files(self.queue.seed_directory)
            self.assertEqual(entries["bankheist:9997"]["warmups"], [])
            self.assertEqual(len(entries["gopher:9997"]["warmups"]), 1)

            bank = discover("3090", root=self.root, queue_dir=self.queue.directory, seed_dir=self.queue.seed_directory)
            self.assertEqual([(r["game"], r["gpu_type"]) for r in bank["available"]],
                             [("BankHeist", "3090"), ("Gopher", "TITAN_RTX")])


if __name__ == "__main__":
    unittest.main()
