"""Offline workflow tests. Run with python results/flash_scores_tests.py."""
import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import apply_flash_scores as paper
import export_flash_scores as sync
from export_flash_scores import Score


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'book.xlsx'
        self.data = {model: [Score('Alien', 42, 'warm', 'baseline', 0, 'wandb/old', '2026-01'),
                             Score('Alien', 42, 'warm', 'retrieval', -3, 'wandb/full'),
                             Score('Alien', 42, 'other', 'retrieval', 777, 'wandb/wrong')]
                     for model in sync.PROJECTS}
        mock = patch.object(sync, 'cohort', return_value={('Alien',42): ('warm','등록')})
        mock.start()
        self.addCleanup(mock.stop)
        stream = contextlib.redirect_stdout(io.StringIO())
        stream.__enter__()
        self.addCleanup(stream.__exit__, None, None, None)

    def refresh(self, pins=None, resets=()):
        sync.publish(self.path, self.path.read_bytes() if self.path.exists() else None,
                     self.data, 'fixture', pins or {}, set(resets), {})

    def edit(self, coord, value):
        wb = sync.load_workbook(self.path)
        wb['STORM'][coord] = value
        wb.save(self.path)
        wb.close()

    def test_full_flash_requires_matching_warmup_and_complete_evaluation(self):
        base = 'Alien-seed42-queue-' + 'a' * 32
        warm = 'ckpt/Alien-42_Shared/shared_warmup_50100'
        train = dict(sync.EVAL, EvalMode='final_only', EvalPrecision='both',
                     Retrieval={**sync.SETTINGS, **sync.RETRIEVAL_EXPERIMENTS['retrieval']})
        meta = dict(game='Alien', seed=42, local_run_name=base+'_retrieval')
        summary = {'eval/seed': 0, 'eval/checkpoint_step': 100000, 'eval/bf16/episode_avg_return': 42}
        summary.update({f'eval/bf16/episode_return_{i}': 42 for i in range(20)})
        run = SimpleNamespace(id='full', state='finished', created_at='2026-12-20',
                              config={'RunMetadata': meta, 'JointTrainAgent': train}, summary=summary)
        args = ['-n', base, '-env_name', 'ALE/Alien-v5', '-seed', '42', '--branch_experiment', 'retrieval',
                '--resume_from', warm, '-config_path', warm+'/config.yaml', '--rebuild_retrieval_on_resume']
        record = sync.storm_score(run, [args], {})
        self.assertEqual(record, Score('Alien', 42, warm, 'retrieval', 42, 'wandb/full', run.created_at))
        other = Score('Alien', 42, 'different', 'value', 999, 'xlsx/auto')
        self.assertEqual(paper.pair_scores([record, other])[0]['value'], {})
        del summary['eval/bf16/episode_return_19']
        with self.assertRaisesRegex(ValueError, 'episode returns'):
            sync.storm_score(run, [args], {})

    def test_score_emphasis_and_reference_columns(self):
        rows = [
            (0, -3, -1, 0),       # Two winners and a smaller improvement.
            (-2, 0, -1, None),    # Full FLASH wins.
            (0, 0, -1, None),     # Tied with Full FLASH.
            (1, None, 2, None),   # Missing Full FLASH.
            (None, 1, None, None),
        ]
        chosen = {('Alien', n): ('warm', '등록') for n in range(42, 42+len(rows))}
        self.data['STORM'] = [
            Score('Alien', n, 'warm', branch, v, 'wandb/test')
            for n, row in enumerate(rows, 42)
            for branch, v in zip(sync.BRANCHES['STORM'], row) if v is not None]
        with patch.object(sync, 'cohort', return_value=chosen):
            self.refresh()
        wb = sync.load_workbook(self.path)
        self.addCleanup(wb.close)
        ws = wb['STORM']
        self.assertEqual(ws['J4'].value, 'Separate replay')
        self.assertEqual((ws['K5'].value, ws['L5'].value), (227.8, 7127.7))
        self.assertEqual(str(ws.data_validations.dataValidation[0].sqref), 'C5:J134')
        self.assertTrue(ws['D5'].fill.fgColor.rgb.endswith('E2F6F0'))
        for row in ws['C5:J9']:
            for c in row:
                best = c.coordinate in ('C5', 'F5')
                self.assertEqual(c.font.bold, best or c.coordinate in ('E5', 'D6'))
                self.assertEqual(c.font.underline, 'single' if best else None)
                self.assertEqual(c.number_format, sync.SCORE_FORMAT + ('" (+0.0004)"' if best else ''))
        self.assertEqual(ws['C5'].value, 0)
        self.assertTrue(wb['DRAMA']['C5'].font.bold)
        self.assertEqual(wb['TWISTER']['E5'].value, 227.8)

    def test_separate_replay_upgrade_preserves_edits(self):
        old = tuple(b for b in sync.BRANCHES['STORM'] if b != 'separate')
        with patch.dict(sync.BRANCHES, STORM=old):
            self.refresh()
        self.edit('D5', 42)
        self.data['STORM'].append(Score('Alien', 42, 'warm', 'separate', 37, 'wandb/separate'))
        self.refresh()
        cells, _ = sync.read_book(self.path)
        key = ('STORM', 'Alien', 42, 'warm')
        self.assertEqual(cells[key+('retrieval',)][:2], (42, 'manual'))
        self.assertEqual(cells[key+('separate',)][:2], (37, 'auto'))

    def test_manual_edit_clear_pin_and_reset(self):
        self.refresh()
        self.edit('C5', 11.25)
        self.edit('D5', None)
        self.data['STORM'].append(Score('Alien',42,'warm','baseline',-5,'wandb/new','2026-02'))
        self.refresh()
        self.refresh()
        cells, _ = sync.read_book(self.path)
        key = ('STORM','Alien',42,'warm')
        self.assertEqual(cells[key+('baseline',)][:2], (11.25, 'manual'))
        self.assertEqual(cells[key+('retrieval',)][:2], (None, 'manual'))
        self.refresh({'STORM:Alien:42:baseline':'old'}, ['STORM:Alien:42:retrieval'])
        self.refresh()
        self.assertEqual(paper.panel(sync.read_book(self.path)[0])[0]['STORM','Alien'][42], (0, -3))
        self.refresh(resets=['STORM:Alien:42:baseline'])
        self.assertEqual(sync.read_book(self.path)[0][key+('baseline',)][0], -5)

    def test_conflict_and_missing_results_protect_original(self):
        self.refresh()
        original = self.path.read_bytes()
        with self.assertRaises(ValueError):
            self.refresh({'STORM:Alien:42:retrieval':'wrong'})
        self.data['STORM'].pop(0)
        with self.assertRaises(ValueError):
            self.refresh()
        self.assertEqual(self.path.read_bytes(), original)
        for cell, value in [('C5','=1+1'), ('B5',43), ('B6',42)]:
            self.path.write_bytes(original)
            self.edit(cell, value)
            with self.assertRaises(ValueError):
                sync.read_book(self.path)

    def test_partial_ablation_and_strict_main(self):
        self.refresh()
        dest = self.path.parent / 'preview'
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            paper.main(['--input', str(self.path), '--preview-dir', str(dest)])
        self.assertFalse(dest.exists())
        paper.main(['--input', str(self.path), '--preview-dir', str(dest), '--ablation-only'])
        tex = (dest / 'FLASH.tex').read_text()
        self.assertEqual(tex.count('Games / runs & 1 / 1'), 2)
        self.assertNotIn('777 &', tex.split('% BEGIN AUTO APPENDIX ABLATION')[1].split('% END AUTO')[0])
        self.assertFalse((dest / 'experiment').exists())

    def test_three_backbones_and_bootstrap_inputs(self):
        pairs = {(m, g): {n: (i*100+n, i*100+n+2) for n in range(5)}
                 for i,m in enumerate(sync.PROJECTS) for g in sync.GAMES}
        text, refs = paper.update_main(paper.DEFAULT_TEX.read_text(), pairs)
        self.assertEqual(paper.update_main(text, pairs)[0], text)
        row = next(parts for _,parts,_ in paper.main_table_rows(text.splitlines(True))
                   if parts[0].strip() == 'Alien')
        self.assertEqual([int(row[i]) for i in (3,4,6,7,9,10)], [2,4,102,104,202,204])
        summarize = paper.chart.summarize
        with patch.object(paper.chart,'summarize',side_effect=lambda games,d,s: summarize(games,50,s)):
            paper.figures(self.path.parent, pairs, refs)
        data = paper.chart.load_scores(self.path.parent/'main_performance.xlsx')
        self.assertEqual([sum(map(len, games)) for games in data.values()], [130]*3)
        for suffix in ('', '_mean'):
            self.assertTrue((self.path.parent/f'main_performance_ci{suffix}.pdf').read_bytes().startswith(b'%PDF'))


if __name__ == '__main__':
    unittest.main()
