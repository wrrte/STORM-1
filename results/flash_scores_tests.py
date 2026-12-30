"""Offline workflow tests. Run with python results/flash_scores_tests.py."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import apply_flash_scores as paper
import export_flash_scores as sync
from ablation_runs import Score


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
        text, refs = paper.update_main(paper.ablation.DEFAULT_TEX.read_text(), pairs)
        self.assertEqual(paper.update_main(text, pairs)[0], text)
        row = next(parts for _,parts,_ in paper.main_table.main_table_rows(text.splitlines(True))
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
