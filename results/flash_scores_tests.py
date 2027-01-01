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


class SharedSourceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        stream = contextlib.redirect_stdout(io.StringIO())
        stream.__enter__()
        self.addCleanup(stream.__exit__, None, None, None)

    def test_two_hosts_preserve_exact_local_run_and_resolve_ambiguous_seeds(self):
        warm = 'ckpt/Alien-42_Shared/shared_warmup_50100'
        score = Score('Alien', 42, warm, 'value', 707.5, 'local/verified')
        remote = dict(version=1, host='gpuserver3090', updated='2026-12-30',
                      storm=[vars(score)], screening={'DRAMA': [], 'TWISTER': []})
        records = [Score('Alien', i, f'w{i}', 'baseline', i, f'wandb/{i}') for i in range(6)]
        self.assertEqual(sync.cohort('DRAMA', records, [], known={}), {})
        remote['screening']['DRAMA'] = [
            ['Alien', i, 'accepted' if i < 5 else 'rejected', f'w{i}'] for i in range(6)]
        local = dict(version=1, host='a6000', updated='2026-12-31', storm=[],
                     screening={'DRAMA': [], 'TWISTER': [['Pong', 7, 'candidate', 'w7']]})
        sync.exchange_snapshots(self.folder, remote)
        snapshots = sync.exchange_snapshots(self.folder, local)
        original = (self.folder/'a6000.json').read_bytes()
        sync.exchange_snapshots(self.folder, dict(local, updated='2027-01-01'))
        self.assertEqual((self.folder/'a6000.json').read_bytes(), original)
        self.assertEqual(snapshots, [local, remote])
        known, scores = sync.merge_snapshots(snapshots, {})
        self.assertEqual(scores, [score])
        self.assertEqual(known['TWISTER']['Pong'][7], ('candidate', 'w7'))
        chosen = sync.cohort('DRAMA', records, [], known=known['DRAMA'])
        self.assertEqual(chosen, {('Alien', i): (f'w{i}', '채택') for i in range(5)})
        self.assertEqual(sync.merge_snapshots(snapshots[::-1], {}), (known, scores))
        local['screening']['DRAMA'] = [['Alien', 0, 'rejected', 'w0']]
        with self.assertRaisesRegex(ValueError, 'Conflicting queue'):
            sync.merge_snapshots([local, remote], {})

    def test_twister_unavailable_is_neither_a_candidate_nor_a_scored_rejection(self):
        row = ['ChopperCommand', 1000025, 'unavailable', None]
        snapshot = dict(host='a6000', storm=[], screening={'DRAMA': [], 'TWISTER': [row]})
        known, _ = sync.merge_snapshots([snapshot], {})
        self.assertEqual(known['TWISTER']['ChopperCommand'][1000025], ('unavailable', None))
        records = [Score('ChopperCommand', n, 'warm', 'baseline', 1, 'wandb/test')
                   for n in range(1000025, 1000031)]
        selected = sync.cohort('TWISTER', records, [], known=known['TWISTER'])
        self.assertEqual(set(selected), {('ChopperCommand', n) for n in range(1000026, 1000031)})
        snapshot['screening']['DRAMA'] = [row]
        with self.assertRaisesRegex(ValueError, 'DRAMA.*a6000.*ChopperCommand.*1000025.*unavailable'):
            sync.merge_snapshots([snapshot], {})
        snapshot['screening']['DRAMA'] = []
        row[2] = 'unknown'
        with self.assertRaisesRegex(ValueError, 'TWISTER.*a6000.*ChopperCommand.*1000025.*unknown'):
            sync.merge_snapshots([snapshot], {})

    def test_only_exact_rejected_provisional_baseline_can_disappear(self):
        path = self.folder/'scores.xlsx'
        records = {'STORM': [], 'DRAMA': [], 'TWISTER': [Score('Alien', 7, 'warm', 'baseline', 10, 'wandb/a')]}
        def publish(decision):
            known = {'DRAMA': {}, 'TWISTER': {'Alien': {7: decision}}}
            sync.publish(path, path.read_bytes() if path.exists() else None, records,
                         'fixture', {}, set(), {}, screening=known)
        with patch.object(sync, 'registry', return_value={}):
            publish(('candidate', 'warm'))
            original = path.read_bytes()
            with self.assertRaisesRegex(ValueError, 'disappeared'):
                publish(('rejected', 'other'))
            self.assertEqual(path.read_bytes(), original)
            publish(('rejected', 'warm'))
            self.assertEqual(sync.read_book(path), ({}, {}))
            self.assertEqual(path.with_suffix('.previous.xlsx').read_bytes(), original)
            publish(('accepted', 'warm'))
            with self.assertRaisesRegex(ValueError, 'disappeared'):
                publish(('rejected', 'warm'))
            wb = sync.load_workbook(path)
            wb['TWISTER']['C5'] = 123
            wb.save(path)
            wb.close()
            with self.assertRaisesRegex(ValueError, 'overridden'):
                publish(('rejected', 'warm'))

    def test_twister_independent_evaluation_and_training_reach_paper_as_pinned_pairs(self):
        rows, scores = [], []
        env = 'atari100k-chopper_command'
        for seed in range(1000025, 1000030):
            off_id, on_id = f'{seed:032x}', f'{seed+10:032x}'
            pair = f'independent:{off_id}:{on_id}'
            rows.append(['ChopperCommand', seed, 'independent', pair])
            for on in (False, True):
                ident = on_id if on else off_id
                name = f"callbacks/queue-chopper_command-seed{seed}-{ident}_{'O' if on else 'X'}/{env}"
                checkpoint = name + '/checkpoints_epoch_50_step_100000.ckpt'
                cfg = dict(env_name=env, seed=seed, retrieval_enabled=on, final_eval_episodes=100,
                           final_eval_enabled=True, epochs=50, epoch_length=2000, independent_pair=pair,
                           retrieval=dict(sync.SETTINGS, batch_size_reduction='retrieved'))
                cmd = ['--seed', str(seed)]
                if not on:
                    cfg.update(evaluation_only=True, checkpoint=checkpoint)
                    cmd.extend(['--mode', 'final_evaluation', '--checkpoint', checkpoint])
                summary = {'Evaluation-final/episodes': 100, 'Evaluation-final/model_step': 100000,
                           'Evaluation-final/checkpoint': checkpoint, 'Evaluation-final/score': seed % 10 + int(on)}
                run = SimpleNamespace(config=cfg, summary=summary, id=ident, name=name, created_at='2027')
                scores.append(sync.twister_score(run, [cmd]))
                self.assertIsNotNone(scores[-1])
                self.assertIsNone(sync.twister_score(run, [cmd + ['--checkpoint', 'foreign.ckpt']]))
                run.name = name.replace(ident, 'f'*32)
                self.assertIsNone(sync.twister_score(run, [cmd]))
        snap = dict(host='a6000', storm=[], screening={'DRAMA': [], 'TWISTER': rows})
        known, _ = sync.merge_snapshots([snap], {})
        self.assertEqual(sync.cohort('TWISTER', scores, [], known={}), {})
        self.assertEqual(sync.cohort('TWISTER', [Score('ChopperCommand', 1000025, rows[1][-1],
                         'retrieval', 99, 'wandb/foreign')], [], known=known['TWISTER']), {})
        book = self.folder / 'scores.xlsx'
        with patch.object(sync, 'registry', return_value={}):
            sync.publish(book, None, {'STORM': [], 'DRAMA': [], 'TWISTER': scores}, 'fixture',
                         {}, set(), {}, screening=known)
        cells, chosen = sync.read_book(book)
        self.assertEqual({v[1] for v in chosen.values()}, {'독립 학습'})
        paired, _ = paper.panel(cells)
        self.assertEqual(paired['TWISTER', 'ChopperCommand'],
                         {n: (n % 10, n % 10 + 1) for n in range(1000025, 1000030)})
        original = paper.DEFAULT_TEX.read_text()
        updated = paper.twister_protocol(original, cells)
        self.assertIn('For TWISTER on ChopperCommand, we train the two agents separately', updated)
        self.assertEqual(paper.twister_protocol(updated, cells), updated)
        self.assertEqual(paper.twister_protocol(updated, {}), original)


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

    def storm_run(self, branch, score):
        base = 'Alien-seed42-queue-' + 'a' * 32
        warm = 'ckpt/Alien-42_Shared/shared_warmup_50100'
        train = dict(sync.EVAL, EvalMode='final_only', EvalPrecision='both',
                     Retrieval={**sync.SETTINGS, **sync.RETRIEVAL_EXPERIMENTS[branch]})
        meta = dict(game='Alien', seed=42, local_run_name=base+'_'+branch)
        summary = {'eval/seed': 0, 'eval/checkpoint_step': 100000, 'eval/bf16/episode_avg_return': score}
        summary.update({f'eval/bf16/episode_return_{i}': score for i in range(20)})
        run = SimpleNamespace(id=branch, state='finished', created_at='2026-12-20',
                              config={'RunMetadata': meta, 'JointTrainAgent': train}, summary=summary)
        args = ['-n', base, '-env_name', 'ALE/Alien-v5', '-seed', '42', '--branch_experiment', branch,
                '--resume_from', warm, '-config_path', warm+'/config.yaml', '--rebuild_retrieval_on_resume']
        return run, args, warm

    def test_full_flash_requires_matching_warmup_and_complete_evaluation(self):
        run, args, warm = self.storm_run('retrieval', 42)
        record = sync.storm_score(run, [args], {})
        self.assertEqual(record, Score('Alien', 42, warm, 'retrieval', 42, 'wandb/retrieval', run.created_at))
        other = Score('Alien', 42, 'different', 'value', 999, 'xlsx/auto')
        self.assertEqual(paper.pair_scores([record, other])[0]['value'], {})
        del run.summary['eval/bf16/episode_return_19']
        with self.assertRaisesRegex(ValueError, 'episode returns'):
            sync.storm_score(run, [args], {})

    def test_separate_from_wandb_to_both_ablation_tables(self):
        run, args, warm = self.storm_run('separate', 7127.7)
        record = sync.storm_score(run, [args], {})
        self.assertEqual(record.branch, 'separate')
        self.data['STORM'] = [
            record, Score('Alien', 42, warm, 'retrieval', 227.8, 'wandb/control'),
            Score('Alien', 43, warm, 'separate', 9999, 'wandb/unpaired'),
            Score('Alien', 42, 'other', 'separate', 9876, 'wandb/wrong'),
        ]
        chosen = {('Alien', seed): (warm, '등록') for seed in (42, 43)}
        with patch.object(sync, 'cohort', return_value=chosen):
            self.refresh()
        dest = self.path.parent / 'preview'
        paper.main(['--input', str(self.path), '--preview-dir', str(dest),
                    '--ablation-only', '--main-games', 'Alien'])
        tex = (dest / 'FLASH.tex').read_text()
        for marker, index in [(paper.MAIN_BEGIN_MARKER, 4), (paper.APPENDIX_BEGIN, 7)]:
            table = tex.split(marker)[1].split('% END AUTO')[0]
            cells = {line.split(' & ')[0].split(' (')[0]: line[:-2].strip().split(' & ')[index]
                     for line in table.splitlines() if ' & ' in line and line.endswith(r'\\')}
            self.assertIn(r'Separate\\replay', cells['Game / Metric'])
            self.assertEqual(cells['Games / runs'], '1 / 1')
            self.assertEqual(cells['Alien'], r'\textbf{7127.7}')
            self.assertEqual(cells['Mean'], r'\textbf{1.000}')
            self.assertEqual(cells['IQM'], r'\textbf{1.000}')
            self.assertEqual(cells['Optimality Gap'], r'\textbf{0.000}')
        scores = paper.panel(sync.read_book(self.path)[0])[1]
        self.assertEqual(paper.ablation_text(tex, scores, ['Alien']), tex)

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

    def test_partial_ablation_when_no_backbone_is_complete(self):
        old = tuple(b for b in sync.BRANCHES['STORM'] if b != 'separate')
        with patch.dict(sync.BRANCHES, STORM=old):
            self.refresh()
        dest = self.path.parent / 'preview'
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            paper.main(['--input', str(self.path), '--preview-dir', str(dest)])
        self.assertFalse(dest.exists())
        paper.main(['--input', str(self.path), '--preview-dir', str(dest), '--ablation-only'])
        tex = (dest / 'FLASH.tex').read_text()
        main = tex.split(paper.MAIN_BEGIN_MARKER)[1].split(paper.MAIN_END_MARKER)[0]
        rows = [line.split(' & ')[0] for line in main.splitlines() if ' & ' in line]
        self.assertEqual(rows[0], 'Metric')
        self.assertEqual(tuple(map(paper.metric_name, rows[1:])), paper.METRICS)
        appendix = tex.split(paper.APPENDIX_BEGIN)[1].split(paper.APPENDIX_END)[0]
        self.assertIn('Games / runs & 1 / 1', appendix)
        self.assertIn('Alien & -3 &', appendix)
        self.assertEqual(tex.count(r'\shortstack[r]{Separate\\replay}'), 2)
        self.assertNotIn('777 &', appendix)
        self.assertFalse((dest / 'experiment').exists())

    def test_storm_only_preserves_other_columns_and_graph_pairs(self):
        # A single missing pair keeps all of DRAMA's previous results.
        pairs = {(m, g): {n: (10+n, 20+n) for n in range(5)}
                 for m in ('STORM', 'DRAMA') for g in sync.GAMES}
        del pairs['DRAMA', 'Alien'][4]
        models = paper.coverage(pairs)
        self.assertEqual(models, ['STORM'])
        original = paper.DEFAULT_TEX.read_text()
        updated, refs = paper.update_main(original, pairs, models)
        self.assertEqual(paper.update_main(updated, pairs, models)[0], updated)
        before = paper.main_table_rows(original.splitlines(True))
        after = paper.main_table_rows(updated.splitlines(True))
        for (_, old, _), (_, new, _) in zip(before, after, strict=True):
            self.assertEqual(old[:3] + old[6:], new[:3] + new[6:])
        self.assertEqual([v.strip() for v in after[0][1][3:5]], ['12', '22'])
        old = sync.Workbook()
        old.active.title = 'Scores'
        old.active.append(['Agent', 'Game', 'Pair_ID', 'Baseline', 'FLASH'])
        old.create_sheet('References').append(['Game', 'Random', 'Human'])
        old.create_sheet('Guide')
        for game, values in refs.items():
            old['References'].append([game, *values])
            for model, count in [('STORM', 5), ('DRAMA', 5), ('TWISTER', 3)]:
                for n in range(count):
                    old.active.append([model, game, n, -1, 0])
        old.save(self.path)
        with patch.object(paper.chart, 'summarize', return_value={}), patch.object(paper.chart, 'plot'):
            paper.figures(self.path.parent, pairs, refs, models, self.path)
        new = sync.load_workbook(self.path.parent/'main_performance.xlsx')
        self.addCleanup(new.close)
        for model in ('DRAMA', 'TWISTER'):
            self.assertEqual([r for r in new['Scores'].values if r[0] == model],
                             [r for r in old['Scores'].values if r[0] == model])
        self.assertEqual(sum(r[0] == 'STORM' and r[3] >= 10 for r in new['Scores'].values), 130)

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
