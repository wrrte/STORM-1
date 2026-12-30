"""In-memory tests only. No live W&B queries, queue access or paper writes."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid5, NAMESPACE_DNS

import ablation_ci
import update_tex_ablation as report
import ablation_runs as runs
from enqueue_flash import EVAL
from training_branches import RETRIEVAL_EXPERIMENTS


WARMUP = 'ckpt/Alien-12_Shared/shared_warmup_50100'


def fake_run(name, branch, score, *, seed=12, path=WARMUP, host='remote'):
    retrieval = {**runs.SETTINGS, **RETRIEVAL_EXPERIMENTS[branch]}
    training = dict(EVAL, EvalMode='final_only', EvalPrecision='both', Retrieval=retrieval)
    summary = {'eval/seed': 0, 'eval/checkpoint_step': 100000,
               'eval/bf16/episode_avg_return': score, 'eval/fp32/episode_avg_return': 999}
    summary.update({f'eval/bf16/episode_return_{i}': score for i in range(20)})
    base = f'Alien-seed{seed}-queue-{uuid5(NAMESPACE_DNS, name).hex}'
    source = f'/{host}/STORM-1/{path}'
    launch = {'args': ['-n', base, '-seed', str(seed), '-env_name', 'ALE/Alien-v5',
                       '-config_path', source + '/config.yaml', '--branch_experiment', branch,
                       '--resume_from', source, '--rebuild_retrieval_on_resume']}
    meta = dict(game='Alien', seed=seed, local_run_name=f'{base}_{branch}')
    return SimpleNamespace(id=name, created_at='2026-12-20', state='finished', summary=summary,
                           config={'RunMetadata': meta, 'JointTrainAgent': training},
                           rawconfig={'_wandb': {'e': {'writer': launch}}})


def fake_paper():
    header = r'Game & Random & Human & STORM & STORM+ours & $\Delta$ & DRAMA & DRAMA+ours & $\Delta$ \\'
    lines = [r'\label{tab:main_performance}', header]
    for label in [*runs.GAMES, r'\#Superhuman', 'Mean', 'Median', 'IQM', 'Optimality Gap']:
        lines.append(label + r' & 0 & 10 & 123 & 456 & 0 & 789 & 101 & 0 \\')
    lines.extend([r'\bottomrule', 'Leave this paragraph untouched.'])
    blocks = [(report.MAIN_BEGIN_MARKER, report.MAIN_END_MARKER, 'tab:ablation_main')]
    blocks.extend((spec.begin_marker, spec.end_marker, spec.label) for spec in report.ABLATIONS.values())
    for i, (begin, end, label) in enumerate(blocks):
        if i == 1:
            lines.extend([r'\section{Ablation Studies}', report.APPENDIX_SECTION])
        if i:
            lines.extend([rf'\subsection{{Ablation {i}: test}}', rf'See Table~\ref{{{label}}}.'])
        lines.extend([begin, r'\begin{table}', rf'\label{{{label}}}', 'OLD', r'\end{table}', end])
    lines.extend([r'\begin{table}', r'\label{tab:calibration}', r'\end{table}',
                  r'\clearpage', r'\section{Next section}'])
    return '\r\n'.join(lines) + '\r\n'


class ReportTests(unittest.TestCase):
    def setUp(self):
        for stream in (redirect_stdout(StringIO()), redirect_stderr(StringIO())):
            stream.__enter__()
            self.addCleanup(stream.__exit__, None, None, None)

    def test_project_scope_evaluation_and_config_filtering(self):
        good = fake_run('ok', 'retrieval', 2)
        running = fake_run('running', 'value', 3)
        running.state = 'running'
        invalid = [fake_run(str(i), 'td_error_only', 4) for i in range(7)]
        invalid[0].summary['eval/checkpoint_step'] = 50000
        invalid[1].summary.pop('eval/bf16/episode_return_19')
        invalid[2].summary['eval/bf16/episode_avg_return'] = 777
        invalid[3].config['JointTrainAgent']['Retrieval']['td_error_z_score_threshold'] = 3.8
        invalid[4].config['JointTrainAgent']['Retrieval']['target'] = 16
        invalid[5].config['JointTrainAgent']['Retrieval']['hash_method'] = 'pca'
        invalid[6].summary['eval/bf16/episode_return_1'] = float('nan')
        api = Mock()
        api.runs.return_value = iter([good, running, *invalid, good])
        self.assertEqual(list(runs.wandb_scores('team/project', api)),
                         [runs.Score('Alien', 12, WARMUP, 'retrieval', 2, 'wandb/ok', '2026-12-20')])
        self.assertEqual(api.runs.call_args.args, ('team/project',))
        self.assertNotIn('host', str(api.runs.call_args.kwargs['filters']))

    def test_parallel_inspections_overlap_and_match_serial_order(self):
        api = Mock()
        batch = [fake_run(str(i), 'retrieval', i, seed=i) for i in range(11)]
        api.runs.return_value = [*batch, batch[0]]
        serial = list(runs.wandb_scores(api=api, workers=1))
        barrier = Barrier(3, timeout=5)
        original = runs.wandb_warmup

        def overlap(run):
            if int(run.id) < 3:
                barrier.wait()  # Fails if metadata is fetched sequentially.
            return original(run)

        with patch.object(runs, 'wandb_warmup', overlap):
            parallel = list(runs.wandb_scores(api=api, workers=3))
        self.assertEqual(parallel, serial)
        self.assertEqual(len(parallel), len(batch))

    def test_worker_api_error_propagates(self):
        api = Mock()
        api.runs.return_value = [fake_run('ok', 'retrieval', 1), fake_run('bad', 'value', 2)]
        with patch.object(runs, 'wandb_warmup', side_effect=ConnectionError('metadata download failed')):
            with self.assertRaisesRegex(ConnectionError, 'metadata download failed'):
                list(runs.wandb_scores(api=api))

    def test_retries_warmups_and_independent_seed_intersections(self):
        old = fake_run('old', 'retrieval', 500)
        new = fake_run('new', 'retrieval', 10, host='another')
        new.created_at = '2026-12-21'
        other = 'ckpt/other/shared_warmup_50444'
        api = Mock()
        api.runs.return_value = [new, old, fake_run('wrong', 'randomneighor', 900, path=other),
                                 fake_run('wrongseed', 'randomneighor', 1000, seed=13),
                                 fake_run('right', 'randomneighor', 5),
                                 fake_run('second', 'retrieval', 7, seed=14, path=other),
                                 fake_run('value', 'value', 1, seed=14, path=other)]
        results, seeds = runs.pair_scores([*runs.wandb_scores(api=api),
                                           runs.Score('Alien', 12, WARMUP, 'retrieval', 50, 'local/copy')])
        self.assertEqual(results['random'], {'Alien': ([10], [5])})
        self.assertEqual(seeds['random'], {'Alien': (12,)})
        self.assertEqual(seeds['value'], {'Alien': (14,)})
        self.assertFalse(results['td_error_only'])

    def test_resume_and_metadata_fallback(self):
        run = fake_run('retry', 'value', 1)
        name = run.config['RunMetadata']['local_run_name']
        args = run.rawconfig['_wandb']['e']['writer']['args']
        run.metadata = {'args': args[:-2] + [f'ckpt/{name}/queue_resume_abc']}
        run.rawconfig = {}
        self.assertEqual(runs.wandb_warmup(run), WARMUP)
        run.metadata['args'][-1] = 'ckpt/another/queue_resume_abc'
        with self.assertRaises(ValueError):
            runs.wandb_warmup(run)

    def test_only_flash_launches_enter_current_run_stream(self):
        api = Mock()
        for key, branch in runs.BRANCHES.items():
            with self.subTest(branch=branch):
                old = fake_run('old', branch, 90)
                old.created_at = '2026-12-19T05:32:54Z'
                other = fake_run('other', branch, 80)
                other.rawconfig['_wandb']['e']['writer']['args'].pop()
                sweep = fake_run('sweep', 'retrieval', 70, seed=13)
                meta = sweep.config['RunMetadata']
                meta['local_run_name'] = meta['local_run_name'].replace('_retrieval', '_h10_t4_retrieval')
                api.runs.return_value = [
                    old, other, sweep, fake_run('new-control', 'retrieval', 1),
                    fake_run('new-no-control', branch, 2, seed=13),
                    fake_run('new-paired', branch, 3, seed=14),
                    fake_run('control-paired', 'retrieval', 4, seed=14),
                ]
                records = list(runs.wandb_scores(api=api))
                self.assertEqual(len(records), 4)
                results, seeds = runs.pair_scores(records)
                self.assertEqual(seeds[key], {'Alien': (14,)})
                self.assertEqual(results[key], {'Alien': ([4], [3])})

    def test_sweep_control_uses_higher_itq_return_and_never_pca(self):
        def manifest(name, stage):
            config = fake_run('control', 'retrieval', 0).config
            if stage == runs.HASH_STAGE:
                config['JointTrainAgent']['Retrieval'].pop('hash_method')
            job = dict(id='grid', game='Alien', seed=12, gpu_type='A6000', config=config,
                       resume_warmup='/server/' + WARMUP,
                       stages=[dict(key=stage, hash_bits=10, target=4, z_score_threshold=3.5)])
            return dict(experiment_name=name, axis=runs.THRESHOLD_AXIS,
                        evaluation=runs.EVALUATION, jobs=[job])

        threshold = manifest(runs.DEFAULT_THRESHOLD_REPORT, runs.THRESHOLD_STAGE)
        grid = manifest(runs.DEFAULT_REPORT, runs.HASH_STAGE)
        row = {'State': 'completed', 'Eval Return': '-5'}
        comparison = dict(game='Alien', seed=12, warmup_checkpoint='/other/' + WARMUP,
                          pair_status='paired', itq_status='completed', pca_job_id='grid',
                          itq_job_id='itq', pca_return=5000, itq_return=-3)
        key = ('Alien', 12, WARMUP)
        with patch.object(runs, 'ITQ_EXPERIMENTS', {'A6000': 'test'}), \
             patch.object(runs, 'load_manifest', side_effect=lambda p: threshold if
                          p.parent.name == runs.DEFAULT_THRESHOLD_REPORT else grid), \
             patch.object(runs, 'read_csv_rows', return_value={('grid', runs.THRESHOLD_STAGE): row}), \
             patch.object(runs, 'read_pairs', return_value=[comparison]):
            winner = runs.sweep_controls()[key]
            self.assertEqual(winner, runs.sweep_controls(verbose=True)[key])
            self.assertEqual(winner.value, -3)
            self.assertIn(runs.HASH_STAGE, winner.source)
            row['Eval Return'] = '9'
            self.assertEqual(runs.sweep_controls()[key].value, 9)
            comparison['itq_return'] = 9
            self.assertIn(runs.THRESHOLD_STAGE, runs.sweep_controls()[key].source)
            row['State'] = 'pending'
            self.assertEqual(runs.sweep_controls()[key].value, 9)
            comparison['pair_status'] = 'run_config_mismatch'
            self.assertFalse(runs.sweep_controls())
            row['State'] = 'completed'
            threshold['jobs'][0]['config']['JointTrainAgent']['Retrieval']['hash_method'] = 'pca'
            self.assertFalse(runs.sweep_controls())

    def test_sweep_control_pairs_only_current_variants_on_the_exact_warmup(self):
        key = ('Alien', 12, WARMUP)
        controls = {key: runs.Score(*key, 'retrieval', 70, 'sweep/control')}
        api = Mock()
        for label, branch in runs.BRANCHES.items():
            with self.subTest(branch=branch):
                old = fake_run('old', branch, 999)
                old.created_at = '2026-12-01'
                current = fake_run('current', branch, 4)
                wrong = fake_run('wrong', branch, 99, path='ckpt/other/shared_warmup_50001')
                api.runs.return_value = [old, current, wrong]
                records = list(runs.wandb_scores(api=api))
                results, seeds = runs.pair_scores(records, controls=controls)
                self.assertEqual(results[label], {'Alien': ([70], [4])})
                self.assertEqual(seeds[label], {'Alien': (12,)})
                live = runs.Score(*key, 'retrieval', 2, 'local/current')
                results, _ = runs.pair_scores([*records, live], controls=controls)
                self.assertEqual(results[label], {'Alien': ([2], [4])})
        results, seeds = runs.pair_scores([], controls=controls)
        self.assertEqual(results['full'], {'Alien': [70]})
        self.assertEqual(seeds['full'], {'Alien': (12,)})
        self.assertFalse(any(results[k] for k in runs.BRANCHES))
        with self.assertRaises(ValueError):
            runs.pair_scores(records, controls={key: runs.Score(*key, 'add', 5, 'sweep/bad')})

    def test_campaign_settings_are_required_even_with_matching_sweep_score(self):
        for branch in ['retrieval', *runs.BRANCHES.values()]:
            for setting, value in [('hash_method', 'pca'), ('hash_bits', 9), ('target', 16),
                                   ('anchor_weight_r', 2), ('z_score_threshold', 4.0)]:
                with self.subTest(branch=branch, setting=setting):
                    run = fake_run('mismatch', branch, 5)
                    run.config['JointTrainAgent']['Retrieval'][setting] = value
                    self.assertIsNone(runs.inspect_wandb_run(run, {}))

    def test_local_queue_overrides_lookalike_wandb_run(self):
        run = fake_run('lookalike', 'add', 999)
        job_id = uuid5(NAMESPACE_DNS, 'lookalike').hex
        self.assertIsNone(runs.inspect_wandb_run(run, {job_id: {'experiment_id': 'grid'}}))

    def test_local_supplement_matches_remote_and_requires_completion(self):
        job = 'a' * 32
        name = f'Alien-seed12-queue-{job}_target1'
        spec = dict(game='Alien', seed=12, flash_branch='target1', plan={'target1': []},
                    resume_warmup='/mock/' + WARMUP, created=runs.FLASH_START.timestamp() + 1)
        files = {
            'config.yaml': fake_run('local', 'target1', 3).config,
            'queue_stage_complete.json': {'stage': job + ':target1'},
            'shared_warmup.json': {'checkpoint_dir': '/mock/' + WARMUP},
            'final_evaluation.json': dict(run_name=name, env_name='ALE/Alien-v5', seed=12,
                                          sample_max_steps=102000, precision='bf16', checkpoint_step=100000,
                                          episode_avg_return=3, episode_returns=[3] * 20),
        }
        with patch.object(Path, 'read_text', lambda self, **kwargs: json.dumps(files[self.name])), \
             patch.object(Path, 'stat', return_value=SimpleNamespace(st_mtime=1)), \
             patch.object(Path, 'is_file', lambda self: self.name in files):
            def local_records(**overrides):
                return list(runs.local_scores(Path('/mock'), jobs={job: {**spec, **overrides}}))
            local, = local_records()
            self.assertEqual(local_records(flash_branch=None), [])
            self.assertEqual(local_records(created=0), [])
            self.assertEqual(local_records(resume_warmup='ckpt/other/shared_warmup_50100'), [])
            files['queue_stage_complete.json']['stage'] = job + ':add'
            self.assertEqual(local_records(), [])
            del files['queue_stage_complete.json']
            self.assertEqual(local_records(), [])
        full = runs.Score('Alien', 12, WARMUP, 'retrieval', 2, 'wandb/full')
        results, _ = runs.pair_scores([full, local])
        self.assertEqual(results['neighbor'], {'Alien': ([2], [3])})

    def test_all_tables_share_unrounded_metrics_and_preserve_layout(self):
        api = Mock()
        api.runs.return_value = [fake_run(branch, branch, 10.04 if branch == 'retrieval' else 5)
                                 for branch in ['retrieval', *runs.BRANCHES.values()]]
        scores, seeds = runs.pair_scores(runs.wandb_scores(api=api))
        original = fake_paper()
        updated = report.update_ablation_tables(original, scores, seeds, ['Alien'])
        self.assertEqual(updated, report.update_ablation_tables(updated, scores, seeds, ['Alien']))
        self.assertEqual(updated.split(report.MAIN_BEGIN_MARKER)[0], original.split(report.MAIN_BEGIN_MARKER)[0])
        self.assertNotIn('OLD', updated)
        self.assertNotIn('\n', updated.replace('\r\n', ''))
        self.assertEqual(updated.count(r'\FloatBarrier'), 2)
        self.assertEqual(updated.count(r'\subsection{Ablation '), 5)
        self.assertEqual(updated.count(r'\ref{tab:ablation_appendix}'), 6)
        self.assertLess(updated.index(r'\label{tab:calibration}'), updated.index(report.APPENDIX_BEGIN))
        self.assertLess(updated.index(report.APPENDIX_END), updated.index(r'\clearpage'))
        self.assertIn(r'$\tau_{\mathrm{TD}}=3.5$', updated)
        self.assertIn(r'$n=4$', updated)
        captions = [line for line in updated.splitlines() if line.startswith(r'\caption{')]
        self.assertEqual(len(captions), 2)
        for caption in captions:
            self.assertNotRegex(caption.lower(), r'sweep|highest available return|higher matching')
        main = updated.split(report.MAIN_END_MARKER)[0].split(report.MAIN_BEGIN_MARKER)[1]
        self.assertEqual(main.count(' & Full FLASH & '), 1)
        self.assertNotIn(r'\textcolor', updated)
        self.assertNotIn('Green and red', updated)
        self.assertIn(r'Mean & \textbf{1.004}' + ' & 0.500' * 4 + r' \\', main)
        self.assertIn(r'Mean & \textbf{1.004}' + ' & 0.500' * 5 + r' \\', updated)
        self.assertEqual(main.count(r'\makebox[8.5em][r]'), 4)
        self.assertEqual(updated.count(r'\makebox[6.6em][r]'), 5)
        self.assertIn(r'\shortstack[r]{Absolute\\value}', updated)
        self.assertIn(r'\shortstack[r]{Random\\neighbors}', updated)
        self.assertEqual(updated.count(r'Pong & - & -'), 1)
        self.assertEqual(updated.count(r'\#Superhuman & \textbf{1} & 0'), 2)
        with self.assertRaises(ValueError):
            report.update_ablation_tables(original.replace(report.MAIN_END_MARKER, ''), scores, seeds)
        with self.assertRaises(ValueError):
            report.update_ablation_tables(original.replace(report.ABLATIONS['add'].end_marker, ''), scores, seeds)
        partial = report.update_ablation_tables(updated, {**scores, 'add': {}, 'td_error_only': {}}, seeds)
        self.assertIn('Mean & 1.004 & 0.500 & 0.500 & - & 0.500 & -', partial)
        with self.assertRaises(ValueError):
            report.update_ablation_tables(updated, {key: {} for key in scores}, seeds)

    def test_variant_columns_show_only_matched_point_estimates(self):
        controls = {('Pong', 3, 'p'): runs.Score('Pong', 3, 'p', 'retrieval', 30, 'sweep/1')}
        api = Mock()
        api.runs.return_value = []
        self.assertEqual(list(runs.wandb_scores(api=api)), [])
        records = [runs.Score('Alien', seed, str(seed), 'retrieval', score, 'wandb/full')
                   for seed, score in enumerate([4, 14, 60])]
        scores, seeds = runs.pair_scores(records, controls=controls)
        doc = report.update_ablation_tables(fake_paper(), scores, seeds, ['Alien'])
        self.assertIn('Pong & 30 & - & - & - & - & -', doc)
        self.assertIn('Alien & 26 & - & - & - & -', doc)
        self.assertIn('Mean & 2.800 & - & - & - & -', doc)
        records.extend([runs.Score('Alien', 1, '1', 'value', 12, 'wandb/a'),
                        runs.Score('Alien', 0, '0', 'value', 2, 'wandb/b'),
                        runs.Score('Alien', 2, 'other', 'value', 999, 'wandb/wrong')])
        scores, seeds = runs.pair_scores(records, controls=controls)
        doc = report.update_ablation_tables(doc, scores, seeds, ['Alien'])
        self.assertEqual(doc.count(' & 7 & '), 2)
        self.assertEqual(doc.count(' & 0.700 & '), 6)
        self.assertNotIn(r'\scriptsize', doc)
        self.assertNotRegex(doc, r'bootstrap|percentile intervals|\bCIs?\b')
        self.assertIn('Games / runs & 2 / 4 & 0 / 0 & 1 / 2', doc)
        self.assertIn('Mean & 2.800', doc)
        self.assertEqual(doc, report.update_ablation_tables(doc, scores, seeds, ['Alien']))

    def test_bold_marks_every_improvement_including_non_maximum_scores(self):
        records = [runs.Score('Alien', 1, 'a', 'retrieval', 5, 'wandb/full')]
        for key, value in [('neighbor', 8), ('value', 6), ('add', 5), ('random', 3)]:
            records.append(runs.Score('Alien', 1, 'a', runs.BRANCHES[key], value, 'wandb/' + key))
        scores, seeds = runs.pair_scores(records)
        doc = report.update_ablation_tables(fake_paper(), scores, seeds, ['Alien'])
        self.assertIn(r'Alien & 5 & \textbf{8} & 3 & \textbf{6} & 5 \\', doc)
        self.assertIn(r'Alien & 5 & \textbf{8} & \textbf{6} & 5 & 3 & - \\', doc)
        self.assertIn(r'Optimality Gap & 0.500 & \textbf{0.200} & \textbf{0.400} & 0.500 & 0.700 & -', doc)
        self.assertNotIn(r'\textcolor', doc)

    def test_bold_depends_on_matched_controls_and_visible_variants(self):
        # The displayed Full score is 52, but only the run scoring 4 is paired.
        records = [runs.Score('Alien', 1, 'a', 'retrieval', 4, 'wandb/full'),
                   runs.Score('Alien', 2, 'b', 'retrieval', 100, 'wandb/extra')]
        for key, branch in runs.BRANCHES.items():
            value = 6 if key == 'td_error_only' else 2
            records.append(runs.Score('Alien', 1, 'a', branch, value, 'wandb/' + branch))
        scores, seeds = runs.pair_scores(records)
        doc = report.update_ablation_tables(fake_paper(), scores, seeds, ['Alien'])
        main = doc.split(report.MAIN_BEGIN_MARKER)[1].split(report.MAIN_END_MARKER)[0]
        appendix = doc.split(report.APPENDIX_BEGIN)[1].split(report.APPENDIX_END)[0]
        self.assertIn(r'Alien & \textbf{52}' + ' & 2' * 4, main)
        self.assertIn(r'Alien & 52 & 2 & 2 & 2 & 2 & \textbf{6}', appendix)
        self.assertIn(r'Mean & 5.200' + ' & 0.200' * 4 + r' & \textbf{0.600}', appendix)
        self.assertIn(r'Optimality Gap & 0.000' + ' & 0.800' * 4 + r' & \textbf{0.400}', appendix)
        self.assertIn(r'\#Superhuman & 1 & 0 & 0 & 0 & 0 & 0', appendix)

    def test_paired_bootstrap_recomputes_nonlinear_metrics(self):
        # Enumerate the four possible ordered draws in A. B is fixed.
        pairs = {'A': ([0, 40], [20, 0]), 'B': ([10], [10])}
        refs = {'A': (0, 10), 'B': (0, 10)}
        ci = ablation_ci.paired_intervals(pairs, refs)
        self.assertNotIn('B', ci)
        self.assertEqual(tuple(ci['A']), (-20, 40))
        self.assertEqual(tuple(ci['#Superhuman']), (-1, 1))
        self.assertEqual(tuple(ci['Mean']), (-1, 2))
        self.assertEqual(tuple(ci['Median']), (-1, 2))
        self.assertEqual(tuple(ci['Optimality Gap']), (-0.5, 0.5))
        self.assertAlmostEqual(ci['IQM'][0], -4/3)
        self.assertAlmostEqual(ci['IQM'][1], 8/3)

    def test_iqm_trims_pooled_runs_and_mean_weights_games_equally(self):
        pairs = {'A': ([0, 0, 0], [10, 10, 10]), 'B': ([100], [100])}
        ci = ablation_ci.paired_intervals(pairs, {'A': (0, 10), 'B': (0, 10)})
        self.assertEqual(tuple(ci['IQM']), (-1, -1))
        self.assertEqual(tuple(ci['Mean']), (-0.5, -0.5))
        self.assertEqual(tuple(ci['Optimality Gap']), (0.5, 0.5))

    def test_no_write_on_dry_run_or_partial_api_failure(self):
        self.assertEqual(report.DEFAULT_TEX, Path(__file__).resolve().parents[2] / 'ICML_paper/FLASH.tex')
        def interrupted(project, *, workers, jobs):
            self.assertEqual(workers, 7)
            yield runs.Score('Alien', 12, WARMUP, 'retrieval', 5, 'wandb/1')
            raise ConnectionError('lost next page')
        records = [runs.Score('Alien', 12, WARMUP, branch, 2, 'wandb/' + branch)
                   for branch in runs.BRANCHES.values()]
        key = 'Alien', 12, WARMUP
        controls = {key: runs.Score(*key, 'retrieval', 3, 'sweep/control')}
        with patch.object(report, 'sweep_controls', return_value=controls), \
             patch.object(report, 'queue_jobs', return_value={}), \
             patch.object(Path, 'read_bytes', return_value=fake_paper().encode()), \
             patch.object(report, 'atomic_text') as write, patch.object(report, 'local_scores', return_value=[]):
            with patch.object(report, 'wandb_scores', return_value=records) as collect:
                report.main(['--dry-run'])
                collect.assert_called_once_with(runs.DEFAULT_PROJECT, workers=100, jobs={})
            with patch.object(report, 'wandb_scores', interrupted), self.assertRaises(ConnectionError):
                report.main(['--workers', '7'])
            with self.assertRaises(SystemExit):
                report.main(['--workers', '0'])
            write.assert_not_called()


if __name__ == '__main__':
    unittest.main()
