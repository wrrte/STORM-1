"""Regression tests for cohort isolation, evaluation validation and paired reporting.

python -m unittest discover -s results -p hash_target_report_tests.py -v
"""
from contextlib import redirect_stdout
from copy import deepcopy
import csv
from datetime import datetime, timezone
import io
import json
import math
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import sys
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from openpyxl import Workbook, load_workbook
import yaml

import classify_wandb_runs as collector
import compare_hash_methods as hash_methods
import convert_csv_to_excel as report
from hash_target_common import (
    ROOT, FIELDS, GPU_ALLOCATION_FILE, PREFIX, atomic_text, build_manifest, config_mismatch, effective_config,
    expected_rows, load_manifest, read_csv_rows, stage_config, report_paths, list_experiments, read_jobs,
    THRESHOLD_AXIS, THRESHOLD_COLUMN, merge_manifests, stage_specs,
)
sys.path.insert(0,str(ROOT))
from queue_train import TrainingQueue

GRID = [[h,t] for h in [9,10,11,12] for t in [4,8,16]]


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.database = self.root/'training_queue/queue.sqlite3'
        self.database.parent.mkdir()
        with sqlite3.connect(self.database) as db:
            db.execute('CREATE TABLE jobs(seq INTEGER PRIMARY KEY,id TEXT,status TEXT,payload TEXT,created REAL,worker TEXT)')
        self.jobs = {}
        for index,(game,gpu,seed) in enumerate([
            ('Alien','3090',3333), ('Alien','3090',3334),
            ('Frostbite','3090',3333), ('Alien','A6000',3333),
        ]):
            self.add_job(f'j{index}',game,gpu,seed)
        self.manifest = build_manifest(self.jobs,self.root,gpu_type=None)
        self.manifest_path = self.root/'campaign.json'
        atomic_text(self.manifest_path,json.dumps(self.manifest))

    def add_job(self,identity,game,gpu,seed):
        snapshot=self.root/'ckpt'/f'{identity}-shared'/'shared_warmup_50100'
        snapshot.mkdir(parents=True)
        (snapshot/'warmup_metadata.json').write_text(json.dumps(dict(seed=seed,env_name=f'ALE/{game}-v5',step=50100)))
        for name in ['training_state.pt','replay_buffer.npz']:(snapshot/name).write_bytes(b'test')
        job=dict(id=identity,name=f'{game}-seed{seed}-queue-{identity}',game=game,gpu_type=gpu,seed=seed,
                 created=1700000000,config_text=(ROOT/'config_files/STORM.yaml').read_text(),
                 overrides={PREFIX+'hash_target_pairs':GRID,PREFIX+'warmup_offset_pairs':[],
                            PREFIX+'enable':'Both',PREFIX+'warmup_steps':50000,PREFIX+'anchor_offset':-2},
                 warmup_source=str(snapshot),resume_warmup=str(snapshot),status='pending',completed_branches=[])
        self.jobs[identity]=job
        with sqlite3.connect(self.database) as db:
            db.execute('INSERT INTO jobs(id,status,payload,created) VALUES(?,?,?,?)',
                       (identity,'pending',json.dumps(job),job['created']))
        return job

    def job_stage(self,identity='j0',key='retrieval_h9_t4'):
        job=next(j for j in self.manifest['jobs'] if j['id']==identity)
        return job,next(s for s in job['stages'] if s['key']==key)

    def test_baseline_only_binds_collected_warmup_in_named_and_combined_reports(self):
        baseline = self.add_job('baseline-only', 'ChopperCommand', 'TITAN_RTX', 3000000)
        baseline.update(experiment_id='titan-baseline', overrides={**baseline['overrides'],
                        PREFIX+'enable':['baseline'], PREFIX+'hash_target_pairs':[]})
        pending = {**baseline, 'warmup_source':None, 'resume_warmup':None}
        sweep = dict(self.jobs['j0'], experiment_id='existing-grid')
        with sqlite3.connect(self.database) as db:
            db.executemany('UPDATE jobs SET payload=? WHERE id=?',
                           [(json.dumps(job), job['id']) for job in (pending, sweep)])

        def refresh(name, experiments=None):
            manifest, csv_path, excel = report_paths(name, results_dir=self.root/'results')
            collector.main(offline=True, root=self.root, experiment=name, experiments=experiments, excel_path=excel)
            frozen = load_manifest(manifest)
            return frozen, read_csv_rows(csv_path,frozen), excel

        frozen, rows, _ = refresh('titan-baseline')
        self.assertEqual(frozen['pairs'], [])
        self.assertEqual(rows['baseline-only','baseline']['State'], 'pending')
        self.assertEqual(rows['baseline-only','baseline']['Actual Warmup Step'], '')
        combined, _, _ = refresh('combined', ['titan-baseline','existing-grid'])
        self.assertEqual(combined['pairs'], GRID)
        _, _, _ = refresh('remote-copy', ['titan-baseline','existing-grid'])

        self.manifest = build_manifest({'baseline-only':baseline},self.root,gpu_type=None,experiment='titan-baseline')
        _, _, local_directory = self.write_local('baseline-only','baseline',score=1900)
        followup = dict(baseline, id='baseline-followup', name='ChopperCommand-seed3000000-queue-baseline-followup',
                        experiment_id='followup-grid', overrides={**baseline['overrides'],
                        PREFIX+'enable':['retrieval'], PREFIX+'hash_target_pairs':GRID})
        with sqlite3.connect(self.database) as db:
            db.execute("UPDATE jobs SET status='completed',payload=? WHERE id=?", (json.dumps(baseline),baseline['id']))
            db.execute('INSERT INTO jobs(id,status,payload,created) VALUES(?,?,?,?)',
                       (followup['id'],'pending',json.dumps(followup),followup['created']))
        for name, experiments in [('titan-baseline', None), ('combined', ['titan-baseline','existing-grid','followup-grid'])]:
            with self.subTest(experiment=name):
                _, rows, excel = refresh(name, experiments)
                row = rows['baseline-only','baseline']
                self.assertEqual((row['State'],float(row['Eval Return']),row['Actual Warmup Step']),
                                 ('completed',1900, '50100'))
                if experiments:
                    self.assertEqual(rows['baseline-followup','retrieval_h9_t4']['Warmup ID'], row['Warmup ID'])
                with excel.open('rb') as file:
                    workbook = load_workbook(file,read_only=True,data_only=True)
                    details = list(workbook['실행 상세'].iter_rows(min_row=7,values_only=True))
                    self.assertTrue(any(r[0] == 'ChopperCommand' and r[7] == 1900 for r in details))
                    workbook.close()
        with sqlite3.connect(self.database) as db:
            db.execute('DELETE FROM jobs WHERE id=?', (baseline['id'],))
        (local_directory/'final_evaluation.json').unlink()
        _, rows, _ = refresh('remote-copy', ['titan-baseline','existing-grid'])
        self.assertEqual(rows['baseline-only','baseline']['Eval Return'], '1900.0')
        self.assertEqual(rows['baseline-only','baseline']['Source'], 'cached:local')

    def write_local(self,identity='j0',key='retrieval_h9_t4',score=1000,marker=True):
        job,stage=self.job_stage(identity,key)
        directory=self.root/'runs'/stage['local_name']
        directory.mkdir(parents=True,exist_ok=True)
        (directory/'config.yaml').write_text(yaml.safe_dump(stage_config(job,stage)))
        data=dict(run_name=stage['local_name'],seed=job['seed'],env_name=f'ALE/{job["game"]}-v5',
                  sample_max_steps=102000,checkpoint_step=100000,precision='bf16',
                  episode_avg_return=score,episode_returns=[score]*20)
        (directory/'final_evaluation.json').write_text(json.dumps(data))
        (directory/'shared_warmup.json').write_text(json.dumps(dict(checkpoint_dir=job['resume_warmup'])))
        if marker:
            location=self.root/'ckpt'/stage['local_name']
            location.mkdir(parents=True,exist_ok=True)
            (location/'queue_stage_complete.json').write_text(json.dumps(dict(stage=f'{identity}:{key}')))
        return job,stage,directory

    def test_hash_method_comparison_uses_same_gpu_warmup_and_config(self):
        pca = self.jobs['j0']
        legacy = yaml.safe_load(pca['config_text'])
        legacy['JointTrainAgent']['Retrieval'].pop('hash_method', None)
        pca['config_text'] = yaml.safe_dump(legacy)
        pca['created'] -= 10
        itq = self.add_job('itq', pca['game'], '3090', pca['seed'])
        itq.update(experiment_id=hash_methods.EXPERIMENTS['3090'],
                   warmup_source=pca['warmup_source'], resume_warmup=pca['resume_warmup'],
                   overrides={**pca['overrides'], PREFIX + 'hash_method': 'pca_itq',
                              PREFIX + 'hash_target_pairs': [[10, 4]], PREFIX + 'enable': ['retrieval']})
        other_gpu = self.jobs['j3']
        other_gpu.update(config_text=pca['config_text'], warmup_source=pca['warmup_source'],
                         resume_warmup=pca['resume_warmup'])
        other_warmup = self.add_job('other-warmup', pca['game'], '3090', pca['seed'])
        other_warmup.update(config_text=pca['config_text'])
        other_config = self.add_job('other-config', pca['game'], '3090', pca['seed'])
        other_config.update(config_text=pca['config_text'], warmup_source=pca['warmup_source'],
                            resume_warmup=pca['resume_warmup'],
                            overrides={**pca['overrides'], PREFIX + 'anchor_offset': -1})

        for job, score in ((pca, 1000), (other_gpu, 3000), (other_warmup, 4000),
                           (other_config, 5000), (itq, 1200)):
            self.manifest = build_manifest({job['id']: job}, self.root, gpu_type=None)
            self.write_local(job['id'], 'retrieval_h10_t4', score=score, marker=job != itq)
        with sqlite3.connect(self.database) as db:
            db.executemany('UPDATE jobs SET payload=?, created=? WHERE id=?',
                           [(json.dumps(job), job['created'], job['id']) for job in self.jobs.values()])

        pending, = hash_methods.collect_pairs(self.root)
        self.assertEqual((pending['pca_job_id'], pending['pca_return']), ('j0', 1000))
        self.assertEqual((pending['pair_status'], pending['itq_status']), ('incomplete', 'evaluating'))
        self.assertNotIn('delta_return', pending)

        _, _, directory = self.write_local(itq['id'], 'retrieval_h10_t4', score=1200)
        paired, = hash_methods.collect_pairs(self.root, '3090')
        self.assertEqual((paired['pair_status'], paired['delta_return']), ('paired', 200))
        self.assertAlmostEqual(paired['delta_hns'], report.hns('Alien', 1200) - report.hns('Alien', 1000))

        config_path = directory / 'config.yaml'
        actual = yaml.safe_load(config_path.read_text())
        actual['JointTrainAgent']['Retrieval']['hash_method'] = 'pca'
        config_path.write_text(yaml.safe_dump(actual))
        invalid, = hash_methods.collect_pairs(self.root, '3090')
        self.assertEqual((invalid['pair_status'], invalid['itq_status']), ('incomplete', 'invalid'))
        self.assertNotIn('delta_return', invalid)

    def test_hash_method_cli_merges_saved_gpu_csv_with_local_results(self):
        for pca_id, pca_score, itq_score in [('j0', 1000, 1200), ('j3', 1600, 1400)]:
            pca = self.jobs[pca_id]
            gpu = pca['gpu_type']
            itq = self.add_job(f'itq-{gpu}', pca['game'], gpu, pca['seed'])
            itq.update(experiment_id=hash_methods.EXPERIMENTS[gpu],
                       warmup_source=pca['warmup_source'], resume_warmup=pca['resume_warmup'],
                       overrides={**pca['overrides'], PREFIX + 'hash_method': 'pca_itq'})
            with sqlite3.connect(self.database) as db:
                db.execute('UPDATE jobs SET payload=? WHERE id=?', (json.dumps(itq), itq['id']))
            for job, score in [(pca, pca_score), (itq, itq_score)]:
                self.manifest = build_manifest({job['id']: job}, self.root, gpu_type=None)
                self.write_local(job['id'], 'retrieval_h10_t4', score=score)

        command = ['--root', str(self.root)]
        directory = self.root / 'results' / 'hash_method_comparison'
        with redirect_stdout(io.StringIO()):
            hash_methods.main([*command, '--gpu-type', '3090'])
        peer_path = directory / '3090.csv'
        peer_csv = peer_path.read_bytes()
        self.assertFalse((directory / 'A6000.csv').exists())

        # Simulate pulling the 3090 CSV onto a machine with only the A6000 queue.
        with sqlite3.connect(self.database) as db:
            db.execute('DELETE FROM jobs WHERE id IN (?, ?)', ('j0', 'itq-3090'))
        merged = self.root / 'merged.csv'
        with redirect_stdout(io.StringIO()) as terminal:
            hash_methods.main([*command, '--output', str(merged)])
        self.assertEqual(peer_path.read_bytes(), peer_csv)
        self.assertTrue((directory / 'A6000.csv').is_file())
        self.assertIn('[All GPUs] 2/2 complete pairs across 1 scheduled games', terminal.getvalue())
        self.assertRegex(terminal.getvalue(), r'Alien\s+2\s+1300\.00\s+1300\.00')
        with merged.open(newline='') as source:
            self.assertEqual([(row['gpu_type'], float(row['delta_return'])) for row in csv.DictReader(source)],
                             [('3090', 200.0), ('A6000', -200.0)])

        self.database.unlink()
        with redirect_stdout(io.StringIO()) as terminal:
            hash_methods.main(command)
        self.assertIn('[All GPUs] 2/2 complete pairs', terminal.getvalue())

    def completed_rows(self,identities):
        rows={}
        for job,stage,expected in expected_rows(self.manifest):
            row=dict(expected,State='pending')
            if job['id'] in identities:
                score=1000 if job['game']=='Alien' else 1500
                if stage['key']!='baseline':score+=100
                row.update(collector.evaluation_fields(score,[score]*20,'bf16',100000,20,0,self.manifest))
            rows[job['id'],stage['key']]=row
        return rows

    def fake_run(self,identity='j0',key='retrieval_h9_t4',run_id='new',score=1000,state='finished',resume=None,gpu=None):
        job,stage=self.job_stage(identity,key)
        config=stage_config(job,stage)
        config['RunMetadata']=dict(local_run_name=stage['local_name'],game=job['game'],seed=job['seed'])
        args=['--resume_from',resume or job['resume_warmup']]
        def download(root,replace):
            path=Path(root)/'wandb-metadata.json'
            path.write_text(json.dumps(dict(args=args,gpu=gpu)))
            return path.open()
        summary={'eval/checkpoint_step':100000,'eval/seed':0,'eval/bf16/episode_avg_return':score}
        summary.update({f'eval/bf16/episode_return_{i}':score for i in range(20)})
        return SimpleNamespace(id=run_id,state=state,config=config,summary=summary,
                               created_at='2026-11-24T07:00:00Z',updated_at='2026-11-24T08:00:00Z',
                               file=lambda name:SimpleNamespace(download=download))

    def test_manifest_is_frozen_and_reporting_does_not_mutate_queue(self):
        output=self.root/'runs.csv'
        # Use the already frozen multi-GPU manifest; future matching jobs stay outside.
        self.add_job('future','Alien','3090',5555)
        before=self.database.read_bytes()
        collector.main(output_path=output,offline=True,manifest_path=self.manifest_path,root=self.root)
        after=self.database.read_bytes()
        self.assertEqual(before,after)
        rows=read_csv_rows(output,self.manifest)
        self.assertEqual(len(rows),4*13)
        self.assertNotIn('future',{key[0] for key in rows})
        self.assertEqual(load_manifest(self.manifest_path)['campaign_id'],self.manifest['campaign_id'])

    def test_manifest_tampering_is_detected(self):
        bad=deepcopy(self.manifest)
        bad['jobs'][0]['seed']=999
        self.manifest_path.write_text(json.dumps(bad))
        with self.assertRaisesRegex(ValueError,'modified'):load_manifest(self.manifest_path)

    def test_reports_only_show_jobs_on_the_assigned_gpu(self):
        self.add_job('old-boxing', 'Boxing', '3090', 3333)
        self.manifest = build_manifest(self.jobs, self.root, gpu_type=None)
        atomic_text(self.manifest_path, json.dumps(self.manifest))
        self.write_local('j0', score=900)
        self.write_local('j3', score=1200)
        csv_path = self.root/'runs.csv'
        excel_path = self.root/'results.xlsx'
        collector.main(output_path=csv_path, offline=True, manifest_path=self.manifest_path, root=self.root)

        with sqlite3.connect(self.database) as db:
            db.execute('CREATE TABLE events(seq INTEGER PRIMARY KEY, event TEXT, details TEXT)')
            for game, reason in [
                ('Alien', 'Assigned to TITAN_RTX in final GPU allocation'),
                ('Alien', 'Assigned to A6000 in final GPU allocation'),
                ('Boxing', 'Assigned to A6000 in final GPU allocation'),
                ('Frostbite', 'Replaced by retrieval-only sweep'),
            ]:
                db.execute("INSERT INTO events(event, details) VALUES('paused', ?)",
                           (json.dumps({'game': game, 'reason': reason}),))
            db.execute("UPDATE jobs SET status='paused' WHERE id IN ('j0', 'j1', 'j2', 'old-boxing')")

        # Re-export from a CSV captured before the allocation changed.
        report.main(csv_path, excel_path, manifest_path=self.manifest_path)
        before = load_workbook(excel_path, data_only=True)
        self.assertEqual(
            {row[:2] for row in before['실행 상세'].iter_rows(min_row=7, values_only=True)},
            {('Alien', 'A6000'), ('Frostbite', '3090')},
        )

        collector.main(output_path=csv_path, offline=True, manifest_path=self.manifest_path,
                       root=self.root, excel_path=excel_path)
        rows = read_csv_rows(csv_path, self.manifest)
        self.assertEqual({identity for identity, _ in rows}, {'j2', 'j3'})
        self.assertEqual(rows['j2', 'retrieval_h9_t4']['State'], 'paused')
        self.assertEqual(len(load_manifest(self.manifest_path)['jobs']), 5)
        workbook = load_workbook(excel_path, data_only=True)
        self.assertIn('사용 표본 1/2개', workbook['전체 비교']['A3'].value)
        self.assertEqual(
            {row[:2] for row in workbook['실행 상세'].iter_rows(min_row=7, values_only=True)},
            {('Alien', 'A6000'), ('Frostbite', '3090')},
        )

    def test_configuration_validation_supports_nested_and_flat_wandb_config(self):
        expected={'Models':{'Agent':{'HiddenDim':512}},'JointTrainAgent':{'EvalSeed':0}}
        flat={'Models.Agent.HiddenDim':512,'JointTrainAgent.EvalSeed':0}
        self.assertIsNone(config_mismatch(flat,expected))
        flat['Models.Agent.HiddenDim']=256
        self.assertIn('HiddenDim',config_mismatch(flat,expected))

    def test_local_final_score_requires_correct_completion_marker(self):
        job,stage,directory=self.write_local(marker=False)
        row=collector.local_result(self.root,job,stage,self.jobs[job['id']],self.manifest)
        self.assertEqual(row['State'],'evaluating')
        self.assertNotIn('Eval Return',row)
        self.write_local()
        row=collector.local_result(self.root,job,stage,self.jobs[job['id']],self.manifest)
        self.assertEqual(row['State'],'completed')
        self.assertEqual(row['Eval Return'],1000)
        marker=self.root/'ckpt'/stage['local_name']/'queue_stage_complete.json'
        marker.write_text(json.dumps(dict(stage='another-job:retrieval_h9_t4')))
        with self.assertRaisesRegex(ValueError,'another'):collector.local_result(self.root,job,stage,self.jobs[job['id']],self.manifest)

    def test_local_rejects_wrong_eval_step_nan_config_and_warmup(self):
        for change in ['step','nan','config','warmup']:
            with self.subTest(change=change):
                job,stage,directory=self.write_local()
                if change in ['step','nan']:
                    path=directory/'final_evaluation.json'
                    result=json.loads(path.read_text())
                    result['checkpoint_step' if change=='step' else 'episode_avg_return']=50000 if change=='step' else float('nan')
                    path.write_text(json.dumps(result))
                elif change=='config':
                    conf=stage_config(job,stage)
                    conf['JointTrainAgent']['Retrieval']['target']=16
                    (directory/'config.yaml').write_text(yaml.safe_dump(conf))
                else:(directory/'shared_warmup.json').write_text(json.dumps(dict(checkpoint_dir='/different/snapshot')))
                with self.assertRaises(ValueError):collector.local_result(self.root,job,stage,self.jobs[job['id']],self.manifest)

    def test_resumed_checkpoint_is_allowed_only_for_the_same_branch_and_original_plan(self):
        job,stage=self.job_stage()
        own=self.root/'ckpt'/stage['local_name']/'queue_resume_abcd'
        collector.check_source(str(own),job,stage,self.root,True)
        with self.assertRaises(ValueError):collector.check_source(str(own),job,stage,self.root,False)
        with self.assertRaises(ValueError):collector.check_source(str(own.parent.parent/'other'/'queue_resume_abcd'),job,stage,self.root,True)
        live=dict(self.jobs['j0'],plan={stage['key']:['--resume_from','/wrong']})
        with self.assertRaises(ValueError):collector.plan_proves_source(job,stage,live)

    def test_partial_warmups_do_not_change_comparison_or_heatmap_but_count_in_progress(self):
        rows=self.completed_rows({'j0'})
        partial=rows['j1','retrieval_h9_t4']
        partial.update(collector.evaluation_fields(999999,[999999]*20,'bf16',100000,20,0,self.manifest))
        data=report.aggregate(self.manifest,rows)
        self.assertEqual(data['common'],{'j0'})
        self.assertEqual(data['counts']['h9 / t4'],2)
        self.assertEqual(data['stats']['Alien','h9 / t4']['mean'],1100)
        self.assertEqual(data['stats']['Alien','h12 / t16']['mean'],1100)
        self.assertIsNone(data['stats']['Frostbite','h9 / t4']['mean'])
        self.assertTrue(data['provisional'])

    def test_overall_prioritizes_settings_and_interim_prioritizes_samples(self):
        rows = self.completed_rows(set())
        for identity, first, second in [('j0', 1000, 800), ('j1', 1200, 900), ('j2', 1500, 1400)]:
            rows[identity, 'retrieval_h9_t4'].update(State='completed', **{'Eval Return': first})
            rows[identity, 'retrieval_h10_t4'].update(State='completed', **{'Eval Return': second})
        rows['j3', 'retrieval_h9_t4'].update(State='completed', **{'Eval Return': 999999})
        rows['j0', 'retrieval_h11_t4'].update(State='completed', **{'Eval Return': 999999})
        rows['j0', 'baseline'].update(State='completed', **{'Eval Return': 500})

        data = report.aggregate(self.manifest, rows)
        self.assertEqual(data['common'], {'j0'})
        self.assertEqual(data['selected'], ('h9 / t4', 'h10 / t4', 'h11 / t4'))
        self.assertEqual(data['stats']['Alien', 'h9 / t4']['mean'], 1000)
        self.assertEqual(data['stats']['Alien', 'h9 / t4']['delta'], 500)
        interim = data['interim']
        self.assertEqual(interim['common'], {'j0', 'j1', 'j2'})
        self.assertEqual(interim['selected'], ('h9 / t4', 'h10 / t4'))
        self.assertIsNone(interim['stats']['Alien', 'h9 / t4']['delta'])
        self.assertIsNone(interim['metrics']['Baseline']['mean'])

        wb = report.build_workbook(self.manifest, data, self.manifest_path)
        self.assertEqual(wb.active.title, '전체 비교')
        ws = wb['중간 비교']
        self.assertEqual([ws['I5'].value, ws['J5'].value], [1100, 1500])
        self.assertEqual([ws['I6'].value, ws['J6'].value], [850, 1400])
        self.assertAlmostEqual(ws['E5'].value, (report.hns('Alien', 1100) + report.hns('Frostbite', 1500)) / 2)
        self.assertIn('사용 표본 3/4개', ws['A2'].value)
        self.assertEqual([ws['E11'].value, ws['F11'].value], [1000, 800])

    def test_warmup_reference_prioritizes_baseline_and_uses_each_tabs_exact_sample(self):
        rows = self.completed_rows(set())
        for identity, score in [('j0', 1000), ('j1', 1500), ('j2', 1600)]:
            for stage in ('retrieval_h9_t4', 'retrieval_h10_t4'):
                rows[identity, stage].update(State='completed', **{'Eval Return': score})
        rows['j0', 'baseline'].update(State='completed', **{'Eval Return': 500})
        rows['j0', 'retrieval_h11_t4'].update(State='completed', **{'Eval Return': 8000})
        rows['j3', 'retrieval_h9_t4'].update(State='completed', **{'Eval Return': 999999})

        def archived(identity, run_id, score, *, baseline=True, saved_step=50100):
            job = next(j for j in self.manifest['jobs'] if j['id'] == identity)
            source = Path(job['warmup_source']).relative_to(self.root)
            stage = next(s for s in job['stages'] if s['key'] == ('baseline' if baseline else 'retrieval_h9_t4'))
            return dict(game=job['game'], seed=job['seed'], gpu_type=job['gpu_type'], machine='archive',
                        warmup_source=str(Path('/other/checkout') / source), warmup_target_step=50000,
                        warmup_saved_step=saved_step, state='finished', wandb_project='project/storm', run_id=run_id,
                        wandb_config=stage_config(job, stage), retrieval_enable=not baseline, branch=stage['key'],
                        sample_max_steps=102000, final_score=score, eval_episodes=20, eval_seed=0, eval_precision='bf16',
                        eval_checkpoint_step=100000)

        rows['j2', 'retrieval_h9_t4']['Eval Return'] = 999999
        first = dict(archived('j2','pre-grid-1',1800,baseline=False), branch='retrieval')
        second = dict(archived('j2','pre-grid-2',3000,baseline=False), branch='value')
        evidence = [archived('j0','old-baseline',5000), archived('j1','repeat-1',1900), archived('j1','repeat-2',2100),
                    archived('j1','wrong-step',9000,saved_step=50101), first, second,
                    archived('j2','old-hash-grid',9000,baseline=False)]
        archive = self.root/'training_queue/warmup_scores/3090/archive/report.json'
        archive.parent.mkdir(parents=True)
        archive.write_text(json.dumps(dict(project='project/storm', collected_at='2023-11-12T00:00:00Z',
                                          warmups=evidence, runs=evidence)))
        latest = self.root/'training_queue/warmup_scores_post_prune_v2/3090/archive/report.json'
        latest.parent.mkdir(parents=True)
        late = [first, dict(archived('j2','post-cutoff',9000,baseline=False), branch='retrieval')]
        latest.write_text(json.dumps(dict(project='project/storm', collected_at='2023-11-16T00:00:00Z',
                                         warmups=late, runs=late)))
        scores = collector.warmup_reference_scores(self.manifest, rows.values(), self.root, report.REFERENCE_SCORES)
        data = report.aggregate(self.manifest, rows, warmup_scores=scores)
        existing = report.aggregate(self.manifest, rows)
        for before, after in ((existing, data), (existing['interim'], data['interim'])):
            self.assertEqual(before['common'], after['common'])
            self.assertEqual(before['ranked'], after['ranked'])
        self.assertEqual(data['records']['j1', 'Baseline']['Eval Return'], 2000)
        self.assertIsNone(data['records']['j2', 'Baseline']['Eval Return'])
        self.assertEqual(data['interim']['stats']['Alien', 'h9 / t4']['control'], 1250)
        full, interim = data['warmup_reference'], data['interim']['warmup_reference']
        self.assertEqual({k: v['score'] for k,v in full['selected'].items()}, {'j0':500})
        self.assertEqual({k: v['score'] for k,v in interim['selected'].items()}, {'j0':500, 'j1':2000, 'j2':2400})
        expected = report.calculate_metrics({'Alien':[report.hns('Alien',500),report.hns('Alien',2000)],
                                             'Frostbite':[report.hns('Frostbite',2400)]})
        self.assertEqual(interim['metrics'], expected)
        wb = report.build_workbook(self.manifest, data, self.manifest_path)
        for title, metrics, first_metric in [('전체 비교',full['metrics'],5), ('중간 비교',expected,4)]:
            row = next(r for r in wb[title].values if r[1] == report.WARMUP_REFERENCE)
            self.assertEqual(row[first_metric:first_metric + 4], tuple(metrics.values()))
        missing = dict(scores)
        missing.pop(self.manifest['jobs'][2]['warmup_id'])
        partial = report.aggregate(self.manifest, rows, warmup_scores=missing)['interim']['warmup_reference']
        self.assertEqual((len(partial['selected']),partial['size']), (2,3))
        self.assertTrue(all(metric is None for metric in partial['metrics'].values()))

        original = self.manifest
        job = self.jobs['j2']
        extra = dict(job, id='extra-baseline', name='Frostbite-extra-baseline', completed_branches=['baseline'],
                     overrides={**job['overrides'], PREFIX+'enable':['baseline'], PREFIX+'hash_target_pairs':[]})
        self.manifest = build_manifest({extra['id']:extra}, self.root, gpu_type=None, job_ids=[extra['id']])
        self.write_local(extra['id'], 'baseline', score=700)
        self.manifest = original
        scores = collector.warmup_reference_scores(original, rows.values(), self.root, report.REFERENCE_SCORES,
                                                    live_jobs={extra['id']:extra})
        result = report.aggregate(original, rows, warmup_scores=scores)['interim']['warmup_reference']
        self.assertEqual(result['selected']['j2']['score'], 700)
        self.assertEqual(result['selected']['j2']['method'], 'Baseline')

    def test_comparison_ties_use_the_other_dimension(self):
        completed = {
            'A': frozenset({'j0', 'j1', 'j2'}),
            'B': frozenset({'j0', 'j1'}),
            'C': frozenset({'j0', 'j1'}),
            'D': frozenset({'j0', 'j2'}),
            'E': frozenset({'j2'}),
        }
        overall, interim = report.select_cohorts(completed, {'j0', 'j1', 'j2'})
        self.assertEqual(overall, ({'j0'}, ('A', 'B', 'C', 'D')))
        self.assertEqual(interim, ({'j0', 'j1'}, ('A', 'B', 'C')))
        completed.pop('D')
        completed['E'] = frozenset({'j2', 'j3'})
        completed['F'] = frozenset({'j2', 'j3'})
        overall, interim = report.select_cohorts(completed, {'j0', 'j1', 'j2', 'j3'})
        self.assertEqual(overall, ({'j0', 'j1'}, ('A', 'B', 'C')))
        self.assertEqual(interim, overall)

    def test_same_seed_on_different_gpus_is_a_separate_observation(self):
        data=report.aggregate(self.manifest,self.completed_rows({'j0','j3'}))
        self.assertEqual(len(data['common']),2)
        self.assertEqual(data['stats']['Alien','h9 / t4']['n'],2)

    def test_metric_conventions_cover_unequal_seed_counts_negative_hns_and_gap_clipping(self):
        metrics=report.calculate_metrics({'a':[0,4],'b':[.5,.5]})
        self.assertEqual(metrics,dict(mean=1.25,median=1.25,iqm=.5,gap=.25))
        metrics=report.calculate_metrics({'a':[-2,0,1,2,100]})
        self.assertEqual(metrics['iqm'],1)
        self.assertEqual(metrics['gap'],0)
        metrics=report.calculate_metrics({'a':[-2,0,1]})
        self.assertAlmostEqual(metrics['iqm'],-1/6)
        self.assertAlmostEqual(metrics['gap'],4/3)
        self.assertIsNone(report.calculate_metrics({})['mean'])

    def test_iqm_gives_equal_total_weight_to_games_with_unequal_seed_counts(self):
        by_game = {'a': [0, .8], 'b': [0, 0, .4, 1.2]}
        self.assertAlmostEqual(report.calculate_metrics(by_game)['iqm'], .30)
        by_game['c'] = [.2, .5, .6]
        self.assertAlmostEqual(report.calculate_metrics(by_game)['iqm'], 16/45)

    def test_wandb_filters_exact_current_names_and_rejects_old_or_wrong_setting_runs(self):
        current=self.fake_run()
        old=self.fake_run(run_id='old')
        old.config['RunMetadata']['local_run_name']='Alien-old-study'
        queries=[]
        api=SimpleNamespace(runs=lambda project,**kwargs:(queries.append(kwargs) or [old,current]))
        remote,issues=collector.fetch_results(self.manifest,self.jobs,self.root,api=api)
        self.assertEqual(list(remote),[('j0','retrieval_h9_t4')])
        self.assertEqual(remote['j0','retrieval_h9_t4'][0]['Eval Return'],1000)
        self.assertFalse(issues)
        self.assertNotIn('Alien-old-study',queries[0]['filters']['config.RunMetadata.local_run_name']['$in'])
        bad=self.fake_run(run_id='bad')
        bad.config['JointTrainAgent']['Retrieval']['hash_bits']=12
        job,stage=self.job_stage()
        with self.assertRaisesRegex(ValueError,'configuration'):collector.classify_run(bad,job,stage,self.manifest,self.root)

    def test_default_threshold_report_combines_local_queue_and_remote_manifest(self):
        pairs = [[z, t] for z in (2.0, 2.5, 3.0, 3.5, 4.0) for t in (4, 16)]
        local, remote = self.jobs['j0'], self.jobs['j3']
        for job, experiment in [(local, 'local-sweep'), (remote, 'remote-sweep')]:
            job.update(experiment_id=experiment, threshold_target_pairs=pairs,
                       overrides={**job['overrides'], PREFIX+'hash_target_pairs': [], PREFIX+'enable': ['retrieval'],
                                  PREFIX+'hash_bits': 10, PREFIX+'trigger_mode': 'z_score',
                                  PREFIX+'score_combination': 'multiply'})
            stages = stage_specs({**job, 'config': effective_config(job)}, pairs, False, axis=THRESHOLD_AXIS)
            job['plan'] = {s['key']: ['-seed', str(job['seed']), '-env_name', f'ALE/{job["game"]}-v5',
                                      '--resume_from', job['resume_warmup']] for s in stages}
        separate = [build_manifest({job['id']: job}, self.root, gpu_type=None, experiment=job['experiment_id'])
                    for job in (local, remote)]
        self.manifest = merge_manifests(separate, collector.DEFAULT_THRESHOLD_REPORT)
        self.assertEqual(self.manifest['pairs'], pairs)
        remote_path, _, _ = report_paths('remote-sweep', results_dir=self.root/'results')
        atomic_text(remote_path, json.dumps(separate[1]))
        hash_job = dict(self.jobs['j1'], experiment_id='hash-sweep')
        with sqlite3.connect(self.database) as db:
            db.executemany('UPDATE jobs SET payload=? WHERE id=?',
                           [(json.dumps(job), job['id']) for job in (local, hash_job)])
            db.execute('DELETE FROM jobs WHERE id=?', (remote['id'],))
        for key in ('retrieval_z2_t4', 'retrieval_z2p5_t16'):
            self.write_local(local['id'], key, score=1000)
        remote_run = self.fake_run(remote['id'], 'retrieval_z2_t4', score=2000)
        shared_run = self.fake_run(remote['id'], 'retrieval_z3_t4', score=2100, run_id='remote-shared')
        wrong_threshold = self.fake_run(remote['id'], 'retrieval_z2p5_t16', run_id='wrong-threshold')
        wrong_threshold.config['JointTrainAgent']['Retrieval'][THRESHOLD_AXIS] = 3.0
        names = ['hash-sweep', 'local-sweep', 'remote-sweep']
        with patch.object(collector, 'DEFAULT_EXPERIMENTS', names):
            groups = dict(collector.default_report_groups(self.root, self.database))
        self.assertEqual(groups, {collector.DEFAULT_REPORT: ['hash-sweep'],
                                  collector.DEFAULT_THRESHOLD_REPORT: ['local-sweep', 'remote-sweep']})
        manifest_path, csv_path, excel = report_paths(collector.DEFAULT_THRESHOLD_REPORT, results_dir=self.root/'results')
        api = SimpleNamespace(runs=lambda project, **kwargs: [remote_run, shared_run, wrong_threshold])
        with patch('wandb.Api', return_value=api):
            collector.main(root=self.root, experiment=collector.DEFAULT_THRESHOLD_REPORT,
                           experiments=groups[collector.DEFAULT_THRESHOLD_REPORT], excel_path=excel)
        rows = read_csv_rows(csv_path, load_manifest(manifest_path))
        self.assertEqual(len(rows), 20)
        self.assertEqual(rows[remote['id'], 'retrieval_z2_t4']['Eval Return'], '2000.0')
        rejected = rows[remote['id'], 'retrieval_z2p5_t16']
        self.assertEqual((rejected['State'], rejected[THRESHOLD_COLUMN]), ('invalid', '2.5'))
        self.assertIn(THRESHOLD_AXIS, rejected['Notes'])
        with excel.open('rb') as stream:
            workbook = load_workbook(stream, data_only=True)
        self.assertEqual(workbook.sheetnames, ['전체 비교', '중간 비교', '게임별 비교', 'GPU·시드별 점수', '실행 상세', '집계 기준'])
        self.assertEqual(workbook['전체 비교']['C4'].value, THRESHOLD_AXIS)
        self.assertEqual(workbook['실행 상세']['E6'].value, THRESHOLD_AXIS)
        details = list(workbook['실행 상세'].iter_rows(min_row=7, values_only=True))
        self.assertTrue(any(row[1] == 'A6000' and row[4] == 2 and row[7] == 2000 for row in details))
        workbook.close()

        remote['threshold_target_pairs'] = pairs[4:]
        retained = stage_specs({**remote, 'config': effective_config(remote)}, pairs[4:], False, axis=THRESHOLD_AXIS)
        remote['plan'] = {stage['key']: remote['plan'][stage['key']] for stage in retained}
        trimmed = build_manifest({remote['id']: remote}, self.root, gpu_type=None, experiment='remote-sweep')
        self.assertEqual(merge_manifests([trimmed, separate[0]], collector.DEFAULT_THRESHOLD_REPORT)['pairs'], pairs)
        atomic_text(remote_path, json.dumps(trimmed))
        collector.main(root=self.root, experiment=collector.DEFAULT_THRESHOLD_REPORT, offline=True,
                       experiments=groups[collector.DEFAULT_THRESHOLD_REPORT], excel_path=excel)
        merged = load_manifest(manifest_path)
        rows = read_csv_rows(csv_path, merged)
        self.assertEqual(len(rows), 16)
        self.assertNotIn((remote['id'], 'retrieval_z2_t4'), rows)
        self.assertEqual(rows[remote['id'], 'retrieval_z3_t4']['Eval Return'], '2100.0')
        counts = report.aggregate(merged, rows)['expected_counts']
        self.assertEqual((counts['z2 / t4'], counts['z3 / t4']), (1, 2))

    def test_online_excel_fills_missing_reference_from_external_baseline_for_exact_snapshot(self):
        retrieval = [self.fake_run(key=stage, run_id=stage) for stage in ('retrieval_h9_t4', 'retrieval_h10_t4')]
        baseline = self.fake_run(key='baseline', run_id='earlier-baseline', score=700,
                                 resume='/another/server/STORM-1/ckpt/j0-shared/shared_warmup_50100')
        wrong = self.fake_run(key='baseline', run_id='wrong-snapshot', score=9999,
                              resume='/another/server/STORM-1/ckpt/j0-shared/shared_warmup_50101')
        wrong_gpu = self.fake_run(key='baseline', run_id='wrong-gpu', score=9999, gpu='NVIDIA RTX A6000')
        before_sweep = self.fake_run(identity='j2', key='baseline', run_id='before-sweep', score=500,
                                     resume='/another/server/STORM-1/ckpt/j2-shared/shared_warmup_50100')
        for run in (baseline, wrong, wrong_gpu, before_sweep):
            run.config['RunMetadata']['local_run_name'] = run.id
        wrong.created_at = wrong_gpu.created_at = '2026-11-25T07:00:00Z'
        baseline_queries = []

        def runs(project, *, filters, **kwargs):
            if filters.get('config.' + PREFIX + 'enable') is False:
                baseline_queries.append(filters)
                return [baseline, wrong, wrong_gpu, before_sweep, *retrieval]
            return retrieval

        excel = self.root/'results.xlsx'
        options = dict(root=self.root, queue_db=self.root/'no-local-queue.sqlite3',
                       manifest_path=self.manifest_path, excel_path=excel)
        with patch('wandb.Api', return_value=SimpleNamespace(runs=runs)):
            collector.main(**options)
            with excel.open('rb') as file:
                workbook = load_workbook(file)
            row = next(cells for cells in workbook['중간 비교'].rows
                       if cells[0].value == 'Alien' and cells[2].value == 3333)
            self.assertEqual(row[4].value, 700)
            self.assertIn('earlier-baseline', row[4].comment.text)
            details = list(workbook['실행 상세'].iter_rows(min_row=7, values_only=True))
            self.assertTrue(any(r[:4] == ('Frostbite', '3090', 3333, 'Baseline') and r[7] == 500
                                and 'before-sweep' in r[21] for r in details))
            self.assertEqual(baseline_queries[0]['config.RunMetadata.game'], {'$in': ['Alien', 'Frostbite']})
            self.assertEqual(baseline_queries[0]['config.RunMetadata.seed'], {'$in': [3333, 3334]})
            workbook.close()
            collector.main(offline=True, **options)
        self.assertEqual(len(baseline_queries), 1)

    def test_wandb_inspects_runs_during_listing(self):
        first = self.fake_run(run_id='first')
        second = self.fake_run(run_id='second')
        inspecting = Event()
        original_file = first.file

        def first_file(name):
            inspecting.set()
            return original_file(name)

        def runs(project, **kwargs):
            yield first
            self.assertTrue(inspecting.wait(timeout=5), 'Inspection did not start during W&B listing')
            yield second
            yield first

        first.file = first_file
        self.assertEqual(collector.parse_args(['--excel']).workers, 100)
        remote, issues = collector.fetch_results(self.manifest, self.jobs, self.root, api=SimpleNamespace(runs=runs))
        self.assertEqual([row['Run ID'] for row in remote['j0', 'retrieval_h9_t4']], ['first', 'second'])
        self.assertFalse(issues)

    def test_failed_wandb_run_with_score_is_not_complete_and_retry_scores_are_not_averaged(self):
        job,stage=self.job_stage()
        failed=collector.classify_run(self.fake_run(state='crashed'),job,stage,self.manifest,self.root)
        self.assertEqual(failed['State'],'failed')
        self.assertNotIn('Eval Return',failed)
        first=collector.classify_run(self.fake_run(run_id='first',score=10),job,stage,self.manifest,self.root)
        latest=collector.classify_run(self.fake_run(run_id='latest',score=100),job,stage,self.manifest,self.root)
        latest['Created At']='2026-11-24T09:00:00+00:00'
        rows=collector.collect_rows(self.manifest,self.jobs,self.root,remote={('j0','retrieval_h9_t4'):[first,latest]})
        result=next(row for row in rows if row['Job ID']=='j0' and row['Stage']=='retrieval_h9_t4')
        self.assertEqual(result['Eval Return'],100)
        self.assertEqual(result['Attempt Count'],2)

    def test_foreign_or_duplicate_csv_is_rejected(self):
        row=dict(next(expected_rows(self.manifest))[2],State='pending')
        path=self.root/'input.csv'
        def write(rows):
            with path.open('w',newline='') as target:
                writer=csv.DictWriter(target,fieldnames=FIELDS)
                writer.writeheader();writer.writerows(rows)
        write([row,row])
        with self.assertRaisesRegex(ValueError,'Duplicate'):read_csv_rows(path,self.manifest)
        write([{**row,'Campaign ID':'previous-study'}])
        with self.assertRaisesRegex(ValueError,'another'):read_csv_rows(path,self.manifest)

    def test_final_wandb_score_requires_checkpoint_and_all_episode_returns(self):
        job,stage=self.job_stage()
        bad=self.fake_run()
        bad.summary['eval/checkpoint_step']=50000
        with self.assertRaises(ValueError):collector.classify_run(bad,job,stage,self.manifest,self.root)
        bad=self.fake_run()
        del bad.summary['eval/bf16/episode_return_19']
        with self.assertRaises(ValueError):collector.classify_run(bad,job,stage,self.manifest,self.root)

    def test_ctrl_c_finished_wandb_run_without_final_eval_keeps_queue_retry_pending(self):
        job,stage=self.job_stage()
        stopped=self.fake_run()
        stopped.summary={}
        candidate=collector.classify_run(stopped,job,stage,self.manifest,self.root)
        self.assertEqual(candidate['State'],'interrupted')
        self.assertNotIn('Eval Return',candidate)
        rows=collector.collect_rows(self.manifest,self.jobs,self.root,remote={('j0',stage['key']):[candidate]})
        result=next(r for r in rows if r['Job ID']=='j0' and r['Stage']==stage['key'])
        self.assertEqual(result['State'],'pending')
        self.assertIsNone(result['Eval Return'])

    def test_populated_workbook_has_global_metric_heatmaps_and_correct_common_game_scores(self):
        rows=self.completed_rows({'j0','j2','j3'})
        rows['j1','retrieval_h9_t4'].update(collector.evaluation_fields(999999,[999999]*20,'bf16',100000,20,0,self.manifest))
        data=report.aggregate(self.manifest,rows)
        wb=report.build_workbook(self.manifest,data,self.manifest_path)
        path=self.root/'complete.xlsx'
        wb.save(path)
        wb=load_workbook(path,data_only=True)
        ws=wb['전체 비교']
        first=next(row for row in ws.iter_rows(min_row=5,max_row=17,values_only=True) if row[2:4]==(9,4))
        self.assertEqual(first[4],'4 / 4')
        self.assertEqual(first[9:11],(1100,1600))
        self.assertAlmostEqual(ws['B23'].value,data['metrics']['h9 / t4']['mean'])
        self.assertAlmostEqual(ws['H23'].value,data['metrics']['h9 / t4']['median'])
        self.assertAlmostEqual(ws['B33'].value,data['metrics']['h9 / t4']['iqm'])
        self.assertAlmostEqual(ws['H33'].value,data['metrics']['h9 / t4']['gap'])
        self.assertIn('사용 표본 3/4개',ws['A3'].value)
        # The unmatched high score appears in the run details and progress count.
        self.assertEqual(data['stats']['Alien','h9 / t4']['n'],2)
        self.assertEqual(set(data['ranks'].values()),{1})

    def test_export_cells_do_not_interpret_notes_as_excel_formulas(self):
        rows=self.completed_rows(set())
        rows['j0','retrieval_h9_t4']['Notes']='=1+1'
        wb=report.build_workbook(self.manifest,report.aggregate(self.manifest,rows),self.manifest_path)
        cell=wb['실행 상세']['P7']
        self.assertEqual(cell.value,'=1+1')
        self.assertEqual(cell.data_type,'s')

    def test_named_experiments_infer_separate_grids_and_report_paths(self):
        for identity,name,pairs in [('j0','grid-a',GRID),('j1','grid-b',[[7,2],[14,32]])]:
            self.jobs[identity]['experiment_id']=name
            self.jobs[identity]['overrides'][PREFIX+'hash_target_pairs']=pairs
            with sqlite3.connect(self.database) as db:
                db.execute('UPDATE jobs SET payload=? WHERE id=?',(json.dumps(self.jobs[identity]),identity))
            output=collector.main(offline=True,root=self.root,experiment=name)
            manifest,csv_path,excel_path=report_paths(name,results_dir=self.root/'results')
            self.assertEqual(output,csv_path)
            cohort=load_manifest(manifest)
            self.assertEqual(cohort['pairs'],pairs)
            self.assertEqual([job['id'] for job in cohort['jobs']],[identity])
            self.assertEqual(len(read_csv_rows(output,cohort)),len(pairs)+1)
            report.main(csv_path,excel_path,manifest_path=manifest,experiment=name)
            self.assertTrue(excel_path.is_file())
        names=dict(list_experiments(read_jobs(self.database),self.root/'results'))
        self.assertEqual(names,{'grid-a':1,'grid-b':1})
        path=report_paths('grid-a',results_dir=self.root/'results')[0]
        before=path.read_bytes()
        # Queue jobs from another experiment never extend an already saved scope.
        collector.main(offline=True,root=self.root,experiment='grid-a')
        self.assertEqual(before,path.read_bytes())

    def test_cli_uses_configured_experiment_unless_explicitly_overridden(self):
        defaults = collector.DEFAULT_EXPERIMENTS
        alternate = 'grid-alternate'
        anchor = self.jobs['j0']
        replacement_name = next(name for name in defaults if 'retrieval-only' in name)
        replacement = self.add_job('replacement', anchor['game'], anchor['gpu_type'], anchor['seed'])
        replacement.update(warmup_source=anchor['warmup_source'], resume_warmup=anchor['resume_warmup'])
        experiment_jobs = {defaults[0]: anchor, replacement_name: replacement}
        for index, name in enumerate(defaults):
            if name not in experiment_jobs:
                experiment_jobs[name] = self.add_job(f'default-{index}', 'Alien', '3090', 4000 + index)
        with sqlite3.connect(self.database) as db:
            for name, job in {**experiment_jobs, alternate: self.jobs['j1']}.items():
                job['experiment_id'] = name
                if 'retrieval-only' in name:
                    job['overrides'][PREFIX+'enable'] = ['retrieval']
                db.execute('UPDATE jobs SET payload=? WHERE id=?', (json.dumps(job), job['id']))
            db.execute("UPDATE jobs SET status='paused' WHERE id=?", (anchor['id'],))
        _, _, baseline = self.write_local(key='baseline', score=900)
        collector.main(offline=True, root=self.root, experiment=defaults[0])
        (baseline/'final_evaluation.json').unlink()
        self.manifest = build_manifest(self.jobs, self.root, experiment=replacement_name)
        self.write_local(identity='replacement', score=1200)
        self.write_local(identity='replacement', key='retrieval_h9_t8', score=1300)

        command = [sys.executable, '-B', 'classify_wandb_runs.py', '--offline', '--excel', '--root', str(self.root)]
        result = subprocess.run(command, cwd=ROOT/'results', capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest, csv_path, excel_path = report_paths(collector.DEFAULT_REPORT, results_dir=self.root/'results')
        combined = load_manifest(manifest)
        self.assertEqual(combined['experiment_names'], defaults)
        self.assertEqual({job['id'] for job in combined['jobs']}, {job['id'] for job in experiment_jobs.values()})
        rows = read_csv_rows(csv_path, combined)
        self.assertNotIn(('replacement', 'baseline'), rows)
        self.assertEqual(rows['j0', 'retrieval_h9_t4']['State'], 'paused')
        data = report.aggregate(combined, rows)
        self.assertEqual(len(data['jobs']), len(defaults) - 1)
        self.assertEqual(data['records']['j0', 'Baseline']['Eval Return'], 900)
        self.assertEqual(data['records']['j0', 'h9 / t4']['Eval Return'], 1200)
        self.assertEqual(data['records']['j0', 'h9 / t8']['Eval Return'], 1300)
        self.assertIn(('replacement', 'retrieval_h9_t4'), data['included'])
        self.assertNotIn(('j0', 'retrieval_h9_t4'), data['included'])
        workbook = load_workbook(excel_path, data_only=True)
        self.assertIn('사용 표본 1/', workbook['중간 비교']['A2'].value)
        details = list(workbook['실행 상세'].iter_rows(min_row=7, values_only=True))
        self.assertEqual(len(details), len(report.aggregate(combined, rows, warmup_scores={})['records']))
        self.assertIn(f'3/{len(data["records"])} completed branches', result.stdout)
        anchor_details = [row for row in details if row[:3] == ('Alien', '3090', 3333)]
        self.assertEqual(len(anchor_details), len(GRID) + 1)
        by_setting = {row[3]: (row[6], row[7], row[17]) for row in anchor_details}
        self.assertEqual(by_setting['h9 / t4'], ('완료', 1200, 'replacement'))
        self.assertEqual(by_setting['h9 / t8'], ('완료', 1300, 'replacement'))
        self.assertEqual(by_setting['h9 / t16'], ('대기', None, 'replacement'))

        result = subprocess.run(command + ['--experiment', alternate], cwd=ROOT/'results', capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest, csv_path, excel_path = report_paths(alternate, results_dir=self.root/'results')
        self.assertEqual([job['id'] for job in load_manifest(manifest)['jobs']], ['j1'])
        self.assertTrue(csv_path.is_file())
        self.assertTrue(excel_path.is_file())
        legacy_manifest, _, _ = report_paths(results_dir=self.root/'results')
        self.assertFalse(legacy_manifest.exists())

    def test_combined_report_adds_local_gpu_to_remote_frozen_scope_offline(self):
        experiment = 'combined'
        old_names = ['remote-original', 'remote-additions']
        local_name = 'local-a6000'
        local = self.jobs['j3']
        local['experiment_id'] = local_name
        local['overrides'][PREFIX + 'enable'] = ['retrieval']
        with sqlite3.connect(self.database) as db:
            db.execute('UPDATE jobs SET payload=? WHERE id=?', (json.dumps(local), local['id']))
        self.write_local(identity=local['id'], score=1200)

        remote_root = self.root / 'remote'
        old = build_manifest({name: self.jobs[name] for name in ('j0', 'j2')}, remote_root,
                             gpu_type='3090', experiment=None)
        old['experiment_name'] = experiment
        old['experiment_names'] = old_names
        results_dir = self.root / 'results'
        manifest_path, output, excel = report_paths(experiment, results_dir=results_dir)
        atomic_text(manifest_path, json.dumps(old))
        with output.open('w', newline='') as target:
            writer = csv.DictWriter(target, fieldnames=FIELDS)
            writer.writeheader()
            for _, _, row in expected_rows(old):
                if row['Stage'] == 'retrieval_h9_t4':
                    row.update(collector.evaluation_fields(1500, [1500] * 20, 'bf16', 100000, 20, 0, old))
                    writer.writerow(row)
        allocation = Workbook()
        sheet = allocation.active
        sheet.title = '게임 배정'
        sheet.append(('GPU', '게임'))
        sheet.append(('A6000', 'Alien'))
        sheet.append(('3090', 'Frostbite'))
        allocation.save(results_dir / GPU_ALLOCATION_FILE)

        collector.main(offline=True, root=self.root, experiment=experiment,
                       experiments=[*old_names, local_name], excel_path=excel)
        combined = load_manifest(manifest_path)
        self.assertEqual(combined['experiment_names'], [*old_names, local_name])
        self.assertEqual(next(job for job in combined['jobs'] if job['id'] == local['id'])['source_root'],
                         str(self.root))
        rows = read_csv_rows(output, combined)
        stage = 'retrieval_h9_t4'
        self.assertEqual(rows['j2', stage]['Eval Return'], '1500.0')
        self.assertEqual(rows['j3', stage]['Eval Return'], '1200.0')
        self.assertEqual(rows['j3', stage]['Source'], 'local')
        self.assertNotIn(('j0', stage), rows)
        self.assertNotIn(('j3', 'baseline'), rows)
        self.assertTrue(excel.is_file())
        report.main(output, excel, manifest_path=manifest_path, experiment=experiment)

    def test_named_report_rejects_new_jobs_reusing_an_already_frozen_name(self):
        self.jobs['j0']['experiment_id']='fixed'
        with sqlite3.connect(self.database) as db:
            db.execute('UPDATE jobs SET payload=? WHERE id=?',(json.dumps(self.jobs['j0']),'j0'))
        collector.main(offline=True,root=self.root,experiment='fixed')
        future=self.add_job('future','Alien','3090',7777)
        future['experiment_id']='fixed'
        with sqlite3.connect(self.database) as db:
            db.execute('UPDATE jobs SET payload=? WHERE id=?',(json.dumps(future),'future'))
        with self.assertRaisesRegex(ValueError,'reused'):
            collector.main(offline=True,root=self.root,experiment='fixed')

    def test_experiment_name_cannot_escape_the_report_directory(self):
        for name in ['../other','/tmp/other','','has space']:
            with self.assertRaises(ValueError):report_paths(name,results_dir=self.root)

    def test_offline_export_shows_one_setting_without_ranking_it(self):
        self.write_local(score=1234)
        # A historical same-game result has a different directory and cannot enter.
        old=self.root/'runs/Alien-old-study'
        old.mkdir(parents=True)
        (old/'final_evaluation.json').write_text(json.dumps(dict(episode_avg_return=999999)))
        csv_path=self.root/'grid.csv'
        output=self.root/'grid.xlsx'
        collector.main(output_path=csv_path,offline=True,manifest_path=self.manifest_path,root=self.root,excel_path=output)
        wb=load_workbook(output,data_only=True)
        ws=wb['전체 비교']
        self.assertEqual([cell.value for cell in ws[4]][:9],['순위','설정','hash_bits','target','완료 / 예정','Mean HNS','Median HNS','IQM','Optimality Gap'])
        self.assertEqual(ws.max_column,11)
        self.assertEqual(len(ws.conditional_formatting),4)
        self.assertEqual(len(ws._charts),0)
        self.assertIn('1/2게임 | 조합 간 순위 대기',ws['A3'].value)
        self.assertEqual([ws[cell].value for cell in ('B6','E6','J6')],[report.WARMUP_REFERENCE,'0 / 1',None])
        self.assertEqual([ws[cell].value for cell in ('A7','B7','E7','J7')],['—','h9 / t4','1 / 4',1234])
        self.assertAlmostEqual(ws['F7'].value,report.hns('Alien',1234))
        for row in ws.iter_rows(min_row=8,max_row=18,min_col=6,max_col=11):
            self.assertTrue(all(cell.value is None for cell in row))
        interim=wb['중간 비교']
        self.assertIn('조합 간 순위 대기',interim['A2'].value)
        self.assertEqual([interim[cell].value for cell in ('B5','A6','B6','E11','F11')],
                         [report.WARMUP_REFERENCE,'—','h9 / t4',None,1234])
        details=list(wb['실행 상세'].iter_rows(min_row=7,values_only=True))
        self.assertEqual(len(details),52)
        self.assertEqual([row[7] for row in details if row[7] is not None],[1234])
        self.assertEqual(wb.sheetnames,['전체 비교','중간 비교','게임별 비교','GPU·시드별 점수','실행 상세','집계 기준'])


class NamedQueueTests(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root=Path(self.directory.name)
        self.queue=TrainingQueue(self.root/'training_queue')
        self.spec=dict(game='Alien',seed=6000,gpu_type='A6000',config_text='config snapshot',
                       overrides={PREFIX+'hash_target_pairs':[[9,4]]},experiment_id='grid-a')

    def test_distinct_experiments_are_separate_but_repeating_one_is_idempotent(self):
        first,skipped=self.queue.enqueue_jobs([self.spec])
        self.assertEqual((len(first),skipped),(1,0))
        repeat,skipped=self.queue.enqueue_jobs([self.spec])
        self.assertEqual((repeat,skipped),([],1))
        other,skipped=self.queue.enqueue_jobs([{**self.spec,'experiment_id':'grid-b'}])
        self.assertEqual((len(other),skipped),(1,0))
        self.assertNotEqual(first[0]['id'],other[0]['id'])
        self.queue.finish(first[0]['id'],'completed')
        repeat,skipped=self.queue.enqueue_jobs([self.spec])
        self.assertEqual((repeat,skipped),([],1))

    def test_existing_name_cannot_be_reused_for_another_grid_or_membership(self):
        self.queue.enqueue_jobs([self.spec])
        altered=deepcopy(self.spec)
        altered['overrides'][PREFIX+'hash_target_pairs']=[[12,16]]
        with self.assertRaisesRegex(ValueError,'another job set'):self.queue.enqueue_jobs([altered])
        with self.assertRaisesRegex(ValueError,'another job set'):
            self.queue.enqueue_jobs([self.spec,{**self.spec,'game':'Pong'}])
        self.assertEqual(len(self.queue.jobs(statuses=None)),1)

    def test_removed_named_jobs_do_not_get_silently_recreated(self):
        self.queue.enqueue_jobs([self.spec])
        with self.queue.connect() as db:db.execute('DELETE FROM jobs')
        with self.assertRaisesRegex(ValueError,'removed'):self.queue.enqueue_jobs([self.spec])

    def test_saved_report_alias_reserves_its_name_without_modifying_running_jobs(self):
        path=self.root/'results/experiments/grid-a/manifest.json'
        path.parent.mkdir(parents=True)
        path.write_text('{}')
        with self.assertRaisesRegex(ValueError,'saved report'):self.queue.enqueue_jobs([self.spec])
        self.assertEqual(self.queue.jobs(statuses=None),[])


if __name__=='__main__':
    unittest.main()
