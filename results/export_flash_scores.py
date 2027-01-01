"""A. Refresh the editable ICML score book from finished W&B runs (storm environment)."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import csv
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import sqlite3
from statistics import fmean, median, stdev
import sys
import tempfile
from types import SimpleNamespace

import yaml
from openpyxl import Workbook, load_workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT.parent
sys.path[:0] = [str(ROOT), str(HOME)]
from queue_train import canonical_game, pair_key, read_seed_files, screening_overrides
from collect_warmup_scores import TARGET_STEP, arguments, path_key, read_json
from training_branches import RETRIEVAL_EXPERIMENTS


REFERENCE_SCORES = {
    'Alien': (227.8, 7127.7, 984), 'Amidar': (5.8, 1719.5, 205),
    'Assault': (222.4, 742.0, 801), 'Asterix': (210.0, 8503.3, 1028),
    'BankHeist': (14.2, 753.1, 641), 'BattleZone': (2360.0, 37187.5, 13540),
    'Boxing': (0.1, 12.1, 80), 'Breakout': (1.7, 30.5, 16),
    'ChopperCommand': (811.0, 7387.8, 1888), 'CrazyClimber': (10780.5, 35829.4, 66776),
    'DemonAttack': (152.1, 1971.0, 165), 'Freeway': (0.0, 29.6, 34),
    'Frostbite': (65.2, 4334.7, 1316), 'Gopher': (257.6, 2412.5, 8240),
    'Hero': (1027.0, 30826.4, 11044), 'Jamesbond': (29.0, 302.8, 509),
    'Kangaroo': (52.0, 3035.0, 4208), 'Krull': (1598.0, 2665.5, 8413),
    'KungFuMaster': (258.5, 22736.3, 26182), 'MsPacman': (307.3, 6951.6, 2673),
    'Pong': (-20.7, 14.6, 11), 'PrivateEye': (24.9, 69571.3, 7781),
    'Qbert': (163.9, 13455.0, 4522), 'RoadRunner': (11.5, 7845.0, 17564),
    'Seaquest': (68.4, 42054.7, 525), 'UpNDown': (533.4, 11693.2, 7985),
}


BOOK = HOME / 'ICML_paper/experiment/flash_scores.xlsx'
SOURCE_DIR = Path(__file__).resolve().parent / 'flash_scores_sources'
PROJECTS = {'STORM': 'STORM', 'DRAMA': 'Mamba_dreamer', 'TWISTER': 'nnet'}
METHODS = {'baseline': 'Baseline', 'retrieval': 'Full FLASH', 'target1': 'No neighbor',
           'value': 'Absolute value', 'add': 'Additive', 'randomneighor': 'Random neighbors',
           'td_error_only': 'TD-error only', 'separate': 'Separate replay'}
GAMES = tuple(REFERENCE_SCORES)
BRANCHES = {m: tuple(METHODS) if m == 'STORM' else ('baseline', 'retrieval') for m in PROJECTS}


EVALUATION = dict(checkpoint_step=100000, episodes=20, seed=0, precision='bf16', sample_max_steps=102000)
MANIFEST = {'evaluation': EVALUATION}
# First revision containing enqueue_flash.py (dce6c67). GPU servers enqueued
# independently, so a single host's enqueue timestamp cannot identify the batch.
FLASH_START = datetime(2026, 12, 19, 5, 32, 55, tzinfo=timezone.utc)
THRESHOLD_STAGE = 'retrieval_z3p5_t4'
HASH_STAGE = 'retrieval_h10_t4'


FILTERS = {
    'STORM': {'$or': [
        {'config.JointTrainAgent.Retrieval.enable': False,
         'createdAt': {'$gte': '2026-11-20T00:00:00Z'}},
        {'createdAt': {'$gte': FLASH_START.isoformat()},
         'config.JointTrainAgent.Retrieval.hash_method': 'pca_itq',
         'config.JointTrainAgent.Retrieval.hash_bits': 10,
         'config.JointTrainAgent.Retrieval.target': {'$in': [1, 4]}}]},
    'DRAMA': {'config.DramaQueue.stage': {'$in': ['baseline', 'retrieval']}},
    'TWISTER': {'displayName': {'$regex': 'queue-.*_[XO]/atari100k-'}},
}
CACHE = Path.home() / '.cache/flash-paper/launches'
FLAGS = {'--resume_from', '--branch_experiment', '-config_path', '-n', '-seed', '-env_name',
         '--checkpoint', '--seed', '--mode'}


# STORM evaluation protocol and active retrieval settings.
SETTINGS = dict(hash_method="pca_itq", use_pca=True, hash_bits=10, target=4, trigger_mode="z_score",
                z_score_threshold=3.5, additive_z_score_threshold=4.0, td_error_z_score_threshold=3.5,
                score_combination="multiply", value_signal="value_diff", neighbor_source="retrieval",
                anchor_offset=-2, anchor_weight_r=1, warmup_steps=TARGET_STEP)
EVAL = dict(SampleMaxSteps=EVALUATION["sample_max_steps"], FinalEvalStep=EVALUATION["checkpoint_step"],
            EvalEpisodes=EVALUATION["episodes"], EvalSeed=EVALUATION["seed"])


def retrieval_signature(ret):
    """Compare the active scoring rule, ignoring thresholds unused by this branch."""
    mode = ret.get("score_combination", "multiply")
    threshold = {"multiply": "z_score_threshold", "add": "additive_z_score_threshold",
                 "td_error_only": "td_error_z_score_threshold"}.get(mode)
    return (ret.get("hash_method", "pca"), ret.get("use_pca"), ret.get("hash_bits"), ret.get("target"),
            ret.get("trigger_mode"), mode, ret.get(threshold), ret.get("neighbor_source", "retrieval"),
            None if mode == "td_error_only" else ret.get("value_signal", "value_diff"),
            ret.get("anchor_offset"), ret.get("anchor_weight_r"), ret.get("warmup_steps"),
            ret.get("replay_schedule", "immediate"))


VARIANTS = {retrieval_signature({**SETTINGS, **RETRIEVAL_EXPERIMENTS[name]}): name for name in BRANCHES['STORM'] if name != 'baseline'}


def variant(training, ret):
    if (not ret.get("enable") or training.get("EvalMode") not in ("active", "final_only")
            or training.get("EvalPrecision") not in ("both", "bf16")
            or any(training.get(k) != v for k, v in EVAL.items())):
        return None
    return VARIANTS.get(retrieval_signature(ret))


# Read-only validation of frozen campaign manifests and result CSVs.
DEFAULT_REPORT = 'hash-grid-anchor-rehash-combined'
DEFAULT_THRESHOLD_REPORT = 'threshold-target-combined'


SCHEMA_VERSION = 1
THRESHOLD_AXIS = 'z_score_threshold'
THRESHOLD_COLUMN = 'Z-score Threshold'
STATIC_FIELDS = ['Schema Version', 'Campaign ID', 'Job ID', 'Stage', 'Game', 'GPU Type', 'Seed',
                 'Setting', 'Hash Bits', 'Retrieval Target', 'Warmup ID', 'Warmup Directory',
                 'Resume Warmup', 'Actual Warmup Step', 'Local Run Name', 'Config SHA256']


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def number(value):
    if isinstance(value, bool) or value in (None, ''):
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def get(config, key, default=None):
    if key in config:
        return config[key]
    node = config
    for part in key.split('.'):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def stage_config(job, stage):
    conf = deepcopy(job['config'])
    ret = conf['JointTrainAgent']['Retrieval']
    ret.update(enable=stage['key'] != 'baseline', save_warmup=False,
               warmup_offset_pairs=[], hash_target_pairs=[])
    if stage['key'] != 'baseline':
        ret.update(hash_bits=stage['hash_bits'], target=stage['target'])
        if THRESHOLD_AXIS in stage:
            ret[THRESHOLD_AXIS] = stage[THRESHOLD_AXIS]
    return conf


def read_jobs(database):
    """Do not instantiate TrainingQueue: reporting must never recover/claim/mutate jobs."""
    database = Path(database).resolve()
    with sqlite3.connect(database.as_uri() + '?mode=ro', uri=True, timeout=10) as db:
        rows = db.execute('SELECT id,status,payload,created,worker FROM jobs ORDER BY seq').fetchall()
    return {identity: dict(json.loads(payload), status=status, created=created, worker=worker)
            for identity, status, payload, created, worker in rows}


def evaluation_fields(score, returns, precision, step, episodes, seed, manifest):
    required = manifest['evaluation']
    value = number(score)
    if value is None or number(step) != required['checkpoint_step'] or precision != required['precision']:
        raise ValueError('Missing final score or incompatible evaluation checkpoint/precision')
    if number(episodes) != required['episodes'] or number(seed) != required['seed']:
        raise ValueError('Incompatible evaluation episodes/seed')
    if len(returns) != required['episodes'] or any(number(v) is None for v in returns):
        raise ValueError('Final evaluation does not contain all episode returns')
    returns = [float(v) for v in returns]
    if not math.isclose(value, fmean(returns), rel_tol=1e-6, abs_tol=1e-5):
        raise ValueError('Final score disagrees with its episode returns')
    return {'State': 'completed', 'Eval Return': value, 'Eval Checkpoint Step': int(step),
            'Eval Precision': precision, 'Eval Episodes': len(returns), 'Eval Seed': int(seed),
            'Episode SD': stdev(returns) if len(returns) > 1 else None}


def load_manifest(path):
    manifest = json.loads(Path(path).read_text(encoding='utf-8'))
    if manifest.get('schema_version') != SCHEMA_VERSION or not manifest.get('jobs'):
        raise ValueError('Unsupported/empty hash-target campaign manifest')
    body = {key: manifest[key] for key in ('schema_version', 'root', 'pairs', 'evaluation', 'jobs')}
    if 'axis' in manifest:
        if manifest['axis'] != THRESHOLD_AXIS:
            raise ValueError(f'Unsupported campaign axis: {manifest["axis"]}')
        body['axis'] = manifest['axis']
    if manifest.get('campaign_id') != 'hash-grid-' + digest(body)[:16]:
        raise ValueError('Campaign manifest was modified; create a new manifest for a new experiment')
    return manifest


def expected_rows(manifest):
    for job in manifest['jobs']:
        for stage in job['stages']:
            row = dict(zip(STATIC_FIELDS, [SCHEMA_VERSION, manifest['campaign_id'], job['id'], stage['key'],
                       job['game'], job['gpu_type'], job['seed'], stage['setting'], stage['hash_bits'],
                       stage['target'], job['warmup_id'], job['warmup_source'], job['resume_warmup'],
                       job['warmup_step'], stage['local_name'], digest(stage_config(job, stage))]))
            if manifest.get('axis') == THRESHOLD_AXIS:
                row[THRESHOLD_COLUMN] = stage.get(THRESHOLD_AXIS)
            yield job, stage, row


def validate_row(row, expected, manifest):
    for key in expected:
        if str(row.get(key) if row.get(key) is not None else '') != str(expected.get(key) if expected.get(key) is not None else ''):
            raise ValueError(f'CSV row outside the frozen experiment: {key}')
    if row.get('State') == 'completed':
        evaluation = manifest['evaluation']
        if number(row.get('Eval Return')) is None:
            raise ValueError('Completed row has no finite score')
        for column, key in [('Eval Checkpoint Step', 'checkpoint_step'), ('Eval Episodes', 'episodes'), ('Eval Seed', 'seed')]:
            if number(row.get(column)) != evaluation[key]:
                raise ValueError(f'Completed row has incompatible {column}')
        if row.get('Eval Precision') != evaluation['precision']:
            raise ValueError('Completed row has incompatible precision')


def read_csv_rows(path, manifest, *, allow_missing=False):
    path = Path(path)
    if not path.exists() and allow_missing:
        return {}
    expected = {(row['Job ID'], row['Stage']): row for _, _, row in expected_rows(manifest)}
    result = {}
    with path.open(newline='', encoding='utf-8-sig') as source:
        reader = csv.DictReader(source)
        columns = {*STATIC_FIELDS, THRESHOLD_COLUMN} if manifest.get('axis') == THRESHOLD_AXIS else set(STATIC_FIELDS)
        if not columns <= set(reader.fieldnames or []):
            raise ValueError('Unsupported campaign CSV header. Check the frozen sweep data.')
        for row in reader:
            key = (row.get('Job ID'), row.get('Stage'))
            if key not in expected or row.get('Campaign ID') != manifest['campaign_id']:
                raise ValueError('CSV contains results from another campaign')
            if key in result:
                raise ValueError(f'Duplicate CSV observation: {key}')
            validate_row(row, expected[key], manifest)
            result[key] = row
    return result


ITQ_EXPERIMENTS = {
    'A6000': 'a6000-h10-t4-pca-itq',
    '3090': 'h10-t4-pca-itq-3090-20261208',
}


PAIR_FIELDS = (
    'gpu_type', 'game', 'seed', 'warmup_checkpoint', 'pair_status',
    'pca_experiment', 'pca_job_id', 'pca_status', 'pca_return', 'pca_hns',
    'itq_experiment', 'itq_job_id', 'itq_status', 'itq_return', 'itq_hns',
    'delta_return', 'delta_hns', 'notes',
)
SCORE_FIELDS = ('pca_return', 'pca_hns', 'itq_return', 'itq_hns', 'delta_return', 'delta_hns')


def read_pairs(path, gpu, experiment):
    rows = {}
    with path.open(newline='', encoding='utf-8') as source:
        reader = csv.DictReader(source, strict=True)
        if reader.fieldnames != list(PAIR_FIELDS):
            raise ValueError(f'{path}: unexpected comparison CSV columns')
        for row in reader:
            location = f'{path}:{reader.line_num}'
            if None in row or None in row.values():
                raise ValueError(f'{location}: malformed comparison row')
            if row['gpu_type'] != gpu or row['itq_experiment'] != experiment:
                raise ValueError(f'{location}: expected {gpu} GPU and {experiment} experiment')
            try:
                row['seed'] = int(row['seed'])
            except ValueError as error:
                raise ValueError(f'{location}: invalid seed') from error
            key = row['game'], row['seed']
            if key in rows:
                raise ValueError(f'{location}: duplicate game and seed {key}')
            for field in SCORE_FIELDS:
                raw_score = row[field]
                row[field] = number(raw_score)
                if row[field] is None and (raw_score or row['pair_status'] == 'paired'):
                    raise ValueError(f'{location}: missing or invalid {field}')
            rows[key] = row
    return list(rows.values())


# Validate W&B and local runs against their exact queue and warmup identity.
def wandb_evaluation(run, manifest):
    precision = manifest['evaluation']['precision']
    summary = run.summary
    score = summary.get(f'eval/{precision}/episode_avg_return', summary.get('eval/episode_avg_return'))
    if number(score) is None or summary.get('eval/checkpoint_step') is None:
        # The queue's SIGTERM handler calls wandb.finish() before exiting 143.
        # W&B may therefore say finished even though no final evaluation occurred.
        return dict(State='interrupted', Notes='Run ended before final evaluation; awaiting queue continuation')
    returns = [summary.get(f'eval/{precision}/episode_return_{i}', summary.get(f'eval/episode_return_{i}'))
               for i in range(manifest['evaluation']['episodes'])]
    return evaluation_fields(score, returns, precision, summary.get('eval/checkpoint_step'),
                             get(run.config, 'JointTrainAgent.EvalEpisodes'), summary.get('eval/seed'), manifest)


def queue_jobs(root=ROOT):
    database = root / 'training_queue/queue.sqlite3'
    return read_jobs(database) if database.is_file() else {}


def flash_job(job, branch):
    return (job.get('flash_branch') == branch
            and job['created'] >= FLASH_START.timestamp()
            and list(job.get('plan') or {}) == [branch])


def matches_job(job, game, seed, warmup, branch):
    return (job['flash_branch'] == branch and job['game'] == game and job['seed'] == seed
            and path_key(job['resume_warmup'], 'ckpt', 'training_queue') == warmup)


@dataclass(frozen=True)
class Score:
    game: str
    seed: int
    warmup: str
    branch: str
    value: float
    source: str
    created: str = ''


def identity(game, seed, checkpoint):
    game = canonical_game(game)
    pair_key(game, seed)  # Validate training seed, including bool vs int.
    if game not in GAMES:
        raise ValueError(f'Unknown game {game}')
    warmup = path_key(checkpoint, 'ckpt', 'training_queue')
    if not warmup or not re.fullmatch(
            r'ckpt/[^/]+/shared_warmup_\d+|training_queue/imported_warmups/[^/]+/snapshot',
            warmup):
        raise ValueError('Missing shared warmup identity')
    return game, seed, warmup


def wandb_warmup(run):
    # Recent SDKs include command arguments in the paginated run data. Only
    # fetch the separate metadata file when the embedded copy is unavailable.
    writers = getattr(run, 'rawconfig', {}).get('_wandb', {}).get('e', {})
    launches = [w['args'] for w in writers.values() if w.get('args')]
    if not launches:
        metadata = run.metadata
        if not metadata or not metadata.get('args'):
            raise RuntimeError(f'Cannot retrieve W&B launch metadata for {run.id}')
        launches = [metadata['args']]
    meta = run.config['RunMetadata']
    paths = set()
    for args in launches:
        flags = arguments(args, {'--resume_from', '--branch_experiment', '-config_path',
                                 '-n', '-seed', '-env_name'})
        if (f"{flags.get('-n')}_{flags.get('--branch_experiment')}" != meta['local_run_name']
                or flags.get('-seed') != str(meta['seed'])
                or flags.get('-env_name') != f"ALE/{meta['game']}-v5"):
            raise ValueError('Launch arguments do not match the queue branch')
        checkpoint = flags.get('--resume_from')
        if checkpoint and Path(checkpoint).name.startswith('queue_resume_'):
            # queue_job.resume_command replaces --resume_from on retry, but
            # keeps the snapshot config and removes the rebuild flag.
            if Path(checkpoint).parent.name != meta['local_run_name']:
                raise ValueError('Retry belongs to another queue branch')
            checkpoint = str(Path(flags['-config_path']).parent)
        elif '--rebuild_retrieval_on_resume' not in args:
            raise ValueError('Not an enqueue_flash.py continuation')
        if not checkpoint or Path(flags['-config_path']) != Path(checkpoint) / 'config.yaml':
            raise ValueError('Missing or inconsistent pinned warmup')
        paths.add(path_key(checkpoint, 'ckpt', 'training_queue'))
    if len(paths) != 1:
        raise ValueError('Conflicting W&B warmup paths')
    return paths.pop()


def branch_for(training):
    retrieval = training.get('Retrieval') or {}
    if (training.get('EvalMode') != 'final_only' or training.get('EvalPrecision') != 'both'
            or retrieval.get('enable') is not True
            or retrieval.get('z_score_threshold') != SETTINGS['z_score_threshold']
            or retrieval.get('batch_size_reduction', 'retrieved') != 'retrieved'):
        return None
    # Keep the launcher's intentional changes (target1 and Additive's own threshold).
    return variant(training, retrieval)


def threshold_controls(results):
    """Read only validated Full FLASH rows from the frozen threshold/target sweep."""
    directory = results / 'experiments' / DEFAULT_THRESHOLD_REPORT
    manifest = load_manifest(directory / 'manifest.json')
    if (manifest.get('experiment_name') != DEFAULT_THRESHOLD_REPORT
            or manifest.get('axis') != THRESHOLD_AXIS or manifest['evaluation'] != EVALUATION):
        raise ValueError('Unexpected Full FLASH sweep or evaluation protocol')
    # This validates campaign ID, config digest, warmup, evaluation fields and score.
    rows = read_csv_rows(directory / 'runs.csv', manifest)
    for job in manifest['jobs']:
        for stage in job['stages']:
            if stage['key'] != THRESHOLD_STAGE:
                continue
            row = rows.get((job['id'], THRESHOLD_STAGE))
            if not row or row['State'] != 'completed':
                continue
            training = stage_config(job, stage)['JointTrainAgent']
            if branch_for(training) != 'retrieval':
                continue
            # The launcher resumes imported legacy snapshots via resume_warmup.
            # Match the actual checkpoint used, including its repository-relative path.
            key = identity(job['game'], job['seed'], job['resume_warmup'])
            source = f"sweep/{THRESHOLD_STAGE}/{row.get('Run ID') or job['id']}"
            yield Score(*key, 'retrieval', float(row['Eval Return']), source)


def hash_controls(results):
    """Read the ITQ arm of the h10/t4 comparison, never the original PCA scores."""
    manifest = load_manifest(results / 'experiments' / DEFAULT_REPORT / 'manifest.json')
    if manifest.get('experiment_name') != DEFAULT_REPORT or manifest['evaluation'] != EVALUATION:
        raise ValueError('Unexpected hash grid or evaluation protocol')
    grid = {job['id']: job for job in manifest['jobs']}
    for gpu, experiment in ITQ_EXPERIMENTS.items():
        path = results / 'hash_method_comparison' / f'{gpu}.csv'
        for row in read_pairs(path, gpu, experiment):
            if row['pair_status'] != 'paired' or row['itq_status'] != 'completed':
                continue
            # compare_hash_methods.compare_pair marks a pair only after verifying
            # both actual configs match except for hash_method. Recover the shared
            # settings from the frozen PCA job and check the exact resume snapshot.
            job = grid.get(row['pca_job_id'])
            key = identity(row['game'], row['seed'], row['warmup_checkpoint'])
            if (not job or job['gpu_type'] != gpu
                    or identity(job['game'], job['seed'], job['resume_warmup']) != key):
                raise ValueError(f'{path}: unverified hash comparison for {key}')
            stage = next((s for s in job['stages'] if s['key'] == HASH_STAGE), None)
            if stage is None:
                raise ValueError(f'{path}: missing {HASH_STAGE} for {key}')
            training = stage_config(job, stage)['JointTrainAgent']
            retrieval = training['Retrieval']
            if retrieval.get('hash_method', 'pca') != 'pca':
                raise ValueError(f'{path}: unexpected reference hash method for {key}')
            retrieval['hash_method'] = 'pca_itq'
            if branch_for(training) == 'retrieval':
                source = f"sweep/{HASH_STAGE}/{row['itq_job_id']}"
                yield Score(*key, 'retrieval', row['itq_return'], source)


def sweep_controls(root=ROOT, *, verbose=False):
    """Use the higher of two eligible sweep returns once per game/seed/warmup."""
    controls = {}
    for loader in (threshold_controls, hash_controls):
        seen = set()
        for score in loader(root / 'results'):
            key = score.game, score.seed, score.warmup
            if key in seen or score.branch != 'retrieval':
                raise ValueError(f'Unexpected or duplicate sweep control for {key}')
            seen.add(key)
            previous = controls.get(key)
            if previous is None or score.value > previous.value:
                controls[key] = score
            if verbose and previous is not None:
                print(f'Full FLASH {key}: {previous.source}={previous.value}, '
                      f'{score.source}={score.value}. Keeping {controls[key].source}.')
    return controls


def inspect_wandb_run(run, jobs):
    branch = branch_for(run.config.get('JointTrainAgent', {}))
    if not branch:
        return None
    meta = run.config.get('RunMetadata', {})
    created = datetime.fromisoformat(str(run.created_at).replace('Z', '+00:00'))
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    # enqueue_flash.make_spec emits exactly one branch per UUID. Sweep names
    # have an extra _h10_t4 or _z3p5_t4 segment, even for identical settings.
    prefix = re.escape(f"{meta['game']}-seed{meta['seed']}-queue-")
    match = re.fullmatch(prefix + r'([0-9a-f]{32})_' + branch, meta.get('local_run_name', ''))
    if created < FLASH_START or not match:
        return None
    job = jobs.get(match[1])
    if job is not None and (not flash_job(job, branch) or created.timestamp() + 1 < job['created']):
        return None
    fields = wandb_evaluation(run, MANIFEST)
    if fields['State'] != 'completed':
        raise ValueError('No final evaluation')
    key = identity(meta['game'], meta['seed'], wandb_warmup(run))
    if job is not None and not matches_job(job, *key, branch):
        raise ValueError('Run disagrees with its pinned FLASH job')
    return Score(*key, branch, fields['Eval Return'], f'wandb/{run.id}', str(run.created_at))


def local_scores(root=ROOT, *, jobs=None):
    """Only supplement W&B with the UUIDs explicitly pinned by enqueue_flash.py."""
    if jobs is None:
        jobs = queue_jobs(root)
    for job_id, job in jobs.items():
        branch = job.get('flash_branch')
        if branch not in VARIANTS.values() or not flash_job(job, branch):
            continue
        name = f"{job['game']}-seed{job['seed']}-queue-{job_id}_{branch}"
        directory = root / 'runs' / name
        path = directory / 'final_evaluation.json'
        shared = directory / 'shared_warmup.json'
        if not path.is_file() or not shared.is_file():
            continue
        try:
            config = yaml.load((directory / 'config.yaml').read_text(),
                               Loader=getattr(yaml, 'CSafeLoader', yaml.SafeLoader))
            training = config['JointTrainAgent']
            if branch_for(training) != branch:
                raise ValueError('Configuration does not match the queued FLASH branch')
            marker = root / 'ckpt' / name / 'queue_stage_complete.json'
            if not marker.is_file() or read_json(marker)['stage'] != f'{job_id}:{branch}':
                raise ValueError('Queue branch is not complete')
            result = read_json(path)
            if (result['run_name'] != directory.name
                    or result['sample_max_steps'] != EVALUATION['sample_max_steps']):
                raise ValueError('Wrong local run name or training budget')
            key = identity(result['env_name'], result['seed'], read_json(shared)['checkpoint_dir'])
            if not matches_job(job, *key, branch):
                raise ValueError('Run disagrees with its pinned FLASH job')
            returns = result['episode_returns']
            fields = evaluation_fields(result['episode_avg_return'], returns, result['precision'],
                                       result['checkpoint_step'], len(returns), training['EvalSeed'], MANIFEST)
        except (OSError, KeyError, ValueError, TypeError, yaml.YAMLError) as error:
            print(f'Skipping local {directory.name}: {error}', file=sys.stderr)
            continue
        modified = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
        yield Score(*key, branch, fields['Eval Return'], f'local/{directory.name}', modified)


# Historical baseline records.
@dataclass(frozen=True, order=True)
class Snapshot:
    game: str
    seed: int
    gpu: str
    machine: str
    path: str

    @classmethod
    def from_row(cls, row):
        return cls(canonical_game(row["game"]), row["seed"], row["gpu_type"],
                   row["machine"], row["warmup_source"])


def read_reports(directory, *, pattern="*/*/report.json", allow_empty=False):
    reports, snapshots, runs = [], set(), {}
    for path in sorted(directory.glob(pattern)):
        report = json.loads(path.read_text(encoding="utf-8"))
        reports.append((path, report))
        included = {Snapshot.from_row(row) for row in report["warmups"] if row["warmup_target_step"] == TARGET_STEP}
        snapshots.update(included)
        for row in report["runs"]:
            if row["warmup_target_step"] != TARGET_STEP:
                continue
            if Snapshot.from_row(row) not in included:
                raise ValueError(f"Run {row['run_id']} has no matching warmup in {path}")
            key = row["wandb_project"], row["run_id"]
            if key in runs and runs[key] != row:
                raise ValueError(f"Conflicting records for W&B run {key}")
            runs[key] = row
    if not reports and not allow_empty:
        raise ValueError(f"No per-machine reports under {directory}")
    if len({report["project"] for _, report in reports}) > 1:
        raise ValueError("Score reports must use the same W&B project")
    return reports, snapshots, runs.values()


def eligible_run(row, strict):
    score = row.get("final_score")
    if type(score) not in (int, float) or not math.isfinite(score):
        return False
    if row.get("sample_max_steps") != 102_000 or row.get("eval_episodes") != 20 or row.get("eval_seed") not in (None, 0):
        return False
    if row.get("eval_precision") not in (None, "auto", "bf16", "both"):
        return False
    step = row.get("eval_checkpoint_step")
    if step is not None or strict:
        return step == EVALUATION['checkpoint_step']
    configured = row["wandb_config"]["JointTrainAgent"].get("FinalEvalStep")
    return configured in (None, EVALUATION['checkpoint_step']) and row.get("score_status") == "final_only_finished"


def historical_baselines():
    """Match frozen hash-grid baselines and pre-RunMetadata archive runs to registered snapshots."""
    def key(game, gpu, seed, source, step):
        return game, gpu, seed, path_key(source, 'ckpt'), step

    targets = {}
    for entry in read_seed_files().values():
        if entry['enabled']:
            for warm in entry['warmups']:
                k = key(entry['game'], entry['gpu_type'], entry['seed'], warm, int(warm.split('_')[-1]))
                targets[k] = warm

    chosen = {}

    def consider(k, score, evidence, priority):
        # Frozen hash baselines precede archive medians. Resolve ties deterministically.
        rank = (priority, -score, evidence)
        if k not in chosen or rank < chosen[k][0]:
            chosen[k] = rank, Score(k[0], k[2], targets[k], 'baseline', score, 'archive/' + evidence)

    folder = ROOT / 'results/experiments' / DEFAULT_REPORT
    if (folder / 'manifest.json').is_file():
        manifest = load_manifest(folder / 'manifest.json')
        if manifest['evaluation'] == EVALUATION:
            try:
                rows = read_csv_rows(folder / 'runs.csv', manifest, allow_missing=True)
            except ValueError as exc:
                print(f'Ignoring {folder}/runs.csv: {exc}', file=sys.stderr)
                rows = {}
            for row in rows.values():
                if row['Stage'] == 'baseline' and row['State'] == 'completed':
                    k = key(row['Game'], row['GPU Type'], int(row['Seed']), row['Warmup Directory'],
                            number(row['Actual Warmup Step']))
                    if k in targets:
                        run_id = row.get('Run ID') or row['Job ID']
                        consider(k, number(row['Eval Return']), f'해시 스윕 보고서 · {run_id}', 1)

    archived = {}
    for gpu in sorted({k[1] for k in targets}):
        for name in ('warmup_scores', 'warmup_scores_post_prune_v2'):
            directory = ROOT / 'training_queue' / name
            _, _, rows = read_reports(directory, pattern=f'{gpu}/*/report.json', allow_empty=True)
            for row in rows:
                if row['state'] != 'finished' or row['retrieval_enable'] is not False:
                    continue
                k = key(row['game'], row['gpu_type'], row['seed'], row['warmup_source'], row['warmup_saved_step'])
                if k in targets and eligible_run(row, False):
                    archived[row['wandb_project'], row['run_id']] = k, row

    # Repeated evaluations share the same machine, snapshot, checkpoint and training config.
    repeats = defaultdict(list)
    for k, row in archived.values():
        config = {name: value for name, value in row['wandb_config'].items() if name != 'RunMetadata'}
        group = (k, Snapshot.from_row(row), row.get('eval_checkpoint_step'), row.get('eval_precision'),
                 json.dumps(config, sort_keys=True))
        repeats[group].append(row)
    for (k, *_), rows in repeats.items():
        ids = ', '.join(sorted(row['run_id'] for row in rows))
        consider(k, median(row['final_score'] for row in rows), f'기존 warmup 평가 · {ids}', 2)
    for k in targets:
        if k in chosen:
            yield chosen[k][1]


def api_client():
    import wandb
    key = ROOT / '.wandb_api_key'
    if key.is_file() and 'WANDB_API_KEY' not in os.environ:
        os.environ['WANDB_API_KEY'] = key.read_text().strip()
    return wandb.Api(timeout=90)


def launches(run, project):
    """Cache only immutable launch identity. Re-read settings and final scores on every sync."""
    file = CACHE / project / (run.id + '.json')
    if file.exists():
        return json.loads(file.read_text())
    writers = run.rawconfig.get('_wandb', {}).get('e', {})
    commands = [w['args'] for w in writers.values() if w.get('args')]
    if not commands:
        meta = run.metadata
        if not meta or not meta.get('args'):
            raise RuntimeError(f'{project}/{run.id}: W&B launch metadata unavailable')
        commands = [meta['args']]
    result = []
    for cmd in commands:
        flags = arguments(cmd, FLAGS)
        clean = [v for pair in flags.items() for v in pair]
        if '--rebuild_retrieval_on_resume' in cmd:
            clean.append('--rebuild_retrieval_on_resume')
        result.append(clean)
    file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=file.parent, delete=False) as temp:
        json.dump(result, temp)
    os.replace(temp.name, file)
    return result


def registry():
    selected = {}
    entries = read_seed_files()
    overrides = screening_overrides(entries)
    for entry in entries.values():
        if entry['enabled'] and entry['warmups']:
            if len(entry['warmups']) != 1:
                raise ValueError(f"Ambiguous STORM warmup: {entry['game']}/{entry['seed']}")
            game, seed, warm = entry['game'], entry['seed'], entry['warmups'][0]
            override = (entry['gpu_type'], game, seed, warm) in overrides
            selected[game, seed] = (warm, '예외 등록' if override else '등록')
    return selected


def relevant(model, run, selected):
    if run.state != 'finished':
        return False
    if model == 'STORM':
        t = run.config.get('JointTrainAgent', {})
        m = run.config.get('RunMetadata', {})
        if run.summary.get('eval/checkpoint_step') != 100000 or not m:
            return False
        if t.get('Retrieval', {}).get('enable') is False:
            return ((m.get('game'), m.get('seed')) in selected
                    or sum(g == m.get('game') for g, _ in selected) < 5)
        return bool(branch_for(t))
    if model == 'TWISTER':
        return run.summary.get('Evaluation-final/model_step') == 100000
    return run.summary.get('_step') == 105000


def online(api, model, entity, workers, consume):
    project = f'{entity}/{PROJECTS[model]}'
    runs = api.runs(project, filters={'state': 'finished', **FILTERS[model]}, per_page=100, lazy=False)
    selected = registry() if model == 'STORM' else {}
    def inspect(run):
        if not relevant(model, run, selected):
            return None
        args = launches(run, project) if model != 'DRAMA' else []
        return consume(model, run, args)
    print(f'W&B {project}', flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n, value in enumerate(pool.map(inspect, runs), 1):
            if n % 100 == 0:
                print(f'{model} checked {n}', flush=True)
            if value is not None:
                yield value


def storm_sources():
    """Resolve imported checkpoints using the same manifests as the ablation report."""
    aliases = {}
    for report in (DEFAULT_REPORT, DEFAULT_THRESHOLD_REPORT):
        manifest = load_manifest(ROOT / 'results/experiments' / report / 'manifest.json')
        for job in manifest['jobs']:
            warm = path_key(job.get('warmup_source'), 'ckpt')
            resume = path_key(job.get('resume_warmup'), 'training_queue', 'ckpt')
            if warm and resume and aliases.setdefault(resume, warm) != warm:
                raise ValueError(f'Conflicting snapshot {resume}')
    return aliases


def legacy_wandb(api, project, archived):
    """Recheck pre-RunMetadata W&B IDs already tied to exact snapshots by the archive."""
    indexed = {}
    for r in archived:
        if r.source.startswith('archive/기존 warmup 평가 · '):
            indexed[r] = r.source.split(' · ')[1].split(', ')
    ids = {key for group in indexed.values() for key in group}
    if not ids:
        return
    scores = {}
    for run in api.runs(project, filters={'name': {'$in': sorted(ids)}, 'state': 'finished'},
                        per_page=100, lazy=False):
        train = run.config.get('JointTrainAgent', {})
        value = run.summary.get('eval/bf16/episode_avg_return', run.summary.get('eval/episode_avg_return'))
        if (run.id in ids and run.state == 'finished' and train.get('EvalEpisodes') == 20
                and train.get('Retrieval', {}).get('enable') is False
                and train.get('EvalMode') == 'final_only'
                and run.summary.get('eval/checkpoint_step') in (None, 100000)
                and type(value) in (int, float) and math.isfinite(value)):
            scores[run.id] = value
    for r, keys in indexed.items():
        if set(keys) <= scores.keys():
            # Preserve the original warmup selection's median across repeated evaluations.
            yield replace(r, value=median(scores[k] for k in keys), source='wandb/' + ','.join(keys))


def storm_score(run, commands, jobs):
    meta, train = run.config['RunMetadata'], run.config['JointTrainAgent']
    if train['Retrieval']['enable'] is not False:
        # Reuse the existing strict FLASH signature, source, evaluation and retry checks.
        proxy = SimpleNamespace(id=run.id, state=run.state, config=run.config,
                                created_at=run.created_at, summary=run.summary,
                                rawconfig={'_wandb': {'e': {i: {'args': a} for i, a in enumerate(commands)}}})
        return inspect_wandb_run(proxy, jobs)
    if (train.get('EvalPrecision') not in ('both', 'bf16') or train['SampleMaxSteps'] != 102000
            or train['Retrieval'].get('warmup_steps') != 50000):
        return None
    fields = wandb_evaluation(run, MANIFEST)
    if fields['State'] != 'completed':
        return None
    paths = set()
    for cmd in commands:
        flags = arguments(cmd, FLAGS)
        if (flags.get('--branch_experiment') != 'baseline'
                or flags.get('-seed') != str(meta['seed'])
                or flags.get('-env_name') != f"ALE/{meta['game']}-v5"
                or flags['-n'] + '_baseline' != meta['local_run_name']):
            return None
        resume = Path(flags['--resume_from'])
        if resume.name.startswith('queue_resume_') and resume.parent.name == meta['local_run_name']:
            resume = Path(flags['-config_path']).parent
        if resume / 'config.yaml' != Path(flags['-config_path']):
            return None
        paths.add(identity(meta['game'], meta['seed'], str(resume)))
    if len(paths) != 1:
        raise ValueError('Inconsistent baseline source')
    return Score(*paths.pop(), 'baseline', fields['Eval Return'], 'wandb/' + run.id, run.created_at)


def canonical(value):
    key = re.sub(r'^ALE/|^atari100k-|-v5$', '', value).replace('_', '').lower()
    return next(g for g in GAMES if g.lower() == key)


def full_flash(ret):
    return all(ret.get(k) == v for k, v in dict(hash_method='pca_itq', use_pca=True, hash_bits=10,
               target=4, anchor_offset=-2, trigger_mode='z_score', z_score_threshold=3.5,
               anchor_weight_r=1, batch_size_reduction='retrieved', warmup_steps=50000).items())


def drama_score(run):
    c, q = run.config, run.config['DramaQueue']
    t, ev = c['JointTrainAgent'], c['Evaluate']
    ret = t['Retrieval']
    game, seed = canonical(c['BasicSettings']['Env_name']), c['BasicSettings']['Seed']
    branch, warm = q['stage'], q.get('warmup_run_id')
    if (not warm or branch not in BRANCHES['DRAMA'] or ev['EpisodeNum'] != 10
            or ev['DuringTraining'] != 'End' or t['SampleMaxSteps'] != 105000
            or t['FreezeWorldModelAfterSteps'] != 100000 or t['FreezeBehaviourAfterSteps'] != 100000
            or ret.get('warmup_steps') != 50000 or ret['enable'] is not (branch == 'retrieval')
            or (branch == 'retrieval' and not full_flash(ret))):
        return None
    return Score(game, seed, warm, branch, run.summary['evaluate/score'], 'wandb/' + run.id,
                    run.created_at)


INDEPENDENT_PAIR = re.compile(r'independent:([a-f0-9]{32}):([a-f0-9]{32})')


def independent_twister_score(run, commands, game, seed, env, on):
    """An explicitly pinned pair has no shared checkpoint. Validate each launch separately."""
    c, s = run.config, run.summary
    pair = c['independent_pair']
    match = INDEPENDENT_PAIR.fullmatch(pair)
    if (not match or match[1] == match[2] or not commands or not env.startswith('atari100k-')
            or s.get('Evaluation-final/model_step') != 100000
            or c.get('epochs') != 50 or c.get('epoch_length') != 2000):
        return None
    job = match[2 if on else 1]
    name = f"queue-{env.removeprefix('atari100k-')}-seed{seed}-{job}_{'O' if on else 'X'}"
    directory = f'callbacks/{name}/{env}'
    expected = directory + '/checkpoints_epoch_50_step_100000.ckpt'
    if (path_key(run.name, 'callbacks') != directory
            or path_key(s['Evaluation-final/checkpoint'], 'callbacks') != expected):
        return None
    for cmd in commands:
        flags = arguments(cmd, FLAGS)
        if flags.get('--seed') != str(seed):
            return None
        if on:
            if ('--checkpoint' in flags or flags.get('--mode', 'training') != 'training'
                    or c.get('evaluation_only')):
                return None
        elif (flags.get('--mode') != 'final_evaluation' or c.get('evaluation_only') is not True
              or path_key(flags.get('--checkpoint'), 'callbacks') != expected
              or path_key(c.get('checkpoint'), 'callbacks') != expected):
            return None
    return Score(game, seed, pair, 'retrieval' if on else 'baseline',
                 s['Evaluation-final/score'], 'wandb/' + run.id, run.created_at)


def twister_score(run, commands):
    c, s = run.config, run.summary
    env, seed = c['env_name'], c['seed']
    game = canonical(env)
    on = c['retrieval_enabled']
    if (type(on) is not bool or c['final_eval_episodes'] != 100 or not c['final_eval_enabled']
            or s.get('Evaluation-final/episodes') != 100 or not full_flash(c['retrieval'])
            or not run.name.endswith(('_O/' if on else '_X/') + env)
            or not str(s['Evaluation-final/checkpoint']).endswith('_step_100000.ckpt')):
        return None
    if 'independent_pair' in c:
        return independent_twister_score(run, commands, game, seed, env, on)
    warmups = set()
    for cmd in commands:
        flags = arguments(cmd, FLAGS)
        path = Path(flags['--checkpoint']).parent
        if (flags['--seed'] != str(seed) or path.name != 'shared_warmup'
                or path.parent.name != env or not path.parent.parent.name.endswith('_warmup')):
            return None
        warmups.add(path.parent.parent.name)
    if len(warmups) != 1:
        raise ValueError('Conflicting TWISTER checkpoints')
    return Score(game, seed, warmups.pop(), 'retrieval' if on else 'baseline',
                    s['Evaluation-final/score'], 'wandb/' + run.id, run.created_at)


def validator(jobs):
    def inspect(model, run, args):
        try:
            if model == 'STORM':
                record = storm_score(run, args, jobs)
            elif model == 'DRAMA':
                record = drama_score(run)
            else:
                record = twister_score(run, args)
            if record is not None:
                if (type(record.value) not in (float, int) or not math.isfinite(record.value)
                        or type(record.seed) is not int or record.seed < 0):
                    raise ValueError('Invalid return or seed')
                return record
        except (ValueError, KeyError, TypeError, StopIteration) as exc:
            print(f'Skipping {model}/{run.id}: {exc}', file=sys.stderr)
    return inspect


def decisions(model, paths, *, include_local=True):
    """Read queue decisions, including optional copies from another GPU server."""
    local = HOME / ('Drama' if model == 'DRAMA' else 'TWISTER') / 'training_queue/queue.sqlite3'
    sql = ("SELECT game,seed,decision,source FROM screening_seeds" if model == 'DRAMA' else
           "SELECT game,seed,decision,source FROM jobs WHERE branch='baseline' AND decision IS NOT NULL")
    by_game = defaultdict(dict)
    for path in ([local] if include_local and local.is_file() else []) + paths:
        db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
        try:
            for game, seed, decision, source in db.execute(sql):
                warm = None
                if model == 'TWISTER' and decision == 'independent':
                    warm = source
                elif source:
                    warm = Path(source).parent.name if model == 'DRAMA' else Path(source).parent.parent.name
                by_game[canonical(game)][seed] = (decision, warm)
        finally:
            db.close()
    return by_game


def local_snapshot(jobs):
    """Export only queue decisions and verified local evaluations, never the live DB."""
    return dict(version=1, host=socket.gethostname().split('.')[0].lower(),
                updated=datetime.now(timezone.utc).isoformat(),
                screening={m: sorted([game, seed, status, warm]
                                    for game, entries in decisions(m, []).items()
                                    for seed, (status, warm) in entries.items())
                           for m in ('DRAMA', 'TWISTER')},
                storm=[vars(r) for r in sorted(local_scores(jobs=jobs), key=lambda r: r.source)])


def exchange_snapshots(directory, current):
    """Write only this host's Git-tracked JSON. Leave unchanged snapshots byte-identical."""
    if directory is None:
        print('No shared source directory. Using local queues and explicit DB snapshots only.')
        return [current]
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (current['host'] + '.json')
    if any(current['screening'].values()) or current['storm']:
        old = json.loads(target.read_text(encoding='utf-8')) if target.exists() else {}
        changed = {**old, 'updated': current['updated']} != current
        if changed:
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                staged = Path(tmp)/target.name
                staged.write_text(json.dumps(current, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
                                  encoding='utf-8')
                os.replace(staged, target)
        print(f'{"Saved" if changed else "Unchanged"} {target}: {len(current["storm"])} local STORM scores, '
              + ', '.join(f'{m} {len(rows)} decisions' for m, rows in current['screening'].items()))
    snapshots = []
    for path in sorted(directory.glob('*.json')):
        snap = json.loads(path.read_text(encoding='utf-8'))
        if snap.get('version') != 1 or snap.get('host') != path.stem:
            raise ValueError(f'Invalid FLASH source snapshot: {path}')
        print(f'Using {path.name} ({snap["updated"]})')
        snapshots.append(snap)
    missing = {'a6000', 'gpuserver3090'} - {s['host'] for s in snapshots}
    if missing:
        print('Run export_flash_scores.py --sync-only on ' + ', '.join(sorted(missing))
              + ' and bring its JSON here via Git.', file=sys.stderr)
    return snapshots


def merge_snapshots(snapshots, extra):
    """Conflicting final decisions must be resolved at the source, not by file order."""
    known = {m: defaultdict(dict) for m in ('DRAMA', 'TWISTER')}
    scores = {}
    for snap in snapshots:
        for model, table in known.items():
            for game, seed, status, warm in snap['screening'][model]:
                # TWISTER may exhaust its budget before a shared episode boundary.
                # Keep that decision distinct from a rejected, scored baseline.
                unavailable = model == 'TWISTER' and status == 'unavailable'
                independent = (model == 'TWISTER' and status == 'independent'
                               and INDEPENDENT_PAIR.fullmatch(warm or ''))
                if (game not in GAMES or type(seed) is not int
                        or (not unavailable and not independent and status not in ('candidate', 'accepted', 'rejected'))):
                    raise ValueError(f'Invalid {model} decision from {snap["host"]}: '
                                     f'game={game!r}, seed={seed!r}, status={status!r}')
                old = table[game].get(seed)
                if old is not None and old != (status, warm):
                    raise ValueError(f'Conflicting queue sources for {model}/{game}/{seed}: {old}, {(status, warm)}')
                table[game][seed] = status, warm
        for data in snap['storm']:
            r = Score(**data)
            if (identity(r.game, r.seed, r.warmup) != (r.game, r.seed, r.warmup)
                    or r.branch not in VARIANTS.values() or not r.source.startswith('local/')
                    or type(r.value) not in (int, float) or not math.isfinite(r.value)):
                raise ValueError(f'Invalid local score from {snap["host"]}: {r.source}')
            old = scores.get(r.source)
            if old and replace(old, created=r.created) != r:
                raise ValueError(f'Conflicting local evaluations for {r.source}')
            scores[r.source] = r
    for model, table in known.items():
        for game, rows in decisions(model, extra.get(model, []), include_local=False).items():
            table[game].update(rows)
    return known, list(scores.values())


def cohort(model, records, extra_dbs, *, known=None):
    if model == 'STORM':
        return registry()
    if known is None:
        known = decisions(model, extra_dbs)
    groups = defaultdict(lambda: defaultdict(set))
    for r in records:
        groups[r.game][r.seed, r.warmup].add(r.branch)
    chosen = {}
    for game, groups_by_seed in groups.items():
        # Never select five by observed return. Prefer actual queue decisions and
        # the warmups used for FLASH. Unpaired off-host results remain provisional.
        pairs, provisional = {}, {}
        for (seed, warm), methods in groups_by_seed.items():
            status, pinned = known.get(game, {}).get(seed, (None, None))
            if model == 'TWISTER' and (status == 'independent' or warm.startswith('independent:')):
                if status == 'independent' and warm == pinned and INDEPENDENT_PAIR.fullmatch(warm):
                    pairs[seed] = (warm, '독립 학습')
                continue
            if status in ('rejected', 'unavailable') or (pinned and pinned != warm):
                continue
            if status == 'accepted' or 'retrieval' in methods:
                if seed in pairs and pairs[seed][0] != warm:
                    raise ValueError(f'{model}/{game}/{seed}: multiple matched warmups')
                pairs[seed] = (warm, '채택' if status == 'accepted' else 'FLASH 확인')
            elif 'baseline' in methods:
                provisional[seed, warm] = (warm, '선별 중' if status else '등록 미확인')
        if len(pairs) > 5:
            raise ValueError(f'{model}/{game}: more than five selected seeds')
        pending = [(n, p) for (n, w), p in provisional.items() if n not in pairs]
        if len(pairs) + len(pending) <= 5 and len(dict(pending)) == len(pending):
            pairs.update(pending)
        elif pending and len(pairs) < 5:
            print(f'{model}/{game}: ambiguous candidates. Sync source JSON via Git or supply '
                  f'--{model.lower()}-db. See _runs.')
        for seed, values in pairs.items():
            chosen[game, seed] = values
    return chosen


START = 5
AUTO, MANUAL = 'auto', 'manual'
SYNC = ('Model', 'Game', 'Seed', 'Warmup', 'Branch', 'Exported', 'Mode', 'Source')
SOURCES = ('Model', 'Game', 'Seed', 'Warmup', 'Branch', 'Return', 'Source', 'Created')
FIRST_COL = 3
REFERENCE_HEADERS = ('Random (HNS 0)', 'Human (HNS 1)')
SCORE_FORMAT = '#,##0.0###'


def headers(model, *, references=True, branches=None):
    refs = REFERENCE_HEADERS if references else ()
    return ['Game', 'Seed', *(METHODS[k] for k in (branches or BRANCHES[model])), *refs, 'Selection', 'Warmup']


def signature(value):
    return None if value is None else float(format(value, '.15g'))


def read_book(path):
    """Validate the editable grid against the original per-cell identities."""
    wb = load_workbook(path, data_only=False)
    try:
        if '_sync' not in wb or tuple(next(wb['_sync'].values)) != SYNC:
            raise ValueError('Missing score metadata. Use a workbook exported by A.')
        saved = {}
        for m, g, n, w, k, value, mode, source in list(wb['_sync'].values)[1:]:
            key = m, g, n, w, k
            if key in saved:
                raise ValueError(f'Duplicate metadata: {key}')
            saved[key] = value, mode, source
        cells, selection = {}, {}
        for model in PROJECTS:
            ws = wb[model]
            columns = [c.value for c in ws[4]]
            # Older STORM workbooks lack Separate replay. Read their original
            # cell identities so an export can add the column without losing edits.
            branches = BRANCHES[model]
            if model == 'STORM' and METHODS['separate'] not in columns:
                branches = tuple(k for k in branches if k != 'separate')
            has_refs = columns == headers(model, branches=branches)
            if not has_refs and columns != headers(model, references=False, branches=branches):
                raise ValueError(f'{model}: unexpected columns')
            if ws.max_row != START + 5 * len(GAMES) - 1:
                raise ValueError(f'{model}: expected five rows per game')
            for i, game in enumerate(GAMES):
                seen = set()
                for offset in range(5):
                    row = START + 5*i + offset
                    label, seed, *values, state, warm = [c.value for c in ws[row]]
                    if has_refs:
                        refs = tuple(values[len(branches):])
                        if refs != (REFERENCE_SCORES[game][:2] if not offset else (None, None)):
                            raise ValueError(f'{model}!{row}: unexpected Random/Human references')
                        values = values[:len(branches)]
                    if label != (game if not offset else None):
                        raise ValueError(f'{model}!A{row}: unexpected game or row order')
                    if seed is None and not any(v is not None for v in [warm, state, *values]):
                        continue
                    if (type(seed) is not int or not 0 <= seed < 2**32 or seed in seen
                            or not isinstance(warm, str) or not warm.strip()):
                        raise ValueError(f'{model}!B{row}: invalid or duplicate seed, or missing warmup')
                    seen.add(seed)
                    selection[model, game, seed] = (warm, state)
                    for j, (branch, value) in enumerate(zip(branches, values), FIRST_COL):
                        key = model, game, seed, warm, branch
                        if key not in saved:
                            raise ValueError(f'{model}!B{row}: seed or warmup identity changed')
                        if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                            raise ValueError(f'{model}!{get_column_letter(j)}{row}: enter a number or clear it')
                        last, mode, source = saved[key]
                        if signature(value) != signature(last):
                            mode, source = MANUAL, 'manual'
                        cells[key] = value, mode, source
        if saved.keys() != cells.keys():
            raise ValueError('Seed rows were removed. Restore the original IDs before refreshing.')
        return cells, selection
    finally:
        wb.close()


def style(cell, bg, fg='16314B', bold=False, size=10, align='center', underline=False):
    cell.fill = PatternFill('solid', fgColor=bg)
    cell.font = Font(name='Calibri', color=fg, size=size, bold=bold,
                     underline='single' if underline else None)
    cell.alignment = Alignment(horizontal=align, vertical='center', indent=int(align == 'left'))


def make_sheet(wb, model, chosen, cells):
    ws = wb.create_sheet(model)
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = 'C5'
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = 'landscape'
    ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 0
    ws.print_title_rows = '1:4'
    ws.sheet_properties.tabColor = {'STORM': '135B91', 'DRAMA': '008573', 'TWISTER': '7048A4'}[model]
    columns = headers(model)
    last = len(columns)
    widths = [23, 14] + [17 if k == 'retrieval' else 24 for k in BRANCHES[model]] + [17, 17, 18, 36]
    for i, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = width
    ws.column_dimensions[get_column_letter(last)].hidden = True
    visible = last - 1
    ws.print_area = f'A1:{get_column_letter(visible)}{START + 5*len(GAMES)-1}'
    for i, text in enumerate([f'{model}    /    Atari 100k     •     Evaluation return     •     26 games × 5 seeds',
                              '점수 수정·삭제는 다음 수집에도 유지    |    노란색은 수동 입력, 보라색은 지정한 run    |    출처는 셀 메모 참조',
                              '굵게 표시한 점수는 Full FLASH 단독 1위 또는 Full FLASH 초과    |    밑줄은 초과한 점수 중 최고점 (ΔHNS)'], 1):
        ws.merge_cells(start_row=i, end_row=i, start_column=1, end_column=visible)
        style(ws.cell(i, 1, text), '122F4B' if i==1 else 'EAF2F8',
              'FFFFFF' if i==1 else '315470', i==1, 15 if i==1 else 10, 'left')
        ws.row_dimensions[i].height = 32 if i==1 else 21
    for c, title in enumerate(columns, 1):
        style(ws.cell(4, c, title), '087B73' if c==4 else '254B6A', 'FFFFFF', True)
    ws.row_dimensions[4].height = 25
    check = DataValidation(type='decimal', operator='between', formula1='-1E+15', formula2='1E+15',
                           allow_blank=True, showErrorMessage=True)
    check.error = '숫자를 입력하거나 비워 두세요.'
    ws.add_data_validation(check)
    first_ref = FIRST_COL + len(BRANCHES[model])
    check.add(f'C5:{get_column_letter(first_ref-1)}{4+len(GAMES)*5}')
    for i, game in enumerate(GAMES):
        rows = sorted((seed, warm, state) for (g, seed), (warm, state) in chosen.items() if g == game)
        if len(rows) > 5:
            raise ValueError(f'{model}/{game}: too many selected seeds')
        top = START + 5*i
        ws.merge_cells(start_row=top, end_row=top+4, start_column=1, end_column=1)
        game_bg = 'DCEAF5' if not i%2 else 'E8F1F7'
        style(ws.cell(top, 1, game), game_bg, bold=True, align='left')
        random, human = REFERENCE_SCORES[game][:2]
        for col, reference in enumerate((random, human), first_ref):
            ws.merge_cells(start_row=top, end_row=top+4, start_column=col, end_column=col)
            ref = ws.cell(top, col, reference)
            style(ref, game_bg, '315470')
            ref.number_format = '#,##0.0'
        for j in range(5):
            row = top+j
            ws.row_dimensions[row].height = 18
            bg = ('FFFFFF', 'F2F6FA')[i%2]
            for c in (*range(2, first_ref), last-1):
                cell = ws.cell(row, c)
                style(cell, bg)
                if not j:
                    cell.border = Border(top=Side(style='thin', color='B7CDDD'))
            if j >= len(rows):
                continue
            seed, warm, state = rows[j]
            ws.cell(row, 2, seed)
            ws.cell(row, last, warm)
            style(ws.cell(row, last-1, state), bg, '137266' if state in ('채택','등록','FLASH 확인') else '965316')
            scores = {branch: cells[model, game, seed, warm, branch] for branch in BRANCHES[model]}
            full = scores['retrieval'][0]
            best_other = max((v for k, (v, _, _) in scores.items()
                              if k != 'retrieval' and v is not None), default=None)
            full_wins = full is not None and best_other is not None and full > best_other
            for col, branch in enumerate(BRANCHES[model], FIRST_COL):
                value, mode, source = scores[branch]
                is_full = branch == 'retrieval'
                beats_full = full is not None and value is not None and value > full
                c = ws.cell(row, col, value)
                best = beats_full and value == best_other
                # A literal suffix keeps the return numeric for manual edits and B.
                c.number_format = SCORE_FORMAT
                if best:
                    delta = (value - full) / (human - random)
                    c.number_format += f'" ({delta:+.4f})"'
                color = ('FFF0B8' if mode == MANUAL else 'E9DDFF' if mode != AUTO
                         else 'E2F6F0' if is_full and value is not None else bg)
                style(c, color, '07574D' if is_full else '16314B',
                      bold=full_wins if is_full else beats_full,
                      underline=best)
                if source:
                    origin = source
                    if source.startswith('wandb/'):
                        origin = '\n'.join(f'https://wandb.ai/{wb.properties.creator}/{PROJECTS[model]}/runs/{rid}'
                                           for rid in source[6:].split(','))
                    c.comment = Comment(f'{branch} • {mode}\n{origin}\n{warm}', 'FLASH')
                    c.comment.width, c.comment.height = 390, 98


def address(key):
    m, g, n, w, b = key
    return f'{m}:{g}:{n}:{b}'


def resolve(model, records, selected, previous, pins, resets):
    groups = defaultdict(list)
    for r in records:
        groups[model, r.game, r.seed, r.warmup, r.branch].append(r)
    cells = {}
    for (game, seed), (warm, _) in selected.items():
        for branch in BRANCHES[model]:
            key = model, game, seed, warm, branch
            name = address(key)
            old = previous.get(key, (None, AUTO, None))
            pin = pins.pop(name, None)
            if name in resets:
                resets.remove(name)
                old = (None, AUTO, None)
            if not pin and old[1] == MANUAL:
                cells[key] = old
                continue
            if not pin and old[1].startswith('pin/'):
                pin = old[1][4:]
            choices = groups[key]
            if pin:
                choices = [r for r in choices if r.source == 'wandb/' + pin]
                if not choices:
                    raise ValueError(f'{name}: no valid W&B run {pin} for this exact warmup and method')
            if choices:
                # Match ablation_runs: newest W&B attempt, local result, then frozen sweep.
                best = max(choices, key=lambda r: (r.source.startswith('wandb/'),
                           r.source.startswith('local/'), r.created, r.source))
                cells[key] = (best.value, 'pin/'+pin if pin else AUTO, best.source)
            else:
                cells[key] = (None, AUTO, None)
    return cells


def publish(path, original, data, entity, pins, resets, extra, allow_removed=False, *, screening=None):
    previous, prior_selection = read_book(path) if original is not None else ({}, {})
    screening = screening or {}
    wb = Workbook()
    wb.remove(wb.active)
    wb.properties.creator = entity
    cells = {}
    for model, records in data.items():
        chosen = cohort(model, records, extra.get(model, []), known=screening.get(model))
        resolved = resolve(model, records, chosen, previous, pins, resets)
        cells.update(resolved)
        make_sheet(wb, model, chosen, resolved)
        counts = Counter(k[-1] for k, v in resolved.items() if v[0] is not None)
        print(model, ' '.join(f'{b}={counts[b]}/130' for b in BRANCHES[model]))
    if pins or resets:
        raise ValueError(f'Unknown score addresses: {list(pins) + sorted(resets)}')
    removed = [address(k) for k, v in previous.items() if k not in cells and v[1] != AUTO]
    if removed:
        raise ValueError(f'Selection changed for overridden cells: {removed}. Save a separate --output.')
    dropped = []
    for key, (value, mode, _) in previous.items():
        if value is None or mode != AUTO or (key in cells and cells[key][0] is not None):
            continue
        model, game, seed, warm, branch = key
        status = prior_selection[model, game, seed][1]
        decision = screening.get(model, {}).get(game, {}).get(seed)
        # Only retire provisional baselines with a confirmed rejection of this exact
        # snapshot. A missing run, an ambiguous cohort or a changed warmup still fails.
        if (branch == 'baseline' and status in ('선별 중', '등록 미확인')
                and decision == ('rejected', warm)):
            print(f'Queue rejected provisional baseline: {address(key)} ({warm})')
            continue
        dropped.append(address(key))
    if dropped and not allow_removed:
        raise ValueError(f'Previously available scores disappeared: {dropped}. Check sources, then --allow-removals.')
    sync = wb.create_sheet('_sync')
    sync.sheet_state = 'hidden'
    sync.append(SYNC)
    for key, entry in sorted(cells.items()):
        sync.append((*key, *entry))
    runs = wb.create_sheet('_runs')
    runs.sheet_state = 'hidden'
    runs.append(SOURCES)
    for model, records in data.items():
        for r in sorted(records, key=lambda r: (r.game, r.seed, r.branch, r.source)):
            runs.append((model, r.game, r.seed, r.warmup, r.branch, r.value, r.source, r.created))
    runs.freeze_panes = 'C2'
    runs.auto_filter.ref = runs.dimensions
    for i, width in enumerate([13, 22, 14, 50, 22, 17, 55, 30], 1):
        runs.column_dimensions[get_column_letter(i)].width = width
        style(runs.cell(1,i), '254B6A', 'FFFFFF', True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        out = Path(tmp)/'scores.xlsx'
        wb.save(out)
        read_book(out)
        if (path.read_bytes() if path.exists() else None) != original:
            raise RuntimeError('Workbook changed during sync. Rerun to preserve those edits.')
        if original is not None:
            backup = path.with_suffix('.previous.xlsx')
            copy = Path(tmp)/'old.xlsx'
            copy.write_bytes(original)
            os.replace(copy, backup)
        os.replace(out, path)
    print(path)


def collect(api, args, jobs, verified_local):
    inspect = validator(jobs)
    records = {m: list(online(api, m, args.entity, args.workers, inspect)) for m in PROJECTS}
    storm = records['STORM']
    if args.entity == 'choemj-kaist':
        archive = list(historical_baselines())
        storm.extend(legacy_wandb(api, args.entity + '/STORM', archive))
        if not args.wandb_only:
            storm.extend(verified_local)
            storm.extend(archive)
            storm.extend(sweep_controls().values())
    aliases = storm_sources()
    records['STORM'] = [replace(r, warmup=aliases.get(r.warmup, r.warmup)) for r in storm]
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=BOOK)
    p.add_argument('--entity', default='choemj-kaist')
    p.add_argument('--workers', type=int, default=10)
    p.add_argument('--wandb-only', action='store_true', help='Skip local, archive and sweep fallbacks')
    p.add_argument('--pin', action='append', default=[], metavar='MODEL:GAME:SEED:BRANCH=RUN_ID')
    p.add_argument('--reset', action='append', default=[], metavar='MODEL:GAME:SEED:BRANCH')
    p.add_argument('--allow-removals', action='store_true', help='Allow previously automatic scores to disappear')
    share = p.add_mutually_exclusive_group()
    share.add_argument('--shared-dir', type=Path, help='Override the results/flash_scores_sources JSON directory')
    share.add_argument('--no-share', action='store_true', help='Use only local sources and explicit DB snapshots')
    p.add_argument('--sync-only', action='store_true', help='Write local source JSON for Git without W&B or XLSX changes')
    for m in ['drama','twister']:
        p.add_argument('--'+m+'-db', action='append', type=Path, default=[], help='Additional read-only queue snapshot')
    a = p.parse_args()
    if a.workers < 1 or not re.fullmatch('[a-zA-Z0-9_-]+', a.entity):
        p.error('Invalid worker count or entity')
    pins = {}
    for pin in a.pin:
        key, _, run = pin.partition('=')
        if not run or key in pins or key in a.reset:
            p.error('Use one --pin MODEL:GAME:SEED:BRANCH=RUN_ID per cell')
        pins[key] = run
    if a.output.suffix.lower() != '.xlsx':
        p.error('Expected .xlsx output')
    if a.entity != 'choemj-kaist' and (a.shared_dir or a.sync_only):
        p.error('The shared source directory is for the choemj-kaist projects only.')
    shared = None if a.no_share or a.entity != 'choemj-kaist' else (a.shared_dir or SOURCE_DIR)
    if a.sync_only and shared is None:
        p.error('--sync-only cannot be used with --no-share')
    jobs = queue_jobs()
    extra = {'DRAMA': a.drama_db, 'TWISTER': a.twister_db}
    snapshots = exchange_snapshots(shared, local_snapshot(jobs))
    known, verified_local = merge_snapshots(snapshots, extra)
    if a.sync_only:
        return
    original = a.output.read_bytes() if a.output.exists() else None
    if original is not None:
        read_book(a.output)
    records = collect(api_client(), a, jobs, verified_local)
    publish(a.output, original, records, a.entity, pins, set(a.reset), extra,
            a.allow_removals, screening=known)


if __name__ == '__main__':
    main()
