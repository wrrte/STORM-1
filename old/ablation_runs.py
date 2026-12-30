"""Pair December enqueue_flash.py ablations with current or matching sweep controls."""
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
import sys

import yaml

from classify_wandb_runs import DEFAULT_WORKERS, wandb_evaluation
from compare_hash_methods import EXPERIMENTS as ITQ_EXPERIMENTS, read_pairs
from hash_target_common import (
    DEFAULT_REPORT, DEFAULT_THRESHOLD_REPORT, ROOT, THRESHOLD_AXIS, evaluation_fields, load_manifest,
    read_csv_rows, read_jobs, stage_config,
)

# The effective settings are necessary but also occur in historical sweeps.
sys.path.insert(0, str(ROOT))
from collect_warmup_scores import DEFAULT_PROJECT, arguments, path_key, read_json
from enqueue_flash import EVALUATION, SETTINGS, variant
from queue_train import GAMES, canonical_game, pair_key


BRANCHES = dict(neighbor='target1', random='randomneighor', value='value',
                add='add', td_error_only='td_error_only')
MANIFEST = {'evaluation': EVALUATION}
# First revision containing enqueue_flash.py (dce6c67). GPU servers enqueued
# independently, so a single host's enqueue timestamp cannot identify the batch.
FLASH_START = datetime(2026, 12, 19, 5, 32, 55, tzinfo=timezone.utc)
THRESHOLD_STAGE = 'retrieval_z3p5_t4'
HASH_STAGE = 'retrieval_h10_t4'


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


def pending_inspections(runs, executor, workers, jobs):
    """Keep pagination on one thread and bound the backlog to two worker groups."""
    seen = set()
    pending = deque()
    for run in runs:
        if run.state != 'finished' or run.id in seen:
            continue
        seen.add(run.id)
        pending.append((run.id, executor.submit(inspect_wandb_run, run, jobs)))
        if len(pending) >= 2 * workers:
            yield pending.popleft()
    yield from pending


def wandb_scores(project=DEFAULT_PROJECT, api=None, *, workers=DEFAULT_WORKERS, jobs=None):
    if workers < 1:
        raise ValueError('workers must be positive')
    if api is None:
        import wandb
        api = wandb.Api(timeout=60)
    filters = {
        'state': 'finished',
        'createdAt': {'$gte': FLASH_START.isoformat()},
        'config.JointTrainAgent.Retrieval.hash_method': SETTINGS['hash_method'],
        'config.JointTrainAgent.Retrieval.hash_bits': SETTINGS['hash_bits'],
        'config.JointTrainAgent.Retrieval.target': {'$in': [1, SETTINGS['target']]},
    }
    print(f'W&B: reading {project} across all hosts and GPUs with up to {workers} workers.', flush=True)
    runs = api.runs(project, filters=filters, per_page=100, lazy=False)
    valid = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        # Resolve in query order so thread timing cannot change the output.
        pending = pending_inspections(runs, executor, workers, jobs or {})
        for checked, (run_id, future) in enumerate(pending, 1):
            try:
                score = future.result()
            except (KeyError, ValueError) as error:
                print(f'Skipping W&B {run_id}: {error}', file=sys.stderr)
            else:
                if score is not None:
                    valid += 1
                    yield score
            if checked % 100 == 0:
                print(f'W&B: checked {checked} runs, validated {valid} so far.', flush=True)
    if not valid:
        # A successful empty query can still leave usable local or sweep
        # controls. Transport and metadata failures must still propagate.
        print(f'No valid W&B results in {project}.', file=sys.stderr)


def local_scores(root=ROOT, *, jobs=None):
    """Only supplement W&B with the UUIDs explicitly pinned by enqueue_flash.py."""
    if jobs is None:
        jobs = queue_jobs(root)
    for job_id, job in jobs.items():
        branch = job.get('flash_branch')
        if branch not in ('retrieval', *BRANCHES.values()) or not flash_job(job, branch):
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


def priority(record):
    return record.source.startswith('wandb/'), record.created, record.source


def pair_scores(records, verbose=False, *, controls=None):
    """Use one completed attempt per branch, never rank seeds by their scores."""
    by_warmup = defaultdict(dict)
    counts = Counter()
    for record in records:
        counts[record.source.split('/')[0]] += 1
        bucket = by_warmup[record.game, record.seed, record.warmup]
        previous = bucket.get(record.branch)
        # W&B first for reproducibility across hosts, newest valid attempt first.
        if previous is None or priority(record) > priority(previous):
            bucket[record.branch] = record
        if verbose and previous is not None:
            print(f'Duplicate {record.game}/{record.seed} {record.branch}: '
                  f'{previous.source}, {record.source}. Keeping {bucket[record.branch].source}.')
    # Full FLASH is reported even before a variant finishes. A sweep can
    # supply a control, never a variant or a match across different warmups.
    reused = 0
    for key, control in (controls or {}).items():
        if control.branch != 'retrieval' or (control.game, control.seed, control.warmup) != key:
            raise ValueError(f'Invalid Full FLASH sweep control for {key}')
        if 'retrieval' not in by_warmup[key]:
            by_warmup[key]['retrieval'] = control
            reused += 1
    baseline = defaultdict(dict)
    for (game, seed, warmup), branches in sorted(by_warmup.items()):
        if 'retrieval' not in branches:
            continue
        if seed in baseline[game]:
            raise ValueError(f'Multiple Full FLASH warmups for {game}/{seed}')
        baseline[game][seed] = branches['retrieval'].value
        if verbose:
            print(f"Full FLASH {game}/{seed}: {branches['retrieval'].source} ({warmup})")
    completed = Counter(branch for branches in by_warmup.values() for branch in branches)
    if counts['xlsx']:
        print(f"Read {counts['xlsx']} STORM scores from Excel, "
              f"including {completed['retrieval']} Full FLASH controls.")
    else:
        print(f"Validated {counts['wandb']} W&B and {counts['local']} local records, "
              f"{completed['retrieval'] - reused} current Full FLASH controls, "
              f"{reused} additional controls from the two PCA-ITQ sweeps.")
    results = {'full': {game: list(rows.values()) for game, rows in baseline.items()}}
    seeds = {'full': {game: tuple(rows) for game, rows in baseline.items()}}
    for key, variant_name in BRANCHES.items():
        pairs = defaultdict(dict)
        for (game, seed, warmup), branches in sorted(by_warmup.items()):
            if variant_name not in branches:
                continue
            if 'retrieval' not in branches:
                if verbose:
                    print(f'No matching Full FLASH for {game}/{seed} {variant_name}: '
                          f'{branches[variant_name].source} ({warmup})', file=sys.stderr)
                continue
            if seed in pairs[game]:
                raise ValueError(f'Multiple matched warmups for {game}/{seed} ({variant_name})')
            full, other = branches['retrieval'], branches[variant_name]
            pairs[game][seed] = (full.value, other.value)
            if verbose:
                print(f'{key} {game}/{seed}: {full.source} + {other.source} ({warmup})')
        seeds[key] = {game: tuple(rows) for game, rows in pairs.items()}
        results[key] = {
            game: ([full for full, _ in rows.values()], [other for _, other in rows.values()])
            for game, rows in pairs.items()
        }
        missing = sorted(set(GAMES) - pairs.keys())
        matched = sum(map(len, pairs.values()))
        print(f'{key}: {completed[variant_name]} completed, {matched} pairs, '
              f'{completed[variant_name] - matched} without a matching Full FLASH control, '
              f'{len(pairs)}/{len(GAMES)} games.'
              + (f' Missing: {", ".join(missing)}' if missing else ''))
    return results, seeds
