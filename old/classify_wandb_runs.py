"""Collect frozen sweep cohorts, including unfinished branches.

    python results/classify_wandb_runs.py --excel
    python results/classify_wandb_runs.py --offline --excel
    python results/classify_wandb_runs.py --experiment grid-v2 --excel
    python results/classify_wandb_runs.py --list-experiments

Named experiments use results/experiments/NAME/{manifest.json,runs.csv,results.xlsx}.
With --excel, both matched comparisons use equal total weight per game for IQM.
By default, combine the experiments in DEFAULT_EXPERIMENTS by sweep axis.
No queue is mutated by reporting.

--offline은 이 GPU에서 학습한 결과를 수집하는 것이므로 당연히 이 GPU의 정보를 담아야 할 테고, 이를 빼면 당연히 wandb에서 모든 GPU의 정보를 담아야 해.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import csv
import io
import json
from pathlib import Path
import re
import sqlite3
from statistics import fmean
import sys
import tempfile

import yaml

from hash_target_common import (
    ROOT, DEFAULT_REPORT, DEFAULT_THRESHOLD_REPORT, HASH_AXIS, THRESHOLD_AXIS, PREFIX, atomic_text, csv_fields,
    build_manifest, command_arg, config_mismatch, effective_config, expected_rows, get, load_manifest,
    now, number, read_csv_rows, read_jobs, report_lock, same_path, stage_config,
    report_paths, list_experiments, plan_proves_source, check_source, evaluation_fields, local_result,
    assigned_manifest, baseline_only, bind_baseline_warmups, merge_manifests, report_gpu_assignments,
    select_branch_rows, validate_row,
)


DEFAULT_EXPERIMENTS = [
    'hash-grid-anchor-rehash-20261125',
    'hash-grid-anchor-rehash-3090-additions-20261126',
    'hash-grid-anchor-rehash-3090-retrieval-only-20261127',
    'hash-grid-anchor-rehash-3090-additions-retrieval-only-20261127',
    'hash-grid-anchor-rehash-3090-roadrunner-retrieval-only-20261127',
    'hash-grid-anchor-rehash-3090-baseline-backfill-20261210',
    'a6000-20261126-grid',
    'a6000-20261130-qualified-grid-additions',
    'a6000-20261201-reinforcement-baseline-03',
    'a6000-20261201-remaining-grid',
    'a6000-20261210-warmup-baselines',
    'titan-20261214-gopher-baseline-backfill',
    'titan-20261130-baseline',
    'titan-20261130-gopher-grid',
    'titan-20261201-remaining-grid',
    'threshold-target-3090-pca-itq-20261210',
    'threshold-target-a6000-pca-itq-20261210',
    'threshold-target-titan-pca-itq-20261212',
]
DEFAULT_WORKERS = 100


def get_run_metadata(run):
    with tempfile.TemporaryDirectory(prefix='storm-grid-metadata-') as directory:
        downloaded = run.file('wandb-metadata.json').download(root=directory, replace=True)
        path = Path(downloaded.name)
        downloaded.close()
        metadata = json.loads(path.read_text())
    if not isinstance(metadata.get('args'), list):
        raise ValueError('W&B run has no usable training arguments')
    return metadata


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


def classify_run(run, job, stage, manifest, root, live=None):
    """An exact UUID-containing local run name is required; names/seeds alone never match."""
    if get(run.config, 'RunMetadata.local_run_name') != stage['local_name']:
        return None
    if (get(run.config, 'RunMetadata.seed') != job['seed']
            or get(run.config, 'RunMetadata.game') != job['game']):
        raise ValueError('W&B game/seed mismatch')
    created = datetime.fromisoformat(str(run.created_at).replace('Z', '+00:00'))
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    if created.timestamp() + 1 < job['created']:
        raise ValueError('W&B run predates its frozen queue job')
    reason = config_mismatch(run.config, stage_config(job, stage))
    if reason:
        raise ValueError(reason)
    common = {'Run ID': run.id, 'Created At': created.isoformat(), 'Source': 'wandb',
              'Updated At': getattr(run, 'updated_at', None) or now()}
    if run.state != 'finished':
        return dict(common, State={'running': 'running', 'crashed': 'failed', 'failed': 'failed',
                                   'killed': 'interrupted'}.get(run.state, 'pending'))
    fields = wandb_evaluation(run, manifest)
    if fields['State'] == 'completed':
        args = get_run_metadata(run)['args']
        proof = plan_proves_source(job, stage, live)
        source_root = Path(job.get('source_root', manifest.get('root', root)))
        check_source(command_arg(args, '--resume_from'), job, stage, source_root, proof)
    return dict(common, **fields)


def fetch_results(manifest, live_jobs, root, workers=DEFAULT_WORKERS, project='choemj-kaist/STORM', api=None):
    lookup = {stage['local_name']: (job, stage) for job, stage, _ in expected_rows(manifest)
              if job['warmup_source'] is not None}
    if not lookup:
        return {}, {}
    if api is None:
        import wandb
        api = wandb.Api(timeout=20)

    def inspect(run):
        name = get(run.config, 'RunMetadata.local_run_name')
        job, stage = lookup[name]
        try:
            row = classify_run(run, job, stage, manifest, root, live_jobs.get(job['id']))
            return (job['id'], stage['key']), row, None
        except Exception as error:
            return (job['id'], stage['key']), None, f'{run.id}: {error}'
    names = sorted(lookup)
    seen, pending = set(), []
    grouped, issues = {}, {}
    print(f'W&B: querying {len(names)} branch name(s), with up to {workers} concurrent run inspections.', flush=True)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        # Stream scoped results from the paginator and collect inspections in query order.
        for start in range(0, len(names), 80):
            filters = {'config.RunMetadata.local_run_name': {'$in': names[start:start + 80]}}
            for run in api.runs(project, filters=filters, per_page=100, lazy=False):
                local_name = get(run.config, 'RunMetadata.local_run_name')
                if local_name in lookup and run.id not in seen:
                    seen.add(run.id)
                    pending.append(executor.submit(inspect, run))
        for future in pending:
            key, row, error = future.result()
            if row:
                grouped.setdefault(key, []).append(row)
            if error:
                issues.setdefault(key, []).append(error)
    print(f'W&B: {len(seen)} run(s) matching this campaign only.')
    return grouped, issues


def base_state(job, stage, live):
    if not live:
        return 'pending'
    if live['status'] in ('paused', 'cancelled'):
        return live['status']
    remaining = [key for key in (live.get('plan') or {s['key']: None for s in job['stages']})
                 if key not in live.get('completed_branches', [])]
    if remaining and stage['key'] == remaining[0]:
        return {'running': 'running', 'failed': 'failed'}.get(live['status'], 'pending')
    return 'pending'


def collect_rows(manifest, live_jobs, root, cached=None, remote=None, remote_issues=None):
    output = []
    for job, stage, expected in expected_rows(manifest):
        key = job['id'], stage['key']
        live = live_jobs.get(job['id'])
        row = dict(expected, State=base_state(job, stage, live), **{'Attempt Count': 0, 'Notes': ''})
        if row['State'] == 'cancelled':
            output.append(row)
            continue
        if job['warmup_source'] is None:
            row['Notes'] = 'Awaiting the shared warmup selected by the queue'
            output.append(row)
            continue
        notes = list((remote_issues or {}).get(key, []))
        candidates = list((remote or {}).get(key, []))
        previous = (cached or {}).get(key)
        if previous and previous.get('State') == 'completed':
            candidates.append({**previous, 'Source': 'cached:' + previous.get('Source', '').removeprefix('cached:')})
        try:
            plan_proves_source(job, stage, live)
        except ValueError as error:
            row.update(State='invalid', Notes=str(error))
            output.append(row)
            continue
        try:
            local = local_result(root, job, stage, live, manifest)
            if local:
                candidates.append(local)
        except (ValueError, KeyError, TypeError, OSError, yaml.YAMLError) as error:
            notes.append(f'local: {error}')
        complete = [candidate for candidate in candidates if candidate.get('State') == 'completed']
        if complete:
            # One observation per branch; never average retry attempts.
            complete.sort(key=lambda c: (c.get('Source') == 'local', c.get('Source') == 'wandb',
                                         str(c.get('Created At', '')), str(c.get('Run ID', ''))), reverse=True)
            chosen = complete[0]
            row.update({k: v for k, v in chosen.items() if k not in expected})
            if len(complete) > 1:
                notes.append(f'{len(complete)} completed records; selected {chosen.get("Source")}, no retry averaging')
        elif candidates:
            chosen = max(candidates, key=lambda c: (c.get('State') == 'evaluating', str(c.get('Created At', ''))))
            # The queue owns scheduling state. A stale running/finished W&B
            # attempt must not turn a pending retry into an active/completed run.
            row.update({k: v for k, v in chosen.items() if k not in expected and k != 'State'})
            if live is None or (row['State'] == 'running' and chosen.get('State') == 'evaluating'):
                row['State'] = chosen['State']
        elif notes:
            row['State'] = 'invalid'
        row['Attempt Count'] = len([c for c in candidates if c.get('Run ID')])
        row['Notes'] = '; '.join(filter(None, [row.get('Notes'), *notes]))
        # Incomplete results never carry a numeric final score into Excel.
        if row['State'] != 'completed':
            for column in ('Eval Return', 'Eval Checkpoint Step', 'Eval Precision', 'Eval Episodes', 'Eval Seed', 'Episode SD'):
                row[column] = None
        output.append(row)
    return output


def warmup_reference_scores(manifest, rows, root, references, *, project=None, live_jobs=None,
                            include_hash_baselines=False):
    """Pick a representative score for each exact warmup in the frozen cohort."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from collect_warmup_scores import TARGET_STEP, path_key
    from select_shared_warmups import BASELINE, Reference, Snapshot, candidate_pools, eligible_run, read_reports

    chosen = {}

    def consider_baseline(identity, score, source, priority):
        rank = (priority, -score, source)
        if identity not in chosen or rank < chosen[identity][0]:
            chosen[identity] = rank, dict(score=score, method='Baseline', source=source)

    for row in select_branch_rows(rows):
        if (row['Setting'] == 'Baseline' and row['State'] == 'completed'
                and (score := number(row.get('Eval Return'))) is not None):
            evidence = row.get('Run ID') or row['Job ID']
            consider_baseline(row['Warmup ID'], score, f'현재 보고서 · {evidence}', 0)

    def key(game, gpu, seed, source, step):
        return game, gpu, seed, path_key(source, 'ckpt'), step

    targets, sweep_cutoffs = defaultdict(set), {}
    for job in manifest['jobs']:
        identity = key(job['game'], job['gpu_type'], job['seed'], job['warmup_source'], job['warmup_step'])
        if identity[3] is not None:
            targets[identity].add(job['warmup_id'])
            if any(stage['key'] != 'baseline' for stage in job['stages']):
                prefix = identity[:4]
                sweep_cutoffs[prefix] = min(sweep_cutoffs.get(prefix, job['created']), job['created'])

    if include_hash_baselines or manifest.get('axis') == THRESHOLD_AXIS:
        reference_path, reference_csv, _ = report_paths(DEFAULT_REPORT, results_dir=root/'results')
        if reference_path.is_file():
            reference_manifest = load_manifest(reference_path)
            if reference_manifest['evaluation'] == manifest['evaluation']:
                for row in read_cache(reference_csv, reference_manifest).values():
                    if row['Stage'] != 'baseline' or row['State'] != 'completed':
                        continue
                    matches = targets.get(key(row['Game'], row['GPU Type'], int(row['Seed']),
                                              row['Warmup Directory'], number(row['Actual Warmup Step'])), ())
                    if len(matches) == 1:
                        evidence = row.get('Run ID') or row['Job ID']
                        consider_baseline(next(iter(matches)), number(row['Eval Return']), f'해시 스윕 보고서 · {evidence}', 1)

    if live_jobs is None:
        database = root / 'training_queue/queue.sqlite3'
        live_jobs = read_jobs(database) if database.is_file() else {}
    frozen_ids = {job['id'] for job in manifest['jobs']}
    target_paths = {identity[:4] for identity in targets}
    for job_id, job in live_jobs.items():
        prefix = key(job['game'], job['gpu_type'], job['seed'], job.get('warmup_source'), None)[:4]
        if job_id in frozen_ids or prefix not in target_paths:
            continue
        if job.get('threshold_target_pairs') or get(effective_config(job), PREFIX + 'hash_target_pairs'):
            sweep_cutoffs[prefix] = min(sweep_cutoffs.get(prefix, job['created']), job['created'])
        if not job.get('resume_warmup') or 'baseline' not in (job.get('completed_branches') or []):
            continue
        try:
            local = build_manifest({job_id: job}, root, gpu_type=None, job_ids=[job_id])
        except (OSError, ValueError, TypeError, KeyError) as error:
            print(f'Excluded reference job {job_id}: {error}', file=sys.stderr)
            continue
        matches = targets.get((*prefix, local['jobs'][0]['warmup_step']), ())
        if len(matches) != 1 or local['evaluation'] != manifest['evaluation']:
            continue
        for row in collect_rows(local, {job_id: job}, root):
            if row['State'] == 'completed' and row['Stage'] == 'baseline':
                consider_baseline(next(iter(matches)), row['Eval Return'], f'로컬 warmup 평가 · {job_id}', 1)

    archives = dict(checkpoint_step=100000, episodes=20, seed=0, precision='bf16', sample_max_steps=102000)
    if manifest['evaluation'] != archives:
        return {identity: score for identity, (_, score) in chosen.items()}

    latest = root / 'training_queue/warmup_scores_post_prune_v2'
    default = root / 'training_queue/warmup_scores'
    archived_baselines, prior_scores = {}, defaultdict(dict)
    for model in sorted({identity[1] for identity in targets}):
        pattern = f'{model}/*/report.json'
        for directory in (default, latest):
            reports, _, _ = read_reports(directory, pattern=pattern, allow_empty=True)
            for _, report in reports:
                collected = archive_time(report.get('collected_at'))
                for row in report['runs']:
                    if (row['state'] != 'finished' or row['warmup_target_step'] != TARGET_STEP
                            or (project and row['wandb_project'] != project)):
                        continue
                    identity = key(row['game'], row['gpu_type'], row['seed'], row['warmup_source'], row['warmup_saved_step'])
                    matches = targets.get(identity, ())
                    if len(matches) != 1 or not eligible_run(row, False):
                        continue
                    warmup_id = next(iter(matches))
                    run = row['wandb_project'], row['run_id']
                    if row['retrieval_enable'] is False:
                        archived_baselines[run] = row, warmup_id
                    elif (row['retrieval_enable'] is True and collected is not None
                          and (cutoff := sweep_cutoffs.get(identity[:4])) is not None and collected < cutoff
                          and not archived_sweep(row)):
                        prior_scores[warmup_id][run] = row['final_score']

    snapshot_ids = {Snapshot.from_row(row): warmup_id for row, warmup_id in archived_baselines.values()}
    refs = {game: Reference(*references[game]) for game, *_ in targets if game in references}
    pools = candidate_pools((row for row, _ in archived_baselines.values()), refs,
                            dict.fromkeys(snapshot_ids, ''), False, all_methods=True)
    for methods in pools.values():
        for candidates in methods.get(BASELINE, {}).values():
            for candidate in candidates:
                evidence = f'기존 warmup 평가 · {", ".join(candidate.run_ids)}'
                consider_baseline(snapshot_ids[candidate.snapshot], candidate.score, evidence, 2)
    scores = {identity: score for identity, (_, score) in chosen.items()}
    for warmup_id, observations in prior_scores.items():
        ids = ', '.join(sorted(run_id for _, run_id in observations))
        scores.setdefault(warmup_id, dict(score=fmean(observations.values()), method='스윕 전 평가 평균',
                                         source=f'스윕 전 완료 평가 {len(observations)}건 · {ids}'))
    return scores


def fetch_warmup_baselines(manifest, missing, project, api, workers):
    """Find completed W&B baselines for warmups that have no local or archived reference."""
    if not missing:
        return {}
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from collect_warmup_scores import arguments, path_key
    from queue_train import gpu_type

    snapshots, seeds = defaultdict(set), defaultdict(set)
    for job in manifest['jobs']:
        game, seed, warmup_id = job['game'], job['seed'], job['warmup_id']
        for source in (job['warmup_source'], job['resume_warmup']):
            path = path_key(source, 'ckpt', 'training_queue')
            if path is not None:
                snapshots[game, seed, path].add((warmup_id, job['gpu_type']))
                if warmup_id in missing:
                    seeds[game].add(seed)
    if not seeds:
        return {}

    def inspect(run):
        config = run.config
        game, seed = get(config, 'RunMetadata.game'), get(config, 'RunMetadata.seed')
        precision = get(config, 'JointTrainAgent.EvalPrecision')
        evaluation = manifest['evaluation']
        if (run.state != 'finished' or seed not in seeds.get(game, ())
                or get(config, PREFIX + 'enable') is not False
                or get(config, 'JointTrainAgent.SampleMaxSteps') != evaluation['sample_max_steps']
                or ('bf16' if precision == 'both' else precision) != evaluation['precision']):
            return None
        try:
            fields = wandb_evaluation(run, manifest)
            if fields['State'] != 'completed':
                return None
            metadata = get_run_metadata(run)
            flags = arguments(metadata['args'], {'--resume_from', '--resume_warmup'})
            model = metadata.get('gpu')
            observed_gpu = gpu_type(model) if isinstance(model, str) and model else None
        except Exception as error:
            print(f'W&B baseline {run.id}: could not verify final evaluation ({type(error).__name__})', file=sys.stderr)
            return None
        path = path_key(flags.get('--resume_from') or flags.get('--resume_warmup'), 'ckpt', 'training_queue')
        matches = snapshots.get((game, seed, path), ())
        if observed_gpu is not None:
            matches = {(warmup_id, gpu) for warmup_id, gpu in matches if gpu == observed_gpu}
        if len(matches) == 1:
            warmup_id, _ = next(iter(matches))
            if warmup_id in missing:
                return warmup_id, (run.created_at, run.id), fields['Eval Return']
        return None

    filters = {'state': 'finished', 'config.' + PREFIX + 'enable': False,
               'config.RunMetadata.game': {'$in': sorted(seeds)},
               'config.RunMetadata.seed': {'$in': sorted(set().union(*seeds.values()))}}
    chosen = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        runs = api.runs(project, filters=filters, per_page=100, lazy=False)
        for match in executor.map(inspect, runs):
            if match is not None:
                warmup_id, order, score = match
                if warmup_id not in chosen or chosen[warmup_id][0] < order:
                    chosen[warmup_id] = order, dict(score=score, method='Baseline', source=f'W&B baseline · {order[1]}')
    return {identity: score for identity, (_, score) in chosen.items()}


def archive_time(value):
    if not isinstance(value, str):
        return None
    try:
        timestamp = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError:
        return None
    return timestamp.timestamp() if timestamp.tzinfo is not None else None


def archived_sweep(row):
    config = row['wandb_config']
    names = (row.get('run_name'), row.get('branch'), get(config, 'RunMetadata.local_run_name'))
    return bool(get(config, PREFIX + 'hash_target_pairs')) or any(
        re.search(r'(?:^|[_-])(?:retrieval_)?(?:h\d+|z\d+(?:p\d+)?)_t\d+(?:$|[_-])', name)
        for name in names if isinstance(name, str))


def reportable(job):
    conf = effective_config(job)
    return bool(job.get('threshold_target_pairs') or get(conf, PREFIX + 'hash_target_pairs')) or baseline_only(job, conf)


def check_frozen_scope(manifest, live, experiments):
    frozen = {job['id'] for job in manifest['jobs']}
    if any(identity not in frozen and job.get('experiment_id') in experiments
           and reportable(job) for identity, job in live.items()):
        raise ValueError('New jobs reused a frozen experiment name. Use a different --experiment name.')


def read_cache(path, manifest):
    try:
        return read_csv_rows(path, manifest, allow_missing=True)
    except ValueError as error:
        print(f'Ignoring {path}: {error}', file=sys.stderr)
        return {}


def inherit_cache(cached, previous, manifest):
    expected = {(row['Job ID'], row['Stage']): row for _, _, row in expected_rows(manifest)}
    for key, row in previous.items():
        if key not in expected or row.get('State') != 'completed' or cached.get(key, {}).get('State') == 'completed':
            continue
        candidate = {**row, 'Campaign ID': manifest['campaign_id']}
        try:
            validate_row(candidate, expected[key], manifest)
        except ValueError:
            continue
        cached[key] = candidate


def combined_manifest(experiments, experiment, previous, sources, live, root):
    previous_names = set(previous.get('experiment_names', [])) if previous else set()
    keep_previous = bool(previous_names) and previous_names.issubset(experiments)
    if keep_previous and previous.get('axis') == THRESHOLD_AXIS:
        previous_stages = {job['id']: job['stages'] for job in previous['jobs']}
        keep_previous = all(previous_stages.get(job['id']) == job['stages']
                            for name in previous_names & sources.keys() for job in sources[name]['jobs'])
    scopes = [previous] if keep_previous else []
    captured = set(previous_names) if keep_previous else set()
    live_names = {job.get('experiment_id') for job in live.values()
                  if job.get('experiment_id') in experiments and reportable(job)}
    for name in experiments:
        if name in captured:
            continue
        if name in sources:
            scopes.append(sources[name])
        elif name in live_names:
            scopes.append(build_manifest(live, root, gpu_type=None, experiment=name))
        elif name in previous_names:
            raise ValueError(f'Missing source manifest for retained experiment {name!r}')
        else:
            print(f'Waiting for a local queue or saved manifest for {name}.', file=sys.stderr)
            continue
        captured.add(name)
    if not scopes:
        raise ValueError('No configured experiments are available in the local queue or saved manifests')
    scopes = [bind_baseline_warmups(scope, live, root, sources.values()) for scope in scopes]
    if keep_previous and len(scopes) == 1:
        return scopes[0]
    manifest = merge_manifests(scopes, experiment)
    manifest['experiment_names'] = [name for name in experiments if name in captured]
    return manifest


def default_report_groups(root, database):
    reports = {HASH_AXIS: DEFAULT_REPORT, THRESHOLD_AXIS: DEFAULT_THRESHOLD_REPORT}
    known_axes = {}
    for axis, report in reports.items():
        manifest, _, _ = report_paths(report, results_dir=root/'results')
        if manifest.is_file():
            known_axes.update(dict.fromkeys(load_manifest(manifest).get('experiment_names', []), axis))
    if database.is_file():
        for job in read_jobs(database).values():
            name = job.get('experiment_id')
            if name in DEFAULT_EXPERIMENTS and reportable(job):
                axis = THRESHOLD_AXIS if job.get('threshold_target_pairs') else HASH_AXIS
                if known_axes.setdefault(name, axis) != axis:
                    raise ValueError(f'Experiment {name} has jobs with different sweep axes')
    groups = defaultdict(list)
    for name in DEFAULT_EXPERIMENTS:
        source, _, _ = report_paths(name, results_dir=root/'results')
        if source.is_file():
            known_axes[name] = load_manifest(source).get('axis', HASH_AXIS)
        if name in known_axes:
            groups[known_axes[name]].append(name)
        else:
            print(f'Waiting for a local queue or saved manifest for {name}.', file=sys.stderr)
    if not groups:
        raise ValueError('No configured experiments are available in the local queue or saved manifests')
    return [(report, groups[axis]) for axis, report in reports.items() if axis in groups]


def main(workers=DEFAULT_WORKERS, output_path=None, offline=False, *, manifest_path=None,
         root=ROOT, queue_db=None, gpu_type=None, job_ids=None, project='choemj-kaist/STORM',
         experiment=None, experiments=None, excel_path=None, allow_local_fallback=False):
    root = Path(root).resolve()
    manifest_path, output, _ = report_paths(experiment, manifest=manifest_path, csv=output_path, results_dir=root/'results')
    database = Path(queue_db) if queue_db else root / 'training_queue/queue.sqlite3'
    with report_lock(manifest_path):
        live = read_jobs(database) if database.exists() else {}
        previous = load_manifest(manifest_path) if manifest_path.exists() else None
        if previous and experiment and previous.get('experiment_name') not in (None, experiment):
            raise ValueError('The selected manifest belongs to another --experiment')
        source_paths = {name: report_paths(name, results_dir=root/'results')[:2] for name in experiments or ()}
        sources = {name: load_manifest(path) for name, (path, _) in source_paths.items() if path.exists()}
        if experiments:
            manifest = combined_manifest(experiments, experiment, previous, sources, live, root)
        elif previous:
            manifest = previous
        else:
            pool = gpu_type if gpu_type is not None else None if experiment else '3090'
            manifest = build_manifest(live, root, gpu_type=pool, job_ids=job_ids, experiment=experiment)
        if experiments or (previous and experiment):
            check_frozen_scope(manifest, live, experiments or [experiment])
        if not experiments:
            manifest = bind_baseline_warmups(manifest, live, root)
        if previous and previous is not manifest:
            cached = {}
            inherit_cache(cached, read_cache(output, previous), manifest)
        else:
            cached = read_cache(output, manifest)
        for name, source in sources.items():
            inherit_cache(cached, read_cache(source_paths[name][1], source), manifest)
        gpu_assignments = report_gpu_assignments(manifest, database, root/'results')
        assigned = assigned_manifest(manifest, gpu_assignments, root=root)
        api = None
        if offline or not any(job['warmup_source'] is not None for job in assigned['jobs']):
            remote, issues = {}, {}
        else:
            try:
                import wandb
                api = wandb.Api(timeout=20)
                remote, issues = fetch_results(assigned, live, root, workers, project, api=api)
            except Exception as error:
                if not allow_local_fallback:
                    raise RuntimeError('W&B query failed. Use --offline --excel to refresh local results.') from error
                print(f'W&B query failed ({type(error).__name__}). Using verified local and cached results.', file=sys.stderr)
                api, remote, issues = None, {}, {}
        rows = collect_rows(assigned, live, root, cached, remote, issues)
        buffer = io.StringIO(newline='')
        writer = csv.DictWriter(buffer, fieldnames=csv_fields(manifest), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        if previous is not manifest:
            atomic_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
            print(f'Frozen campaign: {len(manifest["jobs"])} jobs → {manifest_path}')
        atomic_text(output, buffer.getvalue())
        branches = select_branch_rows(rows)
        completed = sum(row['State'] == 'completed' for row in branches)
        print(f'{completed}/{len(branches)} completed branches → {output}')
        if excel_path is not None:
            from convert_csv_to_excel import REFERENCE_SCORES, main as convert_excel
            scores = warmup_reference_scores(assigned, rows, root, REFERENCE_SCORES, project=project, live_jobs=live)
            if assigned['pairs']:
                warmups = {job['warmup_id'] for job in assigned['jobs'] if job['warmup_source'] is not None}
                missing = warmups - {identity for identity, score in scores.items() if score['method'] == 'Baseline'}
                if api is not None and missing:
                    try:
                        baselines = fetch_warmup_baselines(assigned, missing, project, api, workers)
                    except Exception as error:
                        print(f'W&B warmup baseline query failed: {error}', file=sys.stderr)
                    else:
                        scores.update(baselines)
                        missing.difference_update(baselines)
                print(f'Baseline: {len(warmups) - len(missing)}/{len(warmups)} shared warmup(s) verified.')
            convert_excel(csv_path=output, output_path=excel_path, manifest_path=manifest_path,
                          experiment=experiment, gpu_assignments=gpu_assignments, warmup_scores=scores, root=root)
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--workers', type=int, default=DEFAULT_WORKERS,
                        help='Maximum number of concurrent W&B run inspections (default: %(default)s)')
    parser.add_argument('--experiment', help='Select one experiment by name (default: merged reports by sweep axis)')
    parser.add_argument('--list-experiments', action='store_true', help='List named queues and saved experiment reports without contacting W&B')
    parser.add_argument('--output', type=Path, help='Optional override of the experiment CSV path')
    parser.add_argument('--manifest', type=Path, help='Optional override of the experiment manifest path')
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--queue-db', type=Path)
    parser.add_argument('--gpu-type', help='Optional GPU pool filter for first capture (legacy default: 3090)')
    parser.add_argument('--job-id', action='append', help='Optional exact Job IDs for first capture')
    parser.add_argument('--project', default='choemj-kaist/STORM')
    parser.add_argument('--offline', action='store_true', help='Read local final evaluations and this campaign CSV only')
    parser.add_argument('--excel', action='store_true', help='Refresh the settings-first and samples-first Excel comparisons')
    parser.add_argument('--excel-output', type=Path)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers must be positive')
    return args


if __name__ == '__main__':
    args = parse_args()
    try:
        if args.list_experiments:
            database=args.queue_db or args.root/'training_queue/queue.sqlite3'
            live=read_jobs(database) if database.exists() else {}
            for name,count in list_experiments(live,args.root/'results'):
                print(f'{name}: {count} job(s)')
            raise SystemExit(0)
        use_defaults = args.experiment is None and not (args.manifest or args.job_id or args.gpu_type)
        database = args.queue_db or args.root/'training_queue/queue.sqlite3'
        reports = default_report_groups(args.root, database) if use_defaults else [(args.experiment, None)]
        for index, (experiment, names) in enumerate(reports):
            manifest, csv_path, excel_path = report_paths(
                experiment, manifest=args.manifest, csv=args.output if index == 0 else None,
                excel=args.excel_output if index == 0 else None, results_dir=args.root/'results')
            main(args.workers, csv_path, args.offline, manifest_path=manifest, root=args.root,
                 queue_db=args.queue_db, gpu_type=args.gpu_type, job_ids=args.job_id, project=args.project,
                 experiment=experiment, experiments=names, excel_path=excel_path if args.excel else None,
                 allow_local_fallback=use_defaults and args.excel)
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as error:
        raise SystemExit(str(error))
