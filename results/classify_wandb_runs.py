"""Collect only a frozen hash/target queue cohort, including unfinished branches.

    python results/classify_wandb_runs.py --excel
    python results/classify_wandb_runs.py --offline --excel
    python results/classify_wandb_runs.py --experiment grid-v2 --excel
    python results/classify_wandb_runs.py --list-experiments

Named experiments use results/experiments/NAME/{manifest.json,runs.csv,results.xlsx}.
With --excel, both matched comparisons use equal total weight per game for IQM.
By default, combine the hash/target sweeps in DEFAULT_EXPERIMENTS into one report.
No queue is mutated by reporting.

--offline은 이 GPU에서 학습한 결과를 수집하는 것이므로 당연히 이 GPU의 정보를 담아야 할 테고, 이를 빼면 당연히 wandb에서 모든 GPU의 정보를 담아야 해.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import csv
import io
import json
from pathlib import Path
import sqlite3
import sys
import tempfile

import yaml

from hash_target_common import (
    ROOT, FIELDS, PREFIX, atomic_text,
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
    'a6000-20261126-grid',
    'a6000-20261130-qualified-grid-additions',
    'a6000-20261201-reinforcement-baseline-03',
    'a6000-20261201-remaining-grid',
    'titan-20261130-baseline',
    'titan-20261130-gopher-grid',
    'titan-20261201-remaining-grid',
]
DEFAULT_REPORT = 'hash-grid-anchor-rehash-combined'


def get_run_args(run):
    with tempfile.TemporaryDirectory(prefix='storm-grid-metadata-') as directory:
        downloaded = run.file('wandb-metadata.json').download(root=directory, replace=True)
        path = Path(downloaded.name)
        downloaded.close()
        args = json.loads(path.read_text()).get('args')
    if not isinstance(args, list):
        raise ValueError('W&B run has no usable training arguments')
    return args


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
    precision = manifest['evaluation']['precision']
    summary = run.summary
    score = summary.get(f'eval/{precision}/episode_avg_return', summary.get('eval/episode_avg_return'))
    if number(score) is None or summary.get('eval/checkpoint_step') is None:
        # The queue's SIGTERM handler calls wandb.finish() before exiting 143.
        # W&B may therefore say finished even though no final evaluation occurred.
        return dict(common, State='interrupted', Notes='Run ended before final evaluation; awaiting queue continuation')
    args = get_run_args(run)
    proof = plan_proves_source(job, stage, live)
    source_root = Path(job.get('source_root', manifest.get('root', root)))
    check_source(command_arg(args, '--resume_from'), job, stage, source_root, proof)
    returns = [summary.get(f'eval/{precision}/episode_return_{i}', summary.get(f'eval/episode_return_{i}'))
               for i in range(manifest['evaluation']['episodes'])]
    fields = evaluation_fields(score, returns, precision, summary.get('eval/checkpoint_step'),
                               get(run.config, 'JointTrainAgent.EvalEpisodes'), summary.get('eval/seed'), manifest)
    return dict(common, **fields)


def fetch_results(manifest, live_jobs, root, workers=8, project='choemj-kaist/STORM', api=None):
    lookup = {stage['local_name']: (job, stage) for job, stage, _ in expected_rows(manifest)
              if job['warmup_source'] is not None}
    if not lookup:
        return {}, {}
    if api is None:
        import wandb
        api = wandb.Api(timeout=20)
    names = sorted(lookup)
    runs, seen = [], set()
    # Server-side scope filter avoids downloading the historical project.
    for start in range(0, len(names), 80):
        for run in api.runs(project, filters={'config.RunMetadata.local_run_name': {'$in': names[start:start+80]}},
                            per_page=100, lazy=False):
            local_name = get(run.config, 'RunMetadata.local_run_name')
            if local_name in lookup and run.id not in seen:
                runs.append(run)
                seen.add(run.id)
    def inspect(run):
        name = get(run.config, 'RunMetadata.local_run_name')
        job, stage = lookup[name]
        try:
            row = classify_run(run, job, stage, manifest, root, live_jobs.get(job['id']))
            return (job['id'], stage['key']), row, None
        except Exception as error:
            return (job['id'], stage['key']), None, f'{run.id}: {error}'
    grouped, issues = {}, {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for key, row, error in executor.map(inspect, runs):
            if row:
                grouped.setdefault(key, []).append(row)
            if error:
                issues.setdefault(key, []).append(error)
    print(f'W&B: {len(runs)} run(s) matching this campaign only.')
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


def reportable(job):
    conf = effective_config(job)
    return bool(get(conf, PREFIX + 'hash_target_pairs')) or baseline_only(job, conf)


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


def main(workers=8, output_path=None, offline=False, *, manifest_path=None,
         root=ROOT, queue_db=None, gpu_type=None, job_ids=None, project='choemj-kaist/STORM',
         experiment=None, experiments=None, excel_path=None):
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
        assigned = assigned_manifest(manifest, gpu_assignments)
        if offline or not assigned['jobs']:
            remote, issues = {}, {}
        else:
            try:
                remote, issues = fetch_results(assigned, live, root, workers, project)
            except Exception as error:
                raise RuntimeError('W&B query failed. Use --offline --excel to refresh local results.') from error
        rows = collect_rows(assigned, live, root, cached, remote, issues)
        buffer = io.StringIO(newline='')
        writer = csv.DictWriter(buffer, fieldnames=FIELDS, lineterminator='\n')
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
            from convert_csv_to_excel import main as convert_excel
            convert_excel(csv_path=output, output_path=excel_path, manifest_path=manifest_path,
                          experiment=experiment, gpu_assignments=gpu_assignments)
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--experiment', help=f'Select one experiment by name (default: merged {DEFAULT_REPORT})')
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
        experiment = DEFAULT_REPORT if use_defaults else args.experiment
        manifest,csv_path,excel_path=report_paths(experiment,manifest=args.manifest,csv=args.output,
                                                excel=args.excel_output,results_dir=args.root/'results')
        main(args.workers, csv_path, args.offline, manifest_path=manifest, root=args.root,
             queue_db=args.queue_db, gpu_type=args.gpu_type, job_ids=args.job_id, project=args.project,
             experiment=experiment, experiments=DEFAULT_EXPERIMENTS if use_defaults else None,
             excel_path=excel_path if args.excel else None)
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as error:
        raise SystemExit(str(error))
