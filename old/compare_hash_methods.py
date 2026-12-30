"""Compare paired STORM h10-t4 final evaluations across GPU result files.

    python results/compare_hash_methods.py
    python results/compare_hash_methods.py --gpu-type 3090 --output /tmp/3090-pairs.csv

Refresh each local GPU's CSV under results/hash_method_comparison/.
Commit those CSVs from each machine to include them in the combined summary.
"""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import csv
import io
from pathlib import Path
import sqlite3
from statistics import fmean

import yaml

from convert_csv_to_excel import calculate_metrics, hns
from hash_target_common import (
    PREFIX, ROOT, atomic_text, command_arg, effective_config, experiment_name, get,
    local_result, number, read_jobs, same_path, stage_config, stage_specs,
)


EXPERIMENTS = {
    'A6000': 'a6000-h10-t4-pca-itq',
    '3090': 'h10-t4-pca-itq-3090-20261208',
}
HASH_METHOD = PREFIX + 'hash_method'
FIELDS = (
    'gpu_type', 'game', 'seed', 'warmup_checkpoint', 'pair_status',
    'pca_experiment', 'pca_job_id', 'pca_status', 'pca_return', 'pca_hns',
    'itq_experiment', 'itq_job_id', 'itq_status', 'itq_return', 'itq_hns',
    'delta_return', 'delta_hns', 'notes',
)
SCORE_FIELDS = ('pca_return', 'pca_hns', 'itq_return', 'itq_hns', 'delta_return', 'delta_hns')


def comparison_config(config):
    config = deepcopy(config)
    config['JointTrainAgent']['Retrieval'].pop('hash_method', None)
    return config


def retrieval_branch(job, root):
    config = effective_config(job)
    retrieval = config['JointTrainAgent']['Retrieval']
    if retrieval['enable'] not in (True, 'Both', 'retrieval', ['retrieval'],
                                   ['retrieval', 'baseline'], ['baseline', 'retrieval']):
        return None
    grid = retrieval.get('hash_target_pairs') or []
    if [10, 4] in grid:
        stage, = stage_specs(job, [(10, 4)], include_baseline=False)
    elif not grid and (retrieval.get('hash_bits'), retrieval.get('target')) == (10, 4):
        stage = dict(key='retrieval', local_name=job['name'] + '_retrieval', hash_bits=10, target=4)
    else:
        return None

    live = {**job, 'plan': job.get('plan') or {}}
    command = live['plan'].get(stage['key'])
    source = job.get('warmup_source')
    resume = job.get('resume_warmup') or (command_arg(command, '--resume_from') if command else None)
    if source or resume:
        source, resume = (str((root / path).resolve()) for path in (source or resume, resume or source))
    branch = {**live, 'config': config, 'stage': stage, 'warmup_source': source, 'resume_warmup': resume,
              'method': retrieval.get('hash_method', 'pca')}
    branch['settings'] = comparison_config(stage_config(branch, stage))
    return branch


def branch_result(branch, root):
    stage = branch['stage']
    status = branch['status']
    if status == 'cancelled' or not branch['resume_warmup']:
        return dict(State=status)
    agent = branch['config']['JointTrainAgent']
    evaluation = dict(checkpoint_step=agent['FinalEvalStep'], episodes=agent['EvalEpisodes'],
                      seed=agent['EvalSeed'], sample_max_steps=agent['SampleMaxSteps'],
                      precision='bf16' if agent['EvalPrecision'] == 'both' else agent['EvalPrecision'])
    try:
        row = local_result(root, branch, stage, branch, {'evaluation': evaluation})
        if row and row['State'] == 'completed':
            config_path = root / 'runs' / stage['local_name'] / 'config.yaml'
            actual = yaml.safe_load(config_path.read_text())
            if get(actual, HASH_METHOD, 'pca') != branch['method']:
                raise ValueError('Saved run used a different hash method')
            row['config'] = comparison_config(actual)
        if row:
            return row
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as error:
        return dict(State='invalid', Notes=str(error))
    completed = branch.get('completed_branches', [])
    if stage['key'] in completed or status == 'completed':
        return dict(State='missing_result', Notes='Final evaluation file is missing')
    remaining = next((key for key in branch['plan'] if key not in completed), None)
    if status in ('running', 'failed') and remaining not in (None, stage['key']):
        status = 'pending'
    return dict(State=status)


def same_training_settings(pca, itq):
    if pca['settings'] != itq['settings']:
        return False
    old = pca['plan'].get(pca['stage']['key'])
    new = itq['plan'].get(itq['stage']['key'])
    if not old or not new:
        return True
    flag = '--rebuild_retrieval_on_resume'
    if (flag in old) != (flag in new):
        return False
    return (not itq['settings']['JointTrainAgent']['UseDemonstration']
            or same_path(command_arg(old, '-trajectory_path'), command_arg(new, '-trajectory_path')))


def compare_pair(itq, history, root):
    controls = [pca for pca in history if pca['created'] <= itq['created'] and pca['status'] != 'cancelled']
    same_warmup = [pca for pca in controls if same_path(pca['resume_warmup'], itq['resume_warmup'])]
    matches = [pca for pca in same_warmup if same_training_settings(pca, itq)]
    itq_result = branch_result(itq, root)
    pca, pca_result = None, {}
    pair_status = 'incomplete'
    if not itq['resume_warmup']:
        pair_status = 'awaiting_warmup'
    elif not controls:
        pair_status = 'no_prior_pca'
    elif not same_warmup:
        pair_status = 'warmup_mismatch'
    elif not matches:
        pair_status = 'configuration_mismatch'
    else:
        # Prefer a verified completion, then the newest enqueue. Scores never choose the control.
        ordered = sorted(matches, key=lambda job: (job['created'], job['id']), reverse=True)
        for candidate in ordered:
            result = branch_result(candidate, root)
            if pca is None or (pca_result['State'] != 'completed' and result['State'] == 'completed'):
                pca, pca_result = candidate, result
            if result['State'] == 'completed' and (
                itq_result['State'] != 'completed' or result['config'] == itq_result['config']
            ):
                pca, pca_result = candidate, result
                break
        if pca_result['State'] == itq_result['State'] == 'completed':
            pair_status = 'paired' if pca_result['config'] == itq_result['config'] else 'run_config_mismatch'

    row = {key: itq[key] for key in ('gpu_type', 'game', 'seed')}
    row.update(warmup_checkpoint=itq['resume_warmup'], pair_status=pair_status)
    notes = []
    for arm, job, result in (('pca', pca, pca_result), ('itq', itq, itq_result)):
        score = result.get('Eval Return')
        row.update({
            f'{arm}_experiment': job.get('experiment_id') if job else None,
            f'{arm}_job_id': job['id'] if job else None,
            f'{arm}_status': result.get('State'),
            f'{arm}_return': score,
            f'{arm}_hns': hns(itq['game'], score) if score is not None else None,
        })
        if result.get('Notes'):
            notes.append(f'{arm}: {result["Notes"]}')
    if pair_status == 'paired':
        row['delta_return'] = row['itq_return'] - row['pca_return']
        row['delta_hns'] = row['itq_hns'] - row['pca_hns']
    row['notes'] = ' | '.join(notes)
    return row


def collect_pairs(root, gpu_type=None, experiment=None, *, allow_empty=False):
    database = root / 'training_queue' / 'queue.sqlite3'
    if allow_empty and not database.is_file():
        return []
    jobs = read_jobs(database)
    targets = {}
    for job in jobs.values():
        key = model, game, seed = job['gpu_type'], job['game'], job['seed']
        if model not in EXPERIMENTS or (gpu_type and model != gpu_type):
            continue
        if job.get('experiment_id') != (experiment or EXPERIMENTS[model]):
            continue
        branch = retrieval_branch(job, root)
        if branch is None or branch['method'] != 'pca_itq':
            raise ValueError(f'{model} {game}/{seed}: expected a PCA-ITQ h10-t4 branch')
        if key in targets:
            raise ValueError(f'{model} {game}/{seed}: multiple PCA-ITQ jobs in the selected experiment')
        targets[key] = branch
    if not targets and not allow_empty:
        names = experiment or ', '.join(name for model, name in EXPERIMENTS.items() if gpu_type in (None, model))
        raise ValueError(f'No matching PCA-ITQ experiment in the local queue: {names}')

    controls = defaultdict(list)
    for job in jobs.values():
        key = job['gpu_type'], job['game'], job['seed']
        if key in targets and job['created'] <= targets[key]['created']:
            branch = retrieval_branch(job, root)
            if branch and branch['method'] == 'pca':
                controls[key].append(branch)
    return [compare_pair(itq, controls[key], root) for key, itq in sorted(targets.items())]


def write_pairs(path, rows):
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=FIELDS, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, buffer.getvalue())


def read_pairs(path, gpu, experiment):
    rows = {}
    with path.open(newline='', encoding='utf-8') as source:
        reader = csv.DictReader(source, strict=True)
        if reader.fieldnames != list(FIELDS):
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


def print_summary(rows):
    pools = defaultdict(list)
    for row in rows:
        pools[row['gpu_type']].append(row)
    summaries = sorted(pools.items())
    if len(pools) > 1:
        summaries.append(('All GPUs', rows))
    for label, pool in summaries:
        states = Counter(row['pair_status'] for row in pool)
        games = {row['game'] for row in pool}
        print(f'[{label}] {states["paired"]}/{len(pool)} complete pairs across {len(games)} scheduled games')
        print('  ' + ', '.join(f'{state}={count}' for state, count in sorted(states.items())))
        for arm in ('pca', 'itq'):
            counts = Counter(row[f'{arm}_status'] or 'unmatched' for row in pool)
            print(f'  {arm}: ' + ', '.join(f'{state}={count}' for state, count in sorted(counts.items())))
        matched = defaultdict(list)
        for row in pool:
            if row['pair_status'] == 'paired':
                matched[row['game']].append(row)
        if not matched:
            continue
        print('  Game               Pairs   PCA return  PCA-ITQ return    Δ return      Δ HNS')
        for game, pairs in sorted(matched.items()):
            pca, itq, delta, delta_hns = (fmean(row[key] for row in pairs)
                                         for key in ('pca_return', 'itq_return', 'delta_return', 'delta_hns'))
            print(f'  {game:18} {len(pairs):5} {pca:12.2f} {itq:15.2f} {delta:+11.2f} {delta_hns:+10.4f}')
        pca, itq = (calculate_metrics({game: [row[f'{arm}_hns'] for row in pairs]
                                      for game, pairs in matched.items()}) for arm in ('pca', 'itq'))
        print(f'  Aggregate over {len(matched)} paired games (PCA → PCA-ITQ, Δ = PCA-ITQ − PCA)')
        for metric, label in (('mean', 'Mean HNS'), ('median', 'Median HNS'), ('iqm', 'IQM'), ('gap', 'Optimality gap')):
            print(f'  {label:16} {pca[metric]:.4f} → {itq[metric]:.4f} ({itq[metric] - pca[metric]:+.4f})')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--gpu-type', choices=EXPERIMENTS, help='Refresh only this GPU CSV before summarizing all saved results')
    parser.add_argument('--experiment', help='Override the default PCA-ITQ experiment name')
    parser.add_argument('--root', type=Path, default=ROOT, help='STORM-1 checkout containing the queue and run files')
    parser.add_argument('--output', type=Path, help='Export the comparison CSV (filtered by --gpu-type when supplied)')
    args = parser.parse_args(argv)
    try:
        root = args.root.resolve()
        directory = root / 'results' / 'hash_method_comparison'
        if args.experiment:
            directory /= experiment_name(args.experiment)
        paths = {gpu: directory / f'{gpu}.csv' for gpu in sorted(EXPERIMENTS)}
        if args.output and args.output.resolve() in {path.resolve() for path in paths.values()}:
            raise ValueError('GPU result CSVs are written automatically. Choose a separate --output file.')

        local = defaultdict(list)
        for row in collect_pairs(root, args.gpu_type, args.experiment, allow_empty=True):
            local[row['gpu_type']].append(row)
        for gpu, pool in local.items():
            write_pairs(paths[gpu], pool)
            print(f'Saved {paths[gpu]}')

        rows = []
        for gpu, path in paths.items():
            if path.is_file():
                rows.extend(read_pairs(path, gpu, args.experiment or EXPERIMENTS[gpu]))
                if gpu not in local:
                    print(f'Loaded {path}')
        if not rows:
            raise ValueError(f'No matching PCA-ITQ jobs in the local queue or saved CSVs in {directory}')
        print_summary(rows)
        if args.output:
            write_pairs(args.output, (row for row in rows if args.gpu_type in (None, row['gpu_type'])))
            print(f'CSV: {args.output}')
    except (OSError, ValueError, TypeError, KeyError, csv.Error, sqlite3.Error, yaml.YAMLError) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')


if __name__ == '__main__':
    main()
