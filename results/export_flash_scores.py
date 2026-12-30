"""A. Refresh the editable ICML score book from finished W&B runs (storm environment)."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import re
import sqlite3
from statistics import median
import sys
import tempfile
from types import SimpleNamespace

from openpyxl import Workbook, load_workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

import ablation_runs as ar
from classify_wandb_runs import warmup_reference_scores
from convert_csv_to_excel import REFERENCE_SCORES
from hash_target_common import ROOT, DEFAULT_REPORT, DEFAULT_THRESHOLD_REPORT, load_manifest
from queue_train import read_seed_files
from collect_warmup_scores import path_key, arguments

HOME = ROOT.parent
BOOK = HOME / 'ICML_paper/experiment/flash_scores.xlsx'
PROJECTS = {'STORM': 'STORM', 'DRAMA': 'Mamba_dreamer', 'TWISTER': 'nnet'}
METHODS = {'baseline': 'Baseline', 'retrieval': 'Full FLASH', 'target1': 'No neighbor',
           'value': 'Absolute value', 'add': 'Additive', 'randomneighor': 'Random neighbors',
           'td_error_only': 'TD-error only'}
GAMES = tuple(REFERENCE_SCORES)
BRANCHES = {m: tuple(METHODS) if m == 'STORM' else ('baseline', 'retrieval') for m in PROJECTS}
FILTERS = {
    'STORM': {'$or': [
        {'config.JointTrainAgent.Retrieval.enable': False,
         'createdAt': {'$gte': '2026-11-20T00:00:00Z'}},
        {'createdAt': {'$gte': ar.FLASH_START.isoformat()},
         'config.JointTrainAgent.Retrieval.hash_method': 'pca_itq',
         'config.JointTrainAgent.Retrieval.hash_bits': 10,
         'config.JointTrainAgent.Retrieval.target': {'$in': [1, 4]}}]},
    'DRAMA': {'config.DramaQueue.stage': {'$in': ['baseline', 'retrieval']}},
    'TWISTER': {'displayName': {'$regex': 'queue-.*_[XO]/atari100k-'}},
}
CACHE = Path.home() / '.cache/flash-paper/launches'
FLAGS = {'--resume_from', '--branch_experiment', '-config_path', '-n', '-seed', '-env_name',
         '--checkpoint', '--seed'}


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
    for entry in read_seed_files().values():
        if entry['enabled'] and entry['warmups']:
            if len(entry['warmups']) != 1:
                raise ValueError(f"Ambiguous STORM warmup: {entry['game']}/{entry['seed']}")
            selected[entry['game'], entry['seed']] = entry['warmups'][0]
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
        return bool(ar.branch_for(t))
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


def historical_baselines():
    # Some original warmups predate RunMetadata. Use only verified Baseline records.
    jobs = []
    for e in read_seed_files().values():
        if not e['enabled']:
            continue
        for w in e['warmups']:
            jobs.append(dict(game=e['game'], gpu_type=e['gpu_type'], seed=e['seed'],
                             warmup_source=w, warmup_step=int(w.split('_')[-1]),
                             warmup_id=w, id=w, stages=[]))
    values = warmup_reference_scores(dict(jobs=jobs, evaluation=ar.EVALUATION), [], ROOT,
                                     REFERENCE_SCORES, live_jobs={}, include_hash_baselines=True)
    for j in jobs:
        row = values.get(j['id'])
        if row and row['method'] == 'Baseline':
            yield ar.Score(j['game'], j['seed'], j['id'], 'baseline', row['score'],
                           'archive/' + row['source'])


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
        return ar.inspect_wandb_run(proxy, jobs)
    if (train.get('EvalPrecision') not in ('both', 'bf16') or train['SampleMaxSteps'] != 102000
            or train['Retrieval'].get('warmup_steps') != 50000):
        return None
    fields = ar.wandb_evaluation(run, ar.MANIFEST)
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
        paths.add(ar.identity(meta['game'], meta['seed'], str(resume)))
    if len(paths) != 1:
        raise ValueError('Inconsistent baseline source')
    return ar.Score(*paths.pop(), 'baseline', fields['Eval Return'], 'wandb/' + run.id, run.created_at)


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
    return ar.Score(game, seed, warm, branch, run.summary['evaluate/score'], 'wandb/' + run.id,
                    run.created_at)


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
    return ar.Score(game, seed, warmups.pop(), 'retrieval' if on else 'baseline',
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


def decisions(model, paths):
    """Read queue decisions, including optional copies from another GPU server."""
    local = HOME / ('Drama' if model == 'DRAMA' else 'TWISTER') / 'training_queue/queue.sqlite3'
    sql = ("SELECT game,seed,decision,source FROM screening_seeds" if model == 'DRAMA' else
           "SELECT game,seed,decision,source FROM jobs WHERE branch='baseline' AND decision IS NOT NULL")
    by_game = defaultdict(dict)
    for path in ([local] if local.is_file() else []) + paths:
        db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
        try:
            for game, seed, decision, source in db.execute(sql):
                warm = None
                if source:
                    warm = Path(source).parent.name if model == 'DRAMA' else Path(source).parent.parent.name
                by_game[canonical(game)][seed] = (decision, warm)
        finally:
            db.close()
    return by_game


def cohort(model, records, extra_dbs):
    if model == 'STORM':
        return {(g, n): (w, '등록') for (g, n), w in registry().items()}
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
            if status == 'rejected' or (pinned and pinned != warm):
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
            print(f'{model}/{game}: ambiguous candidates, supply --{model.lower()}-db. See _runs.')
        for seed, values in pairs.items():
            chosen[game, seed] = values
    return chosen


START = 5
AUTO, MANUAL = 'auto', 'manual'
SYNC = ('Model', 'Game', 'Seed', 'Warmup', 'Branch', 'Exported', 'Mode', 'Source')
SOURCES = ('Model', 'Game', 'Seed', 'Warmup', 'Branch', 'Return', 'Source', 'Created')
FIRST_COL = 3


def headers(model):
    return ['Game', 'Seed', *(METHODS[k] for k in BRANCHES[model]), 'Selection', 'Warmup']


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
            if [c.value for c in ws[4]] != headers(model):
                raise ValueError(f'{model}: unexpected columns')
            if ws.max_row != START + 5 * len(GAMES) - 1:
                raise ValueError(f'{model}: expected five rows per game')
            for i, game in enumerate(GAMES):
                seen = set()
                for offset in range(5):
                    row = START + 5*i + offset
                    label, seed, *values, state, warm = [c.value for c in ws[row]]
                    if label != (game if not offset else None):
                        raise ValueError(f'{model}!A{row}: unexpected game or row order')
                    if seed is None and not any(v is not None for v in [warm, state, *values]):
                        continue
                    if (type(seed) is not int or not 0 <= seed < 2**32 or seed in seen
                            or not isinstance(warm, str) or not warm.strip()):
                        raise ValueError(f'{model}!B{row}: invalid or duplicate seed, or missing warmup')
                    seen.add(seed)
                    selection[model, game, seed] = (warm, state)
                    for j, (branch, value) in enumerate(zip(BRANCHES[model], values), FIRST_COL):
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


def style(cell, bg, fg='16314B', bold=False, size=10, align='center'):
    cell.fill = PatternFill('solid', fgColor=bg)
    cell.font = Font(name='Calibri', color=fg, size=size, bold=bold)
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
    for i, width in enumerate([23, 14] + [max(16, len(name)+4) for name in columns[2:-2]] + [18, 36], 1):
        ws.column_dimensions[get_column_letter(i)].width = width
    ws.column_dimensions[get_column_letter(last)].hidden = True
    visible = last - 1
    ws.print_area = f'A1:{get_column_letter(visible)}{START + 5*len(GAMES)-1}'
    for i, text in enumerate([f'{model}    /    Atari 100k     •     Evaluation return',
                              '숫자 수정 또는 삭제 → 다음 수집에도 유지     |     노란색은 수동 입력, 보라색은 지정한 run',
                              '26 games  ×  5 seeds    •    빈칸은 미수집 또는 제외    •    셀 메모에서 출처 확인'], 1):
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
    check.add(f'C5:{get_column_letter(last-2)}{4+len(GAMES)*5}')
    for i, game in enumerate(GAMES):
        rows = sorted((seed, warm, state) for (g, seed), (warm, state) in chosen.items() if g == game)
        if len(rows) > 5:
            raise ValueError(f'{model}/{game}: too many selected seeds')
        top = START + 5*i
        ws.merge_cells(start_row=top, end_row=top+4, start_column=1, end_column=1)
        style(ws.cell(top, 1, game), 'DCEAF5' if not i%2 else 'E8F1F7', bold=True, align='left')
        for j in range(5):
            row = top+j
            ws.row_dimensions[row].height = 18
            bg = ('FFFFFF', 'F2F6FA')[i%2]
            for c in range(2, last):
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
            for col, branch in enumerate(BRANCHES[model], FIRST_COL):
                key = model, game, seed, warm, branch
                value, mode, source = cells[key]
                c = ws.cell(row, col, value)
                c.number_format = '#,##0.0###'
                color = ('FFF0B8' if mode == MANUAL else 'E9DDFF' if mode != AUTO
                         else 'E2F6F0' if branch == 'retrieval' and value is not None else bg)
                style(c, color, '07574D' if col == 4 else '16314B', col==4)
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


def publish(path, original, data, entity, pins, resets, extra, allow_removed=False):
    previous = read_book(path)[0] if original is not None else {}
    wb = Workbook()
    wb.remove(wb.active)
    wb.properties.creator = entity
    cells = {}
    for model, records in data.items():
        chosen = cohort(model, records, extra.get(model, []))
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
    dropped = [address(k) for k,v in previous.items() if v[0] is not None and v[1] == AUTO
               and (k not in cells or cells[k][0] is None)]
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


def collect(api, args):
    jobs = ar.queue_jobs()
    inspect = validator(jobs)
    records = {m: list(online(api, m, args.entity, args.workers, inspect)) for m in PROJECTS}
    storm = records['STORM']
    if args.entity == 'choemj-kaist':
        archive = list(historical_baselines())
        storm.extend(legacy_wandb(api, args.entity + '/STORM', archive))
        if not args.wandb_only:
            storm.extend(ar.local_scores(jobs=jobs))
            storm.extend(archive)
            storm.extend(ar.sweep_controls().values())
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
    original = a.output.read_bytes() if a.output.exists() else None
    if original is not None:
        read_book(a.output)
    records = collect(api_client(), a)
    publish(a.output, original, records, a.entity, pins, set(a.reset),
            {'DRAMA': a.drama_db, 'TWISTER': a.twister_db}, a.allow_removals)


if __name__ == '__main__':
    main()
