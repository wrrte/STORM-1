"""Update the four main-text comparisons and five appendix tables in FLASH.tex.

Run with the storm environment. By default, read W&B across all machines and
supplement with local completed runs from the December enqueue_flash.py campaign.
Only pairs sharing game, training seed and warmup enter each comparison.
Use --dry-run to check coverage without writing, --verbose for selected run IDs.
Exclude older experiments and sweeps from both sides, including Full FLASH.
"""

import argparse
from dataclasses import dataclass
from itertools import chain
import math
from pathlib import Path
import re
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from update_tex import (
    BASE_COLUMN,
    OURS_COLUMN,
    extract_float,
    main_table_rows,
    metric_name,
    update_table,
)

from ablation_runs import (DEFAULT_PROJECT, DEFAULT_WORKERS, SETTINGS, local_scores,
                           pair_scores, queue_jobs, wandb_scores)
from hash_target_common import atomic_text

DEFAULT_TEX = SCRIPT_DIR.parents[1] / 'ICML_paper' / 'FLASH.tex'
# 본문에 표시할 게임을 원하는 순서로 지정하세요. CLI --main-games로도 변경 가능합니다.
MAIN_GAMES = [
    'Assault',
    'BankHeist',
    'Boxing',
    'ChopperCommand',
    'Gopher',
    'Kangaroo',
    'Krull',
    'KungFuMaster',
    'MsPacman',
    'Pong',
]
ATARI_GAME_COUNT = 26
MAIN_BEGIN_MARKER = '% BEGIN AUTO MAIN ABLATION'
MAIN_END_MARKER = '% END AUTO MAIN ABLATION'
MAIN_ABLATION_KEYS = ('neighbor', 'random', 'value', 'add')


@dataclass(frozen=True)
class Ablation:
    variant_name: str
    marker_name: str
    label: str
    caption: str

    @property
    def method_names(self):
        return ('Full FLASH', self.variant_name)

    @property
    def begin_marker(self):
        return f'% BEGIN AUTO {self.marker_name} ABLATION'

    @property
    def end_marker(self):
        return f'% END AUTO {self.marker_name} ABLATION'


ABLATIONS = {
    'neighbor': Ablation(
        'No neighbor', 'NEIGHBOR RETRIEVAL',
        'tab:neighbor_retrieval_ablation',
        'Full FLASH groups anchors with retrieved neighbors. No neighbor uses only anchors ($n=1$). ',
    ),
    'random': Ablation(
        'Random neighbors', 'RANDOM NEIGHBOR',
        'tab:random_neighbor_ablation',
        'The random variant replaces hash-matched neighbors with uniformly sampled replay contexts. ',
    ),
    'value': Ablation(
        'Absolute value', 'VALUE SIGNAL',
        'tab:value_signal_ablation',
        r'Absolute value replaces the temporal difference $V(s_t)-V(s_{t-1})$ with $V(s_t)$. ',
    ),
    'add': Ablation(
        'Additive', 'SCORE COMBINATION',
        'tab:score_combination_ablation',
        'Additive sums the transformed TD-error and value signals instead of multiplying them. ',
    ),
    'td_error_only': Ablation(
        'TD-error only', 'TD ERROR ONLY',
        'tab:td_error_only_ablation',
        'TD-error only selects anchors without the temporal value-difference factor. ',
    ),
}

# Preserve the original neighbor-table defaults for callers updating one table.
NEIGHBOR = ABLATIONS['neighbor']
METHOD_NAMES = NEIGHBOR.method_names
BEGIN_MARKER = NEIGHBOR.begin_marker
END_MARKER = NEIGHBOR.end_marker


def bold_best_scores(label, cells):
    """Highlight displayed maxima (minima for Optimality Gap), including ties."""
    values = [extract_float(cell) for cell in cells]
    available = [value for value in values if value is not None]
    if not available:
        return cells
    best = (min if metric_name(label) == 'Optimality Gap' else max)(available)
    return [rf'\textbf{{{cell}}}' if value == best else cell
            for cell, value in zip(cells, values)]


def ablation_table_rows(lines, results):
    """Use the paper's Random/Human references without rounding intermediate means."""
    for game, scores in results.items():
        if (len(scores) != 2 or not scores[0] or len(scores[0]) != len(scores[1])
                or any(not math.isfinite(score) for values in scores for score in values)):
            raise ValueError(f'Invalid paired scores for {game}.')
    return main_table_rows(update_table(lines, results, unrounded_means=True))


def protocol_caption(ablation, results):
    count = sum(len(full) for full, _ in results.values())
    settings = (f"Full FLASH uses {SETTINGS['hash_bits']}-bit PCA-ITQ, "
                f"target $n={SETTINGS['target']}$ and $r={SETTINGS['anchor_weight_r']}$. ")
    if ablation == ABLATIONS['td_error_only']:
        settings += rf"TD-error only uses $\tau_{{\mathrm{{TD}}}}={SETTINGS['td_error_z_score_threshold']}$. "
    elif ablation == ABLATIONS['add']:
        settings += rf"Additive uses $\tau_{{\mathrm{{add}}}}={SETTINGS['additive_z_score_threshold']}$. "
    if not count:
        return settings + 'No matched training seeds are available yet. '
    return (settings + f'Matched training seeds across {len(results)} games '
            f'give {count} paired observations. ')


def render_ablation_table(lines, results, ablation=NEIGHBOR):
    # Reuse the main-table calculation in memory for identical normalization,
    # rounding, and pooled per-seed IQM. Project only the two score columns.
    calculated_rows = ablation_table_rows(lines, results)
    games = [parts[0].strip() for _, parts, _ in calculated_rows
             if metric_name(parts[0]) is None]
    missing_references = set(results) - set(games)
    if missing_references:
        raise ValueError(f"Games missing from the main table: {sorted(missing_references)}")

    table = [
        r'\begin{table}[!htbp]',
        r'\centering',
        r'\small',
        r'\caption{' + ablation.caption + protocol_caption(ablation, results) +
        r'Mean, Median, and Optimality Gap use unrounded human-normalized game means. IQM pools '
        r'the unrounded human-normalized scores. '
        r'Bold indicates the best score in each pair (lower for Optimality Gap), '
        r'including ties.}',
        rf'\label{{{ablation.label}}}',
        r'\begin{tabular}{lrr}',
        r'\toprule',
        f'Game & {ablation.method_names[0]} & {ablation.method_names[1]} ' + r'\\',
        r'\midrule',
    ]
    metrics_started = False
    for _, parts, _ in calculated_rows:
        label = parts[0].strip()
        is_metric = metric_name(label) is not None
        if is_metric and not metrics_started:
            table.append(r'\midrule')
            metrics_started = True
        full, variant = bold_best_scores(label, [parts[BASE_COLUMN].strip(),
                                                parts[OURS_COLUMN].strip()])
        table.append(f'{label} & {full} & {variant} ' + r'\\')
    # Flush the table before the next subsection or Extended Related Work.
    table.extend([r'\bottomrule', r'\end{tabular}', r'\end{table}', r'\FloatBarrier'])
    return '\n'.join(table) + '\n'


def update_ablation_table(document, results, ablation=NEIGHBOR):
    lines = document.splitlines(keepends=True)
    bounds = marked_table_bounds(lines, ablation.begin_marker, ablation.end_marker,
                                 ablation.label)
    if bounds is None:
        raise ValueError(f'Missing {ablation.marker_name} ablation table markers.')
    table = render_ablation_table(lines, results, ablation)
    return replace_marked_table(lines, bounds, table)


def tex_code(line):
    """Ignore LaTeX comments when inspecting labels and section boundaries."""
    return re.split(r'(?<!\\)%', line, maxsplit=1)[0]


def marked_table_bounds(lines, begin_marker, end_marker, label):
    """Reject ambiguous or oversized blocks before replacing any document text."""
    begins = [i for i, line in enumerate(lines) if line.strip() == begin_marker]
    ends = [i for i, line in enumerate(lines) if line.strip() == end_marker]
    if not begins and not ends:
        return None
    if len(begins) != 1 or len(ends) != 1 or begins[0] >= ends[0]:
        raise ValueError(f'Expected exactly one ordered pair of {begin_marker} markers.')
    begin, end = begins[0], ends[0]
    body = '\n'.join(tex_code(line) for line in lines[begin + 1:end])
    label_text = rf'\label{{{label}}}'
    if (not re.fullmatch(r'\s*\\begin\{table\}.*\\end\{table\}\s*'
                         r'(?:\\FloatBarrier\s*)?', body, flags=re.DOTALL)
            or body.count(r'\begin{table}') != 1
            or body.count(r'\end{table}') != 1
            or body.count(label_text) != 1
            or sum(tex_code(line).count(label_text) for line in lines) != 1
            or any(line.strip().startswith(('% BEGIN AUTO ', '% END AUTO '))
                   for line in lines[begin + 1:end])):
        raise ValueError(f'Markers for {label} must enclose only its single table '
                         'and optional FloatBarrier, with a unique table label.')
    return begin, end


def replace_marked_table(lines, bounds, table):
    begin, end = bounds
    newline = '\r\n' if lines[begin].endswith('\r\n') else '\n'
    return (''.join(lines[:begin + 1]) + table.replace('\n', newline)
            + ''.join(lines[end:]))


def validate_references(lines, games):
    source_rows = main_table_rows(lines)
    metrics = [metric_name(parts[0]) for _, parts, _ in source_rows if metric_name(parts[0])]
    if metrics != ['#Superhuman', 'Mean', 'Median', 'IQM', 'Optimality Gap']:
        raise ValueError('Unexpected aggregate metrics in tab:main_performance.')
    references = {parts[0].strip(): parts for _, parts, _ in source_rows
                  if metric_name(parts[0]) is None}
    if len(references) != ATARI_GAME_COUNT:
        raise ValueError(f'Main ablation summary requires {ATARI_GAME_COUNT} game references; '
                         f'found {len(references)} in tab:main_performance.')
    for game, parts in references.items():
        random, human = (extract_float(parts[column]) for column in (1, 2))
        if (random is None or human is None or not math.isfinite(random)
                or not math.isfinite(human) or random == human):
            raise ValueError(f'Invalid Random/Human references for {game}.')
    unknown = set(games) - references.keys()
    if unknown:
        raise ValueError(f'Unknown --main-games entries: {sorted(unknown)}. '
                         f'Choose from: {", ".join(references)}')
    if len(games) != len(set(games)):
        raise ValueError('--main-games must not contain duplicate games.')
    return source_rows


def validate_template(document, games):
    """Catch missing markers or an incompatible paper before the long API query."""
    lines = document.splitlines(keepends=True)
    validate_references(lines, games)
    blocks = [(MAIN_BEGIN_MARKER, MAIN_END_MARKER, 'tab:ablation_main')]
    blocks.extend((spec.begin_marker, spec.end_marker, spec.label) for spec in ABLATIONS.values())
    for begin, end, label in blocks:
        if marked_table_bounds(lines, begin, end, label) is None:
            raise ValueError(f'Missing table markers for {label}.')


def render_main_ablation_table(lines, results, paired_seeds, games):
    """Use the same available-game cells as the appendix, then select display rows."""
    source_rows = validate_references(lines, games)

    cells = {}
    for key in MAIN_ABLATION_KEYS:
        for game, scores in results[key].items():
            if len(paired_seeds[key][game]) != len(scores[0]):
                raise ValueError(f'Missing paired seed IDs for {key}: {game}.')
        # Never pass the selected display games to the aggregation routine.
        cells[key] = {parts[0].strip(): parts
                      for _, parts, _ in ablation_table_rows(lines, results[key])}

    # Keep the ICML layout and bold each pair independently, even if baselines agree.
    titles = ('Neighbor retrieval', 'Neighbor source', 'Value signal', 'Combination')
    groups = [(title, [(key, BASE_COLUMN, 'Full FLASH'),
                       (key, OURS_COLUMN, ABLATIONS[key].variant_name)])
              for key, title in zip(MAIN_ABLATION_KEYS, titles, strict=True)]
    columns = [column for _, group in groups for column in group]
    caption = (
        r'Ablations on STORM (Tables~\ref{tab:neighbor_retrieval_ablation}, '
        r'\ref{tab:random_neighbor_ablation}, \ref{tab:value_signal_ablation}, '
        r'and \ref{tab:score_combination_ablation}). '
        r'Aggregate metrics match the corresponding appendix tables. '
    )
    caption += (r'Bold indicates the best score within each comparison group '
                r'(lower for Optimality Gap), including ties.')
    table = [
        r'\begin{table}[!htbp]', r'\centering', r'\small',
        r'\setlength{\tabcolsep}{5pt}',
        r'\caption{' + caption + '}', r'\label{tab:ablation_main}',
        r'\resizebox{0.8\linewidth}{!}{%',
        r'\begin{tabular}{@{}l' + 'r' * len(columns) + r'@{}}', r'\toprule',
        ' & ' + ' & '.join(rf'\multicolumn{{{len(group)}}}{{c}}{{{title}}}'
                          for title, group in groups) + r' \\',
    ]
    offset = 2
    rules = []
    for _, group in groups:
        rules.append(rf'\cmidrule(lr){{{offset}-{offset + len(group) - 1}}}')
        offset += len(group)
    headers = [r'\shortstack{' + name.replace(' ', r'\\') + '}'
               for _, _, name in columns]
    table.extend([' '.join(rules),
                  'Game / Metric & ' + ' & '.join(headers) + r' \\',
                  r'\midrule'])
    metrics = [parts[0].strip() for _, parts, _ in source_rows if metric_name(parts[0])]
    for label in [*games, *metrics]:
        if games and label == metrics[0]:
            table.append(r'\midrule')
        values = [value for _, group in groups
                  for value in bold_best_scores(label, [cells[key][label][column].strip()
                                                        for key, column, _ in group])]
        table.append(' & '.join([label, *values]) + r' \\')
    table.extend([r'\bottomrule', r'\end{tabular}', '}', r'\end{table}', r'\FloatBarrier'])
    return '\n'.join(table) + '\n'


def update_ablation_tables(document, results, paired_seeds, games=MAIN_GAMES):
    """Validate and render all blocks in memory before replacing the file."""
    if not any(results.values()):
        raise ValueError('No matched enqueue_flash.py pairs. Leaving the manuscript unchanged.')
    for key, ablation in ABLATIONS.items():
        document = update_ablation_table(document, results[key], ablation)
    lines = document.splitlines(keepends=True)
    bounds = marked_table_bounds(lines, MAIN_BEGIN_MARKER, MAIN_END_MARKER, 'tab:ablation_main')
    if bounds is None:
        raise ValueError('Missing main ablation table markers.')
    return replace_marked_table(lines, bounds, render_main_ablation_table(lines, results, paired_seeds, games))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--offline', action='store_true', help='Use only local final evaluations.')
    source.add_argument('--wandb-only', action='store_true', help='Skip the local results scan.')
    parser.add_argument('--project', default=DEFAULT_PROJECT, help='W&B entity/project')
    parser.add_argument('--workers', type=int, default=DEFAULT_WORKERS,
                        help='Maximum concurrent W&B run inspections (default: %(default)s).')
    parser.add_argument('--tex', type=Path, default=DEFAULT_TEX)
    parser.add_argument('--main-games', nargs='*', default=MAIN_GAMES, metavar='GAME',
                        help='Main game rows in display order. Omit names for metrics only.')
    parser.add_argument('--verbose', action='store_true', help='Print run IDs for each selected pair.')
    parser.add_argument('--dry-run', action='store_true', help='Collect and validate without writing TeX.')
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers must be at least 1')

    original = args.tex.read_bytes()
    document = original.decode('utf-8')
    validate_template(document, args.main_games)
    jobs = queue_jobs()
    print('Using enqueue_flash.py jobs only, including Full FLASH. Historical sweeps are excluded.')
    remote = () if args.offline else wandb_scores(args.project, workers=args.workers, jobs=jobs)
    local = () if args.wandb_only else local_scores(jobs=jobs)
    results, paired_seeds = pair_scores(chain(remote, local), args.verbose)
    print('Check the surrounding prose separately. Only marked tables will be updated '
          f"(target {SETTINGS['target']}, TD threshold {SETTINGS['td_error_z_score_threshold']}).")
    updated = update_ablation_tables(document, results, paired_seeds, args.main_games)
    if args.dry_run:
        print('Dry run complete. No files written.')
        return
    if args.tex.read_bytes() != original:
        raise RuntimeError(f'{args.tex} changed during collection. Rerun to keep those edits.')
    if updated != document:
        mode = args.tex.stat().st_mode & 0o777
        atomic_text(args.tex, updated)
        args.tex.chmod(mode)
    print(f'Checked main and five appendix ablation tables in {args.tex}.')


if __name__ == '__main__':
    main()
