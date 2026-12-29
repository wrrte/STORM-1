"""Update the main and combined appendix ablation tables in FLASH.tex.

Run with the storm environment. By default, read W&B across all machines and
supplement with local completed runs from the December enqueue_flash.py campaign.
Full FLASH includes all eligible runs. Only pairs sharing game, training seed
and warmup enter each variant column. Both tables show point estimates only.
The first update merges legacy appendix tables and updates their references.
Use --dry-run to check coverage without writing, --verbose for selected run IDs.
Only Full FLASH may fall back to the threshold/target and hash-method sweeps
(threshold 3.5, target 4, 10-bit PCA-ITQ, anchor_weight_r=1). For a given
seed and warmup, the higher of two eligible sweep returns is used once.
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

from ablation_ci import METRICS
from ablation_runs import (DEFAULT_PROJECT, DEFAULT_WORKERS, SETTINGS, local_scores,
                           pair_scores, queue_jobs, sweep_controls, wandb_scores)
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


APPENDIX_BEGIN = '% BEGIN AUTO APPENDIX ABLATION'
APPENDIX_END = '% END AUTO APPENDIX ABLATION'
APPENDIX_LABEL = 'tab:ablation_appendix'
APPENDIX_SECTION = r'\label{sec:appendix_ablation_studies}'


@dataclass(frozen=True)
class Ablation:
    variant_name: str
    marker_name: str
    label: str

    @property
    def begin_marker(self):
        return f'% BEGIN AUTO {self.marker_name} ABLATION'

    @property
    def end_marker(self):
        return f'% END AUTO {self.marker_name} ABLATION'


# Appendix column order follows the five numbered subsections. The old markers
# and labels are needed only when migrating a manuscript for the first time.
ABLATIONS = {
    'neighbor': Ablation('No neighbor', 'NEIGHBOR RETRIEVAL', 'tab:neighbor_retrieval_ablation'),
    'value': Ablation('Absolute value', 'VALUE SIGNAL', 'tab:value_signal_ablation'),
    'add': Ablation('Additive', 'SCORE COMBINATION', 'tab:score_combination_ablation'),
    'random': Ablation('Random neighbors', 'RANDOM NEIGHBOR', 'tab:random_neighbor_ablation'),
    'td_error_only': Ablation('TD-error only', 'TD ERROR ONLY', 'tab:td_error_only_ablation'),
}


def score_columns(lines, results, seeds, source_rows):
    """Compute all rows once. Main-text selection affects only the display."""
    references = {parts[0].strip() for _, parts, _ in source_rows if not metric_name(parts[0])}
    if not results['full']:
        raise ValueError('No eligible Full FLASH scores. Leaving the manuscript unchanged.')
    columns = {}
    for key in ('full', *ABLATIONS):
        # Retain each matched baseline for comparison. The visible Full FLASH
        # column can include additional runs that did not enter these pairs.
        pairs = ({game: (values, values) for game, values in results[key].items()}
                 if key == 'full' else results[key])
        for game, (full, variant) in pairs.items():
            ids = seeds[key][game]
            if (game not in references or not full or len(full) != len(variant)
                    or len(ids) != len(full) or len(set(ids)) != len(ids)
                    or not all(math.isfinite(v) for v in chain(full, variant))):
                raise ValueError(f'Invalid scores or seed IDs for {key}/{game}.')
        rows = main_table_rows(update_table(lines, pairs, unrounded_means=True))
        column = {parts[0].strip(): (parts[BASE_COLUMN].strip(), parts[OURS_COLUMN].strip())
                  for _, parts, _ in rows}
        column['Games / runs'] = (None, f'{len(pairs)} / {sum(len(v[0]) for v in pairs.values())}')
        columns[key] = column
    return columns


def row_cells(columns, keys, label):
    """Compare each variant to its paired control at the table's precision."""
    full = columns['full'][label][1]
    variants = []
    beats_all = True
    direction = -1 if metric_name(label) == 'Optimality Gap' else 1
    for key in keys:
        baseline, score = columns[key][label]
        change = 0
        if baseline not in (None, '-') and score != '-':
            change = direction * (float(score) - float(baseline))
        # Ties and missing comparisons prevent a clean sweep by Full FLASH.
        beats_all = beats_all and change < 0
        variants.append(rf'\textbf{{{score}}}' if change > 0 else score)
    if beats_all:
        full = rf'\textbf{{{full}}}'
    return [label, full, *variants]


def variant_header(key, main):
    # Equal-width boxes set the minimum width of each numeric column without
    # requiring extra LaTeX packages. The appendix has one more column.
    title = ABLATIONS[key].variant_name
    if not main and key in ('value', 'random'):
        title = r'\shortstack[r]{' + title.replace(' ', r'\\') + '}'
    width = '8.5em' if main else '6.6em'
    return rf'\makebox[{width}][r]{{{title}}}'


def render_table(columns, source_rows, main_games=None):
    main = main_games is not None
    keys = MAIN_ABLATION_KEYS if main else tuple(ABLATIONS)
    labels = [parts[0].strip() for _, parts, _ in source_rows]
    games = main_games if main else [label for label in labels if not metric_name(label)]
    metrics = [label for label in labels if metric_name(label)]
    environment = 'table*' if main else 'table'
    label = 'tab:ablation_main' if main else APPENDIX_LABEL
    caption = (
        r'STORM ablations. Aggregate metrics cover the same games as Table~\ref{tab:ablation_appendix}. '
        if main else
        rf'STORM ablations on Atari 100k. Full FLASH uses {SETTINGS["hash_bits"]}-bit PCA-ITQ, '
        rf'$n={SETTINGS["target"]}$, $r={SETTINGS["anchor_weight_r"]}$ and threshold '
        rf'{SETTINGS["z_score_threshold"]}. '
        rf'Additive uses $\tau_{{\mathrm{{add}}}}={SETTINGS["additive_z_score_threshold"]}$ '
        rf'and TD-error only uses $\tau_{{\mathrm{{TD}}}}={SETTINGS["td_error_z_score_threshold"]}$. '
    )
    caption += (
        r'Full FLASH includes all eligible runs. Each variant uses runs matched by game, '
        r'training seed and warmup checkpoint. Bold marks every variant that beats its '
        r'matched Full FLASH score, or Full FLASH when it wins all comparisons in the row. '
    )
    if not main:
        caption += (
            r'Game rows show mean returns. '
            r'Aggregate metrics use unrounded game means in HNS. IQM pools individual run HNS values.'
        )
    table = [
        rf'\begin{{{environment}}}' + ('[!t]' if main else '[!htbp]'),
        r'\centering', r'\small', r'\setlength{\tabcolsep}{4pt}', r'\renewcommand{\arraystretch}{1.15}',
        r'\caption{' + caption.rstrip() + '}', rf'\label{{{label}}}',
        r'\resizebox{\linewidth}{!}{%',
        r'\begin{tabular}{@{}lr' + 'r' * len(keys) + r'@{}}', r'\toprule',
        ' & '.join(['Game / Metric', 'Full FLASH', *(variant_header(k, main) for k in keys)]) + r' \\',
        r'\midrule',
    ]
    for name in ['Games / runs', *games, *metrics]:
        if name == metrics[0] or (games and name == games[0]):
            table.append(r'\midrule')
        table.append(' & '.join(row_cells(columns, keys, name)) + r' \\')
    table.extend([r'\bottomrule', r'\end{tabular}', '}', rf'\end{{{environment}}}', r'\FloatBarrier'])
    return '\n'.join(table) + '\n'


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
    if (not re.fullmatch(r'\s*\\begin\{(table\*?)\}.*\\end\{\1\}\s*'
                         r'(?:\\FloatBarrier\s*)?', body, flags=re.DOTALL)
            or len(re.findall(r'\\begin\{table\*?\}', body)) != 1
            or len(re.findall(r'\\end\{table\*?\}', body)) != 1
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
    if tuple(metrics) != METRICS:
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
    """Accept a complete legacy template or the combined layout, never a mix."""
    lines = document.splitlines(keepends=True)
    rows = validate_references(lines, games)
    main = marked_table_bounds(lines, MAIN_BEGIN_MARKER, MAIN_END_MARKER, 'tab:ablation_main')
    combined = marked_table_bounds(lines, APPENDIX_BEGIN, APPENDIX_END, APPENDIX_LABEL)
    legacy = [marked_table_bounds(lines, spec.begin_marker, spec.end_marker, spec.label)
              for spec in ABLATIONS.values()]
    if not main or (combined and any(legacy)) or (not combined and not all(legacy)):
        raise ValueError('Expected the main table and either five original or one combined appendix table.')
    sections = [i for i, line in enumerate(lines) if APPENDIX_SECTION in tex_code(line)]
    if len(sections) != 1 or main[1] >= sections[0]:
        raise ValueError('Cannot locate the ablation appendix after the main table.')
    start = sections[0]
    end = next((i for i in range(start + 1, len(lines))
                if re.match(r'\s*\\(?:section\*?\{|end\{document\})', tex_code(lines[i]))), len(lines))
    while end > start and lines[end - 1].strip() in ('', r'\clearpage', r'\onecolumn', r'\newpage'):
        end -= 1
    if any(not start < a < b < end for a, b in ([combined] if combined else legacy)):
        raise ValueError('A performance table is outside the ablation appendix.')
    return rows, main, combined, legacy, start, end


def migrate_appendix(lines, legacy, start, end, table):
    """Keep the five explanations and both trigger-frequency tables in place."""
    newline = '\r\n' if lines[start].endswith('\r\n') else '\n'
    for begin, finish in sorted(legacy, reverse=True):
        del lines[begin:finish + 1]
        end -= finish - begin + 1

    # Correct obsolete protocol statements only in the original appendix.
    appendix = ''.join(lines[start:end]).replace('\r\n', '\n')
    appendix = appendix.replace('$n=16$', '$n=4$').replace(
        r'$16\times16=256$ grouped contexts and 768 random contexts',
        r'$16\times4=64$ grouped contexts and 960 random contexts'
    ).replace(r'W_{\text{sum}}=768+16=784', r'W_{\text{sum}}=960+16=976')
    appendix = appendix.replace('the default anchor setting, training seeds.',
                                'the default anchor setting, and matched training seeds.')
    appendix = appendix.replace(r'\clearpage' + '\n' + r'\subsection{Ablation 5:',
                                r'\subsection{Ablation 5:')
    appendix = appendix.replace(r'\tau_{\mathrm{TD}}=3.8.', r'\tau_{\mathrm{TD}}=3.5.')
    # The calibration sweep still identifies 3.8 as the closest frequency
    # match. It is distinct from the 3.5 setting used for the performance runs.
    appendix = appendix.replace(
        r'We selected $\tau_{\mathrm{TD}}=3.8$ to approximately match the mean anchor-trigger '
        r'frequency of Full FLASH at $\tau_z=3.5$. We measured',
        r'The performance comparison uses $\tau_{\mathrm{TD}}=3.5$. In a separate analysis, we measured'
    ).replace(
        ' This trigger-frequency comparison provides the basis for the threshold choice, with the same '
        'neighbor-retrieval configuration, context-allocation rule, loss weighting, and training budget.', ''
    ).replace('The selected TD-error-only setting is bold.',
              'Bold marks the closest frequency match to Full FLASH.')
    appendix = appendix.replace(
        r'Table~\ref{tab:td_error_only_ablation} compares final evaluation returns for Full FLASH and '
        'TD-error only across all 26 Atari 100k games, using three matched training seeds per game. '
        'Game means and aggregate metrics are computed from unrounded individual-run returns.', '')
    appendix = appendix.replace(
        '\\paragraph{Paired aggregate differences.}\n'
        'Full FLASH improves mean evaluation return on 14 of the 26 games. The Full FLASH minus '
        'TD-error-only differences in Mean HNS, Median HNS, IQM, and Optimality Gap are $+0.0698$, '
        '$+0.0516$, $+0.0191$, and $-0.0014$, respectively, computed before rounding. All four '
        'point estimates favor Full FLASH with approximately matched average anchor-trigger frequency.', '')
    appendix = re.sub(r'\n{3,}', '\n\n', appendix.rstrip())
    appendix += f'\n\n{APPENDIX_BEGIN}\n{table}{APPENDIX_END}\n'
    lines[start:end] = [appendix.replace('\n', newline)]
    document = ''.join(lines)
    for spec in ABLATIONS.values():
        document = document.replace(rf'\ref{{{spec.label}}}', rf'\ref{{{APPENDIX_LABEL}}}')
    return document


def update_ablation_tables(document, results, paired_seeds, games=MAIN_GAMES):
    """Validate and render both tables in memory before replacing the file."""
    rows, main, combined, legacy, start, end = validate_template(document, games)
    lines = document.splitlines(keepends=True)
    columns = score_columns(lines, results, paired_seeds, rows)
    appendix = render_table(columns, rows)
    if combined:
        document = replace_marked_table(lines, combined, appendix)
    else:
        document = migrate_appendix(lines, legacy, start, end, appendix)
    # The appendix follows the main table, so the original main bounds still apply.
    updated = replace_marked_table(document.splitlines(keepends=True), main,
                                   render_table(columns, rows, games))
    validate_template(updated, games)
    return updated


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--offline', action='store_true', help='Use local runs and cached sweep controls.')
    source.add_argument('--wandb-only', action='store_true', help='Use W&B runs and cached sweep controls.')
    parser.add_argument('--project', default=DEFAULT_PROJECT, help='W&B entity/project')
    parser.add_argument('--workers', type=int, default=DEFAULT_WORKERS,
                        help='Maximum concurrent W&B run inspections (default: %(default)s).')
    parser.add_argument('--tex', type=Path, default=DEFAULT_TEX)
    parser.add_argument('--main-games', nargs='*', default=MAIN_GAMES, metavar='GAME',
                        help='Main game rows in display order. Omit names for metrics only.')
    parser.add_argument('--verbose', action='store_true',
                        help='Print sweep candidates and paired run IDs without changing selection.')
    parser.add_argument('--dry-run', action='store_true', help='Collect and validate without writing TeX.')
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers must be at least 1')

    original = args.tex.read_bytes()
    document = original.decode('utf-8')
    validate_template(document, args.main_games)
    jobs = queue_jobs()
    controls = sweep_controls(verbose=args.verbose)
    print('Only current enqueue_flash.py ablations are eligible. Missing Full FLASH '
          'controls use the higher matching sweep return per game, seed and warmup.')
    remote = () if args.offline else wandb_scores(args.project, workers=args.workers, jobs=jobs)
    local = () if args.wandb_only else local_scores(jobs=jobs)
    results, paired_seeds = pair_scores(chain(remote, local), args.verbose, controls=controls)
    print('Check the surrounding prose separately. The first update merges the appendix '
          'tables and corrects legacy protocol text '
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
    print(f'Checked main and combined appendix ablation tables in {args.tex}.')


if __name__ == '__main__':
    main()
