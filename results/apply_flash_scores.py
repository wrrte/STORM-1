"""B. Apply a reviewed flash_scores.xlsx to the manuscript and paired CI figures offline."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from itertools import chain
import math
from pathlib import Path
import os
import re
import sys
import tempfile

import numpy as np
from openpyxl import Workbook, load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_flash_scores as source
from export_flash_scores import SETTINGS, Score

sys.path.insert(0, str(source.BOOK.parent))
import plot_main_performance as chart


# Appendix order follows the numbered subsections. Use the exporter's column names.
ABLATION_BRANCHES = dict(neighbor='target1', value='value', add='add',
                         random='randomneighor', td_error_only='td_error_only', separate='separate')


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
    for key, variant_name in ABLATION_BRANCHES.items():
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
        missing = sorted(set(source.GAMES) - pairs.keys())
        matched = sum(map(len, pairs.values()))
        print(f'{key}: {completed[variant_name]} completed, {matched} pairs, '
              f'{completed[variant_name] - matched} without a matching Full FLASH control, '
              f'{len(pairs)}/{len(source.GAMES)} games.'
              + (f' Missing: {", ".join(missing)}' if missing else ''))
    return results, seeds


# Main-table parsing, HNS aggregates, and TeX formatting.
BASE_COLUMN = 3
OURS_COLUMN = 4
DELTA_COLUMN = 5


def format_val(value):
    if np.isnan(value):
        return "-"
    if value.is_integer():
        return str(int(value))
    return f"{value:.1f}"


def extract_float(value):
    match = re.search(r"-?\d+\.?\d*", str(value).replace(",", ""))
    return float(match.group(0)) if match else None


def calc_iqm(values):
    """Trim 25% from each tail of the pooled game-by-seed HNS values."""
    if not values:
        return np.nan
    values = np.sort(values)
    trim = int(len(values) * 0.25)
    trimmed = values[trim:len(values) - trim]
    return np.mean(trimmed) if len(trimmed) else np.nan


def main_table_rows(lines):
    """Return only data rows belonging to tab:main_performance."""
    label_index = next(
        (index for index, line in enumerate(lines) if r"\label{tab:main_performance}" in line
         and not line.lstrip().startswith("%")),
        None,
    )
    if label_index is None:
        raise ValueError("Could not find tab:main_performance.")

    expected_header = [
        "Game", "Random", "Human", "STORM", "STORM+ours", r"$\Delta$",
        "DRAMA", "DRAMA+ours", r"$\Delta$",
    ]
    rows = []
    header_found = False
    for index in range(label_index + 1, len(lines)):
        line = lines[index]
        if line.lstrip().startswith("%"):
            continue
        if any(marker in line for marker in (r"\bottomrule", r"\end{tabular}", r"\end{table}")):
            if header_found:
                return rows
            break
        if "&" not in line:
            continue
        body, separator, tail = line.partition(r"\\")
        parts = body.split("&")
        if parts[0].strip() == "Game":
            actual_header = [part.strip() for part in parts]
            if actual_header == expected_header + ["TWISTER", "TWISTER+ours", r"$\Delta$"]:
                expected_header = actual_header
            if actual_header != expected_header:
                raise ValueError("Unexpected column layout in tab:main_performance.")
            header_found = True
        elif header_found:
            if len(parts) != len(expected_header) or not separator:
                raise ValueError(f"Malformed main performance row at line {index + 1}.")
            rows.append((index, parts, separator + tail))

    raise ValueError("Could not find the main performance table header and end.")


def number_text(cell):
    # Remove color specifications before extracting numbers (e.g. green!50!black).
    cell = re.sub(r"\\textcolor\{[^{}]*\}", "", cell)
    match = re.search(r"[+-]?\d+(?:\.\d+)?", cell.replace(",", ""))
    return match.group(0) if match else None


def metric_name(label):
    label = label.strip().lstrip("\\")
    return next(
        (name for name in ("#Superhuman", "Mean", "Median", "IQM", "Optimality Gap")
         if label.startswith(name)),
        None,
    )


def format_delta(base_text, ours_text, metric):
    if base_text is None or ours_text is None:
        return "-"
    # Subtract displayed decimal values exactly so delta agrees with the table.
    delta = Decimal(ours_text) - Decimal(base_text)
    if metric and metric != "#Superhuman":
        text = f"{delta:.3f}"
    else:
        text = format(delta, "f")
        if "." in text:
            text = text.rstrip("0").rstrip(".")
    if delta == 0:
        return text.lstrip("-")
    if delta > 0:
        text = "+" + text
    # Lower Optimality Gap is better; other metrics improve when they increase.
    improves = delta < 0 if metric == "Optimality Gap" else delta > 0
    color = "green" if improves else "red"
    return f"\\textcolor{{{color}}}{{{text}}}"


def reset_values(lines):
    """Clear only this method's baseline, +ours, and delta cells."""
    for index, parts, ending in main_table_rows(lines):
        for column in (BASE_COLUMN, OURS_COLUMN, DELTA_COLUMN):
            parts[column] = " - "
        lines[index] = "&".join(parts) + ending
    return lines


def format_values(lines):
    for index, parts, ending in main_table_rows(lines):
        base_text = number_text(parts[BASE_COLUMN])
        ours_text = number_text(parts[OURS_COLUMN])
        parts[OURS_COLUMN] = f" {ours_text if ours_text is not None else '-'} "
        delta = format_delta(base_text, ours_text, metric_name(parts[0]))
        parts[DELTA_COLUMN] = f" {delta} "
        lines[index] = "&".join(parts) + ending
    return lines


def update_table(lines, results, reset=True, *, unrounded_means=False):
    """Use full-precision game means for ablations, preserving legacy defaults."""
    lines = reset_values(lines.copy()) if reset else lines.copy()
    hns_values = {BASE_COLUMN: [], OURS_COLUMN: []}
    seed_hns_values = {BASE_COLUMN: [], OURS_COLUMN: []}
    for index, parts, ending in main_table_rows(lines):
        if metric_name(parts[0]):
            continue
        game = parts[0].strip()
        if game in results:
            for column, scores in zip((BASE_COLUMN, OURS_COLUMN), results[game]):
                parts[column] = f" {format_val(np.mean(scores))} "
        lines[index] = "&".join(parts) + ending

        random_value = extract_float(parts[1])
        human_value = extract_float(parts[2])
        if random_value is None or human_value is None or human_value == random_value:
            continue
        if game in results:
            # Each matched (game, training seed) contributes one score. Normalize
            # before pooling; never recover IQM inputs from rounded game means.
            for column, scores in zip((BASE_COLUMN, OURS_COLUMN), results[game]):
                seed_hns_values[column].extend(
                    (score - random_value) / (human_value - random_value)
                    for score in scores
                )
        # Use the updated scores, never the previous table or delta columns.
        for column in (BASE_COLUMN, OURS_COLUMN):
            if unrounded_means and game in results:
                mean = np.mean(results[game][column - BASE_COLUMN])
                hns_values[column].append((mean - random_value) / (human_value - random_value))
                continue
            score_text = number_text(parts[column])
            if score_text is not None:
                hns_values[column].append(
                    (float(score_text) - random_value) / (human_value - random_value)
                )

    metrics = {"#Superhuman": {}, "Mean": {}, "Median": {}, "IQM": {}, "Optimality Gap": {}}
    for column, values in hns_values.items():
        metrics["#Superhuman"][column] = sum(value > 1.0 for value in values) if values else np.nan
        metrics["Mean"][column] = np.mean(values) if values else np.nan
        metrics["Median"][column] = np.median(values) if values else np.nan
        metrics["IQM"][column] = calc_iqm(seed_hns_values[column])
        metrics["Optimality Gap"][column] = (
            np.mean([max(0.0, 1.0 - value) for value in values]) if values else np.nan
        )

    for index, parts, ending in main_table_rows(lines):
        metric = metric_name(parts[0])
        if metric is None:
            continue
        for column in (BASE_COLUMN, OURS_COLUMN):
            value = metrics[metric][column]
            formatted = "-" if np.isnan(value) else (
                str(int(value)) if metric == "#Superhuman" else f"{value:.3f}"
            )
            parts[column] = f" {formatted} "
        lines[index] = "&".join(parts) + ending

    return format_values(lines)


# Main and appendix ablation tables.
METRICS = ('#Superhuman', 'Mean', 'Median', 'IQM', 'Optimality Gap')


DEFAULT_TEX = source.HOME / 'ICML_paper' / 'FLASH.tex'
# The main table reports aggregates unless game rows are explicitly requested.
MAIN_GAMES = ()
ATARI_GAME_COUNT = 26
MAIN_BEGIN_MARKER = '% BEGIN AUTO MAIN ABLATION'
MAIN_END_MARKER = '% END AUTO MAIN ABLATION'
MAIN_ABLATION_KEYS = ('neighbor', 'random', 'separate', 'value', 'add')


APPENDIX_BEGIN = '% BEGIN AUTO APPENDIX ABLATION'
APPENDIX_END = '% END AUTO APPENDIX ABLATION'
APPENDIX_LABEL = 'tab:ablation_appendix'
APPENDIX_SECTION = r'\label{sec:appendix_ablation_studies}'


@dataclass(frozen=True)
class LegacyAblation:
    marker_name: str
    label: str

    @property
    def begin_marker(self):
        return f'% BEGIN AUTO {self.marker_name} ABLATION'

    @property
    def end_marker(self):
        return f'% END AUTO {self.marker_name} ABLATION'


# Only the five original ablations ever had individual table markers.
LEGACY_ABLATIONS = (
    LegacyAblation('NEIGHBOR RETRIEVAL', 'tab:neighbor_retrieval_ablation'),
    LegacyAblation('VALUE SIGNAL', 'tab:value_signal_ablation'),
    LegacyAblation('SCORE COMBINATION', 'tab:score_combination_ablation'),
    LegacyAblation('RANDOM NEIGHBOR', 'tab:random_neighbor_ablation'),
    LegacyAblation('TD ERROR ONLY', 'tab:td_error_only_ablation'),
)


def score_columns(lines, results, seeds, source_rows):
    """Compute all rows once. Main-text selection affects only the display."""
    references = {parts[0].strip() for _, parts, _ in source_rows if not metric_name(parts[0])}
    if not results['full']:
        raise ValueError('No eligible Full FLASH scores. Leaving the manuscript unchanged.')
    columns = {}
    for key in ('full', *ABLATION_BRANCHES):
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
    title = source.METHODS[ABLATION_BRANCHES[key]]
    if key in ('value', 'random', 'separate'):
        title = r'\shortstack[r]{' + title.replace(' ', r'\\') + '}'
    width = '6.6em' if main else '5.8em'
    return rf'\makebox[{width}][r]{{{title}}}'


def render_table(columns, source_rows, main_games=None):
    main = main_games is not None
    keys = MAIN_ABLATION_KEYS if main else tuple(ABLATION_BRANCHES)
    labels = [parts[0].strip() for _, parts, _ in source_rows]
    games = main_games if main else [label for label in labels if not metric_name(label)]
    metrics = [label for label in labels if metric_name(label)]
    summary_only = main and not games
    environment = 'table*' if main else 'table'
    label = 'tab:ablation_main' if main else APPENDIX_LABEL
    caption = (
        r'STORM ablations on Atari 100k. The Full FLASH column includes all eligible runs. We compare each variant with Full FLASH '
        r'on the same games, training seeds, and warmup checkpoints. Bold marks variants that win their matched '
        r'comparison or Full FLASH if it wins all comparisons in a row. Table~\ref{tab:ablation_appendix} reports '
        r'per-game returns and run counts.'
        if main else
        rf'STORM ablations on Atari 100k. Full FLASH uses {SETTINGS["hash_bits"]}-bit PCA-ITQ, '
        rf'$n={SETTINGS["target"]}$, $r={SETTINGS["anchor_weight_r"]}$ and threshold '
        rf'{SETTINGS["z_score_threshold"]}. '
        rf'Additive uses $\tau_{{\mathrm{{add}}}}={SETTINGS["additive_z_score_threshold"]}$ '
        rf'and TD-error only uses $\tau_{{\mathrm{{TD}}}}={SETTINGS["td_error_z_score_threshold"]}$. '
        r'Full FLASH includes all eligible runs. Each variant uses runs matched by game, '
        r'training seed and warmup checkpoint. Bold marks every variant that beats its '
        r'matched Full FLASH score, or Full FLASH when it wins all comparisons in the row. '
        r'Game rows show mean returns. '
        r'Aggregate metrics use unrounded game means in HNS. IQM pools individual run HNS values.'
    )
    table = [
        rf'\begin{{{environment}}}' + ('[!t]' if main else '[!htbp]'),
        r'\centering', r'\small', r'\setlength{\tabcolsep}{4pt}', r'\renewcommand{\arraystretch}{1.15}',
        r'\caption{' + caption.rstrip() + '}', rf'\label{{{label}}}',
        r'\resizebox{\linewidth}{!}{%',
        r'\begin{tabular}{@{}lr' + 'r' * len(keys) + r'@{}}', r'\toprule',
        ' & '.join(['Metric' if summary_only else 'Game / Metric', 'Full FLASH',
                    *(variant_header(k, main) for k in keys)]) + r' \\',
    ]
    sections = [metrics] if summary_only else [['Games / runs'], games, metrics]
    for section in sections:
        table.append(r'\midrule')
        for name in section:
            table.append(' & '.join(row_cells(columns, keys, name)) + r' \\')
    table.extend([r'\bottomrule', r'\end{tabular}', '}', rf'\end{{{environment}}}'])
    if not main:
        table.append(r'\FloatBarrier')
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
              for spec in LEGACY_ABLATIONS]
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
    for spec in LEGACY_ABLATIONS:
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


def panel(cells):
    paired = defaultdict(dict)
    storm = []
    for (model, game, seed, warm, branch), (value, mode, _) in cells.items():
        if value is None:
            continue
        if model == 'STORM':
            storm.append(Score(game, seed, warm, branch, value, 'xlsx/' + mode))
        if branch == 'baseline':
            other = cells[model, game, seed, warm, 'retrieval'][0]
            if other is not None:
                paired[model, game][seed] = (value, other)
    return paired, storm


def twister_protocol(text, cells):
    """Keep the methods sentence consistent with the pairs in the completed table."""
    games = sorted({game for model, game, _, warm, branch in cells
                    if model == 'TWISTER' and branch == 'baseline' and source.INDEPENDENT_PAIR.fullmatch(warm)})
    original = (r'To reduce the impact of seed variability, each baseline--FLASH pair shares a '
                r'50,000-step retrieval warmup (see Appendix~\ref{app:storm_baseline} for STORM).')
    prefix = 'We match baseline and FLASH runs by training seed. For TWISTER on '
    suffix = (r', we train the two agents separately because the training budget ended before '
              r'all environments reached an episode boundary after the warmup target. '
              r'All other pairs share a 50,000-step retrieval warmup '
              r'(see Appendix~\ref{app:storm_baseline} for STORM).')
    text = re.sub(re.escape(prefix) + r'[A-Za-z0-9, ]+' + re.escape(suffix), lambda _: original, text)
    if not games:
        return text
    if original not in text:
        raise ValueError('Review the TWISTER warmup description before applying independent pairs.')
    return text.replace(original, prefix + ', '.join(games) + suffix, 1)


def coverage(paired):
    complete = []
    for m in source.PROJECTS:
        counts = {g: len(paired.get((m, g), {})) for g in source.GAMES}
        incomplete = [f'{g}={n}' for g, n in counts.items() if n != 5]
        print(f'{m}: {sum(counts.values())}/130 baseline–FLASH pairs')
        if not incomplete:
            complete.append(m)
        elif sum(counts.values()):
            print('  ' + ', '.join(incomplete))
    print('Ready for main table:', ', '.join(complete) or 'none')
    if len(complete) < len(source.PROJECTS):
        print('Keeping existing results:', ', '.join(m for m in source.PROJECTS if m not in complete))
    return complete


def ablation_text(text, scores, games):
    results, seeds = pair_scores(scores)
    return update_ablation_tables(text, results, seeds, games)


def update_main(text, paired, models=source.PROJECTS):
    lines = text.splitlines(keepends=True)
    rows = main_table_rows(lines)
    if any(len(parts) != 12 for _, parts, _ in rows):
        raise ValueError('Expected the three-backbone main table')
    refs = {}
    for _, parts, _ in rows:
        if not metric_name(parts[0]):
            game = parts[0].strip()
            refs[game] = tuple(float(v.strip()) for v in parts[1:3])
    if len(refs) != 26 or any(refs.get(g) != source.REFERENCE_SCORES[g][:2] for g in source.GAMES):
        raise ValueError('Check Random/Human references in main table')
    for i, model in enumerate(source.PROJECTS):
        if model not in models:
            continue
        values = {g: tuple(zip(*[pair for _, pair in sorted(paired[model, g].items())])) for g in refs}
        # The legacy renderer targets columns 3:6. Copy only its rendered cells
        # into the requested backbone, keeping headers, references and markup.
        rendered = update_table(lines, values, unrounded_means=True)
        for j, parts, ending in main_table_rows(rendered):
            idx = 3 + 3*i
            original = lines[j].partition(r'\\')[0].split('&')
            original[idx:idx+3] = parts[3:6]
            lines[j] = '&'.join(original) + ending
    text = ''.join(lines)
    if 'TWISTER' in models:
        text = text.replace('five training seeds per game for STORM and DRAMA and three for TWISTER',
                            'five training seeds per game for each backbone')
        text = text.replace('20 episodes for STORM and 10 for DRAMA, averaging',
                            '20 episodes for STORM, 10 for DRAMA, and 100 for TWISTER, averaging')
        text = text.replace('20 episodes in STORM and 10 episodes in DRAMA.',
                            '20 episodes in STORM, 10 in DRAMA, and 100 in TWISTER.')
    if 'STORM' not in models:
        return text, refs
    frost = [parts for _, parts, _ in main_table_rows(lines) if parts[0].strip() == 'Frostbite'][0]
    base, flash = [v.strip() for v in frost[3:5]]
    statement = (f"Across five training seeds, STORM's mean Frostbite evaluation return is "
                 f"${base}$ without FLASH and ${flash}$ with FLASH")
    text = re.sub(r"Across five training seeds, (?:FLASH increases STORM's mean Frostbite evaluation "
                  r"return from \$[\d.-]+\$ to \$[\d.-]+\$|STORM's mean Frostbite evaluation return "
                  r"is \$[\d.-]+\$ without FLASH and \$[\d.-]+\$ with FLASH)", lambda _: statement, text)
    return text, refs


def figures(directory, paired, refs, models=source.PROJECTS, previous=None):
    # Retain the input format used by plot_main_performance.py so a standalone
    # invocation of that script also draws the newly published pairs.
    header = ['Agent', 'Game', 'Pair_ID', 'Baseline', 'FLASH']
    keep = source.PROJECTS.keys() - set(models)
    preserved = defaultdict(list)
    if keep:
        if previous is None or not previous.is_file():
            raise ValueError(f'Partial update needs the existing graph workbook: {previous}')
        book = load_workbook(previous)
        scores = book['Scores']
        rows = scores.values
        if list(next(rows)) != header:
            raise ValueError('Unexpected Scores columns in the existing graph workbook')
        reference_rows = list(chart.records(book, 'References', ['Game', 'Random', 'Human']))
        if len(reference_rows) != len(refs) or {g: tuple(v) for (g,), v in reference_rows} != refs:
            raise ValueError('Graph workbook Random/Human references differ from the main table')
        for row in rows:
            if row[0] not in source.PROJECTS:
                raise ValueError(f'Unexpected agent in graph workbook: {row[0]}')
            if row[0] in keep:
                preserved[row[0]].append(row)
        if preserved.keys() != keep:
            raise ValueError(f'Missing previous graph data for {sorted(keep - preserved.keys())}')
        guide = book['Guide']
        for model in models:
            label = f'{model} source'
            if not any(row[0] == label for row in guide.values):
                guide.append([label, 'Replaced with reviewed flash_scores.xlsx pairs. Pair_ID is the training seed.'])
    else:
        book = Workbook()
        scores = book.active
        scores.title = 'Scores'
        scores.append(header)
        references = book.create_sheet('References')
        references.append(['Game', 'Random', 'Human'])
        for game, values in refs.items():
            references.append([game, *values])
        guide = book.create_sheet('Guide')
        guide.append(['Source', 'Generated by apply_flash_scores.py from the reviewed seed workbook.'])
        guide.append(['Pair_ID', 'Training seed shared by baseline and FLASH within each game and model.'])
        for sheet in book:
            sheet.freeze_panes = 'A2'
            for i, cell in enumerate(sheet[1]):
                source.style(cell, '254B6A', 'FFFFFF', True)
                sheet.column_dimensions[cell.column_letter].width = 90 if sheet == guide and i else 21
    output_rows = []
    for model in source.PROJECTS:
        if model in keep:
            output_rows.extend(preserved[model])
            continue
        for game in refs:
            for seed, values in sorted(paired[model, game].items()):
                output_rows.append((model, game, seed, *values))
    for i, row in enumerate(output_rows, 2):
        for j, value in enumerate(row, 1):
            scores.cell(i, j).value = value
    if scores.max_row > len(output_rows)+1:
        scores.delete_rows(len(output_rows)+2, scores.max_row-len(output_rows)-1)
    scores.auto_filter.ref = scores.dimensions
    path = directory / 'main_performance.xlsx'
    book.save(path)
    agents = chart.load_scores(path)
    results = {m: chart.summarize(samples, 50000, 2027) for m, samples in agents.items()}
    for m, stats in results.items():
        for k, (b, f, lo, hi) in stats.items():
            print(f'{m:8} {k:7} Δ {f-b:+.5f}  95% CI [{lo:+.5f}, {hi:+.5f}]')
    chart.plot(results, list(chart.TITLES), directory / 'main_performance_ci.pdf')
    chart.plot(results, ['mean'], directory / 'main_performance_ci_mean.pdf')
    return results


def publish(outputs, old):
    """Stage every artifact on its destination filesystem and roll back failed replacements."""
    temps, backups = {}, {}
    done = []
    try:
        for path, content in outputs.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            for mapping, data in [(temps, content), (backups, old[path])]:
                if data is None:
                    continue
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                    mapping[path] = Path(f.name)
                    f.write(data)
                mapping[path].chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
        for path in outputs:
            if (path.read_bytes() if path.exists() else None) != old[path]:
                raise RuntimeError(f'{path} changed during generation')
        for path in outputs:
            os.replace(temps[path], path)
            done.append(path)
    except BaseException:
        for path in reversed(done):
            if path in backups:
                os.replace(backups[path], path)
            else:
                path.unlink()
        raise
    finally:
        for p in (*temps.values(), *backups.values()):
            p.unlink(missing_ok=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=source.BOOK)
    p.add_argument('--tex', type=Path, default=DEFAULT_TEX)
    p.add_argument('--main-games', nargs='*', default=MAIN_GAMES,
                   help='Optionally include selected games in the aggregate-only main table')
    p.add_argument('--ablation-only', action='store_true', help='Refresh only the two STORM ablation tables')
    p.add_argument('--check', action='store_true', help='Report coverage without writing or plotting')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='Render in a temporary directory')
    mode.add_argument('--preview-dir', type=Path, help='Write a separate copy of the generated files')
    args = p.parse_args(argv)
    original = args.input.read_bytes()
    cells, _ = source.read_book(args.input)
    paired, scores = panel(cells)
    independent = Counter(game for model, game, seed, warm, branch in cells
                          if model == 'TWISTER' and branch == 'baseline' and source.INDEPENDENT_PAIR.fullmatch(warm)
                          and seed in paired.get((model, game), {}))
    for game, count in sorted(independent.items()):
        print(f'TWISTER {game}: {count} independently trained pairs matched by seed.')
    ready = coverage(paired)
    tex = args.tex.resolve()
    root = args.preview_dir.resolve() if args.preview_dir else tex.parent
    if args.preview_dir and root == tex.parent:
        p.error('Choose a separate directory for preview')
    output = root / tex.name
    files = [] if args.ablation_only else ['main_performance.xlsx', 'main_performance_ci.pdf',
                                           'main_performance_ci_mean.pdf']
    paths = [root/'experiment'/f for f in files] + [output]
    if any(p.resolve() == args.input.resolve() for p in paths):
        p.error('Output would overwrite the editable workbook')
    before = {p: p.read_bytes() if p.exists() else None for p in paths}
    manuscript = tex.read_bytes()
    text = manuscript.decode('utf-8')
    validate_template(text, args.main_games)
    if args.check:
        return
    if not args.ablation_only and not ready:
        p.error('No model has five complete pairs for every game. Use --ablation-only for interim results.')
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if not args.ablation_only:
            text, refs = update_main(text, paired, ready)
            if 'TWISTER' in ready:
                text = twister_protocol(text, cells)
            figures(folder, paired, refs, ready, tex.parent/'experiment/main_performance.xlsx')
        if args.ablation_only or 'STORM' in ready:
            text = ablation_text(text, scores, args.main_games)
        outputs = {root/'experiment'/name: (folder/name).read_bytes() for name in files}
        outputs[output] = text.encode('utf-8')
        if original != args.input.read_bytes() or manuscript != tex.read_bytes():
            raise RuntimeError('Inputs changed while generating the report')
        if not args.dry_run:
            publish(outputs, before)
            print('Updated', *outputs, sep='\n')
        else:
            print('Dry run complete. No paper files changed.')
    print('Review interpretation and significance claims against the new results.')


if __name__ == '__main__':
    main()
