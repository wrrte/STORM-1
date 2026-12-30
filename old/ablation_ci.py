"""Paired percentile intervals for Full FLASH minus an ablation."""

import numpy as np


REPLICATES = 50_000
BOOTSTRAP_SEED = 2027
METRICS = ('#Superhuman', 'Mean', 'Median', 'IQM', 'Optimality Gap')


def _metrics(game_hns, seed_hns):
    """Match update_tex.update_table for both methods in every replicate.

    Arrays have dimensions (replicate, method, game or pooled training run).
    """
    n = seed_hns.shape[-1]
    trim = n // 4
    seed_hns.sort(axis=-1)
    return np.stack((
        (game_hns > 1).sum(axis=-1),
        game_hns.mean(axis=-1),
        np.median(game_hns, axis=-1),
        seed_hns[..., trim:n-trim].mean(axis=-1),
        np.maximum(1 - game_hns, 0).mean(axis=-1),
    ), axis=-1)


def paired_intervals(pairs, references):
    """Resample whole warmup pairs within each game, keeping game counts fixed.

    Game differences use raw returns. Aggregate differences use the original
    HNS definitions, including pooling individual runs for the trimmed mean.
    A single observed pair provides no estimate of within-game variation.
    """
    games = [game for game in references if game in pairs]
    samples = [np.asarray(pairs[game], dtype=float).T for game in games]
    if not any(len(sample) > 1 for sample in samples):
        return {}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    # Draw in replicate/game/seed order, as in plot_main_performance.py.
    counts = np.array(list(map(len, samples)))
    upper = np.repeat(counts, counts)
    starts = counts.cumsum() - counts
    differences = np.empty((REPLICATES, len(games) + len(METRICS)))
    for start in range(0, REPLICATES, 1024):
        batch = differences[start:start + 1024]
        indices = rng.integers(upper, size=(len(batch), len(upper)))
        game_hns = np.empty((len(batch), 2, len(games)))
        seed_hns = []
        for i, (game, sample) in enumerate(zip(games, samples)):
            random, human = references[game]
            # Each selected row contains both returns from the same checkpoint.
            draws = sample[indices[:, starts[i]:starts[i] + len(sample)]].transpose(0, 2, 1)
            means = draws.mean(axis=-1)
            batch[:, i] = means[:, 0] - means[:, 1]
            game_hns[:, :, i] = (means - random) / (human - random)
            seed_hns.append((draws - random) / (human - random))
        metrics = _metrics(game_hns, np.concatenate(seed_hns, axis=-1))
        batch[:, len(games):] = metrics[:, 0] - metrics[:, 1]
    bounds = np.percentile(differences, [2.5, 97.5], axis=0).T
    return {name: interval for name, interval in zip([*games, *METRICS], bounds)
            if name in METRICS or len(pairs[name][0]) > 1}
