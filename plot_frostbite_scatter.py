"""Plot seed-level Frostbite coverage against final return and critic alignment."""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


X_METRICS = {
    "joint_update_rate": "Batches with an anchor–neighbor pair",
    "pairs_per_batch": "Mean anchor–neighbor pairs per batch",
    "joint_given_anchor_update_rate": "Anchor-containing batches with a neighbor",
    "contrasting_update_rate": "Batches with an anchor and a no-increase neighbor",
    "anchor_slot_rate": "Anchor slots",
    "neighbors_per_anchor": "Mean number of neighbors per anchor",
}


def plot_dataset(dataset, output, x_metric, annotate_seeds=True, threshold=None):
    protocol = dataset["protocol"]
    is_rate = x_metric.endswith("_rate")
    rows = sorted(dataset["runs"], key=lambda row: row["seed"])
    if not rows:
        raise ValueError("No completed runs in the dataset")
    if len({row["seed"] for row in rows}) != len(rows):
        raise ValueError("Expected one row per seed")
    seed_count = str(len(rows))
    percentile = protocol["similarity_percentile"]
    calibrated = dataset.get("calibration", {}).get("thresholds", {}).get(percentile)
    similarity = f"Similarity {percentile}"
    if calibrated is not None:
        similarity = f"Cosine similarity ≥ {calibrated:.8g} ({percentile})"
    if threshold is not None and threshold != calibrated:
        key = str(threshold or 0.0)
        similarity = f"Cosine similarity ≥ {key}"
        missing = [str(row["seed"]) for row in rows if key not in row.get("threshold_metrics", {})]
        if missing:
            message = (f"Run frostbite_scatter_data.py --threshold {key} on the server with "
                       "recorded batches for seeds " + ", ".join(missing))
            if len(missing) == len(rows):
                raise ValueError(message)
            print(message)
            seed_count = f"{len(rows) - len(missing)}/{len(rows)}"
        # Only the selected threshold supplies pair statistics. Never substitute q99.
        rows = [row for row in rows if key in row.get("threshold_metrics", {})]
        if x_metric != "anchor_slot_rate":
            rows = [{**row, x_metric: row["threshold_metrics"][key][x_metric]} for row in rows]
    compact = x_metric == "pairs_per_batch"
    if compact:
        missing = [str(row["seed"]) for row in rows if x_metric not in row]
        if missing:
            raise ValueError("Run frostbite_scatter_data.py on the server with recorded batches "
                             "for seeds " + ", ".join(missing) + " to add pairs_per_batch")
        panels = [
            ("evaluation_return", "Mean return", rows),
            ("alignment_spearman", "Mean Spearman ρ", rows),
        ]
    else:
        panels = [
            ("evaluation_return", f"Mean evaluation return at {protocol['evaluation_step']:,} steps", rows),
            ("alignment_spearman", f"Mean critic Spearman ρ at {protocol['alignment_step']:,} steps", rows),
        ]
        kendall_rows = [row for row in rows if row.get("alignment_kendall") is not None]
        if len(kendall_rows) < len(rows):
            missing = [str(row["seed"]) for row in rows if row.get("alignment_kendall") is None]
            print("Missing Kendall τ_b for seeds " + ", ".join(missing)
                  + ". Run frostbite_scatter_data.py on the server with their alignment statistics.")
        if kendall_rows:
            label = rf"Mean critic Kendall $\tau_b$ at {protocol['alignment_step']:,} steps"
            if len(kendall_rows) < len(rows):
                label += f" ({len(kendall_rows)}/{len(rows)} seeds)"
            panels.append(("alignment_kendall", label, kendall_rows))
    for row in rows:
        if row[x_metric] is None or not math.isfinite(row[x_metric]):
            raise ValueError(f"Seed {row['seed']} has an undefined {x_metric}")
        if is_rate and not 0 <= row[x_metric] <= 1:
            raise ValueError(f"Seed {row['seed']} has a rate outside [0, 1]")
    for field, _, points in panels:
        for row in points:
            if row[field] is None or not math.isfinite(row[field]):
                raise ValueError(f"Seed {row['seed']} has an undefined {field}")

    start, end = protocol["start_step"], protocol["end_step"]
    scale = 100 if is_rate else 1
    x = [row[x_metric] * scale for row in rows]
    low, high = min(x), max(x)
    pad = max((high - low) * 0.16, 0.001 if is_rate else 0.05)
    left = max(0, low - pad)
    right = min(100, high + pad) if is_rate else high + pad

    figsize = (3.25, 1.65) if compact else (5.5 * len(panels), 4.8)
    fig, axes = plt.subplots(1, len(panels), figsize=figsize, sharex=True, layout="constrained")
    if compact:
        fig.supxlabel(X_METRICS[x_metric], fontsize=8)
    else:
        title = f"Frostbite · {seed_count} seeds\nCoverage window {start:,}–{end:,} steps"
        fig.suptitle(f"{title} · {similarity}", fontsize=12)

    for axis, (field, label, points) in zip(axes, panels):
        panel_x = [row[x_metric] * scale for row in points]
        y = [row[field] for row in points]
        axis.scatter(panel_x, y, s=18 if compact else 52, color="#2166ac", edgecolors="white",
                     linewidths=0.5 if compact else 0.7, clip_on=False, zorder=3)
        axis.set_xlim(left, right)
        axis.margins(y=0.18)
        if compact:
            axis.set_title(label, fontsize=8, pad=4)
            axis.tick_params(labelsize=7, length=2, pad=2)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
            axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        else:
            axis.set(xlabel=X_METRICS[x_metric], ylabel=label)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
        if is_rate:
            axis.xaxis.set_major_formatter(PercentFormatter(xmax=100))
        if field in ("alignment_spearman", "alignment_kendall"):
            axis.axhline(0, color="0.6", linewidth=0.9, linestyle="--", zorder=1)
        axis.grid(alpha=0.23)
        axis.spines[["top", "right"]].set_visible(False)
        if annotate_seeds:
            for row, x_value, y_value in zip(points, panel_x, y):
                on_right = x_value > (left + right) / 2
                dx, dy = (4, 3) if compact else (7, 5)
                ha = "right" if on_right else "left"
                if compact and 1 / 3 < (x_value - left) / (right - left) < 2 / 3:
                    dx, dy, ha = 0, 4, "center"
                axis.annotate(str(row["seed"]), (x_value, y_value),
                              xytext=(-dx if on_right else dx, dy), textcoords="offset points",
                              ha=ha, fontsize=6.5 if compact else 9)

    output.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        with matplotlib.rc_context({"pdf.fonttype": 42}):
            fig.savefig(output, dpi=400)
    else:
        fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output} ({len(rows)} seeds)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/frostbite_scatter.json"))
    parser.add_argument("--output", type=Path, help="Output figure path (PNG, PDF, SVG, etc.)")
    parser.add_argument("--x-metric", choices=X_METRICS, default="joint_update_rate")
    parser.add_argument("--threshold", type=float, help="Plot a collected cosine cutoff (default: pilot q99)")
    parser.add_argument("--no-labels", action="store_true", help="Hide seed labels on the points")
    args = parser.parse_args()
    if args.threshold is not None and not -1 <= args.threshold <= 1:
        parser.error("Cosine similarity thresholds must be between -1 and 1")
    suffix = "" if args.threshold is None else f"_threshold_{args.threshold or 0.0}"
    output = args.output or args.input.with_name(f"{args.input.stem}_{args.x_metric}{suffix}.png")
    try:
        if output.resolve() == args.input.resolve():
            raise ValueError("Choose a different output path from the input JSON")
        dataset = json.loads(args.input.read_text())
        plot_dataset(dataset, output, args.x_metric, not args.no_labels, args.threshold)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
