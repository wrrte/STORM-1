import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
# ============================================================
# 1. Configuration
# ============================================================

# Training curve CSVs
BASELINE_CURVE_CSV = "baseline.csv"
FLASH_CURVE_CSV = "flash.csv"

# Final score distribution CSVs (20 seeds each)
# 예: baseline_final_scores.csv, flash_final_scores.csv
BASELINE_DIST_CSV = "baseline_dist.csv"
FLASH_DIST_CSV = "flash_dist.csv"

# Shared point at which FLASH is activated
BRANCH_STEP = 49751
BRANCH_REWARD = 2090

# FLASH continuation uses local steps; convert them to global steps
FLASH_STEP_OFFSET = BRANCH_STEP

MAX_STEP = 101000
OUTPUT_NAME = "frostbite_combined"

# Colors
BASELINE_COLOR = "#1f77b4"   # blue
FLASH_COLOR = "#d62728"      # red

# ============================================================
# 2. Helpers: load training curves
# ============================================================

def load_curve_data(csv_path):
    df = pd.read_csv(csv_path)

    reward_cols = [
        col for col in df.columns
        if "sample/ALE/Frostbite-v5_reward" in col
        and not col.endswith(("__MIN", "__MAX"))
    ]

    if len(reward_cols) != 1:
        raise ValueError(
            f"Expected exactly one reward column in {csv_path}, "
            f"but found: {reward_cols}"
        )

    reward_col = reward_cols[0]

    print(f"\nLoaded: {csv_path}")
    print("Step column: Step")
    print(f"Reward column: {reward_col}")

    df = df[["Step", reward_col]].copy()
    df.columns = ["step", "reward"]

    df["step"] = pd.to_numeric(df["step"], errors="coerce")
    df["reward"] = pd.to_numeric(df["reward"], errors="coerce")
    df = df.dropna(subset=["step", "reward"])

    df = df.sort_values("step")
    df = df.drop_duplicates(subset="step", keep="last")

    return df.reset_index(drop=True)

# ============================================================
# 3. Helpers: load final-score distributions
# ============================================================


def load_distribution_scores(csv_path):
    """
    Load 20 final evaluation episode returns from a W&B CSV.

    Expected columns:
        Step
        <run_name> - eval/episode_return_0
        ...
        <run_name> - eval/episode_return_19

    Auxiliary __MIN and __MAX columns are ignored.
    """

    import re

    df = pd.read_csv(csv_path)

    # Find only the original evaluation episode return columns.
    pattern = re.compile(r"(?:^| - )eval/episode_return_(\d+)$")

    score_columns = {}

    for col in df.columns:
        match = pattern.search(col)

        if match:
            episode_idx = int(match.group(1))
            score_columns[episode_idx] = col

    # Check that all 20 evaluation episodes exist.
    expected = set(range(20))
    found = set(score_columns.keys())

    if found != expected:
        raise ValueError(
            f"{csv_path}: Expected episodes 0-19, "
            f"but found {sorted(found)}"
        )

    # Sort columns by episode index, not alphabetical order.
    ordered_columns = [
        score_columns[i] for i in range(20)
    ]

    # Use the last row of the exported CSV.
    final_row = df.iloc[-1]

    scores = pd.to_numeric(
        final_row[ordered_columns],
        errors="coerce"
    ).to_numpy(dtype=float)

    if not np.all(np.isfinite(scores)):
        raise ValueError(
            f"{csv_path}: Missing or invalid evaluation scores."
        )

    print(f"\nLoaded distribution: {csv_path}")
    print(f"Number of evaluation episodes: {len(scores)}")
    print(f"Mean: {np.mean(scores):.2f}")
    print(f"Median: {np.median(scores):.2f}")

    return scores

# ============================================================
# 4. Load data
# ============================================================

baseline = load_curve_data(BASELINE_CURVE_CSV)
flash = load_curve_data(FLASH_CURVE_CSV)

baseline_scores = load_distribution_scores(BASELINE_DIST_CSV)
flash_scores = load_distribution_scores(FLASH_DIST_CSV)

print(f"\nLoaded {len(baseline_scores)} baseline distribution scores")
print(f"Loaded {len(flash_scores)} flash distribution scores")

# ============================================================
# 5. Construct shared / baseline / flash trajectories
# ============================================================

branch = pd.DataFrame({
    "step": [BRANCH_STEP],
    "reward": [BRANCH_REWARD],
})

# Shared part from baseline up to T_w
shared = baseline[baseline["step"] < BRANCH_STEP].copy()
shared = pd.concat([shared, branch], ignore_index=True)

# Baseline continuation after T_w
baseline_after = baseline[baseline["step"] > BRANCH_STEP].copy()
baseline_plot = pd.concat([shared.copy(), baseline_after], ignore_index=True)
baseline_plot = baseline_plot.sort_values("step")

# FLASH continuation after T_w
flash["global_step"] = flash["step"] + FLASH_STEP_OFFSET

flash_after = flash[
    (flash["global_step"] > BRANCH_STEP) &
    (flash["global_step"] <= MAX_STEP)
].copy()

flash_after = flash_after[["global_step", "reward"]].rename(
    columns={"global_step": "step"}
)

# FLASH shares the same trajectory before T_w
flash_plot = pd.concat([shared.copy(), flash_after], ignore_index=True)
flash_plot = flash_plot.sort_values("step")

# ============================================================
# 6. Plot settings
# ============================================================

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "text.usetex": False,
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(9.0, 2.5),
    gridspec_kw={
        "width_ratios": [3.5, 1.5],
        "wspace": 0.35,
    },
)

# ============================================================
# 7. Left panel: training curve
# ============================================================

# Shared trajectory: Baseline (solid blue)
ax1.plot(
    shared["step"],
    shared["reward"],
    color=BASELINE_COLOR,
    linewidth=1.5,
    linestyle="-",
    label="Baseline",
    zorder=2,
)

# Shared trajectory: FLASH (red dashed on top)
ax1.plot(
    shared["step"],
    shared["reward"],
    color=FLASH_COLOR,
    linewidth=1.5,
    linestyle=(0, (4, 4)),
    label="FLASH",
    zorder=3,
)

# Baseline continuation after T_w
baseline_after_for_plot = baseline_plot[baseline_plot["step"] >= BRANCH_STEP]
ax1.plot(
    baseline_after_for_plot["step"],
    baseline_after_for_plot["reward"],
    color=BASELINE_COLOR,
    linewidth=1.5,
    linestyle="-",
    zorder=2,
)

# FLASH continuation after T_w
flash_after_for_plot = flash_plot[flash_plot["step"] >= BRANCH_STEP]
ax1.plot(
    flash_after_for_plot["step"],
    flash_after_for_plot["reward"],
    color=FLASH_COLOR,
    linewidth=1.5,
    linestyle="-",
    zorder=3,
)

# Vertical dashed line at T_w
ax1.axvline(
    BRANCH_STEP,
    color="gray",
    linestyle="--",
    linewidth=1.0,
    alpha=0.8,
    zorder=1,
)

# Branch point marker
ax1.scatter(
    [BRANCH_STEP],
    [BRANCH_REWARD],
    s=16,
    color="black",
    zorder=5,
)

# X ticks including T_w at the same height as other tick labels
xticks = [0, 20000, 40000, BRANCH_STEP, 60000, 80000, 100000]
xlabels = ["0", "20k", "40k", r"$T_w$", "60k", "80k", "100k"]
ax1.set_xticks(xticks)
ax1.set_xticklabels(xlabels)

ax1.set_xlim(0, MAX_STEP)
ax1.set_xlabel("Environment steps")
ax1.set_ylabel("Episode return")

ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.grid(axis="y", linestyle="-", linewidth=0.5, alpha=0.25)

# ============================================================
# 8. Right panel: final evaluation episode distributions
# ============================================================

score_groups = [baseline_scores, flash_scores]
group_colors = [BASELINE_COLOR, FLASH_COLOR]

# Boxplots
bp = ax2.boxplot(
    score_groups,
    positions=[1, 2],
    widths=0.5,
    patch_artist=True,
    showfliers=False,
    whis=(0, 100),
    boxprops=dict(
        linewidth=0.9,
        edgecolor="black",
    ),
    medianprops=dict(
        color="black",
        linewidth=1.5,
    ),
    whiskerprops=dict(
        color="black",
        linewidth=0.9,
    ),
    capprops=dict(
        color="black",
        linewidth=0.9,
    ),
)

# Set the box colors.
for patch, color in zip(bp["boxes"], group_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.18)

# Plot all 20 evaluation episode returns.
rng = np.random.default_rng(42)

for group_idx, (scores, color) in enumerate(
    zip(score_groups, group_colors),
    start=1,
):
    # Slight horizontal jitter to make overlapping points visible.
    jitter = rng.uniform(
        low=-0.055,
        high=0.055,
        size=len(scores),
    )

    x_positions = group_idx + jitter

    ax2.scatter(
        x_positions,
        scores,
        s=20,
        color=color,
        alpha=0.85,
        edgecolors="black",
        linewidths=0.45,
        zorder=3,
    )

# X-axis
ax2.set_xticks([1, 2])
ax2.set_xticklabels(["Baseline", "FLASH"])
ax2.set_xlim(0.5, 2.5)

# Y-axis
ax2.set_ylabel("Final evaluation score")

# Add a small margin above and below the data.
all_scores = np.concatenate(
    [baseline_scores, flash_scores]
)

score_min = np.min(all_scores)
score_max = np.max(all_scores)

score_margin = max(
    (score_max - score_min) * 0.08,
    1.0,
)

ax2.set_ylim(
    score_min - score_margin,
    score_max + score_margin,
)

# Styling
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

ax2.grid(
    axis="y",
    linestyle="-",
    linewidth=0.5,
    alpha=0.25,
)

ax2.set_axisbelow(True)

# ============================================================
# 9. Save
# ============================================================

legend_handles = [
    Line2D([0], [0], color=BASELINE_COLOR, lw=1.8, linestyle="-", label="Baseline"),
    Line2D([0], [0], color=FLASH_COLOR, lw=1.8, linestyle="-", label="FLASH"),
]

fig.legend(
    handles=legend_handles,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.02),
    ncol=2,
    frameon=False,
    handlelength=1.8,
    columnspacing=1.6,
)


# ============================================================
# Panel captions
# ============================================================

ax1.text(
    0.5, -0.24,
    "(a) Training episode returns",
    transform=ax1.transAxes,
    ha="center",
    va="top",
    fontsize=10,
)

ax2.text(
    0.5, -0.24,
    "(b) Final evaluation distribution",
    transform=ax2.transAxes,
    ha="center",
    va="top",
    fontsize=10,
)


# ============================================================
# 9. Layout and save
# ============================================================

# Reserve space for the shared legend and panel captions.
fig.tight_layout(
    rect=[0, 0.06, 1, 0.92],
    pad=0.1,
)

# Save with minimal external whitespace.
fig.savefig(
    f"{OUTPUT_NAME}.pdf",
    bbox_inches="tight",
    pad_inches=0,
)

fig.savefig(
    f"{OUTPUT_NAME}.svg",
    bbox_inches="tight",
    pad_inches=0,
)

fig.savefig(
    f"{OUTPUT_NAME}.png",
    dpi=300,
    bbox_inches="tight",
    pad_inches=0,
)

plt.show()
