import json
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

EVIDENCE = (
    ROOT / "data" / "plot_inputs" / "controlled_grpo"
)

OUTPUT = ROOT / "figures" / "controlled_grpo"

OUTPUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "legend.frameon": False
})

COLORS = {
    "base": "#9CA3AF",
    "binary": "#3973AC",
    "graded": "#21867A"
}

LABELS = {
    "base": "Base model",
    "binary": "Binary GRPO",
    "graded": "Graded GRPO"
}

MODELS = ["base", "binary", "graded"]

ARMS = ["binary", "graded"]

SPLITS = ["validation", "fresh_test"]


def read_json(path):
    return json.loads(Path(path).read_text())


def save_figure(fig, name):

    for extension in ["png", "pdf"]:

        path = OUTPUT / f"{name}.{extension}"

        fig.savefig(
            path,
            bbox_inches="tight",
            facecolor="white"
        )

    plt.close(fig)

    print(f"Created: {name}.png and .pdf")


# ============================================================
# 2. LOAD VERIFIED RESEARCH RESULTS
# ============================================================

audit = read_json(
    EVIDENCE / "independent_statistical_audit.json"
)

rescore = read_json(
    EVIDENCE / "independent_reward_rescore.json"
)

assert rescore["mismatch_count"] == 0

assert rescore["total_responses_rescored"] == 2200

assert rescore["training_sequence_matches"] == 800

training = audit["training_results"]

evaluations = {}

for split in SPLITS:

    evaluations[split] = {}

    for model in MODELS:

        evaluations[split][model] = read_json(
            EVIDENCE / "evaluation"
            / f"{model}_{split}.json"
        )

rollouts = {
    arm: read_json(
        EVIDENCE / "training" / arm
        / "rollouts_snapshot.json"
    )
    for arm in ARMS
}

print("Verified research evidence loaded.")

# ============================================================
# FIGURE 1. FINAL MODEL ACCURACY
# ============================================================

fig, ax = plt.subplots(figsize=(7.5, 4.5))

x = np.arange(len(SPLITS))

width = 0.23

for i, model in enumerate(MODELS):

    values = [
        evaluations[split][model]["summary"]["accuracy"]
        * 100
        for split in SPLITS
    ]

    bars = ax.bar(
        x + (i - 1) * width,
        values,
        width,
        color=COLORS[model],
        label=LABELS[model],
        edgecolor="black",
        linewidth=0.4
    )

    ax.bar_label(
        bars,
        fmt="%.0f%%",
        padding=4,
        fontsize=10
    )

ax.set_xticks(x)

ax.set_xticklabels([
    "Validation\n(familiar templates)",
    "Fresh test\n(unseen templates)"
])

ax.set_ylabel("Strict scientific accuracy")

ax.yaxis.set_major_formatter(
    PercentFormatter(100)
)

ax.set_ylim(0, 65)

ax.set_title(
    "Scientific accuracy after GRPO training"
)

ax.legend(loc="upper right")

ax.grid(
    axis="y",
    alpha=0.15
)

fig.tight_layout()

save_figure(
    fig,
    "figure_01_final_accuracy"
)

# ============================================================
# FIGURE 2. GRADIENT AVAILABILITY
# ============================================================

fig, ax = plt.subplots(figsize=(7.5, 4.0))

categories = [
    ("finite_nonzero_steps", "Finite nonzero", "#21867A"),
    ("zero_gradient_steps", "Zero", "#BFC5CD"),
    ("nonfinite_steps", "Nonfinite", "#A33B3B")
]

left = np.zeros(2)

for key, label, color in categories:

    values = []

    for arm in ARMS:

        value = training[arm][key]

        if isinstance(value, list):
            value = len(value)

        values.append(value)

    values = np.array(values)

    bars = ax.barh(
        [0, 1],
        values,
        left=left,
        color=color,
        label=label,
        edgecolor="white",
        linewidth=0.8
    )

    for i, value in enumerate(values):

        if value >= 10:

            ax.text(
                left[i] + value / 2,
                i,
                f"{value}\n({value/200:.1%})",
                ha="center",
                va="center",
                color=(
                    "white"
                    if key == "finite_nonzero_steps"
                    else "black"
                )
            )

        elif value > 0:

            ax.text(
                202,
                i,
                str(value),
                va="center",
                color=color
            )

    left += values

ax.set_yticks([0, 1])

ax.set_yticklabels([
    "Binary GRPO",
    "Graded GRPO"
])

ax.invert_yaxis()

ax.set_xlim(0, 210)

ax.set_xlabel("Recorded optimization steps")

ax.set_title(
    "Graded rewards increase gradient availability"
)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.18),
    ncol=3
)

fig.tight_layout()

save_figure(
    fig,
    "figure_02_gradient_availability"
)

# ============================================================
# FIGURE 3. ASSIGNED REWARD DISTRIBUTION
# ============================================================

fig, ax = plt.subplots(figsize=(7.5, 4.5))

reward_levels = [0, 0.1, 0.25, 0.5, 1]

x = np.arange(len(reward_levels))

width = 0.34

for i, arm in enumerate(ARMS):

    counts = Counter(
        float(r["assigned_reward"])
        for r in rollouts[arm]
    )

    percentages = [
        counts[level] / len(rollouts[arm]) * 100
        for level in reward_levels
    ]

    bars = ax.bar(
        x + (i - 0.5) * width,
        percentages,
        width,
        color=COLORS[arm],
        label=LABELS[arm],
        edgecolor="black",
        linewidth=0.4
    )

    ax.bar_label(
        bars,
        labels=[
            f"{v:.1f}%" if v > 0 else ""
            for v in percentages
        ],
        padding=3,
        fontsize=9
    )

ax.set_xticks(x)

ax.set_xticklabels([
    "0", "0.10", "0.25", "0.50", "1.00"
])

ax.set_xlabel("Assigned training reward")

ax.set_ylabel("Proportion of completions")

ax.yaxis.set_major_formatter(
    PercentFormatter(100)
)

ax.set_ylim(0, 75)

ax.set_title(
    "Distribution of assigned training rewards"
)

ax.legend()

ax.grid(axis="y", alpha=0.15)

fig.tight_layout()

save_figure(
    fig,
    "figure_03_reward_distribution"
)

# ============================================================
# FIGURE 4. TRAINING DYNAMICS
# ============================================================

WINDOW = 20

fig, axes = plt.subplots(
    2,
    1,
    figsize=(8, 6.5),
    sharex=True
)

for arm in ARMS:

    records = rollouts[arm]

    assert len(records) == 800

    groups = [
        records[i:i+4]
        for i in range(0, len(records), 4)
    ]

    assert len(groups) == 200

    for group in groups:

        assert len({
            r["problem_id"] for r in group
        }) == 1

    strict_accuracy = np.array([
        np.mean([
            r["binary_reward"]
            for r in group
        ])
        for group in groups
    ])

    mixed_groups = np.array([
        float(len({
            r["assigned_reward"]
            for r in group
        }) > 1)
        for group in groups
    ])

    assert np.isclose(
        mixed_groups.mean(),
        training[arm]["mixed_group_rate"]
    )

    kernel = np.ones(WINDOW) / WINDOW

    steps = np.arange(WINDOW, 201)

    for ax, values in zip(
        axes,
        [strict_accuracy, mixed_groups]
    ):

        rolling = np.convolve(
            values,
            kernel,
            mode="valid"
        )

        ax.plot(
            steps,
            rolling * 100,
            color=COLORS[arm],
            linewidth=1.8,
            linestyle=(
                "--" if arm == "binary" else "-"
            ),
            label=LABELS[arm]
        )

        ax.set_ylim(0, 100)

        ax.yaxis.set_major_formatter(
            PercentFormatter(100)
        )

        ax.grid(alpha=0.15)

axes[0].set_ylabel("Strict rollout accuracy")

axes[0].set_title(
    "Training accuracy and reward variation"
)

axes[0].legend()

axes[1].set_ylabel("Mixed reward groups")

axes[1].set_xlabel("Recorded optimization step")

axes[1].axvline(
    62,
    color="#A33B3B",
    linestyle=":",
    linewidth=1.2
)

axes[1].text(
    65,
    96,
    "Graded nonfinite\ngradient at step 62",
    fontsize=8,
    color="#A33B3B",
    va="top"
)

fig.text(
    0.5,
    0.01,
    "Trailing 20-step rolling averages; "
    "descriptive, not independent observations.",
    ha="center",
    fontsize=9
)

fig.tight_layout(rect=[0, 0.04, 1, 1])

save_figure(
    fig,
    "figure_04_training_dynamics"
)

# ============================================================
# FIGURE 5. UNSEEN-TOPIC PERFORMANCE
# ============================================================

topic_scores = {}

for model in MODELS:

    groups = defaultdict(list)

    for record in evaluations[
        "fresh_test"
    ][model]["records"]:

        groups[record["topic"]].append(
            int(record["correct"])
        )

    topic_scores[model] = {
        topic: np.mean(values) * 100
        for topic, values in groups.items()
    }

topics = sorted(topic_scores["base"])

assert len(topics) == 10

matrix = np.array([
    [
        topic_scores[model][topic]
        for model in MODELS
    ]
    for topic in topics
])

fig, ax = plt.subplots(figsize=(8, 6.2))

image = ax.imshow(
    matrix,
    cmap="Blues",
    vmin=0,
    vmax=100,
    aspect="auto"
)

ax.set_xticks(range(3))

ax.set_xticklabels([
    LABELS[model] for model in MODELS
])

ax.set_yticks(range(len(topics)))

ax.set_yticklabels([
    topic.replace("_", " ").capitalize()
    for topic in topics
])

for i in range(len(topics)):

    for j in range(3):

        value = matrix[i, j]

        ax.text(
            j,
            i,
            f"{value:.0f}%",
            ha="center",
            va="center",
            color=(
                "white" if value >= 60 else "black"
            )
        )

ax.set_title(
    "Generalization to unseen scientific templates"
)

colorbar = fig.colorbar(
    image,
    ax=ax,
    shrink=0.8
)

colorbar.set_label("Strict accuracy (%)")

fig.tight_layout()

save_figure(
    fig,
    "figure_05_unseen_topic_accuracy"
)

# ============================================================
# 3. FINAL FIGURE VERIFICATION
# ============================================================

pngs = sorted(OUTPUT.glob("figure_*.png"))

pdfs = sorted(OUTPUT.glob("figure_*.pdf"))

assert len(pngs) == 5

assert len(pdfs) == 5

print("\nPUBLICATION FIGURES")
print("=" * 65)

for path in sorted(pngs + pdfs):

    print(
        f"{path.name:45}"
        f"{path.stat().st_size/1024:8.1f} KB"
    )

print("\nPNG figures:", len(pngs))
print("Vector PDF figures:", len(pdfs))
print("Output directory:", OUTPUT)

print("\nALL RESEARCH FIGURES GENERATED")
