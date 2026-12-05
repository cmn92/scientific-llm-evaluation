"""Generate PNG and PDF benchmark figures from the saved model summary."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LABELS = {
    "gemma3:1b": "Gemma 3 1B",
    "deepseek/deepseek-v4.1-flash": "DeepSeek V4.1 Flash",
    "google/gemini-3.8-flash": "Gemini 3.8 Flash",
    "anthropic/claude-opus-5.5": "Claude Opus 5.5",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rescored", action="store_true")
    args = parser.parse_args()
    filename = "model_summary_rescored.json" if args.rescored else "model_summary.json"
    source = Path("results/analysis") / filename
    summaries = json.loads(source.read_text())
    if not summaries:
        raise SystemExit("Model summary is empty. Run compare_models.py first.")
    out = Path("figures") / ("rescored" if args.rescored else "baseline")
    out.mkdir(parents=True, exist_ok=True)
    names = [LABELS.get(s["model"], s["model"]) for s in summaries]
    x = np.arange(len(names))
    stage = "Rescored" if args.rescored else "As recorded"

    def save(fig, name):
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    accuracy = [100*s["v3_accuracy"] for s in summaries]
    bars = ax.bar(x, accuracy)
    for i, s in enumerate(summaries):
        if s["accuracy_std"] is not None:
            ax.errorbar(i, accuracy[i], yerr=100*s["accuracy_std"],
                        fmt="none", color="black", capsize=4)
    ax.bar_label(bars, fmt="%.2f%%", padding=6)
    ax.set(xticks=x, xticklabels=names, ylim=(0, 112), ylabel="Accuracy (%)",
           title=f"Scientific verification accuracy ({stage})")
    ax.tick_params(axis="x", labelrotation=20)
    ax.text(0.01, 0.98, "Error bars: sample SD across runs", transform=ax.transAxes,
            va="top", fontsize=8)
    save(fig, "model_accuracy")

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (key, label) in enumerate([
        ("v1_accuracy", "V1: exact"), ("v2_accuracy", "V2: numeric"),
        ("v3_accuracy", "V3: scientific")]):
        ax.bar(x + (i-1)*0.25, [100*s[key] for s in summaries], 0.25, label=label)
    ax.set(xticks=x, xticklabels=names, ylim=(0, 110), ylabel="Accuracy (%)",
           title=f"Effect of verification method ({stage})")
    ax.tick_params(axis="x", labelrotation=20)
    ax.legend(loc="upper center", ncol=3, fontsize=9)
    save(fig, "verifier_comparison")

    categories = ["physics", "chemistry", "unit_conversion", "scientific_math", "scientific_reasoning"]
    values = np.array([[100*s["category_accuracy"].get(k, np.nan) for k in categories]
                       for s in summaries])
    fig, ax = plt.subplots(figsize=(10, 5))
    heatmap = ax.imshow(values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    fig.colorbar(heatmap, ax=ax, label="Accuracy (%)")
    ax.set(xticks=range(len(categories)), xticklabels=[k.replace("_", " ").title() for k in categories],
           yticks=x, yticklabels=names, title=f"Accuracy by scientific category ({stage})")
    ax.tick_params(axis="x", labelrotation=20)
    for i in range(len(names)):
        for j in range(len(categories)):
            v = values[i, j]
            ax.text(j, i, f"{v:.1f}%" if np.isfinite(v) else "N/A", ha="center", va="center",
                    color="white" if v > 60 else "black")
    save(fig, "category_heatmap")

    difficulties = ["easy", "intermediate", "hard"]
    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.8 / len(summaries)
    dx = np.arange(len(difficulties))
    for i, s in enumerate(summaries):
        offset = (i - (len(summaries)-1)/2) * width
        ax.bar(dx+offset, [100*s["difficulty_accuracy"].get(k, np.nan) for k in difficulties],
               width=width, label=names[i])
    ax.set(xticks=dx, xticklabels=[d.title() for d in difficulties], ylim=(0, 115),
           ylabel="Accuracy (%)", title=f"Accuracy by problem difficulty ({stage})")
    ax.legend(ncol=2, fontsize=8)
    save(fig, "difficulty_comparison")
    print(f"Saved four figures as PNG and PDF in {out}/")


if __name__ == "__main__":
    main()
