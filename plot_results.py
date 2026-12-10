"""Generate Matplotlib charts from benchmarks/results.jsonl for the technical report."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS_PATH = Path("benchmarks/results.jsonl")
FIG_DIR = Path("benchmarks/figures")


def main() -> None:
    rows = [json.loads(line) for line in RESULTS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    conditions = [c for c in ("direct", "dsl", "repair") if c in rows[0]]
    labels = {"direct": "Direct Gemini", "dsl": "Single-Shot DSL", "repair": "DSL + Repair Loop"}
    categories = ["multi_unit_arithmetic", "speed_distance_time", "mass_rates_ratios", "dimensional_traps"]
    cat_labels = ["Multi-Unit\nArithmetic", "Speed, Distance\n& Time", "Mass Rates\n& Ratios", "Dimensional\nTraps", "Overall"]

    # 1. Grouped Bar Chart: Accuracy by Category
    acc = {c: [] for c in conditions}
    for cat in categories:
        subset = [r for r in rows if r["category"] == cat]
        for c in conditions:
            acc[c].append(100.0 * sum(r[c]["passed"] for r in subset) / max(len(subset), 1))
    for c in conditions:
        acc[c].append(100.0 * sum(r[c]["passed"] for r in rows) / max(len(rows), 1))

    x = np.arange(len(cat_labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, c in enumerate(conditions):
        offset = (i - (len(conditions) - 1) / 2) * width
        bars = ax.bar(x + offset, acc[c], width, label=labels[c])
        ax.bar_label(bars, fmt="%.0f%%", padding=3, fontsize=8)

    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Units-Aware Math Notebook Benchmark (n = 40 Word Problems)")
    ax.set_xticks(x)
    ax.set_xticklabels(cat_labels)
    ax.set_ylim(0, 115)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "accuracy_by_category.png", dpi=200)
    plt.close(fig)

    # 2. Repair Loop Outcomes Breakdown
    if "repair" in conditions:
        counts = Counter()
        for r in rows:
            rep = r["repair"]
            if r["expected_valid"]:
                if rep["passed"] and rep.get("repairs", 0) == 0:
                    counts["Passed (Attempt 1)"] += 1
                elif rep["passed"]:
                    counts["Repaired (Attempts 2–4)"] += 1
                else:
                    counts["Failed Valid Problem"] += 1
            else:
                if rep["passed"]:
                    counts["Safely Rejected Trap"] += 1
                else:
                    counts["False Accept on Trap"] += 1

        fig, ax = plt.subplots(figsize=(7, 4.5))
        keys = list(counts.keys())
        vals = [counts[k] for k in keys]
        bars = ax.barh(keys, vals)
        ax.bar_label(bars, padding=4)
        ax.set_xlabel("Number of Problems")
        ax.set_title("DSL + Repair Loop Outcomes (n = 40)")
        ax.set_xlim(0, max(vals, default=1) + 5)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "repair_outcomes.png", dpi=200)
        plt.close(fig)

    print(f"Saved charts to {FIG_DIR}/")


if __name__ == "__main__":
    main()