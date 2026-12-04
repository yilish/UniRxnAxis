from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import artifacts_for_run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot stepwise linear-probe readability metrics.")
    parser.add_argument("--run-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifacts = artifacts_for_run(args.run_dir)
    df = pd.read_csv(artifacts.metrics_csv)
    df = df[df["status"] == "ok"].copy()
    if df.empty:
        raise RuntimeError("No successful probe metrics found to plot.")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharex=True)
    metrics = ["accuracy", "balanced_accuracy", "f1"]
    tasks = sorted(df["task"].unique().tolist())
    colors = plt.cm.tab10.colors
    for ax, metric in zip(axes, metrics):
        for idx, task in enumerate(tasks):
            task_df = df[df["task"] == task].sort_values("step")
            ax.plot(
                task_df["step"],
                task_df[metric],
                marker="o",
                label=task,
                color=colors[idx % len(colors)],
            )
        ax.set_title(metric.replace("_", " ").title())
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("URF rollout step")
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)
    axes[0].legend()
    plt.tight_layout()
    fig.savefig(artifacts.plot_path, dpi=200, bbox_inches="tight")
    print(f"Saved plot to {artifacts.plot_path}")


if __name__ == "__main__":
    main()
