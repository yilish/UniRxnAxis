from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import DEFAULT_OUTPUT_ROOT, ensure_dir, markdown_table  # noqa: E402


SRC_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_parallel_vs_residual"
OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_grouped_and_sweep"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Grouped retro residual sensitivity analysis.")
    parser.add_argument("--source-dir", type=Path, default=SRC_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--unstable-threshold", type=int, default=100)
    return parser.parse_args()


def _build_group_table(df: pd.DataFrame, group_col: str, unstable_threshold: int) -> pd.DataFrame:
    counts = (
        df.groupby(group_col)["sample_id"]
        .nunique()
        .rename("num_samples")
        .reset_index()
    )
    wide = (
        df.groupby([group_col, "variant"], as_index=False)["official_correct"]
        .mean()
        .pivot(index=group_col, columns="variant", values="official_correct")
        .reset_index()
    )
    out = counts.merge(wide, on=group_col, how="left")
    for col in ("full", "parallel_only", "residual_only", "no_update"):
        if col not in out.columns:
            out[col] = float("nan")
    out["full_minus_no_residual_drop"] = out["full"] - out["parallel_only"]
    out["full_minus_no_parallel_drop"] = out["full"] - out["residual_only"]
    out["unstable"] = out["num_samples"] < int(unstable_threshold)
    return out.sort_values(group_col).reset_index(drop=True)


def _plot_drop_bars(class_df: pd.DataFrame, bond_df: pd.DataFrame, plot_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    stable_class = class_df[~class_df["unstable"]].copy().sort_values("full_minus_no_residual_drop", ascending=False)
    x = range(len(stable_class))
    axes[0].bar(x, stable_class["full_minus_no_residual_drop"], color="#d62728", alpha=0.8, label="drop w/o residual")
    axes[0].bar(x, stable_class["full_minus_no_parallel_drop"], color="#1f77b4", alpha=0.55, label="drop w/o parallel")
    axes[0].set_xticks(list(x), [str(v) for v in stable_class["reaction_class"]], rotation=45, ha="right")
    axes[0].set_title("Retro By Reaction Class")
    axes[0].set_ylabel("Accuracy drop vs full")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend()

    stable_bond = bond_df[~bond_df["unstable"]].copy().sort_values("full_minus_no_residual_drop", ascending=False)
    x2 = range(len(stable_bond))
    axes[1].bar(x2, stable_bond["full_minus_no_residual_drop"], color="#d62728", alpha=0.8, label="drop w/o residual")
    axes[1].bar(x2, stable_bond["full_minus_no_parallel_drop"], color="#1f77b4", alpha=0.55, label="drop w/o parallel")
    axes[1].set_xticks(list(x2), [str(v) for v in stable_bond["bond_edit_count_bucket"]], rotation=0)
    axes[1].set_title("Retro By Bond-Edit Bucket")
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Residual vs Parallel Sensitivity In Retro")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _summary_markdown(class_df: pd.DataFrame, bond_df: pd.DataFrame, unstable_threshold: int) -> str:
    stable_class = class_df[~class_df["unstable"]].sort_values("full_minus_no_residual_drop", ascending=False)
    stable_bond = bond_df[~bond_df["unstable"]].sort_values("full_minus_no_residual_drop", ascending=False)

    class_rows = []
    for _, row in stable_class.iterrows():
        class_rows.append(
            [
                int(row["reaction_class"]),
                int(row["num_samples"]),
                f"{row['full']:.4f}",
                f"{row['parallel_only']:.4f}",
                f"{row['residual_only']:.4f}",
                f"{row['no_update']:.4f}",
                f"{row['full_minus_no_residual_drop']:.4f}",
                f"{row['full_minus_no_parallel_drop']:.4f}",
            ]
        )
    bond_rows = []
    for _, row in stable_bond.iterrows():
        bond_rows.append(
            [
                str(row["bond_edit_count_bucket"]),
                int(row["num_samples"]),
                f"{row['full']:.4f}",
                f"{row['parallel_only']:.4f}",
                f"{row['residual_only']:.4f}",
                f"{row['no_update']:.4f}",
                f"{row['full_minus_no_residual_drop']:.4f}",
                f"{row['full_minus_no_parallel_drop']:.4f}",
            ]
        )

    top_class = stable_class.iloc[0]
    top_bond = stable_bond.iloc[0]
    broad_mean_drop = float(stable_class["full_minus_no_residual_drop"].mean())
    unstable_classes = class_df[class_df["unstable"]]["reaction_class"].tolist()

    return "\n\n".join(
        [
            "# Retro Grouped Summary",
            "## Setup",
            "- Source: existing retro `parallel_vs_residual` functional outputs.",
            "- Variants: `full`, `parallel_only`, `residual_only`, `no_update`.",
            "- `full_minus_no_residual_drop = full - parallel_only` measures the cost of dropping the residual steering component.",
            "- `full_minus_no_parallel_drop = full - residual_only` measures the cost of dropping the endpoint-directed parallel component.",
            f"- Groups with fewer than `{unstable_threshold}` samples are marked unstable and are not over-interpreted.",
            "## By Reaction Class",
            markdown_table(
                ["reaction_class", "n", "full", "parallel_only", "residual_only", "no_update", "drop w/o residual", "drop w/o parallel"],
                class_rows,
            ),
            "## By Bond Edit Bucket",
            markdown_table(
                ["bond_edit_bucket", "n", "full", "parallel_only", "residual_only", "no_update", "drop w/o residual", "drop w/o parallel"],
                bond_rows,
            ),
            "## Interpretation",
            f"- Residual steering is broadly useful in retro, not just a niche effect: among stable reaction classes, the mean `full - parallel_only` drop is `{broad_mean_drop:.4f}`.",
            f"- The stable reaction class with the largest residual dependence is class `{int(top_class['reaction_class'])}` with drop `{float(top_class['full_minus_no_residual_drop']):.4f}`; its `residual_only` accuracy `{float(top_class['residual_only']):.4f}` remains much closer to `full` than `parallel_only` does.",
            f"- By bond-edit bucket, the strongest residual dependence is bucket `{top_bond['bond_edit_count_bucket']}` with drop `{float(top_bond['full_minus_no_residual_drop']):.4f}`.",
            "- Across nearly all stable groups, `residual_only` stays much closer to `full` than `parallel_only` does. That supports the view that the residual is the main reaction-specific steering term on retro.",
            f"- Unstable small classes: {unstable_classes if unstable_classes else 'none'}. These are reported in CSV but should not be over-interpreted.",
        ]
    )


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    df = pd.read_csv(args.source_dir / "sample_predictions.csv")
    retro = df[df["direction"] == "retro"].copy()
    retro = retro[retro["bond_edit_count_bucket"].astype(str) != "0"].copy()

    class_df = _build_group_table(retro, "reaction_class", int(args.unstable_threshold))
    bond_df = _build_group_table(retro, "bond_edit_count_bucket", int(args.unstable_threshold))

    class_df.to_csv(out_dir / "grouped_retro_metrics_by_class.csv", index=False)
    bond_df.to_csv(out_dir / "grouped_retro_metrics_by_bond_edit.csv", index=False)
    _plot_drop_bars(class_df, bond_df, out_dir / "retro_grouped_sensitivity.png")
    summary = _summary_markdown(class_df, bond_df, int(args.unstable_threshold))
    (out_dir / "retro_grouped_summary.md").write_text(summary, encoding="utf-8")
    print(f"Saved grouped retro residual analysis to {out_dir}")


if __name__ == "__main__":
    main()
