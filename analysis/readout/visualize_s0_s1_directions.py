from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import DEFAULT_OUTPUT_ROOT, ensure_dir, markdown_table  # noqa: E402


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_s0_s1_direction_viz"
RETRO_CACHE = (
    DEFAULT_OUTPUT_ROOT
    / "uspto50k_unified_vs_split_observation_window"
    / "cache"
    / "flow_nerf_baseline_epoch_1809_retro_test_objects.pt"
)
RETRO_LABELS = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_retro_test_0samples" / "labels.csv"
RETRO_STAGE_SAMPLE = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_intermediate_state_decode" / "stage_sample_metrics.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize sampled retro S0->Smid->S1 directions.")
    parser.add_argument("--cache-path", type=Path, default=RETRO_CACHE)
    parser.add_argument("--labels-path", type=Path, default=RETRO_LABELS)
    parser.add_argument("--stage-sample-path", type=Path, default=RETRO_STAGE_SAMPLE)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--global-n", type=int, default=18)
    parser.add_argument("--class3-n", type=int, default=12)
    parser.add_argument("--class6-n", type=int, default=12)
    parser.add_argument("--bucket3-n", type=int, default=18)
    return parser.parse_args()


def _fit_pca(x: np.ndarray, n_components: int = 2) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(x, dtype=np.float64)
    mean = arr.mean(axis=0, keepdims=True)
    centered = arr - mean
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    basis = vh[: int(n_components)].T
    return mean.astype(np.float32), basis.astype(np.float32)


def _project(x: np.ndarray, mean: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.float32) - mean) @ basis


def _sample_ids(meta: pd.DataFrame, *, seed: int, global_n: int, class3_n: int, class6_n: int, bucket3_n: int) -> List[int]:
    rng = np.random.default_rng(seed)
    chosen: set[int] = set()

    def _take(df: pd.DataFrame, n: int) -> None:
        if df.empty or n <= 0:
            return
        ids = df["sample_id"].to_numpy(dtype=np.int64)
        take = min(int(n), int(ids.shape[0]))
        picked = rng.choice(ids, size=take, replace=False)
        chosen.update(int(x) for x in picked.tolist())

    _take(meta, global_n)
    _take(meta[meta["reaction_class"] == 3].copy(), class3_n)
    _take(meta[meta["reaction_class"] == 6].copy(), class6_n)
    _take(meta[meta["bond_edit_count_bucket"].astype(str) == "3+"].copy(), bucket3_n)
    return sorted(chosen)


def _focus_label(row: pd.Series) -> str:
    if int(row["reaction_class"]) == 3:
        return "class3"
    if int(row["reaction_class"]) == 6:
        return "class6"
    if str(row["bond_edit_count_bucket"]) == "3+":
        return "bond3+"
    return "other"


def _build_dataframe(
    objects: Dict[str, torch.Tensor],
    labels: pd.DataFrame,
    sampled_ids: List[int],
    mean: np.ndarray,
    basis: np.ndarray,
) -> pd.DataFrame:
    smid = objects["s0"] + objects["delta_z_parallel"]
    sample_idx = np.asarray(sampled_ids, dtype=np.int64)
    meta = labels.set_index("sample_id", drop=False).loc[sampled_ids].reset_index(drop=True).copy()

    s0_xy = _project(objects["s0"][sample_idx].numpy(), mean, basis)
    smid_xy = _project(smid[sample_idx].numpy(), mean, basis)
    s1_xy = _project(objects["s1"][sample_idx].numpy(), mean, basis)

    rows = []
    for i, sample_id in enumerate(sampled_ids):
        row = meta.iloc[i]
        seg0 = smid_xy[i] - s0_xy[i]
        seg1 = s1_xy[i] - smid_xy[i]
        total = s1_xy[i] - s0_xy[i]
        rows.append(
            {
                "sample_id": int(sample_id),
                "reaction_class": int(row["reaction_class"]),
                "bond_edit_count_bucket": str(row["bond_edit_count_bucket"]),
                "final_correctness": int(row["final_correctness"]),
                "confidence_margin": float(row["confidence_margin"]),
                "focus_group": _focus_label(row),
                "s0_x": float(s0_xy[i, 0]),
                "s0_y": float(s0_xy[i, 1]),
                "smid_x": float(smid_xy[i, 0]),
                "smid_y": float(smid_xy[i, 1]),
                "s1_x": float(s1_xy[i, 0]),
                "s1_y": float(s1_xy[i, 1]),
                "s0_smid_len_2d": float(np.linalg.norm(seg0)),
                "smid_s1_len_2d": float(np.linalg.norm(seg1)),
                "s0_s1_len_2d": float(np.linalg.norm(total)),
                "s0_smid_dx": float(seg0[0]),
                "s0_smid_dy": float(seg0[1]),
                "smid_s1_dx": float(seg1[0]),
                "smid_s1_dy": float(seg1[1]),
            }
        )
    return pd.DataFrame(rows)


def _draw_arrows(ax: plt.Axes, df: pd.DataFrame, *, title: str) -> None:
    colors = {
        "class3": "#d62728",
        "class6": "#2ca02c",
        "bond3+": "#9467bd",
        "other": "#7f7f7f",
    }
    for _, row in df.iterrows():
        color = colors.get(str(row["focus_group"]), "#7f7f7f")
        marker = "o" if int(row["final_correctness"]) == 1 else "x"
        ax.scatter(row["s0_x"], row["s0_y"], s=28, color=color, marker=marker, alpha=0.85)
        ax.plot([row["s0_x"], row["smid_x"]], [row["s0_y"], row["smid_y"]], color="#1f77b4", linewidth=1.6, alpha=0.7)
        ax.plot([row["smid_x"], row["s1_x"]], [row["smid_y"], row["s1_y"]], color="#ff7f0e", linewidth=1.6, alpha=0.7)
        ax.scatter(row["smid_x"], row["smid_y"], s=10, color="#1f77b4", alpha=0.7)
        ax.scatter(row["s1_x"], row["s1_y"], s=10, color="#ff7f0e", alpha=0.7)
    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(True, alpha=0.25)


def _reaction_class_colors(classes: List[int]) -> Dict[int, str]:
    palette = [
        "#1f77b4",
        "#d62728",
        "#2ca02c",
        "#ff7f0e",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
        "#bcbd22",
        "#17becf",
    ]
    return {cls: palette[idx % len(palette)] for idx, cls in enumerate(sorted(set(int(x) for x in classes)))}


def _plot_overall_s0_s1_by_class(df: pd.DataFrame, output_path: Path) -> None:
    class_colors = _reaction_class_colors(df["reaction_class"].astype(int).tolist())
    fig, ax = plt.subplots(figsize=(9, 7.5))
    for _, row in df.iterrows():
        color = class_colors[int(row["reaction_class"])]
        marker = "o" if int(row["final_correctness"]) == 1 else "x"
        ax.scatter(row["s0_x"], row["s0_y"], s=26, color=color, marker=marker, alpha=0.80)
        ax.plot([row["s0_x"], row["s1_x"]], [row["s0_y"], row["s1_y"]], color=color, linewidth=1.4, alpha=0.55)
        ax.scatter(row["s1_x"], row["s1_y"], s=10, color=color, alpha=0.75)
    ax.set_title("Retro Sampled S0 -> S1 by Reaction Class")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(True, alpha=0.25)
    legend_handles = [
        plt.Line2D([0], [0], color=color, linewidth=2, label=f"class {cls}")
        for cls, color in class_colors.items()
    ]
    legend_handles.extend(
        [
            plt.Line2D([0], [0], marker="o", linestyle="", color="#000000", label="final correct"),
            plt.Line2D([0], [0], marker="x", linestyle="", color="#000000", label="final incorrect"),
        ]
    )
    ax.legend(handles=legend_handles, frameon=False, fontsize=8, ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_global(df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 7))
    _draw_arrows(ax, df, title="Retro Sampled S0 -> Smid -> S1")
    legend_lines = [
        plt.Line2D([0], [0], color="#1f77b4", linewidth=2, label="S0 -> Smid"),
        plt.Line2D([0], [0], color="#ff7f0e", linewidth=2, label="Smid -> S1"),
        plt.Line2D([0], [0], marker="o", linestyle="", color="#000000", label="final correct"),
        plt.Line2D([0], [0], marker="x", linestyle="", color="#000000", label="final incorrect"),
    ]
    ax.legend(handles=legend_lines, frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_facets(df: pd.DataFrame, output_path: Path) -> None:
    panels = [
        ("all", df),
        ("reaction_class=3", df[df["reaction_class"] == 3].copy()),
        ("reaction_class=6", df[df["reaction_class"] == 6].copy()),
        ("bond_edit_count=3+", df[df["bond_edit_count_bucket"].astype(str) == "3+"].copy()),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, (title, sub) in zip(axes.flatten(), panels):
        if sub.empty:
            ax.set_axis_off()
            continue
        _draw_arrows(ax, sub, title=title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _summary_text(df: pd.DataFrame) -> str:
    grouped = (
        df.groupby("focus_group", as_index=False)
        .agg(
            num_samples=("sample_id", "count"),
            mean_s0_smid_len=("s0_smid_len_2d", "mean"),
            mean_smid_s1_len=("smid_s1_len_2d", "mean"),
            mean_total_len=("s0_s1_len_2d", "mean"),
            final_correct_rate=("final_correctness", "mean"),
        )
        .sort_values("focus_group")
        .reset_index(drop=True)
    )
    rows = [
        [
            row["focus_group"],
            str(int(row["num_samples"])),
            f"{row['mean_s0_smid_len']:.3f}",
            f"{row['mean_smid_s1_len']:.3f}",
            f"{row['mean_total_len']:.3f}",
            f"{row['final_correct_rate']:.3f}",
        ]
        for _, row in grouped.iterrows()
    ]
    longest = df.sort_values("s0_s1_len_2d", ascending=False).head(8)
    longest_rows = [
        [
            str(int(row["sample_id"])),
            str(int(row["reaction_class"])),
            str(row["bond_edit_count_bucket"]),
            f"{row['s0_smid_len_2d']:.3f}",
            f"{row['smid_s1_len_2d']:.3f}",
            f"{row['s0_s1_len_2d']:.3f}",
        ]
        for _, row in longest.iterrows()
    ]
    return "\n".join(
        [
            "# S0->S1 Direction Summary",
            "",
            "- 2D 坐标来自 trusted retro test 全体 `S0 / Smid / S1` 联合 PCA。",
            "- 蓝线表示 `S0 -> Smid`，橙线表示 `Smid -> S1`。",
            "- 另外单独输出了一张只画整体 `S0 -> S1` 的按 `reaction_class` 上色图，方便看不同反应类型的总体趋势。",
            "- 这只是几何可视化，不是正式 causal metric；更适合看 staged update 的方向关系和相对长度。",
            "",
            markdown_table(["Group", "N", "Mean |S0->Smid|", "Mean |Smid->S1|", "Mean |S0->S1|", "Final Correct"], rows),
            "",
            "## Longest Sampled Trajectories",
            "",
            markdown_table(["Sample", "Class", "Bond Bucket", "|S0->Smid|", "|Smid->S1|", "|S0->S1|"], longest_rows),
        ]
    ) + "\n"


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)

    objects = torch.load(args.cache_path, map_location="cpu")
    labels = pd.read_csv(args.labels_path)
    stage_df = pd.read_csv(args.stage_sample_path)
    retro_s1 = (
        stage_df[(stage_df["direction"] == "retro") & (stage_df["stage"] == "s1")][["sample_id", "official_correct"]]
        .rename(columns={"official_correct": "final_correctness"})
        .copy()
    )
    labels = labels.drop(columns=["final_correctness"], errors="ignore").merge(retro_s1, on="sample_id", how="left")
    sampled_ids = _sample_ids(
        labels,
        seed=int(args.seed),
        global_n=int(args.global_n),
        class3_n=int(args.class3_n),
        class6_n=int(args.class6_n),
        bucket3_n=int(args.bucket3_n),
    )

    smid = objects["s0"] + objects["delta_z_parallel"]
    all_states = np.concatenate(
        [
            objects["s0"].numpy(),
            smid.numpy(),
            objects["s1"].numpy(),
        ],
        axis=0,
    )
    mean, basis = _fit_pca(all_states, n_components=2)
    df = _build_dataframe(objects, labels, sampled_ids, mean, basis)
    df.to_csv(out_dir / "retro_s0_smid_s1_coordinates.csv", index=False)

    _plot_global(df, out_dir / "retro_s0_smid_s1_arrows.png")
    _plot_facets(df, out_dir / "retro_s0_smid_s1_facets.png")
    _plot_overall_s0_s1_by_class(df, out_dir / "retro_s0_s1_by_reaction_class.png")
    (out_dir / "retro_s0_smid_s1_summary.md").write_text(_summary_text(df), encoding="utf-8")


if __name__ == "__main__":
    main()
