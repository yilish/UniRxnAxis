from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import DEFAULT_OUTPUT_ROOT, ensure_dir, markdown_table  # noqa: E402


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_s0_s1_tsne_viz"
RETRO_CACHE = (
    DEFAULT_OUTPUT_ROOT
    / "uspto50k_unified_vs_split_observation_window"
    / "cache"
    / "flow_nerf_baseline_epoch_1809_retro_test_objects.pt"
)
RETRO_LABELS = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_retro_test_0samples" / "labels.csv"
RETRO_STAGE_SAMPLE = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_intermediate_state_decode" / "stage_sample_metrics.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize retro S0->S1 arrows in shared t-SNE space.")
    parser.add_argument("--cache-path", type=Path, default=RETRO_CACHE)
    parser.add_argument("--labels-path", type=Path, default=RETRO_LABELS)
    parser.add_argument("--stage-sample-path", type=Path, default=RETRO_STAGE_SAMPLE)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--global-n", type=int, default=18)
    parser.add_argument("--class3-n", type=int, default=12)
    parser.add_argument("--class6-n", type=int, default=12)
    parser.add_argument("--bucket3-n", type=int, default=18)
    parser.add_argument("--pca-dim", type=int, default=50)
    parser.add_argument("--perplexity", type=float, default=35.0)
    return parser.parse_args()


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


def _build_meta(labels: pd.DataFrame, stage_path: Path) -> pd.DataFrame:
    stage_df = pd.read_csv(stage_path)
    retro_s1 = (
        stage_df[(stage_df["direction"] == "retro") & (stage_df["stage"] == "s1")][["sample_id", "official_correct"]]
        .rename(columns={"official_correct": "final_correctness"})
        .copy()
    )
    return labels.drop(columns=["final_correctness"], errors="ignore").merge(retro_s1, on="sample_id", how="left")


def _run_tsne(states: np.ndarray, *, pca_dim: int, perplexity: float, seed: int) -> np.ndarray:
    pca_dim = int(min(max(2, pca_dim), states.shape[1], states.shape[0] - 1))
    reduced = PCA(n_components=pca_dim, random_state=seed).fit_transform(states)
    tsne = TSNE(
        n_components=2,
        perplexity=float(min(perplexity, max(5.0, (states.shape[0] - 1) / 3))),
        random_state=int(seed),
        init="pca",
        learning_rate="auto",
        max_iter=1500,
    )
    return tsne.fit_transform(reduced).astype(np.float32)


def _build_df(objects: Dict[str, torch.Tensor], labels: pd.DataFrame, sampled_ids: List[int], coords: np.ndarray) -> pd.DataFrame:
    n = int(objects["s0"].shape[0])
    s0_xy = coords[:n]
    s1_xy = coords[n:]
    meta = labels.set_index("sample_id", drop=False).loc[sampled_ids].reset_index(drop=True).copy()
    rows = []
    for sample_id in sampled_ids:
        row = meta[meta["sample_id"] == sample_id].iloc[0]
        seg = s1_xy[sample_id] - s0_xy[sample_id]
        rows.append(
            {
                "sample_id": int(sample_id),
                "reaction_class": int(row["reaction_class"]),
                "bond_edit_count_bucket": str(row["bond_edit_count_bucket"]),
                "final_correctness": int(row["final_correctness"]),
                "s0_x": float(s0_xy[sample_id, 0]),
                "s0_y": float(s0_xy[sample_id, 1]),
                "s1_x": float(s1_xy[sample_id, 0]),
                "s1_y": float(s1_xy[sample_id, 1]),
                "s0_s1_len_2d": float(np.linalg.norm(seg)),
                "s0_s1_dx": float(seg[0]),
                "s0_s1_dy": float(seg[1]),
            }
        )
    return pd.DataFrame(rows)


def _plot_overall(df: pd.DataFrame, output_path: Path) -> None:
    class_colors = _reaction_class_colors(df["reaction_class"].astype(int).tolist())
    fig, ax = plt.subplots(figsize=(9, 7.5))
    for _, row in df.iterrows():
        color = class_colors[int(row["reaction_class"])]
        marker = "o" if int(row["final_correctness"]) == 1 else "x"
        ax.scatter(row["s0_x"], row["s0_y"], s=26, color=color, marker=marker, alpha=0.80)
        ax.plot([row["s0_x"], row["s1_x"]], [row["s0_y"], row["s1_y"]], color=color, linewidth=1.4, alpha=0.55)
        ax.scatter(row["s1_x"], row["s1_y"], s=10, color=color, alpha=0.75)
    ax.set_title("Retro Sampled S0 -> S1 in Shared t-SNE Space")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.grid(True, alpha=0.25)
    handles = [plt.Line2D([0], [0], color=color, linewidth=2, label=f"class {cls}") for cls, color in class_colors.items()]
    handles.extend(
        [
            plt.Line2D([0], [0], marker="o", linestyle="", color="#000000", label="final correct"),
            plt.Line2D([0], [0], marker="x", linestyle="", color="#000000", label="final incorrect"),
        ]
    )
    ax.legend(handles=handles, frameon=False, fontsize=8, ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_facets(df: pd.DataFrame, output_path: Path) -> None:
    subsets = [
        ("all", df),
        ("reaction_class=3", df[df["reaction_class"] == 3].copy()),
        ("reaction_class=6", df[df["reaction_class"] == 6].copy()),
        ("bond_edit_count=3+", df[df["bond_edit_count_bucket"].astype(str) == "3+"].copy()),
    ]
    class_colors = _reaction_class_colors(df["reaction_class"].astype(int).tolist())
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, (title, sub) in zip(axes.flatten(), subsets):
        if sub.empty:
            ax.set_axis_off()
            continue
        for _, row in sub.iterrows():
            color = class_colors[int(row["reaction_class"])]
            marker = "o" if int(row["final_correctness"]) == 1 else "x"
            ax.scatter(row["s0_x"], row["s0_y"], s=26, color=color, marker=marker, alpha=0.80)
            ax.plot([row["s0_x"], row["s1_x"]], [row["s0_y"], row["s1_y"]], color=color, linewidth=1.4, alpha=0.55)
            ax.scatter(row["s1_x"], row["s1_y"], s=10, color=color, alpha=0.75)
        ax.set_title(title)
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _summary(df: pd.DataFrame, *, perplexity: float, pca_dim: int) -> str:
    grouped = (
        df.groupby("reaction_class", as_index=False)
        .agg(
            num_samples=("sample_id", "count"),
            mean_len=("s0_s1_len_2d", "mean"),
            final_correct_rate=("final_correctness", "mean"),
        )
        .sort_values("reaction_class")
        .reset_index(drop=True)
    )
    rows = [
        [str(int(row["reaction_class"])), str(int(row["num_samples"])), f"{row['mean_len']:.3f}", f"{row['final_correct_rate']:.3f}"]
        for _, row in grouped.iterrows()
    ]
    return "\n".join(
        [
            "# S0->S1 t-SNE Summary",
            "",
            f"- 嵌入做法：`PCA({int(pca_dim)}) -> t-SNE(perplexity={float(perplexity):.1f})`，共同嵌入全部 retro test `S0` 和 `S1`。",
            "- 这不是全局几何 metric；主要看如果换成强调局部邻域的嵌入，整体 `S0 -> S1` 趋势还是否可见。",
            "",
            markdown_table(["Reaction Class", "N", "Mean |S0->S1| in t-SNE", "Final Correct"], rows),
        ]
    ) + "\n"


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    objects = torch.load(args.cache_path, map_location="cpu")
    labels = _build_meta(pd.read_csv(args.labels_path), args.stage_sample_path)
    sampled_ids = _sample_ids(
        labels,
        seed=int(args.seed),
        global_n=int(args.global_n),
        class3_n=int(args.class3_n),
        class6_n=int(args.class6_n),
        bucket3_n=int(args.bucket3_n),
    )

    states = np.concatenate([objects["s0"].numpy(), objects["s1"].numpy()], axis=0)
    coords = _run_tsne(states, pca_dim=int(args.pca_dim), perplexity=float(args.perplexity), seed=int(args.seed))
    df = _build_df(objects, labels, sampled_ids, coords)
    df.to_csv(out_dir / "retro_s0_s1_tsne_coordinates.csv", index=False)
    _plot_overall(df, out_dir / "retro_s0_s1_tsne_by_reaction_class.png")
    _plot_facets(df, out_dir / "retro_s0_s1_tsne_facets.png")
    (out_dir / "retro_s0_s1_tsne_summary.md").write_text(
        _summary(df, perplexity=float(args.perplexity), pca_dim=int(args.pca_dim)),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
