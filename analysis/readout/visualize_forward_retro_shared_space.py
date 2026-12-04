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


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_forward_retro_shared_viz"
FORWARD_CACHE = (
    DEFAULT_OUTPUT_ROOT
    / "uspto50k_unified_vs_split_observation_window"
    / "cache"
    / "flow_nerf_baseline_epoch_1809_forward_test_objects.pt"
)
RETRO_CACHE = (
    DEFAULT_OUTPUT_ROOT
    / "uspto50k_unified_vs_split_observation_window"
    / "cache"
    / "flow_nerf_baseline_epoch_1809_retro_test_objects.pt"
)
STAGE_SAMPLE_PATH = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_intermediate_state_decode" / "stage_sample_metrics.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Shared forward/retro S0->S1 arrow visualization.")
    parser.add_argument("--forward-cache", type=Path, default=FORWARD_CACHE)
    parser.add_argument("--retro-cache", type=Path, default=RETRO_CACHE)
    parser.add_argument("--stage-sample-path", type=Path, default=STAGE_SAMPLE_PATH)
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


def _fit_pca(x: np.ndarray, n_components: int = 2) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(x, dtype=np.float64)
    mean = arr.mean(axis=0, keepdims=True)
    centered = arr - mean
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    basis = vh[: int(n_components)].T
    return mean.astype(np.float32), basis.astype(np.float32)


def _project(x: np.ndarray, mean: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.float32) - mean) @ basis


def _run_tsne(x: np.ndarray, *, pca_dim: int, perplexity: float, seed: int) -> np.ndarray:
    pca_dim = int(min(max(2, pca_dim), x.shape[1], x.shape[0] - 1))
    reduced = PCA(n_components=pca_dim, random_state=seed).fit_transform(x)
    tsne = TSNE(
        n_components=2,
        perplexity=float(min(perplexity, max(5.0, (x.shape[0] - 1) / 3))),
        random_state=int(seed),
        init="pca",
        learning_rate="auto",
        max_iter=1500,
    )
    return tsne.fit_transform(reduced).astype(np.float32)


def _load_meta(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    s1 = df[df["stage"] == "s1"].copy()
    return s1[["sample_id", "direction", "reaction_class", "bond_edit_count_bucket", "official_correct"]].rename(
        columns={"official_correct": "final_correctness"}
    )


def _build_dataframe(
    *,
    forward: Dict[str, torch.Tensor],
    retro: Dict[str, torch.Tensor],
    meta: pd.DataFrame,
    sampled_ids: List[int],
    pca_coords: Dict[str, np.ndarray],
    tsne_coords: Dict[str, np.ndarray],
) -> pd.DataFrame:
    rows = []
    meta_idx = meta.set_index(["direction", "sample_id"], drop=False)
    for direction, payload in [("forward", forward), ("retro", retro)]:
        for sample_id in sampled_ids:
            row = meta_idx.loc[(direction, sample_id)]
            s0_pca = pca_coords[f"{direction}_s0"][sample_id]
            s1_pca = pca_coords[f"{direction}_s1"][sample_id]
            s0_tsne = tsne_coords[f"{direction}_s0"][sample_id]
            s1_tsne = tsne_coords[f"{direction}_s1"][sample_id]
            delta_pca = s1_pca - s0_pca
            delta_tsne = s1_tsne - s0_tsne
            rows.append(
                {
                    "sample_id": int(sample_id),
                    "direction": direction,
                    "reaction_class": int(row["reaction_class"]),
                    "bond_edit_count_bucket": str(row["bond_edit_count_bucket"]),
                    "final_correctness": int(row["final_correctness"]),
                    "s0_pca_x": float(s0_pca[0]),
                    "s0_pca_y": float(s0_pca[1]),
                    "s1_pca_x": float(s1_pca[0]),
                    "s1_pca_y": float(s1_pca[1]),
                    "s0_s1_pca_len": float(np.linalg.norm(delta_pca)),
                    "s0_tsne_x": float(s0_tsne[0]),
                    "s0_tsne_y": float(s0_tsne[1]),
                    "s1_tsne_x": float(s1_tsne[0]),
                    "s1_tsne_y": float(s1_tsne[1]),
                    "s0_s1_tsne_len": float(np.linalg.norm(delta_tsne)),
                }
            )
    return pd.DataFrame(rows)


def _plot_shared(df: pd.DataFrame, *, mode: str, output_path: Path) -> None:
    class_colors = _reaction_class_colors(df["reaction_class"].astype(int).tolist())
    fig, ax = plt.subplots(figsize=(9.2, 7.6))
    x0 = f"s0_{mode}_x"
    y0 = f"s0_{mode}_y"
    x1 = f"s1_{mode}_x"
    y1 = f"s1_{mode}_y"
    line_style = {"forward": "-", "retro": "--"}
    for _, row in df.iterrows():
        color = class_colors[int(row["reaction_class"])]
        marker = "o" if int(row["final_correctness"]) == 1 else "x"
        ax.scatter(row[x0], row[y0], s=24, color=color, marker=marker, alpha=0.80)
        ax.plot([row[x0], row[x1]], [row[y0], row[y1]], color=color, linewidth=1.35, alpha=0.62, linestyle=line_style[row["direction"]])
        ax.scatter(row[x1], row[y1], s=10, color=color, alpha=0.75)
    ax.set_title(f"Shared {mode.upper()} Space: Forward / Retro S0 -> S1")
    ax.set_xlabel(f"{mode.upper()} 1")
    ax.set_ylabel(f"{mode.upper()} 2")
    ax.grid(True, alpha=0.25)
    handles = [plt.Line2D([0], [0], color=color, linewidth=2, label=f"class {cls}") for cls, color in class_colors.items()]
    handles.extend(
        [
            plt.Line2D([0], [0], color="#000000", linewidth=2, linestyle="-", label="forward"),
            plt.Line2D([0], [0], color="#000000", linewidth=2, linestyle="--", label="retro"),
            plt.Line2D([0], [0], marker="o", linestyle="", color="#000000", label="final correct"),
            plt.Line2D([0], [0], marker="x", linestyle="", color="#000000", label="final incorrect"),
        ]
    )
    ax.legend(handles=handles, frameon=False, fontsize=8, ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_split_by_direction(df: pd.DataFrame, *, mode: str, output_path: Path) -> None:
    class_colors = _reaction_class_colors(df["reaction_class"].astype(int).tolist())
    x0 = f"s0_{mode}_x"
    y0 = f"s0_{mode}_y"
    x1 = f"s1_{mode}_x"
    y1 = f"s1_{mode}_y"
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), sharex=True, sharey=True)
    for ax, direction in zip(axes, ["forward", "retro"]):
        sub = df[df["direction"] == direction].copy()
        for _, row in sub.iterrows():
            color = class_colors[int(row["reaction_class"])]
            marker = "o" if int(row["final_correctness"]) == 1 else "x"
            ax.scatter(row[x0], row[y0], s=24, color=color, marker=marker, alpha=0.80)
            ax.plot([row[x0], row[x1]], [row[y0], row[y1]], color=color, linewidth=1.4, alpha=0.62)
            ax.scatter(row[x1], row[y1], s=10, color=color, alpha=0.75)
        ax.set_title(direction)
        ax.set_xlabel(f"{mode.upper()} 1")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel(f"{mode.upper()} 2")
    handles = [plt.Line2D([0], [0], color=color, linewidth=2, label=f"class {cls}") for cls, color in class_colors.items()]
    handles.extend(
        [
            plt.Line2D([0], [0], marker="o", linestyle="", color="#000000", label="final correct"),
            plt.Line2D([0], [0], marker="x", linestyle="", color="#000000", label="final incorrect"),
        ]
    )
    axes[1].legend(handles=handles, frameon=False, fontsize=8, ncol=2, loc="best")
    fig.suptitle(f"Shared {mode.upper()} Space: Split by Direction", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_class36_focus(df: pd.DataFrame, *, mode: str, output_path: Path) -> None:
    sub = df[df["reaction_class"].isin([3, 6])].copy()
    color_map = {3: "#d62728", 6: "#2ca02c"}
    x0 = f"s0_{mode}_x"
    y0 = f"s0_{mode}_y"
    x1 = f"s1_{mode}_x"
    y1 = f"s1_{mode}_y"
    line_style = {"forward": "-", "retro": "--"}
    fig, ax = plt.subplots(figsize=(9.2, 7.4))
    for _, row in sub.iterrows():
        color = color_map[int(row["reaction_class"])]
        marker = "o" if int(row["final_correctness"]) == 1 else "x"
        ax.scatter(row[x0], row[y0], s=30, color=color, marker=marker, alpha=0.85)
        ax.plot([row[x0], row[x1]], [row[y0], row[y1]], color=color, linewidth=1.55, alpha=0.68, linestyle=line_style[row["direction"]])
        ax.scatter(row[x1], row[y1], s=12, color=color, alpha=0.80)
    ax.set_title(f"Shared {mode.upper()} Space: Reaction Class 3 vs 6")
    ax.set_xlabel(f"{mode.upper()} 1")
    ax.set_ylabel(f"{mode.upper()} 2")
    ax.grid(True, alpha=0.25)
    handles = [
        plt.Line2D([0], [0], color=color_map[3], linewidth=2, label="class 3"),
        plt.Line2D([0], [0], color=color_map[6], linewidth=2, label="class 6"),
        plt.Line2D([0], [0], color="#000000", linewidth=2, linestyle="-", label="forward"),
        plt.Line2D([0], [0], color="#000000", linewidth=2, linestyle="--", label="retro"),
        plt.Line2D([0], [0], marker="o", linestyle="", color="#000000", label="final correct"),
        plt.Line2D([0], [0], marker="x", linestyle="", color="#000000", label="final incorrect"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_background_cloud(
    *,
    df: pd.DataFrame,
    forward_coords: Dict[str, np.ndarray],
    retro_coords: Dict[str, np.ndarray],
    mode: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 7.6))
    if mode == "pca":
        bg_sets = [
            (forward_coords["forward_s0"], "#9ecae1", "forward S0 cloud"),
            (forward_coords["forward_s1"], "#3182bd", "forward S1 cloud"),
            (retro_coords["retro_s0"], "#fcbba1", "retro S0 cloud"),
            (retro_coords["retro_s1"], "#cb181d", "retro S1 cloud"),
        ]
    else:
        bg_sets = [
            (forward_coords["forward_s0"], "#9ecae1", "forward S0 cloud"),
            (forward_coords["forward_s1"], "#3182bd", "forward S1 cloud"),
            (retro_coords["retro_s0"], "#fcbba1", "retro S0 cloud"),
            (retro_coords["retro_s1"], "#cb181d", "retro S1 cloud"),
        ]
    for arr, color, _ in bg_sets:
        ax.scatter(arr[:, 0], arr[:, 1], s=4, color=color, alpha=0.08)

    class_colors = _reaction_class_colors(df["reaction_class"].astype(int).tolist())
    x0 = f"s0_{mode}_x"
    y0 = f"s0_{mode}_y"
    x1 = f"s1_{mode}_x"
    y1 = f"s1_{mode}_y"
    line_style = {"forward": "-", "retro": "--"}
    for _, row in df.iterrows():
        color = class_colors[int(row["reaction_class"])]
        ax.plot([row[x0], row[x1]], [row[y0], row[y1]], color=color, linewidth=1.7, alpha=0.85, linestyle=line_style[row["direction"]])
        ax.scatter(row[x0], row[y0], s=20, color=color, alpha=0.90)
        ax.scatter(row[x1], row[y1], s=10, color=color, alpha=0.90)

    ax.set_title(f"Shared {mode.upper()} Space with Background Clouds")
    ax.set_xlabel(f"{mode.upper()} 1")
    ax.set_ylabel(f"{mode.upper()} 2")
    ax.grid(True, alpha=0.25)
    handles = [
        plt.Line2D([0], [0], color="#3182bd", marker="o", linestyle="", label="forward cloud"),
        plt.Line2D([0], [0], color="#cb181d", marker="o", linestyle="", label="retro cloud"),
        plt.Line2D([0], [0], color="#000000", linewidth=2, linestyle="-", label="forward arrows"),
        plt.Line2D([0], [0], color="#000000", linewidth=2, linestyle="--", label="retro arrows"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _summary_text(df: pd.DataFrame, *, perplexity: float) -> str:
    grouped = (
        df.groupby(["direction", "reaction_class"], as_index=False)
        .agg(
            num_samples=("sample_id", "count"),
            mean_pca_len=("s0_s1_pca_len", "mean"),
            mean_tsne_len=("s0_s1_tsne_len", "mean"),
            final_correct_rate=("final_correctness", "mean"),
        )
        .sort_values(["direction", "reaction_class"])
        .reset_index(drop=True)
    )
    rows = [
        [
            row["direction"],
            str(int(row["reaction_class"])),
            str(int(row["num_samples"])),
            f"{row['mean_pca_len']:.3f}",
            f"{row['mean_tsne_len']:.3f}",
            f"{row['final_correct_rate']:.3f}",
        ]
        for _, row in grouped.iterrows()
    ]
    return "\n".join(
        [
            "# Forward / Retro Shared-Space Summary",
            "",
            "- 同一个共享 PCA 空间里同时放入 `forward S0/S1` 和 `retro S0/S1`，然后按 `reaction_class` 上色、按方向区分线型。",
            f"- 同时也输出共享 `PCA(50) -> t-SNE(perplexity={float(perplexity):.1f})` 版本，用来检查非线性局部嵌入下是否还保留整体趋势。",
            "- 额外补了三组图：按方向分面、只看 class 3/6 的 focus 图、以及带全部点云背景的高亮箭头图。",
            "",
            markdown_table(["Direction", "Reaction Class", "N", "Mean |S0->S1| PCA", "Mean |S0->S1| t-SNE", "Final Correct"], rows),
        ]
    ) + "\n"


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    forward = torch.load(args.forward_cache, map_location="cpu")
    retro = torch.load(args.retro_cache, map_location="cpu")
    meta = _load_meta(args.stage_sample_path)
    retro_meta = meta[meta["direction"] == "retro"].copy()
    sampled_ids = _sample_ids(
        retro_meta,
        seed=int(args.seed),
        global_n=int(args.global_n),
        class3_n=int(args.class3_n),
        class6_n=int(args.class6_n),
        bucket3_n=int(args.bucket3_n),
    )

    all_states = np.concatenate(
        [
            forward["s0"].numpy(),
            forward["s1"].numpy(),
            retro["s0"].numpy(),
            retro["s1"].numpy(),
        ],
        axis=0,
    )
    pca_mean, pca_basis = _fit_pca(all_states, n_components=2)
    pca_coords = {
        "forward_s0": _project(forward["s0"].numpy(), pca_mean, pca_basis),
        "forward_s1": _project(forward["s1"].numpy(), pca_mean, pca_basis),
        "retro_s0": _project(retro["s0"].numpy(), pca_mean, pca_basis),
        "retro_s1": _project(retro["s1"].numpy(), pca_mean, pca_basis),
    }

    tsne_coords_all = _run_tsne(all_states, pca_dim=int(args.pca_dim), perplexity=float(args.perplexity), seed=int(args.seed))
    n = int(forward["s0"].shape[0])
    tsne_coords = {
        "forward_s0": tsne_coords_all[:n],
        "forward_s1": tsne_coords_all[n : 2 * n],
        "retro_s0": tsne_coords_all[2 * n : 3 * n],
        "retro_s1": tsne_coords_all[3 * n : 4 * n],
    }

    df = _build_dataframe(
        forward=forward,
        retro=retro,
        meta=meta,
        sampled_ids=sampled_ids,
        pca_coords=pca_coords,
        tsne_coords=tsne_coords,
    )
    df.to_csv(out_dir / "forward_retro_shared_coordinates.csv", index=False)
    _plot_shared(df, mode="pca", output_path=out_dir / "forward_retro_shared_pca_arrows.png")
    _plot_shared(df, mode="tsne", output_path=out_dir / "forward_retro_shared_tsne_arrows.png")
    _plot_split_by_direction(df, mode="pca", output_path=out_dir / "forward_retro_shared_pca_split.png")
    _plot_split_by_direction(df, mode="tsne", output_path=out_dir / "forward_retro_shared_tsne_split.png")
    _plot_class36_focus(df, mode="pca", output_path=out_dir / "forward_retro_shared_pca_class36.png")
    _plot_class36_focus(df, mode="tsne", output_path=out_dir / "forward_retro_shared_tsne_class36.png")
    _plot_background_cloud(
        df=df,
        forward_coords={"forward_s0": pca_coords["forward_s0"], "forward_s1": pca_coords["forward_s1"]},
        retro_coords={"retro_s0": pca_coords["retro_s0"], "retro_s1": pca_coords["retro_s1"]},
        mode="pca",
        output_path=out_dir / "forward_retro_shared_pca_background.png",
    )
    _plot_background_cloud(
        df=df,
        forward_coords={"forward_s0": tsne_coords["forward_s0"], "forward_s1": tsne_coords["forward_s1"]},
        retro_coords={"retro_s0": tsne_coords["retro_s0"], "retro_s1": tsne_coords["retro_s1"]},
        mode="tsne",
        output_path=out_dir / "forward_retro_shared_tsne_background.png",
    )
    (out_dir / "forward_retro_shared_summary.md").write_text(
        _summary_text(df, perplexity=float(args.perplexity)),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
