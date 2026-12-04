from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import DEFAULT_OUTPUT_ROOT, ensure_dir  # noqa: E402


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_residual_space_viz"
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
FORWARD_LABELS = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_forward_test_0samples" / "labels.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize trusted USPTO forward/retro residual space with t-SNE.")
    parser.add_argument("--forward-cache", type=Path, default=FORWARD_CACHE)
    parser.add_argument("--retro-cache", type=Path, default=RETRO_CACHE)
    parser.add_argument("--labels-path", type=Path, default=FORWARD_LABELS)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--pca-dim", type=int, default=50)
    parser.add_argument("--perplexity", type=float, default=50.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _load_cache(path: Path) -> Dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu")
    required = {"sample_id", "delta_z_perp"}
    missing = required - set(payload.keys())
    if missing:
        raise KeyError(f"{path} missing keys: {sorted(missing)}")
    return payload


def _load_labels(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path).sort_values("sample_id").reset_index(drop=True)
    keep = ["sample_id", "reaction_class", "bond_edit_count_bucket", "bond_edit_count", "final_correctness"]
    cols = [c for c in keep if c in df.columns]
    return df[cols].copy()


def _prepare_frame(
    forward_payload: Dict[str, torch.Tensor],
    retro_payload: Dict[str, torch.Tensor],
    labels_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, np.ndarray]:
    f_ids = forward_payload["sample_id"].numpy().astype(np.int64)
    r_ids = retro_payload["sample_id"].numpy().astype(np.int64)
    if not np.array_equal(f_ids, r_ids):
        raise RuntimeError("forward/retro sample_id mismatch")
    if not np.array_equal(f_ids, labels_df["sample_id"].to_numpy(dtype=np.int64)):
        raise RuntimeError("label sample_id mismatch against cache")

    f_vec = forward_payload["delta_z_perp"].numpy().astype(np.float32)
    r_vec = retro_payload["delta_z_perp"].numpy().astype(np.float32)
    n = f_vec.shape[0]

    meta = labels_df.copy()
    f_df = meta.copy()
    f_df["direction"] = "forward"
    f_df["sample_index"] = np.arange(n, dtype=np.int64)

    r_df = meta.copy()
    r_df["direction"] = "retro"
    r_df["sample_index"] = np.arange(n, dtype=np.int64)

    frame = pd.concat([f_df, r_df], ignore_index=True)
    x = np.concatenate([f_vec, r_vec], axis=0)
    return frame, x


def _compute_tsne(x: np.ndarray, *, pca_dim: int, perplexity: float, seed: int) -> np.ndarray:
    pca_dim_eff = int(min(max(2, pca_dim), x.shape[1], x.shape[0] - 1))
    x_red = PCA(n_components=pca_dim_eff, random_state=seed).fit_transform(x)
    tsne = TSNE(
        n_components=2,
        perplexity=float(perplexity),
        random_state=int(seed),
        init="pca",
        learning_rate="auto",
        max_iter=1000,
        metric="euclidean",
        verbose=1,
    )
    return tsne.fit_transform(x_red).astype(np.float32)


def _palette_for_classes(classes: np.ndarray) -> Dict[int, tuple]:
    cmap = plt.get_cmap("tab10")
    uniq = [int(x) for x in sorted(np.unique(classes).tolist())]
    return {cls: cmap((idx % 10) / 9 if len(uniq) > 1 else 0.0) for idx, cls in enumerate(uniq)}


def _plot_direction(df: pd.DataFrame, plot_path: Path) -> None:
    colors = {"forward": "#1f77b4", "retro": "#d62728"}
    fig, ax = plt.subplots(figsize=(7, 6))
    for direction in ("forward", "retro"):
        sub = df[df["direction"] == direction]
        ax.scatter(
            sub["tsne_1"],
            sub["tsne_2"],
            s=8,
            alpha=0.45,
            c=colors[direction],
            label=direction,
            linewidths=0,
        )
    ax.set_title("Δz_perp t-SNE: forward vs retro")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_reaction_class(df: pd.DataFrame, plot_path: Path) -> None:
    palette = _palette_for_classes(df["reaction_class"].to_numpy())
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for ax, direction in zip(axes, ("forward", "retro")):
        sub = df[df["direction"] == direction]
        for cls in sorted(sub["reaction_class"].unique().tolist()):
            cls_int = int(cls)
            cls_sub = sub[sub["reaction_class"] == cls_int]
            ax.scatter(
                cls_sub["tsne_1"],
                cls_sub["tsne_2"],
                s=8,
                alpha=0.50,
                c=[palette[cls_int]],
                linewidths=0,
                label=str(cls_int),
            )
        ax.set_title(f"{direction} Δz_perp by reaction class")
        ax.set_xlabel("t-SNE 1")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("t-SNE 2")
    handles, labels = axes[1].get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    axes[1].legend(uniq.values(), uniq.keys(), frameon=False, fontsize=8, title="class")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_bond_bucket(df: pd.DataFrame, plot_path: Path) -> None:
    colors = {"0": "#9e9e9e", "1": "#2ca02c", "2": "#ff7f0e", "3+": "#9467bd"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for ax, direction in zip(axes, ("forward", "retro")):
        sub = df[df["direction"] == direction]
        for bucket in ["0", "1", "2", "3+"]:
            bucket_sub = sub[sub["bond_edit_count_bucket"].astype(str) == bucket]
            if len(bucket_sub) == 0:
                continue
            ax.scatter(
                bucket_sub["tsne_1"],
                bucket_sub["tsne_2"],
                s=8,
                alpha=0.50,
                c=colors[bucket],
                linewidths=0,
                label=bucket,
            )
        ax.set_title(f"{direction} Δz_perp by bond-edit bucket")
        ax.set_xlabel("t-SNE 1")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("t-SNE 2")
    handles, labels = axes[1].get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    axes[1].legend(uniq.values(), uniq.keys(), frameon=False, fontsize=8, title="bond edits")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _build_summary(df: pd.DataFrame, *, perplexity: float, pca_dim: int) -> str:
    n_total = int(len(df))
    n_per_dir = int((df["direction"] == "forward").sum())
    class_counts = df[df["direction"] == "forward"]["reaction_class"].value_counts().sort_index().to_dict()
    bond_counts = df[df["direction"] == "forward"]["bond_edit_count_bucket"].astype(str).value_counts().sort_index().to_dict()
    lines = [
        "# Residual Space Visualization Summary",
        "",
        "- 数据源：trusted original USPTO-50K test split unified `Δz_perp` cache。",
        "- 降维：`PCA -> t-SNE`。",
        f"- PCA dim: `{int(pca_dim)}`",
        f"- t-SNE perplexity: `{float(perplexity):.1f}`",
        f"- total points: `{n_total}` (`forward={n_per_dir}`, `retro={n_per_dir}`)",
        "",
        "## Label Balance",
        "",
        f"- reaction_class counts: `{class_counts}`",
        f"- bond_edit_count_bucket counts: `{bond_counts}`",
        "",
        "## Note",
        "",
        "- 这只是几何可视化，不是正式的 transport / alignment metric。更适合看 direction-level clustering、class islands、以及 forward/retro 是否明显共占同一区域。",
        "- 当前环境没有安装 `umap-learn`，所以这轮用 `t-SNE`；如果你要，我后面也可以再补一版 `UMAP`。",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)

    forward_payload = _load_cache(args.forward_cache)
    retro_payload = _load_cache(args.retro_cache)
    labels_df = _load_labels(args.labels_path)

    frame, x = _prepare_frame(forward_payload, retro_payload, labels_df)
    embed = _compute_tsne(x, pca_dim=int(args.pca_dim), perplexity=float(args.perplexity), seed=int(args.seed))
    frame["tsne_1"] = embed[:, 0]
    frame["tsne_2"] = embed[:, 1]

    frame.to_csv(out_dir / "residual_tsne_coordinates.csv", index=False)
    _plot_direction(frame, out_dir / "residual_tsne_direction.png")
    _plot_reaction_class(frame, out_dir / "residual_tsne_reaction_class.png")
    _plot_bond_bucket(frame, out_dir / "residual_tsne_bond_edit.png")
    _write = _build_summary(frame, perplexity=float(args.perplexity), pca_dim=int(args.pca_dim))
    (out_dir / "residual_tsne_summary.md").write_text(_write, encoding="utf-8")
    print(f"Saved residual t-SNE outputs to {out_dir}")


if __name__ == "__main__":
    main()
