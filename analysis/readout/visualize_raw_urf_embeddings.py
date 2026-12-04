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


DEFAULT_DUMP = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_retro_test_0samples" / "hidden_dump.pt"
DEFAULT_OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_raw_urf_embedding_viz"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize pre-URF and raw post-URF pooled embeddings.")
    parser.add_argument("--dump-path", type=Path, default=DEFAULT_DUMP)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--global-n", type=int, default=24)
    parser.add_argument("--class3-n", type=int, default=12)
    parser.add_argument("--class6-n", type=int, default=12)
    parser.add_argument("--bucket3-n", type=int, default=20)
    parser.add_argument("--pca-dim", type=int, default=50)
    parser.add_argument("--perplexity", type=float, default=35.0)
    parser.add_argument("--skip-tsne", action="store_true")
    return parser.parse_args()


def _records_to_frame(records: List[Dict[str, object]]) -> pd.DataFrame:
    cols = [
        "sample_id",
        "reaction_class",
        "final_correctness",
        "bond_edit_count",
        "bond_edit_count_bucket",
        "formed_count",
        "broken_count",
        "changed_order_count",
    ]
    return pd.DataFrame([{key: rec.get(key) for key in cols} for rec in records])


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


def _fit_pca_coords(states: np.ndarray) -> tuple[np.ndarray, PCA]:
    pca = PCA(n_components=2, random_state=0)
    coords = pca.fit_transform(states).astype(np.float32)
    return coords, pca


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


def _coords_to_frame(meta: pd.DataFrame, coords: np.ndarray, *, coord_name: str) -> pd.DataFrame:
    n = len(meta)
    before = coords[:n]
    raw = coords[n:]
    rows = []
    for i, row in meta.reset_index(drop=True).iterrows():
        delta = raw[i] - before[i]
        rows.append(
            {
                "sample_id": int(row["sample_id"]),
                "reaction_class": int(row["reaction_class"]),
                "final_correctness": int(row["final_correctness"]),
                "bond_edit_count_bucket": str(row["bond_edit_count_bucket"]),
                f"before_{coord_name}_x": float(before[i, 0]),
                f"before_{coord_name}_y": float(before[i, 1]),
                f"raw_urf_{coord_name}_x": float(raw[i, 0]),
                f"raw_urf_{coord_name}_y": float(raw[i, 1]),
                f"raw_delta_{coord_name}_x": float(delta[0]),
                f"raw_delta_{coord_name}_y": float(delta[1]),
                f"raw_delta_{coord_name}_len": float(np.linalg.norm(delta)),
            }
        )
    return pd.DataFrame(rows)


def _plot_scatter(df: pd.DataFrame, *, coord_name: str, output_path: Path) -> None:
    class_colors = _reaction_class_colors(df["reaction_class"].astype(int).tolist())
    bx = f"before_{coord_name}_x"
    by = f"before_{coord_name}_y"
    rx = f"raw_urf_{coord_name}_x"
    ry = f"raw_urf_{coord_name}_y"

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True, sharey=True)
    for ax, stage, xcol, ycol in [
        (axes[0], "Before URF (raw S0)", bx, by),
        (axes[1], "Raw URF output (raw S1)", rx, ry),
    ]:
        for cls, color in class_colors.items():
            sub = df[df["reaction_class"] == cls]
            ax.scatter(sub[xcol], sub[ycol], s=8, color=color, alpha=0.48, linewidths=0, label=f"class {cls}")
        ax.set_title(stage)
        ax.set_xlabel(coord_name.upper() + " 1")
        ax.set_ylabel(coord_name.upper() + " 2")
        ax.grid(True, alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8, ncol=1, loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_arrows(df: pd.DataFrame, sampled_ids: List[int], *, coord_name: str, output_path: Path) -> None:
    sub = df.set_index("sample_id", drop=False).loc[sampled_ids].reset_index(drop=True)
    class_colors = _reaction_class_colors(sub["reaction_class"].astype(int).tolist())
    bx = f"before_{coord_name}_x"
    by = f"before_{coord_name}_y"
    rx = f"raw_urf_{coord_name}_x"
    ry = f"raw_urf_{coord_name}_y"

    fig, ax = plt.subplots(figsize=(9, 7.5))
    for _, row in sub.iterrows():
        color = class_colors[int(row["reaction_class"])]
        marker = "o" if int(row["final_correctness"]) == 1 else "x"
        ax.scatter(row[bx], row[by], s=28, color=color, marker=marker, alpha=0.85)
        ax.plot([row[bx], row[rx]], [row[by], row[ry]], color=color, linewidth=1.4, alpha=0.58)
        ax.scatter(row[rx], row[ry], s=12, color=color, alpha=0.75)

    handles = [plt.Line2D([0], [0], color=color, linewidth=2, label=f"class {cls}") for cls, color in class_colors.items()]
    handles.extend(
        [
            plt.Line2D([0], [0], marker="o", linestyle="", color="#000000", label="final correct"),
            plt.Line2D([0], [0], marker="x", linestyle="", color="#000000", label="final incorrect"),
        ]
    )
    ax.legend(handles=handles, frameon=False, fontsize=8, ncol=2, loc="best")
    ax.set_title(f"Retro Before URF -> Raw URF Output ({coord_name.upper()})")
    ax.set_xlabel(coord_name.upper() + " 1")
    ax.set_ylabel(coord_name.upper() + " 2")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _summary(df: pd.DataFrame, *, pca_var: np.ndarray, used_tsne: bool) -> str:
    grouped = (
        df.groupby("reaction_class", as_index=False)
        .agg(
            num_samples=("sample_id", "count"),
            final_correct_rate=("final_correctness", "mean"),
            mean_pca_move=("raw_delta_pca_len", "mean"),
            median_pca_move=("raw_delta_pca_len", "median"),
        )
        .sort_values("reaction_class")
        .reset_index(drop=True)
    )
    rows = [
        [
            str(int(row["reaction_class"])),
            str(int(row["num_samples"])),
            f"{row['final_correct_rate']:.3f}",
            f"{row['mean_pca_move']:.3f}",
            f"{row['median_pca_move']:.3f}",
        ]
        for _, row in grouped.iterrows()
    ]
    return "\n".join(
        [
            "# Raw URF Embedding Visualization Summary",
            "",
            "- Source: `hidden_dump.pt` `pooled_hidden[:, 0]` and `pooled_hidden[:, 1]`.",
            "- `before` is pre-URF / raw S0. `raw_urf` is raw post-URF / raw S1.",
            "- These vectors are not task-adapted; the task adapter is not applied in this view.",
            f"- PCA explained variance ratio: PC1 `{pca_var[0]:.4f}`, PC2 `{pca_var[1]:.4f}`.",
            f"- t-SNE generated: `{used_tsne}`.",
            "",
            markdown_table(["Reaction Class", "N", "Final Correct", "Mean PCA Move", "Median PCA Move"], rows),
        ]
    ) + "\n"


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    payload = torch.load(args.dump_path, map_location="cpu")

    pooled = payload["pooled_hidden"].float()
    if pooled.ndim != 3 or pooled.shape[1] < 2:
        raise RuntimeError(f"Expected pooled_hidden with shape [N, K+1, D], got {tuple(pooled.shape)}")

    meta = _records_to_frame(payload["records"]).sort_values("sample_id").reset_index(drop=True)
    before = pooled[:, 0].numpy()
    raw_urf = pooled[:, -1].numpy()
    states = np.concatenate([before, raw_urf], axis=0)

    pca_coords, pca = _fit_pca_coords(states)
    pca_df = _coords_to_frame(meta, pca_coords, coord_name="pca")
    pca_df.to_csv(out_dir / "retro_before_raw_urf_pca_coordinates.csv", index=False)

    sampled_ids = _sample_ids(
        meta,
        seed=int(args.seed),
        global_n=int(args.global_n),
        class3_n=int(args.class3_n),
        class6_n=int(args.class6_n),
        bucket3_n=int(args.bucket3_n),
    )
    _plot_scatter(pca_df, coord_name="pca", output_path=out_dir / "retro_before_raw_urf_pca_scatter.png")
    _plot_arrows(pca_df, sampled_ids, coord_name="pca", output_path=out_dir / "retro_before_raw_urf_pca_arrows.png")

    used_tsne = False
    if not bool(args.skip_tsne):
        tsne_coords = _run_tsne(
            states,
            pca_dim=int(args.pca_dim),
            perplexity=float(args.perplexity),
            seed=int(args.seed),
        )
        tsne_df = _coords_to_frame(meta, tsne_coords, coord_name="tsne")
        tsne_df.to_csv(out_dir / "retro_before_raw_urf_tsne_coordinates.csv", index=False)
        _plot_scatter(tsne_df, coord_name="tsne", output_path=out_dir / "retro_before_raw_urf_tsne_scatter.png")
        _plot_arrows(tsne_df, sampled_ids, coord_name="tsne", output_path=out_dir / "retro_before_raw_urf_tsne_arrows.png")
        used_tsne = True

    torch.save(
        {
            "source_dump": str(args.dump_path),
            "definition": {
                "before": "pooled_hidden[:, 0], pre-URF raw S0",
                "raw_urf": "pooled_hidden[:, -1], raw post-URF S1 before task adapter",
            },
            "sample_id": torch.tensor(meta["sample_id"].to_numpy(dtype=np.int64)),
            "before": pooled[:, 0].cpu(),
            "raw_urf": pooled[:, -1].cpu(),
            "delta_raw_urf": (pooled[:, -1] - pooled[:, 0]).cpu(),
        },
        out_dir / "retro_raw_urf_vectors.pt",
    )
    (out_dir / "retro_before_raw_urf_summary.md").write_text(
        _summary(pca_df, pca_var=pca.explained_variance_ratio_, used_tsne=used_tsne),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
