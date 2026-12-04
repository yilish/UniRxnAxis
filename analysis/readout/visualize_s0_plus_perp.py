from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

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


RETRO_CACHE = (
    DEFAULT_OUTPUT_ROOT
    / "uspto50k_unified_vs_split_observation_window"
    / "cache"
    / "flow_nerf_baseline_epoch_1809_retro_test_objects.pt"
)
RETRO_DUMP = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_retro_test_0samples" / "hidden_dump.pt"
OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_s0_plus_perp_viz"

PALETTE = [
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize task-adapted S0 -> S0 + delta_z_perp.")
    parser.add_argument("--cache-path", type=Path, default=RETRO_CACHE)
    parser.add_argument("--dump-path", type=Path, default=RETRO_DUMP)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--global-n", type=int, default=28)
    parser.add_argument("--class3-n", type=int, default=16)
    parser.add_argument("--class6-n", type=int, default=16)
    parser.add_argument("--bucket3-n", type=int, default=24)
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
    return pd.DataFrame([{key: rec.get(key) for key in cols} for rec in records]).sort_values("sample_id").reset_index(drop=True)


def _align_meta(meta: pd.DataFrame, sample_ids: np.ndarray) -> pd.DataFrame:
    meta_ids = meta["sample_id"].to_numpy(dtype=np.int64)
    if np.array_equal(meta_ids, sample_ids):
        return meta.reset_index(drop=True)
    return meta.set_index("sample_id", drop=False).loc[sample_ids.tolist()].reset_index(drop=True)


def _sample_ids(meta: pd.DataFrame, *, seed: int, global_n: int, class3_n: int, class6_n: int, bucket3_n: int) -> List[int]:
    rng = np.random.default_rng(seed)
    chosen: set[int] = set()

    def _take(df: pd.DataFrame, n: int) -> None:
        if df.empty or n <= 0:
            return
        ids = df["sample_id"].to_numpy(dtype=np.int64)
        picked = rng.choice(ids, size=min(int(n), int(ids.shape[0])), replace=False)
        chosen.update(int(x) for x in picked.tolist())

    _take(meta, global_n)
    _take(meta[meta["reaction_class"] == 3].copy(), class3_n)
    _take(meta[meta["reaction_class"] == 6].copy(), class6_n)
    _take(meta[meta["bond_edit_count_bucket"].astype(str) == "3+"].copy(), bucket3_n)
    return sorted(chosen)


def _class_colors(values: Iterable[int]) -> Dict[int, str]:
    return {val: PALETTE[idx % len(PALETTE)] for idx, val in enumerate(sorted(set(int(x) for x in values)))}


def _bucket_colors() -> Dict[str, str]:
    return {"0": "#9e9e9e", "1": "#2ca02c", "2": "#ff7f0e", "3+": "#9467bd"}


def _fit_pca2(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    pca = PCA(n_components=2, random_state=0)
    coords = pca.fit_transform(x).astype(np.float32)
    return coords, pca.explained_variance_ratio_.astype(np.float64)


def _run_tsne2(x: np.ndarray, *, pca_dim: int, perplexity: float, seed: int) -> np.ndarray:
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


def _coords_to_df(meta: pd.DataFrame, coords: np.ndarray, *, method: str) -> pd.DataFrame:
    n = len(meta)
    start = coords[:n]
    end = coords[n:]
    rows = []
    for i, row in meta.iterrows():
        delta = end[i] - start[i]
        rows.append(
            {
                "sample_id": int(row["sample_id"]),
                "reaction_class": int(row["reaction_class"]),
                "final_correctness": int(row["final_correctness"]),
                "bond_edit_count_bucket": str(row["bond_edit_count_bucket"]),
                f"s0_{method}_x": float(start[i, 0]),
                f"s0_{method}_y": float(start[i, 1]),
                f"s0_plus_perp_{method}_x": float(end[i, 0]),
                f"s0_plus_perp_{method}_y": float(end[i, 1]),
                f"perp_step_{method}_x": float(delta[0]),
                f"perp_step_{method}_y": float(delta[1]),
                f"perp_step_{method}_len": float(np.linalg.norm(delta)),
            }
        )
    return pd.DataFrame(rows)


def _plot_arrows(
    df: pd.DataFrame,
    sampled_ids: List[int],
    *,
    method: str,
    title: str,
    color_by: str,
    output_path: Path,
) -> None:
    sampled = df.set_index("sample_id", drop=False).loc[sampled_ids].reset_index(drop=True)
    sx, sy = f"s0_{method}_x", f"s0_{method}_y"
    ex, ey = f"s0_plus_perp_{method}_x", f"s0_plus_perp_{method}_y"
    fig, ax = plt.subplots(figsize=(9, 7.5))

    if color_by == "bond":
        colors = _bucket_colors()
        labels = ["0", "1", "2", "3+"]
        get_key = lambda row: str(row["bond_edit_count_bucket"])
        label_prefix = "bond "
    else:
        colors = _class_colors(sampled["reaction_class"].astype(int).tolist())
        labels = sorted(colors)
        get_key = lambda row: int(row["reaction_class"])
        label_prefix = "class "

    for _, row in sampled.iterrows():
        key = get_key(row)
        color = colors.get(key, "#7f7f7f")
        marker = "o" if int(row["final_correctness"]) == 1 else "x"
        ax.scatter(row[sx], row[sy], s=28, color=color, marker=marker, alpha=0.86)
        ax.plot([row[sx], row[ex]], [row[sy], row[ey]], color=color, linewidth=1.5, alpha=0.62)
        ax.scatter(row[ex], row[ey], s=12, color=color, alpha=0.78)

    handles = [
        plt.Line2D([0], [0], color=colors[key], linewidth=2, label=f"{label_prefix}{key}")
        for key in labels
        if key in colors
    ]
    handles.extend(
        [
            plt.Line2D([0], [0], marker="o", linestyle="", color="#000000", label="final correct"),
            plt.Line2D([0], [0], marker="x", linestyle="", color="#000000", label="final incorrect"),
        ]
    )
    ax.legend(handles=handles, frameon=False, fontsize=8, ncol=2, loc="best")
    ax.set_title(title)
    ax.set_xlabel(method.upper() + " 1")
    ax.set_ylabel(method.upper() + " 2")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_endpoint_clouds(df: pd.DataFrame, *, method: str, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True, sharey=True)
    colors = _class_colors(df["reaction_class"].astype(int).tolist())
    for ax, prefix, title in [
        (axes[0], "s0", "S0"),
        (axes[1], "s0_plus_perp", "S0 + Delta z perp"),
    ]:
        xcol, ycol = f"{prefix}_{method}_x", f"{prefix}_{method}_y"
        for cls, color in colors.items():
            sub = df[df["reaction_class"].astype(int) == cls]
            ax.scatter(sub[xcol], sub[ycol], s=8, color=color, alpha=0.45, linewidths=0, label=f"class {cls}")
        ax.set_title(f"{title} ({method.upper()})")
        ax.set_xlabel(method.upper() + " 1")
        ax.set_ylabel(method.upper() + " 2")
        ax.grid(True, alpha=0.25)
    handles, labels = axes[-1].get_legend_handles_labels()
    axes[-1].legend(handles, labels, frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _summary(df: pd.DataFrame, *, pca_var: np.ndarray, used_tsne: bool, perp_norm: torch.Tensor, s0_norm: torch.Tensor) -> str:
    grouped = (
        df.groupby("reaction_class", as_index=False)
        .agg(
            num_samples=("sample_id", "count"),
            final_correct_rate=("final_correctness", "mean"),
            mean_pca_move=("perp_step_pca_len", "mean"),
            median_pca_move=("perp_step_pca_len", "median"),
        )
        .sort_values("reaction_class")
    )
    rows = [
        [
            str(int(row["reaction_class"])),
            str(int(row["num_samples"])),
            f"{row['final_correct_rate']:.3f}",
            f"{row['mean_pca_move']:.4f}",
            f"{row['median_pca_move']:.4f}",
        ]
        for _, row in grouped.iterrows()
    ]
    return "\n".join(
        [
            "# S0 Plus Delta z Perp Visualization Summary",
            "",
            "- Definition: `start = S0`, `end = S0 + delta_z_perp` in task-adapted endpoint space.",
            "- This is residual-only motion from S0, not the paper's `Smid = S0 + delta_z_parallel`.",
            f"- Mean `||S0||`: `{float(s0_norm.mean()):.4f}`.",
            f"- Mean/std `||delta_z_perp||`: `{float(perp_norm.mean()):.4f}` / `{float(perp_norm.std()):.4f}`.",
            f"- PCA explained variance ratio for joint `[S0; S0+perp]`: PC1 `{pca_var[0]:.4f}`, PC2 `{pca_var[1]:.4f}`.",
            f"- t-SNE generated: `{used_tsne}`.",
            "",
            markdown_table(["Reaction Class", "N", "Final Correct", "Mean PCA Move", "Median PCA Move"], rows),
        ]
    ) + "\n"


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    payload = torch.load(args.cache_path, map_location="cpu")
    dump = torch.load(args.dump_path, map_location="cpu")
    sample_ids = payload["sample_id"].cpu().numpy().astype(np.int64)
    meta = _align_meta(_records_to_frame(dump["records"]), sample_ids)

    s0 = payload["s0"].float()
    perp = payload["delta_z_perp"].float()
    s0_plus_perp = s0 + perp
    states = torch.cat([s0, s0_plus_perp], dim=0).numpy()

    sampled_ids = _sample_ids(
        meta,
        seed=int(args.seed),
        global_n=int(args.global_n),
        class3_n=int(args.class3_n),
        class6_n=int(args.class6_n),
        bucket3_n=int(args.bucket3_n),
    )

    pca_coords, pca_var = _fit_pca2(states)
    pca_df = _coords_to_df(meta, pca_coords, method="pca")
    pca_df.to_csv(out_dir / "retro_s0_plus_perp_pca_coordinates.csv", index=False)
    _plot_endpoint_clouds(pca_df, method="pca", output_path=out_dir / "retro_s0_plus_perp_pca_clouds.png")
    _plot_arrows(
        pca_df,
        sampled_ids,
        method="pca",
        title="Retro S0 -> S0 + Delta z perp (PCA, by reaction class)",
        color_by="class",
        output_path=out_dir / "retro_s0_plus_perp_pca_arrows_reaction_class.png",
    )
    _plot_arrows(
        pca_df,
        sampled_ids,
        method="pca",
        title="Retro S0 -> S0 + Delta z perp (PCA, by bond edits)",
        color_by="bond",
        output_path=out_dir / "retro_s0_plus_perp_pca_arrows_bond_edit.png",
    )

    used_tsne = False
    if not bool(args.skip_tsne):
        tsne_coords = _run_tsne2(
            states,
            pca_dim=int(args.pca_dim),
            perplexity=float(args.perplexity),
            seed=int(args.seed),
        )
        tsne_df = _coords_to_df(meta, tsne_coords, method="tsne")
        tsne_df.to_csv(out_dir / "retro_s0_plus_perp_tsne_coordinates.csv", index=False)
        _plot_endpoint_clouds(tsne_df, method="tsne", output_path=out_dir / "retro_s0_plus_perp_tsne_clouds.png")
        _plot_arrows(
            tsne_df,
            sampled_ids,
            method="tsne",
            title="Retro S0 -> S0 + Delta z perp (t-SNE, by reaction class)",
            color_by="class",
            output_path=out_dir / "retro_s0_plus_perp_tsne_arrows_reaction_class.png",
        )
        _plot_arrows(
            tsne_df,
            sampled_ids,
            method="tsne",
            title="Retro S0 -> S0 + Delta z perp (t-SNE, by bond edits)",
            color_by="bond",
            output_path=out_dir / "retro_s0_plus_perp_tsne_arrows_bond_edit.png",
        )
        used_tsne = True

    torch.save(
        {
            "source_cache": str(args.cache_path),
            "definition": "task-adapted endpoint-space S0 -> S0 + delta_z_perp",
            "sample_id": torch.tensor(sample_ids, dtype=torch.long),
            "s0": s0.cpu(),
            "delta_z_perp": perp.cpu(),
            "s0_plus_perp": s0_plus_perp.cpu(),
        },
        out_dir / "retro_s0_plus_perp_vectors.pt",
    )
    (out_dir / "retro_s0_plus_perp_summary.md").write_text(
        _summary(
            pca_df,
            pca_var=pca_var,
            used_tsne=used_tsne,
            perp_norm=perp.norm(dim=1),
            s0_norm=s0.norm(dim=1),
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
