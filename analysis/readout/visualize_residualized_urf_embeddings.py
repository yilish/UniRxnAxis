from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import DEFAULT_OUTPUT_ROOT, ensure_dir, markdown_table  # noqa: E402


RAW_DUMP = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_retro_test_0samples" / "hidden_dump.pt"
TASK_CACHE = (
    DEFAULT_OUTPUT_ROOT
    / "uspto50k_unified_vs_split_observation_window"
    / "cache"
    / "flow_nerf_baseline_epoch_1809_retro_test_objects.pt"
)
OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_residualized_embedding_viz"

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
    parser = argparse.ArgumentParser(description="Visualize URF embeddings after removing global/stage means.")
    parser.add_argument("--raw-dump", type=Path, default=RAW_DUMP)
    parser.add_argument("--task-cache", type=Path, default=TASK_CACHE)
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


def _class_colors(classes: Iterable[int]) -> Dict[int, str]:
    return {cls: PALETTE[idx % len(PALETTE)] for idx, cls in enumerate(sorted(set(int(x) for x in classes)))}


def _fit_pca(x: np.ndarray, n_components: int) -> Tuple[np.ndarray, np.ndarray]:
    pca = PCA(n_components=n_components, random_state=0)
    coords = pca.fit_transform(x).astype(np.float32)
    return coords, pca.explained_variance_ratio_.astype(np.float64)


def _run_tsne(x: np.ndarray, *, n_components: int, pca_dim: int, perplexity: float, seed: int) -> np.ndarray:
    pca_dim = int(min(max(n_components, pca_dim), x.shape[1], x.shape[0] - 1))
    reduced = PCA(n_components=pca_dim, random_state=seed).fit_transform(x)
    tsne = TSNE(
        n_components=n_components,
        perplexity=float(min(perplexity, max(5.0, (x.shape[0] - 1) / 3))),
        random_state=int(seed),
        init="pca",
        learning_rate="auto",
        max_iter=1500,
    )
    return tsne.fit_transform(reduced).astype(np.float32)


def _stage_coords_to_df(
    meta: pd.DataFrame,
    coords: np.ndarray,
    *,
    coord_name: str,
    start_prefix: str,
    end_prefix: str,
) -> pd.DataFrame:
    n = len(meta)
    start = coords[:n]
    end = coords[n:]
    rows = []
    for i, row in meta.iterrows():
        delta = end[i] - start[i]
        rec = {
            "sample_id": int(row["sample_id"]),
            "reaction_class": int(row["reaction_class"]),
            "final_correctness": int(row["final_correctness"]),
            "bond_edit_count_bucket": str(row["bond_edit_count_bucket"]),
        }
        for axis_idx, axis in enumerate(["x", "y", "z"][: start.shape[1]]):
            rec[f"{start_prefix}_{coord_name}_{axis}"] = float(start[i, axis_idx])
            rec[f"{end_prefix}_{coord_name}_{axis}"] = float(end[i, axis_idx])
            rec[f"delta_{coord_name}_{axis}"] = float(delta[axis_idx])
        rec[f"delta_{coord_name}_len"] = float(np.linalg.norm(delta))
        rows.append(rec)
    return pd.DataFrame(rows)


def _vector_coords_to_df(
    meta: pd.DataFrame,
    coords: np.ndarray,
    *,
    coord_name: str,
    prefix: str,
) -> pd.DataFrame:
    rows = []
    for i, row in meta.iterrows():
        rec = {
            "sample_id": int(row["sample_id"]),
            "reaction_class": int(row["reaction_class"]),
            "final_correctness": int(row["final_correctness"]),
            "bond_edit_count_bucket": str(row["bond_edit_count_bucket"]),
        }
        for axis_idx, axis in enumerate(["x", "y", "z"][: coords.shape[1]]):
            rec[f"{prefix}_{coord_name}_{axis}"] = float(coords[i, axis_idx])
        rec[f"{prefix}_{coord_name}_len"] = float(np.linalg.norm(coords[i]))
        rows.append(rec)
    return pd.DataFrame(rows)


def _plot_stage_arrows_2d(
    df: pd.DataFrame,
    sampled_ids: List[int],
    *,
    title: str,
    coord_name: str,
    start_prefix: str,
    end_prefix: str,
    output_path: Path,
) -> None:
    sampled = df.set_index("sample_id", drop=False).loc[sampled_ids].reset_index(drop=True)
    colors = _class_colors(sampled["reaction_class"].astype(int).tolist())
    sx, sy = f"{start_prefix}_{coord_name}_x", f"{start_prefix}_{coord_name}_y"
    ex, ey = f"{end_prefix}_{coord_name}_x", f"{end_prefix}_{coord_name}_y"

    fig, ax = plt.subplots(figsize=(9, 7.5))
    for _, row in sampled.iterrows():
        color = colors[int(row["reaction_class"])]
        marker = "o" if int(row["final_correctness"]) == 1 else "x"
        ax.scatter(row[sx], row[sy], s=28, marker=marker, color=color, alpha=0.85)
        ax.plot([row[sx], row[ex]], [row[sy], row[ey]], color=color, linewidth=1.4, alpha=0.58)
        ax.scatter(row[ex], row[ey], s=12, color=color, alpha=0.78)
    handles = [plt.Line2D([0], [0], color=color, linewidth=2, label=f"class {cls}") for cls, color in colors.items()]
    handles.extend(
        [
            plt.Line2D([0], [0], marker="o", linestyle="", color="#000000", label="final correct"),
            plt.Line2D([0], [0], marker="x", linestyle="", color="#000000", label="final incorrect"),
        ]
    )
    ax.legend(handles=handles, frameon=False, fontsize=8, ncol=2, loc="best")
    ax.set_title(title)
    ax.set_xlabel(coord_name.upper() + " 1")
    ax.set_ylabel(coord_name.upper() + " 2")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_vector_scatter_2d(
    df: pd.DataFrame,
    *,
    title: str,
    coord_name: str,
    prefix: str,
    output_path: Path,
) -> None:
    colors = _class_colors(df["reaction_class"].astype(int).tolist())
    xcol, ycol = f"{prefix}_{coord_name}_x", f"{prefix}_{coord_name}_y"
    fig, ax = plt.subplots(figsize=(8.5, 7))
    for cls, color in colors.items():
        sub = df[df["reaction_class"] == cls]
        ax.scatter(sub[xcol], sub[ycol], s=9, color=color, alpha=0.48, linewidths=0, label=f"class {cls}")
    ax.set_title(title)
    ax.set_xlabel(coord_name.upper() + " 1")
    ax.set_ylabel(coord_name.upper() + " 2")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_vector_scatter_3d(
    df: pd.DataFrame,
    *,
    title: str,
    coord_name: str,
    prefix: str,
    output_path: Path,
) -> None:
    colors = _class_colors(df["reaction_class"].astype(int).tolist())
    xcol, ycol, zcol = f"{prefix}_{coord_name}_x", f"{prefix}_{coord_name}_y", f"{prefix}_{coord_name}_z"
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")
    for cls, color in colors.items():
        sub = df[df["reaction_class"] == cls]
        ax.scatter(sub[xcol], sub[ycol], sub[zcol], s=8, color=color, alpha=0.45, linewidths=0, label=f"class {cls}")
    ax.set_title(title)
    ax.set_xlabel(coord_name.upper() + " 1")
    ax.set_ylabel(coord_name.upper() + " 2")
    ax.set_zlabel(coord_name.upper() + " 3")
    ax.view_init(elev=24, azim=-62)
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _vector_stats(x: torch.Tensor) -> Dict[str, float]:
    x = x.float()
    mean = x.mean(dim=0, keepdim=True)
    norm = x.norm(dim=1)
    cos = F.cosine_similarity(x, mean.expand_as(x), dim=1)
    return {
        "norm_mean": float(norm.mean().item()),
        "norm_std": float(norm.std().item()),
        "cos_to_mean_mean": float(cos.mean().item()),
        "cos_to_mean_std": float(cos.std().item()),
    }


def _class_centroid_table(df: pd.DataFrame, *, prefix: str, coord_name: str) -> List[List[str]]:
    cols = [f"{prefix}_{coord_name}_{axis}" for axis in ["x", "y"]]
    global_center = df[cols].to_numpy(dtype=np.float64).mean(axis=0, keepdims=True)
    rows = []
    for cls, sub in df.groupby("reaction_class"):
        center = sub[cols].to_numpy(dtype=np.float64).mean(axis=0, keepdims=True)
        dist = float(np.linalg.norm(center - global_center))
        rows.append([str(int(cls)), str(len(sub)), f"{dist:.4f}"])
    return rows


def _run_stage_view(
    *,
    name: str,
    meta: pd.DataFrame,
    start: torch.Tensor,
    end: torch.Tensor,
    start_prefix: str,
    end_prefix: str,
    out_dir: Path,
    sampled_ids: List[int],
    pca_dim: int,
    perplexity: float,
    seed: int,
    skip_tsne: bool,
) -> Tuple[pd.DataFrame, np.ndarray, bool]:
    start_centered = start - start.mean(dim=0, keepdim=True)
    end_centered = end - end.mean(dim=0, keepdim=True)
    states = torch.cat([start_centered, end_centered], dim=0).numpy()
    pca2, pca2_var = _fit_pca(states, 2)
    pca2_df = _stage_coords_to_df(meta, pca2, coord_name="pca2d", start_prefix=start_prefix, end_prefix=end_prefix)
    pca2_df.to_csv(out_dir / f"{name}_stage_centered_pca2d_coordinates.csv", index=False)
    _plot_stage_arrows_2d(
        pca2_df,
        sampled_ids,
        title=f"{name}: stage-centered start -> end (PCA)",
        coord_name="pca2d",
        start_prefix=start_prefix,
        end_prefix=end_prefix,
        output_path=out_dir / f"{name}_stage_centered_pca2d_arrows.png",
    )

    pca3, pca3_var = _fit_pca(states, 3)
    pca3_df = _stage_coords_to_df(meta, pca3, coord_name="pca3d", start_prefix=start_prefix, end_prefix=end_prefix)
    pca3_df.to_csv(out_dir / f"{name}_stage_centered_pca3d_coordinates.csv", index=False)

    used_tsne = False
    if not skip_tsne:
        tsne2 = _run_tsne(states, n_components=2, pca_dim=pca_dim, perplexity=perplexity, seed=seed)
        tsne2_df = _stage_coords_to_df(meta, tsne2, coord_name="tsne2d", start_prefix=start_prefix, end_prefix=end_prefix)
        tsne2_df.to_csv(out_dir / f"{name}_stage_centered_tsne2d_coordinates.csv", index=False)
        _plot_stage_arrows_2d(
            tsne2_df,
            sampled_ids,
            title=f"{name}: stage-centered start -> end (t-SNE)",
            coord_name="tsne2d",
            start_prefix=start_prefix,
            end_prefix=end_prefix,
            output_path=out_dir / f"{name}_stage_centered_tsne2d_arrows.png",
        )
        used_tsne = True

    return pca2_df, pca3_var, used_tsne


def _run_delta_view(
    *,
    name: str,
    meta: pd.DataFrame,
    delta: torch.Tensor,
    prefix: str,
    out_dir: Path,
    pca_dim: int,
    perplexity: float,
    seed: int,
    skip_tsne: bool,
) -> Tuple[pd.DataFrame, np.ndarray, bool, Dict[str, float]]:
    residual = delta - delta.mean(dim=0, keepdim=True)
    pca2, _ = _fit_pca(residual.numpy(), 2)
    pca2_df = _vector_coords_to_df(meta, pca2, coord_name="pca2d", prefix=prefix)
    pca2_df.to_csv(out_dir / f"{name}_delta_residual_pca2d_coordinates.csv", index=False)
    _plot_vector_scatter_2d(
        pca2_df,
        title=f"{name}: delta residual after subtracting global mean (PCA)",
        coord_name="pca2d",
        prefix=prefix,
        output_path=out_dir / f"{name}_delta_residual_pca2d_scatter.png",
    )
    pca3, pca3_var = _fit_pca(residual.numpy(), 3)
    pca3_df = _vector_coords_to_df(meta, pca3, coord_name="pca3d", prefix=prefix)
    pca3_df.to_csv(out_dir / f"{name}_delta_residual_pca3d_coordinates.csv", index=False)
    _plot_vector_scatter_3d(
        pca3_df,
        title=f"{name}: delta residual after subtracting global mean (3D PCA)",
        coord_name="pca3d",
        prefix=prefix,
        output_path=out_dir / f"{name}_delta_residual_pca3d_scatter.png",
    )

    used_tsne = False
    if not skip_tsne:
        tsne2 = _run_tsne(residual.numpy(), n_components=2, pca_dim=pca_dim, perplexity=perplexity, seed=seed)
        tsne2_df = _vector_coords_to_df(meta, tsne2, coord_name="tsne2d", prefix=prefix)
        tsne2_df.to_csv(out_dir / f"{name}_delta_residual_tsne2d_coordinates.csv", index=False)
        _plot_vector_scatter_2d(
            tsne2_df,
            title=f"{name}: delta residual after subtracting global mean (t-SNE)",
            coord_name="tsne2d",
            prefix=prefix,
            output_path=out_dir / f"{name}_delta_residual_tsne2d_scatter.png",
        )
        used_tsne = True

    return pca2_df, pca3_var, used_tsne, _vector_stats(delta)


def _summary_section(
    title: str,
    *,
    stage_pca3_var: np.ndarray,
    stage_tsne: bool,
    delta_pca3_var: np.ndarray,
    delta_tsne: bool,
    delta_stats: Dict[str, float],
    centroid_rows: List[List[str]],
) -> str:
    return "\n".join(
        [
            f"## {title}",
            "",
            f"- Original delta norm mean/std: `{delta_stats['norm_mean']:.4f}` / `{delta_stats['norm_std']:.4f}`.",
            f"- Original delta cosine-to-mean mean/std: `{delta_stats['cos_to_mean_mean']:.4f}` / `{delta_stats['cos_to_mean_std']:.4f}`.",
            f"- Stage-centered joint PCA3 EVR: `{stage_pca3_var[0]:.4f}`, `{stage_pca3_var[1]:.4f}`, `{stage_pca3_var[2]:.4f}`. t-SNE: `{stage_tsne}`.",
            f"- Delta-residual PCA3 EVR: `{delta_pca3_var[0]:.4f}`, `{delta_pca3_var[1]:.4f}`, `{delta_pca3_var[2]:.4f}`. t-SNE: `{delta_tsne}`.",
            "",
            "Class-centroid distance in delta-residual PCA2 space:",
            "",
            markdown_table(["Reaction Class", "N", "Centroid Distance"], centroid_rows),
        ]
    )


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    raw_payload = torch.load(args.raw_dump, map_location="cpu")
    task_payload = torch.load(args.task_cache, map_location="cpu")
    meta = _records_to_frame(raw_payload["records"])
    pooled = raw_payload["pooled_hidden"].float()

    task_sample_ids = task_payload["sample_id"].cpu().numpy().astype(np.int64)
    if not np.array_equal(task_sample_ids, meta["sample_id"].to_numpy(dtype=np.int64)):
        task_index = {int(sid): i for i, sid in enumerate(task_sample_ids.tolist())}
        order = [task_index[int(sid)] for sid in meta["sample_id"].tolist()]
        task_s0 = task_payload["s0"].float()[order]
        task_s1 = task_payload["s1"].float()[order]
    else:
        task_s0 = task_payload["s0"].float()
        task_s1 = task_payload["s1"].float()

    sampled_ids = _sample_ids(
        meta,
        seed=int(args.seed),
        global_n=int(args.global_n),
        class3_n=int(args.class3_n),
        class6_n=int(args.class6_n),
        bucket3_n=int(args.bucket3_n),
    )

    raw_start = pooled[:, 0]
    raw_end = pooled[:, -1]
    raw_delta = raw_end - raw_start
    task_delta = task_s1 - task_s0

    raw_stage_df, raw_stage_pca3_var, raw_stage_tsne = _run_stage_view(
        name="raw",
        meta=meta,
        start=raw_start,
        end=raw_end,
        start_prefix="before",
        end_prefix="raw_urf",
        out_dir=out_dir,
        sampled_ids=sampled_ids,
        pca_dim=int(args.pca_dim),
        perplexity=float(args.perplexity),
        seed=int(args.seed),
        skip_tsne=bool(args.skip_tsne),
    )
    raw_delta_df, raw_delta_pca3_var, raw_delta_tsne, raw_delta_stats = _run_delta_view(
        name="raw",
        meta=meta,
        delta=raw_delta,
        prefix="raw_delta_resid",
        out_dir=out_dir,
        pca_dim=int(args.pca_dim),
        perplexity=float(args.perplexity),
        seed=int(args.seed),
        skip_tsne=bool(args.skip_tsne),
    )

    task_stage_df, task_stage_pca3_var, task_stage_tsne = _run_stage_view(
        name="task_adapted",
        meta=meta,
        start=task_s0,
        end=task_s1,
        start_prefix="s0",
        end_prefix="s1",
        out_dir=out_dir,
        sampled_ids=sampled_ids,
        pca_dim=int(args.pca_dim),
        perplexity=float(args.perplexity),
        seed=int(args.seed),
        skip_tsne=bool(args.skip_tsne),
    )
    task_delta_df, task_delta_pca3_var, task_delta_tsne, task_delta_stats = _run_delta_view(
        name="task_adapted",
        meta=meta,
        delta=task_delta,
        prefix="task_delta_resid",
        out_dir=out_dir,
        pca_dim=int(args.pca_dim),
        perplexity=float(args.perplexity),
        seed=int(args.seed),
        skip_tsne=bool(args.skip_tsne),
    )

    torch.save(
        {
            "definition": {
                "stage_centered": "subtract each stage mean before fitting joint PCA/t-SNE",
                "delta_residual": "subtract global mean delta before PCA/t-SNE",
            },
            "sample_id": torch.tensor(meta["sample_id"].to_numpy(dtype=np.int64)),
            "raw_before_centered": (raw_start - raw_start.mean(dim=0, keepdim=True)).cpu(),
            "raw_urf_centered": (raw_end - raw_end.mean(dim=0, keepdim=True)).cpu(),
            "raw_delta_residual": (raw_delta - raw_delta.mean(dim=0, keepdim=True)).cpu(),
            "task_s0_centered": (task_s0 - task_s0.mean(dim=0, keepdim=True)).cpu(),
            "task_s1_centered": (task_s1 - task_s1.mean(dim=0, keepdim=True)).cpu(),
            "task_delta_residual": (task_delta - task_delta.mean(dim=0, keepdim=True)).cpu(),
        },
        out_dir / "retro_residualized_vectors.pt",
    )

    raw_centroid_rows = _class_centroid_table(raw_delta_df, prefix="raw_delta_resid", coord_name="pca2d")
    task_centroid_rows = _class_centroid_table(task_delta_df, prefix="task_delta_resid", coord_name="pca2d")
    lines = [
        "# Residualized URF Embedding Visualization Summary",
        "",
        "- Stage-centered view subtracts each stage mean first, then fits joint coordinates to the two centered stages.",
        "- Delta-residual view subtracts the global mean update first, then visualizes the remaining sample-specific update.",
        "- This is designed to remove the dominant endpoint translation seen in raw S0/S1 PCA.",
        "",
        _summary_section(
            "Raw URF",
            stage_pca3_var=raw_stage_pca3_var,
            stage_tsne=raw_stage_tsne,
            delta_pca3_var=raw_delta_pca3_var,
            delta_tsne=raw_delta_tsne,
            delta_stats=raw_delta_stats,
            centroid_rows=raw_centroid_rows,
        ),
        "",
        _summary_section(
            "Task-Adapted Supervised S0/S1",
            stage_pca3_var=task_stage_pca3_var,
            stage_tsne=task_stage_tsne,
            delta_pca3_var=task_delta_pca3_var,
            delta_tsne=task_delta_tsne,
            delta_stats=task_delta_stats,
            centroid_rows=task_centroid_rows,
        ),
    ]
    (out_dir / "retro_residualized_embedding_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
