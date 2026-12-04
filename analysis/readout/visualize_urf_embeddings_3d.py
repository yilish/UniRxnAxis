from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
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
OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_3d_embedding_viz"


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
    parser = argparse.ArgumentParser(description="3D visualization for raw URF and task-adapted S0/S1 embeddings.")
    parser.add_argument("--raw-dump", type=Path, default=RAW_DUMP)
    parser.add_argument("--task-cache", type=Path, default=TASK_CACHE)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--global-n", type=int, default=26)
    parser.add_argument("--class3-n", type=int, default=14)
    parser.add_argument("--class6-n", type=int, default=14)
    parser.add_argument("--bucket3-n", type=int, default=22)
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


def _fit_pca3(states: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    pca = PCA(n_components=3, random_state=0)
    coords = pca.fit_transform(states).astype(np.float32)
    return coords, pca.explained_variance_ratio_.astype(np.float64)


def _run_tsne3(states: np.ndarray, *, pca_dim: int, perplexity: float, seed: int) -> np.ndarray:
    pca_dim = int(min(max(3, pca_dim), states.shape[1], states.shape[0] - 1))
    reduced = PCA(n_components=pca_dim, random_state=seed).fit_transform(states)
    tsne = TSNE(
        n_components=3,
        perplexity=float(min(perplexity, max(5.0, (states.shape[0] - 1) / 3))),
        random_state=int(seed),
        init="pca",
        learning_rate="auto",
        max_iter=1500,
    )
    return tsne.fit_transform(reduced).astype(np.float32)


def _coords_to_df(
    meta: pd.DataFrame,
    coords: np.ndarray,
    *,
    coord_name: str,
    start_prefix: str,
    end_prefix: str,
    delta_prefix: str,
) -> pd.DataFrame:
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
                f"{start_prefix}_{coord_name}_x": float(start[i, 0]),
                f"{start_prefix}_{coord_name}_y": float(start[i, 1]),
                f"{start_prefix}_{coord_name}_z": float(start[i, 2]),
                f"{end_prefix}_{coord_name}_x": float(end[i, 0]),
                f"{end_prefix}_{coord_name}_y": float(end[i, 1]),
                f"{end_prefix}_{coord_name}_z": float(end[i, 2]),
                f"{delta_prefix}_{coord_name}_x": float(delta[0]),
                f"{delta_prefix}_{coord_name}_y": float(delta[1]),
                f"{delta_prefix}_{coord_name}_z": float(delta[2]),
                f"{delta_prefix}_{coord_name}_len": float(np.linalg.norm(delta)),
            }
        )
    return pd.DataFrame(rows)


def _set_axes_equal(ax: plt.Axes) -> None:
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()
    ranges = np.array([abs(x_limits[1] - x_limits[0]), abs(y_limits[1] - y_limits[0]), abs(z_limits[1] - z_limits[0])])
    centers = np.array([np.mean(x_limits), np.mean(y_limits), np.mean(z_limits)])
    radius = 0.5 * float(ranges.max())
    ax.set_xlim3d([centers[0] - radius, centers[0] + radius])
    ax.set_ylim3d([centers[1] - radius, centers[1] + radius])
    ax.set_zlim3d([centers[2] - radius, centers[2] + radius])


def _plot_3d_png(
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
    sx, sy, sz = (f"{start_prefix}_{coord_name}_{axis}" for axis in ["x", "y", "z"])
    ex, ey, ez = (f"{end_prefix}_{coord_name}_{axis}" for axis in ["x", "y", "z"])

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")
    for _, row in sampled.iterrows():
        color = colors[int(row["reaction_class"])]
        marker = "o" if int(row["final_correctness"]) == 1 else "x"
        ax.scatter(row[sx], row[sy], row[sz], s=32, color=color, marker=marker, alpha=0.88)
        ax.plot([row[sx], row[ex]], [row[sy], row[ey]], [row[sz], row[ez]], color=color, linewidth=1.3, alpha=0.58)
        ax.scatter(row[ex], row[ey], row[ez], s=14, color=color, alpha=0.78)
    ax.set_title(title)
    ax.set_xlabel(coord_name.upper() + " 1")
    ax.set_ylabel(coord_name.upper() + " 2")
    ax.set_zlabel(coord_name.upper() + " 3")
    ax.view_init(elev=24, azim=-62)
    _set_axes_equal(ax)
    handles = [plt.Line2D([0], [0], color=color, linewidth=2, label=f"class {cls}") for cls, color in colors.items()]
    handles.extend(
        [
            plt.Line2D([0], [0], marker="o", linestyle="", color="#000000", label="final correct"),
            plt.Line2D([0], [0], marker="x", linestyle="", color="#000000", label="final incorrect"),
        ]
    )
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_3d_html(
    df: pd.DataFrame,
    sampled_ids: List[int],
    *,
    title: str,
    coord_name: str,
    start_prefix: str,
    end_prefix: str,
    start_label: str,
    end_label: str,
    output_path: Path,
) -> None:
    sampled_set = set(int(x) for x in sampled_ids)
    sampled = df[df["sample_id"].isin(sampled_set)].copy()
    colors = _class_colors(df["reaction_class"].astype(int).tolist())
    sx, sy, sz = (f"{start_prefix}_{coord_name}_{axis}" for axis in ["x", "y", "z"])
    ex, ey, ez = (f"{end_prefix}_{coord_name}_{axis}" for axis in ["x", "y", "z"])

    traces = []
    for cls, color in colors.items():
        sub = df[df["reaction_class"] == cls]
        traces.append(
            go.Scatter3d(
                x=sub[sx],
                y=sub[sy],
                z=sub[sz],
                mode="markers",
                name=f"{start_label} class {cls}",
                marker={"size": 2.5, "color": color, "opacity": 0.34, "symbol": "x"},
                text=[f"sample {int(v)}" for v in sub["sample_id"]],
                hovertemplate="%{text}<br>class " + str(cls) + "<extra></extra>",
            )
        )
        traces.append(
            go.Scatter3d(
                x=sub[ex],
                y=sub[ey],
                z=sub[ez],
                mode="markers",
                name=f"{end_label} class {cls}",
                marker={"size": 2.5, "color": color, "opacity": 0.34, "symbol": "circle"},
                text=[f"sample {int(v)}" for v in sub["sample_id"]],
                hovertemplate="%{text}<br>class " + str(cls) + "<extra></extra>",
            )
        )
    for _, row in sampled.iterrows():
        color = colors[int(row["reaction_class"])]
        traces.append(
            go.Scatter3d(
                x=[row[sx], row[ex]],
                y=[row[sy], row[ey]],
                z=[row[sz], row[ez]],
                mode="lines",
                showlegend=False,
                line={"color": color, "width": 3},
                opacity=0.62,
                hoverinfo="skip",
            )
        )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=title,
        scene={
            "xaxis_title": coord_name.upper() + " 1",
            "yaxis_title": coord_name.upper() + " 2",
            "zaxis_title": coord_name.upper() + " 3",
            "aspectmode": "data",
        },
        legend={"itemsizing": "constant"},
        margin={"l": 0, "r": 0, "b": 0, "t": 46},
    )
    fig.write_html(str(output_path), include_plotlyjs="cdn")


def _run_space(
    *,
    name: str,
    meta: pd.DataFrame,
    start: np.ndarray,
    end: np.ndarray,
    start_prefix: str,
    end_prefix: str,
    delta_prefix: str,
    start_label: str,
    end_label: str,
    sampled_ids: List[int],
    out_dir: Path,
    pca_dim: int,
    perplexity: float,
    seed: int,
    skip_tsne: bool,
) -> Tuple[pd.DataFrame, np.ndarray, bool]:
    states = np.concatenate([start, end], axis=0)
    pca_coords, pca_var = _fit_pca3(states)
    pca_df = _coords_to_df(
        meta,
        pca_coords,
        coord_name="pca3d",
        start_prefix=start_prefix,
        end_prefix=end_prefix,
        delta_prefix=delta_prefix,
    )
    pca_df.to_csv(out_dir / f"{name}_pca3d_coordinates.csv", index=False)
    _plot_3d_png(
        pca_df,
        sampled_ids,
        title=f"Retro {start_label} -> {end_label} (3D PCA)",
        coord_name="pca3d",
        start_prefix=start_prefix,
        end_prefix=end_prefix,
        output_path=out_dir / f"{name}_pca3d_arrows.png",
    )
    _plot_3d_html(
        pca_df,
        sampled_ids,
        title=f"Retro {start_label} -> {end_label} (3D PCA)",
        coord_name="pca3d",
        start_prefix=start_prefix,
        end_prefix=end_prefix,
        start_label=start_label,
        end_label=end_label,
        output_path=out_dir / f"{name}_pca3d_interactive.html",
    )

    used_tsne = False
    if not skip_tsne:
        tsne_coords = _run_tsne3(states, pca_dim=pca_dim, perplexity=perplexity, seed=seed)
        tsne_df = _coords_to_df(
            meta,
            tsne_coords,
            coord_name="tsne3d",
            start_prefix=start_prefix,
            end_prefix=end_prefix,
            delta_prefix=delta_prefix,
        )
        tsne_df.to_csv(out_dir / f"{name}_tsne3d_coordinates.csv", index=False)
        _plot_3d_png(
            tsne_df,
            sampled_ids,
            title=f"Retro {start_label} -> {end_label} (3D t-SNE)",
            coord_name="tsne3d",
            start_prefix=start_prefix,
            end_prefix=end_prefix,
            output_path=out_dir / f"{name}_tsne3d_arrows.png",
        )
        _plot_3d_html(
            tsne_df,
            sampled_ids,
            title=f"Retro {start_label} -> {end_label} (3D t-SNE)",
            coord_name="tsne3d",
            start_prefix=start_prefix,
            end_prefix=end_prefix,
            start_label=start_label,
            end_label=end_label,
            output_path=out_dir / f"{name}_tsne3d_interactive.html",
        )
        used_tsne = True

    return pca_df, pca_var, used_tsne


def _summary_section(name: str, df: pd.DataFrame, *, delta_col: str, pca_var: np.ndarray, used_tsne: bool) -> str:
    grouped = (
        df.groupby("reaction_class", as_index=False)
        .agg(
            num_samples=("sample_id", "count"),
            final_correct_rate=("final_correctness", "mean"),
            mean_pca3d_move=(delta_col, "mean"),
            median_pca3d_move=(delta_col, "median"),
        )
        .sort_values("reaction_class")
        .reset_index(drop=True)
    )
    rows = [
        [
            str(int(row["reaction_class"])),
            str(int(row["num_samples"])),
            f"{row['final_correct_rate']:.3f}",
            f"{row['mean_pca3d_move']:.3f}",
            f"{row['median_pca3d_move']:.3f}",
        ]
        for _, row in grouped.iterrows()
    ]
    return "\n".join(
        [
            f"## {name}",
            "",
            f"- PCA explained variance ratio: PC1 `{pca_var[0]:.4f}`, PC2 `{pca_var[1]:.4f}`, PC3 `{pca_var[2]:.4f}`.",
            f"- t-SNE generated: `{used_tsne}`.",
            "",
            markdown_table(["Reaction Class", "N", "Final Correct", "Mean 3D PCA Move", "Median 3D PCA Move"], rows),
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

    raw_df, raw_pca_var, raw_tsne = _run_space(
        name="retro_raw_before_to_raw_urf",
        meta=meta,
        start=pooled[:, 0].numpy(),
        end=pooled[:, -1].numpy(),
        start_prefix="before",
        end_prefix="raw_urf",
        delta_prefix="raw_delta",
        start_label="Before URF raw S0",
        end_label="Raw URF S1",
        sampled_ids=sampled_ids,
        out_dir=out_dir,
        pca_dim=int(args.pca_dim),
        perplexity=float(args.perplexity),
        seed=int(args.seed),
        skip_tsne=bool(args.skip_tsne),
    )
    task_df, task_pca_var, task_tsne = _run_space(
        name="retro_task_adapted_s0_to_s1",
        meta=meta,
        start=task_s0.numpy(),
        end=task_s1.numpy(),
        start_prefix="s0",
        end_prefix="s1",
        delta_prefix="delta",
        start_label="Task-adapted S0",
        end_label="Task-adapted S1",
        sampled_ids=sampled_ids,
        out_dir=out_dir,
        pca_dim=int(args.pca_dim),
        perplexity=float(args.perplexity),
        seed=int(args.seed),
        skip_tsne=bool(args.skip_tsne),
    )

    torch.save(
        {
            "raw_definition": {
                "before": "raw hidden_dump pooled_hidden[:, 0], pre-URF",
                "raw_urf": "raw hidden_dump pooled_hidden[:, -1], post-URF before task adapter",
            },
            "task_adapted_definition": {
                "s0": "task-adapted endpoint latent from unified_vs_split cache, adapter(traj[0]) pooled",
                "s1": "task-adapted endpoint latent from unified_vs_split cache, adapter(traj[-1]) pooled",
            },
            "sample_id": torch.tensor(meta["sample_id"].to_numpy(dtype=np.int64)),
            "raw_before": pooled[:, 0].cpu(),
            "raw_urf": pooled[:, -1].cpu(),
            "task_s0": task_s0.cpu(),
            "task_s1": task_s1.cpu(),
        },
        out_dir / "retro_3d_embedding_vectors.pt",
    )

    lines = [
        "# 3D URF Embedding Visualization Summary",
        "",
        "- Raw view: `before = pooled_hidden[:, 0]`, `raw_urf = pooled_hidden[:, -1]`; task adapter is not applied.",
        "- Task-adapted endpoint view: `S0/S1` are the supervised endpoint-space latents from `compute_direction_delta_z_batch`, i.e. `adapter(traj[0])` and `adapter(traj[-1])` after pooling.",
        "- PCA and t-SNE are fit separately for the raw pair and the task-adapted pair, so coordinates are comparable within a pair, not across pairs.",
        "",
        _summary_section(
            "Raw Before URF -> Raw URF",
            raw_df,
            delta_col="raw_delta_pca3d_len",
            pca_var=raw_pca_var,
            used_tsne=raw_tsne,
        ),
        "",
        _summary_section(
            "Task-Adapted S0 -> S1",
            task_df,
            delta_col="delta_pca3d_len",
            pca_var=task_pca_var,
            used_tsne=task_tsne,
        ),
    ]
    (out_dir / "retro_3d_embedding_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
