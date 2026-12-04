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
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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
OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_delta_decomposition_space_viz"

OBJECTS = ["delta_z", "delta_z_parallel", "delta_z_perp"]
OBJECT_LABELS = {
    "delta_z": "Delta z",
    "delta_z_parallel": "Delta z parallel",
    "delta_z_perp": "Delta z perp",
}
LABEL_SPECS = {
    "reaction_class": ("reaction_class", "reaction class"),
    "bond_edit_count_bucket": ("bond_edit_count_bucket", "bond-edit bucket"),
    "final_correctness": ("final_correctness", "correctness"),
}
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
    parser = argparse.ArgumentParser(description="Visualize paper delta decomposition objects with PCA and t-SNE.")
    parser.add_argument("--cache-path", type=Path, default=RETRO_CACHE)
    parser.add_argument("--dump-path", type=Path, default=RETRO_DUMP)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--pca-dim", type=int, default=50)
    parser.add_argument("--perplexity", type=float, default=35.0)
    parser.add_argument("--seed", type=int, default=42)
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
    by_id = meta.set_index("sample_id", drop=False)
    return by_id.loc[sample_ids.tolist()].reset_index(drop=True)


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


def _coords_frame(meta: pd.DataFrame, coords_by_object: Dict[str, np.ndarray], *, method: str) -> pd.DataFrame:
    frames = []
    for object_name, coords in coords_by_object.items():
        df = meta.copy()
        df["object_name"] = object_name
        df["object_label"] = OBJECT_LABELS[object_name]
        df[f"{method}_1"] = coords[:, 0]
        df[f"{method}_2"] = coords[:, 1]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _classification_probe_metrics(x: np.ndarray, y: np.ndarray, *, seed: int) -> Dict[str, float]:
    labels, y_enc = np.unique(y, return_inverse=True)
    if len(labels) < 2:
        return {
            "accuracy": float("nan"),
            "balanced_accuracy": float("nan"),
            "macro_f1": float("nan"),
            "weighted_f1": float("nan"),
        }
    counts = np.bincount(y_enc)
    n_splits = int(min(5, counts.min()))
    if n_splits < 2:
        return {
            "accuracy": float("nan"),
            "balanced_accuracy": float("nan"),
            "macro_f1": float("nan"),
            "weighted_f1": float("nan"),
        }
    pred = np.full_like(y_enc, fill_value=-1)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    for train_idx, test_idx in skf.split(x, y_enc):
        clf = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "logreg",
                    LogisticRegression(max_iter=1000, class_weight="balanced", random_state=int(seed)),
                ),
            ]
        )
        clf.fit(x[train_idx], y_enc[train_idx])
        pred[test_idx] = clf.predict(x[test_idx])
    keep = pred >= 0
    if not keep.any():
        return {
            "accuracy": float("nan"),
            "balanced_accuracy": float("nan"),
            "macro_f1": float("nan"),
            "weighted_f1": float("nan"),
        }
    return {
        "accuracy": float(accuracy_score(y_enc[keep], pred[keep])),
        "balanced_accuracy": float(balanced_accuracy_score(y_enc[keep], pred[keep])),
        "macro_f1": float(f1_score(y_enc[keep], pred[keep], average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_enc[keep], pred[keep], average="weighted", zero_division=0)),
    }


def _full_dim_classification_metrics(
    payload: Dict[str, torch.Tensor],
    meta: pd.DataFrame,
    *,
    seed: int,
) -> pd.DataFrame:
    rows = []
    for object_name in OBJECTS:
        x = payload[object_name].float().cpu().numpy().astype(np.float64)
        for label_col, label_name in LABEL_SPECS.values():
            y_raw = meta[label_col].astype(str).to_numpy()
            keep = pd.Series(y_raw).ne("nan").to_numpy()
            xk = x[keep]
            yk = y_raw[keep]
            labels = np.unique(yk)
            metrics = _classification_probe_metrics(xk, yk, seed=seed)
            rows.append(
                {
                    "object_name": object_name,
                    "object_label": OBJECT_LABELS[object_name],
                    "label_col": label_col,
                    "label_name": label_name,
                    "num_samples": int(len(yk)),
                    "num_classes": int(len(labels)),
                    "feature_dim": int(x.shape[1]),
                    "probe": "5fold_logreg_full_dim",
                    "accuracy": metrics["accuracy"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "weighted_f1": metrics["weighted_f1"],
                }
            )
    return pd.DataFrame(rows)


def _metric_suffix(metrics_df: pd.DataFrame | None, *, object_name: str, label_col: str) -> str:
    if metrics_df is None or metrics_df.empty:
        return ""
    sub = metrics_df[
        metrics_df["object_name"].eq(object_name)
        & metrics_df["label_col"].eq(label_col)
    ]
    if sub.empty:
        return ""
    row = sub.iloc[0]
    f1 = float(row["macro_f1"])
    acc = float(row["balanced_accuracy"])
    f1_txt = "nan" if not np.isfinite(f1) else f"{f1:.3f}"
    acc_txt = "nan" if not np.isfinite(acc) else f"{acc:.3f}"
    return f"\nfull-dim macro-F1={f1_txt}, bal-acc={acc_txt}"


def _plot_by_reaction_class(df: pd.DataFrame, *, method: str, output_path: Path, metrics_df: pd.DataFrame | None = None) -> None:
    colors = _class_colors(df["reaction_class"].astype(int).tolist())
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharex=False, sharey=False)
    for ax, object_name in zip(axes, OBJECTS):
        sub = df[df["object_name"] == object_name]
        for cls, color in colors.items():
            cls_sub = sub[sub["reaction_class"].astype(int) == cls]
            ax.scatter(cls_sub[f"{method}_1"], cls_sub[f"{method}_2"], s=8, color=color, alpha=0.48, linewidths=0, label=f"class {cls}")
        ax.set_title(f"{OBJECT_LABELS[object_name]} ({method.upper()}){_metric_suffix(metrics_df, object_name=object_name, label_col='reaction_class')}")
        ax.set_xlabel(f"{method.upper()} 1")
        ax.set_ylabel(f"{method.upper()} 2")
        ax.grid(True, alpha=0.25)
    handles, labels = axes[-1].get_legend_handles_labels()
    axes[-1].legend(handles, labels, frameon=False, fontsize=8, ncol=1, loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_by_bond_bucket(df: pd.DataFrame, *, method: str, output_path: Path, metrics_df: pd.DataFrame | None = None) -> None:
    colors = _bucket_colors()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharex=False, sharey=False)
    for ax, object_name in zip(axes, OBJECTS):
        sub = df[df["object_name"] == object_name]
        for bucket in ["0", "1", "2", "3+"]:
            bucket_sub = sub[sub["bond_edit_count_bucket"].astype(str) == bucket]
            if bucket_sub.empty:
                continue
            ax.scatter(
                bucket_sub[f"{method}_1"],
                bucket_sub[f"{method}_2"],
                s=8,
                color=colors[bucket],
                alpha=0.48,
                linewidths=0,
                label=bucket,
            )
        ax.set_title(f"{OBJECT_LABELS[object_name]} ({method.upper()}){_metric_suffix(metrics_df, object_name=object_name, label_col='bond_edit_count_bucket')}")
        ax.set_xlabel(f"{method.upper()} 1")
        ax.set_ylabel(f"{method.upper()} 2")
        ax.grid(True, alpha=0.25)
    handles, labels = axes[-1].get_legend_handles_labels()
    axes[-1].legend(handles, labels, frameon=False, fontsize=8, ncol=1, loc="best", title="bond edits")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_by_correctness(df: pd.DataFrame, *, method: str, output_path: Path, metrics_df: pd.DataFrame | None = None) -> None:
    colors = {0: "#d62728", 1: "#2ca02c"}
    labels = {0: "incorrect", 1: "correct"}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharex=False, sharey=False)
    for ax, object_name in zip(axes, OBJECTS):
        sub = df[df["object_name"] == object_name]
        for correct in [0, 1]:
            corr_sub = sub[sub["final_correctness"].astype(int) == correct]
            if corr_sub.empty:
                continue
            ax.scatter(
                corr_sub[f"{method}_1"],
                corr_sub[f"{method}_2"],
                s=8,
                color=colors[correct],
                alpha=0.48,
                linewidths=0,
                label=labels[correct],
            )
        ax.set_title(f"{OBJECT_LABELS[object_name]} ({method.upper()}){_metric_suffix(metrics_df, object_name=object_name, label_col='final_correctness')}")
        ax.set_xlabel(f"{method.upper()} 1")
        ax.set_ylabel(f"{method.upper()} 2")
        ax.grid(True, alpha=0.25)
    handles, lab = axes[-1].get_legend_handles_labels()
    axes[-1].legend(handles, lab, frameon=False, fontsize=8, ncol=1, loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _object_stats(payload: Dict[str, torch.Tensor], pca_vars: Dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    dz = payload["delta_z"].float()
    parallel = payload["delta_z_parallel"].float()
    perp = payload["delta_z_perp"].float()
    for object_name, x in [("delta_z", dz), ("delta_z_parallel", parallel), ("delta_z_perp", perp)]:
        norm = x.norm(dim=1)
        mean = x.mean(dim=0, keepdim=True)
        cos_to_mean = F.cosine_similarity(x, mean.expand_as(x), dim=1)
        row = {
            "object_name": object_name,
            "norm_mean": float(norm.mean().item()),
            "norm_std": float(norm.std().item()),
            "cos_to_mean_mean": float(cos_to_mean.mean().item()),
            "cos_to_mean_std": float(cos_to_mean.std().item()),
            "pca_pc1": float(pca_vars[object_name][0]),
            "pca_pc2": float(pca_vars[object_name][1]),
        }
        rows.append(row)
    cos_parallel_perp = F.cosine_similarity(parallel, perp, dim=1)
    rows.append(
        {
            "object_name": "parallel_vs_perp_cos",
            "norm_mean": float(cos_parallel_perp.mean().item()),
            "norm_std": float(cos_parallel_perp.std().item()),
            "cos_to_mean_mean": float(cos_parallel_perp.quantile(0.05).item()),
            "cos_to_mean_std": float(cos_parallel_perp.quantile(0.95).item()),
            "pca_pc1": float("nan"),
            "pca_pc2": float("nan"),
        }
    )
    return pd.DataFrame(rows)


def _summary(stats_df: pd.DataFrame, metrics_df: pd.DataFrame, *, used_tsne: bool, pca_dim: int, perplexity: float) -> str:
    rows = []
    for _, row in stats_df.iterrows():
        if row["object_name"] == "parallel_vs_perp_cos":
            rows.append(
                [
                    "cos(parallel, perp)",
                    f"mean {row['norm_mean']:.4f}",
                    f"std {row['norm_std']:.4f}",
                    f"q05 {row['cos_to_mean_mean']:.4f}",
                    f"q95 {row['cos_to_mean_std']:.4f}",
                    "",
                    "",
                ]
            )
        else:
            rows.append(
                [
                    OBJECT_LABELS[str(row["object_name"])],
                    f"{row['norm_mean']:.4f}",
                    f"{row['norm_std']:.4f}",
                    f"{row['cos_to_mean_mean']:.4f}",
                    f"{row['cos_to_mean_std']:.4f}",
                    f"{row['pca_pc1']:.4f}",
                    f"{row['pca_pc2']:.4f}",
                ]
            )
    metric_rows = []
    if not metrics_df.empty:
        for _, row in metrics_df.sort_values(["label_col", "object_name"]).iterrows():
            metric_rows.append(
                [
                    str(row["object_label"]),
                    str(row["label_name"]),
                    int(row["num_classes"]),
                    int(row["feature_dim"]),
                    f"{float(row['accuracy']):.4f}",
                    f"{float(row['balanced_accuracy']):.4f}",
                    f"{float(row['macro_f1']):.4f}",
                    f"{float(row['weighted_f1']):.4f}",
                ]
            )
    return "\n".join(
        [
            "# Delta Decomposition Space Visualization Summary",
            "",
            "- Objects: `delta_z`, `delta_z_parallel`, `delta_z_perp` from the task-adapted endpoint-space cache.",
            "- Each object is embedded separately, so PCA/t-SNE coordinates are comparable within an object, not across objects.",
            f"- PCA: direct 2D PCA. t-SNE: PCA({int(pca_dim)}) -> t-SNE(perplexity={float(perplexity):.1f}). Generated: `{used_tsne}`.",
            "- Plot titles report full-dimensional 5-fold logistic probe metrics for the label used in that panel. These are computed on the original 256-d vectors, not on the 2D visualization coordinates.",
            "",
            markdown_table(
                ["Object", "Norm Mean", "Norm Std", "Cos To Mean Mean", "Cos To Mean Std / Quantile", "PCA PC1", "PCA PC2"],
                rows,
            ),
            "",
            "## Full-Dimensional Classification Metrics",
            "",
            markdown_table(["object", "label", "classes", "dim", "accuracy", "balanced acc", "macro-F1", "weighted-F1"], metric_rows),
        ]
    ) + "\n"


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    payload = torch.load(args.cache_path, map_location="cpu")
    dump = torch.load(args.dump_path, map_location="cpu")
    s0_source = str(payload.get("s0_source", "unknown"))
    sample_ids = payload["sample_id"].cpu().numpy().astype(np.int64)
    meta = _align_meta(_records_to_frame(dump["records"]), sample_ids)

    pca_coords: Dict[str, np.ndarray] = {}
    pca_vars: Dict[str, np.ndarray] = {}
    tsne_coords: Dict[str, np.ndarray] = {}
    for object_name in OBJECTS:
        x = payload[object_name].float().numpy()
        coords, var = _fit_pca2(x)
        pca_coords[object_name] = coords
        pca_vars[object_name] = var
        if not bool(args.skip_tsne):
            tsne_coords[object_name] = _run_tsne2(
                x,
                pca_dim=int(args.pca_dim),
                perplexity=float(args.perplexity),
                seed=int(args.seed),
            )

    full_dim_metrics = _full_dim_classification_metrics(payload, meta, seed=int(args.seed))
    full_dim_metrics.to_csv(out_dir / "retro_delta_decomposition_full_dim_classification_metrics.csv", index=False)
    legacy_2d_metrics = out_dir / "retro_delta_decomposition_2d_separation_metrics.csv"
    if legacy_2d_metrics.exists():
        legacy_2d_metrics.unlink()

    pca_df = _coords_frame(meta, pca_coords, method="pca")
    pca_df.to_csv(out_dir / "retro_delta_decomposition_pca_coordinates.csv", index=False)
    _plot_by_reaction_class(pca_df, method="pca", output_path=out_dir / "retro_delta_decomposition_pca_reaction_class.png", metrics_df=full_dim_metrics)
    _plot_by_bond_bucket(pca_df, method="pca", output_path=out_dir / "retro_delta_decomposition_pca_bond_edit.png", metrics_df=full_dim_metrics)
    _plot_by_correctness(pca_df, method="pca", output_path=out_dir / "retro_delta_decomposition_pca_correctness.png", metrics_df=full_dim_metrics)

    used_tsne = bool(tsne_coords)
    if used_tsne:
        tsne_df = _coords_frame(meta, tsne_coords, method="tsne")
        tsne_df.to_csv(out_dir / "retro_delta_decomposition_tsne_coordinates.csv", index=False)
        _plot_by_reaction_class(tsne_df, method="tsne", output_path=out_dir / "retro_delta_decomposition_tsne_reaction_class.png", metrics_df=full_dim_metrics)
        _plot_by_bond_bucket(tsne_df, method="tsne", output_path=out_dir / "retro_delta_decomposition_tsne_bond_edit.png", metrics_df=full_dim_metrics)
        _plot_by_correctness(tsne_df, method="tsne", output_path=out_dir / "retro_delta_decomposition_tsne_correctness.png", metrics_df=full_dim_metrics)

    stats_df = _object_stats(payload, pca_vars)
    stats_df.to_csv(out_dir / "retro_delta_decomposition_stats.csv", index=False)
    torch.save(
        {
            "source_cache": str(args.cache_path),
            "s0_source": s0_source,
            "definition": (
                "raw-anchor S0 to task-adapted endpoint S1 pooled delta decomposition"
                if s0_source == "raw_anchor"
                else "task-adapted endpoint-space pooled delta decomposition"
            ),
            "sample_id": torch.tensor(sample_ids, dtype=torch.long),
            **{name: payload[name].float().cpu() for name in OBJECTS},
        },
        out_dir / "retro_delta_decomposition_vectors.pt",
    )
    (out_dir / "retro_delta_decomposition_summary.md").write_text(
        _summary(stats_df, full_dim_metrics, used_tsne=used_tsne, pca_dim=int(args.pca_dim), perplexity=float(args.perplexity)),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
