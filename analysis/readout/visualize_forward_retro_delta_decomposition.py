from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeClassifier
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import DEFAULT_OUTPUT_ROOT, ensure_dir, markdown_table  # noqa: E402


DELTA_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_delta_z_analysis"
FORWARD_LABEL_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_forward_test_0samples"
RETRO_LABEL_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_retro_test_0samples"
FULLTEST_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_fulltest"
OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_forward_retro_delta_decomposition_joint_viz"

OBJECTS = ["delta_z", "delta_z_parallel", "delta_z_perp"]
OBJECT_LABELS = {
    "delta_z": "Delta z",
    "delta_z_parallel": "Delta z parallel",
    "delta_z_perp": "Delta z perp",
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
    parser = argparse.ArgumentParser(description="Joint forward/retro visualization for delta decomposition objects.")
    parser.add_argument("--delta-dir", type=Path, default=DELTA_DIR)
    parser.add_argument("--forward-label-dir", type=Path, default=FORWARD_LABEL_DIR)
    parser.add_argument("--retro-label-dir", type=Path, default=RETRO_LABEL_DIR)
    parser.add_argument("--fulltest-dir", type=Path, default=FULLTEST_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--pca-dim", type=int, default=50)
    parser.add_argument("--perplexity", type=float, default=35.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pair-lines", type=int, default=350)
    parser.add_argument("--skip-tsne", action="store_true")
    return parser.parse_args()


def _vectors(payload: Dict[str, Any], direction: str) -> Dict[str, torch.Tensor]:
    data = payload[direction]
    delta = data["delta_z"].float().cpu()
    perp = data["delta_z_perp"].float().cpu()
    return {
        "delta_z": delta,
        "delta_z_parallel": delta - perp,
        "delta_z_perp": perp,
    }


def _load_meta(args: argparse.Namespace, direction: str, sample_ids: np.ndarray) -> pd.DataFrame:
    label_dir = args.forward_label_dir if direction == "forward" else args.retro_label_dir
    labels = pd.read_csv(label_dir / "labels.csv")
    correctness = pd.read_csv(args.fulltest_dir / f"{direction}_final_correctness_labels.csv")
    cols = [
        "sample_id",
        "reaction_class",
        "bond_edit_count",
        "bond_edit_count_bucket",
        "formed_count",
        "broken_count",
        "changed_order_count",
    ]
    meta = labels[cols].copy()
    meta = meta.drop(columns=["final_correctness"], errors="ignore")
    meta = meta.merge(correctness[["sample_id", "final_correctness"]], on="sample_id", how="left")
    meta["direction"] = direction
    meta = meta.set_index("sample_id", drop=False).loc[sample_ids.tolist()].reset_index(drop=True)
    return meta


def _run_pca2(x: np.ndarray, seed: int) -> np.ndarray:
    return PCA(n_components=2, random_state=int(seed)).fit_transform(x).astype(np.float32)


def _run_tsne2(x: np.ndarray, *, pca_dim: int, perplexity: float, seed: int) -> np.ndarray:
    pca_dim = int(min(max(2, pca_dim), x.shape[1], x.shape[0] - 1))
    reduced = PCA(n_components=pca_dim, random_state=int(seed)).fit_transform(x)
    tsne = TSNE(
        n_components=2,
        perplexity=float(min(perplexity, max(5.0, (x.shape[0] - 1) / 3))),
        random_state=int(seed),
        init="pca",
        learning_rate="auto",
        max_iter=1500,
    )
    return tsne.fit_transform(reduced).astype(np.float32)


def _coords_frame(
    *,
    object_name: str,
    coords: np.ndarray,
    forward_meta: pd.DataFrame,
    retro_meta: pd.DataFrame,
    method: str,
) -> pd.DataFrame:
    meta = pd.concat([forward_meta, retro_meta], ignore_index=True).copy()
    meta["object_name"] = object_name
    meta["object_label"] = OBJECT_LABELS[object_name]
    meta[f"{method}_1"] = coords[:, 0]
    meta[f"{method}_2"] = coords[:, 1]
    return meta


def _class_colors(values: Sequence[int]) -> Dict[int, str]:
    return {val: PALETTE[idx % len(PALETTE)] for idx, val in enumerate(sorted(set(int(x) for x in values)))}


def _direction_metric_suffix(metrics: pd.DataFrame, object_name: str) -> str:
    sub = metrics[(metrics["object_name"].eq(object_name)) & (metrics["label_col"].eq("direction"))]
    if sub.empty:
        return ""
    row = sub.iloc[0]
    return f"\nfull-dim dir F1={float(row['macro_f1']):.3f}, bal-acc={float(row['balanced_accuracy']):.3f}"


def _plot_direction_overlay(df: pd.DataFrame, metrics: pd.DataFrame, *, method: str, output_path: Path) -> None:
    colors = {"forward": "#1f77b4", "retro": "#d62728"}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharex=False, sharey=False)
    for ax, object_name in zip(axes, OBJECTS):
        sub = df[df["object_name"].eq(object_name)]
        for direction, color in colors.items():
            ss = sub[sub["direction"].eq(direction)]
            ax.scatter(ss[f"{method}_1"], ss[f"{method}_2"], s=8, color=color, alpha=0.42, linewidths=0, label=direction)
        ax.set_title(f"{OBJECT_LABELS[object_name]} ({method.upper()}){_direction_metric_suffix(metrics, object_name)}")
        ax.set_xlabel(f"{method.upper()} 1")
        ax.set_ylabel(f"{method.upper()} 2")
        ax.grid(True, alpha=0.25)
    axes[-1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_reaction_class_overlay(df: pd.DataFrame, *, method: str, output_path: Path) -> None:
    colors = _class_colors(df["reaction_class"].astype(int).tolist())
    markers = {"forward": "o", "retro": "x"}
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), sharex=False, sharey=False)
    for ax, object_name in zip(axes, OBJECTS):
        sub = df[df["object_name"].eq(object_name)]
        for cls, color in colors.items():
            for direction, marker in markers.items():
                ss = sub[sub["reaction_class"].astype(int).eq(cls) & sub["direction"].eq(direction)]
                ax.scatter(ss[f"{method}_1"], ss[f"{method}_2"], s=8, color=color, marker=marker, alpha=0.38, linewidths=0.5)
        ax.set_title(f"{OBJECT_LABELS[object_name]} ({method.upper()})")
        ax.set_xlabel(f"{method.upper()} 1")
        ax.set_ylabel(f"{method.upper()} 2")
        ax.grid(True, alpha=0.25)
    handles = [plt.Line2D([0], [0], color=color, marker="o", linestyle="", label=f"class {cls}") for cls, color in colors.items()]
    handles.extend(
        [
            plt.Line2D([0], [0], color="#000000", marker="o", linestyle="", label="forward"),
            plt.Line2D([0], [0], color="#000000", marker="x", linestyle="", label="retro"),
        ]
    )
    axes[-1].legend(handles=handles, frameon=False, fontsize=8, ncol=1, loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_paired_lines(df: pd.DataFrame, *, method: str, output_path: Path, seed: int, pair_lines: int) -> None:
    rng = np.random.default_rng(int(seed))
    colors = _class_colors(df["reaction_class"].astype(int).tolist())
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), sharex=False, sharey=False)
    for ax, object_name in zip(axes, OBJECTS):
        sub = df[df["object_name"].eq(object_name)].copy()
        fwd = sub[sub["direction"].eq("forward")].set_index("sample_id")
        ret = sub[sub["direction"].eq("retro")].set_index("sample_id")
        common = np.array(sorted(set(fwd.index).intersection(set(ret.index))), dtype=np.int64)
        if len(common) > int(pair_lines):
            common = np.sort(rng.choice(common, size=int(pair_lines), replace=False))
        for sid in common.tolist():
            fr = fwd.loc[sid]
            rr = ret.loc[sid]
            color = colors[int(fr["reaction_class"])]
            ax.plot(
                [fr[f"{method}_1"], rr[f"{method}_1"]],
                [fr[f"{method}_2"], rr[f"{method}_2"]],
                color=color,
                linewidth=0.55,
                alpha=0.28,
            )
        for direction, marker, color in [("forward", "o", "#1f77b4"), ("retro", "x", "#d62728")]:
            ss = sub[sub["direction"].eq(direction)]
            ax.scatter(ss[f"{method}_1"], ss[f"{method}_2"], s=6, color=color, marker=marker, alpha=0.18, linewidths=0.35, label=direction)
        ax.set_title(f"{OBJECT_LABELS[object_name]} paired F/R ({method.upper()})")
        ax.set_xlabel(f"{method.upper()} 1")
        ax.set_ylabel(f"{method.upper()} 2")
        ax.grid(True, alpha=0.25)
    axes[-1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _probe_metrics(x: np.ndarray, y_raw: np.ndarray, *, seed: int) -> Dict[str, float]:
    labels, y = np.unique(y_raw.astype(str), return_inverse=True)
    if len(labels) < 2:
        return {"accuracy": np.nan, "balanced_accuracy": np.nan, "macro_f1": np.nan, "weighted_f1": np.nan}
    counts = np.bincount(y)
    n_splits = int(min(5, counts.min()))
    if n_splits < 2:
        return {"accuracy": np.nan, "balanced_accuracy": np.nan, "macro_f1": np.nan, "weighted_f1": np.nan}
    pred = np.full_like(y, -1)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    for tr, te in skf.split(x, y):
        clf = Pipeline(
            [
                ("scale", StandardScaler()),
                ("ridge", RidgeClassifier(class_weight="balanced")),
            ]
        )
        clf.fit(x[tr], y[tr])
        pred[te] = clf.predict(x[te])
    keep = pred >= 0
    return {
        "accuracy": float(accuracy_score(y[keep], pred[keep])),
        "balanced_accuracy": float(balanced_accuracy_score(y[keep], pred[keep])),
        "macro_f1": float(f1_score(y[keep], pred[keep], average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y[keep], pred[keep], average="weighted", zero_division=0)),
    }


def _classification_metrics(
    vectors: Dict[str, Dict[str, torch.Tensor]],
    forward_meta: pd.DataFrame,
    retro_meta: pd.DataFrame,
    *,
    seed: int,
) -> pd.DataFrame:
    rows = []
    label_specs = [
        ("direction", "direction", pd.concat([forward_meta["direction"], retro_meta["direction"]], ignore_index=True).to_numpy()),
        ("reaction_class", "reaction class", pd.concat([forward_meta["reaction_class"], retro_meta["reaction_class"]], ignore_index=True).astype(str).to_numpy()),
        ("bond_edit_count_bucket", "bond-edit bucket", pd.concat([forward_meta["bond_edit_count_bucket"], retro_meta["bond_edit_count_bucket"]], ignore_index=True).astype(str).to_numpy()),
        ("final_correctness", "correctness", pd.concat([forward_meta["final_correctness"], retro_meta["final_correctness"]], ignore_index=True).astype(str).to_numpy()),
    ]
    for object_name in OBJECTS:
        x = torch.cat([vectors["forward"][object_name], vectors["retro"][object_name]], dim=0).numpy().astype(np.float64)
        for label_col, label_name, y in label_specs:
            metrics = _probe_metrics(x, y, seed=seed)
            rows.append(
                {
                    "object_name": object_name,
                    "object_label": OBJECT_LABELS[object_name],
                    "label_col": label_col,
                    "label_name": label_name,
                    "num_samples": int(x.shape[0]),
                    "num_classes": int(len(np.unique(y.astype(str)))),
                    "feature_dim": int(x.shape[1]),
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def _pair_distance_metrics(vectors: Dict[str, Dict[str, torch.Tensor]]) -> pd.DataFrame:
    rows = []
    for object_name in OBJECTS:
        fwd = vectors["forward"][object_name].float()
        ret = vectors["retro"][object_name].float()
        dist = (fwd - ret).norm(dim=1)
        f_norm = fwd.norm(dim=1)
        r_norm = ret.norm(dim=1)
        cos = F.cosine_similarity(fwd, ret, dim=1)
        rows.append(
            {
                "object_name": object_name,
                "object_label": OBJECT_LABELS[object_name],
                "num_pairs": int(fwd.shape[0]),
                "forward_norm_mean": float(f_norm.mean().item()),
                "retro_norm_mean": float(r_norm.mean().item()),
                "forward_retro_l2_mean": float(dist.mean().item()),
                "forward_retro_l2_median": float(dist.median().item()),
                "forward_retro_cos_mean": float(cos.mean().item()),
                "forward_retro_cos_median": float(cos.median().item()),
            }
        )
    return pd.DataFrame(rows)


def _summary(metrics: pd.DataFrame, pair_metrics: pd.DataFrame, *, used_tsne: bool, pca_dim: int, perplexity: float, pair_lines: int) -> str:
    metric_rows = []
    for _, row in metrics.sort_values(["label_col", "object_name"]).iterrows():
        metric_rows.append(
            [
                row["object_label"],
                row["label_name"],
                int(row["num_classes"]),
                f"{float(row['accuracy']):.4f}",
                f"{float(row['balanced_accuracy']):.4f}",
                f"{float(row['macro_f1']):.4f}",
            ]
        )
    pair_rows = []
    for _, row in pair_metrics.iterrows():
        pair_rows.append(
            [
                row["object_label"],
                f"{float(row['forward_norm_mean']):.4f}",
                f"{float(row['retro_norm_mean']):.4f}",
                f"{float(row['forward_retro_l2_mean']):.4f}",
                f"{float(row['forward_retro_cos_mean']):.4f}",
            ]
        )
    return "\n".join(
        [
            "# Joint Forward/Retro Delta Decomposition Visualization Summary",
            "",
            "- Coordinates are fit jointly on forward+retro vectors for each object, so forward/retro positions are comparable within the same object panel.",
            "- Objects: `delta_z`, `delta_z_parallel = delta_z - delta_z_perp`, and `delta_z_perp`.",
            f"- PCA: direct joint 2D PCA. t-SNE: joint PCA({int(pca_dim)}) -> t-SNE(perplexity={float(perplexity):.1f}). Generated: `{used_tsne}`.",
            f"- Paired-line plots connect the same `sample_id` across forward and retro for up to `{int(pair_lines)}` sampled pairs per object.",
            "- Probe metrics are computed on original full-dimensional 256-d vectors, not on 2D coordinates.",
            "",
            "## Full-Dimensional Probe Metrics",
            "",
            markdown_table(["object", "label", "classes", "accuracy", "balanced acc", "macro-F1"], metric_rows),
            "",
            "## Forward/Retro Pair Distances",
            "",
            markdown_table(["object", "forward norm", "retro norm", "F/R L2 mean", "F/R cosine mean"], pair_rows),
        ]
    ) + "\n"


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    payload = torch.load(args.delta_dir / "delta_z_vectors.pt", map_location="cpu")
    sample_ids = payload["forward"]["sample_id"].cpu().numpy().astype(np.int64)
    if not np.array_equal(sample_ids, payload["retro"]["sample_id"].cpu().numpy().astype(np.int64)):
        raise RuntimeError("forward/retro sample ids are not aligned")

    vectors = {"forward": _vectors(payload, "forward"), "retro": _vectors(payload, "retro")}
    forward_meta = _load_meta(args, "forward", sample_ids)
    retro_meta = _load_meta(args, "retro", sample_ids)

    metrics = _classification_metrics(vectors, forward_meta, retro_meta, seed=int(args.seed))
    pair_metrics = _pair_distance_metrics(vectors)
    metrics.to_csv(out_dir / "joint_forward_retro_full_dim_classification_metrics.csv", index=False)
    pair_metrics.to_csv(out_dir / "joint_forward_retro_pair_distance_metrics.csv", index=False)

    coord_parts: List[pd.DataFrame] = []
    for object_name in OBJECTS:
        x = torch.cat([vectors["forward"][object_name], vectors["retro"][object_name]], dim=0).numpy().astype(np.float32)
        pca_coords = _run_pca2(x, seed=int(args.seed))
        coord_parts.append(
            _coords_frame(
                object_name=object_name,
                coords=pca_coords,
                forward_meta=forward_meta,
                retro_meta=retro_meta,
                method="pca",
            )
        )

    pca_df = pd.concat(coord_parts, ignore_index=True)
    pca_df.to_csv(out_dir / "joint_forward_retro_delta_decomposition_pca_coordinates.csv", index=False)
    _plot_direction_overlay(pca_df, metrics, method="pca", output_path=out_dir / "joint_forward_retro_delta_decomposition_pca_direction.png")
    _plot_reaction_class_overlay(pca_df, method="pca", output_path=out_dir / "joint_forward_retro_delta_decomposition_pca_reaction_class.png")
    _plot_paired_lines(pca_df, method="pca", output_path=out_dir / "joint_forward_retro_delta_decomposition_pca_paired_lines.png", seed=int(args.seed), pair_lines=int(args.pair_lines))

    used_tsne = not bool(args.skip_tsne)
    if used_tsne:
        coord_parts = []
        for object_name in OBJECTS:
            x = torch.cat([vectors["forward"][object_name], vectors["retro"][object_name]], dim=0).numpy().astype(np.float32)
            tsne_coords = _run_tsne2(
                x,
                pca_dim=int(args.pca_dim),
                perplexity=float(args.perplexity),
                seed=int(args.seed),
            )
            coord_parts.append(
                _coords_frame(
                    object_name=object_name,
                    coords=tsne_coords,
                    forward_meta=forward_meta,
                    retro_meta=retro_meta,
                    method="tsne",
                )
            )
        tsne_df = pd.concat(coord_parts, ignore_index=True)
        tsne_df.to_csv(out_dir / "joint_forward_retro_delta_decomposition_tsne_coordinates.csv", index=False)
        _plot_direction_overlay(tsne_df, metrics, method="tsne", output_path=out_dir / "joint_forward_retro_delta_decomposition_tsne_direction.png")
        _plot_reaction_class_overlay(tsne_df, method="tsne", output_path=out_dir / "joint_forward_retro_delta_decomposition_tsne_reaction_class.png")
        _plot_paired_lines(tsne_df, method="tsne", output_path=out_dir / "joint_forward_retro_delta_decomposition_tsne_paired_lines.png", seed=int(args.seed), pair_lines=int(args.pair_lines))

    torch.save(
        {
            "source_delta_dir": str(args.delta_dir),
            "s0_source": str(payload["forward"].get("s0_source", "unknown")),
            "sample_id": torch.tensor(sample_ids, dtype=torch.long),
            "forward": {name: vectors["forward"][name] for name in OBJECTS},
            "retro": {name: vectors["retro"][name] for name in OBJECTS},
        },
        out_dir / "joint_forward_retro_delta_decomposition_vectors.pt",
    )
    (out_dir / "joint_forward_retro_delta_decomposition_summary.md").write_text(
        _summary(metrics, pair_metrics, used_tsne=used_tsne, pca_dim=int(args.pca_dim), perplexity=float(args.perplexity), pair_lines=int(args.pair_lines)),
        encoding="utf-8",
    )
    print(f"Saved joint forward/retro delta decomposition visualization to {out_dir}")


if __name__ == "__main__":
    main()
