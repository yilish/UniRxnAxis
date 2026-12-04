from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import silhouette_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_H5_ROOT,
    DEFAULT_OUTPUT_ROOT,
    bond_edit_count_bucket,
    ensure_dir,
    load_h5_dataset,
    load_model,
    markdown_table,
)
from analysis.readout.eval_parallel_vs_residual import _move_batch_to_device  # noqa: E402
from analysis.readout.selective_ablation import _extract_direction_state, _masked_pool  # noqa: E402


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_family_program_centroid_audit"
INTERMEDIATE_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_intermediate_state_decode"
NODE_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_node_residual_audit"
OBJECT_NAMES = ("s0", "s1", "delta_z", "delta_z_parallel", "delta_z_perp", "smid")
LABEL_TYPES = ("reaction_class", "bond_edit_count_bucket", "reaction_class_bond_edit_count_bucket")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Family/program centroid audit on trusted USPTO-50K H5.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--intermediate-dir", type=Path, default=INTERMEDIATE_DIR)
    parser.add_argument("--node-dir", type=Path, default=NODE_DIR)
    parser.add_argument("--directions", type=str, default="retro")
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--min-train-count", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument(
        "--s0-source",
        choices=["adapted", "raw_anchor"],
        default="raw_anchor",
        help="S0 definition for family/program object cache.",
    )
    return parser.parse_args()


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _normalize_rows_np(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.clip(norm, 1e-8, None)


def _safe_corr(x: Sequence[float], y: Sequence[float], method: str) -> tuple[float, float]:
    from scipy.stats import pearsonr, spearmanr

    a = pd.to_numeric(pd.Series(x), errors="coerce")
    b = pd.to_numeric(pd.Series(y), errors="coerce")
    mask = np.isfinite(a.to_numpy()) & np.isfinite(b.to_numpy())
    if int(mask.sum()) < 3:
        return float("nan"), float("nan")
    av = a.to_numpy()[mask]
    bv = b.to_numpy()[mask]
    if float(np.nanstd(av)) <= 0.0 or float(np.nanstd(bv)) <= 0.0:
        return float("nan"), float("nan")
    if method == "pearson":
        r, p = pearsonr(av, bv)
    elif method == "spearman":
        r, p = spearmanr(av, bv)
    else:
        raise ValueError(method)
    return float(r), float(p)


def _extract_labels(split: str, h5_root: Path) -> pd.DataFrame:
    path = h5_root / f"unirxnflow_50k_{split}.h5"
    with h5py.File(path, "r") as f:
        rxn_type = np.asarray(f["rxn_type"][...], dtype=np.int64)
        delta = f["delta_B"] if "delta_B" in f else None
        counts: List[int] = []
        chunk = 512
        for start in range(0, len(rxn_type), chunk):
            stop = min(start + chunk, len(rxn_type))
            if delta is not None:
                arr = np.asarray(delta[start:stop], dtype=np.int16)
            else:
                arr = np.asarray(f["tgt_bond"][start:stop], dtype=np.int16) - np.asarray(
                    f["src_bond"][start:stop], dtype=np.int16
                )
            tri = np.triu(arr, k=1)
            counts.extend(np.count_nonzero(tri, axis=(1, 2)).astype(int).tolist())

    bucket = [str(bond_edit_count_bucket(int(x))) for x in counts]
    cls = [str(int(x)) for x in rxn_type.tolist()]
    return pd.DataFrame(
        {
            "sample_id": np.arange(len(rxn_type), dtype=np.int64),
            "split": split,
            "reaction_class": cls,
            "bond_edit_count": counts,
            "bond_edit_count_bucket": bucket,
            "reaction_class_bond_edit_count_bucket": [f"{c}|{b}" for c, b in zip(cls, bucket)],
        }
    )


@torch.no_grad()
def _extract_object_cache(
    *,
    model: torch.nn.Module,
    split: str,
    direction: str,
    h5_root: Path,
    out_dir: Path,
    batch_size: int,
    device: torch.device,
    rebuild_cache: bool,
    s0_source: str,
) -> Dict[str, Any]:
    cache_path = out_dir / "cache" / f"{split}_{direction}_{s0_source}_objects.pt"
    if cache_path.exists() and not rebuild_cache:
        return torch.load(cache_path, map_location="cpu")

    dataset = load_h5_dataset(split, h5_root)
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    chunks: Dict[str, List[torch.Tensor]] = {name: [] for name in OBJECT_NAMES}
    sample_ids: List[int] = []
    offset = 0
    for batch_cpu in loader:
        batch = _move_batch_to_device(batch_cpu, device)
        state = _extract_direction_state(model, batch, direction=direction, s0_source=s0_source)
        s0 = _masked_pool(state["s0_bld"], state["flow_mask_bld"]).detach().cpu().float()
        s1 = _masked_pool(state["s1_bld"], state["flow_mask_bld"]).detach().cpu().float()
        parallel = _masked_pool(state["delta_parallel_bld"], state["flow_mask_bld"]).detach().cpu().float()
        perp = _masked_pool(state["delta_perp_bld"], state["flow_mask_bld"]).detach().cpu().float()
        bsz = int(s0.shape[0])
        sample_ids.extend(range(offset, offset + bsz))
        offset += bsz
        chunks["s0"].append(s0)
        chunks["s1"].append(s1)
        chunks["delta_z"].append(s1 - s0)
        chunks["delta_z_parallel"].append(parallel)
        chunks["delta_z_perp"].append(perp)
        chunks["smid"].append(s0 + parallel)

    payload = {
        "split": split,
        "direction": direction,
        "s0_source": str(s0_source),
        "sample_id": torch.as_tensor(sample_ids, dtype=torch.long),
        "objects": {name: torch.cat(parts, dim=0).to(torch.float16) for name, parts in chunks.items()},
    }
    ensure_dir(cache_path.parent)
    torch.save(payload, cache_path)
    return payload


def _centroid_eval_for_object(
    *,
    train_x: np.ndarray,
    test_x: np.ndarray,
    train_labels: pd.Series,
    test_labels: pd.Series,
    min_train_count: int,
) -> tuple[pd.DataFrame, Dict[str, float]]:
    train_labels = train_labels.astype(str)
    test_labels = test_labels.astype(str)
    vc = train_labels.value_counts()
    groups = [label for label, n in vc.items() if int(n) >= int(min_train_count)]
    groups = sorted(groups)
    valid_test = test_labels.isin(groups).to_numpy()
    if len(groups) < 2 or int(valid_test.sum()) < 3:
        return pd.DataFrame(), {
            "status": "skipped",
            "reason": "degenerate_label_groups",
            "num_train_groups": float(len(groups)),
            "num_test_scored": float(valid_test.sum()),
        }

    train_x = np.asarray(train_x, dtype=np.float32)
    test_x = np.asarray(test_x, dtype=np.float32)
    centroids = []
    train_counts = []
    for label in groups:
        mask = train_labels.eq(label).to_numpy()
        centroids.append(train_x[mask].mean(axis=0))
        train_counts.append(int(mask.sum()))
    centroids_arr = np.vstack(centroids).astype(np.float32)
    cent_norm = _normalize_rows_np(centroids_arr)
    test_norm = _normalize_rows_np(test_x[valid_test])
    scored_labels = test_labels[valid_test].reset_index(drop=True)
    scored_sample_pos = np.where(valid_test)[0]
    sims = test_norm @ cent_norm.T
    label_to_idx = {label: idx for idx, label in enumerate(groups)}
    own_idx = np.asarray([label_to_idx[str(lbl)] for lbl in scored_labels], dtype=np.int64)
    own_cos = sims[np.arange(sims.shape[0]), own_idx]
    sorted_idx = np.argsort(-sims, axis=1)
    nearest_idx = sorted_idx[:, 0]
    nearest_label = np.asarray(groups, dtype=object)[nearest_idx]
    nearest_cos = sims[np.arange(sims.shape[0]), nearest_idx]
    second_cos = sims[np.arange(sims.shape[0]), sorted_idx[:, 1]]
    other_sims = sims.copy()
    other_sims[np.arange(sims.shape[0]), own_idx] = -np.inf
    nearest_other_idx = np.argmax(other_sims, axis=1)
    nearest_other_cos = other_sims[np.arange(sims.shape[0]), nearest_other_idx]
    own_distance = 1.0 - own_cos
    nearest_other_distance = 1.0 - nearest_other_cos
    rows = pd.DataFrame(
        {
            "sample_pos": scored_sample_pos.astype(int),
            "label": scored_labels.astype(str),
            "own_centroid_cosine": own_cos,
            "own_centroid_distance": own_distance,
            "nearest_centroid_label": nearest_label.astype(str),
            "nearest_centroid_cosine": nearest_cos,
            "nearest_centroid_margin": nearest_cos - second_cos,
            "own_vs_nearest_other_margin": own_cos - nearest_other_cos,
            "nearest_other_centroid_label": np.asarray(groups, dtype=object)[nearest_other_idx].astype(str),
            "nearest_other_centroid_distance": nearest_other_distance,
            "intra_inter_distance_ratio": own_distance / np.clip(nearest_other_distance, 1e-8, None),
            "nearest_centroid_correct": (nearest_label.astype(str) == scored_labels.astype(str).to_numpy()).astype(int),
        }
    )

    x_scored_norm = test_norm
    y_codes = np.asarray([label_to_idx[str(lbl)] for lbl in scored_labels], dtype=np.int64)
    try:
        sil = float(silhouette_score(x_scored_norm, y_codes, metric="cosine"))
    except Exception:
        sil = float("nan")
    global_mean = x_scored_norm.mean(axis=0, keepdims=True)
    within = 0.0
    between = 0.0
    for idx, label in enumerate(groups):
        mask = y_codes == idx
        if not np.any(mask):
            continue
        mu = x_scored_norm[mask].mean(axis=0, keepdims=True)
        within += float(((x_scored_norm[mask] - mu) ** 2).sum())
        between += float(mask.sum() * ((mu - global_mean) ** 2).sum())
    fisher = (between / max(len(groups) - 1, 1)) / (within / max(int(len(y_codes) - len(groups)), 1)) if within > 0 else float("nan")
    summary = {
        "status": "ok",
        "reason": "",
        "num_train_groups": float(len(groups)),
        "num_test_scored": float(len(rows)),
        "nearest_centroid_accuracy": float(rows["nearest_centroid_correct"].mean()),
        "own_centroid_cosine_mean": float(rows["own_centroid_cosine"].mean()),
        "own_centroid_distance_mean": float(rows["own_centroid_distance"].mean()),
        "nearest_centroid_margin_mean": float(rows["nearest_centroid_margin"].mean()),
        "own_vs_nearest_other_margin_mean": float(rows["own_vs_nearest_other_margin"].mean()),
        "intra_inter_distance_ratio_mean": float(rows["intra_inter_distance_ratio"].mean()),
        "silhouette_cosine": sil,
        "fisher_ratio": fisher,
        "min_train_group_count": float(min(train_counts)),
        "median_train_group_count": float(np.median(train_counts)),
    }
    return rows, summary


def _run_centroid_audit(
    *,
    train_payload: Dict[str, Any],
    test_payload: Dict[str, Any],
    train_labels: pd.DataFrame,
    test_labels: pd.DataFrame,
    direction: str,
    min_train_count: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    aggregate_rows: List[Dict[str, Any]] = []
    sample_frames: List[pd.DataFrame] = []
    for label_type in LABEL_TYPES:
        for obj_name in OBJECT_NAMES:
            sample_df, summary = _centroid_eval_for_object(
                train_x=train_payload["objects"][obj_name].float().numpy(),
                test_x=test_payload["objects"][obj_name].float().numpy(),
                train_labels=train_labels[label_type],
                test_labels=test_labels[label_type],
                min_train_count=int(min_train_count),
            )
            aggregate_rows.append({
                "direction": direction,
                "s0_source": str(test_payload.get("s0_source", "")),
                "label_type": label_type,
                "object": obj_name,
                **summary,
            })
            if not sample_df.empty:
                out = sample_df.copy()
                out["sample_id"] = test_labels.loc[out["sample_pos"], "sample_id"].to_numpy().astype(int)
                out["direction"] = direction
                out["s0_source"] = str(test_payload.get("s0_source", ""))
                out["label_type"] = label_type
                out["object"] = obj_name
                sample_frames.append(out.drop(columns=["sample_pos"]))
    return pd.DataFrame(aggregate_rows), pd.concat(sample_frames, ignore_index=True)


def _stage_metrics(intermediate_dir: Path, directions: Sequence[str]) -> pd.DataFrame:
    path = intermediate_dir / "stage_sample_metrics.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df = df[df["direction"].astype(str).isin([str(x) for x in directions])].copy()
    keep = [
        "sample_id",
        "direction",
        "stage",
        "official_correct",
        "edit_pair_f1",
        "formed_f1",
        "center_atom_f1",
    ]
    df = df[[c for c in keep if c in df.columns]]
    piv = df.pivot_table(index=["sample_id", "direction"], columns="stage", values=[c for c in keep if c not in {"sample_id", "direction", "stage"}])
    piv.columns = [f"{stage}_{metric}" for metric, stage in piv.columns]
    out = piv.reset_index()
    for metric in ("official_correct", "edit_pair_f1", "formed_f1", "center_atom_f1"):
        if f"s1_{metric}" in out.columns and f"smid_{metric}" in out.columns:
            out[f"s1_minus_smid_{metric}"] = out[f"s1_{metric}"] - out[f"smid_{metric}"]
    return out


def _node_features(node_dir: Path, directions: Sequence[str]) -> pd.DataFrame:
    path = node_dir / "node_uncertainty_features.csv"
    if not path.exists():
        return pd.DataFrame()
    use = [
        "sample_id",
        "direction",
        "final_correctness",
        "perp_diffuse_residual_score",
        "perp_mislocalized_residual_score",
        "perp_high_residual_noncenter_mass",
        "perp_parallel_norm_ratio",
        "parallel_perp_score_corr",
    ]
    df = pd.read_csv(path, usecols=lambda c: c in use)
    return df[df["direction"].astype(str).isin([str(x) for x in directions])].copy()


def _build_typicality_frame(
    *,
    sample_metrics: pd.DataFrame,
    test_payloads: Dict[str, Dict[str, Any]],
    test_labels: pd.DataFrame,
    directions: Sequence[str],
    intermediate_dir: Path,
    node_dir: Path,
) -> pd.DataFrame:
    base = sample_metrics[
        (sample_metrics["object"] == "delta_z_parallel") & sample_metrics["label_type"].isin(LABEL_TYPES)
    ].copy()
    base = base.rename(
        columns={
            "own_centroid_distance": "program_atypicality",
            "own_centroid_cosine": "program_typicality_cosine",
        }
    )
    norm_rows: List[pd.DataFrame] = []
    for direction in directions:
        payload = test_payloads[direction]
        sid = payload["sample_id"].numpy().astype(int)
        parallel = payload["objects"]["delta_z_parallel"].float()
        perp = payload["objects"]["delta_z_perp"].float()
        norm_rows.append(
            pd.DataFrame(
                {
                    "sample_id": sid,
                    "direction": direction,
                    "delta_z_parallel_norm": parallel.norm(dim=1).numpy(),
                    "delta_z_perp_norm": perp.norm(dim=1).numpy(),
                    "delta_z_perp_parallel_norm_ratio": (
                        perp.norm(dim=1) / parallel.norm(dim=1).clamp_min(1e-8)
                    ).numpy(),
                }
            )
        )
    norms = pd.concat(norm_rows, ignore_index=True)
    labels = test_labels[["sample_id", "reaction_class", "bond_edit_count_bucket"]].copy()
    out = base.merge(labels, on="sample_id", how="left")
    out = out.merge(norms, on=["sample_id", "direction"], how="left")
    stages = _stage_metrics(intermediate_dir, directions)
    if not stages.empty:
        out = out.merge(stages, on=["sample_id", "direction"], how="left")
    node = _node_features(node_dir, directions)
    if not node.empty:
        out = out.merge(node, on=["sample_id", "direction"], how="left")
    return out


def _correlation_metrics(typicality_df: pd.DataFrame) -> pd.DataFrame:
    targets = [
        "smid_official_correct",
        "smid_edit_pair_f1",
        "smid_formed_f1",
        "smid_center_atom_f1",
        "delta_z_perp_norm",
        "delta_z_perp_parallel_norm_ratio",
        "s1_minus_smid_edit_pair_f1",
        "s1_minus_smid_formed_f1",
        "s1_minus_smid_center_atom_f1",
        "s1_minus_smid_official_correct",
        "s1_official_correct",
        "final_correctness",
        "perp_diffuse_residual_score",
        "perp_mislocalized_residual_score",
        "perp_high_residual_noncenter_mass",
        "perp_parallel_norm_ratio",
    ]
    rows: List[Dict[str, Any]] = []
    for (direction, label_type), sub in typicality_df.groupby(["direction", "label_type"], dropna=False):
        for target in targets:
            if target not in sub.columns:
                continue
            for method in ("pearson", "spearman"):
                r, p = _safe_corr(sub["program_atypicality"], sub[target], method)
                rows.append(
                    {
                        "direction": direction,
                        "label_type": label_type,
                        "source_metric": "own_centroid_distance(delta_z_parallel)",
                        "target_metric": target,
                        "method": method,
                        "n": int(sub[["program_atypicality", target]].dropna().shape[0]),
                        "correlation": r,
                        "p_value": p,
                    }
                )
    return pd.DataFrame(rows)


def _grouped_metrics(typicality_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    metrics = [
        "program_atypicality",
        "program_typicality_cosine",
        "delta_z_perp_norm",
        "delta_z_perp_parallel_norm_ratio",
        "smid_official_correct",
        "smid_edit_pair_f1",
        "smid_formed_f1",
        "smid_center_atom_f1",
        "s1_minus_smid_official_correct",
        "s1_minus_smid_edit_pair_f1",
        "s1_minus_smid_formed_f1",
        "s1_minus_smid_center_atom_f1",
        "perp_diffuse_residual_score",
        "perp_mislocalized_residual_score",
    ]
    for (direction, label_type), sub0 in typicality_df.groupby(["direction", "label_type"], dropna=False):
        sub = sub0.copy()
        if "s1_official_correct" in sub:
            sub["s1_correctness_group"] = np.where(sub["s1_official_correct"].fillna(0).astype(float) > 0.5, "correct", "wrong")
        if "delta_z_perp_norm" in sub:
            med = float(sub["delta_z_perp_norm"].median())
            sub["residual_norm_group"] = np.where(sub["delta_z_perp_norm"] >= med, "high_residual_norm", "low_residual_norm")
        group_specs = [
            ("reaction_class_focus", sub["reaction_class"].isin(["3", "6"])),
            ("bond_edit_3plus", sub["bond_edit_count_bucket"].astype(str).eq("3+")),
            ("s1_correctness", sub["s1_correctness_group"].notna() if "s1_correctness_group" in sub else pd.Series(False, index=sub.index)),
            ("residual_norm", sub["residual_norm_group"].notna() if "residual_norm_group" in sub else pd.Series(False, index=sub.index)),
        ]
        for group_type, mask in group_specs:
            if not bool(mask.any()):
                continue
            view = sub[mask].copy()
            if group_type == "reaction_class_focus":
                group_col = "reaction_class"
            elif group_type == "bond_edit_3plus":
                group_col = "bond_edit_count_bucket"
            elif group_type == "s1_correctness":
                group_col = "s1_correctness_group"
            else:
                group_col = "residual_norm_group"
            for value, g in view.groupby(group_col, dropna=False):
                row: Dict[str, Any] = {
                    "direction": direction,
                    "label_type": label_type,
                    "group_type": group_type,
                    "group_value": str(value),
                    "n": int(len(g)),
                }
                for metric in metrics:
                    if metric in g.columns:
                        row[f"{metric}_mean"] = float(pd.to_numeric(g[metric], errors="coerce").mean())
                rows.append(row)
    return pd.DataFrame(rows)


def _plot_centroids(metrics_df: pd.DataFrame, path: Path) -> None:
    df = metrics_df[(metrics_df["status"] == "ok") & (metrics_df["label_type"].isin(LABEL_TYPES))].copy()
    df = df[df["direction"] == df["direction"].iloc[0]] if not df.empty else df
    order = ["s0", "smid", "s1", "delta_z", "delta_z_parallel", "delta_z_perp"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    colors = {
        "reaction_class": "#4f78a8",
        "bond_edit_count_bucket": "#59a14f",
        "reaction_class_bond_edit_count_bucket": "#b55d60",
    }
    for ax, metric, ylabel in [
        (axes[0], "nearest_centroid_accuracy", "Nearest-centroid accuracy"),
        (axes[1], "intra_inter_distance_ratio_mean", "Intra/inter distance ratio"),
    ]:
        width = 0.24
        x = np.arange(len(order))
        for j, label_type in enumerate(LABEL_TYPES):
            sub = df[df["label_type"] == label_type].set_index("object")
            vals = [float(sub.loc[obj, metric]) if obj in sub.index else np.nan for obj in order]
            ax.bar(x + (j - 1) * width, vals, width=width, label=label_type, color=colors[label_type], alpha=0.85)
        ax.set_xticks(x, order, rotation=25, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Family/program centroid geometry")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_typicality(typicality_df: pd.DataFrame, path: Path) -> None:
    label_type = "reaction_class_bond_edit_count_bucket"
    sub = typicality_df[typicality_df["label_type"] == label_type].copy()
    if sub.empty:
        sub = typicality_df.copy()
    sub = sub.dropna(subset=["program_atypicality", "delta_z_perp_norm"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    correct = sub.get("s1_official_correct", pd.Series(np.nan, index=sub.index)).fillna(0).astype(float)
    colors = np.where(correct > 0.5, "#4f8a54", "#b55d60")
    axes[0].scatter(sub["program_atypicality"], sub["delta_z_perp_norm"], s=12, c=colors, alpha=0.55, linewidths=0)
    axes[0].set_xlabel("Own-centroid distance of Δz_parallel")
    axes[0].set_ylabel("||Δz_perp||")
    axes[0].set_title("Atypicality vs residual magnitude")
    axes[0].grid(True, alpha=0.25)

    y = "smid_edit_pair_f1" if "smid_edit_pair_f1" in sub.columns else "smid_official_correct"
    sub2 = sub.dropna(subset=[y]).copy()
    axes[1].scatter(sub2["program_atypicality"], sub2[y], s=12, c=colors[: len(sub2)], alpha=0.55, linewidths=0)
    if len(sub2) >= 10:
        bins = pd.qcut(sub2["program_atypicality"], q=10, duplicates="drop")
        binned = sub2.groupby(bins, observed=True).agg(x=("program_atypicality", "mean"), y=(y, "mean")).reset_index(drop=True)
        axes[1].plot(binned["x"], binned["y"], color="#222222", linewidth=2.0, marker="o", markersize=3)
    axes[1].set_xlabel("Own-centroid distance of Δz_parallel")
    axes[1].set_ylabel(y)
    axes[1].set_title("Atypicality vs Smid quality")
    axes[1].grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _summary_text(metrics_df: pd.DataFrame, corr_df: pd.DataFrame, grouped_df: pd.DataFrame, directions: Sequence[str]) -> str:
    focus = metrics_df[(metrics_df["status"] == "ok") & (metrics_df["label_type"] == "reaction_class_bond_edit_count_bucket")].copy()
    rows = []
    if not focus.empty:
        for _, r in focus.sort_values(["direction", "nearest_centroid_accuracy"], ascending=[True, False]).iterrows():
            rows.append(
                [
                    r["direction"],
                    r["object"],
                    f"{r['nearest_centroid_accuracy']:.4f}",
                    f"{r['own_vs_nearest_other_margin_mean']:.4f}",
                    f"{r['intra_inter_distance_ratio_mean']:.4f}",
                    f"{r['silhouette_cosine']:.4f}",
                    f"{r['fisher_ratio']:.2f}",
                ]
            )
    corr_focus = corr_df[
        (corr_df["label_type"] == "reaction_class_bond_edit_count_bucket")
        & (corr_df["method"] == "spearman")
        & (corr_df["target_metric"].isin(["smid_edit_pair_f1", "delta_z_perp_norm", "s1_minus_smid_edit_pair_f1", "s1_official_correct"]))
    ].copy()
    corr_rows = []
    for _, r in corr_focus.sort_values(["direction", "target_metric"]).iterrows():
        corr_rows.append([r["direction"], r["target_metric"], int(r["n"]), f"{r['correlation']:.4f}", f"{r['p_value']:.2e}"])
    lines = [
        "# Family/Program Centroid Audit",
        "",
        f"- Directions: `{', '.join(directions)}`.",
        "- Centroids are fit on trusted original USPTO-50K train split and evaluated on the trusted original test split.",
        "- Object geometry uses pooled endpoint-space vectors from the unified K=1 checkpoint; no retraining is performed.",
        "",
        "## Centroid Geometry",
        "",
        markdown_table(
            ["Direction", "Object", "NC acc", "Own-other margin", "Intra/inter", "Silhouette", "Fisher"],
            rows,
        )
        if rows
        else "No centroid rows were scored.",
        "",
        "## Key Spearman Correlations",
        "",
        markdown_table(["Direction", "Target", "N", "rho", "p"], corr_rows) if corr_rows else "No correlation rows were scored.",
    ]
    if not grouped_df.empty:
        grp = grouped_df[
            (grouped_df["label_type"] == "reaction_class_bond_edit_count_bucket")
            & grouped_df["group_type"].isin(["reaction_class_focus", "bond_edit_3plus", "s1_correctness", "residual_norm"])
        ].copy()
        group_rows = []
        for _, r in grp.head(16).iterrows():
            group_rows.append(
                [
                    r["direction"],
                    r["group_type"],
                    r["group_value"],
                    int(r["n"]),
                    f"{r.get('program_atypicality_mean', float('nan')):.4f}",
                    f"{r.get('delta_z_perp_norm_mean', float('nan')):.4f}",
                    f"{r.get('smid_edit_pair_f1_mean', float('nan')):.4f}",
                ]
            )
        lines.extend(["", "## Group Slices", "", markdown_table(["Dir", "Group", "Value", "N", "Atyp", "Perp norm", "Smid edit F1"], group_rows)])
    return "\n".join(lines) + "\n"


def _final_note(metrics_df: pd.DataFrame, corr_df: pd.DataFrame) -> str:
    focus = metrics_df[(metrics_df["label_type"] == "reaction_class_bond_edit_count_bucket") & (metrics_df["status"] == "ok")]
    def _metric(obj: str, col: str) -> float:
        sub = focus[focus["object"] == obj]
        return float(sub[col].iloc[0]) if not sub.empty else float("nan")

    par_acc = _metric("delta_z_parallel", "nearest_centroid_accuracy")
    perp_acc = _metric("delta_z_perp", "nearest_centroid_accuracy")
    par_ratio = _metric("delta_z_parallel", "intra_inter_distance_ratio_mean")
    perp_ratio = _metric("delta_z_perp", "intra_inter_distance_ratio_mean")
    if math.isfinite(par_acc) and math.isfinite(perp_acc) and math.isfinite(par_ratio) and math.isfinite(perp_ratio):
        stronger = "Δz_parallel" if (par_acc > perp_acc and par_ratio < perp_ratio) else "Δz_perp"
        structure_clause = (
            f"{stronger} shows the stronger centroid readout by this audit's NC-accuracy / intra-inter criteria"
        )
    else:
        structure_clause = "centroid strength is not fully determined because one or more geometry metrics are missing"
    cf = corr_df[
        (corr_df["label_type"] == "reaction_class_bond_edit_count_bucket")
        & (corr_df["method"] == "spearman")
    ]
    def _rho(target: str) -> float:
        sub = cf[cf["target_metric"] == target]
        return float(sub["correlation"].iloc[0]) if not sub.empty else float("nan")

    lines = [
        "# Family/Program Typicality Final Note",
        "",
        f"1. {structure_clause}: Δz_parallel acc={par_acc:.4f}, ratio={par_ratio:.4f}; Δz_perp acc={perp_acc:.4f}, ratio={perp_ratio:.4f}.",
        f"2. Typicality vs Smid quality: Spearman rho with Smid edit F1 is {_rho('smid_edit_pair_f1'):.4f}; negative rho means samples closer to the family centroid decode better at Smid.",
        f"3. Atypicality vs residual demand: Spearman rho with ||Δz_perp|| is {_rho('delta_z_perp_norm'):.4f}, and with S1-Smid edit-F1 gain is {_rho('s1_minus_smid_edit_pair_f1'):.4f}.",
        f"4. Atypicality vs error: Spearman rho with S1 official correctness is {_rho('s1_official_correct'):.4f}; negative rho means atypical programs fail more often.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    directions = [x.strip().lower() for x in str(args.directions).split(",") if x.strip()]
    device = torch.device(args.device)
    model, _ = load_model(args.checkpoint, device)

    labels = {split: _extract_labels(split, args.h5_root) for split in ("train", "test")}
    payloads: Dict[str, Dict[str, Dict[str, Any]]] = {"train": {}, "test": {}}
    for direction in directions:
        for split in ("train", "test"):
            payloads[split][direction] = _extract_object_cache(
                model=model,
                split=split,
                direction=direction,
                h5_root=args.h5_root,
                out_dir=out_dir,
                batch_size=int(args.batch_size),
                device=device,
                rebuild_cache=bool(args.rebuild_cache),
                s0_source=args.s0_source,
            )

    centroid_parts: List[pd.DataFrame] = []
    sample_parts: List[pd.DataFrame] = []
    for direction in directions:
        agg, smp = _run_centroid_audit(
            train_payload=payloads["train"][direction],
            test_payload=payloads["test"][direction],
            train_labels=labels["train"],
            test_labels=labels["test"],
            direction=direction,
            min_train_count=int(args.min_train_count),
        )
        centroid_parts.append(agg)
        sample_parts.append(smp)

    centroid_df = pd.concat(centroid_parts, ignore_index=True)
    sample_df = pd.concat(sample_parts, ignore_index=True)
    typicality_df = _build_typicality_frame(
        sample_metrics=sample_df,
        test_payloads=payloads["test"],
        test_labels=labels["test"],
        directions=directions,
        intermediate_dir=args.intermediate_dir,
        node_dir=args.node_dir,
    )
    corr_df = _correlation_metrics(typicality_df)
    grouped_df = _grouped_metrics(typicality_df)

    centroid_df.to_csv(out_dir / "family_program_centroid_metrics.csv", index=False)
    sample_df.to_csv(out_dir / "family_program_centroid_sample_metrics.csv", index=False)
    typicality_df.to_csv(out_dir / "family_program_typicality_sample_metrics.csv", index=False)
    corr_df.to_csv(out_dir / "family_program_correlation_metrics.csv", index=False)
    grouped_df.to_csv(out_dir / "family_program_grouped_metrics.csv", index=False)
    _plot_centroids(centroid_df, out_dir / "family_program_centroid_plot.png")
    _plot_typicality(typicality_df, out_dir / "family_program_typicality_vs_residual_plot.png")
    _write_text(out_dir / "family_program_centroid_summary.md", _summary_text(centroid_df, corr_df, grouped_df, directions))
    _write_text(out_dir / "family_program_typicality_final_note.md", _final_note(centroid_df, corr_df))
    print(f"Saved family/program centroid audit to {out_dir}")


if __name__ == "__main__":
    main()
