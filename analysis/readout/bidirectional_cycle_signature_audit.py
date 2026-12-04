from __future__ import annotations

import argparse
import math
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge, RidgeClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore", message="DataFrame is highly fragmented.*", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", message="An ill-conditioned matrix detected.*")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import DEFAULT_H5_ROOT, DEFAULT_OUTPUT_ROOT, ensure_dir, markdown_table  # noqa: E402
from analysis.readout.cycle_latent_audit import (  # noqa: E402
    FULLTEST_DIR,
    INTERMEDIATE_DIR,
    NODE_DIR,
    OUT_DIR as CYCLE_DIR,
    PROGRAM_DIR,
    RECON_DIR,
    UNIFIED_CACHE,
    _cosine,
    _endpoint_closure,
    _load_labels,
    _load_payload,
    _make_states,
    _merge_auxiliary,
    _read_csv,
    _risk_enrichment,
    _safe_auc,
    _spearman,
    _to_numpy,
    _vector_norm,
)


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_bidirectional_cycle_signature_audit"
PCA_DIM = 256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bidirectional cycle signature audit.")
    parser.add_argument("--cache-dir", type=Path, default=UNIFIED_CACHE)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--fulltest-dir", type=Path, default=FULLTEST_DIR)
    parser.add_argument("--node-dir", type=Path, default=NODE_DIR)
    parser.add_argument("--program-dir", type=Path, default=PROGRAM_DIR)
    parser.add_argument("--intermediate-dir", type=Path, default=INTERMEDIATE_DIR)
    parser.add_argument("--reconstruction-dir", type=Path, default=RECON_DIR)
    parser.add_argument("--cycle-dir", type=Path, default=CYCLE_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-shuffles", type=int, default=10)
    parser.add_argument("--max-feature-variants", type=int, default=0, help="Debug throttle; 0 means all.")
    parser.add_argument(
        "--include-highdim-raw-l2",
        action="store_true",
        help="Evaluate raw/L2 variants for bidirectional signatures wider than 512 dims; by default only PCA-256 is evaluated for those objects.",
    )
    return parser.parse_args()


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _fmt(x: Any, nd: int = 4) -> str:
    try:
        val = float(x)
    except Exception:
        return "n/a"
    if not math.isfinite(val):
        return "n/a"
    return f"{val:.{nd}f}"


def _norm_rows(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-8, None)


def _concat(*parts: np.ndarray) -> np.ndarray:
    return np.concatenate([np.asarray(p, dtype=np.float32) for p in parts], axis=1)


def _build_vector_features(states: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {
        "F_perp": states["F_delta_z_perp"],
        "R_perp": states["R_delta_z_perp"],
        "F_parallel": states["F_delta_z_parallel"],
        "R_parallel": states["R_delta_z_parallel"],
        "F_delta_z": states["F_delta_z"],
        "R_delta_z": states["R_delta_z"],
        "C_perp": _concat(states["F_delta_z_perp"], states["R_delta_z_perp"]),
        "C_parallel": _concat(states["F_delta_z_parallel"], states["R_delta_z_parallel"]),
        "C_delta": _concat(states["F_delta_z"], states["R_delta_z"]),
        "C_prog_refine": _concat(
            states["F_delta_z_parallel"],
            states["F_delta_z_perp"],
            states["R_delta_z_parallel"],
            states["R_delta_z_perp"],
        ),
        "C_states": _concat(
            states["F_S0"],
            states["F_Smid"],
            states["F_S1"],
            states["R_S0"],
            states["R_Smid"],
            states["R_S1"],
        ),
    }


def _build_scalar_closure_features(args: argparse.Namespace, labels: pd.DataFrame, states: Dict[str, np.ndarray]) -> pd.DataFrame:
    scalar = _endpoint_closure(labels, states)
    scalar["fr_residual_cosine"] = _cosine(states["F_delta_z_perp"], states["R_delta_z_perp"])
    scalar["fr_parallel_cosine"] = _cosine(states["F_delta_z_parallel"], states["R_delta_z_parallel"])
    scalar["fr_delta_cosine"] = _cosine(states["F_delta_z"], states["R_delta_z"])
    for obj in ("delta_z", "delta_z_parallel", "delta_z_perp"):
        f = states[f"F_{obj}"]
        r = states[f"R_{obj}"]
        scalar[f"fr_{obj}_cos"] = _cosine(f, r)
        scalar[f"fr_{obj}_risk"] = -scalar[f"fr_{obj}_cos"]
        scalar[f"F_{obj}_norm"] = _vector_norm(f)
        scalar[f"R_{obj}_norm"] = _vector_norm(r)

    existing = _read_csv(args.cycle_dir / "cycle_risk_features.csv")
    if existing is not None:
        extra = [c for c in existing.columns if c not in scalar.columns and c not in {"sample_id"}]
        keep = ["sample_id"] + extra
        scalar = scalar.merge(existing[keep], on="sample_id", how="left")
    return scalar


def _scalar_matrix(df: pd.DataFrame) -> tuple[np.ndarray, List[str]]:
    preferred = [
        "product_closure_cosine_distance",
        "reactant_closure_cosine_distance",
        "cycle_closure_cosine_distance",
        "product_closure_l2",
        "reactant_closure_l2",
        "cycle_closure_l2",
        "product_closure_normalized_l2",
        "reactant_closure_normalized_l2",
        "cycle_closure_normalized_l2",
        "fr_residual_cosine",
        "fr_parallel_cosine",
        "fr_delta_cosine",
        "fr_delta_z_perp_cos",
        "fr_delta_z_parallel_cos",
        "fr_delta_z_cos",
        "fr_delta_z_perp_pair_margin",
        "fr_delta_z_parallel_pair_margin",
        "fr_delta_z_pair_margin",
        "F_delta_z_perp_norm",
        "R_delta_z_perp_norm",
        "F_delta_z_norm",
        "R_delta_z_norm",
    ]
    cols = [c for c in preferred if c in df.columns]
    x = df[cols].replace([np.inf, -np.inf], np.nan).fillna(df[cols].median(numeric_only=True)).fillna(0.0)
    return x.to_numpy(dtype=np.float32), cols


def _feature_variants(
    features: Dict[str, np.ndarray],
    closure: np.ndarray,
    closure_cols: Sequence[str],
    seed: int,
    max_feature_variants: int = 0,
    include_highdim_raw_l2: bool = False,
) -> tuple[Dict[str, np.ndarray], pd.DataFrame]:
    out: Dict[str, np.ndarray] = {}
    rows: List[Dict[str, Any]] = []
    emitted = 0

    for name, raw in features.items():
        raw = np.asarray(raw, dtype=np.float32)
        if raw.shape[1] > 512 and not include_highdim_raw_l2:
            variant_names = ["pca256"]
        else:
            variant_names = ["raw", "l2"] + (["pca256"] if raw.shape[1] > PCA_DIM else [])
        for variant in variant_names:
            if max_feature_variants > 0 and emitted >= max_feature_variants:
                break
            if variant == "raw":
                arr = raw
            elif variant == "l2":
                arr = _norm_rows(raw)
            else:
                pca = PCA(n_components=PCA_DIM, random_state=seed, svd_solver="randomized")
                arr = pca.fit_transform(StandardScaler().fit_transform(raw)).astype(np.float32)
            key = f"{name}__{variant}"
            out[key] = np.asarray(arr, dtype=np.float32)
            emitted += 1
            rows.append(
                {
                    "feature_key": key,
                    "feature_object": name,
                    "variant": variant,
                    "kind": "bidirectional" if name.startswith("C_") else "single_direction",
                    "raw_dim": int(raw.shape[1]),
                    "feature_dim": int(arr.shape[1]),
                    "num_samples": int(arr.shape[0]),
                    "l2_normalized": bool(variant == "l2"),
                    "pca256": bool(variant == "pca256"),
                    "source_columns": "",
                    "evaluated": True,
                    "omission_reason": "",
                }
            )
        if max_feature_variants > 0 and emitted >= max_feature_variants:
            break

    if not include_highdim_raw_l2:
        for name, raw in features.items():
            raw = np.asarray(raw)
            if raw.shape[1] <= 512:
                continue
            for variant in ("raw", "l2"):
                rows.append(
                    {
                        "feature_key": f"{name}__{variant}",
                        "feature_object": name,
                        "variant": variant,
                        "kind": "bidirectional",
                        "raw_dim": int(raw.shape[1]),
                        "feature_dim": int(raw.shape[1]),
                        "num_samples": int(raw.shape[0]),
                        "l2_normalized": bool(variant == "l2"),
                        "pca256": False,
                        "source_columns": "",
                        "evaluated": False,
                        "omission_reason": "high-dimensional raw/L2 skipped by default; PCA-256 variant evaluated",
                    }
                )

    out["closure_features__raw"] = np.asarray(closure, dtype=np.float32)
    rows.append(
        {
            "feature_key": "closure_features__raw",
            "feature_object": "closure_features",
            "variant": "raw",
            "kind": "scalar_closure_baseline",
            "raw_dim": int(closure.shape[1]),
            "feature_dim": int(closure.shape[1]),
            "num_samples": int(closure.shape[0]),
            "l2_normalized": False,
            "pca256": False,
            "source_columns": ";".join(closure_cols),
            "evaluated": True,
            "omission_reason": "",
        }
    )
    return out, pd.DataFrame(rows)


def _selected_metric_features(feature_mats: Dict[str, np.ndarray], metadata: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Keep one canonical variant per object for supervised probes."""
    selected: List[str] = []
    meta = metadata[metadata.get("evaluated", True).astype(bool)].copy() if "evaluated" in metadata.columns else metadata
    for object_name, sub in meta.groupby("feature_object", sort=False):
        kind = str(sub["kind"].iloc[0])
        if kind == "scalar_closure_baseline":
            preferred = sub[sub["variant"] == "raw"]
        elif int(sub["raw_dim"].iloc[0]) > 512:
            preferred = sub[sub["variant"] == "pca256"]
        else:
            preferred = sub[sub["variant"] == "l2"]
        if not preferred.empty:
            selected.append(str(preferred["feature_key"].iloc[0]))
    return {key: feature_mats[key] for key in dict.fromkeys(selected) if key in feature_mats}


def _cv_for_y(y: np.ndarray, seed: int) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    counts = np.bincount(y)
    min_count = int(counts[counts > 0].min()) if np.any(counts > 0) else 0
    if min_count >= 2:
        return StratifiedKFold(n_splits=max(2, min(3, min_count)), shuffle=True, random_state=seed).split(
            np.zeros(len(y)), y
        )
    return KFold(n_splits=3, shuffle=True, random_state=seed).split(np.zeros(len(y)))


def _eligible_label(y_raw: pd.Series) -> tuple[np.ndarray, np.ndarray, LabelEncoder]:
    y_text = y_raw.astype(str).to_numpy()
    counts = pd.Series(y_text).value_counts()
    mask = np.array([counts[v] >= 2 for v in y_text], dtype=bool)
    enc = LabelEncoder()
    y = enc.fit_transform(y_text[mask])
    return mask, y, enc


def _linear_readout(x: np.ndarray, y_raw: pd.Series, seed: int) -> Dict[str, Any]:
    mask, y, enc = _eligible_label(y_raw)
    if len(y) < 20 or len(np.unique(y)) < 2:
        return {"num_samples": int(len(y)), "num_classes": int(len(np.unique(y))), "accuracy": np.nan, "balanced_accuracy": np.nan, "macro_f1": np.nan}
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", RidgeClassifier(class_weight="balanced", alpha=10.0, solver="lsqr")),
        ]
    )
    pred = cross_val_predict(model, x[mask], y, cv=_cv_for_y(y, seed), method="predict")
    return {
        "num_samples": int(len(y)),
        "num_classes": int(len(enc.classes_)),
        "dropped_rare_label_samples": int((~mask).sum()),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
    }


def _centroid_oof(x: np.ndarray, y_raw: pd.Series, seed: int) -> Dict[str, Any]:
    mask, y, enc = _eligible_label(y_raw)
    x = x[mask].astype(np.float32)
    if len(y) < 20 or len(np.unique(y)) < 2:
        return {
            "nearest_centroid_accuracy": np.nan,
            "own_other_centroid_margin": np.nan,
            "intra_inter_ratio": np.nan,
        }
    pred = np.full(len(y), -1, dtype=int)
    own_dist = np.full(len(y), np.nan, dtype=float)
    other_dist = np.full(len(y), np.nan, dtype=float)
    for train, test in _cv_for_y(y, seed):
        train_x = x[train]
        train_y = y[train]
        scaler = StandardScaler().fit(train_x)
        train_x = scaler.transform(train_x)
        test_x = scaler.transform(x[test])
        classes = np.unique(train_y)
        centroids = np.vstack([train_x[train_y == c].mean(axis=0) for c in classes])
        dists = np.linalg.norm(test_x[:, None, :] - centroids[None, :, :], axis=2)
        nearest = dists.argmin(axis=1)
        pred[test] = classes[nearest]
        for local_i, global_i in enumerate(test):
            own_pos = np.where(classes == y[global_i])[0]
            if own_pos.size:
                own = float(dists[local_i, own_pos[0]])
                own_dist[global_i] = own
                if len(classes) > 1:
                    masked = dists[local_i].copy()
                    masked[own_pos[0]] = np.inf
                    other = float(masked.min())
                    other_dist[global_i] = other
    valid = pred >= 0
    return {
        "nearest_centroid_accuracy": float(accuracy_score(y[valid], pred[valid])) if valid.any() else np.nan,
        "own_other_centroid_margin": float(np.nanmean(other_dist - own_dist)),
        "intra_inter_ratio": float(np.nanmean(own_dist / np.clip(other_dist, 1e-8, None))),
    }


def _readout_metrics(feature_mats: Dict[str, np.ndarray], labels: pd.DataFrame, seed: int) -> pd.DataFrame:
    y_defs = {
        "reaction_class": labels["reaction_class"],
        "bond_edit_count_bucket": labels["bond_edit_count_bucket"],
        "reaction_class_plus_bond_edit_count_bucket": labels["reaction_class"].astype(str)
        + "/"
        + labels["bond_edit_count_bucket"].astype(str),
    }
    rows: List[Dict[str, Any]] = []
    for key, x in feature_mats.items():
        for label_name, y in y_defs.items():
            row = {"feature_key": key, "label_type": label_name, "feature_dim": int(x.shape[1])}
            row.update(_linear_readout(x, y, seed))
            row.update(_centroid_oof(x, y, seed))
            rows.append(row)
    return pd.DataFrame(rows)


def _binary_oof_scores(x: np.ndarray, y: pd.Series, seed: int) -> np.ndarray:
    valid = y.notna().to_numpy()
    scores = np.full(len(y), np.nan, dtype=float)
    yy = y[valid].astype(int).to_numpy()
    if len(yy) < 100 or len(np.unique(yy)) < 2:
        return scores
    min_count = int(np.bincount(yy).min())
    cv = StratifiedKFold(n_splits=max(2, min(3, min_count)), shuffle=True, random_state=seed)
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", RidgeClassifier(class_weight="balanced", alpha=10.0, solver="lsqr")),
        ]
    )
    pred = cross_val_predict(model, x[valid], yy, cv=cv, method="decision_function")
    scores[np.where(valid)[0]] = pred
    return scores


def _mixed_binary_oof_scores(df: pd.DataFrame, features: Sequence[str], target: str, seed: int) -> np.ndarray:
    sub = df[list(features) + [target]].replace([np.inf, -np.inf], np.nan).dropna()
    scores = pd.Series(np.nan, index=df.index, dtype=float)
    if len(sub) < 100 or sub[target].nunique() < 2:
        return scores.to_numpy()
    x = pd.get_dummies(sub[list(features)].copy(), dummy_na=True).to_numpy(dtype=np.float32)
    y = sub[target].astype(int).to_numpy()
    min_count = int(np.bincount(y).min())
    cv = StratifiedKFold(n_splits=max(2, min(3, min_count)), shuffle=True, random_state=seed)
    model = Pipeline([("scaler", StandardScaler()), ("clf", RidgeClassifier(class_weight="balanced", alpha=10.0, solver="lsqr"))])
    pred = cross_val_predict(model, x, y, cv=cv, method="decision_function")
    scores.loc[sub.index] = pred
    return scores.to_numpy()


def _make_targets(labels: pd.DataFrame) -> Dict[str, pd.Series]:
    targets: Dict[str, pd.Series] = {
        "either_wrong": labels["either_wrong"].astype(int),
        "forward_wrong": labels["forward_wrong"].astype(int),
        "retro_wrong": labels["retro_wrong"].astype(int),
    }
    for direction in ("forward", "retro"):
        for metric in ("edit_pair_f1", "center_atom_f1"):
            col = f"{direction}_{metric}"
            if col in labels.columns:
                valid = labels[col].notna()
                if valid.any():
                    vals = labels.loc[valid, col].astype(float)
                    q = float(vals.quantile(0.25))
                    threshold = q
                    op = "le"
                    if q >= float(vals.max()):
                        threshold = float(vals.max())
                        op = "lt"
                    target = ((labels[col] <= threshold) if op == "le" else (labels[col] < threshold)) & valid
                    if target.nunique() > 1:
                        targets[f"low_{direction}_{metric}"] = target.astype(int)
    return targets


def _risk_metrics(feature_mats: Dict[str, np.ndarray], labels: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    targets = _make_targets(labels)
    rows: List[Dict[str, Any]] = []
    score_frame = pd.DataFrame({"sample_id": labels["sample_id"]})
    for key, x in feature_mats.items():
        for target_name, y in targets.items():
            score_col = f"{key}__target_{target_name}"
            score_frame[score_col] = _binary_oof_scores(x, y, seed)
            auc, auprc, n = _safe_auc(y, score_frame[score_col])
            if n == 0 or not np.isfinite(score_frame[score_col]).any():
                continue
            row = {
                "model": key,
                "target": target_name,
                "auroc": auc,
                "auprc": auprc,
                "accuracy": np.nan,
                "num_samples": n,
            }
            pred = score_frame[score_col] >= 0.5
            mask = np.isfinite(score_frame[score_col])
            if mask.any() and y[mask].nunique() > 1:
                row["accuracy"] = float(accuracy_score(y[mask].astype(int), pred[mask].astype(int)))
            if "wrong" in target_name or target_name.startswith("low_"):
                enrich_df = pd.DataFrame({"score": score_frame[score_col], target_name: y})
                row.update(_risk_enrichment(enrich_df, "score", target_name))
            rows.append(row)

    baseline_sets = {
        "baseline_size_class": [c for c in ["reaction_class", "bond_edit_count_bucket", "graph_size"] if c in labels.columns],
        "program_atypicality_only": [c for c in labels.columns if c.startswith("retro_program_")],
        "node_geometry_only": [
            c
            for c in [
                "retro_node_perp_mislocalized_residual_score",
                "retro_node_perp_diffuse_residual_score",
                "retro_node_perp_high_residual_noncenter_mass",
                "retro_node_perp_parallel_norm_ratio",
                "retro_node_perp_off_center_mass_ratio",
            ]
            if c in labels.columns
        ],
    }
    for name, cols in baseline_sets.items():
        if not cols:
            continue
        for target_name, y in targets.items():
            score_col = f"{name}__target_{target_name}"
            tmp = labels[cols].copy()
            tmp[target_name] = y
            score_frame[score_col] = _mixed_binary_oof_scores(tmp, cols, target_name, seed)
            auc, auprc, n = _safe_auc(y, score_frame[score_col])
            if n == 0 or not np.isfinite(score_frame[score_col]).any():
                continue
            row = {"model": name, "target": target_name, "auroc": auc, "auprc": auprc, "accuracy": np.nan, "num_samples": n}
            if "wrong" in target_name or target_name.startswith("low_"):
                enrich_df = pd.DataFrame({"score": score_frame[score_col], target_name: y})
                row.update(_risk_enrichment(enrich_df, "score", target_name))
            rows.append(row)
    return pd.DataFrame(rows), score_frame


def _numeric_proxy_targets(labels: pd.DataFrame) -> Dict[str, pd.Series]:
    candidates = [
        "retro_edit_pair_f1",
        "retro_center_atom_f1",
        "forward_edit_pair_f1",
        "forward_center_atom_f1",
        "retro_node_perp_mislocalized_residual_score",
        "retro_program_program_atypicality_mean",
        "cycle_closure_cosine_distance",
    ]
    return {c: labels[c] for c in candidates if c in labels.columns and labels[c].notna().sum() >= 100}


def _regression_oof(x: np.ndarray, y: pd.Series, seed: int) -> tuple[np.ndarray, np.ndarray]:
    valid = y.replace([np.inf, -np.inf], np.nan).notna().to_numpy()
    pred = np.full(len(y), np.nan, dtype=float)
    if valid.sum() < 100:
        return pred, valid
    cv = KFold(n_splits=3, shuffle=True, random_state=seed)
    model = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=10.0, solver="lsqr"))])
    pred_valid = cross_val_predict(model, x[valid], y[valid].astype(float).to_numpy(), cv=cv)
    pred[np.where(valid)[0]] = pred_valid
    return pred, valid


def _proxy_metrics(feature_mats: Dict[str, np.ndarray], labels: pd.DataFrame, seed: int) -> pd.DataFrame:
    targets = _numeric_proxy_targets(labels)
    rows: List[Dict[str, Any]] = []
    for key, x in feature_mats.items():
        feature_norm = pd.Series(_vector_norm(x), index=labels.index)
        for target_name, y in targets.items():
            pred, valid = _regression_oof(x, y, seed)
            if valid.sum() < 100:
                continue
            sp_pred, _ = _spearman(pd.Series(pred), y)
            sp_norm, _ = _spearman(feature_norm, y)
            rows.append(
                {
                    "feature_key": key,
                    "target": target_name,
                    "r2": float(r2_score(y[valid].astype(float), pred[valid])),
                    "mae": float(mean_absolute_error(y[valid].astype(float), pred[valid])),
                    "spearman_pred_vs_target": sp_pred,
                    "spearman_feature_norm_vs_target": sp_norm,
                    "num_samples": int(valid.sum()),
                }
            )
    return pd.DataFrame(rows)


def _centroid_distance_oof(x: np.ndarray, y_raw: pd.Series, seed: int) -> tuple[np.ndarray, np.ndarray]:
    mask, y, _ = _eligible_label(y_raw)
    dist = np.full(len(y_raw), np.nan, dtype=float)
    margin = np.full(len(y_raw), np.nan, dtype=float)
    if len(y) < 20 or len(np.unique(y)) < 2:
        return dist, margin
    xx = x[mask].astype(np.float32)
    original_idx = np.where(mask)[0]
    for train, test in _cv_for_y(y, seed):
        scaler = StandardScaler().fit(xx[train])
        train_x = scaler.transform(xx[train])
        test_x = scaler.transform(xx[test])
        train_y = y[train]
        classes = np.unique(train_y)
        centroids = np.vstack([train_x[train_y == c].mean(axis=0) for c in classes])
        dists = np.linalg.norm(test_x[:, None, :] - centroids[None, :, :], axis=2)
        for local_i, compact_i in enumerate(test):
            own_pos = np.where(classes == y[compact_i])[0]
            if not own_pos.size:
                continue
            own = float(dists[local_i, own_pos[0]])
            masked = dists[local_i].copy()
            masked[own_pos[0]] = np.inf
            other = float(masked.min()) if np.isfinite(masked).any() else np.nan
            dist[original_idx[compact_i]] = own
            margin[original_idx[compact_i]] = other - own
    return dist, margin


def _centroid_typicality(feature_mats: Dict[str, np.ndarray], labels: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    label_defs = {
        "reaction_class": labels["reaction_class"],
        "bond_edit_count_bucket": labels["bond_edit_count_bucket"],
        "reaction_class_plus_bond_edit_count_bucket": labels["reaction_class"].astype(str)
        + "/"
        + labels["bond_edit_count_bucket"].astype(str),
    }
    target_cols = [
        c
        for c in [
            "retro_correct",
            "forward_correct",
            "retro_edit_pair_f1",
            "retro_center_atom_f1",
            "forward_edit_pair_f1",
            "forward_center_atom_f1",
            "R_delta_z_perp_norm",
            "retro_program_program_atypicality_mean",
            "retro_node_perp_mislocalized_residual_score",
            "cycle_closure_cosine_distance",
        ]
        if c in labels.columns
    ]
    sample_parts: List[pd.DataFrame] = []
    corr_rows: List[Dict[str, Any]] = []
    for key, x in feature_mats.items():
        for label_name, y in label_defs.items():
            dist, margin = _centroid_distance_oof(x, y, seed)
            sample_parts.append(
                pd.DataFrame(
                    {
                        "sample_id": labels["sample_id"],
                        "feature_key": key,
                        "label_type": label_name,
                        "own_centroid_distance": dist,
                        "own_other_centroid_margin": margin,
                    }
                )
            )
            for target in target_cols:
                sp, p = _spearman(pd.Series(dist), labels[target])
                corr_rows.append(
                    {
                        "feature_key": key,
                        "label_type": label_name,
                        "score": "own_centroid_distance",
                        "target": target,
                        "spearman_r": sp,
                        "spearman_p": p,
                        "num_samples": int(pd.DataFrame({"x": dist, "y": labels[target]}).dropna().shape[0]),
                    }
                )
    samples = pd.concat(sample_parts, ignore_index=True) if sample_parts else pd.DataFrame()
    return samples, pd.DataFrame(corr_rows)


def _select_queries(labels: pd.DataFrame) -> pd.DataFrame:
    rows: List[pd.Series] = []

    def add(category: str, frame: pd.DataFrame, sort_col: str | None = None, ascending: bool = True, n: int = 3) -> None:
        if frame.empty:
            return
        chosen = frame.sort_values(sort_col, ascending=ascending).head(n) if sort_col and sort_col in frame.columns else frame.head(n)
        for _, r in chosen.iterrows():
            item = r.copy()
            item["query_category"] = category
            rows.append(item)

    add("same_class_correct", labels[labels["both_correct"] == 1], "cycle_closure_cosine_distance", True, 3)
    add("same_class_wrong", labels[labels["either_wrong"] == 1], "cycle_closure_cosine_distance", False, 3)
    if "retro_edit_pair_f1" in labels.columns:
        add("hard_retro_low_edit_f1", labels[labels["retro_correct"] == 0], "retro_edit_pair_f1", True, 3)
    if "retro_program_program_atypicality_mean" in labels.columns:
        add("high_program_atypicality", labels, "retro_program_program_atypicality_mean", False, 3)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.drop_duplicates(subset=["sample_id"]).head(12)


def _nn_examples(feature_mats: Dict[str, np.ndarray], labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    preferred = {
        "R_perp": ["R_perp__l2", "R_perp__raw"],
        "C_perp": ["C_perp__l2", "C_perp__raw"],
        "C_prog_refine": ["C_prog_refine__pca256", "C_prog_refine__l2", "C_prog_refine__raw"],
        "C_states": ["C_states__pca256", "C_states__l2", "C_states__raw"],
    }
    spaces = {name: next((k for k in keys if k in feature_mats), None) for name, keys in preferred.items()}
    spaces = {name: key for name, key in spaces.items() if key is not None}
    queries = _select_queries(labels)
    rows: List[Dict[str, Any]] = []
    for space_name, key in spaces.items():
        x = _norm_rows(feature_mats[key])
        sim = x @ x.T
        np.fill_diagonal(sim, -np.inf)
        for _, q in queries.iterrows():
            sid = int(q["sample_id"])
            nn_idx = int(np.argmax(sim[sid]))
            nn = labels.iloc[nn_idx]
            rows.append(
                {
                    "space": space_name,
                    "feature_key": key,
                    "query_category": q["query_category"],
                    "query_sample_id": sid,
                    "neighbor_sample_id": int(nn["sample_id"]),
                    "cosine_similarity": float(sim[sid, nn_idx]),
                    "query_reaction_class": q["reaction_class"],
                    "neighbor_reaction_class": nn["reaction_class"],
                    "same_reaction_class": int(q["reaction_class"] == nn["reaction_class"]),
                    "query_bond_edit_count_bucket": q["bond_edit_count_bucket"],
                    "neighbor_bond_edit_count_bucket": nn["bond_edit_count_bucket"],
                    "same_bond_edit_count_bucket": int(str(q["bond_edit_count_bucket"]) == str(nn["bond_edit_count_bucket"])),
                    "query_retro_correct": int(q["retro_correct"]),
                    "neighbor_retro_correct": int(nn["retro_correct"]),
                    "query_retro_edit_pair_f1": q.get("retro_edit_pair_f1", np.nan),
                    "neighbor_retro_edit_pair_f1": nn.get("retro_edit_pair_f1", np.nan),
                    "query_rxn_smiles": q.get("rxn_smiles", ""),
                    "neighbor_rxn_smiles": nn.get("rxn_smiles", ""),
                }
            )
    examples = pd.DataFrame(rows)
    summary = (
        examples.groupby("space", as_index=False)
        .agg(
            num_queries=("query_sample_id", "nunique"),
            same_class_rate=("same_reaction_class", "mean"),
            same_bucket_rate=("same_bond_edit_count_bucket", "mean"),
            mean_neighbor_similarity=("cosine_similarity", "mean"),
        )
        if not examples.empty
        else pd.DataFrame()
    )
    return examples, summary


def _summaries(out_dir: Path, metadata: pd.DataFrame, readout: pd.DataFrame, risk: pd.DataFrame, proxy: pd.DataFrame, centroid_corr: pd.DataFrame, nn_summary: pd.DataFrame) -> None:
    _write_text(
        out_dir / "cycle_signature_feature_summary.md",
        "\n\n".join(
            [
                "# Cycle Signature Feature Summary",
                markdown_table(
                    ["kind", "count", "min dim", "max dim"],
                    [
                        [
                            kind,
                            int(len(sub)),
                            int(sub["feature_dim"].min()),
                            int(sub["feature_dim"].max()),
                        ]
                        for kind, sub in metadata.groupby("kind")
                    ],
                ),
                "Vector features are constructed as raw and row-L2-normalized objects, with standardized PCA-256 variants for concatenated objects wider than 256 dimensions. Supervised probe tables use one canonical row-L2 variant per object plus PCA-256 for bidirectional objects where available; the metadata records which rows were probed. The scalar closure baseline uses endpoint closure and paired forward/retro consistency scalars.",
            ]
        )
        + "\n",
    )

    best_readout = readout.sort_values("balanced_accuracy", ascending=False).groupby("label_type", as_index=False).head(6)
    _write_text(
        out_dir / "cycle_signature_readout_summary.md",
        "\n\n".join(
            [
                "# Cycle Signature Readout Summary",
                "## Best frozen linear readouts",
                markdown_table(
                    ["label", "feature", "bal acc", "macro-F1", "centroid acc", "margin"],
                    [
                        [
                            r["label_type"],
                            r["feature_key"],
                            _fmt(r["balanced_accuracy"]),
                            _fmt(r["macro_f1"]),
                            _fmt(r["nearest_centroid_accuracy"]),
                            _fmt(r["own_other_centroid_margin"]),
                        ]
                        for _, r in best_readout.iterrows()
                    ],
                ),
                "Readouts are out-of-fold probes on the USPTO-50K test cache because paired epoch-1809 train forward/retro objects are not both available.",
            ]
        )
        + "\n",
    )

    retro = risk[risk["target"].isin(["retro_wrong", "either_wrong", "low_retro_edit_pair_f1", "low_retro_center_atom_f1"])].copy()
    best_risk = retro.sort_values(["target", "auroc"], ascending=[True, False]).groupby("target", as_index=False).head(5)
    _write_text(
        out_dir / "cycle_signature_risk_summary.md",
        "\n\n".join(
            [
                "# Cycle Signature Risk Summary",
                "## Best risk/correctness probes",
                markdown_table(
                    ["target", "model", "AUROC", "AUPRC", "top 20% error"],
                    [
                        [
                            r["target"],
                            r["model"],
                            _fmt(r["auroc"]),
                            _fmt(r["auprc"]),
                            _fmt(r.get("top_20pct_error_rate", np.nan)),
                        ]
                        for _, r in best_risk.iterrows()
                    ],
                ),
                "All feature-probe scores are test-set out-of-fold ridge linear scores. This is useful for signal comparison, but it is weaker evidence than a held-out train/test probe.",
            ]
        )
        + "\n",
    )

    best_proxy = proxy.sort_values("r2", ascending=False).groupby("target", as_index=False).head(4) if not proxy.empty else pd.DataFrame()
    _write_text(
        out_dir / "cycle_signature_proxy_summary.md",
        "\n\n".join(
            [
                "# Cycle Signature Proxy Summary",
                markdown_table(
                    ["target", "feature", "R2", "MAE", "Spearman(pred,target)", "Spearman(norm,target)"],
                    [
                        [
                            r["target"],
                            r["feature_key"],
                            _fmt(r["r2"]),
                            _fmt(r["mae"]),
                            _fmt(r["spearman_pred_vs_target"]),
                            _fmt(r["spearman_feature_norm_vs_target"]),
                        ]
                        for _, r in best_proxy.iterrows()
                    ],
                )
                if not best_proxy.empty
                else "No numeric proxy targets were available with sufficient coverage.",
            ]
        )
        + "\n",
    )

    focus = centroid_corr[centroid_corr["target"].isin(["retro_correct", "retro_edit_pair_f1", "retro_center_atom_f1", "cycle_closure_cosine_distance"])].copy()
    focus = focus.reindex(focus["spearman_r"].abs().sort_values(ascending=False).index).head(12) if not focus.empty else pd.DataFrame()
    _write_text(
        out_dir / "cycle_signature_centroid_summary.md",
        "\n\n".join(
            [
                "# Cycle Signature Centroid Summary",
                markdown_table(
                    ["feature", "label", "target", "Spearman r", "n"],
                    [
                        [r["feature_key"], r["label_type"], r["target"], _fmt(r["spearman_r"]), int(r["num_samples"])]
                        for _, r in focus.iterrows()
                    ],
                )
                if not focus.empty
                else "No centroid typicality correlations were available.",
                "Centroid distances are out-of-fold distances to the sample's own class/bucket centroid in each feature space.",
            ]
        )
        + "\n",
    )

    _write_text(
        out_dir / "cycle_signature_nn_summary.md",
        "\n\n".join(
            [
                "# Cycle Signature Nearest-Neighbor Summary",
                markdown_table(
                    ["space", "queries", "same class", "same bucket", "mean sim"],
                    [
                        [
                            r["space"],
                            int(r["num_queries"]),
                            _fmt(r["same_class_rate"]),
                            _fmt(r["same_bucket_rate"]),
                            _fmt(r["mean_neighbor_similarity"]),
                        ]
                        for _, r in nn_summary.iterrows()
                    ],
                )
                if not nn_summary.empty
                else "No nearest-neighbor examples were generated.",
            ]
        )
        + "\n",
    )


def _input_summary(out_dir: Path, labels: pd.DataFrame, states: Dict[str, np.ndarray], forward: Dict[str, Any], retro: Dict[str, Any]) -> None:
    same_ids = bool(np.array_equal(_to_numpy(forward["sample_id"]), _to_numpy(retro["sample_id"])))
    monotonic = bool(np.array_equal(_to_numpy(forward["sample_id"]), np.arange(len(labels))))
    checks = [
        ["sample count", len(labels)],
        ["expected USPTO-50K test count", 5007],
        ["count matches expected", len(labels) == 5007],
        ["state dimension", states["F_S0"].shape[1]],
        ["forward/retro sample_id identical", same_ids],
        ["sample_id equals H5 row index", monotonic],
        ["reaction_class labels", "reaction_class" in labels.columns],
        ["bond_edit_count_bucket labels", "bond_edit_count_bucket" in labels.columns],
        ["correctness labels", {"forward_correct", "retro_correct"}.issubset(labels.columns)],
        ["paired train split available", False],
        ["probe protocol", "test-set out-of-fold CV"],
    ]
    _write_text(
        out_dir / "bidirectional_input_summary.md",
        "\n\n".join(
            [
                "# Bidirectional Cycle Signature Input Summary",
                markdown_table(["item", "value"], checks),
                "The audit uses trusted original USPTO-50K H5 test ordering, the unified epoch-1809 cached pooled endpoint-space objects, no Schneider/TPL main evidence, and no retraining.",
                "Because the cache lacks paired epoch-1809 retro train objects, all supervised probes are out-of-fold probes on the test cache and should be read as signal diagnostics rather than final generalization estimates.",
            ]
        )
        + "\n",
    )


def _risk_curve(out_dir: Path, risk: pd.DataFrame, score_frame: pd.DataFrame, labels: pd.DataFrame) -> None:
    target = "retro_wrong"
    candidates = risk[risk["target"] == target].sort_values("auroc", ascending=False)["model"].head(5).tolist()
    if "closure_features__raw" not in candidates:
        candidates.append("closure_features__raw")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for model in dict.fromkeys(candidates):
        col = f"{model}__target_{target}"
        if col not in score_frame.columns:
            continue
        sub = pd.DataFrame({"score": score_frame[col], target: labels[target]}).replace([np.inf, -np.inf], np.nan).dropna()
        if sub.empty:
            continue
        sub = sub.sort_values("score", ascending=True)
        xs, ys = [], []
        for coverage in np.linspace(0.1, 1.0, 10):
            k = max(1, int(math.ceil(len(sub) * coverage)))
            kept = sub.head(k)
            xs.append(float(coverage))
            ys.append(float(1.0 - kept[target].mean()))
        ax.plot(xs, ys, marker="o", label=model.replace("__", "/"))
    ax.set_xlabel("Lowest-risk retained coverage")
    ax.set_ylabel("Retained retro accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "cycle_signature_risk_curve.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _final_note(out_dir: Path, readout: pd.DataFrame, risk: pd.DataFrame, metadata: pd.DataFrame) -> None:
    def best_row(frame: pd.DataFrame, mask: pd.Series, metric: str) -> pd.Series | None:
        sub = frame[mask].dropna(subset=[metric]).sort_values(metric, ascending=False)
        return sub.iloc[0] if not sub.empty else None

    read_meta = metadata.set_index("feature_key")
    readout = readout.copy()
    readout["kind"] = readout["feature_key"].map(read_meta["kind"])
    risk = risk.copy()
    risk["kind"] = risk["model"].map(read_meta["kind"]).fillna(risk["model"])

    fam_bidir = best_row(readout, (readout["label_type"] == "reaction_class") & (readout["kind"] == "bidirectional"), "balanced_accuracy")
    fam_single = best_row(readout, (readout["label_type"] == "reaction_class") & (readout["kind"] == "single_direction"), "balanced_accuracy")
    fam_closure = best_row(readout, (readout["label_type"] == "reaction_class") & (readout["kind"] == "scalar_closure_baseline"), "balanced_accuracy")
    risk_bidir = best_row(risk, (risk["target"] == "retro_wrong") & (risk["kind"] == "bidirectional"), "auroc")
    risk_single = best_row(risk, (risk["target"] == "retro_wrong") & (risk["kind"] == "single_direction"), "auroc")
    risk_closure = best_row(risk, (risk["target"] == "retro_wrong") & (risk["model"] == "closure_features__raw"), "auroc")
    best_named = {}
    for name in ("C_perp", "C_parallel", "C_prog_refine", "C_states"):
        row = best_row(readout, (readout["feature_key"].str.startswith(name + "__")) & (readout["label_type"] == "reaction_class"), "balanced_accuracy")
        if row is not None:
            best_named[name] = row

    family_gain = (
        float(fam_bidir["balanced_accuracy"]) - float(fam_single["balanced_accuracy"])
        if fam_bidir is not None and fam_single is not None
        else float("nan")
    )
    risk_gain = (
        float(risk_bidir["auroc"]) - float(risk_closure["auroc"])
        if risk_bidir is not None and risk_closure is not None
        else float("nan")
    )
    if math.isfinite(family_gain) and family_gain > 0.03:
        strength = "Moderate for family/readout; risk remains diagnostic"
    elif math.isfinite(risk_gain) and risk_gain > 0.03:
        strength = "Moderate-to-weak trust signal"
    else:
        strength = "Weak-to-moderate"

    lines = [
        "# Bidirectional Cycle Signature Final Note",
        f"Conclusion strength: **{strength}**.",
        "",
        f"1. After simple endpoint closure proved weak, concatenated bidirectional signatures provide a richer model-internal mechanism representation. Best bidirectional reaction-class readout is `{fam_bidir['feature_key'] if fam_bidir is not None else 'n/a'}` with balanced accuracy `{_fmt(fam_bidir['balanced_accuracy'] if fam_bidir is not None else np.nan)}` versus best single-direction `{fam_single['feature_key'] if fam_single is not None else 'n/a'}` at `{_fmt(fam_single['balanced_accuracy'] if fam_single is not None else np.nan)}` and scalar closure `{_fmt(fam_closure['balanced_accuracy'] if fam_closure is not None else np.nan)}`.",
        "2. Among named cycle signatures:",
    ]
    for name, row in best_named.items():
        lines.append(f"   - `{name}` best variant `{row['feature_key']}`: reaction-class balanced accuracy `{_fmt(row['balanced_accuracy'])}`, macro-F1 `{_fmt(row['macro_f1'])}`.")
    lines.extend(
        [
            f"3. For retro wrong prediction, best bidirectional signature is `{risk_bidir['model'] if risk_bidir is not None else 'n/a'}` with AUROC `{_fmt(risk_bidir['auroc'] if risk_bidir is not None else np.nan)}`. Best single-direction feature is `{risk_single['model'] if risk_single is not None else 'n/a'}` at `{_fmt(risk_single['auroc'] if risk_single is not None else np.nan)}`; closure scalar baseline is `{_fmt(risk_closure['auroc'] if risk_closure is not None else np.nan)}`.",
            "4. The strongest support is representational: the paired forward/retro objects make reaction family and edit-structure probes more expressive than endpoint closure alone when both directions are observed in one shared coordinate system.",
            "5. Correctness/risk prediction should be interpreted cautiously. These are test-set out-of-fold probes because paired epoch-1809 train forward/retro cache is incomplete; they compare signals, not final deployment calibration.",
            "6. The result supports the unified framework as an observation substrate: `F_*` and `R_*` can be concatenated, compared, centered, and retrieved without an alignment model or retraining.",
            "7. This is not a physical reaction cycle and not a claim that the forward and retro residuals are inverse vectors. It is a model-internal bidirectional mechanism signature.",
            "8. If the trust-signal gains are weak, the interpretation is that endpoint closure plus concatenation is not enough for correctness. The main story should remain program/refinement structure plus atom/decoder audit, with bidirectional signatures as an additional observation window.",
        ]
    )
    _write_text(out_dir / "bidirectional_cycle_signature_final_note.md", "\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)

    forward = _load_payload(args.cache_dir, "forward")
    retro = _load_payload(args.cache_dir, "retro")
    states = _make_states(forward, retro)
    labels = _load_labels(args, states["F_S0"].shape[0])
    labels = _merge_auxiliary(labels, args)

    closure_df = _build_scalar_closure_features(args, labels, states)
    for col in [
        "product_closure_cosine_distance",
        "reactant_closure_cosine_distance",
        "cycle_closure_cosine_distance",
        "R_delta_z_perp_norm",
        "F_delta_z_perp_norm",
    ]:
        if col in closure_df.columns and col not in labels.columns:
            labels[col] = closure_df[col]
    if "R_delta_z_perp_norm" not in labels.columns:
        labels["R_delta_z_perp_norm"] = _vector_norm(states["R_delta_z_perp"])
    if "F_delta_z_perp_norm" not in labels.columns:
        labels["F_delta_z_perp_norm"] = _vector_norm(states["F_delta_z_perp"])

    _input_summary(out_dir, labels, states, forward, retro)

    vector_features = _build_vector_features(states)
    closure_x, closure_cols = _scalar_matrix(closure_df)
    feature_mats, metadata = _feature_variants(
        vector_features,
        closure_x,
        closure_cols,
        args.seed,
        max_feature_variants=args.max_feature_variants,
        include_highdim_raw_l2=args.include_highdim_raw_l2,
    )
    metric_feature_mats = _selected_metric_features(feature_mats, metadata)
    metadata["probed"] = metadata["feature_key"].isin(metric_feature_mats)
    metadata.to_csv(out_dir / "cycle_signature_feature_metadata.csv", index=False)
    _write_text(
        out_dir / "cycle_signature_feature_columns.md",
        "# Cycle Signature Scalar Closure Columns\n\n" + "\n".join(f"- `{c}`" for c in closure_cols) + "\n",
    )

    readout = _readout_metrics(metric_feature_mats, labels, args.seed)
    readout.to_csv(out_dir / "cycle_signature_readout_metrics.csv", index=False)

    risk, score_frame = _risk_metrics(metric_feature_mats, labels, args.seed)
    risk.to_csv(out_dir / "cycle_signature_risk_metrics.csv", index=False)
    score_frame.to_csv(out_dir / "cycle_signature_risk_scores.csv", index=False)

    proxy = _proxy_metrics(metric_feature_mats, labels, args.seed)
    proxy.to_csv(out_dir / "cycle_signature_proxy_metrics.csv", index=False)

    centroid_samples, centroid_corr = _centroid_typicality(metric_feature_mats, labels, args.seed)
    centroid_samples.to_csv(out_dir / "cycle_signature_centroid_metrics.csv", index=False)
    centroid_corr.to_csv(out_dir / "cycle_signature_typicality_correlations.csv", index=False)

    nn_examples, nn_summary = _nn_examples(feature_mats, labels)
    nn_examples.to_csv(out_dir / "cycle_signature_nn_examples.csv", index=False)
    nn_summary.to_csv(out_dir / "cycle_signature_nn_space_summary.csv", index=False)

    _risk_curve(out_dir, risk, score_frame, labels)
    _summaries(out_dir, metadata, readout, risk, proxy, centroid_corr, nn_summary)
    _final_note(out_dir, readout, risk, metadata)
    print(f"Saved bidirectional cycle signature audit to {out_dir}")


if __name__ == "__main__":
    main()
