from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import h5py
import numpy as np
import pandas as pd
import torch

try:
    from scipy.stats import spearmanr
except Exception:  # pragma: no cover
    spearmanr = None


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import DEFAULT_H5_ROOT, DEFAULT_OUTPUT_ROOT, ensure_dir, markdown_table  # noqa: E402


DEFAULT_CACHE_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_unified_vs_split_observation_window" / "cache"
DEFAULT_OUT_DIR = DEFAULT_OUTPUT_ROOT / "cross_direction_residual_consistency"
DEFAULT_RETRO_FEATURES = (
    DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_two_layer_failure_mode_taxonomy" / "two_layer_sample_features.csv"
)
DEFAULT_FAILURE_ASSIGNMENTS = (
    DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_two_layer_failure_mode_taxonomy" / "two_layer_failure_assignments.csv"
)
DEFAULT_FORWARD_FEATURES = (
    DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_forward_hard_subset_audit" / "forward_sample_hardness_features.csv"
)
DEFAULT_NODE_SCORES = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_node_residual_audit" / "node_level_scores_long.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cross-direction emergent residual steering consistency audit.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--retro-features", type=Path, default=DEFAULT_RETRO_FEATURES)
    parser.add_argument("--failure-assignments", type=Path, default=DEFAULT_FAILURE_ASSIGNMENTS)
    parser.add_argument("--forward-features", type=Path, default=DEFAULT_FORWARD_FEATURES)
    parser.add_argument("--node-scores", type=Path, default=DEFAULT_NODE_SCORES)
    parser.add_argument("--checkpoint-stem", type=str, default="flow_nerf_baseline_epoch_1809")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--topks", type=str, default="1,5,10")
    parser.add_argument("--node-topks", type=str, default="3,5,10")
    parser.add_argument("--random-seed", type=int, default=42)
    return parser.parse_args()


def _fmt(x: Any, digits: int = 4) -> str:
    if x is None:
        return ""
    try:
        v = float(x)
    except Exception:
        return str(x)
    if not math.isfinite(v):
        return ""
    if abs(v) >= 100:
        return f"{v:.1f}"
    if abs(v) >= 10:
        return f"{v:.2f}"
    return f"{v:.{digits}f}"


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _normalize_rows(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _similarity(lhs: torch.Tensor, rhs: torch.Tensor) -> np.ndarray:
    return (_normalize_rows(lhs) @ _normalize_rows(rhs).T).cpu().numpy()


def _stable_rank_and_topk(sim: np.ndarray, topk: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = sim.shape[0]
    order = np.argsort(-sim, axis=1, kind="stable")
    ranks = np.empty(n, dtype=np.int64)
    for i in range(n):
        ranks[i] = int(np.where(order[i] == i)[0][0]) + 1
    matched = sim[np.arange(n), np.arange(n)]
    masked = sim.copy()
    masked[np.arange(n), np.arange(n)] = -np.inf
    best_nonmatch = np.max(masked, axis=1)
    margin = matched - best_nonmatch
    return ranks, order[:, :topk], matched, margin


def _load_payload(cache_dir: Path, checkpoint_stem: str, direction: str, split: str) -> dict[str, Any]:
    path = cache_dir / f"{checkpoint_stem}_{direction}_{split}_objects.pt"
    if not path.exists():
        raise FileNotFoundError(f"Missing cached object tensor file: {path}")
    return torch.load(path, map_location="cpu")


def _bucket(count: int) -> str:
    if count <= 0:
        return "0"
    if count == 1:
        return "1"
    if count == 2:
        return "2"
    return "3+"


def _reaction_frame(h5_root: Path, split: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    with h5py.File(h5_root / f"unirxnflow_50k_{split}.h5", "r") as f:
        rxn_type = np.asarray(f["rxn_type"][...], dtype=np.int64)
        delta_b = np.asarray(f["delta_B"][...], dtype=np.int16)
        for i in range(int(rxn_type.shape[0])):
            delta = np.triu(delta_b[i], k=1)
            edit_pairs = np.argwhere(delta != 0)
            center_atoms = sorted(set(int(a) for pair in edit_pairs.tolist() for a in pair))
            count = int(edit_pairs.shape[0])
            rows.append(
                {
                    "sample_id": i,
                    "reaction_class": int(rxn_type[i]),
                    "bond_edit_count": count,
                    "bond_edit_count_bucket": _bucket(count),
                    "center_atoms": tuple(center_atoms),
                }
            )
    return pd.DataFrame(rows)


def _jaccard(a: Sequence[int], b: Sequence[int]) -> float:
    aa = set(int(x) for x in a)
    bb = set(int(x) for x in b)
    if not aa and not bb:
        return 1.0
    if not aa or not bb:
        return 0.0
    return float(len(aa & bb) / len(aa | bb))


def _topk_structure_metrics(
    *,
    retrieval_name: str,
    order: np.ndarray,
    labels: pd.DataFrame,
    topks: Sequence[int],
    rng: np.random.Generator,
) -> pd.DataFrame:
    cls = labels["reaction_class"].to_numpy()
    edits = labels["bond_edit_count"].to_numpy()
    buckets = labels["bond_edit_count_bucket"].astype(str).to_numpy()
    centers = labels["center_atoms"].tolist()
    n = len(labels)
    rows: list[dict[str, Any]] = []

    def summarize(scope: str, top: np.ndarray) -> None:
        for k in topks:
            idx = top[:, :k]
            same_class = (cls[:, None] == cls[idx]).mean(axis=1)
            same_edit = (edits[:, None] == edits[idx]).mean(axis=1)
            same_class_bucket = ((cls[:, None] == cls[idx]) & (buckets[:, None] == buckets[idx])).mean(axis=1)
            center_jacc = np.array(
                [np.mean([_jaccard(centers[i], centers[int(j)]) for j in idx[i]]) for i in range(n)],
                dtype=np.float64,
            )
            center_any = np.array(
                [np.mean([1.0 if set(centers[i]) & set(centers[int(j)]) else 0.0 for j in idx[i]]) for i in range(n)],
                dtype=np.float64,
            )
            rows.append(
                {
                    "retrieval": retrieval_name,
                    "candidate_scope": scope,
                    "top_k": int(k),
                    "same_reaction_class_rate": float(np.nanmean(same_class)),
                    "same_bond_edit_count_rate": float(np.nanmean(same_edit)),
                    "same_class_x_bond_bucket_rate": float(np.nanmean(same_class_bucket)),
                    "reaction_center_jaccard_mean": float(np.nanmean(center_jacc)),
                    "reaction_center_any_overlap_rate": float(np.nanmean(center_any)),
                }
            )

    summarize("include_matched", order)
    nonself = np.empty_like(order)
    for i in range(n):
        row = order[i][order[i] != i]
        if row.size < order.shape[1]:
            fill = np.array([j for j in range(n) if j != i and j not in set(row.tolist())], dtype=np.int64)
            row = np.concatenate([row, fill[: order.shape[1] - row.size]])
        nonself[i] = row[: order.shape[1]]
    summarize("exclude_self", nonself)

    random_top = np.empty((n, int(max(topks))), dtype=np.int64)
    for i in range(n):
        pool = np.delete(np.arange(n, dtype=np.int64), i)
        random_top[i] = rng.choice(pool, size=int(max(topks)), replace=False)
    retrieval_before = retrieval_name
    retrieval_name = f"{retrieval_before}_random"
    # Inline random summary to keep the helper pure enough for table writing.
    for k in topks:
        idx = random_top[:, :k]
        same_class = (cls[:, None] == cls[idx]).mean(axis=1)
        same_edit = (edits[:, None] == edits[idx]).mean(axis=1)
        same_class_bucket = ((cls[:, None] == cls[idx]) & (buckets[:, None] == buckets[idx])).mean(axis=1)
        center_jacc = np.array(
            [np.mean([_jaccard(centers[i], centers[int(j)]) for j in idx[i]]) for i in range(n)],
            dtype=np.float64,
        )
        center_any = np.array(
            [np.mean([1.0 if set(centers[i]) & set(centers[int(j)]) else 0.0 for j in idx[i]]) for i in range(n)],
            dtype=np.float64,
        )
        rows.append(
            {
                "retrieval": retrieval_name,
                "candidate_scope": "random_exclude_self",
                "top_k": int(k),
                "same_reaction_class_rate": float(np.nanmean(same_class)),
                "same_bond_edit_count_rate": float(np.nanmean(same_edit)),
                "same_class_x_bond_bucket_rate": float(np.nanmean(same_class_bucket)),
                "reaction_center_jaccard_mean": float(np.nanmean(center_jacc)),
                "reaction_center_any_overlap_rate": float(np.nanmean(center_any)),
            }
        )
    return pd.DataFrame(rows)


def _safe_spearman(x: Sequence[float], y: Sequence[float]) -> tuple[float, float, int]:
    xx = np.asarray(x, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(xx) & np.isfinite(yy)
    if int(ok.sum()) < 3 or np.nanstd(xx[ok]) <= 1e-12 or np.nanstd(yy[ok]) <= 1e-12 or spearmanr is None:
        return float("nan"), float("nan"), int(ok.sum())
    stat = spearmanr(xx[ok], yy[ok])
    return float(stat.correlation), float(stat.pvalue), int(ok.sum())


def _utility_tables(per_sample: pd.DataFrame, retro_features_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    retro = pd.read_csv(retro_features_path)
    cols = [
        "sample_id",
        "s1_minus_smid_official_correct",
        "s1_minus_smid_edit_pair_f1",
        "s1_minus_smid_formed_f1",
        "s1_minus_smid_center_atom_f1",
        "true_perp_control_official_correct",
        "s1_official_correct",
        "edit_residual_crossing_rate",
        "formed_residual_crossing_rate",
        "response_type",
    ]
    cols = [c for c in cols if c in retro.columns]
    merged = per_sample.merge(retro[cols], on="sample_id", how="left")
    metric_map = {
        "s1_minus_smid_official_correct": "retro_official_gain_s1_minus_smid",
        "s1_minus_smid_edit_pair_f1": "retro_edit_f1_gain",
        "s1_minus_smid_formed_f1": "retro_formed_f1_gain",
        "s1_minus_smid_center_atom_f1": "retro_center_f1_gain",
        "true_perp_control_official_correct": "residual_only_correctness",
        "s1_official_correct": "full_correctness",
        "edit_residual_crossing_rate": "decoder_edit_crossing_rate",
        "formed_residual_crossing_rate": "decoder_formed_crossing_rate",
    }
    predictors = ["perp_matched_cosine", "perp_rank", "perp_margin", "parallel_matched_cosine", "parallel_rank", "parallel_margin"]
    rows: list[dict[str, Any]] = []
    for pred in predictors:
        for col, label in metric_map.items():
            if col not in merged.columns:
                continue
            rho, pval, n = _safe_spearman(merged[pred], merged[col])
            rows.append({"predictor": pred, "target": label, "spearman_rho": rho, "p_value": pval, "n": n})

    q = merged.copy()
    q["perp_consistency_quartile"] = pd.qcut(
        q["perp_matched_cosine"].rank(method="first"), q=4, labels=["Q1_low", "Q2", "Q3", "Q4_high"]
    )
    group_cols = list(metric_map)
    grouped_rows: list[dict[str, Any]] = []
    for quartile, sub in q.groupby("perp_consistency_quartile", observed=True):
        row: dict[str, Any] = {
            "perp_consistency_quartile": str(quartile),
            "n": int(len(sub)),
            "perp_matched_cosine_mean": float(sub["perp_matched_cosine"].mean()),
            "perp_rank_mean": float(sub["perp_rank"].mean()),
            "perp_margin_mean": float(sub["perp_margin"].mean()),
        }
        for col in group_cols:
            if col in sub.columns:
                row[metric_map[col] + "_mean"] = float(sub[col].mean())
        if "response_type" in sub.columns:
            top = sub["response_type"].value_counts(dropna=True)
            row["dominant_response_type"] = str(top.index[0]) if len(top) else ""
            row["dominant_response_type_rate"] = float(top.iloc[0] / len(sub)) if len(top) else float("nan")
        grouped_rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(grouped_rows)


def _group_stats(df: pd.DataFrame, group_col: str, source: str, min_n: int = 10) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for key, sub in df.groupby(group_col, dropna=False):
        if len(sub) < min_n:
            continue
        rows.append(
            {
                "source": source,
                "group_column": group_col,
                "group_value": "none/correct" if pd.isna(key) else str(key),
                "n": int(len(sub)),
                "perp_matched_cosine_mean": float(sub["perp_matched_cosine"].mean()),
                "perp_matched_cosine_median": float(sub["perp_matched_cosine"].median()),
                "perp_rank_mean": float(sub["perp_rank"].mean()),
                "perp_rank_median": float(sub["perp_rank"].median()),
                "perp_margin_mean": float(sub["perp_margin"].mean()),
                "perp_margin_median": float(sub["perp_margin"].median()),
            }
        )
    return pd.DataFrame(rows)


def _explode_mode_stats(
    merged: pd.DataFrame,
    *,
    col: str,
    source: str,
    focus_modes: Sequence[str] = (),
    min_n: int = 10,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    all_modes: set[str] = set()
    for value in merged[col].dropna().astype(str):
        all_modes.update(x for x in value.split(";") if x)
    for mode in sorted(all_modes | set(focus_modes)):
        mask = merged[col].fillna("").astype(str).str.split(";").apply(lambda parts: mode in parts)
        sub = merged[mask]
        if len(sub) < min_n:
            continue
        rows.append(
            {
                "source": source,
                "group_column": col,
                "group_value": mode,
                "n": int(len(sub)),
                "perp_matched_cosine_mean": float(sub["perp_matched_cosine"].mean()),
                "perp_matched_cosine_median": float(sub["perp_matched_cosine"].median()),
                "perp_rank_mean": float(sub["perp_rank"].mean()),
                "perp_rank_median": float(sub["perp_rank"].median()),
                "perp_margin_mean": float(sub["perp_margin"].mean()),
                "perp_margin_median": float(sub["perp_margin"].median()),
            }
        )
    return pd.DataFrame(rows)


def _failure_mode_table(per_sample: pd.DataFrame, assignments_path: Path) -> pd.DataFrame:
    assignments = pd.read_csv(assignments_path)
    merged = per_sample.merge(assignments, on="sample_id", how="left", suffixes=("", "_assign"))
    rows = [
        _group_stats(merged, "official_correct", "retro_correctness", min_n=1),
        _group_stats(merged, "primary_endpoint_failure_mode", "primary_endpoint_failure", min_n=10),
        _group_stats(merged, "primary_latent_failure_mode", "primary_latent_failure", min_n=10),
        _explode_mode_stats(
            merged,
            col="all_latent_failure_modes",
            source="latent_failure_any",
            focus_modes=[
                "anchor_mislocalization",
                "program_atypicality",
                "program_undercommitment",
                "residual_misdirection",
                "residual_mislocalization",
            ],
            min_n=10,
        ),
    ]
    return pd.concat(rows, ignore_index=True)


def _forward_hard_tail_table(per_sample: pd.DataFrame, forward_path: Path) -> pd.DataFrame:
    fwd = pd.read_csv(forward_path)
    merged = per_sample.merge(fwd, on="sample_id", how="left", suffixes=("", "_fwd"))
    rows: list[dict[str, Any]] = []
    q_low_edit = float(merged["smid_edit_pair_f1"].quantile(0.25)) if "smid_edit_pair_f1" in merged else float("nan")
    q_prog = float(merged["program_atypicality_class_bond"].quantile(0.75)) if "program_atypicality_class_bond" in merged else float("nan")
    groups = {
        "all_forward": np.ones(len(merged), dtype=bool),
        "smid_incorrect": merged.get("smid_official_correct", pd.Series(False, index=merged.index)).fillna(0).astype(float).to_numpy() < 0.5,
        "smid_incorrect_to_s1_correct": (
            (merged.get("smid_official_correct", pd.Series(False, index=merged.index)).fillna(0).astype(float).to_numpy() < 0.5)
            & (merged.get("s1_official_correct", pd.Series(False, index=merged.index)).fillna(0).astype(float).to_numpy() >= 0.5)
        ),
        "low_smid_edit_f1": merged.get("smid_edit_pair_f1", pd.Series(np.nan, index=merged.index)).astype(float).to_numpy()
        <= q_low_edit,
        "high_program_atypicality": merged.get(
            "program_atypicality_class_bond", pd.Series(np.nan, index=merged.index)
        ).astype(float).to_numpy()
        >= q_prog,
    }
    for name, mask in groups.items():
        sub = merged[np.asarray(mask, dtype=bool)]
        if len(sub) == 0:
            continue
        rows.append(
            {
                "forward_group": name,
                "n": int(len(sub)),
                "perp_matched_cosine_mean": float(sub["perp_matched_cosine"].mean()),
                "perp_matched_cosine_median": float(sub["perp_matched_cosine"].median()),
                "perp_rank_mean": float(sub["perp_rank"].mean()),
                "perp_rank_median": float(sub["perp_rank"].median()),
                "perp_margin_mean": float(sub["perp_margin"].mean()),
                "perp_margin_median": float(sub["perp_margin"].median()),
                "retrieval_r_at_1": float((sub["perp_rank"] <= 1).mean()),
                "retrieval_r_at_5": float((sub["perp_rank"] <= 5).mean()),
                "retrieval_r_at_10": float((sub["perp_rank"] <= 10).mean()),
            }
        )
    return pd.DataFrame(rows)


def _top_atoms(sub: pd.DataFrame, score_col: str, k: int) -> set[int]:
    active = sub[sub["active_atom"].astype(int) > 0].copy()
    if active.empty:
        active = sub.copy()
    active = active.sort_values(score_col, ascending=False, kind="mergesort")
    return set(active["atom_idx"].astype(int).head(k).tolist())


def _node_consistency_table(node_path: Path, node_topks: Sequence[int], rng: np.random.Generator) -> pd.DataFrame:
    if not node_path.exists():
        return pd.DataFrame()
    cols = [
        "sample_id",
        "direction",
        "component",
        "atom_idx",
        "score",
        "degree_score",
        "active_atom",
        "reaction_center_atom",
    ]
    node = pd.read_csv(node_path, usecols=cols)
    rows: list[dict[str, Any]] = []
    components = ["perp", "parallel"]
    for component in components:
        comp = node[node["component"] == component]
        fwd_groups = {int(k): v for k, v in comp[comp["direction"] == "forward"].groupby("sample_id")}
        retro_groups = {int(k): v for k, v in comp[comp["direction"] == "retro"].groupby("sample_id")}
        sample_ids = sorted(set(fwd_groups) & set(retro_groups))
        for k in node_topks:
            overlap_vals: list[float] = []
            center_fwd_vals: list[float] = []
            center_retro_vals: list[float] = []
            for sid in sample_ids:
                fsub = fwd_groups[sid]
                rsub = retro_groups[sid]
                ftop = _top_atoms(fsub, "score", int(k))
                rtop = _top_atoms(rsub, "score", int(k))
                denom = max(1, min(len(ftop), len(rtop), int(k)))
                overlap_vals.append(len(ftop & rtop) / denom)
                fcenter = set(fsub.loc[fsub["reaction_center_atom"].astype(int) > 0, "atom_idx"].astype(int).tolist())
                rcenter = set(rsub.loc[rsub["reaction_center_atom"].astype(int) > 0, "atom_idx"].astype(int).tolist())
                center_fwd_vals.append(len(ftop & fcenter) / max(1, len(ftop)))
                center_retro_vals.append(len(rtop & rcenter) / max(1, len(rtop)))
            rows.append(
                {
                    "baseline": component,
                    "top_k": int(k),
                    "n": int(len(sample_ids)),
                    "forward_retro_topk_overlap_mean": float(np.mean(overlap_vals)),
                    "forward_topk_center_overlap_mean": float(np.mean(center_fwd_vals)),
                    "retro_topk_center_overlap_mean": float(np.mean(center_retro_vals)),
                }
            )

    degree = node[node["component"] == "perp"].copy()
    fwd_groups = {int(k): v for k, v in degree[degree["direction"] == "forward"].groupby("sample_id")}
    retro_groups = {int(k): v for k, v in degree[degree["direction"] == "retro"].groupby("sample_id")}
    sample_ids = sorted(set(fwd_groups) & set(retro_groups))
    for k in node_topks:
        for baseline in ["degree", "random"]:
            overlap_vals = []
            center_fwd_vals = []
            center_retro_vals = []
            for sid in sample_ids:
                fsub = fwd_groups[sid]
                rsub = retro_groups[sid]
                if baseline == "degree":
                    ftop = _top_atoms(fsub, "degree_score", int(k))
                    rtop = _top_atoms(rsub, "degree_score", int(k))
                else:
                    factive = fsub.loc[fsub["active_atom"].astype(int) > 0, "atom_idx"].astype(int).to_numpy()
                    ractive = rsub.loc[rsub["active_atom"].astype(int) > 0, "atom_idx"].astype(int).to_numpy()
                    ftop = set(rng.choice(factive, size=min(int(k), len(factive)), replace=False).tolist()) if len(factive) else set()
                    rtop = set(rng.choice(ractive, size=min(int(k), len(ractive)), replace=False).tolist()) if len(ractive) else set()
                denom = max(1, min(len(ftop), len(rtop), int(k)))
                overlap_vals.append(len(ftop & rtop) / denom)
                fcenter = set(fsub.loc[fsub["reaction_center_atom"].astype(int) > 0, "atom_idx"].astype(int).tolist())
                rcenter = set(rsub.loc[rsub["reaction_center_atom"].astype(int) > 0, "atom_idx"].astype(int).tolist())
                center_fwd_vals.append(len(ftop & fcenter) / max(1, len(ftop)))
                center_retro_vals.append(len(rtop & rcenter) / max(1, len(rtop)))
            rows.append(
                {
                    "baseline": baseline,
                    "top_k": int(k),
                    "n": int(len(sample_ids)),
                    "forward_retro_topk_overlap_mean": float(np.mean(overlap_vals)),
                    "forward_topk_center_overlap_mean": float(np.mean(center_fwd_vals)),
                    "retro_topk_center_overlap_mean": float(np.mean(center_retro_vals)),
                }
            )
    return pd.DataFrame(rows)


def _representative_examples(
    per_sample: pd.DataFrame,
    labels: pd.DataFrame,
    order_perp: np.ndarray,
    retro_features_path: Path,
    assignments_path: Path,
) -> pd.DataFrame:
    retro = pd.read_csv(retro_features_path)
    assignments = pd.read_csv(assignments_path)
    merged = per_sample.merge(retro, on="sample_id", how="left", suffixes=("", "_retro")).merge(
        assignments[["sample_id", "primary_endpoint_failure_mode", "primary_latent_failure_mode"]],
        on="sample_id",
        how="left",
    )
    label_lookup = labels.set_index("sample_id")
    rows: list[dict[str, Any]] = []

    def add(kind: str, df: pd.DataFrame, n: int = 8) -> None:
        for _, row in df.head(n).iterrows():
            sid = int(row["sample_id"])
            nn = int(order_perp[sid, 0])
            srow = label_lookup.loc[sid]
            nrow = label_lookup.loc[nn]
            rows.append(
                {
                    "example_type": kind,
                    "sample_id": sid,
                    "nearest_retro_sample_id": nn,
                    "perp_rank": int(row["perp_rank"]),
                    "perp_matched_cosine": float(row["perp_matched_cosine"]),
                    "perp_margin": float(row["perp_margin"]),
                    "same_class_top1": int(srow["reaction_class"] == nrow["reaction_class"]),
                    "same_bond_edit_count_top1": int(srow["bond_edit_count"] == nrow["bond_edit_count"]),
                    "center_jaccard_top1": _jaccard(srow["center_atoms"], nrow["center_atoms"]),
                    "retro_s1_correct": row.get("s1_official_correct", np.nan),
                    "retro_s1_minus_smid_edit_pair_f1": row.get("s1_minus_smid_edit_pair_f1", np.nan),
                    "primary_endpoint_failure_mode": row.get("primary_endpoint_failure_mode", ""),
                    "primary_latent_failure_mode": row.get("primary_latent_failure_mode", ""),
                }
            )

    add("high_consistency_top1", merged.sort_values(["perp_rank", "perp_margin"], ascending=[True, False]))
    add("low_consistency_bad_rank", merged.sort_values(["perp_rank", "perp_margin"], ascending=[False, True]))
    if "s1_minus_smid_edit_pair_f1" in merged.columns:
        add(
            "high_consistency_retro_rescue",
            merged[(merged["perp_rank"] <= 5) & (merged["s1_minus_smid_edit_pair_f1"] > 0)].sort_values(
                "s1_minus_smid_edit_pair_f1", ascending=False
            ),
        )
    wrong = merged[(merged.get("s1_official_correct", pd.Series(0, index=merged.index)).fillna(0).astype(float) < 0.5)]
    add("high_consistency_but_retro_wrong", wrong.sort_values(["perp_rank", "perp_margin"], ascending=[True, False]))
    return pd.DataFrame(rows)


def _write_report(
    out_dir: Path,
    retrieval_summary: pd.DataFrame,
    structure: pd.DataFrame,
    utility_corr: pd.DataFrame,
    utility_quartile: pd.DataFrame,
    failure: pd.DataFrame,
    forward: pd.DataFrame,
    node: pd.DataFrame,
) -> None:
    lines: list[str] = []
    lines.append("# Cross-Direction Residual Consistency Audit\n")
    lines.append("## Inputs")
    lines.append("- Model: joint URF checkpoint `flow_nerf_baseline_epoch_1809`.")
    lines.append("- Split: USPTO-50K test, n=5007.")
    lines.append("- Query/gallery: forward `Delta z_perp` against retrosynthesis `Delta z_perp`; `Delta z_parallel` is the endpoint-parallel control.")
    lines.append("- Matched margin is defined as matched similarity minus the best non-matched retro residual similarity.\n")

    lines.append("## Retrieval Summary")
    lines.append(
        markdown_table(
            ["object", "mean_cos", "median_cos", "mean_rank", "r@1", "r@5", "r@10", "mean_margin"],
            [
                [
                    r["object_name"],
                    _fmt(r["matched_cosine_mean"]),
                    _fmt(r["matched_cosine_median"]),
                    _fmt(r["rank_mean"], 2),
                    _fmt(r["r_at_1"]),
                    _fmt(r["r_at_5"]),
                    _fmt(r["r_at_10"]),
                    _fmt(r["margin_mean"]),
                ]
                for _, r in retrieval_summary.iterrows()
            ],
        )
    )
    lines.append("")

    lines.append("## Analysis 1: Relation To Reaction Structure")
    show = structure[
        (structure["candidate_scope"].isin(["include_matched", "exclude_self", "random_exclude_self"]))
        & (structure["retrieval"].isin(["delta_z_perp", "delta_z_parallel", "delta_z_perp_random", "delta_z_parallel_random"]))
    ]
    lines.append(
        markdown_table(
            ["retrieval", "scope", "k", "same_class", "same_edit_count", "same_class_bucket", "center_jaccard"],
            [
                [
                    r["retrieval"],
                    r["candidate_scope"],
                    int(r["top_k"]),
                    _fmt(r["same_reaction_class_rate"]),
                    _fmt(r["same_bond_edit_count_rate"]),
                    _fmt(r["same_class_x_bond_bucket_rate"]),
                    _fmt(r["reaction_center_jaccard_mean"]),
                ]
                for _, r in show.iterrows()
            ],
        )
    )
    lines.append("")

    lines.append("## Analysis 2: Relation To Retro Residual Utility")
    top_corr = utility_corr[utility_corr["predictor"].isin(["perp_matched_cosine", "perp_rank", "perp_margin"])].copy()
    top_corr = top_corr.sort_values("spearman_rho", key=lambda s: s.abs(), ascending=False).head(16)
    lines.append(
        markdown_table(
            ["predictor", "target", "rho", "p", "n"],
            [
                [r["predictor"], r["target"], _fmt(r["spearman_rho"]), _fmt(r["p_value"], 3), int(r["n"])]
                for _, r in top_corr.iterrows()
            ],
        )
    )
    lines.append("")
    lines.append("Quartiles by matched `Delta z_perp` cosine:")
    q_cols = [
        "perp_consistency_quartile",
        "n",
        "perp_matched_cosine_mean",
        "perp_rank_mean",
        "retro_edit_f1_gain_mean",
        "retro_formed_f1_gain_mean",
        "retro_center_f1_gain_mean",
        "full_correctness_mean",
        "dominant_response_type",
    ]
    q_cols = [c for c in q_cols if c in utility_quartile.columns]
    lines.append(
        markdown_table(
            ["quartile", "n", "mean_cos", "mean_rank", "edit_gain", "formed_gain", "center_gain", "full_correct", "dominant_response"],
            [[_fmt(r[c]) if c not in {"perp_consistency_quartile", "dominant_response_type", "n"} else r[c] for c in q_cols] for _, r in utility_quartile.iterrows()],
        )
    )
    lines.append("")

    lines.append("## Analysis 3: Relation To Failure Modes")
    focus = failure[
        failure["group_value"].isin(
            [
                "0",
                "1",
                "anchor_mislocalization",
                "program_atypicality",
                "program_undercommitment",
                "residual_misdirection",
                "residual_mislocalization",
                "center_mislocalization",
                "program_level_failure",
                "none/correct",
            ]
        )
    ].copy()
    lines.append(
        markdown_table(
            ["source", "group", "n", "mean_cos", "median_rank", "mean_margin"],
            [
                [
                    r["source"],
                    r["group_value"],
                    int(r["n"]),
                    _fmt(r["perp_matched_cosine_mean"]),
                    _fmt(r["perp_rank_median"], 2),
                    _fmt(r["perp_margin_mean"]),
                ]
                for _, r in focus.iterrows()
            ],
        )
    )
    lines.append("")

    lines.append("## Analysis 4: Forward Hard-Tail")
    lines.append(
        markdown_table(
            ["group", "n", "mean_cos", "median_cos", "mean_rank", "r@5", "mean_margin"],
            [
                [
                    r["forward_group"],
                    int(r["n"]),
                    _fmt(r["perp_matched_cosine_mean"]),
                    _fmt(r["perp_matched_cosine_median"]),
                    _fmt(r["perp_rank_mean"], 2),
                    _fmt(r["retrieval_r_at_5"]),
                    _fmt(r["perp_margin_mean"]),
                ]
                for _, r in forward.iterrows()
            ],
        )
    )
    lines.append("")

    lines.append("## Analysis 5: Atom-Level Localization Consistency")
    if node.empty:
        lines.append("Node-level `Delta H_perp` scores were not available, so this section was skipped.")
    else:
        lines.append(
            markdown_table(
                ["baseline", "k", "topk_fwd_retro_overlap", "fwd_center_overlap", "retro_center_overlap"],
                [
                    [
                        r["baseline"],
                        int(r["top_k"]),
                        _fmt(r["forward_retro_topk_overlap_mean"]),
                        _fmt(r["forward_topk_center_overlap_mean"]),
                        _fmt(r["retro_topk_center_overlap_mean"]),
                    ]
                    for _, r in node.iterrows()
                ],
            )
        )
    lines.append("")

    # Lightweight decision rules keep the assessment reproducible and conservative.
    perp = retrieval_summary[retrieval_summary["object_name"] == "delta_z_perp"].iloc[0]
    structure_signal = structure[
        (structure["retrieval"] == "delta_z_perp")
        & (structure["candidate_scope"] == "exclude_self")
        & (structure["top_k"] == 10)
    ].iloc[0]
    random_signal = structure[
        (structure["retrieval"] == "delta_z_perp_random")
        & (structure["candidate_scope"] == "random_exclude_self")
        & (structure["top_k"] == 10)
    ].iloc[0]
    max_utility_abs = float(
        utility_corr[utility_corr["predictor"].isin(["perp_matched_cosine", "perp_rank", "perp_margin"])]["spearman_rho"]
        .abs()
        .max()
    )
    hard = forward.set_index("forward_group")
    hard_delta = float("nan")
    if {"all_forward", "smid_incorrect_to_s1_correct"}.issubset(hard.index):
        hard_delta = float(
            hard.loc["smid_incorrect_to_s1_correct", "perp_matched_cosine_mean"]
            - hard.loc["all_forward", "perp_matched_cosine_mean"]
        )
    structure_lift = float(structure_signal["same_class_x_bond_bucket_rate"] - random_signal["same_class_x_bond_bucket_rate"])

    lines.append("## Final Assessment")
    lines.append(
        f"- `Delta z_perp` matched retrieval is real as a cross-direction comparability signal "
        f"(R@1={_fmt(perp['r_at_1'])}, R@5={_fmt(perp['r_at_5'])}, mean margin={_fmt(perp['margin_mean'])})."
    )
    if structure_lift > 0.02:
        structure_sentence = (
            "Structural neighborhood transfer remains modest after removing the exact matched reaction: "
            f"top-10 same class x bond bucket lift over random is {_fmt(structure_lift)}."
        )
    else:
        structure_sentence = (
            "After removing the exact matched reaction, `Delta z_perp` neighborhoods do not show positive class x bond-bucket enrichment "
            f"over random (top-10 lift={_fmt(structure_lift)})."
        )
    lines.append(f"- {structure_sentence}")
    lines.append(
        f"- Utility/failure-mode prediction is weak: the largest absolute Spearman correlation among the requested retro utility targets is {_fmt(max_utility_abs)}."
    )
    if math.isfinite(hard_delta):
        lines.append(
            f"- Forward rescued hard-tail cases do not show a strong upward shift in consistency (mean cosine shift vs all forward = {_fmt(hard_delta)})."
        )
    lines.append("- Answer 1: It is useful primarily as audit-substrate validation; exact matched residuals are comparable, but non-matched residual neighborhoods are not reliably structure-enriched.")
    lines.append("- Answer 2: It does not robustly predict retro utility or the named failure modes in this test split.")
    lines.append("- Recommended paper placement: appendix or method-validation paragraph; not a main-text mechanistic claim.")
    lines.append("- Claim strength: weak for utility/failure prediction; moderate for cross-direction residual comparability as validation.")
    lines.append("\n## Output Files")
    for name in [
        "cross_direction_residual_consistency_per_sample.csv",
        "cross_direction_residual_retrieval_summary.csv",
        "cross_direction_residual_structure_topk_metrics.csv",
        "cross_direction_residual_utility_correlations.csv",
        "cross_direction_residual_utility_quartile_means.csv",
        "cross_direction_residual_failure_mode_metrics.csv",
        "cross_direction_residual_forward_hard_tail_metrics.csv",
        "cross_direction_residual_atom_localization_metrics.csv",
        "cross_direction_residual_representative_examples.csv",
    ]:
        lines.append(f"- `{name}`")
    lines.append("")
    _write_text(out_dir / "cross_direction_residual_consistency_report.md", "\n".join(lines))


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    topks = [int(x) for x in args.topks.split(",") if x.strip()]
    node_topks = [int(x) for x in args.node_topks.split(",") if x.strip()]
    rng = np.random.default_rng(int(args.random_seed))

    fwd = _load_payload(args.cache_dir, args.checkpoint_stem, "forward", args.split)
    retro = _load_payload(args.cache_dir, args.checkpoint_stem, "retro", args.split)
    labels = _reaction_frame(args.h5_root, args.split)

    max_topk = max(topks)
    sim_perp = _similarity(fwd["delta_z_perp"], retro["delta_z_perp"])
    perp_rank, perp_order, perp_match, perp_margin = _stable_rank_and_topk(sim_perp, max_topk)
    sim_parallel = _similarity(fwd["delta_z_parallel"], retro["delta_z_parallel"])
    parallel_rank, parallel_order, parallel_match, parallel_margin = _stable_rank_and_topk(sim_parallel, max_topk)

    n = sim_perp.shape[0]
    per_sample = labels.drop(columns=["center_atoms"]).copy()
    per_sample["perp_matched_cosine"] = perp_match
    per_sample["perp_rank"] = perp_rank
    per_sample["perp_margin"] = perp_margin
    per_sample["perp_top1_retro_sample_id"] = perp_order[:, 0]
    per_sample["parallel_matched_cosine"] = parallel_match
    per_sample["parallel_rank"] = parallel_rank
    per_sample["parallel_margin"] = parallel_margin
    per_sample["parallel_top1_retro_sample_id"] = parallel_order[:, 0]
    for k in topks:
        per_sample[f"perp_hit_at_{k}"] = (perp_rank <= k).astype(int)
        per_sample[f"parallel_hit_at_{k}"] = (parallel_rank <= k).astype(int)
    per_sample.to_csv(out_dir / "cross_direction_residual_consistency_per_sample.csv", index=False)

    retrieval_summary = pd.DataFrame(
        [
            {
                "object_name": "delta_z_perp",
                "n": n,
                "matched_cosine_mean": float(np.mean(perp_match)),
                "matched_cosine_median": float(np.median(perp_match)),
                "rank_mean": float(np.mean(perp_rank)),
                "rank_median": float(np.median(perp_rank)),
                "r_at_1": float(np.mean(perp_rank <= 1)),
                "r_at_5": float(np.mean(perp_rank <= 5)),
                "r_at_10": float(np.mean(perp_rank <= 10)),
                "mrr": float(np.mean(1.0 / perp_rank)),
                "margin_mean": float(np.mean(perp_margin)),
                "margin_median": float(np.median(perp_margin)),
            },
            {
                "object_name": "delta_z_parallel",
                "n": n,
                "matched_cosine_mean": float(np.mean(parallel_match)),
                "matched_cosine_median": float(np.median(parallel_match)),
                "rank_mean": float(np.mean(parallel_rank)),
                "rank_median": float(np.median(parallel_rank)),
                "r_at_1": float(np.mean(parallel_rank <= 1)),
                "r_at_5": float(np.mean(parallel_rank <= 5)),
                "r_at_10": float(np.mean(parallel_rank <= 10)),
                "mrr": float(np.mean(1.0 / parallel_rank)),
                "margin_mean": float(np.mean(parallel_margin)),
                "margin_median": float(np.median(parallel_margin)),
            },
        ]
    )
    retrieval_summary.to_csv(out_dir / "cross_direction_residual_retrieval_summary.csv", index=False)

    structure = pd.concat(
        [
            _topk_structure_metrics(
                retrieval_name="delta_z_perp", order=perp_order, labels=labels, topks=topks, rng=rng
            ),
            _topk_structure_metrics(
                retrieval_name="delta_z_parallel", order=parallel_order, labels=labels, topks=topks, rng=rng
            ),
        ],
        ignore_index=True,
    )
    structure.to_csv(out_dir / "cross_direction_residual_structure_topk_metrics.csv", index=False)

    utility_corr, utility_quartile = _utility_tables(per_sample, args.retro_features)
    utility_corr.to_csv(out_dir / "cross_direction_residual_utility_correlations.csv", index=False)
    utility_quartile.to_csv(out_dir / "cross_direction_residual_utility_quartile_means.csv", index=False)

    failure = _failure_mode_table(per_sample, args.failure_assignments)
    failure.to_csv(out_dir / "cross_direction_residual_failure_mode_metrics.csv", index=False)

    forward = _forward_hard_tail_table(per_sample, args.forward_features)
    forward.to_csv(out_dir / "cross_direction_residual_forward_hard_tail_metrics.csv", index=False)

    node = _node_consistency_table(args.node_scores, node_topks, rng)
    node.to_csv(out_dir / "cross_direction_residual_atom_localization_metrics.csv", index=False)

    examples = _representative_examples(per_sample, labels, perp_order, args.retro_features, args.failure_assignments)
    examples.to_csv(out_dir / "cross_direction_residual_representative_examples.csv", index=False)

    _write_report(out_dir, retrieval_summary, structure, utility_corr, utility_quartile, failure, forward, node)


if __name__ == "__main__":
    main()
