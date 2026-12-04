from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import DEFAULT_H5_ROOT, DEFAULT_OUTPUT_ROOT, ensure_dir, markdown_table  # noqa: E402


UNIFIED_CACHE = DEFAULT_OUTPUT_ROOT / "uspto50k_unified_vs_split_observation_window" / "cache"
FULLTEST_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_fulltest"
NODE_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_node_residual_audit"
PROGRAM_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_family_program_centroid_audit"
INTERMEDIATE_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_intermediate_state_decode"
RECON_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_reconstruction_parallel_residual_audit"
MECH_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_mechanism_card_causal_audit"
OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_cycle_latent_audit"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cycle latent / round-trip consistency audit.")
    parser.add_argument("--cache-dir", type=Path, default=UNIFIED_CACHE)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--fulltest-dir", type=Path, default=FULLTEST_DIR)
    parser.add_argument("--node-dir", type=Path, default=NODE_DIR)
    parser.add_argument("--program-dir", type=Path, default=PROGRAM_DIR)
    parser.add_argument("--intermediate-dir", type=Path, default=INTERMEDIATE_DIR)
    parser.add_argument("--reconstruction-dir", type=Path, default=RECON_DIR)
    parser.add_argument("--mechanism-dir", type=Path, default=MECH_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--num-shuffles", type=int, default=20)
    parser.add_argument("--group-min-size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _read_csv(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path)
    return None


def _load_payload(cache_dir: Path, direction: str) -> Dict[str, Any]:
    path = cache_dir / f"flow_nerf_baseline_epoch_1809_{direction}_test_objects.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing cached unified {direction} objects at {path}. "
            "Run analysis/readout/unified_vs_split_observation_window.py first."
        )
    return torch.load(path, map_location="cpu")


def _to_numpy(x: torch.Tensor | np.ndarray | pd.Series) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().float().numpy()
    if isinstance(x, pd.Series):
        return x.to_numpy()
    return np.asarray(x)


def _norm_rows(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-8, None)


def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (_norm_rows(a) * _norm_rows(b)).sum(axis=1)


def _cos_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 1.0 - _cosine(a, b)


def _l2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a - b, axis=1)


def _normalized_l2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denom = 0.5 * (np.linalg.norm(a, axis=1) + np.linalg.norm(b, axis=1))
    return _l2(a, b) / np.clip(denom, 1e-8, None)


def _vector_norm(x: np.ndarray) -> np.ndarray:
    return np.linalg.norm(x, axis=1)


def _spearman(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    sub = pd.DataFrame({"x": x, "y": y}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(sub) < 3 or sub["x"].nunique() < 2 or sub["y"].nunique() < 2:
        return float("nan"), float("nan")
    try:
        from scipy.stats import spearmanr

        r, p = spearmanr(sub["x"], sub["y"])
        return float(r), float(p)
    except Exception:
        return float(sub["x"].rank().corr(sub["y"].rank())), float("nan")


def _pearson(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    sub = pd.DataFrame({"x": x, "y": y}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(sub) < 3 or sub["x"].nunique() < 2 or sub["y"].nunique() < 2:
        return float("nan"), float("nan")
    try:
        from scipy.stats import pearsonr

        r, p = pearsonr(sub["x"], sub["y"])
        return float(r), float(p)
    except Exception:
        return float(sub["x"].corr(sub["y"])), float("nan")


def _derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    perm = rng.permutation(n)
    if n <= 1:
        return perm
    fixed = np.where(perm == np.arange(n))[0]
    while fixed.size:
        shift = int(rng.integers(1, n))
        perm[fixed] = perm[(fixed + shift) % n]
        fixed = np.where(perm == np.arange(n))[0]
    return perm


def _pairing_metrics(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, num_shuffles: int) -> tuple[pd.DataFrame, Dict[str, float]]:
    sim = _norm_rows(a) @ _norm_rows(b).T
    n = sim.shape[0]
    matched = sim[np.arange(n), np.arange(n)]
    neg_parts = []
    for _ in range(int(num_shuffles)):
        perm = _derangement(n, rng)
        neg_parts.append(sim[np.arange(n), perm])
    neg_stack = np.stack(neg_parts, axis=1)
    neg = neg_stack.reshape(-1)
    labels = np.concatenate([np.ones_like(matched), np.zeros_like(neg)])
    scores = np.concatenate([matched, neg])
    order = np.argsort(-sim, axis=1)
    ranks = np.empty(n, dtype=np.int64)
    for i in range(n):
        ranks[i] = int(np.where(order[i] == i)[0][0]) + 1
    per_sample = pd.DataFrame(
        {
            "sample_id": np.arange(n, dtype=int),
            "matched_similarity": matched,
            "shuffled_similarity_mean": neg_stack.mean(axis=1),
            "shuffled_similarity_std": neg_stack.std(axis=1),
            "pair_margin": matched - neg_stack.mean(axis=1),
            "retrieval_rank": ranks,
        }
    )
    metrics = {
        "matched_similarity_mean": float(matched.mean()),
        "matched_similarity_std": float(matched.std(ddof=1)),
        "shuffled_similarity_mean": float(neg.mean()),
        "shuffled_similarity_std": float(neg.std(ddof=1)),
        "pair_margin_mean": float((matched - neg_stack.mean(axis=1)).mean()),
        "matched_vs_shuffled_roc_auc": float(roc_auc_score(labels, scores)),
        "retrieval_at_1": float(np.mean(ranks <= 1)),
        "retrieval_at_5": float(np.mean(ranks <= 5)),
        "mrr": float(np.mean(1.0 / ranks)),
        "median_rank": float(np.median(ranks)),
    }
    return per_sample, metrics


def _safe_auc(y: pd.Series, score: pd.Series) -> tuple[float, float, int]:
    sub = pd.DataFrame({"y": y, "score": score}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(sub) < 3 or sub["y"].nunique() < 2:
        return float("nan"), float("nan"), int(len(sub))
    return float(roc_auc_score(sub["y"], sub["score"])), float(average_precision_score(sub["y"], sub["score"])), int(len(sub))


def _oof_logistic_scores(df: pd.DataFrame, features: Sequence[str], target: str) -> np.ndarray:
    sub = df[list(features) + [target]].replace([np.inf, -np.inf], np.nan).dropna()
    scores = pd.Series(np.nan, index=df.index, dtype=float)
    if len(sub) < 100 or sub[target].nunique() < 2:
        return scores.to_numpy()
    x = sub[list(features)].copy()
    x = pd.get_dummies(x, dummy_na=True)
    y = sub[target].astype(int).to_numpy()
    min_class = int(np.bincount(y).min())
    n_splits = max(2, min(5, min_class))
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear")),
        ]
    )
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    pred = cross_val_predict(model, x.to_numpy(), y, cv=cv, method="predict_proba")[:, 1]
    scores.loc[sub.index] = pred
    return scores.to_numpy()


def _metric_rows_for_scores(df: pd.DataFrame, score_cols: Sequence[str], target: str, model_prefix: str = "") -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for col in score_cols:
        auc, auprc, n = _safe_auc(df[target], df[col])
        rows.append({"model": f"{model_prefix}{col}", "target": target, "auroc": auc, "auprc": auprc, "num_samples": n})
    return rows


def _risk_enrichment(df: pd.DataFrame, score_col: str, target: str) -> Dict[str, float]:
    sub = df[[score_col, target]].replace([np.inf, -np.inf], np.nan).dropna().sort_values(score_col, ascending=False)
    out: Dict[str, float] = {}
    if sub.empty:
        return out
    for frac in (0.10, 0.20):
        k = max(1, int(math.ceil(len(sub) * frac)))
        out[f"top_{int(frac * 100)}pct_error_rate"] = float(sub.head(k)[target].mean())
    low = sub.sort_values(score_col, ascending=True)
    for frac in (0.50, 0.70, 0.90):
        k = max(1, int(math.ceil(len(low) * frac)))
        out[f"lowest_risk_{int(frac * 100)}pct_retained_accuracy"] = float(1.0 - low.head(k)[target].mean())
    return out


def _coverage_points(df: pd.DataFrame, score_col: str, target: str) -> pd.DataFrame:
    sub = df[[score_col, target]].replace([np.inf, -np.inf], np.nan).dropna().sort_values(score_col, ascending=True)
    rows = []
    for coverage in np.linspace(0.1, 1.0, 10):
        k = max(1, int(math.ceil(len(sub) * coverage)))
        kept = sub.head(k)
        rows.append({"coverage": float(coverage), "retained_accuracy": float(1.0 - kept[target].mean()), "model": score_col})
    return pd.DataFrame(rows)


def _load_labels(args: argparse.Namespace, n: int) -> pd.DataFrame:
    labels_path = args.cache_dir / "labels_test.csv"
    labels = pd.read_csv(labels_path).sort_values("sample_id").reset_index(drop=True)
    if len(labels) != n:
        raise RuntimeError(f"labels_test length {len(labels)} != latent length {n}")

    fwd = pd.read_csv(args.fulltest_dir / "forward_final_correctness_labels.csv").sort_values("sample_id").reset_index(drop=True)
    retro = pd.read_csv(args.fulltest_dir / "retro_final_correctness_labels.csv").sort_values("sample_id").reset_index(drop=True)
    labels["forward_correct"] = fwd["final_correctness"].astype(int)
    labels["retro_correct"] = retro["final_correctness"].astype(int)
    labels["both_correct"] = ((labels["forward_correct"] == 1) & (labels["retro_correct"] == 1)).astype(int)
    labels["either_wrong"] = ((labels["forward_correct"] == 0) | (labels["retro_correct"] == 0)).astype(int)
    labels["forward_wrong"] = 1 - labels["forward_correct"]
    labels["retro_wrong"] = 1 - labels["retro_correct"]
    labels["fwd_pred_smiles"] = fwd["pred_smiles"].astype(str)
    labels["retro_pred_smiles"] = retro["pred_smiles"].astype(str)
    labels["forward_gt_smiles"] = fwd["gt_smiles"].astype(str)
    labels["retro_gt_smiles"] = retro["gt_smiles"].astype(str)

    with h5py.File(args.h5_root / "unirxnflow_50k_test.h5", "r") as h5:
        src_elem = np.asarray(h5["src_element"][...])
        tgt_elem = np.asarray(h5["tgt_element"][...])
        labels["src_atom_count"] = (src_elem != 0).sum(axis=1)
        labels["tgt_atom_count"] = (tgt_elem != 0).sum(axis=1)
        labels["graph_size"] = labels[["src_atom_count", "tgt_atom_count"]].max(axis=1)
        rxn_smiles = []
        reactants = []
        products = []
        for raw in h5["rxn_smiles"][...]:
            text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
            rxn_smiles.append(text)
            if ">>" in text:
                lhs, rhs = text.split(">>", 1)
            else:
                lhs, rhs = text, ""
            reactants.append(lhs)
            products.append(rhs)
        labels["rxn_smiles"] = rxn_smiles
        labels["source_reactants"] = reactants
        labels["product"] = products
    return labels


def _merge_auxiliary(labels: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    df = labels.copy()

    stage = _read_csv(args.intermediate_dir / "stage_sample_metrics.csv")
    if stage is not None:
        s1 = stage[stage["stage"].astype(str).str.lower() == "s1"].copy()
        keep = [
            "sample_id",
            "direction",
            "edit_pair_f1",
            "center_atom_f1",
            "formed_f1",
            "broken_f1",
            "invalid_output",
            "source_equal_output",
            "zero_edit_output",
            "edit_count_abs_error",
        ]
        for direction in ("forward", "retro"):
            sub = s1[s1["direction"] == direction][keep].drop(columns=["direction"])
            sub = sub.rename(columns={c: f"{direction}_{c}" for c in sub.columns if c != "sample_id"})
            df = df.merge(sub, on="sample_id", how="left")

    node = _read_csv(args.node_dir / "node_uncertainty_features.csv")
    if node is not None:
        node_keep = [
            "sample_id",
            "direction",
            "edit_pair_f1",
            "center_atom_f1",
            "formed_f1",
            "broken_f1",
            "perp_diffuse_residual_score",
            "perp_mislocalized_residual_score",
            "perp_high_residual_noncenter_mass",
            "perp_parallel_norm_ratio",
            "parallel_perp_score_corr",
            "perp_off_center_mass_ratio",
            "active_atom_count",
        ]
        node_keep = [c for c in node_keep if c in node.columns]
        for direction in ("forward", "retro"):
            sub = node[node["direction"] == direction][node_keep].drop(columns=["direction"])
            sub = sub.rename(columns={c: f"{direction}_node_{c}" for c in sub.columns if c != "sample_id"})
            df = df.merge(sub, on="sample_id", how="left")

    program = _read_csv(args.program_dir / "family_program_typicality_sample_metrics.csv")
    if program is not None:
        num_cols = [
            "program_atypicality",
            "program_typicality_cosine",
            "nearest_centroid_margin",
            "own_vs_nearest_other_margin",
            "intra_inter_distance_ratio",
        ]
        num_cols = [c for c in num_cols if c in program.columns]
        sub = (
            program[program["direction"] == "retro"]
            .groupby("sample_id")[num_cols]
            .agg(["mean", "max", "min"])
            .reset_index()
        )
        sub.columns = ["sample_id"] + [f"retro_program_{a}_{b}" for a, b in sub.columns.tolist()[1:]]
        df = df.merge(sub, on="sample_id", how="left")

    recon = _read_csv(args.reconstruction_dir / "reconstruction_sample_margin_metrics.csv")
    if recon is not None:
        s1 = recon[recon["stage"].astype(str).str.lower() == "s1"].copy()
        keep = ["sample_id", "direction", "gt_edit_target_alignment_mean", "top_non_gt_edit_magnitude", "edit_score_margin"]
        keep = [c for c in keep if c in s1.columns]
        for direction in ("forward", "retro"):
            sub = s1[s1["direction"] == direction][keep].drop(columns=["direction"])
            sub = sub.rename(columns={c: f"{direction}_recon_{c}" for c in sub.columns if c != "sample_id"})
            df = df.merge(sub, on="sample_id", how="left")
    return df


def _make_states(forward: Dict[str, Any], retro: Dict[str, Any]) -> Dict[str, np.ndarray]:
    f_s0 = _to_numpy(forward["s0"])
    f_s1 = _to_numpy(forward["s1"])
    f_dz = _to_numpy(forward["delta_z"])
    f_perp = _to_numpy(forward["delta_z_perp"])
    f_parallel = _to_numpy(forward.get("delta_z_parallel", forward["delta_z"] - forward["delta_z_perp"]))

    r_s0 = _to_numpy(retro["s0"])
    r_s1 = _to_numpy(retro["s1"])
    r_dz = _to_numpy(retro["delta_z"])
    r_perp = _to_numpy(retro["delta_z_perp"])
    r_parallel = _to_numpy(retro.get("delta_z_parallel", retro["delta_z"] - retro["delta_z_perp"]))
    return {
        "F_S0": f_s0,
        "F_Smid": f_s0 + f_parallel,
        "F_S1": f_s1,
        "F_delta_z": f_dz,
        "F_delta_z_parallel": f_parallel,
        "F_delta_z_perp": f_perp,
        "R_S0": r_s0,
        "R_Smid": r_s0 + r_parallel,
        "R_S1": r_s1,
        "R_delta_z": r_dz,
        "R_delta_z_parallel": r_parallel,
        "R_delta_z_perp": r_perp,
    }


def _write_input_summary(out_dir: Path, labels: pd.DataFrame, states: Dict[str, np.ndarray], forward: Dict[str, Any], retro: Dict[str, Any]) -> None:
    rows = []
    for name, arr in states.items():
        rows.append({"state": name, "shape": str(tuple(arr.shape)), "mean_norm": float(_vector_norm(arr).mean())})
    pd.DataFrame(rows).to_csv(out_dir / "cycle_latent_state_metadata.csv", index=False)
    same_ids = bool(np.array_equal(_to_numpy(forward["sample_id"]), _to_numpy(retro["sample_id"])))
    monotonic = bool(np.array_equal(_to_numpy(forward["sample_id"]), np.arange(len(labels))))
    available = [
        c
        for c in [
            "reaction_class",
            "bond_edit_count_bucket",
            "forward_correct",
            "retro_correct",
            "forward_edit_pair_f1",
            "retro_edit_pair_f1",
            "forward_center_atom_f1",
            "retro_center_atom_f1",
            "retro_program_program_atypicality_mean",
            "retro_node_perp_mislocalized_residual_score",
        ]
        if c in labels.columns
    ]
    text = "\n\n".join(
        [
            "# Cycle Latent Input Summary",
            markdown_table(
                ["item", "value"],
                [
                    ["sample count", len(labels)],
                    ["state dimension", states["F_S0"].shape[1]],
                    ["forward/retro sample_id identical", same_ids],
                    ["sample_id equals H5 row index", monotonic],
                    ["H5 source", "data/uspto_50k/unirxnflow_50k_test.h5"],
                    ["checkpoint cache", "unified epoch 1809 endpoint-space pooled objects"],
                    ["labels/proxies available", ", ".join(available)],
                ],
            ),
            "Pairing uses native USPTO-50K H5 test ordering. No Schneider/TPL data and no retraining are used.",
            "All closure vectors are pooled endpoint-space vectors from the unified reaction model cache.",
        ]
    )
    (out_dir / "cycle_latent_input_summary.md").write_text(text, encoding="utf-8")


def _endpoint_closure(labels: pd.DataFrame, states: Dict[str, np.ndarray]) -> pd.DataFrame:
    df = labels.copy()
    df["product_closure_cos"] = _cosine(states["F_S1"], states["R_S0"])
    df["reactant_closure_cos"] = _cosine(states["R_S1"], states["F_S0"])
    df["product_closure_cosine_distance"] = 1.0 - df["product_closure_cos"]
    df["reactant_closure_cosine_distance"] = 1.0 - df["reactant_closure_cos"]
    df["cycle_closure_cosine_distance"] = df["product_closure_cosine_distance"] + df["reactant_closure_cosine_distance"]
    df["product_closure_l2"] = _l2(states["F_S1"], states["R_S0"])
    df["reactant_closure_l2"] = _l2(states["R_S1"], states["F_S0"])
    df["cycle_closure_l2"] = df["product_closure_l2"] + df["reactant_closure_l2"]
    df["product_closure_normalized_l2"] = _normalized_l2(states["F_S1"], states["R_S0"])
    df["reactant_closure_normalized_l2"] = _normalized_l2(states["R_S1"], states["F_S0"])
    df["cycle_closure_normalized_l2"] = df["product_closure_normalized_l2"] + df["reactant_closure_normalized_l2"]
    return df


def _stage_closure(labels: pd.DataFrame, states: Dict[str, np.ndarray]) -> pd.DataFrame:
    df = labels[["sample_id", "reaction_class", "bond_edit_count_bucket", "forward_correct", "retro_correct", "both_correct", "either_wrong"]].copy()
    product_s0 = _cos_dist(states["F_S0"], states["R_S0"])
    product_smid = _cos_dist(states["F_Smid"], states["R_S0"])
    product_s1 = _cos_dist(states["F_S1"], states["R_S0"])
    react_s0 = _cos_dist(states["R_S0"], states["F_S0"])
    react_smid = _cos_dist(states["R_Smid"], states["F_S0"])
    react_s1 = _cos_dist(states["R_S1"], states["F_S0"])
    df["product_closure_S0_cosine_distance"] = product_s0
    df["product_closure_Smid_cosine_distance"] = product_smid
    df["product_closure_S1_cosine_distance"] = product_s1
    df["reactant_closure_S0_cosine_distance"] = react_s0
    df["reactant_closure_Smid_cosine_distance"] = react_smid
    df["reactant_closure_S1_cosine_distance"] = react_s1
    df["product_closure_gain_parallel"] = product_s0 - product_smid
    df["product_closure_gain_residual"] = product_smid - product_s1
    df["product_closure_gain_total"] = product_s0 - product_s1
    df["reactant_closure_gain_parallel"] = react_s0 - react_smid
    df["reactant_closure_gain_residual"] = react_smid - react_s1
    df["reactant_closure_gain_total"] = react_s0 - react_s1
    df["forward_residual_improves_product_closure"] = (df["product_closure_gain_residual"] > 0).astype(int)
    df["retro_residual_improves_reactant_closure"] = (df["reactant_closure_gain_residual"] > 0).astype(int)
    return df


def _update_consistency(labels: pd.DataFrame, states: Dict[str, np.ndarray], rng: np.random.Generator, num_shuffles: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    sample = labels[["sample_id", "reaction_class", "bond_edit_count_bucket", "forward_correct", "retro_correct", "both_correct", "either_wrong"]].copy()
    summary_rows: List[Dict[str, Any]] = []
    for obj in ("delta_z", "delta_z_parallel", "delta_z_perp"):
        f = states[f"F_{obj}"]
        r = states[f"R_{obj}"]
        sample[f"fr_{obj}_cos"] = _cosine(f, r)
        sample[f"fr_{obj}_risk"] = -sample[f"fr_{obj}_cos"]
        sample[f"F_{obj}_norm"] = _vector_norm(f)
        sample[f"R_{obj}_norm"] = _vector_norm(r)
        per, metrics = _pairing_metrics(f, r, rng, num_shuffles)
        sample[f"fr_{obj}_pair_margin"] = per["pair_margin"]
        sample[f"fr_{obj}_retrieval_rank"] = per["retrieval_rank"]
        metrics.update({"object": obj})
        summary_rows.append(metrics)
    return sample, pd.DataFrame(summary_rows)


def _summarize_endpoint(out_dir: Path, closure: pd.DataFrame) -> None:
    rows = []
    for group_name, mask in [
        ("forward_correct", closure["forward_correct"] == 1),
        ("forward_wrong", closure["forward_correct"] == 0),
        ("retro_correct", closure["retro_correct"] == 1),
        ("retro_wrong", closure["retro_correct"] == 0),
        ("both_correct", closure["both_correct"] == 1),
        ("either_wrong", closure["either_wrong"] == 1),
    ]:
        sub = closure[mask]
        rows.append(
            [
                group_name,
                len(sub),
                f"{sub['product_closure_cosine_distance'].mean():.5f}",
                f"{sub['reactant_closure_cosine_distance'].mean():.5f}",
                f"{sub['cycle_closure_cosine_distance'].mean():.5f}",
                f"{sub['cycle_closure_l2'].mean():.5f}",
            ]
        )
    auc_r, auprc_r, _ = _safe_auc(closure["retro_wrong"], closure["cycle_closure_cosine_distance"])
    auc_f, auprc_f, _ = _safe_auc(closure["forward_wrong"], closure["cycle_closure_cosine_distance"])
    text = "\n\n".join(
        [
            "# Cycle Endpoint Closure Summary",
            markdown_table(
                ["group", "n", "product cos-dist", "reactant cos-dist", "total cos-dist", "total L2"],
                rows,
            ),
            "## Signal",
            markdown_table(
                ["target", "AUROC", "AUPRC", "risk score"],
                [
                    ["retro wrong", f"{auc_r:.4f}", f"{auprc_r:.4f}", "cycle_closure_cosine_distance"],
                    ["forward wrong", f"{auc_f:.4f}", f"{auprc_f:.4f}", "cycle_closure_cosine_distance"],
                ],
            ),
            "Lower closure distance means the paired forward/retro endpoints are more internally round-trip consistent. This is a model-internal geometry check, not a physical reversibility claim.",
        ]
    )
    (out_dir / "cycle_endpoint_closure_summary.md").write_text(text, encoding="utf-8")


def _summarize_stage(out_dir: Path, stage: pd.DataFrame) -> None:
    rows = []
    for group, mask in [
        ("both_correct", stage["both_correct"] == 1),
        ("either_wrong", stage["either_wrong"] == 1),
        ("retro_correct", stage["retro_correct"] == 1),
        ("retro_wrong", stage["retro_correct"] == 0),
    ]:
        sub = stage[mask]
        rows.append(
            [
                group,
                len(sub),
                f"{sub['product_closure_gain_parallel'].mean():.5f}",
                f"{sub['product_closure_gain_residual'].mean():.5f}",
                f"{sub['forward_residual_improves_product_closure'].mean():.3f}",
                f"{sub['reactant_closure_gain_parallel'].mean():.5f}",
                f"{sub['reactant_closure_gain_residual'].mean():.5f}",
                f"{sub['retro_residual_improves_reactant_closure'].mean():.3f}",
            ]
        )
    text = "\n\n".join(
        [
            "# Cycle Stage Closure Summary",
            markdown_table(
                [
                    "group",
                    "n",
                    "product parallel gain",
                    "product residual gain",
                    "product residual improves frac",
                    "reactant parallel gain",
                    "reactant residual gain",
                    "reactant residual improves frac",
                ],
                rows,
            ),
            "Positive gain means the stage moved closer to the paired opposite-side endpoint under cosine distance.",
        ]
    )
    (out_dir / "cycle_stage_closure_summary.md").write_text(text, encoding="utf-8")


def _correlation_and_error_tables(closure: pd.DataFrame, update: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = closure.merge(update.drop(columns=["reaction_class", "bond_edit_count_bucket", "forward_correct", "retro_correct", "both_correct", "either_wrong"]), on="sample_id", how="left")
    corr_pairs = [
        ("cycle_closure_cosine_distance", "retro_correct"),
        ("cycle_closure_cosine_distance", "forward_correct"),
        ("product_closure_cosine_distance", "forward_correct"),
        ("reactant_closure_cosine_distance", "retro_correct"),
        ("cycle_closure_cosine_distance", "retro_edit_pair_f1"),
        ("cycle_closure_cosine_distance", "retro_center_atom_f1"),
        ("cycle_closure_cosine_distance", "forward_edit_pair_f1"),
        ("cycle_closure_cosine_distance", "forward_center_atom_f1"),
        ("cycle_closure_cosine_distance", "fr_delta_z_perp_cos"),
        ("cycle_closure_cosine_distance", "fr_delta_z_parallel_cos"),
        ("cycle_closure_cosine_distance", "fr_delta_z_perp_pair_margin"),
    ]
    corr_rows = []
    for x, y in corr_pairs:
        if x not in df.columns or y not in df.columns:
            continue
        sp, sp_p = _spearman(df[x], df[y])
        pr, pr_p = _pearson(df[x], df[y])
        corr_rows.append({"x": x, "y": y, "spearman_r": sp, "spearman_p": sp_p, "pearson_r": pr, "pearson_p": pr_p, "num_samples": int(df[[x, y]].dropna().shape[0])})
    corr_df = pd.DataFrame(corr_rows)

    risk_scores = {
        "cycle_closure": "cycle_closure_cosine_distance",
        "product_closure": "product_closure_cosine_distance",
        "reactant_closure": "reactant_closure_cosine_distance",
        "low_delta_z_perp_similarity": "fr_delta_z_perp_risk",
        "low_delta_z_parallel_similarity": "fr_delta_z_parallel_risk",
        "low_delta_z_perp_margin": "fr_delta_z_perp_pair_margin",
    }
    if "low_delta_z_perp_margin" in risk_scores and "fr_delta_z_perp_pair_margin" in df.columns:
        df["low_delta_z_perp_margin"] = -df["fr_delta_z_perp_pair_margin"]
        risk_scores["low_delta_z_perp_margin"] = "low_delta_z_perp_margin"
    rows = []
    for target in ("retro_wrong", "forward_wrong", "either_wrong"):
        for name, col in risk_scores.items():
            if col in df.columns:
                auc, auprc, n = _safe_auc(df[target], df[col])
                rows.append({"model": name, "target": target, "auroc": auc, "auprc": auprc, "num_samples": n})
    # Baseline and cycle-combined out-of-fold scores for retro wrong.
    feature_sets = {
        "baseline_size_class": ["reaction_class", "bond_edit_count_bucket", "graph_size"],
        "cycle_only_logistic": [
            "product_closure_cosine_distance",
            "reactant_closure_cosine_distance",
            "cycle_closure_cosine_distance",
            "fr_delta_z_perp_risk",
            "fr_delta_z_parallel_risk",
            "fr_delta_z_perp_pair_margin",
        ],
    }
    available = {k: [c for c in v if c in df.columns] for k, v in feature_sets.items()}
    for name, feats in available.items():
        if not feats:
            continue
        score_col = f"{name}_oof_score"
        df[score_col] = _oof_logistic_scores(df, feats, "retro_wrong")
        auc, auprc, n = _safe_auc(df["retro_wrong"], df[score_col])
        rows.append({"model": name, "target": "retro_wrong", "auroc": auc, "auprc": auprc, "num_samples": n})

    err_df = pd.DataFrame(rows)
    corr_df.to_csv(out_dir / "cycle_correctness_correlation_metrics.csv", index=False)
    err_df.to_csv(out_dir / "cycle_error_prediction_metrics.csv", index=False)
    best = err_df[err_df["target"] == "retro_wrong"].sort_values("auroc", ascending=False).head(8)
    text = "\n\n".join(
        [
            "# Cycle Correctness Summary",
            "## Best retro error predictors",
            markdown_table(
                ["model", "AUROC", "AUPRC", "n"],
                [[r["model"], f"{r['auroc']:.4f}", f"{r['auprc']:.4f}", int(r["num_samples"])] for _, r in best.iterrows()],
            ),
            "## Main correlations",
            markdown_table(
                ["x", "y", "Spearman r", "Pearson r", "n"],
                [[r["x"], r["y"], f"{r['spearman_r']:.4f}", f"{r['pearson_r']:.4f}", int(r["num_samples"])] for _, r in corr_df.iterrows()],
            ),
        ]
    )
    (out_dir / "cycle_correctness_summary.md").write_text(text, encoding="utf-8")
    return corr_df, err_df


def _risk_audit(features: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    cycle_cols = [
        "product_closure_cosine_distance",
        "reactant_closure_cosine_distance",
        "cycle_closure_cosine_distance",
        "fr_delta_z_perp_risk",
        "fr_delta_z_parallel_risk",
        "fr_delta_z_perp_pair_margin",
    ]
    cycle_cols = [c for c in cycle_cols if c in features.columns]
    if "fr_delta_z_perp_pair_margin" in features.columns:
        features["low_delta_z_perp_margin"] = -features["fr_delta_z_perp_pair_margin"]
        cycle_cols = [c if c != "fr_delta_z_perp_pair_margin" else "low_delta_z_perp_margin" for c in cycle_cols]

    program_cols = [c for c in features.columns if c.startswith("retro_program_")]
    node_cols = [
        c
        for c in [
            "retro_node_perp_mislocalized_residual_score",
            "retro_node_perp_diffuse_residual_score",
            "retro_node_perp_high_residual_noncenter_mass",
            "retro_node_perp_parallel_norm_ratio",
            "retro_node_perp_off_center_mass_ratio",
        ]
        if c in features.columns
    ]
    baseline_cols = [c for c in ["reaction_class", "bond_edit_count_bucket", "graph_size"] if c in features.columns]
    sets = {
        "baseline_size_class": baseline_cols,
        "cycle_only_risk": cycle_cols,
        "program_atypicality_only": program_cols,
        "node_geometry_only": node_cols,
        "combined_audit_risk": cycle_cols + program_cols + node_cols,
    }
    rows: List[Dict[str, Any]] = []
    for name, cols in sets.items():
        if not cols:
            continue
        score_col = f"{name}_score"
        features[score_col] = _oof_logistic_scores(features, cols, "retro_wrong")
        auc, auprc, n = _safe_auc(features["retro_wrong"], features[score_col])
        enrich = _risk_enrichment(features, score_col, "retro_wrong")
        rows.append({"model": name, "target": "retro_wrong", "auroc": auc, "auprc": auprc, "num_samples": n, **enrich})

    features.to_csv(out_dir / "cycle_risk_features.csv", index=False)
    risk_df = pd.DataFrame(rows).sort_values("auroc", ascending=False).reset_index(drop=True)
    risk_df.to_csv(out_dir / "cycle_risk_metrics.csv", index=False)

    curve_parts = []
    for name in ["cycle_only_risk_score", "combined_audit_risk_score", "baseline_size_class_score", "node_geometry_only_score", "program_atypicality_only_score"]:
        if name in features.columns:
            curve_parts.append(_coverage_points(features, name, "retro_wrong"))
    curve = pd.concat(curve_parts, ignore_index=True) if curve_parts else pd.DataFrame()
    if not curve.empty:
        fig, ax = plt.subplots(figsize=(6, 4))
        for model, sub in curve.groupby("model"):
            ax.plot(sub["coverage"], sub["retained_accuracy"], marker="o", label=model.replace("_score", ""))
        ax.set_xlabel("Lowest-risk retained coverage")
        ax.set_ylabel("Retained retro accuracy")
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out_dir / "cycle_risk_curve.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    text = "\n\n".join(
        [
            "# Cycle Risk Summary",
            markdown_table(
                ["model", "AUROC", "AUPRC", "top 10% error", "top 20% error", "low-risk 70% acc"],
                [
                    [
                        r["model"],
                        f"{r['auroc']:.4f}",
                        f"{r['auprc']:.4f}",
                        f"{r.get('top_10pct_error_rate', float('nan')):.4f}",
                        f"{r.get('top_20pct_error_rate', float('nan')):.4f}",
                        f"{r.get('lowest_risk_70pct_retained_accuracy', float('nan')):.4f}",
                    ]
                    for _, r in risk_df.iterrows()
                ],
            ),
            "Risk models are out-of-fold logistic scores where possible. Cycle-only uses closure and forward/retro update consistency; combined adds available retro program and node residual geometry features.",
        ]
    )
    (out_dir / "cycle_risk_summary.md").write_text(text, encoding="utf-8")
    return risk_df


def _grouped_metrics(features: pd.DataFrame, out_dir: Path, min_size: int) -> pd.DataFrame:
    group_specs: List[tuple[str, Iterable[Any]]] = [
        ("reaction_class", sorted(features["reaction_class"].dropna().unique().tolist())),
        ("bond_edit_count_bucket", sorted(features["bond_edit_count_bucket"].dropna().astype(str).unique().tolist())),
        ("correctness_group", ["both_correct", "forward_wrong_only", "retro_wrong_only", "both_wrong"]),
        ("residual_norm_group", ["low_perp_norm", "high_perp_norm"]),
        ("program_atypicality_group", ["low_program_atypicality", "high_program_atypicality"]),
    ]
    tmp = features.copy()
    tmp["correctness_group"] = np.select(
        [
            (tmp["forward_correct"] == 1) & (tmp["retro_correct"] == 1),
            (tmp["forward_correct"] == 0) & (tmp["retro_correct"] == 1),
            (tmp["forward_correct"] == 1) & (tmp["retro_correct"] == 0),
            (tmp["forward_correct"] == 0) & (tmp["retro_correct"] == 0),
        ],
        ["both_correct", "forward_wrong_only", "retro_wrong_only", "both_wrong"],
        default="unknown",
    )
    if "R_delta_z_perp_norm" not in tmp.columns and "fr_delta_z_perp_risk" in tmp.columns:
        tmp["R_delta_z_perp_norm"] = np.nan
    if "R_delta_z_perp_norm" in tmp.columns:
        med = tmp["R_delta_z_perp_norm"].median()
        tmp["residual_norm_group"] = np.where(tmp["R_delta_z_perp_norm"] >= med, "high_perp_norm", "low_perp_norm")
    if "retro_program_program_atypicality_mean" in tmp.columns:
        med = tmp["retro_program_program_atypicality_mean"].median()
        tmp["program_atypicality_group"] = np.where(
            tmp["retro_program_program_atypicality_mean"] >= med,
            "high_program_atypicality",
            "low_program_atypicality",
        )
    rows = []
    for group_col, values in group_specs:
        if group_col not in tmp.columns:
            continue
        for val in values:
            if group_col == "reaction_class":
                sub = tmp[tmp[group_col] == val]
            else:
                sub = tmp[tmp[group_col].astype(str) == str(val)]
            if len(sub) == 0:
                continue
            rows.append(
                {
                    "group_type": group_col,
                    "group_value": str(val),
                    "group_size": int(len(sub)),
                    "unstable": bool(len(sub) < min_size),
                    "mean_cycle_closure": float(sub["cycle_closure_cosine_distance"].mean()),
                    "mean_product_closure": float(sub["product_closure_cosine_distance"].mean()),
                    "mean_reactant_closure": float(sub["reactant_closure_cosine_distance"].mean()),
                    "mean_delta_z_perp_similarity": float(sub["fr_delta_z_perp_cos"].mean()),
                    "retro_error_rate": float(sub["retro_wrong"].mean()),
                    "forward_error_rate": float(sub["forward_wrong"].mean()),
                    "mean_node_residual_risk": float(sub.get("retro_node_perp_mislocalized_residual_score", pd.Series(np.nan, index=sub.index)).mean()),
                    "mean_program_atypicality": float(sub.get("retro_program_program_atypicality_mean", pd.Series(np.nan, index=sub.index)).mean()),
                }
            )
    grouped = pd.DataFrame(rows)
    # Combined class+bucket groups.
    combo = (
        tmp.groupby(["reaction_class", "bond_edit_count_bucket"], dropna=False)
        .agg(
            group_size=("sample_id", "size"),
            mean_cycle_closure=("cycle_closure_cosine_distance", "mean"),
            mean_product_closure=("product_closure_cosine_distance", "mean"),
            mean_reactant_closure=("reactant_closure_cosine_distance", "mean"),
            mean_delta_z_perp_similarity=("fr_delta_z_perp_cos", "mean"),
            retro_error_rate=("retro_wrong", "mean"),
            forward_error_rate=("forward_wrong", "mean"),
        )
        .reset_index()
    )
    combo["group_type"] = "reaction_class_plus_bond_edit_count_bucket"
    combo["group_value"] = combo["reaction_class"].astype(str) + "/" + combo["bond_edit_count_bucket"].astype(str)
    combo["unstable"] = combo["group_size"] < min_size
    grouped = pd.concat([grouped, combo[grouped.columns.intersection(combo.columns).tolist()]], ignore_index=True)
    grouped.to_csv(out_dir / "cycle_grouped_metrics.csv", index=False)
    top = grouped[(grouped["group_type"] == "reaction_class") & (~grouped["unstable"])].sort_values("mean_cycle_closure", ascending=False).head(6)
    text = "\n\n".join(
        [
            "# Cycle Grouped Summary",
            "## Highest stable reaction-class cycle drift",
            markdown_table(
                ["class", "n", "cycle closure", "retro error", "perp sim"],
                [[r["group_value"], int(r["group_size"]), f"{r['mean_cycle_closure']:.5f}", f"{r['retro_error_rate']:.4f}", f"{r['mean_delta_z_perp_similarity']:.4f}"] for _, r in top.iterrows()],
            ),
            "Grouped rows include reaction class, bond edit bucket, class+bucket, correctness groups, residual-norm split, and available program-atypicality split.",
        ]
    )
    (out_dir / "cycle_grouped_summary.md").write_text(text, encoding="utf-8")
    return grouped


def _plot_outputs(features: pd.DataFrame, grouped: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4))
    data = [
        features.loc[features["retro_correct"] == 1, "cycle_closure_cosine_distance"].dropna(),
        features.loc[features["retro_correct"] == 0, "cycle_closure_cosine_distance"].dropna(),
    ]
    ax.boxplot(data, tick_labels=["retro correct", "retro wrong"], showfliers=False)
    ax.set_ylabel("Cycle closure cosine distance")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "cycle_closure_correct_wrong_plot.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.scatter(features["fr_delta_z_perp_cos"], features["cycle_closure_cosine_distance"], s=8, alpha=0.35)
    ax.set_xlabel("F/R delta_z_perp cosine similarity")
    ax.set_ylabel("Cycle closure cosine distance")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "cycle_closure_vs_residual_similarity.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    sub = grouped[(grouped["group_type"] == "reaction_class") & (~grouped["unstable"])].copy()
    if not sub.empty:
        sub = sub.sort_values("group_value")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(sub["group_value"].astype(str), sub["mean_cycle_closure"], color="#4c78a8", alpha=0.85)
        ax.set_xlabel("Reaction class")
        ax.set_ylabel("Mean cycle closure")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "cycle_grouped_barplot.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    axes[0, 0].boxplot(data, tick_labels=["correct", "wrong"], showfliers=False)
    axes[0, 0].set_title("Retro correctness")
    axes[0, 0].set_ylabel("Cycle closure")
    axes[0, 1].scatter(features["fr_delta_z_perp_cos"], features["cycle_closure_cosine_distance"], s=8, alpha=0.35)
    axes[0, 1].set_title("Residual consistency")
    axes[0, 1].set_xlabel("perp cosine")
    axes[0, 1].set_ylabel("cycle closure")
    axes[1, 0].hist(features["product_closure_cosine_distance"].dropna(), bins=40, alpha=0.75, label="product")
    axes[1, 0].hist(features["reactant_closure_cosine_distance"].dropna(), bins=40, alpha=0.65, label="reactant")
    axes[1, 0].set_title("Side-specific closure")
    axes[1, 0].legend(fontsize=8)
    if not sub.empty:
        axes[1, 1].bar(sub["group_value"].astype(str), sub["mean_cycle_closure"], color="#59a14f", alpha=0.85)
        axes[1, 1].set_title("Class mean closure")
    for ax in axes.ravel():
        ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "cycle_audit_overview.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    text = "\n\n".join(
        [
            "# Cycle Plot Summary",
            "- `cycle_closure_correct_wrong_plot.png`: closure distribution split by retro correctness.",
            "- `cycle_risk_curve.png`: retained accuracy as low-risk coverage increases.",
            "- `cycle_closure_vs_residual_similarity.png`: endpoint drift against paired residual consistency.",
            "- `cycle_grouped_barplot.png`: reaction-class mean cycle closure.",
            "- `cycle_audit_overview.png`: compact multi-panel overview.",
        ]
    )
    (out_dir / "cycle_plot_summary.md").write_text(text, encoding="utf-8")


def _select_cards(features: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(category: str, frame: pd.DataFrame, ascending: bool, n: int = 1) -> None:
        if frame.empty:
            return
        chosen = frame.sort_values("cycle_closure_cosine_distance", ascending=ascending).head(n)
        for _, r in chosen.iterrows():
            item = r.to_dict()
            item["card_category"] = category
            rows.append(item)

    add("correct_low_cycle_drift", features[(features["both_correct"] == 1)], True, 2)
    add("wrong_high_cycle_drift", features[(features["either_wrong"] == 1)], False, 2)
    add("retro_correct_forward_cycle_inconsistent", features[(features["retro_correct"] == 1) & (features["forward_correct"] == 0)], False, 1)
    add("retro_wrong_cycle_consistent", features[(features["retro_correct"] == 0)], True, 1)
    if "retro_program_program_atypicality_mean" in features.columns:
        q = features["retro_program_program_atypicality_mean"].quantile(0.9)
        add("program_atypical_high_cycle_drift", features[features["retro_program_program_atypicality_mean"] >= q], False, 1)
    add("class_3_example", features[features["reaction_class"] == 3], False, 1)
    add("class_6_example", features[features["reaction_class"] == 6], False, 1)
    add("bond3plus_example", features[features["bond_edit_count_bucket"].astype(str) == "3+"], False, 1)
    cards = pd.DataFrame(rows).drop_duplicates(subset=["sample_id"], keep="first").head(10)
    return cards


def _write_cards(features: pd.DataFrame, out_dir: Path, args: argparse.Namespace) -> None:
    fig_dir = ensure_dir(out_dir / "figures")
    cards = _select_cards(features)
    mech_manifest = _read_csv(args.mechanism_dir / "mechanism_card_v2_manifest.csv")
    residual_manifest = _read_csv(args.node_dir / "residual_mechanism_card_manifest.csv")
    recon_manifest = _read_csv(args.reconstruction_dir / "reconstruction_card_manifest.csv")

    figure_links: Dict[tuple[int, str], str] = {}
    for manifest in (mech_manifest, residual_manifest, recon_manifest):
        if manifest is None or "figure_path" not in manifest.columns:
            continue
        for _, row in manifest.iterrows():
            figure_links[(int(row["sample_id"]), str(row.get("direction", "retro")))] = str(row["figure_path"])

    manifest_rows = []
    for _, row in cards.iterrows():
        sid = int(row["sample_id"])
        fig_path = fig_dir / f"cycle_card_{sid}.png"
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        vals = [
            float(row["product_closure_cosine_distance"]),
            float(row["reactant_closure_cosine_distance"]),
            float(row["cycle_closure_cosine_distance"]),
            float(1.0 - row["fr_delta_z_perp_cos"]),
        ]
        ax.bar(["product", "reactant", "total", "1-perp cos"], vals, color=["#4c78a8", "#f58518", "#54a24b", "#b279a2"], alpha=0.85)
        ax.set_title(f"sample {sid} | {row['card_category']}")
        ax.set_ylabel("score")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        support_link = figure_links.get((sid, "retro"), "")
        caption = (
            "internally cycle-consistent"
            if float(row["cycle_closure_cosine_distance"]) <= features["cycle_closure_cosine_distance"].median()
            else "cycle drift suggests manual review"
        )
        side = "product side" if row["product_closure_cosine_distance"] > row["reactant_closure_cosine_distance"] else "reactant side"
        manifest_rows.append(
            {
                "sample_id": sid,
                "card_category": row["card_category"],
                "reaction_class": row["reaction_class"],
                "bond_edit_count_bucket": row["bond_edit_count_bucket"],
                "source_reactants": row["source_reactants"],
                "product": row["product"],
                "retro_prediction": row["retro_pred_smiles"],
                "forward_reconstruction": row["fwd_pred_smiles"],
                "product_closure": row["product_closure_cosine_distance"],
                "reactant_closure": row["reactant_closure_cosine_distance"],
                "total_cycle_closure": row["cycle_closure_cosine_distance"],
                "fr_delta_z_perp_similarity": row["fr_delta_z_perp_cos"],
                "support_figure_path": support_link,
                "cycle_card_figure_path": str(fig_path),
                "caption": f"{caption}; largest closure failure on {side}.",
            }
        )
    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(out_dir / "cycle_card_manifest.csv", index=False)
    lines = ["# Cycle Card Summary"]
    for _, r in manifest.iterrows():
        lines.append(
            f"- sample `{int(r['sample_id'])}` ({r['card_category']}): total closure `{r['total_cycle_closure']:.5f}`, "
            f"perp similarity `{r['fr_delta_z_perp_similarity']:.4f}`; {r['caption']}"
        )
    (out_dir / "cycle_card_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _final_note(out_dir: Path, endpoint: pd.DataFrame, update_summary: pd.DataFrame, risk_df: pd.DataFrame, err_df: pd.DataFrame) -> None:
    retro_cycle = err_df[(err_df["target"] == "retro_wrong") & (err_df["model"] == "cycle_closure")]
    cycle_auc = float(retro_cycle.iloc[0]["auroc"]) if not retro_cycle.empty else float("nan")
    best_risk = risk_df.iloc[0] if not risk_df.empty else None
    perp = update_summary[update_summary["object"] == "delta_z_perp"].iloc[0]
    median = float(endpoint["cycle_closure_cosine_distance"].median())
    wrong_hi = float(endpoint[endpoint["cycle_closure_cosine_distance"] >= median]["retro_wrong"].mean())
    wrong_lo = float(endpoint[endpoint["cycle_closure_cosine_distance"] < median]["retro_wrong"].mean())
    strength = "Moderate" if cycle_auc >= 0.58 else ("Weak" if cycle_auc < 0.55 else "Moderate-to-weak")
    lines = [
        "# Cycle Latent Audit Final Note",
        f"Conclusion strength: **{strength}**.",
        "",
        "1. Unified latent space supports a paired endpoint closure audit: forward product-side landing `F_S1` can be compared to retro product-side source `R_S0`, and retro reactant-side landing `R_S1` can be compared to forward reactant-side source `F_S0` for all USPTO-50K test reactions.",
        f"2. Endpoint closure is measurable as a trust signal. For retro official wrong prediction, cycle-closure AUROC is `{cycle_auc:.4f}`; median-split retro error rate is `{wrong_lo:.4f}` at lower drift vs `{wrong_hi:.4f}` at higher drift.",
        f"3. Paired `delta_z_perp` consistency is visible in the unified space: matched-vs-shuffled AUC `{perp['matched_vs_shuffled_roc_auc']:.4f}`, retrieval@1 `{perp['retrieval_at_1']:.4f}`, MRR `{perp['mrr']:.4f}`.",
    ]
    if best_risk is not None:
        lines.append(
            f"4. Best risk row is `{best_risk['model']}` with AUROC `{best_risk['auroc']:.4f}` and AUPRC `{best_risk['auprc']:.4f}` for retro wrong prediction."
        )
    lines.extend(
        [
            "5. This audit further supports the unified observation window: the evidence relies on native forward/retro objects living in one shared endpoint-space coordinate system.",
            "6. True iterative rollout is skipped here. The main evidence is the paired endpoint-closure proxy, because reusing a predicted pooled endpoint as a fresh graph-conditioned source would be semantically unsafe without a dedicated model API.",
            "7. Chemist-facing meaning: a retrosynthesis prediction with low cycle drift is internally round-trip self-consistent; large cycle drift is a practical review flag, especially when paired with low residual consistency, program atypicality, or node residual mislocalization.",
            "",
            "This is model-internal self-consistency evidence, not proof of physical reversibility and not a strict `forward residual = - retro residual` claim.",
        ]
    )
    (out_dir / "cycle_latent_audit_final_note.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    rng = np.random.default_rng(args.seed)

    forward = _load_payload(args.cache_dir, "forward")
    retro = _load_payload(args.cache_dir, "retro")
    states = _make_states(forward, retro)
    labels = _load_labels(args, states["F_S0"].shape[0])
    labels = _merge_auxiliary(labels, args)
    _write_input_summary(out_dir, labels, states, forward, retro)

    endpoint = _endpoint_closure(labels, states)
    endpoint.to_csv(out_dir / "cycle_endpoint_closure_metrics.csv", index=False)
    _summarize_endpoint(out_dir, endpoint)

    stage = _stage_closure(labels, states)
    stage.to_csv(out_dir / "cycle_stage_closure_metrics.csv", index=False)
    _summarize_stage(out_dir, stage)

    update_sample, update_summary = _update_consistency(labels, states, rng, args.num_shuffles)
    update_features = update_sample.drop(columns=["reaction_class", "bond_edit_count_bucket", "forward_correct", "retro_correct", "both_correct", "either_wrong"])
    update_summary.to_csv(out_dir / "cycle_update_consistency_metrics.csv", index=False)
    for obj in ("F_delta_z_perp", "R_delta_z_perp"):
        endpoint[f"{obj}_norm"] = _vector_norm(states[obj])
    features = endpoint.merge(update_features, on="sample_id", how="left")
    features["R_delta_z_perp_norm"] = _vector_norm(states["R_delta_z_perp"])
    features["F_delta_z_perp_norm"] = _vector_norm(states["F_delta_z_perp"])
    for col in ["fr_delta_z_perp_cos", "fr_delta_z_parallel_cos", "fr_delta_z_perp_pair_margin"]:
        if col in features.columns:
            r, p = _spearman(features["cycle_closure_cosine_distance"], features[col])
            update_summary.loc[len(update_summary)] = {
                "object": f"relation_cycle_vs_{col}",
                "matched_similarity_mean": r,
                "matched_similarity_std": p,
                "shuffled_similarity_mean": np.nan,
                "shuffled_similarity_std": np.nan,
                "pair_margin_mean": np.nan,
                "matched_vs_shuffled_roc_auc": np.nan,
                "retrieval_at_1": np.nan,
                "retrieval_at_5": np.nan,
                "mrr": np.nan,
                "median_rank": np.nan,
            }
    update_summary.to_csv(out_dir / "cycle_update_consistency_metrics.csv", index=False)
    best_update = update_summary[update_summary["object"].isin(["delta_z", "delta_z_parallel", "delta_z_perp"])].sort_values("matched_vs_shuffled_roc_auc", ascending=False)
    (out_dir / "cycle_update_consistency_summary.md").write_text(
        "\n\n".join(
            [
                "# Cycle Update Consistency Summary",
                markdown_table(
                    ["object", "matched sim", "neg sim", "AUC", "R@1", "R@5", "MRR", "pair margin"],
                    [
                        [
                            r["object"],
                            f"{r['matched_similarity_mean']:.4f}",
                            f"{r['shuffled_similarity_mean']:.4f}",
                            f"{r['matched_vs_shuffled_roc_auc']:.4f}",
                            f"{r['retrieval_at_1']:.4f}",
                            f"{r['retrieval_at_5']:.4f}",
                            f"{r['mrr']:.4f}",
                            f"{r['pair_margin_mean']:.4f}",
                        ]
                        for _, r in best_update.iterrows()
                    ],
                ),
                "The update audit tests paired same-reaction consistency only; it does not assume sign-flipped inverse residuals.",
            ]
        ),
        encoding="utf-8",
    )

    _, err_df = _correlation_and_error_tables(endpoint, update_sample, out_dir)
    risk_df = _risk_audit(features, out_dir)
    # Reload risk features because _risk_audit adds model scores and writes the final feature table.
    features = pd.read_csv(out_dir / "cycle_risk_features.csv")
    grouped = _grouped_metrics(features, out_dir, args.group_min_size)
    _plot_outputs(features, grouped, out_dir)
    _write_cards(features, out_dir, args)
    (out_dir / "cycle_true_rollout_summary.md").write_text(
        "# Cycle True Rollout Summary\n\n"
        "Skipped. The reliable available object is a pooled endpoint-space vector, not a graph-conditioned source state with masks, atoms, bonds, and decoder-side structure. "
        "The main audit therefore uses paired endpoint closure as a cycle proxy rather than an iterative latent rollout.\n",
        encoding="utf-8",
    )
    _final_note(out_dir, features, update_summary, risk_df, err_df)
    print(f"Saved cycle latent audit to {out_dir}")


if __name__ == "__main__":
    main()
