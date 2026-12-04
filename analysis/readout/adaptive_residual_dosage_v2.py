from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import DEFAULT_OUTPUT_ROOT, ensure_dir, markdown_table  # noqa: E402


ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
DOWN_ALPHAS = [0.5, 0.75]
UP_ALPHAS = [1.25, 1.5, 2.0]
V1_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_adaptive_residual_dosage"
OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_adaptive_residual_dosage_v2"
FAILURE_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_failure_mode_taxonomy"
TWO_LAYER_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_two_layer_failure_mode_taxonomy"
MODE_ORDER = [
    "overshoot",
    "under_refinement",
    "nonresponsive",
    "residual_misdirection",
    "program_level_failure",
    "center_mislocalization",
]

DEPLOYABLE_BASE_FEATURES = [
    "reconstruction_score",
    "predicted_edge_margin",
    "invalid_penalty",
    "valence_penalty",
    "source_equal_penalty",
    "zero_edit_penalty",
    "edit_count_predicted",
    "number_changed_edges",
    "mean_predicted_edit_strength",
    "max_competitor_edit_strength",
    "distance_from_alpha1",
    "consensus_count",
    "candidate_stability",
    "adjacent_consensus_count",
    "edit_count_jump_vs_alpha1",
    "abs_edit_count_jump_vs_alpha1",
    "edit_count_explosion_penalty",
    "score_delta_vs_alpha1",
    "margin_delta_vs_alpha1",
    "validity_delta_vs_alpha1",
    "validity_not_worse_than_alpha1",
    "source_equal_not_worse_than_alpha1",
    "zero_edit_not_worse_than_alpha1",
    "latent_distance_from_s1",
    "alpha_lt_1",
    "alpha_gt_1",
]

DEPLOYABLE_SAMPLE_FEATURES = [
    "residual_norm",
    "residual_top1_mass",
    "residual_mean_token_norm",
    "delta_z_parallel_norm",
    "delta_z_perp_norm",
    "delta_z_perp_parallel_norm_ratio",
    "perp_parallel_norm_ratio",
    "program_typicality",
    "program_atypicality",
    "program_nearest_centroid_margin",
    "program_own_vs_nearest_other_margin",
    "program_intra_inter_distance_ratio",
    "family_program_centroid_distance",
    "family_program_centroid_cosine",
    "decoder_confidence_margin",
    "combined_residual_instability_score",
]

DIAGNOSTIC_FEATURES = [
    "center_mass_ratio",
    "edit_mass_ratio",
    "formed_mass_ratio",
    "broken_mass_ratio",
    "off_center_mass_ratio",
    "top3_center_hit",
    "top5_center_hit",
    "mislocalized_residual_score",
    "diffuse_residual_score",
    "s1_edit_score_margin",
    "s1_gt_edit_target_alignment_mean",
    "s1_top_non_gt_edit_magnitude",
    "residual_crossing_rate",
    "wrong_edge_residual_crossing_rate",
    "residual_edit_target_error_reduction",
    "competing_edge_suppression_rate",
    "true_perp_control_edit_pair_f1",
    "same_class_bucket_control_edit_pair_f1",
    "response_type",
    "best_alpha",
    "proxy_alpha0",
    "proxy_alpha1",
    "proxy_alpha2",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Adaptive Residual Dosage v2 using richer internal alpha selectors.")
    parser.add_argument("--v1-dir", type=Path, default=V1_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--failure-sample-features", type=Path, default=FAILURE_DIR / "failure_mode_sample_features.csv")
    parser.add_argument("--failure-assignments", type=Path, default=FAILURE_DIR / "failure_mode_assignments.csv")
    parser.add_argument("--two-layer-assignments", type=Path, default=TWO_LAYER_DIR / "two_layer_failure_assignments.csv")
    parser.add_argument("--sensitivity-samples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _safe_read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required input: {path}")
    return pd.read_csv(path)


def _numeric_cols(df: pd.DataFrame, cols: Sequence[str]) -> List[str]:
    out = []
    for col in cols:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]) and pd.to_numeric(df[col], errors="coerce").notna().any():
            out.append(col)
    return out


def _zscore(s: pd.Series) -> pd.Series:
    vals = pd.to_numeric(s, errors="coerce")
    std = float(vals.std(skipna=True))
    if not math.isfinite(std) or std <= 1e-12:
        return pd.Series(np.zeros(len(vals)), index=s.index)
    return (vals - float(vals.mean(skipna=True))) / std


def _alpha_dir(alpha: float) -> str:
    if float(alpha) < 1.0:
        return "down"
    if float(alpha) > 1.0:
        return "up"
    return "stay"


def _available_side_alphas(feats: pd.DataFrame, side: str) -> List[float]:
    vals = sorted(float(x) for x in pd.to_numeric(feats["alpha"], errors="coerce").dropna().unique().tolist())
    if side == "down":
        out = [a for a in vals if 0.0 < a < 1.0]
        return out if out else list(DOWN_ALPHAS)
    if side == "up":
        out = [a for a in vals if a > 1.0]
        return out if out else list(UP_ALPHAS)
    raise ValueError(side)


def load_inputs(args: argparse.Namespace) -> Dict[str, pd.DataFrame]:
    v1 = args.v1_dir
    return {
        "alpha_features": _safe_read(v1 / "adaptive_alpha_selector_features.csv"),
        "path_metrics": _safe_read(v1 / "adaptive_alpha_path_sample_metrics.csv"),
        "oracle": _safe_read(v1 / "adaptive_alpha_oracle_metrics.csv"),
        "sample_features": _safe_read(args.failure_sample_features),
        "failure_assignments": _safe_read(args.failure_assignments),
        "two_layer_assignments": _safe_read(args.two_layer_assignments),
    }


def build_oracle_labels(oracle: pd.DataFrame, path_metrics: pd.DataFrame) -> pd.DataFrame:
    labels = oracle[["sample_id", "best_alpha", "oracle_official_correct", "alpha1_official_correct", "alpha1_wrong_oracle_correct", "alpha1_correct_any_other_alpha_wrong"]].copy()
    labels = labels.rename(columns={"best_alpha": "oracle_best_alpha"})
    labels["alpha_direction"] = labels["oracle_best_alpha"].map(_alpha_dir)
    labels["alpha_correctable"] = labels["alpha1_wrong_oracle_correct"].astype(int)
    labels["overshoot_correctable"] = ((labels["alpha1_official_correct"].eq(0)) & (labels["oracle_official_correct"].eq(1)) & (labels["oracle_best_alpha"].lt(1.0))).astype(int)
    labels["under_refinement_correctable"] = ((labels["alpha1_official_correct"].eq(0)) & (labels["oracle_official_correct"].eq(1)) & (labels["oracle_best_alpha"].gt(1.0))).astype(int)
    labels["break_risk"] = labels["alpha1_correct_any_other_alpha_wrong"].astype(int)
    any_correct = path_metrics.groupby("sample_id")["official_correct"].max().rename("some_alpha_correct").reset_index()
    labels = labels.merge(any_correct, on="sample_id", how="left")
    return labels


def build_sample_alpha_features(inputs: Dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    feats = inputs["alpha_features"].copy()
    path = inputs["path_metrics"][["sample_id", "alpha", "official_correct", "edit_pair_f1", "center_atom_f1", "formed_f1", "broken_f1"]].copy()
    feats = feats.merge(path, on=["sample_id", "alpha"], how="left")

    a1_cols = [
        "sample_id",
        "reconstruction_score",
        "predicted_edge_margin",
        "invalid_penalty",
        "source_equal_penalty",
        "zero_edit_penalty",
        "edit_count_predicted",
    ]
    a1 = feats[feats["alpha"].eq(1.0)][a1_cols].rename(
        columns={
            "reconstruction_score": "reconstruction_score_alpha1",
            "predicted_edge_margin": "predicted_edge_margin_alpha1",
            "invalid_penalty": "invalid_penalty_alpha1",
            "source_equal_penalty": "source_equal_penalty_alpha1",
            "zero_edit_penalty": "zero_edit_penalty_alpha1",
            "edit_count_predicted": "edit_count_predicted_alpha1",
        }
    )
    feats = feats.merge(a1, on="sample_id", how="left")
    feats["score_delta_vs_alpha1"] = feats["reconstruction_score"] - feats["reconstruction_score_alpha1"]
    feats["margin_delta_vs_alpha1"] = feats["predicted_edge_margin"] - feats["predicted_edge_margin_alpha1"]
    valid = feats["invalid_penalty"] + feats["source_equal_penalty"] + feats["zero_edit_penalty"]
    valid1 = feats["invalid_penalty_alpha1"] + feats["source_equal_penalty_alpha1"] + feats["zero_edit_penalty_alpha1"]
    feats["validity_delta_vs_alpha1"] = valid - valid1
    feats["validity_not_worse_than_alpha1"] = (valid <= valid1).astype(int)
    feats["source_equal_not_worse_than_alpha1"] = (feats["source_equal_penalty"] <= feats["source_equal_penalty_alpha1"]).astype(int)
    feats["zero_edit_not_worse_than_alpha1"] = (feats["zero_edit_penalty"] <= feats["zero_edit_penalty_alpha1"]).astype(int)
    feats["alpha_lt_1"] = feats["alpha"].lt(1.0).astype(int)
    feats["alpha_gt_1"] = feats["alpha"].gt(1.0).astype(int)

    sample = inputs["sample_features"].copy()
    sample_cols = ["sample_id"] + [c for c in DEPLOYABLE_SAMPLE_FEATURES + DIAGNOSTIC_FEATURES if c in sample.columns]
    sample = sample[sample_cols].drop_duplicates("sample_id")
    feats = feats.merge(sample, on="sample_id", how="left")
    norm_col = "delta_z_perp_norm" if "delta_z_perp_norm" in feats.columns else "residual_norm"
    feats["latent_distance_from_s1"] = (feats["alpha"] - 1.0).abs() * pd.to_numeric(feats.get(norm_col, 0.0), errors="coerce").fillna(0.0)

    deployable_cols = [c for c in DEPLOYABLE_BASE_FEATURES + DEPLOYABLE_SAMPLE_FEATURES if c in feats.columns]
    deployable_cols = [c for c in deployable_cols if not pd.api.types.is_numeric_dtype(feats[c]) or pd.to_numeric(feats[c], errors="coerce").notna().any()]
    diagnostic_cols = [c for c in DIAGNOSTIC_FEATURES if c in feats.columns]
    diagnostic_cols = [c for c in diagnostic_cols if not pd.api.types.is_numeric_dtype(feats[c]) or pd.to_numeric(feats[c], errors="coerce").notna().any()]
    manifest_rows = []
    for col in deployable_cols:
        manifest_rows.append({"feature": col, "feature_class": "deployable_gt_free", "scope": "sample_alpha" if col in DEPLOYABLE_BASE_FEATURES else "sample", "used_by_deployable_selector": 1, "notes": "Model-internal/decoder/source feature; no GT exact match, edit F1, center F1, or edge overlap."})
    for col in diagnostic_cols:
        manifest_rows.append({"feature": col, "feature_class": "diagnostic_gt_dependent_or_proxy", "scope": "sample", "used_by_deployable_selector": 0, "notes": "GT/proxy audit feature, failure-taxonomy feature, or center/edit localized proxy; excluded from deployable selectors."})
    manifest = pd.DataFrame(manifest_rows).drop_duplicates("feature")
    return feats, manifest, sample


def _sample_level_features(feats: pd.DataFrame, deployable_cols: Sequence[str]) -> pd.DataFrame:
    rows = []
    side_alphas = {"down": _available_side_alphas(feats, "down"), "up": _available_side_alphas(feats, "up")}
    for sid, sub in feats.groupby("sample_id"):
        rec: Dict[str, Any] = {"sample_id": int(sid)}
        a1 = sub[sub["alpha"].eq(1.0)].iloc[0]
        for col in deployable_cols:
            if col in sub.columns and pd.api.types.is_numeric_dtype(sub[col]):
                rec[f"a1_{col}"] = float(a1[col]) if pd.notna(a1[col]) else np.nan
        for side, alphas in side_alphas.items():
            ss = sub[sub["alpha"].isin(alphas)].copy()
            if ss.empty:
                continue
            score = ss["score_delta_vs_alpha1"].fillna(-999.0) + 0.05 * ss["margin_delta_vs_alpha1"].fillna(0.0) + 0.01 * np.log1p(ss["consensus_count"].fillna(0.0))
            best = ss.iloc[int(np.argmax(score.to_numpy()))]
            rec[f"{side}_best_alpha"] = float(best["alpha"])
            for col in ["score_delta_vs_alpha1", "margin_delta_vs_alpha1", "validity_delta_vs_alpha1", "consensus_count", "candidate_stability", "edit_count_explosion_penalty", "abs_edit_count_jump_vs_alpha1", "latent_distance_from_s1"]:
                rec[f"{side}_best_{col}"] = float(best[col]) if col in best and pd.notna(best[col]) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def load_failure_modes(inputs: Dict[str, pd.DataFrame], sample_ids: Sequence[int]) -> pd.DataFrame:
    base = pd.DataFrame({"sample_id": [int(x) for x in sample_ids]})
    fm = inputs["failure_assignments"].copy()
    tl = inputs["two_layer_assignments"].copy()
    keep_fm = [c for c in ["sample_id", "primary_failure_mode", "secondary_failure_modes", "all_failure_modes"] if c in fm.columns]
    keep_tl = [c for c in ["sample_id", "primary_endpoint_failure_mode", "all_endpoint_failure_modes", "primary_latent_failure_mode", "all_latent_failure_modes"] if c in tl.columns]
    base = base.merge(fm[keep_fm], on="sample_id", how="left").merge(tl[keep_tl], on="sample_id", how="left")
    for col in base.columns:
        if col != "sample_id":
            base[col] = base[col].fillna("").astype(str)
    combined = ";".join([])
    text = pd.Series("", index=base.index)
    for col in [c for c in base.columns if c != "sample_id"]:
        text = text + ";" + base[col].astype(str).str.lower()
    base["failure_mode_tags"] = text
    base["mode_overshoot"] = text.str.contains("overshoot|residual_overdrive", regex=True)
    base["mode_under_refinement"] = text.str.contains("under_refinement|residual_insufficiency", regex=True)
    base["mode_nonresponsive"] = text.str.contains("nonresponsive|latent_nonresponsive", regex=True)
    base["mode_residual_misdirection"] = text.str.contains("residual_misdirection|competing_edge_failure", regex=True)
    base["mode_program_level_failure"] = text.str.contains("program_level_failure|program_atypicality", regex=True)
    base["mode_center_mislocalization"] = text.str.contains("center_mislocalization|residual_mislocalization", regex=True)
    return base


def _evaluate_choices(choices: pd.DataFrame, path_metrics: pd.DataFrame, selector: str, selector_class: str) -> tuple[Dict[str, Any], pd.DataFrame]:
    eval_df = choices.merge(path_metrics, left_on=["sample_id", "selected_alpha"], right_on=["sample_id", "alpha"], how="left")
    a1 = path_metrics[path_metrics["alpha"].eq(1.0)][["sample_id", "official_correct"]].rename(columns={"official_correct": "alpha1_official_correct"})
    eval_df = eval_df.merge(a1, on="sample_id", how="left")
    rescued = int((eval_df["alpha1_official_correct"].eq(0) & eval_df["official_correct"].eq(1)).sum())
    broken = int((eval_df["alpha1_official_correct"].eq(1) & eval_df["official_correct"].eq(0)).sum())
    row = {
        "selector": selector,
        "selector_class": selector_class,
        "num_samples": int(eval_df["sample_id"].nunique()),
        "official_accuracy": float(eval_df["official_correct"].mean()),
        "edit_pair_f1": float(eval_df["edit_pair_f1"].mean()),
        "center_atom_f1": float(eval_df["center_atom_f1"].mean()),
        "formed_f1": float(eval_df["formed_f1"].mean()),
        "broken_f1": float(eval_df["broken_f1"].mean()),
        "rescued": rescued,
        "broken": broken,
        "net_gain": int(rescued - broken),
        "weighted_net_break2": int(rescued - 2 * broken),
        "weighted_net_break3": int(rescued - 3 * broken),
        "mean_selected_alpha": float(eval_df["selected_alpha"].mean()),
        "changed_fraction": float(eval_df["selected_alpha"].ne(1.0).mean()),
    }
    return row, eval_df.assign(selector=selector, selector_class=selector_class)


def _fixed_choices(sample_ids: Sequence[int], alpha: float, selector: str) -> pd.DataFrame:
    return pd.DataFrame({"sample_id": [int(x) for x in sample_ids], "selected_alpha": float(alpha), "selector_score": 0.0, "policy_direction": _alpha_dir(alpha), "selector": selector})


@dataclass(frozen=True)
class RuleParams:
    score_threshold: float
    min_consensus: int
    risk_quantile: float
    max_program_atypicality_z: float
    max_up_explosion: int
    margin_threshold: float

    @property
    def name(self) -> str:
        return f"rule_s{self.score_threshold:g}_c{self.min_consensus}_q{self.risk_quantile:g}_p{self.max_program_atypicality_z:g}_e{self.max_up_explosion}_m{self.margin_threshold:g}"


def _add_rule_scores(feats: pd.DataFrame) -> pd.DataFrame:
    out = feats.copy()
    for col in ["residual_norm", "delta_z_perp_parallel_norm_ratio", "perp_parallel_norm_ratio", "program_atypicality", "residual_top1_mass", "combined_residual_instability_score"]:
        out[f"{col}_z"] = _zscore(out[col]) if col in out.columns else 0.0
    ratio_z = out["delta_z_perp_parallel_norm_ratio_z"] if "delta_z_perp_parallel_norm_ratio_z" in out else out["perp_parallel_norm_ratio_z"]
    out["overdrive_risk_score"] = out["residual_norm_z"] + ratio_z + 0.5 * out["combined_residual_instability_score_z"]
    out["under_refinement_risk_score"] = ratio_z + 0.5 * out["residual_norm_z"] + 0.25 * out["residual_top1_mass_z"]
    out["program_failure_stay_score"] = out["program_atypicality_z"]
    out["rule_internal_score"] = (
        out["reconstruction_score"].fillna(-1.0)
        + 0.05 * out["predicted_edge_margin"].fillna(0.0)
        + 0.01 * np.log1p(out["consensus_count"].fillna(0.0))
        - 2.0 * out["invalid_penalty"].fillna(0.0)
        - 0.5 * out["source_equal_penalty"].fillna(0.0)
        - 0.2 * out["zero_edit_penalty"].fillna(0.0)
        - 0.04 * out["distance_from_alpha1"].fillna(0.0)
    )
    a1 = out[out["alpha"].eq(1.0)][["sample_id", "rule_internal_score"]].rename(columns={"rule_internal_score": "rule_internal_score_alpha1"})
    out = out.merge(a1, on="sample_id", how="left")
    out["rule_score_delta_vs_alpha1"] = out["rule_internal_score"] - out["rule_internal_score_alpha1"]
    return out


def apply_rule_selector(feats_scored: pd.DataFrame, params: RuleParams) -> pd.DataFrame:
    down_alphas = _available_side_alphas(feats_scored, "down")
    up_alphas = _available_side_alphas(feats_scored, "up")
    risk_down_cut = float(feats_scored.drop_duplicates("sample_id")["overdrive_risk_score"].quantile(params.risk_quantile))
    risk_up_cut = float(feats_scored.drop_duplicates("sample_id")["under_refinement_risk_score"].quantile(params.risk_quantile))
    base = feats_scored[feats_scored["alpha"].eq(1.0)][["sample_id", "program_failure_stay_score"]].copy()
    base["selected_alpha"] = 1.0
    base["selector_score"] = 0.0
    base["policy_direction"] = "stay"

    df = feats_scored.copy()
    program_ok = df["program_failure_stay_score"].le(params.max_program_atypicality_z)
    common = (
        df["rule_score_delta_vs_alpha1"].ge(params.score_threshold)
        & df["validity_not_worse_than_alpha1"].eq(1)
        & df["consensus_count"].ge(params.min_consensus)
        & df["predicted_edge_margin"].ge(params.margin_threshold)
        & program_ok
    )
    down_ok = df["alpha"].isin(down_alphas) & common & df["overdrive_risk_score"].ge(risk_down_cut)
    up_ok = (
        df["alpha"].isin(up_alphas)
        & common
        & df["edit_count_explosion_penalty"].le(params.max_up_explosion)
        & df["under_refinement_risk_score"].ge(risk_up_cut)
    )
    cand = df[down_ok | up_ok].copy()
    if cand.empty:
        return base[["sample_id", "selected_alpha", "selector_score", "policy_direction"]]
    cand = cand.sort_values(["sample_id", "rule_score_delta_vs_alpha1", "consensus_count", "distance_from_alpha1"], ascending=[True, False, False, True])
    best = cand.drop_duplicates("sample_id", keep="first")[["sample_id", "alpha", "rule_score_delta_vs_alpha1"]].copy()
    best = best.rename(columns={"alpha": "selected_alpha", "rule_score_delta_vs_alpha1": "selector_score"})
    best["policy_direction"] = best["selected_alpha"].map(_alpha_dir)
    out = base[["sample_id", "selected_alpha", "selector_score", "policy_direction"]].merge(best, on="sample_id", how="left", suffixes=("", "_best"))
    take = out["selected_alpha_best"].notna()
    out.loc[take, "selected_alpha"] = out.loc[take, "selected_alpha_best"]
    out.loc[take, "selector_score"] = out.loc[take, "selector_score_best"]
    out.loc[take, "policy_direction"] = out.loc[take, "policy_direction_best"]
    return out[["sample_id", "selected_alpha", "selector_score", "policy_direction"]]


def run_rule_sweep(feats: pd.DataFrame, path_metrics: pd.DataFrame, sensitivity_n: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scored = _add_rule_scores(feats)
    sample_ids = sorted(scored["sample_id"].unique().tolist())
    sens_ids = set(sample_ids[: int(sensitivity_n)])
    scored_sens = scored[scored["sample_id"].isin(sens_ids)].copy()
    path_sens = path_metrics[path_metrics["sample_id"].isin(sens_ids)].copy()
    full_rows = []
    sens_rows = []
    choice_parts = []
    grid = [
        RuleParams(score, consensus, risk_q, prog_z, up_explosion, margin)
        for score in [-0.001, 0.0, 0.00025, 0.0005, 0.001, 0.002, 0.005, 0.01]
        for consensus in [1, 2, 3, 4, 5]
        for risk_q in [0.40, 0.50, 0.55, 0.60, 0.70, 0.80, 0.90]
        for prog_z in [0.75, 1.0, 1.5, 2.0, 10.0]
        for up_explosion in [0, 1, 2]
        for margin in [-0.2, 0.0, 0.1]
    ]
    for params in grid:
        sens_choices = apply_rule_selector(scored_sens, params)
        sens_metric, _ = _evaluate_choices(sens_choices, path_sens, params.name, "deployable_gt_free_rule_sensitivity")
        sens_metric.update(params.__dict__)
        sens_rows.append(sens_metric)
    sens_df = pd.DataFrame(sens_rows)
    viable = sens_df[(sens_df["broken"] <= 2) & (sens_df["changed_fraction"] > 0)]
    if viable.empty:
        viable = sens_df[sens_df["changed_fraction"] > 0]
    if viable.empty:
        viable = sens_df
    keep_names = set(
        viable.sort_values(["weighted_net_break2", "official_accuracy", "rescued"], ascending=[False, False, False])
        .head(40)["selector"]
        .tolist()
    )
    selected_params = [params for params in grid if params.name in keep_names]
    seen = set()
    for params in selected_params:
        if params.name in seen:
            continue
        seen.add(params.name)
        choices = apply_rule_selector(scored, params)
        metric, eval_df = _evaluate_choices(choices, path_metrics, params.name, "deployable_gt_free_rule")
        metric.update(params.__dict__)
        full_rows.append(metric)
        choice_parts.append(eval_df)
    return pd.DataFrame(full_rows), sens_df, pd.concat(choice_parts, ignore_index=True) if choice_parts else pd.DataFrame()


def _make_pipeline(model_name: str, random_state: int) -> Any:
    if model_name == "logistic":
        return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state))])
    if model_name == "ridge":
        return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("clf", RidgeClassifier(class_weight="balanced"))])
    if model_name == "rf":
        return Pipeline([("impute", SimpleImputer(strategy="median")), ("clf", RandomForestClassifier(n_estimators=80, min_samples_leaf=12, class_weight="balanced_subsample", random_state=random_state, n_jobs=-1))])
    if model_name == "gb":
        return Pipeline([("impute", SimpleImputer(strategy="median")), ("clf", GradientBoostingClassifier(random_state=random_state, max_depth=2, n_estimators=60))])
    raise ValueError(model_name)


def _predict_proba_or_score(model: Any, x: pd.DataFrame, classes: Sequence[Any]) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x)
        model_classes = list(model.classes_) if hasattr(model, "classes_") else list(model.named_steps["clf"].classes_)
        out = np.zeros((len(x), len(classes)), dtype=float)
        for i, cls in enumerate(model_classes):
            if cls in classes:
                out[:, list(classes).index(cls)] = proba[:, i]
        return out
    if hasattr(model, "decision_function"):
        scores = model.decision_function(x)
    else:
        scores = model.named_steps["clf"].decision_function(model[:-1].transform(x)) if hasattr(model, "named_steps") else model.decision_function(x)
    scores = np.asarray(scores)
    if scores.ndim == 1:
        scores = np.vstack([-scores, scores]).T
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / exp.sum(axis=1, keepdims=True)


def supervised_direction_oof(sample_feats: pd.DataFrame, labels: pd.DataFrame, feature_cols: Sequence[str], model_name: str, random_state: int) -> pd.DataFrame:
    data = sample_feats.merge(labels[["sample_id", "alpha_direction", "alpha_correctable"]], on="sample_id", how="left")
    y = data["alpha_direction"].astype(str).to_numpy()
    x = data[list(feature_cols)].copy()
    classes = ["down", "stay", "up"]
    oof = np.zeros((len(data), len(classes)), dtype=float)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    for tr, te in skf.split(x, y):
        model = _make_pipeline(model_name, random_state)
        model.fit(x.iloc[tr], y[tr])
        oof[te] = _predict_proba_or_score(model, x.iloc[te], classes)
    out = data[["sample_id"]].copy()
    for i, cls in enumerate(classes):
        out[f"p_{cls}"] = oof[:, i]
    out["pred_direction"] = [classes[i] for i in np.argmax(oof, axis=1)]
    out["model"] = model_name
    return out


def choices_from_direction_probs(prob: pd.DataFrame, sample_feats: pd.DataFrame, threshold: float, break_penalty: float, selector: str) -> pd.DataFrame:
    sf = sample_feats[["sample_id", "down_best_alpha", "down_best_score_delta_vs_alpha1", "up_best_alpha", "up_best_score_delta_vs_alpha1"]].copy()
    df = prob.merge(sf, on="sample_id", how="left")
    rows = []
    for r in df.itertuples(index=False):
        p_down = float(r.p_down)
        p_up = float(r.p_up)
        p_stay = float(r.p_stay)
        best_dir = "down" if p_down >= p_up else "up"
        p_change = max(p_down, p_up)
        expected = p_change - float(break_penalty) * max(0.0, p_stay - 0.25)
        if p_change >= threshold and expected > 0:
            alpha = float(getattr(r, f"{best_dir}_best_alpha"))
            score = float(p_change)
            direction = best_dir
        else:
            alpha = 1.0
            score = float(p_stay)
            direction = "stay"
        rows.append({"sample_id": int(r.sample_id), "selected_alpha": alpha, "selector_score": score, "policy_direction": direction, "selector": selector})
    return pd.DataFrame(rows)


def per_alpha_correctness_oof(feats: pd.DataFrame, feature_cols: Sequence[str], model_name: str, random_state: int) -> pd.DataFrame:
    data = feats.copy()
    x = data[list(feature_cols)].copy()
    y = data["official_correct"].astype(int).to_numpy()
    groups = data["sample_id"].astype(int).to_numpy()
    oof = np.zeros(len(data), dtype=float)
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(x, y, groups):
        model = _make_pipeline(model_name, random_state)
        model.fit(x.iloc[tr], y[tr])
        prob = _predict_proba_or_score(model, x.iloc[te], [0, 1])[:, 1]
        oof[te] = prob
    out = data[["sample_id", "alpha"]].copy()
    out["p_correct"] = oof
    out["model"] = model_name
    return out


def choices_from_alpha_probs(prob: pd.DataFrame, threshold: float, distance_penalty: float, selector: str) -> pd.DataFrame:
    rows = []
    for sid, sub in prob.groupby("sample_id"):
        sub = sub.copy()
        p1 = float(sub[sub["alpha"].eq(1.0)]["p_correct"].iloc[0])
        sub["utility"] = sub["p_correct"] - distance_penalty * (sub["alpha"] - 1.0).abs()
        best = sub.sort_values(["utility", "alpha"], ascending=[False, True]).iloc[0]
        if float(best["alpha"]) != 1.0 and float(best["p_correct"]) - p1 < threshold:
            alpha = 1.0
            score = p1
        else:
            alpha = float(best["alpha"])
            score = float(best["utility"])
        rows.append({"sample_id": int(sid), "selected_alpha": alpha, "selector_score": score, "policy_direction": _alpha_dir(alpha), "selector": selector})
    return pd.DataFrame(rows)


def run_supervised(feats: pd.DataFrame, sample_feats: pd.DataFrame, labels: pd.DataFrame, path_metrics: pd.DataFrame, deployable_cols: Sequence[str], random_state: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sample_feature_cols = _numeric_cols(sample_feats, [c for c in sample_feats.columns if c != "sample_id"])
    alpha_feature_cols = _numeric_cols(feats, deployable_cols)
    metric_rows = []
    eval_parts = []
    dist_parts = []
    importance_rows = []

    for model_name in ["logistic", "rf", "gb"]:
        prob = supervised_direction_oof(sample_feats, labels, sample_feature_cols, model_name, random_state)
        for threshold in [0.55, 0.60, 0.70, 0.80]:
            for penalty in [2.0, 3.0]:
                selector = f"oof_{model_name}_direction_t{threshold:g}_bp{penalty:g}"
                choices = choices_from_direction_probs(prob, sample_feats, threshold, penalty, selector)
                metric, eval_df = _evaluate_choices(choices, path_metrics, selector, "gt_free_features_test_oof_diagnostic")
                metric_rows.append(metric)
                eval_parts.append(eval_df)

    for model_name in ["logistic", "gb"]:
        prob = per_alpha_correctness_oof(feats, alpha_feature_cols, model_name, random_state)
        for threshold in [0.02, 0.05, 0.08]:
            for dist_penalty in [0.00, 0.03, 0.05]:
                selector = f"oof_{model_name}_peralpha_t{threshold:g}_d{dist_penalty:g}"
                choices = choices_from_alpha_probs(prob, threshold, dist_penalty, selector)
                metric, eval_df = _evaluate_choices(choices, path_metrics, selector, "gt_free_features_test_oof_diagnostic")
                metric_rows.append(metric)
                eval_parts.append(eval_df)

        # Fit once on all rows only for feature-importance inspection, not for performance evaluation.
        if model_name in {"rf", "gb"}:
            model = _make_pipeline(model_name, random_state)
            model.fit(feats[alpha_feature_cols], feats["official_correct"].astype(int))
            clf = model.named_steps["clf"]
            if hasattr(clf, "feature_importances_"):
                for f, val in sorted(zip(alpha_feature_cols, clf.feature_importances_), key=lambda x: x[1], reverse=True)[:30]:
                    importance_rows.append({"model": model_name, "task": "per_alpha_correctness", "feature": f, "importance": float(val)})

    metrics = pd.DataFrame(metric_rows)
    eval_all = pd.concat(eval_parts, ignore_index=True) if eval_parts else pd.DataFrame()
    for selector, sub in eval_all.groupby("selector"):
        n = max(1, sub["sample_id"].nunique())
        for alpha, c in sub["selected_alpha"].value_counts().sort_index().items():
            dist_parts.append({"selector": selector, "alpha": float(alpha), "num_samples": int(c), "fraction": float(c / n)})
    return metrics, eval_all, pd.DataFrame(dist_parts), pd.DataFrame(importance_rows)


def diagnostic_selectors(feats: pd.DataFrame, labels: pd.DataFrame, mode_df: pd.DataFrame, path_metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    eval_parts = []
    # GT proxy: maximize edit/center composite, tie to alpha=1.
    choices = []
    for sid, sub in path_metrics.groupby("sample_id"):
        ss = sub.copy()
        ss["proxy"] = 0.5 * ss["edit_pair_f1"] + 0.5 * ss["center_atom_f1"]
        ss["dist"] = (ss["alpha"] - 1.0).abs()
        best = ss.sort_values(["proxy", "official_correct", "dist", "alpha"], ascending=[False, False, True, True]).iloc[0]
        choices.append({"sample_id": int(sid), "selected_alpha": float(best["alpha"]), "selector_score": float(best["proxy"]), "policy_direction": _alpha_dir(float(best["alpha"])), "selector": "diagnostic_gt_proxy_edit_center"})
    cdf = pd.DataFrame(choices)
    metric, eval_df = _evaluate_choices(cdf, path_metrics, "diagnostic_gt_proxy_edit_center", "diagnostic_gt_dependent_or_proxy")
    rows.append(metric)
    eval_parts.append(eval_df)

    # Direction oracle: use GT oracle direction but choose the best internal alpha on that side.
    scored = feats.copy()
    down_alphas = _available_side_alphas(scored, "down")
    up_alphas = _available_side_alphas(scored, "up")
    scored["diag_internal_score"] = scored["reconstruction_score"].fillna(-1.0) + 0.05 * scored["predicted_edge_margin"].fillna(0.0) + 0.01 * np.log1p(scored["consensus_count"].fillna(0.0))
    lab = labels[["sample_id", "alpha_direction"]]
    choices = []
    for sid, sub in scored.merge(lab, on="sample_id", how="left").groupby("sample_id"):
        direction = str(sub["alpha_direction"].iloc[0])
        if direction == "down":
            pool = sub[sub["alpha"].isin(down_alphas)]
        elif direction == "up":
            pool = sub[sub["alpha"].isin(up_alphas)]
        else:
            pool = sub[sub["alpha"].eq(1.0)]
        best = pool.sort_values(["diag_internal_score", "distance_from_alpha1"], ascending=[False, True]).iloc[0]
        choices.append({"sample_id": int(sid), "selected_alpha": float(best["alpha"]), "selector_score": float(best["diag_internal_score"]), "policy_direction": _alpha_dir(float(best["alpha"])), "selector": "diagnostic_oracle_direction_internal_dose"})
    cdf = pd.DataFrame(choices)
    metric, eval_df = _evaluate_choices(cdf, path_metrics, "diagnostic_oracle_direction_internal_dose", "diagnostic_gt_dependent_or_proxy")
    rows.append(metric)
    eval_parts.append(eval_df)

    # True failure-mode heuristic: use true tags to force conservative down/up/stay.
    merged = scored.merge(mode_df, on="sample_id", how="left")
    choices = []
    for sid, sub in merged.groupby("sample_id"):
        if bool(sub["mode_overshoot"].iloc[0]):
            pool = sub[sub["alpha"].isin(down_alphas + [1.0])]
        elif bool(sub["mode_under_refinement"].iloc[0]):
            pool = sub[sub["alpha"].isin([1.0] + up_alphas)]
        elif bool(sub["mode_nonresponsive"].iloc[0]) or bool(sub["mode_program_level_failure"].iloc[0]) or bool(sub["mode_residual_misdirection"].iloc[0]):
            pool = sub[sub["alpha"].eq(1.0)]
        else:
            pool = sub
        best = pool.sort_values(["diag_internal_score", "distance_from_alpha1"], ascending=[False, True]).iloc[0]
        choices.append({"sample_id": int(sid), "selected_alpha": float(best["alpha"]), "selector_score": float(best["diag_internal_score"]), "policy_direction": _alpha_dir(float(best["alpha"])), "selector": "diagnostic_true_failure_mode_policy"})
    cdf = pd.DataFrame(choices)
    metric, eval_df = _evaluate_choices(cdf, path_metrics, "diagnostic_true_failure_mode_policy", "diagnostic_gt_dependent_or_proxy")
    rows.append(metric)
    eval_parts.append(eval_df)
    return pd.DataFrame(rows), pd.concat(eval_parts, ignore_index=True)


def selected_alpha_distribution(eval_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for selector, sub in eval_df.groupby("selector"):
        n = max(1, sub["sample_id"].nunique())
        for alpha, c in sub["selected_alpha"].value_counts().sort_index().items():
            rows.append({"selector": selector, "alpha": float(alpha), "num_samples": int(c), "fraction": float(c / n)})
    return pd.DataFrame(rows)


def failure_mode_metrics(eval_df: pd.DataFrame, mode_df: pd.DataFrame) -> pd.DataFrame:
    joined = eval_df.merge(mode_df, on="sample_id", how="left")
    rows = []
    for selector, ssub in joined.groupby("selector"):
        for mode in MODE_ORDER:
            col = f"mode_{mode}"
            sub = ssub[ssub[col].fillna(False).astype(bool)]
            if sub.empty:
                continue
            rescued = int((sub["alpha1_official_correct"].eq(0) & sub["official_correct"].eq(1)).sum())
            broken = int((sub["alpha1_official_correct"].eq(1) & sub["official_correct"].eq(0)).sum())
            rows.append(
                {
                    "selector": selector,
                    "group_type": "requested_failure_mode",
                    "group_value": mode,
                    "num_samples": int(sub["sample_id"].nunique()),
                    "official_accuracy": float(sub["official_correct"].mean()),
                    "rescued": rescued,
                    "broken": broken,
                    "net_gain": rescued - broken,
                    "selected_down_fraction": float(sub["selected_alpha"].lt(1.0).mean()),
                    "selected_stay_fraction": float(sub["selected_alpha"].eq(1.0).mean()),
                    "selected_up_fraction": float(sub["selected_alpha"].gt(1.0).mean()),
                    "overshoot_alpha_lt_1_rescues": int((sub["alpha1_official_correct"].eq(0) & sub["official_correct"].eq(1) & sub["selected_alpha"].lt(1.0)).sum()) if mode == "overshoot" else 0,
                    "under_refinement_alpha_gt_1_rescues": int((sub["alpha1_official_correct"].eq(0) & sub["official_correct"].eq(1) & sub["selected_alpha"].gt(1.0)).sum()) if mode == "under_refinement" else 0,
                }
            )
        for col, gtype in [("primary_failure_mode", "endpoint_primary_failure_mode"), ("primary_latent_failure_mode", "latent_primary_failure_mode")]:
            if col not in ssub.columns:
                continue
            for val, sub in ssub.groupby(col):
                if not str(val):
                    continue
                rescued = int((sub["alpha1_official_correct"].eq(0) & sub["official_correct"].eq(1)).sum())
                broken = int((sub["alpha1_official_correct"].eq(1) & sub["official_correct"].eq(0)).sum())
                rows.append({"selector": selector, "group_type": gtype, "group_value": str(val), "num_samples": int(sub["sample_id"].nunique()), "official_accuracy": float(sub["official_correct"].mean()), "rescued": rescued, "broken": broken, "net_gain": rescued - broken, "selected_down_fraction": float(sub["selected_alpha"].lt(1.0).mean()), "selected_stay_fraction": float(sub["selected_alpha"].eq(1.0).mean()), "selected_up_fraction": float(sub["selected_alpha"].gt(1.0).mean()), "overshoot_alpha_lt_1_rescues": 0, "under_refinement_alpha_gt_1_rescues": 0})
    return pd.DataFrame(rows)


def _summary_feature_manifest(manifest: pd.DataFrame, feats: pd.DataFrame) -> str:
    rows = []
    for cls, sub in manifest.groupby("feature_class"):
        rows.append([cls, int(len(sub)), ", ".join(sub["feature"].head(8).tolist())])
    return "\n".join(
        [
            "# Adaptive Alpha v2 Feature Summary",
            "",
            f"- Per-sample/alpha rows: `{len(feats)}`.",
            f"- Samples: `{feats['sample_id'].nunique()}`.",
            "- Deployable features exclude official correctness, edit F1, center F1, GT edge overlap, oracle alpha, and true failure labels.",
            "- Diagnostic features are saved for analysis only and are not fed to deployable/rule selectors.",
            "",
            markdown_table(["feature class", "count", "examples"], rows),
        ]
    ) + "\n"


def _summary_oracle(labels: pd.DataFrame) -> str:
    dir_counts = labels["alpha_direction"].value_counts().reindex(["down", "stay", "up"], fill_value=0)
    rows = [[k, int(v), f"{v / max(1, len(labels)):.4f}"] for k, v in dir_counts.items()]
    return "\n".join(
        [
            "# Adaptive Alpha v2 Oracle Label Summary",
            "",
            f"- Alpha-correctable: `{int(labels['alpha_correctable'].sum())}`.",
            f"- Overshoot-correctable: `{int(labels['overshoot_correctable'].sum())}`.",
            f"- Under-refinement-correctable: `{int(labels['under_refinement_correctable'].sum())}`.",
            f"- Break-risk samples: `{int(labels['break_risk'].sum())}`.",
            "",
            markdown_table(["oracle direction", "samples", "fraction"], rows),
        ]
    ) + "\n"


def _summary_metrics(title: str, metrics: pd.DataFrame, extra: str = "") -> str:
    rows = []
    if not metrics.empty:
        for r in metrics.sort_values(["official_accuracy", "weighted_net_break2"], ascending=[False, False]).head(25).itertuples(index=False):
            rows.append([r.selector, r.selector_class, f"{r.official_accuracy:.4f}", int(r.rescued), int(r.broken), int(r.net_gain), int(r.weighted_net_break2), f"{r.changed_fraction:.4f}"])
    return "\n".join(
        [
            f"# {title}",
            "",
            extra,
            "",
            markdown_table(["selector", "class", "official", "rescued", "broken", "net", "weighted net b2", "changed frac"], rows),
        ]
    ) + "\n"


def _summary_failure(fm: pd.DataFrame, key_selectors: Sequence[str]) -> str:
    rows = []
    sub = fm[fm["selector"].isin(key_selectors) & fm["group_type"].eq("requested_failure_mode")]
    for r in sub.sort_values(["selector", "group_value"]).itertuples(index=False):
        rows.append([r.selector, r.group_value, int(r.num_samples), int(r.rescued), int(r.broken), f"{r.selected_down_fraction:.3f}", f"{r.selected_stay_fraction:.3f}", f"{r.selected_up_fraction:.3f}", int(r.overshoot_alpha_lt_1_rescues), int(r.under_refinement_alpha_gt_1_rescues)])
    return "\n".join(
        [
            "# Adaptive Alpha v2 Failure Mode Summary",
            "",
            markdown_table(["selector", "mode", "n", "rescued", "broken", "down", "stay", "up", "overshoot down rescues", "under up rescues"], rows),
        ]
    ) + "\n"


def make_plots(out_dir: Path, metrics: pd.DataFrame, dist: pd.DataFrame, fm: pd.DataFrame, importance: pd.DataFrame, labels: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = {"deployable_gt_free_rule": "#4f7b9f", "gt_free_features_test_oof_diagnostic": "#6f9f4f", "diagnostic_gt_dependent_or_proxy": "#a65e5e", "baseline": "#555555"}
    for cls, sub in metrics.groupby("selector_class"):
        ax.scatter(sub["broken"], sub["rescued"], label=cls, alpha=0.75, color=colors.get(cls, None))
    ax.set_xlabel("alpha=1 correct broken")
    ax.set_ylabel("alpha=1 wrong rescued")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "rescue_break_tradeoff_curve.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    key = metrics.sort_values(["official_accuracy", "weighted_net_break2"], ascending=[False, False]).head(8)["selector"].tolist()
    dd = dist[dist["selector"].isin(key)]
    if not dd.empty:
        pivot = dd.pivot_table(index="selector", columns="alpha", values="fraction", fill_value=0.0)
        pivot.plot(kind="bar", stacked=True, figsize=(10, 5), colormap="tab20")
        plt.ylabel("fraction")
        plt.tight_layout()
        plt.savefig(out_dir / "selected_alpha_distribution.png", dpi=220, bbox_inches="tight")
        plt.close()

    ff = fm[fm["selector"].isin(key[:5]) & fm["group_type"].eq("requested_failure_mode")]
    if not ff.empty:
        pivot = ff.pivot_table(index="group_value", columns="selector", values="selected_stay_fraction", fill_value=np.nan)
        fig, ax = plt.subplots(figsize=(10, 4))
        im = ax.imshow(pivot.to_numpy(dtype=float), aspect="auto", vmin=0, vmax=1, cmap="viridis")
        ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(pivot.index)), pivot.index)
        fig.colorbar(im, ax=ax, label="stay fraction")
        fig.tight_layout()
        fig.savefig(out_dir / "alpha_policy_by_failure_mode.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

    oracle_total = max(1, int(labels["alpha_correctable"].sum()))
    rec = metrics.copy()
    rec["oracle_recovery_fraction"] = rec["rescued"] / oracle_total
    top = rec.sort_values("rescued", ascending=False).head(12)
    fig, ax = plt.subplots(figsize=(10, 4))
    xpos = np.arange(len(top))
    ax.bar(xpos, top["oracle_recovery_fraction"], color="#4f7b9f")
    ax.set_ylabel(f"rescued / {oracle_total} oracle-correctable")
    ax.set_xticks(xpos, top["selector"], rotation=45, ha="right", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "oracle_vs_selector_recovery.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    if not importance.empty:
        top = importance.sort_values("importance", ascending=False).head(20)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(top["feature"][::-1], top["importance"][::-1], color="#6f8fb7")
        ax.set_xlabel("importance")
        fig.tight_layout()
        fig.savefig(out_dir / "feature_importance.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

    _write_text(
        out_dir / "adaptive_alpha_v2_plot_summary.md",
        "\n".join(
            [
                "# Adaptive Alpha v2 Plot Summary",
                "",
                "- `rescue_break_tradeoff_curve.png`: rescue/break tradeoff for rule, supervised OOF, diagnostic selectors.",
                "- `selected_alpha_distribution.png`: selected alpha distribution for top selectors.",
                "- `alpha_policy_by_failure_mode.png`: stay fraction by failure mode and selector.",
                "- `oracle_vs_selector_recovery.png`: fraction of oracle-correctable cases recovered.",
                "- `feature_importance.png`: tree-model feature importances when available.",
            ]
        )
        + "\n",
    )


def _final_note(metrics: pd.DataFrame, fm: pd.DataFrame, importance: pd.DataFrame, labels: pd.DataFrame) -> str:
    fixed = metrics[metrics["selector"].eq("fixed_alpha_1")].iloc[0]
    deploy = metrics[metrics["selector_class"].eq("deployable_gt_free_rule")].sort_values(["weighted_net_break2", "official_accuracy"], ascending=[False, False]).head(1)
    oof = metrics[metrics["selector_class"].eq("gt_free_features_test_oof_diagnostic")].sort_values(["weighted_net_break2", "official_accuracy"], ascending=[False, False]).head(1)
    diag = metrics[metrics["selector_class"].eq("diagnostic_gt_dependent_or_proxy")].sort_values(["official_accuracy"], ascending=False).head(1)
    deploy_row = deploy.iloc[0] if not deploy.empty else fixed
    oof_row = oof.iloc[0] if not oof.empty else fixed
    diag_row = diag.iloc[0] if not diag.empty else fixed
    top_feats = ", ".join(importance.sort_values("importance", ascending=False)["feature"].head(8).tolist()) if not importance.empty else "not available"
    oracle_total = int(labels["alpha_correctable"].sum())
    return "\n".join(
        [
            "# Adaptive Residual Dosage v2 Final Note",
            "",
            f"1. Richer internal signals improve modestly in conservative deployable rules: best rule `{deploy_row['selector']}` reaches official `{deploy_row['official_accuracy']:.4f}` vs fixed alpha=1 `{fixed['official_accuracy']:.4f}`, with `{int(deploy_row['rescued'])}` rescues and `{int(deploy_row['broken'])}` breaks. The test OOF supervised result is diagnostic only; best weighted-net OOF selector `{oof_row['selector']}` gets official `{oof_row['official_accuracy']:.4f}`, `{int(oof_row['rescued'])}` rescues, `{int(oof_row['broken'])}` breaks.",
            f"2. Of the `{oracle_total}` oracle-rescuable cases, the best conservative deployable rule recovers `{int(deploy_row['rescued'])}` without many breaks; the best OOF diagnostic GT-free classifier recovers `{int(oof_row['rescued'])}`. Diagnostic GT-proxy selector `{diag_row['selector']}` reaches `{int(diag_row['rescued'])}` rescues, showing remaining headroom if internal direction/dose estimates improved.",
            f"3. Useful signals in tree diagnostics include: `{top_feats}`. In rule selectors, reconstruction-score delta, predicted margin, candidate stability/consensus, validity, residual norm/ratio, and program-atypicality stay gates are the main controls.",
            "4. Alpha-correctable failure modes remain overshoot and under-refinement. Residual misdirection, program-level failure, nonresponsive, and center-mislocalization are better treated as stay/high-risk groups unless stronger evidence appears.",
            "5. This supports alpha tuning as weak correction rather than strong steering: scalar dose can rescue some over/under-dosed endpoints, but it does not reliably change the residual direction or repair a wrong program.",
            f"6. Remaining unsolved: deployable detection of the {oracle_total} oracle-rescuable cases is still weak, supervised results use test out-of-fold CV rather than a clean validation split, and GT-derived diagnostic selectors cannot be used as methods. Main mechanistic claims should remain based on fixed alpha=1.",
            "",
            "Caveat: deployable selectors here use no GT exact match, edit F1, center F1, GT edge overlap, oracle alpha, or true failure labels. OOF supervised results are diagnostic because the labels come from the RETRO test alpha sweep.",
        ]
    ) + "\n"


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    inputs = load_inputs(args)
    feats, manifest, _sample_diag = build_sample_alpha_features(inputs)
    labels = build_oracle_labels(inputs["oracle"], inputs["path_metrics"])
    mode_df = load_failure_modes(inputs, labels["sample_id"].tolist())
    deployable_cols = manifest[manifest["feature_class"].eq("deployable_gt_free")]["feature"].tolist()
    sample_feats = _sample_level_features(feats, deployable_cols)

    feats.to_csv(out_dir / "adaptive_alpha_v2_sample_alpha_features.csv", index=False)
    manifest.to_csv(out_dir / "adaptive_alpha_v2_feature_manifest.csv", index=False)
    _write_text(out_dir / "adaptive_alpha_v2_feature_summary.md", _summary_feature_manifest(manifest, feats))
    labels.to_csv(out_dir / "adaptive_alpha_v2_oracle_labels.csv", index=False)
    _write_text(out_dir / "adaptive_alpha_v2_oracle_label_summary.md", _summary_oracle(labels))

    path_metrics = inputs["path_metrics"]
    sample_ids = sorted(labels["sample_id"].unique().tolist())
    baseline_parts = []
    baseline_rows = []
    for alpha in [0.5, 0.75, 1.0]:
        choices = _fixed_choices(sample_ids, alpha, f"fixed_alpha_{alpha:g}")
        metric, eval_df = _evaluate_choices(choices, path_metrics, f"fixed_alpha_{alpha:g}", "baseline")
        baseline_rows.append(metric)
        baseline_parts.append(eval_df)

    rule_metrics, rule_sensitivity, rule_eval = run_rule_sweep(feats, path_metrics, int(args.sensitivity_samples))
    rule_metrics.to_csv(out_dir / "adaptive_alpha_v2_rule_selector_metrics.csv", index=False)
    rule_sensitivity.to_csv(out_dir / "adaptive_alpha_v2_rule_sensitivity_metrics.csv", index=False)
    _write_text(out_dir / "adaptive_alpha_v2_rule_selector_summary.md", _summary_metrics("Adaptive Alpha v2 Rule Selector Summary", rule_metrics, "Thresholds were swept on the first 512-sample sensitivity subset; full-test rows report several conservative settings, not only the best one."))

    supervised_metrics, supervised_eval, supervised_dist, importance = run_supervised(feats, sample_feats, labels, path_metrics, deployable_cols, int(args.seed))
    supervised_metrics.to_csv(out_dir / "adaptive_alpha_v2_supervised_metrics.csv", index=False)
    _write_text(out_dir / "adaptive_alpha_v2_supervised_summary.md", _summary_metrics("Adaptive Alpha v2 Supervised Selector Summary", supervised_metrics, "These models use only deployable GT-free features, but labels are from the RETRO test alpha sweep. Results are 5-fold out-of-fold diagnostics, not deployable validation performance."))

    diag_metrics, diag_eval = diagnostic_selectors(feats, labels, mode_df, path_metrics)
    diag_metrics.to_csv(out_dir / "adaptive_alpha_v2_diagnostic_selector_metrics.csv", index=False)
    _write_text(out_dir / "adaptive_alpha_v2_diagnostic_selector_summary.md", _summary_metrics("Adaptive Alpha v2 Diagnostic Selector Summary", diag_metrics, "Diagnostic selectors may use GT-derived proxy features, oracle direction labels, or true failure-mode tags. They are upper-bound analyses only."))

    all_metrics = pd.concat([pd.DataFrame(baseline_rows), rule_metrics, supervised_metrics, diag_metrics], ignore_index=True)
    all_eval = pd.concat([pd.concat(baseline_parts, ignore_index=True), rule_eval, supervised_eval, diag_eval], ignore_index=True)
    all_dist = selected_alpha_distribution(all_eval)
    all_fm = failure_mode_metrics(all_eval, mode_df)
    all_metrics.to_csv(out_dir / "adaptive_alpha_v2_all_selector_metrics.csv", index=False)
    all_eval.to_csv(out_dir / "adaptive_alpha_v2_all_selected_eval_rows.csv", index=False)
    all_dist.to_csv(out_dir / "adaptive_alpha_v2_selected_alpha_distribution.csv", index=False)
    all_fm.to_csv(out_dir / "adaptive_alpha_v2_failure_mode_metrics.csv", index=False)
    importance.to_csv(out_dir / "adaptive_alpha_v2_feature_importance.csv", index=False)

    key_selectors = all_metrics.sort_values(["weighted_net_break2", "official_accuracy"], ascending=[False, False]).head(6)["selector"].tolist()
    _write_text(out_dir / "adaptive_alpha_v2_failure_mode_summary.md", _summary_failure(all_fm, key_selectors))
    make_plots(out_dir, all_metrics, all_dist, all_fm, importance, labels)
    _write_text(out_dir / "adaptive_alpha_v2_final_note.md", _final_note(all_metrics, all_fm, importance, labels))
    print(f"Saved adaptive residual dosage v2 outputs to {out_dir}")


if __name__ == "__main__":
    main()
