from __future__ import annotations

import argparse
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import DEFAULT_OUTPUT_ROOT, ensure_dir, markdown_table  # noqa: E402


INTERMEDIATE_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_intermediate_state_decode"
NODE_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_node_residual_audit"
FAITHFULNESS_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_mechanism_card_faithfulness"
CAUSAL_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_mechanism_card_causal_audit"
RECON_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_reconstruction_parallel_residual_audit"
DOSAGE_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_residual_dosage_response"
PROGRAM_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_family_program_centroid_audit"
TRANSFORMATION_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_transformation_mechanism_audit"
FULLTEST_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_fulltest"
RETRO_LABEL_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_retro_test_0samples"
OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_failure_mode_taxonomy"

FAILURE_MODES = [
    "program_level_failure",
    "center_mislocalization",
    "competing_edge_failure",
    "under_refinement",
    "overshoot",
    "nonresponsive",
    "refinement_level_failure",
    "template_or_prototype_insufficiency",
    "program_atypical_hard_case",
    "residual_instability_high_risk",
]

PRIMARY_PRIORITY = [
    "program_level_failure",
    "center_mislocalization",
    "competing_edge_failure",
    "under_refinement",
    "overshoot",
    "nonresponsive",
    "refinement_level_failure",
    "template_or_prototype_insufficiency",
    "program_atypical_hard_case",
    "residual_instability_high_risk",
]

WARNING_MODES = [
    "correct_but_diffuse",
    "correct_but_program_atypical",
    "correct_but_low_margin",
]

EXPECTED_FIELDS: Dict[str, tuple[str, str]] = {
    "sample_id": ("retro labels", "primary join key"),
    "reaction_class": ("retro labels/stage", "grouping"),
    "bond_edit_count": ("retro labels/stage", "bond difficulty grouping"),
    "bond_edit_count_bucket": ("retro labels/stage", "bond difficulty grouping"),
    "official_correct_full": ("official eval path", "defines wrong/correct labels"),
    "s0_official_correct": ("intermediate-state decode", "stage trajectory"),
    "smid_official_correct": ("intermediate-state decode", "stage trajectory"),
    "s1_official_correct": ("intermediate-state decode", "stage trajectory"),
    "invalid_output": ("intermediate-state decode S1", "decode quality flag"),
    "source_equal_output": ("intermediate-state decode S1", "decode quality flag"),
    "zero_edit_output": ("intermediate-state decode S1", "decode quality flag"),
    "s0_edit_pair_f1": ("intermediate-state decode", "program/refinement quality"),
    "smid_edit_pair_f1": ("intermediate-state decode", "program/refinement quality"),
    "s1_edit_pair_f1": ("intermediate-state decode", "program/refinement quality"),
    "s0_formed_f1": ("intermediate-state decode", "formed-edge quality"),
    "smid_formed_f1": ("intermediate-state decode", "formed-edge quality"),
    "s1_formed_f1": ("intermediate-state decode", "formed-edge quality"),
    "s0_center_atom_f1": ("intermediate-state decode", "center localization quality"),
    "smid_center_atom_f1": ("intermediate-state decode", "center localization quality"),
    "s1_center_atom_f1": ("intermediate-state decode", "center localization quality"),
    "s1_minus_smid_edit_pair_f1": ("derived from stage metrics", "residual edit gain"),
    "s1_minus_smid_formed_f1": ("derived from stage metrics", "residual formed gain"),
    "s1_minus_smid_center_atom_f1": ("derived from stage metrics", "residual center gain"),
    "s1_minus_smid_official_correct": ("derived from stage metrics", "official residual gain"),
    "smid_minus_s0_edit_pair_f1": ("derived from stage metrics", "program-stage gain"),
    "smid_minus_s0_formed_f1": ("derived from stage metrics", "program-stage gain"),
    "smid_minus_s0_center_atom_f1": ("derived from stage metrics", "program-stage gain"),
    "smid_minus_s0_official_correct": ("derived from stage metrics", "program-stage gain"),
    "center_mass_ratio": ("node residual audit", "residual localization"),
    "edit_mass_ratio": ("node residual audit", "residual localization"),
    "formed_mass_ratio": ("node residual audit", "residual localization"),
    "broken_mass_ratio": ("node residual audit", "residual localization"),
    "off_center_mass_ratio": ("node residual audit", "residual mislocalization"),
    "residual_entropy": ("node residual audit", "diffuseness/instability"),
    "top3_center_hit": ("node residual audit", "center hit proxy"),
    "top5_center_hit": ("node residual audit", "center hit proxy"),
    "mislocalized_residual_score": ("node residual audit", "mislocalized residual proxy"),
    "node_geometry_risk": ("node residual audit", "optional precomputed risk score"),
    "suppress_topk_official_drop": ("mechanism-card causal audit", "necessity proxy"),
    "suppress_topk_edit_drop": ("mechanism-card causal audit", "necessity proxy"),
    "suppress_topk_formed_drop": ("mechanism-card causal audit", "necessity proxy"),
    "suppress_topk_center_drop": ("mechanism-card causal audit", "necessity proxy"),
    "rescue_topk_official_gain": ("mechanism-card causal audit", "sufficiency proxy"),
    "rescue_topk_edit_gain": ("mechanism-card causal audit", "sufficiency proxy"),
    "rescue_topk_formed_gain": ("mechanism-card causal audit", "sufficiency proxy"),
    "rescue_topk_center_gain": ("mechanism-card causal audit", "sufficiency proxy"),
    "residual_edit_target_error_reduction": ("reconstruction audit", "edit-edge refinement"),
    "residual_crossing_rate": ("reconstruction audit", "boundary crossing"),
    "formed_residual_crossing_rate": ("reconstruction audit", "formed-edge crossing"),
    "edit_residual_crossing_rate": ("reconstruction audit", "edit-edge crossing"),
    "competing_edge_suppression_rate": ("reconstruction residual controls", "competing-edge suppression proxy"),
    "wrong_edge_residual_crossing_rate": ("reconstruction residual controls", "wrong-edge crossing proxy"),
    "s1_edit_score_margin": ("reconstruction margin audit", "edit-edge margin"),
    "s1_top_non_gt_edit_magnitude": ("reconstruction margin audit", "wrong competing edge score proxy"),
    "best_alpha": ("dosage response", "residual dose optimum"),
    "response_type": ("dosage response", "dose-response class"),
    "proxy_alpha0": ("dosage response", "alpha path"),
    "proxy_alpha1": ("dosage response", "alpha path"),
    "proxy_alpha2": ("dosage response", "alpha path"),
    "alpha1_vs_best_proxy_gap": ("derived from dosage response", "under/over refinement proxy"),
    "edit_f1_alpha0": ("dosage response", "alpha path"),
    "edit_f1_alpha1": ("dosage response", "alpha path"),
    "edit_f1_alpha2": ("dosage response", "alpha path"),
    "center_f1_alpha0": ("dosage response", "alpha path"),
    "center_f1_alpha1": ("dosage response", "alpha path"),
    "center_f1_alpha2": ("dosage response", "alpha path"),
    "family_program_centroid_distance": ("family-program centroid audit", "program atypicality"),
    "program_typicality": ("family-program centroid audit", "program typicality"),
    "program_atypicality": ("family-program centroid audit", "program atypicality"),
    "delta_z_perp_norm": ("family-program centroid audit", "residual norm"),
    "delta_z_parallel_norm": ("family-program centroid audit", "program norm"),
    "delta_z_perp_parallel_norm_ratio": ("family-program centroid audit", "residual/program ratio"),
    "program_smid_to_s1_edit_gain": ("family-program centroid audit", "centroid-audit residual gain"),
    "program_smid_to_s1_center_gain": ("family-program centroid audit", "centroid-audit residual gain"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build model-side failure-mode taxonomy from existing trusted USPTO-50K audit outputs.")
    parser.add_argument("--intermediate-dir", type=Path, default=INTERMEDIATE_DIR)
    parser.add_argument("--node-dir", type=Path, default=NODE_DIR)
    parser.add_argument("--faithfulness-dir", type=Path, default=FAITHFULNESS_DIR)
    parser.add_argument("--causal-dir", type=Path, default=CAUSAL_DIR)
    parser.add_argument("--reconstruction-dir", type=Path, default=RECON_DIR)
    parser.add_argument("--dosage-dir", type=Path, default=DOSAGE_DIR)
    parser.add_argument("--program-dir", type=Path, default=PROGRAM_DIR)
    parser.add_argument("--transformation-dir", type=Path, default=TRANSFORMATION_DIR)
    parser.add_argument("--fulltest-dir", type=Path, default=FULLTEST_DIR)
    parser.add_argument("--retro-label-dir", type=Path, default=RETRO_LABEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--group-min-size", type=int, default=15)
    return parser.parse_args()


def _read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    return pd.read_csv(path, **kwargs) if path.exists() else pd.DataFrame()


def _finite_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()


def _fmt(x: Any, digits: int = 4) -> str:
    if x is None:
        return "NA"
    if isinstance(x, (float, np.floating)):
        if not math.isfinite(float(x)):
            return "NA"
        return f"{float(x):.{digits}f}"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return str(x)


def _safe_mean(s: pd.Series) -> float:
    values = _finite_series(s)
    return float(values.mean()) if len(values) else float("nan")


def _join_multilabel(labels: Iterable[str]) -> str:
    unique = [x for x in dict.fromkeys(labels) if x]
    return ";".join(unique) if unique else ""


def _has_label(label_string: Any, label: str) -> bool:
    if not isinstance(label_string, str) or not label_string:
        return False
    return label in set(label_string.split(";"))


def _merge(left: pd.DataFrame, right: pd.DataFrame, source_name: str, manifest_rows: List[Dict[str, Any]]) -> pd.DataFrame:
    if right.empty:
        manifest_rows.append({"artifact": source_name, "status": "missing", "rows": 0, "columns": ""})
        return left
    cols = [c for c in right.columns if c != "sample_id" and c not in left.columns]
    keep = ["sample_id"] + cols
    manifest_rows.append({"artifact": source_name, "status": "loaded", "rows": len(right), "columns": ",".join(cols)})
    return left.merge(right[keep], on="sample_id", how="left")


def _pivot_stage(stage: pd.DataFrame) -> pd.DataFrame:
    if stage.empty:
        return pd.DataFrame()
    use = stage[stage["direction"].eq("retro")].copy()
    use["stage"] = use["stage"].str.lower()
    metrics = [
        "official_correct",
        "invalid_output",
        "source_equal_output",
        "zero_edit_output",
        "edit_pair_f1",
        "formed_f1",
        "broken_f1",
        "center_atom_f1",
        "edit_count_match",
        "edit_count_abs_error",
        "pred_edit_count",
    ]
    pieces = []
    for stage_name in ["s0", "smid", "s1"]:
        sub = use[use["stage"].eq(stage_name)].copy()
        if sub.empty:
            continue
        keep = ["sample_id"] + [c for c in metrics if c in sub.columns]
        sub = sub[keep].rename(columns={c: f"{stage_name}_{c}" for c in keep if c != "sample_id"})
        pieces.append(sub)
    if not pieces:
        return pd.DataFrame()
    out = pieces[0]
    for piece in pieces[1:]:
        out = out.merge(piece, on="sample_id", how="outer")
    for metric in ["edit_pair_f1", "formed_f1", "broken_f1", "center_atom_f1", "official_correct"]:
        s1 = f"s1_{metric}"
        smid = f"smid_{metric}"
        s0 = f"s0_{metric}"
        if s1 in out.columns and smid in out.columns:
            out[f"s1_minus_smid_{metric}"] = out[s1] - out[smid]
        if smid in out.columns and s0 in out.columns:
            out[f"smid_minus_s0_{metric}"] = out[smid] - out[s0]
    return out


def _node_features(node_dir: Path) -> pd.DataFrame:
    node = _read_csv(node_dir / "node_uncertainty_features.csv")
    if node.empty:
        return pd.DataFrame()
    node = node[node["direction"].eq("retro")].copy()
    rename = {
        "perp_reaction_center_atom_mass_ratio": "center_mass_ratio",
        "perp_edit_atom_mass_ratio": "edit_mass_ratio",
        "perp_formed_atom_mass_ratio": "formed_mass_ratio",
        "perp_broken_atom_mass_ratio": "broken_mass_ratio",
        "perp_off_center_mass_ratio": "off_center_mass_ratio",
        "perp_entropy": "residual_entropy",
        "perp_top3_center_hit": "top3_center_hit",
        "perp_top5_center_hit": "top5_center_hit",
        "perp_mislocalized_residual_score": "mislocalized_residual_score",
        "perp_diffuse_residual_score": "diffuse_residual_score",
        "perp_norm_sum": "residual_norm_sum",
        "perp_norm_mean": "residual_norm_mean",
        "perp_parallel_norm_ratio": "perp_parallel_norm_ratio",
        "confidence_margin": "decoder_confidence_margin",
    }
    keep = ["sample_id"] + [c for c in rename if c in node.columns]
    out = node[keep].rename(columns=rename)
    if "center_mass_ratio" in out.columns and "off_center_mass_ratio" in out.columns and "residual_entropy" in out.columns:
        out["combined_residual_instability_score"] = (
            (1.0 - pd.to_numeric(out["center_mass_ratio"], errors="coerce"))
            + pd.to_numeric(out["off_center_mass_ratio"], errors="coerce")
            + pd.to_numeric(out["residual_entropy"], errors="coerce")
        )
    return out


def _causal_features(causal_dir: Path) -> pd.DataFrame:
    card = _read_csv(causal_dir / "card_faithfulness_scores.csv")
    if card.empty:
        return pd.DataFrame()
    card = card[card["direction"].eq("retro")].copy()
    if "k" in card.columns and (card["k"] == 3).any():
        card = card[card["k"].eq(3)].copy()
    rename = {
        "official_drop": "suppress_topk_official_drop",
        "edit_pair_f1_drop": "suppress_topk_edit_drop",
        "formed_f1_drop": "suppress_topk_formed_drop",
        "center_atom_f1_drop": "suppress_topk_center_drop",
        "official_gain": "rescue_topk_official_gain",
        "edit_pair_f1_gain": "rescue_topk_edit_gain",
        "formed_f1_gain": "rescue_topk_formed_gain",
        "center_atom_f1_gain": "rescue_topk_center_gain",
        "topk_center_hit": "causal_topk_center_hit",
        "topk_edit_hit": "causal_topk_edit_hit",
    }
    keep = ["sample_id"] + [c for c in rename if c in card.columns]
    return card[keep].rename(columns=rename)


def _reconstruction_features(recon_dir: Path) -> pd.DataFrame:
    pieces: List[pd.DataFrame] = []
    margin = _read_csv(recon_dir / "reconstruction_sample_margin_metrics.csv")
    if not margin.empty:
        margin = margin[margin["direction"].eq("retro")].copy()
        stage_pieces = []
        for stage_name in ["smid", "s1"]:
            sub = margin[margin["stage"].eq(stage_name)].copy()
            if sub.empty:
                continue
            rename = {
                "gt_edit_target_alignment_mean": f"{stage_name}_gt_edit_target_alignment_mean",
                "top_non_gt_edit_magnitude": f"{stage_name}_top_non_gt_edit_magnitude",
                "formed_edge_score_mean": f"{stage_name}_formed_edge_score_mean",
                "center_edge_score_mean": f"{stage_name}_center_edge_score_mean",
                "decoded_edit_count": f"{stage_name}_decoded_edit_count",
                "edit_score_margin": f"{stage_name}_edit_score_margin",
            }
            keep = ["sample_id"] + [c for c in rename if c in sub.columns]
            stage_pieces.append(sub[keep].rename(columns=rename))
        if stage_pieces:
            merged = stage_pieces[0]
            for piece in stage_pieces[1:]:
                merged = merged.merge(piece, on="sample_id", how="outer")
            pieces.append(merged)

    contrib = _read_csv(recon_dir / "reconstruction_contribution_ratio.csv")
    if not contrib.empty:
        contrib = contrib[contrib["direction"].eq("retro")].copy()
        rows: List[Dict[str, Any]] = []
        for sample_id, g in contrib.groupby("sample_id"):
            row: Dict[str, Any] = {"sample_id": sample_id}
            if "decoder_target_crossing" in g.columns:
                row["residual_crossing_rate"] = _safe_mean(g["decoder_target_crossing"])
            if {"decoder_formed_edge", "decoder_formed_present_crossing"}.issubset(g.columns):
                sub = g[g["decoder_formed_edge"].eq(1)]
                row["formed_residual_crossing_rate"] = _safe_mean(sub["decoder_formed_present_crossing"])
            if {"h5_edit_edge", "decoder_target_crossing"}.issubset(g.columns):
                sub = g[g["h5_edit_edge"].eq(1)]
                row["edit_residual_crossing_rate"] = _safe_mean(sub["decoder_target_crossing"])
            if {"h5_edit_edge", "decoder_edit_edge", "decoder_target_crossing"}.issubset(g.columns):
                sub = g[g["h5_edit_edge"].eq(0) & g["decoder_edit_edge"].eq(1)]
                row["wrong_edge_residual_crossing_rate_from_contribution"] = _safe_mean(sub["decoder_target_crossing"])
            if {"h5_edit_edge", "residual_target_error_reduction"}.issubset(g.columns):
                sub = g[g["h5_edit_edge"].eq(1)]
                row["residual_edit_target_error_reduction"] = _safe_mean(sub["residual_target_error_reduction"])
            rows.append(row)
        pieces.append(pd.DataFrame(rows))

    edge = _read_csv(recon_dir / "residual_control_edge_sample_metrics.csv")
    if not edge.empty:
        edge = edge[edge["direction"].eq("retro") & edge["variant"].eq("true_perp")].copy()
        if not edge.empty:
            edge["crossing_rate"] = pd.to_numeric(edge["crossing_numerator"], errors="coerce") / pd.to_numeric(
                edge["crossing_denominator"], errors="coerce"
            ).replace(0, np.nan)
            edge["target_error_reduction_mean"] = pd.to_numeric(edge["sum_residual_target_error_reduction"], errors="coerce") / pd.to_numeric(
                edge["num_edges"], errors="coerce"
            ).replace(0, np.nan)
            pivot = edge.pivot_table(
                index="sample_id",
                columns="edge_group",
                values=["crossing_rate", "target_error_reduction_mean"],
                aggfunc="mean",
            )
            pivot.columns = [f"true_{group}_{metric}" for metric, group in pivot.columns]
            pivot = pivot.reset_index()
            rename = {
                "true_decoder_edit_edge_target_error_reduction_mean": "residual_edit_target_error_reduction_control",
                "true_decoder_edit_edge_crossing_rate": "edit_residual_crossing_rate_control",
                "true_decoder_formed_edge_crossing_rate": "formed_residual_crossing_rate_control",
                "true_false_positive_high_score_pair_at_smid_target_error_reduction_mean": "competing_edge_suppression_rate",
                "true_false_positive_high_score_pair_at_smid_crossing_rate": "wrong_edge_residual_crossing_rate",
            }
            pivot = pivot.rename(columns=rename)
            pieces.append(pivot)

    controls = _read_csv(recon_dir / "residual_control_sample_metrics.csv")
    if not controls.empty:
        controls = controls[controls["direction"].eq("retro")].copy()
        true = controls[controls["variant"].eq("true_perp")].copy()
        same = controls[controls["residual_kind"].eq("sample_shuffle_same_class_bucket")].copy()
        metrics = ["official_correct", "edit_pair_f1", "formed_f1", "center_atom_f1"]
        control_rows = []
        if not true.empty:
            t = true.groupby("sample_id")[metrics].mean().add_prefix("true_perp_control_").reset_index()
            control_rows.append(t)
        if not same.empty:
            s = same.groupby("sample_id")[metrics].mean().add_prefix("same_class_bucket_control_").reset_index()
            control_rows.append(s)
        if control_rows:
            out = control_rows[0]
            for piece in control_rows[1:]:
                out = out.merge(piece, on="sample_id", how="outer")
            for metric in metrics:
                a = f"true_perp_control_{metric}"
                b = f"same_class_bucket_control_{metric}"
                if a in out.columns and b in out.columns:
                    out[f"true_minus_same_class_bucket_{metric}"] = out[a] - out[b]
            pieces.append(out)

    if not pieces:
        return pd.DataFrame()
    out = pieces[0]
    for piece in pieces[1:]:
        out = out.merge(piece, on="sample_id", how="outer")
    for preferred, fallback in [
        ("residual_edit_target_error_reduction", "residual_edit_target_error_reduction_control"),
        ("edit_residual_crossing_rate", "edit_residual_crossing_rate_control"),
        ("formed_residual_crossing_rate", "formed_residual_crossing_rate_control"),
        ("wrong_edge_residual_crossing_rate", "wrong_edge_residual_crossing_rate_from_contribution"),
    ]:
        if preferred not in out.columns and fallback in out.columns:
            out[preferred] = out[fallback]
        elif preferred in out.columns and fallback in out.columns:
            out[preferred] = out[preferred].combine_first(out[fallback])
    return out


def _dosage_features(dosage_dir: Path) -> pd.DataFrame:
    sample = _read_csv(dosage_dir / "dosage_sample_response_metrics.csv")
    pieces: List[pd.DataFrame] = []
    if not sample.empty:
        sample = sample[sample["direction"].eq("retro")].copy() if "direction" in sample.columns else sample.copy()
        keep_cols = [
            "sample_id",
            "proxy_alpha0",
            "proxy_alpha1",
            "proxy_alpha2",
            "proxy_gain_0_to_1",
            "proxy_drop_1_to_2",
            "best_alpha",
            "best_proxy",
            "edit_f1_alpha0",
            "edit_f1_alpha1",
            "edit_f1_alpha2",
            "formed_f1_alpha0",
            "formed_f1_alpha1",
            "formed_f1_alpha2",
            "center_f1_alpha0",
            "center_f1_alpha1",
            "center_f1_alpha2",
            "official_alpha1",
            "response_type",
            "residual_norm",
            "residual_top1_mass",
            "residual_mean_token_norm",
            "residual_norm_group",
            "residual_localization_group",
        ]
        out = sample[[c for c in keep_cols if c in sample.columns]].copy()
        if {"best_proxy", "proxy_alpha1"}.issubset(out.columns):
            out["alpha1_vs_best_proxy_gap"] = out["best_proxy"] - out["proxy_alpha1"]
        pieces.append(out)

    path = _read_csv(dosage_dir / "dosage_path_sample_metrics.csv")
    if not path.empty:
        path = path[path["direction"].eq("retro")].copy()
        selected = path[path["alpha"].isin([0.0, 0.5, 0.75, 1.0, 2.0])].copy()
        if not selected.empty:
            value_cols = [c for c in ["official_correct", "edit_pair_f1", "formed_f1", "center_atom_f1"] if c in selected.columns]
            pivot = selected.pivot_table(index="sample_id", columns="alpha", values=value_cols, aggfunc="mean")
            def name(metric: str, alpha: float) -> str:
                tag = str(alpha).replace(".", "p").replace("-", "neg")
                return f"dosage_alpha{tag}_{metric}"

            pivot.columns = [name(metric, alpha) for metric, alpha in pivot.columns]
            pieces.append(pivot.reset_index())

    recon = _read_csv(dosage_dir / "dosage_reconstruction_sample_score_metrics.csv")
    if not recon.empty:
        selected = recon[recon["alpha"].isin([0.0, 0.5, 0.75, 1.0, 2.0])].copy()
        if not selected.empty:
            value_cols = [c for c in ["edit_edge_margin", "top_non_gt_edit_magnitude", "edit_target_alignment"] if c in selected.columns]
            pivot = selected.pivot_table(index="sample_id", columns="alpha", values=value_cols, aggfunc="mean")
            pivot.columns = [f"dosage_alpha{str(alpha).replace('.', 'p')}_{metric}" for metric, alpha in pivot.columns]
            pieces.append(pivot.reset_index())

    if not pieces:
        return pd.DataFrame()
    out = pieces[0]
    for piece in pieces[1:]:
        out = out.merge(piece, on="sample_id", how="outer")
    return out


def _program_features(program_dir: Path) -> pd.DataFrame:
    pieces: List[pd.DataFrame] = []
    typical = _read_csv(program_dir / "family_program_typicality_sample_metrics.csv")
    if not typical.empty:
        typical = typical[
            typical["direction"].eq("retro")
            & typical["label_type"].eq("reaction_class")
            & typical["object"].eq("delta_z_parallel")
        ].copy()
        rename = {
            "program_typicality_cosine": "program_typicality",
            "program_atypicality": "program_atypicality",
            "delta_z_parallel_norm": "delta_z_parallel_norm",
            "delta_z_perp_norm": "delta_z_perp_norm",
            "delta_z_perp_parallel_norm_ratio": "delta_z_perp_parallel_norm_ratio",
            "s1_minus_smid_edit_pair_f1": "program_smid_to_s1_edit_gain",
            "s1_minus_smid_formed_f1": "program_smid_to_s1_formed_gain",
            "s1_minus_smid_center_atom_f1": "program_smid_to_s1_center_gain",
            "s1_minus_smid_official_correct": "program_smid_to_s1_official_gain",
            "nearest_centroid_correct": "program_nearest_centroid_correct",
            "nearest_centroid_margin": "program_nearest_centroid_margin",
            "own_vs_nearest_other_margin": "program_own_vs_nearest_other_margin",
            "intra_inter_distance_ratio": "program_intra_inter_distance_ratio",
        }
        keep = ["sample_id"] + [c for c in rename if c in typical.columns]
        pieces.append(typical[keep].rename(columns=rename))
    centroid = _read_csv(program_dir / "family_program_centroid_sample_metrics.csv")
    if not centroid.empty:
        centroid = centroid[
            centroid["direction"].eq("retro")
            & centroid["label_type"].eq("reaction_class")
            & centroid["object"].eq("delta_z_parallel")
        ].copy()
        rename = {
            "own_centroid_distance": "family_program_centroid_distance",
            "own_centroid_cosine": "family_program_centroid_cosine",
        }
        keep = ["sample_id"] + [c for c in rename if c in centroid.columns]
        pieces.append(centroid[keep].rename(columns=rename))
    if not pieces:
        return pd.DataFrame()
    out = pieces[0]
    for piece in pieces[1:]:
        out = out.merge(piece, on="sample_id", how="outer")
    return out


def build_feature_table(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest_rows: List[Dict[str, Any]] = []
    labels = _read_csv(args.retro_label_dir / "labels.csv")
    if labels.empty:
        raise FileNotFoundError(f"Missing retro labels at {args.retro_label_dir / 'labels.csv'}")
    labels = labels[labels["direction"].eq("retro")].copy() if "direction" in labels.columns else labels.copy()
    base_cols = [
        "sample_id",
        "reaction_class",
        "bond_edit_count",
        "bond_edit_count_bucket",
        "final_correctness",
        "confidence_margin",
        "formed_count",
        "broken_count",
        "changed_order_count",
        "pred_smiles",
        "gt_smiles",
    ]
    features = labels[[c for c in base_cols if c in labels.columns]].rename(
        columns={"final_correctness": "label_final_correctness", "confidence_margin": "label_confidence_margin"}
    )
    manifest_rows.append({"artifact": "retro labels", "status": "loaded", "rows": len(labels), "columns": ",".join(features.columns)})

    full = _read_csv(args.fulltest_dir / "retro_final_correctness_labels.csv")
    if not full.empty:
        full = full[full["direction"].eq("retro")].copy() if "direction" in full.columns else full.copy()
        full = full[["sample_id", "final_correctness"]].rename(columns={"final_correctness": "official_correct_full"})
        features = features.merge(full, on="sample_id", how="left")
        manifest_rows.append({"artifact": "official fulltest retro correctness", "status": "loaded", "rows": len(full), "columns": "official_correct_full"})
    else:
        manifest_rows.append({"artifact": "official fulltest retro correctness", "status": "missing", "rows": 0, "columns": ""})

    stage = _pivot_stage(_read_csv(args.intermediate_dir / "stage_sample_metrics.csv"))
    features = _merge(features, stage, "intermediate-state stage_sample_metrics", manifest_rows)

    for col in ["invalid_output", "source_equal_output", "zero_edit_output"]:
        s1_col = f"s1_{col}"
        if s1_col in features.columns:
            features[col] = features[s1_col]
    if "official_correct_full" not in features.columns:
        features["official_correct_full"] = np.nan
    if "s1_official_correct" in features.columns:
        features["official_correct"] = features["official_correct_full"].combine_first(features["s1_official_correct"])
    else:
        features["official_correct"] = features["official_correct_full"]

    for name, builder in [
        ("node residual audit features", lambda: _node_features(args.node_dir)),
        ("mechanism-card causal k=3 features", lambda: _causal_features(args.causal_dir)),
        ("reconstruction residual/margin features", lambda: _reconstruction_features(args.reconstruction_dir)),
        ("dosage response features", lambda: _dosage_features(args.dosage_dir)),
        ("family-program centroid features", lambda: _program_features(args.program_dir)),
    ]:
        features = _merge(features, builder(), name, manifest_rows)

    if {"s1_minus_smid_edit_pair_f1", "s1_minus_smid_center_atom_f1"}.issubset(features.columns):
        features["residual_edit_center_gain"] = features[["s1_minus_smid_edit_pair_f1", "s1_minus_smid_center_atom_f1"]].mean(axis=1)
    if "residual_norm" not in features.columns:
        if "delta_z_perp_norm" in features.columns:
            features["residual_norm"] = features["delta_z_perp_norm"]
        elif "residual_norm_sum" in features.columns:
            features["residual_norm"] = features["residual_norm_sum"]

    for field in EXPECTED_FIELDS:
        if field not in features.columns:
            features[field] = np.nan

    manifest = pd.DataFrame(manifest_rows)
    return features.sort_values("sample_id").reset_index(drop=True), manifest


def compute_thresholds(features: pd.DataFrame) -> pd.DataFrame:
    threshold_cols = [
        "smid_edit_pair_f1",
        "smid_center_atom_f1",
        "s1_edit_pair_f1",
        "s1_center_atom_f1",
        "s1_formed_f1",
        "s1_minus_smid_edit_pair_f1",
        "s1_minus_smid_center_atom_f1",
        "residual_edit_center_gain",
        "center_mass_ratio",
        "off_center_mass_ratio",
        "residual_entropy",
        "mislocalized_residual_score",
        "combined_residual_instability_score",
        "competing_edge_suppression_rate",
        "wrong_edge_residual_crossing_rate",
        "s1_edit_score_margin",
        "s1_top_non_gt_edit_magnitude",
        "proxy_alpha1",
        "alpha1_vs_best_proxy_gap",
        "residual_norm",
        "delta_z_perp_norm",
        "delta_z_perp_parallel_norm_ratio",
        "program_atypicality",
        "family_program_centroid_distance",
        "true_perp_control_edit_pair_f1",
        "same_class_bucket_control_edit_pair_f1",
        "true_minus_same_class_bucket_edit_pair_f1",
        "true_perp_control_center_atom_f1",
        "same_class_bucket_control_center_atom_f1",
        "true_minus_same_class_bucket_center_atom_f1",
    ]
    rows = []
    for col in threshold_cols:
        if col not in features.columns:
            rows.append({"feature": col, "available": False, "n": 0, "q10": np.nan, "q25_low": np.nan, "q75_high": np.nan, "q90_very_high": np.nan})
            continue
        values = _finite_series(features[col])
        if values.empty:
            rows.append({"feature": col, "available": False, "n": 0, "q10": np.nan, "q25_low": np.nan, "q75_high": np.nan, "q90_very_high": np.nan})
            continue
        rows.append(
            {
                "feature": col,
                "available": True,
                "n": int(len(values)),
                "min": float(values.min()),
                "q10": float(values.quantile(0.10)),
                "q25_low": float(values.quantile(0.25)),
                "median": float(values.quantile(0.50)),
                "q75_high": float(values.quantile(0.75)),
                "q90_very_high": float(values.quantile(0.90)),
                "max": float(values.max()),
            }
        )
    return pd.DataFrame(rows)


class Thresholds:
    def __init__(self, threshold_df: pd.DataFrame):
        self.values: Dict[str, Dict[str, float]] = {}
        for _, row in threshold_df.iterrows():
            self.values[str(row["feature"])] = {
                "q10": float(row.get("q10", np.nan)),
                "q25": float(row.get("q25_low", np.nan)),
                "q75": float(row.get("q75_high", np.nan)),
                "q90": float(row.get("q90_very_high", np.nan)),
                "min": float(row.get("min", np.nan)),
                "max": float(row.get("max", np.nan)),
            }

    def is_low(self, row: pd.Series, col: str) -> bool:
        val = pd.to_numeric(pd.Series([row.get(col)]), errors="coerce").iloc[0]
        thr = self.values.get(col, {}).get("q25", np.nan)
        max_val = self.values.get(col, {}).get("max", np.nan)
        if pd.notna(val) and pd.notna(thr) and pd.notna(max_val) and thr >= max_val:
            return bool(val < thr)
        return bool(pd.notna(val) and pd.notna(thr) and val <= thr)

    def is_very_low(self, row: pd.Series, col: str) -> bool:
        val = pd.to_numeric(pd.Series([row.get(col)]), errors="coerce").iloc[0]
        thr = self.values.get(col, {}).get("q10", np.nan)
        return bool(pd.notna(val) and pd.notna(thr) and val <= thr)

    def is_high(self, row: pd.Series, col: str) -> bool:
        val = pd.to_numeric(pd.Series([row.get(col)]), errors="coerce").iloc[0]
        thr = self.values.get(col, {}).get("q75", np.nan)
        min_val = self.values.get(col, {}).get("min", np.nan)
        if pd.notna(val) and pd.notna(thr) and pd.notna(min_val) and thr <= min_val:
            return bool(val > thr)
        return bool(pd.notna(val) and pd.notna(thr) and val >= thr)

    def is_very_high(self, row: pd.Series, col: str) -> bool:
        val = pd.to_numeric(pd.Series([row.get(col)]), errors="coerce").iloc[0]
        thr = self.values.get(col, {}).get("q90", np.nan)
        return bool(pd.notna(val) and pd.notna(thr) and val >= thr)

    def q25(self, col: str) -> float:
        return self.values.get(col, {}).get("q25", np.nan)

    def q75(self, col: str) -> float:
        return self.values.get(col, {}).get("q75", np.nan)


def _nonnull_fraction(row: pd.Series, fields: Sequence[str]) -> float:
    if not fields:
        return 0.0
    return float(sum(pd.notna(row.get(f)) for f in fields) / len(fields))


def assign_modes(features: pd.DataFrame, threshold_df: pd.DataFrame) -> pd.DataFrame:
    thr = Thresholds(threshold_df)
    rows: List[Dict[str, Any]] = []
    for _, row in features.iterrows():
        wrong = bool(pd.to_numeric(pd.Series([row.get("official_correct")]), errors="coerce").fillna(0).iloc[0] == 0)
        modes: List[str] = []
        warnings: List[str] = []
        evidence: Dict[str, List[str]] = {}
        fields: Dict[str, List[str]] = {}

        def add(mode: str, ev: Sequence[str], used_fields: Sequence[str]) -> None:
            if mode not in modes:
                modes.append(mode)
            evidence[mode] = list(ev)
            fields[mode] = list(used_fields)

        smid_edit_low = thr.is_low(row, "smid_edit_pair_f1")
        smid_center_low = thr.is_low(row, "smid_center_atom_f1")
        s1_edit_low = thr.is_low(row, "s1_edit_pair_f1")
        s1_center_low = thr.is_low(row, "s1_center_atom_f1")
        residual_gain_low = thr.is_low(row, "residual_edit_center_gain") or thr.is_low(row, "s1_minus_smid_edit_pair_f1") or thr.is_low(row, "s1_minus_smid_center_atom_f1")
        program_high = thr.is_high(row, "program_atypicality") or thr.is_high(row, "family_program_centroid_distance")
        program_very_high = thr.is_very_high(row, "program_atypicality") or thr.is_very_high(row, "family_program_centroid_distance")
        residual_norm_high = thr.is_high(row, "residual_norm") or thr.is_high(row, "delta_z_perp_norm")
        center_mass_low = thr.is_low(row, "center_mass_ratio")
        off_center_high = thr.is_high(row, "off_center_mass_ratio")
        top_hit_miss = (pd.notna(row.get("top3_center_hit")) and float(row.get("top3_center_hit")) <= 0) or (
            pd.notna(row.get("top5_center_hit")) and float(row.get("top5_center_hit")) <= 0
        )

        if wrong and (smid_edit_low or smid_center_low) and program_high:
            ev = []
            if smid_edit_low:
                ev.append("Smid edit F1 is low")
            if smid_center_low:
                ev.append("Smid center F1 is low")
            ev.append("program atypicality/centroid distance is high")
            add("program_level_failure", ev, ["smid_edit_pair_f1", "smid_center_atom_f1", "program_atypicality", "family_program_centroid_distance"])

        if wrong and (center_mass_low or off_center_high or top_hit_miss):
            ev = []
            if center_mass_low:
                ev.append("center residual mass is low")
            if off_center_high:
                ev.append("off-center residual mass is high")
            if top_hit_miss:
                ev.append("top-k residual atoms miss the reaction center")
            add("center_mislocalization", ev, ["center_mass_ratio", "off_center_mass_ratio", "top3_center_hit", "top5_center_hit", "s1_center_atom_f1"])

        competing_checks = [
            (thr.is_low(row, "competing_edge_suppression_rate"), "competing-edge suppression proxy is low"),
            (thr.is_high(row, "wrong_edge_residual_crossing_rate"), "wrong-edge residual crossing is high"),
            (thr.is_high(row, "s1_top_non_gt_edit_magnitude"), "wrong competing edge score is high"),
            (thr.is_low(row, "s1_edit_score_margin"), "edit-edge margin is low"),
        ]
        competing_evidence = [txt for ok, txt in competing_checks if ok]
        if wrong and len(competing_evidence) >= 2:
            add(
                "competing_edge_failure",
                competing_evidence,
                ["competing_edge_suppression_rate", "wrong_edge_residual_crossing_rate", "s1_top_non_gt_edit_magnitude", "s1_edit_score_margin"],
            )

        response_type = row.get("response_type")
        best_alpha = pd.to_numeric(pd.Series([row.get("best_alpha")]), errors="coerce").iloc[0]
        alpha2_better = False
        for metric in ["proxy", "edit_f1", "center_f1"]:
            a1 = pd.to_numeric(pd.Series([row.get(f"{metric}_alpha1")]), errors="coerce").iloc[0]
            a2 = pd.to_numeric(pd.Series([row.get(f"{metric}_alpha2")]), errors="coerce").iloc[0]
            if pd.notna(a1) and pd.notna(a2) and a2 > a1:
                alpha2_better = True
        alpha1_low = thr.is_low(row, "proxy_alpha1") or thr.is_low(row, "edit_f1_alpha1") or thr.is_low(row, "center_f1_alpha1") or s1_edit_low or s1_center_low
        if wrong and alpha1_low and ((pd.notna(best_alpha) and best_alpha > 1.0) or alpha2_better or response_type == "monotonic_improver"):
            ev = ["alpha=1 quality remains low"]
            if pd.notna(best_alpha) and best_alpha > 1.0:
                ev.append("best alpha is greater than 1")
            if alpha2_better:
                ev.append("alpha=2 improves over alpha=1")
            if response_type == "monotonic_improver":
                ev.append("dosage response is monotonic-improver")
            add("under_refinement", ev, ["proxy_alpha1", "edit_f1_alpha1", "center_f1_alpha1", "best_alpha", "response_type"])

        alpha05 = pd.to_numeric(pd.Series([row.get("dosage_alpha0p5_edit_pair_f1")]), errors="coerce").iloc[0]
        alpha075 = pd.to_numeric(pd.Series([row.get("dosage_alpha0p75_edit_pair_f1")]), errors="coerce").iloc[0]
        alpha1 = pd.to_numeric(pd.Series([row.get("edit_f1_alpha1")]), errors="coerce").iloc[0]
        alpha1_worse_than_mid = (pd.notna(alpha1) and pd.notna(alpha05) and alpha1 < alpha05) or (pd.notna(alpha1) and pd.notna(alpha075) and alpha1 < alpha075)
        if wrong and response_type == "overshoot" and ((pd.notna(best_alpha) and best_alpha < 1.0) or alpha1_worse_than_mid):
            ev = ["dosage response is overshoot"]
            if pd.notna(best_alpha) and best_alpha < 1.0:
                ev.append("best alpha is below 1")
            if alpha1_worse_than_mid:
                ev.append("alpha=1 is worse than a lower dose")
            add("overshoot", ev, ["response_type", "best_alpha", "edit_f1_alpha1", "dosage_alpha0p5_edit_pair_f1", "dosage_alpha0p75_edit_pair_f1"])

        proxy_range = pd.to_numeric(pd.Series([row.get("best_proxy")]), errors="coerce").iloc[0] - pd.to_numeric(pd.Series([row.get("proxy_alpha0")]), errors="coerce").iloc[0]
        path_flat = bool(pd.notna(proxy_range) and proxy_range <= max(0.0, thr.q25("alpha1_vs_best_proxy_gap")))
        stages_low = smid_edit_low and smid_center_low and s1_edit_low and s1_center_low
        if wrong and response_type == "nonresponsive" and (stages_low or path_flat or pd.isna(proxy_range)):
            ev = ["dosage response is nonresponsive"]
            if stages_low:
                ev.append("S0/Smid/S1 quality remains low")
            if path_flat:
                ev.append("alpha path is flat")
            add("nonresponsive", ev, ["response_type", "proxy_alpha0", "best_proxy", "smid_edit_pair_f1", "smid_center_atom_f1", "s1_edit_pair_f1", "s1_center_atom_f1"])

        smid_not_low = not smid_edit_low and not smid_center_low and pd.notna(row.get("smid_edit_pair_f1")) and pd.notna(row.get("smid_center_atom_f1"))
        if wrong and smid_not_low and (s1_edit_low or s1_center_low or residual_gain_low):
            ev = ["Smid edit/center quality is not in the low quartile"]
            if s1_edit_low:
                ev.append("S1 edit F1 is low")
            if s1_center_low:
                ev.append("S1 center F1 is low")
            if residual_gain_low:
                ev.append("Smid-to-S1 residual gain is low")
            add("refinement_level_failure", ev, ["smid_edit_pair_f1", "smid_center_atom_f1", "s1_edit_pair_f1", "s1_center_atom_f1", "residual_edit_center_gain"])

        true_strong = thr.is_high(row, "true_perp_control_edit_pair_f1") or thr.is_high(row, "true_perp_control_center_atom_f1")
        control_weak = thr.is_low(row, "same_class_bucket_control_edit_pair_f1") or thr.is_low(row, "same_class_bucket_control_center_atom_f1")
        true_minus_high = thr.is_high(row, "true_minus_same_class_bucket_edit_pair_f1") or thr.is_high(row, "true_minus_same_class_bucket_center_atom_f1")
        if wrong and true_strong and control_weak and true_minus_high:
            add(
                "template_or_prototype_insufficiency",
                ["true sample residual is strong but same-class/bucket residual controls are weak"],
                [
                    "true_perp_control_edit_pair_f1",
                    "true_perp_control_center_atom_f1",
                    "same_class_bucket_control_edit_pair_f1",
                    "same_class_bucket_control_center_atom_f1",
                    "true_minus_same_class_bucket_edit_pair_f1",
                ],
            )

        if wrong and program_very_high and residual_norm_high and (smid_edit_low or smid_center_low):
            add(
                "program_atypical_hard_case",
                ["program atypicality is very high", "residual norm is high", "Smid quality is low"],
                ["program_atypicality", "family_program_centroid_distance", "residual_norm", "delta_z_perp_norm", "smid_edit_pair_f1", "smid_center_atom_f1"],
            )

        instability_checks = [
            (thr.is_high(row, "residual_entropy"), "residual entropy is high"),
            (off_center_high, "off-center residual mass is high"),
            (thr.is_low(row, "s1_edit_score_margin"), "edit-edge margin is low"),
            (thr.is_high(row, "mislocalized_residual_score"), "mislocalized residual score is high"),
            (thr.is_high(row, "combined_residual_instability_score"), "combined residual instability proxy is high"),
        ]
        instability_evidence = [txt for ok, txt in instability_checks if ok]
        if wrong and len(instability_evidence) >= 2:
            add(
                "residual_instability_high_risk",
                instability_evidence,
                ["residual_entropy", "off_center_mass_ratio", "s1_edit_score_margin", "mislocalized_residual_score", "combined_residual_instability_score"],
            )

        if not wrong:
            if center_mass_low or off_center_high or thr.is_high(row, "residual_entropy"):
                warnings.append("correct_but_diffuse")
            if program_high:
                warnings.append("correct_but_program_atypical")
            if thr.is_low(row, "s1_edit_score_margin"):
                warnings.append("correct_but_low_margin")

        if wrong and not modes:
            modes = ["untyped_proxy_insufficient"]
            evidence["untyped_proxy_insufficient"] = ["no available proxy rule fired strongly enough"]
            fields["untyped_proxy_insufficient"] = []

        primary = ""
        if wrong:
            for mode in PRIMARY_PRIORITY:
                if mode in modes:
                    primary = mode
                    break
            if not primary:
                primary = modes[0]

        primary_fields = fields.get(primary, [])
        completeness = _nonnull_fraction(row, primary_fields) if primary else 1.0
        evidence_count = len(evidence.get(primary, []))
        if not wrong:
            confidence = "not_applicable"
        elif primary == "untyped_proxy_insufficient":
            confidence = "low"
        elif completeness >= 0.75 and evidence_count >= 2:
            confidence = "high"
        elif completeness >= 0.50:
            confidence = "medium"
        else:
            confidence = "low"

        if primary:
            explanation = "; ".join(evidence.get(primary, [])[:3])
        elif warnings:
            explanation = "Correct sample with diagnostic warning: " + ", ".join(warnings)
        else:
            explanation = "No failure mode assigned because the official S1/full prediction is correct."

        secondary = [m for m in modes if m != primary]
        rows.append(
            {
                "sample_id": row["sample_id"],
                "official_correct": row.get("official_correct"),
                "reaction_class": row.get("reaction_class"),
                "bond_edit_count": row.get("bond_edit_count"),
                "bond_edit_count_bucket": row.get("bond_edit_count_bucket"),
                "primary_failure_mode": primary,
                "secondary_failure_modes": _join_multilabel(secondary),
                "all_failure_modes": _join_multilabel(modes if wrong else []),
                "warning_modes": _join_multilabel(warnings),
                "confidence_of_assignment": confidence,
                "assignment_field_completeness": completeness,
                "assignment_evidence_count": evidence_count,
                "explanation_text": explanation,
            }
        )
    return pd.DataFrame(rows)


def write_input_summaries(features: pd.DataFrame, manifest: pd.DataFrame, out_dir: Path) -> None:
    manifest.to_csv(out_dir / "failure_mode_input_manifest.csv", index=False)
    missing_rows = []
    for field, (source, impact) in EXPECTED_FIELDS.items():
        present = field in features.columns
        nonnull = int(features[field].notna().sum()) if present else 0
        missing_rows.append(
            {
                "field": field,
                "source": source,
                "status": "available" if present and nonnull > 0 else "unavailable",
                "nonnull": nonnull,
                "missing": int(len(features) - nonnull),
                "impact": impact,
            }
        )
    field_manifest = pd.DataFrame(missing_rows)
    field_manifest.to_csv(out_dir / "failure_mode_input_field_coverage.csv", index=False)
    available = int((field_manifest["status"] == "available").sum())
    unavailable = int((field_manifest["status"] == "unavailable").sum())
    lines = [
        "# Failure Mode Input Summary",
        "",
        f"- Samples: {len(features)} retro test rows.",
        f"- Expected fields available: {available}/{len(field_manifest)}; unavailable: {unavailable}.",
        "- All inputs are read from existing audit CSV outputs; no retraining, Schneider/TPL, or heavy decode is used.",
        "",
        "## Artifact Manifest",
        "",
        markdown_table(["artifact", "status", "rows"], manifest[["artifact", "status", "rows"]].values.tolist()),
        "",
        "## Unavailable Or Empty Fields",
        "",
    ]
    unavailable_df = field_manifest[field_manifest["status"].eq("unavailable")]
    if unavailable_df.empty:
        lines.append("No requested fields are fully unavailable.")
    else:
        rows = unavailable_df[["field", "source", "impact"]].head(80).values.tolist()
        lines.append(markdown_table(["field", "expected source", "impact"], rows))
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Unavailable fields are retained as NaN in `failure_mode_sample_features.csv`. Rules that require missing fields do not fire from those fields, which lowers assignment confidence instead of forcing a chemical interpretation.",
        ]
    )
    (out_dir / "failure_mode_input_summary.md").write_text("\n".join(lines), encoding="utf-8")


def write_rulebook(thresholds: pd.DataFrame, out_dir: Path) -> None:
    thresholds.to_csv(out_dir / "failure_mode_thresholds.csv", index=False)
    rows = []
    for _, row in thresholds.iterrows():
        if bool(row.get("available", False)):
            rows.append([row["feature"], row["n"], _fmt(row["q10"]), _fmt(row["q25_low"]), _fmt(row["q75_high"]), _fmt(row["q90_very_high"])])
    lines = [
        "# Failure Mode Rulebook",
        "",
        "This taxonomy is model-side diagnostic error typing. It is not a human chemical mechanism adjudication.",
        "",
        "Threshold convention: low = bottom 25%, very_low = bottom 10%, high = top 25%, very_high = top 10% of available retro test sample values.",
        "Tie handling: when the low cutoff equals the observed maximum, `low` uses `< q25` so perfect F1 values are not treated as low merely because the distribution is saturated.",
        "",
        "## Quantile Thresholds",
        "",
        markdown_table(["feature", "n", "q10", "q25 low", "q75 high", "q90 very high"], rows),
        "",
        "## Multi-label Rules",
        "",
        "1. `program_level_failure`: S1/full is wrong, Smid edit or center F1 is low, and program atypicality/centroid distance is high.",
        "2. `refinement_level_failure`: S1/full is wrong, Smid edit and center quality are not low, but S1 quality or Smid-to-S1 gain is low.",
        "3. `center_mislocalization`: S1/full is wrong and residual mass/top-k atoms point away from the true center.",
        "4. `competing_edge_failure`: S1/full is wrong and at least two edge-competition proxies fire: weak suppression, high wrong-edge crossing, high wrong-edge score, or low edit margin.",
        "5. `under_refinement`: S1/full is wrong, alpha=1 quality remains low, and higher dose or monotonic response suggests the residual did not push far enough.",
        "6. `overshoot`: S1/full is wrong, dosage response is overshoot, and best alpha is below 1 or alpha=1 is worse than a lower dose.",
        "7. `nonresponsive`: S1/full is wrong, dosage response is nonresponsive, and the stage/alpha path is low or flat.",
        "8. `template_or_prototype_insufficiency`: S1/full is wrong, true sample residual controls are strong, but same-class/bucket residual controls are weak.",
        "9. `program_atypical_hard_case`: S1/full is wrong, program atypicality is very high, residual norm is high, and Smid quality is low.",
        "10. `residual_instability_high_risk`: S1/full is wrong and at least two instability proxies fire: high entropy, high off-center mass, low margin, high mislocalized score, or high combined instability proxy.",
        "",
        "Correct samples can receive card warnings: `correct_but_diffuse`, `correct_but_program_atypical`, or `correct_but_low_margin`. These are not failure labels.",
    ]
    (out_dir / "failure_mode_rulebook.md").write_text("\n".join(lines), encoding="utf-8")


def summarize_assignments(features: pd.DataFrame, assignments: pd.DataFrame, out_dir: Path) -> None:
    merged = features.merge(assignments, on=["sample_id", "reaction_class", "bond_edit_count", "bond_edit_count_bucket"], how="left", suffixes=("", "_assign"))
    wrong = merged[merged["official_correct"].eq(0)].copy()
    correct = merged[merged["official_correct"].eq(1)].copy()

    mode_rows = []
    for mode in FAILURE_MODES + ["untyped_proxy_insufficient"]:
        count = int(wrong["all_failure_modes"].map(lambda x: _has_label(x, mode)).sum())
        mode_rows.append({"failure_mode": mode, "wrong_count": count, "wrong_fraction": count / max(1, len(wrong))})
    mode_df = pd.DataFrame(mode_rows)
    mode_df.to_csv(out_dir / "failure_mode_distribution_metrics.csv", index=False)

    primary = wrong["primary_failure_mode"].value_counts(dropna=False).rename_axis("primary_failure_mode").reset_index(name="count")
    primary["fraction_of_wrong"] = primary["count"] / max(1, len(wrong))
    primary.to_csv(out_dir / "failure_mode_primary_distribution.csv", index=False)

    overlap = pd.DataFrame(index=FAILURE_MODES, columns=FAILURE_MODES, dtype=int)
    for a in FAILURE_MODES:
        for b in FAILURE_MODES:
            overlap.loc[a, b] = int(wrong["all_failure_modes"].map(lambda x: _has_label(x, a) and _has_label(x, b)).sum())
    overlap.to_csv(out_dir / "failure_mode_overlap_matrix.csv")

    mean_metrics = []
    metric_cols = [
        "smid_edit_pair_f1",
        "s1_edit_pair_f1",
        "smid_center_atom_f1",
        "s1_center_atom_f1",
        "center_mass_ratio",
        "off_center_mass_ratio",
        "residual_entropy",
        "s1_edit_score_margin",
        "program_atypicality",
        "residual_norm",
        "residual_edit_center_gain",
    ]
    for mode in FAILURE_MODES:
        sub = wrong[wrong["all_failure_modes"].map(lambda x: _has_label(x, mode))]
        row: Dict[str, Any] = {"failure_mode": mode, "n": len(sub)}
        for col in metric_cols:
            if col in sub.columns:
                row[f"{col}_mean"] = _safe_mean(sub[col])
        mean_metrics.append(row)
    pd.DataFrame(mean_metrics).to_csv(out_dir / "failure_mode_mean_metrics.csv", index=False)

    warning_rows = []
    for warning in WARNING_MODES:
        count = int(correct["warning_modes"].map(lambda x: _has_label(x, warning)).sum())
        warning_rows.append({"warning_mode": warning, "correct_count": count, "correct_fraction": count / max(1, len(correct))})
    warning_df = pd.DataFrame(warning_rows)
    warning_df.to_csv(out_dir / "failure_mode_correct_warning_metrics.csv", index=False)

    lines = [
        "# Failure Mode Assignment Summary",
        "",
        f"- Retro samples: {len(merged)}.",
        f"- Official wrong samples: {len(wrong)}.",
        f"- Official correct samples: {len(correct)}.",
        "",
        "## Multi-label Failure Mode Rates Among Wrong Samples",
        "",
        markdown_table(["failure mode", "wrong count", "wrong fraction"], [[r.failure_mode, r.wrong_count, _fmt(r.wrong_fraction)] for r in mode_df.itertuples()]),
        "",
        "## Primary Failure Mode Distribution",
        "",
        markdown_table(["primary failure mode", "count", "fraction of wrong"], [[r.primary_failure_mode, r.count, _fmt(r.fraction_of_wrong)] for r in primary.itertuples()]),
        "",
        "## Correct-Sample Diagnostic Warnings",
        "",
        markdown_table(["warning", "correct count", "correct fraction"], [[r.warning_mode, r.correct_count, _fmt(r.correct_fraction)] for r in warning_df.itertuples()]),
        "",
        "## Notes",
        "",
        "Assignments are multi-label and proxy-based. `primary_failure_mode` is only a priority-ordered summary; `all_failure_modes` should be used for mechanism-card warnings and overlap analysis.",
    ]
    (out_dir / "failure_mode_assignment_summary.md").write_text("\n".join(lines), encoding="utf-8")


def grouped_metrics(features: pd.DataFrame, assignments: pd.DataFrame, thresholds: pd.DataFrame, min_size: int) -> pd.DataFrame:
    merged = features.merge(assignments, on=["sample_id", "reaction_class", "bond_edit_count", "bond_edit_count_bucket"], how="left", suffixes=("", "_assign"))
    thr = Thresholds(thresholds)
    group_specs: List[tuple[str, str, pd.Series]] = []
    for cls in sorted(merged["reaction_class"].dropna().unique()):
        group_specs.append(("reaction_class", str(int(cls)), merged["reaction_class"].eq(cls)))
    for bucket in sorted(merged["bond_edit_count_bucket"].dropna().astype(str).unique()):
        group_specs.append(("bond_edit_count_bucket", bucket, merged["bond_edit_count_bucket"].astype(str).eq(bucket)))
    for (cls, bucket), _ in merged.groupby(["reaction_class", "bond_edit_count_bucket"], dropna=True):
        group_specs.append(("reaction_class_plus_bond_bucket", f"class{int(cls)}_bucket{bucket}", merged["reaction_class"].eq(cls) & merged["bond_edit_count_bucket"].astype(str).eq(str(bucket))))
    group_specs.append(("focus_class", "class_3", merged["reaction_class"].eq(3)))
    group_specs.append(("focus_class", "class_6", merged["reaction_class"].eq(6)))
    if "bond_edit_count" in merged.columns:
        group_specs.append(("focus_bond_bucket", "bond_edit_count_3plus", pd.to_numeric(merged["bond_edit_count"], errors="coerce").ge(3)))
    group_specs.append(("program_atypicality_group", "high_program_atypicality", pd.to_numeric(merged["program_atypicality"], errors="coerce").ge(thr.q75("program_atypicality"))))
    group_specs.append(("program_atypicality_group", "low_program_atypicality", pd.to_numeric(merged["program_atypicality"], errors="coerce").le(thr.q25("program_atypicality"))))
    group_specs.append(("residual_norm_group", "high_residual_norm", pd.to_numeric(merged["residual_norm"], errors="coerce").ge(thr.q75("residual_norm"))))
    group_specs.append(("residual_norm_group", "low_residual_norm", pd.to_numeric(merged["residual_norm"], errors="coerce").le(thr.q25("residual_norm"))))
    if "residual_localization_group" in merged.columns:
        for val in sorted(merged["residual_localization_group"].dropna().astype(str).unique()):
            group_specs.append(("residual_localization_group", val, merged["residual_localization_group"].astype(str).eq(val)))
    group_specs.append(("residual_localization_group", "localized_residual_high_center_mass", pd.to_numeric(merged["center_mass_ratio"], errors="coerce").ge(thr.q75("center_mass_ratio"))))
    group_specs.append(("residual_localization_group", "diffuse_or_offcenter_residual", pd.to_numeric(merged["center_mass_ratio"], errors="coerce").le(thr.q25("center_mass_ratio")) | pd.to_numeric(merged["off_center_mass_ratio"], errors="coerce").ge(thr.q75("off_center_mass_ratio"))))

    rows: List[Dict[str, Any]] = []
    for group_type, group_value, mask in group_specs:
        sub = merged[mask.fillna(False)].copy()
        if len(sub) < min_size:
            continue
        wrong = sub[sub["official_correct"].eq(0)]
        primary_counts = wrong["primary_failure_mode"].replace("", np.nan).dropna().value_counts()
        dominant = primary_counts.index[0] if len(primary_counts) else ""
        row: Dict[str, Any] = {
            "group_type": group_type,
            "group_value": group_value,
            "sample_count": len(sub),
            "official_accuracy": _safe_mean(sub["official_correct"]),
            "wrong_count": len(wrong),
            "dominant_failure_mode": dominant,
            "mean_program_atypicality": _safe_mean(sub["program_atypicality"]),
            "mean_center_mass_ratio": _safe_mean(sub["center_mass_ratio"]),
            "mean_residual_gain": _safe_mean(sub["residual_edit_center_gain"]) if "residual_edit_center_gain" in sub.columns else float("nan"),
            "mean_residual_norm": _safe_mean(sub["residual_norm"]),
            "dominant_dosage_response_type": sub["response_type"].dropna().astype(str).value_counts().index[0] if "response_type" in sub.columns and not sub["response_type"].dropna().empty else "",
        }
        for mode in FAILURE_MODES + ["untyped_proxy_insufficient"]:
            row[f"failure_rate_{mode}"] = float(wrong["all_failure_modes"].map(lambda x: _has_label(x, mode)).mean()) if len(wrong) else float("nan")
            row[f"primary_rate_{mode}"] = float(wrong["primary_failure_mode"].eq(mode).mean()) if len(wrong) else float("nan")
        if "response_type" in sub.columns:
            for rt in ["monotonic_improver", "saturating_improver", "overshoot", "nonresponsive", "wrong_direction"]:
                row[f"dosage_response_fraction_{rt}"] = float(sub["response_type"].eq(rt).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def write_group_summary(grouped: pd.DataFrame, out_dir: Path) -> None:
    top = grouped[grouped["group_type"].eq("reaction_class")].sort_values("wrong_count", ascending=False)
    class_program = top.sort_values("failure_rate_program_level_failure", ascending=False).head(5)
    class_center = top.sort_values("failure_rate_center_mislocalization", ascending=False).head(5)
    bond3 = grouped[(grouped["group_type"].eq("focus_bond_bucket")) & (grouped["group_value"].eq("bond_edit_count_3plus"))]
    class36 = grouped[(grouped["group_type"].eq("focus_class")) & (grouped["group_value"].isin(["class_3", "class_6"]))]
    lines = [
        "# Failure Mode Grouped Summary",
        "",
        "## Reaction Classes With Highest Program-Level Failure Rate",
        "",
        markdown_table(
            ["class", "n", "wrong", "accuracy", "program-level rate", "dominant mode"],
            [[r.group_value, r.sample_count, r.wrong_count, _fmt(r.official_accuracy), _fmt(r.failure_rate_program_level_failure), r.dominant_failure_mode] for r in class_program.itertuples()],
        ),
        "",
        "## Reaction Classes With Highest Center-Mislocalization Rate",
        "",
        markdown_table(
            ["class", "n", "wrong", "accuracy", "center-mislocalization rate", "dominant mode"],
            [[r.group_value, r.sample_count, r.wrong_count, _fmt(r.official_accuracy), _fmt(r.failure_rate_center_mislocalization), r.dominant_failure_mode] for r in class_center.itertuples()],
        ),
        "",
        "## Bond 3+ Focus",
        "",
    ]
    if bond3.empty:
        lines.append("Bond 3+ focus group is unavailable or below min-size.")
    else:
        r = bond3.iloc[0]
        lines.append(
            markdown_table(
                ["group", "n", "wrong", "accuracy", "competing-edge", "under-refinement", "dominant mode"],
                [[r["group_value"], r["sample_count"], r["wrong_count"], _fmt(r["official_accuracy"]), _fmt(r["failure_rate_competing_edge_failure"]), _fmt(r["failure_rate_under_refinement"]), r["dominant_failure_mode"]]],
            )
        )
    lines.extend(["", "## Class 3 vs Class 6", ""])
    if class36.empty:
        lines.append("Class 3/6 focus rows are unavailable or below min-size.")
    else:
        lines.append(
            markdown_table(
                ["class", "n", "wrong", "accuracy", "dominant", "program", "center", "edge", "under", "overshoot", "nonresponsive"],
                [
                    [
                        r.group_value,
                        r.sample_count,
                        r.wrong_count,
                        _fmt(r.official_accuracy),
                        r.dominant_failure_mode,
                        _fmt(r.failure_rate_program_level_failure),
                        _fmt(r.failure_rate_center_mislocalization),
                        _fmt(r.failure_rate_competing_edge_failure),
                        _fmt(r.failure_rate_under_refinement),
                        _fmt(r.failure_rate_overshoot),
                        _fmt(r.failure_rate_nonresponsive),
                    ]
                    for r in class36.itertuples()
                ],
            )
        )
    lines.extend(
        [
            "",
            "## Reading Notes",
            "",
            "Failure-mode rates are multi-label rates among wrong samples in the group. Dominant mode uses the priority-resolved primary label only.",
        ]
    )
    (out_dir / "failure_mode_grouped_summary.md").write_text("\n".join(lines), encoding="utf-8")


def _load_card_paths(args: argparse.Namespace) -> pd.DataFrame:
    manifests = [
        _read_csv(args.node_dir / "residual_mechanism_card_manifest.csv"),
        _read_csv(args.causal_dir / "mechanism_card_v2_manifest.csv"),
        _read_csv(args.reconstruction_dir / "reconstruction_card_manifest.csv"),
        _read_csv(args.dosage_dir / "dosage_example_manifest.csv"),
        _read_csv(args.transformation_dir / "mechanism_card_gallery_manifest.csv"),
    ]
    rows = []
    for manifest in manifests:
        if manifest.empty or "sample_id" not in manifest.columns or "figure_path" not in manifest.columns:
            continue
        for _, row in manifest.iterrows():
            rows.append(
                {
                    "sample_id": row["sample_id"],
                    "card_category": row.get("card_category", row.get("card_tag", row.get("response_type", ""))),
                    "figure_path": row.get("figure_path"),
                }
            )
    return pd.DataFrame(rows)


def select_examples(features: pd.DataFrame, assignments: pd.DataFrame, args: argparse.Namespace, out_dir: Path) -> pd.DataFrame:
    merged = features.merge(assignments, on=["sample_id", "reaction_class", "bond_edit_count", "bond_edit_count_bucket"], how="left", suffixes=("", "_assign"))
    cards = _load_card_paths(args)
    if not cards.empty:
        card_counts = cards.groupby("sample_id").size().rename("card_count").reset_index()
        merged = merged.merge(card_counts, on="sample_id", how="left")
    else:
        merged["card_count"] = 0
    merged["card_count"] = merged["card_count"].fillna(0)
    fig_dir = ensure_dir(out_dir / "figures")
    rows: List[Dict[str, Any]] = []

    def add_example(row: pd.Series, mode: str, is_warning: bool = False) -> None:
        sample_id = int(row["sample_id"])
        fig_path = ""
        copied_path = ""
        if not cards.empty:
            candidates = cards[cards["sample_id"].eq(sample_id)]
            for _, card in candidates.iterrows():
                src = ROOT / str(card["figure_path"])
                if src.exists():
                    dest = fig_dir / f"failure_mode_{mode}_{sample_id}.png"
                    shutil.copy2(src, dest)
                    fig_path = str(card["figure_path"])
                    copied_path = str(dest.relative_to(ROOT))
                    break
        key_metrics = [
            f"Smid edit={_fmt(row.get('smid_edit_pair_f1'))}",
            f"S1 edit={_fmt(row.get('s1_edit_pair_f1'))}",
            f"center_mass={_fmt(row.get('center_mass_ratio'))}",
            f"margin={_fmt(row.get('s1_edit_score_margin'))}",
            f"program_atyp={_fmt(row.get('program_atypicality'))}",
            f"response={row.get('response_type')}",
        ]
        explanation_map = {
            "program_level_failure": "Broad family/program representation is unreliable before final refinement.",
            "center_mislocalization": "Residual mass is not concentrated on the true reaction center.",
            "competing_edge_failure": "The model does not sufficiently suppress an alternative edit edge.",
            "under_refinement": "The residual appears too weak at alpha=1; larger dose improves the proxy path.",
            "overshoot": "The residual appears too strong; lower alpha gives a better proxy state.",
            "nonresponsive": "Changing residual dose does not create an effective refinement path.",
            "refinement_level_failure": "The broad direction is present, but local edit/center refinement does not land.",
            "template_or_prototype_insufficiency": "Sample-specific residual helps more than same-class/bucket prototype controls.",
            "program_atypical_hard_case": "The case is atypical for its class program and needs large sample-specific correction.",
            "residual_instability_high_risk": "Residual geometry is diffuse/off-center or low-margin and should be reviewed.",
            "correct_but_diffuse": "Prediction is correct, but the residual evidence is diffuse/off-center.",
            "correct_but_program_atypical": "Prediction is correct despite an atypical program signature.",
            "correct_but_low_margin": "Prediction is correct with a low edit-edge margin.",
        }
        rows.append(
            {
                "sample_id": sample_id,
                "reaction_class": row.get("reaction_class"),
                "bond_edit_count_bucket": row.get("bond_edit_count_bucket"),
                "official_correct": row.get("official_correct"),
                "primary_failure_mode": "" if is_warning else row.get("primary_failure_mode"),
                "example_label": mode,
                "confidence_of_assignment": row.get("confidence_of_assignment"),
                "key_metrics": "; ".join(key_metrics),
                "chemist_facing_explanation": explanation_map.get(mode, row.get("explanation_text", "")),
                "source_figure_path": fig_path,
                "copied_figure_path": copied_path,
                "card_count": int(row.get("card_count", 0)),
            }
        )

    for mode in FAILURE_MODES:
        sub = merged[merged["all_failure_modes"].map(lambda x: _has_label(x, mode))].copy()
        if sub.empty:
            continue
        sub["confidence_rank"] = sub["confidence_of_assignment"].map({"high": 0, "medium": 1, "low": 2}).fillna(3)
        sub["coverage_rank"] = -sub["card_count"]
        sub["focus_rank"] = (~(sub["reaction_class"].isin([3, 6]) | sub["bond_edit_count_bucket"].astype(str).eq("3+"))).astype(int)
        sub = sub.sort_values(["confidence_rank", "coverage_rank", "focus_rank", "sample_id"])
        for _, row in sub.head(3).iterrows():
            add_example(row, mode, is_warning=False)

    for warning in WARNING_MODES:
        sub = merged[merged["warning_modes"].map(lambda x: _has_label(x, warning))].copy()
        if sub.empty:
            continue
        sub["coverage_rank"] = -sub["card_count"]
        sub = sub.sort_values(["coverage_rank", "sample_id"])
        for _, row in sub.head(2).iterrows():
            add_example(row, warning, is_warning=True)

    examples = pd.DataFrame(rows)
    examples.to_csv(out_dir / "failure_mode_example_manifest.csv", index=False)
    lines = [
        "# Failure Mode Examples Summary",
        "",
        "Examples are selected from high-confidence assignments first, preferring rows with existing mechanism/reconstruction/dosage card figures and coverage of class 3, class 6, or bond3+ when available.",
        "",
    ]
    if examples.empty:
        lines.append("No examples selected.")
    else:
        lines.append(
            markdown_table(
                ["sample", "class", "bucket", "correct", "label", "confidence", "figure"],
                [
                    [
                        r.sample_id,
                        r.reaction_class,
                        r.bond_edit_count_bucket,
                        r.official_correct,
                        r.example_label,
                        r.confidence_of_assignment,
                        r.copied_figure_path or r.source_figure_path or "none",
                    ]
                    for r in examples.itertuples()
                ],
            )
        )
    lines.extend(["", "No new decode or forced drawing is performed; figures are copied only when a prior card figure already exists."])
    (out_dir / "failure_mode_examples_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return examples


def make_plots(features: pd.DataFrame, assignments: pd.DataFrame, out_dir: Path) -> None:
    merged = features.merge(assignments, on=["sample_id", "reaction_class", "bond_edit_count", "bond_edit_count_bucket"], how="left", suffixes=("", "_assign"))
    wrong = merged[merged["official_correct"].eq(0)].copy()

    plt.figure(figsize=(9, 4.8))
    counts = pd.Series({mode: wrong["all_failure_modes"].map(lambda x: _has_label(x, mode)).sum() for mode in FAILURE_MODES})
    frac = counts / max(1, len(wrong))
    frac.sort_values(ascending=False).plot(kind="bar", color="#4C78A8")
    plt.ylabel("Fraction of wrong samples")
    plt.xlabel("Failure mode")
    plt.tight_layout()
    plt.savefig(out_dir / "failure_mode_distribution.png", dpi=180)
    plt.close()

    def stacked_bar(group_col: str, path: Path, xlabel: str) -> None:
        if group_col not in wrong.columns or wrong.empty:
            return
        tab = pd.crosstab(wrong[group_col].astype(str), wrong["primary_failure_mode"], normalize="index")
        cols = [c for c in PRIMARY_PRIORITY + ["untyped_proxy_insufficient"] if c in tab.columns]
        tab = tab[cols]
        ax = tab.plot(kind="bar", stacked=True, figsize=(10, 5), colormap="tab20")
        ax.set_ylabel("Primary mode fraction among wrong")
        ax.set_xlabel(xlabel)
        ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
        plt.tight_layout()
        plt.savefig(path, dpi=180)
        plt.close()

    stacked_bar("reaction_class", out_dir / "failure_mode_by_reaction_class.png", "Reaction class")
    stacked_bar("bond_edit_count_bucket", out_dir / "failure_mode_by_bond_bucket.png", "Bond edit bucket")

    def boxplot(metric: str, path: Path, ylabel: str) -> None:
        sub = wrong[wrong["primary_failure_mode"].isin(PRIMARY_PRIORITY) & wrong[metric].notna()].copy() if metric in wrong.columns else pd.DataFrame()
        if sub.empty:
            return
        order = [m for m in PRIMARY_PRIORITY if m in set(sub["primary_failure_mode"])]
        data = [sub.loc[sub["primary_failure_mode"].eq(m), metric].dropna().values for m in order]
        plt.figure(figsize=(10, 4.8))
        plt.boxplot(data, tick_labels=order, showfliers=False)
        plt.xticks(rotation=45, ha="right")
        plt.ylabel(ylabel)
        plt.tight_layout()
        plt.savefig(path, dpi=180)
        plt.close()

    boxplot("program_atypicality", out_dir / "program_atypicality_vs_failure_mode.png", "Program atypicality")
    boxplot("center_mass_ratio", out_dir / "center_mass_vs_failure_mode.png", "Center mass ratio")

    if "response_type" in wrong.columns and not wrong.empty:
        tab = pd.crosstab(wrong["response_type"].fillna("missing"), wrong["primary_failure_mode"], normalize="index")
        cols = [c for c in PRIMARY_PRIORITY + ["untyped_proxy_insufficient"] if c in tab.columns]
        ax = tab[cols].plot(kind="bar", stacked=True, figsize=(10, 5), colormap="tab20")
        ax.set_ylabel("Primary mode fraction among response type")
        ax.set_xlabel("Dosage response type")
        ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
        plt.tight_layout()
        plt.savefig(out_dir / "dosage_response_by_failure_mode.png", dpi=180)
        plt.close()

    lines = [
        "# Failure Mode Plot Summary",
        "",
        "Generated plots:",
        "",
        "- `failure_mode_distribution.png`: multi-label failure-mode fraction among wrong samples.",
        "- `failure_mode_by_reaction_class.png`: primary failure mode stacked by reaction class.",
        "- `failure_mode_by_bond_bucket.png`: primary failure mode stacked by bond-edit bucket.",
        "- `program_atypicality_vs_failure_mode.png`: program atypicality distribution by primary failure mode.",
        "- `center_mass_vs_failure_mode.png`: center residual mass distribution by primary failure mode.",
        "- `dosage_response_by_failure_mode.png`: dosage response type vs primary failure mode.",
    ]
    (out_dir / "failure_mode_plot_summary.md").write_text("\n".join(lines), encoding="utf-8")


def write_final_note(features: pd.DataFrame, assignments: pd.DataFrame, grouped: pd.DataFrame, out_dir: Path) -> None:
    merged = features.merge(assignments, on=["sample_id", "reaction_class", "bond_edit_count", "bond_edit_count_bucket"], how="left", suffixes=("", "_assign"))
    wrong = merged[merged["official_correct"].eq(0)].copy()
    mode_counts = pd.Series({mode: int(wrong["all_failure_modes"].map(lambda x: _has_label(x, mode)).sum()) for mode in FAILURE_MODES}).sort_values(ascending=False)
    top_modes = mode_counts.head(5)
    primary = wrong["primary_failure_mode"].value_counts().head(5)
    class_rows = grouped[grouped["group_type"].eq("reaction_class")].copy()
    class_rows = class_rows.sort_values("wrong_count", ascending=False).head(10)
    bond_rows = grouped[grouped["group_type"].eq("bond_edit_count_bucket")].copy()
    conclusion = "Moderate"
    untyped_rate = float(wrong["primary_failure_mode"].eq("untyped_proxy_insufficient").mean()) if len(wrong) else 1.0
    high_conf_rate = float(wrong["confidence_of_assignment"].eq("high").mean()) if len(wrong) else 0.0
    if untyped_rate > 0.35:
        conclusion = "Weak"

    lines = [
        "# Failure Mode Taxonomy Final Note",
        f"Conclusion strength: **{conclusion} for model-side error typing; proxy caveats remain**.",
        "",
        "1. We can decompose wrong RETRO predictions into interpretable model-side failure modes using existing transformation, node residual, reconstruction, dosage, and program-atypicality outputs. This supports the phrasing: **not just that the model is wrong, but how it is wrong**.",
        f"2. Wrong samples analyzed: `{len(wrong)}`. Untyped proxy-insufficient primary assignments: `{int(wrong['primary_failure_mode'].eq('untyped_proxy_insufficient').sum())}` (`{_fmt(untyped_rate)}`). High-confidence assignments: `{int(wrong['confidence_of_assignment'].eq('high').sum())}` (`{_fmt(high_conf_rate)}`).",
        "3. Most common multi-label failure modes among wrong samples:",
        "",
        markdown_table(["mode", "count", "fraction of wrong"], [[m, int(c), _fmt(c / max(1, len(wrong)))] for m, c in top_modes.items()]),
        "",
        "4. Most common primary labels among wrong samples:",
        "",
        markdown_table(["primary mode", "count", "fraction of wrong"], [[m, int(c), _fmt(c / max(1, len(wrong)))] for m, c in primary.items()]),
        "",
        "5. Reaction class and bond-bucket differences are visible in grouped diagnostics. Dominant per-class modes among the largest wrong-count classes:",
        "",
        markdown_table(
            ["class", "n", "wrong", "accuracy", "dominant failure"],
            [[r.group_value, r.sample_count, r.wrong_count, _fmt(r.official_accuracy), r.dominant_failure_mode] for r in class_rows.itertuples()],
        ),
        "",
        "6. Bond bucket summary:",
        "",
        markdown_table(
            ["bucket", "n", "wrong", "accuracy", "dominant failure", "edge rate", "under-refinement rate"],
            [
                [
                    r.group_value,
                    r.sample_count,
                    r.wrong_count,
                    _fmt(r.official_accuracy),
                    r.dominant_failure_mode,
                    _fmt(r.failure_rate_competing_edge_failure),
                    _fmt(r.failure_rate_under_refinement),
                ]
                for r in bond_rows.itertuples()
            ],
        ),
        "",
        "7. Chemist-facing utility is highest for `center_mislocalization`, `competing_edge_failure`, `under_refinement`, `overshoot`, and `nonresponsive`, because these map directly to where the model put residual mass, which edge competition it failed to suppress, or whether the residual dose was too weak/too strong/ineffective.",
        "8. The taxonomy strengthens Residual Mechanism Cards by adding a short diagnostic label and warning layer on top of residual atom, edge, reconstruction, and dosage evidence. The card can now say whether an error is program-level, center-level, edge-competition-level, or dose-response-level.",
        "9. Caveats: labels are automatic proxy rules, not human chemical adjudication; modes overlap; missing fields lower confidence; and representative examples should be reviewed by chemists before being used as final scientific claims.",
        "10. Recommended interpretation: **Moderate** unless examples are manually validated. The taxonomy is useful diagnostic error typing, but assignments remain proxy-based card annotations rather than ground-truth chemical failure classes.",
    ]
    (out_dir / "failure_mode_taxonomy_final_note.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    features, manifest = build_feature_table(args)
    features.to_csv(out_dir / "failure_mode_sample_features.csv", index=False)
    write_input_summaries(features, manifest, out_dir)

    thresholds = compute_thresholds(features)
    write_rulebook(thresholds, out_dir)

    assignments = assign_modes(features, thresholds)
    assignments.to_csv(out_dir / "failure_mode_assignments.csv", index=False)
    summarize_assignments(features, assignments, out_dir)

    grouped = grouped_metrics(features, assignments, thresholds, min_size=int(args.group_min_size))
    grouped.to_csv(out_dir / "failure_mode_grouped_metrics.csv", index=False)
    write_group_summary(grouped, out_dir)

    select_examples(features, assignments, args, out_dir)
    make_plots(features, assignments, out_dir)
    write_final_note(features, assignments, grouped, out_dir)
    print(f"Saved failure-mode taxonomy outputs to {out_dir}")


if __name__ == "__main__":
    main()
