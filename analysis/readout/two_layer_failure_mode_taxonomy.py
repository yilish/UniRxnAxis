from __future__ import annotations

import argparse
import math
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


FAILURE_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_failure_mode_taxonomy"
GRADIENT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_decoder_gradient_residual_alignment"
CYCLE_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_cycle_latent_audit"
MECHANISM_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_mechanism_card_causal_audit"
NODE_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_node_residual_audit"
RECON_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_reconstruction_parallel_residual_audit"
DOSAGE_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_residual_dosage_response"
OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_two_layer_failure_mode_taxonomy"

LATENT_MODES = [
    "anchor_mislocalization",
    "program_atypicality",
    "program_undercommitment",
    "wrong_program_commitment",
    "residual_mislocalization",
    "residual_misdirection",
    "residual_insufficiency",
    "residual_overdrive",
    "latent_nonresponsive",
    "decoder_realization_failure",
    "residual_template_like_failure",
    "latent_high_risk_untyped",
]

LATENT_PRIORITY = [
    "anchor_mislocalization",
    "program_atypicality",
    "wrong_program_commitment",
    "program_undercommitment",
    "residual_mislocalization",
    "residual_misdirection",
    "residual_insufficiency",
    "residual_overdrive",
    "latent_nonresponsive",
    "decoder_realization_failure",
    "residual_template_like_failure",
    "latent_high_risk_untyped",
]

DIAGONAL_ENDPOINT_LATENT_MAP = [
    ("program_level_failure", "program_atypicality"),
    ("program_atypical_hard_case", "wrong_program_commitment"),
    ("center_mislocalization", "residual_mislocalization"),
    ("competing_edge_failure", "residual_misdirection"),
    ("under_refinement", "residual_insufficiency"),
    ("refinement_level_failure", "decoder_realization_failure"),
    ("overshoot", "residual_overdrive"),
    ("nonresponsive", "latent_nonresponsive"),
    ("template_or_prototype_insufficiency", "residual_template_like_failure"),
    ("residual_instability_high_risk", "latent_high_risk_untyped"),
    ("untyped_proxy_insufficient", "latent_high_risk_untyped"),
]

CORRECT_RISK_LABELS = [
    "correct_but_program_atypical",
    "correct_but_residual_mislocalized",
    "correct_but_high_residual_demand",
    "correct_but_low_margin",
    "correct_but_overshoot_sensitive",
    "correct_but_cycle_inconsistent",
]

THRESHOLD_FIELDS = [
    "s0_edit_pair_f1",
    "s0_center_atom_f1",
    "smid_edit_pair_f1",
    "smid_formed_f1",
    "smid_center_atom_f1",
    "s1_edit_pair_f1",
    "s1_formed_f1",
    "s1_center_atom_f1",
    "smid_minus_s0_edit_pair_f1",
    "smid_minus_s0_formed_f1",
    "smid_minus_s0_center_atom_f1",
    "s1_minus_smid_edit_pair_f1",
    "s1_minus_smid_formed_f1",
    "s1_minus_smid_center_atom_f1",
    "residual_edit_center_gain",
    "program_atypicality",
    "family_program_centroid_distance",
    "program_typicality",
    "delta_z_parallel_norm",
    "delta_z_perp_norm",
    "delta_z_perp_parallel_norm_ratio",
    "center_mass_ratio",
    "off_center_mass_ratio",
    "residual_entropy",
    "edit_mass_ratio",
    "formed_mass_ratio",
    "broken_mass_ratio",
    "mislocalized_residual_score",
    "combined_residual_instability_score",
    "node_geometry_risk",
    "residual_crossing_rate",
    "edit_residual_crossing_rate",
    "formed_residual_crossing_rate",
    "wrong_edge_residual_crossing_rate",
    "competing_edge_suppression_rate",
    "residual_edit_target_error_reduction",
    "s1_edit_score_margin",
    "s1_top_non_gt_edit_magnitude",
    "best_alpha",
    "alpha1_vs_best_proxy_gap",
    "proxy_alpha0",
    "proxy_alpha1",
    "proxy_alpha2",
    "residual_norm",
    "true_perp_control_edit_pair_f1",
    "same_class_bucket_control_edit_pair_f1",
    "true_minus_same_class_bucket_edit_pair_f1",
    "true_perp_control_center_atom_f1",
    "same_class_bucket_control_center_atom_f1",
    "true_minus_same_class_bucket_center_atom_f1",
    "gt_edit_target_aligned_d_perp_mean",
    "gt_edit_cos_grad_perp_mean",
    "competing_suppression_aligned_d_perp_mean",
    "wrong_edge_crossing_proxy",
    "cycle_reactant_s1_closure_distance",
]

EXPECTED_FIELDS: Dict[str, str] = {
    "sample_id": "join key",
    "reaction_class": "grouping",
    "bond_edit_count_bucket": "grouping",
    "official_correct": "correct/wrong split",
    "primary_failure_mode": "endpoint primary mode",
    "all_failure_modes": "endpoint multilabel modes",
    "confidence_of_assignment": "endpoint assignment confidence",
    "s0_edit_pair_f1": "S0 anchor quality",
    "s0_center_atom_f1": "S0 anchor center quality",
    "smid_edit_pair_f1": "program-stage edit quality",
    "smid_center_atom_f1": "program-stage center quality",
    "s1_edit_pair_f1": "endpoint edit quality",
    "s1_center_atom_f1": "endpoint center quality",
    "smid_minus_s0_edit_pair_f1": "program edit gain",
    "s1_minus_smid_edit_pair_f1": "residual edit gain",
    "program_atypicality": "family-program atypicality",
    "family_program_centroid_distance": "centroid distance",
    "delta_z_parallel_norm": "program amplitude",
    "delta_z_perp_norm": "residual amplitude",
    "delta_z_perp_parallel_norm_ratio": "residual/program ratio",
    "center_mass_ratio": "residual center localization",
    "off_center_mass_ratio": "off-center residual mass",
    "residual_entropy": "residual diffuseness",
    "top3_center_hit": "top-k center hit",
    "top5_center_hit": "top-k center hit",
    "residual_edit_target_error_reduction": "decoder reconstruction target movement",
    "competing_edge_suppression_rate": "competing-edge suppression proxy",
    "wrong_edge_residual_crossing_rate": "wrong-edge crossing proxy",
    "s1_edit_score_margin": "decoder edit margin",
    "response_type": "residual dosage class",
    "best_alpha": "residual dose optimum",
    "alpha1_vs_best_proxy_gap": "dose gap",
    "gt_edit_target_aligned_d_perp_mean": "gradient directional derivative on GT edit edges",
    "gt_edit_cos_grad_perp_mean": "gradient/residual alignment on GT edit edges",
    "cycle_reactant_s1_closure_distance": "optional cycle consistency feature",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build two-layer endpoint + latent failure-mode taxonomy from existing audit outputs.")
    parser.add_argument("--failure-dir", type=Path, default=FAILURE_DIR)
    parser.add_argument("--gradient-dir", type=Path, default=GRADIENT_DIR)
    parser.add_argument("--cycle-dir", type=Path, default=CYCLE_DIR)
    parser.add_argument("--mechanism-dir", type=Path, default=MECHANISM_DIR)
    parser.add_argument("--node-dir", type=Path, default=NODE_DIR)
    parser.add_argument("--reconstruction-dir", type=Path, default=RECON_DIR)
    parser.add_argument("--dosage-dir", type=Path, default=DOSAGE_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--group-min-size", type=int, default=15)
    return parser.parse_args()


def _read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    return pd.read_csv(path, **kwargs) if path.exists() else pd.DataFrame()


def _finite_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()


def _num(x: Any) -> float:
    val = pd.to_numeric(pd.Series([x]), errors="coerce").iloc[0]
    return float(val) if pd.notna(val) else float("nan")


def _fmt(x: Any, digits: int = 4) -> str:
    val = _num(x)
    if math.isfinite(val):
        return f"{val:.{digits}f}"
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "NA"
    return str(x)


def _join(labels: Iterable[str]) -> str:
    out = [x for x in dict.fromkeys(labels) if x]
    return ";".join(out)


def _split_labels(x: Any) -> List[str]:
    if not isinstance(x, str) or not x:
        return []
    return [p for p in x.split(";") if p]


def _is_wrong(row: pd.Series) -> bool:
    return _num(row.get("official_correct")) == 0.0


def _safe_mean(s: pd.Series) -> float:
    vals = _finite_series(s)
    return float(vals.mean()) if len(vals) else float("nan")


def _relative(path: Any) -> str:
    if not isinstance(path, str) or not path:
        return ""
    p = Path(path)
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def _load_gradient_features(gradient_dir: Path) -> pd.DataFrame:
    pieces: List[pd.DataFrame] = []
    deriv = _read_csv(gradient_dir / "gradient_directional_derivative_metrics.csv")
    if not deriv.empty:
        rows: List[Dict[str, Any]] = []
        for sample_id, g in deriv.groupby("sample_id"):
            gt = g[g.get("selected_edge_family", pd.Series(index=g.index, dtype=object)).eq("gt_edit_edge")]
            comp = g[g.get("selected_edge_family", pd.Series(index=g.index, dtype=object)).eq("competing_non_gt_edge")]
            row: Dict[str, Any] = {"sample_id": sample_id}
            for col in ["target_aligned_d_perp", "target_aligned_d_perp_unit", "d_perp"]:
                if col in gt.columns:
                    row[f"gt_edit_{col}_mean"] = _safe_mean(gt[col])
            for col in ["suppression_aligned_d_perp", "suppression_aligned_d_perp_unit", "d_perp"]:
                if col in comp.columns:
                    row[f"competing_{col}_mean"] = _safe_mean(comp[col])
            rows.append(row)
        pieces.append(pd.DataFrame(rows))

    align = _read_csv(gradient_dir / "gradient_alignment_metrics.csv")
    if not align.empty:
        rows = []
        for sample_id, g in align.groupby("sample_id"):
            gt = g[g.get("selected_edge_family", pd.Series(index=g.index, dtype=object)).eq("gt_edit_edge")]
            comp = g[g.get("selected_edge_family", pd.Series(index=g.index, dtype=object)).eq("competing_non_gt_edge")]
            row = {"sample_id": sample_id}
            if "cos_grad_perp" in gt.columns:
                row["gt_edit_cos_grad_perp_mean"] = _safe_mean(gt["cos_grad_perp"])
            if "cos_grad_perp" in comp.columns:
                row["competing_cos_grad_perp_mean"] = _safe_mean(comp["cos_grad_perp"])
            rows.append(row)
        pieces.append(pd.DataFrame(rows))

    node = _read_csv(gradient_dir / "gradient_node_localization_metrics.csv")
    if not node.empty:
        keep = [
            "sample_id",
            "gradient_mass_on_center",
            "grad_residual_norm_spearman",
            "top3_grad_residual_overlap",
            "top5_grad_residual_overlap",
        ]
        pieces.append(node[[c for c in keep if c in node.columns]].copy())

    if not pieces:
        return pd.DataFrame()
    out = pieces[0]
    for piece in pieces[1:]:
        out = out.merge(piece, on="sample_id", how="outer")
    return out


def _load_cycle_features(cycle_dir: Path) -> pd.DataFrame:
    cycle = _read_csv(cycle_dir / "cycle_stage_closure_metrics.csv")
    if cycle.empty:
        return pd.DataFrame()
    rename = {
        "reactant_closure_S1_cosine_distance": "cycle_reactant_s1_closure_distance",
        "reactant_closure_gain_residual": "cycle_reactant_residual_closure_gain",
        "retro_residual_improves_reactant_closure": "cycle_retro_residual_improves_reactant_closure",
        "either_wrong": "cycle_either_wrong",
    }
    keep = ["sample_id"] + [c for c in rename if c in cycle.columns]
    return cycle[keep].rename(columns=rename)


def build_inputs(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    sample = _read_csv(args.failure_dir / "failure_mode_sample_features.csv")
    assignments = _read_csv(args.failure_dir / "failure_mode_assignments.csv")
    if sample.empty:
        raise FileNotFoundError(f"Missing {args.failure_dir / 'failure_mode_sample_features.csv'}")
    if assignments.empty:
        raise FileNotFoundError(f"Missing {args.failure_dir / 'failure_mode_assignments.csv'}")

    assignment_cols = [
        "sample_id",
        "primary_failure_mode",
        "secondary_failure_modes",
        "all_failure_modes",
        "warning_modes",
        "confidence_of_assignment",
        "assignment_field_completeness",
        "assignment_evidence_count",
        "explanation_text",
    ]
    features = sample.merge(assignments[[c for c in assignment_cols if c in assignments.columns]], on="sample_id", how="left")

    manifest_rows = [
        {
            "artifact": str(args.failure_dir / "failure_mode_sample_features.csv"),
            "status": "loaded",
            "rows": len(sample),
            "columns_added": len(sample.columns),
            "note": "Endpoint taxonomy feature table reused as trusted aggregate input.",
        },
        {
            "artifact": str(args.failure_dir / "failure_mode_assignments.csv"),
            "status": "loaded",
            "rows": len(assignments),
            "columns_added": len([c for c in assignment_cols if c in assignments.columns]),
            "note": "Endpoint primary/secondary assignments.",
        },
    ]

    for name, df in [
        ("gradient per-sample aggregates", _load_gradient_features(args.gradient_dir)),
        ("cycle consistency features", _load_cycle_features(args.cycle_dir)),
    ]:
        if df.empty:
            manifest_rows.append({"artifact": name, "status": "missing_or_empty", "rows": 0, "columns_added": 0, "note": "Marked unavailable."})
            continue
        cols = [c for c in df.columns if c != "sample_id" and c not in features.columns]
        features = features.merge(df[["sample_id"] + cols], on="sample_id", how="left")
        manifest_rows.append({"artifact": name, "status": "loaded", "rows": len(df), "columns_added": len(cols), "note": ",".join(cols)})

    if {"wrong_edge_residual_crossing_rate", "wrong_edge_residual_crossing_rate_from_contribution"}.issubset(features.columns):
        features["wrong_edge_crossing_proxy"] = features["wrong_edge_residual_crossing_rate"].combine_first(
            features["wrong_edge_residual_crossing_rate_from_contribution"]
        )
    elif "wrong_edge_residual_crossing_rate" in features.columns:
        features["wrong_edge_crossing_proxy"] = features["wrong_edge_residual_crossing_rate"]
    elif "wrong_edge_residual_crossing_rate_from_contribution" in features.columns:
        features["wrong_edge_crossing_proxy"] = features["wrong_edge_residual_crossing_rate_from_contribution"]
    else:
        features["wrong_edge_crossing_proxy"] = np.nan

    for metric in ["edit_pair_f1", "formed_f1", "center_atom_f1"]:
        a = f"true_minus_same_class_bucket_{metric}"
        if a in features.columns:
            features[f"abs_{a}"] = pd.to_numeric(features[a], errors="coerce").abs()

    for field in sorted(set(EXPECTED_FIELDS) | set(THRESHOLD_FIELDS)):
        if field not in features.columns:
            features[field] = np.nan

    manifest = pd.DataFrame(manifest_rows)
    return features.sort_values("sample_id").reset_index(drop=True), manifest


def compute_thresholds(features: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in THRESHOLD_FIELDS + ["abs_true_minus_same_class_bucket_edit_pair_f1", "abs_true_minus_same_class_bucket_center_atom_f1"]:
        if col not in features.columns:
            rows.append({"feature": col, "available": False, "n": 0, "q10_very_low": np.nan, "q25_low": np.nan, "q75_high": np.nan, "q90_very_high": np.nan})
            continue
        values = _finite_series(features[col])
        if values.empty:
            rows.append({"feature": col, "available": False, "n": 0, "q10_very_low": np.nan, "q25_low": np.nan, "q75_high": np.nan, "q90_very_high": np.nan})
            continue
        rows.append(
            {
                "feature": col,
                "available": True,
                "n": int(len(values)),
                "min": float(values.min()),
                "q10_very_low": float(values.quantile(0.10)),
                "q25_low": float(values.quantile(0.25)),
                "median": float(values.quantile(0.50)),
                "q75_high": float(values.quantile(0.75)),
                "q90_very_high": float(values.quantile(0.90)),
                "max": float(values.max()),
            }
        )
    return pd.DataFrame(rows)


class Thresholds:
    def __init__(self, df: pd.DataFrame):
        self.values: Dict[str, Dict[str, float]] = {}
        for _, row in df.iterrows():
            self.values[str(row["feature"])] = {
                "q10": _num(row.get("q10_very_low")),
                "q25": _num(row.get("q25_low")),
                "q75": _num(row.get("q75_high")),
                "q90": _num(row.get("q90_very_high")),
                "min": _num(row.get("min")),
                "max": _num(row.get("max")),
            }

    def available(self, col: str) -> bool:
        return col in self.values and math.isfinite(self.values[col].get("q25", float("nan")))

    def low(self, row: pd.Series, col: str) -> bool:
        val = _num(row.get(col))
        thr = self.values.get(col, {}).get("q25", float("nan"))
        maxv = self.values.get(col, {}).get("max", float("nan"))
        if not math.isfinite(val) or not math.isfinite(thr):
            return False
        if math.isfinite(maxv) and thr >= maxv:
            return val < thr
        return val <= thr

    def very_low(self, row: pd.Series, col: str) -> bool:
        val = _num(row.get(col))
        thr = self.values.get(col, {}).get("q10", float("nan"))
        return math.isfinite(val) and math.isfinite(thr) and val <= thr

    def high(self, row: pd.Series, col: str) -> bool:
        val = _num(row.get(col))
        thr = self.values.get(col, {}).get("q75", float("nan"))
        minv = self.values.get(col, {}).get("min", float("nan"))
        if not math.isfinite(val) or not math.isfinite(thr):
            return False
        if math.isfinite(minv) and thr <= minv:
            return val > thr
        return val >= thr

    def very_high(self, row: pd.Series, col: str) -> bool:
        val = _num(row.get(col))
        thr = self.values.get(col, {}).get("q90", float("nan"))
        return math.isfinite(val) and math.isfinite(thr) and val >= thr

    def q25(self, col: str) -> float:
        return self.values.get(col, {}).get("q25", float("nan"))

    def q75(self, col: str) -> float:
        return self.values.get(col, {}).get("q75", float("nan"))


def _nonnull_fraction(row: pd.Series, fields: Sequence[str]) -> float:
    fields = [f for f in fields if f]
    if not fields:
        return 0.0
    return float(sum(pd.notna(row.get(f)) for f in fields) / len(fields))


def _mode_text(mode: str) -> str:
    return {
        "anchor_mislocalization": "S0 already looks poorly anchored to the local edit neighborhood.",
        "program_atypicality": "The broad parallel program is atypical for its family and Smid remains weak.",
        "program_undercommitment": "The parallel program makes too little progress from S0 to Smid.",
        "wrong_program_commitment": "Smid commits to a strong but wrong broad edit program that residual does not rescue.",
        "residual_mislocalization": "The residual update mass is diffuse or off the reaction center.",
        "residual_misdirection": "The residual update points weakly toward the target edit or pushes competing edges.",
        "residual_insufficiency": "Smid is partly plausible, but residual dose at alpha=1 is too weak.",
        "residual_overdrive": "The residual update is too strong; smaller alpha looks better.",
        "latent_nonresponsive": "Changing residual dose barely changes the decoded proxy output.",
        "decoder_realization_failure": "Latent localization looks plausible, but decoder realization still misses exact output.",
        "residual_template_like_failure": "The residual resembles same-class/bucket control behavior more than a sample-specific correction.",
        "latent_high_risk_untyped": "Several latent risk proxies are high, but no specific rule has enough support.",
    }.get(mode, mode)


def assign_latent_modes(features: pd.DataFrame, threshold_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    thr = Thresholds(threshold_df)
    rows: List[Dict[str, Any]] = []
    correct_rows: List[Dict[str, Any]] = []

    for _, row in features.iterrows():
        wrong = _is_wrong(row)
        modes: List[str] = []
        evidence: Dict[str, List[str]] = {}
        fields: Dict[str, List[str]] = {}
        support: Dict[str, str] = {}

        def add(mode: str, ev: Sequence[str], used_fields: Sequence[str], support_level: str = "normal") -> None:
            if mode not in modes:
                modes.append(mode)
            evidence[mode] = list(ev)
            fields[mode] = list(used_fields)
            support[mode] = support_level

        s0_edit_vlow = thr.very_low(row, "s0_edit_pair_f1")
        s0_center_vlow = thr.very_low(row, "s0_center_atom_f1")
        smid_edit_low = thr.low(row, "smid_edit_pair_f1")
        smid_center_low = thr.low(row, "smid_center_atom_f1")
        smid_edit_vlow = thr.very_low(row, "smid_edit_pair_f1")
        smid_center_vlow = thr.very_low(row, "smid_center_atom_f1")
        s1_edit_low = thr.low(row, "s1_edit_pair_f1")
        s1_center_low = thr.low(row, "s1_center_atom_f1")
        s1_center_vlow = thr.very_low(row, "s1_center_atom_f1")
        prog_high = thr.high(row, "program_atypicality") or thr.high(row, "family_program_centroid_distance")
        prog_vhigh = thr.very_high(row, "program_atypicality") or thr.very_high(row, "family_program_centroid_distance")
        parallel_low = thr.low(row, "delta_z_parallel_norm")
        parallel_high = thr.high(row, "delta_z_parallel_norm")
        residual_norm_high = thr.high(row, "residual_norm") or thr.high(row, "delta_z_perp_norm") or thr.high(row, "delta_z_perp_parallel_norm_ratio")
        program_gain_low = (
            thr.low(row, "smid_minus_s0_edit_pair_f1")
            or thr.low(row, "smid_minus_s0_center_atom_f1")
            or thr.low(row, "smid_minus_s0_formed_f1")
        )
        residual_gain_low = (
            thr.low(row, "s1_minus_smid_edit_pair_f1")
            or thr.low(row, "s1_minus_smid_center_atom_f1")
            or thr.low(row, "s1_minus_smid_formed_f1")
            or thr.low(row, "residual_edit_center_gain")
        )
        residual_gain_negative = (
            _num(row.get("s1_minus_smid_edit_pair_f1")) < 0
            or _num(row.get("s1_minus_smid_center_atom_f1")) < 0
            or _num(row.get("s1_minus_smid_formed_f1")) < 0
        )
        center_mass_low = thr.low(row, "center_mass_ratio")
        off_center_high = thr.high(row, "off_center_mass_ratio")
        entropy_high = thr.high(row, "residual_entropy")
        top_miss = (_num(row.get("top3_center_hit")) == 0.0) or (_num(row.get("top5_center_hit")) == 0.0)
        wrong_edge_high = thr.high(row, "wrong_edge_crossing_proxy") or thr.high(row, "wrong_edge_residual_crossing_rate")
        suppression_low = thr.low(row, "competing_edge_suppression_rate")
        target_reduction_low = thr.low(row, "residual_edit_target_error_reduction")
        target_reduction_high = thr.high(row, "residual_edit_target_error_reduction")
        crossing_low = thr.low(row, "residual_crossing_rate") or thr.low(row, "edit_residual_crossing_rate")
        margin_low = thr.low(row, "s1_edit_score_margin")
        non_gt_high = thr.high(row, "s1_top_non_gt_edit_magnitude")
        grad_target_low = thr.low(row, "gt_edit_target_aligned_d_perp_mean") or _num(row.get("gt_edit_target_aligned_d_perp_mean")) < 0
        grad_align_pos = _num(row.get("gt_edit_cos_grad_perp_mean")) > 0 or _num(row.get("gt_edit_target_aligned_d_perp_mean")) > 0
        response_type = str(row.get("response_type")) if pd.notna(row.get("response_type")) else ""
        best_alpha = _num(row.get("best_alpha"))

        if wrong and (s0_edit_vlow or s0_center_vlow):
            ev = []
            if s0_edit_vlow:
                ev.append("S0 edit-pair F1 is in the bottom decile")
            if s0_center_vlow:
                ev.append("S0 center F1 is in the bottom decile")
            if prog_high:
                ev.append("family/program neighborhood proxy is high-risk")
            add("anchor_mislocalization", ev, ["s0_edit_pair_f1", "s0_center_atom_f1", "program_atypicality", "family_program_centroid_distance"], "limited_support")

        if wrong and prog_high and (smid_edit_low or smid_center_low or residual_norm_high):
            ev = ["program atypicality or centroid distance is high"]
            if smid_edit_low or smid_center_low:
                ev.append("Smid edit/center quality is low")
            if residual_norm_high:
                ev.append("residual demand/norm is high")
            add("program_atypicality", ev, ["program_atypicality", "family_program_centroid_distance", "smid_edit_pair_f1", "smid_center_atom_f1", "residual_norm"])

        gain_low_count = sum(
            [
                thr.low(row, "smid_minus_s0_edit_pair_f1"),
                thr.low(row, "smid_minus_s0_formed_f1"),
                thr.low(row, "smid_minus_s0_center_atom_f1"),
            ]
        )
        if wrong and gain_low_count >= 2 and (parallel_low or smid_edit_low or smid_center_low):
            ev = ["Smid-S0 gains are low across edit/formed/center proxies"]
            if parallel_low:
                ev.append("parallel program norm is low")
            add("program_undercommitment", ev, ["smid_minus_s0_edit_pair_f1", "smid_minus_s0_formed_f1", "smid_minus_s0_center_atom_f1", "delta_z_parallel_norm"])

        competing_signal = wrong_edge_high or suppression_low or non_gt_high or margin_low
        if wrong and (smid_edit_low or smid_center_low) and competing_signal and (prog_high or parallel_high) and residual_gain_low:
            ev = ["Smid edit/center quality is low", "competing/wrong-edge signal is high", "residual gain remains low"]
            if prog_high:
                ev.append("program atypicality is high")
            if parallel_high:
                ev.append("parallel program norm is high")
            add(
                "wrong_program_commitment",
                ev,
                [
                    "smid_edit_pair_f1",
                    "smid_center_atom_f1",
                    "wrong_edge_crossing_proxy",
                    "competing_edge_suppression_rate",
                    "program_atypicality",
                    "delta_z_parallel_norm",
                    "residual_edit_center_gain",
                ],
            )

        misloc_checks = [
            (center_mass_low, "center residual mass is low"),
            (off_center_high, "off-center residual mass is high"),
            (top_miss, "top-k residual atoms miss the center"),
            (entropy_high, "residual entropy is high"),
        ]
        misloc_ev = [txt for ok, txt in misloc_checks if ok]
        if wrong and len(misloc_ev) >= 2 and (s1_center_low or s1_center_vlow or center_mass_low):
            add("residual_mislocalization", misloc_ev, ["center_mass_ratio", "off_center_mass_ratio", "top3_center_hit", "top5_center_hit", "residual_entropy", "s1_center_atom_f1"])

        misdir_checks = [
            (grad_target_low, "GT-edit directional derivative along residual is low/negative"),
            (wrong_edge_high, "wrong-edge residual crossing is high"),
            (suppression_low, "competing-edge suppression is low"),
            (target_reduction_low, "edit-edge target-error reduction is low"),
        ]
        misdir_ev = [txt for ok, txt in misdir_checks if ok]
        if wrong and len(misdir_ev) >= 2 and (residual_gain_low or residual_gain_negative):
            add(
                "residual_misdirection",
                misdir_ev,
                [
                    "gt_edit_target_aligned_d_perp_mean",
                    "wrong_edge_crossing_proxy",
                    "competing_edge_suppression_rate",
                    "residual_edit_target_error_reduction",
                    "s1_minus_smid_edit_pair_f1",
                ],
            )

        smid_not_very_low = not smid_edit_vlow and not smid_center_vlow and pd.notna(row.get("smid_edit_pair_f1")) and pd.notna(row.get("smid_center_atom_f1"))
        underdose_signal = response_type in {"monotonic_improver", "under_refinement"} or (math.isfinite(best_alpha) and best_alpha > 1.0) or crossing_low
        if wrong and smid_not_very_low and residual_gain_low and underdose_signal:
            ev = ["Smid is not very low, but Smid-to-S1 residual gain is low"]
            if response_type:
                ev.append(f"dosage response is {response_type}")
            if math.isfinite(best_alpha) and best_alpha > 1.0:
                ev.append("best alpha is greater than 1")
            if crossing_low:
                ev.append("residual/edit crossing rate is low")
            add("residual_insufficiency", ev, ["smid_edit_pair_f1", "smid_center_atom_f1", "s1_minus_smid_edit_pair_f1", "best_alpha", "response_type", "residual_crossing_rate"])

        alpha1 = _num(row.get("edit_f1_alpha1"))
        alpha05 = _num(row.get("dosage_alpha0p5_edit_pair_f1"))
        alpha075 = _num(row.get("dosage_alpha0p75_edit_pair_f1"))
        alpha1_worse = (math.isfinite(alpha1) and math.isfinite(alpha05) and alpha1 < alpha05) or (
            math.isfinite(alpha1) and math.isfinite(alpha075) and alpha1 < alpha075
        )
        if wrong and response_type == "overshoot" and ((math.isfinite(best_alpha) and best_alpha < 1.0) or alpha1_worse or residual_gain_negative):
            ev = ["dosage response is overshoot"]
            if math.isfinite(best_alpha) and best_alpha < 1.0:
                ev.append("best alpha is below 1")
            if alpha1_worse:
                ev.append("alpha=1 is worse than a lower alpha")
            add("residual_overdrive", ev, ["response_type", "best_alpha", "edit_f1_alpha1", "dosage_alpha0p5_edit_pair_f1", "dosage_alpha0p75_edit_pair_f1"])

        proxy_range = _num(row.get("best_proxy")) - _num(row.get("proxy_alpha0"))
        flat_path = math.isfinite(proxy_range) and abs(proxy_range) <= max(0.0, thr.q25("alpha1_vs_best_proxy_gap"))
        stages_low = (smid_edit_low or smid_center_low) and (s1_edit_low or s1_center_low) and program_gain_low
        if wrong and response_type == "nonresponsive" and (flat_path or stages_low or residual_gain_low):
            ev = ["dosage response is nonresponsive"]
            if flat_path:
                ev.append("alpha path is flat")
            if stages_low:
                ev.append("S0/Smid/S1 quality shows little useful movement")
            add("latent_nonresponsive", ev, ["response_type", "best_proxy", "proxy_alpha0", "smid_edit_pair_f1", "s1_edit_pair_f1", "residual_edit_center_gain"])

        localized = (not center_mass_low) and (_num(row.get("top3_center_hit")) > 0 or _num(row.get("top5_center_hit")) > 0)
        decoder_latent_ok = localized and (grad_align_pos or target_reduction_high or not target_reduction_low)
        exact_miss_with_moderate_proxy = wrong and decoder_latent_ok and not s1_edit_low and not s1_center_low
        if exact_miss_with_moderate_proxy:
            add(
                "decoder_realization_failure",
                ["residual localization/decoder proxy is plausible but official exact match is wrong"],
                ["center_mass_ratio", "top3_center_hit", "gt_edit_cos_grad_perp_mean", "residual_edit_target_error_reduction", "s1_edit_pair_f1", "s1_center_atom_f1"],
            )

        template_available = pd.notna(row.get("same_class_bucket_control_edit_pair_f1")) and pd.notna(row.get("true_perp_control_edit_pair_f1"))
        if wrong and template_available:
            diff_low = thr.low(row, "abs_true_minus_same_class_bucket_edit_pair_f1") or thr.low(row, "abs_true_minus_same_class_bucket_center_atom_f1")
            same_control_strong = thr.high(row, "same_class_bucket_control_edit_pair_f1") or thr.high(row, "same_class_bucket_control_center_atom_f1")
            if diff_low and same_control_strong:
                add(
                    "residual_template_like_failure",
                    ["same-class/bucket residual control is close to true residual and relatively strong"],
                    [
                        "same_class_bucket_control_edit_pair_f1",
                        "true_perp_control_edit_pair_f1",
                        "abs_true_minus_same_class_bucket_edit_pair_f1",
                        "same_class_bucket_control_center_atom_f1",
                    ],
                )

        high_risk_count = sum(
            [
                prog_high,
                residual_norm_high,
                entropy_high,
                off_center_high,
                margin_low,
                wrong_edge_high,
                thr.high(row, "node_geometry_risk"),
                thr.high(row, "combined_residual_instability_score"),
            ]
        )
        if wrong and not modes and high_risk_count >= 2:
            add(
                "latent_high_risk_untyped",
                ["multiple latent high-risk proxies fire, but no specific latent rule has enough support"],
                ["program_atypicality", "residual_norm", "residual_entropy", "off_center_mass_ratio", "s1_edit_score_margin", "node_geometry_risk"],
            )

        if wrong and not modes:
            add("latent_high_risk_untyped", ["no specific latent mode rule fired with available fields"], [], "limited_support")

        primary = ""
        if wrong:
            for mode in LATENT_PRIORITY:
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
        elif primary == "latent_high_risk_untyped":
            confidence = "low"
        elif support.get(primary) == "limited_support":
            confidence = "low" if evidence_count < 3 else "medium"
        elif completeness >= 0.75 and evidence_count >= 2:
            confidence = "high"
        elif completeness >= 0.50 and evidence_count >= 1:
            confidence = "medium"
        else:
            confidence = "low"

        secondary = [m for m in modes if m != primary]
        endpoint_primary = row.get("primary_failure_mode", "")
        endpoint_secondary = row.get("secondary_failure_modes", "")
        summary = (
            f"Endpoint={endpoint_primary or 'none'}; latent={primary or 'none'}; "
            f"S0 edit={_fmt(row.get('s0_edit_pair_f1'))}, Smid edit={_fmt(row.get('smid_edit_pair_f1'))}, "
            f"S1 edit={_fmt(row.get('s1_edit_pair_f1'))}, center_mass={_fmt(row.get('center_mass_ratio'))}, "
            f"program_atyp={_fmt(row.get('program_atypicality'))}, response={response_type or 'NA'}."
        )
        chem_text = _mode_text(primary) if primary else "Officially correct; latent warning labels are tracked separately."
        if primary:
            chem_text = f"{chem_text} This is a model-side diagnostic, not a human mechanism label."

        rows.append(
            {
                "sample_id": row["sample_id"],
                "official_correct": row.get("official_correct"),
                "reaction_class": row.get("reaction_class"),
                "bond_edit_count": row.get("bond_edit_count"),
                "bond_edit_count_bucket": row.get("bond_edit_count_bucket"),
                "primary_endpoint_failure_mode": endpoint_primary,
                "secondary_endpoint_failure_modes": endpoint_secondary,
                "all_endpoint_failure_modes": row.get("all_failure_modes", ""),
                "primary_latent_failure_mode": primary,
                "secondary_latent_failure_modes": _join(secondary),
                "all_latent_failure_modes": _join(modes if wrong else []),
                "latent_assignment_confidence": confidence,
                "endpoint_assignment_confidence": row.get("confidence_of_assignment", ""),
                "latent_assignment_field_completeness": completeness,
                "latent_assignment_evidence_count": evidence_count,
                "latent_assignment_evidence": "; ".join(evidence.get(primary, [])),
                "combined_diagnostic_summary": summary,
                "short_chemist_facing_text": chem_text,
            }
        )

        risk_labels: List[str] = []
        risk_ev: Dict[str, str] = {}
        if not wrong:
            if prog_high:
                risk_labels.append("correct_but_program_atypical")
                risk_ev["correct_but_program_atypical"] = "program atypicality/centroid distance is high"
            if len(misloc_ev) >= 2:
                risk_labels.append("correct_but_residual_mislocalized")
                risk_ev["correct_but_residual_mislocalized"] = "; ".join(misloc_ev)
            if residual_norm_high or (math.isfinite(best_alpha) and best_alpha > 1.0) or thr.high(row, "alpha1_vs_best_proxy_gap"):
                risk_labels.append("correct_but_high_residual_demand")
                risk_ev["correct_but_high_residual_demand"] = "residual norm/dose demand proxy is high"
            if margin_low:
                risk_labels.append("correct_but_low_margin")
                risk_ev["correct_but_low_margin"] = "decoder edit margin is low"
            if response_type == "overshoot" or alpha1_worse:
                risk_labels.append("correct_but_overshoot_sensitive")
                risk_ev["correct_but_overshoot_sensitive"] = "dosage response is overshoot or alpha=1 is worse than a lower alpha"
            if thr.high(row, "cycle_reactant_s1_closure_distance"):
                risk_labels.append("correct_but_cycle_inconsistent")
                risk_ev["correct_but_cycle_inconsistent"] = "cycle S1 reactant closure distance is high"
            correct_rows.append(
                {
                    "sample_id": row["sample_id"],
                    "reaction_class": row.get("reaction_class"),
                    "bond_edit_count_bucket": row.get("bond_edit_count_bucket"),
                    "official_correct": row.get("official_correct"),
                    "correct_high_risk_labels": _join(risk_labels),
                    "num_correct_high_risk_labels": len(risk_labels),
                    "risk_evidence": " | ".join(f"{k}: {v}" for k, v in risk_ev.items()),
                    "program_atypicality": row.get("program_atypicality"),
                    "center_mass_ratio": row.get("center_mass_ratio"),
                    "residual_norm": row.get("residual_norm"),
                    "s1_edit_score_margin": row.get("s1_edit_score_margin"),
                    "best_alpha": row.get("best_alpha"),
                    "response_type": row.get("response_type"),
                    "cycle_reactant_s1_closure_distance": row.get("cycle_reactant_s1_closure_distance"),
                    "manual_review_candidate": bool(len(risk_labels) >= 2 or "correct_but_low_margin" in risk_labels),
                }
            )

    return pd.DataFrame(rows), pd.DataFrame(correct_rows)


def _mode_distribution(df: pd.DataFrame, label_col: str, mode_list: Sequence[str]) -> Dict[str, int]:
    counts = {m: 0 for m in mode_list}
    for labels in df[label_col].fillna(""):
        for label in _split_labels(labels):
            if label in counts:
                counts[label] += 1
    return counts


def write_input_outputs(features: pd.DataFrame, manifest: pd.DataFrame, thresholds: pd.DataFrame, out_dir: Path) -> None:
    manifest.to_csv(out_dir / "two_layer_input_manifest.csv", index=False)
    coverage_rows = []
    for field, meaning in EXPECTED_FIELDS.items():
        nonnull = int(features[field].notna().sum()) if field in features.columns else 0
        coverage_rows.append(
            {
                "field": field,
                "meaning": meaning,
                "status": "available" if nonnull > 0 else "unavailable",
                "nonnull": nonnull,
                "missing": int(len(features) - nonnull),
            }
        )
    coverage = pd.DataFrame(coverage_rows)
    coverage.to_csv(out_dir / "two_layer_input_field_coverage.csv", index=False)
    thresholds.to_csv(out_dir / "latent_failure_thresholds.csv", index=False)
    features.to_csv(out_dir / "two_layer_sample_features.csv", index=False)

    unavailable = coverage[coverage["status"].eq("unavailable")]
    lines = [
        "# Two-Layer Input Summary",
        "",
        f"- Samples: {len(features)} retro rows from existing endpoint taxonomy features.",
        f"- Available expected fields: {int((coverage['status'] == 'available').sum())}/{len(coverage)}.",
        "- Inputs are existing trusted audit CSV outputs only; no retraining, Schneider/TPL, or heavy decode was run.",
        "- Gradient fields are per-edge outputs aggregated per sample where available; missing gradient support is treated as unavailable.",
        "",
        "## Artifact Manifest",
        "",
        markdown_table(["artifact", "status", "rows", "columns_added"], manifest[["artifact", "status", "rows", "columns_added"]].values.tolist()),
        "",
        "## Unavailable Fields",
        "",
    ]
    if unavailable.empty:
        lines.append("No expected fields were fully unavailable.")
    else:
        lines.append(markdown_table(["field", "meaning"], unavailable[["field", "meaning"]].values.tolist()))
    (out_dir / "two_layer_input_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_rulebook(out_dir: Path) -> None:
    rows = [
        ["anchor_mislocalization", "S0 edit/center bottom decile; optional program-neighborhood support. Marked limited_support because S0-specific readout fields are sparse."],
        ["program_atypicality", "Program atypicality or family centroid distance in top quartile, plus low Smid edit/center or high residual demand."],
        ["program_undercommitment", "Smid-S0 gains low across at least two edit/formed/center metrics, with low parallel norm or low Smid quality."],
        ["wrong_program_commitment", "Low Smid quality, competing/wrong-edge signal, high/atypical parallel program, and low residual gain."],
        ["residual_insufficiency", "Smid not very low, S1 wrong, residual gain low, and dosage/crossing suggests alpha=1 is too weak."],
        ["residual_misdirection", "Low/negative GT edit derivative or weak target-error reduction, wrong-edge crossing, or weak competing-edge suppression plus low/negative gain."],
        ["residual_mislocalization", "At least two of low center mass, high off-center mass, top-k center miss, or high entropy; paired with wrong/low center endpoint."],
        ["residual_overdrive", "Overshoot dosage response with best alpha below 1, alpha=1 worse than lower dose, or negative residual gain."],
        ["latent_nonresponsive", "Nonresponsive dosage response plus flat alpha path, persistently low stage proxies, or low residual gain."],
        ["decoder_realization_failure", "Residual localization/proxy looks plausible, but exact S1 official output is wrong with moderate edit/center proxy."],
        ["residual_template_like_failure", "Same-class/bucket residual control is close to true residual and relatively strong; only assigned when control fields are available."],
        ["latent_high_risk_untyped", "Wrong sample with multiple latent risk proxies but insufficient support for a specific mode, or no specific rule fired."],
    ]
    lines = [
        "# Latent Failure Rulebook",
        "",
        "This taxonomy is a model-side S0 -> Smid -> S1 transformation diagnosis. It is not a human reaction mechanism classification.",
        "",
        "All numeric cutoffs are quantile-based over available per-sample fields: bottom 25% = low, bottom 10% = very_low, top 25% = high, top 10% = very_high.",
        "",
        markdown_table(["latent mode", "rule summary"], rows),
        "",
        "Primary mode is chosen by a fixed priority order, but all latent modes are retained as multilabel assignments.",
    ]
    (out_dir / "latent_failure_rulebook.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_assignment_summary(assignments: pd.DataFrame, correct_risk: pd.DataFrame, out_dir: Path) -> None:
    wrong = assignments[pd.to_numeric(assignments["official_correct"], errors="coerce").eq(0)].copy()
    primary = wrong["primary_latent_failure_mode"].value_counts().rename_axis("latent_failure_mode").reset_index(name="count")
    primary["fraction_wrong"] = primary["count"] / max(1, len(wrong))
    primary.to_csv(out_dir / "latent_failure_primary_distribution.csv", index=False)

    multilabel = _mode_distribution(wrong, "all_latent_failure_modes", LATENT_MODES)
    multi = pd.DataFrame([{"latent_failure_mode": k, "count": v, "fraction_wrong": v / max(1, len(wrong))} for k, v in multilabel.items()])
    multi.to_csv(out_dir / "latent_failure_distribution_metrics.csv", index=False)

    conf = wrong["latent_assignment_confidence"].value_counts().rename_axis("confidence").reset_index(name="count")
    risk_with = correct_risk[correct_risk["correct_high_risk_labels"].fillna("").ne("")]
    lines = [
        "# Two-Layer Assignment Summary",
        "",
        f"- Total samples: {len(assignments)}.",
        f"- Wrong samples assigned latent modes: {len(wrong)}.",
        f"- Correct samples with at least one latent warning: {len(risk_with)} / {len(correct_risk)}.",
        "",
        "## Primary Latent Modes On Wrong Samples",
        "",
        markdown_table(["latent mode", "count", "fraction wrong"], [[r.latent_failure_mode, int(r.count), f"{r.fraction_wrong:.3f}"] for r in primary.itertuples(index=False)]),
        "",
        "## Latent Assignment Confidence",
        "",
        markdown_table(["confidence", "count"], conf.values.tolist()),
    ]
    (out_dir / "two_layer_assignment_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _explode_pairs(assignments: pd.DataFrame) -> pd.DataFrame:
    rows = []
    wrong = assignments[pd.to_numeric(assignments["official_correct"], errors="coerce").eq(0)].copy()
    for _, row in wrong.iterrows():
        endpoint_modes = _split_labels(row.get("all_endpoint_failure_modes")) or [row.get("primary_endpoint_failure_mode", "")]
        latent_modes = _split_labels(row.get("all_latent_failure_modes")) or [row.get("primary_latent_failure_mode", "")]
        for e in endpoint_modes:
            for l in latent_modes:
                if e and l:
                    rows.append({"sample_id": row["sample_id"], "endpoint_failure_mode": e, "latent_failure_mode": l})
    return pd.DataFrame(rows)


def write_crosstab(assignments: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    pairs = _explode_pairs(assignments)
    if pairs.empty:
        ctab = pd.DataFrame()
    else:
        ctab = pd.crosstab(pairs["endpoint_failure_mode"], pairs["latent_failure_mode"])
    ctab.to_csv(out_dir / "endpoint_latent_failure_crosstab.csv")

    fig, ax = plt.subplots(figsize=(12, 7))
    if not ctab.empty:
        data = ctab.div(ctab.sum(axis=1).replace(0, np.nan), axis=0)
        im = ax.imshow(data.fillna(0).values, aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(data.columns)))
        ax.set_xticklabels(data.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(data.index)))
        ax.set_yticklabels(data.index, fontsize=8)
        ax.set_title("Endpoint failure x latent failure (row-normalized)")
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    else:
        ax.text(0.5, 0.5, "No wrong endpoint-latent pairs", ha="center", va="center")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "endpoint_latent_failure_heatmap.png", dpi=220)
    plt.close(fig)

    question_rows = []
    for endpoint in [
        "competing_edge_failure",
        "center_mislocalization",
        "program_level_failure",
        "nonresponsive",
        "under_refinement",
        "refinement_level_failure",
    ]:
        if endpoint in ctab.index:
            sub = ctab.loc[endpoint].sort_values(ascending=False)
            top = "; ".join(f"{idx}={int(val)}" for idx, val in sub.head(5).items() if val > 0)
            question_rows.append([endpoint, top or "none"])
    lines = [
        "# Endpoint x Latent Failure Crosstab",
        "",
        "Counts are multilabel: a sample contributes to every endpoint-latent pair assigned to it.",
        "",
        "## Key Correspondences",
        "",
        markdown_table(["endpoint mode", "top latent modes"], question_rows),
        "",
        "The heatmap is row-normalized so each endpoint mode shows its latent-mode composition.",
    ]
    (out_dir / "endpoint_latent_failure_crosstab.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ctab


def _pair_interpretation(endpoint: str, latent: str) -> str:
    endpoint_text = {
        "competing_edge_failure": "final output chooses or preserves a competing edge",
        "center_mislocalization": "final output is wrong around the reaction center",
        "program_level_failure": "final output reflects a wrong broad transformation program",
        "refinement_level_failure": "broad state is partly plausible but final refinement fails",
        "nonresponsive": "final output barely responds to refinement",
        "under_refinement": "final output looks insufficiently refined",
        "overshoot": "final output is over-corrected",
        "template_or_prototype_insufficiency": "final output looks too class/template-like",
        "program_atypical_hard_case": "final output is hard under atypical program geometry",
        "residual_instability_high_risk": "final output has high residual-instability risk",
        "untyped_proxy_insufficient": "endpoint proxies do not identify a clean output-side mode",
    }.get(endpoint, "endpoint failure")
    latent_text = {
        "anchor_mislocalization": "S0 anchor/local neighborhood is already weak",
        "program_atypicality": "Delta_z_parallel is atypical for its family",
        "program_undercommitment": "Delta_z_parallel does not move S0 enough toward a broad edit state",
        "wrong_program_commitment": "Smid commits to a wrong broad program",
        "residual_mislocalization": "Delta_z_perp mass is off-center or diffuse",
        "residual_misdirection": "Delta_z_perp points toward wrong/competing edges or weakly toward GT edits",
        "residual_insufficiency": "Delta_z_perp is directionally useful but too weak at alpha=1",
        "residual_overdrive": "Delta_z_perp pushes too far",
        "latent_nonresponsive": "residual dosage has little decoded effect",
        "decoder_realization_failure": "latent proxies look plausible but decoder realization misses exact graph output",
        "residual_template_like_failure": "residual behavior looks insufficiently sample-specific",
        "latent_high_risk_untyped": "latent risk is high but not cleanly typed",
    }.get(latent, "latent transformation issue")
    return f"{endpoint_text}; likely internal locus: {latent_text}."


def write_joint_views(assignments: pd.DataFrame, multilabel_ctab: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    wrong = assignments[pd.to_numeric(assignments["official_correct"], errors="coerce").eq(0)].copy()

    primary_ctab = pd.crosstab(wrong["primary_endpoint_failure_mode"], wrong["primary_latent_failure_mode"])
    primary_ctab.to_csv(out_dir / "endpoint_latent_primary_crosstab.csv")

    fig, ax = plt.subplots(figsize=(12, 7))
    if not primary_ctab.empty:
        data = primary_ctab.div(primary_ctab.sum(axis=1).replace(0, np.nan), axis=0)
        im = ax.imshow(data.fillna(0).values, aspect="auto", cmap="magma")
        ax.set_xticks(range(len(data.columns)))
        ax.set_xticklabels(data.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(data.index)))
        ax.set_yticklabels(data.index, fontsize=8)
        ax.set_title("Primary endpoint x primary latent failure (row-normalized)")
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    else:
        ax.text(0.5, 0.5, "No primary endpoint-latent pairs", ha="center", va="center")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "endpoint_latent_primary_heatmap.png", dpi=220)
    plt.close(fig)

    rows: List[Dict[str, Any]] = []
    if not multilabel_ctab.empty:
        endpoint_totals = multilabel_ctab.sum(axis=1)
        for endpoint in multilabel_ctab.index:
            denom = float(endpoint_totals.loc[endpoint]) if endpoint in endpoint_totals else 0.0
            for latent in multilabel_ctab.columns:
                count = int(multilabel_ctab.loc[endpoint, latent])
                if count <= 0:
                    continue
                primary_count = int(primary_ctab.loc[endpoint, latent]) if endpoint in primary_ctab.index and latent in primary_ctab.columns else 0
                rows.append(
                    {
                        "endpoint_failure_mode": endpoint,
                        "latent_failure_mode": latent,
                        "multilabel_pair_count": count,
                        "endpoint_row_fraction": count / max(1.0, denom),
                        "primary_pair_count": primary_count,
                        "primary_pair_fraction_within_endpoint": primary_count / max(1, int((wrong["primary_endpoint_failure_mode"] == endpoint).sum())),
                        "diagnostic_reading": _pair_interpretation(endpoint, latent),
                    }
                )
    joint = pd.DataFrame(rows)
    if not joint.empty:
        joint = joint.sort_values(["endpoint_failure_mode", "endpoint_row_fraction", "primary_pair_count"], ascending=[True, False, False])
    joint.to_csv(out_dir / "endpoint_latent_failure_joint_view.csv", index=False)

    sections = [
        "# Endpoint + Latent Joint Failure View",
        "",
        "Use this as the paired readout: endpoint mode says what is wrong in the final output; latent mode says where the S0 -> Smid -> S1 transformation appears to fail.",
        "",
        "Two views are provided:",
        "",
        "- `endpoint_latent_failure_crosstab.csv`: multilabel correspondence, useful for coverage.",
        "- `endpoint_latent_primary_crosstab.csv`: one primary endpoint and one primary latent mode per wrong sample, useful for cleaner headline statements.",
        "",
    ]
    if primary_ctab.empty:
        sections.append("No primary crosstab rows were available.")
    else:
        primary_rows = []
        for endpoint in primary_ctab.index:
            sub = primary_ctab.loc[endpoint].sort_values(ascending=False)
            top = [f"{latent}={int(count)}" for latent, count in sub.head(5).items() if count > 0]
            primary_rows.append([endpoint, "; ".join(top)])
        sections.extend(
            [
                "## Primary-Primary Correspondence",
                "",
                markdown_table(["endpoint primary mode", "top primary latent modes"], primary_rows),
                "",
            ]
        )

    if not joint.empty:
        sections.extend(["## Top Multilabel Pairs By Endpoint", ""])
        for endpoint, sub in joint.groupby("endpoint_failure_mode", sort=False):
            top = sub.head(5)
            sections.extend(
                [
                    f"### {endpoint}",
                    "",
                    markdown_table(
                        ["latent mode", "multilabel count", "row frac", "primary count", "reading"],
                        [
                            [
                                r.latent_failure_mode,
                                int(r.multilabel_pair_count),
                                f"{r.endpoint_row_fraction:.3f}",
                                int(r.primary_pair_count),
                                r.diagnostic_reading,
                            ]
                            for r in top.itertuples(index=False)
                        ],
                    ),
                    "",
                ]
            )
    (out_dir / "endpoint_latent_failure_joint_view.md").write_text("\n".join(sections) + "\n", encoding="utf-8")
    return joint


def write_aligned_crosstab(multilabel_ctab: pd.DataFrame, out_dir: Path) -> None:
    if multilabel_ctab.empty:
        return

    mapped_endpoints = [e for e, _ in DIAGONAL_ENDPOINT_LATENT_MAP if e in multilabel_ctab.index]
    mapped_latents: List[str] = []
    for _, latent in DIAGONAL_ENDPOINT_LATENT_MAP:
        if latent in multilabel_ctab.columns and latent not in mapped_latents:
            mapped_latents.append(latent)

    extra_endpoints = [e for e in multilabel_ctab.index if e not in mapped_endpoints]
    extra_latents = [l for l in multilabel_ctab.columns if l not in mapped_latents]
    row_order = mapped_endpoints + extra_endpoints
    col_order = mapped_latents + extra_latents

    aligned = multilabel_ctab.reindex(index=row_order, columns=col_order, fill_value=0)
    row_norm = aligned.div(aligned.sum(axis=1).replace(0, np.nan), axis=0)
    aligned.to_csv(out_dir / "endpoint_latent_failure_aligned_crosstab.csv")
    row_norm.to_csv(out_dir / "endpoint_latent_failure_aligned_row_normalized.csv")

    diag_rows = []
    for endpoint, latent in DIAGONAL_ENDPOINT_LATENT_MAP:
        if endpoint not in aligned.index or latent not in aligned.columns:
            continue
        count = int(aligned.loc[endpoint, latent])
        frac = float(row_norm.loc[endpoint, latent]) if pd.notna(row_norm.loc[endpoint, latent]) else float("nan")
        row = aligned.loc[endpoint].sort_values(ascending=False)
        rank = int(list(row.index).index(latent) + 1) if latent in row.index else -1
        top_latent = str(row.index[0]) if len(row) else ""
        top_count = int(row.iloc[0]) if len(row) else 0
        diag_rows.append(
            {
                "endpoint_failure_mode": endpoint,
                "diagonal_latent_mode": latent,
                "diagonal_count": count,
                "diagonal_row_fraction": frac,
                "diagonal_rank_within_endpoint": rank,
                "top_latent_mode": top_latent,
                "top_latent_count": top_count,
            }
        )
    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(out_dir / "endpoint_latent_failure_aligned_diagonal_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 7))
    data = row_norm.fillna(0)
    im = ax.imshow(data.values, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(data.columns)))
    ax.set_xticklabels(data.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(data.index)))
    ax.set_yticklabels(data.index, fontsize=8)
    ax.set_title("Endpoint x latent failure, conceptually aligned diagonal")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)

    for endpoint, latent in DIAGONAL_ENDPOINT_LATENT_MAP:
        if endpoint in data.index and latent in data.columns:
            y = list(data.index).index(endpoint)
            x = list(data.columns).index(latent)
            rect = plt.Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, edgecolor="white", linewidth=1.8)
            ax.add_patch(rect)
            ax.text(x, y, "*", ha="center", va="center", color="white", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "endpoint_latent_failure_aligned_heatmap.png", dpi=220)
    plt.close(fig)

    lines = [
        "# Endpoint x Latent Failure Aligned View",
        "",
        "Rows and columns are reordered so the conceptual endpoint -> latent correspondence sits on the marked diagonal.",
        "",
        "This diagonal is a diagnostic alignment, not a claim that the diagonal cell is always the largest cell. Off-diagonal mass is informative: it means an endpoint failure is often produced by a different internal failure locus.",
        "",
        "## Diagonal Mapping",
        "",
        markdown_table(
            ["endpoint mode", "diagonal latent mode", "count", "row frac", "rank in row", "top latent mode"],
            [
                [
                    r.endpoint_failure_mode,
                    r.diagonal_latent_mode,
                    int(r.diagonal_count),
                    f"{r.diagonal_row_fraction:.3f}" if math.isfinite(float(r.diagonal_row_fraction)) else "NA",
                    int(r.diagonal_rank_within_endpoint),
                    f"{r.top_latent_mode} ({int(r.top_latent_count)})",
                ]
                for r in diag_df.itertuples(index=False)
            ],
        ),
        "",
        "Files:",
        "",
        "- `endpoint_latent_failure_aligned_crosstab.csv`: aligned multilabel counts.",
        "- `endpoint_latent_failure_aligned_row_normalized.csv`: aligned row-normalized fractions.",
        "- `endpoint_latent_failure_aligned_diagonal_metrics.csv`: diagonal count/fraction/rank summary.",
        "- `endpoint_latent_failure_aligned_heatmap.png`: row-normalized heatmap with diagonal cells marked.",
    ]
    (out_dir / "endpoint_latent_failure_aligned.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _dominant_from_labels(df: pd.DataFrame, label_col: str, modes: Sequence[str]) -> str:
    counts = _mode_distribution(df, label_col, modes)
    if not counts:
        return ""
    best = max(counts.items(), key=lambda kv: kv[1])
    return best[0] if best[1] > 0 else ""


def _dist_string(counts: Dict[str, int], denom: int) -> str:
    items = [(k, v) for k, v in counts.items() if v > 0]
    items.sort(key=lambda kv: kv[1], reverse=True)
    return ";".join(f"{k}:{v / max(1, denom):.3f}" for k, v in items)


def write_grouped_metrics(features: pd.DataFrame, assignments: pd.DataFrame, out_dir: Path, min_size: int) -> pd.DataFrame:
    df = features.merge(
        assignments[
            [
                "sample_id",
                "primary_endpoint_failure_mode",
                "all_endpoint_failure_modes",
                "primary_latent_failure_mode",
                "all_latent_failure_modes",
            ]
        ],
        on="sample_id",
        how="left",
    )
    thr = Thresholds(compute_thresholds(features))
    df["program_atypicality_group"] = np.where(df.apply(lambda r: thr.high(r, "program_atypicality"), axis=1), "high_program_atypicality", "low_or_mid_program_atypicality")
    df["residual_norm_group_two_layer"] = np.where(df.apply(lambda r: thr.high(r, "residual_norm") or thr.high(r, "delta_z_perp_norm"), axis=1), "high_residual_norm", "low_or_mid_residual_norm")
    df["residual_locality_group_two_layer"] = np.where(df.apply(lambda r: thr.low(r, "center_mass_ratio") or thr.high(r, "residual_entropy"), axis=1), "diffuse_or_offcenter_residual", "localized_or_mid_residual")
    df["correctness_group"] = np.where(pd.to_numeric(df["official_correct"], errors="coerce").eq(1), "correct", "wrong")
    df["reaction_class_bucket"] = df["reaction_class"].astype(str) + "_bucket_" + df["bond_edit_count_bucket"].astype(str)

    group_specs = [
        ("reaction_class", "reaction_class"),
        ("bond_edit_count_bucket", "bond_edit_count_bucket"),
        ("reaction_class_bond_bucket", "reaction_class_bucket"),
        ("class_3", "__class_3__"),
        ("class_6", "__class_6__"),
        ("bond_edit_count_3plus", "__bond3plus__"),
        ("correctness", "correctness_group"),
        ("program_atypicality_group", "program_atypicality_group"),
        ("residual_norm_group", "residual_norm_group_two_layer"),
        ("residual_locality_group", "residual_locality_group_two_layer"),
    ]

    rows: List[Dict[str, Any]] = []
    for group_type, col in group_specs:
        if col == "__class_3__":
            groups = [("class_3", df[pd.to_numeric(df["reaction_class"], errors="coerce").eq(3)])]
        elif col == "__class_6__":
            groups = [("class_6", df[pd.to_numeric(df["reaction_class"], errors="coerce").eq(6)])]
        elif col == "__bond3plus__":
            groups = [("bond_edit_count_3plus", df[df["bond_edit_count_bucket"].astype(str).eq("3+")])]
        else:
            groups = list(df.groupby(col, dropna=False))
        for group_value, sub in groups:
            if len(sub) < min_size:
                continue
            wrong = sub[pd.to_numeric(sub["official_correct"], errors="coerce").eq(0)]
            endpoint_counts = _mode_distribution(wrong, "all_endpoint_failure_modes", sorted(set(_split_labels(";".join(wrong["all_endpoint_failure_modes"].fillna("").astype(str))))))
            latent_counts = _mode_distribution(wrong, "all_latent_failure_modes", LATENT_MODES)
            pair_counts: Dict[str, int] = {}
            for _, r in wrong.iterrows():
                endpoints = _split_labels(r.get("all_endpoint_failure_modes")) or [r.get("primary_endpoint_failure_mode", "")]
                latents = _split_labels(r.get("all_latent_failure_modes")) or [r.get("primary_latent_failure_mode", "")]
                for e in endpoints:
                    for l in latents:
                        if e and l:
                            pair_counts[f"{e}+{l}"] = pair_counts.get(f"{e}+{l}", 0) + 1
            rows.append(
                {
                    "group_type": group_type,
                    "group_value": group_value,
                    "group_size": len(sub),
                    "accuracy": float(pd.to_numeric(sub["official_correct"], errors="coerce").mean()),
                    "wrong_count": len(wrong),
                    "dominant_endpoint_failure": _dominant_from_labels(wrong, "all_endpoint_failure_modes", list(endpoint_counts.keys())),
                    "dominant_latent_failure": _dominant_from_labels(wrong, "all_latent_failure_modes", LATENT_MODES),
                    "endpoint_mode_distribution": _dist_string(endpoint_counts, len(wrong)),
                    "latent_mode_distribution": _dist_string(latent_counts, len(wrong)),
                    "endpoint_latent_pair_distribution": _dist_string(pair_counts, len(wrong)),
                }
            )

    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "two_layer_grouped_metrics.csv", index=False)

    focus = out[
        out["group_value"].astype(str).isin(["class_3", "class_6", "bond_edit_count_3plus", "3", "6", "3+"])
        | out["group_type"].isin(["program_atypicality_group", "residual_norm_group", "residual_locality_group"])
    ].copy()
    lines = [
        "# Two-Layer Grouped Summary",
        "",
        f"- Group rows with at least {min_size} samples: {len(out)}.",
        "- Distributions are computed on wrong samples and are multilabel.",
        "",
        "## Focus Groups",
        "",
    ]
    if focus.empty:
        lines.append("No focus groups met the minimum size.")
    else:
        lines.append(
            markdown_table(
                ["group type", "group", "n", "acc", "dominant endpoint", "dominant latent"],
                [
                    [r.group_type, r.group_value, int(r.group_size), f"{r.accuracy:.3f}", r.dominant_endpoint_failure, r.dominant_latent_failure]
                    for r in focus.head(25).itertuples(index=False)
                ],
            )
        )
    (out_dir / "two_layer_grouped_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def write_correct_high_risk(correct_risk: pd.DataFrame, out_dir: Path) -> None:
    correct_risk.to_csv(out_dir / "correct_high_risk_latent_signatures.csv", index=False)
    rows = []
    denom = max(1, len(correct_risk))
    for label in CORRECT_RISK_LABELS:
        count = int(correct_risk["correct_high_risk_labels"].fillna("").apply(lambda x: label in _split_labels(x)).sum()) if not correct_risk.empty else 0
        rows.append([label, count, f"{count / denom:.3f}"])
    candidates = int(correct_risk["manual_review_candidate"].sum()) if "manual_review_candidate" in correct_risk.columns else 0
    lines = [
        "# Correct High-Risk Latent Signatures",
        "",
        f"- Correct samples analyzed: {len(correct_risk)}.",
        f"- Manual-review candidates by rule: {candidates}.",
        "",
        markdown_table(["warning label", "count", "fraction correct"], rows),
        "",
        "These labels are warnings on officially correct predictions. They are useful for manual review examples, not failure claims.",
    ]
    (out_dir / "correct_high_risk_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _figure_lookup(args: argparse.Namespace) -> Dict[int, List[str]]:
    files = [
        args.mechanism_dir / "mechanism_card_v2_manifest.csv",
        args.node_dir / "residual_mechanism_card_manifest.csv",
        args.reconstruction_dir / "reconstruction_card_manifest.csv",
        args.dosage_dir / "dosage_example_manifest.csv",
        args.failure_dir / "failure_mode_example_manifest.csv",
    ]
    lookup: Dict[int, List[str]] = {}
    for path in files:
        df = _read_csv(path)
        if df.empty or "sample_id" not in df.columns:
            continue
        fig_col = "figure_path" if "figure_path" in df.columns else "source_figure_path" if "source_figure_path" in df.columns else ""
        if not fig_col:
            continue
        for _, row in df.iterrows():
            sid = int(row["sample_id"])
            fig = _relative(row.get(fig_col))
            if fig:
                lookup.setdefault(sid, [])
                if fig not in lookup[sid]:
                    lookup[sid].append(fig)
    return lookup


def write_examples(features: pd.DataFrame, assignments: pd.DataFrame, correct_risk: pd.DataFrame, args: argparse.Namespace, out_dir: Path) -> None:
    merged = assignments.merge(features, on="sample_id", how="left", suffixes=("", "_feature"))
    lookup = _figure_lookup(args)
    target_pairs = [
        ("competing_edge_failure", "residual_misdirection"),
        ("center_mislocalization", "residual_mislocalization"),
        ("program_level_failure", "program_atypicality"),
        ("refinement_level_failure", "residual_insufficiency"),
        ("nonresponsive", "latent_nonresponsive"),
        ("under_refinement", "residual_insufficiency"),
    ]
    rows: List[Dict[str, Any]] = []
    used: set[int] = set()
    for endpoint, latent in target_pairs:
        pair_mask = merged["all_endpoint_failure_modes"].fillna("").apply(lambda x: endpoint in _split_labels(x)) & merged["all_latent_failure_modes"].fillna("").apply(lambda x: latent in _split_labels(x))
        primary_mask = merged["primary_endpoint_failure_mode"].eq(endpoint) & merged["primary_latent_failure_mode"].eq(latent)
        sub = pd.concat([merged[primary_mask], merged[pair_mask & ~primary_mask]], axis=0).drop_duplicates("sample_id", keep="first")
        if sub.empty:
            continue
        sub["example_score"] = (
            pd.to_numeric(sub.get("latent_assignment_evidence_count", 0), errors="coerce").fillna(0)
            + pd.to_numeric(sub.get("assignment_evidence_count", 0), errors="coerce").fillna(0)
        )
        picked = 0
        for _, row in sub.sort_values(["example_score", "sample_id"], ascending=[False, True]).iterrows():
            sid = int(row["sample_id"])
            if sid in used:
                continue
            used.add(sid)
            rows.append(
                {
                    "sample_id": sid,
                    "example_label": f"{endpoint}+{latent}",
                    "pair_endpoint_mode": endpoint,
                    "pair_latent_mode": latent,
                    "endpoint_primary_mode": row.get("primary_endpoint_failure_mode"),
                    "latent_primary_mode": row.get("primary_latent_failure_mode"),
                    "key_metrics": (
                        f"S0 edit={_fmt(row.get('s0_edit_pair_f1'))}; Smid edit={_fmt(row.get('smid_edit_pair_f1'))}; "
                        f"S1 edit={_fmt(row.get('s1_edit_pair_f1'))}; center_mass={_fmt(row.get('center_mass_ratio'))}; "
                        f"wrong_cross={_fmt(row.get('wrong_edge_crossing_proxy'))}; program_atyp={_fmt(row.get('program_atypicality'))}; "
                        f"best_alpha={_fmt(row.get('best_alpha'))}; response={row.get('response_type', 'NA')}"
                    ),
                    "short_interpretation": f"{_mode_text(latent)} This is a model-side diagnostic, not a human mechanism label.",
                    "available_figure_paths": ";".join(lookup.get(sid, [])),
                }
            )
            picked += 1
            if picked >= 3:
                break

    for label in ["correct_but_program_atypical", "correct_but_high_residual_demand"]:
        sub = correct_risk[correct_risk["correct_high_risk_labels"].fillna("").apply(lambda x: label in _split_labels(x))].head(3)
        for _, row in sub.iterrows():
            sid = int(row["sample_id"])
            if sid in used:
                continue
            used.add(sid)
            rows.append(
                {
                    "sample_id": sid,
                    "example_label": label,
                    "pair_endpoint_mode": "",
                    "pair_latent_mode": label,
                    "endpoint_primary_mode": "",
                    "latent_primary_mode": label,
                    "key_metrics": f"program_atyp={_fmt(row.get('program_atypicality'))}; center_mass={_fmt(row.get('center_mass_ratio'))}; residual_norm={_fmt(row.get('residual_norm'))}; margin={_fmt(row.get('s1_edit_score_margin'))}; best_alpha={_fmt(row.get('best_alpha'))}",
                    "short_interpretation": "Officially correct sample with high-risk latent warning; use as manual review example, not a failure claim.",
                    "available_figure_paths": ";".join(lookup.get(sid, [])),
                }
            )

    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_dir / "two_layer_failure_examples_manifest.csv", index=False)
    lines = ["# Two-Layer Failure Examples", "", "Representative examples are selected from existing manifests and no figures are redrawn.", ""]
    if manifest.empty:
        lines.append("No requested endpoint-latent example pairs were found.")
    else:
        lines.append(
            markdown_table(
                ["sample", "label", "pair endpoint", "pair latent", "primary endpoint", "primary latent", "figures"],
                manifest[
                    [
                        "sample_id",
                        "example_label",
                        "pair_endpoint_mode",
                        "pair_latent_mode",
                        "endpoint_primary_mode",
                        "latent_primary_mode",
                        "available_figure_paths",
                    ]
                ]
                .head(40)
                .values.tolist(),
            )
        )
    (out_dir / "two_layer_failure_examples_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_distribution(assignments: pd.DataFrame, out_dir: Path) -> None:
    wrong = assignments[pd.to_numeric(assignments["official_correct"], errors="coerce").eq(0)]
    counts = _mode_distribution(wrong, "all_latent_failure_modes", LATENT_MODES)
    labels = [k for k, v in counts.items() if v > 0]
    values = [counts[k] / max(1, len(wrong)) for k in labels]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(labels, values, color="#3b6f8f")
    ax.set_ylabel("fraction of wrong samples")
    ax.set_title("Latent failure mode distribution")
    ax.tick_params(axis="x", labelrotation=45)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    fig.tight_layout()
    fig.savefig(out_dir / "latent_failure_distribution.png", dpi=220)
    plt.close(fig)


def _stacked_by(assignments: pd.DataFrame, group_col: str, out_path: Path, title: str) -> None:
    wrong = assignments[pd.to_numeric(assignments["official_correct"], errors="coerce").eq(0)].copy()
    groups = list(wrong[group_col].dropna().astype(str).unique())
    groups = sorted(groups, key=lambda x: (len(x), x))
    data = []
    for g in groups:
        sub = wrong[wrong[group_col].astype(str).eq(g)]
        counts = _mode_distribution(sub, "all_latent_failure_modes", LATENT_MODES)
        denom = max(1, len(sub))
        data.append([counts[m] / denom for m in LATENT_MODES])
    fig, ax = plt.subplots(figsize=(11, 6))
    bottom = np.zeros(len(groups))
    colors = plt.cm.tab20(np.linspace(0, 1, len(LATENT_MODES)))
    arr = np.array(data) if data else np.zeros((0, len(LATENT_MODES)))
    for i, mode in enumerate(LATENT_MODES):
        vals = arr[:, i] if len(groups) else []
        ax.bar(groups, vals, bottom=bottom, label=mode, color=colors[i])
        bottom = bottom + vals
    ax.set_ylabel("multilabel fraction among wrong samples")
    ax.set_title(title)
    ax.tick_params(axis="x", labelrotation=45)
    ax.legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _box_by_mode(features: pd.DataFrame, assignments: pd.DataFrame, metric: str, out_path: Path, title: str) -> None:
    merged = assignments.merge(features[["sample_id", metric]], on="sample_id", how="left")
    wrong = merged[pd.to_numeric(merged["official_correct"], errors="coerce").eq(0)].copy()
    labels = []
    values = []
    for mode in LATENT_MODES:
        sub = wrong[wrong["all_latent_failure_modes"].fillna("").apply(lambda x: mode in _split_labels(x))]
        vals = _finite_series(sub[metric]) if metric in sub.columns else pd.Series(dtype=float)
        if len(vals) >= 3:
            labels.append(mode)
            values.append(vals.values)
    fig, ax = plt.subplots(figsize=(10, 5))
    if values:
        ax.boxplot(values, labels=labels, showfliers=False)
        ax.tick_params(axis="x", labelrotation=45)
        for tick in ax.get_xticklabels():
            tick.set_ha("right")
        ax.set_ylabel(metric)
    else:
        ax.text(0.5, 0.5, f"No available values for {metric}", ha="center", va="center")
        ax.axis("off")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _dosage_by_mode(features: pd.DataFrame, assignments: pd.DataFrame, out_path: Path) -> None:
    merged = assignments.merge(features[["sample_id", "response_type"]], on="sample_id", how="left")
    wrong = merged[pd.to_numeric(merged["official_correct"], errors="coerce").eq(0)].copy()
    response_types = [x for x in wrong["response_type"].dropna().astype(str).unique()]
    response_types = sorted(response_types)
    rows = []
    modes = []
    for mode in LATENT_MODES:
        sub = wrong[wrong["all_latent_failure_modes"].fillna("").apply(lambda x: mode in _split_labels(x))]
        if len(sub) < 3:
            continue
        counts = sub["response_type"].astype(str).value_counts()
        rows.append([counts.get(r, 0) / len(sub) for r in response_types])
        modes.append(mode)
    fig, ax = plt.subplots(figsize=(10, 5))
    if rows and response_types:
        arr = np.array(rows)
        bottom = np.zeros(len(modes))
        colors = plt.cm.Set2(np.linspace(0, 1, len(response_types)))
        for i, resp in enumerate(response_types):
            vals = arr[:, i]
            ax.bar(modes, vals, bottom=bottom, label=resp, color=colors[i])
            bottom += vals
        ax.tick_params(axis="x", labelrotation=45)
        for tick in ax.get_xticklabels():
            tick.set_ha("right")
        ax.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
        ax.set_ylabel("response-type fraction")
    else:
        ax.text(0.5, 0.5, "No dosage response values", ha="center", va="center")
        ax.axis("off")
    ax.set_title("Dosage response by latent mode")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def write_plots(features: pd.DataFrame, assignments: pd.DataFrame, out_dir: Path) -> None:
    _plot_distribution(assignments, out_dir)
    _stacked_by(assignments, "reaction_class", out_dir / "latent_failure_by_reaction_class.png", "Latent failure by reaction class")
    _stacked_by(assignments, "bond_edit_count_bucket", out_dir / "latent_failure_by_bond_bucket.png", "Latent failure by bond-edit bucket")
    _box_by_mode(features, assignments, "program_atypicality", out_dir / "program_atypicality_by_latent_mode.png", "Program atypicality by latent mode")
    _box_by_mode(features, assignments, "center_mass_ratio", out_dir / "residual_center_mass_by_latent_mode.png", "Residual center mass by latent mode")
    _dosage_by_mode(features, assignments, out_dir / "dosage_response_by_latent_mode.png")
    lines = [
        "# Two-Layer Failure Plot Summary",
        "",
        "- `latent_failure_distribution.png`: wrong-sample multilabel latent mode fractions.",
        "- `endpoint_latent_failure_heatmap.png`: endpoint x latent row-normalized crosstab.",
        "- `endpoint_latent_failure_aligned_heatmap.png`: same crosstab reordered so conceptual endpoint-latent pairs sit on the marked diagonal.",
        "- `latent_failure_by_reaction_class.png`: reaction class stacked multilabel fractions.",
        "- `latent_failure_by_bond_bucket.png`: bond-edit bucket stacked multilabel fractions.",
        "- `program_atypicality_by_latent_mode.png`: program atypicality distribution by latent mode.",
        "- `residual_center_mass_by_latent_mode.png`: residual center-mass distribution by latent mode.",
        "- `dosage_response_by_latent_mode.png`: dosage response-type composition by latent mode.",
    ]
    (out_dir / "two_layer_failure_plot_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_final_note(assignments: pd.DataFrame, grouped: pd.DataFrame, ctab: pd.DataFrame, out_dir: Path) -> None:
    wrong = assignments[pd.to_numeric(assignments["official_correct"], errors="coerce").eq(0)]
    primary = wrong["primary_latent_failure_mode"].value_counts()
    top_latent = "; ".join(f"{k} ({int(v)})" for k, v in primary.head(5).items())
    coverage = wrong["latent_assignment_confidence"].value_counts(normalize=True)
    high_med = float(coverage.get("high", 0.0) + coverage.get("medium", 0.0))
    conclusion = "Moderate"
    if high_med > 0.80 and not ctab.empty and ctab.values.sum() > 0:
        conclusion = "Strong"
    elif high_med < 0.40:
        conclusion = "Weak"

    focus_rows = []
    for label in ["class_3", "class_6", "bond_edit_count_3plus", "3", "6", "3+"]:
        sub = grouped[grouped["group_value"].astype(str).eq(label)] if not grouped.empty else pd.DataFrame()
        for r in sub.head(1).itertuples(index=False):
            focus_rows.append([r.group_type, r.group_value, int(r.group_size), f"{r.accuracy:.3f}", r.dominant_endpoint_failure, r.dominant_latent_failure])

    correspondence = "yes" if not ctab.empty and ctab.values.sum() > 0 else "limited"
    lines = [
        "# Two-Layer Failure Mode Taxonomy Final Note",
        "",
        f"Conclusion strength: **{conclusion}**.",
        "",
        "1. Feasibility: The two-layer taxonomy is feasible as a model-side proxy audit. It assigns endpoint failures from the existing output-side taxonomy and latent failures from S0/Smid/S1 trajectory, program, residual localization, reconstruction, dosage, and gradient proxies.",
        f"2. Endpoint-latent correspondence: {correspondence}. The crosstab and joint view give a concrete map from output-side failure labels to transformation-side labels; it should be interpreted as diagnostic association, not chemistry causality.",
        f"3. Most common latent modes: {top_latent or 'none'}.",
        "4. Reaction class and bond-bucket differences are summarized in `two_layer_grouped_metrics.csv`; focus groups are shown below when large enough.",
        "5. Chemist-facing modes: residual_mislocalization, residual_misdirection, residual_insufficiency, latent_nonresponsive, and decoder_realization_failure are the most interpretable because they can be tied to centers, competing edges, dosage cards, or reconstruction cards.",
        "6. This supports the claim: the audit records not only whether the model is wrong, but how it is wrong at the endpoint and where the internal S0 -> Smid -> S1 transformation appears to fail.",
        "",
        "## Focus Group Snapshot",
        "",
    ]
    if focus_rows:
        lines.append(markdown_table(["group type", "group", "n", "acc", "dominant endpoint", "dominant latent"], focus_rows))
    else:
        lines.append("No focus group snapshot met the minimum-size filter.")
    lines.extend(
        [
            "",
            "## Caveats",
            "",
            "- Rules are proxy-based automatic diagnostics, not human chemistry labels.",
            "- Assignments are multilabel and overlapping by design.",
            "- Some features, especially S0-specific neighborhood readout and per-sample gradient fields, may be unavailable for subsets.",
            "- Latent failure mode means model-side transformation diagnosis, not real chemical causal mechanism.",
            "- Representative samples should be manually reviewed before using the labels as paper examples.",
        ]
    )
    (out_dir / "two_layer_failure_mode_taxonomy_final_note.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    features, manifest = build_inputs(args)
    thresholds = compute_thresholds(features)
    assignments, correct_risk = assign_latent_modes(features, thresholds)

    write_input_outputs(features, manifest, thresholds, out_dir)
    write_rulebook(out_dir)
    assignments.to_csv(out_dir / "two_layer_failure_assignments.csv", index=False)
    assignments.to_csv(out_dir / "latent_failure_assignments.csv", index=False)
    write_assignment_summary(assignments, correct_risk, out_dir)
    ctab = write_crosstab(assignments, out_dir)
    write_joint_views(assignments, ctab, out_dir)
    write_aligned_crosstab(ctab, out_dir)
    grouped = write_grouped_metrics(features, assignments, out_dir, args.group_min_size)
    write_correct_high_risk(correct_risk, out_dir)
    write_examples(features, assignments, correct_risk, args, out_dir)
    write_plots(features, assignments, out_dir)
    write_final_note(assignments, grouped, ctab, out_dir)
    print(f"Saved two-layer failure mode taxonomy to {out_dir}")


if __name__ == "__main__":
    main()
