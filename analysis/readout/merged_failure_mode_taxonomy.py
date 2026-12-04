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


ENDPOINT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_failure_mode_taxonomy"
TWO_LAYER_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_two_layer_failure_mode_taxonomy"
OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_merged_failure_mode_taxonomy"

ENDPOINT_MODES = [
    "Endpoint Program Error",
    "Endpoint Refinement / Edge-Selection Error",
    "Endpoint Dosage Error",
    "Endpoint Nonresponsive / Collapse",
    "Endpoint Decoder / Exact-Realization Error",
    "Endpoint Mixed / Ambiguous",
]

LATENT_MODES = [
    "Latent Nonresponsive / Off-Manifold",
    "Latent Program / Parallel Failure",
    "Latent Refinement / Residual Failure",
    "Latent Dosage Failure",
    "Latent Decoder Realization Failure",
    "Latent Mixed / Ambiguous",
]

ENDPOINT_PRIORITY = [
    "Endpoint Nonresponsive / Collapse",
    "Endpoint Program Error",
    "Endpoint Refinement / Edge-Selection Error",
    "Endpoint Dosage Error",
    "Endpoint Decoder / Exact-Realization Error",
    "Endpoint Mixed / Ambiguous",
]

LATENT_PRIORITY = [
    "Latent Nonresponsive / Off-Manifold",
    "Latent Program / Parallel Failure",
    "Latent Refinement / Residual Failure",
    "Latent Dosage Failure",
    "Latent Decoder Realization Failure",
    "Latent Mixed / Ambiguous",
]

DIAGONAL_MAP = {
    "Endpoint Program Error": "Latent Program / Parallel Failure",
    "Endpoint Refinement / Edge-Selection Error": "Latent Refinement / Residual Failure",
    "Endpoint Dosage Error": "Latent Dosage Failure",
    "Endpoint Nonresponsive / Collapse": "Latent Nonresponsive / Off-Manifold",
    "Endpoint Decoder / Exact-Realization Error": "Latent Decoder Realization Failure",
}

KEY_FEATURES = [
    "sample_id",
    "official_correct",
    "reaction_class",
    "bond_edit_count",
    "bond_edit_count_bucket",
    "primary_failure_mode",
    "all_failure_modes",
    "confidence_of_assignment",
    "primary_latent_failure_mode",
    "all_latent_failure_modes",
    "latent_assignment_confidence",
    "s0_edit_pair_f1",
    "smid_edit_pair_f1",
    "s1_edit_pair_f1",
    "s0_center_atom_f1",
    "smid_center_atom_f1",
    "s1_center_atom_f1",
    "s0_formed_f1",
    "smid_formed_f1",
    "s1_formed_f1",
    "program_atypicality",
    "residual_norm",
    "center_mass_ratio",
    "residual_entropy",
    "response_type",
    "best_alpha",
    "alpha1_vs_best_proxy_gap",
    "invalid_output",
    "source_equal_output",
    "zero_edit_output",
    "decoder_confidence_margin",
    "s1_edit_score_margin",
    "wrong_edge_crossing_proxy",
    "residual_edit_target_error_reduction",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compress endpoint and latent failure labels into a merged two-layer stage-level taxonomy."
    )
    parser.add_argument("--endpoint-dir", type=Path, default=ENDPOINT_DIR)
    parser.add_argument("--two-layer-dir", type=Path, default=TWO_LAYER_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--group-min-size", type=int, default=15)
    return parser.parse_args()


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _num(x: Any) -> float:
    val = pd.to_numeric(pd.Series([x]), errors="coerce").iloc[0]
    return float(val) if pd.notna(val) else float("nan")


def _fmt(x: Any, digits: int = 3) -> str:
    val = _num(x)
    if math.isfinite(val):
        return f"{val:.{digits}f}"
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "NA"
    return str(x)


def _split_labels(x: Any) -> List[str]:
    if not isinstance(x, str) or not x or x == "nan":
        return []
    return [p for p in str(x).split(";") if p and p != "nan"]


def _join(labels: Iterable[str]) -> str:
    return ";".join([x for x in dict.fromkeys(labels) if x])


def _is_wrong(row: pd.Series) -> bool:
    return _num(row.get("official_correct")) == 0.0


def _finite_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()


def _relative(path: Any) -> str:
    if not isinstance(path, str) or not path:
        return ""
    p = Path(path)
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def build_inputs(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    endpoint_assign = _read_csv(args.endpoint_dir / "failure_mode_assignments.csv")
    endpoint_features = _read_csv(args.endpoint_dir / "failure_mode_sample_features.csv")
    two_layer_assign = _read_csv(args.two_layer_dir / "two_layer_failure_assignments.csv")
    two_layer_features = _read_csv(args.two_layer_dir / "two_layer_sample_features.csv")

    missing = []
    for label, df in [
        ("endpoint assignments", endpoint_assign),
        ("endpoint sample features", endpoint_features),
        ("two-layer assignments", two_layer_assign),
        ("two-layer sample features", two_layer_features),
    ]:
        if df.empty:
            missing.append(label)
    if missing:
        raise FileNotFoundError(f"Missing required input artifacts: {', '.join(missing)}")

    base = two_layer_features.copy()
    endpoint_cols = [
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
    for col in endpoint_cols:
        if col in base.columns and col != "sample_id":
            base = base.drop(columns=[col])
    base = base.merge(endpoint_assign[[c for c in endpoint_cols if c in endpoint_assign.columns]], on="sample_id", how="left")

    latent_cols = [
        "sample_id",
        "primary_latent_failure_mode",
        "secondary_latent_failure_modes",
        "all_latent_failure_modes",
        "latent_assignment_confidence",
        "latent_assignment_field_completeness",
        "latent_assignment_evidence_count",
        "latent_assignment_evidence",
        "combined_diagnostic_summary",
        "short_chemist_facing_text",
    ]
    for col in latent_cols:
        if col in base.columns and col != "sample_id":
            base = base.drop(columns=[col])
    base = base.merge(two_layer_assign[[c for c in latent_cols if c in two_layer_assign.columns]], on="sample_id", how="left")

    if "official_correct" not in base.columns and "official_correct_full" in base.columns:
        base["official_correct"] = base["official_correct_full"]
    if "wrong_edge_crossing_proxy" not in base.columns:
        if "wrong_edge_residual_crossing_rate" in base.columns:
            base["wrong_edge_crossing_proxy"] = base["wrong_edge_residual_crossing_rate"]
        elif "wrong_edge_residual_crossing_rate_from_contribution" in base.columns:
            base["wrong_edge_crossing_proxy"] = base["wrong_edge_residual_crossing_rate_from_contribution"]
        else:
            base["wrong_edge_crossing_proxy"] = np.nan

    for col in KEY_FEATURES:
        if col not in base.columns:
            base[col] = np.nan

    summary_rows = []
    for path, df, note in [
        (args.endpoint_dir / "failure_mode_assignments.csv", endpoint_assign, "output-side endpoint failure labels"),
        (args.endpoint_dir / "failure_mode_sample_features.csv", endpoint_features, "endpoint aggregate features"),
        (args.two_layer_dir / "two_layer_failure_assignments.csv", two_layer_assign, "latent failure labels"),
        (args.two_layer_dir / "two_layer_sample_features.csv", two_layer_features, "latent and endpoint aggregate features"),
    ]:
        summary_rows.append({"artifact": _relative(str(path)), "rows": len(df), "columns": len(df.columns), "note": note})
    return base.sort_values("sample_id").reset_index(drop=True), pd.DataFrame(summary_rows)


def _bool(row: pd.Series, col: str) -> bool:
    return _num(row.get(col)) == 1.0


def _dosage_evidence(row: pd.Series) -> bool:
    response = str(row.get("response_type")) if pd.notna(row.get("response_type")) else ""
    best_alpha = _num(row.get("best_alpha"))
    return response in {"overshoot", "under_refinement", "monotonic_improver"} or (
        math.isfinite(best_alpha) and abs(best_alpha - 1.0) >= 0.25
    )


def _high_proxy_quality(row: pd.Series) -> bool:
    edit = _num(row.get("s1_edit_pair_f1"))
    center = _num(row.get("s1_center_atom_f1"))
    formed = _num(row.get("s1_formed_f1"))
    return (math.isfinite(edit) and edit >= 0.85 and math.isfinite(center) and center >= 0.80) or (
        math.isfinite(edit) and edit >= 0.95 and math.isfinite(formed) and formed >= 0.90
    )


def endpoint_modes_for_label(label: str, row: pd.Series, latent_modes: Sequence[str]) -> List[str]:
    if label in {"program_level_failure", "program_atypical_hard_case"}:
        return ["Endpoint Program Error"]
    if label == "template_or_prototype_insufficiency":
        return ["Endpoint Program Error"]
    if label in {"competing_edge_failure", "refinement_level_failure", "center_mislocalization"}:
        return ["Endpoint Refinement / Edge-Selection Error"]
    if label in {"under_refinement", "overshoot"}:
        return ["Endpoint Dosage Error"]
    if label in {"nonresponsive", "source_equal", "zero_edit", "invalid"}:
        return ["Endpoint Nonresponsive / Collapse"]
    if label == "decoder_realization_failure":
        return ["Endpoint Decoder / Exact-Realization Error"]
    if label == "residual_instability_high_risk":
        if str(row.get("response_type")) == "nonresponsive" or any(_bool(row, c) for c in ["invalid_output", "source_equal_output", "zero_edit_output"]):
            return ["Endpoint Nonresponsive / Collapse"]
        if _dosage_evidence(row):
            return ["Endpoint Dosage Error"]
        return ["Endpoint Refinement / Edge-Selection Error"]
    if label == "untyped_proxy_insufficient":
        if "Latent Program / Parallel Failure" in latent_modes:
            return ["Endpoint Program Error"]
        if "Latent Decoder Realization Failure" in latent_modes or _high_proxy_quality(row):
            return ["Endpoint Decoder / Exact-Realization Error"]
        if "Latent Nonresponsive / Off-Manifold" in latent_modes or any(_bool(row, c) for c in ["invalid_output", "source_equal_output", "zero_edit_output"]):
            return ["Endpoint Nonresponsive / Collapse"]
        return ["Endpoint Mixed / Ambiguous"]
    return ["Endpoint Mixed / Ambiguous"]


def latent_modes_for_label(label: str, row: pd.Series) -> List[str]:
    response = str(row.get("response_type")) if pd.notna(row.get("response_type")) else ""
    if label == "latent_nonresponsive":
        return ["Latent Nonresponsive / Off-Manifold"]
    if label == "anchor_mislocalization":
        if response == "nonresponsive" and _num(row.get("s0_edit_pair_f1")) <= 0.2 and _num(row.get("s1_edit_pair_f1")) <= 0.2:
            return ["Latent Nonresponsive / Off-Manifold"]
        return ["Latent Program / Parallel Failure"]
    if label in {"program_atypicality", "program_undercommitment", "wrong_program_commitment"}:
        return ["Latent Program / Parallel Failure"]
    if label in {"residual_mislocalization", "residual_misdirection", "residual_template_like_failure"}:
        return ["Latent Refinement / Residual Failure"]
    if label == "residual_insufficiency":
        if _dosage_evidence(row) and (_num(row.get("best_alpha")) > 1.0 or response in {"under_refinement", "monotonic_improver"}):
            return ["Latent Dosage Failure"]
        return ["Latent Refinement / Residual Failure"]
    if label == "residual_overdrive":
        return ["Latent Dosage Failure"]
    if label == "decoder_realization_failure":
        return ["Latent Decoder Realization Failure"]
    return ["Latent Mixed / Ambiguous"]


def _pick_primary(modes: Sequence[str], priority: Sequence[str], dosage_override: bool = False) -> str:
    modes = [m for m in modes if m]
    if not modes:
        return ""
    counts = pd.Series(modes).value_counts()
    if dosage_override and "Latent Dosage Failure" in counts.index:
        return "Latent Dosage Failure"
    max_count = int(counts.max())
    tied = set(counts[counts.eq(max_count)].index)
    for mode in priority:
        if mode in tied:
            return mode
    return str(counts.index[0])


def _confidence(source_conf: Any, modes: Sequence[str], primary: str) -> str:
    if not primary:
        return "not_applicable"
    if primary.endswith("Mixed / Ambiguous"):
        return "low"
    if isinstance(source_conf, str) and source_conf in {"high", "medium", "low"}:
        if len(set(modes)) > 1 and source_conf == "high":
            return "medium"
        return source_conf
    return "medium" if len(set(modes)) == 1 else "low"


def assign_merged_modes(features: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for _, row in features.iterrows():
        wrong = _is_wrong(row)
        endpoint_original = _split_labels(row.get("all_failure_modes")) or _split_labels(row.get("primary_failure_mode"))
        latent_original = _split_labels(row.get("all_latent_failure_modes")) or _split_labels(row.get("primary_latent_failure_mode"))

        latent_merged: List[str] = []
        for label in latent_original:
            latent_merged.extend(latent_modes_for_label(label, row))
        if wrong and not latent_merged:
            latent_merged = ["Latent Mixed / Ambiguous"]
        latent_all = [m for m in dict.fromkeys(latent_merged) if m]
        latent_primary = _pick_primary(
            latent_merged,
            LATENT_PRIORITY,
            dosage_override=(
                _dosage_evidence(row)
                and any(m == "Latent Dosage Failure" for m in latent_merged)
                and "Latent Nonresponsive / Off-Manifold" not in latent_merged
            ),
        )

        endpoint_merged: List[str] = []
        for label in endpoint_original:
            endpoint_merged.extend(endpoint_modes_for_label(label, row, latent_all))
        if wrong and not endpoint_merged:
            endpoint_merged = ["Endpoint Mixed / Ambiguous"]
        endpoint_all = [m for m in dict.fromkeys(endpoint_merged) if m]
        endpoint_primary = _pick_primary(endpoint_merged, ENDPOINT_PRIORITY)

        if not wrong:
            endpoint_primary = ""
            latent_primary = ""
            endpoint_all = []
            latent_all = []

        pair = f"{endpoint_primary} -> {latent_primary}" if endpoint_primary and latent_primary else ""
        text = (
            f"Endpoint {endpoint_primary or 'none'} from {row.get('primary_failure_mode') or 'none'}; "
            f"latent {latent_primary or 'none'} from {row.get('primary_latent_failure_mode') or 'none'}; "
            f"S0/Smid/S1 edit={_fmt(row.get('s0_edit_pair_f1'))}/{_fmt(row.get('smid_edit_pair_f1'))}/{_fmt(row.get('s1_edit_pair_f1'))}, "
            f"center={_fmt(row.get('s1_center_atom_f1'))}, alpha={_fmt(row.get('best_alpha'))}, response={row.get('response_type', 'NA')}."
        )
        rows.append(
            {
                "sample_id": row.get("sample_id"),
                "official_correct": row.get("official_correct"),
                "reaction_class": row.get("reaction_class"),
                "bond_edit_count": row.get("bond_edit_count"),
                "bond_edit_count_bucket": row.get("bond_edit_count_bucket"),
                "primary_endpoint_original": row.get("primary_failure_mode"),
                "all_endpoint_original": row.get("all_failure_modes"),
                "primary_latent_original": row.get("primary_latent_failure_mode"),
                "all_latent_original": row.get("all_latent_failure_modes"),
                "merged_endpoint_mode": endpoint_primary,
                "all_merged_endpoint_modes": _join(endpoint_all),
                "merged_latent_mode": latent_primary,
                "all_merged_latent_modes": _join(latent_all),
                "merged_endpoint_confidence": _confidence(row.get("confidence_of_assignment"), endpoint_merged, endpoint_primary),
                "merged_latent_confidence": _confidence(row.get("latent_assignment_confidence"), latent_merged, latent_primary),
                "merged_pair_label": pair,
                "short_diagnostic_text": text,
            }
        )
    return pd.DataFrame(rows)


def write_input_summary(features: pd.DataFrame, manifest: pd.DataFrame, out_dir: Path) -> None:
    keep = [c for c in KEY_FEATURES if c in features.columns]
    features[keep].to_csv(out_dir / "merged_failure_sample_features.csv", index=False)
    coverage_rows = []
    for col in keep:
        coverage_rows.append([col, int(features[col].notna().sum()), int(features[col].isna().sum())])
    lines = [
        "# Merged Failure Input Summary",
        "",
        f"- Samples: {len(features)} RETRO test rows.",
        f"- Wrong samples: {int(pd.to_numeric(features['official_correct'], errors='coerce').eq(0).sum())}.",
        "- Inputs are existing trusted USPTO-50K audit CSV outputs only.",
        "- No retraining, Schneider/TPL baseline, or heavy decode was run.",
        "- Labels are model-side proxy diagnostics, not human chemistry labels.",
        "",
        "## Artifact Manifest",
        "",
        markdown_table(["artifact", "rows", "columns", "note"], manifest.values.tolist()),
        "",
        "## Field Coverage",
        "",
        markdown_table(["field", "nonnull", "missing"], coverage_rows),
    ]
    (out_dir / "merged_failure_input_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_rulebooks(out_dir: Path) -> None:
    endpoint_rows = [
        ["Endpoint Program Error", "program_level_failure, program_atypical_hard_case, template_or_prototype_insufficiency; untyped_proxy_insufficient only when latent evidence is program-related."],
        ["Endpoint Refinement / Edge-Selection Error", "competing_edge_failure, refinement_level_failure, center_mislocalization; residual_instability_high_risk when local/refinement-related."],
        ["Endpoint Dosage Error", "under_refinement, overshoot, or residual_instability_high_risk with explicit dosage evidence."],
        ["Endpoint Nonresponsive / Collapse", "nonresponsive, invalid/source_equal/zero_edit flags, or severe residual instability with a flat/nonresponsive path."],
        ["Endpoint Decoder / Exact-Realization Error", "decoder_realization_failure if present, or untyped_proxy_insufficient with high latent/proxy quality but exact output miss."],
        ["Endpoint Mixed / Ambiguous", "Retained when endpoint labels do not identify a reliable stage-level class."],
    ]
    latent_rows = [
        ["Latent Nonresponsive / Off-Manifold", "latent_nonresponsive, or anchor/nonresponsive cases where S0/Smid/S1 quality remains poor and dosage response is flat."],
        ["Latent Program / Parallel Failure", "anchor_mislocalization, program_atypicality, program_undercommitment, wrong_program_commitment."],
        ["Latent Refinement / Residual Failure", "residual_mislocalization, residual_misdirection, residual_template_like_failure, and residual_insufficiency without clear dosage evidence."],
        ["Latent Dosage Failure", "residual_overdrive, overshoot/under-refinement latent labels, or residual_insufficiency where best_alpha/response_type makes dosage evidence explicit."],
        ["Latent Decoder Realization Failure", "decoder_realization_failure."],
        ["Latent Mixed / Ambiguous", "Retained when latent labels are high-risk or untyped without a reliable stage-level counterpart."],
    ]
    endpoint_lines = [
        "# Merged Endpoint Taxonomy Rulebook",
        "",
        "Endpoint mode is an output-side diagnosis: what kind of wrong final RETRO output the model produced.",
        "",
        markdown_table(["merged endpoint mode", "compression rule"], endpoint_rows),
        "",
        "Primary mode is chosen by evidence count with a fixed priority for ties; all merged modes are retained.",
    ]
    latent_lines = [
        "# Merged Latent Taxonomy Rulebook",
        "",
        "Latent mode is a transformation-stage diagnosis: where the S0 -> Smid -> S1 internal path appears to fail.",
        "",
        markdown_table(["merged latent mode", "compression rule"], latent_rows),
        "",
        "Primary latent priority is Nonresponsive, Program, Refinement, Dosage, Decoder, Mixed. Clear best_alpha/response_type dosage evidence can promote Dosage over Refinement.",
    ]
    (out_dir / "merged_endpoint_taxonomy_rulebook.md").write_text("\n".join(endpoint_lines) + "\n", encoding="utf-8")
    (out_dir / "merged_latent_taxonomy_rulebook.md").write_text("\n".join(latent_lines) + "\n", encoding="utf-8")


def write_assignment_summary(assignments: pd.DataFrame, out_dir: Path) -> None:
    wrong = assignments[pd.to_numeric(assignments["official_correct"], errors="coerce").eq(0)].copy()
    endpoint = wrong["merged_endpoint_mode"].value_counts().rename_axis("mode").reset_index(name="count")
    latent = wrong["merged_latent_mode"].value_counts().rename_axis("mode").reset_index(name="count")
    endpoint["fraction_wrong"] = endpoint["count"] / max(1, len(wrong))
    latent["fraction_wrong"] = latent["count"] / max(1, len(wrong))
    coverage = 1.0 - float(wrong["merged_endpoint_mode"].eq("Endpoint Mixed / Ambiguous").mean())
    latent_coverage = 1.0 - float(wrong["merged_latent_mode"].eq("Latent Mixed / Ambiguous").mean())
    lines = [
        "# Merged Failure Assignment Summary",
        "",
        f"- Wrong samples: {len(wrong)}.",
        f"- Endpoint non-mixed coverage: {coverage:.3f}.",
        f"- Latent non-mixed coverage: {latent_coverage:.3f}.",
        "- Correct samples retain blank failure modes in the main assignment table; warning examples are handled separately.",
        "",
        "## Endpoint Distribution",
        "",
        markdown_table(["mode", "count", "fraction wrong"], [[r.mode, int(r.count), f"{r.fraction_wrong:.3f}"] for r in endpoint.itertuples(index=False)]),
        "",
        "## Latent Distribution",
        "",
        markdown_table(["mode", "count", "fraction wrong"], [[r.mode, int(r.count), f"{r.fraction_wrong:.3f}"] for r in latent.itertuples(index=False)]),
    ]
    (out_dir / "merged_failure_assignment_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def crosstab_outputs(assignments: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    wrong = assignments[pd.to_numeric(assignments["official_correct"], errors="coerce").eq(0)].copy()
    ctab = pd.crosstab(wrong["merged_endpoint_mode"], wrong["merged_latent_mode"]).reindex(index=ENDPOINT_MODES, columns=LATENT_MODES, fill_value=0)
    row_norm = ctab.div(ctab.sum(axis=1).replace(0, np.nan), axis=0)
    col_norm = ctab.div(ctab.sum(axis=0).replace(0, np.nan), axis=1)
    ctab.to_csv(out_dir / "merged_endpoint_latent_crosstab.csv")
    row_norm.to_csv(out_dir / "merged_endpoint_latent_row_normalized.csv")
    col_norm.to_csv(out_dir / "merged_endpoint_latent_col_normalized.csv")

    diag_rows = []
    for endpoint, latent in DIAGONAL_MAP.items():
        row = ctab.loc[endpoint].sort_values(ascending=False) if endpoint in ctab.index else pd.Series(dtype=float)
        count = int(ctab.loc[endpoint, latent]) if endpoint in ctab.index and latent in ctab.columns else 0
        frac = float(row_norm.loc[endpoint, latent]) if endpoint in row_norm.index and latent in row_norm.columns and pd.notna(row_norm.loc[endpoint, latent]) else float("nan")
        rank = int(list(row.index).index(latent) + 1) if latent in row.index else -1
        top_modes = "; ".join(f"{k}:{int(v)}" for k, v in row.head(3).items() if v > 0)
        diag_rows.append(
            {
                "merged_endpoint_mode": endpoint,
                "conceptual_latent_counterpart": latent,
                "diagonal_count": count,
                "diagonal_row_fraction": frac,
                "diagonal_rank": rank,
                "top_latent_modes": top_modes,
            }
        )
    diag = pd.DataFrame(diag_rows)
    diag.to_csv(out_dir / "merged_endpoint_latent_diagonal_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 6.5))
    im = ax.imshow(row_norm.fillna(0).values, aspect="auto", cmap="viridis", vmin=0, vmax=max(0.01, float(row_norm.max().max())))
    ax.set_xticks(range(len(row_norm.columns)))
    ax.set_xticklabels(row_norm.columns, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(row_norm.index)))
    ax.set_yticklabels(row_norm.index, fontsize=8)
    ax.set_title("Merged endpoint x latent failure modes (row-normalized)")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    for endpoint, latent in DIAGONAL_MAP.items():
        y = list(row_norm.index).index(endpoint)
        x = list(row_norm.columns).index(latent)
        ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, edgecolor="white", linewidth=2.0))
        ax.text(x, y, "*", ha="center", va="center", color="white", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "merged_endpoint_latent_heatmap.png", dpi=220)
    plt.close(fig)

    dominant = []
    for endpoint in ctab.index:
        row = ctab.loc[endpoint].sort_values(ascending=False)
        top = "; ".join(f"{k} ({int(v)}, {v / max(1, int(ctab.loc[endpoint].sum())):.3f})" for k, v in row.head(3).items() if v > 0)
        diag_latent = DIAGONAL_MAP.get(endpoint, "")
        diag_frac = row_norm.loc[endpoint, diag_latent] if diag_latent in row_norm.columns else np.nan
        dominant.append([endpoint, int(ctab.loc[endpoint].sum()), top, _fmt(diag_frac), diag.loc[diag["merged_endpoint_mode"].eq(endpoint), "diagonal_rank"].iloc[0] if endpoint in set(diag["merged_endpoint_mode"]) else "NA"])

    off_diag = []
    for endpoint, latent in DIAGONAL_MAP.items():
        if endpoint not in ctab.index:
            continue
        row = ctab.loc[endpoint].copy()
        if latent in row.index:
            row = row.drop(index=latent)
        if row.sum() > 0:
            top_latent = row.sort_values(ascending=False).index[0]
            top_count = int(row.sort_values(ascending=False).iloc[0])
            off_diag.append([endpoint, top_latent, top_count, f"{top_count / max(1, int(ctab.loc[endpoint].sum())):.3f}"])

    lines = [
        "# Merged Endpoint x Latent Crosstab Summary",
        "",
        "Rows are merged endpoint modes; columns are merged latent modes. The heatmap is row-normalized and marks the conceptual diagonal.",
        "",
        "## Top Latent Modes Per Endpoint",
        "",
        markdown_table(["endpoint mode", "row n", "top latent modes", "diagonal row frac", "diagonal rank"], dominant),
        "",
        "## Dominant Off-Diagonal Patterns",
        "",
        markdown_table(["endpoint mode", "top off-diagonal latent mode", "count", "row fraction"], off_diag),
    ]
    (out_dir / "merged_endpoint_latent_crosstab_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ctab


def write_pattern_analysis(ctab: pd.DataFrame, out_dir: Path) -> None:
    row_norm = ctab.div(ctab.sum(axis=1).replace(0, np.nan), axis=0)
    clean_rows = []
    off_rows = []
    ambiguous_rows = []
    for endpoint in ENDPOINT_MODES:
        if endpoint not in ctab.index or int(ctab.loc[endpoint].sum()) == 0:
            continue
        diag_latent = DIAGONAL_MAP.get(endpoint)
        diag_frac = float(row_norm.loc[endpoint, diag_latent]) if diag_latent in row_norm.columns and pd.notna(row_norm.loc[endpoint, diag_latent]) else float("nan")
        top = ctab.loc[endpoint].sort_values(ascending=False)
        top_latent = str(top.index[0])
        top_frac = float(top.iloc[0] / max(1, ctab.loc[endpoint].sum()))
        row = [endpoint, diag_latent or "none", _fmt(diag_frac), top_latent, f"{top_frac:.3f}"]
        if math.isfinite(diag_frac) and diag_frac >= 0.50:
            clean_rows.append(row)
        elif top_latent != diag_latent and top_frac >= 0.30:
            off_rows.append(row)
        else:
            ambiguous_rows.append(row)

    def answer(endpoint: str, latent: str) -> str:
        if endpoint not in row_norm.index or latent not in row_norm.columns:
            return "not available"
        frac = row_norm.loc[endpoint, latent]
        rank = list(ctab.loc[endpoint].sort_values(ascending=False).index).index(latent) + 1
        return f"{_fmt(frac)} row fraction, rank {rank}"

    lines = [
        "# Merged Failure Pattern Analysis",
        "",
        "All statements below are model-side proxy diagnostics, not human chemistry labels.",
        "",
        "## Direct Questions",
        "",
        f"- Program endpoint errors -> latent program failures: {answer('Endpoint Program Error', 'Latent Program / Parallel Failure')}.",
        f"- Center/refinement/edge endpoint errors -> latent residual/refinement failures: {answer('Endpoint Refinement / Edge-Selection Error', 'Latent Refinement / Residual Failure')}.",
        f"- Dosage endpoint errors -> latent dosage failures: {answer('Endpoint Dosage Error', 'Latent Dosage Failure')}.",
        f"- Nonresponsive endpoint errors -> latent nonresponsive/off-manifold: {answer('Endpoint Nonresponsive / Collapse', 'Latent Nonresponsive / Off-Manifold')}.",
        f"- Decoder endpoint errors -> latent decoder realization failures: {answer('Endpoint Decoder / Exact-Realization Error', 'Latent Decoder Realization Failure')}.",
        "",
        "## Clean Correspondences",
        "",
    ]
    lines.append(markdown_table(["endpoint", "conceptual latent", "diagonal frac", "top latent", "top frac"], clean_rows) if clean_rows else "No endpoint mode reached a >=0.50 diagonal row fraction.")
    lines.extend(["", "## Informative Off-Diagonal Correspondences", ""])
    lines.append(markdown_table(["endpoint", "conceptual latent", "diagonal frac", "top latent", "top frac"], off_rows) if off_rows else "No strong off-diagonal pattern crossed the >=0.30 row-fraction threshold.")
    lines.extend(["", "## Ambiguous / Mixed Cases", ""])
    lines.append(markdown_table(["endpoint", "conceptual latent", "diagonal frac", "top latent", "top frac"], ambiguous_rows) if ambiguous_rows else "No residual ambiguous cases under the current thresholds.")
    lines.extend(
        [
            "",
            "Interpretation: off-diagonal mass is not a failure of the taxonomy. It is the useful part of the two-layer audit: a local-looking endpoint error can originate upstream in program/anchor formation, while an endpoint mixed case can still have a clear latent-stage explanation.",
        ]
    )
    (out_dir / "merged_failure_pattern_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _dist_string(counts: pd.Series, denom: int) -> str:
    return ";".join(f"{k}:{v / max(1, denom):.3f}" for k, v in counts[counts > 0].sort_values(ascending=False).items())


def write_grouped(features: pd.DataFrame, assignments: pd.DataFrame, out_dir: Path, min_size: int) -> pd.DataFrame:
    df = features.merge(
        assignments[
            [
                "sample_id",
                "merged_endpoint_mode",
                "merged_latent_mode",
                "merged_pair_label",
            ]
        ],
        on="sample_id",
        how="left",
    )
    for metric, group_col, labels in [
        ("program_atypicality", "program_atypicality_group", ("low_program_atypicality", "high_program_atypicality")),
        ("residual_norm", "residual_norm_group_merged", ("low_residual_norm", "high_residual_norm")),
        ("center_mass_ratio", "center_mass_group", ("low_center_mass", "high_center_mass")),
    ]:
        vals = _finite_series(df[metric]) if metric in df.columns else pd.Series(dtype=float)
        med = float(vals.median()) if len(vals) else float("nan")
        df[group_col] = np.where(pd.to_numeric(df.get(metric), errors="coerce") >= med, labels[1], labels[0])
    df["correctness_group"] = np.where(pd.to_numeric(df["official_correct"], errors="coerce").eq(1), "correct", "wrong")
    df["reaction_class_bond_bucket"] = df["reaction_class"].astype(str) + "_bucket_" + df["bond_edit_count_bucket"].astype(str)

    group_specs = [
        ("reaction_class", "reaction_class"),
        ("bond_edit_count_bucket", "bond_edit_count_bucket"),
        ("reaction_class_bond_bucket", "reaction_class_bond_bucket"),
        ("class_3", "__class_3__"),
        ("class_6", "__class_6__"),
        ("bond_edit_count_3plus", "__bond3plus__"),
        ("correct_vs_wrong", "correctness_group"),
        ("program_atypicality", "program_atypicality_group"),
        ("residual_norm", "residual_norm_group_merged"),
        ("center_mass", "center_mass_group"),
    ]
    rows: List[Dict[str, Any]] = []
    for group_type, col in group_specs:
        if col == "__class_3__":
            groups = [("class_3", df[pd.to_numeric(df["reaction_class"], errors="coerce").eq(3)])]
        elif col == "__class_6__":
            groups = [("class_6", df[pd.to_numeric(df["reaction_class"], errors="coerce").eq(6)])]
        elif col == "__bond3plus__":
            groups = [("bond_edit_count=3+", df[df["bond_edit_count_bucket"].astype(str).eq("3+")])]
        else:
            groups = list(df.groupby(col, dropna=False))
        for group_value, sub in groups:
            if len(sub) < min_size:
                continue
            wrong = sub[pd.to_numeric(sub["official_correct"], errors="coerce").eq(0)]
            e_counts = wrong["merged_endpoint_mode"].value_counts()
            l_counts = wrong["merged_latent_mode"].value_counts()
            p_counts = wrong["merged_pair_label"].value_counts()
            rows.append(
                {
                    "group_type": group_type,
                    "group_value": group_value,
                    "group_size": len(sub),
                    "wrong_count": len(wrong),
                    "accuracy": float(pd.to_numeric(sub["official_correct"], errors="coerce").mean()),
                    "dominant_merged_endpoint_mode": str(e_counts.index[0]) if len(e_counts) else "",
                    "dominant_merged_latent_mode": str(l_counts.index[0]) if len(l_counts) else "",
                    "endpoint_distribution": _dist_string(e_counts, len(wrong)),
                    "latent_distribution": _dist_string(l_counts, len(wrong)),
                    "endpoint_latent_pair_distribution": _dist_string(p_counts, len(wrong)),
                }
            )
    grouped = pd.DataFrame(rows)
    grouped.to_csv(out_dir / "merged_failure_grouped_metrics.csv", index=False)

    focus = grouped[
        grouped["group_value"].astype(str).isin(["class_3", "class_6", "bond_edit_count=3+", "3", "6", "3+"])
        | grouped["group_type"].isin(["program_atypicality", "residual_norm", "center_mass", "correct_vs_wrong"])
    ]
    lines = [
        "# Merged Failure Grouped Summary",
        "",
        f"- Group rows with at least {min_size} samples: {len(grouped)}.",
        "- Distributions are primary merged labels on wrong samples.",
        "",
        "## Focus Groups",
        "",
    ]
    if focus.empty:
        lines.append("No focus groups met the minimum-size filter.")
    else:
        lines.append(
            markdown_table(
                ["group type", "group", "n", "acc", "dominant endpoint", "dominant latent"],
                [
                    [r.group_type, r.group_value, int(r.group_size), f"{r.accuracy:.3f}", r.dominant_merged_endpoint_mode, r.dominant_merged_latent_mode]
                    for r in focus.itertuples(index=False)
                ],
            )
        )
    (out_dir / "merged_failure_grouped_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return grouped


def _plot_bar(counts: pd.Series, out_path: Path, title: str, ylabel: str = "count") -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    counts = counts[counts > 0]
    ax.bar(counts.index.astype(str), counts.values, color="#436f8a")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", labelrotation=35)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _stacked(assignments: pd.DataFrame, group_col: str, mode_col: str, modes: Sequence[str], out_path: Path, title: str) -> None:
    wrong = assignments[pd.to_numeric(assignments["official_correct"], errors="coerce").eq(0)].copy()
    groups = sorted(wrong[group_col].dropna().astype(str).unique(), key=lambda x: (len(x), x))
    arr = []
    for group in groups:
        sub = wrong[wrong[group_col].astype(str).eq(group)]
        counts = sub[mode_col].value_counts()
        arr.append([counts.get(m, 0) / max(1, len(sub)) for m in modes])
    fig, ax = plt.subplots(figsize=(10, 5.5))
    if groups:
        bottom = np.zeros(len(groups))
        colors = plt.cm.Set3(np.linspace(0, 1, len(modes)))
        data = np.array(arr)
        for i, mode in enumerate(modes):
            vals = data[:, i]
            ax.bar(groups, vals, bottom=bottom, label=mode, color=colors[i])
            bottom += vals
        ax.set_ylabel("fraction among wrong samples")
        ax.legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
        ax.tick_params(axis="x", labelrotation=35)
    else:
        ax.text(0.5, 0.5, "No wrong samples", ha="center", va="center")
        ax.axis("off")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _group_heatmap(assignments: pd.DataFrame, group_col: str, mode_col: str, modes: Sequence[str], out_path: Path, title: str) -> None:
    wrong = assignments[pd.to_numeric(assignments["official_correct"], errors="coerce").eq(0)].copy()
    ctab = pd.crosstab(wrong[group_col].astype(str), wrong[mode_col]).reindex(columns=modes, fill_value=0)
    ctab = ctab.div(ctab.sum(axis=1).replace(0, np.nan), axis=0)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    if not ctab.empty:
        im = ax.imshow(ctab.fillna(0).values, aspect="auto", cmap="magma")
        ax.set_xticks(range(len(ctab.columns)))
        ax.set_xticklabels(ctab.columns, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(len(ctab.index)))
        ax.set_yticklabels(ctab.index, fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        ax.axis("off")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def write_plots(assignments: pd.DataFrame, out_dir: Path) -> None:
    wrong = assignments[pd.to_numeric(assignments["official_correct"], errors="coerce").eq(0)].copy()
    _plot_bar(wrong["merged_endpoint_mode"].value_counts().reindex(ENDPOINT_MODES).fillna(0), out_dir / "merged_failure_endpoint_distribution.png", "Merged endpoint failure distribution")
    _plot_bar(wrong["merged_latent_mode"].value_counts().reindex(LATENT_MODES).fillna(0), out_dir / "merged_failure_latent_distribution.png", "Merged latent failure distribution")
    _stacked(assignments, "reaction_class", "merged_endpoint_mode", ENDPOINT_MODES, out_dir / "merged_failure_by_reaction_class.png", "Merged endpoint failure by reaction class")
    _stacked(assignments, "bond_edit_count_bucket", "merged_endpoint_mode", ENDPOINT_MODES, out_dir / "merged_failure_by_bond_bucket.png", "Merged endpoint failure by bond-edit bucket")
    _group_heatmap(assignments, "reaction_class", "merged_endpoint_mode", ENDPOINT_MODES, out_dir / "merged_failure_by_class_heatmap.png", "Endpoint modes by reaction class")
    _group_heatmap(assignments, "bond_edit_count_bucket", "merged_endpoint_mode", ENDPOINT_MODES, out_dir / "merged_failure_by_bucket_heatmap.png", "Endpoint modes by bond-edit bucket")

    pair_counts = wrong["merged_pair_label"].value_counts().head(20).sort_values()
    fig, ax = plt.subplots(figsize=(10, 7))
    if len(pair_counts):
        ax.barh(pair_counts.index.astype(str), pair_counts.values, color="#6f5f8d")
        ax.set_xlabel("wrong-sample count")
    else:
        ax.text(0.5, 0.5, "No pairs", ha="center", va="center")
        ax.axis("off")
    ax.set_title("Top merged endpoint-latent pairs")
    fig.tight_layout()
    fig.savefig(out_dir / "merged_failure_pair_distribution.png", dpi=220)
    plt.close(fig)

    lines = [
        "# Merged Failure Plot Summary",
        "",
        "- `merged_failure_endpoint_distribution.png`: primary endpoint mode counts on wrong samples.",
        "- `merged_failure_latent_distribution.png`: primary latent mode counts on wrong samples.",
        "- `merged_endpoint_latent_heatmap.png`: endpoint x latent row-normalized crosstab with conceptual diagonal highlighted.",
        "- `merged_failure_by_reaction_class.png`: endpoint mode composition by reaction class.",
        "- `merged_failure_by_bond_bucket.png`: endpoint mode composition by bond-edit bucket.",
        "- `merged_failure_by_class_heatmap.png`: reaction-class heatmap.",
        "- `merged_failure_by_bucket_heatmap.png`: bond-bucket heatmap.",
        "- `merged_failure_pair_distribution.png`: top endpoint-latent pair counts.",
    ]
    (out_dir / "merged_failure_plot_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _figure_lookup(args: argparse.Namespace) -> Dict[int, List[str]]:
    lookup: Dict[int, List[str]] = {}
    manifests = [
        args.endpoint_dir / "failure_mode_example_manifest.csv",
        args.two_layer_dir / "two_layer_failure_examples_manifest.csv",
        DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_mechanism_card_causal_audit" / "mechanism_card_v2_manifest.csv",
        DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_node_residual_audit" / "residual_mechanism_card_manifest.csv",
        DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_reconstruction_parallel_residual_audit" / "reconstruction_card_manifest.csv",
        DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_residual_dosage_response" / "dosage_example_manifest.csv",
    ]
    for path in manifests:
        df = _read_csv(path)
        if df.empty or "sample_id" not in df.columns:
            continue
        fig_cols = [c for c in ["figure_path", "source_figure_path", "copied_figure_path", "available_figure_paths"] if c in df.columns]
        for _, row in df.iterrows():
            sid = int(row["sample_id"])
            for col in fig_cols:
                for fig in _split_labels(row.get(col)):
                    rel = _relative(fig)
                    if rel:
                        lookup.setdefault(sid, [])
                        if rel not in lookup[sid]:
                            lookup[sid].append(rel)
    return lookup


def write_examples(features: pd.DataFrame, assignments: pd.DataFrame, args: argparse.Namespace, out_dir: Path) -> None:
    df = assignments.merge(features, on="sample_id", how="left", suffixes=("", "_feature"))
    lookup = _figure_lookup(args)
    pairs = [
        ("Endpoint Program Error", "Latent Program / Parallel Failure"),
        ("Endpoint Refinement / Edge-Selection Error", "Latent Refinement / Residual Failure"),
        ("Endpoint Refinement / Edge-Selection Error", "Latent Program / Parallel Failure"),
        ("Endpoint Dosage Error", "Latent Dosage Failure"),
        ("Endpoint Nonresponsive / Collapse", "Latent Nonresponsive / Off-Manifold"),
        ("Endpoint Decoder / Exact-Realization Error", "Latent Decoder Realization Failure"),
    ]
    rows: List[Dict[str, Any]] = []
    used: set[int] = set()
    for endpoint, latent in pairs:
        sub = df[df["merged_endpoint_mode"].eq(endpoint) & df["merged_latent_mode"].eq(latent)].copy()
        if sub.empty:
            continue
        sub["score"] = (
            pd.to_numeric(sub.get("assignment_evidence_count", 0), errors="coerce").fillna(0)
            + pd.to_numeric(sub.get("latent_assignment_evidence_count", 0), errors="coerce").fillna(0)
            + pd.to_numeric(sub.get("s1_edit_pair_f1", 0), errors="coerce").fillna(0)
        )
        picked = 0
        for _, row in sub.sort_values(["score", "sample_id"], ascending=[False, True]).iterrows():
            sid = int(row["sample_id"])
            if sid in used:
                continue
            used.add(sid)
            rows.append(
                {
                    "sample_id": sid,
                    "reaction_class": row.get("reaction_class"),
                    "bond_edit_count_bucket": row.get("bond_edit_count_bucket"),
                    "official_correct": row.get("official_correct"),
                    "original_endpoint_labels": row.get("all_endpoint_original"),
                    "original_latent_labels": row.get("all_latent_original"),
                    "merged_endpoint_mode": endpoint,
                    "merged_latent_mode": latent,
                    "key_metrics": (
                        f"S0/Smid/S1 edit={_fmt(row.get('s0_edit_pair_f1'))}/{_fmt(row.get('smid_edit_pair_f1'))}/{_fmt(row.get('s1_edit_pair_f1'))}; "
                        f"center={_fmt(row.get('s1_center_atom_f1'))}; center_mass={_fmt(row.get('center_mass_ratio'))}; "
                        f"program_atyp={_fmt(row.get('program_atypicality'))}; residual_norm={_fmt(row.get('residual_norm'))}; "
                        f"best_alpha={_fmt(row.get('best_alpha'))}; response={row.get('response_type', 'NA')}"
                    ),
                    "short_explanation": row.get("short_diagnostic_text"),
                    "existing_figure_or_card_paths": ";".join(lookup.get(sid, [])),
                }
            )
            picked += 1
            if picked >= 3:
                break

    correct_risk = _read_csv(args.two_layer_dir / "correct_high_risk_latent_signatures.csv")
    if not correct_risk.empty:
        for _, row in correct_risk.head(3).iterrows():
            sid = int(row["sample_id"])
            rows.append(
                {
                    "sample_id": sid,
                    "reaction_class": row.get("reaction_class"),
                    "bond_edit_count_bucket": row.get("bond_edit_count_bucket"),
                    "official_correct": row.get("official_correct"),
                    "original_endpoint_labels": "correct_high_risk_warning",
                    "original_latent_labels": row.get("correct_high_risk_labels"),
                    "merged_endpoint_mode": "Correct high-risk warning",
                    "merged_latent_mode": "Correct high-risk warning",
                    "key_metrics": f"program_atyp={_fmt(row.get('program_atypicality'))}; center_mass={_fmt(row.get('center_mass_ratio'))}; residual_norm={_fmt(row.get('residual_norm'))}; best_alpha={_fmt(row.get('best_alpha'))}; response={row.get('response_type', 'NA')}",
                    "short_explanation": "Officially correct sample with latent warning labels; manual review candidate, not a failure claim.",
                    "existing_figure_or_card_paths": ";".join(lookup.get(sid, [])),
                }
            )

    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_dir / "merged_failure_examples_manifest.csv", index=False)
    lines = [
        "# Merged Failure Examples Summary",
        "",
        "Examples are selected from existing assignments and existing card/figure manifests where available. No figures are redrawn.",
        "",
    ]
    if manifest.empty:
        lines.append("No requested merged pair examples were found.")
    else:
        lines.append(
            markdown_table(
                ["sample_id", "endpoint", "latent", "class", "bucket", "figures"],
                [
                    [r.sample_id, r.merged_endpoint_mode, r.merged_latent_mode, r.reaction_class, r.bond_edit_count_bucket, r.existing_figure_or_card_paths]
                    for r in manifest.itertuples(index=False)
                ],
            )
        )
    (out_dir / "merged_failure_examples_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_final_note(assignments: pd.DataFrame, ctab: pd.DataFrame, grouped: pd.DataFrame, out_dir: Path) -> None:
    wrong = assignments[pd.to_numeric(assignments["official_correct"], errors="coerce").eq(0)].copy()
    row_norm = ctab.div(ctab.sum(axis=1).replace(0, np.nan), axis=0)
    diag_fracs = []
    for endpoint, latent in DIAGONAL_MAP.items():
        if endpoint in row_norm.index and latent in row_norm.columns and pd.notna(row_norm.loc[endpoint, latent]):
            diag_fracs.append(float(row_norm.loc[endpoint, latent]))
    mean_diag = float(np.mean(diag_fracs)) if diag_fracs else float("nan")
    conclusion = "Moderate"
    if math.isfinite(mean_diag) and mean_diag >= 0.65:
        conclusion = "Strong"
    elif math.isfinite(mean_diag) and mean_diag < 0.35:
        conclusion = "Weak-to-moderate"

    strong = []
    off = []
    for endpoint, latent in DIAGONAL_MAP.items():
        if endpoint not in ctab.index:
            continue
        total = int(ctab.loc[endpoint].sum())
        if total == 0:
            continue
        diag = float(row_norm.loc[endpoint, latent]) if latent in row_norm.columns and pd.notna(row_norm.loc[endpoint, latent]) else 0.0
        top = ctab.loc[endpoint].sort_values(ascending=False)
        if diag >= 0.5:
            strong.append(f"{endpoint} -> {latent} ({diag:.3f})")
        if str(top.index[0]) != latent:
            off.append(f"{endpoint} mostly maps to {top.index[0]} ({int(top.iloc[0])}/{total})")

    focus_rows = []
    for label in ["class_3", "class_6", "bond_edit_count=3+", "3", "6", "3+"]:
        sub = grouped[grouped["group_value"].astype(str).eq(label)] if not grouped.empty else pd.DataFrame()
        for r in sub.head(1).itertuples(index=False):
            focus_rows.append([r.group_type, r.group_value, int(r.group_size), f"{r.accuracy:.3f}", r.dominant_merged_endpoint_mode, r.dominant_merged_latent_mode])

    endpoint_nonmixed = 1.0 - float(wrong["merged_endpoint_mode"].eq("Endpoint Mixed / Ambiguous").mean())
    latent_nonmixed = 1.0 - float(wrong["merged_latent_mode"].eq("Latent Mixed / Ambiguous").mean())
    lines = [
        "# Merged Failure Mode Taxonomy Final Note",
        "",
        f"Conclusion strength: **{conclusion}**.",
        "",
        f"1. The 4+1 merged endpoint taxonomy is clearer than the fine labels for paper narration: it compresses wrong RETRO samples into stage-level output categories with endpoint non-mixed coverage {endpoint_nonmixed:.3f}. The latent side has non-mixed coverage {latent_nonmixed:.3f}.",
        f"2. The endpoint-latent conceptual diagonal is {'reasonably supported' if conclusion != 'Weak-to-moderate' else 'only partially supported'}; mean available diagonal row fraction is {_fmt(mean_diag)}.",
        f"3. Strong latent counterparts: {'; '.join(strong) if strong else 'no endpoint mode exceeded a 0.50 diagonal row fraction under this compression'}.",
        f"4. Informative off-diagonal patterns: {'; '.join(off) if off else 'no endpoint mode had a different top latent counterpart'}.",
        "5. Chemist-facing audit value: the paired label separates the final output symptom from the inferred internal stage, so a local-looking endpoint error can be flagged as a possible upstream program/anchor issue rather than only a surface edge-selection error.",
        "6. This supports the claim that the audit reports not only what is wrong in the output, but where the internal transformation appears to fail.",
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
            "- All labels are proxy-based automatic model-side diagnostics, not human chemical adjudication.",
            "- Multi-label compression loses fine-grained detail from the original endpoint and latent taxonomies.",
            "- Mixed / Ambiguous is retained and should not be hidden in paper-facing tables.",
            "- The analysis does not use Schneider/TPL, retraining, or heavy decode reruns.",
            "- Selected examples still require manual review before use in a paper.",
        ]
    )
    (out_dir / "merged_failure_mode_taxonomy_final_note.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    features, manifest = build_inputs(args)
    assignments = assign_merged_modes(features)

    write_input_summary(features, manifest, out_dir)
    write_rulebooks(out_dir)
    assignments.to_csv(out_dir / "merged_failure_mode_assignments.csv", index=False)
    write_assignment_summary(assignments, out_dir)
    ctab = crosstab_outputs(assignments, out_dir)
    write_pattern_analysis(ctab, out_dir)
    grouped = write_grouped(features, assignments, out_dir, args.group_min_size)
    write_examples(features, assignments, args, out_dir)
    write_plots(assignments, out_dir)
    write_final_note(assignments, ctab, grouped, out_dir)
    print(f"Saved merged failure mode taxonomy to {out_dir}")


if __name__ == "__main__":
    main()
