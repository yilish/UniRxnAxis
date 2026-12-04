from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import DEFAULT_OUTPUT_ROOT, ensure_dir, markdown_table  # noqa: E402


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_paper_results_polish"
DIRS = {
    "mechanism": DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_transformation_mechanism_audit",
    "stage": DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_intermediate_state_decode",
    "functional": DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_parallel_vs_residual",
    "reconstruction": DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_reconstruction_parallel_residual_audit",
    "node": DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_node_residual_audit",
    "causal": DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_mechanism_card_causal_audit",
    "gradient": DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_decoder_gradient_residual_alignment",
    "dosage": DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_residual_dosage_response",
    "adaptive": DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_adaptive_residual_dosage",
    "adaptive_v2": DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_adaptive_residual_dosage_v2",
    "program": DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_family_program_centroid_audit",
    "forward_retro": DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_forward_retro_story_audit",
    "merged_failure": DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_merged_failure_mode_taxonomy",
    "topk": DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_topk_s0_node_noise_sampling",
    "unified_split": DEFAULT_OUTPUT_ROOT / "uspto50k_unified_vs_split_observation_window",
    "cycle": DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_bidirectional_cycle_signature_audit",
}


def _src(path: Path) -> str:
    """Render an input path for the `source_file` / `location` columns.

    These two columns used to carry str(path) straight through, so every run
    stamped its own absolute paths into bootstrap_ci_summary_all.csv and
    architecture_ablation_inventory.{csv,md}. In the shipped
    results/paper_reference/ copies that is the author's home directory, and it
    also made the files differ between two runs that computed identical
    numbers. Paths inside the repository are now written relative to it.
    """
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate paper-results polishing materials from existing audit outputs.")
    p.add_argument("--output-dir", type=Path, default=OUT_DIR)
    p.add_argument(
        "--run-root",
        type=Path,
        default=None,
        help="Optional rerun root; when provided, existing raw-anchor subdirectories under this root override hard-coded input dirs.",
    )
    p.add_argument("--bootstrap-reps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def apply_run_root_overrides(run_root: Path | None) -> None:
    if run_root is None:
        return
    mapping = {
        "stage": "uspto50k_urf_k1_intermediate_state_decode_raw_anchor",
        "functional": "uspto50k_urf_k1_parallel_vs_residual_raw_anchor",
        "reconstruction": "uspto50k_urf_k1_reconstruction_parallel_residual_audit_raw_anchor",
        "node": "uspto50k_urf_k1_node_residual_audit_raw_anchor",
        "gradient": "uspto50k_urf_k1_decoder_gradient_residual_alignment_raw_anchor",
        "dosage": "uspto50k_urf_k1_residual_dosage_response_raw_anchor",
        "adaptive": "uspto50k_urf_k1_adaptive_residual_dosage_raw_anchor",
        "adaptive_v2": "uspto50k_urf_k1_adaptive_residual_dosage_v2_raw_anchor",
        "program": "uspto50k_urf_k1_family_program_centroid_audit_raw_anchor",
        "merged_failure": "uspto50k_urf_k1_merged_failure_mode_taxonomy_raw_anchor",
        "unified_split": "uspto50k_unified_vs_split_observation_window_raw_anchor",
    }
    for key, dirname in mapping.items():
        candidate = run_root / dirname
        if candidate.exists():
            DIRS[key] = candidate


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


def fmt(x: float | int | None, nd: int = 4) -> str:
    if x is None:
        return "NA"
    try:
        val = float(x)
    except Exception:
        return str(x)
    if not math.isfinite(val):
        return "NA"
    return f"{val:.{nd}f}"


def _group_iter(df: pd.DataFrame, group_cols: Sequence[str]):
    if not group_cols:
        yield {}, df
        return
    key_arg = group_cols[0] if len(group_cols) == 1 else list(group_cols)
    for key, sub in df.groupby(key_arg, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        yield dict(zip(group_cols, key)), sub


def bootstrap_values(values: np.ndarray, rng: np.random.Generator, reps: int) -> Dict[str, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(arr.shape[0])
    if n == 0:
        return {"n": 0, "mean": np.nan, "lower95": np.nan, "upper95": np.nan, "std": np.nan}
    if n == 1 or reps <= 0:
        return {"n": n, "mean": float(arr.mean()), "lower95": float(arr.mean()), "upper95": float(arr.mean()), "std": 0.0}
    idx = rng.integers(0, n, size=(int(reps), n))
    means = arr[idx].mean(axis=1)
    return {
        "n": n,
        "mean": float(arr.mean()),
        "lower95": float(np.quantile(means, 0.025)),
        "upper95": float(np.quantile(means, 0.975)),
        "std": float(means.std(ddof=1)),
    }


def bootstrap_group_means(
    df: pd.DataFrame,
    *,
    group_cols: Sequence[str],
    metric_cols: Sequence[str],
    sample_col: str = "sample_id",
    reps: int = 1000,
    rng: np.random.Generator,
    source_file: str,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    missing = [c for c in metric_cols if c not in df.columns]
    metric_cols = [c for c in metric_cols if c in df.columns]
    if sample_col not in df.columns:
        return pd.DataFrame(
            [{"source_file": source_file, "status": "CI unavailable", "reason": f"missing sample column {sample_col}", "missing_metrics": ",".join(missing)}]
        )
    for g, sub in _group_iter(df, group_cols):
        per_sample = sub.groupby(sample_col, as_index=False)[list(metric_cols)].mean(numeric_only=True)
        for metric in metric_cols:
            stats = bootstrap_values(per_sample[metric].to_numpy(dtype=float), rng, reps)
            row = {"source_file": source_file, "metric": metric, "aggregation": "sample-level mean bootstrap"}
            row.update(g)
            row.update(stats)
            rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_ratio_by_group(
    df: pd.DataFrame,
    *,
    group_col: str,
    target_col: str,
    target_map: Dict[str, str],
    sample_col: str,
    reps: int,
    rng: np.random.Generator,
    source_file: str,
) -> pd.DataFrame:
    rows = []
    samples = df[[sample_col, group_col, target_col]].drop_duplicates(sample_col).copy()
    for group_value, target_value in target_map.items():
        sub = samples[samples[group_col].eq(group_value)]
        if sub.empty:
            rows.append({"source_file": source_file, group_col: group_value, "metric": "diagonal_row_fraction", "n": 0, "mean": np.nan, "lower95": np.nan, "upper95": np.nan, "std": np.nan})
            continue
        arr = sub[target_col].eq(target_value).astype(float).to_numpy()
        stats = bootstrap_values(arr, rng, reps)
        row = {"source_file": source_file, group_col: group_value, target_col: target_value, "metric": "diagonal_row_fraction", "aggregation": "conditional sample fraction bootstrap"}
        row.update(stats)
        rows.append(row)
    return pd.DataFrame(rows)


def save_ci_tables(out_dir: Path, reps: int, seed: int) -> pd.DataFrame:
    ci_dir = ensure_dir(out_dir / "bootstrap_ci_tables")
    rng = np.random.default_rng(seed)
    inventory_rows: List[Dict[str, str]] = []
    summary_parts: List[pd.DataFrame] = []

    def save(name: str, df: pd.DataFrame | None, inventory_note: str = ""):
        if df is None or df.empty:
            inventory_rows.append({"table": name, "status": "unavailable", "note": inventory_note or "No readable per-sample rows."})
            return
        df.to_csv(ci_dir / f"{name}.csv", index=False)
        summary_parts.append(df.assign(ci_table=name))
        inventory_rows.append({"table": name, "status": "ok", "note": inventory_note})

    # A. Stage hierarchy.
    stage = read_csv(DIRS["stage"] / "stage_sample_metrics.csv")
    if stage is not None:
        save(
            "stage_hierarchy_ci",
            bootstrap_group_means(
                stage,
                group_cols=["direction", "stage"],
                metric_cols=["official_correct", "edit_pair_f1", "formed_f1", "broken_f1", "center_atom_f1"],
                reps=reps,
                rng=rng,
                source_file=_src(DIRS["stage"] / "stage_sample_metrics.csv"),
            ),
        )

    # B. Functional split.
    functional = read_csv(DIRS["functional"] / "sample_predictions.csv")
    if functional is not None:
        save(
            "functional_split_ci",
            bootstrap_group_means(
                functional,
                group_cols=["direction", "variant"],
                metric_cols=["official_correct"],
                reps=reps,
                rng=rng,
                source_file=_src(DIRS["functional"] / "sample_predictions.csv"),
            ),
            "Proxy edit/formed/center unavailable in this file; official only.",
        )

    # C. Residual controls.
    controls = read_csv(DIRS["reconstruction"] / "residual_control_sample_metrics.csv")
    if controls is not None:
        save(
            "residual_controls_ci",
            bootstrap_group_means(
                controls,
                group_cols=["variant", "residual_kind"],
                metric_cols=["official_correct", "edit_pair_f1", "formed_f1", "broken_f1", "center_atom_f1"],
                reps=reps,
                rng=rng,
                source_file=_src(DIRS["reconstruction"] / "residual_control_sample_metrics.csv"),
            ),
        )
    control_edge = read_csv(DIRS["reconstruction"] / "residual_control_edge_sample_metrics.csv")
    if control_edge is not None:
        ce = control_edge.copy()
        ce["crossing_rate"] = np.where(ce["crossing_denominator"].to_numpy() > 0, ce["crossing_numerator"] / ce["crossing_denominator"].replace(0, np.nan), np.nan)
        ce["mean_delta_residual_score"] = ce["sum_delta_residual_score"] / ce["num_edges"].replace(0, np.nan)
        ce["mean_residual_target_error_reduction"] = ce["sum_residual_target_error_reduction"] / ce["num_edges"].replace(0, np.nan)
        save(
            "residual_control_edge_ci",
            bootstrap_group_means(
                ce,
                group_cols=["variant", "residual_kind", "edge_group"],
                metric_cols=["crossing_rate", "mean_delta_residual_score", "mean_residual_target_error_reduction"],
                reps=reps,
                rng=rng,
                source_file=_src(DIRS["reconstruction"] / "residual_control_edge_sample_metrics.csv"),
            ),
        )

    # D. Node audit and top-k suppress/rescue.
    node = read_csv(DIRS["node"] / "node_uncertainty_features.csv")
    if node is not None:
        node_long_parts = []
        for comp in ["perp", "parallel", "total"]:
            cols = {
                f"{comp}_reaction_center_atom_mass_ratio": "center_mass_ratio",
                f"{comp}_edit_atom_mass_ratio": "edit_mass_ratio",
                f"{comp}_top3_center_hit": "top3_center_hit",
                f"{comp}_entropy": "entropy",
            }
            avail = {k: v for k, v in cols.items() if k in node.columns}
            if not avail:
                continue
            tmp = node[["sample_id", "direction"] + list(avail.keys())].copy()
            tmp = tmp.rename(columns=avail)
            tmp["component"] = comp
            node_long_parts.append(tmp)
        if node_long_parts:
            node_long = pd.concat(node_long_parts, ignore_index=True)
            save(
                "node_center_mass_ci",
                bootstrap_group_means(
                    node_long,
                    group_cols=["direction", "component"],
                    metric_cols=["center_mass_ratio", "edit_mass_ratio", "top3_center_hit", "entropy"],
                    reps=reps,
                    rng=rng,
                    source_file=_src(DIRS["node"] / "node_uncertainty_features.csv"),
                ),
            )
    faith = read_csv(DIRS["causal"] / "card_faithfulness_scores.csv")
    if faith is not None:
        save(
            "topk_suppress_rescue_ci",
            bootstrap_group_means(
                faith,
                group_cols=["direction", "k"],
                metric_cols=["official_drop", "official_gain", "edit_pair_f1_drop", "edit_pair_f1_gain", "formed_f1_drop", "formed_f1_gain", "center_atom_f1_drop", "center_atom_f1_gain", "perp_center_mass_ratio"],
                reps=reps,
                rng=rng,
                source_file=_src(DIRS["causal"] / "card_faithfulness_scores.csv"),
            ),
        )

    # E. Reconstruction.
    recon_margin = read_csv(DIRS["reconstruction"] / "reconstruction_sample_margin_metrics.csv")
    if recon_margin is not None:
        save(
            "reconstruction_stage_margin_ci",
            bootstrap_group_means(
                recon_margin,
                group_cols=["direction", "stage"],
                metric_cols=["official_correct", "gt_edit_target_alignment_mean", "top_non_gt_edit_magnitude", "formed_edge_score_mean", "center_edge_score_mean", "edit_score_margin"],
                reps=reps,
                rng=rng,
                source_file=_src(DIRS["reconstruction"] / "reconstruction_sample_margin_metrics.csv"),
            ),
        )
    recon_edges = read_csv(DIRS["reconstruction"] / "reconstruction_contribution_ratio.csv")
    if recon_edges is not None:
        re = recon_edges.copy()
        for flag in ["decoder_edit_edge", "decoder_formed_edge", "decoder_target_crossing", "decoder_formed_present_crossing"]:
            if flag in re.columns:
                re[flag] = pd.to_numeric(re[flag], errors="coerce")
        group_cols = ["direction"]
        for edge_name, mask_col in [("decoder_edit", "decoder_edit_edge"), ("decoder_formed", "decoder_formed_edge")]:
            if mask_col not in re.columns:
                continue
            sub = re[re[mask_col].eq(1)].copy()
            save(
                f"reconstruction_{edge_name}_edge_ci",
                bootstrap_group_means(
                    sub,
                    group_cols=group_cols,
                    metric_cols=["delta_parallel_score", "delta_residual_score", "parallel_target_error_reduction", "residual_target_error_reduction", "decoder_target_crossing", "decoder_formed_present_crossing"],
                    reps=reps,
                    rng=rng,
                    source_file=_src(DIRS["reconstruction"] / "reconstruction_contribution_ratio.csv"),
                ),
                "Edge-level rows aggregated to sample means before bootstrap.",
            )

    # F. dBond/dz.
    grad = read_csv(DIRS["gradient"] / "gradient_directional_derivative_metrics.csv")
    if grad is not None:
        save(
            "gradient_directional_derivative_ci",
            bootstrap_group_means(
                grad,
                group_cols=["edge_group"],
                metric_cols=["target_aligned_d_perp_unit", "target_aligned_d_parallel_unit", "target_aligned_d_random_unit", "suppression_aligned_d_perp_unit", "suppression_aligned_d_parallel_unit", "suppression_aligned_d_random_unit"],
                reps=reps,
                rng=rng,
                source_file=_src(DIRS["gradient"] / "gradient_directional_derivative_metrics.csv"),
            ),
            "Edge-level rows aggregated to sample means before bootstrap.",
        )
    grad_node = read_csv(DIRS["gradient"] / "gradient_node_localization_metrics.csv")
    if grad_node is not None:
        save(
            "gradient_node_localization_ci",
            bootstrap_group_means(
                grad_node,
                group_cols=[],
                metric_cols=["gradient_mass_on_center", "grad_residual_norm_spearman", "grad_parallel_norm_spearman", "top3_grad_hit_center", "top3_residual_hit_center", "top3_grad_residual_overlap"],
                reps=reps,
                rng=rng,
                source_file=_src(DIRS["gradient"] / "gradient_node_localization_metrics.csv"),
            ),
        )

    # G. Dosage.
    dosage = read_csv(DIRS["dosage"] / "dosage_path_sample_metrics.csv")
    if dosage is not None:
        save(
            "dosage_alpha_grid_ci",
            bootstrap_group_means(
                dosage,
                group_cols=["alpha"],
                metric_cols=["official_correct", "edit_pair_f1", "formed_f1", "broken_f1", "center_atom_f1"],
                reps=reps,
                rng=rng,
                source_file=_src(DIRS["dosage"] / "dosage_path_sample_metrics.csv"),
            ),
        )
    resp = read_csv(DIRS["dosage"] / "dosage_sample_response_metrics.csv")
    if resp is not None and "response_type" in resp.columns:
        response_types = sorted(resp["response_type"].dropna().astype(str).unique().tolist())
        tmp = resp[["sample_id"]].copy()
        for rt in response_types:
            tmp[f"response_type__{rt}"] = resp["response_type"].astype(str).eq(rt).astype(float)
        save(
            "dosage_response_type_fraction_ci",
            bootstrap_group_means(
                tmp,
                group_cols=[],
                metric_cols=[f"response_type__{rt}" for rt in response_types],
                reps=reps,
                rng=rng,
                source_file=_src(DIRS["dosage"] / "dosage_sample_response_metrics.csv"),
            ),
        )

    # H. Adaptive alpha.
    adap_eval = read_csv(DIRS["adaptive"] / "adaptive_alpha_selected_eval_rows.csv")
    if adap_eval is not None:
        ae = adap_eval.copy()
        ae["rescued"] = ae["alpha1_official_correct"].eq(0) & ae["official_correct"].eq(1)
        ae["broken_by_selector"] = ae["alpha1_official_correct"].eq(1) & ae["official_correct"].eq(0)
        save(
            "adaptive_alpha_selector_ci",
            bootstrap_group_means(
                ae,
                group_cols=["selector"],
                metric_cols=["official_correct", "edit_pair_f1", "formed_f1", "center_atom_f1", "rescued", "broken_by_selector"],
                reps=reps,
                rng=rng,
                source_file=_src(DIRS["adaptive"] / "adaptive_alpha_selected_eval_rows.csv"),
            ),
        )

    # I. Merged failure taxonomy.
    merged = read_csv(DIRS["merged_failure"] / "merged_failure_mode_assignments.csv")
    if merged is not None:
        counterpart = {
            "Endpoint Program Error": "Latent Program / Parallel Failure",
            "Endpoint Refinement / Edge-Selection Error": "Latent Refinement / Residual Failure",
            "Endpoint Dosage Error": "Latent Dosage Failure",
            "Endpoint Nonresponsive / Collapse": "Latent Nonresponsive / Off-Manifold",
            "Endpoint Decoder / Exact-Realization Error": "Latent Decoder Realization Failure",
        }
        save(
            "merged_failure_diagonal_ci",
            bootstrap_ratio_by_group(
                merged,
                group_col="merged_endpoint_mode",
                target_col="merged_latent_mode",
                target_map=counterpart,
                sample_col="sample_id",
                reps=reps,
                rng=rng,
                source_file=_src(DIRS["merged_failure"] / "merged_failure_mode_assignments.csv"),
            ),
        )
        # Major off-diagonal patterns requested in the crosstab summary.
        off_pairs = [
            ("Endpoint Program Error", "Latent Dosage Failure"),
            ("Endpoint Refinement / Edge-Selection Error", "Latent Program / Parallel Failure"),
            ("Endpoint Dosage Error", "Latent Decoder Realization Failure"),
            ("Endpoint Nonresponsive / Collapse", "Latent Refinement / Residual Failure"),
            ("Endpoint Decoder / Exact-Realization Error", "Latent Refinement / Residual Failure"),
        ]
        rows = []
        for endpoint, latent in off_pairs:
            sub = merged[merged["merged_endpoint_mode"].eq(endpoint)]
            arr = sub["merged_latent_mode"].eq(latent).astype(float).to_numpy()
            stats = bootstrap_values(arr, rng, reps)
            row = {"source_file": _src(DIRS["merged_failure"] / "merged_failure_mode_assignments.csv"), "merged_endpoint_mode": endpoint, "merged_latent_mode": latent, "metric": "dominant_off_diagonal_row_fraction", "aggregation": "conditional sample fraction bootstrap"}
            row.update(stats)
            rows.append(row)
        save("merged_failure_offdiagonal_ci", pd.DataFrame(rows))

    inventory = pd.DataFrame(inventory_rows)
    inventory.to_csv(ci_dir / "ci_availability_inventory.csv", index=False)
    summary = pd.concat(summary_parts, ignore_index=True, sort=False) if summary_parts else pd.DataFrame()
    summary.to_csv(out_dir / "bootstrap_ci_summary_all.csv", index=False)
    return summary


def key_number_table(ci_summary: pd.DataFrame) -> str:
    if ci_summary.empty:
        return "No CI tables generated.\n"
    wanted = [
        ("stage_hierarchy_ci", {"direction": "retro", "stage": "s1"}, "official_correct"),
        ("stage_hierarchy_ci", {"direction": "retro", "stage": "smid"}, "official_correct"),
        ("stage_hierarchy_ci", {"direction": "forward", "stage": "s1"}, "official_correct"),
        ("functional_split_ci", {"direction": "retro", "variant": "full"}, "official_correct"),
        ("functional_split_ci", {"direction": "retro", "variant": "residual_only"}, "official_correct"),
        ("node_center_mass_ci", {"direction": "retro", "component": "perp"}, "center_mass_ratio"),
        ("dosage_alpha_grid_ci", {"alpha": 1.0}, "official_correct"),
        ("adaptive_alpha_selector_ci", {"selector": "oracle_alpha"}, "official_correct"),
        ("adaptive_alpha_selector_ci", {"selector": "hybrid_tuned_sensitivity512"}, "official_correct"),
    ]
    rows = []
    for table, filters, metric in wanted:
        sub = ci_summary[(ci_summary["ci_table"].eq(table)) & (ci_summary["metric"].eq(metric))]
        for k, v in filters.items():
            if k not in sub.columns:
                sub = sub.iloc[0:0]
                break
            sub = sub[sub[k].astype(str).eq(str(v))]
        if sub.empty:
            continue
        r = sub.iloc[0]
        label = ", ".join([f"{k}={v}" for k, v in filters.items()])
        rows.append([table, label, metric, int(r["n"]), fmt(r["mean"]), f"[{fmt(r['lower95'])}, {fmt(r['upper95'])}]"])
    return markdown_table(["table", "slice", "metric", "n", "mean", "95% CI"], rows) + "\n"


def write_disclaimer(out_dir: Path) -> None:
    text = """# Audit-Time Counterfactual Disclaimer

Throughout this section, decomposition-based interventions are analysis-time counterfactuals. They are used to audit a trained model after the ground-truth endpoint is known, not to define a deployable prediction algorithm.

The decomposition uses the endpoint direction `g = z_target - S0`, where `z_target` is the encoded ground-truth endpoint latent. This label-available direction is only available in the audit setting. Consequently, `Delta z_parallel`, `Delta z_perp`, `Smid = S0 + Delta z_parallel`, residual-only states, alpha-dosage states `S(alpha) = Smid + alpha Delta z_perp`, and related intervention states are not proposed as inference-time decoding procedures.

The GT-free alpha selector uses only decoder/internal features after the audit path has been defined, but the decomposition that creates the path remains label-available and audit-time. Likewise, top-k residual trajectory and S0-node-noise candidates are internal appendix sanity checks rather than the main inference method. The main claims in Section 4 are model-side mechanistic diagnoses of learned transformations, not claims of deployable accuracy improvement.
"""
    write_text(out_dir / "audit_time_counterfactual_disclaimer.md", text)


def write_protocol(out_dir: Path) -> None:
    states = [
        ["S0", "Pre-update pooled latent state / decoder-facing start state.", "Trained model trajectory", "No"],
        ["S1 / full", "Post-update pooled latent state; natural full model endpoint.", "Trained model trajectory", "No"],
        ["z_target", "Encoded ground-truth endpoint latent.", "Ground-truth endpoint encoder", "Yes"],
        ["g = z_target - S0", "Endpoint direction used for projection.", "Derived from S0 and z_target", "Yes"],
        ["Delta z = S1 - S0", "Model update displacement.", "Derived from trajectory", "No"],
        ["Delta z_parallel", "Projection of Delta z onto g.", "Audit decomposition", "Yes"],
        ["Delta z_perp", "Residual component Delta z - Delta z_parallel.", "Audit decomposition", "Yes"],
        ["Smid", "S0 + Delta z_parallel; program-stage counterfactual.", "Audit intervention", "Yes"],
        ["residual_only", "S0 + Delta z_perp; residual-only counterfactual.", "Audit intervention", "Yes"],
        ["S(alpha)", "Smid + alpha Delta z_perp; residual dosage path.", "Audit intervention", "Yes"],
    ]
    pd.DataFrame(states, columns=["state", "definition", "source", "uses_z_target_or_audit_decomposition"]).to_csv(out_dir / "audit_state_definitions_table.csv", index=False)
    metrics = [
        ["Official accuracy", "Test samples", "Mean of per-sample top-1 exact-match correctness", "decoded SMILES / official USPTO-50K eval", "Deterministic top-1 decode; not beam."],
        ["Edit F1", "Edited atom pairs / bond edits per sample", "Sample-level F1 then dataset mean", "trusted H5 source-target bond tensors", "Tensor edit proxy, not SMILES-derived chemistry judgment."],
        ["Formed F1", "Formed bonds per sample", "Sample-level F1 then dataset mean", "trusted H5 source-target bond tensors", "Empty-set convention follows local `_prf` implementation."],
        ["Broken F1", "Broken bonds per sample", "Sample-level F1 then dataset mean", "trusted H5 source-target bond tensors", "Changed-order edits are tracked separately in pair sets."],
        ["Center F1", "Atoms incident to formed/broken/changed-order bonds", "Sample-level F1 then dataset mean", "trusted H5 bond tensors", "Reaction-center proxy from mapped tensor edits."],
        ["Center mass ratio", "Active atoms in each sample", "Residual token-norm mass on center atoms / total active residual mass, then mean", "node audit residual norms", "Model-side localization proxy."],
        ["Boundary crossing", "GT edit/formed decoder-facing edges", "Crossing numerator / denominator; edge rows aggregate to sample when bootstrapped", "reconstruction contribution edge tables", "Boundary is official rounded/clamped bond-order decode threshold."],
        ["Competing-edge suppression", "High-score non-GT candidate edges", "Suppression fraction or score decrease over selected non-GT candidates", "reconstruction audit edge tables", "Candidate definition is audit proxy, not human label."],
        ["Target-error reduction / TER", "Decoder-facing bond edges", "Reduction in continuous |score - target bond| from one state to next", "reconstruction contribution tables", "Continuous decoder score, not calibrated probability."],
        ["dBond/dz directional derivative", "Selected GT edit/formed/competing edges", "Local gradient directional derivative of continuous bond score wrt decoder-facing latent state", "decoder gradient audit", "Local model sensitivity; not wet-lab causality."],
        ["Program atypicality", "Samples or class/bucket groups", "Distance of Delta z_parallel to train-set family/class+bucket centroid", "family program centroid audit", "Larger means less typical learned program displacement."],
        ["Failure modes", "Wrong samples", "Proxy endpoint/latent taxonomy counts and row fractions", "merged failure taxonomy", "Automatic diagnostic labels, not human chemistry labels."],
    ]
    pd.DataFrame(metrics, columns=["metric_name", "object_denominator", "aggregation", "source_tensor_or_file", "caveat"]).to_csv(out_dir / "audit_metrics_table.csv", index=False)
    text = """# Section 4.0 Draft: Audit Metrics and Intervention Protocol

Before presenting the mechanism audit, we define the latent states and evaluation protocol used throughout Section 4. Let `S0` and `S1` denote the pre-update and post-update decoder-facing latent states of the trained URF trajectory, and let `z_target` denote the encoded ground-truth endpoint latent. We define the endpoint direction `g = z_target - S0`, the model displacement `Delta z = S1 - S0`, and decompose `Delta z` into `Delta z_parallel`, its projection onto `g`, and `Delta z_perp = Delta z - Delta z_parallel`. The intermediate state `Smid = S0 + Delta z_parallel`, the residual-only state `S0 + Delta z_perp`, and dosage states `S(alpha) = Smid + alpha Delta z_perp` are all decoded with the same decoder and evaluated with the same official and tensor-proxy metrics as the natural full endpoint `S1`.

These decomposition states are audit-time counterfactuals: they use `z_target` and are therefore not deployable inference-time procedures. They are designed to expose how a trained model organizes its learned update, not to define a new prediction algorithm. Decoder bond scores used in reconstruction and gradient audits are continuous reconstruction scores before rounded/clamped bond-order decoding; they should not be interpreted as calibrated probabilities.

Official accuracy is deterministic top-1 exact-match correctness under the same USPTO-50K evaluation path. Edit, formed, broken, and center F1 are computed from trusted H5 source-target bond tensors at the sample level and then averaged over samples. Edge-level reconstruction metrics are aggregated per sample before bootstrap whenever possible. Failure-mode labels are proxy-based endpoint and latent diagnostics, not human-curated chemistry labels.
"""
    write_text(out_dir / "audit_metrics_and_protocol_section.md", text)


def write_forward_asymmetry(out_dir: Path) -> None:
    text = """# Forward/Retro Asymmetry Explanation

The audit geometry is bidirectional, but its observable bottleneck is asymmetric. Both forward and retro trajectories can be analyzed in the same `S0 / Smid / S1` decomposition, and both directions support endpoint-alignment and shared-substrate audits. However, the forward direction is already near saturation at `S0` and `Smid`: official accuracy is `0.8834 / 0.8890 / 0.8832` for `S0 / Smid / S1`, and formed-bond F1 is `0.9694 / 0.9786 / 0.9692`. In contrast, retrosynthesis exposes a large refinement dynamic range: official accuracy moves `0.0455 -> 0.1242 -> 0.6441`, and formed F1 moves `0.0714 -> 0.2342 -> 0.8868`.

We therefore treat forward as a saturation/control direction rather than as a failure of the audit. Forward prediction is source-constrained and less ambiguous under the decoder support policy, while retrosynthesis is a one-to-many inverse problem with disconnection ambiguity; it makes the refinement bottleneck visible. A possible decoder-shortcut concern is precisely why forward is not used as the primary evidence for the residual bottleneck: forward decoding has strong source support, whereas retro forces the model to realize local bond edits under a harder inverse mapping.
"""
    write_text(out_dir / "forward_asymmetry_explanation.md", text)


def write_residual_origin(out_dir: Path) -> None:
    text = """# Working Account for the Origin of Delta z_perp

We view `Delta z_perp` as an emergent solution to the mismatch between global endpoint commitment and local bond-edit reconstruction. Endpoint supervision induces a dominant displacement toward the encoded target endpoint, while the shared forward/retro substrate constrains transformations to live in a common movement geometry. At the same time, decoder local reconstruction pressure cannot always be satisfied by a purely endpoint-aligned displacement, especially in retrosynthesis where the inverse mapping must choose a disconnection among many plausible precursors.

Under this account, `Delta z_parallel` captures a coarse program-like commitment along the endpoint direction, and the endpoint-orthogonal remainder organizes instance-specific residual refinement. The account is a working hypothesis, not a training-objective theorem. It is supported by converging audits: `parallel_only` is weak while `residual_only` is strong; `Smid -> S1` produces large local edit gains in retro; true residual controls beat random norm, token-shuffle, sample-shuffle, and same-class controls; residual norm mass localizes to reaction-center atoms; residual motion pushes decoder bond scores across rounded/clamped decision boundaries; local `dBond/dz` derivatives align with residual directions; and dosage responses saturate rather than behaving like arbitrary global steering.
"""
    write_text(out_dir / "residual_origin_working_account.md", text)


def write_section_structure(out_dir: Path) -> None:
    structure = """# Revised Section 4 Structure

## 4.0 Audit states, metrics, and counterfactual intervention protocol
- Opening claim: Section 4 audits a trained model with label-available counterfactual states; it does not propose a deployable inference-time algorithm.
- Key numbers: none; definitions and caveats.
- Interpretation: fixes the denominator/protocol ambiguity before the results.
- Caveat: `z_target` is used for decomposition.
- Placement: main text.

## 4.1 URF provides a bidirectional observation substrate
- Opening claim: URF creates a shared movement geometry suitable for update-level audits.
- Key evidence: unified vs split, endpoint alignment, bidirectional cycle/readout signatures.
- Interpretation: unified observation is required for mechanism-level update analysis.
- Caveat: state alignment alone is not the same as update-mechanism alignment.
- Placement: concise main text, details appendix.

## 4.2 Endpoint-aligned decomposition reveals program and refinement
- Opening claim: projecting the learned update onto the endpoint direction separates a coarse program component from residual refinement.
- Key numbers: retro `S0/Smid/S1` official `0.0455/0.1242/0.6441`; retro formed F1 `0.0714/0.2342/0.8868`.
- Interpretation: `Delta z_parallel` is program-like but insufficient; `Delta z_perp` realizes local refinement.
- Caveat: decomposition is audit-time.
- Placement: main text.

## 4.3 The residual is structured and sample-specific
- Opening claim: the residual is not explained by norm, class prototype, or random perturbation controls.
- Key evidence: true residual controls outperform random global norm, per-token norm, token shuffle, sample shuffle, and same-class/bucket controls.
- Interpretation: direction, localization, and sample-specific content matter.
- Caveat: controls are decoder-behavior audits.
- Placement: main text with control table; extended variants appendix.

## 4.4 Residual refinement is atom/bond grounded
- Opening claim: residual refinement is localized to reaction-center atoms and has direct decoder-facing bond-score effects.
- Key evidence: center mass ratio, top-k suppress/rescue, reconstruction boundary crossing, dBond/dz alignment.
- Interpretation: this is the strongest mechanistic evidence for local residual refinement.
- Caveat: gradients are local model sensitivities, not physical causality.
- Placement: main text.

## 4.5 Residual is calibrated and context-bound
- Opening claim: residual dosage behaves like a calibrated local correction rather than a freely amplifiable steering vector.
- Key evidence: dosage response, program atypicality, forward/retro asymmetry.
- Interpretation: retro exposes the bottleneck; forward is a saturation/control direction.
- Caveat: not a strong steering method.
- Placement: main text but compact.

## 4.6 Failure-mode diagnosis as audit payoff
- Opening claim: endpoint symptoms can be mapped to latent-stage failure hypotheses.
- Key numbers: merged diagonal mean about `0.544`; Program->Program `0.877`, Dosage->Dosage `0.694`, Decoder->Decoder `0.619`.
- Interpretation: clean diagonals plus informative off-diagonals show the audit is diagnostically useful.
- Caveat: proxy labels, not human chemistry labels.
- Placement: compact main text or main+appendix split.

## 4.7 Appendix-support / optional consequence
- Opening claim: weak-control experiments show diagnostic payoff but are not core mechanism claims.
- Key numbers: adaptive alpha oracle `0.6441 -> 0.6902`; GT-free selector `0.6481`, rescue 20/break 0; steering-knot margin-only PoC `0.6559`, rescue 59/break 0; top-k residual/S0-noise appendix top5 `0.7012`, oracle `0.7102`.
- Interpretation: residual dosage and graph candidates can exploit some headroom, but remain audit/appendix tools.
- Caveat: not deployable main inference; not a SMILES beam comparison.
- Placement: appendix-support or short diagnostic payoff subsection.
"""
    write_text(out_dir / "revised_section4_structure.md", structure)

    paragraphs = """# Section 4 Results Paragraph Drafts

## 4.0 Protocol
Throughout Section 4 we use label-available counterfactual interventions to audit the learned update of a trained URF model. The projection direction `g = z_target - S0` uses the encoded ground-truth endpoint, so `Smid`, residual-only, and dosage states are analysis-time counterfactuals rather than deployable inference procedures. All states are decoded through the same decoder and evaluated with the same official top-1 and H5 tensor edit metrics.

## 4.1 Bidirectional substrate
URF supplies a shared bidirectional observation substrate in which update geometry can be compared across forward and retro directions. This motivates the unified audit: split encoders may align endpoint states, but update-level mechanism claims require a common displacement geometry.

## 4.2 Program and refinement
In retrosynthesis, the decomposition exposes a large refinement bottleneck. Official accuracy moves from `0.0455` at `S0` to `0.1242` at `Smid`, then to `0.6441` at `S1`; formed F1 moves `0.0714 -> 0.2342 -> 0.8868`. We therefore interpret the endpoint-aligned component as a coarse program commitment and the orthogonal residual as local refinement required for decoder realization.

## 4.3 Structured residual
Residual controls show that the effect is not explained by norm alone or class-level templates. True residual directions outperform random, shuffled, sample-swapped, and same-class/bucket controls, indicating that sample-specific residual content and localization are needed.

## 4.4 Atom/bond grounding
The residual is grounded at the atom and bond level: its token-norm mass concentrates on reaction-center atoms, suppress/rescue top-k interventions change edit reconstruction, reconstruction scores cross rounded/clamped bond boundaries, and local decoder gradients align with residual directions. These audits form the core evidence that `Delta z_perp` is a local reconstruction/refinement component.

## 4.5 Calibration and asymmetry
Residual dosage is calibrated and context-bound. Scaling alpha shows headroom but not arbitrary controllability; forward is already saturated (`S0/Smid/S1` official `0.8834/0.8890/0.8832`), while retro exposes the inverse-problem bottleneck (`0.0455/0.1242/0.6441`). We therefore use forward as a control and retro as the main microscope for refinement.

## 4.6 Diagnostic payoff
The merged failure taxonomy converts output symptoms into latent-stage hypotheses. Program, dosage, and decoder errors have clean conceptual diagonals, while off-diagonal patterns reveal hidden causes such as endpoint refinement errors that are actually program-level failures. These labels are automatic proxies, but they demonstrate the audit's diagnostic value.

## 4.7 Weak-control consequences
Adaptive alpha and top-k graph candidates are diagnostic consequences, not main methods. Oracle alpha improves `0.6441 -> 0.6902`, but GT-free selection recovers only part of this headroom. A simple steering-knot margin policy reaches `0.6559` with 59 rescues and 0 breaks, showing weak local controllability while preserving the main claim that fixed alpha=1 remains the mechanistic reference point.
"""
    write_text(out_dir / "section4_results_paragraphs.md", paragraphs)


def write_diagnostic_payoff(out_dir: Path) -> None:
    text = """# Diagnostic Payoff Section Draft

## 4.6 Failure diagnosis
We use the mechanism audit to separate endpoint symptoms from inferred latent-stage failures. Endpoint modes describe what went wrong in the output; latent modes describe where the learned transformation appears to fail. In the merged 4+1 taxonomy, the conceptual diagonal is strong but not trivial: Program -> Program has row fraction `0.877`, Dosage -> Dosage `0.694`, and Decoder -> Decoder `0.619`, with mean diagonal around `0.544`.

The off-diagonal patterns are as informative as the diagonals. Endpoint Refinement / Edge-Selection Error maps most often to Latent Program / Parallel Failure (`0.399`), indicating that some apparent local edit mistakes originate upstream. Endpoint Nonresponsive / Collapse maps most often to Latent Refinement / Residual Failure (`0.681`), suggesting that flat endpoint behavior may reflect failed residual realization rather than only off-manifold decoding. These are proxy-based diagnostic labels, not human chemistry annotations.

## 4.7 Adaptive alpha and top-k as appendix-support
Adaptive alpha is a weak-control diagnostic. The oracle alpha upper bound improves official retro accuracy from `0.6441` to `0.6902`, but the GT-free selector reaches only `0.6481` with 20 rescues and 0 breaks. This shows that dosage can repair some over/under-dosed residuals, but does not fix program errors or wrong residual directions. The decomposition path itself is audit-time because it uses `z_target`, so adaptive alpha should not be framed as a deployable inference method.

Top-k residual trajectory and S0 node-noise candidate generation should also remain appendix-only. The reported top-1 baseline is `0.6441`; residual trajectory plus S0 node noise reaches top-5 `0.7012` with oracle `0.7102`. This is a non-autoregressive graph candidate-ranking sanity check, not a SMILES beam-search comparison or leaderboard claim.
"""
    write_text(out_dir / "diagnostic_payoff_section_draft.md", text)


def write_reviewer_notes(out_dir: Path) -> None:
    text = """# Reviewer Defense Notes

1. **Are the interventions deployable?** No. Decomposition interventions use `z_target` to define the endpoint direction and are audit-time counterfactuals, not inference-time procedures.

2. **Is this just probing?** No. The evidence includes counterfactual decoding, component ablation, rescue/suppress interventions, residual controls, boundary crossing, decoder-gradient alignment, and dosage response, in addition to readouts.

3. **Why unified?** Update-level audits require a shared movement geometry. Split models can align endpoint states, but they do not provide the same common displacement field for studying `Delta z_parallel` and `Delta z_perp`.

4. **Why focus on retro?** The audit geometry is bidirectional, but the bottleneck is asymmetric. Forward is saturated/source-supported and serves as a control; retro exposes inverse ambiguity and residual refinement.

5. **Is residual just class/template?** No. Prototype, same-class/bucket, random norm, token-shuffle, and sample-shuffle controls do not reproduce the true residual effect.

6. **Is this real chemical mechanism?** No. It is a model-side mechanism audit of learned transformations and decoder realization, not a claim about wet-lab mechanism.

7. **Are failure modes ground truth?** No. They are automatic proxy-based diagnostic labels. They are useful for aggregate audit and example selection, but individual examples require manual review.

8. **Is top-k fair versus SMILES beam?** No. It is a non-autoregressive graph candidate-ranking sanity check and belongs in the appendix, not as a beam-search or leaderboard comparison.
"""
    write_text(out_dir / "reviewer_defense_notes.md", text)


def write_arch_inventory(out_dir: Path) -> None:
    rows = [
        ["K=0 / no URF update", "partial", _src(DIRS["functional"] / "sample_predictions.csv"), "no_update variant official accuracy available", "main/appendix", "Answers whether update displacement matters."],
        ["split vs unified", "yes", _src(DIRS["unified_split"] / "unified_vs_split_summary.md"), "transport/retrieval/readout comparisons available", "main concise + appendix", "Answers why unified substrate is needed."],
        ["no adapter", "unclear", "experiments directories contain adapter/non-adapter checkpoints but no polished audit table found", "not enough", "future optional", "Would answer adapter-specificity concern."],
        ["reaction class token", "partial", "experiments with rxn_class_token_prepend checkpoints exist; no integrated result table found", "not enough", "future optional", "Would answer conditioning-token dependence."],
        ["no joint training", "partial", "forward-only/retro-weighted experiment checkpoints exist; no full audit table found", "not enough", "future optional", "Would answer whether bidirectional joint training is required."],
        ["no endpoint alignment", "no", "not found in current outputs", "missing", "do not block", "Would isolate endpoint supervision pressure."],
        ["no decoder anchor", "no", "not found in current outputs", "missing", "do not block", "Would address decoder shortcut/anchor reliance."],
        ["bidirectional cycle signature", "yes", _src(DIRS["cycle"] / "bidirectional_cycle_signature_final_note.md"), "cycle signature readouts and risk metrics available", "appendix", "Supports bidirectional substrate claim."],
    ]
    pd.DataFrame(rows, columns=["ablation", "exists", "location", "key_numbers_or_status", "recommended_use", "reviewer_question_answered"]).to_csv(out_dir / "architecture_ablation_inventory.csv", index=False)
    write_text(out_dir / "architecture_ablation_inventory.md", markdown_table(["ablation", "exists", "location", "status", "use", "reviewer question"], rows) + "\n")


def write_bootstrap_summaries(out_dir: Path, ci_summary: pd.DataFrame) -> None:
    key = key_number_table(ci_summary)
    write_text(out_dir / "bootstrap_ci_key_numbers.md", "# Bootstrap CI Key Numbers\n\n" + key)
    if ci_summary.empty:
        text = "# Bootstrap CI Summary\n\nNo CI rows generated.\n"
    else:
        counts = ci_summary.groupby("ci_table").size().reset_index(name="num_rows")
        text = "# Bootstrap CI Summary\n\nPaired/sample bootstrap resamples test samples with replacement. Edge-level metrics are first aggregated to sample means when sample IDs are available. Counts such as rescued/broken are represented as bootstrap means of sample-level indicators unless a table explicitly reports aggregate-only availability.\n\n"
        text += markdown_table(["CI table", "rows"], counts.values.tolist()) + "\n"
    write_text(out_dir / "bootstrap_ci_summary.md", text)


def main() -> None:
    args = parse_args()
    apply_run_root_overrides(args.run_root)
    out_dir = ensure_dir(args.output_dir)
    write_disclaimer(out_dir)
    write_protocol(out_dir)
    ci = save_ci_tables(out_dir, reps=int(args.bootstrap_reps), seed=int(args.seed))
    write_bootstrap_summaries(out_dir, ci)
    write_section_structure(out_dir)
    write_forward_asymmetry(out_dir)
    write_residual_origin(out_dir)
    write_diagnostic_payoff(out_dir)
    write_reviewer_notes(out_dir)
    write_arch_inventory(out_dir)
    print(f"Saved paper results polishing outputs to {out_dir}")


if __name__ == "__main__":
    main()
