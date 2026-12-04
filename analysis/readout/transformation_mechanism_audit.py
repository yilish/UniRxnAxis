from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_ROOT = ROOT / "analysis" / "readout" / "outputs"
DEFAULT_OUT = OUT_ROOT / "uspto50k_urf_k1_transformation_mechanism_audit"


@dataclass(frozen=True)
class Sources:
    delta_z: Path = OUT_ROOT / "uspto50k_urf_k1_delta_z_analysis" / "delta_z_metrics.csv"
    parallel_residual: Path = OUT_ROOT / "uspto50k_urf_k1_parallel_vs_residual" / "metrics.csv"
    stage_decode: Path = OUT_ROOT / "uspto50k_urf_k1_intermediate_state_decode" / "stage_decode_metrics.csv"
    stage_struct: Path = OUT_ROOT / "uspto50k_urf_k1_intermediate_state_decode" / "stage_structural_proxy_metrics.csv"
    perp_path: Path = OUT_ROOT / "uspto50k_urf_k1_intermediate_state_decode" / "perp_path_metrics.csv"
    cycle_retrieval: Path = OUT_ROOT / "uspto50k_urf_k1_cycle_transport" / "retrieval_metrics.csv"
    unified_transport: Path = OUT_ROOT / "uspto50k_unified_vs_split_observation_window" / "transport_metrics_unified.csv"
    split_transport: Path = OUT_ROOT / "uspto50k_unified_vs_split_observation_window" / "transport_metrics_split_aligned.csv"
    prototype: Path = OUT_ROOT / "uspto50k_urf_k1_prototype_shortcut" / "prototype_replacement_metrics.csv"
    residual_steering: Path = OUT_ROOT / "uspto50k_urf_k1_residual_steering" / "residual_steering_metrics.csv"
    local_steering: Path = OUT_ROOT / "uspto50k_urf_k1_local_subspace_steering" / "local_subspace_steering_metrics.csv"
    node_enrichment: Path = OUT_ROOT / "uspto50k_urf_k1_node_residual_audit" / "node_enrichment_metrics.csv"
    node_center: Path = OUT_ROOT / "uspto50k_urf_k1_node_residual_audit" / "node_center_detection_metrics.csv"
    node_topk: Path = OUT_ROOT / "uspto50k_urf_k1_node_residual_audit" / "node_topk_hit_metrics.csv"
    node_grouped: Path = OUT_ROOT / "uspto50k_urf_k1_node_residual_audit" / "node_grouped_audit_metrics.csv"
    node_uncertainty_metrics: Path = OUT_ROOT / "uspto50k_urf_k1_node_residual_audit" / "node_uncertainty_metrics.csv"
    node_uncertainty_features: Path = OUT_ROOT / "uspto50k_urf_k1_node_residual_audit" / "node_uncertainty_features.csv"
    faith_ablation: Path = OUT_ROOT / "uspto50k_urf_k1_mechanism_card_faithfulness" / "topk_residual_atom_ablation_metrics.csv"
    causal_baselines: Path = OUT_ROOT / "uspto50k_urf_k1_mechanism_card_causal_audit" / "causal_explanation_baseline_comparison.csv"
    rescue: Path = OUT_ROOT / "uspto50k_urf_k1_mechanism_card_causal_audit" / "topk_rescue_metrics.csv"
    card_grouped: Path = OUT_ROOT / "uspto50k_urf_k1_mechanism_card_causal_audit" / "card_faithfulness_grouped_metrics.csv"
    card_scores: Path = OUT_ROOT / "uspto50k_urf_k1_mechanism_card_causal_audit" / "card_faithfulness_scores.csv"
    card_manifest: Path = OUT_ROOT / "uspto50k_urf_k1_mechanism_card_causal_audit" / "mechanism_card_v2_manifest.csv"
    morphology: Path = OUT_ROOT / "uspto50k_urf_k1_morphology_decomposition" / "morphology_structural_proxy_metrics.csv"
    wrong_axis_transport: Path = OUT_ROOT / "uspto50k_urf_k1_wrong_axis_falsification" / "wrong_axis_transport_metrics.csv"
    wrong_axis_functional: Path = OUT_ROOT / "uspto50k_urf_k1_wrong_axis_falsification" / "wrong_axis_functional_metrics.csv"


def read_csv(path: Path, missing: list[str]) -> pd.DataFrame:
    if not path.exists():
        missing.append(str(path))
        return pd.DataFrame()
    return pd.read_csv(path)


def metric_value(df: pd.DataFrame, filters: dict[str, Any], column: str, default: float | None = None) -> float | None:
    if df.empty or column not in df:
        return default
    mask = pd.Series(True, index=df.index)
    for key, value in filters.items():
        if key not in df:
            return default
        if isinstance(value, (list, tuple, set)):
            mask &= df[key].isin(value)
        else:
            mask &= df[key].astype(str).eq(str(value)) if df[key].dtype == object else df[key].eq(value)
    rows = df.loc[mask, column].dropna()
    if rows.empty:
        return default
    return float(rows.iloc[0])


def pct(x: Any, digits: int = 1) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "NA"
    return f"{100 * float(x):.{digits}f}%"


def num(x: Any, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "NA"
    return f"{float(x):.{digits}f}"


def md_table(df: pd.DataFrame, columns: list[str] | None = None) -> str:
    if columns is not None:
        df = df[columns]
    if df.empty:
        return "_No rows available._\n"
    rows = df.fillna("NA").astype(str).values.tolist()
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    out += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(out) + "\n"


def write_md(path: Path, title: str, body: str) -> None:
    path.write_text(f"# {title}\n\n{body.rstrip()}\n", encoding="utf-8")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def source_list(*paths: Path) -> str:
    return "; ".join(rel(p) for p in paths if p.exists())


def make_registry(data: dict[str, pd.DataFrame], s: Sources, out_dir: Path, missing: list[str]) -> pd.DataFrame:
    delta = data["delta_z"]
    pr = data["parallel_residual"]
    stage = data["stage_decode"]
    struct = data["stage_struct"]
    unified = data["unified_transport"]
    split = data["split_transport"]
    proto = data["prototype"]
    node_grouped = data["node_grouped"]
    node_center = data["node_center"]
    node_topk = data["node_topk"]
    card = data["card_grouped"]
    caus = data["causal_baselines"]
    rescue = data["rescue"]
    wrong_t = data["wrong_axis_transport"]
    wrong_f = data["wrong_axis_functional"]
    morph = data["morphology"]
    steering = data["residual_steering"]

    retro_delta = delta[delta.get("direction", pd.Series(dtype=str)).eq("retro")] if not delta.empty else pd.DataFrame()
    cos_retro = retro_delta["cosine_alignment"].mean() if "cosine_alignment" in retro_delta else np.nan
    progress_retro = retro_delta["aligned_progress"].mean() if "aligned_progress" in retro_delta else np.nan
    perp_norm_retro = retro_delta["delta_perp_norm"].mean() if "delta_perp_norm" in retro_delta else np.nan
    s0 = metric_value(stage, {"direction": "retro", "stage": "s0"}, "official_accuracy")
    smid = metric_value(stage, {"direction": "retro", "stage": "smid"}, "official_accuracy")
    s1 = metric_value(stage, {"direction": "retro", "stage": "s1"}, "official_accuracy")
    residual_only = metric_value(pr, {"direction": "retro", "variant": "residual_only"}, "accuracy")
    parallel_only = metric_value(pr, {"direction": "retro", "variant": "parallel_only"}, "accuracy")
    no_update = metric_value(pr, {"direction": "retro", "variant": "no_update"}, "accuracy")
    smid_edit = metric_value(struct, {"direction": "retro", "stage": "smid"}, "edit_pair_f1")
    s1_edit = metric_value(struct, {"direction": "retro", "stage": "s1"}, "edit_pair_f1")
    smid_center = metric_value(struct, {"direction": "retro", "stage": "smid"}, "center_atom_f1")
    s1_center = metric_value(struct, {"direction": "retro", "stage": "s1"}, "center_atom_f1")
    perp_transport_auc = metric_value(unified, {"object_name": "delta_z_perp"}, "roc_auc")
    split_dz_auc = metric_value(split, {"object_name": "delta_z"}, "roc_auc")
    proto_class_mean = metric_value(proto, {"variant": "class_mean_prototype", "group_type": "reaction_class", "group_value": "3"}, "target_accuracy")
    perp_mass = metric_value(node_grouped, {"direction": "retro", "group_type": "all", "group_value": "all"}, "perp_center_mass_ratio")
    par_mass = metric_value(node_grouped, {"direction": "retro", "group_type": "all", "group_value": "all"}, "parallel_center_mass_ratio")
    perp_auroc = metric_value(node_center, {"direction": "retro", "component": "perp", "target_label": "reaction_center_atom"}, "auroc")
    perp_top3 = metric_value(node_topk, {"direction": "retro", "component": "perp", "target_label": "reaction_center_atom", "k": 3}, "hit_rate")
    card_k3 = card[(card.get("group_type", pd.Series(dtype=str)).eq("all")) & (card.get("group_value", pd.Series(dtype=str)).eq("all")) & (card.get("k", pd.Series(dtype=int)).eq(3))]
    edit_drop = float(card_k3["edit_pair_f1_drop"].iloc[0]) if not card_k3.empty else np.nan
    edit_gain = float(card_k3["edit_pair_f1_gain"].iloc[0]) if not card_k3.empty else np.nan
    best_unc = data["node_uncertainty_metrics"]
    node_clf = metric_value(best_unc, {"direction": "retro", "feature": "node_geometry", "target": "official_wrong_cv_logistic"}, "auroc")
    baseline_clf = metric_value(best_unc, {"direction": "retro", "feature": "baseline_size_class", "target": "official_wrong_cv_logistic"}, "auroc")
    max_suppress = steering["selective_delta_vs_beta0"].min() if "selective_delta_vs_beta0" in steering else np.nan
    growth = morph[
        (morph.get("direction", pd.Series(dtype=str)).eq("retro"))
        & (morph.get("variant_family", pd.Series(dtype=str)).eq("component_only"))
        & (morph.get("variant", pd.Series(dtype=str)).eq("growth"))
    ]
    growth_formed = float(growth["formed_f1"].iloc[0]) if not growth.empty and "formed_f1" in growth else np.nan
    true_res_auc = metric_value(wrong_t, {"axis_family": "true_axis", "object_name": "delta_z_perp"}, "roc_auc")
    random_res_auc = metric_value(wrong_t, {"axis_family": "random_axis", "object_name": "delta_z_perp"}, "roc_auc")
    true_parallel = metric_value(wrong_f, {"axis_family": "true_axis", "variant": "parallel_only", "group": "global"}, "official_accuracy")
    random_parallel = metric_value(wrong_f, {"axis_family": "random_axis", "variant": "parallel_only", "group": "global"}, "official_accuracy")

    rows = [
        ("C1", "URF makes transformation observable rather than only endpoint output.", "geometry", "trusted_H5", source_list(s.delta_z, s.stage_decode), f"Artifacts expose S0, S1, Δz=S1-S0, and Smid; retro endpoint S1 official={pct(s1)}.", "Smid is a decomposition counterfactual, not a natural training state.", "main_text"),
        ("C2", "Δz strongly aligns with oracle endpoint direction g.", "geometry", "trusted_H5", source_list(s.delta_z), f"retro mean cos(Δz,g)={num(cos_retro)}, aligned progress={num(progress_retro)}, ||Δz_perp||={num(perp_norm_retro)}.", "g uses oracle target only as an analysis reference.", "main_figure"),
        ("C3", "Δz_parallel behaves like endpoint-aligned program / commitment.", "functional_ablation", "trusted_H5", source_list(s.parallel_residual, s.stage_decode), f"retro parallel_only official={pct(parallel_only)} vs no_update={pct(no_update)}; Smid official={pct(smid)}.", "Parallel alone is weak and incomplete in retro.", "main_figure"),
        ("C4", "Δz_perp behaves like instance-specific refinement residual.", "functional_ablation", "trusted_H5", source_list(s.parallel_residual, s.perp_path), f"retro residual_only official={pct(residual_only)}; Smid->S1 edit F1 {num(smid_edit)}->{num(s1_edit)}.", "Residual contains refinement and some endpoint information; not exclusive.", "main_text"),
        ("C5", "Smid = S0 + Δz_parallel improves broad edit pattern.", "stage_decode", "trusted_H5", source_list(s.stage_decode, s.stage_struct), f"retro S0 official={pct(s0)} to Smid={pct(smid)}; edit F1 improves to {num(smid_edit)}.", "Broad edit improvement is modest relative to S1.", "main_figure"),
        ("C6", "S1 = Smid + Δz_perp completes local edit / center refinement.", "stage_decode", "trusted_H5", source_list(s.stage_decode, s.stage_struct), f"retro Smid->S1 official {pct(smid)}->{pct(s1)}; center F1 {num(smid_center)}->{num(s1_center)}.", "Completion is empirical decoder behavior, not a proof of full chemical mechanism.", "main_figure"),
        ("C7", "Δz_perp is functionally important in retro.", "functional_ablation", "trusted_H5", source_list(s.parallel_residual), f"retro residual_only={pct(residual_only)} vs parallel_only={pct(parallel_only)} and no_update={pct(no_update)}.", "Residual-only is close to but below full S1.", "main_text"),
        ("C8", "Δz_perp is strongest paired transport object in unified model.", "transport", "trusted_H5", source_list(s.cycle_retrieval, s.unified_transport), f"unified Δz_perp transport AUROC={num(perp_transport_auc)}.", "Wrong-axis falsification limits raw transport as a uniqueness claim.", "main_figure"),
        ("C9", "Split models can align states but not recover update-level mechanism.", "transport", "trusted_H5", source_list(s.unified_transport, s.split_transport), f"split aligned Δz AUROC={num(split_dz_auc)} while states align strongly.", "This compares observation windows, not training quality.", "main_text"),
        ("C10", "Δz_perp is not reducible to coarse class prototype.", "prototype_falsification", "trusted_H5", source_list(s.prototype), f"class_mean prototype target acc for class 3={pct(proto_class_mean)} vs full retro={pct(s1)}.", "Prototype/subspace replacements recover partial shortcuts only.", "appendix"),
        ("C11", "ΔH_perp mass is enriched at reaction-center/edit atoms.", "node_level_audit", "trusted_H5", source_list(s.node_grouped, s.node_center), f"retro center mass: perp={num(perp_mass)}, parallel={num(par_mass)}; perp center AUROC={num(perp_auroc)}.", "Parallel/total selectors are also strong on top-k ranking.", "main_figure"),
        ("C12", "ΔH_perp highlighted atoms are moderately causally faithful.", "causal_faithfulness", "trusted_H5", source_list(s.causal_baselines, s.rescue, s.card_grouped), f"k=3 topk_perp edit drop={num(edit_drop)}, rescue gain={num(edit_gain)}.", "Moderate, partial, and not exclusive causal faithfulness.", "main_figure"),
        ("C13", "Node geometry has moderate uncertainty / error signal.", "uncertainty", "trusted_H5", source_list(s.node_uncertainty_metrics, s.node_uncertainty_features), f"retro node_geometry AUROC={num(node_clf)} vs size/class baseline={num(baseline_clf)}.", "Risk signal is useful but far from decisive.", "discussion"),
        ("C14", "Steering is weak / local / context-bound, not strong global control.", "steering_boundary", "trusted_H5", source_list(s.residual_steering, s.local_steering), f"largest selective suppression Δ={num(max_suppress)}; positive steering is weaker in prior summary.", "Best interpreted as suppressive/local residual control.", "discussion"),
        ("C15", "Morphology decomposition shows retro growth/formed-bond signal but not clean modules.", "stage_decode", "trusted_H5", source_list(s.morphology), f"retro growth-only formed F1={num(growth_formed)}.", "Morphology masks are coupled and not independent modules.", "appendix"),
        ("C16", "Wrong-axis result: TRUE axis is special for semantic decomposition, not for maximum residual transport.", "prototype_falsification", "trusted_H5", source_list(s.wrong_axis_transport, s.wrong_axis_functional), f"Δz_perp AUROC true={num(true_res_auc)}, random={num(random_res_auc)}; parallel_only true={pct(true_parallel)}, random={pct(random_parallel)}.", "Raw residual transport alone is not sufficient evidence.", "appendix"),
    ]
    df = pd.DataFrame(rows, columns=["claim_id", "claim_text", "evidence_type", "trusted_status", "primary_files", "key_numbers", "caveat", "recommended_location"])
    if missing:
        df.loc[len(df)] = ["MISSING", "Missing input artifacts recorded during aggregation.", "uncertainty", "excluded", "; ".join(missing), "No recomputation performed.", "Missing files should be regenerated only by the original trusted eval path.", "internal_only"]
    df.to_csv(out_dir / "transformation_evidence_registry.csv", index=False)
    write_md(out_dir / "transformation_evidence_registry.md", "Transformation Evidence Registry", md_table(df))
    return df


def make_summary_table(data: dict[str, pd.DataFrame], s: Sources, out_dir: Path) -> pd.DataFrame:
    stage = data["stage_decode"]
    struct = data["stage_struct"]
    delta = data["delta_z"]
    pr = data["parallel_residual"]
    node_grouped = data["node_grouped"]
    card = data["card_grouped"]
    unc = data["node_uncertainty_metrics"]
    steer = data["residual_steering"]
    retro_delta = delta[delta.get("direction", pd.Series(dtype=str)).eq("retro")] if not delta.empty else pd.DataFrame()
    k3 = card[(card.get("group_type", pd.Series(dtype=str)).eq("all")) & (card.get("group_value", pd.Series(dtype=str)).eq("all")) & (card.get("k", pd.Series(dtype=int)).eq(3))]
    best_supp = steer[(steer.get("beta", pd.Series(dtype=float)).eq(-1.0)) & (steer.get("variant", pd.Series(dtype=str)).eq("global"))] if not steer.empty else pd.DataFrame()
    if not best_supp.empty and "target_delta_vs_beta0" in best_supp:
        idx = best_supp["target_delta_vs_beta0"].idxmin()
        steering_effect = float(best_supp.loc[idx, "target_delta_vs_beta0"])
    else:
        steering_effect = np.nan

    rows = [
        ("Layer 0: Endpoint output", "Official full retro endpoint", "official full accuracy", pct(metric_value(stage, {"direction": "retro", "stage": "s1"}, "official_accuracy")), source_list(s.stage_decode), "Endpoint output quality after the full URF update."),
        ("Layer 0: Endpoint output", "Endpoint correctness labels", "endpoint correctness", pct(metric_value(stage, {"direction": "retro", "stage": "s1"}, "official_accuracy")), source_list(s.stage_decode), "Same official blind correctness used as endpoint target."),
        ("Layer 1: Actual update", "Δz = S1 - S0", "cos(Δz,g)", num(retro_delta["cosine_alignment"].mean() if "cosine_alignment" in retro_delta else np.nan), source_list(s.delta_z), "Observed model update alignment to oracle endpoint direction."),
        ("Layer 1: Actual update", "Δz = S1 - S0", "aligned progress", num(retro_delta["aligned_progress"].mean() if "aligned_progress" in retro_delta else np.nan), source_list(s.delta_z), "Signed progress along endpoint direction."),
        ("Layer 1: Actual update", "Δz = S1 - S0", "||Δz_perp||", num(retro_delta["delta_perp_norm"].mean() if "delta_perp_norm" in retro_delta else np.nan), source_list(s.delta_z), "Residual update magnitude after endpoint-aligned projection."),
        ("Layer 2: Program component", "Δz_parallel", "parallel_only official", pct(metric_value(pr, {"direction": "retro", "variant": "parallel_only"}, "accuracy")), source_list(s.parallel_residual), "Endpoint-aligned component alone."),
        ("Layer 2: Program component", "Smid", "Smid official", pct(metric_value(stage, {"direction": "retro", "stage": "smid"}, "official_accuracy")), source_list(s.stage_decode), "Counterfactual midpoint after parallel component."),
        ("Layer 2: Program component", "Smid", "Smid edit-pair F1", num(metric_value(struct, {"direction": "retro", "stage": "smid"}, "edit_pair_f1")), source_list(s.stage_struct), "Broad edit state after program component."),
        ("Layer 2: Program component", "Smid", "Smid center F1", num(metric_value(struct, {"direction": "retro", "stage": "smid"}, "center_atom_f1")), source_list(s.stage_struct), "Reaction-center proxy after program component."),
        ("Layer 3: Refinement component", "Δz_perp", "residual_only official", pct(metric_value(pr, {"direction": "retro", "variant": "residual_only"}, "accuracy")), source_list(s.parallel_residual), "Residual component alone."),
        ("Layer 3: Refinement component", "S1", "S1 official", pct(metric_value(stage, {"direction": "retro", "stage": "s1"}, "official_accuracy")), source_list(s.stage_decode), "Full endpoint after program plus refinement."),
        ("Layer 3: Refinement component", "S1", "S1 edit-pair F1", num(metric_value(struct, {"direction": "retro", "stage": "s1"}, "edit_pair_f1")), source_list(s.stage_struct), "Local edit completion."),
        ("Layer 3: Refinement component", "S1", "S1 center F1", num(metric_value(struct, {"direction": "retro", "stage": "s1"}, "center_atom_f1")), source_list(s.stage_struct), "Center refinement completion."),
        ("Layer 3: Refinement component", "Residual steering", "suppression effect", num(steering_effect), source_list(s.residual_steering), "Strongest negative target effect; positive control is weaker/context-bound."),
        ("Layer 4: Atom-level audit", "ΔH_perp", "center mass ratio", num(metric_value(node_grouped, {"direction": "retro", "group_type": "all", "group_value": "all"}, "perp_center_mass_ratio")), source_list(s.node_grouped), "Mass localization at edit/center atoms."),
        ("Layer 4: Atom-level audit", "top-k suppress", "top-k faithfulness drop", num(float(k3["edit_pair_f1_drop"].iloc[0]) if not k3.empty else np.nan), source_list(s.card_grouped), "Necessity proxy: suppress high residual atoms."),
        ("Layer 4: Atom-level audit", "top-k rescue", "top-k rescue gain", num(float(k3["edit_pair_f1_gain"].iloc[0]) if not k3.empty else np.nan), source_list(s.card_grouped), "Partial sufficiency proxy: add top residual atoms to Smid."),
        ("Layer 4: Atom-level audit", "node geometry", "AUROC for error prediction", num(metric_value(unc, {"direction": "retro", "feature": "node_geometry", "target": "official_wrong_cv_logistic"}, "auroc")), source_list(s.node_uncertainty_metrics), "Internal risk signal, moderate."),
    ]
    df = pd.DataFrame(rows, columns=["layer", "observable", "metric", "value", "primary_file", "interpretation"])
    df.to_csv(out_dir / "transformation_level_summary_table.csv", index=False)
    body = "This table answers what the S0 -> S1 transformation makes observable.\n\n" + md_table(df)
    write_md(out_dir / "transformation_level_summary.md", "Transformation-Level Summary", body)
    return df


def make_stage_panel(data: dict[str, pd.DataFrame], s: Sources, out_dir: Path) -> pd.DataFrame:
    stage = data["stage_decode"]
    struct = data["stage_struct"]
    retro = pd.merge(
        stage[stage["direction"].eq("retro")],
        struct[struct["direction"].eq("retro")],
        on=["direction", "stage"],
        how="outer",
    )
    order = ["s0", "smid", "s1"]
    retro["stage"] = pd.Categorical(retro["stage"], categories=order, ordered=True)
    retro = retro.sort_values("stage")
    cols = ["direction", "stage", "official_accuracy", "edit_count_match", "edit_pair_f1", "formed_f1", "center_atom_f1"]
    out = retro[cols].copy()
    out.to_csv(out_dir / "program_refinement_stage_metrics.csv", index=False)

    metrics = [
        ("official_accuracy", "Official"),
        ("edit_pair_f1", "Edit-pair F1"),
        ("formed_f1", "Formed F1"),
        ("center_atom_f1", "Center F1"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.2), sharey=True)
    colors = ["#4C78A8", "#F58518", "#54A24B"]
    for ax, (col, title) in zip(axes, metrics):
        vals = [float(out[out["stage"].astype(str).eq(st)][col].iloc[0]) for st in order]
        ax.bar(["S0", "Smid", "S1"], vals, color=colors, edgecolor="#333333", linewidth=0.5)
        ax.set_title(title)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", alpha=0.25)
        for i, val in enumerate(vals):
            ax.text(i, val + 0.02, num(val, 2), ha="center", va="bottom", fontsize=8)
    axes[0].set_ylabel("Metric value")
    fig.suptitle("RETRO program/refinement stage hierarchy")
    fig.tight_layout()
    fig.savefig(out_dir / "program_refinement_stage_plot.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    s0_edit = metric_value(out, {"stage": "s0"}, "edit_pair_f1")
    smid_edit = metric_value(out, {"stage": "smid"}, "edit_pair_f1")
    s1_edit = metric_value(out, {"stage": "s1"}, "edit_pair_f1")
    smid_center = metric_value(out, {"stage": "smid"}, "center_atom_f1")
    s1_center = metric_value(out, {"stage": "s1"}, "center_atom_f1")
    body = (
        f"- RETRO S0 -> Smid raises official accuracy from {pct(metric_value(out, {'stage': 's0'}, 'official_accuracy'))} "
        f"to {pct(metric_value(out, {'stage': 'smid'}, 'official_accuracy'))} and edit-pair F1 from {num(s0_edit)} to {num(smid_edit)}.\n"
        f"- Smid -> S1 is the large local refinement step: official accuracy reaches {pct(metric_value(out, {'stage': 's1'}, 'official_accuracy'))}, "
        f"edit-pair F1 reaches {num(s1_edit)}, and center F1 moves {num(smid_center)} -> {num(s1_center)}.\n"
        "- Interpretation: Smid is closer to the broad edit state, while Δz_perp supplies most of the local completion.\n\n"
        + md_table(out)
    )
    write_md(out_dir / "program_refinement_stage_summary.md", "Program vs Refinement Stage Panel", body)
    return out


def make_endpoint_alignment_panel(data: dict[str, pd.DataFrame], s: Sources, out_dir: Path) -> pd.DataFrame:
    delta = data["delta_z"]
    pr = data["parallel_residual"]
    wrong_t = data["wrong_axis_transport"]
    wrong_f = data["wrong_axis_functional"]
    rows: list[dict[str, Any]] = []
    if not delta.empty:
        for direction, g in delta.groupby("direction"):
            rows.append({
                "section": "alignment",
                "direction": direction,
                "metric": "mean_cos_delta_g",
                "value": g["cosine_alignment"].mean(),
                "primary_file": rel(s.delta_z),
            })
            rows.append({
                "section": "alignment",
                "direction": direction,
                "metric": "mean_aligned_progress",
                "value": g["aligned_progress"].mean(),
                "primary_file": rel(s.delta_z),
            })
            rows.append({
                "section": "alignment",
                "direction": direction,
                "metric": "mean_delta_perp_norm",
                "value": g["delta_perp_norm"].mean(),
                "primary_file": rel(s.delta_z),
            })
    if not pr.empty:
        for _, row in pr.iterrows():
            rows.append({
                "section": "functional_split",
                "direction": row["direction"],
                "metric": row["variant"],
                "value": row["accuracy"],
                "primary_file": rel(s.parallel_residual),
            })
    if not wrong_t.empty:
        keep = wrong_t[wrong_t["object_name"].eq("delta_z_perp")]
        for _, row in keep.iterrows():
            rows.append({
                "section": "wrong_axis_transport",
                "direction": "retro",
                "metric": f"{row['axis_family']}_delta_z_perp_auc",
                "value": row["roc_auc"],
                "primary_file": rel(s.wrong_axis_transport),
            })
    if not wrong_f.empty:
        keep = wrong_f[(wrong_f["group"].eq("global")) & (wrong_f["variant"].isin(["parallel_only", "residual_only"]))]
        for _, row in keep.iterrows():
            rows.append({
                "section": "wrong_axis_functional",
                "direction": "retro",
                "metric": f"{row['axis_family']}_{row['variant']}_official",
                "value": row["official_accuracy"],
                "primary_file": rel(s.wrong_axis_functional),
            })
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "endpoint_alignment_metrics.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.4))
    cos = out[out["metric"].eq("mean_cos_delta_g")]
    axes[0].bar(cos["direction"], cos["value"], color=["#4C78A8", "#72B7B2"])
    axes[0].set_title("cos(Δz, g)")
    axes[0].set_ylim(0, 1.02)
    axes[0].grid(axis="y", alpha=0.25)
    retro_split = out[(out["section"].eq("functional_split")) & (out["direction"].eq("retro"))]
    order = ["no_update", "parallel_only", "residual_only", "full"]
    retro_split = retro_split.set_index("metric").reindex(order).reset_index()
    axes[1].bar(retro_split["metric"], retro_split["value"], color=["#B279A2", "#F58518", "#54A24B", "#4C78A8"])
    axes[1].set_title("RETRO functional split")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].set_ylim(0, 0.72)
    axes[1].grid(axis="y", alpha=0.25)
    wt = out[out["section"].eq("wrong_axis_transport")].copy()
    wt["axis"] = wt["metric"].str.replace("_delta_z_perp_auc", "", regex=False)
    axes[2].bar(wt["axis"], wt["value"], color="#E45756")
    axes[2].set_title("Wrong-axis Δz_perp transport")
    axes[2].tick_params(axis="x", rotation=45)
    axes[2].set_ylim(0, 1.02)
    axes[2].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "endpoint_alignment_plot.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    body = (
        "- The actual update Δz is strongly endpoint-aligned, but the residual has measurable norm after projecting out the oracle endpoint direction.\n"
        "- In RETRO, the true-axis functional split keeps a nontrivial parallel-only midpoint and a strong but incomplete residual-only path.\n"
        "- Wrong-axis caveat: TRUE axis is not the maximum residual-transport axis; its value is semantic decomposition, not raw transport maximization.\n\n"
        + md_table(out)
    )
    write_md(out_dir / "endpoint_alignment_summary.md", "Endpoint-Aligned vs Residual Geometry", body)
    return out


def make_atom_audit_panel(data: dict[str, pd.DataFrame], s: Sources, out_dir: Path) -> pd.DataFrame:
    grouped = data["node_grouped"]
    center = data["node_center"]
    topk = data["node_topk"]
    caus = data["causal_baselines"]
    rescue = data["rescue"]
    rows: list[dict[str, Any]] = []
    global_group = grouped[
        (grouped.get("direction", pd.Series(dtype=str)).eq("retro"))
        & (grouped.get("group_type", pd.Series(dtype=str)).eq("all"))
        & (grouped.get("group_value", pd.Series(dtype=str)).eq("all"))
    ]
    for comp in ["perp", "parallel", "total"]:
        if not global_group.empty:
            rows.append({
                "panel": "A_localization",
                "selector": f"deltaH_{comp}",
                "metric": "center_mass_ratio",
                "value": float(global_group[f"{comp}_center_mass_ratio"].iloc[0]),
                "control_or_note": "mass on reaction-center/edit atoms",
            })
        rows.append({
            "panel": "A_localization",
            "selector": f"deltaH_{comp}",
            "metric": "center_AUROC",
            "value": metric_value(center, {"direction": "retro", "component": comp, "target_label": "reaction_center_atom"}, "auroc"),
            "control_or_note": "node ranking",
        })
        rows.append({
            "panel": "A_localization",
            "selector": f"deltaH_{comp}",
            "metric": "center_AUPRC",
            "value": metric_value(center, {"direction": "retro", "component": comp, "target_label": "reaction_center_atom"}, "auprc"),
            "control_or_note": "node ranking",
        })
        rows.append({
            "panel": "A_localization",
            "selector": f"deltaH_{comp}",
            "metric": "top3_center_hit",
            "value": metric_value(topk, {"direction": "retro", "component": comp, "target_label": "reaction_center_atom", "k": 3}, "hit_rate"),
            "control_or_note": "top-k hit",
        })
    for selector in ["topk_perp", "topk_parallel", "topk_total", "random_active", "random_noncenter", "high_degree"]:
        sub = caus[(caus.get("variant_type", pd.Series(dtype=str)).eq("suppress")) & (caus.get("selector", pd.Series(dtype=str)).eq(selector)) & (caus.get("k", pd.Series(dtype=int)).eq(3))]
        if not sub.empty:
            row = sub.iloc[0]
            for metric in ["official_drop", "edit_pair_f1_drop", "formed_f1_drop", "center_atom_f1_drop"]:
                rows.append({"panel": "B_necessity", "selector": selector, "metric": metric, "value": row[metric], "control_or_note": "suppress top-k atoms"})
    for selector in ["topk_perp", "topk_parallel", "topk_total", "random_active", "random_noncenter", "high_degree"]:
        sub = rescue[(rescue.get("selector", pd.Series(dtype=str)).eq(selector)) & (rescue.get("k", pd.Series(dtype=int)).eq(3))]
        if not sub.empty:
            row = sub.iloc[0]
            for metric in ["official_gain", "edit_pair_f1_gain", "formed_f1_gain", "center_atom_f1_gain"]:
                rows.append({"panel": "C_partial_sufficiency", "selector": selector, "metric": metric, "value": row[metric], "control_or_note": "Smid + top-k atom rescue"})
    rows.append({
        "panel": "D_caveat",
        "selector": "deltaH_perp",
        "metric": "interpretation",
        "value": np.nan,
        "control_or_note": "Stage-specific audit; ΔH_parallel and ΔH_total selectors are also strong, so ΔH_perp is not an exclusive causal explanation.",
    })
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "atom_level_audit_summary_table.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.5))
    loc = out[(out["panel"].eq("A_localization")) & (out["metric"].eq("center_mass_ratio"))]
    axes[0].bar(loc["selector"], loc["value"], color=["#54A24B", "#F58518", "#4C78A8"])
    axes[0].set_title("Center mass ratio")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(axis="y", alpha=0.25)
    nec = out[(out["panel"].eq("B_necessity")) & (out["metric"].eq("edit_pair_f1_drop"))]
    axes[1].bar(nec["selector"], nec["value"], color="#E45756")
    axes[1].set_title("Suppress edit F1 drop, k=3")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].grid(axis="y", alpha=0.25)
    suf = out[(out["panel"].eq("C_partial_sufficiency")) & (out["metric"].eq("edit_pair_f1_gain"))]
    axes[2].bar(suf["selector"], suf["value"], color="#72B7B2")
    axes[2].set_title("Rescue edit F1 gain, k=3")
    axes[2].tick_params(axis="x", rotation=45)
    axes[2].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "atom_level_audit_plot.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    compact = out[out["metric"].isin(["center_mass_ratio", "center_AUROC", "top3_center_hit", "edit_pair_f1_drop", "formed_f1_drop", "center_atom_f1_drop", "edit_pair_f1_gain", "formed_f1_gain", "center_atom_f1_gain"])].copy()
    compact["value"] = compact["value"].map(lambda x: num(x) if pd.notna(x) else "NA")
    body = (
        "- Localization: ΔH_perp has higher center mass concentration, while parallel/total remain strong ranking controls.\n"
        "- Necessity: suppressing top-k ΔH_perp atoms causes a larger edit/formed/center degradation than random-active/noncenter controls.\n"
        "- Partial sufficiency: adding top-k ΔH_perp atoms to Smid rescues local edit behavior more than random rescue, but the rescue is partial.\n"
        "- Caveat: ΔH_perp cards are stage-specific audits, not complete or exclusive causal explanations.\n\n"
        + md_table(compact)
    )
    write_md(out_dir / "atom_level_audit_summary.md", "Atom-Level Mechanism Audit", body)
    return out


def cv_risk_curves(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    retro = features[features["direction"].eq("retro")].copy()
    if retro.empty or "final_correctness" not in retro:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), "node_uncertainty_features.csv lacks retro final_correctness."
    y = (1 - retro["final_correctness"].astype(int)).to_numpy()
    note = "Computed cross-validated logistic risk scores from geometry-only node_uncertainty_features.csv columns."
    try:
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import average_precision_score, roc_auc_score
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        excluded = {
            "sample_id", "direction", "final_correctness", "pred_smiles", "gt_smiles",
            "edit_pair_f1", "center_atom_f1", "formed_f1", "broken_f1", "confidence_margin",
        }
        safe_suffixes = (
            "_norm_sum", "_norm_mean", "_norm_max",
            "_top1_mass_ratio", "_top3_mass_ratio", "_top5_mass_ratio",
            "_entropy", "_gini",
        )
        safe_extra = {"parallel_perp_score_corr", "perp_parallel_norm_ratio"}
        num_cols = [
            c for c in retro.columns
            if c not in excluded
            and pd.api.types.is_numeric_dtype(retro[c])
            and c not in {"reaction_class", "bond_edit_count"}
            and (c.endswith(safe_suffixes) or c in safe_extra)
        ]
        base_num = [c for c in ["active_atom_count"] if c in retro]
        base_cat = [c for c in ["reaction_class"] if c in retro]
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)

        def predict(num_features: list[str], cat_features: list[str]) -> np.ndarray:
            transformers = []
            if num_features:
                transformers.append(("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num_features))
            if cat_features:
                transformers.append(("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_features))
            pre = ColumnTransformer(transformers)
            clf = LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear")
            pipe = Pipeline([("pre", pre), ("clf", clf)])
            return cross_val_predict(pipe, retro, y, cv=cv, method="predict_proba")[:, 1]

        risks = {
            "baseline_size_class": predict(base_num, base_cat),
            "node_geometry": predict(num_cols + base_num, base_cat),
        }
        metric_rows = []
        risk_rows = []
        curve_rows = []
        for model, risk in risks.items():
            metric_rows.append({"model": model, "auroc": roc_auc_score(y, risk), "auprc": average_precision_score(y, risk), "source": "computed_cv"})
            order_desc = np.argsort(-risk)
            for frac in [0.10, 0.20]:
                n = max(1, int(round(frac * len(y))))
                err = float(y[order_desc[:n]].mean())
                risk_rows.append({"model": model, "risk_slice": f"top_{int(frac*100)}pct_high_risk", "error_rate": err, "retained_accuracy": np.nan})
            order_asc = np.argsort(risk)
            for cov in [0.50, 0.70, 0.90]:
                n = max(1, int(round(cov * len(y))))
                acc = float(1 - y[order_asc[:n]].mean())
                risk_rows.append({"model": model, "risk_slice": f"lowest_risk_{int(cov*100)}pct_coverage", "error_rate": np.nan, "retained_accuracy": acc})
            for cov in np.linspace(0.1, 1.0, 19):
                n = max(1, int(round(cov * len(y))))
                acc = float(1 - y[order_asc[:n]].mean())
                curve_rows.append({"model": model, "coverage": cov, "retained_accuracy": acc})
        return pd.DataFrame(metric_rows), pd.DataFrame(risk_rows), pd.DataFrame(curve_rows), note
    except Exception as exc:  # pragma: no cover - fallback for minimal environments.
        numeric = ["perp_parallel_norm_ratio", "perp_norm_mean", "total_norm_mean", "perp_broken_atom_mass_ratio", "total_gini"]
        available = [c for c in numeric if c in retro]
        if not available:
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), f"Could not compute risk curves: {exc}"
        x = retro[available].replace([np.inf, -np.inf], np.nan).fillna(retro[available].median())
        risk = ((x - x.mean()) / x.std(ddof=0).replace(0, 1)).mean(axis=1).to_numpy()
        order_desc = np.argsort(-risk)
        order_asc = np.argsort(risk)
        metric_rows = [{"model": "node_geometry_composite", "auroc": np.nan, "auprc": np.nan, "source": f"fallback_no_sklearn:{exc}"}]
        risk_rows = []
        curve_rows = []
        for frac in [0.10, 0.20]:
            n = max(1, int(round(frac * len(y))))
            risk_rows.append({"model": "node_geometry_composite", "risk_slice": f"top_{int(frac*100)}pct_high_risk", "error_rate": float(y[order_desc[:n]].mean()), "retained_accuracy": np.nan})
        for cov in [0.50, 0.70, 0.90]:
            n = max(1, int(round(cov * len(y))))
            risk_rows.append({"model": "node_geometry_composite", "risk_slice": f"lowest_risk_{int(cov*100)}pct_coverage", "error_rate": np.nan, "retained_accuracy": float(1 - y[order_asc[:n]].mean())})
        for cov in np.linspace(0.1, 1.0, 19):
            n = max(1, int(round(cov * len(y))))
            curve_rows.append({"model": "node_geometry_composite", "coverage": cov, "retained_accuracy": float(1 - y[order_asc[:n]].mean())})
        return pd.DataFrame(metric_rows), pd.DataFrame(risk_rows), pd.DataFrame(curve_rows), f"Fallback composite risk because sklearn path failed: {exc}"


def make_trust_panel(data: dict[str, pd.DataFrame], s: Sources, out_dir: Path) -> pd.DataFrame:
    metrics = data["node_uncertainty_metrics"]
    feats = data["node_uncertainty_features"]
    retro = metrics[metrics.get("direction", pd.Series(dtype=str)).eq("retro")] if not metrics.empty else pd.DataFrame()
    single = retro[retro.get("target", pd.Series(dtype=str)).eq("official_wrong")].copy()
    single = single.dropna(subset=["auroc", "auprc"]) if not single.empty else single
    best = single.sort_values(["auroc", "auprc"], ascending=False).head(10)
    models = retro[retro.get("feature", pd.Series(dtype=str)).isin(["baseline_size_class", "node_geometry"])].copy()
    model_table = models.rename(columns={"feature": "model"})[["model", "target", "auroc", "auprc"]]
    cv_metrics, risk_rows, curve, note = cv_risk_curves(feats)
    cv_metrics = cv_metrics.rename(columns={"source": "target"})
    table = pd.concat([
        best[["feature", "target", "auroc", "auprc"]].rename(columns={"feature": "model"}),
        model_table,
        cv_metrics[["model", "target", "auroc", "auprc"]] if not cv_metrics.empty else pd.DataFrame(columns=["model", "target", "auroc", "auprc"]),
    ], ignore_index=True)
    table.to_csv(out_dir / "transformation_trust_metrics.csv", index=False)
    risk_rows.to_csv(out_dir / "transformation_trust_risk_ranking.csv", index=False)
    curve.to_csv(out_dir / "transformation_trust_curve_points.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    if not model_table.empty:
        plot_models = model_table[model_table["target"].str.contains("logistic", na=False)]
        axes[0].bar(plot_models["model"], plot_models["auroc"], color=["#F58518", "#4C78A8"])
        axes[0].set_title("Error prediction AUROC")
        axes[0].set_ylim(0.45, 0.75)
        axes[0].grid(axis="y", alpha=0.25)
    if not curve.empty:
        for model, g in curve.groupby("model"):
            axes[1].plot(g["coverage"], g["retained_accuracy"], marker="o", label=model)
        axes[1].set_title("Lowest-risk retained accuracy")
        axes[1].set_xlabel("Coverage")
        axes[1].set_ylabel("Retained accuracy")
        axes[1].set_ylim(0.55, 1.0)
        axes[1].grid(alpha=0.25)
        axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "transformation_trust_curve.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    body = (
        f"{note}\n\n"
        "Node-level residual geometry is a moderate error signal, not a definitive confidence estimator.\n\n"
        "## Error Prediction\n\n" + md_table(table.assign(auroc=table["auroc"].map(num), auprc=table["auprc"].map(num))) +
        "\n## Risk Ranking\n\n" + md_table(risk_rows.assign(error_rate=risk_rows["error_rate"].map(lambda x: pct(x) if pd.notna(x) else "NA"), retained_accuracy=risk_rows["retained_accuracy"].map(lambda x: pct(x) if pd.notna(x) else "NA")) if not risk_rows.empty else pd.DataFrame())
    )
    write_md(out_dir / "transformation_trust_summary.md", "Trust and Uncertainty Audit", body)
    return table


def make_gallery(data: dict[str, pd.DataFrame], s: Sources, out_dir: Path) -> pd.DataFrame:
    manifest = data["card_manifest"].copy()
    if manifest.empty:
        empty = pd.DataFrame(columns=["sample_id", "caption", "figure_path"])
        empty.to_csv(out_dir / "mechanism_card_gallery_manifest.csv", index=False)
        write_md(out_dir / "mechanism_card_gallery.md", "Mechanism Card v2 Gallery", "_No card manifest available._")
        return empty
    priority = [
        "correct_localized_high_necessity",
        "correct_localized_high_rescue",
        "wrong_mislocalized",
        "wrong_centerlocalized_edit_wrong",
        "bond3plus_hard",
        "class3_class6_representative",
    ]
    selected_rows = []
    for cat in priority:
        sub = manifest[manifest["card_category"].eq(cat)]
        if not sub.empty:
            selected_rows.append(sub.iloc[0])
    selected = pd.DataFrame(selected_rows).head(6).copy()
    captions = []
    for _, row in selected.iterrows():
        correctness = "correct" if str(row["card_category"]).startswith("correct") else "wrong"
        smid = f"Smid edit F1={num(row.get('smid_edit_f1'))}"
        s1 = f"S1 edit F1={num(row.get('s1_edit_f1'))}"
        faith = f"suppress edit drop={num(row.get('edit_pair_f1_drop'))}, rescue edit gain={num(row.get('edit_pair_f1_gain'))}"
        interp = "localized residual atoms mark decoder-facing local edit evidence" if correctness == "correct" else "card exposes a failure mode: localized or diffuse residual evidence does not guarantee endpoint correctness"
        captions.append(
            f"Sample {int(row['sample_id'])}: {correctness}; reaction_class={row['reaction_class']}, "
            f"bond_edit_count={row['bond_edit_count_bucket']}. {smid}; {s1}. "
            f"Top-3 residual atoms={row['top3_atoms']}; {faith}. Chemist-facing interpretation: {interp}."
        )
    selected["caption"] = captions
    selected.to_csv(out_dir / "mechanism_card_gallery_manifest.csv", index=False)

    md_parts = []
    for _, row in selected.iterrows():
        fig_path = Path(str(row["figure_path"]))
        md_parts.append(f"## Sample {int(row['sample_id'])}\n\n![sample {int(row['sample_id'])}]({rel(fig_path)})\n\n{row['caption']}\n")
    write_md(out_dir / "mechanism_card_gallery.md", "Mechanism Card v2 Gallery", "\n".join(md_parts))

    fig_paths = [Path(str(p)) for p in selected["figure_path"].tolist()]
    existing = [p for p in fig_paths if p.exists()]
    if existing:
        n = len(existing)
        cols = 3
        rows = math.ceil(n / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.2, rows * 3.4))
        axes_arr = np.array(axes).reshape(-1) if n > 1 else np.array([axes])
        for ax in axes_arr:
            ax.axis("off")
        for ax, path, (_, row) in zip(axes_arr, existing, selected.iterrows()):
            img = plt.imread(path)
            ax.imshow(img)
            ax.set_title(f"{row['card_category']} | sample {int(row['sample_id'])}", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "mechanism_card_gallery_overview.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
    return selected


def make_final_docs(out_dir: Path) -> None:
    final_note = """## 1. Why transformation-level audit?

Traditional reaction-model interpretability often explains only the endpoint output. URF gives a stronger object: the model-side transformation from S0 to S1 can be observed directly, so the update itself becomes an audit target.

## 2. What is observed?

The package treats Δz = S1 - S0 as the actual model update and compares it with the oracle endpoint direction g = z_target - S0. This is an analysis-only reference, not an inference-time signal.

## 3. What does parallel mean?

Δz_parallel is the endpoint-aligned program or commitment component. The key evidence is the RETRO S0 -> Smid stage: Smid improves over S0 in official accuracy and edit/center proxies, but remains incomplete.

## 4. What does residual mean?

Δz_perp is the instance-specific local refinement residual. The evidence is residual-only performance, Smid -> S1 completion, suppressive steering, and node-level ΔH_perp localization around edit/center atoms.

## 5. What does it give to chemists?

It gives a model-side reaction-center audit: high-change atoms, edit/formed/center proxy faithfulness, suppress/rescue causal checks, and a moderate risk signal when residual mass is diffuse or off-center.

## 6. Caveats

- The oracle endpoint direction is an analysis reference, not an inference-time input.
- ΔH_perp is not an exclusive causal explanation; ΔH_parallel and ΔH_total selectors can also be strong.
- Mechanism cards show moderate faithfulness, not complete chemical causality.
- Steering is weak, local, and context-bound rather than strong global control.
- Schneider/TPL or external fine-label evidence is excluded from decoder-level main claims.

## 7. Recommended claim

URF enables transformation-level mechanism audit rather than endpoint-only interpretability: the latent update is observable, decomposable, and can be projected down to atom-level decoder-facing evidence.
"""
    write_md(out_dir / "transformation_mechanism_audit_final_note.md", "Transformation Mechanism Audit Final Note", final_note)

    figs = """## Main Figure Recommendations

| Figure | Content | Use |
| --- | --- | --- |
| Figure 1 | Conceptual framework: endpoint translator vs transformation audit | Main text opening |
| Figure 2 | S0 -> Smid -> S1 stage hierarchy, using official/edit/formed/center metrics | Main quantitative figure |
| Figure 3 | Parallel/residual functional decomposition plus paired transport | Main mechanism figure |
| Figure 4 | Atom-level mechanism card faithfulness: localization, suppress drop, rescue gain | Main audit figure |
| Figure 5 optional | Unified vs split observation window | Main or appendix depending on space |

## Appendix

- Wrong-axis falsification: TRUE axis is semantic, not maximum residual transport.
- Morphology decomposition: retro growth/formed-bond signal, no clean independent modules.
- Steering boundary: weak/local/context-bound control.
- External data sanity: Schneider/TPL excluded from decoder-level main evidence.
- Full mechanism card gallery.
"""
    write_md(out_dir / "paper_figure_recommendation.md", "Paper Figure Recommendation", figs)


def copy_input_index(data: dict[str, pd.DataFrame], s: Sources, out_dir: Path) -> None:
    rows = []
    for name, path in s.__dict__.items():
        rows.append({"source_name": name, "path": rel(path), "exists": path.exists(), "num_rows": len(data.get(name, pd.DataFrame()))})
    pd.DataFrame(rows).to_csv(out_dir / "input_artifact_index.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate transformation-level mechanism audit evidence without retraining or heavy decode.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    s = Sources()
    missing: list[str] = []
    data = {name: read_csv(path, missing) for name, path in s.__dict__.items()}
    copy_input_index(data, s, out_dir)
    make_registry(data, s, out_dir, missing)
    make_summary_table(data, s, out_dir)
    make_stage_panel(data, s, out_dir)
    make_endpoint_alignment_panel(data, s, out_dir)
    make_atom_audit_panel(data, s, out_dir)
    make_trust_panel(data, s, out_dir)
    make_gallery(data, s, out_dir)
    make_final_docs(out_dir)
    print(f"Saved transformation mechanism audit package to {out_dir}")


if __name__ == "__main__":
    main()
