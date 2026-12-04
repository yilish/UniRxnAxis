from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_H5_ROOT,
    DEFAULT_OUTPUT_ROOT,
    ensure_dir,
    load_h5_dataset,
    load_model,
    markdown_table,
)
from analysis.readout.eval_parallel_vs_residual import (  # noqa: E402
    _eval_sample,
    _move_batch_to_device,
    _variant_sample_outputs,
)
from analysis.readout.intermediate_state_decode import _sample_proxy_row  # noqa: E402
from analysis.readout.selective_ablation import _decode_endpoint_state, _extract_direction_state  # noqa: E402


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_forward_retro_story_audit"
ALPHAS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)
STAGE_ORDER = ("s0", "smid", "s1")
METRIC_COLS = (
    "official_correct",
    "invalid_output",
    "source_equal_output",
    "zero_edit_output",
    "edit_count_match",
    "edit_pair_f1",
    "formed_f1",
    "broken_f1",
    "center_atom_f1",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Forward/retro story evidence audit and lightweight forward sanity runs.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--subset-size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rebuild-light-runs", action="store_true")
    return parser.parse_args()


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _exists(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def _read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    return pd.read_csv(path, **kwargs) if _exists(path) else pd.DataFrame()


def _fmt(x: Any, nd: int = 4) -> str:
    try:
        val = float(x)
    except Exception:
        return "n/a"
    if not math.isfinite(val):
        return "n/a"
    return f"{val:.{nd}f}"


def _selected_dataset(dataset: Any, max_samples: int) -> tuple[Any, List[int]]:
    if int(max_samples) <= 0 or int(max_samples) >= len(dataset):
        ids = list(range(len(dataset)))
        return dataset, ids
    ids = list(range(int(max_samples)))
    return Subset(dataset, ids), ids


def _single_sample_batch(batch_cpu: Dict[str, Any], idx: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in batch_cpu.items():
        if isinstance(value, torch.Tensor):
            out[key] = value[idx : idx + 1]
        elif isinstance(value, list):
            out[key] = [value[idx]]
        else:
            out[key] = [value[idx]]
    return out


def _aggregate_proxy(sample_df: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    if sample_df.empty:
        return pd.DataFrame()
    agg = sample_df.groupby(list(by), as_index=False).agg(
        num_samples=("sample_id", "nunique"),
        official=("official_correct", "mean"),
        invalid=("invalid_output", "mean"),
        source_equal=("source_equal_output", "mean"),
        zero_edit=("zero_edit_output", "mean"),
        edit_count_match=("edit_count_match", "mean"),
        edit_f1=("edit_pair_f1", "mean"),
        formed_f1=("formed_f1", "mean"),
        broken_f1=("broken_f1", "mean"),
        center_f1=("center_atom_f1", "mean"),
    )
    return agg


def _stage_endpoint(state: Dict[str, Any], stage: str) -> torch.Tensor:
    if stage == "s0":
        return state["s0_bld"]
    if stage == "smid":
        return state["s0_bld"] + state["delta_parallel_bld"]
    if stage == "s1":
        return state["s1_bld"]
    raise ValueError(stage)


@torch.no_grad()
def _collect_forward_parallel_residual_subset(
    *,
    model: torch.nn.Module,
    dataset: Any,
    selected_ids: Sequence[int],
    device: torch.device,
    batch_size: int,
) -> pd.DataFrame:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    rows: List[Dict[str, Any]] = []
    offset = 0
    for batch_cpu_raw in loader:
        batch_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch_cpu_raw.items()}
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)
        outs = _variant_sample_outputs(model, batch, direction="forward")
        batch_n = int(batch_cpu["rxn_type"].shape[0])
        for variant, sample_out in outs.items():
            for j in range(batch_n):
                sample_id = int(selected_ids[offset + j])
                single_batch = _single_sample_batch(batch_cpu, j)
                single_out = {k: v[j : j + 1] for k, v in sample_out.items()}
                eval_row = _eval_sample(batch_cpu=single_batch, sample_out=single_out, direction="forward")
                row = _sample_proxy_row(
                    batch_cpu=single_batch,
                    sample_out=single_out,
                    direction="forward",
                    eval_row=eval_row,
                    stage_name=variant,
                    sample_id=sample_id,
                )
                row["variant"] = variant
                rows.append(row)
        offset += batch_n
    return pd.DataFrame(rows)


@torch.no_grad()
def _collect_forward_dosage_subset(
    *,
    model: torch.nn.Module,
    dataset: Any,
    selected_ids: Sequence[int],
    device: torch.device,
    batch_size: int,
) -> pd.DataFrame:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    rows: List[Dict[str, Any]] = []
    offset = 0
    for batch_cpu_raw in loader:
        batch_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch_cpu_raw.items()}
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch, direction="forward")
        batch_n = int(batch_cpu["rxn_type"].shape[0])
        alpha_outs: Dict[float, Dict[str, torch.Tensor]] = {}
        for alpha in ALPHAS:
            endpoint = state["s0_bld"] + state["delta_parallel_bld"] + float(alpha) * state["delta_perp_bld"]
            alpha_outs[float(alpha)] = _decode_endpoint_state(state, endpoint)
        for j in range(batch_n):
            sample_id = int(selected_ids[offset + j])
            single_batch = _single_sample_batch(batch_cpu, j)
            for alpha in ALPHAS:
                sample_out = {k: v[j : j + 1] for k, v in alpha_outs[float(alpha)].items()}
                eval_row = _eval_sample(batch_cpu=single_batch, sample_out=sample_out, direction="forward")
                row = _sample_proxy_row(
                    batch_cpu=single_batch,
                    sample_out=sample_out,
                    direction="forward",
                    eval_row=eval_row,
                    stage_name="dosage",
                    sample_id=sample_id,
                )
                row["alpha"] = float(alpha)
                rows.append(row)
        offset += batch_n
    return pd.DataFrame(rows)


def _coverage_table(root: Path) -> pd.DataFrame:
    files = {
        "layerwise": root / "uspto50k_urf_k1_layerwise_class_readout" / "layerwise_reaction_class_metrics.csv",
        "fulltest": root / "uspto50k_urf_k1_fulltest" / "reaction_class_probe_metrics.csv",
        "delta": root / "uspto50k_urf_k1_delta_z_analysis" / "delta_z_metrics.csv",
        "parallel": root / "uspto50k_urf_k1_parallel_vs_residual" / "metrics.csv",
        "intermediate": root / "uspto50k_urf_k1_intermediate_state_decode" / "stage_sample_metrics.csv",
        "cycle": root / "uspto50k_urf_k1_cycle_transport" / "retrieval_metrics.csv",
        "unified": root / "uspto50k_unified_vs_split_observation_window" / "transport_metrics_unified.csv",
        "reconstruction": root / "uspto50k_urf_k1_reconstruction_parallel_residual_audit" / "reconstruction_delta_edge_metrics.csv",
        "gradient": root / "uspto50k_urf_k1_decoder_gradient_residual_alignment" / "gradient_alignment_metrics.csv",
        "dosage": root / "uspto50k_urf_k1_residual_dosage_response" / "dosage_global_metrics.csv",
        "node": root / "uspto50k_urf_k1_node_residual_audit" / "node_grouped_audit_metrics.csv",
        "causal": root / "uspto50k_urf_k1_mechanism_card_causal_audit" / "card_faithfulness_grouped_metrics.csv",
        "family": root / "uspto50k_urf_k1_family_program_centroid_audit" / "family_program_centroid_metrics.csv",
    }
    delta = _read_csv(files["delta"])
    layer = _read_csv(files["layerwise"])
    stage = _read_csv(files["intermediate"], usecols=lambda c: c in {"direction", "stage", "official_correct"})
    parallel = _read_csv(files["parallel"])
    node = _read_csv(files["node"])

    def dirs(df: pd.DataFrame) -> set[str]:
        return set(df["direction"].astype(str).unique().tolist()) if "direction" in df.columns and not df.empty else set()

    def cov(direction_set: set[str]) -> str:
        if {"forward", "retro"}.issubset(direction_set):
            return "both"
        if direction_set == {"forward"}:
            return "forward_only"
        if direction_set == {"retro"}:
            return "retro_only"
        return "retro_only"

    rows = [
        {
            "story_claim": "URF makes transformation a first-class observable",
            "current_direction_coverage": "both",
            "primary_existing_files": str(files["delta"]),
            "key_forward_numbers_if_available": _claim_delta_number(delta, "forward"),
            "key_retro_numbers_if_available": _claim_delta_number(delta, "retro"),
            "missing_forward_evidence": "",
            "whether_forward_should_be_added": "yes",
            "recommended_action": "read_existing",
            "caveat": "Forward validates bidirectional observability; retro remains more diagnostic for inverse ambiguity.",
        },
        {
            "story_claim": "Encoder forms coarse taxonomy; URF update reorganizes representation",
            "current_direction_coverage": cov(dirs(layer)),
            "primary_existing_files": str(files["layerwise"]),
            "key_forward_numbers_if_available": _claim_layer_number(layer, "forward"),
            "key_retro_numbers_if_available": _claim_layer_number(layer, "retro"),
            "missing_forward_evidence": "" if "forward" in dirs(layer) else "forward layerwise readout",
            "whether_forward_should_be_added": "yes",
            "recommended_action": "read_existing",
            "caveat": "Use as geometry/readout evidence, not a claim that forward and retro have identical stage dynamics.",
        },
        {
            "story_claim": "Δz aligns with oracle endpoint direction g = z_target - S0",
            "current_direction_coverage": cov(dirs(delta)),
            "primary_existing_files": str(files["delta"]),
            "key_forward_numbers_if_available": _claim_delta_number(delta, "forward"),
            "key_retro_numbers_if_available": _claim_delta_number(delta, "retro"),
            "missing_forward_evidence": "",
            "whether_forward_should_be_added": "yes",
            "recommended_action": "read_existing",
            "caveat": "Endpoint alignment is the strongest shared bidirectional anchor.",
        },
        {
            "story_claim": "Δz decomposes into Δz_parallel / Δz_perp",
            "current_direction_coverage": cov(dirs(delta) | dirs(parallel)),
            "primary_existing_files": f"{files['delta']}; {files['parallel']}",
            "key_forward_numbers_if_available": _claim_parallel_number(parallel, "forward"),
            "key_retro_numbers_if_available": _claim_parallel_number(parallel, "retro"),
            "missing_forward_evidence": "",
            "whether_forward_should_be_added": "yes",
            "recommended_action": "read_existing",
            "caveat": "Functional separation is stronger in retro; forward can be framed as saturation control.",
        },
        {
            "story_claim": "S0 -> Smid -> S1 shows program -> refinement hierarchy",
            "current_direction_coverage": cov(dirs(stage)),
            "primary_existing_files": str(files["intermediate"]),
            "key_forward_numbers_if_available": _claim_stage_number(root, "forward"),
            "key_retro_numbers_if_available": _claim_stage_number(root, "retro"),
            "missing_forward_evidence": "",
            "whether_forward_should_be_added": "yes",
            "recommended_action": "read_existing",
            "caveat": "Forward stage gains are small because S0/Smid are already high under official forward support.",
        },
        {
            "story_claim": "Residual/refinement is functionally important",
            "current_direction_coverage": cov(dirs(parallel)),
            "primary_existing_files": f"{files['parallel']}; {files['dosage']}",
            "key_forward_numbers_if_available": _claim_parallel_number(parallel, "forward"),
            "key_retro_numbers_if_available": _claim_parallel_number(parallel, "retro"),
            "missing_forward_evidence": "Forward dosage-response was not in existing dosage directory.",
            "whether_forward_should_be_added": "yes",
            "recommended_action": "light_run",
            "caveat": "Do not require forward to match retro effect size; use as calibrated/saturation sanity.",
        },
        {
            "story_claim": "Residual maps to atom/edit/decoder-level decisions",
            "current_direction_coverage": "retro_only" if "forward" not in dirs(node) else "both",
            "primary_existing_files": f"{files['reconstruction']}; {files['gradient']}; {files['node']}; {files['causal']}",
            "key_forward_numbers_if_available": _claim_node_number(node, "forward"),
            "key_retro_numbers_if_available": _claim_node_number(node, "retro"),
            "missing_forward_evidence": "Forward reconstruction/node/causal card not available as full evidence." if "forward" not in dirs(node) else "",
            "whether_forward_should_be_added": "no",
            "recommended_action": "appendix_only",
            "caveat": "Main decoder/node causal evidence can remain retro because retro exposes the larger refinement bottleneck.",
        },
        {
            "story_claim": "Retro exposes stronger refinement bottleneck; forward is saturated / less ambiguous",
            "current_direction_coverage": "both",
            "primary_existing_files": str(files["intermediate"]),
            "key_forward_numbers_if_available": _claim_stage_number(root, "forward"),
            "key_retro_numbers_if_available": _claim_stage_number(root, "retro"),
            "missing_forward_evidence": "",
            "whether_forward_should_be_added": "yes",
            "recommended_action": "read_existing",
            "caveat": "This is the directional synthesis claim; use asymmetry table, not identical-effect expectation.",
        },
    ]
    return pd.DataFrame(rows)


def _claim_delta_number(delta: pd.DataFrame, direction: str) -> str:
    if delta.empty:
        return "missing"
    sub = delta[delta["direction"].astype(str).eq(direction)]
    if sub.empty:
        return "missing"
    return f"cos={sub['cosine_alignment'].mean():.4f}; progress={sub['aligned_progress'].mean():.4f}; perp_norm={sub['delta_perp_norm'].mean():.4f}"


def _claim_layer_number(layer: pd.DataFrame, direction: str) -> str:
    if layer.empty:
        return "missing"
    sub = layer[layer["direction"].astype(str).eq(direction)]
    vals = []
    for stage in ("E1", "S0", "S1"):
        ss = sub[sub["stage_short_name"].astype(str).eq(stage)]
        if not ss.empty:
            vals.append(f"{stage}={float(ss['macro_f1'].iloc[0]):.4f}")
    return "; ".join(vals) if vals else "missing"


def _claim_parallel_number(parallel: pd.DataFrame, direction: str) -> str:
    if parallel.empty:
        return "missing"
    sub = parallel[parallel["direction"].astype(str).eq(direction)]
    vals = []
    for variant in ("no_update", "parallel_only", "residual_only", "full"):
        ss = sub[sub["variant"].astype(str).eq(variant)]
        if not ss.empty:
            vals.append(f"{variant}={float(ss['accuracy'].iloc[0]):.4f}")
    return "; ".join(vals) if vals else "missing"


def _claim_stage_number(root: Path, direction: str) -> str:
    stage = _read_csv(root / "uspto50k_urf_k1_intermediate_state_decode" / "stage_sample_metrics.csv")
    if stage.empty:
        return "missing"
    agg = _aggregate_proxy(stage[stage["direction"].astype(str).eq(direction)], ["stage"])
    vals = []
    for st in STAGE_ORDER:
        ss = agg[agg["stage"].astype(str).eq(st)]
        if not ss.empty:
            vals.append(f"{st}: official={float(ss['official'].iloc[0]):.4f}, edit={float(ss['edit_f1'].iloc[0]):.4f}")
    return "; ".join(vals) if vals else "missing"


def _claim_node_number(node: pd.DataFrame, direction: str) -> str:
    if node.empty:
        return "missing"
    sub = node[(node["direction"].astype(str).eq(direction)) & (node["group_type"].astype(str).eq("all"))]
    if sub.empty:
        return "missing"
    r = sub.iloc[0]
    return f"perp_center_mass={r.get('perp_center_mass_ratio', np.nan):.4f}; perp_top3_center={r.get('perp_top3_center_hit', np.nan):.4f}"


def _core_metrics(root: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    delta = _read_csv(root / "uspto50k_urf_k1_delta_z_analysis" / "delta_z_metrics.csv")
    if not delta.empty:
        for direction, sub in delta.groupby("direction"):
            rows.extend(
                [
                    _metric_row("endpoint_alignment", direction, "cos_delta_g", sub["cosine_alignment"].mean(), "delta_z_metrics.csv"),
                    _metric_row("endpoint_alignment", direction, "aligned_progress", sub["aligned_progress"].mean(), "delta_z_metrics.csv"),
                    _metric_row("endpoint_alignment", direction, "delta_z_perp_norm", sub["delta_perp_norm"].mean(), "delta_z_metrics.csv"),
                ]
            )
    layer = _read_csv(root / "uspto50k_urf_k1_layerwise_class_readout" / "layerwise_reaction_class_metrics.csv")
    if not layer.empty:
        for _, r in layer[layer["stage_short_name"].isin(["E1", "S0", "S1"])].iterrows():
            rows.append(_metric_row("layerwise_taxonomy", r["direction"], f"{r['stage_short_name']}_reaction_class_macro_f1", r["macro_f1"], "layerwise_reaction_class_metrics.csv"))
    for fname, task in [
        ("layerwise_reaction_class_metrics.csv", "reaction_class"),
        ("layerwise_bond_edit_count_metrics.csv", "bond_edit_count"),
        ("layerwise_final_correctness_metrics.csv", "correctness"),
    ]:
        df = _read_csv(root / "uspto50k_urf_k1_layerwise_class_readout" / fname)
        if df.empty:
            continue
        for direction, sub in df.groupby("direction"):
            m = {str(r.stage_short_name): float(r.macro_f1) for r in sub.itertuples() if str(r.stage_short_name) in {"S0", "S1"}}
            if {"S0", "S1"}.issubset(m):
                rows.append(_metric_row("s0_s1_readout_drop", direction, f"{task}_S1_minus_S0_macro_f1", m["S1"] - m["S0"], fname))
    stage = _read_csv(root / "uspto50k_urf_k1_intermediate_state_decode" / "stage_sample_metrics.csv")
    if not stage.empty:
        agg = _aggregate_proxy(stage, ["direction", "stage"])
        for _, r in agg.iterrows():
            for metric in ("official", "edit_f1", "formed_f1", "center_f1", "edit_count_match"):
                rows.append(_metric_row("intermediate_state", r["direction"], f"{r['stage']}_{metric}", r[metric], "stage_sample_metrics.csv"))
    unified = _read_csv(root / "uspto50k_unified_vs_split_observation_window" / "transport_metrics_unified.csv")
    if not unified.empty:
        sub = unified[(unified["scenario"].astype(str).eq("unified_direct")) & (unified["object_name"].astype(str).eq("delta_z_perp"))]
        if not sub.empty:
            r = sub.iloc[0]
            rows.append(_metric_row("paired_transport", "paired", "delta_z_perp_roc_auc", r["roc_auc"], "transport_metrics_unified.csv"))
            rows.append(_metric_row("paired_transport", "paired", "delta_z_perp_retrieval_at_1", r["retrieval_at_1"], "transport_metrics_unified.csv"))
            rows.append(_metric_row("paired_transport", "paired", "delta_z_perp_mrr", r["mrr"], "transport_metrics_unified.csv"))
    return pd.DataFrame(rows)


def _metric_row(section: str, direction: str, metric: str, value: Any, source: str) -> Dict[str, Any]:
    return {"section": section, "direction": str(direction), "metric": metric, "value": float(value), "source_file": source}


def _asymmetry_metrics(root: Path) -> pd.DataFrame:
    stage = _read_csv(root / "uspto50k_urf_k1_intermediate_state_decode" / "stage_sample_metrics.csv")
    agg = _aggregate_proxy(stage, ["direction", "stage"])
    rows: List[Dict[str, Any]] = []
    metric_map = {
        "official": "official",
        "edit_f1": "edit_f1",
        "formed_f1": "formed_f1",
        "center_f1": "center_f1",
        "edit_count_match": "edit_count_match",
        "invalid": "invalid",
        "source_equal": "source_equal",
        "zero_edit": "zero_edit",
    }
    for direction, sub in agg.groupby("direction"):
        piv = sub.set_index("stage")
        for metric_name, col in metric_map.items():
            if not set(STAGE_ORDER).issubset(set(piv.index)):
                continue
            s0, smid, s1 = (float(piv.loc[st, col]) for st in STAGE_ORDER)
            dyn = s1 - s0
            rel = (s1 - smid) / dyn if abs(dyn) >= 1e-2 else float("nan")
            rows.append(
                {
                    "direction": direction,
                    "metric": metric_name,
                    "s0": s0,
                    "smid": smid,
                    "s1": s1,
                    "dynamic_range_s1_minus_s0": dyn,
                    "smid_gain_smid_minus_s0": smid - s0,
                    "residual_gain_s1_minus_smid": s1 - smid,
                    "relative_residual_gain": rel,
                    "saturation_score_s0": s0,
                }
            )
    return pd.DataFrame(rows)


def _parallel_residual_sanity(root: Path, out_dir: Path, model: torch.nn.Module | None, h5_root: Path, device: torch.device, subset_size: int, batch_size: int, rebuild: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    official = _read_csv(root / "uspto50k_urf_k1_parallel_vs_residual" / "metrics.csv")
    cache = out_dir / "cache" / f"forward_parallel_residual_subset_{subset_size}.csv"
    if _exists(cache) and not rebuild:
        sample = pd.read_csv(cache)
    else:
        if model is None:
            raise RuntimeError("Model required for forward parallel/residual subset run.")
        ds, ids = _selected_dataset(load_h5_dataset("test", h5_root), subset_size)
        sample = _collect_forward_parallel_residual_subset(model=model, dataset=ds, selected_ids=ids, device=device, batch_size=batch_size)
        ensure_dir(cache.parent)
        sample.to_csv(cache, index=False)
    proxy = _aggregate_proxy(sample, ["direction", "variant"])
    proxy["scope"] = f"forward_subset_{subset_size}"
    stage = _read_csv(root / "uspto50k_urf_k1_intermediate_state_decode" / "stage_sample_metrics.csv")
    if not stage.empty:
        retro_stage = stage[stage["direction"].astype(str).eq("retro")].copy()
        retro_stage["variant"] = retro_stage["stage"].map({"s0": "no_update", "smid": "parallel_only", "s1": "full"})
        retro_proxy = _aggregate_proxy(retro_stage.dropna(subset=["variant"]), ["direction", "variant"])
        retro_proxy["scope"] = "existing_retro_stage_fulltest"
        proxy = pd.concat([proxy, retro_proxy], ignore_index=True, sort=False)
    official = official.rename(columns={"accuracy": "official_existing_fulltest"})
    out = proxy.merge(official[["direction", "variant", "official_existing_fulltest", "num_samples", "drop_vs_full"]], on=["direction", "variant"], how="outer")
    out["metric_source"] = np.where(out["official_existing_fulltest"].notna(), "existing official full-test + subset proxies", "subset proxies")
    return out, sample


def _forward_dosage_sanity(out_dir: Path, model: torch.nn.Module | None, h5_root: Path, device: torch.device, subset_size: int, batch_size: int, rebuild: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    cache = out_dir / "cache" / f"forward_dosage_subset_{subset_size}.csv"
    if _exists(cache) and not rebuild:
        sample = pd.read_csv(cache)
    else:
        if model is None:
            raise RuntimeError("Model required for forward dosage subset run.")
        ds, ids = _selected_dataset(load_h5_dataset("test", h5_root), subset_size)
        sample = _collect_forward_dosage_subset(model=model, dataset=ds, selected_ids=ids, device=device, batch_size=batch_size)
        ensure_dir(cache.parent)
        sample.to_csv(cache, index=False)
    agg = _aggregate_proxy(sample, ["direction", "alpha"]).sort_values("alpha").reset_index(drop=True)
    retro = _read_csv(DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_residual_dosage_response" / "dosage_global_metrics.csv")
    if not retro.empty:
        retro = retro[retro["alpha"].isin([0.0, 0.25, 0.5, 1.0, 2.0])].copy()
        retro = retro.rename(
            columns={
                "official_accuracy": "official",
                "invalid_rate": "invalid",
                "source_equal_rate": "source_equal",
                "zero_edit_rate": "zero_edit",
                "edit_count_match_rate": "edit_count_match",
                "edit_pair_f1": "edit_f1",
                "center_atom_f1": "center_f1",
            }
        )
        retro["direction"] = "retro_existing_fulltest"
        retro = retro[[c for c in agg.columns if c in retro.columns]]
        agg = pd.concat([agg, retro], ignore_index=True, sort=False)
    return agg, sample


def _forward_reconstruction_sanity(root: Path) -> pd.DataFrame:
    # Existing reconstruction score evidence is retro-only. The forward stage
    # decode table already shows saturation, so this audit records the decision
    # not to launch the heavy score/card path for forward.
    return pd.DataFrame(
        [
            {
                "direction": "forward",
                "status": "skipped",
                "reason": "Forward reconstruction score extraction was not rerun in this lightweight audit.",
                "available_proxy": "Use forward S0/Smid/S1 stage metrics and forward dosage sanity as saturation controls.",
            },
            {
                "direction": "retro",
                "status": "read_existing",
                "reason": "Existing reconstruction_parallel_residual_audit contains decoder edge score, crossing, and residual control metrics.",
                "available_proxy": str(root / "uspto50k_urf_k1_reconstruction_parallel_residual_audit"),
            },
        ]
    )


def _forward_node_sanity(root: Path) -> pd.DataFrame:
    node = _read_csv(root / "uspto50k_urf_k1_node_residual_audit" / "node_grouped_audit_metrics.csv")
    if node.empty:
        return pd.DataFrame([{"direction": "forward", "status": "missing", "reason": "node_grouped_audit_metrics.csv missing"}])
    cols = [
        "direction",
        "group_type",
        "group_value",
        "num_samples",
        "official_accuracy",
        "perp_center_mass_ratio",
        "parallel_center_mass_ratio",
        "total_center_mass_ratio",
        "perp_top3_center_hit",
        "parallel_top3_center_hit",
        "total_top3_center_hit",
        "perp_entropy",
        "parallel_entropy",
    ]
    out = node[node["group_type"].astype(str).eq("all")][[c for c in cols if c in node.columns]].copy()
    if "forward" not in set(out.get("direction", pd.Series(dtype=str)).astype(str)):
        out = pd.concat(
            [
                out,
                pd.DataFrame(
                    [
                        {
                            "direction": "forward",
                            "group_type": "all",
                            "group_value": "all",
                            "status": "not_available_in_existing_node_audit",
                            "reason": "No forward rows found; full node-card audit remains retro evidence.",
                        }
                    ]
                ),
            ],
            ignore_index=True,
            sort=False,
        )
    else:
        out["status"] = "read_existing"
    return out


def _plot_core(core: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, section, title in [
        (axes[0], "endpoint_alignment", "Endpoint Alignment"),
        (axes[1], "intermediate_state", "Stage Official"),
        (axes[2], "intermediate_state", "Stage Edit F1"),
    ]:
        if section == "endpoint_alignment":
            sub = core[core["section"].eq(section) & core["metric"].isin(["cos_delta_g", "delta_z_perp_norm"])]
            labels = sorted(sub["metric"].unique())
            x = np.arange(len(labels))
            width = 0.35
            for i, d in enumerate(["forward", "retro"]):
                vals = [sub[(sub["direction"].eq(d)) & (sub["metric"].eq(m))]["value"].mean() for m in labels]
                ax.bar(x + (i - 0.5) * width, vals, width=width, label=d)
            ax.set_xticks(x, labels, rotation=20, ha="right")
        else:
            metric_suffix = "official" if "Official" in title else "edit_f1"
            sub = core[core["section"].eq("intermediate_state") & core["metric"].str.endswith(metric_suffix)]
            labels = [f"{st}_{metric_suffix}" for st in STAGE_ORDER]
            x = np.arange(len(labels))
            width = 0.35
            for i, d in enumerate(["forward", "retro"]):
                vals = [sub[(sub["direction"].eq(d)) & (sub["metric"].eq(m))]["value"].mean() for m in labels]
                ax.bar(x + (i - 0.5) * width, vals, width=width, label=d)
            ax.set_xticks(x, STAGE_ORDER)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_asymmetry(asym: pd.DataFrame, path: Path) -> None:
    metrics = ["official", "edit_f1", "formed_f1", "center_f1"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(17, 4), sharey=False)
    colors = {"forward": "#4f78a8", "retro": "#b55d60"}
    for ax, metric in zip(axes, metrics):
        sub = asym[asym["metric"].eq(metric)]
        x = np.arange(3)
        width = 0.35
        for i, direction in enumerate(["forward", "retro"]):
            row = sub[sub["direction"].eq(direction)]
            vals = [float(row[c].iloc[0]) if not row.empty else np.nan for c in ["s0", "smid", "s1"]]
            ax.plot(x, vals, marker="o", linewidth=2, color=colors[direction], label=direction)
        ax.set_xticks(x, ["S0", "Smid", "S1"])
        ax.set_title(metric)
        ax.grid(True, axis="y", alpha=0.25)
    axes[-1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_dosage(dosage: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, metric in zip(axes, ["official", "edit_f1", "center_f1"]):
        for direction, color in [("forward", "#4f78a8"), ("retro_existing_fulltest", "#b55d60")]:
            sub = dosage[dosage["direction"].astype(str).eq(direction)].sort_values("alpha")
            if sub.empty:
                continue
            ax.plot(sub["alpha"], sub[metric], marker="o", label=direction, color=color)
        ax.axvline(0, color="black", lw=0.8, alpha=0.3)
        ax.axvline(1, color="black", lw=0.8, alpha=0.3)
        ax.set_title(metric)
        ax.set_xlabel("alpha")
        ax.grid(True, axis="y", alpha=0.25)
    axes[-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _coverage_md(df: pd.DataFrame) -> str:
    rows = [
        [
            r.story_claim,
            r.current_direction_coverage,
            r.recommended_action,
            r.whether_forward_should_be_added,
            r.caveat,
        ]
        for r in df.itertuples(index=False)
    ]
    return "# Forward/Retro Evidence Coverage\n\n" + markdown_table(
        ["Claim", "Coverage", "Action", "Add forward?", "Caveat"],
        rows,
    ) + "\n"


def _core_summary_md(core: pd.DataFrame) -> str:
    rows = []
    for section in ["endpoint_alignment", "layerwise_taxonomy", "s0_s1_readout_drop", "paired_transport"]:
        sub = core[core["section"].eq(section)]
        for _, r in sub.iterrows():
            rows.append([section, r["direction"], r["metric"], _fmt(r["value"]), r["source_file"]])
    return "\n".join(
        [
            "# Shared Forward/Retro Core Metrics",
            "",
            "These rows are read from existing outputs; no heavy decode is rerun for this summary.",
            "",
            markdown_table(["Section", "Direction", "Metric", "Value", "Source"], rows),
            "",
            "Takeaway: endpoint geometry and taxonomy/readout probes are bidirectional; paired transport is intrinsically forward-retro evidence.",
        ]
    ) + "\n"


def _asymmetry_summary_md(asym: pd.DataFrame) -> str:
    rows = []
    for metric in ["official", "edit_f1", "formed_f1", "center_f1"]:
        for direction in ["forward", "retro"]:
            sub = asym[(asym["metric"].eq(metric)) & (asym["direction"].eq(direction))]
            if sub.empty:
                continue
            r = sub.iloc[0]
            rows.append(
                [
                    direction,
                    metric,
                    _fmt(r["s0"]),
                    _fmt(r["smid"]),
                    _fmt(r["s1"]),
                    _fmt(r["dynamic_range_s1_minus_s0"]),
                    _fmt(r["smid_gain_smid_minus_s0"]),
                    _fmt(r["residual_gain_s1_minus_smid"]),
                    _fmt(r["relative_residual_gain"]),
                ]
            )
    return "\n".join(
        [
            "# Forward/Retro Asymmetry Summary",
            "",
            markdown_table(
                ["Dir", "Metric", "S0", "Smid", "S1", "S1-S0", "Smid-S0", "S1-Smid", "Residual relative gain"],
                rows,
            ),
            "",
            "Interpretation: forward is already high at S0/Smid under the official forward support policy, while retro has much larger refinement dynamic range.",
        ]
    ) + "\n"


def _parallel_summary_md(df: pd.DataFrame, subset_size: int) -> str:
    rows = []
    order = ["no_update", "parallel_only", "residual_only", "full"]
    for direction in ["forward", "retro"]:
        for variant in order:
            sub = df[(df["direction"].astype(str).eq(direction)) & (df["variant"].astype(str).eq(variant))]
            if sub.empty:
                continue
            r = sub.iloc[0]
            rows.append(
                [
                    direction,
                    variant,
                    _fmt(r.get("official_existing_fulltest", np.nan)),
                    _fmt(r.get("official", np.nan)),
                    _fmt(r.get("edit_f1", np.nan)),
                    _fmt(r.get("formed_f1", np.nan)),
                    _fmt(r.get("center_f1", np.nan)),
                ]
            )
    return "\n".join(
        [
            "# Forward Parallel/Residual Sanity",
            "",
            f"- Forward proxy metrics are measured on the first `{subset_size}` trusted test examples.",
            "- Existing full-test official accuracy is included where available.",
            "- Retro S0/Smid/S1 proxy rows are read from existing full-test stage decode; only retro `residual_only` lacks proxy rows here.",
            "",
            markdown_table(["Dir", "Variant", "official existing", "official subset", "edit F1", "formed F1", "center F1"], rows),
        ]
    ) + "\n"


def _dosage_summary_md(df: pd.DataFrame, subset_size: int) -> str:
    rows = []
    for direction in ["forward", "retro_existing_fulltest"]:
        sub = df[df["direction"].astype(str).eq(direction)].sort_values("alpha")
        for _, r in sub.iterrows():
            rows.append([direction, _fmt(r["alpha"], 2), _fmt(r["official"]), _fmt(r["edit_f1"]), _fmt(r["formed_f1"]), _fmt(r["center_f1"]), _fmt(r.get("invalid", np.nan))])
    f = df[df["direction"].astype(str).eq("forward")].set_index("alpha")
    note = ""
    if 0.0 in f.index and 1.0 in f.index and 2.0 in f.index:
        note = (
            f"Forward 0->1: official {_fmt(f.loc[0.0, 'official'])}->{_fmt(f.loc[1.0, 'official'])}, "
            f"edit F1 {_fmt(f.loc[0.0, 'edit_f1'])}->{_fmt(f.loc[1.0, 'edit_f1'])}; "
            f"1->2: official {_fmt(f.loc[1.0, 'official'])}->{_fmt(f.loc[2.0, 'official'])}."
        )
    return "\n".join(
        [
            "# Forward Dosage Sanity",
            "",
            f"- Forward alpha sweep uses the first `{subset_size}` trusted test examples.",
            f"- {note}",
            "- Retro rows are read from the existing full-test dosage response for context.",
            "",
            markdown_table(["Dir", "alpha", "official", "edit F1", "formed F1", "center F1", "invalid"], rows),
        ]
    ) + "\n"


def _final_note_md(coverage: pd.DataFrame, asym: pd.DataFrame, dosage: pd.DataFrame) -> str:
    def g(direction: str, metric: str, col: str) -> float:
        sub = asym[(asym["direction"].eq(direction)) & (asym["metric"].eq(metric))]
        return float(sub[col].iloc[0]) if not sub.empty else float("nan")

    rows = []
    for metric in ["official", "formed_f1", "edit_f1", "center_f1"]:
        rows.append(
            [
                metric,
                _fmt(g("forward", metric, "s0")),
                _fmt(g("forward", metric, "smid")),
                _fmt(g("forward", metric, "s1")),
                _fmt(g("forward", metric, "residual_gain_s1_minus_smid")),
                _fmt(g("retro", metric, "s0")),
                _fmt(g("retro", metric, "smid")),
                _fmt(g("retro", metric, "s1")),
                _fmt(g("retro", metric, "residual_gain_s1_minus_smid")),
            ]
        )
    return "\n".join(
        [
            "# Forward/Retro Story Audit Final Note",
            "",
            "## Answers",
            "",
            "1. Shared forward/retro support: endpoint alignment, layerwise taxonomy/readout behavior, transformation observability, and paired transport are already bidirectional or paired in existing outputs.",
            "2. Retro-strong evidence: residual bottleneck, reconstruction boundary crossing, gradient alignment, node-level localization, and causal mechanism-card evidence are strongest in retro.",
            "3. Why retro is stronger: retrosynthesis has one-to-many inverse ambiguity and disconnection ambiguity; the forward product side is more constrained and often already near-solved at S0/Smid.",
            "4. Forward interpretation: weak forward stage gains are not a failure; they are saturation / smaller observable bottleneck under the official forward-support protocol.",
            "5. Paper wording: `The audit geometry is bidirectional, but retrosynthesis exposes the refinement bottleneck more strongly.`",
            "6. Put in main text: endpoint alignment, layerwise taxonomy, and the stage asymmetry/saturation table. Include forward dosage only if a compact sanity curve is useful.",
            "7. Appendix: forward reconstruction sanity, node-level directional details, and full directional tables.",
            "",
            "## Paper-Facing Asymmetry Table",
            "",
            markdown_table(
                ["Metric", "F S0", "F Smid", "F S1", "F residual", "R S0", "R Smid", "R S1", "R residual"],
                rows,
            ),
        ]
    ) + "\n"


def _figure_recommendation_md(asym: pd.DataFrame) -> str:
    rows = []
    for metric in ["cos(Δz,g)", "S0 official", "Smid official", "S1 official", "S1-Smid official gain", "formed F1 S0/Smid/S1", "edit F1 S0/Smid/S1", "center F1 S0/Smid/S1"]:
        rows.append([metric, "main table", "Shows shared geometry or directional saturation/refinement asymmetry."])
    return "\n".join(
        [
            "# Forward/Retro Figure Recommendation",
            "",
            "Recommended main-text table: **Forward vs Retro audit asymmetry**.",
            "",
            markdown_table(["Row", "Placement", "Purpose"], rows),
            "",
            "Recommended caption: `Both directions define a transformation audit, but retro has the larger S0->Smid->S1 refinement dynamic range; forward functions as a saturation/control direction.`",
            "",
            "Appendix figures: forward dosage sanity curve; forward reconstruction/node sanity status table; detailed evidence coverage table.",
        ]
    ) + "\n"


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    root = DEFAULT_OUTPUT_ROOT

    coverage = _coverage_table(root)
    core = _core_metrics(root)
    asym = _asymmetry_metrics(root)

    need_model = bool(args.rebuild_light_runs)
    cache_dir = out_dir / "cache"
    pr_cache = cache_dir / f"forward_parallel_residual_subset_{args.subset_size}.csv"
    dosage_cache = cache_dir / f"forward_dosage_subset_{args.subset_size}.csv"
    if not _exists(pr_cache) or not _exists(dosage_cache):
        need_model = True
    model = None
    device = torch.device(args.device)
    if need_model:
        model, _ = load_model(args.checkpoint, device)

    parallel_sanity, _ = _parallel_residual_sanity(
        root,
        out_dir,
        model,
        args.h5_root,
        device,
        int(args.subset_size),
        int(args.batch_size),
        bool(args.rebuild_light_runs),
    )
    dosage, _ = _forward_dosage_sanity(
        out_dir,
        model,
        args.h5_root,
        device,
        int(args.subset_size),
        int(args.batch_size),
        bool(args.rebuild_light_runs),
    )
    reconstruction = _forward_reconstruction_sanity(root)
    node = _forward_node_sanity(root)

    coverage.to_csv(out_dir / "forward_retro_evidence_coverage.csv", index=False)
    core.to_csv(out_dir / "shared_forward_retro_core_metrics.csv", index=False)
    asym.to_csv(out_dir / "forward_retro_asymmetry_metrics.csv", index=False)
    parallel_sanity.to_csv(out_dir / "forward_parallel_residual_sanity_metrics.csv", index=False)
    dosage.to_csv(out_dir / "forward_dosage_sanity_metrics.csv", index=False)
    reconstruction.to_csv(out_dir / "forward_reconstruction_sanity_metrics.csv", index=False)
    node.to_csv(out_dir / "forward_node_residual_sanity_metrics.csv", index=False)

    _write_text(out_dir / "forward_retro_evidence_coverage.md", _coverage_md(coverage))
    _write_text(out_dir / "shared_forward_retro_core_summary.md", _core_summary_md(core))
    _write_text(out_dir / "forward_retro_asymmetry_summary.md", _asymmetry_summary_md(asym))
    _write_text(out_dir / "forward_parallel_residual_sanity_summary.md", _parallel_summary_md(parallel_sanity, int(args.subset_size)))
    _write_text(out_dir / "forward_dosage_sanity_summary.md", _dosage_summary_md(dosage, int(args.subset_size)))
    _write_text(out_dir / "forward_reconstruction_sanity_summary.md", "# Forward Reconstruction Sanity\n\n" + markdown_table(["Direction", "Status", "Reason", "Available proxy"], reconstruction.fillna("").values.tolist()) + "\n")
    _write_text(out_dir / "forward_node_residual_sanity_summary.md", "# Forward Node Residual Sanity\n\n" + markdown_table(node.fillna("").columns.tolist(), node.fillna("").values.tolist()) + "\n")
    _write_text(out_dir / "forward_retro_story_audit_final_note.md", _final_note_md(coverage, asym, dosage))
    _write_text(out_dir / "forward_retro_figure_recommendation.md", _figure_recommendation_md(asym))

    _plot_core(core, out_dir / "shared_forward_retro_core_plot.png")
    _plot_asymmetry(asym, out_dir / "forward_retro_asymmetry_plot.png")
    _plot_dosage(dosage, out_dir / "forward_dosage_sanity_plot.png")

    print(f"Saved forward/retro story audit to {out_dir}")


if __name__ == "__main__":
    main()
