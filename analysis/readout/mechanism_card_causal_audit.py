from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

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
from analysis.readout.eval_parallel_vs_residual import _move_batch_to_device  # noqa: E402
from analysis.readout.mechanism_card_faithfulness import (  # noqa: E402
    TOPKS,
    _component_vectors,
    _proxy_for_sample,
    _selected_atoms_for_spec,
    _selected_dataset,
    _single_sample_batch,
    _write_text,
)
from analysis.readout.node_residual_audit import (  # noqa: E402
    _bucket,
    _degree_baseline_score,
    _draw_mol_panel,
    _mass_ratio,
    _structural_masks,
    _topk_idx,
)
from analysis.readout.selective_ablation import _extract_direction_state  # noqa: E402


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_mechanism_card_causal_audit"
COMPONENTS = ("perp", "parallel", "total")
SELECTORS = ("topk_perp", "topk_parallel", "topk_total", "high_degree", "random_active", "random_noncenter")
PROXY_METRICS = ["official_correct", "edit_count_match", "edit_pair_f1", "formed_f1", "broken_f1", "center_atom_f1"]
DROP_METRICS = ["official_correct", "edit_pair_f1", "formed_f1", "broken_f1", "center_atom_f1"]
EDGE_METRICS = [
    "formed_bond_score_mean",
    "formed_bond_margin",
    "broken_bond_score_mean",
    "broken_bond_margin",
    "edit_edge_score_mean",
    "edit_edge_margin",
    "center_edge_score_mean",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Residual Mechanism Card causal audit: edge-score tracing and top-k rescue.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-batch-size", type=int, default=80)
    parser.add_argument("--max-samples", type=int, default=0, help="0 means full trusted USPTO-50K test split.")
    parser.add_argument("--random-repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cards", type=int, default=12)
    return parser.parse_args()


@torch.no_grad()
def _decode_endpoint_state_with_scores(state: Dict[str, Any], endpoint_bld: torch.Tensor) -> Dict[str, torch.Tensor]:
    base = state["base"]
    endpoint_lbd = endpoint_bld.permute(1, 0, 2)
    delta_lbd = endpoint_lbd - state["anchor_enc"]
    z_decode = base._compose_decoder_input(
        src_enc=state["anchor_enc"],
        delta=delta_lbd,
        z1=endpoint_lbd,
        input_mode=str(base.decoder_cfg.input_mode or "fuse").lower(),
        delta_fuser=base.delta_fuser,
    )
    z_decode = base._inject_decoder_direction(z_decode, state["dir_id"])
    z_decode = base._inject_decoder_rxn_class(z_decode, state["rxn_class_ids"])
    z_decode = z_decode.masked_fill(
        state["decoder_padding_mask"].transpose(0, 1).unsqueeze(-1),
        0.0,
    )
    encoder_output = base._run_decoder_transformer(
        z_decode,
        state["decoder_padding_mask"],
        rxn_class_ids=state["rxn_class_ids"],
        rxn_class_debug=None,
    )
    dec = base.backbone.M_decoder
    bond_score = dec.bond_decoder(
        encoder_output,
        state["decode_src_bond"],
        state["decoder_padding_mask"],
        return_logits=True,
    )
    pred_bond = torch.clamp(bond_score.round(), 0, 4).to(torch.int8)
    sample_out: Dict[str, torch.Tensor] = {"bond": pred_bond, "bond_score": bond_score}

    pred_element = torch.argmax(dec.element_head(encoder_output), dim=-1).permute(1, 0).long()
    sample_out["pred_element"] = pred_element
    sample_out["element"] = pred_element

    encoder_output_bdl = encoder_output.permute(1, 2, 0)
    aroma_logit = dec.aroma_head(encoder_output_bdl)
    sample_out["aroma"] = (aroma_logit.squeeze(1) > 0).long()
    sample_out["charge"] = (torch.argmax(dec.charge_head(encoder_output_bdl), dim=1) - 6).long()

    decode_src_element = state["decode_src_element"]
    if decode_src_element is not None and "element" in sample_out:
        src_element = decode_src_element.to(sample_out["element"].device).long()
        pred_element = sample_out["element"].long()
        keep_src_mask = src_element > 0
        locked_element = torch.where(keep_src_mask, src_element, pred_element)
        sample_out["element_raw"] = pred_element
        sample_out["element"] = locked_element
        sample_out["pred_element_raw"] = sample_out["pred_element"]
        sample_out["pred_element"] = locked_element

    forward_no_growth_mask = None
    if state["direction"] == "forward" and "element" in sample_out and state["raw_src_mask"] is not None:
        forward_no_growth_mask = state["raw_src_mask"].to(sample_out["element"].device).bool()

    export_pad = state["decoder_padding_mask"].to(sample_out["element"].device).bool()
    if forward_no_growth_mask is not None:
        export_pad = export_pad | forward_no_growth_mask
    sample_out["element"] = sample_out["element"].masked_fill(export_pad, 0)
    sample_out["pred_element"] = sample_out["pred_element"].masked_fill(export_pad, 0)
    sample_out["export_padding_mask"] = export_pad
    return {k: v.detach().cpu() for k, v in sample_out.items() if isinstance(v, torch.Tensor)}


def _all_specs(random_repeats: int) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = [
        {"variant_type": "baseline", "selector": "smid", "variant_name": "smid", "k": 0, "seed": -1},
        {"variant_type": "baseline", "selector": "full", "variant_name": "full_s1", "k": 0, "seed": -1},
    ]
    for variant_type in ("suppress", "rescue"):
        for k in TOPKS:
            for selector in ("topk_perp", "topk_parallel", "topk_total", "high_degree"):
                specs.append(
                    {
                        "variant_type": variant_type,
                        "selector": selector,
                        "variant_name": f"{variant_type}_{selector}_k{k}",
                        "k": int(k),
                        "seed": -1,
                    }
                )
            for seed in range(int(random_repeats)):
                for selector in ("random_active", "random_noncenter"):
                    specs.append(
                        {
                            "variant_type": variant_type,
                            "selector": selector,
                            "variant_name": f"{variant_type}_{selector}_k{k}_seed{seed}",
                            "k": int(k),
                            "seed": int(seed),
                        }
                    )
    return specs


def _endpoint_for_spec(
    *,
    state: Dict[str, Any],
    selected_by_sample: List[np.ndarray],
    spec: Dict[str, Any],
) -> torch.Tensor:
    variant_type = str(spec["variant_type"])
    if variant_type == "baseline":
        return state["s0_bld"] + state["delta_parallel_bld"] if spec["selector"] == "smid" else state["s1_bld"]

    smid = state["s0_bld"] + state["delta_parallel_bld"]
    if variant_type == "suppress":
        modified_perp = state["delta_perp_bld"].clone()
        for j, atom_idx in enumerate(selected_by_sample):
            if len(atom_idx):
                idx = torch.as_tensor(atom_idx, device=modified_perp.device, dtype=torch.long)
                idx = idx[idx < modified_perp.shape[1]]
                if idx.numel() > 0:
                    modified_perp[j, idx, :] = 0.0
        return smid + modified_perp * state["flow_mask_bld"]

    if variant_type == "rescue":
        kept_perp = torch.zeros_like(state["delta_perp_bld"])
        for j, atom_idx in enumerate(selected_by_sample):
            if len(atom_idx):
                idx = torch.as_tensor(atom_idx, device=kept_perp.device, dtype=torch.long)
                idx = idx[idx < kept_perp.shape[1]]
                if idx.numel() > 0:
                    kept_perp[j, idx, :] = state["delta_perp_bld"][j, idx, :]
        return smid + kept_perp * state["flow_mask_bld"]
    raise ValueError(f"Unsupported variant_type={variant_type!r}")


def _edge_metric_row(
    *,
    batch_cpu: Dict[str, Any],
    sample_out: Dict[str, torch.Tensor],
    masks: Dict[str, Any],
    active: np.ndarray,
    direction: str,
) -> Dict[str, Any]:
    if "bond_score" not in sample_out:
        return {"logits_unavailable": 1, "bond_score_kind": "unavailable"}
    score = sample_out["bond_score"][0].detach().cpu().numpy().astype(np.float64)
    anchor = batch_cpu["tgt_bond"][0].detach().cpu().numpy() if direction == "retro" else batch_cpu["src_bond"][0].detach().cpu().numpy()
    anchor = anchor.astype(np.float64)
    active_bool = np.asarray(active, dtype=bool)
    n = min(score.shape[0], len(active_bool))
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if active_bool[i] and active_bool[j]]

    formed = set(tuple(x) for x in masks["formed_pairs"])
    broken = set(tuple(x) for x in masks["broken_pairs"])
    changed = set(tuple(x) for x in masks["changed_pairs"])
    edit = formed | broken | changed
    center_atoms = set(np.where(masks["reaction_center_atom"])[0].tolist())

    def _mean(vals: Sequence[float]) -> float:
        vals = [float(v) for v in vals if math.isfinite(float(v))]
        return float(np.mean(vals)) if vals else float("nan")

    def _margin(gt_vals: Sequence[float], comp_vals: Sequence[float]) -> float:
        if not gt_vals:
            return float("nan")
        if not comp_vals:
            return float("nan")
        return float(np.mean(gt_vals) - np.max(comp_vals))

    formed_vals = [score[i, j] for i, j in sorted(formed)]
    formed_comp = [score[i, j] for i, j in pairs if (i, j) not in formed and int(anchor[i, j]) == 0]

    broken_vals = [-score[i, j] for i, j in sorted(broken)]
    broken_comp = [-score[i, j] for i, j in pairs if (i, j) not in broken and int(anchor[i, j]) > 0]

    edit_score = np.abs(score - anchor)
    edit_vals = [edit_score[i, j] for i, j in sorted(edit)]
    edit_comp = [edit_score[i, j] for i, j in pairs if (i, j) not in edit]
    center_edge_vals = [edit_score[i, j] for i, j in pairs if i in center_atoms or j in center_atoms]

    return {
        "logits_unavailable": 0,
        "bond_score_kind": "continuous_predicted_target_bond_value",
        "formed_bond_score_mean": _mean(formed_vals),
        "formed_bond_margin": _margin(formed_vals, formed_comp),
        "broken_bond_score_mean": _mean(broken_vals),
        "broken_bond_margin": _margin(broken_vals, broken_comp),
        "edit_edge_score_mean": _mean(edit_vals),
        "edit_edge_margin": _margin(edit_vals, edit_comp),
        "center_edge_score_mean": _mean(center_edge_vals),
    }


def _sample_score_row(
    *,
    sample_id: int,
    direction: str,
    reaction_class: int,
    masks: Dict[str, Any],
    scores: Dict[str, np.ndarray],
    degree_score: np.ndarray,
    active: np.ndarray,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "sample_id": int(sample_id),
        "direction": direction,
        "reaction_class": int(reaction_class),
        "bond_edit_count": int(masks["bond_edit_count"]),
        "bond_edit_count_bucket": _bucket(int(masks["bond_edit_count"])),
        "active_atom_count": int(masks["active_atom"].sum()),
        "reaction_center_atom_count": int(masks["reaction_center_atom"].sum()),
        "edit_atom_count": int(masks["edit_atom"].sum()),
        "formed_bond_count": int(masks["formed_bond_count"]),
        "broken_bond_count": int(masks["broken_bond_count"]),
        "changed_order_bond_count": int(masks["changed_order_bond_count"]),
    }
    for name, score in [("perp", scores["perp"]), ("parallel", scores["parallel"]), ("total", scores["total"]), ("degree", degree_score)]:
        active_score = np.asarray(score, dtype=np.float64)[active.astype(bool)]
        row[f"{name}_score_sum"] = float(active_score.sum()) if active_score.size else 0.0
        row[f"{name}_score_mean"] = float(active_score.mean()) if active_score.size else np.nan
        row[f"{name}_score_max"] = float(active_score.max()) if active_score.size else np.nan
        row[f"{name}_center_mass_ratio"] = _mass_ratio(score, masks["reaction_center_atom"], active)
        row[f"{name}_edit_mass_ratio"] = _mass_ratio(score, masks["edit_atom"], active)
        for k in TOPKS:
            top = _topk_idx(score, active, k)
            row[f"{name}_top{k}_center_hit"] = int(bool(masks["reaction_center_atom"][top].any())) if len(top) else 0
            row[f"{name}_top{k}_edit_hit"] = int(bool(masks["edit_atom"][top].any())) if len(top) else 0
            row[f"{name}_top{k}_atoms"] = ",".join(str(int(x)) for x in top.tolist())
    return row


@torch.no_grad()
def collect_causal_rows(
    *,
    model: torch.nn.Module,
    dataset,
    selected_ids: Sequence[int],
    device: torch.device,
    batch_size: int,
    random_repeats: int,
    seed: int,
) -> Dict[str, pd.DataFrame]:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    specs = _all_specs(random_repeats)
    sample_rows: List[Dict[str, Any]] = []
    score_rows: List[Dict[str, Any]] = []
    offset = 0

    for batch_cpu_raw in loader:
        batch_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch_cpu_raw.items()}
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)
        batch_n = int(batch_cpu["rxn_type"].shape[0])
        global_ids = [int(selected_ids[offset + j]) for j in range(batch_n)]

        state = _extract_direction_state(model, batch, direction="retro")
        comp = _component_vectors(state)
        score_batch = {name: tensor.detach().norm(dim=-1).cpu().numpy() for name, tensor in comp.items()}
        active_batch = state["flow_mask_bld"].squeeze(-1).detach().cpu().numpy().astype(bool)

        per_sample_cache: List[Dict[str, Any]] = []
        for j in range(batch_n):
            sample_id = int(global_ids[j])
            active = active_batch[j].astype(bool)
            masks = _structural_masks(
                batch_cpu["src_bond"][j],
                batch_cpu["tgt_bond"][j],
                batch_cpu["src_element"][j],
                batch_cpu["tgt_element"][j],
                active,
            )
            reaction_class = int(batch_cpu["rxn_type"][j].item())
            degree_score = _degree_baseline_score(batch_cpu, j)
            scores = {name: score_batch[name][j].astype(np.float64) for name in COMPONENTS}
            per_sample_cache.append(
                {
                    "sample_id": sample_id,
                    "active": active,
                    "masks": masks,
                    "scores": scores,
                    "degree_score": degree_score,
                    "reaction_class": reaction_class,
                    "bond_edit_count_bucket": _bucket(int(masks["bond_edit_count"])),
                }
            )
            score_rows.append(
                _sample_score_row(
                    sample_id=sample_id,
                    direction="retro",
                    reaction_class=reaction_class,
                    masks=masks,
                    scores=scores,
                    degree_score=degree_score,
                    active=active,
                )
            )

        for spec in specs:
            if spec["variant_type"] == "baseline":
                selected = [np.asarray([], dtype=np.int64) for _ in per_sample_cache]
            else:
                selector_spec = {
                    "ablation_target": spec["selector"],
                    "k": int(spec["k"]),
                    "seed": int(spec["seed"]),
                }
                selected = [
                    _selected_atoms_for_spec(
                        spec=selector_spec,
                        sample_id=rec["sample_id"],
                        scores=rec["scores"],
                        degree_score=rec["degree_score"],
                        active=rec["active"],
                        masks=rec["masks"],
                        seed_base=int(seed),
                    )
                    for rec in per_sample_cache
                ]
            endpoint = _endpoint_for_spec(state=state, selected_by_sample=selected, spec=spec)
            sample_out = _decode_endpoint_state_with_scores(state, endpoint)

            for j in range(batch_n):
                rec = per_sample_cache[j]
                single_batch = _single_sample_batch(batch_cpu, j)
                single_out = {k: v[j : j + 1] for k, v in sample_out.items()}
                proxy = _proxy_for_sample(
                    batch_cpu=single_batch,
                    sample_out=single_out,
                    direction="retro",
                    sample_id=rec["sample_id"],
                    stage_name=spec["variant_name"],
                )
                atom_idx = selected[j]
                masks = rec["masks"]
                row = {
                    **proxy,
                    **_edge_metric_row(
                        batch_cpu=single_batch,
                        sample_out=single_out,
                        masks=masks,
                        active=rec["active"],
                        direction="retro",
                    ),
                    "variant_type": str(spec["variant_type"]),
                    "selector": str(spec["selector"]),
                    "variant_name": str(spec["variant_name"]),
                    "k": int(spec["k"]),
                    "seed": int(spec["seed"]),
                    "selected_atom_count": int(len(atom_idx)),
                    "selected_atoms": ",".join(str(int(x)) for x in atom_idx.tolist()),
                    "selected_center_hit": int(bool(masks["reaction_center_atom"][atom_idx].any())) if len(atom_idx) else 0,
                    "selected_edit_hit": int(bool(masks["edit_atom"][atom_idx].any())) if len(atom_idx) else 0,
                    "selected_formed_hit": int(bool(masks["formed_atom"][atom_idx].any())) if len(atom_idx) else 0,
                    "selected_broken_hit": int(bool(masks["broken_atom"][atom_idx].any())) if len(atom_idx) else 0,
                }
                sample_rows.append(row)

        offset += batch_n
        print(f"processed {offset}/{len(selected_ids)} samples", flush=True)

    return {"sample": pd.DataFrame(sample_rows), "score": pd.DataFrame(score_rows)}


def _aggregate_variant_metrics(sample_df: pd.DataFrame) -> pd.DataFrame:
    agg_cols = PROXY_METRICS + EDGE_METRICS + [
        "invalid_output",
        "source_equal_output",
        "zero_edit_output",
        "selected_center_hit",
        "selected_edit_hit",
    ]
    cols = [c for c in agg_cols if c in sample_df.columns]
    out = (
        sample_df.groupby(["direction", "variant_type", "selector", "k"], as_index=False)
        .agg(
            num_rows=("sample_id", "count"),
            num_samples=("sample_id", "nunique"),
            **{c: (c, "mean") for c in cols},
        )
        .sort_values(["direction", "variant_type", "k", "selector"])
        .reset_index(drop=True)
    )
    return out


def _delta_rows(metrics: pd.DataFrame, variant_type: str) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    smid = metrics[(metrics["variant_type"].eq("baseline")) & (metrics["selector"].eq("smid"))]
    full = metrics[(metrics["variant_type"].eq("baseline")) & (metrics["selector"].eq("full"))]
    if smid.empty or full.empty:
        return pd.DataFrame()
    smid_row = smid.iloc[0]
    full_row = full.iloc[0]
    sub = metrics[metrics["variant_type"].eq(variant_type)]
    for _, row in sub.iterrows():
        out = {
            "direction": row["direction"],
            "variant_type": variant_type,
            "selector": row["selector"],
            "k": int(row["k"]),
            "num_samples": int(row["num_samples"]),
            "selected_center_hit_rate": float(row.get("selected_center_hit", np.nan)),
            "selected_edit_hit_rate": float(row.get("selected_edit_hit", np.nan)),
        }
        for metric in PROXY_METRICS:
            if metric not in row:
                continue
            if variant_type == "suppress":
                name = "official_drop" if metric == "official_correct" else f"{metric}_drop"
                out[name] = float(full_row[metric] - row[metric])
            else:
                name = "official_gain" if metric == "official_correct" else f"{metric}_gain"
                out[name] = float(row[metric] - smid_row[metric])
                denom = float(full_row[metric] - smid_row[metric])
                if metric in {"edit_pair_f1", "formed_f1", "center_atom_f1"}:
                    out[f"{metric}_rescue_fraction"] = float((row[metric] - smid_row[metric]) / denom) if abs(denom) > 1e-12 else float("nan")
        for metric in EDGE_METRICS:
            if metric not in row:
                continue
            if variant_type == "suppress":
                out[f"{metric}_drop"] = float(full_row[metric] - row[metric]) if pd.notna(full_row[metric]) and pd.notna(row[metric]) else float("nan")
            else:
                out[f"{metric}_gain"] = float(row[metric] - smid_row[metric]) if pd.notna(smid_row[metric]) and pd.notna(row[metric]) else float("nan")
        rows.append(out)
    return pd.DataFrame(rows)


def write_core_outputs(sample_df: pd.DataFrame, score_df: pd.DataFrame, out_dir: Path) -> Dict[str, pd.DataFrame]:
    metrics = _aggregate_variant_metrics(sample_df)
    metrics.to_csv(out_dir / "edge_logit_tracing_metrics.csv", index=False)
    suppress = _delta_rows(metrics, "suppress")
    rescue = _delta_rows(metrics, "rescue")
    rescue.to_csv(out_dir / "topk_rescue_metrics.csv", index=False)

    comparison = pd.concat(
        [
            suppress.assign(effect_family="necessity"),
            rescue.assign(effect_family="sufficiency"),
        ],
        ignore_index=True,
        sort=False,
    )
    comparison.to_csv(out_dir / "causal_explanation_baseline_comparison.csv", index=False)

    score_df.to_csv(out_dir / "causal_audit_sample_stats.csv", index=False)
    sample_df.to_csv(out_dir / "cache" / "causal_audit_sample_metrics.csv", index=False)
    _plot_causal_bars(comparison, out_dir / "causal_necessity_sufficiency_barplot.png")
    return {"metrics": metrics, "suppress": suppress, "rescue": rescue, "comparison": comparison}


def _plot_causal_bars(comparison: pd.DataFrame, path: Path) -> None:
    if comparison.empty:
        return
    order = ["topk_perp", "topk_parallel", "topk_total", "high_degree", "random_active", "random_noncenter"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, family, metric in [
        (axes[0], "necessity", "edit_pair_f1_drop"),
        (axes[1], "sufficiency", "edit_pair_f1_gain"),
    ]:
        sub = comparison[(comparison["effect_family"].eq(family)) & (comparison["k"].eq(3))]
        vals = [float(sub[sub["selector"].eq(sel)][metric].mean()) if metric in sub and not sub[sub["selector"].eq(sel)].empty else np.nan for sel in order]
        ax.bar(range(len(order)), vals, color=["#d62728", "#1f77b4", "#9467bd", "#7f7f7f", "#2ca02c", "#17becf"])
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=30, ha="right")
        ax.set_ylabel(metric)
        ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_card_scores(sample_df: pd.DataFrame, score_df: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = sample_df[sample_df["variant_type"].eq("baseline")].copy()
    smid = base[base["selector"].eq("smid")].set_index(["sample_id", "direction"])
    full = base[base["selector"].eq("full")].set_index(["sample_id", "direction"])
    rows: List[Dict[str, Any]] = []
    for k in TOPKS:
        suppress_perp = sample_df[(sample_df["variant_type"].eq("suppress")) & (sample_df["selector"].eq("topk_perp")) & (sample_df["k"].eq(k))]
        rescue_perp = sample_df[(sample_df["variant_type"].eq("rescue")) & (sample_df["selector"].eq("topk_perp")) & (sample_df["k"].eq(k))]
        suppress_rand = sample_df[(sample_df["variant_type"].eq("suppress")) & (sample_df["selector"].eq("random_active")) & (sample_df["k"].eq(k))]
        rescue_rand = sample_df[(sample_df["variant_type"].eq("rescue")) & (sample_df["selector"].eq("random_active")) & (sample_df["k"].eq(k))]
        suppress_rand_agg = suppress_rand.groupby(["sample_id", "direction"], as_index=False)[PROXY_METRICS].mean()
        rescue_rand_agg = rescue_rand.groupby(["sample_id", "direction"], as_index=False)[PROXY_METRICS].mean()
        sr = suppress_rand_agg.set_index(["sample_id", "direction"])
        rr = rescue_rand_agg.set_index(["sample_id", "direction"])
        rescue_map = rescue_perp.set_index(["sample_id", "direction"])
        for rec in suppress_perp.itertuples(index=False):
            key = (int(rec.sample_id), rec.direction)
            if key not in smid.index or key not in full.index or key not in rescue_map.index:
                continue
            s0 = smid.loc[key]
            s1 = full.loc[key]
            sp = pd.Series(rec._asdict())
            rp = rescue_map.loc[key]
            out = {
                "sample_id": key[0],
                "direction": key[1],
                "k": int(k),
                "reaction_class": int(sp["reaction_class"]),
                "bond_edit_count": int(sp["bond_edit_count"]),
                "bond_edit_count_bucket": str(sp["bond_edit_count_bucket"]),
                "full_official_correct": int(s1["official_correct"]),
                "topk_atoms": str(sp.get("selected_atoms", "")),
                "topk_center_hit": int(sp.get("selected_center_hit", 0)),
                "topk_edit_hit": int(sp.get("selected_edit_hit", 0)),
            }
            for metric in DROP_METRICS:
                drop_name = "official_drop" if metric == "official_correct" else f"{metric}_drop"
                gain_name = "official_gain" if metric == "official_correct" else f"{metric}_gain"
                out[drop_name] = float(s1[metric] - sp[metric])
                out[gain_name] = float(rp[metric] - s0[metric])
                if key in sr.index:
                    out[f"relative_{drop_name}_vs_random"] = float(out[drop_name] - (s1[metric] - sr.loc[key][metric]))
                if key in rr.index:
                    out[f"relative_{gain_name}_vs_random"] = float(out[gain_name] - (rr.loc[key][metric] - s0[metric]))
                if metric in {"edit_pair_f1", "formed_f1", "center_atom_f1"}:
                    denom = float(s1[metric] - s0[metric])
                    out[f"{metric}_rescue_fraction"] = float((rp[metric] - s0[metric]) / denom) if abs(denom) > 1e-12 else float("nan")
            rows.append(out)
    scores = pd.DataFrame(rows)
    loc = score_df[["sample_id", "direction", "perp_center_mass_ratio", "perp_top3_center_hit", "perp_top3_edit_hit"]].drop_duplicates(["sample_id", "direction"])
    scores = scores.merge(loc, on=["sample_id", "direction"], how="left")
    med_center = float(loc["perp_center_mass_ratio"].median()) if not loc.empty else 0.0
    scores["residual_localization_group"] = np.where(
        (scores["perp_center_mass_ratio"] >= med_center) & (scores["perp_top3_center_hit"].eq(1)),
        "residual-localized",
        "residual-diffuse",
    )
    scores["correctness_group"] = np.where(scores["full_official_correct"].eq(1), "correct", "wrong")
    scores.to_csv(out_dir / "card_faithfulness_scores.csv", index=False)

    grouped_rows: List[Dict[str, Any]] = []
    group_defs = [("all", "all", pd.Series(True, index=scores.index))]
    for cls in sorted(scores["reaction_class"].dropna().unique().tolist()):
        group_defs.append(("reaction_class", str(int(cls)), scores["reaction_class"].eq(cls)))
    for bucket in ["1", "2", "3+"]:
        group_defs.append(("bond_edit_count_bucket", bucket, scores["bond_edit_count_bucket"].astype(str).eq(bucket)))
    for val in ["correct", "wrong"]:
        group_defs.append(("correctness", val, scores["correctness_group"].eq(val)))
    for val in ["residual-localized", "residual-diffuse"]:
        group_defs.append(("residual_localization", val, scores["residual_localization_group"].eq(val)))

    agg_cols = [
        "edit_pair_f1_drop",
        "formed_f1_drop",
        "center_atom_f1_drop",
        "edit_pair_f1_gain",
        "formed_f1_gain",
        "center_atom_f1_gain",
        "relative_edit_pair_f1_drop_vs_random",
        "relative_edit_pair_f1_gain_vs_random",
        "edit_pair_f1_rescue_fraction",
        "formed_f1_rescue_fraction",
        "center_atom_f1_rescue_fraction",
        "topk_center_hit",
        "topk_edit_hit",
    ]
    for group_type, group_value, mask in group_defs:
        sub = scores[mask]
        if sub.empty:
            continue
        for k, ss in sub.groupby("k"):
            row = {"group_type": group_type, "group_value": group_value, "k": int(k), "num_samples": int(ss["sample_id"].nunique())}
            for col in agg_cols:
                if col in ss:
                    row[col] = float(ss[col].mean())
            grouped_rows.append(row)
    grouped = pd.DataFrame(grouped_rows)
    grouped.to_csv(out_dir / "card_faithfulness_grouped_metrics.csv", index=False)
    return scores, grouped


def _metric_value(df: pd.DataFrame, selector: str, k: int, metric: str) -> float:
    sub = df[(df["selector"].eq(selector)) & (df["k"].eq(k))]
    if sub.empty or metric not in sub:
        return float("nan")
    return float(sub.iloc[0][metric])


def write_summaries(
    *,
    out_dir: Path,
    metrics: pd.DataFrame,
    suppress: pd.DataFrame,
    rescue: pd.DataFrame,
    comparison: pd.DataFrame,
    score_df: pd.DataFrame,
    card_scores: pd.DataFrame,
    grouped_scores: pd.DataFrame,
    card_manifest: pd.DataFrame,
) -> None:
    overall = score_df.groupby("direction", as_index=False).agg(
        num_samples=("sample_id", "count"),
        active_atoms=("active_atom_count", "mean"),
        center_atoms=("reaction_center_atom_count", "mean"),
        edit_atoms=("edit_atom_count", "mean"),
        perp_top3_center_hit=("perp_top3_center_hit", "mean"),
        perp_top3_edit_hit=("perp_top3_edit_hit", "mean"),
    )
    _write_text(
        out_dir / "causal_audit_input_summary.md",
        "\n\n".join(
            [
                "# Causal Audit Input Summary",
                "- Split: trusted original USPTO-50K H5 test split, RETRO only.",
                "- States: `Smid = S0 + DeltaH_parallel`, `S1 = Smid + DeltaH_perp`, using the same token-level decomposition as prior node audit / faithfulness scripts.",
                "- Structural labels are built from H5 source/target bond tensors and active token support; no Schneider/TPL and no SMILES remapping for core metrics.",
                "- Decoder edge tracing uses the continuous predicted target-bond score returned by `bond_decoder(..., return_logits=True)`. This is not a softmax class logit.",
                markdown_table(
                    ["direction", "n", "active atoms", "center atoms", "edit atoms", "perp top3 center hit", "perp top3 edit hit"],
                    [
                        [
                            r.direction,
                            int(r.num_samples),
                            f"{r.active_atoms:.2f}",
                            f"{r.center_atoms:.2f}",
                            f"{r.edit_atoms:.2f}",
                            f"{r.perp_top3_center_hit:.3f}",
                            f"{r.perp_top3_edit_hit:.3f}",
                        ]
                        for r in overall.itertuples(index=False)
                    ],
                ),
            ]
        )
        + "\n",
    )

    smid = metrics[(metrics["variant_type"].eq("baseline")) & (metrics["selector"].eq("smid"))].iloc[0]
    full = metrics[(metrics["variant_type"].eq("baseline")) & (metrics["selector"].eq("full"))].iloc[0]
    _write_text(
        out_dir / "edge_logit_tracing_summary.md",
        "\n\n".join(
            [
                "# Edge Score Tracing Summary",
                "Edge tracing is available as continuous target-bond score tracing, not discrete bond-class logits. The raw formed-bond score is not calibrated as a formed-class probability; `edit_edge_margin` and H5 proxy metrics are the more stable causal readouts.",
                markdown_table(
                    ["state", "official", "edit F1", "formed F1", "center F1", "formed score", "formed margin", "edit margin"],
                    [
                        [
                            "Smid",
                            f"{smid.official_correct:.4f}",
                            f"{smid.edit_pair_f1:.4f}",
                            f"{smid.formed_f1:.4f}",
                            f"{smid.center_atom_f1:.4f}",
                            f"{smid.formed_bond_score_mean:.4f}",
                            f"{smid.formed_bond_margin:.4f}",
                            f"{smid.edit_edge_margin:.4f}",
                        ],
                        [
                            "S1",
                            f"{full.official_correct:.4f}",
                            f"{full.edit_pair_f1:.4f}",
                            f"{full.formed_f1:.4f}",
                            f"{full.center_atom_f1:.4f}",
                            f"{full.formed_bond_score_mean:.4f}",
                            f"{full.formed_bond_margin:.4f}",
                            f"{full.edit_edge_margin:.4f}",
                        ],
                    ],
                ),
                markdown_table(
                    ["k=3 suppress selector", "official drop", "edit drop", "formed drop", "center drop", "formed score drop", "edit margin drop"],
                    [
                        [
                            selector,
                            f"{_metric_value(suppress, selector, 3, 'official_drop'):.4f}",
                            f"{_metric_value(suppress, selector, 3, 'edit_pair_f1_drop'):.4f}",
                            f"{_metric_value(suppress, selector, 3, 'formed_f1_drop'):.4f}",
                            f"{_metric_value(suppress, selector, 3, 'center_atom_f1_drop'):.4f}",
                            f"{_metric_value(suppress, selector, 3, 'formed_bond_score_mean_drop'):.4f}",
                            f"{_metric_value(suppress, selector, 3, 'edit_edge_margin_drop'):.4f}",
                        ]
                        for selector in SELECTORS
                    ],
                ),
            ]
        )
        + "\n",
    )

    _write_text(
        out_dir / "topk_rescue_summary.md",
        "\n\n".join(
            [
                "# Top-k Rescue Summary",
                "Rescue states remove all DeltaH_perp from Smid, then restore DeltaH_perp only on selected atoms.",
                markdown_table(
                    ["k", "selector", "official gain", "edit gain", "formed gain", "center gain", "edit rescue fraction", "formed rescue fraction", "center rescue fraction"],
                    [
                        [
                            k,
                            selector,
                            f"{_metric_value(rescue, selector, k, 'official_gain'):.4f}",
                            f"{_metric_value(rescue, selector, k, 'edit_pair_f1_gain'):.4f}",
                            f"{_metric_value(rescue, selector, k, 'formed_f1_gain'):.4f}",
                            f"{_metric_value(rescue, selector, k, 'center_atom_f1_gain'):.4f}",
                            f"{_metric_value(rescue, selector, k, 'edit_pair_f1_rescue_fraction'):.3f}",
                            f"{_metric_value(rescue, selector, k, 'formed_f1_rescue_fraction'):.3f}",
                            f"{_metric_value(rescue, selector, k, 'center_atom_f1_rescue_fraction'):.3f}",
                        ]
                        for k in TOPKS
                        for selector in SELECTORS
                    ],
                ),
            ]
        )
        + "\n",
    )

    focus = grouped_scores[(grouped_scores["k"].eq(3)) & (grouped_scores["group_type"].isin(["all", "reaction_class", "bond_edit_count_bucket", "correctness", "residual_localization"]))]
    _write_text(
        out_dir / "card_faithfulness_grouped_summary.md",
        "\n\n".join(
            [
                "# Card Faithfulness Grouped Summary",
                "Rows report k=3 per-sample necessity and sufficiency for DeltaH_perp top-k cards.",
                markdown_table(
                    ["group", "value", "n", "edit drop", "edit gain", "rel drop vs random", "rel gain vs random", "edit rescue frac", "center hit"],
                    [
                        [
                            r.group_type,
                            r.group_value,
                            int(r.num_samples),
                            f"{r.edit_pair_f1_drop:.4f}",
                            f"{r.edit_pair_f1_gain:.4f}",
                            f"{r.relative_edit_pair_f1_drop_vs_random:.4f}" if pd.notna(r.relative_edit_pair_f1_drop_vs_random) else "nan",
                            f"{r.relative_edit_pair_f1_gain_vs_random:.4f}" if pd.notna(r.relative_edit_pair_f1_gain_vs_random) else "nan",
                            f"{r.edit_pair_f1_rescue_fraction:.3f}" if pd.notna(r.edit_pair_f1_rescue_fraction) else "nan",
                            f"{r.topk_center_hit:.3f}",
                        ]
                        for r in focus.itertuples(index=False)
                    ],
                )
                if not focus.empty
                else "No grouped rows.",
            ]
        )
        + "\n",
    )

    _write_text(
        out_dir / "causal_explanation_baseline_summary.md",
        "\n\n".join(
            [
                "# Causal Explanation Baseline Summary",
                "Necessity compares S1 against selected-atom DeltaH_perp suppression. Sufficiency compares Smid against selected-atom DeltaH_perp rescue.",
                markdown_table(
                    ["selector", "necessity edit drop", "necessity center drop", "sufficiency edit gain", "sufficiency center gain"],
                    [
                        [
                            selector,
                            f"{_metric_value(suppress, selector, 3, 'edit_pair_f1_drop'):.4f}",
                            f"{_metric_value(suppress, selector, 3, 'center_atom_f1_drop'):.4f}",
                            f"{_metric_value(rescue, selector, 3, 'edit_pair_f1_gain'):.4f}",
                            f"{_metric_value(rescue, selector, 3, 'center_atom_f1_gain'):.4f}",
                        ]
                        for selector in SELECTORS
                    ],
                ),
                "If parallel/total selectors are similar to DeltaH_perp, the honest interpretation is shared reaction-center-critical atoms across update components, with DeltaH_perp serving as the stage-specific refinement view.",
            ]
        )
        + "\n",
    )

    edit_gap = _metric_value(suppress, "topk_perp", 3, "edit_pair_f1_drop") - _metric_value(suppress, "random_active", 3, "edit_pair_f1_drop")
    rescue_gap = _metric_value(rescue, "topk_perp", 3, "edit_pair_f1_gain") - _metric_value(rescue, "random_active", 3, "edit_pair_f1_gain")
    parallel_delta = _metric_value(suppress, "topk_perp", 3, "edit_pair_f1_drop") - _metric_value(suppress, "topk_parallel", 3, "edit_pair_f1_drop")
    if edit_gap > 0.01 and rescue_gap > 0.01 and parallel_delta >= -0.005:
        strength = "strong"
    elif edit_gap > 0.0 or rescue_gap > 0.0:
        strength = "moderate"
    else:
        strength = "weak"
    conclusion = {
        "strong": "Residual Mechanism Cards provide faithful atom-level causal audit: highlighted atoms are enriched, necessary, and partially sufficient for local refinement.",
        "moderate": "Cards provide faithful diagnostic evidence: highlighted atoms are more informative than random controls, but sufficiency is partial and not unique to DeltaH_perp.",
        "weak": "Cards are diagnostic but causal faithfulness remains limited.",
    }[strength]
    _write_text(
        out_dir / "mechanism_card_causal_audit_final_note.md",
        "\n\n".join(
            [
                "# Mechanism Card Causal Audit Final Note",
                "## Scope",
                "- Frozen checkpoint, trusted USPTO-50K H5 RETRO test split, official repo decode/eval path, no Schneider/TPL, no retraining.",
                "- Edge tracing uses continuous predicted target-bond scores from the decoder. Softmax bond-class logits are not exposed by this decoder.",
                "## Answers",
                f"1. Edge tracing is available as continuous bond-score tracing. Smid -> S1 edit F1 is `{smid.edit_pair_f1:.4f} -> {full.edit_pair_f1:.4f}` and edit-edge margin is `{smid.edit_edge_margin:.4f} -> {full.edit_edge_margin:.4f}`. The formed-bond raw score is not a calibrated formed-class logit and is not monotonic here (`{smid.formed_bond_score_mean:.4f} -> {full.formed_bond_score_mean:.4f}`), so proxy tracing is the primary causal evidence.",
                f"2. Necessity: k=3 DeltaH_perp suppress edit drop `{_metric_value(suppress, 'topk_perp', 3, 'edit_pair_f1_drop'):.4f}` versus random-active `{_metric_value(suppress, 'random_active', 3, 'edit_pair_f1_drop'):.4f}`, noncenter `{_metric_value(suppress, 'random_noncenter', 3, 'edit_pair_f1_drop'):.4f}`, degree `{_metric_value(suppress, 'high_degree', 3, 'edit_pair_f1_drop'):.4f}`.",
                f"3. Partial sufficiency: k=3 DeltaH_perp rescue edit gain `{_metric_value(rescue, 'topk_perp', 3, 'edit_pair_f1_gain'):.4f}` versus random-active `{_metric_value(rescue, 'random_active', 3, 'edit_pair_f1_gain'):.4f}`.",
                f"4. Faithfulness level: {strength}. {conclusion}",
                "5. Chemist-facing value: the v2 card shows what Smid misses, what S1 fixes, which highlighted atoms are necessary, which are sufficient to rescue local behavior, and whether diffuse/mislocalized residuals should lower trust.",
                "## Caution",
                "This is a model-internal causal audit over decoder-facing latent states, not a wet-lab chemical causality claim.",
            ]
        )
        + "\n",
    )


def _select_v2_cards(card_scores: pd.DataFrame, max_cards: int) -> pd.DataFrame:
    k3 = card_scores[card_scores["k"].eq(3)].copy()
    if k3.empty:
        return pd.DataFrame()
    picks: List[pd.DataFrame] = []
    used: set[int] = set()
    criteria = [
        ("correct_localized_high_necessity", k3["full_official_correct"].eq(1) & k3["residual_localization_group"].eq("residual-localized"), "edit_pair_f1_drop", False, 2),
        ("correct_localized_high_rescue", k3["full_official_correct"].eq(1) & k3["residual_localization_group"].eq("residual-localized"), "edit_pair_f1_gain", False, 2),
        (
            "wrong_mislocalized",
            k3["full_official_correct"].eq(0) & k3["bond_edit_count"].gt(0) & k3["residual_localization_group"].eq("residual-diffuse"),
            "perp_center_mass_ratio",
            True,
            2,
        ),
        ("wrong_centerlocalized_edit_wrong", k3["full_official_correct"].eq(0) & k3["residual_localization_group"].eq("residual-localized"), "perp_center_mass_ratio", False, 2),
        ("bond3plus_hard", k3["bond_edit_count_bucket"].astype(str).eq("3+"), "edit_pair_f1_drop", False, 2),
        ("class3_class6_representative", k3["reaction_class"].isin([3, 6]), "edit_pair_f1_gain", False, 2),
    ]
    for tag, mask, sort_col, ascending, n in criteria:
        sub = k3[mask & (~k3["sample_id"].isin(used))].copy()
        if sort_col in sub:
            sub = sub.sort_values(sort_col, ascending=ascending)
        take = sub.head(n).copy()
        if take.empty:
            continue
        take["card_category"] = tag
        used.update(int(x) for x in take["sample_id"].tolist())
        picks.append(take)
        if sum(len(x) for x in picks) >= int(max_cards):
            break
    return pd.concat(picks, ignore_index=True).head(int(max_cards)) if picks else pd.DataFrame()


@torch.no_grad()
def make_v2_cards(
    *,
    model: torch.nn.Module,
    dataset_full,
    selected: pd.DataFrame,
    out_dir: Path,
    device: torch.device,
) -> pd.DataFrame:
    fig_dir = ensure_dir(out_dir / "figures")
    rows: List[Dict[str, Any]] = []
    for rec in selected.itertuples(index=False):
        sample_id = int(rec.sample_id)
        item = dataset_full[sample_id]
        batch_cpu = {k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else [v]) for k, v in item.items()}
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu, device)
        state = _extract_direction_state(model, batch, direction="retro")
        comp = _component_vectors(state)
        scores = {name: comp[name].detach().norm(dim=-1).cpu().numpy()[0] for name in COMPONENTS}
        active = state["flow_mask_bld"].squeeze(-1).detach().cpu().numpy()[0].astype(bool)
        masks = _structural_masks(batch_cpu["src_bond"][0], batch_cpu["tgt_bond"][0], batch_cpu["src_element"][0], batch_cpu["tgt_element"][0], active)
        top = _topk_idx(scores["perp"], active, 3)

        smid = state["s0_bld"] + state["delta_parallel_bld"]
        suppress_perp = state["delta_perp_bld"].clone()
        rescue_perp = torch.zeros_like(state["delta_perp_bld"])
        if len(top):
            idx = torch.as_tensor(top, device=suppress_perp.device, dtype=torch.long)
            suppress_perp[0, idx, :] = 0.0
            rescue_perp[0, idx, :] = state["delta_perp_bld"][0, idx, :]
        outs = {
            "smid": _decode_endpoint_state_with_scores(state, smid),
            "s1": _decode_endpoint_state_with_scores(state, state["s1_bld"]),
            "suppress": _decode_endpoint_state_with_scores(state, smid + suppress_perp * state["flow_mask_bld"]),
            "rescue": _decode_endpoint_state_with_scores(state, smid + rescue_perp * state["flow_mask_bld"]),
        }
        proxies = {
            name: _proxy_for_sample(batch_cpu=batch_cpu, sample_out=out, direction="retro", sample_id=sample_id, stage_name=name)
            for name, out in outs.items()
        }
        center_atoms = np.where(masks["reaction_center_atom"])[0].tolist()
        edit_pairs = masks["formed_pairs"] + masks["broken_pairs"] + masks["changed_pairs"]
        panels = [
            _draw_mol_panel("Source product", batch_cpu["tgt_element"][0], batch_cpu["tgt_bond"][0], batch_cpu["tgt_aroma"][0], batch_cpu["tgt_charge"][0], batch_cpu["tgt_mask"][0], center_atoms, edit_pairs),
            _draw_mol_panel("GT target", batch_cpu["src_element"][0], batch_cpu["src_bond"][0], batch_cpu["src_aroma"][0], batch_cpu["src_charge"][0], batch_cpu["src_mask"][0], center_atoms, edit_pairs),
            _draw_mol_panel("Smid decode", outs["smid"]["element"][0], outs["smid"]["bond"][0], outs["smid"]["aroma"][0], outs["smid"]["charge"][0], outs["smid"]["export_padding_mask"][0], center_atoms, edit_pairs),
            _draw_mol_panel("Full S1 decode", outs["s1"]["element"][0], outs["s1"]["bond"][0], outs["s1"]["aroma"][0], outs["s1"]["charge"][0], outs["s1"]["export_padding_mask"][0], center_atoms, edit_pairs),
            _draw_mol_panel("Suppress top3", outs["suppress"]["element"][0], outs["suppress"]["bond"][0], outs["suppress"]["aroma"][0], outs["suppress"]["charge"][0], outs["suppress"]["export_padding_mask"][0], center_atoms, edit_pairs),
            _draw_mol_panel("Rescue top3", outs["rescue"]["element"][0], outs["rescue"]["bond"][0], outs["rescue"]["aroma"][0], outs["rescue"]["charge"][0], outs["rescue"]["export_padding_mask"][0], center_atoms, edit_pairs),
            _draw_mol_panel("DeltaH_perp norm", batch_cpu["tgt_element"][0], batch_cpu["tgt_bond"][0], batch_cpu["tgt_aroma"][0], batch_cpu["tgt_charge"][0], batch_cpu["tgt_mask"][0], center_atoms, edit_pairs, scores["perp"]),
        ]
        W, H = 3 * 360, 3 * 300 + 210
        canvas = Image.new("RGB", (W, H), "white")
        for idx_panel, panel in enumerate(panels):
            canvas.paste(panel, ((idx_panel % 3) * 360, (idx_panel // 3) * 300))
        draw = ImageDraw.Draw(canvas)
        y = 900
        category = str(rec.card_category)
        draw.text((10, y), f"{category} sample={sample_id} class={int(rec.reaction_class)} bucket={rec.bond_edit_count_bucket}", fill="black")
        draw.text((10, y + 20), f"Necessity: official_drop={rec.official_drop:.3f} edit_drop={rec.edit_pair_f1_drop:.3f} formed_drop={rec.formed_f1_drop:.3f} center_drop={rec.center_atom_f1_drop:.3f}", fill="black")
        draw.text((10, y + 40), f"Sufficiency: official_gain={rec.official_gain:.3f} edit_gain={rec.edit_pair_f1_gain:.3f} formed_gain={rec.formed_f1_gain:.3f} center_gain={rec.center_atom_f1_gain:.3f}", fill="black")
        draw.text((10, y + 64), "Top atoms: atom | perp | center/edit/formed/broken", fill="black")
        for line_i, atom_idx in enumerate(top.tolist()):
            line = (
                f"{int(atom_idx):>3} | {scores['perp'][atom_idx]:.4f} | "
                f"{int(masks['reaction_center_atom'][atom_idx])}/{int(masks['edit_atom'][atom_idx])}/"
                f"{int(masks['formed_atom'][atom_idx])}/{int(masks['broken_atom'][atom_idx])}"
            )
            draw.text((20, y + 86 + 18 * line_i), line, fill="black")
        caption = "Faithful when suppression breaks and rescue restores local proxies; partial when only one side holds."
        draw.text((10, y + 148), caption, fill="black")
        path = fig_dir / f"{category}_{sample_id}.png"
        canvas.save(path)
        rows.append(
            {
                "sample_id": sample_id,
                "direction": "retro",
                "card_category": category,
                "reaction_class": int(rec.reaction_class),
                "bond_edit_count_bucket": str(rec.bond_edit_count_bucket),
                "figure_path": str(path),
                "top3_atoms": ",".join(str(int(x)) for x in top.tolist()),
                "official_drop": float(rec.official_drop),
                "edit_pair_f1_drop": float(rec.edit_pair_f1_drop),
                "formed_f1_drop": float(rec.formed_f1_drop),
                "center_atom_f1_drop": float(rec.center_atom_f1_drop),
                "official_gain": float(rec.official_gain),
                "edit_pair_f1_gain": float(rec.edit_pair_f1_gain),
                "formed_f1_gain": float(rec.formed_f1_gain),
                "center_atom_f1_gain": float(rec.center_atom_f1_gain),
                "smid_edit_f1": float(proxies["smid"]["edit_pair_f1"]),
                "s1_edit_f1": float(proxies["s1"]["edit_pair_f1"]),
                "suppress_edit_f1": float(proxies["suppress"]["edit_pair_f1"]),
                "rescue_edit_f1": float(proxies["rescue"]["edit_pair_f1"]),
            }
        )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_dir / "mechanism_card_v2_manifest.csv", index=False)
    _write_text(
        out_dir / "mechanism_card_v2_summary.md",
        "\n\n".join(
            [
                "# Mechanism Card v2 Summary",
                "Cards are illustrative. Core claims come from full-test tensor/proxy statistics.",
                markdown_table(
                    ["category", "sample", "class", "bucket", "edit drop", "edit gain", "smid/s1/suppress/rescue edit F1"],
                    [
                        [
                            r.card_category,
                            int(r.sample_id),
                            int(r.reaction_class),
                            r.bond_edit_count_bucket,
                            f"{r.edit_pair_f1_drop:.3f}",
                            f"{r.edit_pair_f1_gain:.3f}",
                            f"{r.smid_edit_f1:.3f}/{r.s1_edit_f1:.3f}/{r.suppress_edit_f1:.3f}/{r.rescue_edit_f1:.3f}",
                        ]
                        for r in manifest.itertuples(index=False)
                    ],
                )
                if not manifest.empty
                else "No cards selected.",
            ]
        )
        + "\n",
    )
    return manifest


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    ensure_dir(out_dir / "cache")
    device = torch.device(args.device)

    model, _ = load_model(args.checkpoint, device)
    dataset_full = load_h5_dataset("test", args.h5_root)
    dataset, selected_ids = _selected_dataset(dataset_full, int(args.max_samples))
    payload = collect_causal_rows(
        model=model,
        dataset=dataset,
        selected_ids=selected_ids,
        device=device,
        batch_size=int(args.eval_batch_size),
        random_repeats=int(args.random_repeats),
        seed=int(args.seed),
    )
    sample_df = payload["sample"]
    score_df = payload["score"]
    outputs = write_core_outputs(sample_df, score_df, out_dir)
    card_scores, grouped_scores = build_card_scores(sample_df, score_df, out_dir)
    selected = _select_v2_cards(card_scores, int(args.cards))
    manifest = make_v2_cards(model=model, dataset_full=dataset_full, selected=selected, out_dir=out_dir, device=device)
    write_summaries(
        out_dir=out_dir,
        metrics=outputs["metrics"],
        suppress=outputs["suppress"],
        rescue=outputs["rescue"],
        comparison=outputs["comparison"],
        score_df=score_df,
        card_scores=card_scores,
        grouped_scores=grouped_scores,
        card_manifest=manifest,
    )
    print(f"Saved mechanism-card causal audit outputs to {out_dir}")


if __name__ == "__main__":
    main()
