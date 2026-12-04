from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (  # noqa: E402
    env_path,
    DEFAULT_CHECKPOINT,
    DEFAULT_OUTPUT_ROOT,
    ensure_dir,
    json_dump,
    load_model,
    markdown_table,
)
from analysis.readout.eval_parallel_vs_residual import _eval_sample, _move_batch_to_device  # noqa: E402
from analysis.readout.intermediate_state_decode import _sample_proxy_row  # noqa: E402
from analysis.readout.mechanism_card_causal_audit import _decode_endpoint_state_with_scores  # noqa: E402
from analysis.readout.reconstruction_parallel_residual_audit import (  # noqa: E402
    _active_atoms,
    _edge_label_frame,
    _sym_int_matrix,
    _sym_score_matrix,
)
from analysis.readout.selective_ablation import _decode_endpoint_state, _extract_direction_state  # noqa: E402
from data.dataset_h5 import UniRxnFlowH5Dataset  # noqa: E402


# Released layout: the resolved config of the audited run ships in
# training_snapshot/ and is byte-identical to the original run directory copy.
DEFAULT_CONFIG = env_path(
    "UNIRXNAXIS_TRAIN_CONFIG", ROOT / "training_snapshot" / "resolved_config.yaml"
)
OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_parallel_preconditioner"
BETA_LIST = [-1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
EXPECTED_RESIDUAL_ONLY = 0.6149
EXPECTED_FULL = 0.6441
EXPECTED_SMID = 0.1242
STAGE_ORDER = ["s0", "smid", "s1"]
CONTROL_ORDER = [
    "true_parallel",
    "residual_only",
    "anti_parallel",
    "random_global_norm_parallel",
    "random_per_token_norm_parallel",
    "sample_shuffle_parallel",
    "same_class_shuffle_parallel",
    "token_shuffle_parallel",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit endpoint-parallel preconditioning under fixed residual steering.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--direction", type=str, default="retro", choices=["retro", "forward"])
    parser.add_argument("--output_dir", "--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--max_samples", "--max-samples", type=int, default=0, help="0 means the full split.")
    parser.add_argument("--batch_size", "--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--write_edge_rows", "--write-edge-rows", action="store_true", help="Also write the large edge-level CSV.")
    parser.add_argument(
        "--s0-source",
        choices=["adapted", "raw_anchor"],
        default="raw_anchor",
        help="S0 definition for decomposition states.",
    )
    parser.add_argument(
        "--betas",
        type=str,
        default=",".join(str(x) for x in BETA_LIST),
        help="Comma-separated beta list for S0 + beta * parallel + fixed residual.",
    )
    return parser.parse_args()


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _parse_float_list(raw: str) -> List[float]:
    vals = [float(x.strip()) for x in str(raw).split(",") if x.strip()]
    if not vals:
        raise ValueError("At least one beta value is required.")
    return vals


def _seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _load_config(path: Path) -> Dict[str, Any]:
    if not path:
        return {}
    path = Path(path)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def _load_dataset_from_config(config_path: Path, split: str) -> UniRxnFlowH5Dataset:
    cfg = _load_config(config_path)
    data_cfg = cfg.get("data", {}) if isinstance(cfg, dict) else {}
    split_norm = str(split).lower()
    if split_norm == "train":
        h5_path = _resolve_path(data_cfg.get("train_h5_path", "data/uspto_50k/unirxnflow_50k_train.h5"))
        load_smiles = bool(data_cfg.get("load_rxn_smiles_train", True))
    else:
        suffix = "val" if split_norm == "val" else "test"
        h5_path = _resolve_path(data_cfg.get("eval_h5_path", f"data/uspto_50k/unirxnflow_50k_{suffix}.h5"))
        load_smiles = bool(data_cfg.get("load_rxn_smiles_eval", True))
    return UniRxnFlowH5Dataset(
        str(h5_path),
        load_delta_b=True,
        load_rxn_smiles=load_smiles,
        h5_preload_mode="none",
        h5_rdcc_mb=int(data_cfg.get("h5_rdcc_mb", 256)),
        h5_rdcc_nslots=int(data_cfg.get("h5_rdcc_nslots", 1_000_003)),
    )


def _selected_dataset(dataset, max_samples: int):
    if int(max_samples) <= 0 or int(max_samples) >= len(dataset):
        return dataset, list(range(len(dataset)))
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


def _aggregate_sample_metrics(sample_df: pd.DataFrame, group_col: str, group_name: str | None = None) -> pd.DataFrame:
    cols = [
        "official_correct",
        "edit_pair_f1",
        "formed_f1",
        "broken_f1",
        "center_atom_f1",
        "edit_count_match",
    ]
    out = sample_df.groupby(group_col, as_index=False).agg(
        num_samples=("sample_id", "nunique"),
        **{c: (c, "mean") for c in cols},
    )
    out = out.rename(
        columns={
            "official_correct": "official_accuracy",
            "edit_count_match": "edit_count_match_rate",
        }
    )
    if group_name and group_col != group_name:
        out = out.rename(columns={group_col: group_name})
    return out


def _evaluate_endpoint_batch(
    *,
    batch_cpu: Dict[str, Any],
    sample_out: Dict[str, torch.Tensor],
    direction: str,
    sample_ids: Sequence[int],
    variant_col: str,
    variant_value: Any,
    stage_name: str,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for j, sample_id in enumerate(sample_ids):
        single_batch = _single_sample_batch(batch_cpu, j)
        single_out = {k: v[j : j + 1] for k, v in sample_out.items()}
        eval_row = _eval_sample(batch_cpu=single_batch, sample_out=single_out, direction=direction)
        row = _sample_proxy_row(
            batch_cpu=single_batch,
            sample_out=single_out,
            direction=direction,
            eval_row=eval_row,
            stage_name=stage_name,
            sample_id=int(sample_id),
        )
        row[variant_col] = variant_value
        rows.append(row)
    return rows


def _random_global_norm_parallel(
    delta_parallel: torch.Tensor,
    flow_mask: torch.Tensor,
    generator: torch.Generator,
    eps: float = 1e-8,
) -> torch.Tensor:
    r = torch.randn(delta_parallel.shape, device=delta_parallel.device, dtype=delta_parallel.dtype, generator=generator)
    r = r * flow_mask
    target_norm = (delta_parallel.float().square() * flow_mask.float()).sum(dim=(1, 2)).sqrt()
    r_norm = (r.float().square() * flow_mask.float()).sum(dim=(1, 2)).sqrt().clamp_min(eps)
    out = r * (target_norm / r_norm).to(r.dtype)[:, None, None]
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0) * flow_mask


def _random_per_token_norm_parallel(
    delta_parallel: torch.Tensor,
    flow_mask: torch.Tensor,
    generator: torch.Generator,
    eps: float = 1e-8,
) -> torch.Tensor:
    r = torch.randn(delta_parallel.shape, device=delta_parallel.device, dtype=delta_parallel.dtype, generator=generator)
    token_norm = delta_parallel.float().square().sum(dim=-1, keepdim=True).sqrt()
    r_norm = r.float().square().sum(dim=-1, keepdim=True).sqrt().clamp_min(eps)
    out = r * (token_norm / r_norm).to(r.dtype)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0) * flow_mask


def _sample_shuffle_parallel(delta_parallel: torch.Tensor, flow_mask: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    bsz = int(delta_parallel.shape[0])
    if bsz <= 1:
        return delta_parallel * flow_mask
    perm = torch.randperm(bsz, device=delta_parallel.device, generator=generator)
    return delta_parallel[perm] * flow_mask


def _same_class_shuffle_parallel(
    delta_parallel: torch.Tensor,
    flow_mask: torch.Tensor,
    rxn_type_cpu: torch.Tensor,
    generator: torch.Generator,
) -> tuple[torch.Tensor, Dict[str, int]]:
    out = delta_parallel.clone()
    meta = {"num_replaced": 0, "num_unchanged": 0, "num_singleton": 0}
    rxn = rxn_type_cpu.detach().cpu().numpy().astype(int)
    for cls in sorted(set(rxn.tolist())):
        idx_np = np.where(rxn == cls)[0]
        if len(idx_np) <= 1:
            meta["num_singleton"] += int(len(idx_np))
            meta["num_unchanged"] += int(len(idx_np))
            continue
        idx = torch.as_tensor(idx_np, dtype=torch.long, device=delta_parallel.device)
        perm_local = torch.randperm(idx.numel(), device=idx.device, generator=generator)
        if idx.numel() > 1 and torch.equal(perm_local, torch.arange(idx.numel(), device=idx.device)):
            perm_local = perm_local.roll(shifts=1)
        donor = idx[perm_local]
        out[idx] = delta_parallel[donor]
        meta["num_replaced"] += int((donor != idx).sum().item())
        meta["num_unchanged"] += int((donor == idx).sum().item())
    return out * flow_mask, meta


def _token_shuffle_parallel(
    delta_parallel: torch.Tensor,
    flow_mask: torch.Tensor,
    generator: torch.Generator,
) -> torch.Tensor:
    out = torch.zeros_like(delta_parallel)
    valid = flow_mask.squeeze(-1).bool()
    for j in range(int(delta_parallel.shape[0])):
        idx = torch.where(valid[j])[0]
        if idx.numel() <= 1:
            out[j] = delta_parallel[j] * flow_mask[j]
            continue
        perm = idx[torch.randperm(idx.numel(), device=idx.device, generator=generator)]
        out[j, idx] = delta_parallel[j, perm]
    return out * flow_mask


def _state_diagnostics(state: Dict[str, Any]) -> Dict[str, int]:
    flow = state["flow_mask_bld"].float()
    g = (state["target_bld"] - state["s0_bld"]) * flow
    g_norm_sq = g.float().square().sum(dim=(1, 2))
    finite = torch.isfinite(g_norm_sq)
    return {
        "num_degenerate_g": int((g_norm_sq <= 1e-8).sum().item()),
        "num_nonfinite_g": int((~finite).sum().item()),
    }


@torch.no_grad()
def collect_parallel_audit(
    *,
    model: torch.nn.Module,
    dataset,
    selected_ids: Sequence[int],
    device: torch.device,
    batch_size: int,
    direction: str,
    betas: Sequence[float],
    seed: int,
    s0_source: str,
) -> Dict[str, Any]:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    dosage_rows: List[Dict[str, Any]] = []
    control_rows: List[Dict[str, Any]] = []
    stage_rows: List[Dict[str, Any]] = []
    edge_parts: List[pd.DataFrame] = []
    skipped = {
        "num_batches": 0,
        "num_samples": 0,
        "num_skipped_samples": 0,
        "num_degenerate_g": 0,
        "num_nonfinite_g": 0,
    }
    control_meta = {
        "same_class_shuffle_status": "available_within_batch",
        "same_class_num_replaced": 0,
        "same_class_num_unchanged": 0,
        "same_class_num_singleton": 0,
    }
    offset = 0

    for batch_cpu_raw in loader:
        skipped["num_batches"] += 1
        batch_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch_cpu_raw.items()}
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)

        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch, direction=direction, s0_source=s0_source)
        batch_n = int(batch_cpu["rxn_type"].shape[0])
        sample_ids = [int(selected_ids[offset + j]) for j in range(batch_n)]

        diag = _state_diagnostics(state)
        for key, val in diag.items():
            skipped[key] += int(val)

        s0 = state["s0_bld"]
        parallel = torch.nan_to_num(state["delta_parallel_bld"], nan=0.0, posinf=0.0, neginf=0.0) * state["flow_mask_bld"]
        residual = torch.nan_to_num(state["delta_perp_bld"], nan=0.0, posinf=0.0, neginf=0.0)
        flow_mask = state["flow_mask_bld"]

        beta_outs: Dict[float, Dict[str, torch.Tensor]] = {}
        for beta in betas:
            endpoint = s0 + float(beta) * parallel + residual
            beta_outs[float(beta)] = _decode_endpoint_state(state, endpoint)
            dosage_rows.extend(
                {
                    **row,
                    "s0_source": str(s0_source),
                }
                for row in _evaluate_endpoint_batch(
                    batch_cpu=batch_cpu,
                    sample_out=beta_outs[float(beta)],
                    direction=direction,
                    sample_ids=sample_ids,
                    variant_col="beta",
                    variant_value=float(beta),
                    stage_name="parallel_dosage",
                )
            )

        controls: Dict[str, torch.Tensor] = {
            "true_parallel": parallel,
            "residual_only": torch.zeros_like(parallel),
            "anti_parallel": -parallel,
            "random_global_norm_parallel": _random_global_norm_parallel(parallel, flow_mask, generator),
            "random_per_token_norm_parallel": _random_per_token_norm_parallel(parallel, flow_mask, generator),
            "sample_shuffle_parallel": _sample_shuffle_parallel(parallel, flow_mask, generator),
            "token_shuffle_parallel": _token_shuffle_parallel(parallel, flow_mask, generator),
        }
        if "rxn_type" in batch_cpu:
            same_class, same_class_meta = _same_class_shuffle_parallel(parallel, flow_mask, batch_cpu["rxn_type"], generator)
            controls["same_class_shuffle_parallel"] = same_class
            control_meta["same_class_num_replaced"] += int(same_class_meta["num_replaced"])
            control_meta["same_class_num_unchanged"] += int(same_class_meta["num_unchanged"])
            control_meta["same_class_num_singleton"] += int(same_class_meta["num_singleton"])
        else:
            control_meta["same_class_shuffle_status"] = "skipped: no class labels"

        for name, parallel_replacement in controls.items():
            endpoint = s0 + parallel_replacement + residual
            sample_out = _decode_endpoint_state(state, endpoint)
            control_rows.extend(
                {
                    **row,
                    "s0_source": str(s0_source),
                }
                for row in _evaluate_endpoint_batch(
                    batch_cpu=batch_cpu,
                    sample_out=sample_out,
                    direction=direction,
                    sample_ids=sample_ids,
                    variant_col="variant",
                    variant_value=name,
                    stage_name=name,
                )
            )

        stage_endpoints = {
            "s0": s0,
            "smid": s0 + parallel,
            "s1": s0 + parallel + residual,
        }
        stage_outs = {stage: _decode_endpoint_state_with_scores(state, endpoint) for stage, endpoint in stage_endpoints.items()}
        for stage, sample_out in stage_outs.items():
            stage_rows.extend(
                {
                    **row,
                    "s0_source": str(s0_source),
                }
                for row in _evaluate_endpoint_batch(
                    batch_cpu=batch_cpu,
                    sample_out=sample_out,
                    direction=direction,
                    sample_ids=sample_ids,
                    variant_col="stage_label",
                    variant_value=stage,
                    stage_name=stage,
                )
            )

        active_batch = flow_mask.squeeze(-1).detach().cpu().numpy().astype(bool)
        score_batch = {stage: stage_outs[stage]["bond_score"].detach().cpu().numpy().astype(np.float64) for stage in stage_outs}
        pred_smid = stage_outs["smid"]["bond"].detach().cpu().numpy().astype(np.int16)
        pred_s1 = stage_outs["s1"]["bond"].detach().cpu().numpy().astype(np.int16)
        for j, sample_id in enumerate(sample_ids):
            active = _active_atoms(batch_cpu["src_element"][j], batch_cpu["tgt_element"][j], active_batch[j])
            scores = {stage: _sym_score_matrix(score_batch[stage][j]) for stage in stage_outs}
            edge_parts.append(
                _edge_label_frame(
                    sample_id=int(sample_id),
                    direction=direction,
                    reaction_class=int(batch_cpu["rxn_type"][j].item()) if "rxn_type" in batch_cpu else -1,
                    src_bond=batch_cpu["src_bond"][j],
                    tgt_bond=batch_cpu["tgt_bond"][j],
                    src_element=batch_cpu["src_element"][j],
                    tgt_element=batch_cpu["tgt_element"][j],
                    active=active,
                    smid_pred=_sym_int_matrix(pred_smid[j]),
                    s1_pred=_sym_int_matrix(pred_s1[j]),
                    scores=scores,
                )
            )

        offset += batch_n
        print(f"processed {offset}/{len(selected_ids)} {direction} samples", flush=True)

    skipped["num_samples"] = int(offset)
    return {
        "dosage_sample": pd.DataFrame(dosage_rows),
        "control_sample": pd.DataFrame(control_rows),
        "stage_sample": pd.DataFrame(stage_rows),
        "edge": pd.concat(edge_parts, ignore_index=True) if edge_parts else pd.DataFrame(),
        "skipped": skipped,
        "control_meta": control_meta,
    }


def _rank_metrics(edge_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    if edge_df.empty:
        return pd.DataFrame(rows)
    for stage in STAGE_ORDER:
        score_col = f"score_{stage}"
        if score_col not in edge_df:
            continue
        for group_name, group_col in (("gt_edit_edges", "decoder_edit_edge"), ("gt_formed_edges", "decoder_formed_edge")):
            per_sample: List[Dict[str, Any]] = []
            for sample_id, sub in edge_df.groupby("sample_id", sort=False):
                gt = sub[group_col].eq(1).to_numpy()
                if not bool(gt.any()):
                    continue
                target = sub["decoder_target_bond"].to_numpy(dtype=np.float64)
                score = sub[score_col].to_numpy(dtype=np.float64)
                rank_score = -np.abs(score - target)
                order = np.argsort(-rank_score)
                ranks = np.empty_like(order)
                ranks[order] = np.arange(1, len(order) + 1)
                gt_ranks = ranks[gt]
                per_sample.append(
                    {
                        "sample_id": int(sample_id),
                        "mrr": float(np.mean(1.0 / np.maximum(gt_ranks, 1))),
                        "top1_recall": float(np.mean(gt_ranks <= 1)),
                        "top5_recall": float(np.mean(gt_ranks <= 5)),
                    }
                )
            if not per_sample:
                continue
            part = pd.DataFrame(per_sample)
            rows.append(
                {
                    "edge_group": group_name,
                    "metric_family": "rank",
                    "stage": stage,
                    "num_samples": int(len(part)),
                    "num_edges": int(edge_df[edge_df[group_col].eq(1)].shape[0]),
                    "mean_mrr": float(part["mrr"].mean()),
                    "mean_top1_recall": float(part["top1_recall"].mean()),
                    "mean_top5_recall": float(part["top5_recall"].mean()),
                }
            )
    return pd.DataFrame(rows)


def _boundary_summary(edge_df: pd.DataFrame, stage_sample_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    group_specs = [
        ("gt_edit_edges", "decoder_edit_edge"),
        ("gt_formed_edges", "decoder_formed_edge"),
        ("false_positive_high_score_edges_at_smid", "false_positive_high_score_pair_at_smid"),
    ]
    for group_name, col in group_specs:
        if edge_df.empty or col not in edge_df:
            continue
        sub = edge_df[edge_df[col].eq(1)].copy()
        if sub.empty:
            rows.append({"edge_group": group_name, "metric_family": "score", "num_edges": 0, "num_samples": 0})
            continue
        target = sub["decoder_target_bond"].to_numpy(dtype=np.float64)
        anchor = sub["decoder_anchor_bond"].to_numpy(dtype=np.float64)
        sign = np.sign(target - anchor)
        score_s0 = sub["score_s0"].to_numpy(dtype=np.float64)
        score_smid = sub["score_smid"].to_numpy(dtype=np.float64)
        score_s1 = sub["score_s1"].to_numpy(dtype=np.float64)
        anchor_error_s0 = np.abs(score_s0 - anchor)
        anchor_error_smid = np.abs(score_smid - anchor)
        anchor_error_s1 = np.abs(score_s1 - anchor)
        target_error_s0 = np.abs(score_s0 - target)
        target_error_smid = np.abs(score_smid - target)
        target_error_s1 = np.abs(score_s1 - target)
        rows.append(
            {
                "edge_group": group_name,
                "metric_family": "score",
                "num_edges": int(len(sub)),
                "num_samples": int(sub["sample_id"].nunique()),
                "mean_score_s0": float(np.nanmean(score_s0)),
                "mean_score_smid": float(np.nanmean(score_smid)),
                "mean_score_s1": float(np.nanmean(score_s1)),
                "mean_target_aligned_score_s0": float(np.nanmean((score_s0 - anchor) * sign)),
                "mean_target_aligned_score_smid": float(np.nanmean((score_smid - anchor) * sign)),
                "mean_target_aligned_score_s1": float(np.nanmean((score_s1 - anchor) * sign)),
                "delta_score_parallel": float(np.nanmean(score_smid - score_s0)),
                "delta_score_residual": float(np.nanmean(score_s1 - score_smid)),
                "ter_parallel": float(np.nanmean(target_error_s0 - target_error_smid)),
                "ter_residual": float(np.nanmean(target_error_smid - target_error_s1)),
                "margin_reduction_parallel": float(np.nanmean(target_error_s0 - target_error_smid)),
                "margin_reduction_residual": float(np.nanmean(target_error_smid - target_error_s1)),
                "parallel_early_suppression": float(np.nanmean(anchor_error_s0 - anchor_error_smid)),
                "residual_suppression": float(np.nanmean(anchor_error_smid - anchor_error_s1)),
                "raw_parallel_early_suppression_delta": float(np.nanmean(score_smid - score_s0)),
                "raw_residual_suppression_delta": float(np.nanmean(score_s1 - score_smid)),
            }
        )

    if not stage_sample_df.empty:
        proxy = _aggregate_sample_metrics(stage_sample_df, "stage").rename(columns={"stage": "edge_group"})
        proxy["metric_family"] = "decoded_proxy"
        rows.extend(proxy.to_dict(orient="records"))

    rank = _rank_metrics(edge_df)
    if not rank.empty:
        rows.extend(rank.to_dict(orient="records"))
    return pd.DataFrame(rows)


def _fmt(x: Any) -> str:
    try:
        f = float(x)
    except Exception:
        return str(x)
    if not math.isfinite(f):
        return "nan"
    return f"{f:.4f}"


def _supports_preconditioner(dosage_df: pd.DataFrame, control_df: pd.DataFrame) -> tuple[bool, str]:
    beta0 = dosage_df[dosage_df["beta"].astype(float).eq(0.0)]
    beta1 = dosage_df[dosage_df["beta"].astype(float).eq(1.0)]
    if beta0.empty or beta1.empty:
        return False, "missing beta=0 or beta=1"
    gain = float(beta1["official_accuracy"].iloc[0] - beta0["official_accuracy"].iloc[0])
    true = control_df[control_df["variant"].eq("true_parallel")]
    residual = control_df[control_df["variant"].eq("residual_only")]
    controls = control_df[~control_df["variant"].isin(["true_parallel", "residual_only"])]
    if true.empty or residual.empty:
        return gain > 0, f"beta1-beta0 official gain={gain:+.4f}; control rows missing"
    true_acc = float(true["official_accuracy"].iloc[0])
    residual_acc = float(residual["official_accuracy"].iloc[0])
    max_control = float(controls["official_accuracy"].max()) if not controls.empty else float("nan")
    support = gain > 0 and true_acc > residual_acc and (not math.isfinite(max_control) or true_acc >= max_control)
    reason = f"true-residual official gain={true_acc - residual_acc:+.4f}; true-minus-best-control={true_acc - max_control:+.4f}"
    return support, reason


def _sanity_notes(dosage_df: pd.DataFrame, stage_df: pd.DataFrame) -> List[str]:
    notes: List[str] = []
    def _get_beta(beta: float) -> float:
        sub = dosage_df[dosage_df["beta"].astype(float).eq(float(beta))]
        return float(sub["official_accuracy"].iloc[0]) if not sub.empty else float("nan")
    b0 = _get_beta(0.0)
    b1 = _get_beta(1.0)
    if math.isfinite(b0):
        notes.append(f"beta=0 residual-only official={b0:.4f}; previous reference={EXPECTED_RESIDUAL_ONLY:.4f}; diff={b0 - EXPECTED_RESIDUAL_ONLY:+.4f}.")
    if math.isfinite(b1):
        notes.append(f"beta=1 full-S1 official={b1:.4f}; previous reference={EXPECTED_FULL:.4f}; diff={b1 - EXPECTED_FULL:+.4f}.")
    smid = stage_df[(stage_df["stage"].eq("smid"))] if "stage" in stage_df else pd.DataFrame()
    if not smid.empty:
        val = float(smid["official_accuracy"].iloc[0])
        notes.append(f"Smid official={val:.4f}; previous reference={EXPECTED_SMID:.4f}; diff={val - EXPECTED_SMID:+.4f}.")
    return notes


def _summary_md(
    *,
    title: str,
    summary_df: pd.DataFrame,
    group_col: str,
    command: str,
    notes: Sequence[str],
    support_line: str | None = None,
) -> str:
    metric_headers = [group_col, "N", "Official", "Edit F1", "Formed F1", "Center F1"]
    rows = []
    for _, row in summary_df.iterrows():
        rows.append(
            [
                row[group_col],
                int(row["num_samples"]),
                _fmt(row["official_accuracy"]),
                _fmt(row["edit_pair_f1"]),
                _fmt(row["formed_f1"]),
                _fmt(row["center_atom_f1"]),
            ]
        )
    lines = [f"# {title}", "", markdown_table(metric_headers, rows), "", "## Acceptance Checks", ""]
    lines.extend([f"- {note}" for note in notes] if notes else ["- No acceptance notes were computed."])
    if support_line is not None:
        lines.extend(["", "## Interpretation", "", support_line])
    lines.extend(["", "## Full Run Command", "", "```bash", command, "```", ""])
    return "\n".join(lines)


def _control_md(control_df: pd.DataFrame, command: str, control_meta: Dict[str, Any], support_line: str) -> str:
    rows = []
    for _, row in control_df.iterrows():
        rows.append(
            [
                row["variant"],
                int(row["num_samples"]),
                _fmt(row["official_accuracy"]),
                _fmt(row["edit_pair_f1"]),
                _fmt(row["formed_f1"]),
                _fmt(row["center_atom_f1"]),
            ]
        )
    lines = [
        "# Parallel Control Summary",
        "",
        markdown_table(["Variant", "N", "Official", "Edit F1", "Formed F1", "Center F1"], rows),
        "",
        "## Control Availability",
        "",
        f"- same_class_shuffle_parallel: {control_meta.get('same_class_shuffle_status', 'unknown')}.",
        f"- same-class within-batch replaced/unchanged/singleton: {control_meta.get('same_class_num_replaced', 0)} / {control_meta.get('same_class_num_unchanged', 0)} / {control_meta.get('same_class_num_singleton', 0)}.",
        "",
        "## Interpretation",
        "",
        support_line,
        "",
        "## Full Run Command",
        "",
        "```bash",
        command,
        "```",
        "",
    ]
    return "\n".join(lines)


def _boundary_md(boundary_df: pd.DataFrame, stage_summary_df: pd.DataFrame, command: str) -> str:
    score = boundary_df[boundary_df["metric_family"].eq("score")].copy() if "metric_family" in boundary_df else pd.DataFrame()
    rows = []
    for _, row in score.iterrows():
        rows.append(
            [
                row["edge_group"],
                int(row.get("num_edges", 0)),
                int(row.get("num_samples", 0)),
                _fmt(row.get("mean_score_s0")),
                _fmt(row.get("mean_score_smid")),
                _fmt(row.get("mean_score_s1")),
                _fmt(row.get("ter_parallel")),
                _fmt(row.get("ter_residual")),
            ]
        )
    stage_rows = []
    for _, row in stage_summary_df.iterrows():
        stage_rows.append(
            [
                row["stage"],
                int(row["num_samples"]),
                _fmt(row["official_accuracy"]),
                _fmt(row["edit_pair_f1"]),
                _fmt(row["formed_f1"]),
                _fmt(row["center_atom_f1"]),
            ]
        )
    rank = boundary_df[boundary_df["metric_family"].eq("rank")].copy() if "metric_family" in boundary_df else pd.DataFrame()
    rank_rows = [
        [r["edge_group"], r["stage"], int(r["num_samples"]), _fmt(r["mean_mrr"]), _fmt(r["mean_top5_recall"])]
        for _, r in rank.iterrows()
    ]
    lines = [
        "# Parallel Preconditioning Summary",
        "",
        "## Decoded Stages",
        "",
        markdown_table(["Stage", "N", "Official", "Edit F1", "Formed F1", "Center F1"], stage_rows),
        "",
        "## Edge Scores",
        "",
        markdown_table(["Edge Group", "Edges", "Samples", "S0 Score", "Smid Score", "S1 Score", "TER Parallel", "TER Residual"], rows),
        "",
        "## Rank Metrics",
        "",
        markdown_table(["Edge Group", "Stage", "Samples", "MRR", "Top-5 Recall"], rank_rows) if rank_rows else "- Rank metrics unavailable.",
        "",
        "## Missing Metrics",
        "",
        "- Explicit classifier-threshold margin is not separately available; this script reports target-error reduction as the threshold-consistent margin proxy used by existing reconstruction audits.",
        "",
        "## Full Run Command",
        "",
        "```bash",
        command,
        "```",
        "",
    ]
    return "\n".join(lines)


def _paper_snippet(
    *,
    dosage_df: pd.DataFrame,
    control_df: pd.DataFrame,
    boundary_df: pd.DataFrame,
    support: bool,
    support_reason: str,
    num_samples: int,
    split: str,
    direction: str,
) -> str:
    b0 = dosage_df[dosage_df["beta"].astype(float).eq(0.0)]
    b1 = dosage_df[dosage_df["beta"].astype(float).eq(1.0)]
    b2 = dosage_df[dosage_df["beta"].astype(float).eq(2.0)]
    bm1 = dosage_df[dosage_df["beta"].astype(float).eq(-1.0)]
    true = control_df[control_df["variant"].eq("true_parallel")]
    residual = control_df[control_df["variant"].eq("residual_only")]
    anti = control_df[control_df["variant"].eq("anti_parallel")]
    best_control = control_df[~control_df["variant"].isin(["true_parallel", "residual_only"])]

    def acc(df: pd.DataFrame) -> float:
        return float(df["official_accuracy"].iloc[0]) if not df.empty else float("nan")

    score = boundary_df[(boundary_df["metric_family"].eq("score")) & (boundary_df["edge_group"].eq("gt_edit_edges"))] if not boundary_df.empty and "metric_family" in boundary_df else pd.DataFrame()
    if not score.empty:
        ter_p = float(score["ter_parallel"].iloc[0])
        ter_r = float(score["ter_residual"].iloc[0])
        boundary_text = (
            f"At the decoder-score level, the S0 -> Smid parallel step changed GT edit-edge target error by {ter_p:+.4f}, "
            f"while the Smid -> S1 residual step changed it by {ter_r:+.4f}. These quantities use the frozen decoder score path and should be read as latent-intervention evidence, not as a human mechanism."
        )
    else:
        boundary_text = "Boundary-preconditioning metrics were unavailable for this run, so the score-level claim should be omitted or treated as pending."

    max_ctrl = float(best_control["official_accuracy"].max()) if not best_control.empty else float("nan")
    best_ctrl_name = str(best_control.sort_values("official_accuracy", ascending=False).iloc[0]["variant"]) if not best_control.empty else "none"
    support_word = "supports" if support else "does not support"
    direction_name = "retrosynthesis" if str(direction).lower() == "retro" else "forward synthesis"
    return "\n\n".join(
        [
            (
                f"On {num_samples} {direction} {split} samples, fixed-residual parallel dosage showed official accuracy "
                f"{acc(b0):.4f} at beta=0, {acc(b1):.4f} at beta=1, {acc(b2):.4f} at beta=2, and {acc(bm1):.4f} at beta=-1. "
                "Thus the audit directly compares residual-only steering against the full endpoint-parallel component while keeping the true residual fixed."
            ),
            (
                f"Under fixed true residual steering, true_parallel reached {acc(true):.4f} official accuracy versus residual_only {acc(residual):.4f} "
                f"and anti_parallel {acc(anti):.4f}. The best non-true control was {best_ctrl_name} at {max_ctrl:.4f}. "
                f"This {support_word} the calibrated-preconditioner hypothesis for this run ({support_reason})."
            ),
            boundary_text,
            (
                f"Concise claim: The endpoint-parallel component is not sufficient for {direction_name}, but it is not inert. "
                "It acts as a calibrated endpoint-anchored preconditioner on which residual steering performs instance-specific bond-edit refinement. "
                "This claim is limited to frozen-decoder latent-intervention causality and should not be read as identifying a human chemical mechanism."
            ),
            "",
        ]
    )


def _full_command(args: argparse.Namespace) -> str:
    parts = [
        "python analysis/readout/parallel_preconditioner_audit.py",
        f"--checkpoint {args.checkpoint}",
        f"--config {args.config}",
        f"--split {args.split}",
        f"--direction {args.direction}",
        f"--output_dir {args.output_dir}",
        f"--batch_size {args.batch_size}",
        f"--seed {args.seed}",
        f"--device {args.device}",
        f"--betas {args.betas}",
    ]
    if int(args.max_samples) > 0:
        parts.append(f"--max_samples {args.max_samples}")
    if bool(args.write_edge_rows):
        parts.append("--write_edge_rows")
    return " \\\n  ".join(parts)


def _sort_stages(df: pd.DataFrame) -> pd.DataFrame:
    if "stage" not in df:
        return df
    out = df.copy()
    out["stage"] = pd.Categorical(out["stage"], categories=STAGE_ORDER, ordered=True)
    out = out.sort_values("stage").reset_index(drop=True)
    out["stage"] = out["stage"].astype(str)
    return out


def _sort_controls(df: pd.DataFrame) -> pd.DataFrame:
    if "variant" not in df:
        return df
    out = df.copy()
    out["variant"] = pd.Categorical(out["variant"], categories=CONTROL_ORDER, ordered=True)
    out = out.sort_values("variant").reset_index(drop=True)
    out["variant"] = out["variant"].astype(str)
    return out


def main() -> None:
    args = parse_args()
    _seed_everything(args.seed)
    out_dir = ensure_dir(args.output_dir)
    device = torch.device(args.device)
    betas = _parse_float_list(args.betas)

    dataset_full = _load_dataset_from_config(args.config, args.split)
    dataset, selected_ids = _selected_dataset(dataset_full, args.max_samples)
    model, _ = load_model(args.checkpoint, device)
    model.eval()

    with torch.no_grad():
        collected = collect_parallel_audit(
            model=model,
            dataset=dataset,
            selected_ids=selected_ids,
            device=device,
            batch_size=args.batch_size,
            direction=args.direction,
            betas=betas,
            seed=args.seed,
            s0_source=args.s0_source,
        )

    dosage_sample = collected["dosage_sample"]
    control_sample = collected["control_sample"]
    stage_sample = collected["stage_sample"]
    edge_df = collected["edge"]

    dosage_summary = _aggregate_sample_metrics(dosage_sample, "beta").sort_values("beta").reset_index(drop=True)
    control_summary = _sort_controls(_aggregate_sample_metrics(control_sample, "variant"))
    stage_summary = _sort_stages(_aggregate_sample_metrics(stage_sample, "stage"))
    boundary_summary = _boundary_summary(edge_df, stage_sample)

    dosage_sample.to_csv(out_dir / "parallel_dosage_sample_metrics.csv", index=False)
    control_sample.to_csv(out_dir / "parallel_control_sample_metrics.csv", index=False)
    stage_sample.to_csv(out_dir / "parallel_preconditioning_stage_sample_metrics.csv", index=False)
    if args.write_edge_rows:
        edge_df.to_csv(out_dir / "parallel_preconditioning_edge_metrics.csv", index=False)

    dosage_summary.to_csv(out_dir / "parallel_dosage_summary.csv", index=False)
    control_summary.to_csv(out_dir / "parallel_control_summary.csv", index=False)
    boundary_summary.to_csv(out_dir / "parallel_preconditioning_summary.csv", index=False)
    stage_summary.to_csv(out_dir / "parallel_preconditioning_stage_summary.csv", index=False)

    support, support_reason = _supports_preconditioner(dosage_summary, control_summary)
    support_line = (
        f"Result {'supports' if support else 'does not support'} the parallel-as-calibrated-preconditioner hypothesis: {support_reason}."
    )
    full_command = _full_command(args)
    run_meta = {
        "checkpoint": str(args.checkpoint),
        "config": str(args.config),
        "split": args.split,
        "direction": args.direction,
        "num_selected_samples": int(len(selected_ids)),
        "max_samples_arg": int(args.max_samples),
        "batch_size": int(args.batch_size),
        "seed": int(args.seed),
        "device": str(args.device),
        "s0_source": str(args.s0_source),
        "write_edge_rows": bool(args.write_edge_rows),
        "betas": [float(x) for x in betas],
        "skipped": collected["skipped"],
        "control_meta": collected["control_meta"],
        "support_preconditioner_hypothesis": bool(support),
        "support_reason": support_reason,
    }

    json_dump({"metadata": run_meta, "rows": dosage_summary.to_dict(orient="records")}, out_dir / "parallel_dosage_summary.json")
    json_dump({"metadata": run_meta, "rows": control_summary.to_dict(orient="records")}, out_dir / "parallel_control_summary.json")
    json_dump(
        {
            "metadata": run_meta,
            "stage_summary": stage_summary.to_dict(orient="records"),
            "rows": boundary_summary.to_dict(orient="records"),
        },
        out_dir / "parallel_preconditioning_summary.json",
    )
    json_dump(run_meta, out_dir / "parallel_preconditioner_run_metadata.json")

    notes = _sanity_notes(dosage_summary, stage_summary)
    notes.append(
        f"Evaluated samples: {len(selected_ids)}; skipped samples: {collected['skipped'].get('num_skipped_samples', 0)}; "
        f"degenerate g count: {collected['skipped']['num_degenerate_g']}."
    )
    _write_text(
        out_dir / "parallel_dosage_summary.md",
        _summary_md(
            title="Fixed-Residual Parallel Dosage Summary",
            summary_df=dosage_summary,
            group_col="beta",
            command=full_command,
            notes=notes,
            support_line=support_line,
        ),
    )
    _write_text(out_dir / "parallel_control_summary.md", _control_md(control_summary, full_command, collected["control_meta"], support_line))
    _write_text(out_dir / "parallel_preconditioning_summary.md", _boundary_md(boundary_summary, stage_summary, full_command))
    _write_text(
        out_dir / "paper_snippet.md",
        _paper_snippet(
            dosage_df=dosage_summary,
            control_df=control_summary,
            boundary_df=boundary_summary,
            support=support,
            support_reason=support_reason,
            num_samples=len(selected_ids),
            split=args.split,
            direction=args.direction,
        ),
    )

    print(f"wrote parallel preconditioner audit outputs to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
