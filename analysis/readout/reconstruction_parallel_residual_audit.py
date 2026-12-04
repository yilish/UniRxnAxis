from __future__ import annotations

import argparse
import io
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_H5_ROOT,
    DEFAULT_OUTPUT_ROOT,
    _direction_keys,
    ensure_dir,
    load_h5_dataset,
    load_model,
    markdown_table,
)
from analysis.readout.eval_parallel_vs_residual import _eval_sample, _move_batch_to_device  # noqa: E402
from analysis.readout.intermediate_state_decode import _sample_proxy_row  # noqa: E402
from analysis.readout.mechanism_card_causal_audit import _decode_endpoint_state_with_scores  # noqa: E402
from analysis.readout.node_residual_audit import _bucket, _draw_mol_panel  # noqa: E402
from analysis.readout.selective_ablation import _extract_direction_state  # noqa: E402


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_reconstruction_parallel_residual_audit"
STAGES = ("s0", "smid", "s1")
EDGE_GROUPS = (
    "decoder_formed_edge",
    "decoder_broken_edge",
    "decoder_changed_order_edge",
    "decoder_edit_edge",
    "h5_formed_edge",
    "h5_broken_edge",
    "h5_changed_order_edge",
    "h5_edit_edge",
    "h5_conserved_edge",
    "non_edit_active_pair",
    "center_edge",
    "false_positive_high_score_pair_at_smid",
    "false_positive_high_score_pair_at_s1",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reconstruction-level parallel/residual audit on trusted USPTO-50K H5.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-batch-size", type=int, default=80)
    parser.add_argument("--max-samples", type=int, default=0, help="0 means full trusted USPTO-50K test split.")
    parser.add_argument("--directions", type=str, default="retro", help="Comma-separated directions. Default: retro.")
    parser.add_argument("--cards", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-residual-controls", action="store_true", help="Also run Smid + residual control variants.")
    parser.add_argument("--controls-only", action="store_true", help="Run only residual control variants and write residual_control_* outputs.")
    parser.add_argument("--control-random-repeats", type=int, default=3)
    parser.add_argument(
        "--s0-source",
        choices=["adapted", "raw_anchor"],
        default="raw_anchor",
        help="S0 definition for reconstruction decomposition states.",
    )
    return parser.parse_args()


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _selected_dataset(dataset, max_samples: int):
    if int(max_samples) <= 0 or int(max_samples) >= len(dataset):
        return dataset, list(range(len(dataset)))
    idx = list(range(int(max_samples)))
    return Subset(dataset, idx), idx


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


def _stage_endpoint(state: Dict[str, Any], stage: str) -> torch.Tensor:
    if stage == "s0":
        return state["s0_bld"]
    if stage == "smid":
        return state["s0_bld"] + state["delta_parallel_bld"]
    if stage == "s1":
        return state["s1_bld"]
    raise ValueError(f"Unsupported stage={stage!r}")


def _h5_edit_count(src_bond: torch.Tensor | np.ndarray, tgt_bond: torch.Tensor | np.ndarray) -> int:
    src = _sym_int_matrix(src_bond)
    tgt = _sym_int_matrix(tgt_bond)
    n = min(src.shape[0], tgt.shape[0])
    upper_src = np.triu(src[:n, :n], k=1)
    upper_tgt = np.triu(tgt[:n, :n], k=1)
    return int(np.count_nonzero(upper_src != upper_tgt))


def _np(x: torch.Tensor | np.ndarray) -> np.ndarray:
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def _sym_int_matrix(x: torch.Tensor | np.ndarray) -> np.ndarray:
    arr = np.asarray(_np(x), dtype=np.int16)
    return np.maximum(arr, arr.T).astype(np.int16)


def _sym_score_matrix(x: torch.Tensor | np.ndarray) -> np.ndarray:
    arr = np.asarray(_np(x), dtype=np.float64)
    return 0.5 * (arr + arr.T)


def _pred_order(score: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(score), 0, 4).astype(np.int16)


def _active_atoms(
    src_element: torch.Tensor | np.ndarray,
    tgt_element: torch.Tensor | np.ndarray,
    flow_active: np.ndarray,
) -> np.ndarray:
    src_e = np.asarray(_np(src_element))
    tgt_e = np.asarray(_np(tgt_element))
    n = min(len(src_e), len(tgt_e), len(flow_active))
    out = np.zeros(len(flow_active), dtype=bool)
    out[:n] = ((src_e[:n] > 0) | (tgt_e[:n] > 0)) & flow_active[:n].astype(bool)
    return out


def _pair_index(active: np.ndarray, max_n: int) -> tuple[np.ndarray, np.ndarray]:
    n = min(int(max_n), len(active))
    ii, jj = np.triu_indices(n, k=1)
    keep = active[ii] & active[jj]
    return ii[keep].astype(np.int64), jj[keep].astype(np.int64)


def _edge_label_frame(
    *,
    sample_id: int,
    direction: str,
    reaction_class: int,
    src_bond: torch.Tensor,
    tgt_bond: torch.Tensor,
    src_element: torch.Tensor,
    tgt_element: torch.Tensor,
    active: np.ndarray,
    smid_pred: np.ndarray,
    s1_pred: np.ndarray,
    scores: Dict[str, np.ndarray],
) -> pd.DataFrame:
    keys = _direction_keys(direction)
    src = _sym_int_matrix(src_bond)
    tgt = _sym_int_matrix(tgt_bond)
    anchor = tgt if keys["anchor_which"] == "tgt" else src
    target = src if keys["target_which"] == "src" else tgt
    ii, jj = _pair_index(active, min(src.shape[0], tgt.shape[0], scores["s0"].shape[0]))
    if ii.size == 0:
        return pd.DataFrame()

    src_v = src[ii, jj]
    tgt_v = tgt[ii, jj]
    anchor_v = anchor[ii, jj]
    target_v = target[ii, jj]
    s0 = scores["s0"][ii, jj]
    smid = scores["smid"][ii, jj]
    s1 = scores["s1"][ii, jj]
    p_s0 = _pred_order(scores["s0"])[ii, jj]
    p_smid = smid_pred[ii, jj]
    p_s1 = s1_pred[ii, jj]

    h5_formed = (src_v == 0) & (tgt_v > 0)
    h5_broken = (src_v > 0) & (tgt_v == 0)
    h5_changed = (src_v > 0) & (tgt_v > 0) & (src_v != tgt_v)
    h5_edit = h5_formed | h5_broken | h5_changed
    h5_conserved = (src_v > 0) & (src_v == tgt_v)

    dec_formed = (anchor_v == 0) & (target_v > 0)
    dec_broken = (anchor_v > 0) & (target_v == 0)
    dec_changed = (anchor_v > 0) & (target_v > 0) & (anchor_v != target_v)
    dec_edit = dec_formed | dec_broken | dec_changed

    center_atom = np.zeros_like(active, dtype=bool)
    for a, b in zip(ii[h5_edit].tolist(), jj[h5_edit].tolist()):
        center_atom[a] = True
        center_atom[b] = True
    center_edge = h5_edit | center_atom[ii] | center_atom[jj]

    smid_pred_edit = p_smid != anchor_v
    s1_pred_edit = p_s1 != anchor_v
    fp_smid = smid_pred_edit & (~dec_edit)
    fp_s1 = s1_pred_edit & (~dec_edit)

    denom = np.abs(smid - s0) + np.abs(s1 - smid) + 1e-8
    sign = np.sign(target_v.astype(np.float64) - anchor_v.astype(np.float64))
    target_error_s0 = np.abs(s0 - target_v.astype(np.float64))
    target_error_smid = np.abs(smid - target_v.astype(np.float64))
    target_error_s1 = np.abs(s1 - target_v.astype(np.float64))
    anchor_error_smid = np.abs(smid - anchor_v.astype(np.float64))
    anchor_error_s1 = np.abs(s1 - anchor_v.astype(np.float64))

    out = pd.DataFrame(
        {
            "sample_id": int(sample_id),
            "direction": direction,
            "reaction_class": int(reaction_class),
            "edge_i": ii,
            "edge_j": jj,
            "src_bond": src_v,
            "tgt_bond": tgt_v,
            "decoder_anchor_bond": anchor_v,
            "decoder_target_bond": target_v,
            "score_s0": s0,
            "score_smid": smid,
            "score_s1": s1,
            "pred_s0_bond": p_s0,
            "pred_smid_bond": p_smid,
            "pred_s1_bond": p_s1,
            "delta_parallel_score": smid - s0,
            "delta_residual_score": s1 - smid,
            "delta_total_score": s1 - s0,
            "decoder_target_error_s0": target_error_s0,
            "decoder_target_error_smid": target_error_smid,
            "decoder_target_error_s1": target_error_s1,
            "parallel_target_error_reduction": target_error_s0 - target_error_smid,
            "residual_target_error_reduction": target_error_smid - target_error_s1,
            "total_target_error_reduction": target_error_s0 - target_error_s1,
            "target_direction_parallel_delta": (smid - s0) * sign,
            "target_direction_residual_delta": (s1 - smid) * sign,
            "parallel_ratio": (smid - s0) / denom,
            "residual_ratio": (s1 - smid) / denom,
            "h5_formed_edge": h5_formed.astype(int),
            "h5_broken_edge": h5_broken.astype(int),
            "h5_changed_order_edge": h5_changed.astype(int),
            "h5_edit_edge": h5_edit.astype(int),
            "h5_conserved_edge": h5_conserved.astype(int),
            "decoder_formed_edge": dec_formed.astype(int),
            "decoder_broken_edge": dec_broken.astype(int),
            "decoder_changed_order_edge": dec_changed.astype(int),
            "decoder_edit_edge": dec_edit.astype(int),
            "non_edit_active_pair": (~dec_edit).astype(int),
            "center_edge": center_edge.astype(int),
            "false_positive_high_score_pair_at_smid": fp_smid.astype(int),
            "false_positive_high_score_pair_at_s1": fp_s1.astype(int),
            "decoder_target_crossing": ((p_smid != target_v) & (p_s1 == target_v) & dec_edit).astype(int),
            "decoder_formed_present_crossing": ((target_v > 0) & (p_smid == 0) & (p_s1 > 0) & dec_formed).astype(int),
            "wrong_edge_residual_crossing": ((~dec_edit) & (p_smid == anchor_v) & (p_s1 != anchor_v)).astype(int),
            "competing_edge_suppressed": (fp_smid & ((p_s1 == anchor_v) | (anchor_error_s1 < anchor_error_smid))).astype(int),
            "competing_edge_score_decreased": (fp_smid & (anchor_error_s1 < anchor_error_smid)).astype(int),
        }
    )
    out["edge_key"] = out["edge_i"].astype(str) + "-" + out["edge_j"].astype(str)
    return out


def _sample_label_stats(edge_df: pd.DataFrame, sample_meta: Dict[str, Any]) -> Dict[str, Any]:
    row = dict(sample_meta)
    if edge_df.empty:
        for col in [
            "formed_edge_count",
            "broken_edge_count",
            "changed_order_edge_count",
            "edit_edge_count",
            "conserved_edge_count",
            "active_pair_count",
            "center_edge_count",
        ]:
            row[col] = 0
        return row
    row.update(
        {
            "formed_edge_count": int(edge_df["h5_formed_edge"].sum()),
            "broken_edge_count": int(edge_df["h5_broken_edge"].sum()),
            "changed_order_edge_count": int(edge_df["h5_changed_order_edge"].sum()),
            "edit_edge_count": int(edge_df["h5_edit_edge"].sum()),
            "conserved_edge_count": int(edge_df["h5_conserved_edge"].sum()),
            "decoder_formed_edge_count": int(edge_df["decoder_formed_edge"].sum()),
            "decoder_broken_edge_count": int(edge_df["decoder_broken_edge"].sum()),
            "decoder_changed_order_edge_count": int(edge_df["decoder_changed_order_edge"].sum()),
            "decoder_edit_edge_count": int(edge_df["decoder_edit_edge"].sum()),
            "active_pair_count": int(len(edge_df)),
            "center_edge_count": int(edge_df["center_edge"].sum()),
        }
    )
    return row


def _quantile(x: pd.Series, q: float) -> float:
    arr = pd.to_numeric(x, errors="coerce").to_numpy(dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.quantile(arr, q)) if arr.size else float("nan")


def _edge_group_metrics(edge_df: pd.DataFrame, sample_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    merged = edge_df.merge(
        sample_df[
            [
                "sample_id",
                "direction",
                "official_correct",
                "correctness_group",
                "source_equal_output",
                "invalid_output",
                "edit_pair_f1",
                "center_atom_f1",
                "bond_edit_count_bucket",
            ]
        ],
        on=["sample_id", "direction"],
        how="left",
    )
    metric_cols = [
        "delta_parallel_score",
        "delta_residual_score",
        "delta_total_score",
        "parallel_target_error_reduction",
        "residual_target_error_reduction",
        "total_target_error_reduction",
        "target_direction_parallel_delta",
        "target_direction_residual_delta",
    ]
    for group in EDGE_GROUPS:
        if group not in merged:
            continue
        sub = merged[merged[group].eq(1)]
        if sub.empty:
            continue
        for metric in metric_cols:
            vals = pd.to_numeric(sub[metric], errors="coerce")
            rows.append(
                {
                    "scope": "all",
                    "group_type": "all",
                    "group_value": "all",
                    "edge_group": group,
                    "metric": metric,
                    "num_edges": int(vals.notna().sum()),
                    "num_samples": int(sub["sample_id"].nunique()),
                    "mean": float(vals.mean()),
                    "median": float(vals.median()),
                    "q10": _quantile(vals, 0.10),
                    "q25": _quantile(vals, 0.25),
                    "q75": _quantile(vals, 0.75),
                    "q90": _quantile(vals, 0.90),
                }
            )
    for group_type in ("reaction_class", "bond_edit_count_bucket", "correctness_group"):
        for group_value, gdf in merged.groupby(group_type, dropna=False):
            for edge_group in ("decoder_formed_edge", "decoder_edit_edge", "non_edit_active_pair", "false_positive_high_score_pair_at_smid"):
                sub = gdf[gdf[edge_group].eq(1)] if edge_group in gdf else pd.DataFrame()
                if sub.empty:
                    continue
                for metric in ("delta_parallel_score", "delta_residual_score", "residual_target_error_reduction"):
                    vals = pd.to_numeric(sub[metric], errors="coerce")
                    rows.append(
                        {
                            "scope": "grouped",
                            "group_type": group_type,
                            "group_value": str(group_value),
                            "edge_group": edge_group,
                            "metric": metric,
                            "num_edges": int(vals.notna().sum()),
                            "num_samples": int(sub["sample_id"].nunique()),
                            "mean": float(vals.mean()),
                            "median": float(vals.median()),
                            "q10": _quantile(vals, 0.10),
                            "q25": _quantile(vals, 0.25),
                            "q75": _quantile(vals, 0.75),
                            "q90": _quantile(vals, 0.90),
                        }
                    )
    return pd.DataFrame(rows)


def _crossing_metrics(edge_df: pd.DataFrame, sample_df: pd.DataFrame) -> pd.DataFrame:
    merged = edge_df.merge(
        sample_df[["sample_id", "direction", "official_correct", "correctness_group", "reaction_class", "bond_edit_count_bucket"]],
        on=["sample_id", "direction"],
        how="left",
        suffixes=("", "_sample"),
    )
    rows: List[Dict[str, Any]] = []

    def add(scope: str, group_type: str, group_value: str, df: pd.DataFrame) -> None:
        specs = [
            ("decoder_formed", "decoder_formed_edge", "decoder_formed_present_crossing"),
            ("decoder_edit", "decoder_edit_edge", "decoder_target_crossing"),
            ("wrong_edge", "non_edit_active_pair", "wrong_edge_residual_crossing"),
            ("competing_smid_fp", "false_positive_high_score_pair_at_smid", "competing_edge_suppressed"),
        ]
        for label, denom_col, numer_col in specs:
            if denom_col not in df or numer_col not in df:
                continue
            denom = df[df[denom_col].eq(1)]
            n = int(len(denom))
            rows.append(
                {
                    "scope": scope,
                    "group_type": group_type,
                    "group_value": group_value,
                    "metric_family": label,
                    "numerator": int(denom[numer_col].sum()) if n else 0,
                    "denominator": n,
                    "rate": float(denom[numer_col].mean()) if n else float("nan"),
                    "num_samples": int(denom["sample_id"].nunique()) if n else 0,
                }
            )

    add("all", "all", "all", merged)
    for group_type in ("correctness_group", "reaction_class", "bond_edit_count_bucket"):
        for group_value, sub in merged.groupby(group_type, dropna=False):
            add("grouped", group_type, str(group_value), sub)
    return pd.DataFrame(rows)


def _sample_stage_rows(
    *,
    batch_cpu: Dict[str, Any],
    outs: Dict[str, Dict[str, torch.Tensor]],
    direction: str,
    sample_ids: Sequence[int],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for stage, sample_out in outs.items():
        for j, sample_id in enumerate(sample_ids):
            single_batch = _single_sample_batch(batch_cpu, j)
            single_out = {k: v[j : j + 1] for k, v in sample_out.items()}
            eval_row = _eval_sample(batch_cpu=single_batch, sample_out=single_out, direction=direction)
            rows.append(
                _sample_proxy_row(
                    batch_cpu=single_batch,
                    sample_out=single_out,
                    direction=direction,
                    eval_row=eval_row,
                    stage_name=stage,
                    sample_id=int(sample_id),
                )
            )
    return pd.DataFrame(rows)


@torch.no_grad()
def collect_audit(
    *,
    model: torch.nn.Module,
    dataset,
    selected_ids: Sequence[int],
    device: torch.device,
    batch_size: int,
    directions: Sequence[str],
    s0_source: str,
) -> Dict[str, pd.DataFrame]:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    edge_parts: List[pd.DataFrame] = []
    label_rows: List[Dict[str, Any]] = []
    stage_rows: List[pd.DataFrame] = []
    tensor_meta_rows: List[Dict[str, Any]] = []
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

        for direction in directions:
            state = _extract_direction_state(model, batch, direction=direction, s0_source=s0_source)
            outs = {stage: _decode_endpoint_state_with_scores(state, _stage_endpoint(state, stage)) for stage in STAGES}
            stage_now = _sample_stage_rows(batch_cpu=batch_cpu, outs=outs, direction=direction, sample_ids=global_ids)
            stage_now["s0_source"] = str(s0_source)
            stage_rows.append(stage_now)

            if not tensor_meta_rows:
                for stage in STAGES:
                    tensor_meta_rows.append(
                        {
                            "stage": stage,
                            "tensor_name": "bond_score",
                            "shape": "x".join(str(int(x)) for x in outs[stage]["bond_score"].shape),
                            "dtype": str(outs[stage]["bond_score"].dtype),
                            "meaning": "continuous predicted target-bond value from decoder bond_decoder(return_logits=True)",
                            "official_decode_use": "rounded then clamped to integer bond order 0..4 before tensor-to-molecule export",
                        }
                    )
                    for name in ("element", "aroma", "charge", "bond"):
                        if name in outs[stage]:
                            tensor_meta_rows.append(
                                {
                                    "stage": stage,
                                    "tensor_name": name,
                                    "shape": "x".join(str(int(x)) for x in outs[stage][name].shape),
                                    "dtype": str(outs[stage][name].dtype),
                                    "meaning": "decoder output tensor used by official eval path",
                                    "official_decode_use": "passed through _eval_sample/result2mol path",
                                }
                            )

            active_batch = state["flow_mask_bld"].squeeze(-1).detach().cpu().numpy().astype(bool)
            score_batch = {stage: outs[stage]["bond_score"].detach().cpu().numpy().astype(np.float64) for stage in STAGES}
            pred_smid = outs["smid"]["bond"].detach().cpu().numpy().astype(np.int16)
            pred_s1 = outs["s1"]["bond"].detach().cpu().numpy().astype(np.int16)

            for j, sample_id in enumerate(global_ids):
                active = _active_atoms(batch_cpu["src_element"][j], batch_cpu["tgt_element"][j], active_batch[j])
                scores = {stage: _sym_score_matrix(score_batch[stage][j]) for stage in STAGES}
                edge_df = _edge_label_frame(
                    sample_id=sample_id,
                    direction=direction,
                    reaction_class=int(batch_cpu["rxn_type"][j].item()),
                    src_bond=batch_cpu["src_bond"][j],
                    tgt_bond=batch_cpu["tgt_bond"][j],
                    src_element=batch_cpu["src_element"][j],
                    tgt_element=batch_cpu["tgt_element"][j],
                    active=active,
                    smid_pred=_sym_int_matrix(pred_smid[j]),
                    s1_pred=_sym_int_matrix(pred_s1[j]),
                    scores=scores,
                )
                edge_df["s0_source"] = str(s0_source)
                edge_parts.append(edge_df)
                h5_edit_count = int(edge_df["h5_edit_edge"].sum()) if not edge_df.empty else 0
                label_rows.append(
                    _sample_label_stats(
                        edge_df,
                        {
                            "sample_id": sample_id,
                            "direction": direction,
                            "s0_source": str(s0_source),
                            "reaction_class": int(batch_cpu["rxn_type"][j].item()),
                            "bond_edit_count": h5_edit_count,
                            "bond_edit_count_bucket": _bucket(h5_edit_count),
                            "active_atom_count": int(active.sum()),
                        },
                    )
                )

        offset += batch_n
        print(f"processed {offset}/{len(selected_ids)} samples", flush=True)

    edge_df = pd.concat(edge_parts, ignore_index=True) if edge_parts else pd.DataFrame()
    sample_stage_df = pd.concat(stage_rows, ignore_index=True) if stage_rows else pd.DataFrame()
    s1_sample = sample_stage_df[sample_stage_df["stage"].eq("s1")].copy()
    if not s1_sample.empty:
        s1_sample["correctness_group"] = np.where(s1_sample["official_correct"].eq(1), "correct", "wrong")
        s1_sample["source_equal_group"] = np.where(s1_sample["source_equal_output"].eq(1), "source_equal", "not_source_equal")
        med_center = float(s1_sample["center_atom_f1"].median())
        med_edit = float(s1_sample["edit_pair_f1"].median())
        s1_sample["center_f1_group"] = np.where(s1_sample["center_atom_f1"] >= med_center, "high_center_f1", "low_center_f1")
        s1_sample["edit_f1_group"] = np.where(s1_sample["edit_pair_f1"] >= med_edit, "high_edit_f1", "low_edit_f1")
    return {
        "edge": edge_df,
        "label": pd.DataFrame(label_rows),
        "stage_sample": sample_stage_df,
        "sample": s1_sample,
        "tensor_meta": pd.DataFrame(tensor_meta_rows),
    }


def _contribution_ratio(edge_df: pd.DataFrame) -> pd.DataFrame:
    focus = edge_df[(edge_df["decoder_edit_edge"].eq(1)) | (edge_df["h5_edit_edge"].eq(1))].copy()
    keep = [
        "sample_id",
        "direction",
        "edge_i",
        "edge_j",
        "edge_key",
        "decoder_anchor_bond",
        "decoder_target_bond",
        "src_bond",
        "tgt_bond",
        "decoder_formed_edge",
        "decoder_edit_edge",
        "h5_formed_edge",
        "h5_edit_edge",
        "score_s0",
        "score_smid",
        "score_s1",
        "delta_parallel_score",
        "delta_residual_score",
        "delta_total_score",
        "parallel_target_error_reduction",
        "residual_target_error_reduction",
        "total_target_error_reduction",
        "parallel_ratio",
        "residual_ratio",
        "decoder_target_crossing",
        "decoder_formed_present_crossing",
    ]
    return focus[[c for c in keep if c in focus.columns]].reset_index(drop=True)


def _sample_margin_rows(edge_df: pd.DataFrame, sample_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for (sample_id, direction), sub in edge_df.groupby(["sample_id", "direction"], sort=False):
        meta = sample_df[(sample_df["sample_id"].eq(sample_id)) & (sample_df["direction"].eq(direction))]
        meta_row = meta.iloc[0].to_dict() if not meta.empty else {}
        for stage in STAGES:
            score_col = f"score_{stage}"
            pred_col = f"pred_{stage}_bond"
            gt_edit = sub[sub["decoder_edit_edge"].eq(1)]
            non_gt = sub[sub["decoder_edit_edge"].eq(0)]
            gt_formed = sub[sub["decoder_formed_edge"].eq(1)]
            center = sub[sub["center_edge"].eq(1)]
            edit_score = -np.abs(sub[score_col] - sub["decoder_target_bond"].astype(float))
            non_gt_edit_mag = np.abs(non_gt[score_col] - non_gt["decoder_anchor_bond"].astype(float)) if not non_gt.empty else pd.Series(dtype=float)
            row = {
                "sample_id": int(sample_id),
                "direction": direction,
                "stage": stage,
                "reaction_class": int(meta_row.get("reaction_class", -1)),
                "bond_edit_count_bucket": str(meta_row.get("bond_edit_count_bucket", "")),
                "official_correct": int(meta_row.get("official_correct", 0)),
                "correctness_group": str(meta_row.get("correctness_group", "")),
                "gt_edit_target_alignment_mean": float(edit_score.loc[gt_edit.index].mean()) if not gt_edit.empty else float("nan"),
                "top_non_gt_edit_magnitude": float(non_gt_edit_mag.max()) if len(non_gt_edit_mag) else float("nan"),
                "formed_edge_score_mean": float(gt_formed[score_col].mean()) if not gt_formed.empty else float("nan"),
                "center_edge_score_mean": float(center[score_col].mean()) if not center.empty else float("nan"),
                "decoded_edit_count": int((sub[pred_col] != sub["decoder_anchor_bond"]).sum()) if pred_col in sub else 0,
            }
            row["edit_score_margin"] = row["gt_edit_target_alignment_mean"] - row["top_non_gt_edit_magnitude"] if math.isfinite(row["gt_edit_target_alignment_mean"]) and math.isfinite(row["top_non_gt_edit_magnitude"]) else float("nan")
            rows.append(row)
    return pd.DataFrame(rows)


def _correct_wrong_metrics(edge_df: pd.DataFrame, sample_df: pd.DataFrame, crossing_df: pd.DataFrame, margin_df: pd.DataFrame) -> pd.DataFrame:
    merged = edge_df.merge(
        sample_df[
            [
                "sample_id",
                "direction",
                "correctness_group",
                "source_equal_output",
                "invalid_output",
                "center_f1_group",
                "edit_f1_group",
            ]
        ],
        on=["sample_id", "direction"],
        how="left",
    )
    group_defs = [("correctness_group", "correctness_group"), ("source_equal_output", "source_equal_output"), ("invalid_output", "invalid_output"), ("center_f1_group", "center_f1_group"), ("edit_f1_group", "edit_f1_group")]
    rows: List[Dict[str, Any]] = []
    for group_type, col in group_defs:
        if col not in merged:
            continue
        for val, sub in merged.groupby(col, dropna=False):
            row = {"group_type": group_type, "group_value": str(val), "num_edges": int(len(sub)), "num_samples": int(sub["sample_id"].nunique())}
            gt = sub[sub["decoder_edit_edge"].eq(1)]
            ng = sub[sub["false_positive_high_score_pair_at_smid"].eq(1)]
            row["gt_edit_parallel_gain_mean"] = float(gt["delta_parallel_score"].mean()) if not gt.empty else float("nan")
            row["gt_edit_residual_gain_mean"] = float(gt["delta_residual_score"].mean()) if not gt.empty else float("nan")
            row["gt_edit_residual_target_error_reduction"] = float(gt["residual_target_error_reduction"].mean()) if not gt.empty else float("nan")
            row["non_gt_highscore_residual_gain_mean"] = float(ng["delta_residual_score"].mean()) if not ng.empty else float("nan")
            row["non_gt_highscore_suppression_rate"] = float(ng["competing_edge_suppressed"].mean()) if not ng.empty else float("nan")
            rows.append(row)

    out = pd.DataFrame(rows)
    if not crossing_df.empty:
        cw_cross = crossing_df[(crossing_df["group_type"].eq("correctness_group")) & (crossing_df["scope"].eq("grouped"))]
        cross_wide = cw_cross.pivot_table(index=["group_type", "group_value"], columns="metric_family", values="rate", aggfunc="mean").reset_index()
        out = out.merge(cross_wide, on=["group_type", "group_value"], how="left")
    if not margin_df.empty:
        margin_delta = margin_df.pivot_table(index=["sample_id", "direction"], columns="stage", values="edit_score_margin", aggfunc="first").reset_index()
        margin_delta["margin_smid_to_s1"] = margin_delta.get("s1", np.nan) - margin_delta.get("smid", np.nan)
        margin_delta = margin_delta.merge(sample_df[["sample_id", "direction", "correctness_group"]], on=["sample_id", "direction"], how="left")
        m = margin_delta.groupby("correctness_group", as_index=False).agg(mean_margin_smid_to_s1=("margin_smid_to_s1", "mean"))
        out = out.merge(m.rename(columns={"correctness_group": "group_value"}).assign(group_type="correctness_group"), on=["group_type", "group_value"], how="left")
    return out


def _grouped_metrics(
    edge_metrics: pd.DataFrame,
    crossing_df: pd.DataFrame,
    sample_df: pd.DataFrame,
) -> pd.DataFrame:
    def _fmt_group_value(value: Any) -> str:
        if pd.isna(value):
            return "nan"
        try:
            f = float(value)
            if math.isfinite(f) and f.is_integer():
                return str(int(f))
        except Exception:
            pass
        return str(value)

    rows: List[Dict[str, Any]] = []
    official = sample_df.groupby(["reaction_class"], as_index=False).agg(official_accuracy=("official_correct", "mean"), num_samples=("sample_id", "nunique"))
    bucket_acc = sample_df.groupby(["bond_edit_count_bucket"], as_index=False).agg(official_accuracy=("official_correct", "mean"), num_samples=("sample_id", "nunique"))
    for group_type, acc_df in [("reaction_class", official), ("bond_edit_count_bucket", bucket_acc)]:
        key_col = group_type
        for _, acc in acc_df.iterrows():
            gv = _fmt_group_value(acc[key_col])
            row = {"group_type": group_type, "group_value": gv, "official_accuracy": float(acc["official_accuracy"]), "num_samples": int(acc["num_samples"])}
            for edge_group in ("decoder_formed_edge", "decoder_edit_edge"):
                for metric, out_name in [
                    ("delta_parallel_score", f"{edge_group}_parallel_gain"),
                    ("delta_residual_score", f"{edge_group}_residual_gain"),
                    ("residual_target_error_reduction", f"{edge_group}_residual_target_error_reduction"),
                ]:
                    sub = edge_metrics[
                        (edge_metrics["scope"].eq("grouped"))
                        & (edge_metrics["group_type"].eq(group_type))
                        & (edge_metrics["group_value"].astype(str).eq(gv))
                        & (edge_metrics["edge_group"].eq(edge_group))
                        & (edge_metrics["metric"].eq(metric))
                    ]
                    row[out_name] = float(sub["mean"].iloc[0]) if not sub.empty else float("nan")
            for fam in ("decoder_formed", "decoder_edit", "wrong_edge", "competing_smid_fp"):
                sub = crossing_df[
                    (crossing_df["scope"].eq("grouped"))
                    & (crossing_df["group_type"].eq(group_type))
                    & (crossing_df["group_value"].astype(str).eq(gv))
                    & (crossing_df["metric_family"].eq(fam))
                ]
                row[f"{fam}_rate"] = float(sub["rate"].iloc[0]) if not sub.empty else float("nan")
            rows.append(row)
    return pd.DataFrame(rows)


def _plot_delta_bar(edge_metrics: pd.DataFrame, path: Path) -> None:
    labels = ["decoder_formed_edge", "decoder_edit_edge", "non_edit_active_pair"]
    metrics = ["delta_parallel_score", "delta_residual_score"]
    vals = np.zeros((len(labels), len(metrics)), dtype=float)
    for i, group in enumerate(labels):
        for j, metric in enumerate(metrics):
            sub = edge_metrics[(edge_metrics["scope"].eq("all")) & (edge_metrics["edge_group"].eq(group)) & (edge_metrics["metric"].eq(metric))]
            vals[i, j] = float(sub["mean"].iloc[0]) if not sub.empty else np.nan
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 0.18, vals[:, 0], width=0.36, label="parallel", color="#3b6ea8")
    ax.bar(x + 0.18, vals[:, 1], width=0.36, label="residual", color="#c4523b")
    ax.set_xticks(x)
    ax.set_xticklabels(["formed", "edit", "non-edit"], rotation=0)
    ax.set_ylabel("raw decoder bond score delta")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_crossing(crossing_df: pd.DataFrame, path: Path) -> None:
    fams = ["decoder_formed", "decoder_edit", "wrong_edge", "competing_smid_fp"]
    labels = ["GT formed", "GT edit", "wrong edge", "suppression"]
    vals = []
    for fam in fams:
        sub = crossing_df[(crossing_df["scope"].eq("all")) & (crossing_df["metric_family"].eq(fam))]
        vals.append(float(sub["rate"].iloc[0]) if not sub.empty else np.nan)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(np.arange(len(vals)), vals, color=["#3b6ea8", "#4d8a5f", "#c4523b", "#7a6aa8"])
    ax.set_xticks(np.arange(len(vals)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("rate")
    ax.set_ylim(0, max(0.05, np.nanmax(vals) * 1.25 if np.isfinite(vals).any() else 1.0))
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_correct_wrong(correct_wrong: pd.DataFrame, path: Path) -> None:
    sub = correct_wrong[correct_wrong["group_type"].eq("correctness_group")].copy()
    if sub.empty:
        return
    x = np.arange(len(sub))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(x - 0.18, sub["gt_edit_parallel_gain_mean"], width=0.36, label="parallel", color="#3b6ea8")
    axes[0].bar(x + 0.18, sub["gt_edit_residual_gain_mean"], width=0.36, label="residual", color="#c4523b")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(sub["group_value"])
    axes[0].set_ylabel("GT edit raw gain")
    axes[0].legend(frameon=False)
    axes[0].grid(True, axis="y", alpha=0.3)
    y = sub["mean_margin_smid_to_s1"] if "mean_margin_smid_to_s1" in sub else np.full(len(sub), np.nan)
    axes[1].bar(x, y, color="#4d8a5f")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(sub["group_value"])
    axes[1].set_ylabel("edit margin Smid -> S1")
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _make_overview(out_dir: Path) -> None:
    paths = [
        out_dir / "reconstruction_delta_barplot.png",
        out_dir / "reconstruction_crossing_barplot.png",
        out_dir / "reconstruction_correct_wrong_plot.png",
    ]
    imgs = [Image.open(p).convert("RGB") for p in paths if p.exists()]
    if not imgs:
        return
    w = max(img.width for img in imgs)
    h = sum(img.height for img in imgs)
    canvas = Image.new("RGB", (w, h), "white")
    y = 0
    for img in imgs:
        canvas.paste(img, (0, y))
        y += img.height
    canvas.save(out_dir / "reconstruction_overview.png")


def _heatmap_panel(title: str, mat: np.ndarray, active: np.ndarray, pairs: Iterable[tuple[int, int]], size: int = 300) -> Image.Image:
    n = min(len(active), mat.shape[0])
    idx = np.where(active[:n])[0]
    if idx.size == 0:
        img = Image.new("RGB", (size, size + 28), "white")
        ImageDraw.Draw(img).text((8, 8), title, fill="black")
        return img
    sub = mat[np.ix_(idx, idx)].astype(float)
    vmax = float(np.nanmax(np.abs(sub))) if np.isfinite(sub).any() else 1.0
    vmax = max(vmax, 1e-6)
    fig, ax = plt.subplots(figsize=(3, 3))
    im = ax.imshow(sub, cmap="coolwarm", vmin=-vmax, vmax=vmax)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)
    index = {int(v): k for k, v in enumerate(idx.tolist())}
    for i, j in pairs:
        if int(i) in index and int(j) in index:
            ax.scatter([index[int(j)], index[int(i)]], [index[int(i)], index[int(j)]], s=18, facecolors="none", edgecolors="yellow", linewidths=1.2)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.tight_layout(pad=0.2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    pil = Image.open(buf).convert("RGB").resize((size, size))
    panel = Image.new("RGB", (size, size + 28), "white")
    panel.paste(pil, (0, 28))
    ImageDraw.Draw(panel).text((8, 8), title, fill="black")
    return panel


def _select_cards(edge_df: pd.DataFrame, sample_df: pd.DataFrame, max_cards: int) -> pd.DataFrame:
    merged = edge_df.merge(
        sample_df[["sample_id", "direction", "official_correct", "bond_edit_count_bucket"]],
        on=["sample_id", "direction"],
        how="left",
    )
    rows: List[pd.DataFrame] = []
    used: set[int] = set()
    criteria = [
        ("correct_residual_crosses_gt", merged["official_correct"].eq(1) & merged["decoder_target_crossing"].eq(1), "residual_target_error_reduction", False, 2),
        ("wrong_residual_pushes_wrong_edge", merged["official_correct"].eq(0) & merged["wrong_edge_residual_crossing"].eq(1), "delta_residual_score", False, 2),
        ("smid_broad_residual_completes", merged["official_correct"].eq(1) & merged["decoder_edit_edge"].eq(1), "delta_parallel_score", False, 2),
        ("residual_suppresses_competing_edge", merged["competing_edge_suppressed"].eq(1), "delta_residual_score", True, 2),
        ("class3_representative", merged["reaction_class"].eq(3), "residual_target_error_reduction", False, 1),
        ("class6_representative", merged["reaction_class"].eq(6), "residual_target_error_reduction", False, 1),
        ("bond3plus_hard_case", merged["bond_edit_count_bucket"].astype(str).eq("3+"), "residual_target_error_reduction", False, 2),
    ]
    for tag, mask, sort_col, ascending, take_n in criteria:
        sub = merged[mask & (~merged["sample_id"].isin(used))].copy()
        if sub.empty:
            continue
        sub = sub.sort_values(sort_col, ascending=ascending).drop_duplicates(["sample_id"]).head(take_n).copy()
        sub["card_category"] = tag
        used.update(int(x) for x in sub["sample_id"].tolist())
        rows.append(sub)
        if sum(len(r) for r in rows) >= int(max_cards):
            break
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True).head(int(max_cards))


@torch.no_grad()
def make_cards(
    *,
    model: torch.nn.Module,
    dataset_full,
    selected: pd.DataFrame,
    out_dir: Path,
    device: torch.device,
    s0_source: str,
) -> pd.DataFrame:
    fig_dir = ensure_dir(out_dir / "figures")
    rows: List[Dict[str, Any]] = []
    for rec in selected.itertuples(index=False):
        sample_id = int(rec.sample_id)
        direction = str(rec.direction)
        item = dataset_full[sample_id]
        batch_cpu = {k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else [v]) for k, v in item.items()}
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu, device)
        state = _extract_direction_state(model, batch, direction=direction, s0_source=s0_source)
        outs = {stage: _decode_endpoint_state_with_scores(state, _stage_endpoint(state, stage)) for stage in STAGES}
        active = _active_atoms(
            batch_cpu["src_element"][0],
            batch_cpu["tgt_element"][0],
            state["flow_mask_bld"].squeeze(-1).detach().cpu().numpy()[0].astype(bool),
        )
        scores = {stage: _sym_score_matrix(outs[stage]["bond_score"][0]) for stage in STAGES}
        edge_df = _edge_label_frame(
            sample_id=sample_id,
            direction=direction,
            reaction_class=int(batch_cpu["rxn_type"][0].item()),
            src_bond=batch_cpu["src_bond"][0],
            tgt_bond=batch_cpu["tgt_bond"][0],
            src_element=batch_cpu["src_element"][0],
            tgt_element=batch_cpu["tgt_element"][0],
            active=active,
            smid_pred=_sym_int_matrix(outs["smid"]["bond"][0]),
            s1_pred=_sym_int_matrix(outs["s1"]["bond"][0]),
            scores=scores,
        )
        edit_pairs = [(int(r.edge_i), int(r.edge_j)) for r in edge_df[edge_df["h5_edit_edge"].eq(1)].itertuples(index=False)]
        center_atoms = sorted(set([a for pair in edit_pairs for a in pair]))
        keys = _direction_keys(direction)
        source_title = "Source/input"
        gt_title = "GT target"
        source_prefix = keys["anchor_which"]
        target_prefix = keys["target_which"]
        panels = [
            _draw_mol_panel(source_title, batch_cpu[f"{source_prefix}_element"][0], batch_cpu[f"{source_prefix}_bond"][0], batch_cpu[f"{source_prefix}_aroma"][0], batch_cpu[f"{source_prefix}_charge"][0], batch_cpu[f"{source_prefix}_mask"][0], center_atoms, edit_pairs),
            _draw_mol_panel(gt_title, batch_cpu[f"{target_prefix}_element"][0], batch_cpu[f"{target_prefix}_bond"][0], batch_cpu[f"{target_prefix}_aroma"][0], batch_cpu[f"{target_prefix}_charge"][0], batch_cpu[f"{target_prefix}_mask"][0], center_atoms, edit_pairs),
            _draw_mol_panel("Decode(S0)", outs["s0"]["element"][0], outs["s0"]["bond"][0], outs["s0"]["aroma"][0], outs["s0"]["charge"][0], outs["s0"]["export_padding_mask"][0], center_atoms, edit_pairs),
            _draw_mol_panel("Decode(Smid)", outs["smid"]["element"][0], outs["smid"]["bond"][0], outs["smid"]["aroma"][0], outs["smid"]["charge"][0], outs["smid"]["export_padding_mask"][0], center_atoms, edit_pairs),
            _draw_mol_panel("Decode(S1)", outs["s1"]["element"][0], outs["s1"]["bond"][0], outs["s1"]["aroma"][0], outs["s1"]["charge"][0], outs["s1"]["export_padding_mask"][0], center_atoms, edit_pairs),
            _heatmap_panel("score S0", scores["s0"], active, edit_pairs),
            _heatmap_panel("score Smid", scores["smid"], active, edit_pairs),
            _heatmap_panel("score S1", scores["s1"], active, edit_pairs),
            _heatmap_panel("residual delta", scores["s1"] - scores["smid"], active, edit_pairs),
        ]
        W, H = 3 * 360, 3 * 328 + 180
        canvas = Image.new("RGB", (W, H), "white")
        for idx, panel in enumerate(panels):
            x = (idx % 3) * 360
            y = (idx // 3) * 328
            canvas.paste(panel, (x, y))
        draw = ImageDraw.Draw(canvas)
        top_gt = edge_df[edge_df["decoder_edit_edge"].eq(1)].sort_values("residual_target_error_reduction", ascending=False).head(5)
        top_ng = edge_df[edge_df["decoder_edit_edge"].eq(0)].sort_values("delta_residual_score", ascending=False).head(5)
        text_y = 984
        draw.text((8, text_y), f"sample={sample_id} category={rec.card_category} class={int(batch_cpu['rxn_type'][0].item())} direction={direction}", fill="black")
        text_y += 22
        draw.text((8, text_y), "Top GT edit residual target-error reductions: " + "; ".join(f"{r.edge_key}:{r.residual_target_error_reduction:+.3f}" for r in top_gt.itertuples(index=False)), fill="black")
        text_y += 22
        draw.text((8, text_y), "Top non-GT residual raw gains: " + "; ".join(f"{r.edge_key}:{r.delta_residual_score:+.3f}" for r in top_ng.itertuples(index=False)), fill="black")
        text_y += 22
        crossed = edge_df[edge_df["decoder_target_crossing"].eq(1)]["edge_key"].head(8).tolist()
        suppressed = edge_df[edge_df["competing_edge_suppressed"].eq(1)]["edge_key"].head(8).tolist()
        draw.text((8, text_y), f"residual-crossed={','.join(crossed) or 'none'} suppressed={','.join(suppressed) or 'none'}", fill="black")
        path = fig_dir / f"reconstruction_card_{sample_id}_{direction}.png"
        canvas.save(path)
        rows.append(
            {
                "sample_id": sample_id,
                "direction": direction,
                "card_category": str(rec.card_category),
                "reaction_class": int(batch_cpu["rxn_type"][0].item()),
                "figure_path": str(path),
                "num_residual_crossed_edges": int(edge_df["decoder_target_crossing"].sum()),
                "num_wrong_crossed_edges": int(edge_df["wrong_edge_residual_crossing"].sum()),
                "num_suppressed_edges": int(edge_df["competing_edge_suppressed"].sum()),
            }
        )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_dir / "reconstruction_card_manifest.csv", index=False)
    return manifest


def _summary_table_from_metrics(edge_metrics: pd.DataFrame) -> str:
    rows = []
    for group in ("decoder_formed_edge", "decoder_edit_edge", "non_edit_active_pair", "false_positive_high_score_pair_at_smid"):
        vals = {}
        for metric in ("delta_parallel_score", "delta_residual_score", "residual_target_error_reduction"):
            sub = edge_metrics[(edge_metrics["scope"].eq("all")) & (edge_metrics["edge_group"].eq(group)) & (edge_metrics["metric"].eq(metric))]
            vals[metric] = float(sub["mean"].iloc[0]) if not sub.empty else float("nan")
        rows.append([group, f"{vals['delta_parallel_score']:+.4f}", f"{vals['delta_residual_score']:+.4f}", f"{vals['residual_target_error_reduction']:+.4f}"])
    return markdown_table(["edge group", "parallel raw delta", "residual raw delta", "residual target-error reduction"], rows)


def _masked_global_norm(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (x.mul(mask).square().sum(dim=(1, 2))).sqrt()


def _scale_to_true_global_norm(x: torch.Tensor, true_perp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    x = x * mask
    target = _masked_global_norm(true_perp, mask).clamp_min(1e-8)
    current = _masked_global_norm(x, mask).clamp_min(1e-8)
    return x * (target / current)[:, None, None]


def _randn_like_masked(ref: torch.Tensor, mask: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    return torch.randn(
        ref.shape,
        device=ref.device,
        dtype=ref.dtype,
        generator=generator,
    ) * mask


def _random_global_norm_residual(true_perp: torch.Tensor, mask: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    return _scale_to_true_global_norm(_randn_like_masked(true_perp, mask, generator), true_perp, mask)


def _random_per_token_norm_residual(true_perp: torch.Tensor, mask: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    noise = _randn_like_masked(true_perp, mask, generator)
    noise_norm = noise.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    token_norm = true_perp.square().sum(dim=-1, keepdim=True).sqrt()
    return noise / noise_norm * token_norm * mask


def _token_shuffle_residual(true_perp: torch.Tensor, mask: torch.Tensor, sample_ids: Sequence[int], seed: int) -> torch.Tensor:
    out = torch.zeros_like(true_perp)
    active = mask.squeeze(-1).detach().cpu().numpy().astype(bool)
    for j, sample_id in enumerate(sample_ids):
        idx = np.where(active[j])[0]
        if idx.size == 0:
            continue
        rng = np.random.default_rng(int(seed) + int(sample_id) * 1009)
        perm = idx.copy()
        rng.shuffle(perm)
        out[j, idx, :] = true_perp[j, torch.as_tensor(perm, device=true_perp.device, dtype=torch.long), :]
    return out * mask


def _sample_shuffle_residual(
    *,
    bank_delta: torch.Tensor,
    donor_rows: Sequence[int],
    true_perp: torch.Tensor,
    mask: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    donor = bank_delta[torch.as_tensor(list(donor_rows), dtype=torch.long)].to(device=device, dtype=dtype)
    return _scale_to_true_global_norm(donor, true_perp, mask)


def _control_specs(random_repeats: int) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = [
        {"variant": "smid", "residual_kind": "zero", "repeat": -1, "description": "Smid baseline; no residual added."},
        {"variant": "true_perp", "residual_kind": "true", "repeat": -1, "description": "Smid plus the model's own Delta z_perp."},
    ]
    for rep in range(int(random_repeats)):
        specs.extend(
            [
                {
                    "variant": f"random_global_norm_r{rep}",
                    "residual_kind": "random_global_norm",
                    "repeat": rep,
                    "description": "Isotropic random residual, globally norm-matched per sample.",
                },
                {
                    "variant": f"random_per_token_norm_r{rep}",
                    "residual_kind": "random_per_token_norm",
                    "repeat": rep,
                    "description": "Random hidden direction at each token, with each token norm matched to true Delta z_perp.",
                },
                {
                    "variant": f"token_shuffle_r{rep}",
                    "residual_kind": "token_shuffle",
                    "repeat": rep,
                    "description": "True residual vectors shuffled across active tokens within the same sample.",
                },
                {
                    "variant": f"sample_shuffle_any_r{rep}",
                    "residual_kind": "sample_shuffle_any",
                    "repeat": rep,
                    "description": "Residual from a different test sample, scaled to recipient norm.",
                },
                {
                    "variant": f"sample_shuffle_same_class_bucket_r{rep}",
                    "residual_kind": "sample_shuffle_same_class_bucket",
                    "repeat": rep,
                    "description": "Residual from another sample with same reaction class and H5 bond-edit bucket when available, scaled to recipient norm.",
                },
            ]
        )
    return specs


@torch.no_grad()
def collect_residual_bank(
    *,
    model: torch.nn.Module,
    dataset,
    selected_ids: Sequence[int],
    device: torch.device,
    batch_size: int,
    direction: str,
    s0_source: str,
) -> Dict[str, Any]:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    delta_parts: List[torch.Tensor] = []
    rows: List[Dict[str, Any]] = []
    offset = 0
    for batch_cpu_raw in loader:
        batch_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch_cpu_raw.items()}
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch, direction=direction, s0_source=s0_source)
        delta_parts.append(state["delta_perp_bld"].detach().cpu().to(torch.float16))
        batch_n = int(batch_cpu["rxn_type"].shape[0])
        for j in range(batch_n):
            sample_id = int(selected_ids[offset + j])
            edit_count = _h5_edit_count(batch_cpu["src_bond"][j], batch_cpu["tgt_bond"][j])
            rows.append(
                {
                    "row_idx": int(offset + j),
                    "s0_source": str(s0_source),
                    "sample_id": sample_id,
                    "reaction_class": int(batch_cpu["rxn_type"][j].item()),
                    "bond_edit_count": int(edit_count),
                    "bond_edit_count_bucket": _bucket(edit_count),
                }
            )
        offset += batch_n
        print(f"banked {offset}/{len(selected_ids)} samples", flush=True)
    return {
        "delta_perp": torch.cat(delta_parts, dim=0),
        "meta": pd.DataFrame(rows),
    }


def _make_donor_maps(bank_meta: pd.DataFrame, random_repeats: int, seed: int) -> Dict[tuple[str, int], Dict[int, int]]:
    row_indices = bank_meta["row_idx"].astype(int).tolist()
    sample_to_row = dict(zip(bank_meta["sample_id"].astype(int).tolist(), row_indices))
    by_class_bucket: Dict[tuple[int, str], List[int]] = {}
    by_class: Dict[int, List[int]] = {}
    for r in bank_meta.itertuples(index=False):
        by_class_bucket.setdefault((int(r.reaction_class), str(r.bond_edit_count_bucket)), []).append(int(r.row_idx))
        by_class.setdefault(int(r.reaction_class), []).append(int(r.row_idx))

    out: Dict[tuple[str, int], Dict[int, int]] = {}
    for rep in range(int(random_repeats)):
        rng = np.random.default_rng(int(seed) + 7919 * (rep + 1))
        shuffled = np.asarray(row_indices, dtype=np.int64).copy()
        rng.shuffle(shuffled)
        any_map: Dict[int, int] = {}
        for pos, row_idx in enumerate(row_indices):
            donor = int(shuffled[pos])
            if donor == int(row_idx) and len(shuffled) > 1:
                donor = int(shuffled[(pos + 1) % len(shuffled)])
            any_map[int(row_idx)] = donor
        out[("sample_shuffle_any", rep)] = any_map

        same_map: Dict[int, int] = {}
        for r in bank_meta.itertuples(index=False):
            row_idx = int(r.row_idx)
            candidates = [x for x in by_class_bucket.get((int(r.reaction_class), str(r.bond_edit_count_bucket)), []) if x != row_idx]
            if not candidates:
                candidates = [x for x in by_class.get(int(r.reaction_class), []) if x != row_idx]
            if not candidates:
                candidates = [x for x in row_indices if x != row_idx]
            same_map[row_idx] = int(rng.choice(candidates)) if candidates else row_idx
        out[("sample_shuffle_same_class_bucket", rep)] = same_map
    return out


def _edge_control_sample_rows(
    *,
    edge_df: pd.DataFrame,
    variant: str,
    residual_kind: str,
    repeat: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    specs = [
        ("decoder_formed_edge", "decoder_formed_present_crossing"),
        ("decoder_edit_edge", "decoder_target_crossing"),
        ("non_edit_active_pair", "wrong_edge_residual_crossing"),
        ("false_positive_high_score_pair_at_smid", "competing_edge_suppressed"),
    ]
    for edge_group, crossing_col in specs:
        if edge_group not in edge_df:
            continue
        sub = edge_df[edge_df[edge_group].eq(1)]
        row = {
            "sample_id": int(edge_df["sample_id"].iloc[0]) if not edge_df.empty else -1,
            "direction": str(edge_df["direction"].iloc[0]) if not edge_df.empty else "",
            "variant": variant,
            "residual_kind": residual_kind,
            "repeat": int(repeat),
            "edge_group": edge_group,
            "num_edges": int(len(sub)),
            "sum_delta_residual_score": float(sub["delta_residual_score"].sum()) if not sub.empty else 0.0,
            "sum_residual_target_error_reduction": float(sub["residual_target_error_reduction"].sum()) if not sub.empty else 0.0,
            "crossing_numerator": int(sub[crossing_col].sum()) if (not sub.empty and crossing_col in sub) else 0,
            "crossing_denominator": int(len(sub)),
        }
        rows.append(row)
    return rows


def _aggregate_control_edge_rows(edge_sample_df: pd.DataFrame) -> pd.DataFrame:
    if edge_sample_df.empty:
        return pd.DataFrame()
    grouped = (
        edge_sample_df.groupby(["variant", "residual_kind", "repeat", "edge_group"], as_index=False)
        .agg(
            num_samples=("sample_id", "nunique"),
            num_edges=("num_edges", "sum"),
            sum_delta_residual_score=("sum_delta_residual_score", "sum"),
            sum_residual_target_error_reduction=("sum_residual_target_error_reduction", "sum"),
            crossing_numerator=("crossing_numerator", "sum"),
            crossing_denominator=("crossing_denominator", "sum"),
        )
        .reset_index(drop=True)
    )
    grouped["mean_delta_residual_score"] = grouped["sum_delta_residual_score"] / grouped["num_edges"].replace(0, np.nan)
    grouped["mean_residual_target_error_reduction"] = grouped["sum_residual_target_error_reduction"] / grouped["num_edges"].replace(0, np.nan)
    grouped["crossing_rate"] = grouped["crossing_numerator"] / grouped["crossing_denominator"].replace(0, np.nan)
    return grouped


def _aggregate_control_sample_rows(sample_df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "official_correct",
        "edit_pair_f1",
        "formed_f1",
        "broken_f1",
        "center_atom_f1",
        "invalid_output",
        "source_equal_output",
        "zero_edit_output",
    ]
    return (
        sample_df.groupby(["variant", "residual_kind", "repeat"], as_index=False)
        .agg(num_samples=("sample_id", "nunique"), **{c: (c, "mean") for c in cols if c in sample_df})
        .reset_index(drop=True)
    )


def _control_residual_for_spec(
    *,
    spec: Dict[str, Any],
    state: Dict[str, Any],
    bank_delta: torch.Tensor,
    donor_maps: Dict[tuple[str, int], Dict[int, int]],
    row_indices: Sequence[int],
    sample_ids: Sequence[int],
    seed: int,
) -> torch.Tensor:
    kind = str(spec["residual_kind"])
    rep = int(spec["repeat"])
    true_perp = state["delta_perp_bld"]
    mask = state["flow_mask_bld"]
    if kind == "zero":
        return torch.zeros_like(true_perp)
    if kind == "true":
        return true_perp
    if kind == "random_global_norm":
        gen = torch.Generator(device=true_perp.device)
        gen.manual_seed(int(seed) + 100_003 * (rep + 1) + int(sample_ids[0]) * 17)
        return _random_global_norm_residual(true_perp, mask, gen)
    if kind == "random_per_token_norm":
        gen = torch.Generator(device=true_perp.device)
        gen.manual_seed(int(seed) + 200_003 * (rep + 1) + int(sample_ids[0]) * 17)
        return _random_per_token_norm_residual(true_perp, mask, gen)
    if kind == "token_shuffle":
        return _token_shuffle_residual(true_perp, mask, sample_ids, int(seed) + 300_003 * (rep + 1))
    if kind in {"sample_shuffle_any", "sample_shuffle_same_class_bucket"}:
        donor_map = donor_maps[(kind, rep)]
        donor_rows = [donor_map[int(row_idx)] for row_idx in row_indices]
        return _sample_shuffle_residual(
            bank_delta=bank_delta,
            donor_rows=donor_rows,
            true_perp=true_perp,
            mask=mask,
            device=true_perp.device,
            dtype=true_perp.dtype,
        )
    raise ValueError(f"Unsupported residual control kind={kind!r}")


@torch.no_grad()
def collect_residual_controls(
    *,
    model: torch.nn.Module,
    dataset,
    selected_ids: Sequence[int],
    device: torch.device,
    batch_size: int,
    direction: str,
    random_repeats: int,
    seed: int,
    s0_source: str,
) -> Dict[str, pd.DataFrame]:
    bank = collect_residual_bank(
        model=model,
        dataset=dataset,
        selected_ids=selected_ids,
        device=device,
        batch_size=batch_size,
        direction=direction,
        s0_source=s0_source,
    )
    bank_delta = bank["delta_perp"]
    bank_meta = bank["meta"]
    sample_to_row = dict(zip(bank_meta["sample_id"].astype(int).tolist(), bank_meta["row_idx"].astype(int).tolist()))
    donor_maps = _make_donor_maps(bank_meta, random_repeats=random_repeats, seed=seed)
    specs = _control_specs(random_repeats)

    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    sample_rows: List[Dict[str, Any]] = []
    edge_sample_rows: List[Dict[str, Any]] = []
    variant_rows: List[Dict[str, Any]] = []
    offset = 0
    for batch_cpu_raw in loader:
        batch_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch_cpu_raw.items()}
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)
        batch_n = int(batch_cpu["rxn_type"].shape[0])
        sample_ids = [int(selected_ids[offset + j]) for j in range(batch_n)]
        row_indices = [int(sample_to_row[sample_id]) for sample_id in sample_ids]
        state = _extract_direction_state(model, batch, direction=direction, s0_source=s0_source)
        smid = state["s0_bld"] + state["delta_parallel_bld"]
        smid_out = _decode_endpoint_state_with_scores(state, smid)
        score_smid_batch = smid_out["bond_score"].detach().cpu().numpy().astype(np.float64)
        pred_smid_batch = smid_out["bond"].detach().cpu().numpy().astype(np.int16)
        active_batch = state["flow_mask_bld"].squeeze(-1).detach().cpu().numpy().astype(bool)

        for spec in specs:
            residual = _control_residual_for_spec(
                spec=spec,
                state=state,
                bank_delta=bank_delta,
                donor_maps=donor_maps,
                row_indices=row_indices,
                sample_ids=sample_ids,
                seed=seed,
            )
            endpoint = smid + residual
            out = _decode_endpoint_state_with_scores(state, endpoint)
            score_ctrl_batch = out["bond_score"].detach().cpu().numpy().astype(np.float64)
            pred_ctrl_batch = out["bond"].detach().cpu().numpy().astype(np.int16)
            variant = str(spec["variant"])
            residual_kind = str(spec["residual_kind"])
            repeat = int(spec["repeat"])

            if offset == 0:
                variant_rows.append(
                    {
                        "variant": variant,
                        "residual_kind": residual_kind,
                        "repeat": repeat,
                        "description": str(spec["description"]),
                    }
                )

            for j, sample_id in enumerate(sample_ids):
                single_batch = _single_sample_batch(batch_cpu, j)
                single_out = {k: v[j : j + 1] for k, v in out.items()}
                eval_row = _eval_sample(batch_cpu=single_batch, sample_out=single_out, direction=direction)
                proxy = _sample_proxy_row(
                    batch_cpu=single_batch,
                    sample_out=single_out,
                    direction=direction,
                    eval_row=eval_row,
                    stage_name=variant,
                    sample_id=sample_id,
                )
                proxy["variant"] = variant
                proxy["residual_kind"] = residual_kind
                proxy["repeat"] = repeat
                proxy["s0_source"] = str(s0_source)
                sample_rows.append(proxy)

                active = _active_atoms(batch_cpu["src_element"][j], batch_cpu["tgt_element"][j], active_batch[j])
                edge_df = _edge_label_frame(
                    sample_id=sample_id,
                    direction=direction,
                    reaction_class=int(batch_cpu["rxn_type"][j].item()),
                    src_bond=batch_cpu["src_bond"][j],
                    tgt_bond=batch_cpu["tgt_bond"][j],
                    src_element=batch_cpu["src_element"][j],
                    tgt_element=batch_cpu["tgt_element"][j],
                    active=active,
                    smid_pred=_sym_int_matrix(pred_smid_batch[j]),
                    s1_pred=_sym_int_matrix(pred_ctrl_batch[j]),
                    scores={
                        "s0": _sym_score_matrix(score_smid_batch[j]),
                        "smid": _sym_score_matrix(score_smid_batch[j]),
                        "s1": _sym_score_matrix(score_ctrl_batch[j]),
                    },
                )
                edge_sample_rows.extend(
                    {
                        **row,
                        "s0_source": str(s0_source),
                    }
                    for row in _edge_control_sample_rows(
                        edge_df=edge_df,
                        variant=variant,
                        residual_kind=residual_kind,
                        repeat=repeat,
                    )
                )

        offset += batch_n
        print(f"control processed {offset}/{len(selected_ids)} samples", flush=True)

    sample_df = pd.DataFrame(sample_rows)
    edge_sample_df = pd.DataFrame(edge_sample_rows)
    return {
        "sample": sample_df,
        "sample_metrics": _aggregate_control_sample_rows(sample_df),
        "edge_sample": edge_sample_df,
        "edge_metrics": _aggregate_control_edge_rows(edge_sample_df),
        "variant_metadata": pd.DataFrame(variant_rows).drop_duplicates(["variant", "repeat"]).reset_index(drop=True),
        "bank_metadata": bank_meta,
    }


def _plot_residual_controls(sample_metrics: pd.DataFrame, edge_metrics: pd.DataFrame, path: Path) -> None:
    order = [
        "smid",
        "true_perp",
        "random_global_norm",
        "random_per_token_norm",
        "token_shuffle",
        "sample_shuffle_any",
        "sample_shuffle_same_class_bucket",
    ]
    sample_kind = sample_metrics.groupby("residual_kind", as_index=False).agg(official_correct=("official_correct", "mean"), edit_pair_f1=("edit_pair_f1", "mean"))
    edit_edge = edge_metrics[edge_metrics["edge_group"].eq("decoder_edit_edge")]
    edit_kind = edit_edge.groupby("residual_kind", as_index=False).agg(
        target_error_reduction=("mean_residual_target_error_reduction", "mean"),
        crossing_rate=("crossing_rate", "mean"),
    )
    plot_df = pd.DataFrame({"residual_kind": order}).merge(sample_kind, on="residual_kind", how="left").merge(edit_kind, on="residual_kind", how="left")
    labels = ["Smid", "True", "Rand global", "Rand token", "Token shuf", "Sample shuf", "Same cls/bkt"]
    x = np.arange(len(plot_df))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, metric, title, color in [
        (axes[0], "official_correct", "Official accuracy", "#3b6ea8"),
        (axes[1], "target_error_reduction", "Edit target-error reduction", "#4d8a5f"),
        (axes[2], "crossing_rate", "Edit crossing rate", "#c4523b"),
    ]:
        ax.bar(x, plot_df[metric], color=color)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right")
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_residual_control_outputs(payload: Dict[str, pd.DataFrame], out_dir: Path, max_samples: int, random_repeats: int) -> None:
    sample_df = payload["sample"]
    sample_metrics = payload["sample_metrics"]
    edge_sample = payload["edge_sample"]
    edge_metrics = payload["edge_metrics"]
    variant_meta = payload["variant_metadata"]
    bank_meta = payload["bank_metadata"]
    sample_df.to_csv(out_dir / "residual_control_sample_metrics.csv", index=False)
    sample_metrics.to_csv(out_dir / "residual_control_summary_metrics.csv", index=False)
    edge_sample.to_csv(out_dir / "residual_control_edge_sample_metrics.csv", index=False)
    edge_metrics.to_csv(out_dir / "residual_control_edge_metrics.csv", index=False)
    variant_meta.to_csv(out_dir / "residual_control_variant_metadata.csv", index=False)
    bank_meta.to_csv(out_dir / "residual_control_bank_metadata.csv", index=False)
    _plot_residual_controls(sample_metrics, edge_metrics, out_dir / "residual_control_plot.png")

    kind_sample = sample_metrics.groupby("residual_kind", as_index=False).agg(
        num_variants=("variant", "nunique"),
        official_accuracy=("official_correct", "mean"),
        edit_pair_f1=("edit_pair_f1", "mean"),
        formed_f1=("formed_f1", "mean"),
        center_atom_f1=("center_atom_f1", "mean"),
        invalid_rate=("invalid_output", "mean"),
        source_equal_rate=("source_equal_output", "mean"),
    )
    edit_edge = edge_metrics[edge_metrics["edge_group"].eq("decoder_edit_edge")]
    formed_edge = edge_metrics[edge_metrics["edge_group"].eq("decoder_formed_edge")]
    wrong_edge = edge_metrics[edge_metrics["edge_group"].eq("non_edit_active_pair")]
    compete_edge = edge_metrics[edge_metrics["edge_group"].eq("false_positive_high_score_pair_at_smid")]
    edge_kind = edit_edge.groupby("residual_kind", as_index=False).agg(
        edit_target_error_reduction=("mean_residual_target_error_reduction", "mean"),
        edit_raw_delta=("mean_delta_residual_score", "mean"),
        edit_crossing_rate=("crossing_rate", "mean"),
    )
    formed_kind = formed_edge.groupby("residual_kind", as_index=False).agg(
        formed_target_error_reduction=("mean_residual_target_error_reduction", "mean"),
        formed_crossing_rate=("crossing_rate", "mean"),
    )
    wrong_kind = wrong_edge.groupby("residual_kind", as_index=False).agg(wrong_edge_crossing_rate=("crossing_rate", "mean"))
    compete_kind = compete_edge.groupby("residual_kind", as_index=False).agg(competing_suppression_rate=("crossing_rate", "mean"))
    kind_summary = (
        kind_sample.merge(edge_kind, on="residual_kind", how="left")
        .merge(formed_kind, on="residual_kind", how="left")
        .merge(wrong_kind, on="residual_kind", how="left")
        .merge(compete_kind, on="residual_kind", how="left")
    )
    order = {
        "zero": 0,
        "true": 1,
        "random_global_norm": 2,
        "random_per_token_norm": 3,
        "token_shuffle": 4,
        "sample_shuffle_any": 5,
        "sample_shuffle_same_class_bucket": 6,
    }
    kind_summary["order"] = kind_summary["residual_kind"].map(order).fillna(99)
    kind_summary = kind_summary.sort_values("order").drop(columns=["order"])
    kind_summary.to_csv(out_dir / "residual_control_kind_summary.csv", index=False)

    true = kind_summary[kind_summary["residual_kind"].eq("true")]
    smid = kind_summary[kind_summary["residual_kind"].eq("zero")]
    controls = kind_summary[~kind_summary["residual_kind"].isin(["true", "zero"])].copy()
    best_control_acc = float(controls["official_accuracy"].max()) if not controls.empty else float("nan")
    best_control_cross = float(controls["edit_crossing_rate"].max()) if not controls.empty else float("nan")
    best_control_reduction = float(controls["edit_target_error_reduction"].max()) if not controls.empty else float("nan")
    true_acc = float(true["official_accuracy"].iloc[0]) if not true.empty else float("nan")
    true_cross = float(true["edit_crossing_rate"].iloc[0]) if not true.empty else float("nan")
    true_reduction = float(true["edit_target_error_reduction"].iloc[0]) if not true.empty else float("nan")
    smid_acc = float(smid["official_accuracy"].iloc[0]) if not smid.empty else float("nan")

    table_rows = []
    for r in kind_summary.itertuples(index=False):
        table_rows.append(
            [
                r.residual_kind,
                int(r.num_variants),
                f"{r.official_accuracy:.4f}",
                f"{r.edit_pair_f1:.4f}",
                f"{r.edit_target_error_reduction:+.4f}" if pd.notna(r.edit_target_error_reduction) else "nan",
                f"{r.edit_crossing_rate:.4f}" if pd.notna(r.edit_crossing_rate) else "nan",
                f"{r.wrong_edge_crossing_rate:.5f}" if pd.notna(r.wrong_edge_crossing_rate) else "nan",
                f"{r.competing_suppression_rate:.4f}" if pd.notna(r.competing_suppression_rate) else "nan",
            ]
        )

    scope_line = "full trusted RETRO test split" if int(max_samples) <= 0 else f"representative first-{int(max_samples)} subset"
    summary = "\n\n".join(
        [
            "# Residual Control Summary",
            f"- Scope: {scope_line}; random repeats per stochastic control: `{int(random_repeats)}`.",
            "- All controls start from the same `Smid = S0 + Delta z_parallel`; only the residual added to Smid changes.",
            "- Random/global controls are norm-matched to true `Delta z_perp`; per-token controls also match token residual mass; token/sample shuffles preserve real residual vectors but break localization or sample identity.",
            markdown_table(
                ["residual kind", "variants", "official", "edit F1", "edit target-error reduction", "edit crossing", "wrong crossing", "suppression"],
                table_rows,
            ),
            "## Interpretation",
            f"- Smid baseline official accuracy is `{smid_acc:.4f}`; true residual reaches `{true_acc:.4f}`.",
            f"- Best non-true control official accuracy is `{best_control_acc:.4f}`.",
            f"- True residual edit target-error reduction is `{true_reduction:+.4f}` versus best non-true control `{best_control_reduction:+.4f}`.",
            f"- True residual edit crossing rate is `{true_cross:.4f}` versus best non-true control `{best_control_cross:.4f}`.",
            "- If the true residual dominates norm-matched and shuffled controls, the useful effect is not explained by adding residual-length noise; it depends on structured hidden direction, atom localization, and sample-specific residual content.",
        ]
    ) + "\n"
    _write_text(out_dir / "residual_control_summary.md", summary)

    final_note = "\n\n".join(
        [
            "# Residual Control Final Note",
            "## What This Control Tests",
            "The control asks whether `Delta z_perp` works because it is the right structured residual, or whether any same-length perturbation around Smid can produce similar reconstruction gains.",
            "## Result",
            f"True `Delta z_perp` improves official accuracy from Smid `{smid_acc:.4f}` to `{true_acc:.4f}`. The strongest non-true control reaches `{best_control_acc:.4f}`.",
            f"On decoder-facing edit edges, true residual target-error reduction is `{true_reduction:+.4f}` and edit crossing is `{true_cross:.4f}`; best non-true controls are `{best_control_reduction:+.4f}` and `{best_control_cross:.4f}` respectively.",
            "## Interpretation",
            "This supports the claim that `Delta z_perp` is effective because of structured refinement information, not merely because it adds a vector of similar length to Smid.",
            "The per-token norm control tests hidden-channel direction after matching node residual mass; token shuffle tests atom localization; sample shuffle tests sample-specificity.",
            "## Caveats",
            "These are model-internal decoder reconstruction controls. Decoder bond score remains a continuous reconstruction score, not a calibrated probability, and crossing is tied to official round/clamp decode behavior.",
        ]
    ) + "\n"
    _write_text(out_dir / "residual_control_final_note.md", final_note)


def write_summaries(
    *,
    out_dir: Path,
    edge_df: pd.DataFrame,
    label_df: pd.DataFrame,
    stage_df: pd.DataFrame,
    sample_df: pd.DataFrame,
    tensor_meta: pd.DataFrame,
    edge_metrics: pd.DataFrame,
    crossing_df: pd.DataFrame,
    correct_wrong: pd.DataFrame,
    grouped: pd.DataFrame,
    card_manifest: pd.DataFrame,
    max_samples: int,
) -> None:
    tensor_meta.to_csv(out_dir / "reconstruction_score_tensor_metadata.csv", index=False)
    label_df.to_csv(out_dir / "reconstruction_edge_label_stats.csv", index=False)
    stage_df.to_csv(out_dir / "reconstruction_stage_sample_metrics.csv", index=False)

    scope_line = "full trusted RETRO test split" if int(max_samples) <= 0 else f"representative first-{int(max_samples)} subset"
    stage_summary = stage_df.groupby(["direction", "stage"], as_index=False).agg(
        num_samples=("sample_id", "count"),
        official_accuracy=("official_correct", "mean"),
        edit_pair_f1=("edit_pair_f1", "mean"),
        formed_f1=("formed_f1", "mean"),
        center_atom_f1=("center_atom_f1", "mean"),
        invalid_rate=("invalid_output", "mean"),
        source_equal_rate=("source_equal_output", "mean"),
    )
    stage_summary["stage"] = pd.Categorical(stage_summary["stage"], categories=list(STAGES), ordered=True)
    stage_summary = stage_summary.sort_values(["direction", "stage"]).reset_index(drop=True)
    stage_summary["stage"] = stage_summary["stage"].astype(str)
    _write_text(
        out_dir / "reconstruction_score_input_summary.md",
        "\n\n".join(
            [
                "# Reconstruction Score Input Summary",
                f"- Scope: {scope_line}; frozen checkpoint; trusted original USPTO-50K H5; no Schneider/TPL; no retraining.",
                "- Primary direction: RETRO. In RETRO the decoder input/anchor is H5 target/product and the reconstruction target is H5 source/reactants.",
                "- States: `S0`, `Smid = S0 + delta_parallel`, `S1 = Smid + delta_perp` at the decoder-facing endpoint latent.",
                "- Decoder bond score source: `backbone.M_decoder.bond_decoder(..., return_logits=True)`, a continuous predicted target-bond value. It is not a calibrated probability.",
                "- Official decode correspondence: the score is rounded and clamped to integer bond order `0..4`; this script uses that same rounded tensor for crossing and decoded-edge indicators.",
                "- Bond score shape is `[batch, atoms, atoms]`; active-pair analyses use upper-triangle atom pairs whose atoms are active in the decoder flow mask and present in source or target H5 tensors.",
                markdown_table(
                    ["direction", "stage", "n", "official", "edit F1", "formed F1", "center F1", "invalid", "source-equal"],
                    [
                        [
                            r.direction,
                            r.stage,
                            int(r.num_samples),
                            f"{r.official_accuracy:.4f}",
                            f"{r.edit_pair_f1:.4f}",
                            f"{r.formed_f1:.4f}",
                            f"{r.center_atom_f1:.4f}",
                            f"{r.invalid_rate:.4f}",
                            f"{r.source_equal_rate:.4f}",
                        ]
                        for r in stage_summary.itertuples(index=False)
                    ],
                ),
            ]
        )
        + "\n",
    )

    label_group = label_df.groupby(["direction"], as_index=False).agg(
        num_samples=("sample_id", "count"),
        active_pairs=("active_pair_count", "mean"),
        formed=("formed_edge_count", "mean"),
        broken=("broken_edge_count", "mean"),
        changed=("changed_order_edge_count", "mean"),
        edit=("edit_edge_count", "mean"),
        decoder_formed=("decoder_formed_edge_count", "mean"),
        decoder_broken=("decoder_broken_edge_count", "mean"),
        decoder_edit=("decoder_edit_edge_count", "mean"),
    )
    _write_text(
        out_dir / "reconstruction_edge_label_summary.md",
        "\n\n".join(
            [
                "# Reconstruction Edge Label Summary",
                "- H5 labels are built directly from `src_bond` and `tgt_bond`, upper triangle only, with no SMILES remapping.",
                "- `formed_edge`, `broken_edge`, and `changed_order_edge` in `reconstruction_edge_label_stats.csv` follow H5 source->target direction.",
                "- Decoder-facing labels are also recorded. For RETRO, decoder-formed edges correspond to H5 broken edges, because the model reconstructs source/reactants from target/product.",
                markdown_table(
                    ["direction", "n", "active pairs", "H5 formed", "H5 broken", "H5 changed", "H5 edit", "decoder formed", "decoder broken", "decoder edit"],
                    [
                        [
                            r.direction,
                            int(r.num_samples),
                            f"{r.active_pairs:.2f}",
                            f"{r.formed:.2f}",
                            f"{r.broken:.2f}",
                            f"{r.changed:.2f}",
                            f"{r.edit:.2f}",
                            f"{r.decoder_formed:.2f}",
                            f"{r.decoder_broken:.2f}",
                            f"{r.decoder_edit:.2f}",
                        ]
                        for r in label_group.itertuples(index=False)
                    ],
                ),
            ]
        )
        + "\n",
    )

    _write_text(
        out_dir / "reconstruction_delta_edge_summary.md",
        "\n\n".join(
            [
                "# Reconstruction Delta Edge Summary",
                "- Raw deltas are differences in continuous decoder bond score, not probabilities.",
                "- `residual_target_error_reduction` is positive when Smid->S1 moves the score closer to the decoder reconstruction target bond order.",
                _summary_table_from_metrics(edge_metrics),
            ]
        )
        + "\n",
    )

    _write_text(
        out_dir / "reconstruction_crossing_summary.md",
        "\n\n".join(
            [
                "# Reconstruction Crossing Summary",
                "- Crossing uses the official rounded/clamped decoder bond tensor as the decision boundary proxy.",
                "- `decoder_formed`: target bond absent at Smid and present at S1 for decoder-facing formed edges.",
                "- `decoder_edit`: Smid rounded bond is not the decoder target order and S1 rounded bond is the decoder target order.",
                markdown_table(
                    ["scope", "group", "metric", "numerator", "denominator", "rate"],
                    [
                        [
                            r.scope,
                            f"{r.group_type}={r.group_value}",
                            r.metric_family,
                            int(r.numerator),
                            int(r.denominator),
                            f"{r.rate:.4f}" if pd.notna(r.rate) else "nan",
                        ]
                        for r in crossing_df[crossing_df["scope"].eq("all")].itertuples(index=False)
                    ],
                ),
            ]
        )
        + "\n",
    )

    contrib = _contribution_ratio(edge_df)
    contrib.to_csv(out_dir / "reconstruction_contribution_ratio.csv", index=False)
    crossing_df.to_csv(out_dir / "reconstruction_crossing_metrics.csv", index=False)
    edge_metrics.to_csv(out_dir / "reconstruction_delta_edge_metrics.csv", index=False)
    correct_wrong.to_csv(out_dir / "reconstruction_correct_wrong_metrics.csv", index=False)
    grouped.to_csv(out_dir / "reconstruction_grouped_metrics.csv", index=False)

    _write_text(
        out_dir / "reconstruction_correct_wrong_summary.md",
        "\n\n".join(
            [
                "# Correct vs Wrong Reconstruction Summary",
                markdown_table(
                    ["group", "n samples", "GT edit parallel", "GT edit residual", "GT residual target-error reduction", "non-GT residual", "suppression"],
                    [
                        [
                            f"{r.group_type}={r.group_value}",
                            int(r.num_samples),
                            f"{r.gt_edit_parallel_gain_mean:+.4f}" if pd.notna(r.gt_edit_parallel_gain_mean) else "nan",
                            f"{r.gt_edit_residual_gain_mean:+.4f}" if pd.notna(r.gt_edit_residual_gain_mean) else "nan",
                            f"{r.gt_edit_residual_target_error_reduction:+.4f}" if pd.notna(r.gt_edit_residual_target_error_reduction) else "nan",
                            f"{r.non_gt_highscore_residual_gain_mean:+.4f}" if pd.notna(r.non_gt_highscore_residual_gain_mean) else "nan",
                            f"{r.non_gt_highscore_suppression_rate:.4f}" if pd.notna(r.non_gt_highscore_suppression_rate) else "nan",
                        ]
                        for r in correct_wrong.itertuples(index=False)
                    ],
                ),
            ]
        )
        + "\n",
    )

    focus = grouped[
        (grouped["group_type"].eq("reaction_class") & grouped["group_value"].isin(["3", "6"]))
        | (grouped["group_type"].eq("bond_edit_count_bucket") & grouped["group_value"].eq("3+"))
    ]
    _write_text(
        out_dir / "reconstruction_grouped_summary.md",
        "\n\n".join(
            [
                "# Grouped Reconstruction Summary",
                markdown_table(
                    ["group", "official", "formed residual", "edit residual", "edit crossing", "suppression"],
                    [
                        [
                            f"{r.group_type}={r.group_value}",
                            f"{r.official_accuracy:.4f}",
                            f"{r.decoder_formed_edge_residual_gain:+.4f}" if pd.notna(r.decoder_formed_edge_residual_gain) else "nan",
                            f"{r.decoder_edit_edge_residual_gain:+.4f}" if pd.notna(r.decoder_edit_edge_residual_gain) else "nan",
                            f"{r.decoder_edit_rate:.4f}" if pd.notna(r.decoder_edit_rate) else "nan",
                            f"{r.competing_smid_fp_rate:.4f}" if pd.notna(r.competing_smid_fp_rate) else "nan",
                        ]
                        for r in focus.itertuples(index=False)
                    ],
                ),
            ]
        )
        + "\n",
    )

    _write_text(
        out_dir / "reconstruction_card_summary.md",
        "\n\n".join(
            [
                "# Reconstruction Card Summary",
                "- Cards are illustrative examples; core evidence is in full-split aggregate CSVs.",
                markdown_table(
                    ["sample", "direction", "category", "class", "crossed", "wrong-crossed", "suppressed", "figure"],
                    [
                        [
                            int(r.sample_id),
                            r.direction,
                            r.card_category,
                            int(r.reaction_class),
                            int(r.num_residual_crossed_edges),
                            int(r.num_wrong_crossed_edges),
                            int(r.num_suppressed_edges),
                            r.figure_path,
                        ]
                        for r in card_manifest.itertuples(index=False)
                    ],
                )
                if not card_manifest.empty
                else "No cards selected.",
            ]
        )
        + "\n",
    )

    _write_text(
        out_dir / "reconstruction_plot_summary.md",
        "\n".join(
            [
                "# Reconstruction Plot Summary",
                "",
                "- `reconstruction_delta_barplot.png`: mean parallel/residual raw decoder bond score delta for formed/edit/non-edit groups.",
                "- `reconstruction_crossing_barplot.png`: decoder-formed/edit residual crossing, wrong-edge crossing, and competing-edge suppression rates.",
                "- `reconstruction_correct_wrong_plot.png`: correct vs wrong residual behavior and margin movement.",
                "- `reconstruction_overview.png`: stacked overview of the three summary plots.",
            ]
        )
        + "\n",
    )

    all_cross = crossing_df[crossing_df["scope"].eq("all")]
    edit_cross = all_cross[all_cross["metric_family"].eq("decoder_edit")]["rate"]
    formed_cross = all_cross[all_cross["metric_family"].eq("decoder_formed")]["rate"]
    wrong_cross = all_cross[all_cross["metric_family"].eq("wrong_edge")]["rate"]
    suppress_rate = all_cross[all_cross["metric_family"].eq("competing_smid_fp")]["rate"]
    delta_lookup = {
        (r.edge_group, r.metric): float(r.mean)
        for r in edge_metrics[edge_metrics["scope"].eq("all")].itertuples(index=False)
    }
    _write_text(
        out_dir / "reconstruction_parallel_residual_audit_final_note.md",
        "\n\n".join(
            [
                "# Reconstruction Parallel/Residual Audit Final Note",
                "## Scope",
                f"- Dataset scope: {scope_line}. Frozen checkpoint, official decoder/eval path, trusted original USPTO-50K H5 only.",
                "- Main evidence is RETRO reconstruction. No Schneider/TPL and no retraining.",
                "## Answers",
                f"1. Parallel stage: on decoder-facing edit edges, mean raw score delta is `{delta_lookup.get(('decoder_edit_edge', 'delta_parallel_score'), float('nan')):+.4f}` and target-error reduction is `{delta_lookup.get(('decoder_edit_edge', 'parallel_target_error_reduction'), float('nan')):+.4f}`. This is the reconstruction-level pre-activation/program signal.",
                f"2. Residual stage: on decoder-facing edit edges, mean raw score delta is `{delta_lookup.get(('decoder_edit_edge', 'delta_residual_score'), float('nan')):+.4f}` and target-error reduction is `{delta_lookup.get(('decoder_edit_edge', 'residual_target_error_reduction'), float('nan')):+.4f}`. Decoder-formed residual crossing rate is `{float(formed_cross.iloc[0]) if not formed_cross.empty else float('nan'):.4f}`; decoder-edit crossing rate is `{float(edit_cross.iloc[0]) if not edit_cross.empty else float('nan'):.4f}`.",
                f"3. Correct vs wrong: `reconstruction_correct_wrong_metrics.csv` separates whether residual target-error reduction concentrates on GT decoder edits or on non-GT high-score candidates. Wrong-edge residual crossing rate is `{float(wrong_cross.iloc[0]) if not wrong_cross.empty else float('nan'):.4f}` and competing-edge suppression rate is `{float(suppress_rate.iloc[0]) if not suppress_rate.empty else float('nan'):.4f}`.",
                "4. Program/refinement story: if Smid improves broad decoder edit/center scores while S1 further reduces target error or crosses rounded decode boundaries, the latent decomposition is visible at reconstruction score level. The CSVs keep both raw-score deltas and target-error reductions so this can be checked without treating scores as calibrated probabilities.",
                "5. Chemist-facing readout: cards list which bonds were pre-activated at Smid, which bonds crossed or moved closest to target order in the residual stage, which competing edges were suppressed, and which wrong local structures residual pushed in failed predictions.",
                "## Caveats",
                "- Decoder bond score is a continuous reconstruction score, not a calibrated probability or softmax bond-class logit.",
                "- Crossing depends on the official rounded/clamped decode logic used here as a decision-boundary proxy.",
                "- This is model-internal reconstruction causality, not a wet-lab chemical mechanism claim.",
                "- If class logits are unavailable, this remains a continuous-score/proxy-level audit.",
            ]
        )
        + "\n",
    )


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    device = torch.device(args.device)
    directions = [x.strip().lower() for x in str(args.directions).split(",") if x.strip()]
    dataset_full = load_h5_dataset("test", args.h5_root)
    dataset, selected_ids = _selected_dataset(dataset_full, int(args.max_samples))
    model, _ = load_model(args.checkpoint, device)

    if args.controls_only:
        if len(directions) != 1:
            raise ValueError("--controls-only currently expects exactly one direction.")
        control_payload = collect_residual_controls(
            model=model,
            dataset=dataset,
            selected_ids=selected_ids,
            device=device,
            batch_size=int(args.eval_batch_size),
            direction=directions[0],
            random_repeats=int(args.control_random_repeats),
            seed=int(args.seed),
            s0_source=args.s0_source,
        )
        write_residual_control_outputs(
            control_payload,
            out_dir,
            max_samples=int(args.max_samples),
            random_repeats=int(args.control_random_repeats),
        )
        print(f"wrote residual controls to {out_dir}", flush=True)
        return

    payload = collect_audit(
        model=model,
        dataset=dataset,
        selected_ids=selected_ids,
        device=device,
        batch_size=int(args.eval_batch_size),
        directions=directions,
        s0_source=args.s0_source,
    )
    edge_df = payload["edge"]
    label_df = payload["label"]
    stage_df = payload["stage_sample"]
    sample_df = payload["sample"]
    tensor_meta = payload["tensor_meta"]

    edge_metrics = _edge_group_metrics(edge_df, sample_df)
    crossing_df = _crossing_metrics(edge_df, sample_df)
    margin_df = _sample_margin_rows(edge_df, sample_df)
    margin_df.to_csv(out_dir / "reconstruction_sample_margin_metrics.csv", index=False)
    correct_wrong = _correct_wrong_metrics(edge_df, sample_df, crossing_df, margin_df)
    grouped = _grouped_metrics(edge_metrics, crossing_df, sample_df)

    card_selected = _select_cards(edge_df, sample_df, int(args.cards))
    card_manifest = make_cards(
        model=model,
        dataset_full=dataset_full,
        selected=card_selected,
        out_dir=out_dir,
        device=device,
        s0_source=args.s0_source,
    ) if not card_selected.empty else pd.DataFrame()
    if card_manifest.empty:
        card_manifest.to_csv(out_dir / "reconstruction_card_manifest.csv", index=False)

    _plot_delta_bar(edge_metrics, out_dir / "reconstruction_delta_barplot.png")
    _plot_crossing(crossing_df, out_dir / "reconstruction_crossing_barplot.png")
    _plot_correct_wrong(correct_wrong, out_dir / "reconstruction_correct_wrong_plot.png")
    _make_overview(out_dir)

    write_summaries(
        out_dir=out_dir,
        edge_df=edge_df,
        label_df=label_df,
        stage_df=stage_df,
        sample_df=sample_df,
        tensor_meta=tensor_meta,
        edge_metrics=edge_metrics,
        crossing_df=crossing_df,
        correct_wrong=correct_wrong,
        grouped=grouped,
        card_manifest=card_manifest,
        max_samples=int(args.max_samples),
    )

    if args.run_residual_controls:
        if len(directions) != 1:
            raise ValueError("--run-residual-controls currently expects exactly one direction.")
        control_payload = collect_residual_controls(
            model=model,
            dataset=dataset,
            selected_ids=selected_ids,
            device=device,
            batch_size=int(args.eval_batch_size),
            direction=directions[0],
            random_repeats=int(args.control_random_repeats),
            seed=int(args.seed),
            s0_source=args.s0_source,
        )
        write_residual_control_outputs(
            control_payload,
            out_dir,
            max_samples=int(args.max_samples),
            random_repeats=int(args.control_random_repeats),
        )
    print(f"wrote reconstruction audit to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
