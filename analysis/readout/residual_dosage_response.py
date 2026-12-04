from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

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
from analysis.readout.reconstruction_parallel_residual_audit import (  # noqa: E402
    _active_atoms,
    _sym_int_matrix,
    _sym_score_matrix,
)
from analysis.readout.selective_ablation import _extract_direction_state  # noqa: E402


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_residual_dosage_response"
ALPHAS = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
CARD_ALPHAS = [0.0, 0.5, 1.0, 2.0]
EXPECTED_ALPHA0 = 0.1242
EXPECTED_ALPHA1 = 0.6441
METRIC_COLS = [
    "official_correct",
    "edit_pair_f1",
    "formed_f1",
    "broken_f1",
    "center_atom_f1",
    "edit_count_match",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Residual dosage-response / monotonicity analysis on trusted USPTO-50K H5.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--max-samples", type=int, default=0, help="0 means full trusted USPTO-50K test split.")
    parser.add_argument("--cards", type=int, default=10)
    parser.add_argument(
        "--alphas",
        type=str,
        default=",".join(str(x) for x in ALPHAS),
        help="Comma-separated residual dosage grid. Include 0 and 1 for sanity checks; include 2 for overshoot summaries.",
    )
    parser.add_argument(
        "--s0-source",
        choices=["adapted", "raw_anchor"],
        default="raw_anchor",
        help="S0 definition for residual dosage decomposition.",
    )
    return parser.parse_args()


def _parse_alphas(raw: str) -> List[float]:
    vals = sorted({round(float(x.strip()), 6) for x in str(raw).split(",") if x.strip()})
    if not vals:
        raise ValueError("At least one alpha is required.")
    return [float(x) for x in vals]


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _selected_dataset(dataset, max_samples: int):
    if int(max_samples) <= 0 or int(max_samples) >= len(dataset):
        return dataset, list(range(len(dataset)))
    ids = list(range(int(max_samples)))
    return Subset(dataset, ids), ids


def _alpha_key(alpha: float) -> str:
    return f"a{float(alpha):+.2f}".replace("+", "p").replace("-", "m").replace(".", "_")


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


def _pair_index(active: np.ndarray, max_n: int) -> tuple[np.ndarray, np.ndarray]:
    n = min(int(max_n), len(active))
    ii, jj = np.triu_indices(n, k=1)
    keep = active[ii] & active[jj]
    return ii[keep].astype(np.int64), jj[keep].astype(np.int64)


def _residual_shape_features(delta_perp: torch.Tensor, flow_mask: torch.Tensor) -> Dict[str, np.ndarray]:
    mask = flow_mask.squeeze(-1).bool()
    token_norm = delta_perp.detach().float().square().sum(dim=-1).sqrt()
    token_norm = token_norm.masked_fill(~mask, 0.0)
    global_norm = token_norm.square().sum(dim=1).sqrt()
    max_norm = token_norm.max(dim=1).values
    sum_norm = token_norm.sum(dim=1).clamp_min(1e-8)
    top1_mass = max_norm / sum_norm
    active_count = mask.sum(dim=1).clamp_min(1).float()
    mean_norm = sum_norm / active_count
    return {
        "residual_norm": global_norm.detach().cpu().numpy(),
        "residual_top1_mass": top1_mass.detach().cpu().numpy(),
        "residual_mean_token_norm": mean_norm.detach().cpu().numpy(),
        "active_atom_count": active_count.detach().cpu().numpy(),
    }


def _edge_wide_frame(
    *,
    sample_id: int,
    direction: str,
    reaction_class: int,
    src_bond: torch.Tensor,
    tgt_bond: torch.Tensor,
    src_element: torch.Tensor,
    tgt_element: torch.Tensor,
    active: np.ndarray,
    alpha_scores: Dict[float, np.ndarray],
) -> pd.DataFrame:
    keys = _direction_keys(direction)
    src = _sym_int_matrix(src_bond)
    tgt = _sym_int_matrix(tgt_bond)
    anchor = tgt if keys["anchor_which"] == "tgt" else src
    target = src if keys["target_which"] == "src" else tgt
    max_n = min(src.shape[0], tgt.shape[0], next(iter(alpha_scores.values())).shape[0])
    ii, jj = _pair_index(active, max_n)
    if ii.size == 0:
        return pd.DataFrame()

    anchor_v = anchor[ii, jj].astype(np.int16)
    target_v = target[ii, jj].astype(np.int16)
    src_v = src[ii, jj].astype(np.int16)
    tgt_v = tgt[ii, jj].astype(np.int16)
    dec_formed = (anchor_v == 0) & (target_v > 0)
    dec_broken = (anchor_v > 0) & (target_v == 0)
    dec_changed = (anchor_v > 0) & (target_v > 0) & (anchor_v != target_v)
    dec_edit = dec_formed | dec_broken | dec_changed
    dec_conserved = (anchor_v > 0) & (anchor_v == target_v)

    center_atom = np.zeros_like(active, dtype=bool)
    for a, b in zip(ii[dec_edit].tolist(), jj[dec_edit].tolist()):
        center_atom[a] = True
        center_atom[b] = True
    center_edge = dec_edit | center_atom[ii] | center_atom[jj]

    out = pd.DataFrame(
        {
            "sample_id": int(sample_id),
            "direction": direction,
            "reaction_class": int(reaction_class),
            "edge_i": ii,
            "edge_j": jj,
            "edge_key": [f"{int(i)}-{int(j)}" for i, j in zip(ii.tolist(), jj.tolist())],
            "src_bond": src_v,
            "tgt_bond": tgt_v,
            "decoder_anchor_bond": anchor_v,
            "decoder_target_bond": target_v,
            "decoder_formed_edge": dec_formed.astype(np.int8),
            "decoder_broken_edge": dec_broken.astype(np.int8),
            "decoder_changed_order_edge": dec_changed.astype(np.int8),
            "decoder_edit_edge": dec_edit.astype(np.int8),
            "decoder_conserved_edge": dec_conserved.astype(np.int8),
            "non_edit_active_pair": (~dec_edit).astype(np.int8),
            "center_edge": center_edge.astype(np.int8),
        }
    )
    for alpha in ALPHAS:
        key = _alpha_key(alpha)
        score = alpha_scores[float(alpha)][ii, jj].astype(np.float32)
        out[f"score_{key}"] = score
        out[f"pred_{key}"] = np.clip(np.rint(score), 0, 4).astype(np.int8)

    score0 = out[f"score_{_alpha_key(0.0)}"].to_numpy(dtype=np.float32)
    pred0 = out[f"pred_{_alpha_key(0.0)}"].to_numpy(dtype=np.int8)
    edit_mag0 = np.abs(score0 - anchor_v.astype(np.float32))
    out["competing_edge_alpha0"] = ((~dec_edit) & ((pred0 != anchor_v) | (edit_mag0 >= 0.5))).astype(np.int8)
    return out


@torch.no_grad()
def collect_dosage(
    *,
    model: torch.nn.Module,
    dataset,
    selected_ids: Sequence[int],
    device: torch.device,
    batch_size: int,
    s0_source: str,
) -> Dict[str, pd.DataFrame]:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    sample_rows: List[Dict[str, Any]] = []
    edge_parts: List[pd.DataFrame] = []
    meta_rows: List[Dict[str, Any]] = []
    offset = 0

    for batch_cpu_raw in loader:
        batch_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch_cpu_raw.items()}
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch, direction="retro", s0_source=s0_source)
        batch_n = int(batch_cpu["rxn_type"].shape[0])
        sample_ids = [int(selected_ids[offset + j]) for j in range(batch_n)]

        shape = _residual_shape_features(state["delta_perp_bld"], state["flow_mask_bld"])
        alpha_outs: Dict[float, Dict[str, torch.Tensor]] = {}
        for alpha in ALPHAS:
            endpoint = state["s0_bld"] + state["delta_parallel_bld"] + float(alpha) * state["delta_perp_bld"]
            alpha_outs[float(alpha)] = _decode_endpoint_state_with_scores(state, endpoint)

        active_batch = state["flow_mask_bld"].squeeze(-1).detach().cpu().numpy().astype(bool)
        score_batch = {
            float(alpha): alpha_outs[float(alpha)]["bond_score"].detach().cpu().numpy().astype(np.float32)
            for alpha in ALPHAS
        }

        for j, sample_id in enumerate(sample_ids):
            single_batch = _single_sample_batch(batch_cpu, j)
            for alpha in ALPHAS:
                sample_out = {k: v[j : j + 1] for k, v in alpha_outs[float(alpha)].items()}
                eval_row = _eval_sample(batch_cpu=single_batch, sample_out=sample_out, direction="retro")
                row = _sample_proxy_row(
                    batch_cpu=single_batch,
                    sample_out=sample_out,
                    direction="retro",
                    eval_row=eval_row,
                    stage_name="dosage",
                    sample_id=sample_id,
                )
                row["alpha"] = float(alpha)
                row["s0_source"] = str(s0_source)
                sample_rows.append(row)

            active = _active_atoms(
                batch_cpu["src_element"][j],
                batch_cpu["tgt_element"][j],
                active_batch[j],
            )
            alpha_scores = {float(alpha): _sym_score_matrix(score_batch[float(alpha)][j]) for alpha in ALPHAS}
            edge_df = _edge_wide_frame(
                sample_id=sample_id,
                direction="retro",
                reaction_class=int(batch_cpu["rxn_type"][j].item()),
                src_bond=batch_cpu["src_bond"][j],
                tgt_bond=batch_cpu["tgt_bond"][j],
                src_element=batch_cpu["src_element"][j],
                tgt_element=batch_cpu["tgt_element"][j],
                active=active,
                alpha_scores=alpha_scores,
            )
            edge_df["s0_source"] = str(s0_source)
            edge_parts.append(edge_df)
            edit_count = int(edge_df["decoder_edit_edge"].sum()) if not edge_df.empty else 0
            meta_rows.append(
                {
                    "sample_id": sample_id,
                    "direction": "retro",
                    "s0_source": str(s0_source),
                    "reaction_class": int(batch_cpu["rxn_type"][j].item()),
                    "bond_edit_count": edit_count,
                    "bond_edit_count_bucket": _bucket(edit_count),
                    "active_atom_count": int(active.sum()),
                    "residual_norm": float(shape["residual_norm"][j]),
                    "residual_top1_mass": float(shape["residual_top1_mass"][j]),
                    "residual_mean_token_norm": float(shape["residual_mean_token_norm"][j]),
                }
            )
        offset += batch_n
        print(f"processed {offset}/{len(selected_ids)} dosage samples", flush=True)

    sample_df = pd.DataFrame(sample_rows)
    meta_df = pd.DataFrame(meta_rows)
    edge_df = pd.concat(edge_parts, ignore_index=True) if edge_parts else pd.DataFrame()
    if not meta_df.empty:
        norm_med = float(meta_df["residual_norm"].median())
        loc_med = float(meta_df["residual_top1_mass"].median())
        meta_df["residual_norm_group"] = np.where(meta_df["residual_norm"] >= norm_med, "high_residual_norm", "low_residual_norm")
        meta_df["residual_localization_group"] = np.where(meta_df["residual_top1_mass"] >= loc_med, "localized_residual", "diffuse_residual")
    return {"sample": sample_df, "edge": edge_df, "metadata": meta_df}


def aggregate_global(sample_df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "official_correct",
        "invalid_output",
        "source_equal_output",
        "zero_edit_output",
        "edit_count_match",
        "edit_pair_f1",
        "formed_f1",
        "broken_f1",
        "center_atom_f1",
    ]
    out = sample_df.groupby("alpha", as_index=False).agg(num_samples=("sample_id", "nunique"), **{c: (c, "mean") for c in cols})
    out = out.rename(
        columns={
            "official_correct": "official_accuracy",
            "invalid_output": "invalid_rate",
            "source_equal_output": "source_equal_rate",
            "zero_edit_output": "zero_edit_rate",
            "edit_count_match": "edit_count_match_rate",
        }
    )
    return out.sort_values("alpha").reset_index(drop=True)


def _safe_spearman(x: Sequence[float], y: Sequence[float]) -> float:
    xs = pd.Series(np.asarray(x, dtype=np.float64)).rank(method="average").to_numpy()
    ys = pd.Series(np.asarray(y, dtype=np.float64)).rank(method="average").to_numpy()
    if np.nanstd(xs) <= 1e-12 or np.nanstd(ys) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(xs, ys)[0, 1])


def _nondecreasing(vals: Sequence[float], tol: float = 1e-8) -> bool:
    arr = np.asarray(vals, dtype=np.float64)
    return bool(np.all(np.diff(arr) >= -float(tol)))


def _alpha_subset(interval: str) -> List[float]:
    if interval == "0_to_1":
        return [a for a in ALPHAS if 0.0 <= a <= 1.0]
    if interval == "1_to_2":
        return [a for a in ALPHAS if 1.0 <= a <= 2.0]
    return list(ALPHAS)


def _pivot_sample(sample_df: pd.DataFrame, value: str) -> pd.DataFrame:
    return sample_df.pivot_table(index="sample_id", columns="alpha", values=value, aggfunc="first")


def _sample_response_summary(sample_df: pd.DataFrame, meta_df: pd.DataFrame) -> pd.DataFrame:
    piv_edit = _pivot_sample(sample_df, "edit_pair_f1")
    piv_center = _pivot_sample(sample_df, "center_atom_f1")
    piv_formed = _pivot_sample(sample_df, "formed_f1")
    piv_off = _pivot_sample(sample_df, "official_correct")
    composite = 0.5 * piv_edit + 0.5 * piv_center
    rows: List[Dict[str, Any]] = []
    for sample_id in composite.index:
        vals = composite.loc[sample_id]
        best_alpha = float(vals.idxmax())
        y01 = [float(vals[a]) for a in _alpha_subset("0_to_1")]
        y12 = [float(vals[a]) for a in _alpha_subset("1_to_2")]
        row = {
            "sample_id": int(sample_id),
            "proxy_alpha0": float(vals[0.0]),
            "proxy_alpha1": float(vals[1.0]),
            "proxy_alpha2": float(vals[2.0]),
            "proxy_gain_0_to_1": float(vals[1.0] - vals[0.0]),
            "proxy_drop_1_to_2": float(vals[1.0] - vals[2.0]),
            "best_alpha": best_alpha,
            "best_proxy": float(vals.max()),
            "edit_f1_alpha0": float(piv_edit.loc[sample_id, 0.0]),
            "edit_f1_alpha1": float(piv_edit.loc[sample_id, 1.0]),
            "edit_f1_alpha2": float(piv_edit.loc[sample_id, 2.0]),
            "formed_f1_alpha0": float(piv_formed.loc[sample_id, 0.0]),
            "formed_f1_alpha1": float(piv_formed.loc[sample_id, 1.0]),
            "formed_f1_alpha2": float(piv_formed.loc[sample_id, 2.0]),
            "center_f1_alpha0": float(piv_center.loc[sample_id, 0.0]),
            "center_f1_alpha1": float(piv_center.loc[sample_id, 1.0]),
            "center_f1_alpha2": float(piv_center.loc[sample_id, 2.0]),
            "official_alpha1": int(piv_off.loc[sample_id, 1.0]),
            "monotonic_0_to_1": int(_nondecreasing(y01, tol=0.03)),
            "monotonic_1_to_2": int(_nondecreasing(y12, tol=0.03)),
            "spearman_proxy_0_to_1": _safe_spearman(_alpha_subset("0_to_1"), y01),
            "spearman_proxy_1_to_2": _safe_spearman(_alpha_subset("1_to_2"), y12),
            "spearman_proxy_full": _safe_spearman(ALPHAS, [float(vals[a]) for a in ALPHAS]),
        }
        row["response_type"] = _classify_response(row)
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.merge(meta_df, on=["sample_id"], how="left")


def _classify_response(row: Dict[str, Any]) -> str:
    gain01 = float(row["proxy_gain_0_to_1"])
    drop12 = float(row["proxy_drop_1_to_2"])
    best_alpha = float(row["best_alpha"])
    proxy_range = float(row["best_proxy"] - min(row["proxy_alpha0"], row["proxy_alpha1"], row["proxy_alpha2"]))
    mono01 = bool(row["monotonic_0_to_1"])
    if gain01 <= -0.05:
        return "wrong_direction"
    if proxy_range < 0.04:
        return "nonresponsive"
    if gain01 >= 0.05 and drop12 >= 0.05:
        return "overshoot"
    if gain01 >= 0.05 and mono01 and abs(drop12) < 0.05:
        return "saturating_improver"
    if gain01 >= 0.05 and mono01 and float(row["proxy_alpha2"]) >= float(row["proxy_alpha1"]) - 0.05:
        return "monotonic_improver"
    if gain01 > 0.0 and best_alpha < 1.0:
        return "overshoot"
    return "nonresponsive"


def reconstruction_score_metrics(edge_df: pd.DataFrame, sample_response: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: List[Dict[str, Any]] = []
    sample_rows: List[pd.DataFrame] = []
    group_specs = [
        ("gt_formed_edges", "decoder_formed_edge"),
        ("gt_edit_edges", "decoder_edit_edge"),
        ("competing_edges", "competing_edge_alpha0"),
        ("conserved_non_edit_edges", "decoder_conserved_edge"),
        ("non_edit_active_pairs", "non_edit_active_pair"),
    ]
    anchor = edge_df["decoder_anchor_bond"].to_numpy(dtype=np.float32)
    target = edge_df["decoder_target_bond"].to_numpy(dtype=np.float32)
    sign = np.sign(target - anchor)
    score0 = edge_df[f"score_{_alpha_key(0.0)}"].to_numpy(dtype=np.float32)
    target_error0 = np.abs(score0 - target)
    anchor_error0 = np.abs(score0 - anchor)
    dec_edit = edge_df["decoder_edit_edge"].eq(1).to_numpy()
    non_edit = ~dec_edit

    for alpha in ALPHAS:
        key = _alpha_key(alpha)
        score = edge_df[f"score_{key}"].to_numpy(dtype=np.float32)
        pred = edge_df[f"pred_{key}"].to_numpy(dtype=np.int16)
        target_error = np.abs(score - target)
        anchor_error = np.abs(score - anchor)
        target_reduction = target_error0 - target_error
        target_aligned_score = np.where(dec_edit, (score - anchor) * sign, -anchor_error)
        for group_name, col in group_specs:
            mask = edge_df[col].eq(1).to_numpy()
            n = int(mask.sum())
            if n == 0:
                continue
            if group_name == "competing_edges":
                crossing = (pred[mask] == anchor[mask]) | (anchor_error[mask] < anchor_error0[mask])
                crossing_name = "competing_edge_suppression"
                score_value = -anchor_error[mask]
            elif group_name == "gt_formed_edges":
                crossing = (pred[mask] > 0) & (target[mask] > 0)
                crossing_name = "decoder_formed_crossing"
                score_value = score[mask]
            elif group_name == "gt_edit_edges":
                crossing = pred[mask] == target[mask]
                crossing_name = "decoder_edit_crossing"
                score_value = target_aligned_score[mask]
            else:
                crossing = pred[mask] == anchor[mask]
                crossing_name = "anchor_stability"
                score_value = -anchor_error[mask]
            rows.append(
                {
                    "alpha": float(alpha),
                    "edge_group": group_name,
                    "num_edges": n,
                    "num_samples": int(edge_df.loc[mask, "sample_id"].nunique()),
                    "mean_score": float(np.nanmean(score_value)),
                    "mean_raw_bond_score": float(np.nanmean(score[mask])),
                    "mean_target_error": float(np.nanmean(target_error[mask])),
                    "target_error_reduction_from_alpha0": float(np.nanmean(target_reduction[mask])),
                    "mean_edit_magnitude": float(np.nanmean(np.abs(score[mask] - anchor[mask]))),
                    "crossing_metric": crossing_name,
                    "crossing_rate": float(np.nanmean(crossing.astype(np.float32))),
                }
            )

        gt = edge_df["decoder_edit_edge"].eq(1)
        ng = edge_df["decoder_edit_edge"].eq(0)
        formed = edge_df["decoder_formed_edge"].eq(1)
        if gt.any():
            edit_align = pd.DataFrame(
                {
                    "sample_id": edge_df.loc[gt, "sample_id"].to_numpy(),
                    "edit_target_alignment": -target_error[gt.to_numpy()],
                }
            ).groupby("sample_id", as_index=False)["edit_target_alignment"].mean()
        else:
            edit_align = pd.DataFrame(columns=["sample_id", "edit_target_alignment"])
        if ng.any():
            non_gt_mag = pd.DataFrame(
                {
                    "sample_id": edge_df.loc[ng, "sample_id"].to_numpy(),
                    "top_non_gt_edit_magnitude": anchor_error[ng.to_numpy()],
                }
            ).groupby("sample_id", as_index=False)["top_non_gt_edit_magnitude"].max()
        else:
            non_gt_mag = pd.DataFrame(columns=["sample_id", "top_non_gt_edit_magnitude"])
        if formed.any():
            formed_score = pd.DataFrame(
                {
                    "sample_id": edge_df.loc[formed, "sample_id"].to_numpy(),
                    "formed_edge_score_mean": score[formed.to_numpy()],
                }
            ).groupby("sample_id", as_index=False)["formed_edge_score_mean"].mean()
        else:
            formed_score = pd.DataFrame(columns=["sample_id", "formed_edge_score_mean"])
        smp = edit_align.merge(non_gt_mag, on="sample_id", how="outer").merge(formed_score, on="sample_id", how="outer")
        smp["alpha"] = float(alpha)
        smp["edit_edge_margin"] = smp["edit_target_alignment"] - smp["top_non_gt_edit_magnitude"]
        sample_rows.append(smp)

    score_df = pd.DataFrame(rows)
    sample_score = pd.concat(sample_rows, ignore_index=True) if sample_rows else pd.DataFrame()
    if not sample_score.empty:
        sample_score = sample_score.merge(
            sample_response[["sample_id", "reaction_class", "bond_edit_count_bucket", "response_type", "official_alpha1"]],
            on="sample_id",
            how="left",
        )
    return score_df, sample_score


def monotonicity_metrics(sample_df: pd.DataFrame, edge_df: pd.DataFrame, sample_response: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for interval in ("0_to_1", "1_to_2", "full"):
        alphas = _alpha_subset(interval)
        for metric in ("official_correct", "edit_pair_f1", "formed_f1", "center_atom_f1"):
            piv = _pivot_sample(sample_df, metric)
            cors = [_safe_spearman(alphas, [float(piv.loc[sid, a]) for a in alphas]) for sid in piv.index]
            rows.append(
                {
                    "scope": "sample",
                    "interval": interval,
                    "metric": metric,
                    "num_units": int(len(piv)),
                    "mean_spearman": float(np.nanmean(cors)),
                    "median_spearman": float(np.nanmedian(cors)),
                    "positive_spearman_fraction": float(np.nanmean(np.asarray(cors, dtype=np.float64) > 0)),
                    "monotonic_non_decreasing_fraction": float(
                        np.mean([_nondecreasing([float(piv.loc[sid, a]) for a in alphas], tol=0.03) for sid in piv.index])
                    ),
                }
            )

    target = edge_df["decoder_target_bond"].to_numpy(dtype=np.float32)
    anchor = edge_df["decoder_anchor_bond"].to_numpy(dtype=np.float32)
    sign = np.sign(target - anchor)
    for edge_label, mask_col, score_name in [
        ("gt_edit_edges", "decoder_edit_edge", "target_aligned_score"),
        ("gt_formed_edges", "decoder_formed_edge", "raw_formed_score"),
    ]:
        sub = edge_df[edge_df[mask_col].eq(1)].copy()
        if sub.empty:
            continue
        sub_target = sub["decoder_target_bond"].to_numpy(dtype=np.float32)
        sub_anchor = sub["decoder_anchor_bond"].to_numpy(dtype=np.float32)
        sub_sign = np.sign(sub_target - sub_anchor)
        for interval in ("0_to_1", "1_to_2", "full"):
            alphas = _alpha_subset(interval)
            mat = []
            for alpha in alphas:
                score = sub[f"score_{_alpha_key(alpha)}"].to_numpy(dtype=np.float32)
                vals = score if edge_label == "gt_formed_edges" else (score - sub_anchor) * sub_sign
                mat.append(vals)
            arr = np.vstack(mat).T
            cors = [_safe_spearman(alphas, row) for row in arr]
            rows.append(
                {
                    "scope": "edge",
                    "interval": interval,
                    "metric": f"{edge_label}_{score_name}",
                    "num_units": int(arr.shape[0]),
                    "mean_spearman": float(np.nanmean(cors)),
                    "median_spearman": float(np.nanmedian(cors)),
                    "positive_spearman_fraction": float(np.nanmean(np.asarray(cors, dtype=np.float64) > 0)),
                    "monotonic_non_decreasing_fraction": float(np.mean(np.all(np.diff(arr, axis=1) >= -1e-6, axis=1))),
                }
            )

    dist = sample_response["best_alpha"].value_counts().sort_index()
    for alpha, count in dist.items():
        rows.append(
            {
                "scope": "best_alpha",
                "interval": "full",
                "metric": f"best_alpha_{alpha}",
                "num_units": int(count),
                "mean_spearman": float("nan"),
                "median_spearman": float("nan"),
                "positive_spearman_fraction": float("nan"),
                "monotonic_non_decreasing_fraction": float(count / max(1, len(sample_response))),
            }
        )
    return pd.DataFrame(rows)


def best_alpha_distribution(sample_response: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = max(1, len(sample_response))
    for alpha, count in sample_response["best_alpha"].value_counts().sort_index().items():
        rows.append({"best_alpha": float(alpha), "num_samples": int(count), "fraction": float(count / n)})
    out = pd.DataFrame(rows)
    out["region"] = np.where(out["best_alpha"] < 1.0, "best_alpha_lt_1", np.where(out["best_alpha"] > 1.0, "best_alpha_gt_1", "best_alpha_eq_1"))
    return out


def response_type_metrics(sample_response: pd.DataFrame) -> pd.DataFrame:
    rows: List[pd.DataFrame] = []
    for group_type in ("all", "reaction_class", "bond_edit_count_bucket"):
        if group_type == "all":
            df = sample_response.assign(group_value="all")
        else:
            df = sample_response.rename(columns={group_type: "group_value"})
        agg = (
            df.groupby(["group_value", "response_type"], as_index=False)
            .agg(num_samples=("sample_id", "nunique"), mean_gain_0_to_1=("proxy_gain_0_to_1", "mean"), mean_drop_1_to_2=("proxy_drop_1_to_2", "mean"))
        )
        total = agg.groupby("group_value")["num_samples"].transform("sum").replace(0, np.nan)
        agg["fraction"] = agg["num_samples"] / total
        agg["group_type"] = group_type
        rows.append(agg)
    return pd.concat(rows, ignore_index=True)


def grouped_metrics(sample_df: pd.DataFrame, sample_response: pd.DataFrame, sample_score: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    joined = sample_df.merge(
        sample_response[
            [
                "sample_id",
                "response_type",
                "best_alpha",
                "proxy_gain_0_to_1",
                "proxy_drop_1_to_2",
                "monotonic_0_to_1",
                "monotonic_1_to_2",
                "residual_norm_group",
                "residual_localization_group",
                "official_alpha1",
            ]
        ],
        on="sample_id",
        how="left",
    )
    group_defs = [("all", "all", joined)]
    for cls in sorted(joined["reaction_class"].dropna().unique().tolist()):
        group_defs.append(("reaction_class", str(int(cls)), joined[joined["reaction_class"].eq(cls)]))
    for bucket in ["0", "1", "2", "3+"]:
        group_defs.append(("bond_edit_count_bucket", bucket, joined[joined["bond_edit_count_bucket"].astype(str).eq(bucket)]))
    group_defs.append(("reaction_class_focus", "3", joined[joined["reaction_class"].eq(3)]))
    group_defs.append(("reaction_class_focus", "6", joined[joined["reaction_class"].eq(6)]))
    group_defs.append(("bond_edit_count_bucket_focus", "3+", joined[joined["bond_edit_count_bucket"].astype(str).eq("3+")]))
    for val, label in [(1, "correct_at_alpha1"), (0, "wrong_at_alpha1")]:
        group_defs.append(("correctness_at_alpha1", label, joined[joined["official_alpha1"].eq(val)]))
    for col in ("residual_norm_group", "residual_localization_group"):
        for val in joined[col].dropna().unique().tolist():
            group_defs.append((col, str(val), joined[joined[col].eq(val)]))

    for group_type, group_value, df in group_defs:
        if df.empty:
            continue
        per_sample = df.drop_duplicates("sample_id")
        row = {
            "group_type": group_type,
            "group_value": group_value,
            "num_samples": int(per_sample["sample_id"].nunique()),
            "best_alpha_mean": float(per_sample["best_alpha"].mean()),
            "best_alpha_median": float(per_sample["best_alpha"].median()),
            "monotonic_0_to_1_fraction": float(per_sample["monotonic_0_to_1"].mean()),
            "monotonic_1_to_2_fraction": float(per_sample["monotonic_1_to_2"].mean()),
            "overshoot_fraction": float(per_sample["response_type"].eq("overshoot").mean()),
            "nonresponsive_fraction": float(per_sample["response_type"].eq("nonresponsive").mean()),
            "wrong_direction_fraction": float(per_sample["response_type"].eq("wrong_direction").mean()),
            "proxy_gain_0_to_1": float(per_sample["proxy_gain_0_to_1"].mean()),
            "proxy_drop_1_to_2": float(per_sample["proxy_drop_1_to_2"].mean()),
        }
        for alpha in (0.0, 1.0, 2.0):
            sub = df[df["alpha"].eq(alpha)]
            row[f"official_accuracy_alpha{alpha:g}"] = float(sub["official_correct"].mean())
            row[f"edit_f1_alpha{alpha:g}"] = float(sub["edit_pair_f1"].mean())
            row[f"center_f1_alpha{alpha:g}"] = float(sub["center_atom_f1"].mean())
        if not sample_score.empty:
            ids = set(per_sample["sample_id"].astype(int).tolist())
            sc = sample_score[sample_score["sample_id"].isin(ids)]
            for alpha in (0.0, 1.0, 2.0):
                sca = sc[sc["alpha"].eq(alpha)]
                row[f"edit_margin_alpha{alpha:g}"] = float(sca["edit_edge_margin"].mean()) if not sca.empty else float("nan")
                row[f"formed_score_alpha{alpha:g}"] = float(sca["formed_edge_score_mean"].mean()) if not sca.empty else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def _plot_global(global_df: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharex=True)
    axes[0].plot(global_df["alpha"], global_df["official_accuracy"], marker="o", color="#2f6f9f")
    axes[0].set_ylabel("official accuracy")
    axes[1].plot(global_df["alpha"], global_df["edit_pair_f1"], marker="o", label="edit", color="#4f8a54")
    axes[1].plot(global_df["alpha"], global_df["formed_f1"], marker="o", label="formed", color="#b65c3a")
    axes[1].plot(global_df["alpha"], global_df["center_atom_f1"], marker="o", label="center", color="#7a5aa6")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].set_ylabel("proxy F1")
    axes[2].plot(global_df["alpha"], global_df["invalid_rate"], marker="o", label="invalid", color="#9b3b3b")
    axes[2].plot(global_df["alpha"], global_df["source_equal_rate"], marker="o", label="source-equal", color="#555555")
    axes[2].plot(global_df["alpha"], global_df["zero_edit_rate"], marker="o", label="zero-edit", color="#c28b2c")
    axes[2].legend(frameon=False, fontsize=8)
    axes[2].set_ylabel("rate")
    for ax in axes:
        ax.axvline(0.0, color="black", lw=0.8, alpha=0.4)
        ax.axvline(1.0, color="black", lw=0.8, alpha=0.4)
        ax.set_xlabel("alpha")
        ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_scores(score_df: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharex=True)
    for group, color in [("gt_edit_edges", "#4f8a54"), ("gt_formed_edges", "#b65c3a"), ("competing_edges", "#8a4f7d")]:
        sub = score_df[score_df["edge_group"].eq(group)].sort_values("alpha")
        if sub.empty:
            continue
        axes[0].plot(sub["alpha"], sub["mean_score"], marker="o", label=group, color=color)
        axes[1].plot(sub["alpha"], sub["target_error_reduction_from_alpha0"], marker="o", label=group, color=color)
        axes[2].plot(sub["alpha"], sub["crossing_rate"], marker="o", label=group, color=color)
    axes[0].set_ylabel("mean score / aligned score")
    axes[1].set_ylabel("target-error reduction vs alpha=0")
    axes[2].set_ylabel("crossing/suppression rate")
    for ax in axes:
        ax.axvline(0.0, color="black", lw=0.8, alpha=0.4)
        ax.axvline(1.0, color="black", lw=0.8, alpha=0.4)
        ax.set_xlabel("alpha")
        ax.grid(True, axis="y", alpha=0.3)
    axes[2].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _summary_global(global_df: pd.DataFrame) -> str:
    rows = []
    for r in global_df.itertuples(index=False):
        rows.append(
            [
                f"{r.alpha:g}",
                f"{r.official_accuracy:.4f}",
                f"{r.invalid_rate:.4f}",
                f"{r.source_equal_rate:.4f}",
                f"{r.zero_edit_rate:.4f}",
                f"{r.edit_count_match_rate:.4f}",
                f"{r.edit_pair_f1:.4f}",
                f"{r.formed_f1:.4f}",
                f"{r.broken_f1:.4f}",
                f"{r.center_atom_f1:.4f}",
            ]
        )
    a0 = global_df[global_df["alpha"].eq(0.0)].iloc[0]
    a1 = global_df[global_df["alpha"].eq(1.0)].iloc[0]
    a2 = global_df[global_df["alpha"].eq(2.0)].iloc[0]
    best = global_df.loc[global_df["official_accuracy"].idxmax()]
    lines = [
        "# Dosage Global Summary",
        "",
        f"- Sanity: alpha=0 official `{a0['official_accuracy']:.4f}` (expected about `{EXPECTED_ALPHA0:.4f}`); alpha=1 official `{a1['official_accuracy']:.4f}` (expected about `{EXPECTED_ALPHA1:.4f}`).",
        f"- 0->1: official `{a0['official_accuracy']:.4f} -> {a1['official_accuracy']:.4f}`, edit F1 `{a0['edit_pair_f1']:.4f} -> {a1['edit_pair_f1']:.4f}`, center F1 `{a0['center_atom_f1']:.4f} -> {a1['center_atom_f1']:.4f}`.",
        f"- 1->2: official `{a1['official_accuracy']:.4f} -> {a2['official_accuracy']:.4f}`, edit F1 `{a1['edit_pair_f1']:.4f} -> {a2['edit_pair_f1']:.4f}`, center F1 `{a1['center_atom_f1']:.4f} -> {a2['center_atom_f1']:.4f}`.",
        f"- Best official alpha in this grid: `{best['alpha']:g}` with official `{best['official_accuracy']:.4f}`.",
        "",
        markdown_table(
            ["alpha", "official", "invalid", "source_equal", "zero_edit", "edit_count", "edit_F1", "formed_F1", "broken_F1", "center_F1"],
            rows,
        ),
    ]
    return "\n".join(lines) + "\n"


def _summary_scores(score_df: pd.DataFrame) -> str:
    rows = []
    for group in ("gt_formed_edges", "gt_edit_edges", "competing_edges", "conserved_non_edit_edges"):
        for alpha in (0.0, 1.0, 2.0):
            sub = score_df[(score_df["edge_group"].eq(group)) & (score_df["alpha"].eq(alpha))]
            if sub.empty:
                continue
            r = sub.iloc[0]
            rows.append([group, f"{alpha:g}", f"{r['mean_score']:+.4f}", f"{r['target_error_reduction_from_alpha0']:+.4f}", f"{r['crossing_rate']:.4f}", int(r["num_edges"])])
    return "\n".join(
        [
            "# Dosage Reconstruction Score Summary",
            "",
            "- `score` is the continuous decoder reconstruction score, not a calibrated probability.",
            "- Crossing is only a boundary proxy under the official rounded/clamped bond-order decode rule.",
            "",
            markdown_table(["edge group", "alpha", "mean score", "target-error reduction", "crossing/suppression", "edges"], rows),
        ]
    ) + "\n"


def _summary_monotonicity(mon_df: pd.DataFrame, best_df: pd.DataFrame, sample_response: pd.DataFrame) -> str:
    key = mon_df[(mon_df["scope"].eq("sample")) & (mon_df["interval"].eq("0_to_1"))]
    rows = [
        [r.metric, f"{r.mean_spearman:.4f}", f"{r.positive_spearman_fraction:.4f}", f"{r.monotonic_non_decreasing_fraction:.4f}"]
        for r in key.itertuples(index=False)
    ]
    lt = float(best_df[best_df["region"].eq("best_alpha_lt_1")]["fraction"].sum()) if not best_df.empty else float("nan")
    eq = float(best_df[best_df["region"].eq("best_alpha_eq_1")]["fraction"].sum()) if not best_df.empty else float("nan")
    gt = float(best_df[best_df["region"].eq("best_alpha_gt_1")]["fraction"].sum()) if not best_df.empty else float("nan")
    return "\n".join(
        [
            "# Dosage Monotonicity Summary",
            "",
            markdown_table(["sample metric, alpha 0->1", "mean Spearman", "positive rho frac", "nondecreasing frac"], rows),
            "",
            f"- Best-alpha distribution by edit/center composite: `<1` `{lt:.4f}`, `=1` `{eq:.4f}`, `>1` `{gt:.4f}`.",
            f"- Mean proxy gain 0->1: `{sample_response['proxy_gain_0_to_1'].mean():+.4f}`.",
            f"- Mean proxy drop 1->2: `{sample_response['proxy_drop_1_to_2'].mean():+.4f}`.",
        ]
    ) + "\n"


def _summary_response_types(type_df: pd.DataFrame) -> str:
    global_rows = type_df[type_df["group_type"].eq("all")].sort_values("response_type")
    rows = [[r.response_type, int(r.num_samples), f"{r.fraction:.4f}", f"{r.mean_gain_0_to_1:+.4f}", f"{r.mean_drop_1_to_2:+.4f}"] for r in global_rows.itertuples(index=False)]
    return "\n".join(
        [
            "# Dosage Response Type Summary",
            "",
            "Rules use the edit/center composite proxy `0.5*edit_pair_f1 + 0.5*center_atom_f1`.",
            "",
            "- `monotonic_improver`: clear 0->1 gain, approximately nondecreasing through 0->1, and no meaningful degradation after 1.",
            "- `saturating_improver`: clear 0->1 gain, approximately nondecreasing through 0->1, and alpha 2 stays within a small tolerance of alpha 1.",
            "- `overshoot`: clear 0->1 gain followed by a meaningful 1->2 drop, or best proxy before alpha 1 after an initial gain.",
            "- `nonresponsive`: proxy range is small or no rule above applies cleanly.",
            "- `wrong_direction`: alpha 0->1 decreases the proxy by at least 0.05.",
            "",
            markdown_table(["response type", "samples", "fraction", "gain 0->1", "drop 1->2"], rows),
        ]
    ) + "\n"


def _summary_grouped(grouped_df: pd.DataFrame) -> str:
    rows = []
    for _, r in grouped_df[grouped_df["group_type"].isin(["all", "reaction_class_focus", "bond_edit_count_bucket_focus", "correctness_at_alpha1", "residual_norm_group", "residual_localization_group"])].iterrows():
        rows.append(
            [
                r["group_type"],
                r["group_value"],
                int(r["num_samples"]),
                f"{r['best_alpha_median']:.2f}",
                f"{r['monotonic_0_to_1_fraction']:.4f}",
                f"{r['overshoot_fraction']:.4f}",
                f"{r['nonresponsive_fraction']:.4f}",
                f"{r['wrong_direction_fraction']:.4f}",
                f"{r['proxy_gain_0_to_1']:+.4f}",
                f"{r['proxy_drop_1_to_2']:+.4f}",
            ]
        )
    return "\n".join(
        [
            "# Dosage Grouped Summary",
            "",
            markdown_table(
                ["group", "value", "n", "median best alpha", "mono 0->1", "overshoot", "nonresponsive", "wrong-dir", "gain 0->1", "drop 1->2"],
                rows,
            ),
        ]
    ) + "\n"


def _line_plot_image(sample_score: pd.DataFrame, sample_id: int, sample_df: pd.DataFrame) -> Image.Image:
    fig, ax1 = plt.subplots(figsize=(4.4, 3.0))
    smp = sample_df[sample_df["sample_id"].eq(sample_id)].sort_values("alpha")
    ax1.plot(smp["alpha"], smp["edit_pair_f1"], marker="o", label="edit F1", color="#4f8a54")
    ax1.plot(smp["alpha"], smp["center_atom_f1"], marker="o", label="center F1", color="#7a5aa6")
    ax1.set_ylim(-0.02, 1.02)
    ax1.set_xlabel("alpha")
    ax1.set_ylabel("proxy F1")
    ax1.grid(True, axis="y", alpha=0.3)
    sc = sample_score[sample_score["sample_id"].eq(sample_id)].sort_values("alpha")
    if not sc.empty:
        ax2 = ax1.twinx()
        ax2.plot(sc["alpha"], sc["edit_edge_margin"], marker="s", label="edit margin", color="#b65c3a")
        ax2.set_ylabel("edit margin")
    ax1.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


@torch.no_grad()
def make_cards(
    *,
    model: torch.nn.Module,
    dataset_full,
    selected: pd.DataFrame,
    out_dir: Path,
    device: torch.device,
    sample_df: pd.DataFrame,
    sample_score: pd.DataFrame,
    s0_source: str,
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
        state = _extract_direction_state(model, batch, direction="retro", s0_source=s0_source)
        outs: Dict[float, Dict[str, torch.Tensor]] = {}
        for alpha in CARD_ALPHAS:
            endpoint = state["s0_bld"] + state["delta_parallel_bld"] + float(alpha) * state["delta_perp_bld"]
            outs[float(alpha)] = _decode_endpoint_state_with_scores(state, endpoint)

        active = _active_atoms(
            batch_cpu["src_element"][0],
            batch_cpu["tgt_element"][0],
            state["flow_mask_bld"].squeeze(-1).detach().cpu().numpy()[0].astype(bool),
        )
        score_alpha = {float(alpha): _sym_score_matrix(outs[float(alpha)]["bond_score"][0]) for alpha in CARD_ALPHAS}
        edge_df = _edge_wide_frame(
            sample_id=sample_id,
            direction="retro",
            reaction_class=int(batch_cpu["rxn_type"][0].item()),
            src_bond=batch_cpu["src_bond"][0],
            tgt_bond=batch_cpu["tgt_bond"][0],
            src_element=batch_cpu["src_element"][0],
            tgt_element=batch_cpu["tgt_element"][0],
            active=active,
            alpha_scores={a: score_alpha.get(a, score_alpha[CARD_ALPHAS[-1]]) for a in ALPHAS},
        )
        edit_pairs = [(int(r.edge_i), int(r.edge_j)) for r in edge_df[edge_df["decoder_edit_edge"].eq(1)].itertuples(index=False)]
        center_atoms = sorted(set([a for pair in edit_pairs for a in pair]))
        keys = _direction_keys("retro")
        source_prefix = keys["anchor_which"]
        target_prefix = keys["target_which"]
        panels = [
            _draw_mol_panel("Source/input", batch_cpu[f"{source_prefix}_element"][0], batch_cpu[f"{source_prefix}_bond"][0], batch_cpu[f"{source_prefix}_aroma"][0], batch_cpu[f"{source_prefix}_charge"][0], batch_cpu[f"{source_prefix}_mask"][0], center_atoms, edit_pairs),
            _draw_mol_panel("GT target", batch_cpu[f"{target_prefix}_element"][0], batch_cpu[f"{target_prefix}_bond"][0], batch_cpu[f"{target_prefix}_aroma"][0], batch_cpu[f"{target_prefix}_charge"][0], batch_cpu[f"{target_prefix}_mask"][0], center_atoms, edit_pairs),
        ]
        for alpha in CARD_ALPHAS:
            out = outs[float(alpha)]
            panels.append(_draw_mol_panel(f"Decode a={alpha:g}", out["element"][0], out["bond"][0], out["aroma"][0], out["charge"][0], out["export_padding_mask"][0], center_atoms, edit_pairs))
        panels.append(_line_plot_image(sample_score, sample_id, sample_df))

        W, H = 3 * 360, 3 * 330
        canvas = Image.new("RGB", (W, H), "white")
        for idx, panel in enumerate(panels):
            img = panel.resize((340, 300)) if panel.size[0] != 340 else panel
            x = (idx % 3) * 360 + 8
            y = (idx // 3) * 330 + 8
            canvas.paste(img, (x, y))
        draw = ImageDraw.Draw(canvas)
        y = 2 * 330 + 318
        draw.text((8, y), f"sample={sample_id} type={rec.response_type} class={int(batch_cpu['rxn_type'][0].item())} bucket={rec.bond_edit_count_bucket}", fill="black")
        path = fig_dir / f"dosage_card_{sample_id}_{rec.response_type}.png"
        canvas.save(path)
        rows.append(
            {
                "sample_id": sample_id,
                "response_type": str(rec.response_type),
                "reaction_class": int(batch_cpu["rxn_type"][0].item()),
                "bond_edit_count_bucket": str(rec.bond_edit_count_bucket),
                "figure_path": str(path),
                "caption": f"Dosage card for {rec.response_type}: source/GT plus alpha 0, 0.5, 1, 2 decode and edit-margin trajectory.",
            }
        )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_dir / "dosage_example_manifest.csv", index=False)
    return manifest


def _select_examples(sample_response: pd.DataFrame, max_cards: int) -> pd.DataFrame:
    rows: List[pd.DataFrame] = []
    used: set[int] = set()
    order = [
        ("monotonic_improver", "proxy_gain_0_to_1", False, 2),
        ("saturating_improver", "proxy_gain_0_to_1", False, 2),
        ("overshoot", "proxy_drop_1_to_2", False, 2),
        ("nonresponsive", "best_proxy", False, 1),
        ("wrong_direction", "proxy_gain_0_to_1", True, 2),
    ]
    for typ, sort_col, asc, take in order:
        sub = sample_response[sample_response["response_type"].eq(typ) & (~sample_response["sample_id"].isin(used))].copy()
        if sub.empty:
            continue
        sub = sub.sort_values(sort_col, ascending=asc).head(take)
        used.update(int(x) for x in sub["sample_id"].tolist())
        rows.append(sub)
    for mask in [sample_response["reaction_class"].eq(3), sample_response["reaction_class"].eq(6), sample_response["bond_edit_count_bucket"].astype(str).eq("3+")]:
        sub = sample_response[mask & (~sample_response["sample_id"].isin(used))].sort_values("proxy_gain_0_to_1", ascending=False).head(1)
        if not sub.empty:
            used.update(int(x) for x in sub["sample_id"].tolist())
            rows.append(sub)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True).head(int(max_cards))


def _visual_summary(manifest: pd.DataFrame) -> str:
    lines = ["# Dosage Visualization Summary", ""]
    if manifest.empty:
        lines.append("- No examples selected.")
    else:
        for r in manifest.itertuples(index=False):
            lines.append(f"- sample `{r.sample_id}` / `{r.response_type}` / class `{r.reaction_class}` / bucket `{r.bond_edit_count_bucket}`: `{r.figure_path}`")
    return "\n".join(lines) + "\n"


def _final_note(global_df: pd.DataFrame, score_df: pd.DataFrame, sample_response: pd.DataFrame, type_df: pd.DataFrame) -> str:
    a0 = global_df[global_df["alpha"].eq(0.0)].iloc[0]
    a1 = global_df[global_df["alpha"].eq(1.0)].iloc[0]
    a2 = global_df[global_df["alpha"].eq(2.0)].iloc[0]
    gt_edit = score_df[score_df["edge_group"].eq("gt_edit_edges")]
    sc0 = gt_edit[gt_edit["alpha"].eq(0.0)].iloc[0]
    sc1 = gt_edit[gt_edit["alpha"].eq(1.0)].iloc[0]
    sc2 = gt_edit[gt_edit["alpha"].eq(2.0)].iloc[0]
    global_types = type_df[type_df["group_type"].eq("all")].set_index("response_type")
    def frac(name: str) -> float:
        return float(global_types.loc[name, "fraction"]) if name in global_types.index else 0.0

    if (a1["official_accuracy"] > a0["official_accuracy"]) and (a2["official_accuracy"] <= a1["official_accuracy"] + 0.01):
        interpretation = "Delta z_perp acts as a calibrated local refinement displacement, not a globally amplifiable steering force."
    elif a2["official_accuracy"] > a1["official_accuracy"] + 0.01:
        interpretation = "The residual may be under-scaled on this grid and behaves more like a linear push."
    else:
        interpretation = "The residual response is nonlinear/context-dependent; endpoint S1 should be interpreted more strongly than arbitrary off-path scaling."

    return "\n".join(
        [
            "# Residual Dosage Response Final Note",
            "",
            f"1. From alpha=0 to alpha=1, the residual moves reconstruction toward GT overall: official `{a0['official_accuracy']:.4f} -> {a1['official_accuracy']:.4f}`, edit F1 `{a0['edit_pair_f1']:.4f} -> {a1['edit_pair_f1']:.4f}`, center F1 `{a0['center_atom_f1']:.4f} -> {a1['center_atom_f1']:.4f}`.",
            f"2. Beyond alpha=1, alpha=2 gives official `{a2['official_accuracy']:.4f}` and edit/center F1 `{a2['edit_pair_f1']:.4f}` / `{a2['center_atom_f1']:.4f}`. The 1->2 proxy change is `{sample_response['proxy_drop_1_to_2'].mean():+.4f}` as alpha=1 minus alpha=2.",
            f"3. The most sensitive dosage indicators are official accuracy, edit-pair F1, center-atom F1, GT edit target-error reduction, and edit-edge margin. GT edit target-error reduction changes `{sc0['target_error_reduction_from_alpha0']:+.4f} -> {sc1['target_error_reduction_from_alpha0']:+.4f} -> {sc2['target_error_reduction_from_alpha0']:+.4f}` for alpha 0/1/2.",
            f"4. Response taxonomy fractions: monotonic `{frac('monotonic_improver'):.4f}`, saturating `{frac('saturating_improver'):.4f}`, overshoot `{frac('overshoot'):.4f}`, nonresponsive `{frac('nonresponsive'):.4f}`, wrong-direction `{frac('wrong_direction'):.4f}`.",
            f"5. Interpretation: {interpretation}",
            "6. Chemistry-facing implication: the natural residual magnitude is best treated as the model-selected refinement dose for the current reaction instance. Scaling it beyond that can move the decoder off its calibrated local path, so oversized residual responses should be treated as less trustworthy model extrapolations rather than stronger chemical evidence.",
            "",
            "Caveat: this is a decoder-behavior audit on trusted original USPTO-50K H5 tensors. It should not be over-read as a direct claim about true chemical mechanism.",
        ]
    ) + "\n"


def main() -> None:
    global ALPHAS
    args = parse_args()
    ALPHAS = _parse_alphas(args.alphas)
    out_dir = ensure_dir(args.output_dir)
    device = torch.device(args.device)
    model, _ = load_model(args.checkpoint, device)
    dataset_full = load_h5_dataset("test", args.h5_root)
    dataset, selected_ids = _selected_dataset(dataset_full, int(args.max_samples))

    collected = collect_dosage(
        model=model,
        dataset=dataset,
        selected_ids=selected_ids,
        device=device,
        batch_size=int(args.eval_batch_size),
        s0_source=args.s0_source,
    )
    sample_df = collected["sample"]
    edge_df = collected["edge"]
    meta_df = collected["metadata"]
    sample_df.to_csv(out_dir / "dosage_path_sample_metrics.csv", index=False)
    meta_df.to_csv(out_dir / "dosage_path_metadata.csv", index=False)

    global_df = aggregate_global(sample_df)
    global_df.to_csv(out_dir / "dosage_global_metrics.csv", index=False)
    _plot_global(global_df, out_dir / "dosage_global_plot.png")
    _write_text(out_dir / "dosage_global_summary.md", _summary_global(global_df))
    _write_text(out_dir / "dosage_path_sanity.md", _summary_global(global_df))

    sample_response = _sample_response_summary(sample_df, meta_df)
    score_df, sample_score = reconstruction_score_metrics(edge_df, sample_response)
    score_df.to_csv(out_dir / "dosage_reconstruction_score_metrics.csv", index=False)
    sample_score.to_csv(out_dir / "dosage_reconstruction_sample_score_metrics.csv", index=False)
    _plot_scores(score_df, out_dir / "dosage_reconstruction_score_plot.png")
    _write_text(out_dir / "dosage_reconstruction_score_summary.md", _summary_scores(score_df))

    mon_df = monotonicity_metrics(sample_df, edge_df, sample_response)
    mon_df.to_csv(out_dir / "dosage_monotonicity_metrics.csv", index=False)
    best_df = best_alpha_distribution(sample_response)
    best_df.to_csv(out_dir / "dosage_best_alpha_distribution.csv", index=False)
    sample_response.to_csv(out_dir / "dosage_sample_response_metrics.csv", index=False)
    _write_text(out_dir / "dosage_monotonicity_summary.md", _summary_monotonicity(mon_df, best_df, sample_response))

    type_df = response_type_metrics(sample_response)
    type_df.to_csv(out_dir / "dosage_response_type_metrics.csv", index=False)
    _write_text(out_dir / "dosage_response_type_summary.md", _summary_response_types(type_df))

    grouped_df = grouped_metrics(sample_df, sample_response, sample_score)
    grouped_df.to_csv(out_dir / "dosage_grouped_metrics.csv", index=False)
    _write_text(out_dir / "dosage_grouped_summary.md", _summary_grouped(grouped_df))

    selected = _select_examples(sample_response, int(args.cards))
    manifest = make_cards(
        model=model,
        dataset_full=dataset_full,
        selected=selected,
        out_dir=out_dir,
        device=device,
        sample_df=sample_df,
        sample_score=sample_score,
        s0_source=args.s0_source,
    )
    _write_text(out_dir / "dosage_visualization_summary.md", _visual_summary(manifest))

    _write_text(out_dir / "residual_dosage_response_final_note.md", _final_note(global_df, score_df, sample_response, type_df))
    print(f"Saved residual dosage-response outputs to {out_dir}")


if __name__ == "__main__":
    main()
