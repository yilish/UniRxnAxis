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
from torch.utils.data import Subset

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
    sample_indices_from_dataset,
)
from analysis.readout.eval_parallel_vs_residual import _eval_sample, _move_batch_to_device  # noqa: E402
from analysis.readout.mechanism_card_causal_audit import _decode_endpoint_state_with_scores  # noqa: E402
from analysis.readout.node_residual_audit import _bucket  # noqa: E402
from analysis.readout.reconstruction_parallel_residual_audit import _active_atoms, _sym_int_matrix, _sym_score_matrix  # noqa: E402
from analysis.readout.selective_ablation import _extract_direction_state  # noqa: E402


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_decoder_gradient_residual_alignment"
TOPK_COMPETING = 5
RANDOM_NON_EDIT = 5
TOPKS = (1, 3, 5)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Decoder-gradient residual alignment audit on trusted USPTO-50K H5.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-samples", type=int, default=1024, help="Default is a representative stratified subset.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-competing", type=int, default=TOPK_COMPETING)
    parser.add_argument("--random-non-edit", type=int, default=RANDOM_NON_EDIT)
    parser.add_argument("--fd-eps", type=str, default="0.05,0.1")
    parser.add_argument(
        "--s0-source",
        choices=["adapted", "raw_anchor"],
        default="raw_anchor",
        help="S0 definition for decoder-gradient residual alignment.",
    )
    return parser.parse_args()


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _parse_eps(raw: str) -> List[float]:
    vals = [float(x.strip()) for x in str(raw).split(",") if x.strip()]
    if not vals:
        raise ValueError("At least one finite-difference epsilon is required.")
    return vals


def _single_item_batch(item: Dict[str, Any]) -> Dict[str, Any]:
    batch: Dict[str, Any] = {}
    for key, value in item.items():
        if isinstance(value, torch.Tensor):
            batch[key] = value.unsqueeze(0)
        else:
            batch[key] = [value]
    if "src_mask" not in batch:
        batch["src_mask"] = batch["src_element"].eq(0)
    if "tgt_mask" not in batch:
        batch["tgt_mask"] = batch["tgt_element"].eq(0)
    return batch


def _pair_index(active: np.ndarray, max_n: int) -> tuple[np.ndarray, np.ndarray]:
    n = min(int(max_n), len(active))
    ii, jj = np.triu_indices(n, k=1)
    keep = active[ii] & active[jj]
    return ii[keep].astype(np.int64), jj[keep].astype(np.int64)


def _safe_mean(vals: Sequence[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else float("nan")


def _safe_corr(a: Sequence[float], b: Sequence[float]) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(aa) & np.isfinite(bb)
    if ok.sum() < 3 or np.nanstd(aa[ok]) <= 1e-12 or np.nanstd(bb[ok]) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(aa[ok], bb[ok])[0, 1])


def _safe_spearman(a: Sequence[float], b: Sequence[float]) -> float:
    aa = pd.Series(np.asarray(a, dtype=np.float64)).rank(method="average").to_numpy()
    bb = pd.Series(np.asarray(b, dtype=np.float64)).rank(method="average").to_numpy()
    return _safe_corr(aa, bb)


def _flat_dot(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    aa = a if mask is None else a * mask
    bb = b if mask is None else b * mask
    return (aa * bb).sum()


def _flat_norm(a: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    aa = a if mask is None else a * mask
    return aa.square().sum().sqrt()


def _unit_direction(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    xx = x * mask
    return xx / _flat_norm(xx).clamp_min(1e-8)


def _random_unit_like(ref: torch.Tensor, mask: torch.Tensor, seed: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    noise = torch.randn(ref.shape, device=device, dtype=ref.dtype, generator=gen) * mask
    return noise / _flat_norm(noise).clamp_min(1e-8)


def _decode_bond_score_differentiable(state: Dict[str, Any], endpoint_bld: torch.Tensor) -> torch.Tensor:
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
    z_decode = z_decode.masked_fill(state["decoder_padding_mask"].transpose(0, 1).unsqueeze(-1), 0.0)
    encoder_output = base._run_decoder_transformer(
        z_decode,
        state["decoder_padding_mask"],
        rxn_class_ids=state["rxn_class_ids"],
        rxn_class_debug=None,
    )
    return base.backbone.M_decoder.bond_decoder(
        encoder_output,
        state["decode_src_bond"],
        state["decoder_padding_mask"],
        return_logits=True,
    )


def _sym_score_scalar(score: torch.Tensor, i: int, j: int) -> torch.Tensor:
    return 0.5 * (score[0, int(i), int(j)] + score[0, int(j), int(i)])


def _edge_table_for_sample(
    *,
    batch_cpu: Dict[str, Any],
    active: np.ndarray,
    smid_score: np.ndarray,
    sample_id: int,
    top_competing: int,
    random_non_edit: int,
    seed: int,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    keys = _direction_keys("retro")
    src = _sym_int_matrix(batch_cpu["src_bond"][0])
    tgt = _sym_int_matrix(batch_cpu["tgt_bond"][0])
    anchor = tgt if keys["anchor_which"] == "tgt" else src
    target = src if keys["target_which"] == "src" else tgt
    max_n = min(src.shape[0], tgt.shape[0], smid_score.shape[0])
    ii, jj = _pair_index(active, max_n)
    rows: List[Dict[str, Any]] = []

    formed_pairs: List[tuple[int, int]] = []
    broken_pairs: List[tuple[int, int]] = []
    changed_pairs: List[tuple[int, int]] = []
    non_edit: List[tuple[int, int]] = []
    for i, j in zip(ii.tolist(), jj.tolist()):
        a = int(anchor[i, j])
        t = int(target[i, j])
        if a == 0 and t > 0:
            formed_pairs.append((i, j))
        elif a > 0 and t == 0:
            broken_pairs.append((i, j))
        elif a > 0 and t > 0 and a != t:
            changed_pairs.append((i, j))
        else:
            non_edit.append((i, j))

    def add_edge(i: int, j: int, edge_group: str, rank: int) -> None:
        anchor_bond = int(anchor[i, j])
        target_bond = int(target[i, j])
        score = float(smid_score[i, j])
        raw_sign = float(np.sign(target_bond - anchor_bond))
        suppress_sign = float(-np.sign(score - anchor_bond)) if target_bond == anchor_bond and abs(score - anchor_bond) > 1e-8 else 0.0
        rows.append(
            {
                "sample_id": int(sample_id),
                "edge_i": int(i),
                "edge_j": int(j),
                "edge_key": f"{int(i)}-{int(j)}",
                "edge_group": edge_group,
                "selection_rank": int(rank),
                "anchor_bond": anchor_bond,
                "target_bond": target_bond,
                "score_smid": score,
                "score_minus_anchor_smid": float(score - anchor_bond),
                "target_direction_sign": raw_sign,
                "suppression_direction_sign": suppress_sign,
            }
        )

    rank = 0
    for group, pairs in [("gt_formed_edge", formed_pairs), ("gt_broken_edge", broken_pairs), ("gt_changed_order_edge", changed_pairs)]:
        for i, j in pairs:
            add_edge(i, j, group, rank)
            rank += 1

    gt_set = set(formed_pairs + broken_pairs + changed_pairs)
    comp_candidates = []
    for i, j in non_edit:
        mag = abs(float(smid_score[i, j]) - float(anchor[i, j]))
        comp_candidates.append((mag, i, j))
    comp_candidates.sort(reverse=True)
    used_random_exclude = set()
    for k, (_, i, j) in enumerate(comp_candidates[: int(top_competing)]):
        add_edge(i, j, "competing_non_gt_edge", k)
        used_random_exclude.add((i, j))

    rng = np.random.default_rng(int(seed) + int(sample_id) * 1009)
    random_pool = [p for p in non_edit if p not in used_random_exclude]
    if random_pool:
        take = min(int(random_non_edit), len(random_pool))
        chosen_idx = rng.choice(len(random_pool), size=take, replace=False)
        for k, idx in enumerate(np.atleast_1d(chosen_idx).tolist()):
            i, j = random_pool[int(idx)]
            add_edge(i, j, "random_non_edit_edge", k)

    center_atoms = sorted(set([a for pair in gt_set for a in pair]))
    stats = {
        "sample_id": int(sample_id),
        "formed_edges": int(len(formed_pairs)),
        "broken_edges": int(len(broken_pairs)),
        "changed_order_edges": int(len(changed_pairs)),
        "gt_edit_edges": int(len(gt_set)),
        "competing_edges_selected": int(min(int(top_competing), len(comp_candidates))),
        "random_non_edit_edges_selected": int(min(int(random_non_edit), len(random_pool))),
        "active_pairs": int(len(ii)),
        "center_atoms": ",".join(str(x) for x in center_atoms),
    }
    return pd.DataFrame(rows), stats


def _sample_correctness(
    *,
    batch_cpu: Dict[str, Any],
    state: Dict[str, Any],
) -> Dict[str, Any]:
    s1_out = _decode_endpoint_state_with_scores(state, state["s1_bld"])
    eval_row = _eval_sample(batch_cpu=batch_cpu, sample_out=s1_out, direction="retro")
    return {"official_correct": int(eval_row["official_correct"])}


def _directional_row(
    *,
    grad: torch.Tensor,
    dirs: Dict[str, torch.Tensor],
    edge_row: Dict[str, Any],
    mask: torch.Tensor,
) -> Dict[str, float]:
    grad_norm = float(_flat_norm(grad, mask).detach().cpu().item())
    target_sign = float(edge_row["target_direction_sign"])
    suppress_sign = float(edge_row["suppression_direction_sign"])
    out: Dict[str, float] = {"grad_norm": grad_norm}
    for name, direction in dirs.items():
        raw = float(_flat_dot(grad, direction, mask).detach().cpu().item())
        unit = float(_flat_dot(grad, _unit_direction(direction, mask), mask).detach().cpu().item())
        denom = float((_flat_norm(grad, mask) * _flat_norm(direction, mask)).detach().cpu().item())
        cos = float(raw / denom) if denom > 1e-12 else float("nan")
        out[f"d_{name}"] = raw
        out[f"d_{name}_unit"] = unit
        out[f"cos_grad_{name}"] = cos
        out[f"target_aligned_d_{name}"] = raw * target_sign if target_sign != 0.0 else float("nan")
        out[f"target_aligned_d_{name}_unit"] = unit * target_sign if target_sign != 0.0 else float("nan")
        out[f"suppression_aligned_d_{name}"] = raw * suppress_sign if suppress_sign != 0.0 else float("nan")
        out[f"suppression_aligned_d_{name}_unit"] = unit * suppress_sign if suppress_sign != 0.0 else float("nan")
    return out


def _edge_score_numpy(score: np.ndarray, i: int, j: int) -> float:
    return float(0.5 * (score[int(i), int(j)] + score[int(j), int(i)]))


def _scores_at_endpoints(state: Dict[str, Any], endpoints: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    with torch.no_grad():
        for name, endpoint in endpoints.items():
            score = _decode_bond_score_differentiable(state, endpoint)
            out[name] = _sym_score_matrix(score[0].detach().cpu())
    return out


def _node_localization_row(
    *,
    sample_id: int,
    sample_meta: Dict[str, Any],
    grad: torch.Tensor,
    delta_perp: torch.Tensor,
    delta_parallel: torch.Tensor,
    active: np.ndarray,
    center_atoms: Sequence[int],
) -> Dict[str, Any]:
    g = grad.detach()[0]
    p = delta_perp.detach()[0]
    q = delta_parallel.detach()[0]
    grad_norm = g.square().sum(dim=-1).sqrt().cpu().numpy()
    perp_norm = p.square().sum(dim=-1).sqrt().cpu().numpy()
    parallel_norm = q.square().sum(dim=-1).sqrt().cpu().numpy()
    active_bool = np.asarray(active, dtype=bool)
    center_bool = np.zeros_like(active_bool, dtype=bool)
    for idx in center_atoms:
        if int(idx) < len(center_bool):
            center_bool[int(idx)] = True
    center_bool &= active_bool
    total_grad = float(grad_norm[active_bool].sum())
    center_grad = float(grad_norm[center_bool].sum())
    row: Dict[str, Any] = {
        "sample_id": int(sample_id),
        **sample_meta,
        "active_atom_count": int(active_bool.sum()),
        "center_atom_count": int(center_bool.sum()),
        "gradient_mass_on_center": float(center_grad / total_grad) if total_grad > 1e-12 else float("nan"),
        "grad_residual_norm_spearman": _safe_spearman(grad_norm[active_bool], perp_norm[active_bool]),
        "grad_parallel_norm_spearman": _safe_spearman(grad_norm[active_bool], parallel_norm[active_bool]),
    }

    def top_idx(vals: np.ndarray, k: int) -> np.ndarray:
        idx = np.where(active_bool)[0]
        if idx.size == 0:
            return np.asarray([], dtype=np.int64)
        order = idx[np.argsort(vals[idx])[::-1]]
        return order[: min(int(k), len(order))]

    for k in TOPKS:
        tg = top_idx(grad_norm, k)
        tp = top_idx(perp_norm, k)
        row[f"top{k}_grad_hit_center"] = float(np.any(center_bool[tg])) if tg.size else float("nan")
        row[f"top{k}_residual_hit_center"] = float(np.any(center_bool[tp])) if tp.size else float("nan")
        row[f"top{k}_grad_residual_overlap"] = float(len(set(tg.tolist()) & set(tp.tolist())) / max(1, min(k, len(tg), len(tp))))

    token_dot = (g * p).sum(dim=-1).cpu().numpy()
    token_denom = (g.square().sum(dim=-1).sqrt() * p.square().sum(dim=-1).sqrt()).cpu().numpy()
    token_cos = np.divide(token_dot, token_denom, out=np.full_like(token_dot, np.nan, dtype=np.float64), where=token_denom > 1e-12)
    row["grad_perp_token_cos_center_mean"] = _safe_mean(token_cos[center_bool])
    row["grad_perp_token_cos_noncenter_mean"] = _safe_mean(token_cos[active_bool & (~center_bool)])
    return row


def collect_gradient_audit(
    *,
    model: torch.nn.Module,
    dataset_full,
    selected_ids: Sequence[int],
    device: torch.device,
    seed: int,
    top_competing: int,
    random_non_edit: int,
    eps_values: Sequence[float],
    s0_source: str,
) -> Dict[str, pd.DataFrame]:
    derivative_rows: List[Dict[str, Any]] = []
    alignment_rows: List[Dict[str, Any]] = []
    fd_rows: List[Dict[str, Any]] = []
    edge_selection_parts: List[pd.DataFrame] = []
    edge_selection_stats: List[Dict[str, Any]] = []
    node_rows: List[Dict[str, Any]] = []
    meta_rows: List[Dict[str, Any]] = []
    tensor_meta: List[Dict[str, Any]] = []

    for pos, sample_id in enumerate(selected_ids):
        item = dataset_full[int(sample_id)]
        batch_cpu = _single_item_batch(item)
        batch = _move_batch_to_device(batch_cpu, device)
        state = _extract_direction_state(model, batch, direction="retro", s0_source=s0_source)
        smid_base = (state["s0_bld"] + state["delta_parallel_bld"]).detach()
        smid = smid_base.clone().requires_grad_(True)
        bond_score = _decode_bond_score_differentiable(state, smid)
        if pos == 0:
            tensor_meta.append(
                {
                    "state": "Smid",
                    "tensor_name": "endpoint_latent_H",
                    "shape": "x".join(str(int(x)) for x in smid.shape),
                    "dtype": str(smid.dtype),
                    "requires_grad": bool(smid.requires_grad),
                    "meaning": "decoder-facing endpoint latent H = S0 + Delta z_parallel; gradients are d continuous bond score / dH",
                }
            )
            tensor_meta.append(
                {
                    "state": "Smid",
                    "tensor_name": "bond_score",
                    "shape": "x".join(str(int(x)) for x in bond_score.shape),
                    "dtype": str(bond_score.dtype),
                    "requires_grad": bool(bond_score.requires_grad),
                    "meaning": "continuous decoder bond score from bond_decoder(return_logits=True), not a calibrated probability",
                }
            )

        smid_score = _sym_score_matrix(bond_score[0].detach().cpu())
        active = _active_atoms(
            batch_cpu["src_element"][0],
            batch_cpu["tgt_element"][0],
            state["flow_mask_bld"].squeeze(-1).detach().cpu().numpy()[0].astype(bool),
        )
        edge_df, edge_stats = _edge_table_for_sample(
            batch_cpu=batch_cpu,
            active=active,
            smid_score=smid_score,
            sample_id=int(sample_id),
            top_competing=top_competing,
            random_non_edit=random_non_edit,
            seed=seed,
        )
        edge_df["s0_source"] = str(s0_source)
        edge_selection_parts.append(edge_df)
        edge_selection_stats.append({**edge_stats, "s0_source": str(s0_source)})

        edit_count = int(edge_stats["gt_edit_edges"])
        sample_correct = _sample_correctness(batch_cpu=batch_cpu, state=state)
        sample_meta = {
            "reaction_class": int(batch_cpu["rxn_type"][0].item()),
            "bond_edit_count": edit_count,
            "bond_edit_count_bucket": _bucket(edit_count),
            "official_correct": int(sample_correct["official_correct"]),
            "correctness_group": "correct" if int(sample_correct["official_correct"]) else "wrong",
        }
        meta_rows.append({"sample_id": int(sample_id), "s0_source": str(s0_source), **sample_meta})

        flow_mask = state["flow_mask_bld"].detach()
        delta_perp = state["delta_perp_bld"].detach() * flow_mask
        delta_parallel = state["delta_parallel_bld"].detach() * flow_mask
        delta_total = (state["s1_bld"] - state["s0_bld"]).detach() * flow_mask
        random_unit = _random_unit_like(delta_perp, flow_mask, seed=int(seed) + int(sample_id) * 313, device=device)
        random_norm_matched = random_unit * _flat_norm(delta_perp, flow_mask).clamp_min(1e-8)
        dirs = {
            "perp": delta_perp,
            "parallel": delta_parallel,
            "total": delta_total,
            "random": random_norm_matched,
        }

        endpoints: Dict[str, torch.Tensor] = {"smid": smid_base}
        for eps in eps_values:
            for name, direction in [("perp", delta_perp), ("parallel", delta_parallel), ("random", random_norm_matched)]:
                endpoints[f"{name}_eps{eps:g}"] = smid_base + float(eps) * _unit_direction(direction, flow_mask)
        fd_scores = _scores_at_endpoints(state, endpoints)

        selected_records = edge_df.to_dict(orient="records")
        gt_score_terms: List[torch.Tensor] = []
        center_atoms: set[int] = set()
        for rec in selected_records:
            i, j = int(rec["edge_i"]), int(rec["edge_j"])
            score_scalar = _sym_score_scalar(bond_score, i, j)
            grad = torch.autograd.grad(score_scalar, smid, retain_graph=True, create_graph=False)[0]
            dvals = _directional_row(grad=grad, dirs=dirs, edge_row=rec, mask=flow_mask)
            base = {
                **rec,
                **sample_meta,
                "s0_source": str(s0_source),
                "selected_edge_family": "gt_edit_edge" if str(rec["edge_group"]).startswith("gt_") else str(rec["edge_group"]),
            }
            derivative_rows.append({**base, **{k: v for k, v in dvals.items() if not k.startswith("cos_grad_")}})
            alignment_rows.append({**base, **{k: v for k, v in dvals.items() if k.startswith("cos_grad_") or k == "grad_norm"}})

            for eps in eps_values:
                for name in ("perp", "parallel", "random"):
                    pert = _edge_score_numpy(fd_scores[f"{name}_eps{eps:g}"], i, j)
                    base_score = _edge_score_numpy(fd_scores["smid"], i, j)
                    fd = pert - base_score
                    target_sign = float(rec["target_direction_sign"])
                    suppress_sign = float(rec["suppression_direction_sign"])
                    fd_rows.append(
                        {
                            **base,
                            "epsilon": float(eps),
                            "direction": name,
                            "score_smid_fd_base": base_score,
                            "finite_difference_score_delta": float(fd),
                            "finite_difference_delta_over_eps": float(fd / float(eps)),
                            "gradient_unit_directional_derivative": float(dvals[f"d_{name}_unit"]),
                            "target_aligned_fd_delta_over_eps": float(fd / float(eps) * target_sign) if target_sign != 0.0 else float("nan"),
                            "target_aligned_gradient_unit_derivative": float(dvals[f"target_aligned_d_{name}_unit"]) if target_sign != 0.0 else float("nan"),
                            "suppression_aligned_fd_delta_over_eps": float(fd / float(eps) * suppress_sign) if suppress_sign != 0.0 else float("nan"),
                            "suppression_aligned_gradient_unit_derivative": float(dvals[f"suppression_aligned_d_{name}_unit"]) if suppress_sign != 0.0 else float("nan"),
                        }
                    )

            if str(rec["edge_group"]).startswith("gt_"):
                sign = float(rec["target_direction_sign"])
                if sign != 0.0:
                    gt_score_terms.append(score_scalar * sign)
                    center_atoms.add(i)
                    center_atoms.add(j)

        if gt_score_terms:
            score_sum = torch.stack(gt_score_terms).sum()
            grad_sum = torch.autograd.grad(score_sum, smid, retain_graph=False, create_graph=False)[0]
            node_row = _node_localization_row(
                    sample_id=int(sample_id),
                    sample_meta=sample_meta,
                    grad=grad_sum,
                    delta_perp=delta_perp,
                    delta_parallel=delta_parallel,
                    active=active,
                    center_atoms=sorted(center_atoms),
                )
            node_row["s0_source"] = str(s0_source)
            node_rows.append(node_row)

        print(f"processed gradient sample {pos + 1}/{len(selected_ids)} id={sample_id}", flush=True)

    return {
        "derivative": pd.DataFrame(derivative_rows),
        "alignment": pd.DataFrame(alignment_rows),
        "finite_difference": pd.DataFrame(fd_rows),
        "edge_selection": pd.concat(edge_selection_parts, ignore_index=True) if edge_selection_parts else pd.DataFrame(),
        "edge_selection_stats": pd.DataFrame(edge_selection_stats),
        "node": pd.DataFrame(node_rows),
        "sample_meta": pd.DataFrame(meta_rows),
        "score_metadata": pd.DataFrame(tensor_meta),
    }


def _aggregate_edge_selection(stats: pd.DataFrame) -> pd.DataFrame:
    cols = ["formed_edges", "broken_edges", "changed_order_edges", "gt_edit_edges", "competing_edges_selected", "random_non_edit_edges_selected", "active_pairs"]
    return pd.DataFrame(
        [
            {
                "num_samples": int(len(stats)),
                **{f"{c}_mean": float(stats[c].mean()) for c in cols if c in stats},
                **{f"{c}_sum": int(stats[c].sum()) for c in cols if c in stats},
            }
        ]
    )


def _plot_directional(deriv: pd.DataFrame, path: Path) -> None:
    if deriv.empty:
        return
    rows = []
    for family, df in deriv.groupby("selected_edge_family"):
        if family == "gt_edit_edge":
            metric = "target_aligned_d_perp_unit"
            vals = {
                "perp": df["target_aligned_d_perp_unit"].mean(),
                "parallel": df["target_aligned_d_parallel_unit"].mean(),
                "random": df["target_aligned_d_random_unit"].mean(),
            }
        elif family == "competing_non_gt_edge":
            vals = {
                "perp": df["suppression_aligned_d_perp_unit"].mean(),
                "parallel": df["suppression_aligned_d_parallel_unit"].mean(),
                "random": df["suppression_aligned_d_random_unit"].mean(),
            }
        else:
            vals = {
                "perp": df["d_perp_unit"].mean(),
                "parallel": df["d_parallel_unit"].mean(),
                "random": df["d_random_unit"].mean(),
            }
        rows.append((family, vals))
    labels = [r[0] for r in rows]
    x = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 4))
    for k, name in enumerate(["perp", "parallel", "random"]):
        ax.bar(x + (k - 1) * width, [r[1][name] for r in rows], width=width, label=name)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("unit directional derivative")
    ax.set_title("Smid decoder-gradient directional derivative")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_correct_wrong(align: pd.DataFrame, path: Path) -> None:
    if align.empty:
        return
    sub = align[align["selected_edge_family"].eq("gt_edit_edge")].copy()
    if sub.empty:
        return
    agg = sub.groupby(["correctness_group"], as_index=False).agg(
        cos_perp=("cos_grad_perp", "mean"),
        cos_parallel=("cos_grad_parallel", "mean"),
        cos_random=("cos_grad_random", "mean"),
    )
    x = np.arange(len(agg))
    width = 0.25
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, col in enumerate(["cos_perp", "cos_parallel", "cos_random"]):
        ax.bar(x + (k - 1) * width, agg[col], width=width, label=col.replace("cos_", ""))
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(agg["correctness_group"])
    ax.set_ylabel("mean cosine")
    ax.set_title("GT edit-edge gradient alignment")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_node(node: pd.DataFrame, path: Path) -> None:
    if node.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].hist(node["gradient_mass_on_center"].dropna(), bins=30, color="#4f8a54")
    axes[0].set_xlabel("gradient mass on center")
    axes[0].set_ylabel("samples")
    axes[1].hist(node["grad_residual_norm_spearman"].dropna(), bins=30, color="#2f6f9f")
    axes[1].set_xlabel("Spearman(grad norm, residual norm)")
    vals = [node[f"top{k}_grad_residual_overlap"].mean() for k in TOPKS]
    axes[2].bar([str(k) for k in TOPKS], vals, color="#b65c3a")
    axes[2].set_xlabel("top-k atoms")
    axes[2].set_ylabel("grad/residual overlap")
    for ax in axes:
        ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def grouped_gradient_metrics(deriv: pd.DataFrame, align: pd.DataFrame, node: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    if deriv.empty:
        return pd.DataFrame()

    def add_group(group_type: str, group_value: str, df: pd.DataFrame) -> None:
        if df.empty:
            return
        row: Dict[str, Any] = {
            "group_type": group_type,
            "group_value": str(group_value),
            "num_edges": int(len(df)),
            "num_samples": int(df["sample_id"].nunique()),
            "target_aligned_d_perp_unit": float(df["target_aligned_d_perp_unit"].mean()),
            "target_aligned_d_parallel_unit": float(df["target_aligned_d_parallel_unit"].mean()),
            "target_aligned_d_random_unit": float(df["target_aligned_d_random_unit"].mean()),
            "suppression_aligned_d_perp_unit": float(df["suppression_aligned_d_perp_unit"].mean()),
            "suppression_aligned_d_parallel_unit": float(df["suppression_aligned_d_parallel_unit"].mean()),
            "suppression_aligned_d_random_unit": float(df["suppression_aligned_d_random_unit"].mean()),
            "raw_d_perp_unit": float(df["d_perp_unit"].mean()),
            "raw_d_parallel_unit": float(df["d_parallel_unit"].mean()),
            "raw_d_random_unit": float(df["d_random_unit"].mean()),
        }
        if not align.empty:
            a = align.loc[df.index.intersection(align.index)] if len(df.index.intersection(align.index)) else align[
                align["sample_id"].isin(df["sample_id"]) & align["edge_key"].isin(df["edge_key"])
            ]
            row["cos_grad_perp"] = float(a["cos_grad_perp"].mean()) if not a.empty else float("nan")
            row["cos_grad_parallel"] = float(a["cos_grad_parallel"].mean()) if not a.empty else float("nan")
            row["cos_grad_random"] = float(a["cos_grad_random"].mean()) if not a.empty else float("nan")
        rows.append(row)

    add_group("all_edges", "all", deriv)
    for family, sub in deriv.groupby("selected_edge_family", dropna=False):
        add_group("selected_edge_family", str(family), sub)
    for edge_group, sub in deriv.groupby("edge_group", dropna=False):
        add_group("edge_group", str(edge_group), sub)
    for correctness, sub in deriv.groupby("correctness_group", dropna=False):
        add_group("correctness_group", str(correctness), sub)
    for cls in (3, 6):
        add_group("reaction_class_focus", str(cls), deriv[deriv["reaction_class"].eq(cls)])
    add_group("bond_edit_count_bucket_focus", "3+", deriv[deriv["bond_edit_count_bucket"].astype(str).eq("3+")])

    gt = deriv[deriv["selected_edge_family"].eq("gt_edit_edge")]
    for correctness, sub in gt.groupby("correctness_group", dropna=False):
        add_group("gt_edit_by_correctness", str(correctness), sub)
    for cls in (3, 6):
        add_group("gt_edit_reaction_class_focus", str(cls), gt[gt["reaction_class"].eq(cls)])
    add_group("gt_edit_bond_edit_count_bucket_focus", "3+", gt[gt["bond_edit_count_bucket"].astype(str).eq("3+")])

    if not node.empty:
        for group_type, col, values in [
            ("node_correctness_group", "correctness_group", sorted(node["correctness_group"].dropna().unique().tolist())),
            ("node_reaction_class_focus", "reaction_class", [3, 6]),
            ("node_bond_edit_count_bucket_focus", "bond_edit_count_bucket", ["3+"]),
        ]:
            for value in values:
                sub = node[node[col].astype(str).eq(str(value))]
                if sub.empty:
                    continue
                rows.append(
                    {
                        "group_type": group_type,
                        "group_value": str(value),
                        "num_edges": 0,
                        "num_samples": int(sub["sample_id"].nunique()),
                        "target_aligned_d_perp_unit": float("nan"),
                        "target_aligned_d_parallel_unit": float("nan"),
                        "target_aligned_d_random_unit": float("nan"),
                        "suppression_aligned_d_perp_unit": float("nan"),
                        "suppression_aligned_d_parallel_unit": float("nan"),
                        "suppression_aligned_d_random_unit": float("nan"),
                        "raw_d_perp_unit": float("nan"),
                        "raw_d_parallel_unit": float("nan"),
                        "raw_d_random_unit": float("nan"),
                        "cos_grad_perp": float("nan"),
                        "cos_grad_parallel": float("nan"),
                        "cos_grad_random": float("nan"),
                        "gradient_mass_on_center": float(sub["gradient_mass_on_center"].mean()),
                        "grad_residual_norm_spearman": float(sub["grad_residual_norm_spearman"].mean()),
                        "top3_grad_residual_overlap": float(sub["top3_grad_residual_overlap"].mean()),
                    }
                )
    return pd.DataFrame(rows)


def _grouped_summary(grouped: pd.DataFrame) -> str:
    if grouped.empty:
        return "# Gradient Grouped Summary\n\n- No grouped rows.\n"
    focus = grouped[
        grouped["group_type"].isin(
            [
                "selected_edge_family",
                "edge_group",
                "gt_edit_by_correctness",
                "gt_edit_reaction_class_focus",
                "gt_edit_bond_edit_count_bucket_focus",
                "node_correctness_group",
                "node_reaction_class_focus",
                "node_bond_edit_count_bucket_focus",
            ]
        )
    ].copy()
    rows = []
    for r in focus.itertuples(index=False):
        rows.append(
            [
                r.group_type,
                r.group_value,
                int(r.num_samples),
                int(r.num_edges),
                f"{getattr(r, 'target_aligned_d_perp_unit', float('nan')):+.4f}",
                f"{getattr(r, 'target_aligned_d_parallel_unit', float('nan')):+.4f}",
                f"{getattr(r, 'target_aligned_d_random_unit', float('nan')):+.4f}",
                f"{getattr(r, 'suppression_aligned_d_perp_unit', float('nan')):+.4f}",
                f"{getattr(r, 'cos_grad_perp', float('nan')):+.4f}",
                f"{getattr(r, 'gradient_mass_on_center', float('nan')):.4f}" if hasattr(r, "gradient_mass_on_center") else "nan",
            ]
        )
    return "\n".join(
        [
            "# Gradient Grouped Summary",
            "",
            markdown_table(
                ["group", "value", "samples", "edges", "target d_perp", "target d_parallel", "target d_random", "suppress d_perp", "cos perp", "node center mass"],
                rows,
            ),
        ]
    ) + "\n"


def _gradient_input_summary(score_meta: pd.DataFrame, sample_meta: pd.DataFrame, args: argparse.Namespace) -> str:
    rows = score_meta[["state", "tensor_name", "shape", "dtype", "requires_grad", "meaning"]].values.tolist() if not score_meta.empty else []
    return "\n".join(
        [
            "# Gradient Input Summary",
            "",
            f"- Direction: RETRO only.",
            f"- Split/source: trusted original USPTO-50K H5 test split at `{args.h5_root}`.",
            f"- Checkpoint: `{args.checkpoint}`.",
            f"- Samples analyzed: `{len(sample_meta)}` representative stratified samples.",
            "- Primary state: `Smid = S0 + Delta z_parallel`; gradient target is decoder-facing endpoint latent `H=Smid`.",
            "- Decoder score: continuous bond reconstruction score from `bond_decoder(..., return_logits=True)`, not a calibrated probability.",
            "",
            markdown_table(["state", "tensor", "shape", "dtype", "requires_grad", "meaning"], rows),
        ]
    ) + "\n"


def _edge_selection_summary(edge_stats: pd.DataFrame, agg: pd.DataFrame) -> str:
    row = agg.iloc[0].to_dict() if not agg.empty else {}
    return "\n".join(
        [
            "# Gradient Edge Selection Summary",
            "",
            "- Per sample, the script selects all decoder-facing GT edit edges, top competing non-GT edges by Smid edit magnitude, and deterministic random non-edit edges.",
            f"- Samples: `{int(row.get('num_samples', 0))}`.",
            f"- GT edit edges selected: `{int(row.get('gt_edit_edges_sum', 0))}` total, mean `{row.get('gt_edit_edges_mean', float('nan')):.2f}` per sample.",
            f"- Competing non-GT edges selected: `{int(row.get('competing_edges_selected_sum', 0))}` total.",
            f"- Random non-edit edges selected: `{int(row.get('random_non_edit_edges_selected_sum', 0))}` total.",
        ]
    ) + "\n"


def _fd_summary(fd: pd.DataFrame) -> str:
    if fd.empty:
        return "# Gradient Finite-Difference Summary\n\n- No finite-difference rows.\n"
    rows = []
    for (direction, eps), sub in fd.groupby(["direction", "epsilon"]):
        gt = sub[sub["selected_edge_family"].eq("gt_edit_edge")]
        comp = sub[sub["selected_edge_family"].eq("competing_non_gt_edge")]
        rows.append(
            [
                direction,
                f"{float(eps):g}",
                f"{_safe_corr(gt['gradient_unit_directional_derivative'], gt['finite_difference_delta_over_eps']):.4f}",
                f"{_safe_corr(gt['target_aligned_gradient_unit_derivative'], gt['target_aligned_fd_delta_over_eps']):.4f}",
                f"{_safe_corr(comp['suppression_aligned_gradient_unit_derivative'], comp['suppression_aligned_fd_delta_over_eps']):.4f}",
            ]
        )
    return "\n".join(
        [
            "# Gradient Finite-Difference Summary",
            "",
            "- Finite differences use `Smid + eps * normalized(direction)`.",
            "- Correlations compare local gradient unit directional derivative against finite-difference delta divided by epsilon.",
            "",
            markdown_table(["direction", "eps", "raw corr GT", "target-aligned corr GT", "suppression corr competitor"], rows),
        ]
    ) + "\n"


def _node_summary(node: pd.DataFrame) -> str:
    if node.empty:
        return "# Gradient Node Localization Summary\n\n- Token-level gradient rows unavailable.\n"
    rows = [
        ["gradient mass on center", f"{node['gradient_mass_on_center'].mean():.4f}", f"{node['gradient_mass_on_center'].median():.4f}"],
        ["Spearman grad_norm vs residual_norm", f"{node['grad_residual_norm_spearman'].mean():.4f}", f"{node['grad_residual_norm_spearman'].median():.4f}"],
        ["top1 grad hit center", f"{node['top1_grad_hit_center'].mean():.4f}", ""],
        ["top3 grad hit center", f"{node['top3_grad_hit_center'].mean():.4f}", ""],
        ["top5 grad hit center", f"{node['top5_grad_hit_center'].mean():.4f}", ""],
        ["top3 grad/residual overlap", f"{node['top3_grad_residual_overlap'].mean():.4f}", ""],
    ]
    return "\n".join(
        [
            "# Gradient Node Localization Summary",
            "",
            markdown_table(["metric", "mean", "median"], rows),
            "",
            "- Node-level gradient is computed for the sum of target-aligned GT edit-edge scores at Smid.",
        ]
    ) + "\n"


def _final_note(deriv: pd.DataFrame, align: pd.DataFrame, fd: pd.DataFrame, node: pd.DataFrame, sample_meta: pd.DataFrame) -> str:
    gt = deriv[deriv["selected_edge_family"].eq("gt_edit_edge")]
    formed = deriv[deriv["edge_group"].eq("gt_formed_edge")]
    broken = deriv[deriv["edge_group"].eq("gt_broken_edge")]
    comp = deriv[deriv["selected_edge_family"].eq("competing_non_gt_edge")]
    gt_align = align[align["selected_edge_family"].eq("gt_edit_edge")]
    fd_gt = fd[(fd["selected_edge_family"].eq("gt_edit_edge")) & (fd["direction"].eq("perp"))]
    fd_corr = _safe_corr(fd_gt["target_aligned_gradient_unit_derivative"], fd_gt["target_aligned_fd_delta_over_eps"]) if not fd_gt.empty else float("nan")
    node_center = float(node["gradient_mass_on_center"].mean()) if not node.empty else float("nan")
    node_spear = float(node["grad_residual_norm_spearman"].mean()) if not node.empty else float("nan")
    perp_gt = float(gt["target_aligned_d_perp_unit"].mean()) if not gt.empty else float("nan")
    par_gt = float(gt["target_aligned_d_parallel_unit"].mean()) if not gt.empty else float("nan")
    rnd_gt = float(gt["target_aligned_d_random_unit"].mean()) if not gt.empty else float("nan")
    comp_perp = float(comp["suppression_aligned_d_perp_unit"].mean()) if not comp.empty else float("nan")

    if math.isfinite(perp_gt) and math.isfinite(rnd_gt) and perp_gt > rnd_gt:
        interp = "At Smid, Delta z_perp has positive local decoder-gradient alignment for GT edit scores and is stronger than a random norm-matched direction."
    else:
        interp = "Gradient evidence is weak relative to random direction; this would favor interpreting the residual as a finite-magnitude nonlinear correction rather than an infinitesimal gradient step."

    return "\n".join(
        [
            "# Decoder Gradient Residual Alignment Final Note",
            "",
            f"- Scope: RETRO only, trusted USPTO-50K H5, `{len(sample_meta)}` representative subset samples.",
            "- Score definition: continuous decoder bond reconstruction score from `bond_decoder(..., return_logits=True)`, not a calibrated probability.",
            "",
            f"1. GT edit-edge target-aligned unit directional derivative at Smid: perp `{perp_gt:+.4f}`, parallel `{par_gt:+.4f}`, random `{rnd_gt:+.4f}`.",
            f"2. GT formed-edge perp derivative `{formed['target_aligned_d_perp_unit'].mean():+.4f}`; GT broken-edge target-aligned perp derivative `{broken['target_aligned_d_perp_unit'].mean():+.4f}`.",
            f"3. Competing non-GT edge suppression-aligned perp derivative `{comp_perp:+.4f}`.",
            f"4. Mean cosine grad/perp on GT edit edges: `{gt_align['cos_grad_perp'].mean():+.4f}`; grad/parallel `{gt_align['cos_grad_parallel'].mean():+.4f}`; grad/random `{gt_align['cos_grad_random'].mean():+.4f}`.",
            f"5. Finite-difference sanity for perp on GT edit edges: correlation between target-aligned gradient derivative and FD/eps `{fd_corr:.4f}`.",
            f"6. Node localization: mean GT-edit gradient mass on reaction-center atoms `{node_center:.4f}`; mean Spearman between node grad norm and Delta z_perp norm `{node_spear:.4f}`.",
            "",
            f"Interpretation: {interp}",
            "",
            "Caveat: this is model-internal gradient causality at the decoder-facing latent, not a wet-lab mechanism claim.",
        ]
    ) + "\n"


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    device = torch.device(args.device)
    eps_values = _parse_eps(args.fd_eps)

    model, _ = load_model(args.checkpoint, device)
    dataset_full = load_h5_dataset("test", args.h5_root)
    selected_ids = sample_indices_from_dataset(
        dataset_full,
        max_samples=int(args.max_samples),
        stratify_by_class=True,
        seed=int(args.seed),
    )
    if int(args.max_samples) <= 0:
        selected_ids = list(range(len(dataset_full)))
    # Keep Subset construction here as a guard that selected ids are valid and stable.
    _ = Subset(dataset_full, selected_ids)

    results = collect_gradient_audit(
        model=model,
        dataset_full=dataset_full,
        selected_ids=selected_ids,
        device=device,
        seed=int(args.seed),
        top_competing=int(args.top_competing),
        random_non_edit=int(args.random_non_edit),
        eps_values=eps_values,
        s0_source=args.s0_source,
    )

    derivative = results["derivative"]
    alignment = results["alignment"]
    fd = results["finite_difference"]
    edge_sel = results["edge_selection"]
    edge_stats = results["edge_selection_stats"]
    node = results["node"]
    sample_meta = results["sample_meta"]
    score_meta = results["score_metadata"]

    score_meta.to_csv(out_dir / "gradient_score_metadata.csv", index=False)
    derivative.to_csv(out_dir / "gradient_directional_derivative_metrics.csv", index=False)
    alignment.to_csv(out_dir / "gradient_alignment_metrics.csv", index=False)
    fd.to_csv(out_dir / "gradient_finite_difference_sanity.csv", index=False)
    edge_sel.to_csv(out_dir / "gradient_selected_edges.csv", index=False)
    edge_stats.to_csv(out_dir / "gradient_edge_selection_stats.csv", index=False)
    node.to_csv(out_dir / "gradient_node_localization_metrics.csv", index=False)
    sample_meta.to_csv(out_dir / "gradient_sample_metadata.csv", index=False)

    edge_agg = _aggregate_edge_selection(edge_stats)
    edge_agg.to_csv(out_dir / "gradient_edge_selection_aggregate.csv", index=False)

    _plot_directional(derivative, out_dir / "directional_derivative_barplot.png")
    _plot_correct_wrong(alignment, out_dir / "gradient_alignment_correct_wrong.png")
    _plot_node(node, out_dir / "node_gradient_residual_overlap.png")

    grouped = grouped_gradient_metrics(derivative, alignment, node)
    grouped.to_csv(out_dir / "gradient_grouped_metrics.csv", index=False)

    _write_text(out_dir / "gradient_input_summary.md", _gradient_input_summary(score_meta, sample_meta, args))
    _write_text(out_dir / "gradient_edge_selection_summary.md", _edge_selection_summary(edge_stats, edge_agg))
    _write_text(out_dir / "gradient_finite_difference_summary.md", _fd_summary(fd))
    _write_text(out_dir / "gradient_node_localization_summary.md", _node_summary(node))
    _write_text(out_dir / "gradient_grouped_summary.md", _grouped_summary(grouped))
    _write_text(out_dir / "decoder_gradient_residual_alignment_final_note.md", _final_note(derivative, alignment, fd, node, sample_meta))
    print(f"Saved decoder-gradient residual alignment outputs to {out_dir}")


if __name__ == "__main__":
    main()
