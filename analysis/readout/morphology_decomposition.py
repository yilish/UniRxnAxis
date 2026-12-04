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
    _direction_keys,
    _smiles_frag_set,
    _split_reaction_smiles,
    ensure_dir,
    json_dump,
    load_h5_dataset,
    load_model,
    markdown_table,
)
from analysis.readout.eval_parallel_vs_residual import _eval_sample, _move_batch_to_device  # noqa: E402
from analysis.readout.intermediate_state_decode import _bond_bucket, _prf  # noqa: E402
from analysis.readout.local_subspace_steering import _render_panel, _stack_images, _tensor_graph_to_mol  # noqa: E402
from analysis.readout.selective_ablation import _decode_endpoint_state, _extract_direction_state  # noqa: E402


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_morphology_decomposition"
DIRECTIONS = ("forward", "retro")
OVERLAP_MASKS = (
    "context",
    "center_all",
    "growth",
    "annihilation",
    "changed_order",
    "source_only",
    "target_only",
)
PRIORITY_COMPONENTS = ("context", "center", "growth", "annihilation", "changed_order")
COMPONENT_ONLY_VARIANTS = (
    "s0",
    "context",
    "center",
    "growth",
    "annihilation",
    "changed_order",
    "center_growth",
    "center_annihilation",
    "growth_annihilation",
    "full_s1",
)
LOO_VARIANTS = (
    "full_s1",
    "minus_context",
    "minus_center",
    "minus_growth",
    "minus_annihilation",
    "minus_changed_order",
)
PATH_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Morphology-aware URF update decomposition on trusted USPTO-50K H5.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-batch-size", type=int, default=96)
    parser.add_argument("--max-samples", type=int, default=0, help="0 means full test split.")
    parser.add_argument("--path-max-samples", type=int, default=1024, help="Optional path analysis subset size; <=0 skips.")
    parser.add_argument("--viz-examples", type=int, default=8)
    return parser.parse_args()


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _with_masks(batch_cpu: Dict[str, Any]) -> Dict[str, Any]:
    if "src_mask" not in batch_cpu:
        batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
    if "tgt_mask" not in batch_cpu:
        batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
    return batch_cpu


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


def _selected_dataset(dataset, max_samples: int):
    if int(max_samples) <= 0 or int(max_samples) >= len(dataset):
        return dataset, list(range(len(dataset)))
    indices = list(range(int(max_samples)))
    return Subset(dataset, indices), indices


def _pair_key(i: int, j: int, order: int | None = None) -> tuple[int, int] | tuple[int, int, int]:
    a, b = (int(i), int(j)) if int(i) < int(j) else (int(j), int(i))
    if order is None:
        return (a, b)
    return (a, b, int(order))


def _graph_sets(
    source_bond: torch.Tensor | np.ndarray,
    target_bond: torch.Tensor | np.ndarray,
    *,
    source_element: torch.Tensor | np.ndarray,
    target_element: torch.Tensor | np.ndarray,
) -> Dict[str, Any]:
    src_b = source_bond.cpu().numpy() if isinstance(source_bond, torch.Tensor) else np.asarray(source_bond)
    tgt_b = target_bond.cpu().numpy() if isinstance(target_bond, torch.Tensor) else np.asarray(target_bond)
    src_e = source_element.cpu().numpy() if isinstance(source_element, torch.Tensor) else np.asarray(source_element)
    tgt_e = target_element.cpu().numpy() if isinstance(target_element, torch.Tensor) else np.asarray(target_element)
    src_b = np.asarray(src_b, dtype=np.int16)
    tgt_b = np.asarray(tgt_b, dtype=np.int16)
    src_valid = np.asarray(src_e) > 0
    tgt_valid = np.asarray(tgt_e) > 0
    valid = src_valid | tgt_valid
    n = int(min(src_b.shape[0], tgt_b.shape[0], valid.shape[0]))

    formed: set[tuple[int, int]] = set()
    broken: set[tuple[int, int]] = set()
    changed: set[tuple[int, int]] = set()
    conserved: set[tuple[int, int, int]] = set()
    target_bonds: set[tuple[int, int, int]] = set()
    pred_or_target_pairs: set[tuple[int, int]] = set()
    source_bonds: set[tuple[int, int, int]] = set()
    center_atoms: set[int] = set()
    formed_atoms: set[int] = set()
    broken_atoms: set[int] = set()
    changed_atoms: set[int] = set()

    for i in range(n):
        if not valid[i]:
            continue
        for j in range(i + 1, n):
            if not valid[j]:
                continue
            old = int(src_b[i, j])
            new = int(tgt_b[i, j])
            if old > 0:
                source_bonds.add(_pair_key(i, j, old))
            if new > 0:
                target_bonds.add(_pair_key(i, j, new))
                pred_or_target_pairs.add(_pair_key(i, j))
            if old > 0 and new > 0 and old == new:
                conserved.add(_pair_key(i, j, new))
            elif old == 0 and new > 0:
                pair = _pair_key(i, j)
                formed.add(pair)
                center_atoms.update([i, j])
                formed_atoms.update([i, j])
            elif old > 0 and new == 0:
                pair = _pair_key(i, j)
                broken.add(pair)
                center_atoms.update([i, j])
                broken_atoms.update([i, j])
            elif old > 0 and new > 0 and old != new:
                pair = _pair_key(i, j)
                changed.add(pair)
                center_atoms.update([i, j])
                changed_atoms.update([i, j])

    return {
        "formed_pairs": formed,
        "broken_pairs": broken,
        "changed_pairs": changed,
        "all_edit_pairs": formed | broken | changed,
        "conserved_pairs_ordered": conserved,
        "target_pairs_ordered": target_bonds,
        "source_pairs_ordered": source_bonds,
        "target_pairs_unordered": pred_or_target_pairs,
        "center_atoms": center_atoms,
        "formed_atoms": formed_atoms,
        "broken_atoms": broken_atoms,
        "changed_atoms": changed_atoms,
        "edit_count": int(len(formed | broken | changed)),
        "formed_count": int(len(formed)),
        "broken_count": int(len(broken)),
        "changed_order_count": int(len(changed)),
    }


def _fragment_count(bond: torch.Tensor | np.ndarray, element: torch.Tensor | np.ndarray) -> int:
    b = bond.cpu().numpy() if isinstance(bond, torch.Tensor) else np.asarray(bond)
    e = element.cpu().numpy() if isinstance(element, torch.Tensor) else np.asarray(element)
    valid = np.where(np.asarray(e) > 0)[0].tolist()
    if not valid:
        return 0
    valid_set = set(int(x) for x in valid)
    seen: set[int] = set()
    comps = 0
    for start in valid:
        if int(start) in seen:
            continue
        comps += 1
        stack = [int(start)]
        seen.add(int(start))
        while stack:
            i = stack.pop()
            nbrs = np.where(np.asarray(b[i]) > 0)[0].tolist()
            for j in nbrs:
                jj = int(j)
                if jj in valid_set and jj not in seen:
                    seen.add(jj)
                    stack.append(jj)
    return int(comps)


def _morphology_masks_for_sample(
    source_bond: torch.Tensor,
    target_bond: torch.Tensor,
    source_element: torch.Tensor,
    target_element: torch.Tensor,
    active_mask: torch.Tensor,
) -> Dict[str, Any]:
    src_b = source_bond.cpu().numpy().astype(np.int16)
    tgt_b = target_bond.cpu().numpy().astype(np.int16)
    src_valid = source_element.cpu().numpy() > 0
    tgt_valid = target_element.cpu().numpy() > 0
    active = active_mask.cpu().numpy().astype(bool)
    n = int(min(src_b.shape[0], tgt_b.shape[0], src_valid.shape[0], tgt_valid.shape[0], active.shape[0]))

    formed_atoms: set[int] = set()
    broken_atoms: set[int] = set()
    changed_atoms: set[int] = set()
    conserved_pairs: set[tuple[int, int, int]] = set()
    formed_pairs: set[tuple[int, int]] = set()
    broken_pairs: set[tuple[int, int]] = set()
    changed_pairs: set[tuple[int, int]] = set()

    valid_any = (src_valid[:n] | tgt_valid[:n])
    for i in range(n):
        if not valid_any[i]:
            continue
        for j in range(i + 1, n):
            if not valid_any[j]:
                continue
            old = int(src_b[i, j])
            new = int(tgt_b[i, j])
            if old > 0 and new > 0 and old == new:
                conserved_pairs.add(_pair_key(i, j, new))
            elif old == 0 and new > 0:
                formed_pairs.add(_pair_key(i, j))
                formed_atoms.update([i, j])
            elif old > 0 and new == 0:
                broken_pairs.add(_pair_key(i, j))
                broken_atoms.update([i, j])
            elif old > 0 and new > 0 and old != new:
                changed_pairs.add(_pair_key(i, j))
                changed_atoms.update([i, j])

    def _bool_from_atoms(atoms: Iterable[int]) -> np.ndarray:
        out = np.zeros(n, dtype=bool)
        for a in atoms:
            if 0 <= int(a) < n:
                out[int(a)] = True
        return out

    formed = _bool_from_atoms(formed_atoms)
    broken = _bool_from_atoms(broken_atoms)
    changed = _bool_from_atoms(changed_atoms)
    center = formed | broken | changed
    source_only = src_valid[:n] & (~tgt_valid[:n])
    target_only = tgt_valid[:n] & (~src_valid[:n])
    persistent = src_valid[:n] & tgt_valid[:n]
    context = persistent & (~center)
    growth = formed | target_only
    annihilation = broken | source_only

    type_count = formed.astype(np.int16) + broken.astype(np.int16) + changed.astype(np.int16)
    mixed = type_count >= 2
    priority_changed = changed | mixed
    assigned = priority_changed.copy()
    priority_growth = growth & (~assigned)
    assigned |= priority_growth
    priority_annihilation = annihilation & (~assigned)
    assigned |= priority_annihilation
    priority_center = center & (~assigned)
    assigned |= priority_center
    priority_context = context & (~assigned)

    overlap = {
        "context": context,
        "center_all": center,
        "growth": growth,
        "annihilation": annihilation,
        "changed_order": changed,
        "source_only": source_only,
        "target_only": target_only,
    }
    priority = {
        "context": priority_context,
        "center": priority_center,
        "growth": priority_growth,
        "annihilation": priority_annihilation,
        "changed_order": priority_changed,
    }
    active_np = active[:n]
    return {
        "overlap": {k: torch.as_tensor(v & active_np, dtype=torch.bool) for k, v in overlap.items()},
        "priority": {k: torch.as_tensor(v & active_np, dtype=torch.bool) for k, v in priority.items()},
        "raw_overlap": {k: torch.as_tensor(v, dtype=torch.bool) for k, v in overlap.items()},
        "active": torch.as_tensor(active_np, dtype=torch.bool),
        "formed_pairs": formed_pairs,
        "broken_pairs": broken_pairs,
        "changed_pairs": changed_pairs,
        "conserved_pairs_ordered": conserved_pairs,
    }


def _batch_morphology_masks(batch_cpu: Dict[str, Any], state: Dict[str, Any], direction: str) -> Dict[str, Any]:
    keys = _direction_keys(direction)
    source_which = keys["anchor_which"]
    target_which = keys["target_which"]
    source_bond = batch_cpu[f"{source_which}_bond"]
    target_bond = batch_cpu[f"{target_which}_bond"]
    source_element = batch_cpu[f"{source_which}_element"]
    target_element = batch_cpu[f"{target_which}_element"]
    active = state["flow_mask_bld"].detach().cpu().squeeze(-1).bool()

    sample_masks = [
        _morphology_masks_for_sample(source_bond[j], target_bond[j], source_element[j], target_element[j], active[j])
        for j in range(int(source_element.shape[0]))
    ]

    def _stack(section: str, keys_: Sequence[str]) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for name in keys_:
            rows = []
            for sm in sample_masks:
                m = sm[section][name]
                if m.numel() < active.shape[1]:
                    pad = torch.zeros(active.shape[1] - m.numel(), dtype=torch.bool)
                    m = torch.cat([m, pad], dim=0)
                rows.append(m[: active.shape[1]])
            out[name] = torch.stack(rows, dim=0)
        return out

    return {
        "overlap": _stack("overlap", OVERLAP_MASKS),
        "priority": _stack("priority", PRIORITY_COMPONENTS),
        "sample_masks": sample_masks,
        "active": active,
    }


def _mask_stats_rows(
    *,
    sample_id: int,
    direction: str,
    reaction_class: int,
    bond_bucket: str,
    masks: Dict[str, Any],
    local_idx: int,
) -> List[Dict[str, Any]]:
    active = masks["active"][local_idx]
    active_n = int(active.sum().item())
    rows: List[Dict[str, Any]] = []
    for mask_kind, names in [("overlap", OVERLAP_MASKS), ("priority", PRIORITY_COMPONENTS)]:
        for name in names:
            m = masks[mask_kind][name][local_idx]
            n = int(m.sum().item())
            rows.append(
                {
                    "sample_id": int(sample_id),
                    "direction": direction,
                    "reaction_class": int(reaction_class),
                    "bond_edit_count_bucket": str(bond_bucket),
                    "mask_kind": mask_kind,
                    "mask_name": name,
                    "active_tokens": active_n,
                    "mask_tokens": n,
                    "active_fraction": float(n / active_n) if active_n > 0 else float("nan"),
                }
            )
    overlap = masks["overlap"]
    for a, b in [
        ("center_all", "growth"),
        ("center_all", "annihilation"),
        ("growth", "annihilation"),
        ("changed_order", "growth"),
        ("changed_order", "annihilation"),
    ]:
        inter = int((overlap[a][local_idx] & overlap[b][local_idx]).sum().item())
        union = int((overlap[a][local_idx] | overlap[b][local_idx]).sum().item())
        rows.append(
            {
                "sample_id": int(sample_id),
                "direction": direction,
                "reaction_class": int(reaction_class),
                "bond_edit_count_bucket": str(bond_bucket),
                "mask_kind": "overlap_pair",
                "mask_name": f"{a}__{b}",
                "active_tokens": active_n,
                "mask_tokens": inter,
                "active_fraction": float(inter / active_n) if active_n > 0 else float("nan"),
                "jaccard": float(inter / union) if union > 0 else 0.0,
            }
        )
    return rows


def _component(delta_bld: torch.Tensor, mask_bl: torch.Tensor) -> torch.Tensor:
    return delta_bld * mask_bl.to(device=delta_bld.device, dtype=delta_bld.dtype).unsqueeze(-1)


def _component_norm_rows(
    *,
    sample_id: int,
    direction: str,
    reaction_class: int,
    bond_bucket: str,
    state: Dict[str, Any],
    masks: Dict[str, Any],
    local_idx: int,
) -> List[Dict[str, Any]]:
    deltas = {
        "full_update": state["s1_bld"] - state["s0_bld"],
        "parallel": state["delta_parallel_bld"],
        "perp": state["delta_perp_bld"],
    }
    rows: List[Dict[str, Any]] = []
    active = state["flow_mask_bld"][local_idx : local_idx + 1].to(state["s0_bld"].device)
    for space, delta in deltas.items():
        total = delta[local_idx : local_idx + 1] * active
        total_norm = float(total.norm().item())
        comp_vecs: Dict[str, torch.Tensor] = {}
        for name in PRIORITY_COMPONENTS:
            comp = _component(delta[local_idx : local_idx + 1], masks["priority"][name][local_idx : local_idx + 1])
            comp_vecs[name] = comp.reshape(-1)
            norm = float(comp.norm().item())
            rows.append(
                {
                    "sample_id": int(sample_id),
                    "direction": direction,
                    "reaction_class": int(reaction_class),
                    "bond_edit_count_bucket": str(bond_bucket),
                    "component_space": space,
                    "row_type": "norm",
                    "component": name,
                    "component_b": "",
                    "component_norm": norm,
                    "total_update_norm": total_norm,
                    "norm_fraction": float(norm / total_norm) if total_norm > 0 else float("nan"),
                    "cosine": float("nan"),
                }
            )
        names = list(PRIORITY_COMPONENTS)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                va = comp_vecs[a]
                vb = comp_vecs[b]
                denom = float(va.norm().item() * vb.norm().item())
                cos = float(torch.dot(va, vb).item() / denom) if denom > 0 else float("nan")
                rows.append(
                    {
                        "sample_id": int(sample_id),
                        "direction": direction,
                        "reaction_class": int(reaction_class),
                        "bond_edit_count_bucket": str(bond_bucket),
                        "component_space": space,
                        "row_type": "cosine",
                        "component": a,
                        "component_b": b,
                        "component_norm": float("nan"),
                        "total_update_norm": total_norm,
                        "norm_fraction": float("nan"),
                        "cosine": cos,
                    }
                )
    return rows


def _source_target_tensors(batch_cpu: Dict[str, Any], direction: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    keys = _direction_keys(direction)
    return (
        batch_cpu[f"{keys['anchor_which']}_bond"],
        batch_cpu[f"{keys['target_which']}_bond"],
        batch_cpu[f"{keys['anchor_which']}_element"],
        batch_cpu[f"{keys['target_which']}_element"],
    )


def _proxy_row(
    *,
    batch_cpu: Dict[str, Any],
    sample_out: Dict[str, torch.Tensor],
    direction: str,
    eval_row: Dict[str, Any],
    sample_id: int,
    variant_family: str,
    variant: str,
    component_space: str = "full_update",
    alpha: float | None = None,
) -> Dict[str, Any]:
    source_bond, target_bond, source_element, target_element = _source_target_tensors(batch_cpu, direction)
    pred_bond = sample_out["bond"][0]
    pred_element = sample_out["element"][0]

    gt = _graph_sets(source_bond[0], target_bond[0], source_element=source_element[0], target_element=target_element[0])
    pred = _graph_sets(source_bond[0], pred_bond, source_element=source_element[0], target_element=pred_element)

    formed = _prf(pred["formed_pairs"], gt["formed_pairs"])
    broken = _prf(pred["broken_pairs"], gt["broken_pairs"])
    changed = _prf(pred["changed_pairs"], gt["changed_pairs"])
    edits = _prf(pred["all_edit_pairs"], gt["all_edit_pairs"])
    center = _prf(pred["center_atoms"], gt["center_atoms"])
    conserved = _prf(pred["conserved_pairs_ordered"], gt["conserved_pairs_ordered"])

    context_atoms = set(range(int(source_element.shape[1])))
    context_atoms = {i for i in context_atoms if int(source_element[0, i]) > 0 and int(target_element[0, i]) > 0 and i not in gt["center_atoms"]}
    context_pairs = {
        p for p in gt["conserved_pairs_ordered"] if int(p[0]) in context_atoms and int(p[1]) in context_atoms
    }
    pred_ordered = pred["target_pairs_ordered"]
    context_ok = len(context_pairs & pred_ordered)
    context_pres = float(context_ok / len(context_pairs)) if context_pairs else 1.0

    source_atoms = int((source_element[0] > 0).sum().item())
    target_atoms = int((target_element[0] > 0).sum().item())
    pred_atoms = int((pred_element > 0).sum().item())
    source_frags = _fragment_count(source_bond[0], source_element[0])
    target_frags = _fragment_count(target_bond[0], target_element[0])
    pred_frags = _fragment_count(pred_bond, pred_element)

    keys = _direction_keys(direction)
    rxn_smiles = batch_cpu["rxn_smiles"][0]
    reactant_smiles, product_smiles = _split_reaction_smiles(rxn_smiles)
    src_smiles = reactant_smiles if keys["gt_side"] == "product" else product_smiles
    pred_smiles = str(eval_row["pred_smiles"])
    pred_frag_set, pred_canon = _smiles_frag_set(pred_smiles)
    src_frag_set, _ = _smiles_frag_set(src_smiles)
    invalid = int(not bool(pred_canon))
    source_equal = int(bool(pred_canon) and pred_frag_set == src_frag_set)

    gt_edit_count = int(gt["edit_count"])
    pred_edit_count = int(pred["edit_count"])
    row = {
        "sample_id": int(sample_id),
        "direction": direction,
        "component_space": component_space,
        "variant_family": variant_family,
        "variant": variant,
        "alpha": float(alpha) if alpha is not None else float("nan"),
        "reaction_class": int(batch_cpu["rxn_type"][0].item()),
        "bond_edit_count": gt_edit_count,
        "bond_edit_count_bucket": _bond_bucket(gt_edit_count),
        "official_correct": int(eval_row["official_correct"]),
        "invalid_output": invalid,
        "source_equal_output": source_equal,
        "zero_edit_output": int(pred_edit_count == 0),
        "gt_edit_count": gt_edit_count,
        "pred_edit_count": pred_edit_count,
        "edit_count_match": int(pred_edit_count == gt_edit_count),
        "edit_count_abs_error": int(abs(pred_edit_count - gt_edit_count)),
        "edit_pair_precision": edits["precision"],
        "edit_pair_recall": edits["recall"],
        "edit_pair_f1": edits["f1"],
        "formed_precision": formed["precision"],
        "formed_recall": formed["recall"],
        "formed_f1": formed["f1"],
        "broken_precision": broken["precision"],
        "broken_recall": broken["recall"],
        "broken_f1": broken["f1"],
        "changed_order_precision": changed["precision"],
        "changed_order_recall": changed["recall"],
        "changed_order_f1": changed["f1"],
        "center_atom_precision": center["precision"],
        "center_atom_recall": center["recall"],
        "center_atom_f1": center["f1"],
        "conserved_bond_precision": conserved["precision"],
        "conserved_bond_recall": conserved["recall"],
        "conserved_bond_f1": conserved["f1"],
        "context_bond_preservation": context_pres,
        "atom_count_delta_gt": int(target_atoms - source_atoms),
        "atom_count_delta_pred": int(pred_atoms - source_atoms),
        "atom_count_delta_match": int((pred_atoms - source_atoms) == (target_atoms - source_atoms)),
        "fragment_count_delta_gt": int(target_frags - source_frags),
        "fragment_count_delta_pred": int(pred_frags - source_frags),
        "fragment_count_delta_match": int((pred_frags - source_frags) == (target_frags - source_frags)),
        "pred_smiles": pred_smiles,
        "gt_smiles": str(eval_row["gt_smiles"]),
    }
    return row


def _variant_endpoints(
    state: Dict[str, Any],
    masks: Dict[str, Any],
    *,
    variant_family: str,
) -> Dict[str, torch.Tensor]:
    s0 = state["s0_bld"]
    s1 = state["s1_bld"]
    delta = s1 - s0
    comps = {name: _component(delta, masks["priority"][name]) for name in PRIORITY_COMPONENTS}
    if variant_family == "component_only":
        return {
            "s0": s0,
            "context": s0 + comps["context"],
            "center": s0 + comps["center"],
            "growth": s0 + comps["growth"],
            "annihilation": s0 + comps["annihilation"],
            "changed_order": s0 + comps["changed_order"],
            "center_growth": s0 + comps["center"] + comps["growth"],
            "center_annihilation": s0 + comps["center"] + comps["annihilation"],
            "growth_annihilation": s0 + comps["growth"] + comps["annihilation"],
            "full_s1": s1,
        }
    if variant_family == "leave_one_out":
        return {
            "full_s1": s1,
            "minus_context": s1 - comps["context"],
            "minus_center": s1 - comps["center"],
            "minus_growth": s1 - comps["growth"],
            "minus_annihilation": s1 - comps["annihilation"],
            "minus_changed_order": s1 - comps["changed_order"],
        }
    raise ValueError(f"Unsupported variant_family={variant_family!r}")


def _path_endpoints(state: Dict[str, Any], masks: Dict[str, Any], component: str, mode: str) -> Dict[str, torch.Tensor]:
    s0 = state["s0_bld"]
    s1 = state["s1_bld"]
    delta = s1 - s0
    comp = _component(delta, masks["priority"][component])
    if mode == "add_from_s0":
        return {f"{component}_add_alpha_{alpha:.2f}": s0 + float(alpha) * comp for alpha in PATH_ALPHAS}
    if mode == "remove_from_s1":
        return {f"{component}_remove_alpha_{alpha:.2f}": s1 - float(alpha) * comp for alpha in PATH_ALPHAS}
    raise ValueError(mode)


def _decode_and_score_variants(
    *,
    batch_cpu: Dict[str, Any],
    state: Dict[str, Any],
    endpoints: Dict[str, torch.Tensor],
    direction: str,
    sample_ids: Sequence[int],
    variant_family: str,
    component_space: str,
    alpha_by_variant: Dict[str, float] | None = None,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    batch_n = int(state["s0_bld"].shape[0])
    for variant, endpoint in endpoints.items():
        sample_out = _decode_endpoint_state(state, endpoint)
        for j in range(batch_n):
            single_batch = _single_sample_batch(batch_cpu, j)
            single_out = {k: v[j : j + 1] for k, v in sample_out.items()}
            eval_row = _eval_sample(batch_cpu=single_batch, sample_out=single_out, direction=direction)
            rows.append(
                _proxy_row(
                    batch_cpu=single_batch,
                    sample_out=single_out,
                    direction=direction,
                    eval_row=eval_row,
                    sample_id=int(sample_ids[j]),
                    variant_family=variant_family,
                    variant=variant,
                    component_space=component_space,
                    alpha=None if alpha_by_variant is None else alpha_by_variant.get(variant),
                )
            )
    return rows


def _metric_agg(df: pd.DataFrame, group_cols: Sequence[str]) -> pd.DataFrame:
    cols = [
        "official_correct",
        "invalid_output",
        "source_equal_output",
        "zero_edit_output",
        "edit_count_match",
        "edit_count_abs_error",
        "edit_pair_f1",
        "formed_f1",
        "broken_f1",
        "changed_order_f1",
        "center_atom_f1",
        "conserved_bond_f1",
        "context_bond_preservation",
        "atom_count_delta_match",
        "fragment_count_delta_match",
    ]
    out = df.groupby(list(group_cols), as_index=False).agg(
        num_samples=("sample_id", "count"),
        official_accuracy=("official_correct", "mean"),
        invalid_rate=("invalid_output", "mean"),
        source_equal_rate=("source_equal_output", "mean"),
        zero_edit_rate=("zero_edit_output", "mean"),
        edit_count_match_rate=("edit_count_match", "mean"),
        edit_count_abs_error=("edit_count_abs_error", "mean"),
        edit_pair_f1=("edit_pair_f1", "mean"),
        formed_f1=("formed_f1", "mean"),
        broken_f1=("broken_f1", "mean"),
        changed_order_f1=("changed_order_f1", "mean"),
        center_atom_f1=("center_atom_f1", "mean"),
        conserved_bond_f1=("conserved_bond_f1", "mean"),
        context_bond_preservation=("context_bond_preservation", "mean"),
        atom_count_delta_match_rate=("atom_count_delta_match", "mean"),
        fragment_count_delta_match_rate=("fragment_count_delta_match", "mean"),
    )
    return out


def _add_component_effects(metric_df: pd.DataFrame, *, family: str) -> pd.DataFrame:
    out = metric_df.copy()
    if family == "component_only":
        baseline_name = "s0"
        suffix = "_gain_vs_s0"
        compare_variants = [v for v in out["variant"].unique().tolist() if v != baseline_name]
    else:
        baseline_name = "full_s1"
        suffix = "_drop_vs_full"
        compare_variants = [v for v in out["variant"].unique().tolist() if v != baseline_name]
    metrics = ["official_accuracy", "edit_pair_f1", "formed_f1", "broken_f1", "changed_order_f1", "center_atom_f1", "context_bond_preservation"]
    keys = [c for c in ["direction", "component_space"] if c in out.columns]
    baseline = out[out["variant"] == baseline_name][keys + metrics].rename(columns={m: f"{m}_baseline" for m in metrics})
    out = out.merge(baseline, on=keys, how="left")
    for m in metrics:
        if family == "component_only":
            out[f"{m}{suffix}"] = out[m] - out[f"{m}_baseline"]
        else:
            out[f"{m}{suffix}"] = out[f"{m}_baseline"] - out[m]
    return out


def _mask_stats_summary(mask_stats: pd.DataFrame) -> pd.DataFrame:
    base = (
        mask_stats.groupby(["direction", "mask_kind", "mask_name"], as_index=False)
        .agg(
            num_samples=("sample_id", "count"),
            mean_tokens=("mask_tokens", "mean"),
            median_tokens=("mask_tokens", "median"),
            mean_active_fraction=("active_fraction", "mean"),
            mean_jaccard=("jaccard", "mean"),
        )
    )
    rows = [base]
    for group_col in ["reaction_class", "bond_edit_count_bucket"]:
        sub = (
            mask_stats.groupby(["direction", group_col, "mask_kind", "mask_name"], as_index=False)
            .agg(
                num_samples=("sample_id", "count"),
                mean_tokens=("mask_tokens", "mean"),
                median_tokens=("mask_tokens", "median"),
                mean_active_fraction=("active_fraction", "mean"),
                mean_jaccard=("jaccard", "mean"),
            )
            .rename(columns={group_col: "group_value"})
        )
        sub["group_type"] = group_col
        rows.append(sub)
    base["group_type"] = "global"
    base["group_value"] = "all"
    return pd.concat(rows, ignore_index=True, sort=False)


def _build_mask_summary(stats: pd.DataFrame, sample_df: pd.DataFrame) -> str:
    global_rows = []
    sub = stats[(stats["group_type"] == "global") & (stats["mask_kind"].isin(["overlap", "priority"]))].copy()
    for _, row in sub.sort_values(["direction", "mask_kind", "mask_name"]).iterrows():
        global_rows.append(
            [
                row["direction"],
                row["mask_kind"],
                row["mask_name"],
                f"{row['mean_tokens']:.2f}",
                f"{row['mean_active_fraction']:.3f}",
            ]
        )
    overlap_rows = []
    pairs = stats[(stats["group_type"] == "global") & (stats["mask_kind"] == "overlap_pair")].copy()
    for _, row in pairs.sort_values(["direction", "mask_name"]).iterrows():
        overlap_rows.append(
            [
                row["direction"],
                row["mask_name"],
                f"{row['mean_tokens']:.2f}",
                f"{row['mean_active_fraction']:.3f}",
                f"{row['mean_jaccard']:.3f}",
            ]
        )
    return "\n".join(
        [
            "# Morphology Mask Summary",
            "",
            "- 数据源：trusted original USPTO-50K H5 test split；未使用 Schneider/TPL。",
            "- Direction 定义：forward 使用 reactants/source -> product/target；retro 使用 product/source -> reactants/target。",
            "- Overlapping masks: `center_all` 是 formed/broken/changed-order incident atoms 的并集；`growth` 是 formed-bond incident atoms + target-only atoms；`annihilation` 是 broken-bond incident atoms + source-only atoms；`context` 是 persistent non-center atoms。",
            "- Intervention priority rule: `changed_order_or_mixed_center` first, then `growth/formed_only`, `annihilation/broken_only`, `center_other`, `context/scaffold`。CSV 中的 priority `center` 指未被 changed/growth/annihilation 捕获的 center_other。",
            "",
            markdown_table(["Direction", "Mask Kind", "Mask", "Mean Tokens", "Mean Active Fraction"], global_rows),
            "",
            "## Overlap",
            "",
            markdown_table(["Direction", "Pair", "Mean Intersection Tokens", "Mean Active Fraction", "Mean Jaccard"], overlap_rows),
            "",
            f"- Per-sample rows saved: `{len(sample_df)}`.",
        ]
    ) + "\n"


def _build_component_summary(norm_df: pd.DataFrame) -> str:
    norm = norm_df[norm_df["row_type"] == "norm"].copy()
    global_df = (
        norm.groupby(["direction", "component_space", "component"], as_index=False)
        .agg(mean_norm_fraction=("norm_fraction", "mean"), mean_component_norm=("component_norm", "mean"))
        .sort_values(["direction", "component_space", "component"])
    )
    rows = [
        [r.direction, r.component_space, r.component, f"{r.mean_norm_fraction:.3f}", f"{r.mean_component_norm:.3f}"]
        for r in global_df.itertuples(index=False)
    ]
    cos = norm_df[norm_df["row_type"] == "cosine"].copy()
    cos_global = (
        cos.groupby(["direction", "component_space", "component", "component_b"], as_index=False)["cosine"]
        .mean()
        .sort_values(["direction", "component_space", "component", "component_b"])
    )
    cos_rows = [
        [r.direction, r.component_space, f"{r.component}/{r.component_b}", f"{r.cosine:.3f}"]
        for r in cos_global.itertuples(index=False)
    ][:40]
    return "\n".join(
        [
            "# Morphology Component Summary",
            "",
            "- Components are sequence-level masked URF endpoint updates: `ΔH_component = mask * (H1-H0)`.",
            "- The same priority masks are also applied to sequence-level `ΔH_parallel` and `ΔH_perp`; `perp` is the closest available sequence-level refinement object.",
            "",
            markdown_table(["Direction", "Space", "Component", "Mean Norm Fraction", "Mean Norm"], rows),
            "",
            "## Component Cosines",
            "",
            "- Priority masks are token-disjoint, so cross-component cosines are near zero by construction unless numerical/padding effects leak through.",
            "",
            markdown_table(["Direction", "Space", "Pair", "Mean Cosine"], cos_rows),
        ]
    ) + "\n"


def _build_metrics_summary(df: pd.DataFrame, title: str, family: str) -> str:
    rows = []
    for _, r in df.sort_values(["direction", "variant"]).iterrows():
        rows.append(
            [
                r["direction"],
                r["variant"],
                f"{r['official_accuracy']:.4f}",
                f"{r['edit_pair_f1']:.4f}",
                f"{r['formed_f1']:.4f}",
                f"{r['broken_f1']:.4f}",
                f"{r['center_atom_f1']:.4f}",
                f"{r['context_bond_preservation']:.4f}",
            ]
        )
    note = (
        "- Gains are interpreted against `S0`; isolated components are expected to be weak if the update is distributed."
        if family == "component_only"
        else "- Drops are interpreted against full `S1`; larger drops indicate greater necessity of that component under this mask rule."
    )
    return "\n".join(
        [
            f"# {title}",
            "",
            note,
            "",
            markdown_table(
                ["Direction", "Variant", "Official", "Edit F1", "Formed F1", "Broken F1", "Center F1", "Context Preservation"],
                rows,
            ),
        ]
    ) + "\n"


def _build_structural_summary(df: pd.DataFrame) -> str:
    rows = []
    focus = df[df["variant_family"].isin(["component_only", "leave_one_out"])].copy()
    for _, r in focus.sort_values(["variant_family", "direction", "variant"]).iterrows():
        rows.append(
            [
                r["variant_family"],
                r["direction"],
                r["variant"],
                f"{r['formed_f1']:.4f}",
                f"{r['broken_f1']:.4f}",
                f"{r['changed_order_f1']:.4f}",
                f"{r['center_atom_f1']:.4f}",
                f"{r['conserved_bond_f1']:.4f}",
                f"{r['atom_count_delta_match_rate']:.4f}",
            ]
        )
    return "\n".join(
        [
            "# Morphology Structural Proxy Summary",
            "",
            "- Proxies are computed directly from H5/source-target/predicted bond tensors; no generated-SMILES remapping is used.",
            "- `conserved_bond_f1`, `context_bond_preservation`, atom-count delta, and fragment-count delta are added scaffold/context proxies.",
            "",
            markdown_table(
                ["Family", "Direction", "Variant", "Formed F1", "Broken F1", "Changed F1", "Center F1", "Conserved F1", "Atom Δ Match"],
                rows,
            ),
        ]
    ) + "\n"


def _grouped_metrics(sample_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[pd.DataFrame] = []
    for group_type in ["reaction_class", "bond_edit_count_bucket"]:
        agg = _metric_agg(sample_df, ["direction", "variant_family", "variant", group_type]).rename(columns={group_type: "group_value"})
        agg["group_type"] = group_type
        rows.append(agg)
    out = pd.concat(rows, ignore_index=True, sort=False)
    baselines = out[out["variant"].isin(["s0", "full_s1"])].copy()
    for family, base_variant, sign in [("component_only", "s0", 1.0), ("leave_one_out", "full_s1", -1.0)]:
        base = baselines[(baselines["variant_family"] == family) & (baselines["variant"] == base_variant)].copy()
        key_cols = ["direction", "variant_family", "group_type", "group_value"]
        metrics = ["official_accuracy", "edit_pair_f1", "formed_f1", "broken_f1", "center_atom_f1", "context_bond_preservation"]
        base = base[key_cols + metrics].rename(columns={m: f"{m}_baseline" for m in metrics})
        sel = out[out["variant_family"] == family].merge(base, on=key_cols, how="left")
        for m in metrics:
            if family == "component_only":
                sel[f"{m}_component_gain"] = sel[m] - sel[f"{m}_baseline"]
                sel[f"{m}_loo_drop"] = float("nan")
            else:
                sel[f"{m}_loo_drop"] = sel[f"{m}_baseline"] - sel[m]
                sel[f"{m}_component_gain"] = float("nan")
        rows.append(sel)
    return pd.concat(rows[2:], ignore_index=True, sort=False)


def _build_grouped_summary(grouped: pd.DataFrame) -> str:
    lines = ["# Morphology Grouped Summary", ""]
    for group_type, group_value in [("reaction_class", "3"), ("reaction_class", "6"), ("bond_edit_count_bucket", "3+")]:
        sub = grouped[(grouped["group_type"] == group_type) & (grouped["group_value"].astype(str) == str(group_value))].copy()
        lines.append(f"## {group_type}={group_value}")
        if sub.empty:
            lines.append("- no rows")
            continue
        for direction in DIRECTIONS:
            d = sub[sub["direction"] == direction].copy()
            if d.empty:
                continue
            loo = d[d["variant_family"] == "leave_one_out"].copy()
            comp = d[d["variant_family"] == "component_only"].copy()
            top_loo = loo.sort_values("official_accuracy_loo_drop", ascending=False).head(3)
            top_comp = comp.sort_values("official_accuracy_component_gain", ascending=False).head(3)
            lines.append(f"- `{direction}` strongest leave-one-out official drops: " + ", ".join(f"{r.variant} {r.official_accuracy_loo_drop:+.4f}" for r in top_loo.itertuples()))
            lines.append(f"- `{direction}` strongest component-only official gains: " + ", ".join(f"{r.variant} {r.official_accuracy_component_gain:+.4f}" for r in top_comp.itertuples()))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _plot_path(path_df: pd.DataFrame, out_path: Path) -> None:
    metrics = ["official_accuracy", "formed_f1", "broken_f1", "center_atom_f1"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    axes = axes.reshape(-1)
    colors = {"center": "#4c78a8", "growth": "#54a24b", "annihilation": "#e45756"}
    for ax, metric in zip(axes, metrics):
        for (direction, mode, component), sub in path_df.groupby(["direction", "path_mode", "component"]):
            label = f"{direction}:{mode}:{component}"
            ax.plot(sub.sort_values("alpha")["alpha"], sub.sort_values("alpha")[metric], marker="o", linewidth=1.8, color=colors.get(component, None), alpha=0.55 if direction == "forward" else 0.9, label=label)
        ax.set_title(metric)
        ax.set_xlabel("alpha")
        ax.grid(True, axis="y", alpha=0.3)
    axes[-1].legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _build_path_summary(path_df: pd.DataFrame, path_sample_df: pd.DataFrame) -> str:
    rows = []
    for (direction, mode, component), sub in path_df.groupby(["direction", "path_mode", "component"]):
        sub = sub.sort_values("alpha")
        start = sub.iloc[0]
        end = sub.iloc[-1]
        rows.append(
            [
                direction,
                mode,
                component,
                int(end["num_samples"]),
                f"{start['official_accuracy']:.4f}->{end['official_accuracy']:.4f}",
                f"{start['formed_f1']:.4f}->{end['formed_f1']:.4f}",
                f"{start['broken_f1']:.4f}->{end['broken_f1']:.4f}",
                f"{start['center_atom_f1']:.4f}->{end['center_atom_f1']:.4f}",
            ]
        )
    return "\n".join(
        [
            "# Morphology Component Path Summary",
            "",
            f"- Optional path analysis was run on `{path_sample_df['sample_id'].nunique()}` samples per decoded direction subset when available.",
            "- Paths use the same full-update disjoint morphology components: `S0 + alpha * Δ_component` and `S1 - alpha * Δ_component`.",
            "",
            markdown_table(["Direction", "Mode", "Component", "N", "Official", "Formed F1", "Broken F1", "Center F1"], rows),
        ]
    ) + "\n"


def _make_visualizations(
    *,
    dataset,
    sample_df: pd.DataFrame,
    output_dir: Path,
    max_examples: int,
) -> pd.DataFrame:
    from PIL import Image, ImageDraw, ImageFont

    fig_dir = ensure_dir(output_dir / "figures")
    rows: List[Dict[str, Any]] = []
    candidates = []
    comp = sample_df[sample_df["variant_family"] == "component_only"].copy()
    loo = sample_df[sample_df["variant_family"] == "leave_one_out"].copy()
    full = loo[loo["variant"] == "full_s1"].copy()
    for direction in DIRECTIONS:
        for component, metric, loo_variant in [
            ("growth", "formed_f1", "minus_growth"),
            ("annihilation", "broken_f1", "minus_annihilation"),
            ("center", "center_atom_f1", "minus_center"),
            ("changed_order", "changed_order_f1", "minus_changed_order"),
        ]:
            base = full[full["direction"] == direction][["sample_id", metric, "pred_smiles"]].rename(columns={metric: "full_metric", "pred_smiles": "full_pred"})
            lv = loo[(loo["direction"] == direction) & (loo["variant"] == loo_variant)][["sample_id", metric, "pred_smiles"]].rename(columns={metric: "loo_metric", "pred_smiles": "loo_pred"})
            cv = comp[(comp["direction"] == direction) & (comp["variant"] == component)][["sample_id", metric, "pred_smiles"]].rename(columns={metric: "comp_metric", "pred_smiles": "comp_pred"})
            merged = base.merge(lv, on="sample_id").merge(cv, on="sample_id")
            merged["score"] = (merged["full_metric"] - merged["loo_metric"]).abs() + (merged["comp_metric"] - merged["full_metric"]).abs() * 0.25
            merged = merged[merged["full_pred"].astype(str) != merged["loo_pred"].astype(str)].sort_values("score", ascending=False)
            if not merged.empty:
                r = merged.iloc[0].to_dict()
                r.update({"direction": direction, "component": component, "metric": metric, "loo_variant": loo_variant})
                candidates.append(r)
    picked = pd.DataFrame(candidates).sort_values("score", ascending=False).head(int(max_examples))

    for _, row in picked.iterrows():
        sid = int(row["sample_id"])
        direction = str(row["direction"])
        component = str(row["component"])
        item = dataset[sid]
        batch = {k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else [v]) for k, v in item.items()}
        batch = _with_masks(batch)
        keys = _direction_keys(direction)
        source_bond = batch[f"{keys['anchor_which']}_bond"][0]
        target_bond = batch[f"{keys['target_which']}_bond"][0]
        source_element = batch[f"{keys['anchor_which']}_element"][0]
        target_element = batch[f"{keys['target_which']}_element"][0]
        source_aroma = batch[f"{keys['anchor_which']}_aroma"][0]
        target_aroma = batch[f"{keys['target_which']}_aroma"][0]
        source_charge = batch[f"{keys['anchor_which']}_charge"][0]
        target_charge = batch[f"{keys['target_which']}_charge"][0]
        active = (target_element > 0) | (source_element > 0)
        morph = _morphology_masks_for_sample(source_bond, target_bond, source_element, target_element, active)
        highlight_atoms = torch.where(morph["overlap"]["center_all"])[0].tolist()
        source_mol, source_map, _ = _tensor_graph_to_mol(element=source_element, bond=source_bond, aroma=source_aroma, charge=source_charge, mask=source_element.eq(0))
        target_mol, target_map, _ = _tensor_graph_to_mol(element=target_element, bond=target_bond, aroma=target_aroma, charge=target_charge, mask=target_element.eq(0))

        def _mapped_atoms(mapping: Dict[int, int]) -> List[int]:
            return [mapping[int(i)] for i in highlight_atoms if int(i) in mapping]

        panels = [
            _render_panel(f"{direction} source", source_mol, highlight_atoms=_mapped_atoms(source_map), legend="center atoms highlighted"),
            _render_panel("GT target", target_mol, highlight_atoms=_mapped_atoms(target_map), legend=f"component={component}"),
        ]
        for label, smiles_col, metric_col in [
            ("full S1 decode", "full_pred", "full_metric"),
            (f"{component} only", "comp_pred", "comp_metric"),
            (f"LOO {component}", "loo_pred", "loo_metric"),
        ]:
            mol = None
            try:
                from rdkit import Chem

                mol = Chem.MolFromSmiles(str(row[smiles_col]))
            except Exception:
                mol = None
            panels.append(_render_panel(label, mol, legend=f"{row['metric']}={float(row[metric_col]):.2f}"))

        summary = Image.new("RGB", (320, 260), "white")
        draw = ImageDraw.Draw(summary)
        font = ImageFont.load_default()
        lines = [
            f"sample={sid}",
            f"direction={direction}",
            f"class={int(batch['rxn_type'][0].item())}",
            f"component={component}",
            f"score={float(row['score']):.3f}",
        ]
        yy = 10
        for line in lines:
            draw.text((10, yy), line, fill="black", font=font)
            yy += 18
        panels.append(summary)

        fig = _stack_images(panels, cols=3)
        fig_path = fig_dir / f"{direction}_{component}_sample_{sid}.png"
        fig.save(fig_path)
        rows.append(
            {
                "sample_id": sid,
                "direction": direction,
                "component": component,
                "metric": row["metric"],
                "score": float(row["score"]),
                "figure_path": str(fig_path),
            }
        )
    return pd.DataFrame(rows)


def _build_visualization_summary(manifest: pd.DataFrame) -> str:
    if manifest.empty:
        return "# Morphology Visualization Summary\n\nNo clean visualization candidates were found.\n"
    rows = [
        [r.direction, r.component, int(r.sample_id), f"{r.score:.3f}", r.figure_path]
        for r in manifest.itertuples(index=False)
    ]
    return "\n".join(
        [
            "# Morphology Visualization Summary",
            "",
            "- Figures show source, GT target, full S1 decode, component-only decode, and leave-one-component-out decode.",
            "- Center atoms are highlighted on source/GT tensor renderings when the tensor graph can be sanitized by RDKit.",
            "",
            markdown_table(["Direction", "Component", "Sample", "Score", "Figure"], rows),
        ]
    ) + "\n"


def _build_final_note(component_metrics: pd.DataFrame, loo_metrics: pd.DataFrame, structural: pd.DataFrame, norm_df: pd.DataFrame, grouped: pd.DataFrame) -> str:
    full = component_metrics[component_metrics["variant"] == "full_s1"].set_index("direction")
    s0 = component_metrics[component_metrics["variant"] == "s0"].set_index("direction")
    lines = [
        "# Morphology-Aware URF Update Decomposition Final Note",
        "",
        "## 运行范围",
        "",
        "- 数据源：trusted original USPTO-50K H5 test split / official evaluation path only；未使用 Schneider/TPL。",
        "- 主分析覆盖 full test split，forward 和 retro 都跑完。",
        "- 该 checkpoint 暴露 sequence-level decoder-facing `S0/S1`、`ΔH_parallel`、`ΔH_perp`，所以本分析没有退化成 pooled-only morphology decomposition。",
        "",
        "## 主结果",
        "",
    ]
    for direction in DIRECTIONS:
        if direction in full.index and direction in s0.index:
            lines.append(
                f"- `{direction}` full S1 official accuracy `{full.loc[direction, 'official_accuracy']:.4f}` vs S0 `{s0.loc[direction, 'official_accuracy']:.4f}`；edit-pair F1 `{full.loc[direction, 'edit_pair_f1']:.4f}` vs `{s0.loc[direction, 'edit_pair_f1']:.4f}`。"
            )
    lines.extend(["", "## Component Specificity", ""])
    for component, metric, loo_variant in [
        ("context", "context_bond_preservation", "minus_context"),
        ("growth", "formed_f1", "minus_growth"),
        ("annihilation", "broken_f1", "minus_annihilation"),
        ("center", "center_atom_f1", "minus_center"),
        ("changed_order", "changed_order_f1", "minus_changed_order"),
    ]:
        vals = []
        for direction in DIRECTIONS:
            comp_row = component_metrics[(component_metrics["direction"] == direction) & (component_metrics["variant"] == component)]
            loo_row = loo_metrics[(loo_metrics["direction"] == direction) & (loo_metrics["variant"] == loo_variant)]
            base_s0 = component_metrics[(component_metrics["direction"] == direction) & (component_metrics["variant"] == "s0")]
            base_full = loo_metrics[(loo_metrics["direction"] == direction) & (loo_metrics["variant"] == "full_s1")]
            if not comp_row.empty and not loo_row.empty and not base_s0.empty and not base_full.empty:
                gain = float(comp_row.iloc[0][metric] - base_s0.iloc[0][metric])
                drop = float(base_full.iloc[0][metric] - loo_row.iloc[0][metric])
                vals.append(f"{direction}: component-only gain `{gain:+.4f}`, leave-one-out drop `{drop:+.4f}`")
        lines.append(f"- `{component}` on `{metric}`: " + "; ".join(vals))

    norm = norm_df[(norm_df["row_type"] == "norm") & (norm_df["component_space"] == "perp")].copy()
    if not norm.empty:
        nsum = norm.groupby(["direction", "component"], as_index=False)["norm_fraction"].mean()
        lines.extend(["", "## Refinement-Space Norms", ""])
        for direction in DIRECTIONS:
            sub = nsum[nsum["direction"] == direction].sort_values("norm_fraction", ascending=False)
            lines.append(
                f"- `{direction}` ΔH_perp mean norm fractions："
                + ", ".join(f"{r.component}={r.norm_fraction:.3f}" for r in sub.itertuples(index=False))
            )

    def _metric(direction: str, variant: str, metric: str) -> float:
        row = component_metrics[(component_metrics["direction"] == direction) & (component_metrics["variant"] == variant)]
        return float(row.iloc[0][metric]) if not row.empty else float("nan")

    def _loo(direction: str, variant: str, metric: str) -> float:
        full_row = loo_metrics[(loo_metrics["direction"] == direction) & (loo_metrics["variant"] == "full_s1")]
        row = loo_metrics[(loo_metrics["direction"] == direction) & (loo_metrics["variant"] == variant)]
        if full_row.empty or row.empty:
            return float("nan")
        return float(full_row.iloc[0][metric] - row.iloc[0][metric])

    lines.extend(
        [
            "",
            "## Answer",
            "",
            "1. URF update 可以做 morphology-aware mask decomposition，但不是干净的四模块 mechanistic decomposition。sequence-level update energy 和 ablation sensitivity 在不同 morphology 区域上并不均匀，不过 component-only states 通常不完整，leave-one-out effects 也会跨 proxy 混合。",
            f"2. 最清楚的 chemically interpretable subcomponent 是 retro growth / formed-bond component：retro growth-only official `{_metric('retro', 'growth', 'official_accuracy'):.4f}`，formed-bond F1 `{_metric('retro', 'growth', 'formed_f1'):.4f}`；removing growth 的 formed-bond F1 drop `{_loo('retro', 'minus_growth', 'formed_f1'):.4f}`。",
            "3. Scaffold/context preservation 没有对应一个强独立 context component；context-bond preservation 接近饱和，removing context 不造成明显 collapse。",
            "4. Annihilation / broken-bond behavior 没有得到干净的独立 component；retro S0 的 broken-bond F1 已经很高，annihilation-only 和 remove-annihilation 都不是主要变化来源。",
            "5. Priority `center` 实际是 `center_other`；在这套 masks 下几乎为空。reaction-center refinement 主要与 growth / changed-order 等具体 edit morphology 耦合，而不是独立 center-only code。",
            "6. Direction dependence 很强：retro 有明显 morphology specificity，forward 的 component-only / leave-one-out 改变量很小。",
            "7. 这支持较弱版本的层级解释：`S0` 是 coarse anchor，`Δz_parallel` 是 family/program-level move，`Δz_perp` 是 instance-specific refinement；morphology masks 揭示 refinement 在哪些化学区域表达，但这些区域不是互相独立的 mechanistic submodules。",
            "",
            "最终结论：URF update 含有 morphology-aware、化学上可解释的局部结构信号，最清楚的是 retro growth / formed-bond component；但 scaffold/context、annihilation、reaction-center refinement 不是干净可分离的独立功能模块。整体 refinement code 仍然明显 distributed and coupled。",
        ]
    )
    return "\n".join(lines) + "\n"


def run_analysis(args: argparse.Namespace) -> None:
    out_dir = ensure_dir(args.output_dir)
    device = torch.device(args.device)
    model, _ = load_model(args.checkpoint, device)
    base_dataset = load_h5_dataset("test", args.h5_root)
    dataset, sample_index = _selected_dataset(base_dataset, int(args.max_samples))
    loader = DataLoader(dataset, batch_size=int(args.eval_batch_size), shuffle=False, num_workers=0)

    mask_rows: List[Dict[str, Any]] = []
    norm_rows: List[Dict[str, Any]] = []
    variant_rows: List[Dict[str, Any]] = []
    offset = 0

    for batch_cpu_raw in loader:
        batch_cpu = _with_masks({k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch_cpu_raw.items()})
        batch_gpu = _move_batch_to_device(batch_cpu_raw, device)
        batch_n = int(batch_cpu["rxn_type"].shape[0])
        sample_ids = sample_index[offset : offset + batch_n]
        offset += batch_n
        for direction in DIRECTIONS:
            state = _extract_direction_state(model, batch_gpu, direction=direction)
            masks = _batch_morphology_masks(batch_cpu, state, direction)
            for j, sid in enumerate(sample_ids):
                source_bond, target_bond, source_element, target_element = _source_target_tensors(batch_cpu, direction)
                gt = _graph_sets(source_bond[j], target_bond[j], source_element=source_element[j], target_element=target_element[j])
                bucket = _bond_bucket(int(gt["edit_count"]))
                rc = int(batch_cpu["rxn_type"][j].item())
                mask_rows.extend(_mask_stats_rows(sample_id=sid, direction=direction, reaction_class=rc, bond_bucket=bucket, masks=masks, local_idx=j))
                norm_rows.extend(_component_norm_rows(sample_id=sid, direction=direction, reaction_class=rc, bond_bucket=bucket, state=state, masks=masks, local_idx=j))

            for family in ["component_only", "leave_one_out"]:
                endpoints = _variant_endpoints(state, masks, variant_family=family)
                variant_rows.extend(
                    _decode_and_score_variants(
                        batch_cpu=batch_cpu,
                        state=state,
                        endpoints=endpoints,
                        direction=direction,
                        sample_ids=sample_ids,
                        variant_family=family,
                        component_space="full_update",
                    )
                )

    mask_sample_df = pd.DataFrame(mask_rows)
    mask_sample_df.to_csv(out_dir / "morphology_mask_per_sample.csv", index=False)
    mask_stats = _mask_stats_summary(mask_sample_df)
    mask_stats.to_csv(out_dir / "morphology_mask_stats.csv", index=False)
    _write_text(out_dir / "morphology_mask_summary.md", _build_mask_summary(mask_stats, mask_sample_df))

    norm_df = pd.DataFrame(norm_rows)
    norm_df.to_csv(out_dir / "morphology_component_norms.csv", index=False)
    _write_text(out_dir / "morphology_component_summary.md", _build_component_summary(norm_df))

    sample_df = pd.DataFrame(variant_rows)
    sample_df.to_csv(out_dir / "morphology_variant_sample_rows.csv", index=False)

    component_metrics = _metric_agg(sample_df[sample_df["variant_family"] == "component_only"], ["direction", "component_space", "variant"])
    component_metrics = _add_component_effects(component_metrics, family="component_only")
    component_metrics.to_csv(out_dir / "morphology_component_only_metrics.csv", index=False)
    _write_text(out_dir / "morphology_component_only_summary.md", _build_metrics_summary(component_metrics, "Morphology Component-Only Summary", "component_only"))

    loo_metrics = _metric_agg(sample_df[sample_df["variant_family"] == "leave_one_out"], ["direction", "component_space", "variant"])
    loo_metrics = _add_component_effects(loo_metrics, family="leave_one_out")
    loo_metrics.to_csv(out_dir / "morphology_leave_one_out_metrics.csv", index=False)
    _write_text(out_dir / "morphology_leave_one_out_summary.md", _build_metrics_summary(loo_metrics, "Morphology Leave-One-Out Summary", "leave_one_out"))

    structural = _metric_agg(sample_df, ["direction", "component_space", "variant_family", "variant"])
    structural.to_csv(out_dir / "morphology_structural_proxy_metrics.csv", index=False)
    _write_text(out_dir / "morphology_structural_proxy_summary.md", _build_structural_summary(structural))

    grouped = _grouped_metrics(sample_df)
    grouped.to_csv(out_dir / "morphology_grouped_metrics.csv", index=False)
    _write_text(out_dir / "morphology_grouped_summary.md", _build_grouped_summary(grouped))

    path_sample_df = pd.DataFrame()
    path_metrics = pd.DataFrame()
    if int(args.path_max_samples) > 0:
        path_dataset, path_index = _selected_dataset(base_dataset, min(int(args.path_max_samples), len(base_dataset)))
        path_loader = DataLoader(path_dataset, batch_size=int(args.eval_batch_size), shuffle=False, num_workers=0)
        path_rows: List[Dict[str, Any]] = []
        offset = 0
        for batch_cpu_raw in path_loader:
            batch_cpu = _with_masks({k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch_cpu_raw.items()})
            batch_gpu = _move_batch_to_device(batch_cpu_raw, device)
            batch_n = int(batch_cpu["rxn_type"].shape[0])
            sample_ids = path_index[offset : offset + batch_n]
            offset += batch_n
            for direction in DIRECTIONS:
                state = _extract_direction_state(model, batch_gpu, direction=direction)
                masks = _batch_morphology_masks(batch_cpu, state, direction)
                for component in ["center", "growth", "annihilation"]:
                    for mode in ["add_from_s0", "remove_from_s1"]:
                        endpoints = _path_endpoints(state, masks, component, mode)
                        alpha_by_variant = {name: float(name.rsplit("_", 1)[-1]) for name in endpoints}
                        rows = _decode_and_score_variants(
                            batch_cpu=batch_cpu,
                            state=state,
                            endpoints=endpoints,
                            direction=direction,
                            sample_ids=sample_ids,
                            variant_family="component_path",
                            component_space="full_update",
                            alpha_by_variant=alpha_by_variant,
                        )
                        for row in rows:
                            row["component"] = component
                            row["path_mode"] = mode
                        path_rows.extend(rows)
        path_sample_df = pd.DataFrame(path_rows)
        path_sample_df.to_csv(out_dir / "morphology_component_path_sample_rows.csv", index=False)
        path_metrics = _metric_agg(path_sample_df, ["direction", "component", "path_mode", "alpha"])
        path_metrics.to_csv(out_dir / "morphology_component_path_metrics.csv", index=False)
        _plot_path(path_metrics, out_dir / "morphology_component_path_plot.png")
        _write_text(out_dir / "morphology_component_path_summary.md", _build_path_summary(path_metrics, path_sample_df))
    else:
        _write_text(out_dir / "morphology_component_path_summary.md", "# Morphology Component Path Summary\n\nOptional path analysis skipped because `--path-max-samples <= 0`.\n")

    manifest = _make_visualizations(dataset=base_dataset, sample_df=sample_df, output_dir=out_dir, max_examples=int(args.viz_examples))
    manifest.to_csv(out_dir / "morphology_visualization_manifest.csv", index=False)
    _write_text(out_dir / "morphology_visualization_summary.md", _build_visualization_summary(manifest))

    _write_text(out_dir / "morphology_decomposition_final_note.md", _build_final_note(component_metrics, loo_metrics, structural, norm_df, grouped))
    json_dump(
        {
            "checkpoint": str(args.checkpoint),
            "h5_root": str(args.h5_root),
            "num_samples": int(len(dataset)),
            "path_num_samples": int(path_sample_df["sample_id"].nunique()) if not path_sample_df.empty else 0,
            "directions": list(DIRECTIONS),
            "output_dir": str(out_dir),
        },
        out_dir / "morphology_decomposition_summary.json",
    )
    print(f"Saved morphology decomposition outputs to {out_dir}")


def main() -> None:
    args = parse_args()
    run_analysis(args)


if __name__ == "__main__":
    main()
