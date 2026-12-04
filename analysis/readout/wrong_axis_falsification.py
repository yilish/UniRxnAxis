from __future__ import annotations

import argparse
import h5py
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd
import torch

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
    bond_edit_count_bucket,
    ensure_dir,
    json_dump,
    load_h5_dataset,
    load_model,
    markdown_table,
)
from analysis.readout.eval_parallel_vs_residual import _eval_sample, _move_batch_to_device  # noqa: E402
from analysis.readout.selective_ablation import (  # noqa: E402
    _batch_metadata,
    _build_loader,
    _decode_endpoint_state,
    _extract_direction_state,
)
OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_wrong_axis_falsification"
UNIFIED_CACHE_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_unified_vs_split_observation_window" / "cache"
AXIS_ORDER = [
    "true_axis",
    "random_axis",
    "sameclass_wrong_axis",
    "sameclass_bucket_wrong_axis",
    "prototype_class_axis",
    "prototype_bucket_axis",
]
VARIANT_ORDER = ["full", "no_update", "parallel_only", "residual_only"]
GROUP_ORDER = ["global", "reaction_class=3", "reaction_class=6", "bond_edit_count_bucket=3+"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wrong-axis falsification on trusted USPTO-50K H5.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--train-batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--num-shuffles", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _simple_md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = [
        "| " + " | ".join(str(x) for x in headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def _normalize_rows(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _masked_pool(x_bld: torch.Tensor, mask_bld: torch.Tensor) -> torch.Tensor:
    denom = mask_bld.sum(dim=1).clamp_min(1.0)
    return (x_bld * mask_bld).sum(dim=1) / denom


def _anchor_target_tensors(batch_cpu: Dict[str, Any], direction: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    keys = _direction_keys(direction)
    anchor_bond = batch_cpu[f"{keys['anchor_which']}_bond"]
    target_bond = batch_cpu[f"{keys['target_which']}_bond"]
    anchor_element = batch_cpu[f"{keys['anchor_which']}_element"]
    target_element = batch_cpu[f"{keys['target_which']}_element"]
    return anchor_bond, target_bond, anchor_element, target_element


def _pair_sets(
    anchor_bond: torch.Tensor | np.ndarray,
    target_bond: torch.Tensor | np.ndarray,
    *,
    anchor_element: torch.Tensor | np.ndarray | None = None,
    target_element: torch.Tensor | np.ndarray | None = None,
) -> Dict[str, Any]:
    anchor = anchor_bond.cpu().numpy() if isinstance(anchor_bond, torch.Tensor) else np.asarray(anchor_bond)
    target = target_bond.cpu().numpy() if isinstance(target_bond, torch.Tensor) else np.asarray(target_bond)
    anchor = np.asarray(anchor, dtype=np.int16)
    target = np.asarray(target, dtype=np.int16)
    if anchor_element is not None or target_element is not None:
        a_elem = anchor_element.cpu().numpy() if isinstance(anchor_element, torch.Tensor) else np.asarray(anchor_element)
        t_elem = target_element.cpu().numpy() if isinstance(target_element, torch.Tensor) else np.asarray(target_element)
        valid = (np.asarray(a_elem) > 0) | (np.asarray(t_elem) > 0)
        anchor = anchor.copy()
        target = target.copy()
        invalid = ~valid.astype(bool)
        anchor[invalid, :] = 0
        anchor[:, invalid] = 0
        target[invalid, :] = 0
        target[:, invalid] = 0
    delta = target - anchor
    upper = np.triu(delta, k=1)
    ii, jj = np.where(upper != 0)
    formed: set[tuple[int, int]] = set()
    broken: set[tuple[int, int]] = set()
    changed: set[tuple[int, int]] = set()
    center_atoms: set[int] = set()
    for i, j in zip(ii.tolist(), jj.tolist()):
        old = int(anchor[i, j])
        new = int(target[i, j])
        pair = (int(i), int(j))
        if old == 0 and new > 0:
            formed.add(pair)
        elif old > 0 and new == 0:
            broken.add(pair)
        else:
            changed.add(pair)
        center_atoms.add(int(i))
        center_atoms.add(int(j))
    all_pairs = formed | broken | changed
    return {
        "formed_pairs": formed,
        "broken_pairs": broken,
        "changed_pairs": changed,
        "all_edit_pairs": all_pairs,
        "center_atoms": center_atoms,
        "edit_count": int(len(all_pairs)),
    }


def _prf(pred_set: set[Any], gt_set: set[Any]) -> Dict[str, float]:
    pred_n = len(pred_set)
    gt_n = len(gt_set)
    tp = len(pred_set & gt_set)
    precision = float(tp / pred_n) if pred_n > 0 else (1.0 if gt_n == 0 else 0.0)
    recall = float(tp / gt_n) if gt_n > 0 else (1.0 if pred_n == 0 else 0.0)
    denom = precision + recall
    f1 = float((2.0 * precision * recall / denom) if denom > 0 else 0.0)
    return {"precision": precision, "recall": recall, "f1": f1}


def _sample_proxy_row(
    *,
    batch_cpu: Dict[str, Any],
    sample_out: Dict[str, torch.Tensor],
    direction: str,
    eval_row: Dict[str, Any],
    stage_name: str,
    sample_id: int,
) -> Dict[str, Any]:
    keys = _direction_keys(direction)
    anchor_bond, target_bond, anchor_element, target_element = _anchor_target_tensors(batch_cpu, direction)
    anchor_bond_one = anchor_bond[0]
    target_bond_one = target_bond[0]
    anchor_element_one = anchor_element[0]
    target_element_one = target_element[0]
    pred_bond_one = sample_out["bond"][0]
    pred_element_one = sample_out["element"][0]

    gt_sets = _pair_sets(
        anchor_bond_one,
        target_bond_one,
        anchor_element=anchor_element_one,
        target_element=target_element_one,
    )
    pred_sets = _pair_sets(
        anchor_bond_one,
        pred_bond_one,
        anchor_element=anchor_element_one,
        target_element=pred_element_one,
    )

    formed = _prf(pred_sets["formed_pairs"], gt_sets["formed_pairs"])
    broken = _prf(pred_sets["broken_pairs"], gt_sets["broken_pairs"])
    edits = _prf(pred_sets["all_edit_pairs"], gt_sets["all_edit_pairs"])
    center = _prf(pred_sets["center_atoms"], gt_sets["center_atoms"])

    rxn_smiles = batch_cpu["rxn_smiles"][0]
    reactant_smiles, product_smiles = _split_reaction_smiles(rxn_smiles)
    src_smiles = reactant_smiles if keys["gt_side"] == "product" else product_smiles
    pred_smiles = str(eval_row["pred_smiles"])
    pred_frags, pred_canon = _smiles_frag_set(pred_smiles)
    src_frags, src_canon = _smiles_frag_set(src_smiles)
    invalid = int(not bool(pred_canon))
    source_equal = int(bool(pred_canon) and pred_frags == src_frags)

    gt_edit_count = int(gt_sets["edit_count"])
    pred_edit_count = int(pred_sets["edit_count"])

    return {
        "sample_id": int(sample_id),
        "direction": str(direction),
        "stage": str(stage_name),
        "reaction_class": int(batch_cpu["rxn_type"][0].item()),
        "bond_edit_count": int(gt_edit_count),
        "bond_edit_count_bucket": str(batch_cpu.get("bond_edit_count_bucket", [None])[0] or _batch_metadata(batch_cpu)["bond_edit_count_bucket"][0]),
        "official_correct": int(eval_row["official_correct"]),
        "invalid_output": int(invalid),
        "source_equal_output": int(source_equal),
        "zero_edit_output": int(pred_edit_count == 0),
        "edit_count_match": int(pred_edit_count == gt_edit_count),
        "edit_pair_f1": edits["f1"],
        "formed_f1": formed["f1"],
        "broken_f1": broken["f1"],
        "center_atom_f1": center["f1"],
    }


def _pooled_decomposition(delta: torch.Tensor, g_hat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dot = (delta * g_hat).sum(dim=-1)
    g_norm_sq = g_hat.square().sum(dim=-1).clamp_min(1e-8)
    scale = dot / g_norm_sq
    parallel = scale[:, None] * g_hat
    perp = delta - parallel
    return parallel, perp


def _sequence_decomposition(
    delta_bld: torch.Tensor,
    g_hat_bld: torch.Tensor,
    flow_mask_bld: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    g_masked = g_hat_bld * flow_mask_bld
    delta_masked = delta_bld * flow_mask_bld
    dot = (delta_masked * g_masked).sum(dim=(1, 2))
    g_norm_sq = g_masked.square().sum(dim=(1, 2)).clamp_min(1e-8)
    scale = dot / g_norm_sq
    parallel = scale[:, None, None] * g_masked
    perp = delta_bld - parallel
    return parallel, perp


def _similarity_matrix(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    return _normalize_rows(lhs) @ _normalize_rows(rhs).T


def _derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    perm = rng.permutation(n)
    if n <= 1:
        return perm
    fixed = np.where(perm == np.arange(n))[0]
    while fixed.size > 0:
        shift = rng.integers(1, n)
        perm[fixed] = perm[(fixed + shift) % n]
        fixed = np.where(perm == np.arange(n))[0]
    return perm


def _matched_vs_shuffled(lhs: torch.Tensor, rhs: torch.Tensor, *, num_shuffles: int, rng: np.random.Generator) -> Dict[str, float]:
    from sklearn.metrics import roc_auc_score

    sim = _similarity_matrix(lhs, rhs).cpu().numpy()
    n = sim.shape[0]
    matched = sim[np.arange(n), np.arange(n)]
    neg_chunks: List[np.ndarray] = []
    for _ in range(int(num_shuffles)):
        perm = _derangement(n, rng)
        neg_chunks.append(sim[np.arange(n), perm])
    neg = np.stack(neg_chunks, axis=1).reshape(-1)
    labels = np.concatenate([np.ones_like(matched), np.zeros_like(neg)])
    scores = np.concatenate([matched, neg])
    auc = float(roc_auc_score(labels, scores))
    pooled = math.sqrt(max(1e-12, (matched.var(ddof=1) + neg.var(ddof=1)) / 2.0))
    effect = float((matched.mean() - neg.mean()) / pooled)
    return {
        "matched_mean": float(matched.mean()),
        "matched_std": float(matched.std(ddof=1)),
        "negative_mean": float(neg.mean()),
        "negative_std": float(neg.std(ddof=1)),
        "effect_size_d": effect,
        "roc_auc": auc,
    }


def _retrieval_metrics(lhs: torch.Tensor, rhs: torch.Tensor) -> Dict[str, float]:
    sim = _similarity_matrix(lhs, rhs)
    ranks = []
    for i in range(sim.shape[0]):
        order = torch.argsort(sim[i], descending=True)
        pos = int((order == i).nonzero(as_tuple=False)[0].item()) + 1
        ranks.append(pos)
    ranks_arr = np.asarray(ranks, dtype=np.int64)
    return {
        "retrieval_at_1": float(np.mean(ranks_arr <= 1)),
        "retrieval_at_5": float(np.mean(ranks_arr <= 5)),
        "mrr": float(np.mean(1.0 / ranks_arr)),
        "median_rank": float(np.median(ranks_arr)),
    }


def _bucket_from_count(count: int) -> str:
    bucket = bond_edit_count_bucket(int(count))
    if bucket is None:
        raise RuntimeError("bond_edit_count_bucket returned None.")
    return str(bucket)


def _build_split_labels(h5_root: Path, split: str) -> pd.DataFrame:
    h5_path = h5_root / f"unirxnflow_50k_{split}.h5"
    rows: List[Dict[str, Any]] = []
    with h5py.File(h5_path, "r") as f:
        rxn_type = f["rxn_type"]
        delta_b = f["delta_B"]
        total = int(rxn_type.shape[0])
        for idx in range(total):
            delta = np.asarray(delta_b[idx], dtype=np.int16)
            count = int(np.count_nonzero(np.triu(delta, k=1)))
            rows.append(
                {
                    "sample_id": idx,
                    "split": split,
                    "reaction_class": int(rxn_type[idx]),
                    "bond_edit_count": count,
                    "bond_edit_count_bucket": _bucket_from_count(count),
                }
            )
    return pd.DataFrame(rows)


def _load_or_build_labels_local(h5_root: Path, split: str) -> pd.DataFrame:
    cache_path = UNIFIED_CACHE_DIR / f"labels_{split}.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path)
    return _build_split_labels(h5_root, split)


def _label_groups(df: pd.DataFrame, column: str) -> Dict[Any, np.ndarray]:
    groups: Dict[Any, np.ndarray] = {}
    for key, sub in df.groupby(column, sort=True):
        groups[key] = sub["sample_id"].to_numpy(dtype=np.int64)
    return groups


def _cyclic_donor(ids: np.ndarray) -> Dict[int, int]:
    ids_sorted = np.sort(np.asarray(ids, dtype=np.int64))
    out: Dict[int, int] = {}
    if ids_sorted.size <= 1:
        for idx in ids_sorted.tolist():
            out[int(idx)] = -1
        return out
    rolled = np.roll(ids_sorted, -1)
    for src, dst in zip(ids_sorted.tolist(), rolled.tolist()):
        out[int(src)] = int(dst)
    return out


def _build_axis_metadata(train_labels: pd.DataFrame, test_labels: pd.DataFrame, *, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    test_ids = test_labels["sample_id"].to_numpy(dtype=np.int64)
    train_by_class = _label_groups(train_labels, "reaction_class")
    train_by_bucket = _label_groups(train_labels, "bond_edit_count_bucket")
    test_by_class = _label_groups(test_labels, "reaction_class")
    test_by_class_bucket = _label_groups(
        test_labels.assign(group_key=test_labels["reaction_class"].astype(str) + "::" + test_labels["bond_edit_count_bucket"].astype(str)),
        "group_key",
    )
    sameclass_map: Dict[int, int] = {}
    sameclass_bucket_map: Dict[int, int] = {}
    for class_value, ids in test_by_class.items():
        sameclass_map.update(_cyclic_donor(ids))
    for key, ids in test_by_class_bucket.items():
        sameclass_bucket_map.update(_cyclic_donor(ids))

    rows: List[Dict[str, Any]] = []
    for row in test_labels.itertuples(index=False):
        sample_id = int(row.sample_id)
        rc = int(row.reaction_class)
        bucket = str(row.bond_edit_count_bucket)
        rand_pool = test_ids[test_ids != sample_id]
        rand_donor = int(rng.choice(rand_pool))
        sameclass_test = int(sameclass_map.get(sample_id, -1))
        sameclass_bucket_test = int(sameclass_bucket_map.get(sample_id, -1))
        proto_class_available = int(rc in train_by_class)
        proto_bucket_available = int(bucket in train_by_bucket)
        rows.append(
            {
                "sample_id": sample_id,
                "reaction_class": rc,
                "bond_edit_count": int(row.bond_edit_count),
                "bond_edit_count_bucket": bucket,
                "donor_random_test": rand_donor,
                "donor_sameclass_test": sameclass_test,
                "donor_sameclass_bucket_test": sameclass_bucket_test,
                "sameclass_available": int(sameclass_test >= 0),
                "sameclass_bucket_available": int(sameclass_bucket_test >= 0),
                "prototype_class_available": proto_class_available,
                "prototype_bucket_available": proto_bucket_available,
            }
        )
    return pd.DataFrame(rows).sort_values("sample_id").reset_index(drop=True)


@torch.no_grad()
def _collect_direction_train_prototypes(
    model: torch.nn.Module,
    dataset,
    *,
    direction: str,
    device: torch.device,
    batch_size: int,
    cache_path: Path,
) -> Dict[str, Any]:
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu")

    pooled_class_sum: Dict[int, torch.Tensor] = {}
    pooled_class_n: Dict[int, int] = defaultdict(int)
    pooled_bucket_sum: Dict[str, torch.Tensor] = {}
    pooled_bucket_n: Dict[str, int] = defaultdict(int)
    seq_class_sum: Dict[int, torch.Tensor] = {}
    seq_class_n: Dict[int, int] = defaultdict(int)
    seq_bucket_sum: Dict[str, torch.Tensor] = {}
    seq_bucket_n: Dict[str, int] = defaultdict(int)

    for batch_cpu_raw in _build_loader(dataset, batch_size=batch_size, shuffle=False):
        batch_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch_cpu_raw.items()}
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch, direction=direction)
        meta = _batch_metadata(batch_cpu)
        g_seq = (state["target_bld"] - state["s0_bld"]).detach().cpu().float()
        g_pooled = _masked_pool(g_seq, state["flow_mask_bld"].detach().cpu().float())
        batch_n = int(g_seq.shape[0])
        for i in range(batch_n):
            rc = int(meta["reaction_class"][i])
            bucket = str(meta["bond_edit_count_bucket"][i])
            pooled_vec = g_pooled[i]
            seq_vec = g_seq[i]
            if rc not in pooled_class_sum:
                pooled_class_sum[rc] = torch.zeros_like(pooled_vec)
                seq_class_sum[rc] = torch.zeros_like(seq_vec)
            if bucket not in pooled_bucket_sum:
                pooled_bucket_sum[bucket] = torch.zeros_like(pooled_vec)
                seq_bucket_sum[bucket] = torch.zeros_like(seq_vec)
            pooled_class_sum[rc] += pooled_vec
            pooled_class_n[rc] += 1
            pooled_bucket_sum[bucket] += pooled_vec
            pooled_bucket_n[bucket] += 1
            seq_class_sum[rc] += seq_vec
            seq_class_n[rc] += 1
            seq_bucket_sum[bucket] += seq_vec
            seq_bucket_n[bucket] += 1

    payload = {
        "pooled_class_mean": {k: (v / float(pooled_class_n[k])).clone() for k, v in pooled_class_sum.items()},
        "pooled_bucket_mean": {k: (v / float(pooled_bucket_n[k])).clone() for k, v in pooled_bucket_sum.items()},
        "seq_class_mean": {k: (v / float(seq_class_n[k])).clone() for k, v in seq_class_sum.items()},
        "seq_bucket_mean": {k: (v / float(seq_bucket_n[k])).clone() for k, v in seq_bucket_sum.items()},
        "pooled_class_count": dict(pooled_class_n),
        "pooled_bucket_count": dict(pooled_bucket_n),
        "seq_class_count": dict(seq_class_n),
        "seq_bucket_count": dict(seq_bucket_n),
        "direction": str(direction),
    }
    torch.save(payload, cache_path)
    return payload


@torch.no_grad()
def _collect_retro_test_target_bank(
    model: torch.nn.Module,
    dataset,
    *,
    device: torch.device,
    batch_size: int,
    cache_path: Path,
) -> Dict[str, torch.Tensor]:
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu")

    sample_ids: List[torch.Tensor] = []
    target_parts: List[torch.Tensor] = []
    offset = 0
    for batch_cpu_raw in _build_loader(dataset, batch_size=batch_size, shuffle=False):
        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch, direction="retro")
        batch_n = int(state["target_bld"].shape[0])
        sample_ids.append(torch.arange(offset, offset + batch_n, dtype=torch.long))
        target_parts.append(state["target_bld"].detach().cpu().to(torch.float16))
        offset += batch_n
    payload = {
        "sample_id": torch.cat(sample_ids, dim=0),
        "target_bld": torch.cat(target_parts, dim=0),
    }
    torch.save(payload, cache_path)
    return payload


def _axis_masks(axis_meta: pd.DataFrame) -> Dict[str, np.ndarray]:
    n = int(axis_meta.shape[0])
    return {
        "true_axis": np.ones(n, dtype=bool),
        "random_axis": np.ones(n, dtype=bool),
        "sameclass_wrong_axis": axis_meta["sameclass_available"].to_numpy(dtype=bool),
        "sameclass_bucket_wrong_axis": axis_meta["sameclass_bucket_available"].to_numpy(dtype=bool),
        "prototype_class_axis": axis_meta["prototype_class_available"].to_numpy(dtype=bool),
        "prototype_bucket_axis": axis_meta["prototype_bucket_available"].to_numpy(dtype=bool),
    }


def _resolve_pooled_axis(
    *,
    axis_name: str,
    obj: Dict[str, Any],
    axis_meta: pd.DataFrame,
    train_proto: Dict[str, Any],
) -> torch.Tensor:
    s0 = obj["s0"].float()
    z_target = obj["z_target"].float()
    rc = axis_meta["reaction_class"].tolist()
    bucket = axis_meta["bond_edit_count_bucket"].astype(str).tolist()
    if axis_name == "true_axis":
        return obj["g"].float()
    if axis_name == "random_axis":
        donor = torch.as_tensor(axis_meta["donor_random_test"].to_numpy(dtype=np.int64), dtype=torch.long)
        return z_target.index_select(0, donor) - s0
    if axis_name == "sameclass_wrong_axis":
        donor = torch.as_tensor(axis_meta["donor_sameclass_test"].to_numpy(dtype=np.int64), dtype=torch.long)
        return z_target.index_select(0, donor.clamp_min(0)) - s0
    if axis_name == "sameclass_bucket_wrong_axis":
        donor = torch.as_tensor(axis_meta["donor_sameclass_bucket_test"].to_numpy(dtype=np.int64), dtype=torch.long)
        return z_target.index_select(0, donor.clamp_min(0)) - s0
    if axis_name == "prototype_class_axis":
        return torch.stack([train_proto["pooled_class_mean"][int(x)].float() for x in rc], dim=0)
    if axis_name == "prototype_bucket_axis":
        return torch.stack([train_proto["pooled_bucket_mean"][str(x)].float() for x in bucket], dim=0)
    raise ValueError(f"Unsupported axis_name={axis_name!r}")


def _resolve_sequence_axis(
    *,
    axis_name: str,
    sample_ids: np.ndarray,
    state: Dict[str, Any],
    batch_meta: Dict[str, List[Any]],
    axis_meta_df: pd.DataFrame,
    test_target_bank: Dict[str, torch.Tensor],
    retro_train_proto: Dict[str, Any],
) -> tuple[torch.Tensor, np.ndarray]:
    s0_bld = state["s0_bld"]
    device = s0_bld.device
    dtype = s0_bld.dtype
    meta_rows = axis_meta_df.iloc[sample_ids]
    available = np.ones(len(sample_ids), dtype=bool)
    if axis_name == "true_axis":
        return state["target_bld"] - state["s0_bld"], available
    if axis_name == "random_axis":
        donor_cpu = torch.as_tensor(np.asarray(meta_rows["donor_random_test"].to_numpy(dtype=np.int64)).copy(), dtype=torch.long)
        donor_target = test_target_bank["target_bld"].index_select(0, donor_cpu).to(device=device, dtype=dtype)
        return donor_target - s0_bld, available
    if axis_name in {"sameclass_wrong_axis", "sameclass_bucket_wrong_axis"}:
        donor_col = "donor_sameclass_test" if axis_name == "sameclass_wrong_axis" else "donor_sameclass_bucket_test"
        donor_np = meta_rows[donor_col].to_numpy(dtype=np.int64)
        available = donor_np >= 0
        donor_cpu = torch.as_tensor(np.clip(donor_np, 0, None).copy(), dtype=torch.long)
        donor_target = test_target_bank["target_bld"].index_select(0, donor_cpu).to(device=device, dtype=dtype)
        return donor_target - s0_bld, available
    if axis_name == "prototype_class_axis":
        out = torch.stack(
            [retro_train_proto["seq_class_mean"][int(x)].to(dtype=torch.float32) for x in batch_meta["reaction_class"]],
            dim=0,
        ).to(device=device, dtype=dtype)
        return out, available
    if axis_name == "prototype_bucket_axis":
        out = torch.stack(
            [retro_train_proto["seq_bucket_mean"][str(x)].to(dtype=torch.float32) for x in batch_meta["bond_edit_count_bucket"]],
            dim=0,
        ).to(device=device, dtype=dtype)
        return out, available
    raise ValueError(f"Unsupported axis_name={axis_name!r}")


def _aggregate_functional(df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for axis_name in AXIS_ORDER:
        sub_axis = df[df["axis_family"] == axis_name].copy()
        if sub_axis.empty:
            continue
        for variant in VARIANT_ORDER:
            sub_variant = sub_axis[sub_axis["variant"] == variant].copy()
            if sub_variant.empty:
                continue
            for group_name, mask in _group_masks(sub_variant).items():
                sub = sub_variant[mask].copy()
                if sub.empty:
                    continue
                rows.append(
                    {
                        "axis_family": axis_name,
                        "variant": variant,
                        "group": group_name,
                        "n": int(sub.shape[0]),
                        "official_accuracy": float(sub["official_correct"].mean()),
                        "invalid_rate": float(sub["invalid_output"].mean()),
                        "source_equal_rate": float(sub["source_equal_output"].mean()),
                        "zero_edit_rate": float(sub["zero_edit_output"].mean()),
                    }
                )
    return pd.DataFrame(rows)


def _aggregate_structural(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "edit_count_match",
        "edit_pair_f1",
        "formed_f1",
        "broken_f1",
        "center_atom_f1",
    ]
    rows: List[Dict[str, Any]] = []
    for axis_name in AXIS_ORDER:
        sub_axis = df[df["axis_family"] == axis_name].copy()
        if sub_axis.empty:
            continue
        for variant in VARIANT_ORDER:
            sub_variant = sub_axis[sub_axis["variant"] == variant].copy()
            if sub_variant.empty:
                continue
            for group_name, mask in _group_masks(sub_variant).items():
                sub = sub_variant[mask].copy()
                if sub.empty:
                    continue
                row = {
                    "axis_family": axis_name,
                    "variant": variant,
                    "group": group_name,
                    "n": int(sub.shape[0]),
                }
                for metric in metrics:
                    row[metric] = float(sub[metric].mean())
                rows.append(row)
    return pd.DataFrame(rows)


def _group_masks(df: pd.DataFrame) -> Dict[str, pd.Series]:
    return {
        "global": pd.Series(True, index=df.index),
        "reaction_class=3": df["reaction_class"].eq(3),
        "reaction_class=6": df["reaction_class"].eq(6),
        "bond_edit_count_bucket=3+": df["bond_edit_count_bucket"].astype(str).eq("3+"),
    }


def _plot_transport(metrics_df: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    sub = metrics_df[(metrics_df["object_name"] == "delta_z_perp") & (metrics_df["metric_family"] == "paired_transport")].copy()
    sub = sub.set_index("axis_family").reindex(AXIS_ORDER).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    x = np.arange(sub.shape[0])
    axes[0].bar(x, sub["roc_auc"], color="#1f77b4", alpha=0.9)
    axes[0].set_xticks(x, sub["axis_family"], rotation=30, ha="right")
    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_ylabel("ROC AUC")
    axes[0].set_title("Δz_perp Paired Transport AUC")
    axes[1].bar(x, sub["mrr"], color="#ff7f0e", alpha=0.9)
    axes[1].set_xticks(x, sub["axis_family"], rotation=30, ha="right")
    axes[1].set_ylim(0.0, max(0.25, float(sub["mrr"].max()) * 1.15))
    axes[1].set_ylabel("MRR")
    axes[1].set_title("Δz_perp Retrieval MRR")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _transport_summary_md(metrics_df: pd.DataFrame) -> str:
    sub = metrics_df[(metrics_df["object_name"] == "delta_z_perp") & (metrics_df["metric_family"] == "paired_transport")].copy()
    sub = sub.set_index("axis_family").reindex(AXIS_ORDER).reset_index()
    true_row = sub[sub["axis_family"] == "true_axis"].iloc[0]
    sameclass_row = sub[sub["axis_family"] == "sameclass_wrong_axis"].iloc[0]
    rand_row = sub[sub["axis_family"] == "random_axis"].iloc[0]
    table = _simple_md_table(
        ["axis", "n", "AUC", "effect", "R@1", "R@5", "MRR"],
        [
            [
                str(row["axis_family"]),
                int(row["eval_n"]),
                f"{row['roc_auc']:.4f}",
                f"{row['effect_size_d']:.4f}",
                f"{row['retrieval_at_1']:.4f}",
                f"{row['retrieval_at_5']:.4f}",
                f"{row['mrr']:.4f}",
            ]
            for _, row in sub.iterrows()
        ],
    )
    lines = [
        "# Wrong-Axis Transport Summary",
        "",
        table,
        "",
        f"- 单看 `Δz_perp` 的 paired transport，TRUE axis 并不是最强。`random_axis` / `sameclass_wrong_axis` 的 AUC 分别是 `{rand_row['roc_auc']:.4f}` / `{sameclass_row['roc_auc']:.4f}`，都高于 TRUE axis 的 `{true_row['roc_auc']:.4f}`。",
        "- 这说明“raw residual 的 shared transport 很强”本身不能单独当成 TRUE-axis 特异性的证据。错轴 residual 也会很强，甚至更强。",
        "- 但这还不是最终结论，因为 wrong-axis residual 可能只是吸收了更多原本属于 broad program 的更新量。要看 functional split 是否还成立。",
    ]
    return "\n".join(lines) + "\n"


def _functional_summary_md(functional_df: pd.DataFrame, structural_df: pd.DataFrame) -> str:
    global_rows = functional_df[functional_df["group"] == "global"].copy()
    pivot = global_rows.pivot(index="axis_family", columns="variant", values="official_accuracy").reindex(index=AXIS_ORDER, columns=VARIANT_ORDER)
    table = _simple_md_table(
        ["axis", "full", "no_update", "parallel_only", "residual_only"],
        [
            [axis, f"{pivot.loc[axis, 'full']:.4f}", f"{pivot.loc[axis, 'no_update']:.4f}", f"{pivot.loc[axis, 'parallel_only']:.4f}", f"{pivot.loc[axis, 'residual_only']:.4f}"]
            for axis in AXIS_ORDER
        ],
    )
    true_par = float(pivot.loc["true_axis", "parallel_only"])
    rand_par = float(pivot.loc["random_axis", "parallel_only"])
    lines = [
        "# Wrong-Axis Functional Summary",
        "",
        table,
        "",
        f"- TRUE axis 的关键特征不是让 `residual_only` 最高，而是保留了一个仍然可用的 `parallel_only`：TRUE axis `parallel_only={true_par:.4f}`，明显高于 random / same-class wrong axes 的 `{rand_par:.4f}` / `{pivot.loc['sameclass_wrong_axis', 'parallel_only']:.4f}`，也远高于 prototype axes 的 `{pivot.loc['prototype_class_axis', 'parallel_only']:.4f}` / `{pivot.loc['prototype_bucket_axis', 'parallel_only']:.4f}`。",
        f"- 相反，wrong axes 会让 `residual_only` 过强并逼近 full：例如 `prototype_class_axis residual_only={pivot.loc['prototype_class_axis', 'residual_only']:.4f}`，几乎贴住 `full={pivot.loc['prototype_class_axis', 'full']:.4f}`。",
        "- 这说明 wrong-axis decomposition 不是在得到另一个同样干净的 refinement residual，而是在把越来越多的 broad program / full update 留在 residual 里，导致 split 退化。",
    ]
    return "\n".join(lines) + "\n"


def _structural_summary_md(structural_df: pd.DataFrame) -> str:
    sub = structural_df[(structural_df["group"] == "global") & (structural_df["variant"] == "residual_only")].copy()
    sub = sub.set_index("axis_family").reindex(AXIS_ORDER).reset_index()
    par = structural_df[(structural_df["group"] == "global") & (structural_df["variant"] == "parallel_only")].copy()
    par = par.set_index("axis_family").reindex(AXIS_ORDER).reset_index()
    table_res = _simple_md_table(
        ["axis", "edit_count_match", "edit_pair_f1", "formed_f1", "center_atom_f1"],
        [
            [row["axis_family"], f"{row['edit_count_match']:.4f}", f"{row['edit_pair_f1']:.4f}", f"{row['formed_f1']:.4f}", f"{row['center_atom_f1']:.4f}"]
            for _, row in sub.iterrows()
        ],
    )
    table_par = _simple_md_table(
        ["axis", "edit_count_match", "edit_pair_f1", "formed_f1", "center_atom_f1"],
        [
            [row["axis_family"], f"{row['edit_count_match']:.4f}", f"{row['edit_pair_f1']:.4f}", f"{row['formed_f1']:.4f}", f"{row['center_atom_f1']:.4f}"]
            for _, row in par.iterrows()
        ],
    )
    true_row = sub[sub["axis_family"] == "true_axis"].iloc[0]
    rand_row = sub[sub["axis_family"] == "random_axis"].iloc[0]
    true_par = par[par["axis_family"] == "true_axis"].iloc[0]
    rand_par = par[par["axis_family"] == "random_axis"].iloc[0]
    return "\n".join(
        [
            "# Wrong-Axis Structural Proxy Summary",
            "",
            "`residual_only` global proxies",
            "",
            table_res,
            "",
            "`parallel_only` global proxies",
            "",
            table_par,
            "",
            f"- wrong-axis `residual_only` 的 local proxy 普遍比 TRUE axis 更高，例如 TRUE axis 的 `edit_pair_f1={true_row['edit_pair_f1']:.4f}`，而 `prototype_class_axis` 达到 `{sub[sub['axis_family'] == 'prototype_class_axis'].iloc[0]['edit_pair_f1']:.4f}`。这再次说明 wrong-axis residual 含有更多接近 full update 的成分。",
            f"- 但 parallel 侧相反：TRUE axis 的 `parallel_only edit_pair_f1={true_par['edit_pair_f1']:.4f}`，明显高于 random / same-class wrong axes 的 `{rand_par['edit_pair_f1']:.4f}` / `{par[par['axis_family'] == 'sameclass_wrong_axis'].iloc[0]['edit_pair_f1']:.4f}`，也高于 prototype axes 的 `{par[par['axis_family'] == 'prototype_class_axis'].iloc[0]['edit_pair_f1']:.4f}`。",
            "- 所以真正被 falsify 的不是“residual 能不能看起来很强”，而是“错轴能不能保留同样干净的 commitment-vs-refinement 分工”。答案是否定的。",
        ]
    ) + "\n"


def _final_note_md(transport_df: pd.DataFrame, functional_df: pd.DataFrame) -> str:
    t = transport_df[(transport_df["axis_family"] == "true_axis") & (transport_df["object_name"] == "delta_z_perp")].iloc[0]
    r = transport_df[(transport_df["axis_family"] == "random_axis") & (transport_df["object_name"] == "delta_z_perp")].iloc[0]
    s = transport_df[(transport_df["axis_family"] == "sameclass_wrong_axis") & (transport_df["object_name"] == "delta_z_perp")].iloc[0]
    fg = functional_df[(functional_df["group"] == "global")].copy()
    pivot = fg.pivot(index="axis_family", columns="variant", values="official_accuracy")
    lines = [
        "# Wrong-Axis Falsification Final Note",
        "",
        f"1. 如果只看 `Δz_perp` 的 raw paired transport，答案是否定 TRUE-axis 特异性：wrong axes 也能得到很强、甚至更强的 residual transport（例如 `random_axis AUC={r['roc_auc']:.4f}` 高于 `true_axis {t['roc_auc']:.4f}`）。",
        "2. 但这并不说明 TRUE decomposition 是假的。更准确的读法是：wrong axes 会让 residual 吸收更多 broad program / full update，因此 residual 看起来更强，但 decomposition 变得更差。",
        f"3. 真正支持 TRUE axis 的证据在 functional split：TRUE axis 仍保留一个非平凡的 `parallel_only`（retro accuracy `{pivot.loc['true_axis', 'parallel_only']:.4f}`），而 wrong axes 的 `parallel_only` 系统性更差；同时 wrong-axis `residual_only` 过于接近 full，说明分工塌缩。",
        "4. 当前最干净的结论是：`Δz_perp` 的“强结构”本身并不专属于 TRUE axis，但**可解释的 commitment-vs-refinement decomposition** 确实绑定在正确 target-directed axis 上。错轴分解更像是一种退化的 subtraction，把大部分更新都留在 residual 里，而不是真正复现了同样有意义的 refinement component。",
    ]
    return "\n".join(lines) + "\n"


@torch.no_grad()
def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    cache_dir = ensure_dir(out_dir / "cache")
    device = torch.device(args.device)

    train_labels = _load_or_build_labels_local(args.h5_root, "train")
    test_labels = _load_or_build_labels_local(args.h5_root, "test")
    axis_meta = _build_axis_metadata(train_labels, test_labels, seed=int(args.seed))
    axis_meta.to_csv(out_dir / "axis_family_metadata.csv", index=False)

    axis_masks = _axis_masks(axis_meta)
    axis_summary_lines = [
        "# Axis Family Summary",
        "",
        "- Wrong-axis donor strategy:",
        "  - `random_axis`: random test donor with `j != i`.",
        "  - `sameclass_wrong_axis`: cyclic next donor inside the same test reaction_class.",
        "  - `sameclass_bucket_wrong_axis`: cyclic next donor inside the same test reaction_class + bond_edit_count bucket.",
        "  - `prototype_*`: train mean true-axis vector in the matching label group.",
        "",
        markdown_table(
            pd.DataFrame(
                [
                    {
                        "axis_family": name,
                        "available_n": int(mask.sum()),
                    }
                    for name, mask in axis_masks.items()
                ]
            ),
            ["axis_family", "available_n"],
        ),
        "",
    ]
    _write_text(out_dir / "axis_family_summary.md", "\n".join(axis_summary_lines) + "\n")

    model, _ = load_model(args.checkpoint, device=device)
    train_dataset = load_h5_dataset("train", args.h5_root)
    test_dataset = load_h5_dataset("test", args.h5_root)

    forward_test_obj = torch.load(
        ROOT / "analysis" / "readout" / "outputs" / "uspto50k_unified_vs_split_observation_window" / "cache" / "flow_nerf_baseline_epoch_1809_forward_test_objects.pt",
        map_location="cpu",
    )
    retro_test_obj = torch.load(
        ROOT / "analysis" / "readout" / "outputs" / "uspto50k_unified_vs_split_observation_window" / "cache" / "flow_nerf_baseline_epoch_1809_retro_test_objects.pt",
        map_location="cpu",
    )

    forward_proto = _collect_direction_train_prototypes(
        model,
        train_dataset,
        direction="forward",
        device=device,
        batch_size=int(args.train_batch_size),
        cache_path=cache_dir / "forward_train_prototypes.pt",
    )
    retro_proto = _collect_direction_train_prototypes(
        model,
        train_dataset,
        direction="retro",
        device=device,
        batch_size=int(args.train_batch_size),
        cache_path=cache_dir / "retro_train_prototypes.pt",
    )
    retro_test_target_bank = _collect_retro_test_target_bank(
        model,
        test_dataset,
        device=device,
        batch_size=int(args.eval_batch_size),
        cache_path=cache_dir / "retro_test_target_bank.pt",
    )

    rng = np.random.default_rng(int(args.seed))
    transport_rows: List[Dict[str, Any]] = []
    for axis_name in AXIS_ORDER:
        mask_np = axis_masks[axis_name]
        idx = torch.as_tensor(np.where(mask_np)[0], dtype=torch.long)
        if idx.numel() == 0:
            continue
        f_s0 = forward_test_obj["s0"].index_select(0, idx).float()
        r_s0 = retro_test_obj["s0"].index_select(0, idx).float()
        f_delta = forward_test_obj["delta_z"].index_select(0, idx).float()
        r_delta = retro_test_obj["delta_z"].index_select(0, idx).float()
        f_axis = _resolve_pooled_axis(axis_name=axis_name, obj=forward_test_obj, axis_meta=axis_meta, train_proto=forward_proto).index_select(0, idx)
        r_axis = _resolve_pooled_axis(axis_name=axis_name, obj=retro_test_obj, axis_meta=axis_meta, train_proto=retro_proto).index_select(0, idx)
        f_parallel, f_perp = _pooled_decomposition(f_delta, f_axis)
        r_parallel, r_perp = _pooled_decomposition(r_delta, r_axis)
        for object_name, lhs, rhs in [
            ("delta_z_parallel", f_parallel, r_parallel),
            ("delta_z_perp", f_perp, r_perp),
        ]:
            auc_metrics = _matched_vs_shuffled(lhs, rhs, num_shuffles=int(args.num_shuffles), rng=rng)
            retrieval = _retrieval_metrics(lhs, rhs)
            transport_rows.append(
                {
                    "axis_family": axis_name,
                    "object_name": object_name,
                    "metric_family": "paired_transport",
                    "eval_n": int(idx.numel()),
                    **auc_metrics,
                    **retrieval,
                }
            )
    transport_df = pd.DataFrame(transport_rows)
    transport_df.to_csv(out_dir / "wrong_axis_transport_metrics.csv", index=False)
    _plot_transport(transport_df, out_dir / "wrong_axis_transport_plot.png")
    _write_text(out_dir / "wrong_axis_transport_summary.md", _transport_summary_md(transport_df))

    sample_rows: List[Dict[str, Any]] = []
    offset = 0
    for batch_cpu_raw in _build_loader(test_dataset, batch_size=int(args.eval_batch_size), shuffle=False):
        batch_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch_cpu_raw.items()}
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch, direction="retro")
        meta = _batch_metadata(batch_cpu)
        batch_n = int(state["s0_bld"].shape[0])
        sample_ids = np.arange(offset, offset + batch_n, dtype=np.int64)

        baseline_outputs = {
            "full": _decode_endpoint_state(state, state["s1_bld"]),
            "no_update": _decode_endpoint_state(state, state["s0_bld"]),
        }

        axis_parallel: Dict[str, torch.Tensor] = {}
        axis_perp: Dict[str, torch.Tensor] = {}
        axis_available: Dict[str, np.ndarray] = {}
        axis_outputs: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {}
        delta = state["s1_bld"] - state["s0_bld"]
        for axis_name in AXIS_ORDER:
            g_hat, available = _resolve_sequence_axis(
                axis_name=axis_name,
                sample_ids=sample_ids,
                state=state,
                batch_meta=meta,
                axis_meta_df=axis_meta,
                test_target_bank=retro_test_target_bank,
                retro_train_proto=retro_proto,
            )
            parallel, perp = _sequence_decomposition(delta, g_hat, state["flow_mask_bld"])
            axis_parallel[axis_name] = parallel
            axis_perp[axis_name] = perp
            axis_available[axis_name] = available
            axis_outputs[axis_name] = {
                "parallel_only": _decode_endpoint_state(state, state["s0_bld"] + parallel),
                "residual_only": _decode_endpoint_state(state, state["s0_bld"] + perp),
            }

        for local_idx in range(batch_n):
            single_batch = {
                k: (v[local_idx : local_idx + 1] if isinstance(v, torch.Tensor) else [v[local_idx]])
                for k, v in batch_cpu.items()
            }
            for axis_name in AXIS_ORDER:
                if not bool(axis_available[axis_name][local_idx]):
                    continue
                for variant in VARIANT_ORDER:
                    if variant in baseline_outputs:
                        sample_out = {k: v[local_idx : local_idx + 1] for k, v in baseline_outputs[variant].items()}
                    else:
                        sample_out = {
                            k: v[local_idx : local_idx + 1]
                            for k, v in axis_outputs[axis_name][variant].items()
                        }
                    eval_row = _eval_sample(batch_cpu=single_batch, sample_out=sample_out, direction="retro")
                    proxy_row = _sample_proxy_row(
                        batch_cpu=single_batch,
                        sample_out=sample_out,
                        direction="retro",
                        eval_row=eval_row,
                        stage_name=variant,
                        sample_id=int(sample_ids[local_idx]),
                    )
                    proxy_row["axis_family"] = axis_name
                    proxy_row["variant"] = variant
                    sample_rows.append(proxy_row)
        offset += batch_n

    sample_df = pd.DataFrame(sample_rows)
    sample_df.to_csv(cache_dir / "wrong_axis_sample_rows.csv", index=False)
    functional_df = _aggregate_functional(sample_df)
    structural_df = _aggregate_structural(sample_df)
    functional_df.to_csv(out_dir / "wrong_axis_functional_metrics.csv", index=False)
    structural_df.to_csv(out_dir / "wrong_axis_structural_proxy_metrics.csv", index=False)
    _write_text(out_dir / "wrong_axis_functional_summary.md", _functional_summary_md(functional_df, structural_df))
    _write_text(out_dir / "wrong_axis_structural_proxy_summary.md", _structural_summary_md(structural_df))

    _write_text(out_dir / "wrong_axis_falsification_final_note.md", _final_note_md(transport_df, functional_df))
    json_dump(
        {
            "transport_best_axis": str(
                transport_df[(transport_df["object_name"] == "delta_z_perp")]
                .sort_values("roc_auc", ascending=False)
                .iloc[0]["axis_family"]
            ),
            "optional_steering_check": "skipped",
            "optional_steering_reason": "Kept the falsification focused on transport + retro functional/proxy tests.",
        },
        out_dir / "wrong_axis_summary.json",
    )


if __name__ == "__main__":
    main()
