from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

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
    ensure_dir,
    json_dump,
    load_h5_dataset,
    load_model,
    markdown_table,
)
from analysis.readout.eval_parallel_vs_residual import _eval_sample, _move_batch_to_device  # noqa: E402
from analysis.readout.local_subspace_steering import _render_panel, _stack_images, _tensor_graph_to_mol  # noqa: E402
from analysis.readout.morphology_decomposition import (  # noqa: E402
    _batch_morphology_masks,
    _bond_bucket,
    _graph_sets,
    _proxy_row,
    _single_sample_batch,
    _source_target_tensors,
    _with_masks,
)
from analysis.readout.selective_ablation import _decode_endpoint_state, _extract_direction_state  # noqa: E402


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_center_prior_steering"
ALPHAS = (-0.5, -0.25, 0.0, 0.25, 0.5)
RANKS = (4, 8, 16)
TARGETS = (
    ("global", "all"),
    ("reaction_class", "3"),
    ("reaction_class", "6"),
    ("bond_edit_count_bucket", "3+"),
)
CONTROL_MASKS = ("true_center", "random_noncenter", "shuffled_center", "same_class_wrong_center", "no_mask_global")
PRIMARY_EVAL_SPECS = (
    "global_all_center_only_pca_r16",
    "global_all_center_vs_noncenter_contrastive_r16",
    "reaction_class_3_center_only_pca_r16",
    "reaction_class_6_center_only_pca_r16",
    "bond_edit_count_bucket_3plus_center_only_pca_r16",
)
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


@dataclass
class CenterPriorSubspace:
    spec_id: str
    method: str
    target_type: str
    target_value: str
    rank: int
    basis: np.ndarray
    num_fit_vectors: int
    fit_source: str
    notes: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reaction-center spatial-prior steering for ΔH_perp.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--train-batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--max-train-samples", type=int, default=0, help="0 means full train split.")
    parser.add_argument("--max-test-samples", type=int, default=0, help="0 means full test split.")
    parser.add_argument("--directions", type=str, default="retro", help="Comma-separated directions. Default: retro.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--viz-examples", type=int, default=8)
    return parser.parse_args()


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _selected_dataset(dataset, max_samples: int):
    if int(max_samples) <= 0 or int(max_samples) >= len(dataset):
        return dataset, list(range(len(dataset)))
    idx = list(range(int(max_samples)))
    return Subset(dataset, idx), idx


def _target_match(target_type: str, target_value: str, reaction_class: int, bucket: str) -> bool:
    if target_type == "global":
        return True
    if target_type == "reaction_class":
        return str(int(reaction_class)) == str(target_value)
    if target_type == "bond_edit_count_bucket":
        return str(bucket) == str(target_value)
    raise ValueError(f"Unsupported target_type={target_type!r}")


def _safe_id(*parts: Any) -> str:
    return "_".join(str(p).replace("+", "plus").replace("=", "_").replace(" ", "_") for p in parts)


def _fit_pca_basis(x: np.ndarray, rank: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError("Cannot fit PCA basis on empty array.")
    arr = arr - arr.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(arr, full_matrices=False)
    basis = vt[: int(rank)].T.astype(np.float32)
    # SVD vectors are already orthonormal, but QR protects against rank-deficient edge cases.
    q, _ = np.linalg.qr(basis)
    return q[:, : int(rank)].astype(np.float32)


def _empty_vec_lists() -> Dict[tuple[str, str], List[np.ndarray]]:
    return {(str(t), str(v)): [] for t, v in TARGETS}


@torch.no_grad()
def _collect_train_vectors(
    *,
    model: torch.nn.Module,
    dataset,
    sample_index: Sequence[int],
    device: torch.device,
    batch_size: int,
) -> tuple[Dict[tuple[str, str], List[np.ndarray]], Dict[tuple[str, str], List[np.ndarray]], pd.DataFrame]:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    center_vectors = _empty_vec_lists()
    contrast_vectors = _empty_vec_lists()
    meta_rows: List[Dict[str, Any]] = []
    offset = 0
    for batch_cpu_raw in loader:
        batch_cpu = _with_masks({k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch_cpu_raw.items()})
        batch_gpu = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch_gpu, direction="retro")
        masks = _batch_morphology_masks(batch_cpu, state, "retro")
        delta = state["delta_perp_bld"].detach().cpu().float()
        active = masks["active"]
        center = masks["overlap"]["center_all"]
        noncenter = active & (~center)
        batch_n = int(delta.shape[0])
        sample_ids = sample_index[offset : offset + batch_n]
        offset += batch_n
        source_bond, target_bond, source_element, target_element = _source_target_tensors(batch_cpu, "retro")
        for j, sid in enumerate(sample_ids):
            gt = _graph_sets(source_bond[j], target_bond[j], source_element=source_element[j], target_element=target_element[j])
            bucket = _bond_bucket(int(gt["edit_count"]))
            rc = int(batch_cpu["rxn_type"][j].item())
            c_mask = center[j]
            n_mask = noncenter[j]
            c_vec = delta[j, c_mask]
            n_vec = delta[j, n_mask]
            meta_rows.append(
                {
                    "sample_id": int(sid),
                    "reaction_class": rc,
                    "bond_edit_count_bucket": bucket,
                    "center_tokens": int(c_mask.sum().item()),
                    "noncenter_tokens": int(n_mask.sum().item()),
                }
            )
            if c_vec.numel() == 0:
                continue
            c_np = c_vec.numpy().astype(np.float32)
            c_mean = c_np.mean(axis=0)
            contrast_np = None
            if n_vec.numel() > 0:
                contrast_np = (c_mean - n_vec.numpy().astype(np.float32).mean(axis=0)).astype(np.float32)
            for target_type, target_value in TARGETS:
                if not _target_match(str(target_type), str(target_value), rc, bucket):
                    continue
                center_vectors[(str(target_type), str(target_value))].append(c_np)
                if contrast_np is not None:
                    contrast_vectors[(str(target_type), str(target_value))].append(contrast_np[None, :])
    return center_vectors, contrast_vectors, pd.DataFrame(meta_rows)


def _build_subspaces(
    center_vectors: Dict[tuple[str, str], List[np.ndarray]],
    contrast_vectors: Dict[tuple[str, str], List[np.ndarray]],
) -> List[CenterPriorSubspace]:
    specs: List[CenterPriorSubspace] = []
    for target_type, target_value in TARGETS:
        key = (str(target_type), str(target_value))
        target_part = _safe_id(target_type, target_value)
        center_arr = np.concatenate(center_vectors[key], axis=0) if center_vectors[key] else np.zeros((0, 256), dtype=np.float32)
        contrast_arr = np.concatenate(contrast_vectors[key], axis=0) if contrast_vectors[key] else np.zeros((0, 256), dtype=np.float32)
        for rank in RANKS:
            if center_arr.shape[0] >= rank:
                specs.append(
                    CenterPriorSubspace(
                        spec_id=f"{target_part}_center_only_pca_r{rank}",
                        method="center_only_pca",
                        target_type=str(target_type),
                        target_value=str(target_value),
                        rank=int(rank),
                        basis=_fit_pca_basis(center_arr, rank),
                        num_fit_vectors=int(center_arr.shape[0]),
                        fit_source="retro_train_delta_perp_true_center_tokens",
                        notes="PCA/SVD over ΔH_perp vectors on true reaction-center tokens.",
                    )
                )
            if contrast_arr.shape[0] >= rank:
                specs.append(
                    CenterPriorSubspace(
                        spec_id=f"{target_part}_center_vs_noncenter_contrastive_r{rank}",
                        method="center_vs_noncenter_contrastive",
                        target_type=str(target_type),
                        target_value=str(target_value),
                        rank=int(rank),
                        basis=_fit_pca_basis(contrast_arr, rank),
                        num_fit_vectors=int(contrast_arr.shape[0]),
                        fit_source="retro_train_delta_perp_center_minus_noncenter_mean",
                        notes="PCA/SVD over per-sample center-minus-noncenter ΔH_perp mean vectors.",
                    )
                )
        if str(target_type) == "reaction_class" and str(target_value) in {"3", "6"}:
            for rank in RANKS:
                if center_arr.shape[0] >= rank:
                    specs.append(
                        CenterPriorSubspace(
                            spec_id=f"{target_part}_class_conditioned_center_pca_r{rank}",
                            method="class_conditioned_center_pca",
                            target_type=str(target_type),
                            target_value=str(target_value),
                            rank=int(rank),
                            basis=_fit_pca_basis(center_arr, rank),
                            num_fit_vectors=int(center_arr.shape[0]),
                            fit_source="retro_train_delta_perp_true_center_tokens",
                            notes="Class-conditioned center-only PCA requested for reaction_class 3/6.",
                        )
                    )
    return specs


def _subspace_metadata(specs: Sequence[CenterPriorSubspace]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "spec_id": s.spec_id,
                "method": s.method,
                "target_type": s.target_type,
                "target_value": s.target_value,
                "rank": int(s.rank),
                "num_fit_vectors": int(s.num_fit_vectors),
                "fit_source": s.fit_source,
                "notes": s.notes,
            }
            for s in specs
        ]
    )


def _build_subspace_summary(meta: pd.DataFrame, train_meta: pd.DataFrame, eval_specs: Sequence[str]) -> str:
    rows = [
        [r.spec_id, r.method, r.target_type, r.target_value, int(r.rank), int(r.num_fit_vectors)]
        for r in meta.itertuples(index=False)
    ]
    counts = train_meta.groupby("reaction_class")["sample_id"].count().sort_index()
    count_rows = [[int(k), int(v)] for k, v in counts.items()]
    return "\n".join(
        [
            "# Center Prior Subspace Summary",
            "",
            "- 数据源：trusted original USPTO-50K train H5；subspaces fitted only on RETRO train `ΔH_perp`。",
            "- 所有请求的 ranks 4/8/16 都已拟合并写入 metadata；full official steering eval 使用 primary panel，避免 controls 变成过宽 sweep。",
            "- Primary eval specs: " + ", ".join(f"`{x}`" for x in eval_specs),
            "",
            "## Train Reaction-Class Counts",
            "",
            markdown_table(["Reaction Class", "Train Samples"], count_rows),
            "",
            "## Subspaces",
            "",
            markdown_table(["Spec", "Method", "Target Type", "Target", "Rank", "Fit Vectors"], rows),
        ]
    ) + "\n"


def _projection(x_bld: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    coeff = torch.matmul(x_bld, basis)
    return torch.matmul(coeff, basis.transpose(0, 1))


def _precompute_center_mask_bank(dataset, direction: str) -> Dict[str, Any]:
    masks: List[torch.Tensor] = []
    classes: List[int] = []
    buckets: List[str] = []
    by_class: Dict[int, List[int]] = {}
    for sid in range(len(dataset)):
        item = dataset[sid]
        batch = _with_masks({k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else [v]) for k, v in item.items()})
        keys = _direction_keys(direction)
        source_bond = batch[f"{keys['anchor_which']}_bond"][0]
        target_bond = batch[f"{keys['target_which']}_bond"][0]
        source_element = batch[f"{keys['anchor_which']}_element"][0]
        target_element = batch[f"{keys['target_which']}_element"][0]
        active = ((source_element > 0) | (target_element > 0)).bool()
        src = source_bond.numpy().astype(np.int16)
        tgt = target_bond.numpy().astype(np.int16)
        center_np = np.zeros(src.shape[0], dtype=bool)
        valid = active.numpy().astype(bool)
        for i in range(src.shape[0]):
            if not valid[i]:
                continue
            for j in range(i + 1, src.shape[0]):
                if valid[j] and int(src[i, j]) != int(tgt[i, j]):
                    center_np[i] = True
                    center_np[j] = True
        masks.append(torch.as_tensor(center_np, dtype=torch.bool))
        rc = int(batch["rxn_type"][0].item())
        gt = _graph_sets(source_bond, target_bond, source_element=source_element, target_element=target_element)
        bucket = _bond_bucket(int(gt["edit_count"]))
        classes.append(rc)
        buckets.append(bucket)
        by_class.setdefault(rc, []).append(sid)
    return {"masks": masks, "classes": classes, "buckets": buckets, "by_class": by_class}


def _random_noncenter_mask(active: torch.Tensor, center: torch.Tensor, sample_id: int, seed: int) -> torch.Tensor:
    out = torch.zeros_like(center)
    active_cpu = active.detach().cpu().bool()
    center_cpu = center.detach().cpu().bool()
    candidates = torch.where(active_cpu & (~center_cpu))[0].numpy().tolist()
    k = int(center_cpu.sum().item())
    if k <= 0 or not candidates:
        return out
    rng = np.random.default_rng(int(seed) + int(sample_id) * 1009)
    chosen = rng.choice(candidates, size=min(k, len(candidates)), replace=False)
    out[torch.as_tensor(chosen, device=out.device, dtype=torch.long)] = True
    return out


def _control_masks_for_batch(
    *,
    masks: Dict[str, Any],
    sample_ids: Sequence[int],
    batch_cpu: Dict[str, Any],
    bank: Dict[str, Any],
    seed: int,
) -> Dict[str, torch.Tensor]:
    active = masks["active"].bool()
    center = masks["overlap"]["center_all"].bool()
    batch_n, length = center.shape
    controls: Dict[str, torch.Tensor] = {"true_center": center.clone(), "no_mask_global": active.clone()}
    random_rows = []
    shuffled_rows = []
    same_class_rows = []
    for j, sid in enumerate(sample_ids):
        random_rows.append(_random_noncenter_mask(active[j], center[j], int(sid), seed))
        shuffled_id = (int(sid) + 7919) % len(bank["masks"])
        shuffled = bank["masks"][shuffled_id][:length].clone() & active[j].cpu()
        shuffled_rows.append(shuffled)
        rc = int(batch_cpu["rxn_type"][j].item())
        same_ids = bank["by_class"].get(rc, [])
        if len(same_ids) > 1:
            pos = same_ids.index(int(sid)) if int(sid) in same_ids else 0
            wrong_id = same_ids[(pos + 1) % len(same_ids)]
        else:
            wrong_id = shuffled_id
        same = bank["masks"][wrong_id][:length].clone() & active[j].cpu()
        same_class_rows.append(same)
    controls["random_noncenter"] = torch.stack(random_rows, dim=0).to(center.device)
    controls["shuffled_center"] = torch.stack(shuffled_rows, dim=0).to(center.device)
    controls["same_class_wrong_center"] = torch.stack(same_class_rows, dim=0).to(center.device)
    return controls


def _empty_counter() -> Dict[str, float]:
    out = {"num_samples": 0.0}
    for col in METRIC_COLS:
        out[col] = 0.0
    return out


def _update_counter(counter: Dict[str, float], row: Dict[str, Any]) -> None:
    counter["num_samples"] += 1.0
    for col in METRIC_COLS:
        counter[col] += float(row[col])


def _counter_to_row(counter: Dict[str, float], meta: Dict[str, Any]) -> Dict[str, Any]:
    n = max(1.0, float(counter["num_samples"]))
    return {
        **meta,
        "num_samples": int(counter["num_samples"]),
        "official_accuracy": counter["official_correct"] / n,
        "invalid_rate": counter["invalid_output"] / n,
        "source_equal_rate": counter["source_equal_output"] / n,
        "zero_edit_rate": counter["zero_edit_output"] / n,
        "edit_count_match_rate": counter["edit_count_match"] / n,
        "edit_pair_f1": counter["edit_pair_f1"] / n,
        "formed_f1": counter["formed_f1"] / n,
        "broken_f1": counter["broken_f1"] / n,
        "center_atom_f1": counter["center_atom_f1"] / n,
    }


def _spec_meta(spec: CenterPriorSubspace) -> Dict[str, Any]:
    return {
        "spec_id": spec.spec_id,
        "method": spec.method,
        "target_type": spec.target_type,
        "target_value": spec.target_value,
        "rank": int(spec.rank),
    }


@torch.no_grad()
def _run_steering_eval(
    *,
    model: torch.nn.Module,
    dataset,
    sample_index: Sequence[int],
    direction: str,
    specs: Sequence[CenterPriorSubspace],
    bank: Dict[str, Any],
    device: torch.device,
    batch_size: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    global_counters: Dict[tuple[Any, ...], Dict[str, float]] = {}
    grouped_counters: Dict[tuple[Any, ...], Dict[str, float]] = {}
    viz_rows: List[Dict[str, Any]] = []
    viz_spec_id = specs[0].spec_id if specs else ""
    offset = 0
    for batch_cpu_raw in loader:
        batch_cpu = _with_masks({k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch_cpu_raw.items()})
        batch_gpu = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch_gpu, direction=direction)
        masks = _batch_morphology_masks(batch_cpu, state, direction)
        controls = _control_masks_for_batch(masks=masks, sample_ids=sample_index[offset : offset + int(state["s0_bld"].shape[0])], batch_cpu=batch_cpu, bank=bank, seed=seed)
        batch_n = int(state["s0_bld"].shape[0])
        sample_ids = sample_index[offset : offset + batch_n]
        offset += batch_n
        for spec in specs:
            basis = torch.as_tensor(spec.basis, device=device, dtype=state["delta_perp_bld"].dtype)
            proj = _projection(state["delta_perp_bld"], basis)
            for control_name in CONTROL_MASKS:
                spatial = controls[control_name].to(device=device, dtype=state["delta_perp_bld"].dtype).unsqueeze(-1)
                for alpha in ALPHAS:
                    delta_prime = state["delta_perp_bld"] + float(alpha) * spatial * proj
                    endpoint = state["s0_bld"] + state["delta_parallel_bld"] + delta_prime
                    sample_out = _decode_endpoint_state(state, endpoint)
                    for j in range(batch_n):
                        single_batch = _single_sample_batch(batch_cpu, j)
                        single_out = {k: v[j : j + 1] for k, v in sample_out.items()}
                        eval_row = _eval_sample(batch_cpu=single_batch, sample_out=single_out, direction=direction)
                        proxy = _proxy_row(
                            batch_cpu=single_batch,
                            sample_out=single_out,
                            direction=direction,
                            eval_row=eval_row,
                            sample_id=int(sample_ids[j]),
                            variant_family="center_prior_steering",
                            variant=control_name,
                            component_space=spec.spec_id,
                            alpha=float(alpha),
                        )
                        rc = int(single_batch["rxn_type"][0].item())
                        bucket = str(proxy["bond_edit_count_bucket"])
                        base_key = (direction, spec.spec_id, control_name, float(alpha))
                        if base_key not in global_counters:
                            global_counters[base_key] = _empty_counter()
                        _update_counter(global_counters[base_key], proxy)
                        for group_type, group_value in [("reaction_class", str(rc)), ("bond_edit_count_bucket", bucket)]:
                            gkey = (direction, spec.spec_id, control_name, float(alpha), group_type, group_value)
                            if gkey not in grouped_counters:
                                grouped_counters[gkey] = _empty_counter()
                            _update_counter(grouped_counters[gkey], proxy)
                        target_group = "target" if _target_match(spec.target_type, spec.target_value, rc, bucket) else "non_target"
                        tgkey = (direction, spec.spec_id, control_name, float(alpha), "target_membership", target_group)
                        if tgkey not in grouped_counters:
                            grouped_counters[tgkey] = _empty_counter()
                        _update_counter(grouped_counters[tgkey], proxy)
                        if spec.spec_id == viz_spec_id and control_name in {"true_center", "random_noncenter"} and float(alpha) in {-0.5, 0.0, 0.5}:
                            viz_rows.append(
                                {
                                    "sample_id": int(sample_ids[j]),
                                    "direction": direction,
                                    "spec_id": spec.spec_id,
                                    "control_mask": control_name,
                                    "alpha": float(alpha),
                                    "reaction_class": rc,
                                    "bond_edit_count_bucket": bucket,
                                    "official_correct": int(proxy["official_correct"]),
                                    "edit_pair_f1": float(proxy["edit_pair_f1"]),
                                    "formed_f1": float(proxy["formed_f1"]),
                                    "broken_f1": float(proxy["broken_f1"]),
                                    "center_atom_f1": float(proxy["center_atom_f1"]),
                                    "pred_smiles": str(proxy["pred_smiles"]),
                                }
                            )
    spec_map = {s.spec_id: s for s in specs}
    global_rows = []
    for (direction_name, spec_id, control_name, alpha), ctr in global_counters.items():
        global_rows.append(
            _counter_to_row(
                ctr,
                {
                    "direction": direction_name,
                    **_spec_meta(spec_map[spec_id]),
                    "control_mask": control_name,
                    "alpha": alpha,
                },
            )
        )
    grouped_rows = []
    for (direction_name, spec_id, control_name, alpha, group_type, group_value), ctr in grouped_counters.items():
        grouped_rows.append(
            _counter_to_row(
                ctr,
                {
                    "direction": direction_name,
                    **_spec_meta(spec_map[spec_id]),
                    "control_mask": control_name,
                    "alpha": alpha,
                    "group_type": group_type,
                    "group_value": group_value,
                },
            )
        )
    return pd.DataFrame(global_rows), pd.DataFrame(grouped_rows), pd.DataFrame(viz_rows)


def _add_deltas(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    key_cols = [c for c in ["direction", "spec_id", "control_mask", "group_type", "group_value"] if c in out.columns]
    metrics = ["official_accuracy", "edit_pair_f1", "formed_f1", "broken_f1", "center_atom_f1"]
    base = out[out["alpha"] == 0.0][key_cols + metrics].rename(columns={m: f"{m}_alpha0" for m in metrics})
    out = out.merge(base, on=key_cols, how="left")
    for m in metrics:
        out[f"{m}_delta_vs_alpha0"] = out[m] - out[f"{m}_alpha0"]
    return out


def _build_steering_summary(df: pd.DataFrame) -> str:
    true = df[df["control_mask"] == "true_center"].copy()
    rows = []
    for _, r in true.sort_values(["spec_id", "alpha"]).iterrows():
        if float(r["alpha"]) not in {-0.5, 0.0, 0.5}:
            continue
        rows.append(
            [
                r["spec_id"],
                f"{r['alpha']:+.2f}",
                f"{r['official_accuracy']:.4f}",
                f"{r['edit_pair_f1_delta_vs_alpha0']:+.4f}",
                f"{r['formed_f1_delta_vs_alpha0']:+.4f}",
                f"{r['center_atom_f1_delta_vs_alpha0']:+.4f}",
            ]
        )
    return "\n".join(
        [
            "# Center Prior Steering Summary",
            "",
            "- Intervention: `ΔH_perp' = ΔH_perp + alpha * M_center * P_U(ΔH_perp)`；decoder state `S0 + Δz_parallel + ΔH_perp'`。",
            "- This table shows true-center mask only; full controls are in `center_prior_control_metrics.csv`.",
            "",
            markdown_table(["Spec", "Alpha", "Official", "Δ Edit F1", "Δ Formed F1", "Δ Center F1"], rows),
        ]
    ) + "\n"


def _build_control_summary(df: pd.DataFrame) -> str:
    focus = df[df["alpha"].isin([-0.5, 0.5])].copy()
    rows = []
    for (spec_id, alpha), sub in focus.groupby(["spec_id", "alpha"]):
        true = sub[sub["control_mask"] == "true_center"]
        random = sub[sub["control_mask"] == "random_noncenter"]
        global_mask = sub[sub["control_mask"] == "no_mask_global"]
        if true.empty or random.empty:
            continue
        t = true.iloc[0]
        rnd = random.iloc[0]
        glob = global_mask.iloc[0] if not global_mask.empty else rnd
        rows.append(
            [
                spec_id,
                f"{float(alpha):+.2f}",
                f"{t['center_atom_f1_delta_vs_alpha0']:+.4f}",
                f"{rnd['center_atom_f1_delta_vs_alpha0']:+.4f}",
                f"{(t['center_atom_f1_delta_vs_alpha0'] - rnd['center_atom_f1_delta_vs_alpha0']):+.4f}",
                f"{t['formed_f1_delta_vs_alpha0']:+.4f}",
                f"{glob['formed_f1_delta_vs_alpha0']:+.4f}",
            ]
        )
    return "\n".join(
        [
            "# Center Prior Control Summary",
            "",
            "- Controls: random non-center positions, shuffled center positions, same-class wrong center positions, and no-mask global application.",
            "- Positive true-vs-random gap means the true reaction-center spatial prior produces a larger proxy change than random non-center placement.",
            "",
            markdown_table(["Spec", "Alpha", "True ΔCenter", "Random ΔCenter", "True-Random Gap", "True ΔFormed", "Global ΔFormed"], rows),
        ]
    ) + "\n"


def _build_grouped_summary(grouped: pd.DataFrame) -> str:
    lines = ["# Center Prior Grouped Summary", ""]
    for group_type, group_value in [("reaction_class", "3"), ("reaction_class", "6"), ("bond_edit_count_bucket", "3+")]:
        sub = grouped[(grouped["group_type"] == group_type) & (grouped["group_value"].astype(str) == str(group_value)) & (grouped["control_mask"] == "true_center") & (grouped["alpha"].isin([-0.5, 0.5]))].copy()
        lines.append(f"## {group_type}={group_value}")
        if sub.empty:
            lines.append("- no rows")
            continue
        top = sub.sort_values("formed_f1_delta_vs_alpha0", key=lambda s: s.abs(), ascending=False).head(5)
        for _, r in top.iterrows():
            lines.append(
                f"- `{r['spec_id']}` alpha `{float(r['alpha']):+.2f}`: official Δ `{r['official_accuracy_delta_vs_alpha0']:+.4f}`, edit Δ `{r['edit_pair_f1_delta_vs_alpha0']:+.4f}`, formed Δ `{r['formed_f1_delta_vs_alpha0']:+.4f}`, center Δ `{r['center_atom_f1_delta_vs_alpha0']:+.4f}`."
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _make_visualizations(dataset, viz_df: pd.DataFrame, output_dir: Path, max_examples: int) -> pd.DataFrame:
    from rdkit import Chem
    from PIL import Image, ImageDraw, ImageFont

    fig_dir = ensure_dir(output_dir / "figures")
    if viz_df.empty:
        return pd.DataFrame()
    pivot = viz_df.pivot_table(
        index=["sample_id", "direction", "spec_id"],
        columns=["control_mask", "alpha"],
        values=["pred_smiles", "edit_pair_f1", "formed_f1", "center_atom_f1"],
        aggfunc="first",
    )
    rows = []
    for idx, row in pivot.iterrows():
        sid, direction, spec_id = idx
        try:
            base_center = float(row[("center_atom_f1", "true_center", 0.0)])
            true_p = float(row[("center_atom_f1", "true_center", 0.5)])
            true_m = float(row[("center_atom_f1", "true_center", -0.5)])
            rand_p = float(row[("center_atom_f1", "random_noncenter", 0.5)])
            rand_m = float(row[("center_atom_f1", "random_noncenter", -0.5)])
            score = max(abs(true_p - base_center), abs(true_m - base_center)) - max(abs(rand_p - base_center), abs(rand_m - base_center))
        except Exception:
            continue
        if score <= 0:
            continue
        rows.append({"sample_id": int(sid), "direction": direction, "spec_id": spec_id, "score": float(score)})
    pick = pd.DataFrame(rows).sort_values("score", ascending=False).head(int(max_examples)) if rows else pd.DataFrame()
    manifest: List[Dict[str, Any]] = []
    for _, rec in pick.iterrows():
        sid = int(rec["sample_id"])
        direction = str(rec["direction"])
        spec_id = str(rec["spec_id"])
        item = dataset[sid]
        batch = _with_masks({k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else [v]) for k, v in item.items()})
        keys = _direction_keys(direction)
        source_mol, source_map, _ = _tensor_graph_to_mol(
            element=batch[f"{keys['anchor_which']}_element"][0],
            bond=batch[f"{keys['anchor_which']}_bond"][0],
            aroma=batch[f"{keys['anchor_which']}_aroma"][0],
            charge=batch[f"{keys['anchor_which']}_charge"][0],
            mask=batch[f"{keys['anchor_which']}_element"][0].eq(0),
        )
        target_mol, target_map, _ = _tensor_graph_to_mol(
            element=batch[f"{keys['target_which']}_element"][0],
            bond=batch[f"{keys['target_which']}_bond"][0],
            aroma=batch[f"{keys['target_which']}_aroma"][0],
            charge=batch[f"{keys['target_which']}_charge"][0],
            mask=batch[f"{keys['target_which']}_element"][0].eq(0),
        )
        center_bank = _precompute_center_mask_bank(Subset(dataset, [sid]), direction)
        center_atoms = torch.where(center_bank["masks"][0])[0].tolist()

        def _mapped(mapping: Dict[int, int]) -> List[int]:
            return [mapping[int(i)] for i in center_atoms if int(i) in mapping]

        sub = viz_df[(viz_df["sample_id"] == sid) & (viz_df["direction"] == direction) & (viz_df["spec_id"] == spec_id)]
        vals = {(r.control_mask, float(r.alpha)): r for r in sub.itertuples(index=False)}

        panels = [
            _render_panel(f"{direction} source", source_mol, highlight_atoms=_mapped(source_map), legend="true center"),
            _render_panel("GT target", target_mol, highlight_atoms=_mapped(target_map), legend=spec_id[:34]),
        ]
        for label, key in [
            ("alpha=0 baseline", ("true_center", 0.0)),
            ("true center alpha=-0.5", ("true_center", -0.5)),
            ("true center alpha=+0.5", ("true_center", 0.5)),
            ("random noncenter alpha=+0.5", ("random_noncenter", 0.5)),
        ]:
            row = vals.get(key)
            mol = Chem.MolFromSmiles(str(row.pred_smiles)) if row is not None else None
            legend = "" if row is None else f"edit={float(row.edit_pair_f1):.2f} center={float(row.center_atom_f1):.2f}"
            panels.append(_render_panel(label, mol, legend=legend))
        summary = Image.new("RGB", (320, 260), "white")
        draw = ImageDraw.Draw(summary)
        font = ImageFont.load_default()
        y = 10
        for line in [f"sample={sid}", f"direction={direction}", f"spec={spec_id}", f"score={float(rec['score']):.3f}"]:
            draw.text((10, y), line, fill="black", font=font)
            y += 18
        panels.append(summary)
        fig = _stack_images(panels, cols=3)
        fig_path = fig_dir / f"{direction}_center_prior_sample_{sid}.png"
        fig.save(fig_path)
        manifest.append({"sample_id": sid, "direction": direction, "spec_id": spec_id, "score": float(rec["score"]), "figure_path": str(fig_path)})
    return pd.DataFrame(manifest)


def _build_visualization_summary(manifest: pd.DataFrame) -> str:
    if manifest.empty:
        return "# Center Prior Visualization Summary\n\nNo clean visualization candidates were found.\n"
    rows = [[r.direction, int(r.sample_id), r.spec_id, f"{r.score:.3f}", r.figure_path] for r in manifest.itertuples(index=False)]
    return "\n".join(
        [
            "# Center Prior Visualization Summary",
            "",
            "- Figures show source, GT target, alpha=0 baseline, true-center alpha +/-0.5, and random non-center alpha +0.5.",
            "",
            markdown_table(["Direction", "Sample", "Spec", "Score", "Figure"], rows),
        ]
    ) + "\n"


def _build_final_note(metrics: pd.DataFrame, grouped: pd.DataFrame, directions: Sequence[str]) -> str:
    true = metrics[metrics["control_mask"] == "true_center"].copy()
    rows = []
    for spec_id, sub in true.groupby("spec_id"):
        neg = sub[sub["alpha"] == -0.5]
        pos = sub[sub["alpha"] == 0.5]
        if neg.empty or pos.empty:
            continue
        n = neg.iloc[0]
        p = pos.iloc[0]
        rows.append([spec_id, f"{n['formed_f1_delta_vs_alpha0']:+.4f}", f"{p['formed_f1_delta_vs_alpha0']:+.4f}", f"{n['center_atom_f1_delta_vs_alpha0']:+.4f}", f"{p['center_atom_f1_delta_vs_alpha0']:+.4f}", f"{n['official_accuracy_delta_vs_alpha0']:+.4f}", f"{p['official_accuracy_delta_vs_alpha0']:+.4f}"])
    best = true[true["alpha"].isin([-0.5, 0.5])].copy()
    if not best.empty:
        best["abs_center"] = best["center_atom_f1_delta_vs_alpha0"].abs()
        top = best.sort_values("abs_center", ascending=False).iloc[0]
        top_line = f"最大 true-center center-F1 change 来自 `{top['spec_id']}` alpha `{float(top['alpha']):+.2f}`：center Δ `{top['center_atom_f1_delta_vs_alpha0']:+.4f}`，formed Δ `{top['formed_f1_delta_vs_alpha0']:+.4f}`。"
    else:
        top_line = "No nonzero alpha rows available."
    return "\n".join(
        [
            "# Center Prior Steering Final Note",
            "",
            "- 数据源：trusted original USPTO-50K H5 / official eval path only；未使用 Schneider/TPL；未 retrain。",
            f"- Directions run: `{', '.join(directions)}`。",
            "- Full subspace metadata includes ranks 4/8/16; official steering eval uses the documented primary panel in the subspace summary.",
            "",
            "## True-Center Steering Effects",
            "",
            markdown_table(["Spec", "alpha -0.5 ΔFormed", "alpha +0.5 ΔFormed", "alpha -0.5 ΔCenter", "alpha +0.5 ΔCenter", "alpha -0.5 ΔOfficial", "alpha +0.5 ΔOfficial"], rows),
            "",
            "## Interpretation",
            "",
            f"- {top_line}",
            "- 如果 true-center rows 的 proxy changes consistently exceed random/wrong-center controls, reaction-center masks can be treated as a useful spatial prior for residual steering. If gaps are small, the residual code is center-dependent but not easily steerable by center masks alone.",
            "- 本实验只测试 local residual refinement steering；它不支持 arbitrary reaction control，也不改变 `Δz_parallel` family/program component。",
        ]
    ) + "\n"


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    device = torch.device(args.device)
    directions = tuple(d.strip().lower() for d in str(args.directions).split(",") if d.strip())
    model, _ = load_model(args.checkpoint, device)

    train_base = load_h5_dataset("train", args.h5_root)
    train_dataset, train_index = _selected_dataset(train_base, int(args.max_train_samples))
    center_vecs, contrast_vecs, train_meta = _collect_train_vectors(
        model=model,
        dataset=train_dataset,
        sample_index=train_index,
        device=device,
        batch_size=int(args.train_batch_size),
    )
    specs = _build_subspaces(center_vecs, contrast_vecs)
    meta = _subspace_metadata(specs)
    meta.to_csv(out_dir / "center_prior_subspace_metadata.csv", index=False)
    eval_specs = [s for s in specs if s.spec_id in set(PRIMARY_EVAL_SPECS)]
    _write_text(out_dir / "center_prior_subspace_summary.md", _build_subspace_summary(meta, train_meta, [s.spec_id for s in eval_specs]))

    test_base = load_h5_dataset("test", args.h5_root)
    test_dataset, test_index = _selected_dataset(test_base, int(args.max_test_samples))
    all_metrics: List[pd.DataFrame] = []
    all_grouped: List[pd.DataFrame] = []
    all_viz: List[pd.DataFrame] = []
    for direction in directions:
        bank = _precompute_center_mask_bank(test_base, direction)
        metrics, grouped, viz = _run_steering_eval(
            model=model,
            dataset=test_dataset,
            sample_index=test_index,
            direction=direction,
            specs=eval_specs,
            bank=bank,
            device=device,
            batch_size=int(args.eval_batch_size),
            seed=int(args.seed),
        )
        all_metrics.append(metrics)
        all_grouped.append(grouped)
        all_viz.append(viz)
    metrics_df = _add_deltas(pd.concat(all_metrics, ignore_index=True))
    grouped_df = _add_deltas(pd.concat(all_grouped, ignore_index=True))
    viz_df = pd.concat(all_viz, ignore_index=True) if all_viz else pd.DataFrame()

    steering_df = metrics_df[metrics_df["control_mask"] == "true_center"].copy()
    steering_df.to_csv(out_dir / "center_prior_steering_metrics.csv", index=False)
    _write_text(out_dir / "center_prior_steering_summary.md", _build_steering_summary(metrics_df))
    metrics_df.to_csv(out_dir / "center_prior_control_metrics.csv", index=False)
    _write_text(out_dir / "center_prior_control_summary.md", _build_control_summary(metrics_df))
    grouped_df.to_csv(out_dir / "center_prior_grouped_metrics.csv", index=False)
    _write_text(out_dir / "center_prior_grouped_summary.md", _build_grouped_summary(grouped_df))
    viz_df.to_csv(out_dir / "center_prior_visualization_candidates.csv", index=False)
    manifest = _make_visualizations(test_base, viz_df, out_dir, int(args.viz_examples))
    manifest.to_csv(out_dir / "center_prior_visualization_manifest.csv", index=False)
    _write_text(out_dir / "center_prior_visualization_summary.md", _build_visualization_summary(manifest))
    _write_text(out_dir / "center_prior_steering_final_note.md", _build_final_note(metrics_df, grouped_df, directions))
    json_dump(
        {
            "checkpoint": str(args.checkpoint),
            "h5_root": str(args.h5_root),
            "directions": list(directions),
            "train_samples": int(len(train_dataset)),
            "test_samples": int(len(test_dataset)),
            "num_subspaces": int(len(specs)),
            "num_eval_specs": int(len(eval_specs)),
            "eval_specs": [s.spec_id for s in eval_specs],
            "output_dir": str(out_dir),
        },
        out_dir / "center_prior_steering_summary.json",
    )
    print(f"Saved center-prior steering outputs to {out_dir}")


if __name__ == "__main__":
    main()
