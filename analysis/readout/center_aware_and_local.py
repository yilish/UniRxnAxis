from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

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
    ensure_dir,
    json_dump,
    markdown_table,
    load_h5_dataset,
    load_model,
)
from analysis.readout.lowrank_and_amplitude import (  # noqa: E402
    _fit_global_pca_subspace,
    _fit_random_subspace,
    _orthonormalize,
    _top_right_singular_vectors,
)
from analysis.readout.selective_ablation import (  # noqa: E402
    _batch_metadata,
    _build_loader,
    _decode_endpoint_state,
    _evaluate_correctness_batch,
    _extract_direction_state,
    _move_batch_to_device,
    _write_markdown,
)


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_center_aware_and_local"


@dataclass
class CenterBasisSpec:
    spec_id: str
    method_family: str
    control_type: str
    label_type: str
    target_value: Any
    rank: int
    basis: np.ndarray
    notes: str = ""


@dataclass
class TokenVariantSpec:
    target_name: str
    label_type: str
    target_value: Any
    basis: np.ndarray
    rank: int
    variant: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reaction-center-aware steering basis and local residualization.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--train-batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-train-per-rank", type=int, default=8)
    parser.add_argument("--unstable-threshold", type=int, default=50)
    parser.add_argument("--topk", type=int, default=4)
    return parser.parse_args()


def _labels_with_targets(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["merged12"] = out["reaction_class"].isin([1, 2]).astype(int)
    return out


def _empty_vec(dim: int) -> np.ndarray:
    return np.zeros(dim, dtype=np.float32)


@torch.no_grad()
def _collect_center_summary_features(
    model: torch.nn.Module,
    dataset,
    *,
    device: torch.device,
    batch_size: int,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    sample_id = 0
    dim: int | None = None
    for batch_cpu_raw in _build_loader(dataset, batch_size=batch_size, shuffle=False):
        batch_cpu = {
            k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in batch_cpu_raw.items()
        }
        if "src_mask" not in batch_cpu and "src_element" in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu and "tgt_element" in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch, direction="retro")
        delta = state["delta_perp_bld"].detach().cpu()
        active = state["flow_mask_bld"].squeeze(-1).detach().cpu().bool()
        meta = _batch_metadata(batch_cpu)
        center_mask = batch_cpu["delta_B"].ne(0)
        center_mask = (center_mask.any(dim=-1) | center_mask.any(dim=-2)).bool()
        center_active = center_mask & active
        noncenter_active = active & (~center_mask)
        if dim is None:
            dim = int(delta.shape[-1])
        batch_size_now = delta.shape[0]
        for j in range(batch_size_now):
            center_idx = center_active[j]
            noncenter_idx = noncenter_active[j]
            center_vecs = delta[j, center_idx]
            noncenter_vecs = delta[j, noncenter_idx]
            center_mean = center_vecs.mean(dim=0).numpy().astype(np.float32) if center_vecs.numel() > 0 else _empty_vec(dim)
            noncenter_mean = noncenter_vecs.mean(dim=0).numpy().astype(np.float32) if noncenter_vecs.numel() > 0 else _empty_vec(dim)
            rows.append(
                {
                    "sample_id": int(sample_id + j),
                    "reaction_class": int(meta["reaction_class"][j]),
                    "bond_edit_count_bucket": str(meta["bond_edit_count_bucket"][j]),
                    "merged12": int(meta["reaction_class"][j] in (1, 2)),
                    "center_count": int(center_idx.sum().item()),
                    "noncenter_count": int(noncenter_idx.sum().item()),
                    "center_feature": center_mean,
                    "noncenter_feature": noncenter_mean,
                    "contrast_feature": (center_mean - noncenter_mean).astype(np.float32),
                }
            )
        sample_id += batch_size_now
    return pd.DataFrame(rows)


def _fit_center_only_pca(train_df: pd.DataFrame, label_type: str, target_value: Any, rank: int) -> np.ndarray:
    sub = train_df[(train_df[label_type] == target_value) & (train_df["center_count"] > 0)].copy()
    x = np.stack(sub["center_feature"].to_numpy()).astype(np.float32)
    x = x - x.mean(axis=0, keepdims=True)
    return _top_right_singular_vectors(x, rank=rank)


def _fit_center_vs_noncenter_contrastive(train_df: pd.DataFrame, label_type: str, target_value: Any, rank: int) -> np.ndarray:
    sub = train_df[(train_df[label_type] == target_value) & (train_df["center_count"] > 0) & (train_df["noncenter_count"] > 0)].copy()
    x = np.stack(sub["contrast_feature"].to_numpy()).astype(np.float32)
    x = x - x.mean(axis=0, keepdims=True)
    return _top_right_singular_vectors(x, rank=rank)


def _fit_target_center_vs_other_center(train_df: pd.DataFrame, label_type: str, target_value: Any, rank: int) -> np.ndarray:
    pos = train_df[(train_df[label_type] == target_value) & (train_df["center_count"] > 0)].copy()
    neg = train_df[(train_df[label_type] != target_value) & (train_df["center_count"] > 0)].copy()
    x_pos = np.stack(pos["center_feature"].to_numpy()).astype(np.float32)
    x_neg = np.stack(neg["center_feature"].to_numpy()).astype(np.float32)
    mu_pos = x_pos.mean(axis=0)
    mu_neg = x_neg.mean(axis=0)
    d = mu_pos - mu_neg
    d_norm = float(np.linalg.norm(d))
    if not math.isfinite(d_norm) or d_norm <= 0:
        return _fit_center_only_pca(train_df, label_type, target_value, rank=rank)
    d = (d / d_norm).astype(np.float32)
    if int(rank) == 1:
        return _orthonormalize(d[:, None])
    resid = x_pos - mu_pos[None, :]
    resid = resid - np.outer(resid @ d, d)
    pcs = _top_right_singular_vectors(resid, rank=max(1, int(rank) - 1))
    basis = np.concatenate([d[:, None], pcs], axis=1)
    return _orthonormalize(basis[:, : int(rank)])


def _fit_basis(
    train_df: pd.DataFrame,
    *,
    method_family: str,
    label_type: str,
    target_value: Any,
    rank: int,
    seed: int,
    control_type: str,
) -> np.ndarray:
    df = train_df
    if str(control_type) == "shuffled":
        df = df.copy()
        shuffled = np.asarray(df[label_type].tolist(), dtype=object)
        np.random.default_rng(seed).shuffle(shuffled)
        df[label_type] = shuffled.tolist()

    if str(control_type) == "random":
        dim = int(np.stack(train_df["center_feature"].to_numpy()).shape[1])
        return _fit_random_subspace(dim, rank=rank, seed=seed)
    if str(control_type) == "global_center_pca":
        global_df = train_df[train_df["center_count"] > 0].copy()
        x = np.stack(global_df["center_feature"].to_numpy()).astype(np.float32)
        return _fit_global_pca_subspace(x, rank=rank)

    method = str(method_family)
    if method == "center_only_pca":
        return _fit_center_only_pca(df, label_type, target_value, rank=rank)
    if method == "center_vs_noncenter_contrastive":
        return _fit_center_vs_noncenter_contrastive(df, label_type, target_value, rank=rank)
    if method == "target_center_vs_other_center_discriminative":
        return _fit_target_center_vs_other_center(df, label_type, target_value, rank=rank)
    raise ValueError(f"Unsupported method_family={method!r}")


def _allowed_ranks(train_df: pd.DataFrame, label_type: str, target_value: Any, ranks: Sequence[int], min_train_per_rank: int) -> List[int]:
    count = int((train_df[label_type] == target_value).sum())
    return [int(r) for r in ranks if count >= int(min_train_per_rank) * int(r)]


def _make_center_specs(
    train_df: pd.DataFrame,
    *,
    target_defs: Sequence[tuple[str, Any]],
    method_families: Sequence[str],
    ranks: Sequence[int],
    include_controls: bool,
    seed: int,
    min_train_per_rank: int,
) -> List[CenterBasisSpec]:
    specs: List[CenterBasisSpec] = []
    for idx, (label_type, target_value) in enumerate(target_defs):
        for method_family in method_families:
            for rank in _allowed_ranks(train_df, label_type, target_value, ranks, min_train_per_rank):
                basis = _fit_basis(
                    train_df,
                    method_family=method_family,
                    label_type=label_type,
                    target_value=target_value,
                    rank=rank,
                    seed=seed + idx * 131 + rank,
                    control_type="learned",
                )
                specs.append(
                    CenterBasisSpec(
                        spec_id=f"{label_type}_{target_value}_{method_family}_r{rank}_learned",
                        method_family=method_family,
                        control_type="learned",
                        label_type=label_type,
                        target_value=target_value,
                        rank=int(rank),
                        basis=basis,
                        notes=method_family,
                    )
                )
                if not include_controls:
                    continue
                for ctrl in ("random", "shuffled", "global_center_pca"):
                    basis_ctrl = _fit_basis(
                        train_df,
                        method_family=method_family,
                        label_type=label_type,
                        target_value=target_value,
                        rank=rank,
                        seed=seed + 1000 + idx * 131 + rank,
                        control_type=ctrl,
                    )
                    specs.append(
                        CenterBasisSpec(
                            spec_id=f"{label_type}_{target_value}_{method_family}_r{rank}_{ctrl}",
                            method_family=method_family,
                            control_type=ctrl,
                            label_type=label_type,
                            target_value=target_value,
                            rank=int(rank),
                            basis=basis_ctrl,
                            notes=f"{method_family}:{ctrl}",
                        )
                    )
    return specs


def _make_control_specs_for_rows(
    train_df: pd.DataFrame,
    rows: Sequence[pd.Series],
    *,
    seed: int,
) -> List[CenterBasisSpec]:
    specs: List[CenterBasisSpec] = []
    for idx, row in enumerate(rows):
        label_type = str(row["label_type"])
        target_value = row["target_value"]
        method_family = str(row["method_family"])
        rank = int(row["rank"])
        for ctrl in ("random", "shuffled", "global_center_pca"):
            basis_ctrl = _fit_basis(
                train_df,
                method_family=method_family,
                label_type=label_type,
                target_value=target_value,
                rank=rank,
                seed=seed + 5000 + idx * 131 + rank,
                control_type=ctrl,
            )
            specs.append(
                CenterBasisSpec(
                    spec_id=f"{label_type}_{target_value}_{method_family}_r{rank}_{ctrl}",
                    method_family=method_family,
                    control_type=ctrl,
                    label_type=label_type,
                    target_value=target_value,
                    rank=rank,
                    basis=basis_ctrl,
                    notes=f"{method_family}:{ctrl}",
                )
            )
    return specs


def _empty_counts() -> Dict[str, int]:
    return {
        "n_total": 0,
        "n_target": 0,
        "n_other": 0,
        "full_total_correct": 0,
        "full_target_correct": 0,
        "full_other_correct": 0,
        "abl_total_correct": 0,
        "abl_target_correct": 0,
        "abl_other_correct": 0,
    }


def _subspace_projection(x_bld: torch.Tensor, mask_bld: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    coeff = torch.matmul(x_bld, basis)
    proj = torch.matmul(coeff, basis.transpose(0, 1))
    return proj * mask_bld


def _evaluate_center_specs(
    model: torch.nn.Module,
    dataset,
    *,
    specs: Sequence[CenterBasisSpec],
    device: torch.device,
    batch_size: int,
    add_control_gap: bool = True,
) -> pd.DataFrame:
    if not specs:
        return pd.DataFrame()
    counters = {spec.spec_id: _empty_counts() for spec in specs}
    full_total_correct = 0
    full_total_n = 0

    for batch_cpu_raw in _build_loader(dataset, batch_size=batch_size, shuffle=False):
        batch_cpu = {
            k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in batch_cpu_raw.items()
        }
        if "src_mask" not in batch_cpu and "src_element" in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu and "tgt_element" in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch, direction="retro")
        meta = _batch_metadata(batch_cpu)
        meta["merged12"] = [1 if int(x) in (1, 2) else 0 for x in meta["reaction_class"]]
        active = state["flow_mask_bld"].squeeze(-1).bool().cpu()
        center_mask = batch_cpu["delta_B"].ne(0)
        center_mask = (center_mask.any(dim=-1) | center_mask.any(dim=-2)).bool()
        center_active = (center_mask & active).to(state["delta_perp_bld"].device).unsqueeze(-1).float()

        full_out = _decode_endpoint_state(state, state["s1_bld"])
        full_correct = _evaluate_correctness_batch(batch_cpu, full_out, direction="retro")
        full_total_correct += int(sum(full_correct))
        full_total_n += int(len(full_correct))

        basis_cache: Dict[str, torch.Tensor] = {}
        proj_cache: Dict[str, torch.Tensor] = {}
        for spec in specs:
            basis_cache[spec.spec_id] = torch.as_tensor(
                spec.basis,
                device=state["delta_perp_bld"].device,
                dtype=state["delta_perp_bld"].dtype,
            )
            proj_cache[spec.spec_id] = _subspace_projection(state["delta_perp_bld"], center_active, basis_cache[spec.spec_id])

        for spec in specs:
            ctr = counters[spec.spec_id]
            values = meta[spec.label_type]
            on_mask = np.asarray([lbl == spec.target_value for lbl in values], dtype=bool)
            off_mask = ~on_mask
            ctr["n_total"] += len(full_correct)
            ctr["n_target"] += int(on_mask.sum())
            ctr["n_other"] += int(off_mask.sum())
            ctr["full_total_correct"] += int(sum(full_correct))
            ctr["full_target_correct"] += int(sum(full_correct[i] for i in range(len(full_correct)) if on_mask[i]))
            ctr["full_other_correct"] += int(sum(full_correct[i] for i in range(len(full_correct)) if off_mask[i]))

            delta_abl = state["delta_perp_bld"] - proj_cache[spec.spec_id]
            endpoint = state["s0_bld"] + state["delta_parallel_bld"] + delta_abl
            out = _decode_endpoint_state(state, endpoint)
            abl_correct = _evaluate_correctness_batch(batch_cpu, out, direction="retro")
            ctr["abl_total_correct"] += int(sum(abl_correct))
            ctr["abl_target_correct"] += int(sum(abl_correct[i] for i in range(len(abl_correct)) if on_mask[i]))
            ctr["abl_other_correct"] += int(sum(abl_correct[i] for i in range(len(abl_correct)) if off_mask[i]))

    def _acc(num: int, den: int) -> float:
        return float(num / den) if den > 0 else float("nan")

    full_acc = float(full_total_correct / max(1, full_total_n))
    rows: List[Dict[str, Any]] = []
    for spec in specs:
        ctr = counters[spec.spec_id]
        full_target = _acc(ctr["full_target_correct"], ctr["n_target"])
        full_other = _acc(ctr["full_other_correct"], ctr["n_other"])
        abl_target = _acc(ctr["abl_target_correct"], ctr["n_target"])
        abl_other = _acc(ctr["abl_other_correct"], ctr["n_other"])
        rows.append(
            {
                "spec_id": spec.spec_id,
                "method_family": spec.method_family,
                "control_type": spec.control_type,
                "label_type": spec.label_type,
                "target_value": spec.target_value,
                "rank": int(spec.rank),
                "notes": spec.notes,
                "full_accuracy": full_acc,
                "ablated_accuracy": _acc(ctr["abl_total_correct"], ctr["n_total"]),
                "full_target_accuracy": full_target,
                "ablated_target_accuracy": abl_target,
                "full_other_accuracy": full_other,
                "ablated_other_accuracy": abl_other,
                "drop_on_target": full_target - abl_target if math.isfinite(full_target) and math.isfinite(abl_target) else float("nan"),
                "drop_on_others": full_other - abl_other if math.isfinite(full_other) and math.isfinite(abl_other) else float("nan"),
                "selective_drop": (
                    (full_target - abl_target) - (full_other - abl_other)
                    if math.isfinite(full_target) and math.isfinite(abl_target) and math.isfinite(full_other) and math.isfinite(abl_other)
                    else float("nan")
                ),
                "num_target": ctr["n_target"],
                "num_other": ctr["n_other"],
            }
        )
    out = pd.DataFrame(rows)
    return _add_control_gap(out) if add_control_gap else out


def _add_control_gap(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, sub in df.groupby(["label_type", "target_value", "method_family", "rank"]):
        learned = sub[sub["control_type"] == "learned"]
        if learned.empty:
            continue
        max_ctrl = float(sub[sub["control_type"] != "learned"]["selective_drop"].max()) if not sub[sub["control_type"] != "learned"].empty else float("nan")
        learned_sel = float(learned.iloc[0]["selective_drop"])
        for _, row in sub.iterrows():
            rec = row.to_dict()
            rec["max_control_selective_drop"] = max_ctrl
            rec["control_gap"] = learned_sel - max_ctrl if math.isfinite(max_ctrl) else float("nan")
            rows.append(rec)
    return pd.DataFrame(rows)


def _select_best_center_row(df: pd.DataFrame, *, label_type: str, target_value: Any) -> pd.Series | None:
    sub = df[(df["label_type"] == label_type) & (df["target_value"].astype(str) == str(target_value)) & (df["control_type"] == "learned")].copy()
    if sub.empty:
        return None
    sub = sub.sort_values(["control_gap", "selective_drop", "drop_on_target", "rank"], ascending=[False, False, False, False])
    return sub.iloc[0]


def _topk_mask(scores: torch.Tensor, mask: torch.Tensor, k: int) -> torch.Tensor:
    out = torch.zeros_like(mask)
    for b in range(mask.shape[0]):
        idx = torch.where(mask[b])[0]
        if idx.numel() == 0:
            continue
        kk = min(int(k), int(idx.numel()))
        vals = scores[b, idx]
        top_rel = torch.topk(vals, k=kk, largest=True).indices
        out[b, idx[top_rel]] = True
    return out


def _evaluate_token_variants(
    model: torch.nn.Module,
    dataset,
    *,
    specs: Sequence[TokenVariantSpec],
    device: torch.device,
    batch_size: int,
    topk: int,
) -> pd.DataFrame:
    if not specs:
        return pd.DataFrame()
    counters = {f"{s.target_name}:{s.variant}": _empty_counts() for s in specs}
    full_total_correct = 0
    full_total_n = 0
    for batch_cpu_raw in _build_loader(dataset, batch_size=batch_size, shuffle=False):
        batch_cpu = {
            k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in batch_cpu_raw.items()
        }
        if "src_mask" not in batch_cpu and "src_element" in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu and "tgt_element" in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch, direction="retro")
        meta = _batch_metadata(batch_cpu)
        meta["merged12"] = [1 if int(x) in (1, 2) else 0 for x in meta["reaction_class"]]
        active = state["flow_mask_bld"].squeeze(-1).bool().cpu()
        center_mask = batch_cpu["delta_B"].ne(0)
        center_mask = (center_mask.any(dim=-1) | center_mask.any(dim=-2)).bool()
        center_active = center_mask & active
        noncenter_active = active & (~center_mask)
        full_out = _decode_endpoint_state(state, state["s1_bld"])
        full_correct = _evaluate_correctness_batch(batch_cpu, full_out, direction="retro")
        full_total_correct += int(sum(full_correct))
        full_total_n += int(len(full_correct))

        score_cache: Dict[str, torch.Tensor] = {}
        for spec in specs:
            key = f"{spec.target_name}:{spec.variant}"
            basis = torch.as_tensor(spec.basis, device=state["delta_perp_bld"].device, dtype=state["delta_perp_bld"].dtype)
            proj = _subspace_projection(state["delta_perp_bld"], state["flow_mask_bld"], basis)
            score_cache[key] = proj.norm(dim=-1).detach().cpu()

        for spec in specs:
            key = f"{spec.target_name}:{spec.variant}"
            ctr = counters[key]
            vals = meta[spec.label_type]
            on_mask = np.asarray([lbl == spec.target_value for lbl in vals], dtype=bool)
            off_mask = ~on_mask
            ctr["n_total"] += len(full_correct)
            ctr["n_target"] += int(on_mask.sum())
            ctr["n_other"] += int(off_mask.sum())
            ctr["full_total_correct"] += int(sum(full_correct))
            ctr["full_target_correct"] += int(sum(full_correct[i] for i in range(len(full_correct)) if on_mask[i]))
            ctr["full_other_correct"] += int(sum(full_correct[i] for i in range(len(full_correct)) if off_mask[i]))

            if spec.variant == "center_only":
                keep = center_active
            elif spec.variant == "noncenter_only":
                keep = noncenter_active
            elif spec.variant == "topk_center_only":
                keep = _topk_mask(score_cache[key], center_active, int(topk))
            elif spec.variant == "topk_noncenter_only":
                keep = _topk_mask(score_cache[key], noncenter_active, int(topk))
            else:
                raise ValueError(f"Unsupported variant={spec.variant!r}")

            keep3 = keep.to(state["delta_perp_bld"].device).unsqueeze(-1).float()
            delta_mod = state["delta_perp_bld"] * keep3
            endpoint = state["s0_bld"] + state["delta_parallel_bld"] + delta_mod
            out = _decode_endpoint_state(state, endpoint)
            corr = _evaluate_correctness_batch(batch_cpu, out, direction="retro")
            ctr["abl_total_correct"] += int(sum(corr))
            ctr["abl_target_correct"] += int(sum(corr[i] for i in range(len(corr)) if on_mask[i]))
            ctr["abl_other_correct"] += int(sum(corr[i] for i in range(len(corr)) if off_mask[i]))

    def _acc(num: int, den: int) -> float:
        return float(num / den) if den > 0 else float("nan")

    full_acc = float(full_total_correct / max(1, full_total_n))
    rows = []
    for spec in specs:
        ctr = counters[f"{spec.target_name}:{spec.variant}"]
        full_target = _acc(ctr["full_target_correct"], ctr["n_target"])
        full_other = _acc(ctr["full_other_correct"], ctr["n_other"])
        var_target = _acc(ctr["abl_target_correct"], ctr["n_target"])
        var_other = _acc(ctr["abl_other_correct"], ctr["n_other"])
        rows.append(
            {
                "target_name": spec.target_name,
                "label_type": spec.label_type,
                "target_value": spec.target_value,
                "rank": int(spec.rank),
                "variant": spec.variant,
                "full_accuracy": full_acc,
                "variant_accuracy": _acc(ctr["abl_total_correct"], ctr["n_total"]),
                "full_target_accuracy": full_target,
                "variant_target_accuracy": var_target,
                "full_other_accuracy": full_other,
                "variant_other_accuracy": var_other,
                "drop_on_target": full_target - var_target if math.isfinite(full_target) and math.isfinite(var_target) else float("nan"),
                "drop_on_others": full_other - var_other if math.isfinite(full_other) and math.isfinite(var_other) else float("nan"),
                "selective_drop": (
                    (full_target - var_target) - (full_other - var_other)
                    if math.isfinite(full_target) and math.isfinite(var_target) and math.isfinite(full_other) and math.isfinite(var_other)
                    else float("nan")
                ),
                "target_accuracy_retained_vs_full": (var_target / full_target) if math.isfinite(full_target) and full_target > 0 else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def _best_pooled_row(label_type: str, target_value: Any) -> tuple[pd.Series | None, float]:
    out_dir = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_lowrank_and_amplitude"
    if label_type == "reaction_class":
        learned = pd.read_csv(out_dir / "lowrank_class_ablation.csv")
    else:
        learned = pd.read_csv(out_dir / "lowrank_bond_edit_ablation.csv")
    controls = pd.read_csv(out_dir / "lowrank_controls.csv")
    sub = learned[(learned["label_type"] == label_type) & (learned["target_label"].astype(str) == str(target_value))].copy()
    if sub.empty:
        return None, float("nan")
    best = sub.sort_values(["selective_drop", "drop_on_target", "rank"], ascending=[False, False, False]).iloc[0]
    ctl = controls[
        (controls["label_type"] == label_type)
        & (controls["target_label"].astype(str) == str(target_value))
        & (controls["rank"] == int(best["rank"]))
    ]
    max_ctrl = float(ctl[ctl["method"] != "learned"]["selective_drop"].max()) if not ctl.empty else float("nan")
    gap = float(best["selective_drop"] - max_ctrl) if math.isfinite(max_ctrl) else float("nan")
    return best, gap


def _plot_token_residualization(df: pd.DataFrame, plot_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(pd.unique(df["target_name"])), figsize=(12, 4))
    if not isinstance(axes, np.ndarray):
        axes = np.asarray([axes])
    for ax, (target_name, sub) in zip(axes, df.groupby("target_name")):
        sub = sub.copy()
        order = ["center_only", "noncenter_only", "topk_center_only", "topk_noncenter_only"]
        sub["variant"] = pd.Categorical(sub["variant"], categories=order, ordered=True)
        sub = sub.sort_values("variant")
        ax.bar(sub["variant"].astype(str), sub["variant_target_accuracy"], alpha=0.8, color="#d62728", label="target")
        ax.plot(sub["variant"].astype(str), sub["variant_other_accuracy"], marker="o", color="#1f77b4", label="others")
        ax.set_title(str(target_name))
        ax.tick_params(axis="x", rotation=20)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _center_summary(center_df: pd.DataFrame) -> str:
    gap_rows = []
    learned = center_df[center_df["control_type"] == "learned"].copy()
    for (label_type, target_value), sub in learned.groupby(["label_type", "target_value"]):
        best = sub.sort_values(["control_gap", "selective_drop", "drop_on_target"], ascending=[False, False, False]).iloc[0]
        gap_rows.append(
            [
                label_type,
                str(target_value),
                best["method_family"],
                int(best["rank"]),
                f"{best['selective_drop']:.4f}",
                f"{best['control_gap']:.4f}",
            ]
        )
    return "\n\n".join(
        [
            "# Center-Aware Summary",
            markdown_table(["label_type", "target", "best_method", "rank", "selective_drop", "control_gap"], gap_rows),
            "- `control_gap > 0` 说明该 center-aware basis 至少比同 rank 的 random / shuffled / global-center-PCA 更 target-specific。",
            "- 若 `control_gap` 仍然接近 0，则说明 even center-aware basis 也没有 cleanly 把 target-specific steering 从 generic vulnerable directions 里分出来。",
        ]
    )


def _token_summary(df: pd.DataFrame) -> str:
    rows = [
        [
            row["target_name"],
            row["variant"],
            f"{row['variant_target_accuracy']:.4f}",
            f"{row['variant_other_accuracy']:.4f}",
            f"{row['selective_drop']:.4f}",
            f"{row['target_accuracy_retained_vs_full']:.4f}",
        ]
        for _, row in df.sort_values(["target_name", "variant"]).iterrows()
    ]
    return "\n\n".join(
        [
            "# Token Residualization Summary",
            markdown_table(
                ["target", "variant", "target_acc", "other_acc", "selective_drop", "target_retained_vs_full"],
                rows,
            ),
            "- 若 `center_only` 保留了大部分 target accuracy，而 `noncenter_only` 明显更差，则支持 steering locus 主要在 center-local residual。",
            "- 若 `noncenter_only` 仍然保留大部分效果，则说明 steering 仍然明显依赖 center 外的信息。",
        ]
    )


def _pooled_vs_center_summary(df: pd.DataFrame) -> str:
    rows = [
        [
            row["label_type"],
            str(row["target_value"]),
            f"{row['best_pooled_selective_drop']:.4f}",
            f"{row['best_pooled_control_gap']:.4f}",
            f"{row['best_center_selective_drop']:.4f}",
            f"{row['best_center_control_gap']:.4f}",
            f"{row['center_only_target_retained_vs_full']:.4f}",
        ]
        for _, row in df.iterrows()
    ]
    return "\n\n".join(
        [
            "# Pooled Vs Center Summary",
            markdown_table(
                ["label_type", "target", "pooled_sel", "pooled_gap", "center_sel", "center_gap", "center_only_retained"],
                rows,
            ),
            "- 若 center-aware `control_gap` 大于 pooled，说明 localization 帮助了 target-specificity。",
            "- 若 center-only retained 很高，同时 noncenter-only 很低，则更支持 steering effect 主要是 local 而不是 global。",
        ]
    )


def _final_note(comparison_df: pd.DataFrame, token_df: pd.DataFrame) -> str:
    lines = ["# Center-Aware Note"]
    for _, row in comparison_df.iterrows():
        lines.append(
            f"{row['label_type']}={row['target_value']}: pooled_gap={row['best_pooled_control_gap']:.4f}, center_gap={row['best_center_control_gap']:.4f}, center_only_retained={row['center_only_target_retained_vs_full']:.4f}"
        )
    token_best = token_df.sort_values("selective_drop", ascending=False).iloc[0]
    token_worst = token_df.sort_values("variant_target_accuracy", ascending=True).iloc[0]
    lines.append(
        f"最强 localized 结果是 `{token_best['target_name']} / {token_best['variant']}`，selective_drop={float(token_best['selective_drop']):.4f}。"
    )
    lines.append(
        f"最弱 target 保留是 `{token_worst['target_name']} / {token_worst['variant']}`，target_acc={float(token_worst['variant_target_accuracy']):.4f}。"
    )
    lines.append(
        "当前最干净的图景是：如果 center-aware gap 没有明显高于 pooled gap，则 steering 仍然是 mixed local+global structure；如果 center-only 还能保留大部分 target accuracy，而 noncenter-only 明显塌掉，则 steering locus 更偏 center-local。"
    )
    return "\n\n".join(lines)


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    device = torch.device(args.device)

    model, _ = load_model(args.checkpoint, device)
    train_dataset = load_h5_dataset("train", args.h5_root)
    test_dataset = load_h5_dataset("test", args.h5_root)
    train_df = _labels_with_targets(
        _collect_center_summary_features(
            model,
            train_dataset,
            device=device,
            batch_size=int(args.train_batch_size),
        )
    )

    targets = [("reaction_class", 3), ("bond_edit_count_bucket", "3+")]
    methods = [
        "center_only_pca",
        "center_vs_noncenter_contrastive",
        "target_center_vs_other_center_discriminative",
    ]
    ranks = [1, 2, 4, 8, 16]
    learned_specs = _make_center_specs(
        train_df,
        target_defs=targets,
        method_families=methods,
        ranks=ranks,
        include_controls=False,
        seed=int(args.seed),
        min_train_per_rank=int(args.min_train_per_rank),
    )
    print(f"Evaluating {len(learned_specs)} learned center-aware specs...")
    learned_center_df = _evaluate_center_specs(
        model,
        test_dataset,
        specs=learned_specs,
        device=device,
        batch_size=int(args.eval_batch_size),
    )
    best_rows: List[pd.Series] = []
    for label_type, target_value in targets:
        best = _select_best_center_row(learned_center_df, label_type=label_type, target_value=target_value)
        if best is not None:
            best_rows.append(best)
    control_specs = _make_control_specs_for_rows(train_df, best_rows, seed=int(args.seed))
    print(f"Evaluating {len(control_specs)} control center-aware specs for best learned rows...")
    control_center_df = _evaluate_center_specs(
        model,
        test_dataset,
        specs=control_specs,
        device=device,
        batch_size=int(args.eval_batch_size),
    )
    center_df = pd.concat([learned_center_df, control_center_df], ignore_index=True)
    center_df = _add_control_gap(center_df)
    center_class_df = center_df[center_df["label_type"] == "reaction_class"].copy()
    center_bond_df = center_df[center_df["label_type"] == "bond_edit_count_bucket"].copy()
    center_controls_df = center_df[center_df["control_type"] != "learned"].copy()
    center_class_df.to_csv(out_dir / "center_aware_class_ablation.csv", index=False)
    center_bond_df.to_csv(out_dir / "center_aware_bond_edit_ablation.csv", index=False)
    center_controls_df.to_csv(out_dir / "center_aware_controls.csv", index=False)

    token_specs: List[TokenVariantSpec] = []
    for label_type, target_value in [("reaction_class", 3), ("bond_edit_count_bucket", "3+")]:
        best = _select_best_center_row(center_df, label_type=label_type, target_value=target_value)
        if best is None:
            continue
        row = center_df[center_df["spec_id"] == best["spec_id"]].iloc[0]
        spec_match = next(spec for spec in learned_specs if spec.spec_id == row["spec_id"])
        for variant in ("center_only", "noncenter_only", "topk_center_only", "topk_noncenter_only"):
            token_specs.append(
                TokenVariantSpec(
                    target_name=f"{label_type}={target_value}",
                    label_type=label_type,
                    target_value=target_value,
                    basis=spec_match.basis,
                    rank=int(spec_match.rank),
                    variant=variant,
                )
            )
    token_df = _evaluate_token_variants(
        model,
        test_dataset,
        specs=token_specs,
        device=device,
        batch_size=int(args.eval_batch_size),
        topk=int(args.topk),
    )
    token_class_df = token_df[token_df["label_type"] == "reaction_class"].copy()
    token_bond_df = token_df[token_df["label_type"] == "bond_edit_count_bucket"].copy()
    token_class_df.to_csv(out_dir / "token_residualization_class.csv", index=False)
    token_bond_df.to_csv(out_dir / "token_residualization_bond_edit.csv", index=False)

    comparison_rows = []
    for label_type, target_value in [("reaction_class", 3), ("bond_edit_count_bucket", "3+")]:
        pooled_row, pooled_gap = _best_pooled_row(label_type, target_value)
        center_best = _select_best_center_row(center_df, label_type=label_type, target_value=target_value)
        center_sub = token_df[(token_df["label_type"] == label_type) & (token_df["target_value"].astype(str) == str(target_value))].copy()
        center_only = center_sub[center_sub["variant"] == "center_only"].iloc[0] if not center_sub.empty else None
        comparison_rows.append(
            {
                "label_type": label_type,
                "target_value": target_value,
                "best_pooled_selective_drop": float(pooled_row["selective_drop"]) if pooled_row is not None else float("nan"),
                "best_pooled_control_gap": float(pooled_gap),
                "best_center_selective_drop": float(center_best["selective_drop"]) if center_best is not None else float("nan"),
                "best_center_control_gap": float(center_best["control_gap"]) if center_best is not None else float("nan"),
                "center_only_target_retained_vs_full": float(center_only["target_accuracy_retained_vs_full"]) if center_only is not None else float("nan"),
            }
        )
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(out_dir / "pooled_vs_center_comparison.csv", index=False)

    try:
        _plot_token_residualization(token_df, out_dir / "token_residualization_plot.png")
    except Exception as exc:  # pragma: no cover
        (out_dir / "plot_warning.txt").write_text(f"Plotting skipped due to error: {exc}\n", encoding="utf-8")

    _write_markdown(out_dir / "center_aware_summary.md", _center_summary(center_df))
    _write_markdown(out_dir / "token_residualization_summary.md", _token_summary(token_df))
    _write_markdown(out_dir / "pooled_vs_center_summary.md", _pooled_vs_center_summary(comparison_df))
    _write_markdown(out_dir / "center_aware_note.md", _final_note(comparison_df, token_df))

    json_dump(
        {
            "targets": [{"label_type": k, "target": v} for k, v in targets],
            "methods": methods,
            "ranks": ranks,
            "topk": int(args.topk),
        },
        out_dir / "center_aware_summary.json",
    )
    print(f"Saved center-aware/local outputs to {out_dir}")


if __name__ == "__main__":
    main()
