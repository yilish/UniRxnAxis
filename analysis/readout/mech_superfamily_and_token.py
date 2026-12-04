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
    _fit_shuffled_subspace,
    _fit_target_pca_subspace,
    _orthonormalize,
    _top_right_singular_vectors,
)
from analysis.readout.selective_ablation import (  # noqa: E402
    _batch_metadata,
    _build_loader,
    _collect_delta_perp_features,
    _decode_endpoint_state,
    _evaluate_correctness_batch,
    _extract_direction_state,
    _move_batch_to_device,
    _write_markdown,
)


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_mech_superfamily_and_token"


@dataclass
class BasisSpec:
    spec_id: str
    block_name: str
    method_family: str
    control_type: str
    fit_label_type: str
    fit_target_value: Any
    eval_label_type: str
    eval_target_value: Any
    rank: int
    basis: np.ndarray
    notes: str = ""
    scope: str = "all_active"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mechanism-inspired superfamily and token/localization experiments.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--train-batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--unstable-threshold", type=int, default=50)
    parser.add_argument("--min-train-per-rank", type=int, default=8)
    return parser.parse_args()


def _labels_with_superfamily(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["merged12"] = out["reaction_class"].isin([1, 2]).astype(int)
    return out


def _fit_within_target_pca(features: np.ndarray, labels: Sequence[Any], *, target_value: Any, rank: int) -> np.ndarray:
    labels_arr = np.asarray(labels, dtype=object)
    pos = labels_arr == target_value
    x_pos = np.asarray(features[pos], dtype=np.float32)
    if x_pos.shape[0] == 0:
        raise ValueError("Degenerate target group for within-target PCA.")
    x_centered = x_pos - x_pos.mean(axis=0, keepdims=True)
    return _top_right_singular_vectors(x_centered, rank=rank)


def _fit_centroid_local_pca(features: np.ndarray, labels: Sequence[Any], *, target_value: Any, rank: int) -> np.ndarray:
    labels_arr = np.asarray(labels, dtype=object)
    pos = labels_arr == target_value
    neg = ~pos
    x_pos = np.asarray(features[pos], dtype=np.float32)
    x_neg = np.asarray(features[neg], dtype=np.float32)
    if x_pos.shape[0] == 0 or x_neg.shape[0] == 0:
        raise ValueError("Degenerate target group for centroid+local PCA.")

    mu_pos = x_pos.mean(axis=0)
    mu_neg = x_neg.mean(axis=0)
    d = mu_pos - mu_neg
    d_norm = float(np.linalg.norm(d))
    if not math.isfinite(d_norm) or d_norm <= 0:
        return _fit_within_target_pca(features, labels, target_value=target_value, rank=rank)
    d = (d / d_norm).astype(np.float32)
    if int(rank) == 1:
        return _orthonormalize(d[:, None])

    resid = x_pos - mu_pos[None, :]
    resid = resid - np.outer(resid @ d, d)
    pcs = _top_right_singular_vectors(resid, rank=max(1, int(rank) - 1))
    basis = np.concatenate([d[:, None], pcs], axis=1)
    return _orthonormalize(basis[:, : int(rank)])


def _fit_method_basis(
    method_family: str,
    features: np.ndarray,
    labels: Sequence[Any],
    *,
    target_value: Any,
    rank: int,
    seed: int,
    control_type: str = "learned",
) -> np.ndarray:
    label_seq = list(labels)
    method = str(method_family)
    ctrl = str(control_type)
    if ctrl == "random":
        return _fit_random_subspace(features.shape[1], rank=rank, seed=seed)
    if ctrl == "global_pca":
        return _fit_global_pca_subspace(features, rank=rank)
    if ctrl == "shuffled":
        shuffled = np.asarray(label_seq, dtype=object).copy()
        np.random.default_rng(seed).shuffle(shuffled)
        label_seq = shuffled.tolist()

    if method == "target_group_residual_pca_against_other_mean":
        return _fit_target_pca_subspace(features, label_seq, target_value=target_value, rank=rank)
    if method == "within_target_pca":
        return _fit_within_target_pca(features, label_seq, target_value=target_value, rank=rank)
    if method == "centroid_local_pca":
        return _fit_centroid_local_pca(features, label_seq, target_value=target_value, rank=rank)
    raise ValueError(f"Unsupported method_family={method!r}")


def _allowed_ranks(n_target: int, ranks: Sequence[int], min_train_per_rank: int) -> List[int]:
    return [int(r) for r in ranks if int(n_target) >= int(min_train_per_rank) * int(r)]


def _make_basis_specs(
    *,
    train_df: pd.DataFrame,
    block_name: str,
    target_defs: Sequence[tuple[str, Any]],
    method_families: Sequence[str],
    ranks: Sequence[int],
    include_controls: bool,
    seed: int,
    min_train_per_rank: int,
    eval_target_override: Dict[tuple[str, Any], tuple[str, Any]] | None = None,
) -> List[BasisSpec]:
    features = np.stack(train_df["feature"].to_numpy())
    specs: List[BasisSpec] = []
    for idx, (label_type, target_value) in enumerate(target_defs):
        labels = train_df[label_type].tolist()
        n_target = int((train_df[label_type] == target_value).sum())
        eval_label_type, eval_target_value = (
            eval_target_override.get((label_type, target_value), (label_type, target_value))
            if eval_target_override is not None
            else (label_type, target_value)
        )
        for method_family in method_families:
            for rank in _allowed_ranks(n_target, ranks, min_train_per_rank):
                basis = _fit_method_basis(
                    method_family,
                    features,
                    labels,
                    target_value=target_value,
                    rank=rank,
                    seed=seed + idx * 131 + rank,
                    control_type="learned",
                )
                specs.append(
                    BasisSpec(
                        spec_id=f"{block_name}_{label_type}_{target_value}_{method_family}_r{rank}_learned",
                        block_name=block_name,
                        method_family=method_family,
                        control_type="learned",
                        fit_label_type=label_type,
                        fit_target_value=target_value,
                        eval_label_type=eval_label_type,
                        eval_target_value=eval_target_value,
                        rank=int(rank),
                        basis=basis,
                        notes=method_family,
                    )
                )
                if not include_controls:
                    continue
                for ctrl in ("random", "shuffled", "global_pca"):
                    basis_ctrl = _fit_method_basis(
                        method_family,
                        features,
                        labels,
                        target_value=target_value,
                        rank=rank,
                        seed=seed + 1000 + idx * 131 + rank,
                        control_type=ctrl,
                    )
                    specs.append(
                        BasisSpec(
                            spec_id=f"{block_name}_{label_type}_{target_value}_{method_family}_r{rank}_{ctrl}",
                            block_name=block_name,
                            method_family=method_family,
                            control_type=ctrl,
                            fit_label_type=label_type,
                            fit_target_value=target_value,
                            eval_label_type=eval_label_type,
                            eval_target_value=eval_target_value,
                            rank=int(rank),
                            basis=basis_ctrl,
                            notes=f"{method_family}:{ctrl}",
                        )
                    )
    return specs


def _batch_meta_with_merged(batch_cpu: Dict[str, Any]) -> Dict[str, List[Any]]:
    meta = _batch_metadata(batch_cpu)
    meta["merged12"] = [1 if int(x) in (1, 2) else 0 for x in meta["reaction_class"]]
    return meta


def _center_mask_from_delta_b(batch_cpu: Dict[str, Any]) -> torch.Tensor:
    delta_b = batch_cpu["delta_B"]
    changed = delta_b.ne(0)
    return (changed.any(dim=-1) | changed.any(dim=-2)).bool()


def _scope_mask(
    scope: str,
    *,
    flow_mask_bld: torch.Tensor,
    proj_bld: torch.Tensor,
    center_mask_bl: torch.Tensor,
) -> torch.Tensor:
    scope_name = str(scope)
    active = flow_mask_bld.squeeze(-1).bool()
    if scope_name == "all_active":
        return flow_mask_bld
    if scope_name == "center_only":
        return (active & center_mask_bl).unsqueeze(-1).float()
    if scope_name == "topk_proj":
        proj_norm = proj_bld.norm(dim=-1)
        out = torch.zeros_like(active)
        for b in range(active.shape[0]):
            active_idx = torch.where(active[b])[0]
            if active_idx.numel() == 0:
                continue
            center_count = int((active[b] & center_mask_bl[b]).sum().item())
            k = max(1, center_count)
            k = min(k, int(active_idx.numel()))
            scores = proj_norm[b, active_idx]
            top_rel = torch.topk(scores, k=k, largest=True).indices
            chosen = active_idx[top_rel]
            out[b, chosen] = True
        return out.unsqueeze(-1).float()
    raise ValueError(f"Unsupported scope={scope_name!r}")


def _subspace_projection(delta_perp_bld: torch.Tensor, flow_mask_bld: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    coeff = torch.matmul(delta_perp_bld, basis)
    proj = torch.matmul(coeff, basis.transpose(0, 1))
    return proj * flow_mask_bld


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


def _evaluate_basis_specs(
    model: torch.nn.Module,
    dataset,
    *,
    specs: Sequence[BasisSpec],
    device: torch.device,
    batch_size: int,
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
        meta = _batch_meta_with_merged(batch_cpu)
        center_mask_bl = _center_mask_from_delta_b(batch_cpu)

        full_out = _decode_endpoint_state(state, state["s1_bld"])
        full_correct = _evaluate_correctness_batch(batch_cpu, full_out, direction="retro")
        full_total_correct += int(sum(full_correct))
        full_total_n += int(len(full_correct))

        basis_cache: Dict[str, torch.Tensor] = {}
        proj_cache: Dict[str, torch.Tensor] = {}
        scope_cache: Dict[str, torch.Tensor] = {}
        for spec in specs:
            if spec.spec_id not in basis_cache:
                basis_cache[spec.spec_id] = torch.as_tensor(
                    spec.basis,
                    device=state["delta_perp_bld"].device,
                    dtype=state["delta_perp_bld"].dtype,
                )
                proj_cache[spec.spec_id] = _subspace_projection(
                    state["delta_perp_bld"],
                    state["flow_mask_bld"],
                    basis_cache[spec.spec_id],
                )
                scope_cache[spec.spec_id] = _scope_mask(
                    spec.scope,
                    flow_mask_bld=state["flow_mask_bld"],
                    proj_bld=proj_cache[spec.spec_id],
                    center_mask_bl=center_mask_bl.to(state["delta_perp_bld"].device),
                )

        for spec in specs:
            ctr = counters[spec.spec_id]
            label_values = meta[spec.eval_label_type]
            on_mask = np.asarray([lbl == spec.eval_target_value for lbl in label_values], dtype=bool)
            off_mask = ~on_mask

            ctr["n_total"] += len(full_correct)
            ctr["n_target"] += int(on_mask.sum())
            ctr["n_other"] += int(off_mask.sum())
            ctr["full_total_correct"] += int(sum(full_correct))
            ctr["full_target_correct"] += int(sum(full_correct[i] for i in range(len(full_correct)) if on_mask[i]))
            ctr["full_other_correct"] += int(sum(full_correct[i] for i in range(len(full_correct)) if off_mask[i]))

            removed = proj_cache[spec.spec_id] * scope_cache[spec.spec_id]
            delta_perp_abl = state["delta_perp_bld"] - removed
            endpoint = state["s0_bld"] + state["delta_parallel_bld"] + delta_perp_abl
            out = _decode_endpoint_state(state, endpoint)
            abl_correct = _evaluate_correctness_batch(batch_cpu, out, direction="retro")
            ctr["abl_total_correct"] += int(sum(abl_correct))
            ctr["abl_target_correct"] += int(sum(abl_correct[i] for i in range(len(abl_correct)) if on_mask[i]))
            ctr["abl_other_correct"] += int(sum(abl_correct[i] for i in range(len(abl_correct)) if off_mask[i]))

    def _acc(num: int, den: int) -> float:
        return float(num / den) if den > 0 else float("nan")

    full_accuracy = float(full_total_correct / max(1, full_total_n))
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
                "block_name": spec.block_name,
                "method_family": spec.method_family,
                "control_type": spec.control_type,
                "fit_label_type": spec.fit_label_type,
                "fit_target_value": spec.fit_target_value,
                "eval_label_type": spec.eval_label_type,
                "eval_target_value": spec.eval_target_value,
                "rank": int(spec.rank),
                "scope": spec.scope,
                "notes": spec.notes,
                "full_accuracy": full_accuracy,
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
    return pd.DataFrame(rows)


def _method_control_gap(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["fit_label_type", "fit_target_value", "method_family", "rank"]
    for key_vals, sub in df.groupby(keys):
        learned = sub[sub["control_type"] == "learned"]
        if learned.empty:
            continue
        learned_sel = float(learned.iloc[0]["selective_drop"])
        controls = sub[sub["control_type"] != "learned"]["selective_drop"]
        max_ctrl = float(controls.max()) if not controls.empty else float("nan")
        rows.append(
            {
                "fit_label_type": key_vals[0],
                "fit_target_value": key_vals[1],
                "method_family": key_vals[2],
                "rank": int(key_vals[3]),
                "learned_selective_drop": learned_sel,
                "max_control_selective_drop": max_ctrl,
                "control_gap": learned_sel - max_ctrl if math.isfinite(max_ctrl) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def _select_best_method_by_gap(df: pd.DataFrame, allowed_methods: Sequence[str]) -> str | None:
    gap_df = _method_control_gap(df)
    if gap_df.empty:
        return None
    sub = gap_df[gap_df["method_family"].isin(list(allowed_methods))].copy()
    if sub.empty:
        return None
    summary = sub.groupby("method_family", as_index=False)["control_gap"].mean().sort_values("control_gap", ascending=False)
    best = summary.iloc[0]
    if not math.isfinite(float(best["control_gap"])) or float(best["control_gap"]) <= 0:
        return None
    return str(best["method_family"])


def _best_row_for_target(df: pd.DataFrame, *, label_type: str, target_value: Any, method_family: str | None = None) -> pd.Series | None:
    sub = df[(df["fit_label_type"] == label_type) & (df["fit_target_value"].astype(str) == str(target_value)) & (df["control_type"] == "learned")].copy()
    if method_family is not None:
        sub = sub[sub["method_family"] == method_family].copy()
    if sub.empty:
        return None
    gap_df = _method_control_gap(df)
    sub = sub.merge(
        gap_df,
        on=["fit_label_type", "fit_target_value", "method_family", "rank"],
        how="left",
    )
    sub = sub.sort_values(["control_gap", "selective_drop", "drop_on_target", "rank"], ascending=[False, False, False, False])
    return sub.iloc[0]


def _token_localization_metrics(
    model: torch.nn.Module,
    dataset,
    *,
    target_specs: Sequence[BasisSpec],
    device: torch.device,
    batch_size: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows: List[Dict[str, Any]] = []
    ablation_specs: List[BasisSpec] = []
    for spec in target_specs:
        for scope in ("all_active", "center_only", "topk_proj"):
            ablation_specs.append(
                BasisSpec(
                    spec_id=f"{spec.spec_id}_{scope}",
                    block_name="token_localization",
                    method_family=spec.method_family,
                    control_type=spec.control_type,
                    fit_label_type=spec.fit_label_type,
                    fit_target_value=spec.fit_target_value,
                    eval_label_type=spec.eval_label_type,
                    eval_target_value=spec.eval_target_value,
                    rank=spec.rank,
                    basis=spec.basis,
                    notes=spec.notes,
                    scope=scope,
                )
            )

    sample_id = 0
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
        meta = _batch_meta_with_merged(batch_cpu)
        center_mask = _center_mask_from_delta_b(batch_cpu)
        flow_mask = state["flow_mask_bld"].squeeze(-1).cpu().bool()
        delta_norm = state["delta_perp_bld"].norm(dim=-1).detach().cpu()

        for spec in target_specs:
            basis = torch.as_tensor(spec.basis, device=state["delta_perp_bld"].device, dtype=state["delta_perp_bld"].dtype)
            proj = _subspace_projection(state["delta_perp_bld"], state["flow_mask_bld"], basis).detach().cpu()
            proj_norm = proj.norm(dim=-1)
            batch_size_now = proj.shape[0]
            label_values = meta[spec.eval_label_type]
            for j in range(batch_size_now):
                active = flow_mask[j]
                if int(active.sum().item()) == 0:
                    continue
                center = center_mask[j] & active
                center_count = int(center.sum().item())
                proj_sum = float(proj_norm[j, active].sum().item())
                delta_sum = float(delta_norm[j, active].sum().item())
                center_proj_frac = float(proj_norm[j, center].sum().item() / proj_sum) if proj_sum > 0 else float("nan")
                center_norm_frac = float(delta_norm[j, center].sum().item() / delta_sum) if delta_sum > 0 else float("nan")
                k = max(1, center_count) if int(active.sum().item()) > 0 else 0
                k = min(k, int(active.sum().item()))
                active_idx = torch.where(active)[0]
                scores = proj_norm[j, active_idx]
                top_rel = torch.topk(scores, k=k, largest=True).indices
                top_idx = active_idx[top_rel]
                overlap = float(center[top_idx].float().mean().item()) if k > 0 else float("nan")
                metric_rows.append(
                    {
                        "sample_id": int(sample_id + j),
                        "fit_label_type": spec.fit_label_type,
                        "fit_target_value": spec.fit_target_value,
                        "eval_label_type": spec.eval_label_type,
                        "eval_target_value": spec.eval_target_value,
                        "method_family": spec.method_family,
                        "rank": int(spec.rank),
                        "reaction_class": int(meta["reaction_class"][j]),
                        "bond_edit_count_bucket": str(meta["bond_edit_count_bucket"][j]),
                        "merged12": int(meta["merged12"][j]),
                        "active_count": int(active.sum().item()),
                        "center_count": int(center_count),
                        "center_norm_frac": center_norm_frac,
                        "center_proj_frac": center_proj_frac,
                        "topk_center_overlap_frac": overlap,
                    }
                )
        sample_id += int(batch_cpu_raw["rxn_type"].shape[0])

    ablation_df = _evaluate_basis_specs(
        model,
        dataset,
        specs=ablation_specs,
        device=device,
        batch_size=batch_size,
    )
    return pd.DataFrame(metric_rows), ablation_df


def _plot_alternative(df: pd.DataFrame, plot_path: Path, targets: Sequence[tuple[str, Any]]) -> None:
    import matplotlib.pyplot as plt

    learned = df[df["control_type"] == "learned"].copy()
    if learned.empty:
        return
    fig, axes = plt.subplots(1, len(targets), figsize=(5 * len(targets), 4))
    if not isinstance(axes, np.ndarray):
        axes = np.asarray([axes])
    for ax, (label_type, target_value) in zip(axes, targets):
        sub = learned[(learned["fit_label_type"] == label_type) & (learned["fit_target_value"].astype(str) == str(target_value))].copy()
        for method_family, group in sub.groupby("method_family"):
            group = group.sort_values("rank")
            ax.plot(group["rank"], group["selective_drop"], marker="o", label=method_family)
        ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.5)
        ax.set_title(f"{label_type}={target_value}")
        ax.set_xlabel("rank")
        ax.set_ylabel("selective_drop")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_token(metrics_df: pd.DataFrame, ablation_df: pd.DataFrame, plot_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    summary = (
        metrics_df.groupby(["fit_label_type", "fit_target_value"], as_index=False)
        .agg(
            mean_center_norm_frac=("center_norm_frac", "mean"),
            mean_center_proj_frac=("center_proj_frac", "mean"),
        )
    )
    labels = [f"{row['fit_label_type']}={row['fit_target_value']}" for _, row in summary.iterrows()]
    x = np.arange(len(labels))
    axes[0].bar(x - 0.15, summary["mean_center_norm_frac"], width=0.3, label="center_norm_frac", color="#1f77b4")
    axes[0].bar(x + 0.15, summary["mean_center_proj_frac"], width=0.3, label="center_proj_frac", color="#d62728")
    axes[0].set_xticks(x, labels, rotation=20, ha="right")
    axes[0].set_title("Center Concentration")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    learned = ablation_df[ablation_df["control_type"] == "learned"].copy()
    learned["label"] = learned["fit_label_type"].astype(str) + "=" + learned["fit_target_value"].astype(str)
    for label, group in learned.groupby("label"):
        group = group.sort_values("scope")
        axes[1].bar(
            [f"{label}\n{scope}" for scope in group["scope"]],
            group["selective_drop"],
            alpha=0.8,
        )
    axes[1].axhline(0.0, color="black", linewidth=1.0, alpha=0.5)
    axes[1].set_title("Localized Selective Drop")
    axes[1].tick_params(axis="x", labelrotation=25)
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _alternative_summary(df: pd.DataFrame, targets: Sequence[tuple[str, Any]]) -> str:
    gap_df = _method_control_gap(df)
    rows = []
    for label_type, target_value in targets:
        sub = df[
            (df["fit_label_type"] == label_type)
            & (df["fit_target_value"].astype(str) == str(target_value))
            & (df["control_type"] == "learned")
        ].copy()
        if sub.empty:
            continue
        sub = sub.merge(
            gap_df,
            on=["fit_label_type", "fit_target_value", "method_family", "rank"],
            how="left",
        )
        best = sub.sort_values(["control_gap", "selective_drop", "drop_on_target"], ascending=[False, False, False]).iloc[0]
        rows.append(
            [
                label_type,
                str(target_value),
                best["method_family"],
                int(best["rank"]),
                f"{best['selective_drop']:.4f}",
                f"{best['control_gap']:.4f}",
            ]
        )

    method_summary = (
        gap_df.groupby("method_family", as_index=False)["control_gap"]
        .mean()
        .sort_values("control_gap", ascending=False)
    )
    method_rows = [
        [row["method_family"], f"{row['control_gap']:.4f}"]
        for _, row in method_summary.iterrows()
    ]
    return "\n\n".join(
        [
            "# Alternative Subspace Summary",
            "## Best Rows By Target",
            markdown_table(
                ["label_type", "target", "best_method", "rank", "selective_drop", "control_gap"],
                rows,
            ),
            "## Mean Control Gap By Method",
            markdown_table(["method_family", "mean_control_gap"], method_rows),
            "- `control_gap = learned selective_drop - max(control selective_drop)`；这个量越大，越说明该方法比随机/打乱/全局 PCA 更 target-specific。",
            "- 若 control_gap 长期接近 0 或为负，则更像 generic vulnerable subspace，而不是 clean target-specific steering subspace。",
        ]
    )


def _token_summary(metrics_df: pd.DataFrame, ablation_df: pd.DataFrame) -> str:
    metric_summary = (
        metrics_df.groupby(["fit_label_type", "fit_target_value"], as_index=False)
        .agg(
            mean_center_norm_frac=("center_norm_frac", "mean"),
            mean_center_proj_frac=("center_proj_frac", "mean"),
            mean_topk_center_overlap=("topk_center_overlap_frac", "mean"),
        )
    )
    metric_rows = [
        [
            row["fit_label_type"],
            str(row["fit_target_value"]),
            f"{row['mean_center_norm_frac']:.4f}",
            f"{row['mean_center_proj_frac']:.4f}",
            f"{row['mean_topk_center_overlap']:.4f}",
        ]
        for _, row in metric_summary.iterrows()
    ]
    abl_rows = [
        [
            row["fit_label_type"],
            str(row["fit_target_value"]),
            row["scope"],
            f"{row['selective_drop']:.4f}",
            f"{row['drop_on_target']:.4f}",
            f"{row['drop_on_others']:.4f}",
        ]
        for _, row in ablation_df[ablation_df["control_type"] == "learned"].sort_values(["fit_label_type", "fit_target_value", "scope"]).iterrows()
    ]
    return "\n\n".join(
        [
            "# Token Localization Summary",
            "## Localization Metrics",
            markdown_table(
                ["label_type", "target", "center_norm_frac", "center_proj_frac", "topk_center_overlap"],
                metric_rows,
            ),
            "## Localized Ablation",
            markdown_table(
                ["label_type", "target", "scope", "selective_drop", "drop_target", "drop_others"],
                abl_rows,
            ),
            "- 这里的 reaction-center 是基于 `delta_B != 0` 的 bond-change center proxy，不等于完整机理中心。",
            "- 若 `center_proj_frac > center_norm_frac`，说明 learned subspace 比原始 `Δz_perp` 更集中在 center 附近。",
            "- 若 `center_only` 或 `topk_proj` 比 `all_active` 更干净，就支持 localized steering structure。",
        ]
    )


def _merged12_summary(df: pd.DataFrame, cross_df: pd.DataFrame, amplitude_df: pd.DataFrame | None) -> str:
    rows = [
        [
            row["method_family"],
            int(row["rank"]),
            f"{row['selective_drop']:.4f}",
            f"{row['drop_on_target']:.4f}",
            f"{row['drop_on_others']:.4f}",
        ]
        for _, row in df[df["control_type"] == "learned"].sort_values(["method_family", "rank"]).iterrows()
    ]
    cross_rows = [
        [
            str(row["fit_target_value"]),
            str(row["eval_target_value"]),
            row["method_family"],
            int(row["rank"]),
            f"{row['selective_drop']:.4f}",
        ]
        for _, row in cross_df.sort_values(["fit_target_value", "rank"]).iterrows()
    ]
    pieces = [
        "# Merged12 Summary",
        "## merged_12 Low-Rank Ablation",
        markdown_table(["method_family", "rank", "selective_drop", "drop_target", "drop_others"], rows),
        "## Cross-Subclass Transfer",
        markdown_table(["fit_class", "eval_class", "method_family", "rank", "selective_drop"], cross_rows),
    ]
    if amplitude_df is not None and not amplitude_df.empty:
        amp_rows = [
            [
                row["method_family"],
                int(row["rank"]),
                f"{row['beta']:+.2f}",
                f"{row['delta_target']:.4f}",
                f"{row['delta_others']:.4f}",
            ]
            for _, row in amplitude_df.sort_values(["method_family", "beta"]).iterrows()
        ]
        pieces.extend(
            [
                "## merged_12 Amplitude",
                markdown_table(["method_family", "rank", "beta", "delta_target", "delta_others"], amp_rows),
            ]
        )
    pieces.append("- 若 merged_12 的 selective effect 比 class-1 / class-2 单独更干净，说明 `Δz_perp` 更可能围绕 mechanism-inspired superfamily 组织。")
    return "\n\n".join(pieces)


def _final_note(
    alt_df: pd.DataFrame,
    token_df: pd.DataFrame,
    token_abl_df: pd.DataFrame,
    merged_df: pd.DataFrame,
) -> str:
    best_alt = _select_best_method_by_gap(alt_df, ["within_target_pca", "centroid_local_pca"])
    gap_df = _method_control_gap(alt_df)
    best_alt_gap = float(gap_df[gap_df["method_family"] == best_alt]["control_gap"].mean()) if best_alt is not None else float("nan")
    center_summary = token_df.groupby(["fit_label_type", "fit_target_value"], as_index=False).agg(
        center_norm=("center_norm_frac", "mean"),
        center_proj=("center_proj_frac", "mean"),
    )
    localized = token_abl_df[token_abl_df["control_type"] == "learned"].copy()
    best_local = localized.sort_values("selective_drop", ascending=False).iloc[0] if not localized.empty else None
    merged_best = merged_df[merged_df["control_type"] == "learned"].sort_values("selective_drop", ascending=False).iloc[0] if not merged_df.empty else None

    return "\n\n".join(
        [
            "# Mechanism Round Note",
            (
                f"1. better subspace construction 是否更干净：当前最优 alternative method 是 `{best_alt}`，mean control gap={best_alt_gap:.4f}。"
                if best_alt is not None and math.isfinite(best_alt_gap)
                else "1. better subspace construction 暂未比 current method 明显更干净；更多像 generic vulnerable directions 与 target-related directions 仍然纠缠。"
            ),
            (
                "2. steering 是否 localized："
                + "; ".join(
                    [
                        f"{row['fit_label_type']}={row['fit_target_value']} center_proj={row['center_proj']:.4f} vs center_norm={row['center_norm']:.4f}"
                        for _, row in center_summary.iterrows()
                    ]
                )
                + (
                    f"；最强 localized ablation 是 `{best_local['fit_label_type']}={best_local['fit_target_value']} / {best_local['scope']}`，selective_drop={float(best_local['selective_drop']):.4f}。"
                    if best_local is not None
                    else ""
                )
            ),
            (
                f"3. merged 1+2 superfamily：最佳 merged_12 row 是 `{merged_best['method_family']} / rank {int(merged_best['rank'])}`，selective_drop={float(merged_best['selective_drop']):.4f}。"
                if merged_best is not None
                else "3. merged 1+2 superfamily：未得到稳定结果。"
            ),
            "4. 当前最干净的图景是：`Δz_perp` 既不是纯单轴，也不容易被完全归结为 clean target-specific low-rank code。它更像 mixed steering structure：其中一部分是全局脆弱方向，一部分是 target-related capability family structure，且这部分在 token / reaction-center 附近可能更集中。",
        ]
    )


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    device = torch.device(args.device)

    model, _ = load_model(args.checkpoint, device)
    train_dataset = load_h5_dataset("train", args.h5_root)
    test_dataset = load_h5_dataset("test", args.h5_root)
    train_features = _labels_with_superfamily(
        _collect_delta_perp_features(
            model,
            train_dataset,
            direction="retro",
            device=device,
            batch_size=int(args.train_batch_size),
        )
    )

    focus_targets = [("reaction_class", 3), ("reaction_class", 6), ("bond_edit_count_bucket", "3+")]
    method_families = [
        "target_group_residual_pca_against_other_mean",
        "within_target_pca",
        "centroid_local_pca",
    ]
    rank_values = [1, 2, 4, 8, 16]

    part1_specs = _make_basis_specs(
        train_df=train_features,
        block_name="alternative_subspace",
        target_defs=focus_targets,
        method_families=method_families,
        ranks=rank_values,
        include_controls=True,
        seed=int(args.seed),
        min_train_per_rank=int(args.min_train_per_rank),
    )
    part1_df = _evaluate_basis_specs(
        model,
        test_dataset,
        specs=part1_specs,
        device=device,
        batch_size=int(args.eval_batch_size),
    )
    alt_class_df = part1_df[part1_df["fit_label_type"] == "reaction_class"].copy()
    alt_bond_df = part1_df[part1_df["fit_label_type"] == "bond_edit_count_bucket"].copy()
    alt_controls_df = part1_df[part1_df["control_type"] != "learned"].copy()
    alt_class_df.to_csv(out_dir / "alternative_subspace_class.csv", index=False)
    alt_bond_df.to_csv(out_dir / "alternative_subspace_bond_edit.csv", index=False)
    alt_controls_df.to_csv(out_dir / "alternative_subspace_controls.csv", index=False)

    best_alt_method = _select_best_method_by_gap(part1_df, ["within_target_pca", "centroid_local_pca"])

    token_target_specs: List[BasisSpec] = []
    for label_type, target_value in [("reaction_class", 3), ("bond_edit_count_bucket", "3+")]:
        preferred_methods = [best_alt_method] if best_alt_method is not None else []
        preferred_methods.append("target_group_residual_pca_against_other_mean")
        chosen = None
        for method_family in preferred_methods:
            if method_family is None:
                continue
            chosen = _best_row_for_target(part1_df, label_type=label_type, target_value=target_value, method_family=method_family)
            if chosen is not None:
                break
        if chosen is None:
            continue
        features = np.stack(train_features["feature"].to_numpy())
        labels = train_features[label_type].tolist()
        basis = _fit_method_basis(
            str(chosen["method_family"]),
            features,
            labels,
            target_value=target_value,
            rank=int(chosen["rank"]),
            seed=int(args.seed) + 4000,
            control_type="learned",
        )
        token_target_specs.append(
            BasisSpec(
                spec_id=f"token_{label_type}_{target_value}_{chosen['method_family']}_r{int(chosen['rank'])}",
                block_name="token_localization",
                method_family=str(chosen["method_family"]),
                control_type="learned",
                fit_label_type=label_type,
                fit_target_value=target_value,
                eval_label_type=label_type,
                eval_target_value=target_value,
                rank=int(chosen["rank"]),
                basis=basis,
                notes="part1_best_row_for_target",
            )
        )
    token_metrics_df, token_ablation_df = _token_localization_metrics(
        model,
        test_dataset,
        target_specs=token_target_specs,
        device=device,
        batch_size=int(args.eval_batch_size),
    )
    token_metrics_df.to_csv(out_dir / "token_localization_metrics.csv", index=False)
    token_ablation_df.to_csv(out_dir / "token_localization_ablation.csv", index=False)

    merged_methods = ["target_group_residual_pca_against_other_mean"]
    if best_alt_method is not None:
        merged_methods.append(best_alt_method)
    merged_specs = _make_basis_specs(
        train_df=train_features,
        block_name="merged12",
        target_defs=[("merged12", 1)],
        method_families=merged_methods,
        ranks=rank_values,
        include_controls=False,
        seed=int(args.seed) + 5000,
        min_train_per_rank=int(args.min_train_per_rank),
    )
    merged_df = _evaluate_basis_specs(
        model,
        test_dataset,
        specs=merged_specs,
        device=device,
        batch_size=int(args.eval_batch_size),
    )
    merged_df.to_csv(out_dir / "merged12_lowrank_ablation.csv", index=False)

    subclass_methods = [best_alt_method] if best_alt_method is not None else ["target_group_residual_pca_against_other_mean"]
    cross_override = {
        ("reaction_class", 1): ("reaction_class", 2),
        ("reaction_class", 2): ("reaction_class", 1),
    }
    subclass_specs = _make_basis_specs(
        train_df=train_features,
        block_name="merged12_cross_subclass",
        target_defs=[("reaction_class", 1), ("reaction_class", 2)],
        method_families=subclass_methods,
        ranks=[1, 2, 4, 8, 16],
        include_controls=False,
        seed=int(args.seed) + 6000,
        min_train_per_rank=int(args.min_train_per_rank),
        eval_target_override=cross_override,
    )
    subclass_df = _evaluate_basis_specs(
        model,
        test_dataset,
        specs=subclass_specs,
        device=device,
        batch_size=int(args.eval_batch_size),
    )
    subclass_df.to_csv(out_dir / "merged12_cross_subclass.csv", index=False)

    try:
        _plot_alternative(part1_df, out_dir / "alternative_subspace_plot.png", focus_targets)
        _plot_token(token_metrics_df, token_ablation_df, out_dir / "token_localization_plot.png")
    except Exception as exc:  # pragma: no cover
        (out_dir / "plot_warning.txt").write_text(f"Plotting skipped due to error: {exc}\n", encoding="utf-8")

    _write_markdown(out_dir / "alternative_subspace_summary.md", _alternative_summary(part1_df, focus_targets))
    _write_markdown(out_dir / "token_localization_summary.md", _token_summary(token_metrics_df, token_ablation_df))
    _write_markdown(out_dir / "merged12_summary.md", _merged12_summary(merged_df, subclass_df, amplitude_df=None))
    _write_markdown(out_dir / "mechanism_round_note.md", _final_note(part1_df, token_metrics_df, token_ablation_df, merged_df))

    json_dump(
        {
            "best_alternative_method": best_alt_method,
            "focus_targets": [{"label_type": k, "target": v} for k, v in focus_targets],
            "num_part1_specs": int(len(part1_specs)),
            "num_token_targets": int(len(token_target_specs)),
            "num_merged_specs": int(len(merged_specs)),
            "num_subclass_specs": int(len(subclass_specs)),
        },
        out_dir / "mechanism_round_summary.json",
    )
    print(f"Saved mechanism/superfamily/token outputs to {out_dir}")


if __name__ == "__main__":
    main()
