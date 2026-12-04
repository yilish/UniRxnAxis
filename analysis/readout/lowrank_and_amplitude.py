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


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_lowrank_and_amplitude"


@dataclass
class SubspaceSpec:
    spec_id: str
    analysis_name: str
    label_type: str
    target_label: str
    target_value: Any
    rank: int
    method: str
    basis: np.ndarray
    train_direction: str = "retro"
    eval_direction: str = "retro"
    notes: str = ""


@dataclass
class AmplitudeSpec:
    spec_id: str
    analysis_name: str
    label_type: str
    target_label: str
    target_value: Any
    rank: int
    method: str
    beta: float
    basis: np.ndarray
    train_direction: str = "retro"
    eval_direction: str = "retro"
    notes: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Low-rank subspace and amplitude sweeps on Δz_perp.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--train-batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--unstable-threshold", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-train-per-rank", type=int, default=8)
    parser.add_argument("--preferred-target-size", type=int, default=100)
    return parser.parse_args()


def _orthonormalize(basis: np.ndarray) -> np.ndarray:
    x = np.asarray(basis, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    q, _ = np.linalg.qr(x)
    return np.asarray(q, dtype=np.float32)


def _top_right_singular_vectors(x: np.ndarray, rank: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("Expected 2D matrix for SVD basis fit.")
    if min(arr.shape) < 1:
        raise ValueError("Empty matrix for SVD basis fit.")
    _, _, vh = np.linalg.svd(arr, full_matrices=False)
    r = min(int(rank), int(vh.shape[0]))
    basis = np.asarray(vh[:r].T, dtype=np.float32)
    return _orthonormalize(basis)


def _fit_target_pca_subspace(
    features: np.ndarray,
    labels: Sequence[Any],
    *,
    target_value: Any,
    rank: int,
) -> np.ndarray:
    labels_arr = np.asarray(labels, dtype=object)
    pos = labels_arr == target_value
    neg = ~pos
    x_pos = np.asarray(features[pos], dtype=np.float32)
    x_neg = np.asarray(features[neg], dtype=np.float32)
    if x_pos.shape[0] == 0 or x_neg.shape[0] == 0:
        raise ValueError("Degenerate target group for target-PCA subspace fit.")
    mu_neg = x_neg.mean(axis=0, keepdims=True)
    target_resid = x_pos - mu_neg
    return _top_right_singular_vectors(target_resid, rank=rank)


def _fit_global_pca_subspace(features: np.ndarray, rank: int) -> np.ndarray:
    arr = np.asarray(features, dtype=np.float32)
    arr = arr - arr.mean(axis=0, keepdims=True)
    return _top_right_singular_vectors(arr, rank=rank)


def _fit_shuffled_subspace(
    features: np.ndarray,
    labels: Sequence[Any],
    *,
    target_value: Any,
    rank: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    labels_arr = np.asarray(labels, dtype=object).copy()
    rng.shuffle(labels_arr)
    return _fit_target_pca_subspace(features, labels_arr.tolist(), target_value=target_value, rank=rank)


def _fit_random_subspace(dim: int, rank: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    basis = rng.standard_normal((dim, int(rank))).astype(np.float32)
    return _orthonormalize(basis)


def _allowed_ranks(n_target: int, rank_values: Sequence[int], min_train_per_rank: int) -> List[int]:
    out = []
    for rank in rank_values:
        if n_target >= int(min_train_per_rank) * int(rank):
            out.append(int(rank))
    return out


def _make_lowrank_specs(
    *,
    train_df: pd.DataFrame,
    label_type: str,
    target_values: Sequence[Any],
    rank_values: Sequence[int],
    include_controls: bool,
    seed: int,
    min_train_per_rank: int,
    analysis_name: str,
) -> List[SubspaceSpec]:
    features = np.stack(train_df["feature"].to_numpy())
    labels = train_df[label_type].tolist()
    dim = int(features.shape[1])
    global_cache = {rank: _fit_global_pca_subspace(features, rank=rank) for rank in rank_values}
    counts = train_df.groupby(label_type).size().to_dict()

    specs: List[SubspaceSpec] = []
    for idx, target_value in enumerate(target_values):
        target_label = str(target_value)
        n_target = int(counts.get(target_value, 0))
        for rank in _allowed_ranks(n_target, rank_values, min_train_per_rank):
            learned_basis = _fit_target_pca_subspace(features, labels, target_value=target_value, rank=rank)
            specs.append(
                SubspaceSpec(
                    spec_id=f"{analysis_name}_{label_type}_{target_label}_r{rank}_learned",
                    analysis_name=analysis_name,
                    label_type=label_type,
                    target_label=target_label,
                    target_value=target_value,
                    rank=int(rank),
                    method="learned",
                    basis=learned_basis,
                    notes="target_group_residual_pca_against_other_mean",
                )
            )
            if not include_controls:
                continue
            specs.append(
                SubspaceSpec(
                    spec_id=f"{analysis_name}_{label_type}_{target_label}_r{rank}_random",
                    analysis_name=analysis_name,
                    label_type=label_type,
                    target_label=target_label,
                    target_value=target_value,
                    rank=int(rank),
                    method="random",
                    basis=_fit_random_subspace(dim, rank=rank, seed=seed + 1000 + idx * 31 + rank),
                    notes="random_same_rank",
                )
            )
            specs.append(
                SubspaceSpec(
                    spec_id=f"{analysis_name}_{label_type}_{target_label}_r{rank}_shuffled",
                    analysis_name=analysis_name,
                    label_type=label_type,
                    target_label=target_label,
                    target_value=target_value,
                    rank=int(rank),
                    method="shuffled",
                    basis=_fit_shuffled_subspace(features, labels, target_value=target_value, rank=rank, seed=seed + 2000 + idx * 31 + rank),
                    notes="shuffled_label_target_pca",
                )
            )
            specs.append(
                SubspaceSpec(
                    spec_id=f"{analysis_name}_{label_type}_{target_label}_r{rank}_pca",
                    analysis_name=analysis_name,
                    label_type=label_type,
                    target_label=target_label,
                    target_value=target_value,
                    rank=int(rank),
                    method="pca",
                    basis=global_cache[rank].copy(),
                    notes="global_top_pca_same_rank",
                )
            )
    return specs


def _empty_counts() -> Dict[str, int]:
    return {
        "n_total": 0,
        "n_on": 0,
        "n_off": 0,
        "full_total_correct": 0,
        "full_on_correct": 0,
        "full_off_correct": 0,
        "abl_total_correct": 0,
        "abl_on_correct": 0,
        "abl_off_correct": 0,
    }


def _subspace_projection(delta_perp_bld: torch.Tensor, flow_mask_bld: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    coeff = torch.matmul(delta_perp_bld, basis)  # [B, L, r]
    proj = torch.matmul(coeff, basis.transpose(0, 1))
    return proj * flow_mask_bld


def _evaluate_lowrank_specs(
    model: torch.nn.Module,
    dataset,
    *,
    specs: Sequence[SubspaceSpec],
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
        meta = _batch_metadata(batch_cpu)

        full_out = _decode_endpoint_state(state, state["s1_bld"])
        full_correct = _evaluate_correctness_batch(batch_cpu, full_out, direction="retro")
        full_total_correct += int(sum(full_correct))
        full_total_n += int(len(full_correct))

        basis_cache: Dict[str, torch.Tensor] = {}
        for spec in specs:
            basis_cache[spec.spec_id] = torch.as_tensor(
                spec.basis,
                device=state["delta_perp_bld"].device,
                dtype=state["delta_perp_bld"].dtype,
            )

        for spec in specs:
            target_values = meta[spec.label_type]
            on_mask = np.asarray([lbl == spec.target_value for lbl in target_values], dtype=bool)
            off_mask = ~on_mask
            ctr = counters[spec.spec_id]
            ctr["n_total"] += len(full_correct)
            ctr["n_on"] += int(on_mask.sum())
            ctr["n_off"] += int(off_mask.sum())
            ctr["full_total_correct"] += int(sum(full_correct))
            ctr["full_on_correct"] += int(sum(full_correct[i] for i in range(len(full_correct)) if on_mask[i]))
            ctr["full_off_correct"] += int(sum(full_correct[i] for i in range(len(full_correct)) if off_mask[i]))

            proj = _subspace_projection(state["delta_perp_bld"], state["flow_mask_bld"], basis_cache[spec.spec_id])
            delta_perp_abl = state["delta_perp_bld"] - proj
            endpoint = state["s0_bld"] + state["delta_parallel_bld"] + delta_perp_abl
            out = _decode_endpoint_state(state, endpoint)
            abl_correct = _evaluate_correctness_batch(batch_cpu, out, direction="retro")
            ctr["abl_total_correct"] += int(sum(abl_correct))
            ctr["abl_on_correct"] += int(sum(abl_correct[i] for i in range(len(abl_correct)) if on_mask[i]))
            ctr["abl_off_correct"] += int(sum(abl_correct[i] for i in range(len(abl_correct)) if off_mask[i]))

    def _acc(num: int, den: int) -> float:
        return float(num / den) if den > 0 else float("nan")

    full_accuracy = float(full_total_correct / max(1, full_total_n))
    rows: List[Dict[str, Any]] = []
    for spec in specs:
        ctr = counters[spec.spec_id]
        full_on = _acc(ctr["full_on_correct"], ctr["n_on"])
        full_off = _acc(ctr["full_off_correct"], ctr["n_off"])
        abl_on = _acc(ctr["abl_on_correct"], ctr["n_on"])
        abl_off = _acc(ctr["abl_off_correct"], ctr["n_off"])
        rows.append(
            {
                "spec_id": spec.spec_id,
                "analysis_name": spec.analysis_name,
                "label_type": spec.label_type,
                "target_label": spec.target_label,
                "train_direction": spec.train_direction,
                "eval_direction": spec.eval_direction,
                "method": spec.method,
                "rank": int(spec.rank),
                "notes": spec.notes,
                "full_overall_accuracy": full_accuracy,
                "ablated_overall_accuracy": _acc(ctr["abl_total_correct"], ctr["n_total"]),
                "full_target_accuracy": full_on,
                "ablated_target_accuracy": abl_on,
                "full_other_accuracy": full_off,
                "ablated_other_accuracy": abl_off,
                "drop_on_target": full_on - abl_on if math.isfinite(full_on) and math.isfinite(abl_on) else float("nan"),
                "drop_on_others": full_off - abl_off if math.isfinite(full_off) and math.isfinite(abl_off) else float("nan"),
                "selective_drop": (
                    (full_on - abl_on) - (full_off - abl_off)
                    if math.isfinite(full_on) and math.isfinite(abl_on) and math.isfinite(full_off) and math.isfinite(abl_off)
                    else float("nan")
                ),
                "num_total": ctr["n_total"],
                "num_target": ctr["n_on"],
                "num_others": ctr["n_off"],
            }
        )
    return pd.DataFrame(rows)


def _pick_amplitude_targets(df: pd.DataFrame, unstable_threshold: int, preferred_target_size: int) -> pd.DataFrame:
    learned = df[df["method"] == "learned"].copy()
    if learned.empty:
        return learned
    learned = learned[learned["num_target"] >= int(unstable_threshold)].copy()
    if learned.empty:
        return learned
    picked_rows = []
    for label_type in sorted(pd.unique(learned["label_type"]).tolist()):
        sub = _prefer_large_groups(learned, label_type, preferred_target_size)
        if sub.empty:
            continue
        preferred = sub[sub["rank"] > 1].copy()
        if preferred.empty:
            preferred = sub
        preferred = preferred.sort_values(["selective_drop", "drop_on_target", "rank"], ascending=[False, False, False])
        picked_rows.append(preferred.iloc[0])
    return pd.DataFrame(picked_rows)


def _prefer_large_groups(df: pd.DataFrame, label_type: str, preferred_target_size: int) -> pd.DataFrame:
    sub = df[df["label_type"] == label_type].copy()
    if sub.empty:
        return sub
    preferred = sub[sub["num_target"] >= int(preferred_target_size)].copy()
    return preferred if not preferred.empty else sub


def _make_amplitude_specs(
    base_rows: pd.DataFrame,
    *,
    train_features_by_direction: Dict[str, pd.DataFrame],
    betas: Sequence[float],
    seed: int,
    include_controls: bool,
) -> List[AmplitudeSpec]:
    specs: List[AmplitudeSpec] = []
    for idx, row in base_rows.reset_index(drop=True).iterrows():
        label_type = str(row["label_type"])
        target_label = str(row["target_label"])
        target_value: Any = int(target_label) if label_type == "reaction_class" else target_label
        rank = int(row["rank"])
        train_df = train_features_by_direction["retro"]
        features = np.stack(train_df["feature"].to_numpy())
        labels = train_df[label_type].tolist()
        learned_basis = _fit_target_pca_subspace(features, labels, target_value=target_value, rank=rank)
        basis_specs = [
            ("learned", learned_basis, "target_group_residual_pca_against_other_mean"),
        ]
        if include_controls:
            basis_specs.extend(
                [
                    ("random", _fit_random_subspace(features.shape[1], rank=rank, seed=seed + 1000 + idx), "random_same_rank"),
                    ("shuffled", _fit_shuffled_subspace(features, labels, target_value=target_value, rank=rank, seed=seed + 2000 + idx), "shuffled_label_target_pca"),
                    ("pca", _fit_global_pca_subspace(features, rank=rank), "global_top_pca_same_rank"),
                ]
            )
        for method, basis, notes in basis_specs:
            for beta in betas:
                specs.append(
                    AmplitudeSpec(
                        spec_id=f"amplitude_{label_type}_{target_label}_r{rank}_{method}_b{beta:+.2f}",
                        analysis_name="amplitude_sweep",
                        label_type=label_type,
                        target_label=target_label,
                        target_value=target_value,
                        rank=rank,
                        method=method,
                        beta=float(beta),
                        basis=basis,
                        notes=notes,
                    )
                )
    return specs


def _evaluate_amplitude_specs(
    model: torch.nn.Module,
    dataset,
    *,
    specs: Sequence[AmplitudeSpec],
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
        meta = _batch_metadata(batch_cpu)

        full_out = _decode_endpoint_state(state, state["s1_bld"])
        full_correct = _evaluate_correctness_batch(batch_cpu, full_out, direction="retro")
        full_total_correct += int(sum(full_correct))
        full_total_n += int(len(full_correct))

        basis_cache: Dict[str, torch.Tensor] = {}
        for spec in specs:
            cache_key = f"{spec.label_type}:{spec.target_label}:{spec.rank}:{spec.method}"
            if cache_key not in basis_cache:
                basis_cache[cache_key] = torch.as_tensor(
                    spec.basis,
                    device=state["delta_perp_bld"].device,
                    dtype=state["delta_perp_bld"].dtype,
                )

        for spec in specs:
            target_values = meta[spec.label_type]
            on_mask = np.asarray([lbl == spec.target_value for lbl in target_values], dtype=bool)
            off_mask = ~on_mask
            ctr = counters[spec.spec_id]
            ctr["n_total"] += len(full_correct)
            ctr["n_on"] += int(on_mask.sum())
            ctr["n_off"] += int(off_mask.sum())
            ctr["full_total_correct"] += int(sum(full_correct))
            ctr["full_on_correct"] += int(sum(full_correct[i] for i in range(len(full_correct)) if on_mask[i]))
            ctr["full_off_correct"] += int(sum(full_correct[i] for i in range(len(full_correct)) if off_mask[i]))

            basis = basis_cache[f"{spec.label_type}:{spec.target_label}:{spec.rank}:{spec.method}"]
            proj = _subspace_projection(state["delta_perp_bld"], state["flow_mask_bld"], basis)
            delta_perp_beta = state["delta_perp_bld"] + float(spec.beta) * proj
            endpoint = state["s0_bld"] + state["delta_parallel_bld"] + delta_perp_beta
            out = _decode_endpoint_state(state, endpoint)
            beta_correct = _evaluate_correctness_batch(batch_cpu, out, direction="retro")
            ctr["abl_total_correct"] += int(sum(beta_correct))
            ctr["abl_on_correct"] += int(sum(beta_correct[i] for i in range(len(beta_correct)) if on_mask[i]))
            ctr["abl_off_correct"] += int(sum(beta_correct[i] for i in range(len(beta_correct)) if off_mask[i]))

    def _acc(num: int, den: int) -> float:
        return float(num / den) if den > 0 else float("nan")

    full_accuracy = float(full_total_correct / max(1, full_total_n))
    rows: List[Dict[str, Any]] = []
    for spec in specs:
        ctr = counters[spec.spec_id]
        full_on = _acc(ctr["full_on_correct"], ctr["n_on"])
        full_off = _acc(ctr["full_off_correct"], ctr["n_off"])
        beta_on = _acc(ctr["abl_on_correct"], ctr["n_on"])
        beta_off = _acc(ctr["abl_off_correct"], ctr["n_off"])
        rows.append(
            {
                "spec_id": spec.spec_id,
                "analysis_name": spec.analysis_name,
                "label_type": spec.label_type,
                "target_label": spec.target_label,
                "method": spec.method,
                "rank": int(spec.rank),
                "beta": float(spec.beta),
                "notes": spec.notes,
                "full_overall_accuracy": full_accuracy,
                "beta_overall_accuracy": _acc(ctr["abl_total_correct"], ctr["n_total"]),
                "full_target_accuracy": full_on,
                "beta_target_accuracy": beta_on,
                "full_other_accuracy": full_off,
                "beta_other_accuracy": beta_off,
                "delta_target": beta_on - full_on if math.isfinite(beta_on) and math.isfinite(full_on) else float("nan"),
                "delta_others": beta_off - full_off if math.isfinite(beta_off) and math.isfinite(full_off) else float("nan"),
                "num_target": ctr["n_on"],
                "num_others": ctr["n_off"],
            }
        )
    return pd.DataFrame(rows)


def _make_control_subset(lowrank_df: pd.DataFrame, unstable_threshold: int, preferred_target_size: int) -> pd.DataFrame:
    learned = lowrank_df[(lowrank_df["method"] == "learned") & (lowrank_df["num_target"] >= int(unstable_threshold))].copy()
    if learned.empty:
        return learned
    chosen = []
    for label_type in sorted(pd.unique(learned["label_type"]).tolist()):
        sub = _prefer_large_groups(learned, label_type, preferred_target_size)
        if sub.empty:
            continue
        preferred = sub[sub["rank"] > 1].copy()
        if preferred.empty:
            preferred = sub
        preferred = preferred.sort_values(["selective_drop", "drop_on_target", "rank"], ascending=[False, False, False])
        chosen.append(preferred.iloc[0][["label_type", "target_label"]])
    if not chosen:
        return pd.DataFrame(columns=["label_type", "target_label"])
    out = pd.DataFrame(chosen).drop_duplicates()
    return out


def _plot_lowrank(lowrank_df: pd.DataFrame, plot_path: Path, unstable_threshold: int) -> None:
    import matplotlib.pyplot as plt

    learned = lowrank_df[(lowrank_df["method"] == "learned") & (lowrank_df["num_target"] >= int(unstable_threshold))].copy()
    if learned.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, label_type, title in zip(
        axes,
        ["reaction_class", "bond_edit_count_bucket"],
        ["Reaction Class", "Bond-Edit Bucket"],
    ):
        sub = learned[learned["label_type"] == label_type].copy()
        for target_label, group in sub.groupby("target_label"):
            group = group.sort_values("rank")
            ax.plot(group["rank"], group["selective_drop"], marker="o", alpha=0.7, label=str(target_label))
        ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.5)
        ax.set_title(title)
        ax.set_xlabel("Rank")
        ax.set_ylabel("Selective drop")
        ax.grid(True, alpha=0.3)
    if len(axes[0].lines) <= 10:
        axes[0].legend(title="target", fontsize=8)
    fig.suptitle("Low-Rank Selective Ablation Sweep")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_amplitude(amplitude_df: pd.DataFrame, plot_path: Path) -> None:
    import matplotlib.pyplot as plt

    learned = amplitude_df[amplitude_df["method"] == "learned"].copy()
    if learned.empty:
        return
    fig, axes = plt.subplots(1, len(pd.unique(learned["label_type"])), figsize=(12, 4))
    if not isinstance(axes, np.ndarray):
        axes = np.asarray([axes])
    for ax, (label_type, sub) in zip(axes, learned.groupby("label_type")):
        sub = sub.sort_values("beta")
        ax.plot(sub["beta"], sub["beta_target_accuracy"], marker="o", color="#d62728", label="target")
        ax.plot(sub["beta"], sub["beta_other_accuracy"], marker="o", color="#1f77b4", label="others")
        ax.plot(sub["beta"], sub["beta_overall_accuracy"], marker="o", color="#2ca02c", label="overall")
        first = sub.iloc[0]
        ax.set_title(f"{label_type}: {first['target_label']} (r={int(first['rank'])})")
        ax.set_xlabel("beta")
        ax.set_ylabel("accuracy")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Amplitude Sweep On Learned Low-Rank Subspace")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _lowrank_summary_markdown(lowrank_df: pd.DataFrame, unstable_threshold: int, preferred_target_size: int) -> str:
    learned = lowrank_df[(lowrank_df["method"] == "learned") & (lowrank_df["num_target"] >= int(unstable_threshold))].copy()
    if learned.empty:
        return "# Low-Rank Ablation Summary\n\n没有稳定分组。"

    picked = _pick_amplitude_targets(learned, unstable_threshold, preferred_target_size)
    rows = [
        [
            row["label_type"],
            row["target_label"],
            int(row["rank"]),
            int(row["num_target"]),
            f"{row['drop_on_target']:.4f}",
            f"{row['drop_on_others']:.4f}",
            f"{row['selective_drop']:.4f}",
        ]
        for _, row in picked.iterrows()
    ]

    rank_means = (
        learned.groupby(["label_type", "rank"], as_index=False)["selective_drop"]
        .mean()
        .sort_values(["label_type", "rank"])
    )
    rank_rows = [
        [
            row["label_type"],
            int(row["rank"]),
            f"{row['selective_drop']:.4f}",
        ]
        for _, row in rank_means.iterrows()
    ]

    reaction = _prefer_large_groups(learned, "reaction_class", preferred_target_size)
    bond = _prefer_large_groups(learned, "bond_edit_count_bucket", preferred_target_size)
    best_reaction = reaction.sort_values("selective_drop", ascending=False).iloc[0] if not reaction.empty else None
    best_bond = bond.sort_values("selective_drop", ascending=False).iloc[0] if not bond.empty else None
    return "\n\n".join(
        [
            "# Low-Rank Ablation Summary",
            "## Setup",
            "- 方法：在 retro train pooled `Δz_perp` 上，对目标组样本相对 one-vs-rest 均值的残差做 PCA，取前 r 个右奇异向量形成子空间。",
            "- 在 retro test 的 sequence-level `Δz_perp` 上，仅删除该子空间投影，再按官方 retro 路径解码。",
            "- rank sweep: `1 / 2 / 4 / 8 / 16`，当 train 目标样本数不足 `8 * rank` 时跳过该 rank。",
            "## Best Stable Learned Rows",
            markdown_table(
                ["label_type", "target", "rank", "n", "drop_target", "drop_others", "selective_drop"],
                rows,
            ),
            "## Mean Selective Drop By Rank",
            markdown_table(
                ["label_type", "rank", "mean_selective_drop"],
                rank_rows,
            ),
            "## Interpretation",
            (
                f"- reaction_class 最强稳定行：target `{best_reaction['target_label']}`，rank `{int(best_reaction['rank'])}`，"
                f"`selective_drop={float(best_reaction['selective_drop']):.4f}`。"
                if best_reaction is not None
                else "- reaction_class 没有稳定 learned 行。"
            ),
            (
                f"- bond_edit_count 最强稳定行：target `{best_bond['target_label']}`，rank `{int(best_bond['rank'])}`，"
                f"`selective_drop={float(best_bond['selective_drop']):.4f}`。"
                if best_bond is not None
                else "- bond_edit_count 没有稳定 learned 行。"
            ),
            "- 若 selective effect 只在 `rank > 1` 才出现，说明 steering code 更像分布式低秩子空间而不是单轴。",
            "- 若所有 rank 都接近 0，则当前证据更支持 steering code 是更高维或更纠缠的结构。",
        ]
    )


def _controls_markdown(lowrank_controls_df: pd.DataFrame, amplitude_controls_df: pd.DataFrame) -> str:
    sections = ["# Controls Summary"]
    if not lowrank_controls_df.empty:
        rows = [
            [
                row["label_type"],
                row["target_label"],
                int(row["rank"]),
                row["method"],
                f"{row['selective_drop']:.4f}",
            ]
            for _, row in lowrank_controls_df.iterrows()
        ]
        sections.extend(
            [
                "## Low-Rank Controls",
                markdown_table(["label_type", "target", "rank", "method", "selective_drop"], rows),
            ]
        )
    if not amplitude_controls_df.empty:
        rows = [
            [
                row["label_type"],
                row["target_label"],
                int(row["rank"]),
                row["method"],
                f"{row['beta']:+.2f}",
                f"{row['delta_target']:.4f}",
                f"{row['delta_others']:.4f}",
            ]
            for _, row in amplitude_controls_df.iterrows()
        ]
        sections.extend(
            [
                "## Amplitude Controls",
                markdown_table(["label_type", "target", "rank", "method", "beta", "delta_target", "delta_others"], rows),
            ]
        )
    sections.append("若 learned 行没有比 random / shuffled / global PCA 更干净的选择性响应，就不能把低秩子空间解释成稳定的 group-specific causal code。")
    return "\n\n".join(sections)


def _amplitude_summary_markdown(amplitude_df: pd.DataFrame) -> str:
    learned = amplitude_df[amplitude_df["method"] == "learned"].copy()
    if learned.empty:
        return "# Amplitude Sweep Summary\n\n没有 amplitude 结果。"
    rows = []
    for (label_type, target_label), sub in learned.groupby(["label_type", "target_label"]):
        sub = sub.sort_values("beta")
        best_down = sub.loc[sub["beta"] == -1.0].iloc[0] if (-1.0 in set(sub["beta"])) else sub.iloc[0]
        best_up = sub.loc[sub["beta"] == 1.0].iloc[0] if (1.0 in set(sub["beta"])) else sub.iloc[-1]
        rows.append(
            [
                label_type,
                target_label,
                int(sub.iloc[0]["rank"]),
                f"{best_down['beta_target_accuracy']:.4f}",
                f"{best_down['beta_other_accuracy']:.4f}",
                f"{best_up['beta_target_accuracy']:.4f}",
                f"{best_up['beta_other_accuracy']:.4f}",
            ]
        )
    return "\n\n".join(
        [
            "# Amplitude Sweep Summary",
            markdown_table(
                ["label_type", "target", "rank", "target@beta=-1", "others@beta=-1", "target@beta=+1", "others@beta=+1"],
                rows,
            ),
            "如果 target/others 随 beta 呈现平滑且分化的变化，说明该子空间更像可调 steering component；若整体平坦，则说明该低秩子空间并没有形成可操作的行为杠杆。",
        ]
    )


def _cross_direction_summary_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "# Cross-Direction Low-Rank Summary\n\n本轮未运行 cross-direction low-rank，因为 Part 1 没有出现足够明确的 `rank > 1` 选择性效应。"
    rows = [
        [
            row["target_label"],
            int(row["rank"]),
            f"{row['drop_on_target']:.4f}",
            f"{row['drop_on_others']:.4f}",
            f"{row['selective_drop']:.4f}",
        ]
        for _, row in df.iterrows()
    ]
    return "\n\n".join(
        [
            "# Cross-Direction Low-Rank Summary",
            markdown_table(["target", "rank", "drop_target", "drop_others", "selective_drop"], rows),
            "只有在 retro 内部已出现较清楚的 `rank > 1` 选择性效应时，跨方向 low-rank causal transfer 才有解释价值。",
        ]
    )


def _final_note_markdown(lowrank_df: pd.DataFrame, amplitude_df: pd.DataFrame, unstable_threshold: int, preferred_target_size: int) -> str:
    learned = lowrank_df[(lowrank_df["method"] == "learned") & (lowrank_df["num_target"] >= int(unstable_threshold))].copy()
    if learned.empty:
        return "# Distributed Steering Note\n\n当前没有稳定 learned low-rank 结果。"
    rank1 = learned[learned["rank"] == 1]["selective_drop"].max() if (learned["rank"] == 1).any() else float("nan")
    gt1 = learned[learned["rank"] > 1]["selective_drop"].max() if (learned["rank"] > 1).any() else float("nan")
    best = learned.sort_values("selective_drop", ascending=False).iloc[0]
    preferred = learned[learned["num_target"] >= int(preferred_target_size)].copy()
    best_preferred = preferred.sort_values("selective_drop", ascending=False).iloc[0] if not preferred.empty else None

    amp_text = "未运行 amplitude。"
    amp_learned = amplitude_df[amplitude_df["method"] == "learned"].copy()
    if not amp_learned.empty:
        rows = []
        for (label_type, target_label), sub in amp_learned.groupby(["label_type", "target_label"]):
            sub = sub.sort_values("beta")
            target_span = float(sub["beta_target_accuracy"].max() - sub["beta_target_accuracy"].min())
            other_span = float(sub["beta_other_accuracy"].max() - sub["beta_other_accuracy"].min())
            rows.append(f"{label_type}:{target_label} target_span={target_span:.4f}, other_span={other_span:.4f}")
        amp_text = "; ".join(rows)

    return "\n\n".join(
        [
            "# Distributed Steering Note",
            f"1. `rank > 1` 是否才出现选择性效应：rank1 最大 `selective_drop={rank1:.4f}`，rank>1 最大 `selective_drop={gt1:.4f}`。"
            if math.isfinite(rank1) and math.isfinite(gt1)
            else "1. `rank > 1` 的相对表现无法稳定判断。",
            f"2. 当前最强 learned 结果是 `{best['label_type']} / target {best['target_label']} / rank {int(best['rank'])}`，`selective_drop={float(best['selective_drop']):.4f}`。"
            " 若它明显高于 rank1，则更支持 distributed low-rank code；若仍接近 0，则更像更高维或更纠缠的 steering structure。",
            (
                f"补充：在 `num_target >= {preferred_target_size}` 的更稳分组里，最强的是 "
                f"`{best_preferred['label_type']} / target {best_preferred['target_label']} / rank {int(best_preferred['rank'])}`，"
                f"`selective_drop={float(best_preferred['selective_drop']):.4f}`。"
                if best_preferred is not None
                else f"补充：没有 `num_target >= {preferred_target_size}` 的分组。"
            ),
            f"3. amplitude sweep: {amp_text}",
            "4. 当前最干净的因果图景应表述为：`Δz_perp` 整体上是功能重要的 steering component；如果 low-rank ablation 只在较高 rank 才出现选择性，说明 steering code 更像分布式低秩结构；如果 amplitude 仍然平坦，则该结构虽然存在于总体几何/功能上，但还没有被当前简单线性子空间操作干净分离出来。",
        ]
    )


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    device = torch.device(args.device)

    model, _ = load_model(args.checkpoint, device)
    train_dataset = load_h5_dataset("train", args.h5_root)
    test_dataset = load_h5_dataset("test", args.h5_root)

    retro_train = _collect_delta_perp_features(
        model,
        train_dataset,
        direction="retro",
        device=device,
        batch_size=int(args.train_batch_size),
    )
    forward_train = _collect_delta_perp_features(
        model,
        train_dataset,
        direction="forward",
        device=device,
        batch_size=int(args.train_batch_size),
    )
    train_features_by_direction = {"retro": retro_train, "forward": forward_train}

    rank_values = [1, 2, 4, 8, 16]
    reaction_classes = sorted(int(x) for x in pd.unique(retro_train["reaction_class"]).tolist())
    bond_buckets = [x for x in ["1", "2", "3+"] if x in set(retro_train["bond_edit_count_bucket"].astype(str))]

    lowrank_class_specs = _make_lowrank_specs(
        train_df=retro_train,
        label_type="reaction_class",
        target_values=reaction_classes,
        rank_values=rank_values,
        include_controls=False,
        seed=int(args.seed),
        min_train_per_rank=int(args.min_train_per_rank),
        analysis_name="lowrank_class",
    )
    lowrank_bond_specs = _make_lowrank_specs(
        train_df=retro_train[retro_train["bond_edit_count_bucket"].astype(str).isin(bond_buckets)].copy(),
        label_type="bond_edit_count_bucket",
        target_values=bond_buckets,
        rank_values=rank_values,
        include_controls=False,
        seed=int(args.seed) + 100,
        min_train_per_rank=int(args.min_train_per_rank),
        analysis_name="lowrank_bond_edit",
    )
    lowrank_learned_df = _evaluate_lowrank_specs(
        model,
        test_dataset,
        specs=lowrank_class_specs + lowrank_bond_specs,
        device=device,
        batch_size=int(args.eval_batch_size),
    )

    lowrank_class_df = lowrank_learned_df[lowrank_learned_df["label_type"] == "reaction_class"].copy()
    lowrank_bond_df = lowrank_learned_df[lowrank_learned_df["label_type"] == "bond_edit_count_bucket"].copy()
    lowrank_class_df.to_csv(out_dir / "lowrank_class_ablation.csv", index=False)
    lowrank_bond_df.to_csv(out_dir / "lowrank_bond_edit_ablation.csv", index=False)

    control_targets = _make_control_subset(
        lowrank_learned_df,
        int(args.unstable_threshold),
        int(args.preferred_target_size),
    )
    lowrank_controls_df = pd.DataFrame()
    if not control_targets.empty:
        control_specs: List[SubspaceSpec] = []
        for _, row in control_targets.iterrows():
            label_type = str(row["label_type"])
            target_label = str(row["target_label"])
            target_value: Any = int(target_label) if label_type == "reaction_class" else target_label
            target_train_df = retro_train if label_type == "reaction_class" else retro_train[retro_train["bond_edit_count_bucket"].astype(str).isin(bond_buckets)].copy()
            target_ranks = sorted(
                lowrank_learned_df[
                    (lowrank_learned_df["label_type"] == label_type)
                    & (lowrank_learned_df["target_label"].astype(str) == target_label)
                ]["rank"].unique().tolist()
            )
            control_specs.extend(
                _make_lowrank_specs(
                    train_df=target_train_df,
                    label_type=label_type,
                    target_values=[target_value],
                    rank_values=target_ranks,
                    include_controls=True,
                    seed=int(args.seed) + 500,
                    min_train_per_rank=int(args.min_train_per_rank),
                    analysis_name="lowrank_controls",
                )
            )
        lowrank_controls_df = _evaluate_lowrank_specs(
            model,
            test_dataset,
            specs=control_specs,
            device=device,
            batch_size=int(args.eval_batch_size),
        )
        lowrank_controls_df.to_csv(out_dir / "lowrank_controls.csv", index=False)
    else:
        pd.DataFrame().to_csv(out_dir / "lowrank_controls.csv", index=False)

    amplitude_targets = _pick_amplitude_targets(
        lowrank_learned_df,
        int(args.unstable_threshold),
        int(args.preferred_target_size),
    )
    beta_values = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0]
    amplitude_df = pd.DataFrame()
    amplitude_controls_df = pd.DataFrame()
    if not amplitude_targets.empty:
        amplitude_specs = _make_amplitude_specs(
            amplitude_targets,
            train_features_by_direction=train_features_by_direction,
            betas=beta_values,
            seed=int(args.seed) + 800,
            include_controls=True,
        )
        amplitude_all_df = _evaluate_amplitude_specs(
            model,
            test_dataset,
            specs=amplitude_specs,
            device=device,
            batch_size=int(args.eval_batch_size),
        )
        amplitude_df = amplitude_all_df[amplitude_all_df["method"] == "learned"].copy()
        amplitude_controls_df = amplitude_all_df[amplitude_all_df["method"] != "learned"].copy()
        amplitude_df[amplitude_df["label_type"] == "reaction_class"].to_csv(out_dir / "amplitude_sweep_class.csv", index=False)
        amplitude_df[amplitude_df["label_type"] == "bond_edit_count_bucket"].to_csv(out_dir / "amplitude_sweep_bond_edit.csv", index=False)
        amplitude_controls_df.to_csv(out_dir / "amplitude_controls.csv", index=False)
    else:
        pd.DataFrame().to_csv(out_dir / "amplitude_sweep_class.csv", index=False)
        pd.DataFrame().to_csv(out_dir / "amplitude_sweep_bond_edit.csv", index=False)
        pd.DataFrame().to_csv(out_dir / "amplitude_controls.csv", index=False)

    cross_direction_df = pd.DataFrame()
    meaningful = lowrank_learned_df[
        (lowrank_learned_df["method"] == "learned")
        & (lowrank_learned_df["rank"] > 1)
        & (lowrank_learned_df["num_target"] >= int(args.unstable_threshold))
        & (lowrank_learned_df["num_target"] >= int(args.preferred_target_size))
        & (lowrank_learned_df["selective_drop"] > 0.01)
        & (lowrank_learned_df["label_type"] == "reaction_class")
    ].copy()
    if not meaningful.empty:
        chosen = meaningful.sort_values(["selective_drop", "drop_on_target"], ascending=[False, False]).head(3)
        specs: List[SubspaceSpec] = []
        forward_features = np.stack(forward_train["feature"].to_numpy())
        forward_labels = forward_train["reaction_class"].tolist()
        for _, row in chosen.iterrows():
            target_label = str(row["target_label"])
            target_value = int(target_label)
            rank = int(row["rank"])
            basis = _fit_target_pca_subspace(forward_features, forward_labels, target_value=target_value, rank=rank)
            specs.append(
                SubspaceSpec(
                    spec_id=f"cross_direction_reaction_class_{target_label}_r{rank}",
                    analysis_name="cross_direction_lowrank",
                    label_type="reaction_class",
                    target_label=target_label,
                    target_value=target_value,
                    rank=rank,
                    method="learned",
                    basis=basis,
                    train_direction="forward",
                    eval_direction="retro",
                    notes="forward_target_group_residual_pca",
                )
            )
        cross_direction_df = _evaluate_lowrank_specs(
            model,
            test_dataset,
            specs=specs,
            device=device,
            batch_size=int(args.eval_batch_size),
        )
        cross_direction_df.to_csv(out_dir / "cross_direction_lowrank_ablation.csv", index=False)
    else:
        pd.DataFrame().to_csv(out_dir / "cross_direction_lowrank_ablation.csv", index=False)

    try:
        _plot_lowrank(lowrank_learned_df, out_dir / "lowrank_selective_plots.png", int(args.unstable_threshold))
        if not amplitude_df.empty:
            _plot_amplitude(amplitude_df, out_dir / "amplitude_sweep_plots.png")
    except Exception as exc:  # pragma: no cover
        (out_dir / "plot_warning.txt").write_text(f"Plotting skipped due to error: {exc}\n", encoding="utf-8")

    _write_markdown(
        out_dir / "lowrank_ablation_summary.md",
        _lowrank_summary_markdown(
            lowrank_learned_df,
            int(args.unstable_threshold),
            int(args.preferred_target_size),
        ),
    )
    _write_markdown(
        out_dir / "amplitude_sweep_summary.md",
        _amplitude_summary_markdown(amplitude_df),
    )
    _write_markdown(
        out_dir / "controls_summary.md",
        _controls_markdown(lowrank_controls_df, amplitude_controls_df),
    )
    _write_markdown(
        out_dir / "cross_direction_lowrank_summary.md",
        _cross_direction_summary_markdown(cross_direction_df),
    )
    _write_markdown(
        out_dir / "distributed_steering_note.md",
        _final_note_markdown(
            lowrank_learned_df,
            amplitude_df,
            int(args.unstable_threshold),
            int(args.preferred_target_size),
        ),
    )

    json_dump(
        {
            "rank_values": rank_values,
            "reaction_classes": reaction_classes,
            "bond_buckets": bond_buckets,
            "num_lowrank_learned_specs": int(len(lowrank_class_specs) + len(lowrank_bond_specs)),
            "num_amplitude_targets": int(len(amplitude_targets)),
        },
        out_dir / "lowrank_and_amplitude_summary.json",
    )
    print(f"Saved low-rank and amplitude outputs to {out_dir}")


if __name__ == "__main__":
    main()
