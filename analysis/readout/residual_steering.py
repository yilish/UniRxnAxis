from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.center_aware_and_local import (  # noqa: E402
    _collect_center_summary_features,
    _fit_basis,
)
from analysis.readout.common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_H5_ROOT,
    DEFAULT_OUTPUT_ROOT,
    ensure_dir,
    json_dump,
    load_h5_dataset,
    load_model,
    markdown_table,
)
from analysis.readout.eval_parallel_vs_residual import _eval_sample, _move_batch_to_device  # noqa: E402
from analysis.readout.intermediate_state_decode import _sample_proxy_row  # noqa: E402
from analysis.readout.lowrank_and_amplitude import (  # noqa: E402
    _fit_global_pca_subspace,
    _fit_shuffled_subspace,
    _fit_target_pca_subspace,
    _fit_random_subspace,
    _subspace_projection,
)
from analysis.readout.selective_ablation import (  # noqa: E402
    _batch_metadata,
    _build_loader,
    _collect_delta_perp_features,
    _decode_endpoint_state,
    _evaluate_correctness_batch,
    _extract_direction_state,
)


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_residual_steering"
BETA_VALUES = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0]
LOCALIZED_BETAS = [-1.0, 1.0]
TARGET_DEFS = [
    ("reaction_class", 3, "reaction_class=3"),
    ("reaction_class", 6, "reaction_class=6"),
    ("bond_edit_count_bucket", "3+", "bond_edit_count_bucket=3+"),
]


@dataclass
class SteeringSubspace:
    spec_id: str
    label_type: str
    target_value: Any
    target_label: str
    rank: int
    family: str
    fit_source: str
    basis: np.ndarray
    notes: str = ""
    candidate_priority: int = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Residual steering experiment on trusted USPTO-50K H5.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--train-batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--topk-center", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _target_mask(meta: Dict[str, List[Any]], label_type: str, target_value: Any) -> np.ndarray:
    return np.asarray([lbl == target_value for lbl in meta[label_type]], dtype=bool)


def _center_mask_from_batch(batch_cpu: Dict[str, Any], flow_mask_bld: torch.Tensor) -> torch.Tensor:
    center_mask = batch_cpu["delta_B"].ne(0)
    center_mask = (center_mask.any(dim=-1) | center_mask.any(dim=-2)).bool()
    return center_mask.to(flow_mask_bld.device) & flow_mask_bld.squeeze(-1).bool()


def _topk_center_mask(perturb_bld: torch.Tensor, center_mask_bl: torch.Tensor, k: int) -> torch.Tensor:
    magnitudes = perturb_bld.norm(dim=-1)
    masked = magnitudes.masked_fill(~center_mask_bl, float("-inf"))
    topk = min(int(k), int(masked.shape[1]))
    values, indices = torch.topk(masked, k=topk, dim=1)
    keep = torch.zeros_like(center_mask_bl, dtype=torch.bool)
    valid = torch.isfinite(values)
    keep.scatter_(1, indices, valid)
    return keep & center_mask_bl


def _fit_main_subspaces(
    train_features: pd.DataFrame,
    center_features: pd.DataFrame,
    *,
    seed: int,
) -> List[SteeringSubspace]:
    features = np.stack(train_features["feature"].to_numpy()).astype(np.float32)
    specs: List[SteeringSubspace] = []
    for idx, (label_type, target_value, target_label) in enumerate(TARGET_DEFS):
        pooled_basis = _fit_target_pca_subspace(
            features,
            train_features[label_type].tolist(),
            target_value=target_value,
            rank=16,
        )
        specs.append(
            SteeringSubspace(
                spec_id=f"{label_type}_{target_label}_pooled_learned_r16".replace("=", "_"),
                label_type=label_type,
                target_value=target_value,
                target_label=target_label,
                rank=16,
                family="pooled_lowrank",
                fit_source="retro_train_pooled_delta_perp",
                basis=pooled_basis,
                notes="trusted main steering subspace; one-vs-rest residual PCA",
                candidate_priority=1,
            )
        )
        if (label_type, target_value) in {("reaction_class", 3), ("bond_edit_count_bucket", "3+")}:
            center_basis = _fit_basis(
                center_features,
                method_family="center_vs_noncenter_contrastive",
                label_type=label_type,
                target_value=target_value,
                rank=16,
                seed=seed + idx * 17,
                control_type="learned",
            )
            specs.append(
                SteeringSubspace(
                    spec_id=f"{label_type}_{target_label}_center_learned_r16".replace("=", "_"),
                    label_type=label_type,
                    target_value=target_value,
                    target_label=target_label,
                    rank=16,
                    family="center_contrastive",
                    fit_source="retro_train_center_delta_perp",
                    basis=center_basis,
                    notes="optional center-aware candidate; strongest prior center-aware family",
                    candidate_priority=2,
                )
            )
    return specs


def _fit_control_subspaces(
    train_features: pd.DataFrame,
    *,
    seed: int,
) -> List[SteeringSubspace]:
    features = np.stack(train_features["feature"].to_numpy()).astype(np.float32)
    specs: List[SteeringSubspace] = []
    for idx, (label_type, target_value, target_label) in enumerate(TARGET_DEFS):
        labels = train_features[label_type].tolist()
        for family, basis, notes in [
            (
                "random_same_rank",
                _fit_random_subspace(features.shape[1], rank=16, seed=seed + 100 + idx),
                "negative control",
            ),
            (
                "shuffled_label",
                _fit_shuffled_subspace(
                    features,
                    labels,
                    target_value=target_value,
                    rank=16,
                    seed=seed + 200 + idx,
                ),
                "negative control",
            ),
            (
                "global_pca",
                _fit_global_pca_subspace(features, rank=16),
                "negative control",
            ),
        ]:
            specs.append(
                SteeringSubspace(
                    spec_id=f"{label_type}_{target_label}_{family}_r16".replace("=", "_"),
                    label_type=label_type,
                    target_value=target_value,
                    target_label=target_label,
                    rank=16,
                    family=family,
                    fit_source="retro_train_pooled_delta_perp",
                    basis=basis,
                    notes=notes,
                    candidate_priority=99,
                )
            )
    return specs


def _empty_counter() -> Dict[str, float]:
    return {
        "num_total": 0.0,
        "num_target": 0.0,
        "num_non_target": 0.0,
        "correct_total": 0.0,
        "correct_target": 0.0,
        "correct_non_target": 0.0,
    }


def _acc(num: float, den: float) -> float:
    return float(num / den) if den > 0 else float("nan")


def _aggregate_official_rows(rows: Iterable[Dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    baseline = df[df["beta"] == 0.0].copy()
    baseline = baseline.rename(
        columns={
            "official_accuracy": "baseline_overall_accuracy",
            "target_accuracy": "baseline_target_accuracy",
            "non_target_accuracy": "baseline_non_target_accuracy",
        }
    )
    df = df.merge(
        baseline[
            [
                "spec_id",
                "variant",
                "baseline_overall_accuracy",
                "baseline_target_accuracy",
                "baseline_non_target_accuracy",
            ]
        ],
        on=["spec_id", "variant"],
        how="left",
    )
    df["overall_delta_vs_beta0"] = df["official_accuracy"] - df["baseline_overall_accuracy"]
    df["target_delta_vs_beta0"] = df["target_accuracy"] - df["baseline_target_accuracy"]
    df["non_target_delta_vs_beta0"] = df["non_target_accuracy"] - df["baseline_non_target_accuracy"]
    df["selective_delta_vs_beta0"] = df["target_delta_vs_beta0"] - df["non_target_delta_vs_beta0"]
    return df


@torch.no_grad()
def _evaluate_official_steering(
    model: torch.nn.Module,
    dataset,
    specs: Sequence[SteeringSubspace],
    *,
    device: torch.device,
    batch_size: int,
    betas: Sequence[float],
    variants: Sequence[str],
    topk_center: int,
) -> pd.DataFrame:
    counters: Dict[str, Dict[str, float]] = {}
    for spec in specs:
        for variant in variants:
            for beta in betas:
                counters[f"{spec.spec_id}|{variant}|{beta:+.2f}"] = _empty_counter()

    for batch_cpu_raw in _build_loader(dataset, batch_size=batch_size, shuffle=False):
        batch_cpu = {
            k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in batch_cpu_raw.items()
        }
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch, direction="retro")
        meta = _batch_metadata(batch_cpu)
        center_mask_bl = _center_mask_from_batch(batch_cpu, state["flow_mask_bld"])

        basis_cache: Dict[str, torch.Tensor] = {}
        proj_cache: Dict[str, torch.Tensor] = {}
        for spec in specs:
            basis = torch.as_tensor(spec.basis, device=device, dtype=state["delta_perp_bld"].dtype)
            basis_cache[spec.spec_id] = basis
            proj_cache[spec.spec_id] = _subspace_projection(state["delta_perp_bld"], state["flow_mask_bld"], basis)

        for spec in specs:
            on_mask = _target_mask(meta, spec.label_type, spec.target_value)
            off_mask = ~on_mask
            base_proj = proj_cache[spec.spec_id]
            variant_proj = {"global": base_proj}
            if "center_only" in variants:
                variant_proj["center_only"] = base_proj * center_mask_bl.unsqueeze(-1)
            if "topk_center" in variants:
                keep_mask = _topk_center_mask(base_proj, center_mask_bl, k=topk_center)
                variant_proj["topk_center"] = base_proj * keep_mask.unsqueeze(-1)

            for variant in variants:
                for beta in betas:
                    if float(beta) == 0.0:
                        endpoint = state["s1_bld"]
                    else:
                        delta_perp_beta = state["delta_perp_bld"] + float(beta) * variant_proj[variant]
                        endpoint = state["s0_bld"] + state["delta_parallel_bld"] + delta_perp_beta
                    out = _decode_endpoint_state(state, endpoint)
                    correct = _evaluate_correctness_batch(batch_cpu, out, direction="retro")
                    key = f"{spec.spec_id}|{variant}|{beta:+.2f}"
                    ctr = counters[key]
                    ctr["num_total"] += len(correct)
                    ctr["num_target"] += float(on_mask.sum())
                    ctr["num_non_target"] += float(off_mask.sum())
                    ctr["correct_total"] += float(sum(correct))
                    ctr["correct_target"] += float(sum(correct[i] for i in range(len(correct)) if on_mask[i]))
                    ctr["correct_non_target"] += float(sum(correct[i] for i in range(len(correct)) if off_mask[i]))

    rows: List[Dict[str, Any]] = []
    by_id = {spec.spec_id: spec for spec in specs}
    for key, ctr in counters.items():
        spec_id, variant, beta_text = key.split("|")
        spec = by_id[spec_id]
        rows.append(
            {
                "spec_id": spec.spec_id,
                "label_type": spec.label_type,
                "target_label": spec.target_label,
                "target_value": str(spec.target_value),
                "subspace_family": spec.family,
                "fit_source": spec.fit_source,
                "rank": spec.rank,
                "variant": variant,
                "beta": float(beta_text),
                "num_total": int(ctr["num_total"]),
                "num_target": int(ctr["num_target"]),
                "num_non_target": int(ctr["num_non_target"]),
                "official_accuracy": _acc(ctr["correct_total"], ctr["num_total"]),
                "target_accuracy": _acc(ctr["correct_target"], ctr["num_target"]),
                "non_target_accuracy": _acc(ctr["correct_non_target"], ctr["num_non_target"]),
            }
        )
    return _aggregate_official_rows(rows)


def _proxy_group_rows(
    df: pd.DataFrame,
    *,
    spec: SteeringSubspace,
    beta: float,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    groups = [
        ("global", "all", df),
        ("reaction_class", "3", df[df["reaction_class"] == 3].copy()),
        ("reaction_class", "6", df[df["reaction_class"] == 6].copy()),
        ("bond_edit_count_bucket", "3+", df[df["bond_edit_count_bucket"].astype(str) == "3+"].copy()),
    ]
    for group_type, group_value, sub in groups:
        if sub.empty:
            continue
        rows.append(
            {
                "spec_id": spec.spec_id,
                "label_type": spec.label_type,
                "target_label": spec.target_label,
                "subspace_family": spec.family,
                "beta": float(beta),
                "eval_group_type": group_type,
                "eval_group_value": group_value,
                "num_samples": int(len(sub)),
                "official_accuracy": float(sub["official_correct"].mean()),
                "edit_count_match": float(sub["edit_count_match"].mean()),
                "edit_pair_f1": float(sub["edit_pair_f1"].mean()),
                "formed_f1": float(sub["formed_f1"].mean()),
                "broken_f1": float(sub["broken_f1"].mean()),
                "center_atom_f1": float(sub["center_atom_f1"].mean()),
            }
        )
    return rows


@torch.no_grad()
def _evaluate_structural_proxies(
    model: torch.nn.Module,
    dataset,
    specs: Sequence[SteeringSubspace],
    *,
    device: torch.device,
    batch_size: int,
    betas: Sequence[float],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    offset = 0
    for batch_cpu_raw in _build_loader(dataset, batch_size=batch_size, shuffle=False):
        batch_cpu = {
            k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in batch_cpu_raw.items()
        }
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch, direction="retro")
        batch_n = int(batch_cpu["rxn_type"].shape[0])

        proj_cache: Dict[str, torch.Tensor] = {}
        for spec in specs:
            basis = torch.as_tensor(spec.basis, device=device, dtype=state["delta_perp_bld"].dtype)
            proj_cache[spec.spec_id] = _subspace_projection(state["delta_perp_bld"], state["flow_mask_bld"], basis)

        for spec in specs:
            for beta in betas:
                if float(beta) == 0.0:
                    endpoint = state["s1_bld"]
                else:
                    delta_perp_beta = state["delta_perp_bld"] + float(beta) * proj_cache[spec.spec_id]
                    endpoint = state["s0_bld"] + state["delta_parallel_bld"] + delta_perp_beta
                sample_out = _decode_endpoint_state(state, endpoint)
                for j in range(batch_n):
                    single_batch = {
                        k: (v[j : j + 1] if isinstance(v, torch.Tensor) else [v[j]])
                        for k, v in batch_cpu.items()
                    }
                    single_out = {k: v[j : j + 1] for k, v in sample_out.items()}
                    eval_row = _eval_sample(batch_cpu=single_batch, sample_out=single_out, direction="retro")
                    row = _sample_proxy_row(
                        batch_cpu=single_batch,
                        sample_out=single_out,
                        direction="retro",
                        eval_row=eval_row,
                        stage_name="path",
                        sample_id=offset + j,
                    )
                    row["spec_id"] = spec.spec_id
                    row["beta"] = float(beta)
                    rows.append(row)
        offset += batch_n

    sample_df = pd.DataFrame(rows)
    agg_rows: List[Dict[str, Any]] = []
    for spec in specs:
        for beta in betas:
            sub = sample_df[(sample_df["spec_id"] == spec.spec_id) & (sample_df["beta"] == float(beta))].copy()
            agg_rows.extend(_proxy_group_rows(sub, spec=spec, beta=float(beta)))
    out = pd.DataFrame(agg_rows)
    if out.empty:
        return out
    baseline = out[out["beta"] == 0.0].copy()
    baseline = baseline.rename(
        columns={
            "official_accuracy": "baseline_official_accuracy",
            "edit_count_match": "baseline_edit_count_match",
            "edit_pair_f1": "baseline_edit_pair_f1",
            "formed_f1": "baseline_formed_f1",
            "broken_f1": "baseline_broken_f1",
            "center_atom_f1": "baseline_center_atom_f1",
        }
    )
    keys = ["spec_id", "eval_group_type", "eval_group_value"]
    out = out.merge(baseline[keys + [c for c in baseline.columns if c.startswith("baseline_")]], on=keys, how="left")
    for metric in ["official_accuracy", "edit_count_match", "edit_pair_f1", "formed_f1", "broken_f1", "center_atom_f1"]:
        out[f"{metric}_delta_vs_beta0"] = out[metric] - out[f"baseline_{metric}"]
    return out


def _subspace_metadata_df(specs: Sequence[SteeringSubspace]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "spec_id": spec.spec_id,
                "label_type": spec.label_type,
                "target_label": spec.target_label,
                "target_value": str(spec.target_value),
                "rank": spec.rank,
                "subspace_family": spec.family,
                "fit_source": spec.fit_source,
                "candidate_priority": spec.candidate_priority,
                "notes": spec.notes,
            }
            for spec in specs
        ]
    )


def _plot_main_steering(df: pd.DataFrame, plot_path: Path) -> None:
    base = df[(df["variant"] == "global") & (df["subspace_family"] == "pooled_lowrank")].copy()
    targets = ["reaction_class=3", "reaction_class=6", "bond_edit_count_bucket=3+"]
    colors = {"overall": "#4c78a8", "target": "#d62728", "non_target": "#2ca02c"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=False)
    for ax, target_label in zip(axes, targets):
        sub = base[base["target_label"] == target_label].sort_values("beta")
        ax.plot(sub["beta"], sub["official_accuracy"], color=colors["overall"], marker="o", label="overall")
        ax.plot(sub["beta"], sub["target_accuracy"], color=colors["target"], marker="o", label="target")
        ax.plot(sub["beta"], sub["non_target_accuracy"], color=colors["non_target"], marker="o", label="non-target")
        ax.axvline(0.0, color="#777777", linestyle="--", linewidth=1)
        ax.set_title(target_label)
        ax.set_xlabel("beta")
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("official retro accuracy")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _build_subspace_summary(sub_df: pd.DataFrame) -> str:
    rows = [
        [
            row["target_label"],
            row["subspace_family"],
            str(row["rank"]),
            row["fit_source"],
            row["notes"],
        ]
        for _, row in sub_df.sort_values(["target_label", "candidate_priority"]).iterrows()
    ]
    return "\n".join(
        [
            "# Steering Subspace Summary",
            "",
            "- 主 subspace 统一从 trusted USPTO-50K retro train `Δz_perp` 拟合。",
            "- 主候选优先用 pooled low-rank rank-16；`reaction_class=3` 和 `bond_edit_count_bucket=3+` 另外加一个 center-aware 对照。",
            "",
            markdown_table(["Target", "Family", "Rank", "Fit Source", "Notes"], rows),
        ]
    ) + "\n"


def _best_target_row(df: pd.DataFrame, target_label: str, family: str = "pooled_lowrank", variant: str = "global") -> pd.Series:
    sub = df[(df["target_label"] == target_label) & (df["subspace_family"] == family) & (df["variant"] == variant)].copy()
    sub = sub.sort_values("target_delta_vs_beta0")
    return sub.iloc[0]


def _build_official_summary(df: pd.DataFrame) -> str:
    focus = df[(df["variant"] == "global") & (df["subspace_family"] == "pooled_lowrank")].copy()
    rows = []
    for target_label in ["reaction_class=3", "reaction_class=6", "bond_edit_count_bucket=3+"]:
        worst = _best_target_row(focus, target_label)
        best_pos = focus[(focus["target_label"] == target_label)].sort_values("target_delta_vs_beta0", ascending=False).iloc[0]
        rows.append(
            [
                target_label,
                f"{worst['beta']:+.2f}",
                f"{worst['target_accuracy']:.4f}",
                f"{worst['non_target_accuracy']:.4f}",
                f"{worst['target_delta_vs_beta0']:.4f}",
                f"{worst['non_target_delta_vs_beta0']:.4f}",
                f"{worst['selective_delta_vs_beta0']:.4f}",
                f"{best_pos['beta']:+.2f}",
                f"{best_pos['target_delta_vs_beta0']:.4f}",
            ]
        )
    return "\n".join(
        [
            "# Residual Steering Summary",
            "",
            markdown_table(
                [
                    "Target",
                    "Worst Beta",
                    "Target Acc",
                    "Non-Target Acc",
                    "Target Δ vs 0",
                    "Non-Target Δ vs 0",
                    "Selective Δ",
                    "Best +Beta",
                    "Best Target Δ",
                ],
                rows,
            ),
            "",
            "结论读法：若负 beta 的 target 降幅明显大于 non-target，而正 beta 只有弱增益或基本持平，则 steering 更像可抑制的 refinement 代码，而不是可任意放大的 coarse family switch。",
        ]
    ) + "\n"


def _build_proxy_summary(df: pd.DataFrame) -> str:
    focus = df[
        (df["subspace_family"] == "pooled_lowrank")
        & (df["eval_group_type"].isin(["global", "reaction_class", "bond_edit_count_bucket"]))
        & (df["beta"].isin([-1.0, 0.0, 1.0]))
    ].copy()
    rows = [
        [
            row["target_label"],
            f"{row['beta']:+.2f}",
            f"{row['eval_group_type']}={row['eval_group_value']}",
            f"{row['official_accuracy']:.4f}",
            f"{row['edit_count_match']:.4f}",
            f"{row['edit_pair_f1']:.4f}",
            f"{row['center_atom_f1']:.4f}",
        ]
        for _, row in focus.sort_values(["target_label", "eval_group_type", "eval_group_value", "beta"]).iterrows()
    ]
    return "\n".join(
        [
            "# Residual Steering Structural Proxy Summary",
            "",
            markdown_table(
                ["Subspace Target", "Beta", "Eval Group", "Official Acc", "Edit-Count Match", "Edit-Pair F1", "Center-Atom F1"],
                rows,
            ),
            "",
            "若负 beta 主要拉低 `edit_pair_f1 / center_atom_f1`，而 broad count proxy 的变化更温和，则更支持 refinement 式 steering。",
        ]
    ) + "\n"


def _build_localized_summary(df: pd.DataFrame) -> str:
    focus = df[(df["subspace_family"] == "pooled_lowrank") & (df["beta"] == -1.0)].copy()
    rows = [
        [
            row["target_label"],
            row["variant"],
            f"{row['target_accuracy']:.4f}",
            f"{row['non_target_accuracy']:.4f}",
            f"{row['target_delta_vs_beta0']:.4f}",
            f"{row['non_target_delta_vs_beta0']:.4f}",
            f"{row['selective_delta_vs_beta0']:.4f}",
        ]
        for _, row in focus.sort_values(["target_label", "variant"]).iterrows()
    ]
    return "\n".join(
        [
            "# Localized Residual Steering Summary",
            "",
            "- 这里只比较最强 suppressive setting `beta=-1.0`，看 center-local 应用是否比 global 更干净。",
            "",
            markdown_table(
                ["Target", "Variant", "Target Acc", "Non-Target Acc", "Target Δ", "Non-Target Δ", "Selective Δ"],
                rows,
            ),
        ]
    ) + "\n"


def _build_control_summary(df: pd.DataFrame) -> str:
    focus = df[df["beta"] == -1.0].copy()
    rows = [
        [
            row["target_label"],
            row["subspace_family"],
            f"{row['target_delta_vs_beta0']:.4f}",
            f"{row['non_target_delta_vs_beta0']:.4f}",
            f"{row['selective_delta_vs_beta0']:.4f}",
        ]
        for _, row in focus.sort_values(["target_label", "subspace_family"]).iterrows()
    ]
    return "\n".join(
        [
            "# Residual Steering Controls Summary",
            "",
            "- 最小 control 只看 `beta=-1.0 / global`，检查 learned steering 是否明显强于 generic perturbation。",
            "",
            markdown_table(["Target", "Family", "Target Δ", "Non-Target Δ", "Selective Δ"], rows),
        ]
    ) + "\n"


def _build_final_note(main_df: pd.DataFrame, proxy_df: pd.DataFrame, control_df: pd.DataFrame) -> str:
    focus = main_df[(main_df["variant"] == "global") & (main_df["subspace_family"] == "pooled_lowrank")].copy()
    control_focus = control_df[(control_df["beta"] == -1.0) & (control_df["subspace_family"] == "random_same_rank")].copy()
    lines = ["# Residual Steering Final Note", ""]
    for target_label in ["reaction_class=3", "reaction_class=6", "bond_edit_count_bucket=3+"]:
        neg = focus[(focus["target_label"] == target_label) & (focus["beta"] == -1.0)].iloc[0]
        pos = focus[(focus["target_label"] == target_label) & (focus["beta"] == 1.0)].iloc[0]
        rand = control_focus[control_focus["target_label"] == target_label].iloc[0]
        lines.append(
            f"- `{target_label}` 上，`beta=-1.0` 的 pooled learned steering 会把 target accuracy 从 `{neg['baseline_target_accuracy']:.4f}` 拉到 `{neg['target_accuracy']:.4f}`，"
            f"non-target 只从 `{neg['baseline_non_target_accuracy']:.4f}` 到 `{neg['non_target_accuracy']:.4f}`；对应 selective Δ=`{neg['selective_delta_vs_beta0']:.4f}`，"
            f"明显强于 random control 的 `{rand['selective_delta_vs_beta0']:.4f}`。"
        )
        lines.append(
            f"- 同一目标在 `beta=+1.0` 的 target Δ 只有 `{pos['target_delta_vs_beta0']:.4f}`，说明这类 steering 目前更偏 suppressive / asymmetric，而不是强可放大的程序切换。"
        )
    global_proxy = proxy_df[
        (proxy_df["subspace_family"] == "pooled_lowrank")
        & (proxy_df["eval_group_type"] == "global")
        & (proxy_df["beta"] == -1.0)
    ].copy()
    if not global_proxy.empty:
        worst = global_proxy.sort_values("center_atom_f1_delta_vs_beta0").iloc[0]
        lines.append(
            f"- 结构 proxy 上，最明显的负向响应出现在 `{worst['target_label']}`：`edit_pair_f1 Δ={worst['edit_pair_f1_delta_vs_beta0']:.4f}`，"
            f"`center_atom_f1 Δ={worst['center_atom_f1_delta_vs_beta0']:.4f}`。这更像局部 refinement 被拿掉，而不是 coarse family 直接翻转。"
        )
    lines.append(
        "- 当前最干净的解释是：`Δz_perp` 可以作为可控 steering residual 使用，但现阶段最稳定的是有选择地抑制某类 refinement 成分；正向放大较弱，说明它更像实例化完成信号，而不是可任意放大的粗程序开关。"
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    device = torch.device(args.device)

    model, _ = load_model(args.checkpoint, device)
    train_ds = load_h5_dataset("train", args.h5_root)
    test_ds = load_h5_dataset("test", args.h5_root)

    train_features = _collect_delta_perp_features(
        model,
        train_ds,
        direction="retro",
        device=device,
        batch_size=int(args.train_batch_size),
    )
    center_features = _collect_center_summary_features(
        model,
        train_ds,
        device=device,
        batch_size=int(args.train_batch_size),
    )

    main_specs = _fit_main_subspaces(train_features, center_features, seed=int(args.seed))
    control_specs = _fit_control_subspaces(train_features, seed=int(args.seed))
    _subspace_metadata_df(main_specs + control_specs).to_csv(out_dir / "steering_subspace_metadata.csv", index=False)
    _write_text(out_dir / "steering_subspace_summary.md", _build_subspace_summary(_subspace_metadata_df(main_specs)))

    main_official = _evaluate_official_steering(
        model,
        test_ds,
        main_specs,
        device=device,
        batch_size=int(args.eval_batch_size),
        betas=BETA_VALUES,
        variants=["global"],
        topk_center=int(args.topk_center),
    )
    main_official.to_csv(out_dir / "residual_steering_metrics.csv", index=False)
    _write_text(out_dir / "residual_steering_summary.md", _build_official_summary(main_official))
    _plot_main_steering(main_official, out_dir / "residual_steering_plot.png")

    proxy_specs = [spec for spec in main_specs if spec.family == "pooled_lowrank"]
    proxy_df = _evaluate_structural_proxies(
        model,
        test_ds,
        proxy_specs,
        device=device,
        batch_size=int(args.eval_batch_size),
        betas=BETA_VALUES,
    )
    proxy_df.to_csv(out_dir / "residual_steering_structural_proxy_metrics.csv", index=False)
    _write_text(out_dir / "residual_steering_structural_proxy_summary.md", _build_proxy_summary(proxy_df))

    localized_df = _evaluate_official_steering(
        model,
        test_ds,
        proxy_specs,
        device=device,
        batch_size=int(args.eval_batch_size),
        betas=[0.0] + LOCALIZED_BETAS,
        variants=["global", "center_only", "topk_center"],
        topk_center=int(args.topk_center),
    )
    localized_df.to_csv(out_dir / "localized_residual_steering_metrics.csv", index=False)
    _write_text(out_dir / "localized_residual_steering_summary.md", _build_localized_summary(localized_df))

    control_df = _evaluate_official_steering(
        model,
        test_ds,
        control_specs,
        device=device,
        batch_size=int(args.eval_batch_size),
        betas=[0.0, -1.0, 1.0],
        variants=["global"],
        topk_center=int(args.topk_center),
    )
    control_df.to_csv(out_dir / "residual_steering_controls.csv", index=False)
    _write_text(out_dir / "residual_steering_controls_summary.md", _build_control_summary(control_df))

    _write_text(out_dir / "residual_steering_final_note.md", _build_final_note(main_official, proxy_df, control_df))
    json_dump(
        {
            "num_main_specs": len(main_specs),
            "num_control_specs": len(control_specs),
            "betas": BETA_VALUES,
            "localized_betas": LOCALIZED_BETAS,
        },
        out_dir / "residual_steering_summary.json",
    )


if __name__ == "__main__":
    main()
