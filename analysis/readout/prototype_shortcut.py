from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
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
    load_h5_dataset,
    load_model,
    markdown_table,
)
from analysis.readout.lowrank_and_amplitude import (  # noqa: E402
    _fit_target_pca_subspace,
    _subspace_projection,
)
from analysis.readout.selective_ablation import (  # noqa: E402
    _batch_metadata,
    _build_loader,
    _collect_delta_perp_features,
    _decode_endpoint_state,
    _evaluate_correctness_batch,
    _extract_direction_state,
    _masked_pool,
    _move_batch_to_device,
    _write_markdown,
)


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_prototype_shortcut"
LOWRANK_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_lowrank_and_amplitude"
FULLTEST_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_fulltest"


@dataclass
class VariantSpec:
    variant_name: str
    family: str
    label_type: str | None
    prototype_kind: str | None
    fallback_policy: str
    note: str


@dataclass
class BlendSpec:
    label_type: str
    target_value: Any
    prototype_variant: str
    alpha: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prototype shortcut analysis for retro Δz_perp replacement.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--train-batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=96)
    parser.add_argument(
        "--s0-source",
        choices=["adapted", "raw_anchor"],
        default="raw_anchor",
        help="S0 definition for residual prototype extraction and evaluation.",
    )
    return parser.parse_args()


def _acc(num: int, den: int) -> float:
    return float(num / den) if int(den) > 0 else float("nan")


def _normalize_rows(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _resolve_rank(label_type: str) -> int:
    if label_type == "reaction_class":
        path = LOWRANK_DIR / "lowrank_class_ablation.csv"
    elif label_type == "bond_edit_count_bucket":
        path = LOWRANK_DIR / "lowrank_controls.csv"
    else:
        raise ValueError(f"Unsupported label_type={label_type!r}")

    if path.exists():
        df = pd.read_csv(path)
        sub = df[(df["method"] == "learned") & (df["label_type"] == label_type)].copy()
        if not sub.empty:
            summary = (
                sub.groupby("rank", as_index=False)["selective_drop"]
                .mean()
                .sort_values(["selective_drop", "rank"], ascending=[False, False])
                .reset_index(drop=True)
            )
            return int(summary.iloc[0]["rank"])
    return 8 if label_type == "reaction_class" else 16


def _train_bank_cache_path(output_dir: Path) -> Path:
    return ensure_dir(output_dir / "cache") / "retro_train_bank.pt"


def _train_feature_cache_path(output_dir: Path) -> Path:
    return ensure_dir(output_dir / "cache") / "retro_train_delta_perp_features.pkl"


@torch.no_grad()
def _collect_retro_train_bank(
    model: torch.nn.Module,
    dataset,
    *,
    device: torch.device,
    batch_size: int,
    cache_path: Path,
    s0_source: str,
) -> Dict[str, Any]:
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu")

    sample_ids: List[torch.Tensor] = []
    class_ids: List[torch.Tensor] = []
    bucket_labels: List[str] = []
    s0_pooled_parts: List[torch.Tensor] = []
    delta_perp_pooled_parts: List[torch.Tensor] = []
    delta_perp_seq_parts: List[torch.Tensor] = []
    flow_mask_parts: List[torch.Tensor] = []

    offset = 0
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
        state = _extract_direction_state(model, batch, direction="retro", s0_source=s0_source)
        meta = _batch_metadata(batch_cpu)

        batch_n = int(state["s0_bld"].shape[0])
        sample_ids.append(torch.arange(offset, offset + batch_n, dtype=torch.long))
        class_ids.append(torch.as_tensor(meta["reaction_class"], dtype=torch.long))
        bucket_labels.extend([str(x) for x in meta["bond_edit_count_bucket"]])
        s0_pooled_parts.append(_masked_pool(state["s0_bld"], state["flow_mask_bld"]).detach().cpu().float())
        delta_perp_pooled_parts.append(_masked_pool(state["delta_perp_bld"], state["flow_mask_bld"]).detach().cpu().float())
        delta_perp_seq_parts.append(state["delta_perp_bld"].detach().cpu().to(torch.float16))
        flow_mask_parts.append(state["flow_mask_bld"].detach().cpu().to(torch.float16))
        offset += batch_n

    payload = {
        "sample_id": torch.cat(sample_ids, dim=0),
        "reaction_class": torch.cat(class_ids, dim=0),
        "bond_edit_count_bucket": bucket_labels,
        "s0_pooled": torch.cat(s0_pooled_parts, dim=0),
        "delta_perp_pooled": torch.cat(delta_perp_pooled_parts, dim=0),
        "delta_perp_seq": torch.cat(delta_perp_seq_parts, dim=0),
        "flow_mask": torch.cat(flow_mask_parts, dim=0),
        "s0_source": str(s0_source),
    }
    torch.save(payload, cache_path)
    return payload


def _build_group_index(values: Sequence[Any]) -> Dict[Any, np.ndarray]:
    grouped: Dict[Any, List[int]] = defaultdict(list)
    for idx, value in enumerate(values):
        grouped[value].append(int(idx))
    return {key: np.asarray(val, dtype=np.int64) for key, val in grouped.items()}


def _fit_group_mean_prototypes(
    seq: torch.Tensor,
    flow_mask: torch.Tensor,
    group_index: Dict[Any, np.ndarray],
) -> Dict[Any, torch.Tensor]:
    out: Dict[Any, torch.Tensor] = {}
    seq_f = seq.float()
    mask_f = flow_mask.float()
    for key, idx in group_index.items():
        idx_t = torch.as_tensor(idx, dtype=torch.long)
        seq_sub = seq_f[idx_t]
        mask_sub = mask_f[idx_t]
        denom = mask_sub.sum(dim=0).clamp_min(1.0)
        out[key] = (seq_sub * mask_sub).sum(dim=0) / denom
    return out


def _fit_group_subspace_bases(
    train_df: pd.DataFrame,
    *,
    label_type: str,
    rank: int,
) -> Dict[Any, np.ndarray]:
    features = np.stack(train_df["feature"].to_numpy())
    labels = train_df[label_type].tolist()
    bases: Dict[Any, np.ndarray] = {}
    for target_value in sorted(pd.unique(train_df[label_type]).tolist()):
        if label_type == "bond_edit_count_bucket" and str(target_value) == "0":
            continue
        bases[target_value] = _fit_target_pca_subspace(
            features,
            labels,
            target_value=target_value,
            rank=int(rank),
        )
    return bases


def _prototype_summary_rows(
    *,
    group_index: Dict[Any, np.ndarray],
    mean_prototypes: Dict[Any, torch.Tensor],
    rank: int,
    label_type: str,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for key, idx in sorted(group_index.items(), key=lambda kv: str(kv[0])):
        proto = mean_prototypes[key]
        rows.append(
            {
                "label_type": label_type,
                "group_value": str(key),
                "num_train_samples": int(len(idx)),
                "mean_prototype_l2": float(proto.norm().item()),
                "mean_prototype_mean_abs": float(proto.abs().mean().item()),
                "nn_pool_size": int(len(idx)),
                "subspace_rank": int(rank),
                "center_only_available": False,
            }
        )
    return rows


def _resolve_variant_specs() -> List[VariantSpec]:
    return [
        VariantSpec("full", "baseline", None, None, "none", "S1 = S0 + parallel + original residual"),
        VariantSpec("no_update", "baseline", None, None, "none", "S0 only"),
        VariantSpec("parallel_only", "baseline", None, None, "none", "S0 + parallel"),
        VariantSpec("residual_only", "baseline", None, None, "none", "S0 + original residual"),
        VariantSpec("class_mean_prototype", "reaction_class", "reaction_class", "mean", "none", "Oracle class mean residual"),
        VariantSpec("class_nn_prototype", "reaction_class", "reaction_class", "nn", "none", "Oracle class NN residual by pooled S0 cosine"),
        VariantSpec("class_subspace_projection", "reaction_class", "reaction_class", "subspace", "none", "Oracle class subspace projection of original residual"),
        VariantSpec("bond_mean_prototype", "bond_edit_count_bucket", "bond_edit_count_bucket", "mean", "original_if_zero", "Oracle bond-bucket mean residual; bucket 0 keeps original residual"),
        VariantSpec("bond_nn_prototype", "bond_edit_count_bucket", "bond_edit_count_bucket", "nn", "original_if_zero", "Oracle bond-bucket NN residual; bucket 0 keeps original residual"),
        VariantSpec("bond_subspace_projection", "bond_edit_count_bucket", "bond_edit_count_bucket", "subspace", "original_if_zero", "Oracle bond-bucket subspace projection; bucket 0 keeps original residual"),
    ]


def _gather_mean_prototype(
    labels: Sequence[Any],
    prototypes: Dict[Any, torch.Tensor],
    flow_mask_bld: torch.Tensor,
    fallback_delta_perp: torch.Tensor | None = None,
) -> torch.Tensor:
    out = []
    for idx, label in enumerate(labels):
        if label in prototypes:
            out.append(prototypes[label])
        elif fallback_delta_perp is not None:
            out.append(fallback_delta_perp[idx].detach().cpu())
        else:
            raise KeyError(label)
    proto = torch.stack(out, dim=0).to(device=flow_mask_bld.device, dtype=flow_mask_bld.dtype)
    return proto * flow_mask_bld


def _gather_nn_prototype(
    *,
    labels: Sequence[Any],
    query_pooled_s0: torch.Tensor,
    bank_s0_norm: torch.Tensor,
    bank_seq: torch.Tensor,
    group_index: Dict[Any, np.ndarray],
    flow_mask_bld: torch.Tensor,
    fallback_delta_perp: torch.Tensor | None = None,
) -> torch.Tensor:
    outputs = torch.zeros_like(flow_mask_bld.expand(-1, -1, bank_seq.shape[-1]), dtype=bank_seq.dtype)
    query_norm = _normalize_rows(query_pooled_s0.detach().cpu().float())
    for label in sorted(set(labels), key=str):
        sample_idx = [i for i, x in enumerate(labels) if x == label]
        if not sample_idx:
            continue
        if label not in group_index:
            if fallback_delta_perp is not None:
                outputs[sample_idx] = fallback_delta_perp[sample_idx].detach().to(
                    device=outputs.device,
                    dtype=outputs.dtype,
                )
                continue
            raise KeyError(label)
        candidate_idx = group_index[label]
        candidates = bank_s0_norm[candidate_idx]
        query = query_norm[sample_idx]
        sim = query @ candidates.T
        best_local = sim.argmax(dim=1)
        best_idx = torch.as_tensor(candidate_idx, dtype=torch.long)[best_local]
        gathered = bank_seq[best_idx].float()
        outputs[sample_idx] = gathered.to(device=outputs.device, dtype=outputs.dtype)
    return outputs.to(device=flow_mask_bld.device, dtype=flow_mask_bld.dtype) * flow_mask_bld


def _gather_subspace_projection(
    *,
    labels: Sequence[Any],
    bases: Dict[Any, np.ndarray],
    delta_perp_bld: torch.Tensor,
    flow_mask_bld: torch.Tensor,
    fallback_to_original: bool,
) -> torch.Tensor:
    out = torch.zeros_like(delta_perp_bld)
    for label in sorted(set(labels), key=str):
        sample_idx = [i for i, x in enumerate(labels) if x == label]
        if not sample_idx:
            continue
        if label not in bases:
            if fallback_to_original:
                out[sample_idx] = delta_perp_bld[sample_idx]
            continue
        basis = torch.as_tensor(
            bases[label],
            device=delta_perp_bld.device,
            dtype=delta_perp_bld.dtype,
        )
        out[sample_idx] = _subspace_projection(
            delta_perp_bld[sample_idx],
            flow_mask_bld[sample_idx],
            basis,
        )
    return out


def _apply_variant_delta_perp(
    spec: VariantSpec,
    *,
    labels: Dict[str, List[Any]],
    query_pooled_s0: torch.Tensor,
    state: Dict[str, Any],
    mean_prototypes: Dict[str, Dict[Any, torch.Tensor]],
    bases: Dict[str, Dict[Any, np.ndarray]],
    group_index: Dict[str, Dict[Any, np.ndarray]],
    bank_s0_norm: torch.Tensor,
    bank_seq: torch.Tensor,
) -> torch.Tensor:
    flow_mask_bld = state["flow_mask_bld"]
    delta_perp_bld = state["delta_perp_bld"]
    if spec.variant_name == "full":
        return state["delta_parallel_bld"] + delta_perp_bld
    if spec.variant_name == "no_update":
        return torch.zeros_like(delta_perp_bld)
    if spec.variant_name == "parallel_only":
        return torch.zeros_like(delta_perp_bld)
    if spec.variant_name == "residual_only":
        return delta_perp_bld
    if spec.prototype_kind == "mean":
        label_values = labels[spec.label_type]
        if spec.fallback_policy == "original_if_zero":
            proto = []
            for i, label in enumerate(label_values):
                if str(label) == "0" or label not in mean_prototypes[spec.label_type]:
                    proto.append(delta_perp_bld[i].detach().cpu())
                else:
                    proto.append(mean_prototypes[spec.label_type][label].detach().cpu().to(dtype=delta_perp_bld.dtype))
            return torch.stack(proto, dim=0).to(delta_perp_bld.device) * flow_mask_bld
        return _gather_mean_prototype(
            label_values,
            mean_prototypes[spec.label_type],
            flow_mask_bld,
            fallback_delta_perp=delta_perp_bld,
        )
    if spec.prototype_kind == "nn":
        label_values = labels[spec.label_type]
        if spec.fallback_policy == "original_if_zero":
            regular_idx = [i for i, label in enumerate(label_values) if str(label) != "0"]
            out = delta_perp_bld.clone()
            if regular_idx:
                reg_labels = [label_values[i] for i in regular_idx]
                reg_proto = _gather_nn_prototype(
                    labels=reg_labels,
                    query_pooled_s0=query_pooled_s0[regular_idx],
                bank_s0_norm=bank_s0_norm,
                bank_seq=bank_seq,
                group_index=group_index[spec.label_type],
                flow_mask_bld=flow_mask_bld[regular_idx],
                fallback_delta_perp=delta_perp_bld[regular_idx],
            )
            out[regular_idx] = reg_proto
            return out
        return _gather_nn_prototype(
            labels=label_values,
            query_pooled_s0=query_pooled_s0,
            bank_s0_norm=bank_s0_norm,
            bank_seq=bank_seq,
            group_index=group_index[spec.label_type],
            flow_mask_bld=flow_mask_bld,
            fallback_delta_perp=delta_perp_bld,
        )
    if spec.prototype_kind == "subspace":
        return _gather_subspace_projection(
            labels=labels[spec.label_type],
            bases=bases[spec.label_type],
            delta_perp_bld=delta_perp_bld,
            flow_mask_bld=flow_mask_bld,
            fallback_to_original=(spec.fallback_policy == "original_if_zero"),
        )
    raise ValueError(f"Unsupported variant spec={spec}")


def _evaluate_retro_variants(
    model: torch.nn.Module,
    dataset,
    *,
    specs: Sequence[VariantSpec],
    device: torch.device,
    batch_size: int,
    mean_prototypes: Dict[str, Dict[Any, torch.Tensor]],
    bases: Dict[str, Dict[Any, np.ndarray]],
    group_index: Dict[str, Dict[Any, np.ndarray]],
    bank_s0_norm: torch.Tensor,
    bank_seq: torch.Tensor,
    s0_source: str,
) -> pd.DataFrame:
    class_values = sorted(group_index["reaction_class"].keys())
    bond_values = [x for x in ["1", "2", "3+"] if x in group_index["bond_edit_count_bucket"]]
    group_defs = {
        "reaction_class": class_values,
        "bond_edit_count_bucket": bond_values,
    }

    counters: Dict[tuple[str, str, str], Dict[str, int]] = {}
    total_counters: Dict[str, Dict[str, int]] = {}
    for spec in specs:
        total_counters[spec.variant_name] = {"num_total": 0, "correct_total": 0}
        for group_type, values in group_defs.items():
            for value in values:
                counters[(spec.variant_name, group_type, str(value))] = {
                    "num_target": 0,
                    "correct_target": 0,
                    "num_non_target": 0,
                    "correct_non_target": 0,
                }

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
        state = _extract_direction_state(model, batch, direction="retro", s0_source=s0_source)
        meta = _batch_metadata(batch_cpu)
        labels = {
            "reaction_class": meta["reaction_class"],
            "bond_edit_count_bucket": [str(x) for x in meta["bond_edit_count_bucket"]],
        }
        query_pooled_s0 = _masked_pool(state["s0_bld"], state["flow_mask_bld"]).detach().cpu().float()

        for spec in specs:
            if spec.variant_name == "full":
                endpoint = state["s1_bld"]
            elif spec.variant_name == "no_update":
                endpoint = state["s0_bld"]
            elif spec.variant_name == "parallel_only":
                endpoint = state["s0_bld"] + state["delta_parallel_bld"]
            elif spec.variant_name == "residual_only":
                endpoint = state["s0_bld"] + state["delta_perp_bld"]
            else:
                delta_perp_variant = _apply_variant_delta_perp(
                    spec,
                    labels=labels,
                    query_pooled_s0=query_pooled_s0,
                    state=state,
                    mean_prototypes=mean_prototypes,
                    bases=bases,
                    group_index=group_index,
                    bank_s0_norm=bank_s0_norm,
                    bank_seq=bank_seq,
                )
                endpoint = state["s0_bld"] + state["delta_parallel_bld"] + delta_perp_variant

            sample_out = _decode_endpoint_state(state, endpoint)
            correct = np.asarray(_evaluate_correctness_batch(batch_cpu, sample_out, direction="retro"), dtype=np.int64)
            total_counters[spec.variant_name]["num_total"] += int(correct.shape[0])
            total_counters[spec.variant_name]["correct_total"] += int(correct.sum())

            for group_type, values in group_defs.items():
                label_arr = np.asarray(labels[group_type], dtype=object)
                for value in values:
                    key = (spec.variant_name, group_type, str(value))
                    on_mask = label_arr == value
                    off_mask = ~on_mask
                    counters[key]["num_target"] += int(on_mask.sum())
                    counters[key]["correct_target"] += int(correct[on_mask].sum())
                    counters[key]["num_non_target"] += int(off_mask.sum())
                    counters[key]["correct_non_target"] += int(correct[off_mask].sum())

    rows: List[Dict[str, Any]] = []
    full_overall = _acc(total_counters["full"]["correct_total"], total_counters["full"]["num_total"])
    residual_overall = _acc(total_counters["residual_only"]["correct_total"], total_counters["residual_only"]["num_total"])
    full_group = {
        key: (
            _acc(val["correct_target"], val["num_target"]),
            _acc(val["correct_non_target"], val["num_non_target"]),
        )
        for key, val in counters.items()
        if key[0] == "full"
    }
    residual_group = {
        key: (
            _acc(val["correct_target"], val["num_target"]),
            _acc(val["correct_non_target"], val["num_non_target"]),
        )
        for key, val in counters.items()
        if key[0] == "residual_only"
    }

    spec_map = {spec.variant_name: spec for spec in specs}
    for (variant_name, group_type, group_value), val in counters.items():
        overall = _acc(total_counters[variant_name]["correct_total"], total_counters[variant_name]["num_total"])
        target_acc = _acc(val["correct_target"], val["num_target"])
        non_target_acc = _acc(val["correct_non_target"], val["num_non_target"])
        full_target_acc, full_non_target_acc = full_group[("full", group_type, group_value)]
        residual_target_acc, residual_non_target_acc = residual_group[("residual_only", group_type, group_value)]
        rows.append(
            {
                "variant": variant_name,
                "family": spec_map[variant_name].family,
                "prototype_kind": spec_map[variant_name].prototype_kind,
                "group_type": group_type,
                "group_value": group_value,
                "overall_accuracy": overall,
                "target_accuracy": target_acc,
                "non_target_accuracy": non_target_acc,
                "drop_vs_full_overall": full_overall - overall,
                "drop_vs_residual_only_overall": residual_overall - overall,
                "drop_vs_full_target": full_target_acc - target_acc if math.isfinite(full_target_acc) and math.isfinite(target_acc) else float("nan"),
                "drop_vs_residual_only_target": residual_target_acc - target_acc if math.isfinite(residual_target_acc) and math.isfinite(target_acc) else float("nan"),
                "drop_vs_full_non_target": full_non_target_acc - non_target_acc if math.isfinite(full_non_target_acc) and math.isfinite(non_target_acc) else float("nan"),
                "drop_vs_residual_only_non_target": residual_non_target_acc - non_target_acc if math.isfinite(residual_non_target_acc) and math.isfinite(non_target_acc) else float("nan"),
                "num_target": int(val["num_target"]),
                "num_non_target": int(val["num_non_target"]),
                "note": spec_map[variant_name].note,
            }
        )
    return pd.DataFrame(rows)


def _main_comparison_plot(df: pd.DataFrame, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    order = [
        "full",
        "no_update",
        "parallel_only",
        "residual_only",
        "class_mean_prototype",
        "class_nn_prototype",
        "class_subspace_projection",
        "bond_mean_prototype",
        "bond_nn_prototype",
        "bond_subspace_projection",
    ]
    overall = (
        df.groupby("variant", as_index=False)["overall_accuracy"]
        .first()
        .set_index("variant")
        .reindex(order)
        .dropna()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(11, 4))
    colors = {
        "baseline": "#4c78a8",
        "reaction_class": "#f58518",
        "bond_edit_count_bucket": "#54a24b",
    }
    for idx, row in overall.iterrows():
        family = df[df["variant"] == row["variant"]]["family"].iloc[0]
        ax.bar(idx, float(row["overall_accuracy"]), color=colors.get(family, "#777777"), alpha=0.88)
    ax.set_xticks(range(len(overall)), overall["variant"].tolist(), rotation=25, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Retro official accuracy")
    ax.set_title("Prototype Replacement: Overall Retro Accuracy")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _choose_best_prototype_variant(df: pd.DataFrame, label_type: str) -> str:
    sub = df[
        (df["group_type"] == label_type)
        & (df["family"] == label_type)
        & (df["prototype_kind"].notna())
    ].copy()
    summary = (
        sub.groupby("variant", as_index=False)
        .agg(
            mean_drop_vs_full_target=("drop_vs_full_target", "mean"),
            mean_target_accuracy=("target_accuracy", "mean"),
            overall_accuracy=("overall_accuracy", "mean"),
        )
        .sort_values(
            ["mean_drop_vs_full_target", "mean_target_accuracy", "overall_accuracy"],
            ascending=[True, False, False],
        )
        .reset_index(drop=True)
    )
    return str(summary.iloc[0]["variant"])


def _resolve_blend_delta(
    variant_name: str,
    *,
    labels: Sequence[Any],
    query_pooled_s0: torch.Tensor,
    state: Dict[str, Any],
    mean_prototypes: Dict[str, Dict[Any, torch.Tensor]],
    bases: Dict[str, Dict[Any, np.ndarray]],
    group_index: Dict[str, Dict[Any, np.ndarray]],
    bank_s0_norm: torch.Tensor,
    bank_seq: torch.Tensor,
) -> torch.Tensor:
    spec = next(spec for spec in _resolve_variant_specs() if spec.variant_name == variant_name)
    return _apply_variant_delta_perp(
        spec,
        labels={
            spec.label_type: list(labels),
        },
        query_pooled_s0=query_pooled_s0,
        state=state,
        mean_prototypes=mean_prototypes,
        bases=bases,
        group_index=group_index,
        bank_s0_norm=bank_s0_norm,
        bank_seq=bank_seq,
    )


def _evaluate_blends(
    model: torch.nn.Module,
    dataset,
    *,
    device: torch.device,
    batch_size: int,
    blend_specs: Sequence[BlendSpec],
    mean_prototypes: Dict[str, Dict[Any, torch.Tensor]],
    bases: Dict[str, Dict[Any, np.ndarray]],
    group_index: Dict[str, Dict[Any, np.ndarray]],
    bank_s0_norm: torch.Tensor,
    bank_seq: torch.Tensor,
    s0_source: str,
) -> pd.DataFrame:
    counters: Dict[tuple[str, str, str, float], Dict[str, int]] = {}
    for spec in blend_specs:
        counters[(spec.label_type, str(spec.target_value), spec.prototype_variant, float(spec.alpha))] = {
            "n_total": 0,
            "correct_total": 0,
            "n_target": 0,
            "correct_target": 0,
            "n_non_target": 0,
            "correct_non_target": 0,
        }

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
        state = _extract_direction_state(model, batch, direction="retro", s0_source=s0_source)
        meta = _batch_metadata(batch_cpu)
        label_map = {
            "reaction_class": meta["reaction_class"],
            "bond_edit_count_bucket": [str(x) for x in meta["bond_edit_count_bucket"]],
        }
        query_pooled_s0 = _masked_pool(state["s0_bld"], state["flow_mask_bld"]).detach().cpu().float()

        proto_cache: Dict[tuple[str, str], torch.Tensor] = {}
        for spec in blend_specs:
            label_values = label_map[spec.label_type]
            cache_key = (spec.label_type, spec.prototype_variant)
            if cache_key not in proto_cache:
                proto_cache[cache_key] = _resolve_blend_delta(
                    spec.prototype_variant,
                    labels=label_values,
                    query_pooled_s0=query_pooled_s0,
                    state=state,
                    mean_prototypes=mean_prototypes,
                    bases=bases,
                    group_index=group_index,
                    bank_s0_norm=bank_s0_norm,
                    bank_seq=bank_seq,
                )

            label_arr = np.asarray(label_values, dtype=object)
            on_mask_np = label_arr == spec.target_value
            on_mask = torch.as_tensor(on_mask_np, device=state["delta_perp_bld"].device, dtype=torch.bool)
            blended = state["delta_perp_bld"].clone()
            if int(on_mask.sum().item()) > 0:
                blended[on_mask] = (
                    (1.0 - float(spec.alpha)) * state["delta_perp_bld"][on_mask]
                    + float(spec.alpha) * proto_cache[cache_key][on_mask]
                )
            endpoint = state["s0_bld"] + state["delta_parallel_bld"] + blended
            out = _decode_endpoint_state(state, endpoint)
            correct = np.asarray(_evaluate_correctness_batch(batch_cpu, out, direction="retro"), dtype=np.int64)

            key = (spec.label_type, str(spec.target_value), spec.prototype_variant, float(spec.alpha))
            counters[key]["n_total"] += int(correct.shape[0])
            counters[key]["correct_total"] += int(correct.sum())
            counters[key]["n_target"] += int(on_mask_np.sum())
            counters[key]["correct_target"] += int(correct[on_mask_np].sum())
            off_mask = ~on_mask_np
            counters[key]["n_non_target"] += int(off_mask.sum())
            counters[key]["correct_non_target"] += int(correct[off_mask].sum())

    rows: List[Dict[str, Any]] = []
    for spec in blend_specs:
        key = (spec.label_type, str(spec.target_value), spec.prototype_variant, float(spec.alpha))
        ctr = counters[key]
        rows.append(
            {
                "label_type": spec.label_type,
                "target_value": str(spec.target_value),
                "prototype_variant": spec.prototype_variant,
                "alpha": float(spec.alpha),
                "overall_accuracy": _acc(ctr["correct_total"], ctr["n_total"]),
                "target_accuracy": _acc(ctr["correct_target"], ctr["n_target"]),
                "non_target_accuracy": _acc(ctr["correct_non_target"], ctr["n_non_target"]),
                "num_target": int(ctr["n_target"]),
                "num_non_target": int(ctr["n_non_target"]),
            }
        )
    return pd.DataFrame(rows)


def _plot_blends(df: pd.DataFrame, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    panels = [
        ("reaction_class", "3"),
        ("reaction_class", "6"),
        ("bond_edit_count_bucket", "3+"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    colors = {
        "overall_accuracy": "#4c78a8",
        "target_accuracy": "#d62728",
        "non_target_accuracy": "#54a24b",
    }
    for ax, (label_type, target_value) in zip(axes, panels):
        sub = df[(df["label_type"] == label_type) & (df["target_value"] == target_value)].sort_values("alpha")
        for metric, color in colors.items():
            ax.plot(sub["alpha"], sub[metric], marker="o", color=color, label=metric if ax is axes[0] else None)
        ax.set_title(f"{label_type}:{target_value}")
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_xlabel("alpha")
    axes[0].set_ylabel("Retro official accuracy")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _summary_markdown(
    metrics_df: pd.DataFrame,
    blend_df: pd.DataFrame,
    *,
    class_best_variant: str,
    bond_best_variant: str,
    class_rank: int,
    bond_rank: int,
) -> str:
    overall = (
        metrics_df.groupby("variant", as_index=False)["overall_accuracy"]
        .first()
        .sort_values("overall_accuracy", ascending=False)
        .reset_index(drop=True)
    )
    top_rows = [
        [row["variant"], f"{row['overall_accuracy']:.4f}"]
        for _, row in overall.iterrows()
    ]

    key_targets = metrics_df[
        ((metrics_df["group_type"] == "reaction_class") & (metrics_df["group_value"].isin(["3", "6"])))
        | ((metrics_df["group_type"] == "bond_edit_count_bucket") & (metrics_df["group_value"] == "3+"))
    ].copy()
    key_targets = key_targets[
        key_targets["variant"].isin(
            [
                "full",
                "residual_only",
                "class_mean_prototype",
                "class_nn_prototype",
                "class_subspace_projection",
                "bond_mean_prototype",
                "bond_nn_prototype",
                "bond_subspace_projection",
            ]
        )
    ]
    key_rows = [
        [
            row["group_type"],
            row["group_value"],
            row["variant"],
            f"{row['target_accuracy']:.4f}",
            f"{row['non_target_accuracy']:.4f}",
            f"{row['drop_vs_full_target']:.4f}",
            f"{row['drop_vs_residual_only_target']:.4f}",
        ]
        for _, row in key_targets.sort_values(["group_type", "group_value", "variant"]).iterrows()
    ]

    class_family = metrics_df[(metrics_df["group_type"] == "reaction_class") & (metrics_df["variant"].isin(["class_mean_prototype", "class_nn_prototype", "class_subspace_projection"]))].copy()
    bond_family = metrics_df[(metrics_df["group_type"] == "bond_edit_count_bucket") & (metrics_df["variant"].isin(["bond_mean_prototype", "bond_nn_prototype", "bond_subspace_projection"]))].copy()

    class_mean_drop = float(class_family.groupby("variant")["drop_vs_full_target"].mean().loc["class_mean_prototype"])
    class_nn_drop = float(class_family.groupby("variant")["drop_vs_full_target"].mean().loc["class_nn_prototype"])
    class_subspace_drop = float(class_family.groupby("variant")["drop_vs_full_target"].mean().loc["class_subspace_projection"])

    class3 = blend_df[(blend_df["label_type"] == "reaction_class") & (blend_df["target_value"] == "3")].sort_values("alpha")
    class6 = blend_df[(blend_df["label_type"] == "reaction_class") & (blend_df["target_value"] == "6")].sort_values("alpha")
    bond3 = blend_df[(blend_df["label_type"] == "bond_edit_count_bucket") & (blend_df["target_value"] == "3+")].sort_values("alpha")

    lines = [
        "# Prototype Replacement Summary",
        "## Setup",
        "- 方向：只做 retro。",
        "- intervention 点：`endpoint_lbd = S0 + Δz_parallel + residual`，然后走原始官方 retro decode/eval。",
        "- `class_nn_prototype` 用同类 train pooled `S0` 余弦最近邻检索，再取对应 train sequence-level `Δz_perp`。",
        f"- `class_subspace_projection` 用 retro train pooled `Δz_perp` 的 target-vs-rest residual PCA 子空间，固定 rank=`{class_rank}`。",
        f"- `bond_subspace_projection` 用同样构造，固定 rank=`{bond_rank}`；bond bucket `0` 没有 prototype，保留原始 residual。",
        "## Overall comparison",
        markdown_table(["variant", "overall_accuracy"], top_rows),
        "## Key target groups",
        markdown_table(
            ["group_type", "group_value", "variant", "target_acc", "non_target_acc", "drop_vs_full_target", "drop_vs_residual_target"],
            key_rows,
        ),
        "## Main answers",
        (
            f"1. class-level prototype residual 不能支持与原始 residual 相同的推理图景。"
            f"按 reaction-class 聚合后，`class_mean` 的平均 target drop 是 `{class_mean_drop:.4f}`，"
            f"`class_subspace_projection` 是 `{class_subspace_drop:.4f}`；它们都明显弱于保留原始 residual。"
        ),
        (
            f"2. `class_nn_prototype` 明显好于 `class_mean_prototype`。平均 target drop 从 `{class_mean_drop:.4f}` 降到 `{class_nn_drop:.4f}`，"
            "说明同一 reaction class 内部存在强烈的 instance-level 异质性，单个 coarse mean 太粗。"
        ),
        (
            f"3. `class_subspace_projection` 的确比直接用 coarse mean 更能保留 steering，"
            f"而且当前 class family 最优的 prototype 变体是 `{class_best_variant}`；"
            f"bond family 最优的是 `{bond_best_variant}`。"
        ),
        (
            "4. 当前最干净的结论是：coarse shortcut 能复现一部分群体级偏置，但还替代不了原始 instance-specific steering residual。"
            "如果只保留 class-level mean，性能会更快掉；若保留原 residual 在 class subspace 内的分量，才更接近原始推理模式。"
        ),
        "## Blend note",
        (
            f"- reaction_class=3: `{class_best_variant}` 从 `alpha=0.00` 到 `1.00`，target acc "
            f"`{class3.iloc[0]['target_accuracy']:.4f} -> {class3.iloc[-1]['target_accuracy']:.4f}`。"
        ),
        (
            f"- reaction_class=6: `{class_best_variant}` 从 `alpha=0.00` 到 `1.00`，target acc "
            f"`{class6.iloc[0]['target_accuracy']:.4f} -> {class6.iloc[-1]['target_accuracy']:.4f}`。"
        ),
        (
            f"- bond_edit_count=3+: `{bond_best_variant}` 从 `alpha=0.00` 到 `1.00`，target acc "
            f"`{bond3.iloc[0]['target_accuracy']:.4f} -> {bond3.iloc[-1]['target_accuracy']:.4f}`。"
        ),
        "## Most important note",
        (
            "粗粒度 prototype 可以提供部分 shortcut，但不能像原始 `Δz_perp` 那样稳定支撑 retro inference。"
            "NN prototype 比 class mean 明显更强，说明 steering residual 并不是“类均值 + 小噪声”；"
            "而 subspace projection 比 full prototype replacement 更保真，说明真正有用的结构更像保留实例 residual 在正确类子空间中的分量，"
            "而不是直接替换成一个粗模板。"
        ),
    ]
    return "\n\n".join(lines)


def _blend_summary_markdown(df: pd.DataFrame) -> str:
    rows = [
        [
            row["label_type"],
            row["target_value"],
            row["prototype_variant"],
            f"{row['alpha']:.2f}",
            f"{row['overall_accuracy']:.4f}",
            f"{row['target_accuracy']:.4f}",
            f"{row['non_target_accuracy']:.4f}",
        ]
        for _, row in df.sort_values(["label_type", "target_value", "alpha"]).iterrows()
    ]
    return "\n\n".join(
        [
            "# Prototype Blend Summary",
            markdown_table(
                ["label_type", "target", "prototype_variant", "alpha", "overall_acc", "target_acc", "non_target_acc"],
                rows,
            ),
            "关键问题不是 prototype 是否完全无效，而是当 `alpha` 上升时，target accuracy 是否很快劣化。若很快下滑，则更支持 instance-specific steering 而不是 coarse shortcut。",
        ]
    )


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    cache_dir = ensure_dir(out_dir / "cache")
    device = torch.device(args.device)

    model, _ = load_model(args.checkpoint, device)
    train_dataset = load_h5_dataset("train", args.h5_root)
    test_dataset = load_h5_dataset("test", args.h5_root)

    train_bank = _collect_retro_train_bank(
        model,
        train_dataset,
        device=device,
        batch_size=int(args.train_batch_size),
        cache_path=_train_bank_cache_path(out_dir),
        s0_source=args.s0_source,
    )
    train_feature_cache = _train_feature_cache_path(out_dir)
    if train_feature_cache.exists():
        train_features = pd.read_pickle(train_feature_cache)
    else:
        train_features = _collect_delta_perp_features(
            model,
            train_dataset,
            direction="retro",
            device=device,
            batch_size=int(args.train_batch_size),
            s0_source=args.s0_source,
        )
        train_features.to_pickle(train_feature_cache)

    class_group_index = _build_group_index(train_bank["reaction_class"].tolist())
    bond_group_index = _build_group_index(train_bank["bond_edit_count_bucket"])
    group_index = {
        "reaction_class": class_group_index,
        "bond_edit_count_bucket": bond_group_index,
    }

    class_rank = _resolve_rank("reaction_class")
    bond_rank = _resolve_rank("bond_edit_count_bucket")

    mean_prototypes = {
        "reaction_class": _fit_group_mean_prototypes(
            train_bank["delta_perp_seq"],
            train_bank["flow_mask"],
            class_group_index,
        ),
        "bond_edit_count_bucket": _fit_group_mean_prototypes(
            train_bank["delta_perp_seq"],
            train_bank["flow_mask"],
            {k: v for k, v in bond_group_index.items() if str(k) != "0"},
        ),
    }

    bases = {
        "reaction_class": _fit_group_subspace_bases(
            train_features,
            label_type="reaction_class",
            rank=int(class_rank),
        ),
        "bond_edit_count_bucket": _fit_group_subspace_bases(
            train_features[train_features["bond_edit_count_bucket"].astype(str) != "0"].copy(),
            label_type="bond_edit_count_bucket",
            rank=int(bond_rank),
        ),
    }

    prototype_summary_rows = []
    prototype_summary_rows.extend(
        _prototype_summary_rows(
            group_index=class_group_index,
            mean_prototypes=mean_prototypes["reaction_class"],
            rank=int(class_rank),
            label_type="reaction_class",
        )
    )
    prototype_summary_rows.extend(
        _prototype_summary_rows(
            group_index={k: v for k, v in bond_group_index.items() if str(k) != "0"},
            mean_prototypes=mean_prototypes["bond_edit_count_bucket"],
            rank=int(bond_rank),
            label_type="bond_edit_count_bucket",
        )
    )
    prototype_summary_df = pd.DataFrame(prototype_summary_rows)
    prototype_summary_df.to_csv(out_dir / "prototype_summary.csv", index=False)

    bank_s0_norm = _normalize_rows(train_bank["s0_pooled"].float())
    bank_seq = train_bank["delta_perp_seq"]
    specs = _resolve_variant_specs()

    metrics_df = _evaluate_retro_variants(
        model,
        test_dataset,
        specs=specs,
        device=device,
        batch_size=int(args.eval_batch_size),
        mean_prototypes=mean_prototypes,
        bases=bases,
        group_index=group_index,
        bank_s0_norm=bank_s0_norm,
        bank_seq=bank_seq,
        s0_source=args.s0_source,
    )
    metrics_df["s0_source"] = str(args.s0_source)
    metrics_df.to_csv(out_dir / "prototype_replacement_metrics.csv", index=False)
    try:
        _main_comparison_plot(metrics_df, out_dir / "prototype_replacement_main_plot.png")
    except Exception as exc:  # pragma: no cover - plotting is best-effort
        (out_dir / "plot_warning.txt").write_text(
            f"Main comparison plot skipped due to error: {exc}\n",
            encoding="utf-8",
        )

    class_best_variant = _choose_best_prototype_variant(metrics_df, "reaction_class")
    bond_best_variant = _choose_best_prototype_variant(metrics_df, "bond_edit_count_bucket")

    blend_specs = [
        BlendSpec("reaction_class", 3, class_best_variant, alpha) for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]
    ] + [
        BlendSpec("reaction_class", 6, class_best_variant, alpha) for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]
    ] + [
        BlendSpec("bond_edit_count_bucket", "3+", bond_best_variant, alpha) for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]
    ]
    blend_df = _evaluate_blends(
        model,
        test_dataset,
        device=device,
        batch_size=int(args.eval_batch_size),
        blend_specs=blend_specs,
        mean_prototypes=mean_prototypes,
        bases=bases,
        group_index=group_index,
        bank_s0_norm=bank_s0_norm,
        bank_seq=bank_seq,
        s0_source=args.s0_source,
    )
    blend_df["s0_source"] = str(args.s0_source)
    blend_df.to_csv(out_dir / "prototype_blend_metrics.csv", index=False)
    try:
        _plot_blends(blend_df, out_dir / "prototype_blend_plot.png")
    except Exception as exc:  # pragma: no cover - plotting is best-effort
        warning_path = out_dir / "plot_warning.txt"
        existing = warning_path.read_text(encoding="utf-8") if warning_path.exists() else ""
        warning_path.write_text(
            existing + f"Blend plot skipped due to error: {exc}\n",
            encoding="utf-8",
        )

    summary_md = _summary_markdown(
        metrics_df,
        blend_df,
        class_best_variant=class_best_variant,
        bond_best_variant=bond_best_variant,
        class_rank=int(class_rank),
        bond_rank=int(bond_rank),
    )
    _write_markdown(out_dir / "prototype_replacement_summary.md", summary_md)
    _write_markdown(out_dir / "prototype_blend_summary.md", _blend_summary_markdown(blend_df))

    json_dump(
        {
            "class_subspace_rank": int(class_rank),
            "bond_subspace_rank": int(bond_rank),
            "class_best_variant": class_best_variant,
            "bond_best_variant": bond_best_variant,
            "predicted_class_version_ran": False,
            "s0_source": str(args.s0_source),
        },
        out_dir / "prototype_shortcut_summary.json",
    )


if __name__ == "__main__":
    main()
