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
from sklearn.linear_model import RidgeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_H5_ROOT,
    DEFAULT_OUTPUT_ROOT,
    _direction_keys,
    derive_bond_edit_labels,
    ensure_dir,
    json_dump,
    load_h5_dataset,
    load_model,
    markdown_table,
)
from analysis.readout.eval_parallel_vs_residual import (  # noqa: E402
    _eval_sample,
    _move_batch_to_device,
)


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_selective_ablation"


@dataclass
class AblationSpec:
    spec_id: str
    analysis_name: str
    label_type: str
    target_label: str
    target_value: Any
    train_direction: str
    eval_direction: str
    method: str
    vector: np.ndarray
    notes: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Selective subspace ablation on pooled Δz_perp directions.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--train-batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--unstable-threshold", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--s0-source",
        choices=["adapted", "raw_anchor"],
        default="raw_anchor",
        help="S0 definition for delta decomposition and endpoint interventions.",
    )
    return parser.parse_args()


def _normalize_vector(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("Cannot normalize zero or non-finite vector.")
    return arr / norm


def _masked_pool(x_bld: torch.Tensor, mask_bld: torch.Tensor) -> torch.Tensor:
    denom = mask_bld.sum(dim=1).clamp_min(1.0)
    return (x_bld * mask_bld).sum(dim=1) / denom


@torch.no_grad()
def _extract_direction_state(
    model: torch.nn.Module,
    batch: Dict[str, Any],
    *,
    direction: str,
    s0_source: str = "raw_anchor",
) -> Dict[str, Any]:
    base = model.module if hasattr(model, "module") else model
    direction_norm = str(direction).lower()
    s0_source_norm = str(s0_source).lower()
    if s0_source_norm not in {"adapted", "raw_anchor"}:
        raise ValueError("s0_source must be one of {'adapted', 'raw_anchor'}")
    keys = _direction_keys(direction_norm)

    anchor_key = keys["anchor_which"]
    target_key = keys["target_which"]
    decode_src_bond = batch[keys["decode_src_bond"]]
    decode_src_element = batch[keys["decode_src_element"]]
    raw_src_mask = batch[keys["raw_src_mask"]]

    rxn_class_ids = base._get_rxn_class_ids(
        batch,
        batch_size=int(batch[f"{anchor_key}_element"].shape[0]),
        device=batch[f"{anchor_key}_element"].device,
    )
    anchor_enc, anchor_mask = base._encode_graph(
        batch,
        which=anchor_key,
        rxn_class_ids=rxn_class_ids,
        rxn_class_debug=None,
    )
    target_enc, target_mask = base._encode_graph(
        batch,
        which=target_key,
        rxn_class_ids=rxn_class_ids,
        rxn_class_debug=None,
    )
    anchor_mask_bool = anchor_mask.bool() if anchor_mask.dtype != torch.bool else anchor_mask
    target_mask_bool = target_mask.bool() if target_mask.dtype != torch.bool else target_mask
    null_mask = base._build_nplusk_padding_mask(anchor_mask_bool, base.flow_train_dummy_slots)
    decoder_padding_mask = null_mask
    masks = base._build_window_masks(anchor_mask_bool)
    active_mask = masks["active_mask"]

    z_shared_bld, traj = base._run_urf(
        anchor_enc.permute(1, 0, 2),
        direction=direction_norm,
        null_mask=null_mask,
        rxn_class_ids=rxn_class_ids,
        rxn_class_debug=None,
    )
    if s0_source_norm == "raw_anchor":
        s0_bld = anchor_enc.permute(1, 0, 2)
    else:
        s0_bld, _ = base._apply_task_adapter(
            traj[0],
            direction=direction_norm,
            padding_mask=null_mask,
        )
    s1_bld, _ = base._apply_task_adapter(
        traj[-1],
        direction=direction_norm,
        padding_mask=null_mask,
    )
    target_bld = target_enc.permute(1, 0, 2)

    delta = s1_bld - s0_bld
    flow_mask = ((~target_mask_bool) & active_mask).unsqueeze(-1).float()
    g = target_bld - s0_bld
    g_masked = g * flow_mask
    delta_masked = delta * flow_mask
    dot = (delta_masked * g_masked).sum(dim=(1, 2))
    g_norm_sq = g_masked.square().sum(dim=(1, 2)).clamp_min(1e-8)
    proj_scale = dot / g_norm_sq
    delta_parallel = proj_scale[:, None, None] * g_masked
    delta_perp = delta - delta_parallel

    dir_id, _ = base._build_direction_context(
        direction=direction_norm,
        batch_size=anchor_enc.shape[1],
        device=anchor_enc.device,
        dtype=anchor_enc.dtype,
    )
    return {
        "direction": direction_norm,
        "s0_source": s0_source_norm,
        "anchor_enc": anchor_enc,
        "s0_bld": s0_bld,
        "z_shared_bld": z_shared_bld,
        "s1_bld": s1_bld,
        "target_bld": target_bld,
        "delta_parallel_bld": delta_parallel,
        "delta_perp_bld": delta_perp,
        "flow_mask_bld": flow_mask,
        "decoder_padding_mask": decoder_padding_mask,
        "decode_src_bond": decode_src_bond,
        "decode_src_element": decode_src_element,
        "raw_src_mask": raw_src_mask,
        "rxn_class_ids": rxn_class_ids,
        "dir_id": dir_id,
        "base": base,
    }


@torch.no_grad()
def _decode_endpoint_state(
    state: Dict[str, Any],
    endpoint_bld: torch.Tensor,
) -> Dict[str, torch.Tensor]:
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
    z_decode = z_decode.masked_fill(
        state["decoder_padding_mask"].transpose(0, 1).unsqueeze(-1),
        0.0,
    )
    sample_out = base._sample_decoder_heads(
        src_embedding=z_decode,
        src_bond=state["decode_src_bond"],
        padding_mask=state["decoder_padding_mask"],
        rxn_class_ids=state["rxn_class_ids"],
    )

    decode_src_element = state["decode_src_element"]
    if decode_src_element is not None and "element" in sample_out:
        src_element = decode_src_element.to(sample_out["element"].device).long()
        pred_element = sample_out["element"].long()
        keep_src_mask = src_element > 0
        locked_element = torch.where(keep_src_mask, src_element, pred_element)
        sample_out["element_raw"] = pred_element
        sample_out["element"] = locked_element
        if "pred_element" in sample_out:
            sample_out["pred_element_raw"] = sample_out["pred_element"]
            sample_out["pred_element"] = locked_element

    forward_no_growth_mask = None
    if state["direction"] == "forward" and "element" in sample_out and state["raw_src_mask"] is not None:
        forward_no_growth_mask = state["raw_src_mask"].to(sample_out["element"].device).bool()

    if "element" in sample_out:
        export_pad = state["decoder_padding_mask"].to(sample_out["element"].device).bool()
        if forward_no_growth_mask is not None:
            export_pad = export_pad | forward_no_growth_mask
        sample_out["element"] = sample_out["element"].masked_fill(export_pad, 0)
        if "pred_element" in sample_out:
            sample_out["pred_element"] = sample_out["pred_element"].masked_fill(export_pad, 0)
        sample_out["export_padding_mask"] = export_pad
    return {k: v.detach().cpu() for k, v in sample_out.items() if isinstance(v, torch.Tensor)}


def _batch_metadata(batch_cpu: Dict[str, Any]) -> Dict[str, List[Any]]:
    batch_size = int(batch_cpu["rxn_type"].shape[0])
    reaction_class = [int(batch_cpu["rxn_type"][j].item()) for j in range(batch_size)]
    bond_bucket: List[str] = []
    for j in range(batch_size):
        labels = derive_bond_edit_labels(
            batch_cpu["src_bond"][j],
            batch_cpu["tgt_bond"][j],
            batch_cpu.get("delta_B", None)[j] if "delta_B" in batch_cpu else None,
        )
        bond_bucket.append(str(labels["bond_edit_count_bucket"]))
    return {
        "reaction_class": reaction_class,
        "bond_edit_count_bucket": bond_bucket,
    }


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


def _evaluate_correctness_batch(
    batch_cpu: Dict[str, Any],
    sample_out: Dict[str, torch.Tensor],
    *,
    direction: str,
) -> List[int]:
    batch_size = int(next(iter(sample_out.values())).shape[0])
    out: List[int] = []
    for j in range(batch_size):
        single_out = {k: v[j : j + 1] for k, v in sample_out.items()}
        eval_row = _eval_sample(
            batch_cpu=_single_sample_batch(batch_cpu, j),
            sample_out=single_out,
            direction=direction,
        )
        out.append(int(eval_row["official_correct"]))
    return out


def _build_loader(dataset, batch_size: int, shuffle: bool = False) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=0,
    )


@torch.no_grad()
def _collect_delta_perp_features(
    model: torch.nn.Module,
    dataset,
    *,
    direction: str,
    device: torch.device,
    batch_size: int,
    s0_source: str = "raw_anchor",
) -> pd.DataFrame:
    rows: List[pd.DataFrame] = []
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
        state = _extract_direction_state(model, batch, direction=direction, s0_source=s0_source)
        pooled = _masked_pool(state["delta_perp_bld"], state["flow_mask_bld"]).detach().cpu().numpy()
        meta = _batch_metadata(batch_cpu)
        batch_size_now = pooled.shape[0]
        rows.append(
            pd.DataFrame(
                {
                    "sample_id": np.arange(offset, offset + batch_size_now, dtype=np.int64),
                    "s0_source": str(s0_source),
                    "reaction_class": meta["reaction_class"],
                    "bond_edit_count_bucket": meta["bond_edit_count_bucket"],
                    "feature": list(pooled.astype(np.float32)),
                }
            )
        )
        offset += batch_size_now
    return pd.concat(rows, ignore_index=True)


def _fit_linear_direction(
    features: np.ndarray,
    labels: Sequence[Any],
    *,
    target_value: Any,
    seed: int,
) -> np.ndarray:
    y = np.asarray([1 if lbl == target_value else 0 for lbl in labels], dtype=np.int64)
    if y.min() == y.max():
        raise ValueError("Degenerate binary target for direction fit.")
    clf = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", RidgeClassifier(alpha=1.0, class_weight="balanced")),
        ]
    )
    clf.fit(features, y)
    coef = np.asarray(clf.named_steps["clf"].coef_[0], dtype=np.float32)
    scale = np.asarray(clf.named_steps["scaler"].scale_, dtype=np.float32)
    coef_raw = coef / np.where(scale == 0.0, 1.0, scale)
    return _normalize_vector(coef_raw)


def _fit_shuffled_direction(
    features: np.ndarray,
    labels: Sequence[Any],
    *,
    target_value: Any,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    labels_arr = np.asarray(labels, dtype=object).copy()
    rng.shuffle(labels_arr)
    return _fit_linear_direction(features, labels_arr.tolist(), target_value=target_value, seed=seed)


def _top_pca_direction(features: np.ndarray) -> np.ndarray:
    x = np.asarray(features, dtype=np.float32)
    x = x - x.mean(axis=0, keepdims=True)
    cov = (x.T @ x) / max(1, x.shape[0] - 1)
    evals, evecs = np.linalg.eigh(cov)
    vec = np.asarray(evecs[:, int(np.argmax(evals))], dtype=np.float32)
    return _normalize_vector(vec)


def _random_direction(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return _normalize_vector(rng.standard_normal(dim).astype(np.float32))


def _make_specs(
    *,
    train_df: pd.DataFrame,
    train_direction: str,
    eval_direction: str,
    label_type: str,
    target_values: Sequence[Any],
    include_controls: bool,
    seed: int,
    analysis_name: str,
) -> List[AblationSpec]:
    features = np.stack(train_df["feature"].to_numpy())
    labels = train_df[label_type].tolist()
    dim = int(features.shape[1])
    pca_vec = _top_pca_direction(features)
    specs: List[AblationSpec] = []
    for idx, target_value in enumerate(target_values):
        target_label = str(target_value)
        learned = _fit_linear_direction(features, labels, target_value=target_value, seed=seed + idx)
        specs.append(
            AblationSpec(
                spec_id=f"{analysis_name}_{train_direction}_to_{eval_direction}_{label_type}_{target_label}_learned",
                analysis_name=analysis_name,
                label_type=label_type,
                target_label=target_label,
                target_value=target_value,
                train_direction=train_direction,
                eval_direction=eval_direction,
                method="learned",
                vector=learned,
                notes="rank1_one_vs_rest_ridge",
            )
        )
        if not include_controls:
            continue
        specs.append(
            AblationSpec(
                spec_id=f"{analysis_name}_{train_direction}_to_{eval_direction}_{label_type}_{target_label}_random",
                analysis_name=analysis_name,
                label_type=label_type,
                target_label=target_label,
                target_value=target_value,
                train_direction=train_direction,
                eval_direction=eval_direction,
                method="random",
                vector=_random_direction(dim, seed + 1000 + idx),
                notes="random_same_rank",
            )
        )
        specs.append(
            AblationSpec(
                spec_id=f"{analysis_name}_{train_direction}_to_{eval_direction}_{label_type}_{target_label}_shuffled",
                analysis_name=analysis_name,
                label_type=label_type,
                target_label=target_label,
                target_value=target_value,
                train_direction=train_direction,
                eval_direction=eval_direction,
                method="shuffled",
                vector=_fit_shuffled_direction(features, labels, target_value=target_value, seed=seed + 2000 + idx),
                notes="shuffled_label_ridge",
            )
        )
        specs.append(
            AblationSpec(
                spec_id=f"{analysis_name}_{train_direction}_to_{eval_direction}_{label_type}_{target_label}_pca",
                analysis_name=analysis_name,
                label_type=label_type,
                target_label=target_label,
                target_value=target_value,
                train_direction=train_direction,
                eval_direction=eval_direction,
                method="pca",
                vector=pca_vec.copy(),
                notes="global_top_pc",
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


def _evaluate_specs(
    model: torch.nn.Module,
    dataset,
    *,
    specs: Sequence[AblationSpec],
    direction: str,
    device: torch.device,
    batch_size: int,
    s0_source: str = "raw_anchor",
) -> pd.DataFrame:
    if not specs:
        return pd.DataFrame()

    grouped: Dict[str, List[AblationSpec]] = {}
    for spec in specs:
        grouped.setdefault(spec.eval_direction, []).append(spec)

    rows: List[Dict[str, Any]] = []
    for eval_direction, specs_now in grouped.items():
        counters = {spec.spec_id: _empty_counts() for spec in specs_now}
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
            state = _extract_direction_state(model, batch, direction=eval_direction, s0_source=s0_source)
            meta = _batch_metadata(batch_cpu)
            full_sample_out = _decode_endpoint_state(state, state["s1_bld"])
            full_correct = _evaluate_correctness_batch(batch_cpu, full_sample_out, direction=eval_direction)
            full_total_correct += int(sum(full_correct))
            full_total_n += int(len(full_correct))

            vector_cache: Dict[str, torch.Tensor] = {}
            for spec in specs_now:
                if spec.spec_id not in vector_cache:
                    vector_cache[spec.spec_id] = torch.as_tensor(
                        spec.vector,
                        device=state["delta_perp_bld"].device,
                        dtype=state["delta_perp_bld"].dtype,
                    ).view(1, 1, -1)

            for spec in specs_now:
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

                u = vector_cache[spec.spec_id]
                token_dot = (state["delta_perp_bld"] * u).sum(dim=-1, keepdim=True)
                proj = token_dot * u
                delta_perp_abl = state["delta_perp_bld"] - proj * state["flow_mask_bld"]
                endpoint = state["s0_bld"] + state["delta_parallel_bld"] + delta_perp_abl
                sample_out = _decode_endpoint_state(state, endpoint)
                abl_correct = _evaluate_correctness_batch(batch_cpu, sample_out, direction=eval_direction)
                ctr["abl_total_correct"] += int(sum(abl_correct))
                ctr["abl_on_correct"] += int(sum(abl_correct[i] for i in range(len(abl_correct)) if on_mask[i]))
                ctr["abl_off_correct"] += int(sum(abl_correct[i] for i in range(len(abl_correct)) if off_mask[i]))

        full_accuracy = float(full_total_correct / max(1, full_total_n))
        for spec in specs_now:
            ctr = counters[spec.spec_id]

            def _acc(num: int, den: int) -> float:
                return float(num / den) if den > 0 else float("nan")

            full_on = _acc(ctr["full_on_correct"], ctr["n_on"])
            full_off = _acc(ctr["full_off_correct"], ctr["n_off"])
            abl_on = _acc(ctr["abl_on_correct"], ctr["n_on"])
            abl_off = _acc(ctr["abl_off_correct"], ctr["n_off"])
            rows.append(
                {
                    "spec_id": spec.spec_id,
                    "analysis_name": spec.analysis_name,
                    "s0_source": str(s0_source),
                    "label_type": spec.label_type,
                    "target_label": spec.target_label,
                    "train_direction": spec.train_direction,
                    "eval_direction": spec.eval_direction,
                    "method": spec.method,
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


def _plot_selective_drop(df: pd.DataFrame, *, group_col: str, plot_path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    stable = df[df["method"] == "learned"].copy()
    if stable.empty:
        return
    stable = stable.sort_values("target_label")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(
        [str(x) for x in stable[group_col]],
        stable["selective_drop"],
        color="#d62728",
        alpha=0.85,
    )
    ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.6)
    ax.set_ylabel("Selective drop")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _controls_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby(["analysis_name", "label_type", "method"], as_index=False)
        .agg(
            mean_selective_drop=("selective_drop", "mean"),
            median_selective_drop=("selective_drop", "median"),
            mean_drop_on_target=("drop_on_target", "mean"),
            mean_drop_on_others=("drop_on_others", "mean"),
            num_targets=("target_label", "nunique"),
        )
        .sort_values(["analysis_name", "label_type", "method"])
        .reset_index(drop=True)
    )
    return summary


def _write_markdown(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _summary_selective_markdown(df: pd.DataFrame, *, title: str, unstable_threshold: int) -> str:
    learned = df[df["method"] == "learned"].copy()
    learned["unstable"] = learned["num_target"] < int(unstable_threshold)
    stable = learned[~learned["unstable"]].copy().sort_values("selective_drop", ascending=False)
    rows = [
        [
            row["target_label"],
            int(row["num_target"]),
            f"{row['full_overall_accuracy']:.4f}",
            f"{row['ablated_overall_accuracy']:.4f}",
            f"{row['drop_on_target']:.4f}",
            f"{row['drop_on_others']:.4f}",
            f"{row['selective_drop']:.4f}",
        ]
        for _, row in stable.iterrows()
    ]
    top_line = "无稳定分组。"
    if not stable.empty:
        top = stable.iloc[0]
        top_line = (
            f"最强的稳定选择性损伤来自目标 `{top['target_label']}`，"
            f"`drop_on_target={float(top['drop_on_target']):.4f}`，"
            f"`drop_on_others={float(top['drop_on_others']):.4f}`，"
            f"`selective_drop={float(top['selective_drop']):.4f}`。"
        )
    return "\n\n".join(
        [
            f"# {title}",
            "## Setup",
            "- 在 train split 的 pooled `Δz_perp` 上学习 rank-1 one-vs-rest 线性方向。",
            "- 在 test split 的 sequence-level `Δz_perp` 上，仅在 `flow_mask` 支持集内删除该方向的投影。",
            "- 重构 `S1^(-c) = S0 + Δz_parallel + Δz_perp^(-c)`，再走原始官方 retro 解码路径。",
            f"- `num_target < {unstable_threshold}` 的分组标为不稳定，不做强解释。",
            "## Stable Learned Ablations",
            markdown_table(
                ["target", "n", "full_overall", "ablated_overall", "drop_target", "drop_others", "selective_drop"],
                rows,
            ),
            "## Interpretation",
            top_line,
            "- `selective_drop > 0` 说明删除该方向后，对目标 chemistry 的伤害大于对其它 chemistry 的平均伤害。",
            "- 这仍然是表征层面的因果干预，不等于证明该方向就是唯一的化学语义轴。",
        ]
    )


def _controls_markdown(df: pd.DataFrame) -> str:
    rows = [
        [
            row["analysis_name"],
            row["label_type"],
            row["method"],
            f"{row['mean_selective_drop']:.4f}",
            f"{row['median_selective_drop']:.4f}",
            f"{row['mean_drop_on_target']:.4f}",
            f"{row['mean_drop_on_others']:.4f}",
        ]
        for _, row in df.iterrows()
    ]
    return "\n\n".join(
        [
            "# Selective Ablation Controls",
            markdown_table(
                ["analysis", "label_type", "method", "mean_selective_drop", "median_selective_drop", "mean_drop_on_target", "mean_drop_on_others"],
                rows,
            ),
            "若 learned 方向在平均 selective drop 上稳定高于 random / shuffled / PCA 控制，则说明选择性损伤不是任意扰动或全局主轴就能解释的。",
        ]
    )


def _cross_direction_markdown(df: pd.DataFrame, unstable_threshold: int) -> str:
    learned = df[df["method"] == "learned"].copy()
    learned["unstable"] = learned["num_target"] < int(unstable_threshold)
    stable = learned[~learned["unstable"]].copy().sort_values("selective_drop", ascending=False)
    rows = [
        [
            row["target_label"],
            int(row["num_target"]),
            f"{row['drop_on_target']:.4f}",
            f"{row['drop_on_others']:.4f}",
            f"{row['selective_drop']:.4f}",
        ]
        for _, row in stable.iterrows()
    ]
    return "\n\n".join(
        [
            "# Cross-Direction Class Ablation",
            "## Setup",
            "- 在 forward train `Δz_perp` 上学习 reaction-class rank-1 方向。",
            "- 将这些 forward-learned 方向应用到 retro test 的 `Δz_perp` 上做投影删除。",
            "- 这里只报告 forward→retro；retro→forward 没有单独跑，因为 forward 官方 oracle-target-support 指标对这种微扰不够敏感，容易给出含糊结果。",
            "## Stable Learned Transfer",
            markdown_table(
                ["target", "n", "drop_target", "drop_others", "selective_drop"],
                rows,
            ),
            "## Interpretation",
            "- 若 forward 学到的方向在 retro 上仍产生正的 selective drop，说明该 steering 子空间具有跨方向可迁移的因果相关性。",
            "- 若 selective drop 明显弱于 retro→retro，同样有价值：这说明共享结构存在，但方向特有的参数化仍然重要。",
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
        s0_source=args.s0_source,
    )
    forward_train = _collect_delta_perp_features(
        model,
        train_dataset,
        direction="forward",
        device=device,
        batch_size=int(args.train_batch_size),
        s0_source=args.s0_source,
    )

    reaction_classes = sorted(int(x) for x in pd.unique(retro_train["reaction_class"]).tolist())
    bond_buckets = [x for x in ["1", "2", "3+"] if x in set(retro_train["bond_edit_count_bucket"].astype(str))]

    retro_class_specs = _make_specs(
        train_df=retro_train,
        train_direction="retro",
        eval_direction="retro",
        label_type="reaction_class",
        target_values=reaction_classes,
        include_controls=True,
        seed=int(args.seed),
        analysis_name="retro_class_selective",
    )
    retro_bond_specs = _make_specs(
        train_df=retro_train[retro_train["bond_edit_count_bucket"].astype(str).isin(bond_buckets)].copy(),
        train_direction="retro",
        eval_direction="retro",
        label_type="bond_edit_count_bucket",
        target_values=bond_buckets,
        include_controls=True,
        seed=int(args.seed) + 100,
        analysis_name="retro_bond_edit_selective",
    )
    cross_direction_specs = _make_specs(
        train_df=forward_train,
        train_direction="forward",
        eval_direction="retro",
        label_type="reaction_class",
        target_values=reaction_classes,
        include_controls=False,
        seed=int(args.seed) + 200,
        analysis_name="cross_direction_class_selective",
    )

    all_specs = retro_class_specs + retro_bond_specs + cross_direction_specs
    results_df = _evaluate_specs(
        model,
        test_dataset,
        specs=all_specs,
        direction="retro",
        device=device,
        batch_size=int(args.eval_batch_size),
        s0_source=args.s0_source,
    )

    retro_class_df = results_df[results_df["analysis_name"] == "retro_class_selective"].copy()
    retro_bond_df = results_df[results_df["analysis_name"] == "retro_bond_edit_selective"].copy()
    controls_df = results_df[results_df["method"].isin(["learned", "random", "shuffled", "pca"])].copy()
    cross_df = results_df[results_df["analysis_name"] == "cross_direction_class_selective"].copy()

    retro_class_df.to_csv(out_dir / "retro_class_selective_ablation.csv", index=False)
    retro_bond_df.to_csv(out_dir / "retro_bond_edit_selective_ablation.csv", index=False)
    cross_df.to_csv(out_dir / "cross_direction_class_ablation.csv", index=False)

    controls_summary = _controls_summary_table(
        controls_df[controls_df["analysis_name"].isin(["retro_class_selective", "retro_bond_edit_selective"])].copy()
    )
    controls_summary.to_csv(out_dir / "selective_ablation_controls.csv", index=False)

    try:
        _plot_selective_drop(
            retro_class_df,
            group_col="target_label",
            plot_path=out_dir / "retro_class_selective_plot.png",
            title="Retro Class-Selective Ablation",
        )
        _plot_selective_drop(
            retro_bond_df,
            group_col="target_label",
            plot_path=out_dir / "retro_bond_edit_selective_plot.png",
            title="Retro Bond-Edit Selective Ablation",
        )
    except Exception as exc:  # pragma: no cover - plotting is best-effort
        (out_dir / "plot_warning.txt").write_text(
            f"Plotting skipped due to error: {exc}\n",
            encoding="utf-8",
        )

    _write_markdown(
        out_dir / "retro_class_selective_summary.md",
        _summary_selective_markdown(
            retro_class_df,
            title="Retro Class-Selective Ablation",
            unstable_threshold=int(args.unstable_threshold),
        ),
    )
    _write_markdown(
        out_dir / "retro_bond_edit_selective_summary.md",
        _summary_selective_markdown(
            retro_bond_df,
            title="Retro Bond-Edit Selective Ablation",
            unstable_threshold=int(args.unstable_threshold),
        ),
    )
    _write_markdown(
        out_dir / "selective_ablation_controls_summary.md",
        _controls_markdown(controls_summary),
    )
    _write_markdown(
        out_dir / "cross_direction_class_ablation_summary.md",
        _cross_direction_markdown(
            cross_df,
            unstable_threshold=int(args.unstable_threshold),
        ),
    )

    json_dump(
        {
            "reaction_classes": reaction_classes,
            "bond_buckets": bond_buckets,
            "num_specs": int(len(all_specs)),
            "s0_source": str(args.s0_source),
        },
        out_dir / "selective_ablation_summary.json",
    )
    print(f"Saved selective ablation outputs to {out_dir}")


if __name__ == "__main__":
    main()
