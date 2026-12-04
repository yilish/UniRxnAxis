from __future__ import annotations

import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import h5py
import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.dataset_h5 import UniRxnFlowH5Dataset
from train_urf import build_urf_model, _extract_model_state_dict, _strip_known_prefixes
from utils.data_utils import _call_sample_structures, _smiles_frag_set, _split_reaction_smiles, result2mol


def env_path(name: str, default: Path) -> Path:
    """Allow every machine-specific path to be overridden by an environment variable."""
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


# Released layout: checkpoints/ and data/ live inside the repository root.
# Set UNIRXNAXIS_* to point at copies kept outside the repository.
DEFAULT_RAW_DATASET_DIR = env_path("UNIRXNAXIS_RAW_DIR", ROOT / "data" / "raw_50k_2048")
DEFAULT_H5_ROOT = env_path("UNIRXNAXIS_H5_ROOT", ROOT / "data" / "uspto_50k")
DEFAULT_CHECKPOINT = env_path(
    "UNIRXNAXIS_CHECKPOINT", ROOT / "checkpoints" / "flow_nerf_baseline_epoch_1809.pt"
)
DEFAULT_OUTPUT_ROOT = env_path("UNIRXNAXIS_OUTPUT_ROOT", ROOT / "analysis" / "readout" / "outputs")


@dataclass
class RunArtifacts:
    run_dir: Path
    dump_path: Path
    labels_path: Path
    summary_path: Path
    metrics_csv: Path
    metrics_json: Path
    plot_path: Path


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_run_name(split: str, direction: str, num_samples: int) -> str:
    return f"uspto50k_urf_{direction}_{split}_{num_samples}samples"


def artifacts_for_run(run_dir: Path) -> RunArtifacts:
    return RunArtifacts(
        run_dir=run_dir,
        dump_path=run_dir / "hidden_dump.pt",
        labels_path=run_dir / "labels.csv",
        summary_path=run_dir / "summary.md",
        metrics_csv=run_dir / "probe_metrics.csv",
        metrics_json=run_dir / "probe_metrics.json",
        plot_path=run_dir / "probe_metrics.png",
    )


def json_dump(payload: Any, path: Path) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    cfg = checkpoint["config"]
    model = build_urf_model(cfg, device)
    state_dict, _ = _extract_model_state_dict(checkpoint)
    state_dict, _ = _strip_known_prefixes(state_dict)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model, cfg


def load_h5_dataset(split: str, h5_root: Path = DEFAULT_H5_ROOT) -> UniRxnFlowH5Dataset:
    split_norm = str(split).lower()
    if split_norm not in {"train", "val", "test"}:
        raise ValueError(f"Unsupported split={split!r}; expected one of train/val/test.")
    return UniRxnFlowH5Dataset(
        str(h5_root / f"unirxnflow_50k_{split_norm}.h5"),
        load_delta_b=True,
        load_rxn_smiles=True,
        h5_preload_mode="none",
    )


def item_to_batch(item: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    batch: Dict[str, Any] = {}
    for key, value in item.items():
        if isinstance(value, torch.Tensor):
            batch[key] = value.unsqueeze(0).to(device)
        else:
            batch[key] = [value]
    if "src_mask" not in batch:
        batch["src_mask"] = batch["src_element"].eq(0)
    if "tgt_mask" not in batch:
        batch["tgt_mask"] = batch["tgt_element"].eq(0)
    return batch


def sample_indices_from_dataset(
    dataset: UniRxnFlowH5Dataset,
    *,
    max_samples: int,
    stratify_by_class: bool = True,
    seed: int = 42,
) -> List[int]:
    total = len(dataset)
    if max_samples <= 0 or max_samples >= total:
        return list(range(total))

    with h5py.File(dataset.h5_path, "r") as f:
        rxn_type = np.asarray(f["rxn_type"][...], dtype=np.int64)

    if not stratify_by_class:
        rng = random.Random(seed)
        indices = list(range(total))
        rng.shuffle(indices)
        return sorted(indices[:max_samples])

    classes = sorted(int(x) for x in np.unique(rxn_type).tolist())
    n_classes = max(1, len(classes))
    per_class = max_samples // n_classes
    remainder = max_samples % n_classes
    selected: List[int] = []
    for offset, cls in enumerate(classes):
        cls_indices = np.where(rxn_type == cls)[0].tolist()
        take = per_class + (1 if offset < remainder else 0)
        selected.extend(cls_indices[:take])

    if len(selected) < max_samples:
        already = set(selected)
        for idx in range(total):
            if idx not in already:
                selected.append(idx)
            if len(selected) >= max_samples:
                break
    return sorted(selected[:max_samples])


def _top2_margin(logits: torch.Tensor, class_dim: int) -> torch.Tensor:
    top2 = torch.topk(logits, k=2, dim=class_dim).values
    first = top2.select(class_dim, 0)
    second = top2.select(class_dim, 1)
    return first - second


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> float:
    weight = mask.float()
    denom = float(weight.sum().item())
    if denom <= 0:
        return float("nan")
    return float(((x * weight).sum() / weight.sum().clamp_min(1.0)).item())


def pool_sequence_hidden(hidden_lbd: torch.Tensor, raw_mask_bl: torch.Tensor) -> torch.Tensor:
    valid = (~raw_mask_bl).to(hidden_lbd.dtype).transpose(0, 1).unsqueeze(-1)  # [L, B, 1]
    denom = valid.sum(dim=0).clamp_min(1.0)  # [B, 1]
    pooled = (hidden_lbd * valid).sum(dim=0) / denom
    return pooled  # [B, D]


@torch.no_grad()
def extract_encoder_layerwise_states(
    model: torch.nn.Module,
    batch: Dict[str, Any],
    *,
    which: str,
    mask_mode_override: str | None = None,
) -> Dict[str, Any]:
    base = model.module if hasattr(model, "module") else model
    rxn_class_ids = base._get_rxn_class_ids(
        batch,
        batch_size=int(batch[f"{which}_element"].shape[0]),
        device=batch[f"{which}_element"].device,
    )
    elem, aroma, charge, bond, raw_mask, enc_mask = base._get_encoder_inputs(
        batch,
        which=which,
        mask_mode_override=mask_mode_override,
    )
    embedding = base.backbone.M_encoder.atom_encoder(elem, aroma, charge, bond=bond)

    token = None
    if rxn_class_ids is not None:
        token = base._get_rxn_class_token(
            rxn_class_ids,
            target="encoder",
            dtype=embedding.dtype,
            batch_first=False,
        )
    encoder_input, enc_mask_aug, inserted = base._insert_condition_token(
        embedding,
        enc_mask,
        token,
        batch_first=False,
    )

    stage_names: List[str] = []
    stage_hidden: List[torch.Tensor] = []
    x = encoder_input
    encoder_layers = list(base.backbone.M_encoder.transformer_encoder.layers)
    for layer_idx, layer in enumerate(encoder_layers, start=1):
        x = layer(x, src_key_padding_mask=enc_mask_aug)
        stage_names.append(f"encoder_layer_{layer_idx}")
        stage_hidden.append(
            base._strip_condition_token(
                x,
                batch_first=False,
                inserted=inserted,
            )
        )

    final_out = x
    encoder_norm = getattr(base.backbone.M_encoder.transformer_encoder, "norm", None)
    if encoder_norm is not None:
        final_out = encoder_norm(final_out)
    final_out = base._strip_condition_token(
        final_out,
        batch_first=False,
        inserted=inserted,
    )

    pooled = [pool_sequence_hidden(h, raw_mask).detach().cpu() for h in stage_hidden]
    final_pooled = pool_sequence_hidden(final_out, raw_mask).detach().cpu()
    return {
        "stage_names": stage_names,
        "stage_hidden": [h.detach().cpu() for h in stage_hidden],
        "stage_pooled": pooled,
        "final_output": final_out.detach().cpu(),
        "final_pooled": final_pooled,
        "raw_mask": raw_mask.detach().cpu(),
        "enc_mask": enc_mask.detach().cpu(),
        "num_encoder_layers": int(len(encoder_layers)),
    }


@torch.no_grad()
def extract_direction_computation_stages(
    model: torch.nn.Module,
    batch: Dict[str, Any],
    *,
    direction: str,
) -> Dict[str, Any]:
    direction_norm = str(direction).lower()
    keys = _direction_keys(direction_norm)
    anchor_key = keys["anchor_which"]
    encoder = extract_encoder_layerwise_states(
        model,
        batch,
        which=anchor_key,
    )

    base = model.module if hasattr(model, "module") else model
    anchor_enc = encoder["final_output"].to(batch[f"{anchor_key}_element"].device)
    anchor_mask = encoder["raw_mask"].to(batch[f"{anchor_key}_element"].device)
    rxn_class_ids = base._get_rxn_class_ids(
        batch,
        batch_size=int(batch[f"{anchor_key}_element"].shape[0]),
        device=batch[f"{anchor_key}_element"].device,
    )
    anchor_mask_bool = anchor_mask.bool() if anchor_mask.dtype != torch.bool else anchor_mask
    null_mask = base._build_nplusk_padding_mask(anchor_mask_bool, base.flow_train_dummy_slots)

    _, traj = base._run_urf(
        anchor_enc.permute(1, 0, 2),
        direction=direction_norm,
        null_mask=null_mask,
        rxn_class_ids=rxn_class_ids,
        rxn_class_debug=None,
    )
    traj_cpu = traj.detach().cpu()  # [K+1, B, L, D]
    traj_pooled = [
        pool_sequence_hidden(traj_cpu[step].permute(1, 0, 2), encoder["raw_mask"])
        for step in range(traj_cpu.shape[0])
    ]

    stage_names = list(encoder["stage_names"]) + ["encoder_final"] + [
        f"urf_step_{step}" for step in range(traj_cpu.shape[0])
    ]
    stage_pooled = encoder["stage_pooled"] + [encoder["final_pooled"]] + traj_pooled
    return {
        "direction": direction_norm,
        "stage_names": stage_names,
        "stage_pooled": stage_pooled,
        "num_encoder_layers": int(encoder["num_encoder_layers"]),
        "raw_mask": encoder["raw_mask"],
        "traj_shape": tuple(int(x) for x in traj_cpu.shape),
    }


@torch.no_grad()
def compute_direction_target_similarity_batch(
    model: torch.nn.Module,
    batch: Dict[str, Any],
    *,
    direction: str,
) -> Dict[str, torch.Tensor]:
    base = model.module if hasattr(model, "module") else model
    direction_norm = str(direction).lower()
    keys = _direction_keys(direction_norm)
    anchor_key = keys["anchor_which"]
    target_key = keys["target_which"]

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
    masks = base._build_window_masks(anchor_mask_bool)
    null_mask = masks["null_mask"]
    active_mask = masks["active_mask"]

    _, traj = base._run_urf(
        anchor_enc.permute(1, 0, 2),
        direction=direction_norm,
        null_mask=null_mask,
        rxn_class_ids=rxn_class_ids,
        rxn_class_debug=None,
    )
    target_bld = target_enc.permute(1, 0, 2)
    flow_mask = ((~target_mask_bool) & active_mask).unsqueeze(-1).float()
    valid_counts = flow_mask.sum(dim=(1, 2)).clamp_min(1.0)
    hidden_dim = float(traj.shape[-1])

    # The training endpoint alignment loss compares target_enc against the
    # task-adapted URF endpoint, not the raw shared URF state. For a stepwise
    # analysis we therefore pass both S0 and S1 through the same task adapter
    # before measuring similarity to the endpoint-side target latent.
    s0_endpoint_bld, _ = base._apply_task_adapter(
        traj[0],
        direction=direction_norm,
        padding_mask=null_mask,
    )
    s1_endpoint_bld, _ = base._apply_task_adapter(
        traj[-1],
        direction=direction_norm,
        padding_mask=null_mask,
    )

    def _masked_mse(state_bld: torch.Tensor) -> torch.Tensor:
        diff = ((state_bld - target_bld) ** 2) * flow_mask
        return diff.sum(dim=(1, 2)) / (valid_counts * hidden_dim)

    def _masked_cos(state_bld: torch.Tensor) -> torch.Tensor:
        a = state_bld * flow_mask
        b = target_bld * flow_mask
        numer = (a * b).sum(dim=(1, 2))
        denom = a.square().sum(dim=(1, 2)).sqrt() * b.square().sum(dim=(1, 2)).sqrt()
        return numer / denom.clamp_min(1e-8)

    s0 = s0_endpoint_bld
    s1 = s1_endpoint_bld
    mse_s0 = _masked_mse(s0)
    mse_s1 = _masked_mse(s1)
    cos_s0 = _masked_cos(s0)
    cos_s1 = _masked_cos(s1)

    return {
        "mse_s0": mse_s0.detach().cpu(),
        "mse_s1": mse_s1.detach().cpu(),
        "cos_s0": cos_s0.detach().cpu(),
        "cos_s1": cos_s1.detach().cpu(),
        "mse_delta": (mse_s1 - mse_s0).detach().cpu(),
        "cos_delta": (cos_s1 - cos_s0).detach().cpu(),
        "improved_mse": (mse_s1 < mse_s0).detach().cpu().long(),
        "improved_cos": (cos_s1 > cos_s0).detach().cpu().long(),
        "valid_positions": flow_mask.squeeze(-1).sum(dim=1).detach().cpu(),
    }


@torch.no_grad()
def compute_direction_delta_z_batch(
    model: torch.nn.Module,
    batch: Dict[str, Any],
    *,
    direction: str,
    s0_source: str = "raw_anchor",
) -> Dict[str, torch.Tensor]:
    """Compute pooled endpoint-space S0/S1/target vectors for URF update analysis.

    The latent geometry follows the current URF endpoint alignment loss:
    - target latent: encoder output on the endpoint side (`target_enc`)
    - S1: shared URF endpoint passed through the same task adapter used before
      decoder composition
    - S0: by default, the same task-adapted `urf_step_0` used by the original
      readout; with `s0_source="raw_anchor"`, the unadapted `anchor_enc` used
      in the actual decoder delta (`endpoint_lbd - anchor_enc`)
    - pooling mask: the `flow_loss` mask, i.e. active positions that are
      present on the anchor side and not padded on the target side
    """

    base = model.module if hasattr(model, "module") else model
    direction_norm = str(direction).lower()
    s0_source_norm = str(s0_source).lower()
    if s0_source_norm not in {"adapted", "raw_anchor"}:
        raise ValueError("s0_source must be one of {'adapted', 'raw_anchor'}")
    keys = _direction_keys(direction_norm)
    anchor_key = keys["anchor_which"]
    target_key = keys["target_which"]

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
    masks = base._build_window_masks(anchor_mask_bool)
    null_mask = masks["null_mask"]
    active_mask = masks["active_mask"]

    _, traj = base._run_urf(
        anchor_enc.permute(1, 0, 2),
        direction=direction_norm,
        null_mask=null_mask,
        rxn_class_ids=rxn_class_ids,
        rxn_class_debug=None,
    )
    if s0_source_norm == "raw_anchor":
        s0_endpoint_bld = anchor_enc.permute(1, 0, 2)
    else:
        s0_endpoint_bld, _ = base._apply_task_adapter(
            traj[0],
            direction=direction_norm,
            padding_mask=null_mask,
        )
    s1_endpoint_bld, _ = base._apply_task_adapter(
        traj[-1],
        direction=direction_norm,
        padding_mask=null_mask,
    )
    target_bld = target_enc.permute(1, 0, 2)
    flow_mask = ((~target_mask_bool) & active_mask).unsqueeze(-1).float()
    counts = flow_mask.sum(dim=1).clamp_min(1.0)

    def _pool(x_bld: torch.Tensor) -> torch.Tensor:
        return (x_bld * flow_mask).sum(dim=1) / counts

    s0 = _pool(s0_endpoint_bld)
    s1 = _pool(s1_endpoint_bld)
    z_target = _pool(target_bld)
    delta_z = s1 - s0
    g = z_target - s0

    g_norm = g.norm(dim=-1)
    delta_norm = delta_z.norm(dim=-1)
    g_norm_safe = g_norm.clamp_min(1e-8)
    delta_norm_safe = delta_norm.clamp_min(1e-8)
    dot = (delta_z * g).sum(dim=-1)
    cosine = dot / (delta_norm_safe * g_norm_safe)
    aligned_progress = dot / g_norm_safe
    proj_scale = dot / g_norm_safe.square()
    proj = proj_scale.unsqueeze(-1) * g
    delta_perp = delta_z - proj
    delta_perp_norm = delta_perp.norm(dim=-1)

    return {
        "s0": s0.detach().cpu(),
        "s1": s1.detach().cpu(),
        "z_target": z_target.detach().cpu(),
        "delta_z": delta_z.detach().cpu(),
        "g": g.detach().cpu(),
        "delta_z_perp": delta_perp.detach().cpu(),
        "cosine_alignment": cosine.detach().cpu(),
        "aligned_progress": aligned_progress.detach().cpu(),
        "delta_norm": delta_norm.detach().cpu(),
        "g_norm": g_norm.detach().cpu(),
        "delta_perp_norm": delta_perp_norm.detach().cpu(),
        "flow_positions": flow_mask.squeeze(-1).sum(dim=1).detach().cpu(),
    }


def _direction_keys(direction: str) -> Dict[str, str]:
    direction_norm = str(direction).lower()
    if direction_norm == "forward":
        return {
            "anchor_which": "src",
            "target_which": "tgt",
            "decode_src_bond": "src_bond",
            "decode_src_element": "src_element",
            "raw_src_mask": "src_mask",
            "gt_side": "product",
        }
    if direction_norm == "retro":
        return {
            "anchor_which": "tgt",
            "target_which": "src",
            "decode_src_bond": "tgt_bond",
            "decode_src_element": "tgt_element",
            "raw_src_mask": "tgt_mask",
            "gt_side": "reactant",
        }
    raise ValueError(f"Unsupported direction={direction!r}")


def _decode_with_mask(
    *,
    element: torch.Tensor,
    mask: torch.Tensor | None,
    bond: torch.Tensor,
    aroma: torch.Tensor,
    charge: torch.Tensor,
    element_src: torch.Tensor | None = None,
) -> str:
    _, smi, _ = result2mol(
        (
            element.cpu(),
            None if mask is None else mask.cpu(),
            bond.cpu(),
            aroma.cpu(),
            charge.cpu(),
            None,
            None if element_src is None else element_src.cpu(),
        )
    )
    return smi


def _decode_smiles(sample_out: Dict[str, torch.Tensor]) -> str:
    return _decode_with_mask(
        element=sample_out["element"][0],
        mask=sample_out["export_padding_mask"][0],
        bond=sample_out["bond"][0],
        aroma=sample_out["aroma"][0],
        charge=sample_out["charge"][0],
    )


def bond_edit_count_bucket(count: int | None) -> str | None:
    if count is None:
        return None
    if count <= 0:
        return "0"
    if count == 1:
        return "1"
    if count == 2:
        return "2"
    return "3+"


def derive_bond_edit_labels(
    src_bond: torch.Tensor | np.ndarray,
    tgt_bond: torch.Tensor | np.ndarray,
    delta_b: torch.Tensor | np.ndarray | None = None,
) -> Dict[str, Any]:
    src = src_bond.cpu().numpy() if isinstance(src_bond, torch.Tensor) else np.asarray(src_bond)
    tgt = tgt_bond.cpu().numpy() if isinstance(tgt_bond, torch.Tensor) else np.asarray(tgt_bond)
    if delta_b is None:
        delta = tgt.astype(np.int16) - src.astype(np.int16)
    else:
        delta = delta_b.cpu().numpy() if isinstance(delta_b, torch.Tensor) else np.asarray(delta_b)

    src = np.asarray(src, dtype=np.int16)
    tgt = np.asarray(tgt, dtype=np.int16)
    delta = np.asarray(delta, dtype=np.int16)
    upper_src = np.triu(src, k=1)
    upper_tgt = np.triu(tgt, k=1)
    upper_delta = np.triu(delta, k=1)
    ii, jj = np.where(upper_delta != 0)

    formed_orders: List[int] = []
    broken_orders: List[int] = []
    changed_pairs: List[str] = []
    for i, j in zip(ii.tolist(), jj.tolist()):
        old = int(upper_src[i, j])
        new = int(upper_tgt[i, j])
        if old == 0 and new > 0:
            formed_orders.append(new)
        elif old > 0 and new == 0:
            broken_orders.append(old)
        else:
            changed_pairs.append(f"{old}>{new}")

    def _fmt_counts(values: List[Any], prefix: str) -> List[str]:
        if not values:
            return []
        out = []
        for val in sorted(set(values)):
            out.append(f"{prefix}{val}x{values.count(val)}")
        return out

    signature_parts = []
    signature_parts.extend(_fmt_counts(formed_orders, "F"))
    signature_parts.extend(_fmt_counts(broken_orders, "B"))
    signature_parts.extend(_fmt_counts(changed_pairs, "C"))
    signature = "|".join(signature_parts) if signature_parts else "none"

    count = int(len(ii))
    return {
        "bond_edit_count": count,
        "bond_edit_count_bucket": bond_edit_count_bucket(count),
        "formed_broken_signature": signature,
        "formed_count": int(len(formed_orders)),
        "broken_count": int(len(broken_orders)),
        "changed_order_count": int(len(changed_pairs)),
    }


def compare_reaction_prediction(pred_smiles: str, gt_smiles: str, *, direction: str, forward_policy: str = "official") -> bool:
    pred_frags, _ = _smiles_frag_set(pred_smiles)
    gt_frags, _ = _smiles_frag_set(gt_smiles)
    if not gt_frags:
        return False
    if str(direction).lower() == "forward":
        if str(forward_policy).lower() == "exact":
            return pred_frags == gt_frags
        return gt_frags.issubset(pred_frags)
    return pred_frags == gt_frags


@torch.no_grad()
def official_eval_single(
    model: torch.nn.Module,
    batch: Dict[str, Any],
    *,
    direction: str = "forward",
    delta_source: str = "urf",
    input_mode: str = "fuse",
    blind_ode: bool = True,
) -> Dict[str, Any]:
    base = model.module if hasattr(model, "module") else model
    direction_norm = str(direction).lower()
    sample_out = _call_sample_structures(
        model=base,
        tensors_gpu=batch,
        delta_source=delta_source,
        input_mode=input_mode,
        temperature=0.7,
        nfe=20,
        ode_method="heun",
        atol=1e-4,
        rtol=1e-4,
        options=None,
        direction=direction_norm,
        blind_ode=bool(blind_ode),
        train_consistent=False,
        zero_src_mask_start=False,
    )
    keys = _direction_keys(direction_norm)
    rxn_smiles = batch["rxn_smiles"][0]
    reactant_smiles, product_smiles = _split_reaction_smiles(rxn_smiles)
    gt_smiles = product_smiles if keys["gt_side"] == "product" else reactant_smiles
    src_smiles = reactant_smiles if keys["gt_side"] == "product" else product_smiles

    if direction_norm == "retro" and "element" in sample_out:
        eval_element = sample_out["element"].detach().cpu()
        src_mask = batch["tgt_mask"].detach().cpu()
        src_element_for_filter = batch["tgt_element"].detach().cpu()
    else:
        eval_element = batch["src_element"].detach().cpu()
        src_mask = batch["src_mask"].detach().cpu()
        src_element_for_filter = batch["src_element"].detach().cpu()
    end_mask = (
        batch["src_mask"].detach().cpu()
        if direction_norm == "retro"
        else batch["tgt_mask"].detach().cpu()
    )

    pred_bond = sample_out["bond"].detach().cpu()
    pred_aroma = sample_out["aroma"].detach().cpu()
    pred_charge = sample_out["charge"].detach().cpu()
    blind_smiles = _decode_with_mask(
        element=eval_element[0],
        mask=None if bool(blind_ode) else src_mask[0],
        bond=pred_bond[0],
        aroma=pred_aroma[0],
        charge=pred_charge[0],
        element_src=src_element_for_filter[0],
    )
    if bool(blind_ode):
        oracle_target_smiles = _decode_with_mask(
            element=eval_element[0],
            mask=end_mask[0],
            bond=pred_bond[0],
            aroma=pred_aroma[0],
            charge=pred_charge[0],
            element_src=src_element_for_filter[0],
        )
        oracle_src_support_smiles = _decode_with_mask(
            element=eval_element[0],
            mask=src_mask[0],
            bond=pred_bond[0],
            aroma=pred_aroma[0],
            charge=pred_charge[0],
            element_src=src_element_for_filter[0],
        )
    else:
        oracle_target_smiles = blind_smiles
        oracle_src_support_smiles = blind_smiles

    pred_smiles = oracle_src_support_smiles if direction_norm == "forward" else blind_smiles
    correct = compare_reaction_prediction(
        pred_smiles,
        gt_smiles,
        direction=direction_norm,
        forward_policy="official",
    )
    blind_correct = compare_reaction_prediction(
        blind_smiles,
        gt_smiles,
        direction=direction_norm,
        forward_policy="official",
    )
    oracle_target_correct = compare_reaction_prediction(
        oracle_target_smiles,
        gt_smiles,
        direction=direction_norm,
        forward_policy="official",
    )
    oracle_src_support_correct = compare_reaction_prediction(
        oracle_src_support_smiles,
        gt_smiles,
        direction=direction_norm,
        forward_policy="official",
    )
    return {
        "pred_smiles": pred_smiles,
        "blind_smiles": blind_smiles,
        "oracle_smiles": oracle_target_smiles,
        "oracle_target_smiles": oracle_target_smiles,
        "oracle_src_support_smiles": oracle_src_support_smiles,
        "gt_smiles": gt_smiles,
        "src_smiles": src_smiles,
        "correct": int(bool(correct)),
        "blind_correct": int(bool(blind_correct)),
        "oracle_correct": int(bool(oracle_target_correct)),
        "oracle_target_correct": int(bool(oracle_target_correct)),
        "oracle_src_support_correct": int(bool(oracle_src_support_correct)),
        "sample_out": {k: v.detach().cpu() for k, v in sample_out.items() if isinstance(v, torch.Tensor)},
    }


@torch.no_grad()
def run_urf_inference(
    model: torch.nn.Module,
    batch: Dict[str, Any],
    *,
    direction: str,
) -> Dict[str, Any]:
    keys = _direction_keys(direction)
    base = model.module if hasattr(model, "module") else model
    direction_norm = str(direction).lower()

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
    anchor_mask_bool = anchor_mask.bool() if anchor_mask.dtype != torch.bool else anchor_mask
    null_mask = base._build_nplusk_padding_mask(anchor_mask_bool, base.flow_train_dummy_slots)

    target_mask = batch[f"{target_key}_mask"]
    target_mask_bool = target_mask.bool() if target_mask.dtype != torch.bool else target_mask
    global_padding = anchor_mask_bool & target_mask_bool
    decoder_padding_mask = global_padding

    z_shared_bld, traj = base._run_urf(
        anchor_enc.permute(1, 0, 2),
        direction=direction_norm,
        null_mask=null_mask,
        rxn_class_ids=rxn_class_ids,
        rxn_class_debug=None,
    )
    endpoint_bld, _ = base._apply_task_adapter(
        z_shared_bld,
        direction=direction_norm,
        padding_mask=null_mask,
    )
    endpoint_lbd = endpoint_bld.permute(1, 0, 2)
    delta = endpoint_lbd - anchor_enc
    z_decode = base._compose_decoder_input(
        src_enc=anchor_enc,
        delta=delta,
        z1=endpoint_lbd,
        input_mode=str(base.decoder_cfg.input_mode or "fuse").lower(),
        delta_fuser=base.delta_fuser,
    )
    dir_id, _ = base._build_direction_context(
        direction=direction_norm,
        batch_size=anchor_enc.shape[1],
        device=anchor_enc.device,
        dtype=anchor_enc.dtype,
    )
    z_decode = base._inject_decoder_direction(z_decode, dir_id)
    z_decode = base._inject_decoder_rxn_class(z_decode, rxn_class_ids)
    z_decode = z_decode.masked_fill(decoder_padding_mask.transpose(0, 1).unsqueeze(-1), 0.0)

    encoder_output = base._run_decoder_transformer(
        z_decode,
        decoder_padding_mask,
        rxn_class_ids=rxn_class_ids,
        rxn_class_debug=None,
    )
    dec = base.backbone.M_decoder
    bond_raw = dec.bond_decoder(encoder_output, decode_src_bond, decoder_padding_mask, return_logits=True)
    pred_bond = torch.clamp(bond_raw.round(), 0, 4).to(torch.int8)

    element_logits_lbn = dec.element_head(encoder_output)
    element_logits = element_logits_lbn.permute(1, 0, 2).contiguous()
    pred_element = torch.argmax(element_logits_lbn, dim=-1).permute(1, 0).long()

    encoder_output_bdl = encoder_output.permute(1, 2, 0)
    charge_logits = dec.charge_head(encoder_output_bdl).permute(0, 2, 1).contiguous()
    charge_pred = (torch.argmax(charge_logits, dim=-1) - 6).long()
    aroma_logits = dec.aroma_head(encoder_output_bdl).squeeze(1)
    aroma_pred = (aroma_logits > 0).long()

    sample_out = {
        "bond": pred_bond,
        "element": pred_element.clone(),
        "pred_element": pred_element.clone(),
        "charge": charge_pred,
        "aroma": aroma_pred,
    }

    if decode_src_element is not None:
        src_element = decode_src_element.to(sample_out["element"].device).long()
        keep_src_mask = src_element > 0
        locked_element = torch.where(keep_src_mask, src_element, sample_out["element"])
        sample_out["element_raw"] = sample_out["element"].clone()
        sample_out["pred_element_raw"] = sample_out["pred_element"].clone()
        sample_out["element"] = locked_element
        sample_out["pred_element"] = locked_element

    forward_no_growth_mask = None
    if direction_norm == "forward":
        forward_no_growth_mask = raw_src_mask.to(sample_out["element"].device).bool()

    export_pad = decoder_padding_mask.to(sample_out["element"].device).bool()
    if forward_no_growth_mask is not None:
        export_pad = export_pad | forward_no_growth_mask
    sample_out["element"] = sample_out["element"].masked_fill(export_pad, 0)
    sample_out["pred_element"] = sample_out["pred_element"].masked_fill(export_pad, 0)
    sample_out["export_padding_mask"] = export_pad

    valid_mask = ~export_pad
    pooled_hidden = []
    for step in range(traj.shape[0]):
        step_hidden = traj[step]
        pooled_hidden.append(
            (step_hidden * (~null_mask).unsqueeze(-1).float()).sum(dim=1)
            / (~null_mask).sum(dim=1, keepdim=True).clamp_min(1).float()
        )
    pooled_hidden = torch.stack(pooled_hidden, dim=1)

    element_margin = _top2_margin(element_logits, class_dim=-1)
    charge_margin = _top2_margin(charge_logits, class_dim=-1)
    aroma_conf = aroma_logits.abs()

    pred_smiles_blind = _decode_with_mask(
        element=batch["src_element"][0].detach().cpu() if direction_norm == "forward" else sample_out["element"][0].detach().cpu(),
        mask=None if direction_norm == "forward" else sample_out["export_padding_mask"][0].detach().cpu(),
        bond=sample_out["bond"][0].detach().cpu(),
        aroma=sample_out["aroma"][0].detach().cpu(),
        charge=sample_out["charge"][0].detach().cpu(),
        element_src=batch["src_element"][0].detach().cpu() if direction_norm == "forward" else batch["tgt_element"][0].detach().cpu(),
    )
    pred_smiles_src_support = _decode_with_mask(
        element=batch["src_element"][0].detach().cpu() if direction_norm == "forward" else sample_out["element"][0].detach().cpu(),
        mask=batch["src_mask"][0].detach().cpu() if direction_norm == "forward" else sample_out["export_padding_mask"][0].detach().cpu(),
        bond=sample_out["bond"][0].detach().cpu(),
        aroma=sample_out["aroma"][0].detach().cpu(),
        charge=sample_out["charge"][0].detach().cpu(),
        element_src=batch["src_element"][0].detach().cpu() if direction_norm == "forward" else batch["tgt_element"][0].detach().cpu(),
    )
    pred_smiles = pred_smiles_src_support if direction_norm == "forward" else _decode_smiles(sample_out)
    rxn_smiles = batch["rxn_smiles"][0]
    reactant_smiles, product_smiles = _split_reaction_smiles(rxn_smiles)
    gt_smiles = product_smiles if keys["gt_side"] == "product" else reactant_smiles
    correct = compare_reaction_prediction(
        pred_smiles,
        gt_smiles,
        direction=direction_norm,
        forward_policy="official",
    )

    delta_b = batch.get("delta_B")
    bond_labels = derive_bond_edit_labels(
        batch["src_bond"][0].detach().cpu(),
        batch["tgt_bond"][0].detach().cpu(),
        delta_b[0].detach().cpu() if isinstance(delta_b, torch.Tensor) else None,
    )

    return {
        "traj": traj.detach().cpu(),
        "pooled_hidden": pooled_hidden.detach().cpu(),
        "active_mask": (~null_mask).detach().cpu(),
        "decoder_padding_mask": decoder_padding_mask.detach().cpu(),
        "sample_out": {k: v.detach().cpu() for k, v in sample_out.items()},
        "pred_smiles": pred_smiles,
        "pred_smiles_blind": pred_smiles_blind,
        "pred_smiles_src_support": pred_smiles_src_support,
        "gt_smiles": gt_smiles,
        "correct": int(bool(correct)),
        "reaction_class": int(batch["rxn_type"][0].item()),
        "element_margin_mean": _masked_mean(element_margin[0], valid_mask[0]),
        "charge_margin_mean": _masked_mean(charge_margin[0], valid_mask[0]),
        "aroma_confidence_mean": _masked_mean(aroma_conf[0], valid_mask[0]),
        **bond_labels,
        "has_bond_edit": int((bond_labels["bond_edit_count"] or 0) > 0),
        "hidden_shape": tuple(int(x) for x in traj.shape),
    }


def summarize_raw_csv_dir(raw_dir: Path) -> Dict[str, Any]:
    csv_files = sorted(p.name for p in raw_dir.glob("*.csv"))
    sample_csv = raw_dir / "uspto_50k_all.csv"
    df = pd.read_csv(sample_csv, nrows=5)

    mapping_columns = [
        c for c in df.columns
        if c.startswith("rxnSmiles_") or c.endswith("_Mapping_Complete")
    ]
    rxn_fields = {
        "reaction_class": "rxn_Class" if "rxn_Class" in df.columns else None,
        "reactants_products_primary": "rxnSmiles_Mapping_NameRxn" if "rxnSmiles_Mapping_NameRxn" in df.columns else None,
        "reactants_products_indigotk": "rxnSmiles_Mapping_IndigoTK" if "rxnSmiles_Mapping_IndigoTK" in df.columns else None,
        "reactants_products_indigo_auto": "rxnSmiles_IndigoAutoMapperKNIME" if "rxnSmiles_IndigoAutoMapperKNIME" in df.columns else None,
    }
    atom_mapped_available = any(str(col).startswith("rxnSmiles_Mapping_") or "AutoMapper" in str(col) for col in df.columns)

    return {
        "raw_dir": str(raw_dir),
        "csv_files": csv_files,
        "columns": list(df.columns),
        "reaction_fields": rxn_fields,
        "mapping_columns": mapping_columns,
        "atom_mapped_available": bool(atom_mapped_available),
        "raw_split_names": ["class_bucket_1", "class_bucket_2", "class_bucket_3", "class_bucket_4", "class_bucket_5", "class_bucket_6", "class_bucket_7", "class_bucket_8", "class_bucket_9", "class_bucket_10", "all"],
        "note": "Raw 50k_2048 directory is organized by reaction class buckets, not train/val/test files.",
    }


def summarize_h5_splits(h5_root: Path) -> Dict[str, Any]:
    split_summary: Dict[str, Any] = {}
    for split in ("train", "val", "test"):
        path = h5_root / f"unirxnflow_50k_{split}.h5"
        with h5py.File(path, "r") as f:
            rxn_type = np.asarray(f["rxn_type"][...], dtype=np.int64)
            split_summary[split] = {
                "path": str(path),
                "num_samples": int(rxn_type.shape[0]),
                "keys": list(f.keys()),
                "class_counts": {str(int(k)): int(v) for k, v in zip(*np.unique(rxn_type, return_counts=True))},
            }
    return split_summary


def markdown_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    header_line = "| " + " | ".join(str(x) for x in headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
    return "\n".join([header_line, sep_line] + body)
