from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_H5_ROOT,
    DEFAULT_OUTPUT_ROOT,
    compute_direction_delta_z_batch,
    ensure_dir,
    json_dump,
    load_h5_dataset,
    load_model,
)
from analysis.readout.eval_parallel_vs_residual import _move_batch_to_device  # noqa: E402
from analysis.readout.paper_results_polish import bootstrap_values  # noqa: E402
from analysis.readout.selective_ablation import _extract_direction_state  # noqa: E402
from analysis.readout.target_encoder_oracle_audit import (  # noqa: E402
    _aggregate_metrics,
    _collect_sample_rows,
)


DEFAULT_PHASE1_ROOT = DEFAULT_OUTPUT_ROOT / "20260731_rebuttal_phase1"
VARIANT_ORDER = [
    "no_update",
    "parallel_only",
    "residual_only",
    "full",
    "target_encoder_oracle",
]
REPORT_METRICS = [
    "official_correct",
    "edit_pair_f1",
    "formed_f1",
    "center_atom_f1",
]
DECODER_MIXTURE = {
    "full": 0.5,
    "target_encoder_oracle": 1.0 / 6.0,
    "parallel_only": 1.0 / 6.0,
    "residual_only": 1.0 / 6.0,
}


def _set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _autocast(device: torch.device, enabled: bool):
    if bool(enabled) and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _limit_dataset(dataset, max_samples: int):
    if int(max_samples) <= 0:
        return dataset
    return Subset(dataset, list(range(min(int(max_samples), len(dataset)))))


def _loader(
    dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=bool(int(num_workers) > 0),
        generator=generator if shuffle else None,
    )


@torch.no_grad()
def _collect_geometry_payload(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, Any]:
    tensor_keys = [
        "s0",
        "s1",
        "z_target",
        "delta_z",
        "g",
        "delta_z_perp",
        "cosine_alignment",
        "aligned_progress",
        "delta_norm",
        "g_norm",
        "delta_perp_norm",
        "flow_positions",
    ]
    chunks: Dict[str, List[torch.Tensor]] = {key: [] for key in tensor_keys}
    sample_ids: List[int] = []
    sample_offset = 0
    for batch_cpu in loader:
        batch = _move_batch_to_device(batch_cpu, device)
        out = compute_direction_delta_z_batch(
            model,
            batch,
            direction="retro",
            s0_source="raw_anchor",
        )
        batch_size = int(out["s0"].shape[0])
        sample_ids.extend(range(sample_offset, sample_offset + batch_size))
        sample_offset += batch_size
        for key in tensor_keys:
            chunks[key].append(out[key])
    if not sample_ids:
        raise RuntimeError("Geometry loader produced no samples.")
    return {
        "direction": "retro",
        "sample_id": torch.tensor(sample_ids, dtype=torch.long),
        "s0_source": "raw_anchor",
        **{key: torch.cat(chunks[key], dim=0) for key in tensor_keys},
    }


def _state_endpoints(state: Mapping[str, Any]) -> Dict[str, torch.Tensor]:
    return {
        "full": state["s1_bld"],
        "target_encoder_oracle": state["target_bld"],
        "parallel_only": state["s0_bld"] + state["delta_parallel_bld"],
        "residual_only": state["s0_bld"] + state["delta_perp_bld"],
    }


def _save_model_checkpoint(
    *,
    model: torch.nn.Module,
    cfg: Dict[str, Any],
    source_checkpoint: Path,
    output_path: Path,
    source_epoch: int,
    continuation_epoch: int,
    recipe: Dict[str, Any],
) -> None:
    ensure_dir(output_path.parent)
    payload = {
        "model_state": model.state_dict(),
        "config": cfg,
        "epoch": int(source_epoch + continuation_epoch),
        "phase1_recipe": recipe,
        "source_checkpoint": str(source_checkpoint.resolve()),
        "source_checkpoint_sha256": _sha256(source_checkpoint),
    }
    torch.save(payload, output_path)


@torch.no_grad()
def _evaluate_joint_losses(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    amp_enabled: bool,
    max_batches: int,
) -> Dict[str, float]:
    model.eval()
    keys = ["loss", "flow_loss", "pred_loss", "bond_loss", "element_loss", "aroma_loss", "charge_loss"]
    totals = {key: 0.0 for key in keys}
    total_samples = 0
    for batch_idx, batch_cpu in enumerate(loader):
        if int(max_batches) > 0 and batch_idx >= int(max_batches):
            break
        batch = _move_batch_to_device(batch_cpu, device)
        batch_n = int(batch["src_element"].shape[0])
        with _autocast(device, amp_enabled):
            retro = model(batch, direction="retro")
            forward = model(batch, direction="forward")
        for key in keys:
            value = 0.5 * (retro[key] + forward[key])
            totals[key] += float(value.detach().float().item()) * batch_n
        total_samples += batch_n
    if total_samples <= 0:
        raise RuntimeError("Validation loader produced no samples.")
    return {
        **{key: totals[key] / total_samples for key in keys},
        "num_samples": int(total_samples),
    }


def _train_alignment(args: argparse.Namespace) -> None:
    output_dir = ensure_dir(args.output_dir)
    checkpoint_path = args.checkpoint.resolve()
    device = torch.device(args.device)
    _set_seed(args.seed)

    checkpoint_payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source_epoch = int(checkpoint_payload.get("epoch", -1))
    model, source_cfg = load_model(checkpoint_path, device)
    cfg = copy.deepcopy(source_cfg)
    cfg.setdefault("model", {})["flow_weight"] = float(args.lambda_align)
    cfg.setdefault("experiment", {})["name"] = f"phase1_lambda_{args.lambda_align:g}_continuation"
    cfg["experiment"]["wandb"] = False
    model.flow_weight = float(args.lambda_align)

    train_dataset = _limit_dataset(load_h5_dataset("train", args.h5_root), args.max_train_samples)
    val_dataset = _limit_dataset(load_h5_dataset("val", args.h5_root), args.max_val_samples)
    train_loader = _loader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    val_loader = _loader(
        val_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )
    recipe = {
        "kind": "lambda_alignment_continuation",
        "source_checkpoint": str(checkpoint_path),
        "source_epoch": source_epoch,
        "lambda_align_source": float(source_cfg["model"].get("flow_weight", 0.1)),
        "lambda_align_target": float(args.lambda_align),
        "all_model_parameters_trainable": True,
        "optimizer": "AdamW",
        "learning_rate": float(args.learning_rate),
        "weight_decay": float(args.weight_decay),
        "batch_size": int(args.batch_size),
        "amp": "bf16" if args.amp_enabled else "disabled",
        "grad_clip_norm": float(args.grad_clip_norm),
        "max_epochs": int(args.max_epochs),
        "min_epochs": int(args.min_epochs),
        "validation_interval_epochs": int(args.eval_every),
        "early_stopping_patience_checks": int(args.patience),
        "early_stopping_metric": "validation mean 0.5*(retro+forward) [pred_loss + lambda_align*flow_loss]",
        "seed": int(args.seed),
        "train_samples": int(len(train_dataset)),
        "val_samples": int(len(val_dataset)),
        "continuation_note": "Fresh optimizer; all model parameters continue from the audited lambda=0.1 checkpoint.",
    }
    json_dump(recipe, output_dir / "recipe.json")

    baseline_val = _evaluate_joint_losses(
        model,
        val_loader,
        device,
        amp_enabled=args.amp_enabled,
        max_batches=args.max_val_batches,
    )
    history: List[Dict[str, Any]] = [
        {
            "continuation_epoch": 0,
            "train_loss": math.nan,
            **{f"val_{key}": value for key, value in baseline_val.items()},
            "elapsed_seconds": 0.0,
            "is_best_post_continuation": False,
        }
    ]

    best_val = math.inf
    best_epoch = 0
    checks_without_improvement = 0
    best_path = output_dir / f"lambda_{args.lambda_align:g}_best.pt"
    started = time.monotonic()

    for continuation_epoch in range(1, int(args.max_epochs) + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss_sum = 0.0
        train_samples = 0
        for batch_idx, batch_cpu in enumerate(train_loader):
            if int(args.max_train_batches) > 0 and batch_idx >= int(args.max_train_batches):
                break
            batch = _move_batch_to_device(batch_cpu, device)
            batch_n = int(batch["src_element"].shape[0])
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, args.amp_enabled):
                outputs = model(
                    batch,
                    joint=True,
                    forward_ratio=0.5,
                    retro_ratio=0.5,
                    lambda_forward=1.0,
                    lambda_retro=1.0,
                    lambda_cycle=0.0,
                )
                loss = outputs["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite alignment continuation loss at epoch={continuation_epoch}, batch={batch_idx}."
                )
            loss.backward()
            if float(args.grad_clip_norm) > 0:
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=float(args.grad_clip_norm))
            optimizer.step()
            train_loss_sum += float(loss.detach().float().item()) * batch_n
            train_samples += batch_n

        should_validate = (
            continuation_epoch == 1
            or continuation_epoch % int(args.eval_every) == 0
            or continuation_epoch == int(args.max_epochs)
        )
        if not should_validate:
            continue

        val = _evaluate_joint_losses(
            model,
            val_loader,
            device,
            amp_enabled=args.amp_enabled,
            max_batches=args.max_val_batches,
        )
        val_loss = float(val["loss"])
        improved = val_loss < (best_val - float(args.min_delta))
        if improved:
            best_val = val_loss
            best_epoch = continuation_epoch
            checks_without_improvement = 0
            _save_model_checkpoint(
                model=model,
                cfg=cfg,
                source_checkpoint=checkpoint_path,
                output_path=best_path,
                source_epoch=source_epoch,
                continuation_epoch=continuation_epoch,
                recipe={**recipe, "selected_continuation_epoch": int(continuation_epoch)},
            )
        else:
            checks_without_improvement += 1

        history.append(
            {
                "continuation_epoch": int(continuation_epoch),
                "train_loss": train_loss_sum / max(train_samples, 1),
                **{f"val_{key}": value for key, value in val.items()},
                "elapsed_seconds": time.monotonic() - started,
                "is_best_post_continuation": bool(improved),
            }
        )
        pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
        print(
            json.dumps(
                {
                    "continuation_epoch": continuation_epoch,
                    "train_loss": train_loss_sum / max(train_samples, 1),
                    "val_loss": val_loss,
                    "val_flow_loss": val["flow_loss"],
                    "val_pred_loss": val["pred_loss"],
                    "best_epoch": best_epoch,
                    "checks_without_improvement": checks_without_improvement,
                },
                sort_keys=True,
            ),
            flush=True,
        )

        if (
            continuation_epoch >= int(args.min_epochs)
            and checks_without_improvement >= int(args.patience)
        ):
            break

    if best_epoch <= 0 or not best_path.exists():
        raise RuntimeError("Alignment continuation did not produce a post-continuation checkpoint.")
    summary = {
        **recipe,
        "best_checkpoint": str(best_path.resolve()),
        "best_checkpoint_sha256": _sha256(best_path),
        "selected_continuation_epoch": int(best_epoch),
        "selected_validation_loss": float(best_val),
        "baseline_validation": baseline_val,
        "elapsed_seconds": time.monotonic() - started,
    }
    json_dump(summary, output_dir / "training_summary.json")
    print(f"Saved lambda continuation checkpoint to {best_path}")


def _decoder_trainable_name(name: str) -> bool:
    return (
        name.startswith("backbone.M_decoder.")
        or name.startswith("delta_fuser.")
        or name == "decoder_direction_basis"
    )


def _configure_decoder_only(model: torch.nn.Module) -> List[str]:
    names: List[str] = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad = _decoder_trainable_name(name)
        if parameter.requires_grad:
            names.append(name)
    if not names:
        raise RuntimeError("No decoder parameters were selected for fine-tuning.")
    unexpected = [name for name, parameter in model.named_parameters() if parameter.requires_grad and not _decoder_trainable_name(name)]
    if unexpected:
        raise RuntimeError(f"Non-decoder parameters left trainable: {unexpected}")
    return names


def _decoder_modules_train(model: torch.nn.Module) -> None:
    model.eval()
    model.delta_fuser.train()
    model.backbone.M_decoder.train()


def _decoder_loss_for_endpoint(
    state: Mapping[str, Any],
    batch: Mapping[str, Any],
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
    null_mask = state["decoder_padding_mask"]
    z_decode = z_decode.masked_fill(null_mask.transpose(0, 1).unsqueeze(-1), 0.0)
    z_decode = base._inject_decoder_direction(z_decode, state["dir_id"])
    z_decode = base._inject_decoder_rxn_class(z_decode, state["rxn_class_ids"])

    encoder_output = base._run_decoder_transformer(
        z_decode,
        null_mask,
        rxn_class_ids=state["rxn_class_ids"],
        rxn_class_debug=None,
    )
    dec = base.backbone.M_decoder
    ce_none = nn.CrossEntropyLoss(reduction="none")
    bce_none = nn.BCEWithLogitsLoss(reduction="none")

    anchor_mask_bool = batch["tgt_mask"].bool()
    target_mask_bool = batch["src_mask"].bool()
    masks = base._build_window_masks(anchor_mask_bool)
    active_mask = masks["active_mask"]
    core_mask = masks["core_mask"]
    dummy_mask = masks["dummy_mask"]

    if base.pretrain_bond_tgt_mask_mode in {"nplus20_all", "all_nplus20", "full_nplus20"}:
        bond_tgt_mask = null_mask
    else:
        bond_tgt_mask = null_mask | target_mask_bool
    bond_result = dec.bond_decoder(
        encoder_output,
        batch["tgt_bond"],
        null_mask,
        batch["src_bond"],
        bond_tgt_mask,
        core_mask=core_mask,
        dummy_mask=dummy_mask,
        return_partition_losses=True,
    )
    raw_bond_loss = bond_result["bond_loss"].mean()
    bond_loss_cc = bond_result.get("bond_loss_cc", torch.zeros_like(raw_bond_loss)).mean()
    bond_loss_cd = bond_result.get("bond_loss_cd", torch.zeros_like(raw_bond_loss)).mean()
    bond_loss_dd = bond_result.get("bond_loss_dd", torch.zeros_like(raw_bond_loss)).mean()
    bond_loss_dd_pos = bond_result.get("bond_loss_dd_pos", torch.zeros_like(raw_bond_loss)).mean()
    if {"bond_loss_cc", "bond_loss_cd", "bond_loss_dd"}.issubset(bond_result.keys()):
        bond_loss = (
            float(base.pretrain_bond_cc_weight) * bond_loss_cc
            + float(base.pretrain_bond_cd_weight) * bond_loss_cd
            + float(base.pretrain_bond_dd_weight)
            * (
                bond_loss_dd
                + (float(base.pretrain_bond_dd_positive_weight) - 1.0) * bond_loss_dd_pos
            )
        )
    else:
        bond_loss = raw_bond_loss

    active_w = active_mask.float()
    active_denom = active_w.sum().clamp_min(1.0)
    enc_bdl = encoder_output.permute(1, 2, 0)

    charge_logit = dec.charge_head(enc_bdl)
    charge_nll = ce_none(charge_logit, batch["src_charge"].long() + 6)
    charge_loss = (charge_nll * active_w).sum() / active_denom

    aroma_logit = dec.aroma_head(enc_bdl).squeeze(1)
    target_aroma = batch["src_aroma"]
    target_aroma = target_aroma.float() if target_aroma.dtype == torch.bool else target_aroma.bool().float()
    aroma_loss = (bce_none(aroma_logit, target_aroma) * active_w).sum() / active_denom

    element_logit = dec.element_head(encoder_output).permute(1, 2, 0)
    element_nll = ce_none(element_logit, batch["src_element"].long())
    element_loss = base._dummy_element_loss(element_nll, batch["src_element"].long(), dummy_mask)

    pred_loss = bond_loss + charge_loss + aroma_loss + element_loss
    return {
        "loss": pred_loss,
        "bond_loss": bond_loss,
        "element_loss": element_loss,
        "aroma_loss": aroma_loss,
        "charge_loss": charge_loss,
    }


@torch.no_grad()
def _evaluate_decoder_mixture_loss(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    amp_enabled: bool,
    max_batches: int,
) -> Dict[str, float]:
    model.eval()
    weighted_loss = 0.0
    variant_totals = {variant: 0.0 for variant in DECODER_MIXTURE}
    total_samples = 0
    for batch_idx, batch_cpu in enumerate(loader):
        if int(max_batches) > 0 and batch_idx >= int(max_batches):
            break
        batch = _move_batch_to_device(batch_cpu, device)
        batch_n = int(batch["src_element"].shape[0])
        state = _extract_direction_state(model, batch, direction="retro", s0_source="raw_anchor")
        endpoints = _state_endpoints(state)
        batch_weighted = 0.0
        for variant, weight in DECODER_MIXTURE.items():
            with _autocast(device, amp_enabled):
                loss = _decoder_loss_for_endpoint(state, batch, endpoints[variant])["loss"]
            scalar = float(loss.detach().float().item())
            variant_totals[variant] += scalar * batch_n
            batch_weighted += float(weight) * scalar
        weighted_loss += batch_weighted * batch_n
        total_samples += batch_n
    if total_samples <= 0:
        raise RuntimeError("Decoder validation loader produced no samples.")
    return {
        "mixture_loss": weighted_loss / total_samples,
        **{f"{variant}_loss": total / total_samples for variant, total in variant_totals.items()},
        "num_samples": int(total_samples),
    }


def _finetune_decoder(args: argparse.Namespace) -> None:
    output_dir = ensure_dir(args.output_dir)
    checkpoint_path = args.checkpoint.resolve()
    device = torch.device(args.device)
    _set_seed(args.seed)

    checkpoint_payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source_epoch = int(checkpoint_payload.get("epoch", -1))
    model, source_cfg = load_model(checkpoint_path, device)
    cfg = copy.deepcopy(source_cfg)
    trainable_names = _configure_decoder_only(model)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )

    train_dataset = _limit_dataset(load_h5_dataset("train", args.h5_root), args.max_train_samples)
    val_dataset = _limit_dataset(load_h5_dataset("val", args.h5_root), args.max_val_samples)
    train_loader = _loader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    val_loader = _loader(
        val_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    recipe = {
        "kind": "decoder_only_ood_displacement_finetune",
        "source_checkpoint": str(checkpoint_path),
        "source_epoch": source_epoch,
        "direction": "retro",
        "trainable_parameter_names": trainable_names,
        "trainable_parameter_count": int(sum(parameter.numel() for parameter in trainable_parameters)),
        "frozen_parameter_count": int(sum(parameter.numel() for parameter in model.parameters() if not parameter.requires_grad)),
        "mixture_weights": DECODER_MIXTURE,
        "optimizer": "AdamW",
        "learning_rate": float(args.learning_rate),
        "weight_decay": float(args.weight_decay),
        "batch_size": int(args.batch_size),
        "amp": "bf16" if args.amp_enabled else "disabled",
        "grad_clip_norm": float(args.grad_clip_norm),
        "max_epochs": int(args.max_epochs),
        "stopping_criterion": "lowest full validation mixture loss over the preregistered epoch budget",
        "seed": int(args.seed),
        "train_samples": int(len(train_dataset)),
        "val_samples": int(len(val_dataset)),
    }
    json_dump(recipe, output_dir / "recipe.json")

    baseline_val = _evaluate_decoder_mixture_loss(
        model,
        val_loader,
        device,
        amp_enabled=args.amp_enabled,
        max_batches=args.max_val_batches,
    )
    history: List[Dict[str, Any]] = [
        {
            "epoch": 0,
            "train_mixture_loss": math.nan,
            **{f"val_{key}": value for key, value in baseline_val.items()},
            "is_best": False,
        }
    ]
    best_val = math.inf
    best_epoch = 0
    best_path = output_dir / "decoder_finetuned_best.pt"
    started = time.monotonic()

    for epoch in range(1, int(args.max_epochs) + 1):
        _decoder_modules_train(model)
        train_weighted = 0.0
        train_variant_totals = {variant: 0.0 for variant in DECODER_MIXTURE}
        train_samples = 0
        for batch_idx, batch_cpu in enumerate(train_loader):
            if int(args.max_train_batches) > 0 and batch_idx >= int(args.max_train_batches):
                break
            batch = _move_batch_to_device(batch_cpu, device)
            batch_n = int(batch["src_element"].shape[0])
            state = _extract_direction_state(model, batch, direction="retro", s0_source="raw_anchor")
            endpoints = _state_endpoints(state)

            optimizer.zero_grad(set_to_none=True)
            batch_weighted = 0.0
            for variant, weight in DECODER_MIXTURE.items():
                with _autocast(device, args.amp_enabled):
                    loss = _decoder_loss_for_endpoint(state, batch, endpoints[variant])["loss"]
                    weighted = float(weight) * loss
                if not torch.isfinite(weighted):
                    raise FloatingPointError(
                        f"Non-finite decoder FT loss at epoch={epoch}, batch={batch_idx}, variant={variant}."
                    )
                weighted.backward()
                scalar = float(loss.detach().float().item())
                batch_weighted += float(weight) * scalar
                train_variant_totals[variant] += scalar * batch_n
            if float(args.grad_clip_norm) > 0:
                torch.nn.utils.clip_grad_norm_(
                    trainable_parameters,
                    max_norm=float(args.grad_clip_norm),
                )
            optimizer.step()
            train_weighted += batch_weighted * batch_n
            train_samples += batch_n

        val = _evaluate_decoder_mixture_loss(
            model,
            val_loader,
            device,
            amp_enabled=args.amp_enabled,
            max_batches=args.max_val_batches,
        )
        improved = float(val["mixture_loss"]) < best_val
        if improved:
            best_val = float(val["mixture_loss"])
            best_epoch = epoch
            _save_model_checkpoint(
                model=model,
                cfg=cfg,
                source_checkpoint=checkpoint_path,
                output_path=best_path,
                source_epoch=source_epoch,
                continuation_epoch=epoch,
                recipe={**recipe, "selected_epoch": int(epoch)},
            )
        row = {
            "epoch": int(epoch),
            "train_mixture_loss": train_weighted / max(train_samples, 1),
            **{
                f"train_{variant}_loss": total / max(train_samples, 1)
                for variant, total in train_variant_totals.items()
            },
            **{f"val_{key}": value for key, value in val.items()},
            "is_best": bool(improved),
            "elapsed_seconds": time.monotonic() - started,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
        print(json.dumps(row, sort_keys=True), flush=True)

    if best_epoch <= 0 or not best_path.exists():
        raise RuntimeError("Decoder fine-tuning did not produce a checkpoint.")
    summary = {
        **recipe,
        "best_checkpoint": str(best_path.resolve()),
        "best_checkpoint_sha256": _sha256(best_path),
        "selected_epoch": int(best_epoch),
        "selected_validation_mixture_loss": float(best_val),
        "baseline_validation": baseline_val,
        "elapsed_seconds": time.monotonic() - started,
    }
    json_dump(summary, output_dir / "training_summary.json")
    print(f"Saved decoder-only checkpoint to {best_path}")


def _bootstrap_evaluation(
    sample_df: pd.DataFrame,
    geometry_df: pd.DataFrame,
    *,
    reps: int,
    seed: int,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    rng = np.random.default_rng(int(seed))
    retro = sample_df[sample_df["direction"].eq("retro")].copy()

    for variant in VARIANT_ORDER:
        sub = retro[retro["variant"].eq(variant)]
        per_sample = sub.groupby("sample_id", as_index=False)[REPORT_METRICS].mean(numeric_only=True)
        for metric in REPORT_METRICS:
            stats = bootstrap_values(per_sample[metric].to_numpy(dtype=float), rng, int(reps))
            rows.append(
                {
                    "quantity_type": "decode_metric",
                    "variant": variant,
                    "metric": metric,
                    "aggregation": "sample-level mean bootstrap",
                    **stats,
                }
            )

    top1 = retro.pivot_table(
        index="sample_id",
        columns="variant",
        values="official_correct",
        aggfunc="first",
    )
    paired_gap = (
        top1["residual_only"].to_numpy(dtype=float)
        - top1["parallel_only"].to_numpy(dtype=float)
    )
    rows.append(
        {
            "quantity_type": "paired_gap",
            "variant": "residual_only_minus_parallel_only",
            "metric": "official_correct",
            "aggregation": "paired sample-level difference bootstrap",
            **bootstrap_values(paired_gap, rng, int(reps)),
        }
    )

    for metric in ("cosine_alignment", "delta_perp_fraction"):
        rows.append(
            {
                "quantity_type": "geometry",
                "variant": "",
                "metric": metric,
                "aggregation": "sample-level mean bootstrap",
                **bootstrap_values(
                    geometry_df[metric].to_numpy(dtype=float),
                    rng,
                    int(reps),
                ),
            }
        )
    return pd.DataFrame(rows)


def _evaluate_checkpoint(args: argparse.Namespace) -> None:
    output_dir = ensure_dir(args.output_dir)
    checkpoint_path = args.checkpoint.resolve()
    device = torch.device(args.device)
    _set_seed(args.seed)

    model, cfg = load_model(checkpoint_path, device)
    dataset = _limit_dataset(load_h5_dataset("test", args.h5_root), args.max_samples)
    sample_df = _collect_sample_rows(
        model=model,
        dataset=dataset,
        device=device,
        batch_size=int(args.batch_size),
        directions=("retro",),
        s0_source="raw_anchor",
    )
    sample_df.to_csv(output_dir / "sample_metrics.csv", index=False)
    aggregate_df = _aggregate_metrics(sample_df)
    aggregate_df.to_csv(output_dir / "aggregate_metrics.csv", index=False)

    geometry_loader = _loader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    payload = _collect_geometry_payload(model, geometry_loader, device)
    delta_norm = payload["delta_norm"].numpy()
    geometry_df = pd.DataFrame(
        {
            "sample_id": payload["sample_id"].numpy().astype(int),
            "cosine_alignment": payload["cosine_alignment"].numpy(),
            "delta_norm": delta_norm,
            "delta_perp_norm": payload["delta_perp_norm"].numpy(),
            "delta_perp_fraction": payload["delta_perp_norm"].numpy()
            / np.clip(delta_norm, 1e-8, None),
        }
    )
    geometry_df.to_csv(output_dir / "geometry_sample_metrics.csv", index=False)

    ci_df = _bootstrap_evaluation(
        sample_df,
        geometry_df,
        reps=args.bootstrap_reps,
        seed=args.seed,
    )
    ci_df.to_csv(output_dir / "bootstrap_ci.csv", index=False)
    summary = {
        "label": str(args.label),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "lambda_align": float(cfg.get("model", {}).get("flow_weight", math.nan)),
        "split": "test",
        "direction": "retro",
        "num_samples": int(geometry_df.shape[0]),
        "s0_source": "raw_anchor",
        "bootstrap_reps": int(args.bootstrap_reps),
        "bootstrap_seed": int(args.seed),
        "aggregate_metrics": aggregate_df.to_dict(orient="records"),
        "bootstrap_ci": ci_df.to_dict(orient="records"),
    }
    json_dump(summary, output_dir / "evaluation_summary.json")
    print(f"Saved Phase-1 checkpoint evaluation to {output_dir}")


def _add_shared_data_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase-1 rebuttal experiments: alignment continuation, decoder FT, and frozen evaluation."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    align = subparsers.add_parser("train-align", help="Continue the audited model at a new alignment weight.")
    _add_shared_data_args(align)
    align.add_argument("--output-dir", type=Path, default=DEFAULT_PHASE1_ROOT / "exp_a" / "lambda_1")
    align.add_argument("--lambda-align", type=float, default=1.0)
    align.add_argument("--learning-rate", type=float, default=3e-5)
    align.add_argument("--weight-decay", type=float, default=1e-4)
    align.add_argument("--batch-size", type=int, default=256)
    align.add_argument("--eval-batch-size", type=int, default=128)
    align.add_argument("--max-epochs", type=int, default=60)
    align.add_argument("--min-epochs", type=int, default=20)
    align.add_argument("--eval-every", type=int, default=5)
    align.add_argument("--patience", type=int, default=4)
    align.add_argument("--min-delta", type=float, default=1e-5)
    align.add_argument("--grad-clip-norm", type=float, default=1.0)
    align.add_argument("--amp-enabled", action=argparse.BooleanOptionalAction, default=True)
    align.add_argument("--max-train-samples", type=int, default=0)
    align.add_argument("--max-val-samples", type=int, default=0)
    align.add_argument("--max-train-batches", type=int, default=0)
    align.add_argument("--max-val-batches", type=int, default=0)
    align.set_defaults(func=_train_alignment)

    decoder = subparsers.add_parser("finetune-decoder", help="Fine-tune only ffuse and decoder heads.")
    _add_shared_data_args(decoder)
    decoder.add_argument("--output-dir", type=Path, default=DEFAULT_PHASE1_ROOT / "exp_b" / "decoder_ft")
    decoder.add_argument("--learning-rate", type=float, default=1e-5)
    decoder.add_argument("--weight-decay", type=float, default=1e-4)
    decoder.add_argument("--batch-size", type=int, default=64)
    decoder.add_argument("--eval-batch-size", type=int, default=128)
    decoder.add_argument("--max-epochs", type=int, default=3)
    decoder.add_argument("--grad-clip-norm", type=float, default=1.0)
    decoder.add_argument("--amp-enabled", action=argparse.BooleanOptionalAction, default=True)
    decoder.add_argument("--max-train-samples", type=int, default=0)
    decoder.add_argument("--max-val-samples", type=int, default=0)
    decoder.add_argument("--max-train-batches", type=int, default=0)
    decoder.add_argument("--max-val-batches", type=int, default=0)
    decoder.set_defaults(func=_finetune_decoder)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate Table-4 states and Table-3 geometry.")
    _add_shared_data_args(evaluate)
    evaluate.add_argument("--output-dir", type=Path, required=True)
    evaluate.add_argument("--label", type=str, required=True)
    evaluate.add_argument("--batch-size", type=int, default=128)
    evaluate.add_argument("--max-samples", type=int, default=0)
    evaluate.add_argument("--bootstrap-reps", type=int, default=1000)
    evaluate.set_defaults(func=_evaluate_checkpoint)

    return parser


def main() -> None:
    args = _build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
