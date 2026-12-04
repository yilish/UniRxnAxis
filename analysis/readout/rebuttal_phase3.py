from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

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
    ensure_dir,
    json_dump,
    load_h5_dataset,
    load_model,
)
from analysis.readout.eval_parallel_vs_residual import (  # noqa: E402
    _eval_sample,
    _move_batch_to_device,
)
from analysis.readout.intermediate_state_decode import _single_sample_batch  # noqa: E402
from analysis.readout.paper_results_polish import bootstrap_values  # noqa: E402
from analysis.readout.rebuttal_phase1 import (  # noqa: E402
    DECODER_MIXTURE,
    _autocast,
    _configure_decoder_only,
    _decoder_loss_for_endpoint,
    _decoder_modules_train,
    _state_endpoints,
)
from analysis.readout.rebuttal_phase2 import _check_reproduction_gate  # noqa: E402
from analysis.readout.selective_ablation import (  # noqa: E402
    _decode_endpoint_state,
    _extract_direction_state,
)


DEFAULT_OUTPUT_DIR = DEFAULT_OUTPUT_ROOT / "20260731_rebuttal_phase3"
DEFAULT_PRE_EVAL_DIR = (
    DEFAULT_OUTPUT_ROOT
    / "20260731_rebuttal_phase1"
    / "exp_a"
    / "lambda_0.1"
    / "eval"
)
STATE_ORDER = (
    "no_update",
    "parallel_only",
    "residual_only",
    "full",
    "target_encoder_oracle",
)
REPORT_METRICS = (
    "official_correct",
    "edit_pair_f1",
    "formed_f1",
    "center_atom_f1",
)


def _set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(str(tuple(value.shape)).encode("ascii"))
    digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _parameter_hashes(
    model: torch.nn.Module,
    *,
    trainable: bool,
) -> Dict[str, str]:
    return {
        name: _tensor_sha256(parameter)
        for name, parameter in model.named_parameters()
        if bool(parameter.requires_grad) is bool(trainable)
    }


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


def _save_checkpoint(
    *,
    model: torch.nn.Module,
    cfg: Dict[str, Any],
    source_checkpoint: Path,
    source_epoch: int,
    ft_epoch: int,
    output_path: Path,
    recipe: Dict[str, Any],
) -> None:
    payload = {
        "model_state": model.state_dict(),
        "config": cfg,
        "epoch": int(source_epoch + ft_epoch),
        "phase3_recipe": {**recipe, "selected_epoch": int(ft_epoch)},
        "source_checkpoint": str(source_checkpoint.resolve()),
        "source_checkpoint_sha256": _sha256(source_checkpoint),
    }
    torch.save(payload, output_path)


def _frozen_group_samples(model: torch.nn.Module) -> Dict[str, str]:
    prefixes = {
        "encoder": ("backbone.M_encoder.",),
        "urf": ("urf_shared.", "urf_per_step.", "flow_scale"),
        "adapter": ("forward_adapter.", "retro_adapter."),
    }
    parameters = dict(model.named_parameters())
    samples: Dict[str, str] = {}
    for group, group_prefixes in prefixes.items():
        names = [
            name
            for name in parameters
            if any(name.startswith(prefix) for prefix in group_prefixes)
            and not parameters[name].requires_grad
        ]
        if not names:
            raise RuntimeError(f"Could not sample a frozen {group} parameter.")
        samples[group] = sorted(names)[0]
    return samples


@torch.no_grad()
def _monitor_train_decode(
    *,
    model: torch.nn.Module,
    dataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> Dict[str, float]:
    model.eval()
    loader = _loader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        seed=seed,
    )
    correct = {"full": 0, "target_encoder_oracle": 0}
    total = 0
    for batch_idx, batch_cpu_raw in enumerate(loader):
        batch_cpu = {
            key: (value.detach().cpu() if isinstance(value, torch.Tensor) else value)
            for key, value in batch_cpu_raw.items()
        }
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(
            model,
            batch,
            direction="retro",
            s0_source="raw_anchor",
        )
        decoded = {
            "full": _decode_endpoint_state(state, state["s1_bld"]),
            "target_encoder_oracle": _decode_endpoint_state(
                state,
                state["target_bld"],
            ),
        }
        batch_n = int(batch_cpu["rxn_type"].shape[0])
        for sample_idx in range(batch_n):
            single_batch = _single_sample_batch(batch_cpu, sample_idx)
            for variant, output in decoded.items():
                single_out = {
                    key: value[sample_idx : sample_idx + 1]
                    for key, value in output.items()
                }
                row = _eval_sample(
                    batch_cpu=single_batch,
                    sample_out=single_out,
                    direction="retro",
                )
                correct[variant] += int(row["official_correct"])
        total += batch_n
        if batch_idx == 0 or (batch_idx + 1) % 100 == 0:
            print(
                f"train-monitor batches={batch_idx + 1}/{len(loader)} samples={total}",
                flush=True,
            )
    if total != len(dataset):
        raise RuntimeError(
            f"Train monitor saw {total} samples, expected {len(dataset)}."
        )
    return {
        "num_samples": int(total),
        "s1_top1": float(correct["full"] / total),
        "z_target_top1": float(correct["target_encoder_oracle"] / total),
    }


def _check_frozen_gradients(model: torch.nn.Module) -> None:
    offenders = [
        name
        for name, parameter in model.named_parameters()
        if not parameter.requires_grad and parameter.grad is not None
    ]
    if offenders:
        raise RuntimeError(
            f"Frozen parameters received gradients: {offenders[:10]}"
        )


def _train(args: argparse.Namespace) -> None:
    output_dir = ensure_dir(args.output_dir)
    checkpoint = args.checkpoint.resolve()
    device = torch.device(args.device)
    _set_seed(args.seed)

    checkpoint_sha256 = _sha256(checkpoint)
    reproduction_gate = _check_reproduction_gate(
        checkpoint_sha256=checkpoint_sha256,
        gate_path=args.reproduction_gate.resolve(),
        require_full_split=True,
    )
    json_dump(reproduction_gate, output_dir / "reproduction_gate.json")
    print("Phase-3 reproduction gate: PASS", flush=True)

    checkpoint_payload = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    source_epoch = int(checkpoint_payload.get("epoch", -1))
    model, source_cfg = load_model(checkpoint, device)
    cfg = copy.deepcopy(source_cfg)
    trainable_names = _configure_decoder_only(model)
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    frozen_parameters = [
        parameter for parameter in model.parameters() if not parameter.requires_grad
    ]
    if not trainable_parameters or not frozen_parameters:
        raise RuntimeError("Decoder/frozen parameter partition is empty.")

    frozen_before = _parameter_hashes(model, trainable=False)
    trainable_before = _parameter_hashes(model, trainable=True)
    frozen_samples = _frozen_group_samples(model)
    frozen_sample_before = {
        group: frozen_before[name] for group, name in frozen_samples.items()
    }
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )

    train_dataset = _limit_dataset(
        load_h5_dataset("train", args.h5_root),
        args.max_train_samples,
    )
    monitor_dataset = train_dataset
    if int(args.monitor_max_samples) > 0:
        monitor_dataset = _limit_dataset(
            train_dataset,
            args.monitor_max_samples,
        )
    train_loader = _loader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    recipe = {
        "kind": "phase3_decoder_only_ood_displacement_finetune",
        "source_checkpoint": str(checkpoint),
        "source_checkpoint_sha256": checkpoint_sha256,
        "source_epoch": int(source_epoch),
        "train_split": "USPTO-50K train only",
        "test_split_used_during_training": False,
        "direction": "retro",
        "trainable_parameter_names": trainable_names,
        "trainable_parameter_tensors": int(len(trainable_names)),
        "trainable_parameter_elements": int(
            sum(parameter.numel() for parameter in trainable_parameters)
        ),
        "frozen_parameter_tensors": int(len(frozen_before)),
        "frozen_parameter_elements": int(
            sum(parameter.numel() for parameter in frozen_parameters)
        ),
        "mixture_weights": {
            key: float(value) for key, value in DECODER_MIXTURE.items()
        },
        "mixture_displacements": {
            "full": "S1-S0 (realized displacement)",
            "target_encoder_oracle": "z_target-S0",
            "parallel_only": "projection of S1-S0 onto z_target-S0",
            "residual_only": "orthogonal residual of S1-S0",
        },
        "decode_target": "same ground-truth retro target graph for all mixture members",
        "optimizer": "AdamW",
        "learning_rate": float(args.learning_rate),
        "weight_decay": float(args.weight_decay),
        "batch_size": int(args.batch_size),
        "amp": "bf16" if args.amp_enabled else "disabled",
        "grad_clip_norm": float(args.grad_clip_norm),
        "max_epochs": int(args.max_epochs),
        "min_epochs": int(args.min_epochs),
        "train_s1_absolute_tolerance": float(args.s1_train_tolerance),
        "z_target_plateau_min_delta": float(args.plateau_min_delta),
        "z_target_plateau_patience": int(args.plateau_patience),
        "selection": (
            "Highest full-train z_target top-1 among epochs whose train S1 top-1 "
            "is no more than the fixed tolerance below the pre-FT train S1 top-1; "
            "ties use lower train mixture loss."
        ),
        "early_stop": (
            "Stop if train S1 exceeds the allowed degradation, or after the fixed "
            "z_target plateau patience once min_epochs is reached."
        ),
        "seed": int(args.seed),
        "train_samples": int(len(train_dataset)),
        "train_monitor_samples": int(len(monitor_dataset)),
        "monitor_split": "train",
        "reproduction_gate_source": str(args.reproduction_gate.resolve()),
        "frozen_sample_parameter_names": frozen_samples,
    }
    json_dump(recipe, output_dir / "recipe.json")

    baseline_monitor = _monitor_train_decode(
        model=model,
        dataset=monitor_dataset,
        device=device,
        batch_size=args.monitor_batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    s1_floor = (
        float(baseline_monitor["s1_top1"])
        - float(args.s1_train_tolerance)
    )
    history: List[Dict[str, Any]] = [
        {
            "epoch": 0,
            "train_mixture_loss": math.nan,
            "train_full_loss": math.nan,
            "train_target_encoder_oracle_loss": math.nan,
            "train_parallel_only_loss": math.nan,
            "train_residual_only_loss": math.nan,
            "monitor_num_samples": int(baseline_monitor["num_samples"]),
            "train_s1_top1": float(baseline_monitor["s1_top1"]),
            "train_z_target_top1": float(
                baseline_monitor["z_target_top1"]
            ),
            "s1_eligible": True,
            "is_selected_so_far": False,
            "elapsed_seconds": 0.0,
        }
    ]
    pd.DataFrame(history).to_csv(
        output_dir / "training_curve.csv",
        index=False,
    )

    best_epoch = 0
    best_z_target = -math.inf
    best_mixture_loss = math.inf
    best_path = output_dir / "decoder_finetuned_best.pt"
    plateau_checks = 0
    stop_reason = "max_epochs"
    started = time.monotonic()

    for epoch in range(1, int(args.max_epochs) + 1):
        _decoder_modules_train(model)
        weighted_total = 0.0
        variant_totals = {variant: 0.0 for variant in DECODER_MIXTURE}
        train_samples = 0
        for batch_idx, batch_cpu in enumerate(train_loader):
            if (
                int(args.max_train_batches) > 0
                and batch_idx >= int(args.max_train_batches)
            ):
                break
            batch = _move_batch_to_device(batch_cpu, device)
            batch_n = int(batch["src_element"].shape[0])
            state = _extract_direction_state(
                model,
                batch,
                direction="retro",
                s0_source="raw_anchor",
            )
            endpoints = _state_endpoints(state)
            optimizer.zero_grad(set_to_none=True)
            batch_weighted = 0.0
            for variant, weight in DECODER_MIXTURE.items():
                with _autocast(device, args.amp_enabled):
                    loss = _decoder_loss_for_endpoint(
                        state,
                        batch,
                        endpoints[variant],
                    )["loss"]
                    weighted = float(weight) * loss
                if not torch.isfinite(weighted):
                    raise FloatingPointError(
                        f"Non-finite decoder loss at epoch={epoch}, "
                        f"batch={batch_idx}, variant={variant}."
                    )
                weighted.backward()
                scalar = float(loss.detach().float().item())
                batch_weighted += float(weight) * scalar
                variant_totals[variant] += scalar * batch_n
            _check_frozen_gradients(model)
            if float(args.grad_clip_norm) > 0:
                torch.nn.utils.clip_grad_norm_(
                    trainable_parameters,
                    max_norm=float(args.grad_clip_norm),
                )
            optimizer.step()
            weighted_total += batch_weighted * batch_n
            train_samples += batch_n
            if batch_idx == 0 or (batch_idx + 1) % 100 == 0:
                print(
                    f"phase3 epoch={epoch} batches={batch_idx + 1}/{len(train_loader)} "
                    f"samples={train_samples} loss={weighted_total / max(train_samples, 1):.6f}",
                    flush=True,
                )
        if train_samples <= 0:
            raise RuntimeError("Decoder fine-tuning saw no train samples.")
        mixture_loss = weighted_total / train_samples
        monitor = _monitor_train_decode(
            model=model,
            dataset=monitor_dataset,
            device=device,
            batch_size=args.monitor_batch_size,
            num_workers=args.num_workers,
            seed=args.seed,
        )
        s1_eligible = float(monitor["s1_top1"]) >= float(s1_floor)
        improved = (
            float(monitor["z_target_top1"])
            > best_z_target + 1e-12
            or (
                abs(float(monitor["z_target_top1"]) - best_z_target)
                <= 1e-12
                and mixture_loss < best_mixture_loss
            )
        )
        selected = bool(s1_eligible and improved)
        if selected:
            best_epoch = int(epoch)
            best_z_target = float(monitor["z_target_top1"])
            best_mixture_loss = float(mixture_loss)
            _save_checkpoint(
                model=model,
                cfg=cfg,
                source_checkpoint=checkpoint,
                source_epoch=source_epoch,
                ft_epoch=epoch,
                output_path=best_path,
                recipe=recipe,
            )

        prior_best_for_plateau = max(
            [
                float(row["train_z_target_top1"])
                for row in history
                if int(row["epoch"]) > 0 and bool(row["s1_eligible"])
            ],
            default=float(baseline_monitor["z_target_top1"]),
        )
        plateau_improvement = (
            float(monitor["z_target_top1"]) - prior_best_for_plateau
        )
        if (
            s1_eligible
            and plateau_improvement >= float(args.plateau_min_delta)
        ):
            plateau_checks = 0
        else:
            plateau_checks += 1

        row = {
            "epoch": int(epoch),
            "train_mixture_loss": float(mixture_loss),
            **{
                f"train_{variant}_loss": float(total / train_samples)
                for variant, total in variant_totals.items()
            },
            "monitor_num_samples": int(monitor["num_samples"]),
            "train_s1_top1": float(monitor["s1_top1"]),
            "train_z_target_top1": float(monitor["z_target_top1"]),
            "s1_floor": float(s1_floor),
            "s1_eligible": bool(s1_eligible),
            "z_target_improvement_vs_prior_best": float(
                plateau_improvement
            ),
            "plateau_checks": int(plateau_checks),
            "is_selected_so_far": bool(selected),
            "elapsed_seconds": float(time.monotonic() - started),
        }
        history.append(row)
        pd.DataFrame(history).to_csv(
            output_dir / "training_curve.csv",
            index=False,
        )
        print(json.dumps(row, sort_keys=True), flush=True)

        if not s1_eligible:
            stop_reason = "train_s1_degraded_beyond_tolerance"
            break
        if (
            epoch >= int(args.min_epochs)
            and plateau_checks >= int(args.plateau_patience)
        ):
            stop_reason = "train_z_target_plateau"
            break

    frozen_after = _parameter_hashes(model, trainable=False)
    trainable_after = _parameter_hashes(model, trainable=True)
    changed_frozen = [
        name
        for name, before in frozen_before.items()
        if frozen_after.get(name) != before
    ]
    changed_trainable = [
        name
        for name, before in trainable_before.items()
        if trainable_after.get(name) != before
    ]
    frozen_grad_offenders = [
        name
        for name, parameter in model.named_parameters()
        if not parameter.requires_grad and parameter.grad is not None
    ]
    frozen_sample_after = {
        group: frozen_after[name] for group, name in frozen_samples.items()
    }
    frozen_samples_unchanged = {
        group: frozen_sample_after[group] == frozen_sample_before[group]
        for group in frozen_samples
    }
    if changed_frozen or frozen_grad_offenders:
        raise RuntimeError(
            f"Decoder-only guard failed: changed_frozen={changed_frozen[:10]}, "
            f"frozen_grad_offenders={frozen_grad_offenders[:10]}"
        )
    if not changed_trainable:
        raise RuntimeError("No decoder parameter changed during fine-tuning.")
    if best_epoch <= 0 or not best_path.exists():
        raise RuntimeError(
            "No S1-eligible post-FT checkpoint was produced; run is invalid."
        )

    summary = {
        **recipe,
        "best_checkpoint": str(best_path.resolve()),
        "best_checkpoint_sha256": _sha256(best_path),
        "selected_epoch": int(best_epoch),
        "selected_train_z_target_top1": float(best_z_target),
        "selected_train_mixture_loss": float(best_mixture_loss),
        "baseline_train_monitor": baseline_monitor,
        "train_s1_floor": float(s1_floor),
        "completed_epochs": int(max(row["epoch"] for row in history)),
        "stop_reason": str(stop_reason),
        "elapsed_seconds": float(time.monotonic() - started),
        "frozen_parameter_verification": {
            "all_frozen_hashes_unchanged": True,
            "changed_frozen_parameter_names": changed_frozen,
            "frozen_parameters_with_grad": frozen_grad_offenders,
            "sample_parameter_names": frozen_samples,
            "sample_parameters_unchanged": frozen_samples_unchanged,
        },
        "decoder_parameter_verification": {
            "changed_parameter_tensors": int(len(changed_trainable)),
            "unchanged_parameter_tensors": int(
                len(trainable_before) - len(changed_trainable)
            ),
        },
    }
    json_dump(summary, output_dir / "training_summary.json")
    print(f"Saved Phase-3 decoder checkpoint to {best_path}", flush=True)


def _ci_lookup(summary: Dict[str, Any]) -> Dict[tuple[str, str], Dict[str, Any]]:
    return {
        (str(row["variant"]), str(row["metric"])): row
        for row in summary["bootstrap_ci"]
        if row["quantity_type"] == "decode_metric"
    }


def _aggregate_lookup(
    summary: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    return {
        str(row["variant"]): row
        for row in summary["aggregate_metrics"]
    }


def _compare(args: argparse.Namespace) -> None:
    output_dir = ensure_dir(args.output_dir)
    pre_dir = args.pre_eval_dir.resolve()
    post_dir = args.post_eval_dir.resolve()
    pre_summary = json.loads(
        (pre_dir / "evaluation_summary.json").read_text(encoding="utf-8")
    )
    post_summary = json.loads(
        (post_dir / "evaluation_summary.json").read_text(encoding="utf-8")
    )
    training_summary = json.loads(
        args.training_summary.resolve().read_text(encoding="utf-8")
    )
    if int(pre_summary["num_samples"]) != 5007 or int(post_summary["num_samples"]) != 5007:
        raise RuntimeError("Phase-3 comparison requires 5,007 pre/post test samples.")
    if str(pre_summary["checkpoint_sha256"]) != str(
        training_summary["source_checkpoint_sha256"]
    ):
        raise RuntimeError("Pre-FT checkpoint does not match the training source.")
    if str(post_summary["checkpoint_sha256"]) != str(
        training_summary["best_checkpoint_sha256"]
    ):
        raise RuntimeError("Post-FT checkpoint does not match the selected training output.")

    pre = pd.read_csv(pre_dir / "sample_metrics.csv")
    post = pd.read_csv(post_dir / "sample_metrics.csv")
    rng = np.random.default_rng(int(args.seed))
    rows: List[Dict[str, Any]] = []
    for variant in STATE_ORDER:
        pre_rows = (
            pre[pre["variant"].eq(variant)]
            .set_index("sample_id")
            .sort_index()
        )
        post_rows = (
            post[post["variant"].eq(variant)]
            .set_index("sample_id")
            .sort_index()
        )
        if not pre_rows.index.equals(post_rows.index):
            raise RuntimeError(f"Pre/post sample mismatch for {variant}.")
        for metric in REPORT_METRICS:
            rows.append(
                {
                    "variant": variant,
                    "metric": metric,
                    "contrast": "post_ft_minus_pre_ft",
                    **bootstrap_values(
                        (
                            post_rows[metric].to_numpy(dtype=float)
                            - pre_rows[metric].to_numpy(dtype=float)
                        ),
                        rng,
                        int(args.bootstrap_reps),
                    ),
                }
            )
    paired_ci = pd.DataFrame(rows)
    paired_ci.to_csv(
        output_dir / "paired_pre_post_bootstrap_ci.csv",
        index=False,
    )

    pre_top1 = pre.pivot(
        index="sample_id",
        columns="variant",
        values="official_correct",
    ).sort_index()
    post_top1 = post.pivot(
        index="sample_id",
        columns="variant",
        values="official_correct",
    ).sort_index()
    pre_gap_values = (
        pre_top1["residual_only"] - pre_top1["parallel_only"]
    ).to_numpy(dtype=float)
    post_gap_values = (
        post_top1["residual_only"] - post_top1["parallel_only"]
    ).to_numpy(dtype=float)
    pre_gap = bootstrap_values(
        pre_gap_values,
        rng,
        int(args.bootstrap_reps),
    )
    post_gap = bootstrap_values(
        post_gap_values,
        rng,
        int(args.bootstrap_reps),
    )
    gap_delta = bootstrap_values(
        post_gap_values - pre_gap_values,
        rng,
        int(args.bootstrap_reps),
    )

    pre_agg = _aggregate_lookup(pre_summary)
    post_agg = _aggregate_lookup(post_summary)
    pre_ci = _ci_lookup(pre_summary)
    post_ci = _ci_lookup(post_summary)
    s1_pre = float(pre_agg["full"]["official_exact_match"])
    s1_post = float(post_agg["full"]["official_exact_match"])
    s1_pre_lower95 = float(
        pre_ci[("full", "official_correct")]["lower95"]
    )
    s1_guard_pass = bool(s1_post >= s1_pre_lower95)
    z_pre = float(
        pre_agg["target_encoder_oracle"]["official_exact_match"]
    )
    z_post = float(
        post_agg["target_encoder_oracle"]["official_exact_match"]
    )
    denominator = s1_pre - z_pre
    recovery_fraction = (
        float((z_post - z_pre) / denominator)
        if denominator > 0
        else math.nan
    )

    comparison_rows: List[Dict[str, Any]] = []
    for variant in STATE_ORDER:
        delta = paired_ci[
            paired_ci["variant"].eq(variant)
            & paired_ci["metric"].eq("official_correct")
        ].iloc[0]
        pre_stats = pre_ci[(variant, "official_correct")]
        post_stats = post_ci[(variant, "official_correct")]
        comparison_rows.append(
            {
                "variant": variant,
                "pre_mean": float(pre_stats["mean"]),
                "pre_lower95": float(pre_stats["lower95"]),
                "pre_upper95": float(pre_stats["upper95"]),
                "post_mean": float(post_stats["mean"]),
                "post_lower95": float(post_stats["lower95"]),
                "post_upper95": float(post_stats["upper95"]),
                "paired_delta": float(delta["mean"]),
                "paired_delta_lower95": float(delta["lower95"]),
                "paired_delta_upper95": float(delta["upper95"]),
            }
        )
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(
        output_dir / "top1_pre_post_comparison.csv",
        index=False,
    )

    payload = {
        "pre_eval_dir": str(pre_dir),
        "post_eval_dir": str(post_dir),
        "training_summary": str(args.training_summary.resolve()),
        "num_samples": 5007,
        "bootstrap_reps": int(args.bootstrap_reps),
        "bootstrap_seed": int(args.seed),
        "top1_comparison": json.loads(
            comparison.to_json(orient="records")
        ),
        "paired_metric_deltas": json.loads(
            paired_ci.to_json(orient="records")
        ),
        "asymmetry_gap": {
            "pre": pre_gap,
            "post": post_gap,
            "paired_delta": gap_delta,
        },
        "s1_sanity_guard": {
            "pre_point": s1_pre,
            "pre_lower95": s1_pre_lower95,
            "post_point": s1_post,
            "pass": s1_guard_pass,
            "criterion": "post point estimate >= pre-FT lower 95% CI",
        },
        "z_target_recovery": {
            "pre": z_pre,
            "post": z_post,
            "absolute_gain": float(z_post - z_pre),
            "fraction_of_pre_z_to_pre_s1_gap_closed": recovery_fraction,
        },
        "run_valid": bool(s1_guard_pass),
        "invalid_reason": (
            ""
            if s1_guard_pass
            else "Post-FT S1 test top-1 fell below the pre-FT lower 95% CI."
        ),
    }
    json_dump(payload, output_dir / "phase3_comparison.json")
    print(
        f"Saved Phase-3 paired comparison to {output_dir}; "
        f"S1 guard pass={s1_guard_pass}",
        flush=True,
    )


def _add_shared(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-reps", type=int, default=1000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase-3 decoder-only OOD displacement fine-tuning and paired comparison."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train")
    train.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    train.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    train.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "train")
    train.add_argument(
        "--reproduction-gate",
        type=Path,
        default=DEFAULT_PRE_EVAL_DIR / "evaluation_summary.json",
    )
    train.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    train.add_argument("--learning-rate", type=float, default=1e-4)
    train.add_argument("--weight-decay", type=float, default=1e-4)
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--monitor-batch-size", type=int, default=128)
    train.add_argument("--num-workers", type=int, default=4)
    train.add_argument("--max-epochs", type=int, default=3)
    train.add_argument("--min-epochs", type=int, default=2)
    train.add_argument("--s1-train-tolerance", type=float, default=0.005)
    train.add_argument("--plateau-min-delta", type=float, default=0.005)
    train.add_argument("--plateau-patience", type=int, default=1)
    train.add_argument("--grad-clip-norm", type=float, default=1.0)
    train.add_argument("--max-train-samples", type=int, default=0)
    train.add_argument("--monitor-max-samples", type=int, default=0)
    train.add_argument("--max-train-batches", type=int, default=0)
    train.add_argument(
        "--amp-enabled",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    train.add_argument("--seed", type=int, default=42)
    train.set_defaults(func=_train)

    compare = subparsers.add_parser("compare")
    compare.add_argument(
        "--pre-eval-dir",
        type=Path,
        default=DEFAULT_PRE_EVAL_DIR,
    )
    compare.add_argument(
        "--post-eval-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "post_ft_eval",
    )
    compare.add_argument(
        "--training-summary",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "train" / "training_summary.json",
    )
    compare.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    _add_shared(compare)
    compare.set_defaults(func=_compare)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
