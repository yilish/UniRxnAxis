from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_H5_ROOT,
    json_dump,
    load_h5_dataset,
    load_model,
)
from analysis.readout.eval_parallel_vs_residual import (  # noqa: E402
    _eval_sample,
    _move_batch_to_device,
)
from analysis.readout.intermediate_state_decode import (  # noqa: E402
    _sample_proxy_row,
    _single_sample_batch,
)
from analysis.readout.selective_ablation import (  # noqa: E402
    _decode_endpoint_state,
    _extract_direction_state,
)
from experiments.rebuttal_444.protocol import (  # noqa: E402
    assert_retro_decoder_inputs_are_product_side,
    file_sha256,
)
from experiments.rebuttal_444.run import (  # noqa: E402
    _load_loss_dataset,
    _loader,
)


PACKAGE_ROOT = ROOT / "experiments" / "rebuttal_444"
DEFAULT_OUTPUT = (
    PACKAGE_ROOT
    / "results"
    / "20260803_zero_preserving_displacement_ridge"
)
VARIANTS = ("z_target", "displacement_linear", "s1")
REPORT_METRICS = (
    "official_correct",
    "edit_pair_f1",
    "formed_f1",
    "broken_f1",
    "center_atom_f1",
    "invalid_output",
)


def _dump(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    json_dump(payload, path)


def _runtime() -> dict[str, Any]:
    return {
        "python_executable": str(Path(sys.executable).resolve()),
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "torch_cuda_build": str(torch.version.cuda),
        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),
    }


def _model_parameter_digest(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode("utf-8"))
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def fit_linear_from_moments(
    *,
    count: int,
    sum_x: np.ndarray,
    sum_y: np.ndarray,
    sum_xx: np.ndarray,
    sum_yy: np.ndarray,
    sum_xy: np.ndarray,
    ridge_alpha: float,
) -> dict[str, Any]:
    """Fit a zero-preserving shared linear map with scale-normalized ridge."""

    if int(count) <= 0:
        raise ValueError("Linear fit received no active tokens.")
    if not math.isfinite(float(ridge_alpha)) or float(ridge_alpha) < 0.0:
        raise ValueError("ridge_alpha must be finite and non-negative.")
    n = float(count)
    mean_x = np.asarray(sum_x, dtype=np.float64) / n
    mean_y = np.asarray(sum_y, dtype=np.float64) / n
    cross = np.asarray(sum_xy, dtype=np.float64)
    gram = np.asarray(sum_xx, dtype=np.float64)
    gram = 0.5 * (gram + gram.T)
    x_ss = float(np.trace(gram))
    y_ss = float(np.trace(sum_yy))
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    # A double-precision Gram matrix is positive semidefinite in exact
    # arithmetic. Clamp only round-off-scale negative eigenvalues.
    psd_eigenvalues = np.maximum(eigenvalues, 0.0)
    cutoff = np.finfo(np.float64).eps * max(sum_xx.shape) * float(eigenvalues.max())
    retained = psd_eigenvalues > cutoff
    ridge_scale = x_ss / float(gram.shape[0])
    ridge_penalty = float(ridge_alpha) * ridge_scale
    inverse_eigenvalues = np.zeros_like(psd_eigenvalues)
    if ridge_penalty > 0.0:
        inverse_eigenvalues = 1.0 / (psd_eigenvalues + ridge_penalty)
    else:
        inverse_eigenvalues[retained] = 1.0 / psd_eigenvalues[retained]
    inverse_xx = (eigenvectors * inverse_eigenvalues) @ eigenvectors.T
    weight = inverse_xx @ cross
    mapped_sse = float(
        np.trace(weight.T @ gram @ weight)
        + y_ss
        - 2.0 * np.trace(weight.T @ cross)
    )
    identity_sse = float(
        np.trace(sum_xx) + np.trace(sum_yy) - 2.0 * np.trace(sum_xy)
    )
    return {
        "weight": weight,
        "mean_x": mean_x,
        "mean_y": mean_y,
        "xtx_eigenvalues": eigenvalues,
        "xtx_numerical_rank": int(np.sum(retained)),
        "xtx_condition_number_on_retained_subspace": float(
            eigenvalues.max() / eigenvalues[retained].min()
        ),
        "ridge_alpha": float(ridge_alpha),
        "ridge_scale_mean_xtx_eigenvalue": float(ridge_scale),
        "ridge_penalty": float(ridge_penalty),
        "regularized_condition_number": float(
            (psd_eigenvalues.max() + ridge_penalty)
            / max(psd_eigenvalues.min() + ridge_penalty, np.finfo(np.float64).tiny)
        ),
        "weight_spectral_norm": float(np.linalg.norm(weight, ord=2)),
        "weight_frobenius_norm": float(np.linalg.norm(weight, ord="fro")),
        "identity_mse": identity_sse / n,
        "mapped_mse": max(mapped_sse, 0.0) / n,
    }


def apply_interface_map(
    target_axis: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Map g with T(0)=0 and keep inactive displacement slots exactly zero."""

    mapped = target_axis @ weight
    active = mask.to(dtype=torch.bool)
    if active.shape[-1] == 1:
        active = active.expand_as(target_axis)
    return torch.where(active, mapped, torch.zeros_like(target_axis))


@torch.no_grad()
def _fit(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    transform_path = output_dir / "transform.npz"
    summary_path = output_dir / "fit_summary.json"
    if transform_path.exists() or summary_path.exists():
        raise RuntimeError(
            "Refusing to overwrite an existing linear fit; choose a new output-dir."
        )

    device = torch.device(args.device)
    checkpoint = args.checkpoint.resolve()
    model, _ = load_model(checkpoint, device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model_digest_before = _model_parameter_digest(model)

    dataset = _load_loss_dataset("train", args.h5_root.resolve())
    loader = _loader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    count = 0
    sum_x = sum_y = sum_xx = sum_yy = sum_xy = None
    started = time.monotonic()
    for batch_index, batch_cpu in enumerate(loader):
        batch = _move_batch_to_device(batch_cpu, device)
        state = _extract_direction_state(
            model,
            batch,
            direction="retro",
            s0_source="raw_anchor",
        )
        assert_retro_decoder_inputs_are_product_side(state, batch)
        active = state["flow_mask_bld"].squeeze(-1).bool()
        # Form every sufficient statistic in float64. Casting the float32
        # products after x.T @ x is too late for this ill-conditioned design.
        x = (state["target_bld"] - state["s0_bld"])[active].double()
        y = (state["s1_bld"] - state["s0_bld"])[active].double()
        if x.ndim != 2 or x.shape != y.shape:
            raise RuntimeError("Unexpected active latent matrix shapes.")
        if sum_x is None:
            dim = int(x.shape[1])
            sum_x = np.zeros(dim, dtype=np.float64)
            sum_y = np.zeros(dim, dtype=np.float64)
            sum_xx = np.zeros((dim, dim), dtype=np.float64)
            sum_yy = np.zeros((dim, dim), dtype=np.float64)
            sum_xy = np.zeros((dim, dim), dtype=np.float64)
        sum_x += x.sum(dim=0).double().cpu().numpy()
        sum_y += y.sum(dim=0).double().cpu().numpy()
        sum_xx += (x.T @ x).double().cpu().numpy()
        sum_yy += (y.T @ y).double().cpu().numpy()
        sum_xy += (x.T @ y).double().cpu().numpy()
        count += int(x.shape[0])
        if batch_index == 0 or (batch_index + 1) % 50 == 0:
            print(
                f"fit batches={batch_index + 1}/{len(loader)} "
                f"active_tokens={count}",
                flush=True,
            )

    assert sum_x is not None
    assert sum_y is not None
    assert sum_xx is not None
    assert sum_yy is not None
    assert sum_xy is not None
    fitted = fit_linear_from_moments(
        count=count,
        sum_x=sum_x,
        sum_y=sum_y,
        sum_xx=sum_xx,
        sum_yy=sum_yy,
        sum_xy=sum_xy,
        ridge_alpha=float(args.ridge_alpha),
    )
    np.savez_compressed(
        transform_path,
        weight=fitted["weight"].astype(np.float32),
        mean_target_axis=fitted["mean_x"].astype(np.float64),
        mean_realized_displacement=fitted["mean_y"].astype(np.float64),
        xtx_eigenvalues=fitted["xtx_eigenvalues"].astype(np.float64),
        active_token_count=np.asarray([count], dtype=np.int64),
    )
    model_digest_after = _model_parameter_digest(model)
    if model_digest_after != model_digest_before:
        raise RuntimeError("Frozen model parameters changed during linear fit.")

    dim = int(fitted["weight"].shape[0])
    summary = {
        "status": "complete",
        "kind": "frozen_decoder_zero_preserving_displacement_linear_ridge",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "transform": str(transform_path),
        "transform_sha256": file_sha256(transform_path),
        "fit_split": "USPTO-50K train only",
        "selection_split": None,
        "test_metrics_read_during_fit": False,
        "reaction_prediction_labels_used_for_fit": False,
        "fit_inputs": [
            "paired frozen target-axis displacement g=z_target-S0",
            "paired frozen realized displacement delta=S1-S0",
        ],
        "fit_objective": (
            "masked active-token latent squared error plus scale-normalized "
            "Frobenius ridge penalty"
        ),
        "map": "shared zero-intercept ridge regression: T(g)=gW",
        "map_applied_only_to_target-axis displacement": True,
        "zero_displacement_maps_exactly_to_zero": True,
        "source_S0_not_an_input_to_fitted_map": True,
        "hyperparameters_selected": False,
        "ridge_alpha": float(fitted["ridge_alpha"]),
        "ridge_scale_mean_xtx_eigenvalue": float(
            fitted["ridge_scale_mean_xtx_eigenvalue"]
        ),
        "ridge_penalty": float(fitted["ridge_penalty"]),
        "regularized_condition_number": float(
            fitted["regularized_condition_number"]
        ),
        "weight_spectral_norm": float(fitted["weight_spectral_norm"]),
        "weight_frobenius_norm": float(fitted["weight_frobenius_norm"]),
        "moment_accumulation_dtype": "float64",
        "optimizer": None,
        "trainable_model_or_decoder_parameters": 0,
        "latent_dimension": dim,
        "free_parameter_count": int(dim * dim),
        "active_train_tokens": int(count),
        "train_identity_mse_per_active_token": float(fitted["identity_mse"]),
        "train_mapped_mse_per_active_token": float(fitted["mapped_mse"]),
        "train_latent_mse_fraction_remaining": float(
            fitted["mapped_mse"] / fitted["identity_mse"]
        ),
        "xtx_numerical_rank": int(fitted["xtx_numerical_rank"]),
        "xtx_condition_number_on_retained_subspace": float(
            fitted["xtx_condition_number_on_retained_subspace"]
        ),
        "frozen_model_parameter_sha256_before": model_digest_before,
        "frozen_model_parameter_sha256_after": model_digest_after,
        "frozen_model_parameters_bitwise_unchanged": True,
        "runtime": _runtime(),
        "elapsed_seconds": float(time.monotonic() - started),
    }
    _dump(summary, summary_path)
    print(json.dumps(summary, indent=2), flush=True)


def _load_transform(path: Path, device: torch.device) -> torch.Tensor:
    payload = np.load(path)
    return torch.from_numpy(payload["weight"]).to(device=device)


def _bootstrap_difference(
    left: np.ndarray,
    right: np.ndarray,
    *,
    reps: int,
    seed: int,
) -> dict[str, Any]:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    delta = left - right
    rng = np.random.default_rng(int(seed))
    values: list[np.ndarray] = []
    remaining = int(reps)
    while remaining > 0:
        chunk = min(500, remaining)
        indices = rng.integers(0, delta.size, size=(chunk, delta.size))
        values.append(delta[indices].mean(axis=1))
        remaining -= chunk
    bootstrap = np.concatenate(values)
    discordant_left = int(np.sum((left == 1) & (right == 0)))
    discordant_right = int(np.sum((left == 0) & (right == 1)))
    discordant = discordant_left + discordant_right
    return {
        "mean_difference": float(delta.mean()),
        "ci95_low": float(np.quantile(bootstrap, 0.025)),
        "ci95_high": float(np.quantile(bootstrap, 0.975)),
        "bootstrap_reps": int(reps),
        "mcnemar_left_only_correct": discordant_left,
        "mcnemar_right_only_correct": discordant_right,
        "mcnemar_exact_two_sided_p": (
            float(
                binomtest(
                    discordant_left,
                    n=discordant,
                    p=0.5,
                    alternative="two-sided",
                ).pvalue
            )
            if discordant > 0
            else 1.0
        ),
    }


def _aggregate(rows: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for variant in VARIANTS:
        sub = rows[rows["variant"].eq(variant)]
        record: dict[str, Any] = {
            "variant": variant,
            "num_samples": int(sub.shape[0]),
        }
        for metric in REPORT_METRICS:
            record[metric] = float(sub[metric].mean())
        records.append(record)
    return records


@torch.no_grad()
def _evaluate(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.resolve()
    fit_summary_path = output_dir / "fit_summary.json"
    transform_path = output_dir / "transform.npz"
    if not fit_summary_path.exists() or not transform_path.exists():
        raise RuntimeError("Run fit before evaluation.")
    fit_summary = json.loads(fit_summary_path.read_text(encoding="utf-8"))
    if file_sha256(transform_path) != str(fit_summary["transform_sha256"]):
        raise RuntimeError("Transform hash mismatch.")
    checkpoint = args.checkpoint.resolve()
    if file_sha256(checkpoint) != str(fit_summary["checkpoint_sha256"]):
        raise RuntimeError("Checkpoint does not match the fitted transform.")
    split = str(args.split).lower()
    lock_path = output_dir / "validation_lock.json"
    if split == "test":
        if not lock_path.exists():
            raise RuntimeError("Validation lock is required before opening test.")
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        if lock.get("status") != "locked_on_validation":
            raise RuntimeError("Validation lock status is invalid.")
        if file_sha256(transform_path) != str(lock["transform_sha256"]):
            raise RuntimeError("Locked transform hash mismatch.")

    split_dir = output_dir / split
    if split_dir.exists() and any(split_dir.iterdir()):
        raise RuntimeError(
            f"Refusing to overwrite non-empty evaluation directory: {split_dir}"
        )
    split_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model, _ = load_model(checkpoint, device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model_digest_before = _model_parameter_digest(model)
    weight = _load_transform(transform_path, device)
    dataset = load_h5_dataset(split, args.h5_root.resolve())
    loader = DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=bool(int(args.num_workers) > 0),
    )

    rows: list[dict[str, Any]] = []
    latent_identity_sse = 0.0
    latent_mapped_sse = 0.0
    active_token_count = 0
    offset = 0
    started = time.monotonic()
    for batch_index, batch_cpu_raw in enumerate(loader):
        batch_cpu = {
            key: (
                value.detach().cpu()
                if isinstance(value, torch.Tensor)
                else value
            )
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
        assert_retro_decoder_inputs_are_product_side(state, batch)
        target_axis = state["target_bld"] - state["s0_bld"]
        realized_displacement = state["s1_bld"] - state["s0_bld"]
        mapped_displacement = apply_interface_map(
            target_axis,
            state["flow_mask_bld"],
            weight,
        )
        mapped = state["s0_bld"] + mapped_displacement
        active = state["flow_mask_bld"].expand_as(mapped)
        latent_identity_sse += float(
            ((target_axis - realized_displacement) * active)
            .square()
            .sum()
            .item()
        )
        latent_mapped_sse += float(
            ((mapped_displacement - realized_displacement) * active)
            .square()
            .sum()
            .item()
        )
        active_token_count += int(
            state["flow_mask_bld"].squeeze(-1).sum().item()
        )
        endpoints = {
            "z_target": state["target_bld"],
            "displacement_linear": mapped,
            "s1": state["s1_bld"],
        }
        decoded = {
            variant: _decode_endpoint_state(state, endpoint)
            for variant, endpoint in endpoints.items()
        }
        batch_n = int(batch_cpu["rxn_type"].shape[0])
        for variant, sample_out in decoded.items():
            for sample_index in range(batch_n):
                single_batch = _single_sample_batch(batch_cpu, sample_index)
                single_out = {
                    key: value[sample_index : sample_index + 1]
                    for key, value in sample_out.items()
                }
                evaluated = _eval_sample(
                    batch_cpu=single_batch,
                    sample_out=single_out,
                    direction="retro",
                )
                row = _sample_proxy_row(
                    batch_cpu=single_batch,
                    sample_out=single_out,
                    direction="retro",
                    eval_row=evaluated,
                    stage_name=variant,
                    sample_id=offset + sample_index,
                )
                row["variant"] = row.pop("stage")
                row["split"] = split
                row["pred_smiles"] = evaluated["pred_smiles"]
                row["gt_smiles"] = evaluated["gt_smiles"]
                rows.append(row)
        offset += batch_n
        if batch_index == 0 or (batch_index + 1) % 10 == 0:
            print(
                f"evaluate split={split} batches={batch_index + 1}/{len(loader)} "
                f"samples={offset}",
                flush=True,
            )

    sample_df = pd.DataFrame(rows).sort_values(
        ["variant", "sample_id"]
    ).reset_index(drop=True)
    expected = len(dataset) * len(VARIANTS)
    if sample_df.shape[0] != expected:
        raise RuntimeError(f"Expected {expected} rows, got {sample_df.shape[0]}.")
    sample_df.to_csv(split_dir / "sample_metrics.csv", index=False)
    aggregate = _aggregate(sample_df)
    pd.DataFrame(aggregate).to_csv(
        split_dir / "aggregate_metrics.csv", index=False
    )
    indexed = {
        variant: (
            sample_df[sample_df["variant"].eq(variant)]
            .sort_values("sample_id")
            .set_index("sample_id")
        )
        for variant in VARIANTS
    }
    contrasts = {
        "displacement_linear_minus_z_target": _bootstrap_difference(
            indexed["displacement_linear"]["official_correct"].to_numpy(),
            indexed["z_target"]["official_correct"].to_numpy(),
            reps=args.bootstrap_reps,
            seed=args.seed,
        ),
        "displacement_linear_minus_s1": _bootstrap_difference(
            indexed["displacement_linear"]["official_correct"].to_numpy(),
            indexed["s1"]["official_correct"].to_numpy(),
            reps=args.bootstrap_reps,
            seed=args.seed + 1,
        ),
    }
    model_digest_after = _model_parameter_digest(model)
    if model_digest_after != model_digest_before:
        raise RuntimeError("Frozen model parameters changed during evaluation.")
    dim = int(weight.shape[0])
    identity_mse = latent_identity_sse / (active_token_count * dim)
    mapped_mse = latent_mapped_sse / (active_token_count * dim)
    top1 = {
        row["variant"]: float(row["official_correct"])
        for row in aggregate
    }
    summary = {
        "status": "complete",
        "kind": "frozen_decoder_zero_preserving_displacement_linear_ols_evaluation",
        "split": split,
        "num_samples": int(len(dataset)),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "transform": str(transform_path),
        "transform_sha256": file_sha256(transform_path),
        "decoder_and_model_frozen": True,
        "reaction_prediction_labels_used_to_fit_transform": False,
        "reaction_labels_used_only_for_post_decode_metrics": True,
        "source_S0_not_an_input_to_fitted_map": True,
        "zero_displacement_maps_exactly_to_zero": True,
        "aggregate_metrics": aggregate,
        "paired_top1_contrasts": contrasts,
        "latent_matching": {
            "active_token_count": int(active_token_count),
            "dimensions_per_token": dim,
            "identity_mse_per_entry": float(identity_mse),
            "mapped_mse_per_entry": float(mapped_mse),
            "mse_fraction_remaining": float(mapped_mse / identity_mse),
        },
        "decoder_executability": {
            "z_target_top1": top1["z_target"],
            "displacement_linear_top1": top1["displacement_linear"],
            "s1_top1": top1["s1"],
            "displacement_linear_exec_ratio_vs_s1": float(
                top1["displacement_linear"] / top1["s1"]
            ),
        },
        "frozen_model_parameter_sha256_before": model_digest_before,
        "frozen_model_parameter_sha256_after": model_digest_after,
        "frozen_model_parameters_bitwise_unchanged": True,
        "runtime": _runtime(),
        "elapsed_seconds": float(time.monotonic() - started),
    }
    summary_path = split_dir / "evaluation_summary.json"
    _dump(summary, summary_path)

    if split == "val":
        lock = {
            "status": "locked_on_validation",
            "locked_at_unix": int(time.time()),
            "test_metrics_read_before_lock": False,
            "scope_of_no_test_read_claim": (
                "This displacement-linear fit/validation workflow did not read test data "
                "before locking; fixed-checkpoint test results from earlier "
                "rebuttal analyses were already known."
            ),
            "prior_fixed_checkpoint_test_exposure_known": True,
            "checkpoint_sha256": file_sha256(checkpoint),
            "transform_sha256": file_sha256(transform_path),
            "fit_summary_sha256": file_sha256(fit_summary_path),
            "validation_summary": str(summary_path),
            "validation_summary_sha256": file_sha256(summary_path),
            "map_selection": (
                "none within this run; one prespecified train-only closed-form "
                f"ridge map with alpha={fit_summary['ridge_alpha']}"
            ),
            "primary_test_contrast": (
                "displacement_linear top-1 minus z_target top-1"
            ),
            "reference_test_contrast": (
                "displacement_linear top-1 minus S1 top-1"
            ),
            "interpretation_rule": {
                "strong_interface_evidence": (
                    "paired top-1 lift over z_target with CI excluding zero and "
                    "executability ratio versus S1 >= 0.8"
                ),
                "partial_interface_evidence": (
                    "paired top-1 lift over z_target with CI excluding zero but "
                    "executability ratio versus S1 < 0.8"
                ),
                "no_positive_interface_evidence": (
                    "paired top-1 CI versus z_target includes zero"
                ),
            },
        }
        _dump(lock, lock_path)
    print(json.dumps(summary, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Frozen-decoder, decoder-loss-free, zero-preserving linear displacement control."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("fit", "evaluate"):
        sub = subparsers.add_parser(command)
        sub.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
        sub.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
        sub.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
        sub.add_argument(
            "--device",
            default="cuda" if torch.cuda.is_available() else "cpu",
        )
        sub.add_argument("--batch-size", type=int, default=64)
        sub.add_argument("--num-workers", type=int, default=4)
        sub.set_defaults(func=_fit if command == "fit" else _evaluate)
    evaluate = subparsers.choices["evaluate"]
    fit = subparsers.choices["fit"]
    fit.add_argument(
        "--ridge-alpha",
        type=float,
        required=True,
        help=(
            "Dimensionless ridge strength; the Gram penalty is alpha times "
            "the mean eigenvalue of X^T X."
        ),
    )
    evaluate.add_argument("--split", choices=["val", "test"], required=True)
    evaluate.add_argument("--bootstrap-reps", type=int, default=10000)
    evaluate.add_argument("--seed", type=int, default=20260801)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
