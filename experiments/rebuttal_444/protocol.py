from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch


EPSILON = 1e-8
C_GRID = (0.0, 0.25, 0.50, 0.75, 1.0, 1.25, 1.50, 2.0)
STATE_ORDER = (
    "no_update",
    "parallel_only",
    "residual_only",
    "full",
    "target_encoder_oracle",
)
LOCKED_STATUS = "LOCKED_BEFORE_NEW_TEST_EVALUATION"


@dataclass(frozen=True)
class CanonicalDecomposition:
    delta: torch.Tensor
    g: torch.Tensor
    delta_parallel: torch.Tensor
    delta_perp: torch.Tensor
    rho: torch.Tensor
    cosine: torch.Tensor
    delta_norm: torch.Tensor
    g_norm: torch.Tensor
    parallel_norm: torch.Tensor
    perp_norm: torch.Tensor
    reconstruction_error: torch.Tensor
    orthogonality_error: torch.Tensor
    mask: torch.Tensor


@dataclass(frozen=True)
class BootstrapMeanMatrix:
    n: int
    reps: int
    seed: int
    observed_mean: np.ndarray
    bootstrap_mean: np.ndarray
    lower95: np.ndarray
    upper95: np.ndarray
    std: np.ndarray


def _normalise_mask(mask: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    if mask.ndim == reference.ndim - 1:
        mask = mask.unsqueeze(-1)
    if mask.ndim != reference.ndim:
        raise ValueError(
            f"Mask rank {mask.ndim} does not match reference rank {reference.ndim}."
        )
    if mask.shape[:-1] != reference.shape[:-1] or mask.shape[-1] not in (1, reference.shape[-1]):
        raise ValueError(
            f"Mask shape {tuple(mask.shape)} is incompatible with {tuple(reference.shape)}."
        )
    return mask.to(device=reference.device, dtype=torch.bool)


def canonical_decomposition(
    s0: torch.Tensor,
    s1: torch.Tensor,
    z_target: torch.Tensor,
    active_target_mask: torch.Tensor,
    *,
    epsilon: float = EPSILON,
    assert_invariants: bool = True,
) -> CanonicalDecomposition:
    """Apply the masked token-level projection used for decoding.

    The mask selects all token-feature entries in the canonical inner product.
    Outside the mask, ``delta_parallel`` is zero and ``delta_perp`` retains the
    natural realized update. This matches the existing counterfactual decoder
    convention and guarantees exact reconstruction over every slot.
    """

    if s0.shape != s1.shape or s0.shape != z_target.shape or s0.ndim != 3:
        raise ValueError(
            "Expected s0, s1, and z_target to share shape [batch, token, feature]."
        )
    if not math.isfinite(float(epsilon)) or float(epsilon) <= 0.0:
        raise ValueError("epsilon must be finite and positive.")

    mask_bool = _normalise_mask(active_target_mask, s0)
    mask = mask_bool.to(dtype=s0.dtype)
    delta = s1 - s0
    g = z_target - s0
    delta_masked = delta * mask
    g_masked = g * mask

    dot = (delta_masked * g_masked).sum(dim=(1, 2))
    delta_norm = delta_masked.square().sum(dim=(1, 2)).sqrt()
    g_norm_sq = g_masked.square().sum(dim=(1, 2))
    g_norm = g_norm_sq.sqrt()
    rho = dot / (g_norm_sq + float(epsilon))
    delta_parallel = rho[:, None, None] * g_masked
    delta_perp = delta - delta_parallel

    parallel_masked = delta_parallel * mask
    perp_masked = delta_perp * mask
    parallel_norm = parallel_masked.square().sum(dim=(1, 2)).sqrt()
    perp_norm = perp_masked.square().sum(dim=(1, 2)).sqrt()
    cosine = dot / (
        delta_norm.clamp_min(float(epsilon))
        * g_norm.clamp_min(float(epsilon))
    )
    reconstruction_error = (
        delta - (delta_parallel + delta_perp)
    ).square().sum(dim=(1, 2)).sqrt()
    orthogonality_error = (
        parallel_masked * perp_masked
    ).sum(dim=(1, 2)).abs()

    tensors = {
        "delta": delta,
        "g": g,
        "delta_parallel": delta_parallel,
        "delta_perp": delta_perp,
        "rho": rho,
        "cosine": cosine,
        "delta_norm": delta_norm,
        "g_norm": g_norm,
        "parallel_norm": parallel_norm,
        "perp_norm": perp_norm,
        "reconstruction_error": reconstruction_error,
        "orthogonality_error": orthogonality_error,
    }
    nonfinite = [name for name, value in tensors.items() if not torch.isfinite(value).all()]
    if nonfinite:
        raise FloatingPointError(f"Non-finite canonical decomposition tensors: {nonfinite}")

    if assert_invariants:
        reconstruction_limit = 1e-6 * delta.norm(dim=(1, 2)).clamp_min(1.0)
        if torch.any(reconstruction_error > reconstruction_limit):
            worst = float((reconstruction_error / reconstruction_limit).max().item())
            raise AssertionError(
                f"Decomposition reconstruction invariant failed; max ratio={worst:.6g}."
            )
        orthogonality_limit = 1e-5 * (
            parallel_norm * perp_norm
        ).clamp_min(1.0)
        if torch.any(orthogonality_error > orthogonality_limit):
            worst = float((orthogonality_error / orthogonality_limit).max().item())
            raise AssertionError(
                f"Decomposition orthogonality invariant failed; max ratio={worst:.6g}."
            )

    return CanonicalDecomposition(mask=mask, **tensors)


def endpoint_states(
    s0: torch.Tensor,
    s1: torch.Tensor,
    z_target: torch.Tensor,
    decomposition: CanonicalDecomposition,
) -> dict[str, torch.Tensor]:
    return {
        "no_update": s0,
        "parallel_only": s0 + decomposition.delta_parallel,
        "residual_only": s0 + decomposition.delta_perp,
        "full": s1,
        "target_encoder_oracle": z_target,
    }


def axis_endpoint(
    s0: torch.Tensor,
    z_target: torch.Tensor,
    coefficient: float,
) -> torch.Tensor:
    """Construct the direct target-axis endpoint.

    The full target displacement is used outside the audit mask, matching the
    existing natural ``z_target`` endpoint at c=1.
    """

    coefficient = float(coefficient)
    if coefficient not in C_GRID:
        raise ValueError(f"Coefficient {coefficient} is outside the locked grid {C_GRID}.")
    return s0 + coefficient * (z_target - s0)


def masked_mean_pool(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_value = _normalise_mask(mask, value).to(dtype=value.dtype)
    numerator = (value * mask_value).sum(dim=1)
    denominator = mask_value.expand_as(value).sum(dim=1).clamp_min(1.0)
    return numerator / denominator


def equal_interface_loss(
    s1_loss: torch.Tensor,
    z_target_loss: torch.Tensor,
) -> torch.Tensor:
    return 0.5 * s1_loss + 0.5 * z_target_loss


def decoder_training_interfaces(regime: str) -> tuple[str, ...]:
    """Return the actual stochastic training-forward order."""

    normalized = str(regime).upper()
    if normalized == "A":
        return ("z_target",)
    if normalized == "B":
        return ("z_target", "S1")
    if normalized == "C":
        return ("S1", "S1")
    raise ValueError(f"Unsupported decoder regime: {regime}.")


def bootstrap_mean_matrix(
    values: np.ndarray,
    *,
    seed: int,
    reps: int,
    batch_reps: int = 128,
) -> BootstrapMeanMatrix:
    """Bootstrap several paired sample means with one shared resample stream.

    Multinomial sample counts are exactly equivalent to drawing sample indices
    with replacement. Sharing each count vector across columns preserves the
    paired sample unit while avoiding a separate index matrix per metric.
    """

    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("Bootstrap values must have shape [sample, metric].")
    if not np.isfinite(array).all():
        raise ValueError("Bootstrap values must all be finite.")
    if int(reps) <= 0 or int(batch_reps) <= 0:
        raise ValueError("Bootstrap repetitions and batch size must be positive.")

    sample_count, metric_count = array.shape
    rng = np.random.default_rng(int(seed))
    probabilities = np.full(
        sample_count,
        1.0 / float(sample_count),
        dtype=np.float64,
    )
    bootstrap_means = np.empty(
        (int(reps), metric_count),
        dtype=np.float64,
    )
    for start in range(0, int(reps), int(batch_reps)):
        end = min(start + int(batch_reps), int(reps))
        counts = rng.multinomial(
            sample_count,
            probabilities,
            size=end - start,
        )
        bootstrap_means[start:end] = (
            counts @ array
        ) / float(sample_count)

    return BootstrapMeanMatrix(
        n=int(sample_count),
        reps=int(reps),
        seed=int(seed),
        observed_mean=array.mean(axis=0),
        bootstrap_mean=bootstrap_means,
        lower95=np.quantile(bootstrap_means, 0.025, axis=0),
        upper95=np.quantile(bootstrap_means, 0.975, axis=0),
        std=bootstrap_means.std(axis=0, ddof=1),
    )


def tensor_sha256(value: torch.Tensor) -> str:
    cpu = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(cpu.dtype).encode("ascii"))
    digest.update(str(tuple(cpu.shape)).encode("ascii"))
    digest.update(cpu.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_paired_alignment(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    keys: Sequence[str] = ("sample_id", "variant"),
) -> None:
    left_keys = left.loc[:, list(keys)].reset_index(drop=True)
    right_keys = right.loc[:, list(keys)].reset_index(drop=True)
    if left_keys.duplicated().any() or right_keys.duplicated().any():
        raise AssertionError(f"Duplicate paired-statistic keys detected: {tuple(keys)}.")
    if not left_keys.equals(right_keys):
        raise AssertionError(f"Paired-statistic rows are not aligned on {tuple(keys)}.")


def baseline_parity_gate(
    observed: Mapping[str, float],
    expected: Mapping[str, float],
    *,
    tolerance: float,
) -> dict[str, Any]:
    if not math.isfinite(float(tolerance)) or float(tolerance) < 0.0:
        raise ValueError("Baseline parity tolerance must be finite and non-negative.")
    missing = sorted(set(expected).difference(observed))
    if missing:
        raise ValueError(f"Missing baseline parity variants: {missing}")
    checks = {
        variant: {
            "expected": float(reference),
            "observed": float(observed[variant]),
            "absolute_error": abs(float(observed[variant]) - float(reference)),
            "pass": (
                abs(float(observed[variant]) - float(reference))
                <= float(tolerance)
            ),
        }
        for variant, reference in expected.items()
    }
    return {
        "status": "PASS" if all(row["pass"] for row in checks.values()) else "FAIL",
        "tolerance": float(tolerance),
        "checks": checks,
    }


def assert_test_evaluation_is_locked(
    *,
    split: str,
    baseline_gate: bool,
    lambda_lock_status: str | None,
    decoder_lock_status: str | None,
    fixed_checkpoint_decoder_lock_status: str | None = None,
) -> None:
    """Reject new test evaluation until validation-only choices are locked."""

    if str(split).lower() != "test" or bool(baseline_gate):
        return
    if fixed_checkpoint_decoder_lock_status == "locked_on_validation":
        return
    if lambda_lock_status != LOCKED_STATUS:
        raise RuntimeError("New test evaluation requires a locked lambda_star.")
    if decoder_lock_status != LOCKED_STATUS:
        raise RuntimeError("New test evaluation requires locked decoder checkpoints.")


def assert_checkpoint_sha256_is_locked(
    checkpoint_sha256: str,
    allowed_sha256: Sequence[str],
) -> None:
    allowed = {str(value) for value in allowed_sha256}
    if str(checkpoint_sha256) not in allowed:
        raise RuntimeError(
            "Requested test checkpoint is absent from the "
            "validation-locked checkpoint allowlist."
        )


def assert_retro_decoder_inputs_are_product_side(
    state: Mapping[str, Any],
    batch: Mapping[str, Any],
) -> None:
    if str(state["direction"]).lower() != "retro":
        raise AssertionError("The locked evaluation boundary is retro-only.")
    for state_key, batch_key in (
        ("decode_src_bond", "tgt_bond"),
        ("decode_src_element", "tgt_element"),
    ):
        state_value = state[state_key]
        batch_value = batch[batch_key]
        if state_value is None or not torch.equal(state_value, batch_value):
            raise AssertionError(
                f"Decoder boundary mismatch: {state_key} != {batch_key}."
            )


def _require_validation_rows(rows: pd.DataFrame) -> None:
    if "split" not in rows.columns:
        raise ValueError("Selection input must include an explicit split column.")
    observed = set(rows["split"].astype(str).str.lower().unique().tolist())
    if observed != {"val"}:
        raise ValueError(
            f"Model selection is validation-only; observed split values={sorted(observed)}."
        )


def select_lambda_star(validation_rows: pd.DataFrame) -> dict[str, Any]:
    """Apply the prespecified validation-only lambda selection rule."""

    _require_validation_rows(validation_rows)
    required = {
        "lambda_align",
        "s1_top1",
        "z_target_top1",
        "exec_ratio",
    }
    missing = sorted(required.difference(validation_rows.columns))
    if missing:
        raise ValueError(f"Missing lambda selection columns: {missing}")
    if validation_rows["lambda_align"].duplicated().any():
        raise ValueError("Expected one validation row per lambda_align value.")

    baseline_rows = validation_rows[
        np.isclose(validation_rows["lambda_align"].astype(float), 0.1)
    ]
    if len(baseline_rows) != 1:
        raise ValueError("Exactly one lambda_align=0.1 validation row is required.")
    baseline_s1 = float(baseline_rows.iloc[0]["s1_top1"])
    candidates = validation_rows.copy()
    candidates["qualified"] = (
        (candidates["exec_ratio"].astype(float) >= 0.80)
        & (candidates["s1_top1"].astype(float) >= baseline_s1 - 0.02)
    )
    qualified = candidates[candidates["qualified"]]
    if not qualified.empty:
        selected = qualified.sort_values(
            ["z_target_top1", "lambda_align"],
            ascending=[False, True],
        ).iloc[0]
        executable_regime = True
        reason = "qualified_max_validation_z_target"
    else:
        selected = candidates.sort_values(
            ["exec_ratio", "lambda_align"],
            ascending=[False, True],
        ).iloc[0]
        executable_regime = False
        reason = "no_qualified_regime_max_validation_exec_ratio"
    return {
        "lambda_star": float(selected["lambda_align"]),
        "executable_regime": bool(executable_regime),
        "selection_reason": reason,
        "baseline_s1_validation": baseline_s1,
        "selected_s1_validation": float(selected["s1_top1"]),
        "selected_z_target_validation": float(selected["z_target_top1"]),
        "selected_exec_ratio": float(selected["exec_ratio"]),
    }


def select_decoder_checkpoint(validation_rows: pd.DataFrame, regime: str) -> Mapping[str, Any]:
    """Select a decoder checkpoint without consulting test metrics."""

    _require_validation_rows(validation_rows)
    regime = str(regime).upper()
    if regime not in {"A", "B", "C"}:
        raise ValueError("Decoder regime must be A, B, or C.")
    metric = {
        "A": "z_target_loss",
        "B": "mean_interface_loss",
        "C": "s1_loss",
    }[regime]
    if metric not in validation_rows.columns:
        raise ValueError(f"Missing decoder selection metric: {metric}")
    selected = validation_rows.sort_values(
        [metric, "epoch"],
        ascending=[True, True],
    ).iloc[0]
    return selected.to_dict()


def classification_from_metrics(
    *,
    exec_ratio: float,
    s1_drop: float,
    residual_recovery: float,
    residual_advantage: float,
    residual_advantage_ci_low: float,
    stable_across_seeds: bool,
    manifold_only_explanation: bool,
    qualified_decoder_constructed: bool,
) -> str:
    if not qualified_decoder_constructed:
        return "inconclusive"
    if (
        exec_ratio >= 0.80
        and s1_drop <= 0.02
        and residual_recovery >= 0.90
        and residual_advantage >= 0.15
        and residual_advantage_ci_low > 0.0
        and stable_across_seeds
        and not manifold_only_explanation
    ):
        return "strong_support"
    if (
        residual_advantage < 0.05
        or residual_recovery < 0.90
        or not stable_across_seeds
    ):
        return "reference_axis_or_decoder_interface_artifact"
    return "partial_support"
