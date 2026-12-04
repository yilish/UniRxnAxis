from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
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
    EPSILON,
    assert_retro_decoder_inputs_are_product_side,
    canonical_decomposition,
    file_sha256,
    masked_mean_pool,
)
from experiments.rebuttal_444.run import (  # noqa: E402
    _load_loss_dataset,
    _loader,
    _nearest_and_cosine,
)


PACKAGE_ROOT = ROOT / "experiments" / "rebuttal_444"
DEFAULT_OUTPUT = (
    PACKAGE_ROOT
    / "results"
    / "20260801_fixed_checkpoint_matched_component_swap"
)
DEFAULT_REFERENCE = (
    PACKAGE_ROOT
    / "results"
    / "20260731_fixed_baseline_decoder_controls"
    / "manifold"
    / "baseline"
    / "reference"
    / "train_reference.npz"
)
REPORT_METRICS = (
    "official_correct",
    "edit_pair_f1",
    "formed_f1",
    "broken_f1",
    "center_atom_f1",
    "invalid_output",
)
COMPONENTS = ("parallel", "residual")
BOND_TYPE_CARDINALITY = 8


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


def _bond_transition_fingerprint(
    src_bond: np.ndarray,
    tgt_bond: np.ndarray,
) -> np.ndarray:
    src = np.asarray(src_bond, dtype=np.int64)
    tgt = np.asarray(tgt_bond, dtype=np.int64)
    if src.shape != tgt.shape or src.ndim != 2:
        raise ValueError("Bond matrices must be same-shape rank-2 arrays.")
    upper = np.triu(np.ones_like(src, dtype=bool), k=1)
    changed = upper & (src != tgt)
    old = src[changed]
    new = tgt[changed]
    if old.size and (
        old.min() < 0
        or new.min() < 0
        or old.max() >= BOND_TYPE_CARDINALITY
        or new.max() >= BOND_TYPE_CARDINALITY
    ):
        raise ValueError("Observed a bond type outside the fixed fingerprint range.")
    fingerprint = np.zeros(
        BOND_TYPE_CARDINALITY * BOND_TYPE_CARDINALITY,
        dtype=np.float32,
    )
    for left, right in zip(old.tolist(), new.tolist()):
        fingerprint[int(left) * BOND_TYPE_CARDINALITY + int(right)] += 1.0
    return fingerprint


def _reference_metrics(
    raw: np.ndarray,
    *,
    reference: Mapping[str, np.ndarray],
    device: torch.device,
    chunk_size: int,
) -> dict[str, np.ndarray]:
    train_raw = np.asarray(reference["realized"], dtype=np.float32)
    train_mean = np.asarray(reference["mean"], dtype=np.float32)
    train_std = np.asarray(reference["std"], dtype=np.float32)
    train_standardized = (train_raw - train_mean) / train_std
    query_standardized = (raw - train_mean) / train_std
    distance, maximum_cosine = _nearest_and_cosine(
        train_standardized=train_standardized,
        train_raw=train_raw,
        query_standardized=query_standardized,
        query_raw=raw,
        device=device,
        chunk_size=chunk_size,
    )
    train_nearest = np.sort(
        np.asarray(reference["nearest_neighbor_distance"], dtype=np.float32)
    )
    train_norm = np.sort(np.asarray(reference["raw_norm"], dtype=np.float32))
    norm = np.linalg.norm(raw, axis=1)
    return {
        "nearest_distance": distance,
        "distance_percentile": np.searchsorted(
            train_nearest, distance, side="right"
        ).astype(np.float64)
        / train_nearest.size,
        "raw_norm": norm,
        "norm_percentile": np.searchsorted(
            train_norm, norm, side="right"
        ).astype(np.float64)
        / train_norm.size,
        "maximum_cosine": maximum_cosine,
    }


@torch.no_grad()
def _extract_bank(
    *,
    model: torch.nn.Module,
    split: str,
    h5_root: Path,
    reference: Mapping[str, np.ndarray],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    search_chunk_size: int,
) -> dict[str, Any]:
    dataset = _load_loss_dataset(split, h5_root)
    loader = _loader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    total = len(dataset)
    parallel = residual = masks = None
    pooled: dict[str, np.ndarray] = {}
    metadata: dict[str, np.ndarray] = {
        "sample_id": np.arange(total, dtype=np.int64),
        "reaction_class": np.empty(total, dtype=np.int64),
        "anchor_atom_count": np.empty(total, dtype=np.int64),
        "target_active_count": np.empty(total, dtype=np.int64),
        "decoder_active_count": np.empty(total, dtype=np.int64),
        "parallel_norm": np.empty(total, dtype=np.float32),
        "residual_norm": np.empty(total, dtype=np.float32),
    }
    edit_fingerprint = np.zeros(
        (total, BOND_TYPE_CARDINALITY * BOND_TYPE_CARDINALITY),
        dtype=np.float32,
    )
    offset = 0
    for batch_index, batch_cpu in enumerate(loader):
        batch = _move_batch_to_device(batch_cpu, device)
        state = _extract_direction_state(
            model,
            batch,
            direction="retro",
            s0_source="raw_anchor",
        )
        assert_retro_decoder_inputs_are_product_side(state, batch)
        decomposition = canonical_decomposition(
            state["s0_bld"],
            state["s1_bld"],
            state["target_bld"],
            state["flow_mask_bld"],
            epsilon=EPSILON,
        )
        batch_n, length, dimension = state["s0_bld"].shape
        end = offset + int(batch_n)
        if parallel is None:
            parallel = np.empty(
                (total, length, dimension), dtype=np.float32
            )
            residual = np.empty_like(parallel)
            masks = np.empty((total, length, 1), dtype=np.float32)
            for name in ("s0", "parallel", "residual", "realized"):
                pooled[name] = np.empty((total, dimension), dtype=np.float32)
        assert residual is not None
        assert masks is not None
        parallel[offset:end] = decomposition.delta_parallel.float().cpu().numpy()
        residual[offset:end] = decomposition.delta_perp.float().cpu().numpy()
        masks[offset:end] = decomposition.mask.float().cpu().numpy()
        pooled["s0"][offset:end] = (
            masked_mean_pool(state["s0_bld"], decomposition.mask)
            .float()
            .cpu()
            .numpy()
        )
        pooled["parallel"][offset:end] = (
            masked_mean_pool(decomposition.delta_parallel, decomposition.mask)
            .float()
            .cpu()
            .numpy()
        )
        pooled["residual"][offset:end] = (
            masked_mean_pool(decomposition.delta_perp, decomposition.mask)
            .float()
            .cpu()
            .numpy()
        )
        pooled["realized"][offset:end] = (
            masked_mean_pool(decomposition.delta, decomposition.mask)
            .float()
            .cpu()
            .numpy()
        )
        metadata["reaction_class"][offset:end] = (
            batch_cpu["rxn_type"].cpu().numpy().astype(np.int64)
        )
        metadata["anchor_atom_count"][offset:end] = (
            batch_cpu["tgt_element"].ne(0).sum(dim=1).cpu().numpy()
        )
        metadata["target_active_count"][offset:end] = (
            decomposition.mask.squeeze(-1).sum(dim=1).cpu().numpy()
        )
        metadata["decoder_active_count"][offset:end] = (
            (~state["decoder_padding_mask"]).sum(dim=1).cpu().numpy()
        )
        metadata["parallel_norm"][offset:end] = (
            decomposition.parallel_norm.float().cpu().numpy()
        )
        metadata["residual_norm"][offset:end] = (
            decomposition.perp_norm.float().cpu().numpy()
        )
        src_bond = batch_cpu["src_bond"].cpu().numpy()
        tgt_bond = batch_cpu["tgt_bond"].cpu().numpy()
        for local_index in range(int(batch_n)):
            edit_fingerprint[offset + local_index] = _bond_transition_fingerprint(
                src_bond[local_index], tgt_bond[local_index]
            )
        offset = end
        if batch_index == 0 or (batch_index + 1) % 50 == 0:
            print(
                f"extract split={split} batches={batch_index + 1}/{len(loader)} "
                f"samples={offset}",
                flush=True,
            )
    if offset != total or parallel is None or residual is None or masks is None:
        raise RuntimeError(f"Component extraction saw {offset}/{total} samples.")
    for component in COMPONENTS:
        metrics = _reference_metrics(
            pooled[component],
            reference=reference,
            device=device,
            chunk_size=search_chunk_size,
        )
        for name, values in metrics.items():
            metadata[f"{component}_{name}"] = values
    return {
        "parallel": parallel,
        "residual": residual,
        "masks": masks,
        "pooled": pooled,
        "metadata": pd.DataFrame(metadata),
        "edit_fingerprint": edit_fingerprint,
    }


def _matching_features(
    frame: pd.DataFrame,
    component: str,
) -> np.ndarray:
    norm = frame[f"{component}_norm"].to_numpy(dtype=np.float64)
    distance = frame[f"{component}_distance_percentile"].to_numpy(
        dtype=np.float64
    )
    cosine = frame[f"{component}_maximum_cosine"].to_numpy(dtype=np.float64)
    return np.column_stack(
        [
            2.0 * frame["anchor_atom_count"].to_numpy(dtype=np.float64),
            2.0 * frame["target_active_count"].to_numpy(dtype=np.float64),
            frame["decoder_active_count"].to_numpy(dtype=np.float64),
            np.log(norm + 1e-6) / 0.20,
            distance / 0.05,
            cosine / 0.05,
        ]
    )


def build_matched_derangement(
    frame: pd.DataFrame,
    *,
    component: str,
    seed: int,
    jitter_scale: float,
) -> np.ndarray:
    """Return a class-preserving bijection with no fixed points."""

    if component not in COMPONENTS:
        raise ValueError(f"Unsupported component={component!r}.")
    permutation = np.full(frame.shape[0], -1, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    for reaction_class in sorted(frame["reaction_class"].unique().tolist()):
        indices = frame.index[
            frame["reaction_class"].eq(reaction_class)
        ].to_numpy(dtype=np.int64)
        if indices.size < 2:
            raise RuntimeError(
                f"Reaction class {reaction_class} has fewer than two samples."
            )
        features = _matching_features(frame.loc[indices], component)
        difference = features[:, None, :] - features[None, :, :]
        cost = np.square(difference).sum(axis=2)
        jitter = rng.gumbel(size=cost.shape) * float(jitter_scale)
        cost = cost + jitter
        np.fill_diagonal(cost, 1e12)
        rows, columns = linear_sum_assignment(cost)
        permutation[indices[rows]] = indices[columns]
    if np.any(permutation < 0):
        raise RuntimeError("Derangement assignment left unassigned samples.")
    if np.unique(permutation).size != frame.shape[0]:
        raise RuntimeError("Derangement is not a bijection.")
    if np.any(permutation == np.arange(frame.shape[0])):
        raise RuntimeError("Derangement contains fixed points.")
    source_class = frame["reaction_class"].to_numpy(dtype=np.int64)
    if not np.array_equal(source_class, source_class[permutation]):
        raise RuntimeError("Derangement crossed reaction classes.")
    return permutation


def _balance_record(
    frame: pd.DataFrame,
    permutation: np.ndarray,
    *,
    component: str,
    permutation_index: int,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "component": component,
        "permutation_index": int(permutation_index),
        "is_bijection": bool(np.unique(permutation).size == len(permutation)),
        "fixed_points": int(np.sum(permutation == np.arange(len(permutation)))),
        "reaction_class_exact_fraction": float(
            np.mean(
                frame["reaction_class"].to_numpy()
                == frame["reaction_class"].to_numpy()[permutation]
            )
        ),
    }
    for name in (
        "anchor_atom_count",
        "target_active_count",
        "decoder_active_count",
        f"{component}_norm",
        f"{component}_distance_percentile",
        f"{component}_maximum_cosine",
    ):
        values = frame[name].to_numpy(dtype=np.float64)
        difference = np.abs(values - values[permutation])
        result[f"{name}_mean_abs_difference"] = float(difference.mean())
        result[f"{name}_median_abs_difference"] = float(np.median(difference))
        if name.endswith("_count"):
            result[f"{name}_exact_fraction"] = float(np.mean(difference == 0))
    return result


def _build_permutations(
    frame: pd.DataFrame,
    *,
    count: int,
    seed: int,
    jitter_scale: float,
) -> tuple[dict[str, list[np.ndarray]], pd.DataFrame]:
    permutations: dict[str, list[np.ndarray]] = {}
    balance: list[dict[str, Any]] = []
    for component_offset, component in enumerate(COMPONENTS):
        observed: set[bytes] = set()
        component_permutations: list[np.ndarray] = []
        attempt = 0
        while len(component_permutations) < int(count):
            permutation = build_matched_derangement(
                frame,
                component=component,
                seed=int(seed) + component_offset * 10000 + attempt,
                jitter_scale=jitter_scale,
            )
            attempt += 1
            key = permutation.tobytes()
            if key in observed:
                if attempt > 100:
                    raise RuntimeError("Could not generate distinct derangements.")
                continue
            observed.add(key)
            permutation_index = len(component_permutations)
            component_permutations.append(permutation)
            balance.append(
                _balance_record(
                    frame,
                    permutation,
                    component=component,
                    permutation_index=permutation_index,
                )
            )
        permutations[component] = component_permutations
    return permutations, pd.DataFrame(balance)


def _aggregate(sample_df: pd.DataFrame) -> pd.DataFrame:
    return (
        sample_df.groupby(["split", "variant"], as_index=False)
        .agg(
            num_samples=("sample_id", "count"),
            official_correct=("official_correct", "mean"),
            edit_pair_f1=("edit_pair_f1", "mean"),
            formed_f1=("formed_f1", "mean"),
            broken_f1=("broken_f1", "mean"),
            center_atom_f1=("center_atom_f1", "mean"),
            invalid_output=("invalid_output", "mean"),
        )
        .sort_values("variant")
        .reset_index(drop=True)
    )


def _paired_bootstrap(
    matched: np.ndarray,
    shuffled_mean: np.ndarray,
    *,
    reps: int,
    seed: int,
) -> dict[str, Any]:
    delta = np.asarray(matched, dtype=np.float64) - np.asarray(
        shuffled_mean, dtype=np.float64
    )
    rng = np.random.default_rng(int(seed))
    values: list[np.ndarray] = []
    remaining = int(reps)
    while remaining > 0:
        chunk = min(500, remaining)
        indices = rng.integers(0, delta.size, size=(chunk, delta.size))
        values.append(delta[indices].mean(axis=1))
        remaining -= chunk
    bootstrap = np.concatenate(values)
    return {
        "matched_mean": float(np.mean(matched)),
        "mean_over_shuffled_endpoints": float(np.mean(shuffled_mean)),
        "matched_minus_shuffled_mean": float(delta.mean()),
        "ci95_low": float(np.quantile(bootstrap, 0.025)),
        "ci95_high": float(np.quantile(bootstrap, 0.975)),
        "bootstrap_reps": int(reps),
    }


def _residualize(values: np.ndarray, controls: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    controls = np.asarray(controls, dtype=np.float64)
    mean = controls.mean(axis=0)
    std = controls.std(axis=0)
    keep = std > 1e-8
    standardized = (controls[:, keep] - mean[keep]) / std[keep]
    design = np.column_stack([np.ones(controls.shape[0]), standardized])
    gram = design.T @ design
    ridge = 1e-6 * np.eye(gram.shape[0], dtype=np.float64)
    ridge[0, 0] = 0.0
    coefficients = np.linalg.solve(gram + ridge, design.T @ values)
    residual = values - design @ coefficients
    residual -= residual.mean(axis=0, keepdims=True)
    scale = residual.std(axis=0, keepdims=True)
    return residual[:, (scale > 1e-8).ravel()] / scale[:, (scale > 1e-8).ravel()]


def _linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    cross = x.transpose(0, 1) @ y
    xx = x.transpose(0, 1) @ x
    yy = y.transpose(0, 1) @ y
    numerator = cross.square().sum()
    denominator = (xx.square().sum() * yy.square().sum()).sqrt().clamp_min(1e-12)
    return float((numerator / denominator).item())


def _stratified_random_permutation(
    frame: pd.DataFrame,
    rng: np.random.Generator,
) -> np.ndarray:
    anchor_bin = frame["anchor_atom_count"].to_numpy(dtype=np.int64) // 4
    reaction_class = frame["reaction_class"].to_numpy(dtype=np.int64)
    permutation = np.arange(frame.shape[0], dtype=np.int64)
    for cls in np.unique(reaction_class):
        for atom_bin in np.unique(anchor_bin[reaction_class == cls]):
            indices = np.where(
                (reaction_class == cls) & (anchor_bin == atom_bin)
            )[0]
            if indices.size > 1:
                permutation[indices] = rng.permutation(indices)
    return permutation


def _decoder_free_kernel_test(
    bank: Mapping[str, Any],
    *,
    device: torch.device,
    reps: int,
    seed: int,
) -> dict[str, Any]:
    frame = bank["metadata"]
    classes = frame["reaction_class"].to_numpy(dtype=np.int64)
    one_hot = np.eye(int(classes.max()) + 1, dtype=np.float64)[classes]
    controls = np.column_stack(
        [
            bank["pooled"]["s0"],
            one_hot,
            frame[
                ["anchor_atom_count", "target_active_count", "decoder_active_count"]
            ].to_numpy(dtype=np.float64),
        ]
    )
    y_np = _residualize(bank["edit_fingerprint"], controls)
    x_np = {
        component: _residualize(bank["pooled"][component], controls)
        for component in COMPONENTS
    }
    y = torch.from_numpy(y_np.astype(np.float32)).to(device)
    x = {
        component: torch.from_numpy(values.astype(np.float32)).to(device)
        for component, values in x_np.items()
    }
    observed = {component: _linear_cka(x[component], y) for component in COMPONENTS}
    observed_difference = observed["residual"] - observed["parallel"]
    exceed = {component: 0 for component in COMPONENTS}
    exceed_difference = 0
    null_sum = {component: 0.0 for component in COMPONENTS}
    rng = np.random.default_rng(int(seed))
    for _ in range(int(reps)):
        permutation = _stratified_random_permutation(frame, rng)
        y_permuted = y[torch.from_numpy(permutation).to(device=device)]
        values = {
            component: _linear_cka(x[component], y_permuted)
            for component in COMPONENTS
        }
        for component in COMPONENTS:
            null_sum[component] += values[component]
            exceed[component] += int(values[component] >= observed[component])
        exceed_difference += int(
            values["residual"] - values["parallel"] >= observed_difference
        )
    return {
        "kind": "decoder_free_partial_linear_CKA_permutation_test",
        "decoder_called": False,
        "reaction_prediction_model_or_probe_fitted": False,
        "edit_fingerprint": (
            "permutation-invariant histogram of ground-truth bond-type transitions"
        ),
        "controls_partialled_linearly": [
            "masked-pooled S0",
            "reaction class",
            "anchor atom count",
            "target active count",
            "decoder active count",
        ],
        "permutation_strata": "reaction class x floor(anchor atom count / 4)",
        "permutation_reps": int(reps),
        "parallel_partial_linear_cka": float(observed["parallel"]),
        "residual_partial_linear_cka": float(observed["residual"]),
        "residual_minus_parallel_cka": float(observed_difference),
        "parallel_permutation_p": float((exceed["parallel"] + 1) / (reps + 1)),
        "residual_permutation_p": float((exceed["residual"] + 1) / (reps + 1)),
        "residual_minus_parallel_permutation_p": float(
            (exceed_difference + 1) / (reps + 1)
        ),
        "parallel_null_mean": float(null_sum["parallel"] / reps),
        "residual_null_mean": float(null_sum["residual"] / reps),
        "scope": (
            "decoder-free association with edit type, not molecular top-1 or "
            "a proof of causal semantics"
        ),
    }


def _manifold_diagnostics(
    pooled_candidates: Mapping[str, np.ndarray],
    *,
    reference: Mapping[str, np.ndarray],
    device: torch.device,
    chunk_size: int,
    split: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for variant, raw in pooled_candidates.items():
        metrics = _reference_metrics(
            raw,
            reference=reference,
            device=device,
            chunk_size=chunk_size,
        )
        rows.append(
            {
                "split": split,
                "variant": variant,
                "num_samples": int(raw.shape[0]),
                "nearest_distance_mean": float(metrics["nearest_distance"].mean()),
                "distance_percentile_mean": float(
                    metrics["distance_percentile"].mean()
                ),
                "raw_norm_mean": float(metrics["raw_norm"].mean()),
                "norm_percentile_mean": float(metrics["norm_percentile"].mean()),
                "maximum_cosine_mean": float(metrics["maximum_cosine"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("variant").reset_index(drop=True)


@torch.no_grad()
def _evaluate(args: argparse.Namespace) -> None:
    split = str(args.split).lower()
    output_root = args.output_dir.resolve()
    split_dir = output_root / split
    if split_dir.exists() and any(split_dir.iterdir()):
        raise RuntimeError(f"Refusing to overwrite non-empty {split_dir}.")
    split_dir.mkdir(parents=True, exist_ok=True)
    lock_path = output_root / "validation_lock.json"
    checkpoint = args.checkpoint.resolve()
    reference_path = args.reference.resolve()
    if split == "test":
        if not lock_path.exists():
            raise RuntimeError("Validation lock is required before test.")
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        if lock.get("status") != "locked_on_validation":
            raise RuntimeError("Invalid validation lock.")
        if str(lock["checkpoint_sha256"]) != file_sha256(checkpoint):
            raise RuntimeError("Checkpoint differs from validation lock.")
        if str(lock["reference_sha256"]) != file_sha256(reference_path):
            raise RuntimeError("Manifold reference differs from validation lock.")
        if int(lock["num_permutations_per_component"]) != int(
            args.num_permutations
        ):
            raise RuntimeError("Permutation count differs from validation lock.")
        if int(lock["base_seed"]) != int(args.seed):
            raise RuntimeError("Base seed differs from validation lock.")
        if not math.isclose(
            float(lock["jitter_scale"]),
            float(args.jitter_scale),
            rel_tol=0.0,
            abs_tol=1e-15,
        ):
            raise RuntimeError("Matching jitter differs from validation lock.")
        if int(lock["bootstrap_reps"]) != int(args.bootstrap_reps):
            raise RuntimeError("Bootstrap count differs from validation lock.")
        if int(lock["kernel_permutation_reps"]) != int(
            args.kernel_permutation_reps
        ):
            raise RuntimeError(
                "Kernel permutation count differs from validation lock."
            )

    started = time.monotonic()
    device = torch.device(args.device)
    model, _ = load_model(checkpoint, device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    digest_before = _model_parameter_digest(model)
    reference = np.load(reference_path)
    bank = _extract_bank(
        model=model,
        split=split,
        h5_root=args.h5_root.resolve(),
        reference=reference,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        search_chunk_size=args.search_chunk_size,
    )
    frame: pd.DataFrame = bank["metadata"]
    permutations, balance = _build_permutations(
        frame,
        count=args.num_permutations,
        seed=args.seed,
        jitter_scale=args.jitter_scale,
    )
    balance.to_csv(split_dir / "matching_balance.csv", index=False)
    np.savez_compressed(
        split_dir / "permutations.npz",
        **{
            f"{component}_{index}": permutation
            for component, component_permutations in permutations.items()
            for index, permutation in enumerate(component_permutations)
        },
    )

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
    pooled_chunks: dict[str, list[np.ndarray]] = {}
    offset = 0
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
        decomposition = canonical_decomposition(
            state["s0_bld"],
            state["s1_bld"],
            state["target_bld"],
            state["flow_mask_bld"],
            epsilon=EPSILON,
        )
        batch_n = int(state["s0_bld"].shape[0])
        sample_ids = np.arange(offset, offset + batch_n, dtype=np.int64)
        endpoints: dict[str, torch.Tensor] = {
            "no_update": state["s0_bld"],
            "parallel_matched": state["s0_bld"] + decomposition.delta_parallel,
            "residual_matched": state["s0_bld"] + decomposition.delta_perp,
            "full": state["s1_bld"],
        }
        for component in COMPONENTS:
            for permutation_index, permutation in enumerate(permutations[component]):
                donor_ids = permutation[sample_ids]
                donor_component = torch.from_numpy(
                    bank[component][donor_ids]
                ).to(device=device, dtype=state["s0_bld"].dtype)
                endpoints[
                    f"{component}_swap_{permutation_index:02d}"
                ] = state["s0_bld"] + donor_component
        decoded = {
            variant: _decode_endpoint_state(state, endpoint)
            for variant, endpoint in endpoints.items()
        }
        for variant, endpoint in endpoints.items():
            pooled_chunks.setdefault(variant, []).append(
                masked_mean_pool(
                    endpoint - state["s0_bld"], decomposition.mask
                )
                .float()
                .cpu()
                .numpy()
            )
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
        if batch_index == 0 or (batch_index + 1) % 5 == 0:
            print(
                f"decode split={split} batches={batch_index + 1}/{len(loader)} "
                f"samples={offset} variants={len(endpoints)}",
                flush=True,
            )
    if offset != len(dataset):
        raise RuntimeError(f"Evaluation saw {offset}/{len(dataset)} samples.")
    sample_df = pd.DataFrame(rows).sort_values(
        ["variant", "sample_id"]
    ).reset_index(drop=True)
    sample_df.to_csv(split_dir / "sample_metrics.csv.gz", index=False)
    aggregate = _aggregate(sample_df)
    aggregate.to_csv(split_dir / "aggregate_metrics.csv", index=False)

    paired: dict[str, Any] = {}
    for component in COMPONENTS:
        matched = (
            sample_df[sample_df["variant"].eq(f"{component}_matched")]
            .sort_values("sample_id")["official_correct"]
            .to_numpy(dtype=np.float64)
        )
        swap_rows: list[np.ndarray] = []
        per_permutation: list[dict[str, Any]] = []
        for permutation_index in range(int(args.num_permutations)):
            variant = f"{component}_swap_{permutation_index:02d}"
            values = (
                sample_df[sample_df["variant"].eq(variant)]
                .sort_values("sample_id")["official_correct"]
                .to_numpy(dtype=np.float64)
            )
            swap_rows.append(values)
            per_permutation.append(
                {
                    "permutation_index": permutation_index,
                    "top1": float(values.mean()),
                    "matched_minus_this_permutation": float(
                        matched.mean() - values.mean()
                    ),
                }
            )
        swap_matrix = np.stack(swap_rows, axis=0)
        paired[component] = {
            **_paired_bootstrap(
                matched,
                swap_matrix.mean(axis=0),
                reps=args.bootstrap_reps,
                seed=args.seed + (0 if component == "parallel" else 1),
            ),
            "per_permutation": per_permutation,
        }

    pooled_candidates = {
        variant: np.concatenate(chunks, axis=0)
        for variant, chunks in pooled_chunks.items()
    }
    manifold = _manifold_diagnostics(
        pooled_candidates,
        reference=reference,
        device=device,
        chunk_size=args.search_chunk_size,
        split=split,
    )
    manifold.to_csv(split_dir / "manifold_diagnostics.csv", index=False)
    decoder_free = _decoder_free_kernel_test(
        bank,
        device=device,
        reps=args.kernel_permutation_reps,
        seed=args.seed + 20000,
    )
    digest_after = _model_parameter_digest(model)
    if digest_after != digest_before:
        raise RuntimeError("Frozen model parameters changed.")

    summary = {
        "status": "complete",
        "kind": "matched_component_swap_and_decoder_free_kernel_control",
        "split": split,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "manifold_reference": str(reference_path),
        "manifold_reference_sha256": file_sha256(reference_path),
        "num_samples": int(len(dataset)),
        "num_permutations_per_component": int(args.num_permutations),
        "matching": {
            "assignment": "class-preserving minimum-cost Hungarian derangement",
            "bijection": True,
            "component_marginal_distribution_exactly_preserved": True,
            "fixed_points": 0,
            "matching_features": [
                "anchor atom count",
                "target active count",
                "decoder active count",
                "component norm",
                "train-reference manifold distance percentile",
                "maximum cosine to train realized displacement",
            ],
            "reaction_prediction_correctness_used_for_matching": False,
            "jitter_scale": float(args.jitter_scale),
        },
        "aggregate_metrics": aggregate.to_dict(orient="records"),
        "paired_matched_minus_shuffled": paired,
        "matching_balance": balance.to_dict(orient="records"),
        "manifold_diagnostics": manifold.to_dict(orient="records"),
        "decoder_free_kernel_control": decoder_free,
        "frozen_model_parameter_sha256_before": digest_before,
        "frozen_model_parameter_sha256_after": digest_after,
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
            "checkpoint_sha256": file_sha256(checkpoint),
            "reference_sha256": file_sha256(reference_path),
            "validation_summary": str(summary_path),
            "validation_summary_sha256": file_sha256(summary_path),
            "num_permutations_per_component": int(args.num_permutations),
            "base_seed": int(args.seed),
            "jitter_scale": float(args.jitter_scale),
            "bootstrap_reps": int(args.bootstrap_reps),
            "kernel_permutation_reps": int(args.kernel_permutation_reps),
            "primary_test_contrast": (
                "residual_matched top-1 minus per-sample mean top-1 over "
                "five matched residual derangements"
            ),
            "secondary_test_contrast": (
                "parallel_matched top-1 minus per-sample mean top-1 over "
                "five matched parallel derangements"
            ),
            "test_data_used_by_this_workflow_before_lock": False,
            "prior_fixed_checkpoint_test_results_known": True,
            "interpretation": (
                "A matched-over-shuffled advantage demonstrates sample-specific "
                "component-anchor compatibility beyond marginal decoder preference; "
                "it does not by itself distinguish chemical semantics from other "
                "sample-specific manifold compatibility."
            ),
        }
        _dump(lock, lock_path)
    print(json.dumps(summary, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Matched component-swap control for decoder artifacts."
    )
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--search-chunk-size", type=int, default=128)
    parser.add_argument("--num-permutations", type=int, default=5)
    parser.add_argument("--jitter-scale", type=float, default=0.05)
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--kernel-permutation-reps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260801)
    return parser.parse_args()


def main() -> None:
    _evaluate(parse_args())


if __name__ == "__main__":
    main()
