from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
try:
    from scipy.stats import binomtest
except ImportError:  # scipy<1.7 on the submitted-model environment
    from scipy.stats import binom_test as _legacy_binom_test

    def binomtest(k: int, *, n: int, p: float, alternative: str) -> Any:
        class _Result:
            def __init__(self, value: float) -> None:
                self.pvalue = value

        return _Result(float(_legacy_binom_test(k, n=n, p=p, alternative=alternative)))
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
    canonical_decomposition,
    file_sha256,
)


VARIANTS = (
    "s0",
    "z_target",
    "original_parallel",
    "original_residual",
    "mapped_endpoint",
    "mapped_parallel",
    "mapped_residual",
    "s1",
)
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
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def _model_parameter_digest(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode("utf-8"))
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _load_weight(path: Path, device: torch.device) -> torch.Tensor:
    payload = np.load(path)
    if "weight" not in payload.files:
        raise RuntimeError(f"Expected zero-preserving linear weight in {path}.")
    weight = torch.from_numpy(payload["weight"]).to(device=device)
    if weight.ndim != 2 or weight.shape[0] != weight.shape[1]:
        raise RuntimeError(f"Unexpected transform shape: {tuple(weight.shape)}")
    return weight


def _apply_map(
    target_axis: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    mapped = target_axis @ weight
    active = mask.to(dtype=torch.bool)
    if active.shape[-1] == 1:
        active = active.expand_as(target_axis)
    return torch.where(active, mapped, torch.zeros_like(target_axis))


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
    chunks: list[np.ndarray] = []
    remaining = int(reps)
    while remaining > 0:
        chunk = min(500, remaining)
        indices = rng.integers(0, delta.size, size=(chunk, delta.size))
        chunks.append(delta[indices].mean(axis=1))
        remaining -= chunk
    bootstrap = np.concatenate(chunks)
    binary_inputs = bool(
        np.isin(left, (0.0, 1.0)).all()
        and np.isin(right, (0.0, 1.0)).all()
    )
    left_only = int(np.sum((left == 1) & (right == 0))) if binary_inputs else None
    right_only = int(np.sum((left == 0) & (right == 1))) if binary_inputs else None
    discordant = (left_only + right_only) if binary_inputs else None
    return {
        "mean_difference": float(delta.mean()),
        "ci95_low": float(np.quantile(bootstrap, 0.025)),
        "ci95_high": float(np.quantile(bootstrap, 0.975)),
        "bootstrap_reps": int(reps),
        "mcnemar_left_only_correct": left_only,
        "mcnemar_right_only_correct": right_only,
        "mcnemar_exact_two_sided_p": (
            float(
                binomtest(
                    left_only,
                    n=discordant,
                    p=0.5,
                    alternative="two-sided",
                ).pvalue
            )
            if binary_inputs and discordant is not None and discordant > 0
            else (1.0 if binary_inputs else None)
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


def _mean(values: list[np.ndarray]) -> float:
    return float(np.concatenate(values).mean())


@torch.no_grad()
def evaluate(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.resolve()
    split = str(args.split).lower()
    split_dir = output_dir / split
    if split_dir.exists() and any(split_dir.iterdir()):
        raise RuntimeError(f"Refusing to overwrite non-empty directory: {split_dir}")

    transform = args.transform.resolve()
    fit_summary_path = args.fit_summary.resolve()
    checkpoint = args.checkpoint.resolve()
    fit_summary = json.loads(fit_summary_path.read_text(encoding="utf-8"))
    if file_sha256(transform) != str(fit_summary["transform_sha256"]):
        raise RuntimeError("Transform hash does not match fit summary.")
    if file_sha256(checkpoint) != str(fit_summary["checkpoint_sha256"]):
        raise RuntimeError("Checkpoint hash does not match the transform fit.")
    if bool(fit_summary.get("reaction_prediction_labels_used_for_fit", True)):
        raise RuntimeError("Mapped-axis audit requires a label-free transform.")
    if not bool(fit_summary.get("zero_displacement_maps_exactly_to_zero", False)):
        raise RuntimeError("Mapped-axis audit requires T(0)=0.")
    if not bool(fit_summary.get("source_S0_not_an_input_to_fitted_map", False)):
        raise RuntimeError("Mapped-axis audit requires a displacement-only map.")

    lock_path = output_dir / "validation_lock.json"
    if split == "test":
        if not lock_path.exists():
            raise RuntimeError("Validation lock is required before test evaluation.")
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        if lock.get("status") != "locked_on_validation":
            raise RuntimeError("Invalid validation lock.")
        if str(lock["transform_sha256"]) != file_sha256(transform):
            raise RuntimeError("Validation lock transform mismatch.")

    split_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model, _ = load_model(checkpoint, device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    digest_before = _model_parameter_digest(model)
    weight = _load_weight(transform, device)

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
    geometry: dict[str, list[np.ndarray]] = {
        "original_cosine": [],
        "mapped_cosine": [],
        "original_perp_fraction": [],
        "mapped_perp_fraction": [],
        "mapped_axis_over_delta_norm": [],
        "mapped_endpoint_error_over_delta_norm": [],
        "original_reconstruction_error": [],
        "mapped_reconstruction_error": [],
        "original_orthogonality_error": [],
        "mapped_orthogonality_error": [],
    }
    offset = 0
    started = time.monotonic()
    for batch_index, batch_cpu_raw in enumerate(loader):
        batch_cpu = {
            key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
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

        s0 = state["s0_bld"]
        s1 = state["s1_bld"]
        z_target = state["target_bld"]
        mask = state["flow_mask_bld"]
        target_axis = z_target - s0
        mapped_axis = _apply_map(target_axis, mask, weight)
        mapped_endpoint = s0 + mapped_axis

        original = canonical_decomposition(s0, s1, z_target, mask)
        mapped = canonical_decomposition(s0, s1, mapped_endpoint, mask)
        endpoints = {
            "s0": s0,
            "z_target": z_target,
            "original_parallel": s0 + original.delta_parallel,
            "original_residual": s0 + original.delta_perp,
            "mapped_endpoint": mapped_endpoint,
            "mapped_parallel": s0 + mapped.delta_parallel,
            "mapped_residual": s0 + mapped.delta_perp,
            "s1": s1,
        }
        decoded = {
            variant: _decode_endpoint_state(state, endpoint)
            for variant, endpoint in endpoints.items()
        }

        delta_norm = mapped.delta_norm.clamp_min(1e-8)
        active = mapped.mask.to(dtype=mapped_axis.dtype)
        mapped_axis_norm = (mapped_axis * active).square().sum((1, 2)).sqrt()
        mapped_error_norm = (
            ((mapped_endpoint - s1) * active).square().sum((1, 2)).sqrt()
        )
        geometry["original_cosine"].append(original.cosine.cpu().numpy())
        geometry["mapped_cosine"].append(mapped.cosine.cpu().numpy())
        geometry["original_perp_fraction"].append(
            (original.perp_norm / original.delta_norm.clamp_min(1e-8)).cpu().numpy()
        )
        geometry["mapped_perp_fraction"].append(
            (mapped.perp_norm / delta_norm).cpu().numpy()
        )
        geometry["mapped_axis_over_delta_norm"].append(
            (mapped_axis_norm / delta_norm).cpu().numpy()
        )
        geometry["mapped_endpoint_error_over_delta_norm"].append(
            (mapped_error_norm / delta_norm).cpu().numpy()
        )
        geometry["original_reconstruction_error"].append(
            original.reconstruction_error.cpu().numpy()
        )
        geometry["mapped_reconstruction_error"].append(
            mapped.reconstruction_error.cpu().numpy()
        )
        geometry["original_orthogonality_error"].append(
            original.orthogonality_error.cpu().numpy()
        )
        geometry["mapped_orthogonality_error"].append(
            mapped.orthogonality_error.cpu().numpy()
        )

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
                f"mapped-axis split={split} batches={batch_index + 1}/{len(loader)} "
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
    pd.DataFrame(aggregate).to_csv(split_dir / "aggregate_metrics.csv", index=False)
    indexed = {
        variant: (
            sample_df[sample_df["variant"].eq(variant)]
            .sort_values("sample_id")
            .set_index("sample_id")
        )
        for variant in VARIANTS
    }
    def official(variant: str) -> np.ndarray:
        return indexed[variant]["official_correct"].to_numpy()

    contrasts = {
        "original_residual_minus_parallel": _bootstrap_difference(
            official("original_residual"),
            official("original_parallel"),
            reps=args.bootstrap_reps,
            seed=args.seed,
        ),
        "mapped_residual_minus_parallel": _bootstrap_difference(
            official("mapped_residual"),
            official("mapped_parallel"),
            reps=args.bootstrap_reps,
            seed=args.seed + 1,
        ),
        "mapped_gap_minus_original_gap": _bootstrap_difference(
            official("mapped_residual") - official("mapped_parallel"),
            official("original_residual") - official("original_parallel"),
            reps=args.bootstrap_reps,
            seed=args.seed + 2,
        ),
        "mapped_endpoint_minus_z_target": _bootstrap_difference(
            official("mapped_endpoint"),
            official("z_target"),
            reps=args.bootstrap_reps,
            seed=args.seed + 3,
        ),
        "mapped_residual_minus_original_residual": _bootstrap_difference(
            official("mapped_residual"),
            official("original_residual"),
            reps=args.bootstrap_reps,
            seed=args.seed + 4,
        ),
        "mapped_parallel_minus_original_parallel": _bootstrap_difference(
            official("mapped_parallel"),
            official("original_parallel"),
            reps=args.bootstrap_reps,
            seed=args.seed + 5,
        ),
    }

    digest_after = _model_parameter_digest(model)
    if digest_after != digest_before:
        raise RuntimeError("Frozen model parameters changed during evaluation.")
    top1 = {row["variant"]: float(row["official_correct"]) for row in aggregate}
    geometry_summary = {name: _mean(values) for name, values in geometry.items()}
    geometry_summary.update(
        {
            "max_original_reconstruction_error": float(
                np.concatenate(geometry["original_reconstruction_error"]).max()
            ),
            "max_mapped_reconstruction_error": float(
                np.concatenate(geometry["mapped_reconstruction_error"]).max()
            ),
            "max_original_orthogonality_error": float(
                np.concatenate(geometry["original_orthogonality_error"]).max()
            ),
            "max_mapped_orthogonality_error": float(
                np.concatenate(geometry["mapped_orthogonality_error"]).max()
            ),
        }
    )
    summary = {
        "status": "complete",
        "kind": "frozen_decoder_label_free_mapped_reference_axis_decomposition",
        "split": split,
        "num_samples": int(len(dataset)),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "transform": str(transform),
        "transform_sha256": file_sha256(transform),
        "fit_summary": str(fit_summary_path),
        "fit_split": fit_summary["fit_split"],
        "map": fit_summary["map"],
        "decoder_and_model_frozen": True,
        "reaction_prediction_labels_used_to_fit_transform": False,
        "source_S0_used_to_fit_transform": False,
        "zero_preserving_transform": True,
        "reference_axis_definition": "a=T(g)=gW; project realized delta onto a",
        "aggregate_metrics": aggregate,
        "top1": top1,
        "paired_top1_contrasts": contrasts,
        "geometry": geometry_summary,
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
            "transform_sha256": file_sha256(transform),
            "fit_summary_sha256": file_sha256(fit_summary_path),
            "validation_summary": str(summary_path),
            "validation_summary_sha256": file_sha256(summary_path),
            "map_selection": "none; prespecified zero-preserving OLS map",
            "primary_test_contrast": "mapped_residual minus mapped_parallel top-1",
            "interpretation": (
                "Tests whether residual-over-parallel ordering persists when the "
                "reference axis is replaced by a label-free train-latent map toward S1."
            ),
        }
        _dump(lock, lock_path)
    print(json.dumps(summary, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Frozen-decoder decomposition around a label-free, zero-preserving mapped axis."
        )
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--transform", type=Path, required=True)
    parser.add_argument("--fit-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260803)
    return parser.parse_args()


def main() -> None:
    evaluate(parse_args())


if __name__ == "__main__":
    main()
