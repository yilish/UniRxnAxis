from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.rebuttal_444.protocol import (  # noqa: E402
    C_GRID,
    LOCKED_STATUS,
    STATE_ORDER,
    file_sha256,
)


STATE_PREFIX = {
    "no_update": "s0",
    "parallel_only": "smid",
    "residual_only": "residual",
    "full": "s1",
    "target_encoder_oracle": "z_target",
}
STATE_DISPLAY = {
    "no_update": r"$S_0$",
    "parallel_only": r"$S_{\mathrm{mid}}$",
    "residual_only": r"$S_{\mathrm{res}}$",
    "full": r"$S_1$",
    "target_encoder_oracle": r"$z_{\mathrm{target}}$",
}
STATE_COLORS = {
    "no_update": "#666666",
    "parallel_only": "#0072B2",
    "residual_only": "#D55E00",
    "full": "#009E73",
    "target_encoder_oracle": "#CC79A7",
}
REPORT_METRIC_MAP = {
    "official_exact_match": "top1",
    "edit_pair_f1": "edit_f1",
    "formed_f1": "formed_f1",
    "broken_f1": "broken_f1",
    "center_atom_f1": "center_f1",
    "invalid_rate": "invalid_rate",
}
CI_METRIC_MAP = {
    "official_correct": "top1",
    "edit_pair_f1": "edit_f1",
    "formed_f1": "formed_f1",
    "broken_f1": "broken_f1",
    "center_atom_f1": "center_f1",
    "invalid_output": "invalid_rate",
}
GEOMETRY_FIELDS = (
    "rho",
    "cosine",
    "parallel_fraction",
    "perp_fraction",
)
CONFIRMATION_SEEDS = (42, 43, 44)
PLOT_RANGES = {
    "accuracy_and_f1_y": (0.0, 1.0),
    "target_axis_c_x": (-0.05, 2.05),
    "lambda_align_log_x": (0.02, 4.0),
    "exec_ratio_x": (0.0, 2.0),
    "residual_advantage_y": (-1.0, 1.0),
}
PAIRED_CONTRAST_COLUMNS = {
    "residual_minus_smid": ("residual_top1", "smid_top1"),
    "s1_minus_residual": ("s1_top1", "residual_top1"),
    "z_target_minus_smid": ("z_target_top1", "smid_top1"),
}
REPRODUCIBILITY_SOURCE_FILES = (
    "experiments/rebuttal_444/protocol.py",
    "experiments/rebuttal_444/run.py",
    "experiments/rebuttal_444/finalize.py",
    "experiments/rebuttal_444/workflow.py",
    "experiments/rebuttal_444/train_alignment_snapshot.py",
    "experiments/rebuttal_444/test_protocol.py",
    "experiments/rebuttal_444/test_finalize.py",
    "analysis/readout/common.py",
    "analysis/readout/eval_parallel_vs_residual.py",
    "analysis/readout/intermediate_state_decode.py",
    "analysis/readout/paper_results_polish.py",
    "analysis/readout/rebuttal_phase1.py",
    "analysis/readout/selective_ablation.py",
    "analysis/readout/target_encoder_oracle_audit.py",
    "data/dataset_h5.py",
    "models/urf_model.py",
    "models/molecule_nerf.py",
    "train_urf.py",
    "utils/data_utils.py",
    "utils/save_checkpoint.py",
    "utils/seed.py",
)


def _json_load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_dump(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _record_command(run_dir: Path, arguments: Sequence[str | Path]) -> None:
    record = {
        "timestamp_unix": time.time(),
        "cwd": str(ROOT),
        "argv": [str(value) for value in arguments],
        "command": subprocess.list2cmdline(
            [str(value) for value in arguments]
        ),
        "orchestrator": "rebuttal_444_finalizer",
    }
    with (run_dir / "commands.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def _resolve(base: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _axis_variant(coefficient: float) -> str:
    return f"axis_c_{float(coefficient):g}"


def _metric_map(summary: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {
        str(row["variant"]): row
        for row in summary["aggregate_metrics"]
    }


def _load_evaluation(path: Path, split: str) -> dict[str, Any]:
    summary = _json_load(path)
    if str(summary.get("split", "")).lower() != str(split).lower():
        raise RuntimeError(
            f"Evaluation split mismatch: expected={split}, path={path}"
        )
    checkpoint = Path(summary["checkpoint"]).resolve()
    if file_sha256(checkpoint) != str(summary["checkpoint_sha256"]):
        raise RuntimeError(f"Evaluation checkpoint hash mismatch: {path}")
    observed_grid = tuple(float(value) for value in summary["axis_c_grid"])
    if observed_grid != tuple(C_GRID):
        raise RuntimeError(f"Unlocked c-grid in evaluation: {path}")
    required = set(STATE_ORDER).union(
        {_axis_variant(coefficient) for coefficient in C_GRID}
    )
    missing = sorted(required.difference(_metric_map(summary)))
    if missing:
        raise RuntimeError(f"Evaluation is missing variants {missing}: {path}")
    expected_ids = np.arange(int(summary["num_samples"]), dtype=np.int64)
    sample_path = path.parent / "sample_metrics.csv.gz"
    geometry_path = path.parent / "geometry_sample_metrics.csv.gz"
    if not sample_path.is_file() or not geometry_path.is_file():
        raise RuntimeError(
            f"Evaluation is missing per-sample artifacts: {path}"
        )
    sample_rows = pd.read_csv(
        sample_path,
        usecols=[
            "sample_id",
            "split",
            "variant",
            "pred_smiles",
            "gt_smiles",
        ],
    )
    if set(sample_rows["split"].astype(str).str.lower()) != {
        str(split).lower()
    }:
        raise RuntimeError(f"Per-sample prediction split mismatch: {sample_path}")
    for variant in sorted(required):
        variant_ids = (
            sample_rows[sample_rows["variant"].eq(variant)]["sample_id"]
            .sort_values()
            .to_numpy(dtype=np.int64)
        )
        if not np.array_equal(variant_ids, expected_ids):
            raise RuntimeError(
                f"Per-sample prediction coverage mismatch for "
                f"{variant}: {sample_path}"
            )
    geometry_ids = (
        pd.read_csv(geometry_path, usecols=["sample_id"])["sample_id"]
        .sort_values()
        .to_numpy(dtype=np.int64)
    )
    if not np.array_equal(geometry_ids, expected_ids):
        raise RuntimeError(
            f"Per-sample geometry coverage mismatch: {geometry_path}"
        )
    return summary


def _load_ci(summary_path: Path) -> pd.DataFrame:
    path = summary_path.parent / "bootstrap_ci.csv"
    frame = pd.read_csv(path)
    required = {"variant", "metric", "mean", "lower95", "upper95"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise RuntimeError(f"Bootstrap artifact missing columns {missing}: {path}")
    return frame


def _ci_values(
    ci: pd.DataFrame,
    *,
    variant: str,
    metric: str,
) -> dict[str, float]:
    rows = ci[
        ci["variant"].eq(variant)
        & ci["metric"].eq(metric)
    ]
    if len(rows) != 1:
        raise RuntimeError(
            f"Expected one bootstrap row for {variant}/{metric}; got {len(rows)}."
        )
    row = rows.iloc[0]
    return {
        "mean": float(row["mean"]),
        "lower95": float(row["lower95"]),
        "upper95": float(row["upper95"]),
    }


def _wide_evaluation_row(
    *,
    summary: Mapping[str, Any],
    summary_path: Path,
    label: str,
    seed: int,
    lambda_align: float,
    decoder_regime: str,
) -> dict[str, Any]:
    metrics = _metric_map(summary)
    ci = _load_ci(summary_path)
    row: dict[str, Any] = {
        "label": str(label),
        "split": str(summary["split"]).lower(),
        "seed": int(seed),
        "lambda_align": float(lambda_align),
        "decoder_regime": str(decoder_regime),
        "checkpoint": str(Path(summary["checkpoint"]).resolve()),
        "checkpoint_sha256": str(summary["checkpoint_sha256"]),
        "num_samples": int(summary["num_samples"]),
        "canonical_epsilon": float(summary["canonical_epsilon"]),
    }
    for variant in STATE_ORDER:
        prefix = STATE_PREFIX[variant]
        values = metrics[variant]
        for source, target in REPORT_METRIC_MAP.items():
            row[f"{prefix}_{target}"] = float(values[source])
        for source, target in CI_METRIC_MAP.items():
            values_ci = _ci_values(ci, variant=variant, metric=source)
            row[f"{prefix}_{target}_lower95"] = values_ci["lower95"]
            row[f"{prefix}_{target}_upper95"] = values_ci["upper95"]
    s1 = float(row["s1_top1"])
    residual = float(row["residual_top1"])
    smid = float(row["smid_top1"])
    row["exec_ratio"] = (
        float(row["z_target_top1"]) / s1 if s1 > 0.0 else math.nan
    )
    row["residual_recovery"] = residual / s1 if s1 > 0.0 else math.nan
    row["residual_advantage"] = residual - smid
    geometry = summary["geometry_summary"]
    for field in GEOMETRY_FIELDS:
        for statistic, value in geometry[field].items():
            row[f"{field}_{statistic}"] = float(value)
    for name, value in geometry["rho_fractions"].items():
        row[f"{name}_fraction"] = float(value)
    row["max_reconstruction_error"] = float(
        summary["max_reconstruction_error"]
    )
    row["max_orthogonality_error"] = float(
        summary["max_orthogonality_error"]
    )
    return row


def _axis_rows(
    *,
    summary: Mapping[str, Any],
    summary_path: Path,
    label: str,
    seed: int,
    lambda_align: float,
    decoder_regime: str,
) -> list[dict[str, Any]]:
    metrics = _metric_map(summary)
    ci = _load_ci(summary_path)
    rows: list[dict[str, Any]] = []
    for coefficient in C_GRID:
        variant = _axis_variant(coefficient)
        values = metrics[variant]
        row: dict[str, Any] = {
            "label": str(label),
            "split": str(summary["split"]).lower(),
            "seed": int(seed),
            "lambda_align": float(lambda_align),
            "decoder_regime": str(decoder_regime),
            "checkpoint": str(Path(summary["checkpoint"]).resolve()),
            "checkpoint_sha256": str(summary["checkpoint_sha256"]),
            "c": float(coefficient),
        }
        for source, target in REPORT_METRIC_MAP.items():
            row[target] = float(values[source])
        for source, target in CI_METRIC_MAP.items():
            values_ci = _ci_values(ci, variant=variant, metric=source)
            row[f"{target}_lower95"] = values_ci["lower95"]
            row[f"{target}_upper95"] = values_ci["upper95"]
        rows.append(row)
    best = max(rows, key=lambda value: (value["top1"], -value["c"]))
    for row in rows:
        row["best_validation_c"] = (
            float(best["c"])
            if str(summary["split"]).lower() == "val"
            else math.nan
        )
        row["is_best_validation_c"] = bool(
            str(summary["split"]).lower() == "val"
            and np.isclose(row["c"], best["c"])
        )
    return rows


def _collect_natural(
    specifications: Sequence[Mapping[str, Any]],
    *,
    base: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    wide_rows: list[dict[str, Any]] = []
    axis_rows: list[dict[str, Any]] = []
    seen: set[tuple[str, int, float]] = set()
    for specification in specifications:
        label = str(specification["label"])
        seed = int(specification["seed"])
        lambda_align = float(specification["lambda_align"])
        key = ("natural", seed, lambda_align)
        if key in seen:
            raise RuntimeError(f"Duplicate natural evaluation key: {key}")
        seen.add(key)
        for split, field in (
            ("val", "validation_summary"),
            ("test", "test_summary"),
        ):
            path = _resolve(base, specification[field])
            summary = _load_evaluation(path, split)
            wide_rows.append(
                _wide_evaluation_row(
                    summary=summary,
                    summary_path=path,
                    label=label,
                    seed=seed,
                    lambda_align=lambda_align,
                    decoder_regime="natural",
                )
            )
            axis_rows.extend(
                _axis_rows(
                    summary=summary,
                    summary_path=path,
                    label=label,
                    seed=seed,
                    lambda_align=lambda_align,
                    decoder_regime="natural",
                )
            )
    return pd.DataFrame(wide_rows), _attach_best_validation_c(
        pd.DataFrame(axis_rows)
    )


def _attach_best_validation_c(frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["label", "seed", "lambda_align", "decoder_regime"]
    validation = frame[frame["split"].eq("val")].sort_values(
        [*keys, "top1", "c"],
        ascending=[True, True, True, True, False, True],
    )
    best = (
        validation.drop_duplicates(keys, keep="first")
        [keys + ["c", "top1"]]
        .rename(
            columns={
                "c": "best_validation_c",
                "top1": "best_validation_top1",
            }
        )
    )
    output = frame.drop(
        columns=[
            "best_validation_c",
            "is_best_validation_c",
        ],
        errors="ignore",
    ).merge(best, on=keys, how="left", validate="many_to_one")
    if output["best_validation_c"].isna().any():
        raise RuntimeError("Could not propagate a best validation c.")
    output["is_best_validation_c"] = np.isclose(
        output["c"],
        output["best_validation_c"],
    )
    return output


def _collect_decoders(
    specifications: Sequence[Mapping[str, Any]],
    *,
    base: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    axis_rows: list[dict[str, Any]] = []
    seen: set[tuple[str, int, float]] = set()
    for specification in specifications:
        regime = str(specification["regime"]).upper()
        if regime not in {"A", "B"}:
            raise ValueError(f"Unsupported decoder regime={regime}.")
        label = str(specification["label"])
        seed = int(specification["seed"])
        lambda_align = float(specification["lambda_align"])
        key = (regime, seed, lambda_align)
        if key in seen:
            raise RuntimeError(f"Duplicate decoder evaluation key: {key}")
        seen.add(key)
        training_path = _resolve(base, specification["training_summary"])
        training = _json_load(training_path)
        if bool(training.get("test_metrics_read_during_training")):
            raise RuntimeError(f"Decoder training read test metrics: {training_path}")
        if not bool(
            training["frozen_parameter_verification"][
                "upstream_latents_bitwise_unchanged"
            ]
        ):
            raise RuntimeError(f"Upstream latent verification failed: {training_path}")
        adapted_checkpoint = Path(training["best_checkpoint"]).resolve()
        if file_sha256(adapted_checkpoint) != str(
            training["best_checkpoint_sha256"]
        ):
            raise RuntimeError(f"Decoder checkpoint hash mismatch: {training_path}")
        for split, natural_field, adapted_field in (
            (
                "val",
                "natural_validation_summary",
                "adapted_validation_summary",
            ),
            ("test", "natural_test_summary", "adapted_test_summary"),
        ):
            natural_path = _resolve(base, specification[natural_field])
            adapted_path = _resolve(base, specification[adapted_field])
            natural = _load_evaluation(natural_path, split)
            adapted = _load_evaluation(adapted_path, split)
            if str(adapted["checkpoint_sha256"]) != str(
                training["best_checkpoint_sha256"]
            ):
                raise RuntimeError(
                    f"Adapted evaluation does not use selected decoder: {adapted_path}"
                )
            if str(natural["checkpoint_sha256"]) != str(
                training["source_checkpoint_sha256"]
            ):
                raise RuntimeError(
                    f"Natural evaluation does not use decoder source: {natural_path}"
                )
            adapted_row = _wide_evaluation_row(
                summary=adapted,
                summary_path=adapted_path,
                label=label,
                seed=seed,
                lambda_align=lambda_align,
                decoder_regime=regime,
            )
            natural_metrics = _metric_map(natural)
            adapted_row.update(
                {
                    "selected_epoch": int(training["selected_epoch"]),
                    "selected_validation_objective": float(
                        training["selected_validation_objective"]
                    ),
                    "trainable_parameter_tensors": int(
                        training["trainable_parameter_tensors"]
                    ),
                    "trainable_parameter_elements": int(
                        training["trainable_parameter_elements"]
                    ),
                    "training_elapsed_seconds": float(
                        training["elapsed_seconds"]
                    ),
                    "natural_checkpoint": str(
                        Path(natural["checkpoint"]).resolve()
                    ),
                    "natural_checkpoint_sha256": str(
                        natural["checkpoint_sha256"]
                    ),
                    "natural_s1_top1": float(
                        natural_metrics["full"]["official_exact_match"]
                    ),
                    "natural_z_target_top1": float(
                        natural_metrics["target_encoder_oracle"][
                            "official_exact_match"
                        ]
                    ),
                }
            )
            for variant in STATE_ORDER:
                prefix = STATE_PREFIX[variant]
                for source, target in REPORT_METRIC_MAP.items():
                    adapted_row[f"natural_{prefix}_{target}"] = float(
                        natural_metrics[variant][source]
                    )
            adapted_row["s1_absolute_drop"] = (
                adapted_row["natural_s1_top1"] - adapted_row["s1_top1"]
            )
            adapted_row["qualified_decoder_executable_reference"] = bool(
                regime == "B"
                and adapted_row["exec_ratio"] >= 0.80
                and adapted_row["s1_absolute_drop"] <= 0.02
            )
            rows.append(adapted_row)
            axis_rows.extend(
                _axis_rows(
                    summary=adapted,
                    summary_path=adapted_path,
                    label=label,
                    seed=seed,
                    lambda_align=lambda_align,
                    decoder_regime=regime,
                )
            )
    return pd.DataFrame(rows), _attach_best_validation_c(
        pd.DataFrame(axis_rows)
    )


def _collect_manifold(
    specifications: Sequence[Mapping[str, Any]],
    *,
    base: Path,
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for specification in specifications:
        path = _resolve(base, specification["diagnostics"])
        summary_path = path.parent / "manifold_summary.json"
        if not summary_path.is_file():
            raise RuntimeError(
                f"Manifold evaluation summary is missing: {summary_path}"
            )
        summary = _json_load(summary_path)
        frame = pd.read_csv(path)
        expected_split = str(specification["split"]).lower()
        observed_splits = set(frame["split"].astype(str).str.lower())
        if observed_splits != {expected_split}:
            raise RuntimeError(f"Manifold split mismatch: {path}")
        if str(summary["split"]).lower() != expected_split:
            raise RuntimeError(
                f"Manifold summary split mismatch: {summary_path}"
            )
        checkpoint_sha256 = str(summary["checkpoint_sha256"])
        if set(frame["checkpoint_sha256"].astype(str)) != {
            checkpoint_sha256
        }:
            raise RuntimeError(
                f"Manifold summary checkpoint mismatch: {summary_path}"
            )
        reference = Path(summary["reference"]).resolve()
        if file_sha256(reference) != str(summary["reference_sha256"]):
            raise RuntimeError(
                f"Manifold reference hash mismatch: {summary_path}"
            )
        reference_summary_path = reference.parent / "reference_summary.json"
        if not reference_summary_path.is_file():
            raise RuntimeError(
                f"Manifold reference summary is missing: {reference}"
            )
        reference_summary = _json_load(reference_summary_path)
        if (
            str(reference_summary["split"]).lower() != "train"
            or Path(reference_summary["reference"]).resolve() != reference
            or str(reference_summary["reference_sha256"])
            != str(summary["reference_sha256"])
            or str(reference_summary["checkpoint_sha256"])
            != checkpoint_sha256
        ):
            raise RuntimeError(
                "Manifold reference is not a matching train-only index: "
                f"{reference_summary_path}"
            )
        sample_path = path.parent / "manifold_sample_metrics.csv.gz"
        if not sample_path.is_file():
            raise RuntimeError(
                f"Per-sample manifold artifact is missing: {sample_path}"
            )
        sample_rows = pd.read_csv(
            sample_path,
            usecols=[
                "sample_id",
                "split",
                "candidate",
                "nearest_distance",
                "distance_percentile",
                "raw_norm",
                "norm_percentile",
                "max_cosine_to_train_realized",
                "official_correct",
                "failure",
            ],
        )
        if set(sample_rows["split"].astype(str).str.lower()) != {
            expected_split
        }:
            raise RuntimeError(
                f"Per-sample manifold split mismatch: {sample_path}"
            )
        expected_ids = np.arange(
            int(summary["num_samples"]),
            dtype=np.int64,
        )
        for candidate in frame["candidate"].astype(str):
            candidate_ids = (
                sample_rows[
                    sample_rows["candidate"].eq(candidate)
                ]["sample_id"]
                .sort_values()
                .to_numpy(dtype=np.int64)
            )
            if not np.array_equal(candidate_ids, expected_ids):
                raise RuntimeError(
                    "Per-sample manifold coverage mismatch for "
                    f"{candidate}: {sample_path}"
                )
        frame.insert(0, "decoder_regime", specification["decoder_regime"])
        frame.insert(0, "lambda_align", float(specification["lambda_align"]))
        frame.insert(0, "seed", int(specification["seed"]))
        frame.insert(0, "evaluation_label", specification["label"])
        frame["source_artifact"] = str(path)
        frame["source_artifact_sha256"] = file_sha256(path)
        frame["reference_artifact"] = str(reference)
        frame["reference_artifact_sha256"] = str(
            summary["reference_sha256"]
        )
        parts.append(frame)
    if not parts:
        raise RuntimeError("No manifold diagnostics were provided.")
    return pd.concat(parts, ignore_index=True)


def _validate_manifold_coverage(
    *,
    natural: pd.DataFrame,
    manifold: pd.DataFrame,
) -> None:
    required_candidates = {
        "realized",
        "parallel",
        "residual",
        "target_g",
        *{
            _axis_variant(coefficient)
            for coefficient in C_GRID
        },
    }
    required_columns = {
        "nearest_distance_mean",
        "nearest_distance_median",
        "distance_percentile_mean",
        "raw_norm_mean",
        "norm_percentile_mean",
        "max_cosine_mean",
        "exact_match",
        "distance_failure_correlation",
        "distance_failure_correlation_p",
    }
    missing_columns = sorted(required_columns.difference(manifold.columns))
    if missing_columns:
        raise RuntimeError(
            f"Manifold diagnostics are missing columns: {missing_columns}"
        )
    for source in natural.itertuples(index=False):
        rows = manifold[
            manifold["evaluation_label"].eq(str(source.label))
            & manifold["seed"].eq(int(source.seed))
            & np.isclose(
                manifold["lambda_align"],
                float(source.lambda_align),
            )
            & manifold["decoder_regime"].eq("natural")
            & manifold["split"].eq(str(source.split))
        ]
        if rows["candidate"].duplicated().any() or set(
            rows["candidate"]
        ) != required_candidates:
            raise RuntimeError(
                "Manifold candidate coverage mismatch for "
                f"{source.label}/{source.split}."
            )
        if (
            set(rows["checkpoint_sha256"].astype(str))
            != {str(source.checkpoint_sha256)}
            or set(rows["num_samples"].astype(int))
            != {int(source.num_samples)}
        ):
            raise RuntimeError(
                "Manifold checkpoint/sample coverage mismatch for "
                f"{source.label}/{source.split}."
            )


def _apply_locked_test_axis_ci(
    frame: pd.DataFrame,
    axis_ci: pd.DataFrame,
) -> pd.DataFrame:
    keys = [
        "label",
        "seed",
        "lambda_align",
        "decoder_regime",
        "c",
    ]
    output = frame.copy()
    test_mask = output["split"].eq("test")
    expected_rows = int(test_mask.sum())
    metric_names = {
        "official_correct": "top1",
        "edit_pair_f1": "edit_f1",
        "formed_f1": "formed_f1",
        "center_atom_f1": "center_f1",
        "invalid_output": "invalid_rate",
    }
    for source_metric, target_metric in metric_names.items():
        ci = axis_ci[axis_ci["metric"].eq(source_metric)][
            keys + ["mean", "lower95", "upper95", "bootstrap_reps"]
        ].copy()
        if ci.duplicated(keys).any():
            raise RuntimeError(
                f"Duplicate locked axis CI rows for metric={source_metric}."
            )
        if int(ci["bootstrap_reps"].min()) < 10000:
            raise RuntimeError(
                f"Locked axis CI for {source_metric} uses fewer than 10,000 resamples."
            )
        merged = (
            output.loc[test_mask, keys + [target_metric]]
            .merge(ci, on=keys, how="left", validate="one_to_one")
        )
        if len(merged) != expected_rows or merged["mean"].isna().any():
            raise RuntimeError(
                f"Locked axis CI coverage is incomplete for {source_metric}."
            )
        if not np.allclose(
            merged[target_metric],
            merged["mean"],
            rtol=0.0,
            atol=1e-12,
        ):
            raise RuntimeError(
                f"Locked axis CI means disagree with evaluation for {source_metric}."
            )
        indexed = merged.set_index(keys)
        row_keys = pd.MultiIndex.from_frame(output.loc[test_mask, keys])
        output.loc[test_mask, f"{target_metric}_lower95"] = indexed.loc[
            row_keys,
            "lower95",
        ].to_numpy()
        output.loc[test_mask, f"{target_metric}_upper95"] = indexed.loc[
            row_keys,
            "upper95",
        ].to_numpy()
        output.loc[test_mask, "test_axis_bootstrap_reps"] = indexed.loc[
            row_keys,
            "bootstrap_reps",
        ].to_numpy()
    return output


def _validate_confirmation_coverage(
    natural: pd.DataFrame,
    decoders: pd.DataFrame,
    *,
    lambda_star: float,
) -> None:
    for lambda_align in sorted({0.10, float(lambda_star)}):
        for seed in CONFIRMATION_SEEDS:
            natural_rows = natural[
                natural["seed"].eq(seed)
                & np.isclose(natural["lambda_align"], lambda_align)
            ]
            if set(natural_rows["split"]) != {"val", "test"}:
                raise RuntimeError(
                    "Missing natural multi-seed evaluation for "
                    f"lambda={lambda_align:g}, seed={seed}."
                )
            decoder_rows = decoders[
                decoders["decoder_regime"].eq("B")
                & decoders["seed"].eq(seed)
                & np.isclose(decoders["lambda_align"], lambda_align)
            ]
            if set(decoder_rows["split"]) != {"val", "test"}:
                raise RuntimeError(
                    "Missing Decoder B multi-seed evaluation for "
                    f"lambda={lambda_align:g}, seed={seed}."
                )


def _validate_checkpoint_locks(
    *,
    run_dir: Path,
    lambda_lock: Mapping[str, Any],
    decoder_lock: Mapping[str, Any],
    natural: pd.DataFrame,
    decoders: pd.DataFrame,
) -> None:
    lambda_input = Path(lambda_lock["selection_input"]).resolve()
    if file_sha256(lambda_input) != str(
        lambda_lock["selection_input_sha256"]
    ):
        raise RuntimeError("lambda_star lock input hash mismatch.")
    decoder_input = Path(decoder_lock["validation_inputs"]).resolve()
    if file_sha256(decoder_input) != str(
        decoder_lock["validation_inputs_sha256"]
    ):
        raise RuntimeError("Decoder checkpoint lock input hash mismatch.")
    lambda_selection_path = run_dir / "lambda_selection_validation.csv"
    if not lambda_selection_path.is_file():
        raise RuntimeError("Locked lambda selection table is missing.")
    lambda_selection_hash = hashlib.sha256(
        lambda_selection_path.read_text(encoding="utf-8").encode("utf-8")
    ).hexdigest()
    if lambda_selection_hash != str(
        lambda_lock["validation_rows_sha256"]
    ):
        raise RuntimeError("Locked lambda selection table hash mismatch.")
    lambda_selection = pd.read_csv(lambda_selection_path)
    locked_seed = int(lambda_lock["seed"])
    natural_selection_rows = natural[
        natural["split"].eq("val")
        & natural["seed"].eq(locked_seed)
    ]
    if (
        lambda_selection["lambda_align"].duplicated().any()
        or len(lambda_selection) != len(natural_selection_rows)
        or set(lambda_selection["lambda_align"].astype(float))
        != set(natural_selection_rows["lambda_align"].astype(float))
    ):
        raise RuntimeError(
            "Locked lambda selection table coverage differs from final "
            "validation artifacts."
        )
    for selection in lambda_selection.itertuples(index=False):
        matching = natural_selection_rows[
            np.isclose(
                natural_selection_rows["lambda_align"],
                float(selection.lambda_align),
            )
        ]
        if len(matching) != 1:
            raise RuntimeError(
                "Locked lambda selection row is not unique for "
                f"lambda={selection.lambda_align:g}."
            )
        observed = matching.iloc[0]
        exact_match = bool(
            Path(selection.checkpoint).resolve()
            == Path(observed["checkpoint"]).resolve()
            and str(selection.checkpoint_sha256)
            == str(observed["checkpoint_sha256"])
        )
        metric_match = bool(
            np.isclose(
                float(selection.s1_top1),
                float(observed["s1_top1"]),
                rtol=0.0,
                atol=1e-12,
            )
            and np.isclose(
                float(selection.z_target_top1),
                float(observed["z_target_top1"]),
                rtol=0.0,
                atol=1e-12,
            )
            and np.isclose(
                float(selection.exec_ratio),
                float(observed["exec_ratio"]),
                rtol=0.0,
                atol=1e-12,
            )
        )
        if not exact_match or not metric_match:
            raise RuntimeError(
                "Locked lambda selection content differs from final "
                f"validation artifact for lambda={selection.lambda_align:g}."
            )

    lambda_star = float(lambda_lock["lambda_star"])
    lock_seed = int(lambda_lock["seed"])
    selected_natural = natural[
        natural["split"].eq("val")
        & natural["seed"].eq(lock_seed)
        & np.isclose(natural["lambda_align"], lambda_star)
    ]
    if len(selected_natural) != 1:
        raise RuntimeError(
            "lambda_star lock does not identify exactly one natural "
            "validation checkpoint."
        )
    selected_row = selected_natural.iloc[0]
    if (
        str(selected_row["checkpoint_sha256"])
        != str(lambda_lock["selected_checkpoint_sha256"])
        or Path(selected_row["checkpoint"]).resolve()
        != Path(lambda_lock["selected_checkpoint"]).resolve()
    ):
        raise RuntimeError(
            "lambda_star lock checkpoint does not match finalization input."
        )
    selected_metrics_match = bool(
        np.isclose(
            float(lambda_lock["selected_s1_validation"]),
            float(selected_row["s1_top1"]),
            rtol=0.0,
            atol=1e-12,
        )
        and np.isclose(
            float(lambda_lock["selected_z_target_validation"]),
            float(selected_row["z_target_top1"]),
            rtol=0.0,
            atol=1e-12,
        )
        and np.isclose(
            float(lambda_lock["selected_exec_ratio"]),
            float(selected_row["exec_ratio"]),
            rtol=0.0,
            atol=1e-12,
        )
    )
    baseline_natural = natural[
        natural["split"].eq("val")
        & natural["seed"].eq(lock_seed)
        & np.isclose(natural["lambda_align"], 0.10)
    ]
    if (
        not selected_metrics_match
        or len(baseline_natural) != 1
        or not np.isclose(
            float(lambda_lock["baseline_s1_validation"]),
            float(baseline_natural.iloc[0]["s1_top1"]),
            rtol=0.0,
            atol=1e-12,
        )
    ):
        raise RuntimeError(
            "lambda_star lock metrics differ from validation artifacts."
        )

    if not np.isclose(
        float(decoder_lock["lambda_star"]),
        lambda_star,
    ):
        raise RuntimeError("Decoder lock and lambda_star lock disagree.")
    qualification = decoder_lock["qualification_rule"]
    if (
        not np.isclose(
            float(qualification["minimum_exec_ratio"]),
            0.80,
        )
        or not np.isclose(
            float(qualification["maximum_s1_absolute_drop"]),
            0.02,
        )
    ):
        raise RuntimeError("Decoder qualification thresholds are unlocked.")

    entries = list(decoder_lock["entries"])
    entry_keys = [
        (
            str(entry["regime"]).upper(),
            int(entry["seed"]),
            float(entry["lambda_align"]),
        )
        for entry in entries
    ]
    if len(set(entry_keys)) != len(entry_keys):
        raise RuntimeError("Decoder checkpoint lock contains duplicate keys.")
    validation_rows = decoders[
        decoders["split"].eq("val")
    ].copy()
    expected_keys = [
        (
            str(row.decoder_regime).upper(),
            int(row.seed),
            float(row.lambda_align),
        )
        for row in validation_rows.itertuples(index=False)
    ]
    if len(entries) != len(expected_keys):
        raise RuntimeError(
            "Decoder checkpoint lock coverage differs from finalization input."
        )
    for row in validation_rows.itertuples(index=False):
        matching = [
            entry
            for entry in entries
            if (
                str(entry["regime"]).upper()
                == str(row.decoder_regime).upper()
                and int(entry["seed"]) == int(row.seed)
                and np.isclose(
                    float(entry["lambda_align"]),
                    float(row.lambda_align),
                )
            )
        ]
        if len(matching) != 1:
            raise RuntimeError(
                "Decoder checkpoint lock is missing finalization key "
                f"regime={row.decoder_regime}, seed={row.seed}, "
                f"lambda={row.lambda_align:g}."
            )
        entry = matching[0]
        expected_qualified = bool(
            str(row.decoder_regime).upper() == "B"
            and float(row.exec_ratio) >= 0.80
            and float(row.s1_absolute_drop) <= 0.02
        )
        exact_fields_match = bool(
            str(entry["checkpoint_sha256"])
            == str(row.checkpoint_sha256)
            and Path(entry["checkpoint"]).resolve()
            == Path(row.checkpoint).resolve()
            and str(entry["source_checkpoint_sha256"])
            == str(row.natural_checkpoint_sha256)
            and Path(entry["source_checkpoint"]).resolve()
            == Path(row.natural_checkpoint).resolve()
            and int(entry["selected_epoch"]) == int(row.selected_epoch)
            and bool(entry["qualified"]) is expected_qualified
        )
        metric_fields_match = bool(
            np.isclose(
                float(entry["validation_exec_ratio"]),
                float(row.exec_ratio),
                rtol=0.0,
                atol=1e-12,
            )
            and np.isclose(
                float(entry["validation_s1_absolute_drop"]),
                float(row.s1_absolute_drop),
                rtol=0.0,
                atol=1e-12,
            )
        )
        if not exact_fields_match or not metric_fields_match:
            raise RuntimeError(
                "Decoder checkpoint lock content differs from its validation "
                f"artifact for regime={row.decoder_regime}, seed={row.seed}, "
                f"lambda={row.lambda_align:g}."
            )


def _validate_plot_range_lock(run_dir: Path) -> None:
    lock = _json_load(run_dir / "plot_range_lock.json")
    if lock.get("status") != (
        "LOCKED_BEFORE_NEW_CHECKPOINT_STRUCTURED_DECODING"
    ):
        raise RuntimeError("Plot ranges are not validation-time locked.")
    if bool(lock.get("selection_use")):
        raise RuntimeError("Plot-range lock cannot be used for selection.")
    observed = {
        str(name): tuple(float(value) for value in values)
        for name, values in lock["ranges"].items()
    }
    if observed != PLOT_RANGES:
        raise RuntimeError(
            f"Plot-range lock differs from generator constants: {observed}."
        )


def _validate_correctness_artifacts(
    *,
    run_dir: Path,
    natural: pd.DataFrame,
    decoders: pd.DataFrame,
) -> None:
    test_rows = pd.concat(
        [
            natural[natural["split"].eq("test")][
                ["label", "num_samples"]
            ],
            decoders[decoders["split"].eq("test")][
                ["label", "num_samples"]
            ],
        ],
        ignore_index=True,
    )
    if test_rows["label"].duplicated().any():
        raise RuntimeError("Locked test labels are not unique.")
    for row in test_rows.itertuples(index=False):
        path = run_dir / f"correctness_{row.label}.npz"
        if not path.is_file():
            raise RuntimeError(
                f"Missing paired correctness artifact: {path}"
            )
        expected_ids = np.arange(int(row.num_samples), dtype=np.int64)
        with np.load(path, allow_pickle=False) as payload:
            required = {"sample_id", *STATE_ORDER}
            missing = sorted(required.difference(payload.files))
            if missing:
                raise RuntimeError(
                    f"Correctness artifact is missing arrays {missing}: {path}"
                )
            if not np.array_equal(
                np.asarray(payload["sample_id"], dtype=np.int64),
                expected_ids,
            ):
                raise RuntimeError(
                    f"Correctness sample IDs are misaligned: {path}"
                )
            for variant in STATE_ORDER:
                values = np.asarray(payload[variant])
                if (
                    values.shape != expected_ids.shape
                    or not np.isin(values, (0, 1)).all()
                ):
                    raise RuntimeError(
                        f"Invalid correctness array {variant}: {path}"
                    )


def _validate_paired_statistics_coverage(
    *,
    paired: pd.DataFrame,
    natural: pd.DataFrame,
    decoders: pd.DataFrame,
) -> None:
    test_rows = pd.concat(
        [
            natural[natural["split"].eq("test")],
            decoders[decoders["split"].eq("test")],
        ],
        ignore_index=True,
    )
    if test_rows["label"].duplicated().any():
        raise RuntimeError("Locked test labels are not unique.")
    if paired.duplicated(["label", "contrast"]).any():
        raise RuntimeError("Paired statistics contain duplicate contrasts.")
    expected_pairs = {
        (str(label), contrast)
        for label in test_rows["label"]
        for contrast in PAIRED_CONTRAST_COLUMNS
    }
    observed_pairs = {
        (str(row.label), str(row.contrast))
        for row in paired.itertuples(index=False)
    }
    if observed_pairs != expected_pairs:
        missing = sorted(expected_pairs.difference(observed_pairs))
        extra = sorted(observed_pairs.difference(expected_pairs))
        raise RuntimeError(
            "Paired-statistic coverage mismatch: "
            f"missing={missing[:10]}, extra={extra[:10]}."
        )
    for source in test_rows.itertuples(index=False):
        for contrast, (left, right) in PAIRED_CONTRAST_COLUMNS.items():
            statistic = _paired_lookup(
                paired,
                label=str(source.label),
                contrast=contrast,
            )
            expected_mean = float(getattr(source, left)) - float(
                getattr(source, right)
            )
            if (
                int(statistic["bootstrap_reps"]) < 10000
                or not np.isclose(
                    float(statistic["mean"]),
                    expected_mean,
                    rtol=0.0,
                    atol=1e-12,
                )
                or not np.isfinite(
                    [
                        float(statistic["lower95"]),
                        float(statistic["upper95"]),
                    ]
                ).all()
            ):
                raise RuntimeError(
                    "Paired statistic disagrees with aggregate metrics for "
                    f"{source.label}/{contrast}."
                )
            if contrast == "residual_minus_smid" and not np.isfinite(
                float(statistic["mcnemar_exact_two_sided_p"])
            ):
                raise RuntimeError(
                    f"Missing exact McNemar result for {source.label}."
                )


def _validate_bootstrap_seed_manifest(
    *,
    run_dir: Path,
    paired: pd.DataFrame,
    axis_ci: pd.DataFrame,
) -> None:
    path = run_dir / "bootstrap_seed_manifest.json"
    payload = _json_load(path)
    if int(payload["bootstrap_reps"]) < 10000:
        raise RuntimeError("Bootstrap seed manifest uses too few resamples.")
    rows = pd.DataFrame(payload["regimes"])
    expected_labels = set(paired["label"].astype(str)).union(
        axis_ci["label"].astype(str)
    )
    if (
        rows.empty
        or rows["label"].duplicated().any()
        or set(rows["label"].astype(str)) != expected_labels
    ):
        raise RuntimeError("Bootstrap seed manifest label coverage is invalid.")
    for row in rows.itertuples(index=False):
        if (
            int(row.bootstrap_reps) < 10000
            or int(row.num_samples) <= 0
            or str(row.resampling_unit) != "sample_id"
            or not bool(row.shared_resamples_across_label_metrics)
        ):
            raise RuntimeError(
                f"Invalid bootstrap seed record for {row.label}."
            )
        for frame in (paired, axis_ci):
            selected = frame[frame["label"].eq(str(row.label))]
            if (
                selected.empty
                or "bootstrap_seed" not in selected
                or selected["bootstrap_seed"].nunique() != 1
                or int(selected["bootstrap_seed"].iloc[0])
                != int(row.derived_seed)
                or int(selected["bootstrap_reps"].min())
                != int(row.bootstrap_reps)
            ):
                raise RuntimeError(
                    "Bootstrap rows disagree with the seed manifest for "
                    f"{row.label}."
                )


def _manifold_value(
    manifold: pd.DataFrame,
    *,
    seed: int,
    lambda_align: float,
    decoder_regime: str,
    candidate: str,
    column: str,
) -> float:
    rows = manifold[
        manifold["seed"].eq(seed)
        & np.isclose(manifold["lambda_align"], lambda_align)
        & manifold["decoder_regime"].eq(decoder_regime)
        & manifold["split"].eq("test")
        & manifold["candidate"].eq(candidate)
    ]
    if rows.empty and decoder_regime != "natural":
        rows = manifold[
            manifold["seed"].eq(seed)
            & np.isclose(manifold["lambda_align"], lambda_align)
            & manifold["decoder_regime"].eq("natural")
            & manifold["split"].eq("test")
            & manifold["candidate"].eq(candidate)
        ]
    if len(rows) != 1:
        raise RuntimeError(
            "Expected one test manifold row for "
            f"lambda={lambda_align:g}, seed={seed}, regime={decoder_regime}, "
            f"candidate={candidate}; got {len(rows)}."
        )
    return float(rows.iloc[0][column])


def _seed_summary(
    natural: pd.DataFrame,
    natural_axis: pd.DataFrame,
    decoders: pd.DataFrame,
    decoder_axis: pd.DataFrame,
    manifold: pd.DataFrame,
    *,
    lambda_star: float,
) -> pd.DataFrame:
    individual: list[dict[str, Any]] = []
    for lambda_align in sorted({0.10, float(lambda_star)}):
        for regime in ("natural", "B"):
            source = natural if regime == "natural" else decoders
            source_axis = natural_axis if regime == "natural" else decoder_axis
            for seed in CONFIRMATION_SEEDS:
                test_rows = source[
                    source["split"].eq("test")
                    & source["seed"].eq(seed)
                    & np.isclose(source["lambda_align"], lambda_align)
                    & source["decoder_regime"].eq(regime)
                ]
                val_axis = source_axis[
                    source_axis["split"].eq("val")
                    & source_axis["seed"].eq(seed)
                    & np.isclose(source_axis["lambda_align"], lambda_align)
                    & source_axis["decoder_regime"].eq(regime)
                ]
                if len(test_rows) != 1 or len(val_axis) != len(C_GRID):
                    raise RuntimeError(
                        "Seed summary input is incomplete for "
                        f"lambda={lambda_align:g}, seed={seed}, regime={regime}."
                    )
                test = test_rows.iloc[0]
                individual.append(
                    {
                        "record_type": "individual_seed",
                        "lambda_align": lambda_align,
                        "is_lambda_star": bool(
                            np.isclose(lambda_align, lambda_star)
                        ),
                        "decoder_regime": regime,
                        "seed": seed,
                        "num_seeds": 1,
                        "exec_ratio": float(test["exec_ratio"]),
                        "residual_advantage": float(
                            test["residual_advantage"]
                        ),
                        "residual_recovery": float(
                            test["residual_recovery"]
                        ),
                        "s1_top1": float(test["s1_top1"]),
                        "z_target_top1": float(test["z_target_top1"]),
                        "axis_best_validation_top1": float(
                            val_axis["top1"].max()
                        ),
                        "axis_best_validation_c": float(
                            val_axis.sort_values(
                                ["top1", "c"],
                                ascending=[False, True],
                            ).iloc[0]["c"]
                        ),
                        "g_nearest_distance": _manifold_value(
                            manifold,
                            seed=seed,
                            lambda_align=lambda_align,
                            decoder_regime=regime,
                            candidate="target_g",
                            column="nearest_distance_mean",
                        ),
                        "parallel_nearest_distance": _manifold_value(
                            manifold,
                            seed=seed,
                            lambda_align=lambda_align,
                            decoder_regime=regime,
                            candidate="parallel",
                            column="nearest_distance_mean",
                        ),
                        "residual_nearest_distance": _manifold_value(
                            manifold,
                            seed=seed,
                            lambda_align=lambda_align,
                            decoder_regime=regime,
                            candidate="residual",
                            column="nearest_distance_mean",
                        ),
                    }
                )
    frame = pd.DataFrame(individual)
    metric_columns = [
        "exec_ratio",
        "residual_advantage",
        "residual_recovery",
        "s1_top1",
        "z_target_top1",
        "axis_best_validation_top1",
        "g_nearest_distance",
        "parallel_nearest_distance",
        "residual_nearest_distance",
    ]
    aggregate: list[dict[str, Any]] = []
    for (lambda_align, regime), group in frame.groupby(
        ["lambda_align", "decoder_regime"],
        sort=True,
    ):
        if set(group["seed"]) != set(CONFIRMATION_SEEDS):
            raise RuntimeError(
                f"Seed coverage mismatch for lambda={lambda_align:g}/{regime}."
            )
        row: dict[str, Any] = {
            "record_type": "three_seed_mean_sd",
            "lambda_align": float(lambda_align),
            "is_lambda_star": bool(np.isclose(lambda_align, lambda_star)),
            "decoder_regime": regime,
            "seed": math.nan,
            "num_seeds": int(len(group)),
            "axis_best_validation_c": math.nan,
        }
        for metric in metric_columns:
            row[metric] = float(group[metric].mean())
            row[f"{metric}_sd"] = float(group[metric].std(ddof=1))
        row["all_residual_advantages_positive"] = bool(
            (group["residual_advantage"] > 0.0).all()
        )
        row["all_strong_magnitude_thresholds"] = bool(
            (
                (group["residual_advantage"] >= 0.15)
                & (group["residual_recovery"] >= 0.90)
            ).all()
        )
        aggregate.append(row)
    frame["all_residual_advantages_positive"] = math.nan
    frame["all_strong_magnitude_thresholds"] = math.nan
    return pd.concat([frame, pd.DataFrame(aggregate)], ignore_index=True)


def _paired_lookup(
    paired: pd.DataFrame,
    *,
    label: str,
    contrast: str,
) -> pd.Series:
    rows = paired[
        paired["label"].eq(label)
        & paired["contrast"].eq(contrast)
    ]
    if len(rows) != 1:
        raise RuntimeError(
            f"Expected one paired row for {label}/{contrast}; got {len(rows)}."
        )
    return rows.iloc[0]


def _outcome(
    decoder_rows: pd.DataFrame,
    manifold: pd.DataFrame,
    paired: pd.DataFrame,
    *,
    lambda_star: float,
) -> dict[str, Any]:
    val = decoder_rows[
        decoder_rows["decoder_regime"].eq("B")
        & decoder_rows["split"].eq("val")
        & np.isclose(decoder_rows["lambda_align"], lambda_star)
    ].sort_values("seed")
    test = decoder_rows[
        decoder_rows["decoder_regime"].eq("B")
        & decoder_rows["split"].eq("test")
        & np.isclose(decoder_rows["lambda_align"], lambda_star)
    ].sort_values("seed")
    if set(val["seed"]) != set(CONFIRMATION_SEEDS) or set(test["seed"]) != set(
        CONFIRMATION_SEEDS
    ):
        raise RuntimeError("Primary lambda_star Decoder B seed coverage is incomplete.")
    ci_lows: list[float] = []
    mcnemar_ps: list[float] = []
    manifold_flags: list[bool] = []
    for row in test.itertuples(index=False):
        statistic = _paired_lookup(
            paired,
            label=str(row.label),
            contrast="residual_minus_smid",
        )
        ci_lows.append(float(statistic["lower95"]))
        mcnemar_ps.append(float(statistic["mcnemar_exact_two_sided_p"]))
        residual_distance = _manifold_value(
            manifold,
            seed=int(row.seed),
            lambda_align=lambda_star,
            decoder_regime="B",
            candidate="residual",
            column="nearest_distance_mean",
        )
        parallel_distance = _manifold_value(
            manifold,
            seed=int(row.seed),
            lambda_align=lambda_star,
            decoder_regime="B",
            candidate="parallel",
            column="nearest_distance_mean",
        )
        target_distance = _manifold_value(
            manifold,
            seed=int(row.seed),
            lambda_align=lambda_star,
            decoder_regime="B",
            candidate="target_g",
            column="nearest_distance_mean",
        )
        manifold_flags.append(
            residual_distance <= 0.8 * parallel_distance
            and residual_distance <= 0.8 * target_distance
        )

    validation_qualified = bool(
        val["qualified_decoder_executable_reference"].all()
    )
    joint_usable = bool(
        (
            (val["exec_ratio"] >= 0.50)
            & (val["s1_absolute_drop"] <= 0.02)
        ).all()
        and (
            (test["exec_ratio"] >= 0.50)
            & (test["s1_absolute_drop"] <= 0.02)
        ).all()
    )
    positive_all = bool((test["residual_advantage"] > 0.0).all())
    collapse_any = bool((test["residual_advantage"] < 0.05).any())
    strong_magnitudes = bool(
        (
            (test["exec_ratio"] >= 0.80)
            & (test["s1_absolute_drop"] <= 0.02)
            & (test["residual_recovery"] >= 0.90)
            & (test["residual_advantage"] >= 0.15)
        ).all()
    )
    paired_positive_all = bool(all(value > 0.0 for value in ci_lows))
    manifold_only_risk = bool(any(manifold_flags))

    if (
        validation_qualified
        and strong_magnitudes
        and positive_all
        and paired_positive_all
        and not manifold_only_risk
    ):
        classification = "strong_support"
        sentence = (
            "Strong support for a revised, checkpoint-specific asymmetry claim."
        )
        allowed_claim = (
            "Even when the target reference is decoder-executable, the "
            "endpoint-orthogonal component retains most decoder-executable "
            "retrosynthesis utility and substantially outperforms the "
            "endpoint-parallel component in the audited UniRxnAxis checkpoints."
        )
    elif (
        not positive_all
        or collapse_any
        or not joint_usable
    ):
        classification = "reference_axis_or_decoder_interface_artifact"
        sentence = (
            "The evidence is classified as a reference-axis or "
            "decoder-interface artifact."
        )
        allowed_claim = (
            "The original 10% versus 63% headline was substantially influenced "
            "by encoder-decoder interface mismatch or reference-axis choice. "
            "The robust finding is limited to the residual carrying "
            "sample-specific information for the natural decoder."
        )
    else:
        classification = "partial_support"
        sentence = "The experiment pack provides partial support."
        allowed_claim = (
            "The residual carries sample-specific decoder-relevant information, "
            "but the magnitude of the parallel/residual asymmetry depends on "
            "endpoint decodability and training configuration."
        )
    return {
        "classification": classification,
        "one_sentence_outcome": sentence,
        "allowed_claim": allowed_claim,
        "lambda_star": float(lambda_star),
        "validation_qualified_all_seeds": validation_qualified,
        "joint_usable_all_seeds": joint_usable,
        "positive_residual_advantage_all_seeds": positive_all,
        "collapse_below_five_points_any_seed": collapse_any,
        "strong_magnitude_thresholds_all_seeds": strong_magnitudes,
        "paired_ci_excludes_zero_all_seeds": paired_positive_all,
        "manifold_dramatically_closer_any_seed": manifold_only_risk,
        "individual_manifold_flags": manifold_flags,
        "individual_residual_advantage_ci_lows": ci_lows,
        "individual_mcnemar_p_values": mcnemar_ps,
    }


def _errorbar(
    axis: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    **kwargs: Any,
) -> None:
    axis.errorbar(
        x,
        y,
        yerr=np.vstack([y - lower, upper - y]),
        capsize=2,
        linewidth=1.4,
        markersize=4,
        **kwargs,
    )


def _plot_figure(
    *,
    run_dir: Path,
    natural: pd.DataFrame,
    natural_axis: pd.DataFrame,
    decoders: pd.DataFrame,
    decoder_axis: pd.DataFrame,
    paired: pd.DataFrame,
    lambda_star: float,
) -> None:
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "legend.fontsize": 6.5,
            "svg.fonttype": "none",
        }
    )
    figure, axes = plt.subplots(2, 2, figsize=(10.0, 7.0))

    coarse = natural[natural["seed"].eq(42)].sort_values("lambda_align")
    panel = axes[0, 0]
    for variant in (
        "full",
        "target_encoder_oracle",
        "parallel_only",
        "residual_only",
    ):
        prefix = STATE_PREFIX[variant]
        for split, marker, linestyle in (
            ("val", "o", "--"),
            ("test", "s", "-"),
        ):
            rows = coarse[coarse["split"].eq(split)]
            _errorbar(
                panel,
                rows["lambda_align"].to_numpy(dtype=float),
                rows[f"{prefix}_top1"].to_numpy(dtype=float),
                rows[f"{prefix}_top1_lower95"].to_numpy(dtype=float),
                rows[f"{prefix}_top1_upper95"].to_numpy(dtype=float),
                color=STATE_COLORS[variant],
                marker=marker,
                linestyle=linestyle,
                label=f"{STATE_DISPLAY[variant]} {split}",
            )
    panel.set_xscale("log")
    panel.set_xlim(*PLOT_RANGES["lambda_align_log_x"])
    panel.set_ylim(*PLOT_RANGES["accuracy_and_f1_y"])
    panel.set_xlabel(r"$\lambda_{\mathrm{align}}$")
    panel.set_ylabel("Top-1 exact match")
    panel.set_title("A. Endpoint accuracy vs alignment")
    panel.grid(alpha=0.2)
    panel.legend(ncol=2, loc="best")

    panel = axes[0, 1]
    axis_lambdas = [(0.10, "#0072B2")]
    if not np.isclose(lambda_star, 0.10):
        axis_lambdas.append((float(lambda_star), "#D55E00"))
    for lambda_align, color in axis_lambdas:
        for split, marker, linestyle in (
            ("val", "o", "--"),
            ("test", "s", "-"),
        ):
            rows = natural_axis[
                natural_axis["seed"].eq(42)
                & natural_axis["decoder_regime"].eq("natural")
                & natural_axis["split"].eq(split)
                & np.isclose(natural_axis["lambda_align"], lambda_align)
            ].sort_values("c")
            if rows.empty:
                continue
            _errorbar(
                panel,
                rows["c"].to_numpy(dtype=float),
                rows["top1"].to_numpy(dtype=float),
                rows["top1_lower95"].to_numpy(dtype=float),
                rows["top1_upper95"].to_numpy(dtype=float),
                color=color,
                marker=marker,
                linestyle=linestyle,
                label=rf"$\lambda={lambda_align:g}$ {split}",
            )
    panel.set_xlabel("Target-axis coefficient c")
    panel.set_xlim(*PLOT_RANGES["target_axis_c_x"])
    panel.set_ylim(*PLOT_RANGES["accuracy_and_f1_y"])
    panel.set_ylabel("Top-1 exact match")
    panel.set_title("B. Direct target-axis traversal")
    panel.grid(alpha=0.2)
    panel.legend(loc="best")

    panel = axes[1, 0]
    x = np.arange(4, dtype=float)
    variants = (
        "parallel_only",
        "residual_only",
        "full",
        "target_encoder_oracle",
    )
    width = 0.18
    natural_star = natural[
        natural["seed"].eq(42)
        & np.isclose(natural["lambda_align"], lambda_star)
    ]
    decoder_star = decoders[
        decoders["seed"].eq(42)
        & decoders["decoder_regime"].eq("B")
        & np.isclose(decoders["lambda_align"], lambda_star)
    ]
    for index, (name, source, split, color, hatch) in enumerate(
        (
            ("Natural val", natural_star, "val", "#56B4E9", "//"),
            ("Natural test", natural_star, "test", "#0072B2", ""),
            ("Decoder B val", decoder_star, "val", "#E69F00", "//"),
            ("Decoder B test", decoder_star, "test", "#D55E00", ""),
        )
    ):
        row = source[source["split"].eq(split)]
        if len(row) != 1:
            continue
        values = [float(row.iloc[0][f"{STATE_PREFIX[v]}_top1"]) for v in variants]
        lower = [
            float(row.iloc[0][f"{STATE_PREFIX[v]}_top1_lower95"])
            for v in variants
        ]
        upper = [
            float(row.iloc[0][f"{STATE_PREFIX[v]}_top1_upper95"])
            for v in variants
        ]
        errors = np.vstack(
            [
                np.asarray(values) - np.asarray(lower),
                np.asarray(upper) - np.asarray(values),
            ]
        )
        panel.bar(
            x + (index - 1.5) * width,
            values,
            width,
            yerr=errors,
            capsize=1.5,
            color=color,
            hatch=hatch,
            edgecolor="black",
            linewidth=0.35,
            label=name,
        )
    panel.set_xticks(x, [STATE_DISPLAY[value] for value in variants])
    panel.set_ylim(*PLOT_RANGES["accuracy_and_f1_y"])
    panel.set_ylabel("Top-1 exact match")
    panel.set_title(rf"C. Natural vs dual interface ($\lambda={lambda_star:g}$)")
    panel.grid(axis="y", alpha=0.2)
    panel.legend(loc="best")

    panel = axes[1, 1]
    combined = pd.concat(
        [
            natural.assign(plot_regime="natural"),
            decoders[
                decoders["decoder_regime"].eq("B")
            ].assign(plot_regime="Decoder B"),
        ],
        ignore_index=True,
    )
    for (regime, split), group in combined.groupby(
        ["plot_regime", "split"],
        sort=True,
    ):
        marker = "o" if regime == "natural" else "D"
        face = "none" if split == "val" else None
        scatter_options: dict[str, Any] = {
            "marker": marker,
            "facecolors": face,
            "edgecolors": "#222222",
            "s": 30,
            "alpha": 0.85,
            "label": f"{regime} {split}",
        }
        if face is None:
            scatter_options["c"] = group["lambda_align"]
            scatter_options["cmap"] = "viridis"
        panel.scatter(
            group["exec_ratio"],
            group["residual_advantage"],
            **scatter_options,
        )
        if split == "test":
            for row in group.itertuples(index=False):
                statistic = paired[
                    paired["label"].eq(str(row.label))
                    & paired["contrast"].eq("residual_minus_smid")
                ]
                if len(statistic) != 1:
                    continue
                panel.vlines(
                    float(row.exec_ratio),
                    float(statistic.iloc[0]["lower95"]),
                    float(statistic.iloc[0]["upper95"]),
                    color="#444444",
                    linewidth=0.8,
                    alpha=0.7,
                )
    panel.axhline(0.15, color="#777777", linestyle=":", linewidth=1)
    panel.axvline(0.80, color="#777777", linestyle=":", linewidth=1)
    panel.set_xlim(*PLOT_RANGES["exec_ratio_x"])
    panel.set_ylim(*PLOT_RANGES["residual_advantage_y"])
    panel.set_xlabel(r"Endpoint executability $\mathrm{Acc}(z_t)/\mathrm{Acc}(S_1)$")
    panel.set_ylabel(r"Residual advantage $G_{\mathrm{res}}$")
    panel.set_title("D. Advantage vs executability")
    panel.grid(alpha=0.2)
    panel.legend(loc="best")

    figure.tight_layout()
    for suffix in ("svg", "pdf", "png"):
        figure.savefig(
            run_dir / f"rebuttal_444_four_panel.{suffix}",
            dpi=300 if suffix == "png" else None,
            bbox_inches="tight",
        )
    plt.close(figure)


def _plot_axis_metrics(
    *,
    run_dir: Path,
    natural_axis: pd.DataFrame,
    lambda_star: float,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))
    axis_lambdas = [(0.10, "#0072B2")]
    if not np.isclose(lambda_star, 0.10):
        axis_lambdas.append((float(lambda_star), "#D55E00"))
    for panel, metric, title in (
        (axes[0], "top1", "A. Exact match"),
        (axes[1], "edit_f1", "B. Edit F1"),
    ):
        for lambda_align, color in axis_lambdas:
            for split, marker, linestyle in (
                ("val", "o", "--"),
                ("test", "s", "-"),
            ):
                rows = natural_axis[
                    natural_axis["seed"].eq(42)
                    & natural_axis["decoder_regime"].eq("natural")
                    & natural_axis["split"].eq(split)
                    & np.isclose(
                        natural_axis["lambda_align"],
                        lambda_align,
                    )
                ].sort_values("c")
                _errorbar(
                    panel,
                    rows["c"].to_numpy(dtype=float),
                    rows[metric].to_numpy(dtype=float),
                    rows[f"{metric}_lower95"].to_numpy(dtype=float),
                    rows[f"{metric}_upper95"].to_numpy(dtype=float),
                    color=color,
                    marker=marker,
                    linestyle=linestyle,
                    label=rf"$\lambda={lambda_align:g}$ {split}",
                )
        panel.set_xlabel("Target-axis coefficient c")
        panel.set_xlim(*PLOT_RANGES["target_axis_c_x"])
        panel.set_ylim(*PLOT_RANGES["accuracy_and_f1_y"])
        panel.set_ylabel(metric.replace("_", " ").title())
        panel.set_title(title)
        panel.grid(alpha=0.2)
        panel.legend(loc="best")
    figure.tight_layout()
    for suffix in ("svg", "pdf"):
        figure.savefig(
            run_dir / f"target_axis_curves.{suffix}",
            bbox_inches="tight",
        )
    plt.close(figure)


def _fmt(value: float) -> str:
    return f"{100.0 * float(value):.1f}%"


def _markdown_table(
    frame: pd.DataFrame,
    *,
    float_digits: int = 4,
) -> str:
    columns = [str(column) for column in frame.columns]

    def format_value(value: Any) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.{int(float_digits)}f}"
        return str(value)

    rows = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for values in frame.itertuples(index=False, name=None):
        rows.append(
            "| " + " | ".join(format_value(value) for value in values) + " |"
        )
    return "\n".join(rows)


def _relative_link(run_dir: Path, path: Path) -> str:
    return os.path.relpath(path.resolve(), run_dir.resolve())


def _report(
    *,
    run_dir: Path,
    outcome: Mapping[str, Any],
    lambda_star_lock: Mapping[str, Any],
    natural: pd.DataFrame,
    natural_axis: pd.DataFrame,
    decoders: pd.DataFrame,
    manifold: pd.DataFrame,
    seed_summary: pd.DataFrame,
    paired: pd.DataFrame,
) -> str:
    lambda_star = float(lambda_star_lock["lambda_star"])
    if bool(lambda_star_lock["executable_regime"]):
        lambda_selection_text = (
            "The selected checkpoint satisfied the prespecified natural "
            "decoder-executable qualification rule."
        )
    else:
        lambda_selection_text = (
            "No natural checkpoint satisfied the prespecified executable "
            "qualification rule; this is the locked maximum-ExecRatio "
            "fallback and is not labeled a natural executable regime."
        )
    comprehensive_gate = _json_load(
        run_dir / "baseline_comprehensive_parity_gate.json"
    )
    baseline = natural[
        natural["split"].eq("test")
        & natural["seed"].eq(42)
        & np.isclose(natural["lambda_align"], 0.10)
    ].iloc[0]
    coarse_val = natural[
        natural["split"].eq("val")
        & natural["seed"].eq(42)
    ].sort_values("lambda_align")
    coarse_test = natural[
        natural["split"].eq("test")
        & natural["seed"].eq(42)
    ].sort_values("lambda_align")
    star_b_val = decoders[
        decoders["split"].eq("val")
        & decoders["decoder_regime"].eq("B")
        & decoders["seed"].eq(42)
        & np.isclose(decoders["lambda_align"], lambda_star)
    ].iloc[0]
    star_b_test = decoders[
        decoders["split"].eq("test")
        & decoders["decoder_regime"].eq("B")
        & decoders["seed"].eq(42)
        & np.isclose(decoders["lambda_align"], lambda_star)
    ].iloc[0]
    star_a = decoders[
        decoders["split"].eq("test")
        & decoders["decoder_regime"].eq("A")
        & decoders["seed"].eq(42)
        & np.isclose(decoders["lambda_align"], lambda_star)
    ].iloc[0]
    primary_paired = _paired_lookup(
        paired,
        label=str(star_b_test.label),
        contrast="residual_minus_smid",
    )
    axis_baseline_validation = natural_axis[
        natural_axis["split"].eq("val")
        & natural_axis["seed"].eq(42)
        & np.isclose(natural_axis["lambda_align"], 0.10)
    ]
    best_axis_validation = axis_baseline_validation.sort_values(
        ["top1", "c"],
        ascending=[False, True],
    ).iloc[0]
    selected_axis_test = natural_axis[
        natural_axis["split"].eq("test")
        & natural_axis["seed"].eq(42)
        & np.isclose(natural_axis["lambda_align"], 0.10)
        & np.isclose(natural_axis["c"], best_axis_validation.c)
    ].iloc[0]
    coarse_axis_validation = (
        natural_axis[
            natural_axis["split"].eq("val")
            & natural_axis["seed"].eq(42)
            & natural_axis["decoder_regime"].eq("natural")
        ]
        .sort_values(["lambda_align", "top1", "c"], ascending=[True, False, True])
        .drop_duplicates("lambda_align", keep="first")
    )
    coarse_s1_validation = coarse_val.set_index("lambda_align")["s1_top1"]
    executable_axis_lambdas = [
        float(row.lambda_align)
        for row in coarse_axis_validation.itertuples(index=False)
        if (
            float(row.top1)
            >= 0.80 * float(coarse_s1_validation.loc[row.lambda_align])
        )
    ]
    if executable_axis_lambdas:
        axis_interpretation = (
            "At least one direct-axis point reached the fixed 0.80 x S1 "
            "executability standard on validation for lambda values "
            f"{executable_axis_lambdas}."
        )
    else:
        axis_interpretation = (
            "No direct-axis point reached the fixed 0.80 x S1 executability "
            "standard on validation for any coarse-sweep checkpoint; under the "
            "natural decoder, the direct target axis is therefore treated as "
            "an off-manifold route."
        )
    seed_aggregate = seed_summary[
        seed_summary["record_type"].eq("three_seed_mean_sd")
        & seed_summary["decoder_regime"].eq("B")
        & np.isclose(seed_summary["lambda_align"], lambda_star)
    ].iloc[0]
    manifold_star = manifold[
        manifold["split"].eq("test")
        & manifold["seed"].eq(42)
        & np.isclose(manifold["lambda_align"], lambda_star)
        & manifold["decoder_regime"].isin(["B", "natural"])
        & manifold["candidate"].isin(
            ["realized", "parallel", "residual", "target_g"]
        )
    ].drop_duplicates("candidate")
    manifold_text = ", ".join(
        f"{row.candidate}={row.nearest_distance_mean:.3f}"
        for row in manifold_star.sort_values("candidate").itertuples()
    )
    alignment_table = _markdown_table(
        coarse_val[
            [
                "lambda_align",
                "s1_top1",
                "z_target_top1",
                "exec_ratio",
                "residual_top1",
                "smid_top1",
            ]
        ]
    )
    alignment_test_table = _markdown_table(
        coarse_test[
            [
                "lambda_align",
                "s1_top1",
                "z_target_top1",
                "exec_ratio",
                "residual_top1",
                "smid_top1",
            ]
        ]
    )
    seed_table = _markdown_table(
        seed_summary[
            seed_summary["record_type"].eq("individual_seed")
            & seed_summary["decoder_regime"].eq("B")
            & np.isclose(seed_summary["lambda_align"], lambda_star)
        ][
            [
                "seed",
                "s1_top1",
                "z_target_top1",
                "exec_ratio",
                "residual_recovery",
                "residual_advantage",
            ]
        ]
    )
    command_path = run_dir / "commands.jsonl"
    lines = [
        "# Minimum UniRxnAxis 4/4/4 Rebuttal Experiment Pack",
        "",
        "## One-sentence outcome",
        "",
        f"**{outcome['one_sentence_outcome']}**",
        "",
        "## Baseline parity",
        "",
        (
            "The submitted checkpoint reproduced the locked top-1 values: "
            f"`S1={baseline.s1_top1:.4f}`, `S0={baseline.s0_top1:.4f}`, "
            f"`S_mid={baseline.smid_top1:.4f}`, "
            f"`residual={baseline.residual_top1:.4f}`, and "
            f"`z_target={baseline.z_target_top1:.4f}`. The primary geometry "
            "uses the same masked token-level projection sent to the decoder; "
            "legacy graph-pooled geometry is retained only for comparability."
        ),
        (
            "The comprehensive decode/legacy-geometry parity gate status was "
            f"`{comprehensive_gate['status']}` with decode tolerance "
            f"`{comprehensive_gate['decode_metric_tolerance']}` and legacy "
            "geometry tolerance "
            f"`{comprehensive_gate['legacy_geometry_tolerance']}`."
        ),
        "",
        "## Alignment sensitivity",
        "",
        (
            f"`lambda_star={lambda_star:g}` was selected from validation only. "
            f"{lambda_selection_text}"
        ),
        "",
        "Validation selection inputs:",
        "",
        alignment_table,
        "",
        "Locked test results (descriptive only):",
        "",
        alignment_test_table,
        "",
        "## Target-axis traversal",
        "",
        (
            "For the submitted checkpoint, the best point on the fixed locked "
            f"validation curve was `c={best_axis_validation.c:g}` with "
            f"validation top-1 `{best_axis_validation.top1:.4f}`. At that "
            f"validation-selected point, locked test top-1 was "
            f"`{selected_axis_test.top1:.4f}`. No test-optimal c is selected. "
            f"{axis_interpretation} "
            "The full validation and test curves are in "
            "`axis_sweep_validation.csv` and `axis_sweep_test.csv`."
        ),
        "",
        "## Decoder-executable reference",
        "",
        (
            "Decoder A changed `z_target` top-1 from "
            f"`{star_a.natural_z_target_top1:.4f}` to "
            f"`{star_a.z_target_top1:.4f}`, edit F1 from "
            f"`{star_a.natural_z_target_edit_f1:.4f}` to "
            f"`{star_a.z_target_edit_f1:.4f}`, formed F1 from "
            f"`{star_a.natural_z_target_formed_f1:.4f}` to "
            f"`{star_a.z_target_formed_f1:.4f}`, and center F1 from "
            f"`{star_a.natural_z_target_center_f1:.4f}` to "
            f"`{star_a.z_target_center_f1:.4f}`. Its `S1` top-1 changed "
            f"from `{star_a.natural_s1_top1:.4f}` to "
            f"`{star_a.s1_top1:.4f}` as the distribution-shift diagnostic. "
            "For seed 42, Decoder B had "
            f"validation ExecRatio `{star_b_val.exec_ratio:.3f}` and test "
            f"`S1={star_b_test.s1_top1:.4f}`, "
            f"`z_target={star_b_test.z_target_top1:.4f}`, "
            f"`S_mid={star_b_test.smid_top1:.4f}`, and "
            f"`residual={star_b_test.residual_top1:.4f}`. The paired "
            f"`G_res` estimate was `{float(primary_paired['mean']):.4f}` "
            f"(10k-bootstrap 95% CI "
            f"`[{float(primary_paired['lower95']):.4f}, "
            f"{float(primary_paired['upper95']):.4f}]`; exact McNemar "
            f"`p={float(primary_paired['mcnemar_exact_two_sided_p']):.3g}`)."
        ),
        (
            "Only the decoder-facing stack was trainable "
            f"(`{int(star_a.trainable_parameter_elements)}` parameters). "
            f"For the primary seed, Decoder A selected epoch "
            f"`{int(star_a.selected_epoch)}` in "
            f"`{star_a.training_elapsed_seconds:.1f}s`; Decoder B selected "
            f"epoch `{int(star_b_test.selected_epoch)}` in "
            f"`{star_b_test.training_elapsed_seconds:.1f}s`. Full learning "
            "curves and parameter-name inventories are linked through the "
            "artifact inventory."
        ),
        "",
        "## Off-manifold diagnosis",
        "",
        (
            "Mean exact train-reference nearest-neighbor distances for the "
            f"seed-42 lambda-star checkpoint were: {manifold_text}. "
            "The prelocked 0.8 distance-ratio rule flagged a dramatically "
            f"closer residual in at least one seed: "
            f"`{outcome['manifold_dramatically_closer_any_seed']}`. "
            "These diagnostics were never used for model or axis selection."
        ),
        "",
        "## Seed stability",
        "",
        seed_table,
        "",
        (
            "Three-seed Decoder B means (sample-level intervals are reported "
            "separately): "
            f"`ExecRatio={seed_aggregate.exec_ratio:.3f} +/- "
            f"{seed_aggregate.exec_ratio_sd:.3f}`, "
            f"`G_res={seed_aggregate.residual_advantage:.3f} +/- "
            f"{seed_aggregate.residual_advantage_sd:.3f}`, and "
            f"`R_res={seed_aggregate.residual_recovery:.3f} +/- "
            f"{seed_aggregate.residual_recovery_sd:.3f}`."
        ),
        (
            "The residual advantage had the same positive sign in every "
            "primary seed: "
            f"`{outcome['positive_residual_advantage_all_seeds']}`; every "
            "seed met the strong magnitude thresholds: "
            f"`{outcome['strong_magnitude_thresholds_all_seeds']}`."
        ),
        "",
        "## Claim decision",
        "",
        f"Classification: **`{outcome['classification']}`**.",
        "",
        f"> {outcome['allowed_claim']}",
        "",
        "## Reviewer question mapping",
        "",
        (
            "1. The natural decoder was trained on realized `S1` states rather "
            "than direct encoded-target states. It gives `z_target` "
            f"{_fmt(baseline.z_target_top1)}; Decoder A changes the primary "
            f"checkpoint value from {_fmt(star_a.natural_z_target_top1)} to "
            f"{_fmt(star_a.z_target_top1)}. This measured change quantifies the "
            "decoder-interface contribution without assuming that it explains "
            "the full gap."
        ),
        (
            "2. The natural 10% versus 63% comparison becomes "
            f"`{_fmt(star_b_test.smid_top1)}` versus "
            f"`{_fmt(star_b_test.residual_top1)}` in the primary Decoder B "
            "seed."
        ),
        (
            "3. Alignment sensitivity is reported without test-based selection "
            "in the table above and the sweep CSVs."
        ),
        (
            f"4. {axis_interpretation} The complete fixed direct-axis curve is "
            "reported; its best test point is descriptive only."
        ),
        (
            "5. Train-only nearest-neighbor, norm-percentile, maximum-cosine, "
            "and failure-correlation diagnostics are in "
            "`manifold_diagnostics.csv`."
        ),
        (
            "6. Endpoint reach is reported as the full distribution of `rho` "
            "in both sweep CSVs, not only as a mean."
        ),
        (
            "7. All three retained seeds and their mean/standard deviation are "
            "reported above and in `seed_summary.csv`."
        ),
        "",
        "## Limitations",
        "",
        "- USPTO-50K only.",
        "- UniRxnAxis only; no claim of architecture-wide generality.",
        "- The audit uses ground-truth-dependent `z_target` and is not an inference-time method.",
        "- Decoder adaptation is a diagnostic control, not a deployed model claim.",
        "- The lambda=0.1 seed-42 member is the authorized submitted epoch-1809 checkpoint; newly trained seeds use the prelocked validation-loss selection rule.",
        "- Earlier submitted and Phase 1-3 test analyses had already exposed the test split; every new selection in this pack was nevertheless validation-only.",
        "",
        "## Reproduction and artifacts",
        "",
        (
            f"Exact recorded commands: "
            f"[`commands.jsonl`]({_relative_link(run_dir, command_path)})."
        ),
        "",
        "Primary artifacts:",
        "",
        "- [`run_manifest.json`](run_manifest.json)",
        "- [`EXECUTION_SPEC.md`](EXECUTION_SPEC.md)",
        "- [`artifact_inventory.json`](artifact_inventory.json)",
        "- [`code_snapshot/source_manifest.json`](code_snapshot/source_manifest.json)",
        "- [`analysis_plan_lock.json`](analysis_plan_lock.json)",
        "- [`analysis_interpretation_lock.json`](analysis_interpretation_lock.json)",
        "- [`plot_range_lock.json`](plot_range_lock.json)",
        "- [`protocol_corrections.json`](protocol_corrections.json)",
        "- [`interrupted_runs.json`](interrupted_runs.json)",
        "- [`discarded_checkpoint_cleanup.json`](discarded_checkpoint_cleanup.json)",
        "- [`lambda_star_lock.json`](lambda_star_lock.json)",
        "- [`lambda_selection_validation.csv`](lambda_selection_validation.csv)",
        "- [`decoder_checkpoint_lock.json`](decoder_checkpoint_lock.json)",
        "- [`baseline_parity.csv`](baseline_parity.csv)",
        "- [`baseline_geometry_parity.csv`](baseline_geometry_parity.csv)",
        "- [`baseline_comprehensive_parity_gate.json`](baseline_comprehensive_parity_gate.json)",
        "- [`lambda_sweep_validation.csv`](lambda_sweep_validation.csv)",
        "- [`lambda_sweep_test.csv`](lambda_sweep_test.csv)",
        "- [`axis_sweep_validation.csv`](axis_sweep_validation.csv)",
        "- [`axis_sweep_test.csv`](axis_sweep_test.csv)",
        "- [`decoder_target_adaptation.csv`](decoder_target_adaptation.csv)",
        "- [`decoder_dual_interface.csv`](decoder_dual_interface.csv)",
        "- [`manifold_diagnostics.csv`](manifold_diagnostics.csv)",
        "- [`seed_summary.csv`](seed_summary.csv)",
        "- [`paired_statistics.csv`](paired_statistics.csv)",
        "- [`bootstrap_seed_manifest.json`](bootstrap_seed_manifest.json)",
        "- [`rebuttal_444_four_panel.svg`](rebuttal_444_four_panel.svg)",
        "- [`target_axis_curves.svg`](target_axis_curves.svg)",
        "",
    ]
    return "\n".join(lines)


def _write_inventory(run_dir: Path, paths: Sequence[Path]) -> None:
    rows = []
    for path in sorted({path.resolve() for path in paths}):
        rows.append(
            {
                "path": _relative_link(run_dir, path),
                "bytes": int(path.stat().st_size),
                "sha256": file_sha256(path),
            }
        )
    _json_dump(rows, run_dir / "artifact_inventory.json")


def _snapshot_reproducibility_code(run_dir: Path) -> list[Path]:
    snapshot_root = run_dir / "code_snapshot"
    paths: list[Path] = []
    rows: list[dict[str, Any]] = []
    for relative in REPRODUCIBILITY_SOURCE_FILES:
        source = (ROOT / relative).resolve()
        if not source.is_file():
            raise RuntimeError(
                f"Reproducibility source file is missing: {source}"
            )
        destination = snapshot_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        source_sha256 = file_sha256(source)
        snapshot_sha256 = file_sha256(destination)
        if source_sha256 != snapshot_sha256:
            raise RuntimeError(
                f"Reproducibility source copy hash mismatch: {source}"
            )
        rows.append(
            {
                "source": str(source),
                "source_sha256": source_sha256,
                "snapshot": _relative_link(run_dir, destination),
                "snapshot_sha256": snapshot_sha256,
            }
        )
        paths.append(destination)
    manifest_path = snapshot_root / "source_manifest.json"
    _json_dump(rows, manifest_path)
    paths.append(manifest_path)
    return paths


def _source_artifact_paths(
    inventory: Mapping[str, Any],
    *,
    base: Path,
) -> list[Path]:
    paths: set[Path] = set()
    evaluation_fields = (
        "validation_summary",
        "test_summary",
        "natural_validation_summary",
        "adapted_validation_summary",
        "natural_test_summary",
        "adapted_test_summary",
    )
    for group in ("natural_evaluations", "decoder_evaluations"):
        for specification in inventory[group]:
            for field in evaluation_fields:
                if field not in specification:
                    continue
                summary = _resolve(base, specification[field])
                paths.add(summary)
                evaluation = _json_load(summary)
                checkpoint = Path(evaluation["checkpoint"]).resolve()
                paths.add(checkpoint)
                training_summary = checkpoint.parent / "training_summary.json"
                if training_summary.exists():
                    paths.add(training_summary)
                    for name in (
                        "config.json",
                        "recipe.json",
                        "training_curve.csv",
                    ):
                        candidate = checkpoint.parent / name
                        if candidate.exists():
                            paths.add(candidate)
                    training_log = checkpoint.parent.parent / "train.log"
                    if training_log.exists():
                        paths.add(training_log)
                for name in (
                    "aggregate_metrics.csv",
                    "bootstrap_ci.csv",
                    "geometry_sample_metrics.csv.gz",
                    "sample_metrics.csv.gz",
                ):
                    candidate = summary.parent / name
                    if candidate.exists():
                        paths.add(candidate)
                evaluation_log = (
                    summary.parent.parent
                    / f"{str(evaluation['split']).lower()}.log"
                )
                if evaluation_log.exists():
                    paths.add(evaluation_log)
            if "training_summary" in specification:
                training = _resolve(base, specification["training_summary"])
                paths.add(training)
                for name in ("recipe.json", "learning_curve.csv", "best.pt"):
                    candidate = training.parent / name
                    if candidate.exists():
                        paths.add(candidate)
                training_log = training.parent.parent / "train.log"
                if training_log.exists():
                    paths.add(training_log)
    for specification in inventory["manifold_evaluations"]:
        diagnostics = _resolve(base, specification["diagnostics"])
        paths.add(diagnostics)
        for name in (
            "manifold_sample_metrics.csv.gz",
            "manifold_summary.json",
        ):
            candidate = diagnostics.parent / name
            if candidate.exists():
                paths.add(candidate)
        summary_path = diagnostics.parent / "manifold_summary.json"
        if summary_path.exists():
            summary = _json_load(summary_path)
            reference = Path(summary["reference"]).resolve()
            paths.add(reference)
            reference_summary = reference.parent / "reference_summary.json"
            if reference_summary.exists():
                paths.add(reference_summary)
    paths.add(_resolve(base, inventory["paired_statistics"]))
    axis_ci = _resolve(base, inventory["paired_statistics"]).parent / (
        "axis_curve_test_ci.csv"
    )
    if axis_ci.exists():
        paths.add(axis_ci)
    return sorted(paths)


def _update_run_manifest(
    *,
    run_dir: Path,
    inventory_path: Path,
    natural: pd.DataFrame,
    decoders: pd.DataFrame,
    code_snapshot_manifest: Path,
) -> None:
    path = run_dir / "run_manifest.json"
    manifest = _json_load(path)
    command_path = run_dir / "commands.jsonl"
    command_rows = [
        json.loads(line)
        for line in command_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    checkpoint_columns = (
        ("alignment_checkpoints", natural),
        ("decoder_checkpoints", decoders),
    )
    checkpoints: dict[str, list[dict[str, Any]]] = {}
    for name, frame in checkpoint_columns:
        unique = frame[
            [
                "label",
                "seed",
                "lambda_align",
                "decoder_regime",
                "checkpoint",
                "checkpoint_sha256",
            ]
        ].drop_duplicates()
        checkpoints[name] = unique.sort_values(
            ["seed", "lambda_align", "decoder_regime"]
        ).to_dict(orient="records")
    decoder_training_seconds = 0.0
    for specification in _json_load(inventory_path)["decoder_evaluations"]:
        summary = _json_load(
            _resolve(inventory_path.parent, specification["training_summary"])
        )
        decoder_training_seconds += float(summary["elapsed_seconds"])
    alignment_training_seconds = 0.0
    seen_training_paths: set[Path] = set()
    for checkpoint in natural["checkpoint"].drop_duplicates():
        candidate = Path(checkpoint).parent / "training_summary.json"
        if candidate.exists() and candidate not in seen_training_paths:
            seen_training_paths.add(candidate)
            summary = _json_load(candidate)
            alignment_training_seconds += float(
                summary.get(
                    "elapsed_seconds_total",
                    summary["elapsed_seconds_this_invocation"],
                )
            )
    manifest["completion"] = {
        "status": "COMPLETE",
        "completed_at_unix": time.time(),
        "started_at_unix": float(command_rows[0]["timestamp_unix"]),
        "wall_elapsed_seconds": float(
            time.time() - float(command_rows[0]["timestamp_unix"])
        ),
        "recorded_command_count": int(len(command_rows)),
        "commands_jsonl": str(command_path),
        "commands_jsonl_sha256": file_sha256(command_path),
        "execution_spec_sha256": file_sha256(
            run_dir / "EXECUTION_SPEC.md"
        ),
        "analysis_plan_lock_sha256": file_sha256(
            run_dir / "analysis_plan_lock.json"
        ),
        "analysis_interpretation_lock_sha256": file_sha256(
            run_dir / "analysis_interpretation_lock.json"
        ),
        "plot_range_lock_sha256": file_sha256(
            run_dir / "plot_range_lock.json"
        ),
        "protocol_corrections_sha256": file_sha256(
            run_dir / "protocol_corrections.json"
        ),
        "interrupted_runs_sha256": file_sha256(
            run_dir / "interrupted_runs.json"
        ),
        "discarded_checkpoint_cleanup_sha256": file_sha256(
            run_dir / "discarded_checkpoint_cleanup.json"
        ),
        "lambda_star_lock_sha256": file_sha256(
            run_dir / "lambda_star_lock.json"
        ),
        "lambda_selection_validation_sha256": file_sha256(
            run_dir / "lambda_selection_validation.csv"
        ),
        "decoder_checkpoint_lock_sha256": file_sha256(
            run_dir / "decoder_checkpoint_lock.json"
        ),
        "bootstrap_seed_manifest_sha256": file_sha256(
            run_dir / "bootstrap_seed_manifest.json"
        ),
        "finalization_inputs": str(inventory_path),
        "finalization_inputs_sha256": file_sha256(inventory_path),
        "code_snapshot_manifest": str(code_snapshot_manifest),
        "code_snapshot_manifest_sha256": file_sha256(
            code_snapshot_manifest
        ),
        "seeds": sorted(
            {
                int(value)
                for value in pd.concat(
                    [natural["seed"], decoders["seed"]],
                    ignore_index=True,
                )
            }
        ),
        "lambda_align_values": sorted(
            {
                float(value)
                for value in natural["lambda_align"]
            }
        ),
        "alignment_training_elapsed_seconds_sum": (
            alignment_training_seconds
        ),
        "decoder_training_elapsed_seconds_sum": decoder_training_seconds,
        **checkpoints,
    }
    _json_dump(manifest, path)


def finalize(args: argparse.Namespace) -> None:
    run_dir = args.run_dir.resolve()
    _record_command(run_dir, sys.argv)
    inventory_path = args.inventory.resolve()
    base = inventory_path.parent
    inventory = _json_load(inventory_path)
    lambda_lock_path = run_dir / "lambda_star_lock.json"
    decoder_lock_path = run_dir / "decoder_checkpoint_lock.json"
    lambda_lock = _json_load(lambda_lock_path)
    decoder_lock = _json_load(decoder_lock_path)
    if lambda_lock.get("status") != LOCKED_STATUS:
        raise RuntimeError("Finalization requires a valid lambda_star lock.")
    if decoder_lock.get("status") != LOCKED_STATUS:
        raise RuntimeError("Finalization requires a valid decoder checkpoint lock.")
    _validate_plot_range_lock(run_dir)
    lambda_star = float(lambda_lock["lambda_star"])

    natural, natural_axis = _collect_natural(
        inventory["natural_evaluations"],
        base=base,
    )
    decoders, decoder_axis = _collect_decoders(
        inventory["decoder_evaluations"],
        base=base,
    )
    manifold = _collect_manifold(
        inventory["manifold_evaluations"],
        base=base,
    )
    _validate_manifold_coverage(
        natural=natural,
        manifold=manifold,
    )
    _validate_confirmation_coverage(
        natural,
        decoders,
        lambda_star=lambda_star,
    )
    _validate_checkpoint_locks(
        run_dir=run_dir,
        lambda_lock=lambda_lock,
        decoder_lock=decoder_lock,
        natural=natural,
        decoders=decoders,
    )
    _validate_correctness_artifacts(
        run_dir=run_dir,
        natural=natural,
        decoders=decoders,
    )
    paired_path = _resolve(base, inventory["paired_statistics"])
    paired = pd.read_csv(paired_path)
    if int(paired["bootstrap_reps"].min()) < 10000:
        raise RuntimeError("Final paired statistics use fewer than 10,000 resamples.")
    _validate_paired_statistics_coverage(
        paired=paired,
        natural=natural,
        decoders=decoders,
    )
    axis_ci_path = paired_path.parent / "axis_curve_test_ci.csv"
    axis_ci = pd.read_csv(axis_ci_path)
    _validate_bootstrap_seed_manifest(
        run_dir=run_dir,
        paired=paired,
        axis_ci=axis_ci,
    )
    natural_axis = _apply_locked_test_axis_ci(natural_axis, axis_ci)
    decoder_axis = _apply_locked_test_axis_ci(decoder_axis, axis_ci)

    natural[natural["split"].eq("val")].sort_values(
        ["seed", "lambda_align"]
    ).to_csv(run_dir / "lambda_sweep_validation.csv", index=False)
    natural[natural["split"].eq("test")].sort_values(
        ["seed", "lambda_align"]
    ).to_csv(run_dir / "lambda_sweep_test.csv", index=False)
    natural_axis[natural_axis["split"].eq("val")].sort_values(
        ["seed", "lambda_align", "c"]
    ).to_csv(run_dir / "axis_sweep_validation.csv", index=False)
    natural_axis[natural_axis["split"].eq("test")].sort_values(
        ["seed", "lambda_align", "c"]
    ).to_csv(run_dir / "axis_sweep_test.csv", index=False)
    decoders[decoders["decoder_regime"].eq("A")].sort_values(
        ["split", "seed", "lambda_align"]
    ).to_csv(run_dir / "decoder_target_adaptation.csv", index=False)
    decoders[decoders["decoder_regime"].eq("B")].sort_values(
        ["split", "seed", "lambda_align"]
    ).to_csv(run_dir / "decoder_dual_interface.csv", index=False)
    manifold.sort_values(
        ["split", "decoder_regime", "seed", "lambda_align", "candidate"]
    ).to_csv(run_dir / "manifold_diagnostics.csv", index=False)

    seed_summary = _seed_summary(
        natural,
        natural_axis,
        decoders,
        decoder_axis,
        manifold,
        lambda_star=lambda_star,
    )
    seed_summary.to_csv(run_dir / "seed_summary.csv", index=False)
    if paired_path != (run_dir / "paired_statistics.csv").resolve():
        paired.to_csv(run_dir / "paired_statistics.csv", index=False)

    outcome = _outcome(
        decoders,
        manifold,
        paired,
        lambda_star=lambda_star,
    )
    _json_dump(outcome, run_dir / "outcome_classification.json")
    _plot_figure(
        run_dir=run_dir,
        natural=natural,
        natural_axis=natural_axis,
        decoders=decoders,
        decoder_axis=decoder_axis,
        paired=paired,
        lambda_star=lambda_star,
    )
    _plot_axis_metrics(
        run_dir=run_dir,
        natural_axis=natural_axis,
        lambda_star=lambda_star,
    )
    report = _report(
        run_dir=run_dir,
        outcome=outcome,
        lambda_star_lock=lambda_lock,
        natural=natural,
        natural_axis=natural_axis,
        decoders=decoders,
        manifold=manifold,
        seed_summary=seed_summary,
        paired=paired,
    )
    report_path = run_dir / "REBUTTAL_444_RESULTS.md"
    report_path.write_text(report, encoding="utf-8")
    code_snapshot_paths = _snapshot_reproducibility_code(run_dir)
    code_snapshot_manifest = (
        run_dir / "code_snapshot" / "source_manifest.json"
    )

    required = [
        run_dir / name
        for name in (
            "run_manifest.json",
            "EXECUTION_SPEC.md",
            "analysis_plan_lock.json",
            "analysis_interpretation_lock.json",
            "plot_range_lock.json",
            "protocol_corrections.json",
            "interrupted_runs.json",
            "discarded_checkpoint_cleanup.json",
            "lambda_star_lock.json",
            "lambda_selection_validation.csv",
            "decoder_checkpoint_lock.json",
            "baseline_parity.csv",
            "baseline_geometry_parity.csv",
            "baseline_comprehensive_parity_gate.json",
            "lambda_sweep_validation.csv",
            "lambda_sweep_test.csv",
            "axis_sweep_validation.csv",
            "axis_sweep_test.csv",
            "decoder_target_adaptation.csv",
            "decoder_dual_interface.csv",
            "manifold_diagnostics.csv",
            "seed_summary.csv",
            "paired_statistics.csv",
            "axis_curve_test_ci.csv",
            "bootstrap_seed_manifest.json",
            "rebuttal_444_four_panel.svg",
            "rebuttal_444_four_panel.pdf",
            "rebuttal_444_four_panel.png",
            "target_axis_curves.svg",
            "target_axis_curves.pdf",
            "outcome_classification.json",
            "REBUTTAL_444_RESULTS.md",
        )
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"Final package is missing artifacts: {missing}")
    _update_run_manifest(
        run_dir=run_dir,
        inventory_path=inventory_path,
        natural=natural,
        decoders=decoders,
        code_snapshot_manifest=code_snapshot_manifest,
    )
    source_paths = _source_artifact_paths(inventory, base=base)
    comprehensive_gate = _json_load(
        run_dir / "baseline_comprehensive_parity_gate.json"
    )
    for field in ("reference_summary", "reference_geometry"):
        if field in comprehensive_gate:
            source_paths.append(
                Path(comprehensive_gate[field]).resolve()
            )
    manifest_before_completion = _json_load(run_dir / "run_manifest.json")
    alignment_implementation = manifest_before_completion[
        "alignment_training_implementation"
    ]
    source_paths.append(
        Path(alignment_implementation["trainer"]).resolve()
    )
    if "environment_provenance" in alignment_implementation:
        environment_provenance = Path(
            alignment_implementation["environment_provenance"]
        ).resolve()
        source_paths.append(environment_provenance)
        requirements = environment_provenance.parent / "requirements.txt"
        if requirements.exists():
            source_paths.append(requirements)
    snapshot_root = Path(
        alignment_implementation["submitted_code_snapshot"]
    ).resolve()
    source_paths.extend(
        [
            snapshot_root / "train_urf.py",
            snapshot_root / "models" / "urf_model.py",
            snapshot_root / "models" / "molecule_nerf.py",
            snapshot_root / "utils" / "data_utils.py",
        ]
    )
    baseline_root = (
        run_dir.parents[2]
        / "20260313-164030_urf_joint_v1.1_adapter"
    )
    source_paths.extend(
        path
        for path in (
            baseline_root / "train.log",
            baseline_root / "config.yaml",
            baseline_root / "cmd.txt",
        )
        if path.exists()
    )
    print(
        json.dumps(outcome, indent=2, sort_keys=True),
        flush=True,
    )
    internal_paths = [
        path
        for path in run_dir.rglob("*")
        if (
            path.is_file()
            and path.name not in {
                "artifact_inventory.json",
                "finalize.log",
            }
            and not path.name.endswith(".tmp")
        )
    ]
    _write_inventory(
        run_dir,
        [
            *required,
            *source_paths,
            *code_snapshot_paths,
            *internal_paths,
            inventory_path,
        ],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Finalize the locked UniRxnAxis 4/4/4 result package."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    finalize(parse_args())


if __name__ == "__main__":
    main()
