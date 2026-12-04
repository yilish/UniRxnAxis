from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.rebuttal_444.finalize import (  # noqa: E402
    CI_METRIC_MAP,
    STATE_ORDER,
    _attach_best_validation_c,
    _markdown_table,
    _outcome,
    finalize,
)
from experiments.rebuttal_444.protocol import C_GRID, file_sha256  # noqa: E402


def test_best_axis_coefficient_is_propagated_from_validation_only() -> None:
    rows = []
    for split, values in (
        ("val", [(0.0, 0.1), (1.0, 0.4), (2.0, 0.3)]),
        ("test", [(0.0, 0.1), (1.0, 0.2), (2.0, 0.9)]),
    ):
        for coefficient, top1 in values:
            rows.append(
                {
                    "label": "checkpoint",
                    "seed": 42,
                    "lambda_align": 0.1,
                    "decoder_regime": "natural",
                    "split": split,
                    "c": coefficient,
                    "top1": top1,
                }
            )
    output = _attach_best_validation_c(pd.DataFrame(rows))
    assert set(output["best_validation_c"]) == {1.0}
    selected_test = output[
        output["split"].eq("test")
        & output["is_best_validation_c"]
    ]
    assert selected_test.iloc[0]["c"] == 1.0
    assert selected_test.iloc[0]["top1"] == 0.2


def test_markdown_table_has_no_optional_dependency() -> None:
    rendered = _markdown_table(
        pd.DataFrame({"name": ["x"], "value": [0.123456]})
    )
    assert "| name | value |" in rendered
    assert "| x | 0.1235 |" in rendered


def _decision_fixture() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    decoder_rows = []
    manifold_rows = []
    paired_rows = []
    for seed in (42, 43, 44):
        label = f"decoder_b_seed_{seed}"
        for split in ("val", "test"):
            decoder_rows.append(
                {
                    "label": label,
                    "seed": seed,
                    "lambda_align": 0.3,
                    "decoder_regime": "B",
                    "split": split,
                    "qualified_decoder_executable_reference": True,
                    "exec_ratio": 0.9,
                    "s1_absolute_drop": 0.01,
                    "residual_recovery": 0.95,
                    "residual_advantage": 0.2,
                }
            )
        for candidate, distance in (
            ("residual", 1.0),
            ("parallel", 1.1),
            ("target_g", 1.2),
        ):
            manifold_rows.append(
                {
                    "seed": seed,
                    "lambda_align": 0.3,
                    "decoder_regime": "B",
                    "split": "test",
                    "candidate": candidate,
                    "nearest_distance_mean": distance,
                }
            )
        paired_rows.append(
            {
                "label": label,
                "contrast": "residual_minus_smid",
                "lower95": 0.17,
                "mcnemar_exact_two_sided_p": 1e-10,
            }
        )
    return (
        pd.DataFrame(decoder_rows),
        pd.DataFrame(manifold_rows),
        pd.DataFrame(paired_rows),
    )


def test_outcome_rules_are_mechanical() -> None:
    decoders, manifold, paired = _decision_fixture()
    strong = _outcome(
        decoders,
        manifold,
        paired,
        lambda_star=0.3,
    )
    assert strong["classification"] == "strong_support"

    decoders.loc[
        decoders["seed"].eq(44)
        & decoders["split"].eq("test"),
        "exec_ratio",
    ] = 0.49
    unusable_test_interface = _outcome(
        decoders,
        manifold,
        paired,
        lambda_star=0.3,
    )
    assert (
        unusable_test_interface["classification"]
        == "reference_axis_or_decoder_interface_artifact"
    )
    decoders.loc[
        decoders["seed"].eq(44)
        & decoders["split"].eq("test"),
        "exec_ratio",
    ] = 0.9

    manifold.loc[
        manifold["candidate"].eq("residual"),
        "nearest_distance_mean",
    ] = 0.5
    partial = _outcome(
        decoders,
        manifold,
        paired,
        lambda_star=0.3,
    )
    assert partial["classification"] == "partial_support"

    decoders.loc[
        decoders["seed"].eq(44)
        & decoders["split"].eq("test"),
        "residual_advantage",
    ] = 0.04
    artifact = _outcome(
        decoders,
        manifold,
        paired,
        lambda_star=0.3,
    )
    assert (
        artifact["classification"]
        == "reference_axis_or_decoder_interface_artifact"
    )


def _write_json(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_evaluation(
    directory: Path,
    *,
    checkpoint: Path,
    split: str,
    label: str,
    lambda_align: float,
    decoder_regime: str,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    variants = list(STATE_ORDER) + [
        f"axis_c_{float(coefficient):g}"
        for coefficient in C_GRID
    ]
    aggregate = []
    ci_rows = []
    for index, variant in enumerate(variants):
        if variant == "full":
            top1 = 0.64 if decoder_regime == "natural" else 0.63
        elif variant == "target_encoder_oracle":
            top1 = 0.20 if decoder_regime == "natural" else 0.58
        elif variant == "residual_only":
            top1 = 0.60
        elif variant == "parallel_only":
            top1 = 0.10 if decoder_regime == "natural" else 0.20
        elif variant == "no_update":
            top1 = 0.04
        else:
            coefficient = float(variant.removeprefix("axis_c_"))
            top1 = 0.04 + 0.10 * coefficient
        metrics = {
            "split": split,
            "variant": variant,
            "num_samples": 10,
            "official_exact_match": top1,
            "edit_pair_f1": min(top1 + 0.2, 1.0),
            "formed_f1": min(top1 + 0.1, 1.0),
            "broken_f1": 0.9,
            "center_atom_f1": min(top1 + 0.15, 1.0),
            "invalid_rate": 0.05,
        }
        aggregate.append(metrics)
        for source, target in CI_METRIC_MAP.items():
            aggregate_source = {
                "official_correct": "official_exact_match",
                "invalid_output": "invalid_rate",
            }.get(source, source)
            mean = float(metrics[aggregate_source])
            ci_rows.append(
                {
                    "variant": variant,
                    "metric": source,
                    "aggregation": "synthetic",
                    "n": 10,
                    "mean": mean,
                    "lower95": max(0.0, mean - 0.01),
                    "upper95": min(1.0, mean + 0.01),
                    "std": 0.005,
                }
            )
    geometry_summary = {}
    for field in (
        "rho",
        "cosine",
        "parallel_fraction",
        "perp_fraction",
    ):
        geometry_summary[field] = {
            "mean": 0.7,
            "median": 0.7,
            "std": 0.1,
            "p10": 0.5,
            "p25": 0.6,
            "p75": 0.8,
            "p90": 0.9,
            "min": 0.1,
            "max": 1.1,
        }
    geometry_summary["rho_fractions"] = {
        "rho_lt_0": 0.01,
        "rho_between_0_and_1": 0.98,
        "rho_gt_1": 0.01,
    }
    summary = {
        "label": label,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": file_sha256(checkpoint),
        "lambda_align": lambda_align,
        "split": split,
        "num_samples": 10,
        "canonical_epsilon": 1e-8,
        "axis_c_grid": list(C_GRID),
        "aggregate_metrics": aggregate,
        "geometry_summary": geometry_summary,
        "max_reconstruction_error": 1e-8,
        "max_orthogonality_error": 1e-8,
    }
    pd.DataFrame(aggregate).to_csv(
        directory / "aggregate_metrics.csv",
        index=False,
    )
    pd.DataFrame(ci_rows).to_csv(
        directory / "bootstrap_ci.csv",
        index=False,
    )
    sample_rows = [
        {
            "sample_id": sample_id,
            "split": split,
            "variant": variant,
            "pred_smiles": f"pred-{sample_id}",
            "gt_smiles": f"target-{sample_id}",
        }
        for variant in variants
        for sample_id in range(10)
    ]
    pd.DataFrame(sample_rows).to_csv(
        directory / "sample_metrics.csv.gz",
        index=False,
        compression="gzip",
    )
    pd.DataFrame(
        {
            "sample_id": np.arange(10, dtype=np.int64),
        }
    ).to_csv(
        directory / "geometry_sample_metrics.csv.gz",
        index=False,
        compression="gzip",
    )
    path = directory / "evaluation_summary.json"
    _write_json(summary, path)
    return path


def test_finalize_end_to_end_with_synthetic_artifacts(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "EXECUTION_SPEC.md").write_text(
        "# Synthetic execution spec\n",
        encoding="utf-8",
    )
    (run_dir / "environment.txt").write_text("synthetic\n", encoding="utf-8")
    (run_dir / "final_protocol_tests.log").write_text(
        "15 passed\n",
        encoding="utf-8",
    )
    (run_dir / "commands.jsonl").write_text(
        json.dumps(
            {
                "timestamp_unix": 1.0,
                "cwd": str(ROOT),
                "argv": ["synthetic"],
                "command": "synthetic",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    _write_json(
        {
            "environment": {"gpu": "synthetic"},
            "alignment_training_implementation": {
                "trainer": str(
                    ROOT
                    / "experiments"
                    / "rebuttal_444"
                    / "train_alignment_snapshot.py"
                ),
                "submitted_code_snapshot": str(
                    ROOT
                    / "experiments"
                    / "20260313-164030_urf_joint_v1.1_adapter"
                    / "code"
                ),
            },
        },
        run_dir / "run_manifest.json",
    )
    _write_json({"status": "locked"}, run_dir / "analysis_plan_lock.json")
    _write_json(
        {"status": "locked"},
        run_dir / "analysis_interpretation_lock.json",
    )
    _write_json(
        {
            "status": "LOCKED_BEFORE_NEW_CHECKPOINT_STRUCTURED_DECODING",
            "ranges": {
                "accuracy_and_f1_y": [0.0, 1.0],
                "target_axis_c_x": [-0.05, 2.05],
                "lambda_align_log_x": [0.02, 4.0],
                "exec_ratio_x": [0.0, 2.0],
                "residual_advantage_y": [-1.0, 1.0],
            },
            "selection_use": False,
        },
        run_dir / "plot_range_lock.json",
    )
    _write_json([], run_dir / "protocol_corrections.json")
    _write_json([], run_dir / "interrupted_runs.json")
    _write_json(
        {
            "formal_checkpoint_files_removed": False,
            "files": [],
            "total_bytes_removed": 0,
        },
        run_dir / "discarded_checkpoint_cleanup.json",
    )
    _write_json(
        {
            "status": "LOCKED_BEFORE_NEW_TEST_EVALUATION",
            "lambda_star": 0.3,
        },
        run_dir / "lambda_star_lock.json",
    )
    _write_json(
        {"status": "LOCKED_BEFORE_NEW_TEST_EVALUATION"},
        run_dir / "decoder_checkpoint_lock.json",
    )
    pd.DataFrame({"parity_pass": [True]}).to_csv(
        run_dir / "baseline_parity.csv",
        index=False,
    )
    pd.DataFrame({"parity_pass": [True]}).to_csv(
        run_dir / "baseline_geometry_parity.csv",
        index=False,
    )
    _write_json(
        {
            "status": "PASS",
            "decode_metric_tolerance": 1e-12,
            "legacy_geometry_tolerance": 1e-6,
        },
        run_dir / "baseline_comprehensive_parity_gate.json",
    )

    natural_specs = []
    natural_paths = {}
    natural_keys = [
        (0.03, 42),
        (0.10, 42),
        (0.30, 42),
        (1.00, 42),
        (0.10, 43),
        (0.10, 44),
        (0.30, 43),
        (0.30, 44),
    ]
    for lambda_align, seed in natural_keys:
        root = tmp_path / f"natural_{lambda_align:g}_{seed}"
        checkpoint = root / "model.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(f"natural-{lambda_align}-{seed}".encode())
        label = f"natural_lambda_{lambda_align:g}_seed_{seed}"
        val = _write_evaluation(
            root / "val",
            checkpoint=checkpoint,
            split="val",
            label=label,
            lambda_align=lambda_align,
            decoder_regime="natural",
        )
        test = _write_evaluation(
            root / "test",
            checkpoint=checkpoint,
            split="test",
            label=label,
            lambda_align=lambda_align,
            decoder_regime="natural",
        )
        natural_paths[(lambda_align, seed)] = (checkpoint, val, test)
        natural_specs.append(
            {
                "label": label,
                "seed": seed,
                "lambda_align": lambda_align,
                "validation_summary": str(val),
                "test_summary": str(test),
            }
        )

    decoder_specs = []
    paired_rows = []
    decoder_keys = [
        ("A", 0.10, 42),
        ("A", 0.30, 42),
        *[
            ("B", lambda_align, seed)
            for lambda_align in (0.10, 0.30)
            for seed in (42, 43, 44)
        ],
    ]
    for regime, lambda_align, seed in decoder_keys:
        source, natural_val, natural_test = natural_paths[
            (lambda_align, seed)
        ]
        root = tmp_path / f"decoder_{regime}_{lambda_align:g}_{seed}"
        checkpoint = root / "train" / "best.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(
            f"decoder-{regime}-{lambda_align}-{seed}".encode()
        )
        label = f"decoder_{regime}_lambda_{lambda_align:g}_seed_{seed}"
        training = {
            "status": "complete",
            "best_checkpoint": str(checkpoint.resolve()),
            "best_checkpoint_sha256": file_sha256(checkpoint),
            "source_checkpoint": str(source.resolve()),
            "source_checkpoint_sha256": file_sha256(source),
            "selected_epoch": 2,
            "selected_validation_objective": 0.1,
            "trainable_parameter_tensors": 3,
            "trainable_parameter_elements": 100,
            "elapsed_seconds": 1.0,
            "test_metrics_read_during_training": False,
            "frozen_parameter_verification": {
                "upstream_latents_bitwise_unchanged": True
            },
        }
        training_path = root / "train" / "training_summary.json"
        _write_json(training, training_path)
        val = _write_evaluation(
            root / "val",
            checkpoint=checkpoint,
            split="val",
            label=label,
            lambda_align=lambda_align,
            decoder_regime=regime,
        )
        test = _write_evaluation(
            root / "test",
            checkpoint=checkpoint,
            split="test",
            label=label,
            lambda_align=lambda_align,
            decoder_regime=regime,
        )
        decoder_specs.append(
            {
                "label": label,
                "regime": regime,
                "seed": seed,
                "lambda_align": lambda_align,
                "training_summary": str(training_path),
                "natural_validation_summary": str(natural_val),
                "adapted_validation_summary": str(val),
                "natural_test_summary": str(natural_test),
                "adapted_test_summary": str(test),
            }
        )
    for specification, summary_field in [
        *[
            (specification, "test_summary")
            for specification in natural_specs
        ],
        *[
            (specification, "adapted_test_summary")
            for specification in decoder_specs
        ],
    ]:
        summary = json.loads(
            Path(specification[summary_field]).read_text(
                encoding="utf-8"
            )
        )
        metrics = {
            row["variant"]: row
            for row in summary["aggregate_metrics"]
        }
        contrast_values = {
            "residual_minus_smid": (
                metrics["residual_only"]["official_exact_match"]
                - metrics["parallel_only"]["official_exact_match"]
            ),
            "s1_minus_residual": (
                metrics["full"]["official_exact_match"]
                - metrics["residual_only"]["official_exact_match"]
            ),
            "z_target_minus_smid": (
                metrics["target_encoder_oracle"][
                    "official_exact_match"
                ]
                - metrics["parallel_only"]["official_exact_match"]
            ),
        }
        for contrast, mean in contrast_values.items():
            paired_rows.append(
                {
                    "label": specification["label"],
                    "contrast": contrast,
                    "bootstrap_reps": 10000,
                    "bootstrap_base_seed": 42,
                    "bootstrap_seed": 123,
                    "mean": mean,
                    "lower95": mean - 0.01,
                    "upper95": mean + 0.01,
                    "mcnemar_exact_two_sided_p": (
                        1e-8
                        if contrast == "residual_minus_smid"
                        else np.nan
                    ),
                }
            )

    manifold_specs = []
    for lambda_align, seed in natural_keys:
        manifold_root = (
            tmp_path / f"manifold_{lambda_align:g}_{seed}"
        )
        reference = (
            manifold_root
            / "train_reference"
            / "train_reference.npz"
        )
        reference.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            reference,
            realized=np.zeros((10, 2), dtype=np.float32),
        )
        reference_sha256 = file_sha256(reference)
        source_checkpoint = natural_paths[(lambda_align, seed)][0]
        _write_json(
            {
                "kind": "train_only_realized_displacement_reference",
                "split": "train",
                "checkpoint": str(source_checkpoint.resolve()),
                "checkpoint_sha256": file_sha256(source_checkpoint),
                "reference": str(reference.resolve()),
                "reference_sha256": reference_sha256,
                "num_samples": 10,
            },
            reference.parent / "reference_summary.json",
        )
        for split in ("val", "test"):
            path = (
                manifold_root
                / split
                / "manifold_diagnostics.csv"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            rows = []
            for candidate, distance in (
                ("realized", 0.9),
                ("parallel", 1.1),
                ("residual", 1.0),
                ("target_g", 1.2),
                *[
                    (
                        f"axis_c_{float(coefficient):g}",
                        1.0 + 0.1 * float(coefficient),
                    )
                    for coefficient in C_GRID
                ],
            ):
                rows.append(
                        {
                            "label": (
                                f"natural_lambda_{lambda_align:g}_"
                                f"seed_{seed}"
                            ),
                        "checkpoint": str(
                            natural_paths[(lambda_align, seed)][0]
                        ),
                        "checkpoint_sha256": file_sha256(
                            natural_paths[(lambda_align, seed)][0]
                        ),
                        "split": split,
                        "candidate": candidate,
                        "num_samples": 10,
                        "nearest_distance_mean": distance,
                        "nearest_distance_median": distance,
                        "distance_percentile_mean": 0.5,
                        "raw_norm_mean": 1.0,
                        "norm_percentile_mean": 0.5,
                        "max_cosine_mean": 0.7,
                        "exact_match": 0.5,
                        "distance_failure_correlation": 0.1,
                        "distance_failure_correlation_p": 0.2,
                    }
                )
            pd.DataFrame(rows).to_csv(path, index=False)
            manifold_sample_rows = [
                {
                    "sample_id": sample_id,
                    "split": split,
                    "candidate": row["candidate"],
                    "nearest_distance": row[
                        "nearest_distance_mean"
                    ],
                    "distance_percentile": row[
                        "distance_percentile_mean"
                    ],
                    "raw_norm": row["raw_norm_mean"],
                    "norm_percentile": row[
                        "norm_percentile_mean"
                    ],
                    "max_cosine_to_train_realized": row[
                        "max_cosine_mean"
                    ],
                    "official_correct": sample_id % 2,
                    "failure": 1 - sample_id % 2,
                }
                for row in rows
                for sample_id in range(10)
            ]
            pd.DataFrame(manifold_sample_rows).to_csv(
                path.parent / "manifold_sample_metrics.csv.gz",
                index=False,
                compression="gzip",
            )
            _write_json(
                {
                    "label": (
                        f"natural_lambda_{lambda_align:g}_seed_{seed}"
                    ),
                    "split": split,
                    "checkpoint": str(source_checkpoint.resolve()),
                    "checkpoint_sha256": file_sha256(
                        source_checkpoint
                    ),
                    "reference": str(reference.resolve()),
                    "reference_sha256": reference_sha256,
                    "num_samples": 10,
                    "candidate_count": len(rows),
                },
                path.parent / "manifold_summary.json",
            )
            manifold_specs.append(
                {
                    "label": (
                        f"natural_lambda_{lambda_align:g}_seed_{seed}"
                    ),
                    "seed": seed,
                    "lambda_align": lambda_align,
                    "decoder_regime": "natural",
                    "split": split,
                    "diagnostics": str(path),
                }
            )

    paired_path = run_dir / "paired_statistics.csv"
    pd.DataFrame(paired_rows).to_csv(paired_path, index=False)
    axis_ci_rows = []
    axis_sources = [
        *[
            (
                specification,
                "natural",
                specification["test_summary"],
            )
            for specification in natural_specs
        ],
        *[
            (
                specification,
                specification["regime"],
                specification["adapted_test_summary"],
            )
            for specification in decoder_specs
        ],
    ]
    for specification, regime, summary_path in axis_sources:
        summary = json.loads(
            Path(summary_path).read_text(encoding="utf-8")
        )
        metrics = {
            row["variant"]: row
            for row in summary["aggregate_metrics"]
        }
        for coefficient in C_GRID:
            values = metrics[f"axis_c_{float(coefficient):g}"]
            for source, aggregate_name in (
                ("official_correct", "official_exact_match"),
                ("edit_pair_f1", "edit_pair_f1"),
                ("formed_f1", "formed_f1"),
                ("center_atom_f1", "center_atom_f1"),
                ("invalid_output", "invalid_rate"),
            ):
                mean = float(values[aggregate_name])
                axis_ci_rows.append(
                    {
                        "label": specification["label"],
                        "seed": specification["seed"],
                        "lambda_align": specification["lambda_align"],
                        "decoder_regime": regime,
                        "c": coefficient,
                        "metric": source,
                        "bootstrap_reps": 10000,
                        "bootstrap_base_seed": 42,
                        "bootstrap_seed": 123,
                        "mean": mean,
                        "lower95": max(0.0, mean - 0.01),
                        "upper95": min(1.0, mean + 0.01),
                    }
                )
    pd.DataFrame(axis_ci_rows).to_csv(
        run_dir / "axis_curve_test_ci.csv",
        index=False,
    )
    all_test_labels = [
        *[specification["label"] for specification in natural_specs],
        *[specification["label"] for specification in decoder_specs],
    ]
    _write_json(
        {
            "base_seed": 42,
            "bootstrap_reps": 10000,
            "regimes": [
                {
                    "label": label,
                    "base_seed": 42,
                    "derived_seed": 123,
                    "bootstrap_reps": 10000,
                    "num_samples": 10,
                    "sample_id_sha256": "synthetic",
                    "resampling_unit": "sample_id",
                    "shared_resamples_across_label_metrics": True,
                    "method": (
                        "exact nonparametric sample bootstrap via "
                        "multinomial counts"
                    ),
                }
                for label in all_test_labels
            ],
        },
        run_dir / "bootstrap_seed_manifest.json",
    )
    inventory = {
        "natural_evaluations": natural_specs,
        "decoder_evaluations": decoder_specs,
        "manifold_evaluations": manifold_specs,
        "paired_statistics": str(paired_path),
    }
    inventory_path = run_dir / "finalization_inputs.json"
    _write_json(inventory, inventory_path)
    correctness_path = run_dir / "correctness_synthetic.npz"
    np.savez_compressed(
        correctness_path,
        sample_id=np.arange(3, dtype=np.int64),
        residual_only=np.ones(3, dtype=np.int8),
    )
    for label in [
        *[specification["label"] for specification in natural_specs],
        *[specification["label"] for specification in decoder_specs],
    ]:
        np.savez_compressed(
            run_dir / f"correctness_{label}.npz",
            sample_id=np.arange(10, dtype=np.int64),
            **{
                variant: np.ones(10, dtype=np.int8)
                for variant in STATE_ORDER
            },
        )
    selected_natural_checkpoint = natural_paths[(0.30, 42)][0]
    lambda_input_path = run_dir / "lambda_validation_inputs.json"
    decoder_input_path = run_dir / "decoder_validation_inputs.json"
    _write_json([], lambda_input_path)
    _write_json([], decoder_input_path)
    lambda_selection_path = (
        run_dir / "lambda_selection_validation.csv"
    )
    baseline_validation_summary = json.loads(
        natural_paths[(0.10, 42)][1].read_text(encoding="utf-8")
    )
    selected_validation_summary = json.loads(
        natural_paths[(0.30, 42)][1].read_text(encoding="utf-8")
    )
    baseline_validation_metrics = {
        row["variant"]: row
        for row in baseline_validation_summary["aggregate_metrics"]
    }
    selected_validation_metrics = {
        row["variant"]: row
        for row in selected_validation_summary["aggregate_metrics"]
    }
    selected_s1_validation = float(
        selected_validation_metrics["full"][
            "official_exact_match"
        ]
    )
    selected_z_target_validation = float(
        selected_validation_metrics["target_encoder_oracle"][
            "official_exact_match"
        ]
    )
    lambda_selection_rows = []
    for lambda_align in (0.03, 0.10, 0.30, 1.00):
        checkpoint, validation_path, _ = natural_paths[
            (lambda_align, 42)
        ]
        validation_summary = json.loads(
            validation_path.read_text(encoding="utf-8")
        )
        metrics = {
            row["variant"]: row
            for row in validation_summary["aggregate_metrics"]
        }
        s1_top1 = float(
            metrics["full"]["official_exact_match"]
        )
        z_target_top1 = float(
            metrics["target_encoder_oracle"][
                "official_exact_match"
            ]
        )
        lambda_selection_rows.append(
            {
                "split": "val",
                "seed": 42,
                "lambda_align": lambda_align,
                "checkpoint": str(checkpoint.resolve()),
                "checkpoint_sha256": file_sha256(checkpoint),
                "s1_top1": s1_top1,
                "z_target_top1": z_target_top1,
                "exec_ratio": z_target_top1 / s1_top1,
            }
        )
    pd.DataFrame(lambda_selection_rows).to_csv(
        lambda_selection_path,
        index=False,
    )
    _write_json(
        {
            "status": "LOCKED_BEFORE_NEW_TEST_EVALUATION",
            "lambda_star": 0.3,
            "seed": 42,
            "executable_regime": True,
            "selection_input": str(lambda_input_path.resolve()),
            "selection_input_sha256": file_sha256(
                lambda_input_path
            ),
            "validation_rows_sha256": file_sha256(
                lambda_selection_path
            ),
            "baseline_s1_validation": float(
                baseline_validation_metrics["full"][
                    "official_exact_match"
                ]
            ),
            "selected_s1_validation": selected_s1_validation,
            "selected_z_target_validation": (
                selected_z_target_validation
            ),
            "selected_exec_ratio": (
                selected_z_target_validation
                / selected_s1_validation
            ),
            "selected_checkpoint": str(
                selected_natural_checkpoint.resolve()
            ),
            "selected_checkpoint_sha256": file_sha256(
                selected_natural_checkpoint
            ),
        },
        run_dir / "lambda_star_lock.json",
    )
    decoder_lock_entries = []
    for specification in decoder_specs:
        training = json.loads(
            Path(specification["training_summary"]).read_text(
                encoding="utf-8"
            )
        )
        natural_summary = json.loads(
            Path(
                specification["natural_validation_summary"]
            ).read_text(encoding="utf-8")
        )
        adapted_summary = json.loads(
            Path(
                specification["adapted_validation_summary"]
            ).read_text(encoding="utf-8")
        )
        natural_metrics = {
            row["variant"]: row
            for row in natural_summary["aggregate_metrics"]
        }
        adapted_metrics = {
            row["variant"]: row
            for row in adapted_summary["aggregate_metrics"]
        }
        adapted_s1 = float(
            adapted_metrics["full"]["official_exact_match"]
        )
        exec_ratio = float(
            adapted_metrics["target_encoder_oracle"][
                "official_exact_match"
            ]
            / adapted_s1
        )
        s1_drop = float(
            natural_metrics["full"]["official_exact_match"]
            - adapted_s1
        )
        qualified = bool(
            specification["regime"] == "B"
            and exec_ratio >= 0.80
            and s1_drop <= 0.02
        )
        decoder_lock_entries.append(
            {
                "label": specification["label"],
                "regime": specification["regime"],
                "seed": specification["seed"],
                "lambda_align": specification["lambda_align"],
                "source_checkpoint": training["source_checkpoint"],
                "source_checkpoint_sha256": training[
                    "source_checkpoint_sha256"
                ],
                "checkpoint": training["best_checkpoint"],
                "checkpoint_sha256": training[
                    "best_checkpoint_sha256"
                ],
                "selected_epoch": training["selected_epoch"],
                "validation_exec_ratio": exec_ratio,
                "validation_s1_absolute_drop": s1_drop,
                "qualified": qualified,
            }
        )
    _write_json(
        {
            "status": "LOCKED_BEFORE_NEW_TEST_EVALUATION",
            "lambda_star": 0.3,
            "validation_inputs": str(decoder_input_path.resolve()),
            "validation_inputs_sha256": file_sha256(
                decoder_input_path
            ),
            "qualification_rule": {
                "minimum_exec_ratio": 0.80,
                "maximum_s1_absolute_drop": 0.02,
            },
            "entries": decoder_lock_entries,
        },
        run_dir / "decoder_checkpoint_lock.json",
    )
    finalize(
        argparse.Namespace(
            run_dir=run_dir,
            inventory=inventory_path,
        )
    )
    assert (run_dir / "REBUTTAL_444_RESULTS.md").exists()
    assert (run_dir / "rebuttal_444_four_panel.svg").exists()
    assert (run_dir / "target_axis_curves.svg").exists()
    outcome = json.loads(
        (run_dir / "outcome_classification.json").read_text(
            encoding="utf-8"
        )
    )
    assert outcome["classification"] == "strong_support"
    code_manifest = (
        run_dir / "code_snapshot" / "source_manifest.json"
    )
    assert code_manifest.exists()
    artifact_inventory = json.loads(
        (run_dir / "artifact_inventory.json").read_text(
            encoding="utf-8"
        )
    )
    inventoried_paths = {
        row["path"] for row in artifact_inventory
    }
    assert "correctness_synthetic.npz" in inventoried_paths
    assert (
        "code_snapshot/experiments/rebuttal_444/finalize.py"
        in inventoried_paths
    )
