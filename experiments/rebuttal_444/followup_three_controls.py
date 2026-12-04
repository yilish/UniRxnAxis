from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.rebuttal_444.protocol import file_sha256  # noqa: E402
from experiments.rebuttal_444.run import (  # noqa: E402
    _fixed_checkpoint_decoder_allowlist,
    _record_command,
    _summary_metric_map,
)


PARENT_RUN = (
    ROOT
    / "experiments"
    / "rebuttal_444"
    / "results"
    / "20260731_fixed_baseline_decoder_controls"
)
FOLLOWUP_RUN = PARENT_RUN / "fixed_checkpoint_followup_three_controls"
SOURCE_CHECKPOINT = (
    ROOT
    / "experiments"
    / "20260313-164030_urf_joint_v1.1_adapter"
    / "flow_nerf_baseline_epoch_1809.pt"
)
EXPECTED_SOURCE_SHA256 = (
    "47c8800d85374ef0d6b6f02e7ad30872869b3f7f1eef313dbc7b27de7b91f392"
)
SEEDS = (42, 43, 44)
STATE_ORDER = (
    "no_update",
    "parallel_only",
    "residual_only",
    "full",
    "target_encoder_oracle",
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


def _b_root(parent_run: Path, followup_run: Path, seed: int) -> Path:
    if int(seed) == 42:
        return parent_run / "decoder" / "regime_B" / "lambda_0.1" / "seed_42"
    return followup_run / "decoder_b" / f"seed_{int(seed)}"


def _c_root(followup_run: Path, seed: int) -> Path:
    return followup_run / "decoder_c" / f"seed_{int(seed)}"


def _metric_row(
    *,
    regime: str,
    seed: int,
    selection: str,
    summary: Mapping[str, Any],
    natural_s1: float,
) -> dict[str, Any]:
    metrics = _summary_metric_map(summary)
    s1 = float(metrics["full"]["official_exact_match"])
    z_target = float(
        metrics["target_encoder_oracle"]["official_exact_match"]
    )
    smid = float(metrics["parallel_only"]["official_exact_match"])
    residual = float(metrics["residual_only"]["official_exact_match"])
    row: dict[str, Any] = {
        "split": str(summary["split"]),
        "regime": regime,
        "seed": int(seed),
        "selection": selection,
        "checkpoint": str(Path(summary["checkpoint"]).resolve()),
        "checkpoint_sha256": str(summary["checkpoint_sha256"]),
        "s0_top1": float(metrics["no_update"]["official_exact_match"]),
        "smid_top1": smid,
        "residual_top1": residual,
        "s1_top1": s1,
        "z_target_top1": z_target,
        "exec_ratio": z_target / s1 if s1 > 0.0 else math.nan,
        "s1_drop_vs_natural": natural_s1 - s1,
        "residual_recovery": residual / s1 if s1 > 0.0 else math.nan,
        "residual_advantage": residual - smid,
        "s1_minus_smid": s1 - smid,
        "s1_minus_residual": s1 - residual,
    }
    for state in STATE_ORDER:
        prefix = {
            "no_update": "s0",
            "parallel_only": "smid",
            "residual_only": "residual",
            "full": "s1",
            "target_encoder_oracle": "z_target",
        }[state]
        values = metrics[state]
        row[f"{prefix}_edit_f1"] = float(values["edit_pair_f1"])
        row[f"{prefix}_formed_f1"] = float(values["formed_f1"])
        row[f"{prefix}_center_f1"] = float(values["center_atom_f1"])
        row[f"{prefix}_invalid_rate"] = float(values["invalid_rate"])
    return row


def _effective_updates(training: Mapping[str, Any]) -> int:
    if "optimizer_updates" in training:
        return int(training["optimizer_updates"])
    samples = int(training["train_samples"])
    batch_size = int(training["batch_size"])
    return int(training["completed_epochs"]) * (samples // batch_size)


def _checkpoint_for_epoch(
    training: Mapping[str, Any],
    epoch: int,
) -> tuple[Path, str]:
    records = {
        int(record["epoch"]): record
        for record in training.get("epoch_checkpoints", [])
    }
    if int(epoch) not in records:
        raise RuntimeError(f"Missing Decoder C checkpoint for epoch {epoch}.")
    record = records[int(epoch)]
    checkpoint = Path(record["checkpoint"]).resolve()
    checksum = file_sha256(checkpoint)
    if checksum != str(record["checkpoint_sha256"]):
        raise RuntimeError(f"Decoder C epoch {epoch} checkpoint hash mismatch.")
    return checkpoint, checksum


def _validate_training_match(
    *,
    seed: int,
    b_training: Mapping[str, Any],
    c_training: Mapping[str, Any],
) -> dict[str, Any]:
    if tuple(c_training.get("interfaces", ())) != ("S1", "S1"):
        raise RuntimeError(f"Decoder C seed {seed} has the wrong interfaces.")
    if bool(c_training.get("z_target_training_exposure", True)):
        raise RuntimeError(f"Decoder C seed {seed} received z_target in training.")
    if b_training["trainable_parameter_names"] != c_training[
        "trainable_parameter_names"
    ]:
        raise RuntimeError(f"Decoder B/C seed {seed} trainable scopes differ.")
    matched_fields = (
        "source_checkpoint_sha256",
        "optimizer",
        "learning_rate",
        "weight_decay",
        "batch_size",
        "amp",
        "grad_clip_norm",
        "scheduler",
        "max_epochs",
        "seed",
        "train_samples",
        "validation_samples",
    )
    mismatches = [
        field
        for field in matched_fields
        if b_training.get(field) != c_training.get(field)
    ]
    if mismatches:
        raise RuntimeError(
            f"Decoder B/C seed {seed} config mismatch: {mismatches}."
        )
    b_updates = _effective_updates(b_training)
    c_updates = _effective_updates(c_training)
    if b_updates != c_updates:
        raise RuntimeError(
            f"Decoder B/C seed {seed} update mismatch: {b_updates} != {c_updates}."
        )
    for field in (
        "decoder_initialization_sha256",
        "frozen_initialization_sha256",
        "batch_order_epoch_1_sha256",
    ):
        if field in b_training and b_training[field] != c_training.get(field):
            raise RuntimeError(f"Decoder B/C seed {seed} mismatch for {field}.")
    if b_training["frozen_parameter_verification"][
        "upstream_latents_bitwise_unchanged"
    ] is not True or c_training["frozen_parameter_verification"][
        "upstream_latents_bitwise_unchanged"
    ] is not True:
        raise RuntimeError(f"Decoder B/C seed {seed} upstream latents changed.")
    if b_training["frozen_parameter_verification"][
        "upstream_latent_hashes_before"
    ] != c_training["frozen_parameter_verification"][
        "upstream_latent_hashes_before"
    ]:
        raise RuntimeError(f"Decoder B/C seed {seed} upstream hashes differ.")
    return {
        "seed": int(seed),
        "optimizer_updates": b_updates,
        "trainable_parameters_identical": True,
        "upstream_latent_hashes_identical": True,
        "initialization_hash_compared": bool(
            "decoder_initialization_sha256" in b_training
        ),
        "batch_order_hash_compared": bool(
            "batch_order_epoch_1_sha256" in b_training
        ),
    }


def lock_followup(args: argparse.Namespace) -> None:
    parent_run = args.parent_run.resolve()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    _record_command(run_dir, sys.argv)
    source_checkpoint = args.checkpoint.resolve()
    source_sha256 = file_sha256(source_checkpoint)
    if source_sha256 != EXPECTED_SOURCE_SHA256:
        raise RuntimeError("Submitted checkpoint SHA-256 mismatch.")
    parent_allowed = _fixed_checkpoint_decoder_allowlist(parent_run)
    if parent_allowed is None or source_sha256 not in parent_allowed:
        raise RuntimeError("Parent fixed-checkpoint package parity failed.")
    parent_lock = parent_run / "fixed_checkpoint_decoder_lock.json"
    natural_path = (
        parent_run.parent
        / "20260731_locked_minimum_pack"
        / "baseline"
        / "val"
        / "evaluation_summary.json"
    )
    natural = _json_load(natural_path)
    natural_metrics = _summary_metric_map(natural)
    natural_s1 = float(natural_metrics["full"]["official_exact_match"])

    entries: list[dict[str, Any]] = []
    b_rows: list[dict[str, Any]] = []
    c_rows: list[dict[str, Any]] = []
    matching: list[dict[str, Any]] = []
    for seed in SEEDS:
        b_root = _b_root(parent_run, run_dir, seed)
        b_training_path = b_root / "train" / "training_summary.json"
        b_validation_path = b_root / "val" / "evaluation_summary.json"
        b_training = _json_load(b_training_path)
        b_validation = _json_load(b_validation_path)
        b_checkpoint = Path(b_training["best_checkpoint"]).resolve()
        b_sha256 = file_sha256(b_checkpoint)
        if b_sha256 != str(b_training["best_checkpoint_sha256"]):
            raise RuntimeError(f"Decoder B seed {seed} checkpoint mismatch.")
        if str(b_validation.get("checkpoint_sha256")) != b_sha256:
            raise RuntimeError(
                f"Decoder B seed {seed} validation checkpoint mismatch."
            )
        b_row = _metric_row(
            regime="B",
            seed=seed,
            selection="own_best",
            summary=b_validation,
            natural_s1=natural_s1,
        )
        b_row["selected_epoch"] = int(b_training["selected_epoch"])
        b_row["optimizer_updates"] = _effective_updates(b_training)
        b_row["qualified"] = bool(
            b_row["exec_ratio"] >= 0.80
            and b_row["s1_drop_vs_natural"] <= 0.02
        )
        if not b_row["qualified"]:
            raise RuntimeError(f"Decoder B seed {seed} failed validation qualification.")
        b_rows.append(b_row)
        entries.append(
            {
                "regime": "B",
                "seed": int(seed),
                "selection": "own_best",
                "selected_epoch": int(b_training["selected_epoch"]),
                "qualified": True,
                "checkpoint": str(b_checkpoint),
                "checkpoint_sha256": b_sha256,
                "training_summary": str(b_training_path.resolve()),
                "training_summary_sha256": file_sha256(b_training_path),
                "validation_summary": str(b_validation_path.resolve()),
                "validation_summary_sha256": file_sha256(b_validation_path),
            }
        )

        c_root = _c_root(run_dir, seed)
        c_training_path = c_root / "train" / "training_summary.json"
        c_training = _json_load(c_training_path)
        matching.append(
            _validate_training_match(
                seed=seed,
                b_training=b_training,
                c_training=c_training,
            )
        )
        selections = {
            "b_step": int(b_training["selected_epoch"]),
            "own_best": int(c_training["selected_epoch"]),
        }
        for selection, epoch in selections.items():
            if selection == "own_best":
                checkpoint = Path(c_training["best_checkpoint"]).resolve()
                checksum = file_sha256(checkpoint)
                if checksum != str(c_training["best_checkpoint_sha256"]):
                    raise RuntimeError(
                        f"Decoder C seed {seed} own-best hash mismatch."
                    )
            else:
                checkpoint, checksum = _checkpoint_for_epoch(c_training, epoch)
            validation_path = (
                c_root / "val" / selection / "evaluation_summary.json"
            )
            validation = _json_load(validation_path)
            if str(validation.get("checkpoint_sha256")) != checksum:
                raise RuntimeError(
                    f"Decoder C seed {seed}/{selection} validation "
                    "checkpoint mismatch."
                )
            row = _metric_row(
                regime="C",
                seed=seed,
                selection=selection,
                summary=validation,
                natural_s1=natural_s1,
            )
            row["selected_epoch"] = int(epoch)
            row["optimizer_updates"] = _effective_updates(c_training)
            c_rows.append(row)
            entries.append(
                {
                    "regime": "C",
                    "seed": int(seed),
                    "selection": selection,
                    "selected_epoch": int(epoch),
                    "checkpoint": str(checkpoint),
                    "checkpoint_sha256": checksum,
                    "training_summary": str(c_training_path.resolve()),
                    "training_summary_sha256": file_sha256(c_training_path),
                    "validation_summary": str(validation_path.resolve()),
                    "validation_summary_sha256": file_sha256(validation_path),
                }
            )

    pd.DataFrame(b_rows).to_csv(
        run_dir / "decoder_b_multiseed_validation.csv",
        index=False,
    )
    pd.DataFrame(c_rows).to_csv(
        run_dir / "decoder_c_matched_validation.csv",
        index=False,
    )
    lock = {
        "status": "locked_on_validation",
        "kind": "fixed_checkpoint_three_control_followup",
        "locked_at_unix": time.time(),
        "test_metrics_read_before_lock": False,
        "seed_42_decoder_b_reused_from_parent_lock": True,
        "parent_fixed_run": str(parent_run),
        "parent_fixed_lock": str(parent_lock.resolve()),
        "parent_fixed_lock_sha256": file_sha256(parent_lock),
        "source_checkpoint": str(source_checkpoint),
        "source_checkpoint_sha256": source_sha256,
        "natural_validation_summary": str(natural_path.resolve()),
        "natural_validation_summary_sha256": file_sha256(natural_path),
        "qualification_rule": {
            "minimum_exec_ratio": 0.80,
            "maximum_s1_absolute_drop": 0.02,
        },
        "matching_verification": matching,
        "entries": entries,
    }
    _json_dump(lock, run_dir / "followup_lock.json")
    print(f"Saved validation-only follow-up lock to {run_dir}", flush=True)


def projection_reach(args: argparse.Namespace) -> None:
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    _record_command(run_dir, sys.argv)
    geometry_path = args.geometry.resolve()
    frame = pd.read_csv(geometry_path).sort_values("sample_id")
    if len(frame) != 5007 or frame["sample_id"].duplicated().any():
        raise RuntimeError("Projection reach input is not the locked 5,007-sample test set.")
    if float(frame["reconstruction_error"].max()) > 1e-6:
        raise RuntimeError("Projection reconstruction tolerance failed.")
    if float(frame["orthogonality_error"].max()) > 1e-5:
        raise RuntimeError("Projection orthogonality tolerance failed.")

    rho = frame["rho"].to_numpy(dtype=np.float64)
    parallel_over_g = np.divide(
        frame["parallel_norm"].to_numpy(dtype=np.float64),
        frame["g_norm"].to_numpy(dtype=np.float64),
        out=np.zeros(len(frame), dtype=np.float64),
        where=frame["g_norm"].to_numpy(dtype=np.float64) > 0.0,
    )
    parallel_over_delta = frame["parallel_fraction"].to_numpy(dtype=np.float64)
    perp_over_delta = frame["perp_fraction"].to_numpy(dtype=np.float64)
    rows = [
        {"quantity": "rho", "statistic": "count", "value": float(len(rho))},
        {"quantity": "rho", "statistic": "mean", "value": float(rho.mean())},
        {
            "quantity": "rho",
            "statistic": "standard_error",
            "value": float(rho.std(ddof=1) / math.sqrt(len(rho))),
        },
        {"quantity": "rho", "statistic": "median", "value": float(np.median(rho))},
        {"quantity": "rho", "statistic": "std", "value": float(rho.std(ddof=1))},
        {"quantity": "rho", "statistic": "min", "value": float(rho.min())},
        {"quantity": "rho", "statistic": "max", "value": float(rho.max())},
    ]
    for percentile in (5, 10, 25, 75, 90, 95):
        rows.append(
            {
                "quantity": "rho",
                "statistic": f"p{percentile}",
                "value": float(np.percentile(rho, percentile)),
            }
        )
    fractions = {
        "fraction_lt_0": rho < 0.0,
        "fraction_0_to_0.25": (rho >= 0.0) & (rho < 0.25),
        "fraction_0.25_to_0.50": (rho >= 0.25) & (rho < 0.50),
        "fraction_0.50_to_1.00": (rho >= 0.50) & (rho <= 1.00),
        "fraction_gt_1": rho > 1.0,
    }
    rows.extend(
        {
            "quantity": "rho",
            "statistic": name,
            "value": float(mask.mean()),
        }
        for name, mask in fractions.items()
    )
    for name, values in (
        ("parallel_norm_over_g_norm", parallel_over_g),
        ("parallel_norm_over_delta_norm", parallel_over_delta),
        ("perp_norm_over_delta_norm", perp_over_delta),
    ):
        rows.extend(
            [
                {"quantity": name, "statistic": "mean", "value": float(values.mean())},
                {
                    "quantity": name,
                    "statistic": "median",
                    "value": float(np.median(values)),
                },
            ]
        )
    pd.DataFrame(rows).to_csv(
        run_dir / "projection_reach_summary.csv",
        index=False,
    )
    np.savez_compressed(
        run_dir / "projection_reach_per_sample.npz",
        sample_id=frame["sample_id"].to_numpy(dtype=np.int64),
        rho=rho,
        parallel_norm_over_g_norm=parallel_over_g,
        parallel_norm_over_delta_norm=parallel_over_delta,
        perp_norm_over_delta_norm=perp_over_delta,
        geometry_source_sha256=np.asarray(file_sha256(geometry_path)),
    )

    figure, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
    axes[0].hist(rho, bins=80, color="#0072B2", edgecolor="none")
    axes[0].axvline(0.0, color="#333333", linewidth=1.0)
    axes[0].axvline(1.0, color="#D55E00", linestyle="--", linewidth=1.2)
    axes[0].set_xlabel("Signed endpoint reach rho")
    axes[0].set_ylabel("Samples")
    axes[0].set_title("a  Projection-reach histogram", loc="left")
    ordered = np.sort(rho)
    ecdf = np.arange(1, len(ordered) + 1, dtype=np.float64) / len(ordered)
    axes[1].plot(ordered, ecdf, color="#0072B2", linewidth=1.5)
    axes[1].axvline(0.0, color="#333333", linewidth=1.0)
    axes[1].axvline(1.0, color="#D55E00", linestyle="--", linewidth=1.2)
    axes[1].set_xlabel("Signed endpoint reach rho")
    axes[1].set_ylabel("Empirical CDF")
    axes[1].set_title("b  Projection-reach ECDF", loc="left")
    for axis in axes:
        axis.grid(color="#D8D8D8", linewidth=0.6)
        axis.set_axisbelow(True)
    figure.tight_layout()
    for extension in ("svg", "pdf", "png"):
        figure.savefig(
            run_dir / f"projection_reach_histogram.{extension}",
            dpi=220,
            bbox_inches="tight",
        )
    plt.close(figure)
    print(f"Saved projection reach artifacts to {run_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    lock = subparsers.add_parser("lock")
    lock.add_argument("--run-dir", type=Path, default=FOLLOWUP_RUN)
    lock.add_argument("--parent-run", type=Path, default=PARENT_RUN)
    lock.add_argument("--checkpoint", type=Path, default=SOURCE_CHECKPOINT)
    lock.set_defaults(func=lock_followup)

    projection = subparsers.add_parser("projection-reach")
    projection.add_argument("--run-dir", type=Path, default=FOLLOWUP_RUN)
    projection.add_argument(
        "--geometry",
        type=Path,
        default=(
            PARENT_RUN.parent
            / "20260731_locked_minimum_pack"
            / "baseline"
            / "test"
            / "geometry_sample_metrics.csv.gz"
        ),
    )
    projection.set_defaults(func=projection_reach)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
