from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest, pearsonr
from torch.utils.data import DataLoader, Subset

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
from analysis.readout.paper_results_polish import bootstrap_values  # noqa: E402
from analysis.readout.rebuttal_phase1 import (  # noqa: E402
    _autocast,
    _configure_decoder_only,
    _decoder_loss_for_endpoint,
    _decoder_modules_train,
    _evaluate_joint_losses,
)
from analysis.readout.selective_ablation import (  # noqa: E402
    _decode_endpoint_state,
    _extract_direction_state,
)
from data.dataset_h5 import UniRxnFlowH5Dataset  # noqa: E402
from experiments.rebuttal_444.protocol import (  # noqa: E402
    C_GRID,
    EPSILON,
    LOCKED_STATUS,
    STATE_ORDER,
    assert_checkpoint_sha256_is_locked,
    assert_retro_decoder_inputs_are_product_side,
    assert_test_evaluation_is_locked,
    axis_endpoint,
    baseline_parity_gate,
    bootstrap_mean_matrix,
    canonical_decomposition,
    decoder_training_interfaces,
    endpoint_states,
    equal_interface_loss,
    file_sha256,
    masked_mean_pool,
    select_lambda_star,
    tensor_sha256,
)
from train_urf import (  # noqa: E402
    CudaBatchPrefetcher,
    _build_lr_scheduler,
    _register_initial_lrs,
    build_urf_model,
)


PACKAGE_ROOT = ROOT / "experiments" / "rebuttal_444"
RESULTS_ROOT = PACKAGE_ROOT / "results"
# The interpreter used to launch the alignment training subprocess. This was
# hardcoded to the author's conda env, which exists on no other machine and
# leaked a home directory. It is recorded in the run metadata and used as
# argv[0] of a subprocess, never compared for equality, so defaulting to the
# interpreter running this file is both portable and faithful.
SUBMITTED_ALIGNMENT_PYTHON = Path(
    os.environ.get("UNIRXNAXIS_ALIGNMENT_PYTHON", sys.executable)
).resolve()
DEFAULT_RUN_ID = "20260731_locked_minimum_pack"
DEFAULT_RUN_DIR = RESULTS_ROOT / DEFAULT_RUN_ID
BASELINE_REFERENCE_DIR = (
    ROOT
    / "analysis"
    / "readout"
    / "outputs"
    / "20260731_rebuttal_phase1"
    / "exp_a"
    / "lambda_0.1"
    / "eval"
)
REPORT_METRICS = (
    "official_correct",
    "edit_pair_f1",
    "formed_f1",
    "broken_f1",
    "center_atom_f1",
    "invalid_output",
)
EXPECTED_BASELINE_TOP1 = {
    "no_update": 0.04054323946474935,
    "parallel_only": 0.09966047533453165,
    "residual_only": 0.6303175554224086,
    "full": 0.6440982624325944,
    "target_encoder_oracle": 0.11104453764729379,
}
TARGET_INFORMATION_BOUNDARY = {
    "audit_time_target_uses": [
        "target encoder representation z_target",
        "existing active-target mask required by the canonical decomposition",
    ],
    "decoder_state_inputs": [
        "product-side anchor encoding",
        "product-side bonds and fixed source elements",
        "product-derived decoder padding mask",
        "direction context",
        "the explicitly supplied endpoint tensor",
    ],
    "target_graph_labels_after_state_construction": (
        "used only for structured training loss or post-decode evaluation metrics"
    ),
}


def _set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _json_dump(payload: Any, path: Path) -> None:
    _ensure_dir(path.parent)
    json_dump(payload, path)


def _run_text(command: Sequence[str]) -> str:
    result = subprocess.run(
        list(command),
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return f"<exit={result.returncode}> {result.stderr.strip()}"
    return result.stdout.strip()


def _record_command(run_dir: Path, argv: Sequence[str]) -> None:
    _ensure_dir(run_dir)
    record = {
        "timestamp_unix": time.time(),
        "cwd": str(ROOT),
        "argv": list(argv),
        "command": subprocess.list2cmdline(list(argv)),
    }
    with (run_dir / "commands.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def _limit_dataset(dataset, max_samples: int):
    if int(max_samples) <= 0:
        return dataset
    return Subset(dataset, list(range(min(int(max_samples), len(dataset)))))


def _loader(
    dataset,
    *,
    batch_size: int,
    num_workers: int,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=bool(int(num_workers) > 0),
    )


def _manifest(args: argparse.Namespace) -> None:
    run_dir = _ensure_dir(args.run_dir.resolve())
    _record_command(run_dir, sys.argv)
    data_paths = {
        split: (args.h5_root / f"unirxnflow_50k_{split}.h5").resolve()
        for split in ("train", "val", "test")
    }
    csv_paths = {
        split: (args.h5_root / f"uspto50k_{split}.csv").resolve()
        for split in ("train", "val", "test")
    }
    tracked_status = _run_text(
        ["git", "status", "--porcelain=v1", "--untracked-files=no"]
    )
    untracked_status = _run_text(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"]
    ).splitlines()
    checkpoint = args.checkpoint.resolve()
    manifest = {
        "protocol": "minimum_unirxnaxis_experiment_pack_444",
        "run_id": run_dir.name,
        "repository": str(ROOT),
        "git_commit": _run_text(["git", "rev-parse", "HEAD"]),
        "tracked_worktree_status": tracked_status,
        "untracked_file_count": int(len(untracked_status)),
        "untracked_status_sha256": hashlib_text("\n".join(untracked_status)),
        "baseline_checkpoint": str(checkpoint),
        "baseline_checkpoint_sha256": file_sha256(checkpoint),
        "baseline_epoch": 1809,
        "baseline_training_command": (
            ROOT
            / "experiments"
            / "20260313-164030_urf_joint_v1.1_adapter"
            / "cmd.txt"
        ).read_text(encoding="utf-8").strip(),
        "baseline_config": str(
            ROOT
            / "experiments"
            / "20260313-164030_urf_joint_v1.1_adapter"
            / "config.yaml"
        ),
        "alignment_training_implementation": {
            "trainer": str(
                PACKAGE_ROOT / "train_alignment_snapshot.py"
            ),
            "python_executable": str(SUBMITTED_ALIGNMENT_PYTHON),
            "python_version": "3.10.18",
            "torch_version": "2.4.0+cu121",
            "environment_provenance": str(
                ROOT
                / "wandb"
                / "run-20260313_164030-aqheufe4"
                / "files"
                / "wandb-metadata.json"
            ),
            "submitted_code_snapshot": str(
                ROOT
                / "experiments"
                / "20260313-164030_urf_joint_v1.1_adapter"
                / "code"
            ),
            "fresh_model_schema_must_match_submitted_checkpoint": True,
        },
        "data": {
            split: {
                "h5_path": str(data_paths[split]),
                "h5_sha256": file_sha256(data_paths[split]),
                "csv_path": str(csv_paths[split]),
                "csv_sha256": file_sha256(csv_paths[split]),
                "num_samples": int(len(load_h5_dataset(split, args.h5_root))),
            }
            for split in ("train", "val", "test")
        },
        "canonical_decomposition": {
            "domain": "flattened token-feature entries under active-target mask",
            "epsilon": EPSILON,
            "inactive_slot_convention": (
                "parallel update is zero outside M; residual retains the full "
                "realized update outside M; direct-axis c*g uses the full natural "
                "target displacement so c=1 exactly equals z_target"
            ),
            "axis_c_grid": list(C_GRID),
        },
        "target_information_boundary": TARGET_INFORMATION_BOUNDARY,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None
            ),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "known_test_exposure_limitation": (
            "The submitted baseline and earlier Phase 1-3 analyses had already "
            "exposed test results. Every new model/checkpoint choice in this run "
            "is nevertheless restricted to validation artifacts."
        ),
        "protocol_tests": (
            "pytest -q experiments/rebuttal_444/test_protocol.py "
            "experiments/rebuttal_444/test_finalize.py"
        ),
    }
    _json_dump(manifest, run_dir / "run_manifest.json")
    freeze = _run_text([sys.executable, "-m", "pip", "freeze"])
    (run_dir / "environment.txt").write_text(freeze + "\n", encoding="utf-8")
    print(f"Saved manifest to {run_dir / 'run_manifest.json'}", flush=True)


def _collate_baseline(args: argparse.Namespace) -> None:
    run_dir = args.run_dir.resolve()
    _record_command(run_dir, sys.argv)
    evaluation_dir = args.evaluation_dir.resolve()
    gate = json.loads(
        (evaluation_dir / "baseline_parity_gate.json").read_text(
            encoding="utf-8"
        )
    )
    if gate.get("status") != "PASS":
        raise RuntimeError("Cannot collate a failed baseline parity gate.")
    aggregate = pd.read_csv(evaluation_dir / "aggregate_metrics.csv")
    confidence = pd.read_csv(evaluation_dir / "bootstrap_ci.csv")
    reference_summary_path = args.reference_summary.resolve()
    reference_summary = json.loads(
        reference_summary_path.read_text(encoding="utf-8")
    )
    reference_metrics = {
        str(row["variant"]): row
        for row in reference_summary["aggregate_metrics"]
    }
    if str(reference_summary["checkpoint_sha256"]) != file_sha256(
        args.checkpoint.resolve()
    ):
        raise RuntimeError("Baseline parity reference checkpoint mismatch.")
    comparison_tolerance = float(args.metric_tolerance)
    rows: list[dict[str, Any]] = []
    for variant in STATE_ORDER:
        aggregate_row = aggregate[
            aggregate["variant"].eq(variant)
        ].iloc[0]
        row: dict[str, Any] = {
            "split": "test",
            "variant": variant,
            "expected_top1": EXPECTED_BASELINE_TOP1[variant],
            "top1": float(aggregate_row["official_exact_match"]),
            "edit_f1": float(aggregate_row["edit_pair_f1"]),
            "formed_f1": float(aggregate_row["formed_f1"]),
            "broken_f1": float(aggregate_row["broken_f1"]),
            "center_f1": float(aggregate_row["center_atom_f1"]),
            "invalid_rate": float(aggregate_row["invalid_rate"]),
            "reference_artifact": str(reference_summary_path),
        }
        reference = reference_metrics[variant]
        metric_comparisons: list[bool] = []
        for observed_column, reference_column, output_prefix in (
            ("official_exact_match", "official_exact_match", "top1"),
            ("edit_pair_f1", "edit_pair_f1", "edit_f1"),
            ("formed_f1", "formed_f1", "formed_f1"),
            ("broken_f1", "broken_f1", "broken_f1"),
            ("center_atom_f1", "center_atom_f1", "center_f1"),
            ("invalid_rate", "invalid_rate", "invalid_rate"),
        ):
            observed_value = float(aggregate_row[observed_column])
            reference_value = float(reference[reference_column])
            absolute_error = abs(observed_value - reference_value)
            metric_pass = absolute_error <= comparison_tolerance
            row[f"{output_prefix}_reference"] = reference_value
            row[f"{output_prefix}_absolute_error"] = absolute_error
            row[f"{output_prefix}_parity_pass"] = metric_pass
            metric_comparisons.append(metric_pass)
        row["parity_pass"] = bool(
            gate["checks"][variant]["pass"]
            and all(metric_comparisons)
        )
        for metric, prefix in (
            ("official_correct", "top1"),
            ("edit_pair_f1", "edit_f1"),
            ("formed_f1", "formed_f1"),
            ("broken_f1", "broken_f1"),
            ("center_atom_f1", "center_f1"),
            ("invalid_output", "invalid_rate"),
        ):
            ci = confidence[
                confidence["variant"].eq(variant)
                & confidence["metric"].eq(metric)
            ].iloc[0]
            row[f"{prefix}_lower95"] = float(ci["lower95"])
            row[f"{prefix}_upper95"] = float(ci["upper95"])
        rows.append(row)
    parity = pd.DataFrame(rows)
    parity.to_csv(
        run_dir / "baseline_parity.csv",
        index=False,
    )
    current_geometry = pd.read_csv(
        evaluation_dir / "geometry_sample_metrics.csv.gz"
    ).sort_values("sample_id")
    reference_geometry = pd.read_csv(
        args.reference_geometry.resolve()
    ).sort_values("sample_id")
    if not np.array_equal(
        current_geometry["sample_id"].to_numpy(dtype=np.int64),
        reference_geometry["sample_id"].to_numpy(dtype=np.int64),
    ):
        raise RuntimeError("Baseline legacy geometry sample alignment mismatch.")
    geometry_tolerance = float(args.geometry_tolerance)
    geometry_rows: list[dict[str, Any]] = []
    geometry_pairs = (
        ("legacy_pooled_cosine", "cosine_alignment"),
        ("legacy_pooled_delta_norm", "delta_norm"),
        ("legacy_pooled_perp_norm", "delta_perp_norm"),
    )
    for current_column, reference_column in geometry_pairs:
        observed = current_geometry[current_column].to_numpy(dtype=float)
        reference_values = reference_geometry[
            reference_column
        ].to_numpy(dtype=float)
        maximum_error = float(np.max(np.abs(observed - reference_values)))
        geometry_rows.append(
            {
                "calculation": "legacy_pooled",
                "metric": reference_column,
                "observed_mean": float(observed.mean()),
                "reference_mean": float(reference_values.mean()),
                "maximum_per_sample_absolute_error": maximum_error,
                "tolerance": geometry_tolerance,
                "parity_pass": bool(maximum_error <= geometry_tolerance),
            }
        )
    observed_fraction = (
        current_geometry["legacy_pooled_perp_norm"].to_numpy(dtype=float)
        / np.maximum(
            current_geometry["legacy_pooled_delta_norm"].to_numpy(dtype=float),
            EPSILON,
        )
    )
    reference_fraction = reference_geometry[
        "delta_perp_fraction"
    ].to_numpy(dtype=float)
    fraction_error = float(
        np.max(np.abs(observed_fraction - reference_fraction))
    )
    geometry_rows.append(
        {
            "calculation": "legacy_pooled",
            "metric": "delta_perp_fraction",
            "observed_mean": float(observed_fraction.mean()),
            "reference_mean": float(reference_fraction.mean()),
            "maximum_per_sample_absolute_error": fraction_error,
            "tolerance": geometry_tolerance,
            "parity_pass": bool(fraction_error <= geometry_tolerance),
        }
    )
    evaluation_summary = json.loads(
        (evaluation_dir / "evaluation_summary.json").read_text(
            encoding="utf-8"
        )
    )
    for metric in (
        "cosine",
        "perp_fraction",
        "parallel_fraction",
        "rho",
    ):
        geometry_rows.append(
            {
                "calculation": "canonical_token_masked",
                "metric": metric,
                "observed_mean": float(
                    evaluation_summary["geometry_summary"][metric]["mean"]
                ),
                "reference_mean": math.nan,
                "maximum_per_sample_absolute_error": math.nan,
                "tolerance": math.nan,
                "parity_pass": math.nan,
            }
        )
    geometry_parity = pd.DataFrame(geometry_rows)
    geometry_parity.to_csv(
        run_dir / "baseline_geometry_parity.csv",
        index=False,
    )
    decode_pass = bool(parity["parity_pass"].all())
    legacy_geometry_pass = bool(
        geometry_parity[
            geometry_parity["calculation"].eq("legacy_pooled")
        ]["parity_pass"].all()
    )
    comprehensive_gate = {
        "status": (
            "PASS"
            if decode_pass and legacy_geometry_pass
            else "FAIL"
        ),
        "decode_metrics_pass": decode_pass,
        "legacy_geometry_pass": legacy_geometry_pass,
        "decode_metric_tolerance": comparison_tolerance,
        "legacy_geometry_tolerance": geometry_tolerance,
        "reference_summary": str(reference_summary_path),
        "reference_summary_sha256": file_sha256(
            reference_summary_path
        ),
        "reference_geometry": str(args.reference_geometry.resolve()),
        "reference_geometry_sha256": file_sha256(
            args.reference_geometry.resolve()
        ),
    }
    _json_dump(
        comprehensive_gate,
        run_dir / "baseline_comprehensive_parity_gate.json",
    )
    if comprehensive_gate["status"] != "PASS":
        raise RuntimeError("Comprehensive baseline parity gate failed.")
    print(f"Saved {run_dir / 'baseline_parity.csv'}", flush=True)


def hashlib_text(value: str) -> str:
    import hashlib

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _train_loader(
    dataset,
    *,
    batch_size: int,
    num_workers: int,
    seed: int,
    dedicated_generator: bool = True,
) -> DataLoader:
    generator: torch.Generator | None = None
    if dedicated_generator:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=True,
        drop_last=True,
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=bool(int(num_workers) > 0),
        generator=generator,
        **(
            {"prefetch_factor": 8}
            if int(num_workers) > 0
            else {}
        ),
    )


def _load_loss_dataset(split: str, h5_root: Path) -> UniRxnFlowH5Dataset:
    """Match the submitted trainer's lightweight H5 fields for loss-only runs."""

    return UniRxnFlowH5Dataset(
        str(h5_root / f"unirxnflow_50k_{split}.h5"),
        load_delta_b=False,
        load_rxn_smiles=False,
        h5_preload_mode="rank_ram",
        h5_rdcc_mb=1024,
        h5_rdcc_nslots=2_000_003,
    )


def _save_training_checkpoint(
    *,
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    cfg: Mapping[str, Any],
    epoch: int,
    recipe: Mapping[str, Any],
    best_validation_pred_loss: float,
    best_epoch: int,
) -> None:
    _ensure_dir(path.parent)
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": (
            scheduler.state_dict() if scheduler is not None else None
        ),
        "config": dict(cfg),
        "epoch": int(epoch),
        "rebuttal_444_recipe": dict(recipe),
        "best_validation_pred_loss": float(best_validation_pred_loss),
        "best_epoch": int(best_epoch),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _train_alignment_current_implementation(args: argparse.Namespace) -> None:
    output_dir = _ensure_dir(args.output_dir.resolve())
    run_dir = args.run_dir.resolve()
    _record_command(run_dir, sys.argv)
    device = torch.device(args.device)
    _set_seed(args.seed)

    source_payload = torch.load(
        args.protocol_checkpoint.resolve(),
        map_location="cpu",
        weights_only=False,
    )
    cfg = copy.deepcopy(source_payload["config"])
    cfg.setdefault("model", {})["flow_weight"] = float(args.lambda_align)
    train_cfg = cfg.setdefault("train", {})
    train_cfg["seed"] = int(args.seed)
    train_cfg["num_epochs"] = int(args.max_epochs)
    train_cfg["learning_rate"] = float(args.learning_rate)
    train_cfg["weight_decay"] = float(args.weight_decay)
    train_cfg["batch_size"] = int(args.batch_size)
    train_cfg["amp_enabled"] = bool(args.amp_enabled)
    train_cfg["amp_dtype"] = "bf16"
    train_cfg["grad_clip_norm"] = float(args.grad_clip_norm)
    cfg.setdefault("experiment", {})["wandb"] = False
    cfg["experiment"]["name"] = (
        f"rebuttal_444_lambda_{args.lambda_align:g}_seed_{args.seed}"
    )

    recipe = {
        "kind": "from_scratch_alignment_weight_sweep",
        "protocol_source_checkpoint": str(
            args.protocol_checkpoint.resolve()
        ),
        "protocol_source_checkpoint_sha256": file_sha256(
            args.protocol_checkpoint.resolve()
        ),
        "initialization": "fresh model initialization after locked seed",
        "lambda_align": float(args.lambda_align),
        "seed": int(args.seed),
        "train_split": "USPTO-50K train only",
        "selection_split": "USPTO-50K validation only",
        "test_metrics_read_during_training": False,
        "selection_metric": (
            "minimum validation mean structured prediction loss, "
            "averaged equally over full retro and forward passes"
        ),
        "optimizer": "AdamW",
        "learning_rate": float(args.learning_rate),
        "weight_decay": float(args.weight_decay),
        "batch_size": int(args.batch_size),
        "amp": "bf16" if args.amp_enabled else "disabled",
        "grad_clip_norm": float(args.grad_clip_norm),
        "scheduler": copy.deepcopy(train_cfg.get("lr_scheduler", {})),
        "max_epochs": int(args.max_epochs),
        "validation_interval_epochs": int(args.eval_every),
        "checkpoint_selection_rule": (
            "lowest validation structured prediction loss; ties select "
            "the earlier epoch"
        ),
        "architecture_source": (
            "submitted lambda=0.1 checkpoint config; only lambda_align and "
            "seed differ"
        ),
        "data_order": (
            "submitted non-DDP DataLoader shuffle semantics using the global "
            "torch RNG after model initialization; no dedicated generator"
        ),
    }
    _json_dump(recipe, output_dir / "recipe.json")
    _json_dump(cfg, output_dir / "config.json")

    train_dataset = _limit_dataset(
        _load_loss_dataset("train", args.h5_root),
        args.max_train_samples,
    )
    val_dataset = _limit_dataset(
        _load_loss_dataset("val", args.h5_root),
        args.max_val_samples,
    )
    val_loader = _loader(
        val_dataset,
        batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
    )
    model = build_urf_model(cfg, device)
    model.flow_weight = float(args.lambda_align)
    trainable = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )
    _register_initial_lrs(optimizer)
    scheduler, scheduler_info = _build_lr_scheduler(
        optimizer,
        train_cfg,
        num_epochs=int(args.max_epochs),
    )
    recipe["scheduler_resolved"] = scheduler_info
    _json_dump(recipe, output_dir / "recipe.json")

    start_epoch = 0
    best_validation_pred_loss = math.inf
    best_epoch = -1
    latest_path = output_dir / "latest.pt"
    best_path = output_dir / "best.pt"
    history_path = output_dir / "training_curve.csv"
    history: list[dict[str, Any]] = []
    if args.resume and latest_path.exists():
        latest = torch.load(
            latest_path,
            map_location="cpu",
            weights_only=False,
        )
        model.load_state_dict(latest["model_state"], strict=True)
        optimizer.load_state_dict(latest["optimizer_state"])
        if scheduler is not None and latest.get("scheduler_state") is not None:
            scheduler.load_state_dict(latest["scheduler_state"])
        start_epoch = int(latest["epoch"]) + 1
        best_validation_pred_loss = float(
            latest["best_validation_pred_loss"]
        )
        best_epoch = int(latest["best_epoch"])
        if history_path.exists():
            history = pd.read_csv(history_path).to_dict(orient="records")
        print(f"Resuming alignment run at epoch {start_epoch}", flush=True)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(False)
        if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
            torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, "enable_math_sdp"):
            torch.backends.cuda.enable_math_sdp(True)

    train_loader = _train_loader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=int(args.seed) + int(start_epoch),
        dedicated_generator=False,
    )
    started = time.monotonic()
    for epoch in range(start_epoch, int(args.max_epochs)):
        model.train()
        totals = {"loss": 0.0, "flow_loss": 0.0, "pred_loss": 0.0}
        sample_count = 0
        skipped_nonfinite = 0
        iterator: Iterable[Mapping[str, Any]]
        if device.type == "cuda":
            iterator = CudaBatchPrefetcher(train_loader, device)
        else:
            iterator = train_loader
        for batch_index, batch_cpu in enumerate(iterator):
            batch = (
                dict(batch_cpu)
                if device.type == "cuda"
                else _move_batch_to_device(batch_cpu, device)
            )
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
                skipped_nonfinite += 1
                continue
            loss.backward()
            bad_gradient = any(
                parameter.grad is not None
                and not torch.isfinite(parameter.grad).all()
                for parameter in trainable
            )
            if bad_gradient:
                optimizer.zero_grad(set_to_none=True)
                skipped_nonfinite += 1
                continue
            if float(args.grad_clip_norm) > 0:
                torch.nn.utils.clip_grad_norm_(
                    trainable,
                    max_norm=float(args.grad_clip_norm),
                )
            optimizer.step()
            for key in totals:
                totals[key] += (
                    float(outputs[key].detach().float().item()) * batch_n
                )
            sample_count += batch_n
            if batch_index == 0 or (batch_index + 1) % 50 == 0:
                print(
                    f"align lambda={args.lambda_align:g} seed={args.seed} "
                    f"epoch={epoch + 1}/{args.max_epochs} "
                    f"batch={batch_index + 1}/{len(train_loader)} "
                    f"loss={totals['loss'] / max(sample_count, 1):.6f}",
                    flush=True,
                )
        expected_train_samples = len(train_loader) * int(args.batch_size)
        if sample_count != expected_train_samples:
            raise RuntimeError(
                f"Alignment epoch saw {sample_count}/{expected_train_samples} "
                f"samples; skipped_nonfinite={skipped_nonfinite}."
            )
        if scheduler is not None:
            scheduler.step()

        should_validate = (
            epoch % int(args.eval_every) == 0
            or epoch + 1 == int(args.max_epochs)
        )
        row = {
            "epoch": int(epoch),
            "train_loss": totals["loss"] / sample_count,
            "train_flow_loss": totals["flow_loss"] / sample_count,
            "train_pred_loss": totals["pred_loss"] / sample_count,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "skipped_nonfinite": int(skipped_nonfinite),
            "val_loss": math.nan,
            "val_flow_loss": math.nan,
            "val_pred_loss": math.nan,
            "is_best": False,
            "elapsed_seconds": float(time.monotonic() - started),
        }
        if should_validate:
            validation = _evaluate_joint_losses(
                model,
                val_loader,
                device,
                amp_enabled=args.amp_enabled,
                max_batches=0,
            )
            validation_pred_loss = float(validation["pred_loss"])
            improved = validation_pred_loss < (
                best_validation_pred_loss - 1e-12
            )
            if improved:
                best_validation_pred_loss = validation_pred_loss
                best_epoch = int(epoch)
                _save_training_checkpoint(
                    path=best_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    cfg=cfg,
                    epoch=epoch,
                    recipe=recipe,
                    best_validation_pred_loss=best_validation_pred_loss,
                    best_epoch=best_epoch,
                )
            row.update(
                {
                    "val_loss": float(validation["loss"]),
                    "val_flow_loss": float(validation["flow_loss"]),
                    "val_pred_loss": validation_pred_loss,
                    "is_best": bool(improved),
                }
            )
            _save_training_checkpoint(
                path=latest_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                cfg=cfg,
                epoch=epoch,
                recipe=recipe,
                best_validation_pred_loss=best_validation_pred_loss,
                best_epoch=best_epoch,
            )
            print(
                f"alignment validation lambda={args.lambda_align:g} "
                f"seed={args.seed} epoch={epoch + 1} "
                f"pred_loss={validation_pred_loss:.6f} "
                f"best_epoch={best_epoch + 1}",
                flush=True,
            )
        history.append(row)
        pd.DataFrame(history).to_csv(history_path, index=False)

    if best_epoch < 0 or not best_path.exists():
        raise RuntimeError("Alignment training produced no selected checkpoint.")
    summary = {
        **recipe,
        "status": "complete",
        "best_checkpoint": str(best_path),
        "best_checkpoint_sha256": file_sha256(best_path),
        "selected_epoch_zero_based": int(best_epoch),
        "selected_epoch_one_based": int(best_epoch + 1),
        "selected_validation_pred_loss": float(
            best_validation_pred_loss
        ),
        "completed_epochs": int(args.max_epochs),
        "train_samples": int(len(train_dataset)),
        "validation_samples": int(len(val_dataset)),
        "elapsed_seconds_this_invocation": float(
            time.monotonic() - started
        ),
    }
    _json_dump(summary, output_dir / "training_summary.json")
    print(f"Saved selected alignment checkpoint to {best_path}", flush=True)


def _train_alignment(args: argparse.Namespace) -> None:
    trainer = PACKAGE_ROOT / "train_alignment_snapshot.py"
    command = [
        str(SUBMITTED_ALIGNMENT_PYTHON),
        str(trainer),
        "--run-dir",
        str(args.run_dir.resolve()),
        "--h5-root",
        str(args.h5_root.resolve()),
        "--protocol-checkpoint",
        str(args.protocol_checkpoint.resolve()),
        "--output-dir",
        str(args.output_dir.resolve()),
        "--lambda-align",
        f"{float(args.lambda_align):g}",
        "--seed",
        str(int(args.seed)),
        "--device",
        str(args.device),
        "--learning-rate",
        str(float(args.learning_rate)),
        "--weight-decay",
        str(float(args.weight_decay)),
        "--batch-size",
        str(int(args.batch_size)),
        "--eval-batch-size",
        str(int(args.eval_batch_size)),
        "--num-workers",
        str(int(args.num_workers)),
        "--max-epochs",
        str(int(args.max_epochs)),
        "--eval-every",
        str(int(args.eval_every)),
        "--max-train-samples",
        str(int(args.max_train_samples)),
        "--max-val-samples",
        str(int(args.max_val_samples)),
        "--grad-clip-norm",
        str(float(args.grad_clip_norm)),
        "--amp-enabled" if args.amp_enabled else "--no-amp-enabled",
        "--resume" if args.resume else "--no-resume",
    ]
    result = subprocess.run(command, cwd=ROOT, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            "Submitted-snapshot alignment trainer failed with "
            f"exit={result.returncode}."
        )


def _parameter_hashes(
    model: torch.nn.Module,
    *,
    trainable: bool,
) -> dict[str, str]:
    return {
        name: tensor_sha256(parameter)
        for name, parameter in model.named_parameters()
        if bool(parameter.requires_grad) is bool(trainable)
    }


def _upstream_latent_hashes(
    model: torch.nn.Module,
    batch: Mapping[str, Any],
) -> dict[str, str]:
    model.eval()
    with torch.no_grad():
        state = _extract_direction_state(
            model,
            dict(batch),
            direction="retro",
            s0_source="raw_anchor",
        )
    return {
        "s0": tensor_sha256(state["s0_bld"]),
        "s1": tensor_sha256(state["s1_bld"]),
        "z_target": tensor_sha256(state["target_bld"]),
        "flow_mask": tensor_sha256(state["flow_mask_bld"]),
    }


@torch.no_grad()
def _evaluate_decoder_interfaces(
    *,
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
) -> dict[str, float]:
    model.eval()
    totals = {"s1_loss": 0.0, "z_target_loss": 0.0}
    sample_count = 0
    for batch_cpu in loader:
        batch = _move_batch_to_device(batch_cpu, device)
        batch_n = int(batch["src_element"].shape[0])
        state = _extract_direction_state(
            model,
            batch,
            direction="retro",
            s0_source="raw_anchor",
        )
        assert_retro_decoder_inputs_are_product_side(state, batch)
        with _autocast(device, amp_enabled):
            s1_loss = _decoder_loss_for_endpoint(
                state,
                batch,
                state["s1_bld"],
            )["loss"]
            z_target_loss = _decoder_loss_for_endpoint(
                state,
                batch,
                state["target_bld"],
            )["loss"]
        totals["s1_loss"] += float(s1_loss.float().item()) * batch_n
        totals["z_target_loss"] += (
            float(z_target_loss.float().item()) * batch_n
        )
        sample_count += batch_n
    if sample_count != len(loader.dataset):
        raise RuntimeError(
            f"Decoder validation saw {sample_count}/{len(loader.dataset)} samples."
        )
    values = {
        key: total / sample_count for key, total in totals.items()
    }
    values["mean_interface_loss"] = 0.5 * (
        values["s1_loss"] + values["z_target_loss"]
    )
    values["num_samples"] = int(sample_count)
    return values


def _save_decoder_checkpoint(
    *,
    path: Path,
    model: torch.nn.Module,
    cfg: Mapping[str, Any],
    source_checkpoint: Path,
    epoch: int,
    regime: str,
    recipe: Mapping[str, Any],
) -> None:
    payload = {
        "model_state": model.state_dict(),
        "config": dict(cfg),
        "epoch": int(epoch),
        "decoder_regime": str(regime),
        "rebuttal_444_decoder_recipe": dict(recipe),
        "source_checkpoint": str(source_checkpoint),
        "source_checkpoint_sha256": file_sha256(source_checkpoint),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _train_decoder(args: argparse.Namespace) -> None:
    output_dir = _ensure_dir(args.output_dir.resolve())
    run_dir = args.run_dir.resolve()
    _record_command(run_dir, sys.argv)
    _set_seed(args.seed)
    device = torch.device(args.device)
    source_checkpoint = args.checkpoint.resolve()
    model, source_cfg = load_model(source_checkpoint, device)
    cfg = copy.deepcopy(source_cfg)
    regime = str(args.regime).upper()
    if regime not in {"A", "B", "C"}:
        raise ValueError("Decoder regime must be A, B, or C.")

    trainable_names = _configure_decoder_only(model)
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    frozen_before = _parameter_hashes(model, trainable=False)
    decoder_before = _parameter_hashes(model, trainable=True)
    decoder_initialization_sha256 = hashlib_text(
        json.dumps(decoder_before, sort_keys=True)
    )
    frozen_initialization_sha256 = hashlib_text(
        json.dumps(frozen_before, sort_keys=True)
    )
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )
    train_dataset = _limit_dataset(
        _load_loss_dataset("train", args.h5_root),
        args.max_train_samples,
    )
    val_dataset = _limit_dataset(
        _load_loss_dataset("val", args.h5_root),
        args.max_val_samples,
    )
    val_loader = _loader(
        val_dataset,
        batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
    )
    probe_batch_cpu = next(iter(val_loader))
    probe_batch = _move_batch_to_device(probe_batch_cpu, device)
    latent_hashes_before = _upstream_latent_hashes(model, probe_batch)

    recipe = {
        "kind": "decoder_executable_reference_control",
        "regime": regime,
        "runtime_environment": {
            "python_executable": str(Path(sys.executable).resolve()),
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "torch_cuda_build": str(torch.version.cuda),
            "cudnn_version": int(torch.backends.cudnn.version()),
        },
        "source_checkpoint": str(source_checkpoint),
        "source_checkpoint_sha256": file_sha256(source_checkpoint),
        "direction": "retro",
        "decoder_initialization_sha256": decoder_initialization_sha256,
        "frozen_initialization_sha256": frozen_initialization_sha256,
        "trainable_parameter_names": trainable_names,
        "trainable_parameter_tensors": int(len(trainable_names)),
        "trainable_parameter_elements": int(
            sum(parameter.numel() for parameter in trainable_parameters)
        ),
        "frozen_parameter_tensors": int(len(frozen_before)),
        "frozen_parameter_elements": int(
            sum(
                parameter.numel()
                for parameter in model.parameters()
                if not parameter.requires_grad
            )
        ),
        "interfaces": list(decoder_training_interfaces(regime)),
        "interface_weights": (
            {"z_target": 1.0}
            if regime == "A"
            else (
                {"S1": 0.5, "z_target": 0.5}
                if regime == "B"
                else {"S1_copy_1": 0.5, "S1_copy_2": 0.5}
            )
        ),
        "z_target_training_exposure": bool(regime in {"A", "B"}),
        "selection_metric": (
            "validation z_target structured prediction loss"
            if regime == "A"
            else (
                "validation exact mean of S1 and z_target structured prediction losses"
                if regime == "B"
                else "validation S1 structured prediction loss"
            )
        ),
        "initialization_is_selection_candidate": True,
        "train_split": "USPTO-50K train only",
        "selection_split": "USPTO-50K validation only",
        "test_metrics_read_during_training": False,
        "target_information_boundary": TARGET_INFORMATION_BOUNDARY,
        "optimizer": "AdamW",
        "learning_rate": float(args.learning_rate),
        "weight_decay": float(args.weight_decay),
        "batch_size": int(args.batch_size),
        "amp": "bf16" if args.amp_enabled else "disabled",
        "grad_clip_norm": float(args.grad_clip_norm),
        "scheduler": "constant",
        "max_epochs": int(args.max_epochs),
        "minimum_epochs": int(args.min_epochs),
        "early_stopping_patience": int(args.patience),
        "early_stopping_min_delta": float(args.min_delta),
        "force_max_epochs": bool(args.force_max_epochs),
        "save_every_epoch": bool(args.save_every_epoch),
        "seed": int(args.seed),
        "train_samples": int(len(train_dataset)),
        "validation_samples": int(len(val_dataset)),
    }
    _json_dump(recipe, output_dir / "recipe.json")

    baseline_validation = _evaluate_decoder_interfaces(
        model=model,
        loader=val_loader,
        device=device,
        amp_enabled=args.amp_enabled,
    )
    baseline_selection_value = float(
        baseline_validation["z_target_loss"]
        if regime == "A"
        else (
            baseline_validation["mean_interface_loss"]
            if regime == "B"
            else baseline_validation["s1_loss"]
        )
    )
    history: list[dict[str, Any]] = [
        {
            "split": "val",
            "epoch": 0,
            "train_s1_loss": math.nan,
            "train_z_target_loss": math.nan,
            "train_objective": math.nan,
            **baseline_validation,
            "is_best": True,
            "elapsed_seconds": 0.0,
        }
    ]
    best_value = baseline_selection_value
    best_epoch = 0
    checks_without_improvement = 0
    best_path = output_dir / "best.pt"
    _save_decoder_checkpoint(
        path=best_path,
        model=model,
        cfg=cfg,
        source_checkpoint=source_checkpoint,
        epoch=0,
        regime=regime,
        recipe=recipe,
    )
    epoch_checkpoints: list[dict[str, Any]] = []
    if args.save_every_epoch:
        epoch_path = output_dir / "epoch_000.pt"
        _save_decoder_checkpoint(
            path=epoch_path,
            model=model,
            cfg=cfg,
            source_checkpoint=source_checkpoint,
            epoch=0,
            regime=regime,
            recipe=recipe,
        )
        epoch_checkpoints.append(
            {
                "epoch": 0,
                "checkpoint": str(epoch_path),
                "checkpoint_sha256": file_sha256(epoch_path),
            }
        )
    started = time.monotonic()
    train_loader = _train_loader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=int(args.seed),
        dedicated_generator=True,
    )
    batch_order_digest = hashlib.sha256()
    optimizer_updates = 0

    for epoch in range(1, int(args.max_epochs) + 1):
        _decoder_modules_train(model)
        totals = {
            "s1_loss": 0.0,
            "z_target_loss": 0.0,
            "objective": 0.0,
        }
        sample_count = 0
        iterator: Iterable[Mapping[str, Any]]
        if device.type == "cuda":
            iterator = CudaBatchPrefetcher(train_loader, device)
        else:
            iterator = train_loader
        for batch_index, batch_cpu in enumerate(iterator):
            batch = (
                dict(batch_cpu)
                if device.type == "cuda"
                else _move_batch_to_device(batch_cpu, device)
            )
            batch_n = int(batch["src_element"].shape[0])
            state = _extract_direction_state(
                model,
                batch,
                direction="retro",
                s0_source="raw_anchor",
            )
            assert_retro_decoder_inputs_are_product_side(state, batch)
            if epoch == 1:
                for key in ("src_element", "tgt_element"):
                    batch_order_digest.update(
                        tensor_sha256(batch[key]).encode("ascii")
                    )
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, args.amp_enabled):
                if regime == "B":
                    z_target_loss = _decoder_loss_for_endpoint(
                        state,
                        batch,
                        state["target_bld"],
                    )["loss"]
                    s1_loss = _decoder_loss_for_endpoint(
                        state,
                        batch,
                        state["s1_bld"],
                    )["loss"]
                    objective = equal_interface_loss(
                        s1_loss,
                        z_target_loss,
                    )
                elif regime == "C":
                    s1_loss_first = _decoder_loss_for_endpoint(
                        state,
                        batch,
                        state["s1_bld"],
                    )["loss"]
                    s1_loss_second = _decoder_loss_for_endpoint(
                        state,
                        batch,
                        state["s1_bld"],
                    )["loss"]
                    s1_loss = equal_interface_loss(
                        s1_loss_first,
                        s1_loss_second,
                    )
                    z_target_loss = None
                    objective = s1_loss
                else:
                    z_target_loss = _decoder_loss_for_endpoint(
                        state,
                        batch,
                        state["target_bld"],
                    )["loss"]
                    with torch.no_grad():
                        s1_loss = _decoder_loss_for_endpoint(
                            state,
                            batch,
                            state["s1_bld"],
                        )["loss"]
                    objective = z_target_loss
            if not torch.isfinite(objective):
                raise FloatingPointError(
                    f"Non-finite Decoder {regime} objective at "
                    f"epoch={epoch}, batch={batch_index}."
                )
            objective.backward()
            frozen_with_gradient = [
                name
                for name, parameter in model.named_parameters()
                if not parameter.requires_grad and parameter.grad is not None
            ]
            if frozen_with_gradient:
                raise RuntimeError(
                    f"Frozen parameters received gradients: "
                    f"{frozen_with_gradient[:10]}"
                )
            if float(args.grad_clip_norm) > 0:
                torch.nn.utils.clip_grad_norm_(
                    trainable_parameters,
                    max_norm=float(args.grad_clip_norm),
                )
            optimizer.step()
            optimizer_updates += 1
            totals["s1_loss"] += float(s1_loss.float().item()) * batch_n
            if z_target_loss is not None:
                totals["z_target_loss"] += (
                    float(z_target_loss.float().item()) * batch_n
                )
            totals["objective"] += (
                float(objective.detach().float().item()) * batch_n
            )
            sample_count += batch_n
            if batch_index == 0 or (batch_index + 1) % 100 == 0:
                print(
                    f"decoder={regime} epoch={epoch}/{args.max_epochs} "
                    f"batch={batch_index + 1}/{len(train_loader)} "
                    f"objective={totals['objective'] / max(sample_count, 1):.6f}",
                    flush=True,
                )
        expected_train_samples = len(train_loader) * int(args.batch_size)
        if sample_count != expected_train_samples:
            raise RuntimeError(
                f"Decoder training saw {sample_count}/{expected_train_samples} samples."
            )
        validation = _evaluate_decoder_interfaces(
            model=model,
            loader=val_loader,
            device=device,
            amp_enabled=args.amp_enabled,
        )
        selection_value = float(
            validation["z_target_loss"]
            if regime == "A"
            else (
                validation["mean_interface_loss"]
                if regime == "B"
                else validation["s1_loss"]
            )
        )
        if args.save_every_epoch:
            epoch_path = output_dir / f"epoch_{epoch:03d}.pt"
            _save_decoder_checkpoint(
                path=epoch_path,
                model=model,
                cfg=cfg,
                source_checkpoint=source_checkpoint,
                epoch=epoch,
                regime=regime,
                recipe=recipe,
            )
            epoch_checkpoints.append(
                {
                    "epoch": int(epoch),
                    "checkpoint": str(epoch_path),
                    "checkpoint_sha256": file_sha256(epoch_path),
                }
            )
        improved = selection_value < (
            best_value - float(args.min_delta)
        )
        if improved:
            best_value = selection_value
            best_epoch = int(epoch)
            checks_without_improvement = 0
            _save_decoder_checkpoint(
                path=best_path,
                model=model,
                cfg=cfg,
                source_checkpoint=source_checkpoint,
                epoch=epoch,
                regime=regime,
                recipe=recipe,
            )
        else:
            checks_without_improvement += 1
        row = {
            "split": "val",
            "epoch": int(epoch),
            "train_s1_loss": totals["s1_loss"] / sample_count,
            "train_z_target_loss": (
                totals["z_target_loss"] / sample_count
                if regime != "C"
                else math.nan
            ),
            "train_objective": totals["objective"] / sample_count,
            **validation,
            "is_best": bool(improved),
            "checks_without_improvement": int(
                checks_without_improvement
            ),
            "elapsed_seconds": float(time.monotonic() - started),
        }
        history.append(row)
        pd.DataFrame(history).to_csv(
            output_dir / "learning_curve.csv",
            index=False,
        )
        print(json.dumps(row, sort_keys=True), flush=True)
        if (
            not args.force_max_epochs
            and epoch >= int(args.min_epochs)
            and checks_without_improvement >= int(args.patience)
        ):
            break

    frozen_after = _parameter_hashes(model, trainable=False)
    decoder_after = _parameter_hashes(model, trainable=True)
    changed_frozen = [
        name
        for name, before in frozen_before.items()
        if frozen_after[name] != before
    ]
    changed_decoder = [
        name
        for name, before in decoder_before.items()
        if decoder_after[name] != before
    ]
    latent_hashes_after = _upstream_latent_hashes(model, probe_batch)
    if changed_frozen:
        raise RuntimeError(
            f"Frozen parameters changed: {changed_frozen[:10]}"
        )
    if latent_hashes_after != latent_hashes_before:
        raise RuntimeError(
            "Frozen upstream latent tensors changed during decoder adaptation."
        )
    if best_epoch < 0 or not best_path.exists():
        raise RuntimeError("Decoder adaptation produced no selected checkpoint.")
    summary = {
        **recipe,
        "status": "complete",
        "best_checkpoint": str(best_path),
        "best_checkpoint_sha256": file_sha256(best_path),
        "selected_epoch": int(best_epoch),
        "selected_validation_objective": float(best_value),
        "baseline_validation": baseline_validation,
        "completed_epochs": int(history[-1]["epoch"]),
        "updates_per_epoch": int(len(train_loader)),
        "optimizer_updates": int(optimizer_updates),
        "batch_order_epoch_1_sha256": batch_order_digest.hexdigest(),
        "epoch_checkpoints": epoch_checkpoints,
        "elapsed_seconds": float(time.monotonic() - started),
        "frozen_parameter_verification": {
            "all_frozen_parameter_hashes_unchanged": True,
            "changed_frozen_parameter_names": changed_frozen,
            "upstream_latent_hashes_before": latent_hashes_before,
            "upstream_latent_hashes_after": latent_hashes_after,
            "upstream_latents_bitwise_unchanged": True,
        },
        "decoder_parameter_verification": {
            "changed_parameter_tensors": int(len(changed_decoder)),
            "unchanged_parameter_tensors": int(
                len(decoder_before) - len(changed_decoder)
            ),
        },
    }
    _json_dump(summary, output_dir / "training_summary.json")
    print(f"Saved Decoder {regime} checkpoint to {best_path}", flush=True)


def _summary_metric_map(summary: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {
        str(row["variant"]): row
        for row in summary["aggregate_metrics"]
    }


def _fixed_checkpoint_decoder_allowlist(run_dir: Path) -> set[str] | None:
    """Validate the fixed submitted-checkpoint branch before opening test."""

    lock_path = run_dir / "fixed_checkpoint_decoder_lock.json"
    if not lock_path.exists():
        return None
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("status") != "locked_on_validation":
        raise RuntimeError("Fixed-checkpoint decoder lock is not validation-locked.")
    if bool(lock.get("test_metrics_read_before_lock")):
        raise RuntimeError("Fixed-checkpoint decoder lock reports test leakage.")

    source_checkpoint = Path(lock["source_checkpoint"]).resolve()
    source_sha256 = file_sha256(source_checkpoint)
    if source_sha256 != str(lock["source_checkpoint_sha256"]):
        raise RuntimeError("Fixed-checkpoint source hash changed before test.")
    natural_path = Path(lock["natural_validation_summary"]).resolve()
    if file_sha256(natural_path) != str(
        lock["natural_validation_summary_sha256"]
    ):
        raise RuntimeError("Natural validation summary changed before test.")
    natural = json.loads(natural_path.read_text(encoding="utf-8"))
    if str(natural.get("split", "")).lower() != "val":
        raise RuntimeError("Fixed-checkpoint natural summary is not validation.")
    if (
        Path(natural["checkpoint"]).resolve() != source_checkpoint
        or str(natural["checkpoint_sha256"]) != source_sha256
    ):
        raise RuntimeError("Natural validation summary source mismatch.")

    entries = lock.get("entries")
    if not isinstance(entries, list) or not entries:
        raise RuntimeError("Fixed-checkpoint decoder lock has no entries.")
    allowed = {source_sha256}
    observed_regimes: set[str] = set()
    natural_metrics = _summary_metric_map(natural)
    natural_s1 = float(natural_metrics["full"]["official_exact_match"])
    for entry in entries:
        regime = str(entry["regime"]).upper()
        if regime not in {"A", "B"} or regime in observed_regimes:
            raise RuntimeError(
                f"Invalid or duplicate fixed decoder regime: {regime}."
            )
        observed_regimes.add(regime)
        checkpoint = Path(entry["checkpoint"]).resolve()
        checkpoint_sha256 = file_sha256(checkpoint)
        if checkpoint_sha256 != str(entry["checkpoint_sha256"]):
            raise RuntimeError(
                f"Fixed Decoder {regime} checkpoint hash changed before test."
            )
        training_path = Path(entry["training_summary"]).resolve()
        validation_path = Path(entry["validation_summary"]).resolve()
        if file_sha256(training_path) != str(entry["training_summary_sha256"]):
            raise RuntimeError(
                f"Fixed Decoder {regime} training summary changed before test."
            )
        if file_sha256(validation_path) != str(
            entry["validation_summary_sha256"]
        ):
            raise RuntimeError(
                f"Fixed Decoder {regime} validation summary changed before test."
            )
        training = json.loads(training_path.read_text(encoding="utf-8"))
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        if training.get("status") != "complete" or bool(
            training.get("test_metrics_read_during_training")
        ):
            raise RuntimeError(
                f"Fixed Decoder {regime} training is incomplete or test-leaky."
            )
        if (
            Path(training["source_checkpoint"]).resolve() != source_checkpoint
            or str(training["source_checkpoint_sha256"]) != source_sha256
            or Path(training["best_checkpoint"]).resolve() != checkpoint
            or str(training["best_checkpoint_sha256"]) != checkpoint_sha256
            or int(training["selected_epoch"]) != int(entry["selected_epoch"])
        ):
            raise RuntimeError(
                f"Fixed Decoder {regime} training provenance mismatch."
            )
        if (
            str(validation.get("split", "")).lower() != "val"
            or Path(validation["checkpoint"]).resolve() != checkpoint
            or str(validation["checkpoint_sha256"]) != checkpoint_sha256
        ):
            raise RuntimeError(
                f"Fixed Decoder {regime} validation provenance mismatch."
            )
        if regime == "B":
            adapted = _summary_metric_map(validation)
            adapted_s1 = float(adapted["full"]["official_exact_match"])
            adapted_z = float(
                adapted["target_encoder_oracle"]["official_exact_match"]
            )
            exec_ratio = adapted_z / adapted_s1 if adapted_s1 > 0.0 else math.nan
            s1_drop = natural_s1 - adapted_s1
            rule = lock["qualification_rule"]
            qualified = bool(
                exec_ratio >= float(rule["minimum_exec_ratio"])
                and s1_drop <= float(rule["maximum_s1_absolute_drop"])
            )
            if not qualified or not bool(
                entry.get("qualified_decoder_executable_reference")
            ):
                raise RuntimeError(
                    "Fixed Decoder B failed its validation qualification gate."
                )
        allowed.add(checkpoint_sha256)
    if observed_regimes != {"A", "B"}:
        raise RuntimeError("Fixed-checkpoint lock requires Decoder A and B.")
    return allowed


def _followup_checkpoint_allowlist(run_dir: Path) -> set[str] | None:
    """Validate the three-control follow-up lock before test evaluation."""

    lock_path = run_dir / "followup_lock.json"
    if not lock_path.exists():
        return None
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("status") != "locked_on_validation":
        raise RuntimeError("Follow-up lock is not validation-locked.")
    if bool(lock.get("test_metrics_read_before_lock")):
        raise RuntimeError("Follow-up lock reports test leakage.")

    parent_run = Path(lock["parent_fixed_run"]).resolve()
    parent_lock = Path(lock["parent_fixed_lock"]).resolve()
    if file_sha256(parent_lock) != str(lock["parent_fixed_lock_sha256"]):
        raise RuntimeError("Parent fixed-checkpoint lock changed before test.")
    allowed = _fixed_checkpoint_decoder_allowlist(parent_run)
    if allowed is None:
        raise RuntimeError("Parent fixed-checkpoint lock is missing.")

    source_checkpoint = Path(lock["source_checkpoint"]).resolve()
    source_sha256 = file_sha256(source_checkpoint)
    if source_sha256 != str(lock["source_checkpoint_sha256"]):
        raise RuntimeError("Follow-up source checkpoint hash changed.")
    allowed.add(source_sha256)

    observed_b: set[int] = set()
    observed_c: set[tuple[int, str]] = set()
    for entry in lock.get("entries", []):
        regime = str(entry["regime"]).upper()
        seed = int(entry["seed"])
        selection = str(entry["selection"])
        checkpoint = Path(entry["checkpoint"]).resolve()
        checkpoint_sha256 = file_sha256(checkpoint)
        training_path = Path(entry["training_summary"]).resolve()
        validation_path = Path(entry["validation_summary"]).resolve()
        if checkpoint_sha256 != str(entry["checkpoint_sha256"]):
            raise RuntimeError(
                f"Follow-up {regime}/{seed}/{selection} checkpoint changed."
            )
        if file_sha256(training_path) != str(entry["training_summary_sha256"]):
            raise RuntimeError(
                f"Follow-up {regime}/{seed} training summary changed."
            )
        if file_sha256(validation_path) != str(
            entry["validation_summary_sha256"]
        ):
            raise RuntimeError(
                f"Follow-up {regime}/{seed}/{selection} validation changed."
            )
        training = json.loads(training_path.read_text(encoding="utf-8"))
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        if training.get("status") != "complete" or bool(
            training.get("test_metrics_read_during_training")
        ):
            raise RuntimeError(
                f"Follow-up {regime}/{seed} training is incomplete or test-leaky."
            )
        if (
            Path(training["source_checkpoint"]).resolve() != source_checkpoint
            or str(training["source_checkpoint_sha256"]) != source_sha256
            or str(validation.get("split", "")).lower() != "val"
            or Path(validation["checkpoint"]).resolve() != checkpoint
            or str(validation["checkpoint_sha256"]) != checkpoint_sha256
        ):
            raise RuntimeError(
                f"Follow-up {regime}/{seed}/{selection} provenance mismatch."
            )
        if regime == "B":
            if selection != "own_best" or seed in observed_b:
                raise RuntimeError("Invalid duplicate Decoder B follow-up entry.")
            if (
                Path(training["best_checkpoint"]).resolve() != checkpoint
                or str(training["best_checkpoint_sha256"]) != checkpoint_sha256
                or not bool(entry.get("qualified"))
            ):
                raise RuntimeError(f"Decoder B seed {seed} lock entry is invalid.")
            observed_b.add(seed)
        elif regime == "C":
            key = (seed, selection)
            if selection not in {"b_step", "own_best"} or key in observed_c:
                raise RuntimeError("Invalid duplicate Decoder C follow-up entry.")
            if tuple(training.get("interfaces", ())) != ("S1", "S1") or bool(
                training.get("z_target_training_exposure", True)
            ):
                raise RuntimeError(f"Decoder C seed {seed} saw z_target in training.")
            if selection == "own_best":
                if (
                    Path(training["best_checkpoint"]).resolve() != checkpoint
                    or str(training["best_checkpoint_sha256"])
                    != checkpoint_sha256
                ):
                    raise RuntimeError(
                        f"Decoder C seed {seed} own-best checkpoint mismatch."
                    )
            else:
                epoch = int(entry["selected_epoch"])
                epoch_records = {
                    int(record["epoch"]): record
                    for record in training.get("epoch_checkpoints", [])
                }
                if epoch not in epoch_records or str(
                    epoch_records[epoch]["checkpoint_sha256"]
                ) != checkpoint_sha256:
                    raise RuntimeError(
                        f"Decoder C seed {seed} B-step checkpoint mismatch."
                    )
            observed_c.add(key)
        else:
            raise RuntimeError(f"Unsupported follow-up decoder regime: {regime}.")
        allowed.add(checkpoint_sha256)

    required_seeds = {42, 43, 44}
    required_c = {
        (seed, selection)
        for seed in required_seeds
        for selection in ("b_step", "own_best")
    }
    if observed_b != required_seeds or observed_c != required_c:
        raise RuntimeError("Follow-up lock is missing required B/C controls.")
    return allowed


def _lambda_validation_row(
    *,
    summary_path: Path,
    checkpoint_path: Path,
    lambda_align: float,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if str(summary.get("split", "")).lower() != "val":
        raise RuntimeError(
            f"Lambda selection received non-validation summary: {summary_path}"
        )
    checkpoint_path = checkpoint_path.resolve()
    checkpoint_sha256 = file_sha256(checkpoint_path)
    if (
        Path(summary["checkpoint"]).resolve() != checkpoint_path
        or str(summary["checkpoint_sha256"]) != checkpoint_sha256
    ):
        raise RuntimeError(
            f"Lambda validation summary/checkpoint mismatch: {summary_path}"
        )
    if not np.isclose(
        float(summary["lambda_align"]),
        float(lambda_align),
    ):
        raise RuntimeError(
            f"Lambda validation summary has the wrong weight: {summary_path}"
        )
    if tuple(float(value) for value in summary["axis_c_grid"]) != tuple(
        C_GRID
    ):
        raise RuntimeError(
            f"Lambda validation summary has an unlocked c-grid: {summary_path}"
        )
    metrics = _summary_metric_map(summary)
    s1 = float(metrics["full"]["official_exact_match"])
    z_target = float(
        metrics["target_encoder_oracle"]["official_exact_match"]
    )
    residual = float(
        metrics["residual_only"]["official_exact_match"]
    )
    parallel = float(
        metrics["parallel_only"]["official_exact_match"]
    )
    row: dict[str, Any] = {
        "split": "val",
        "seed": int(seed),
        "lambda_align": float(lambda_align),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256,
        "s0_top1": float(metrics["no_update"]["official_exact_match"]),
        "smid_top1": parallel,
        "residual_top1": residual,
        "s1_top1": s1,
        "z_target_top1": z_target,
        "exec_ratio": z_target / s1 if s1 > 0.0 else math.nan,
        "residual_recovery": residual / s1 if s1 > 0.0 else math.nan,
        "residual_advantage": residual - parallel,
        "rho_mean": float(
            summary["geometry_summary"]["rho"]["mean"]
        ),
        "cosine_mean": float(
            summary["geometry_summary"]["cosine"]["mean"]
        ),
        "parallel_fraction_mean": float(
            summary["geometry_summary"]["parallel_fraction"]["mean"]
        ),
        "perp_fraction_mean": float(
            summary["geometry_summary"]["perp_fraction"]["mean"]
        ),
        "rho_lt_0_fraction": float(
            summary["geometry_summary"]["rho_fractions"]["rho_lt_0"]
        ),
        "rho_between_0_and_1_fraction": float(
            summary["geometry_summary"]["rho_fractions"][
                "rho_between_0_and_1"
            ]
        ),
        "rho_gt_1_fraction": float(
            summary["geometry_summary"]["rho_fractions"]["rho_gt_1"]
        ),
    }
    for state in STATE_ORDER:
        prefix = {
            "no_update": "s0",
            "parallel_only": "smid",
            "residual_only": "residual",
            "full": "s1",
            "target_encoder_oracle": "z_target",
        }[state]
        state_metrics = metrics[state]
        for source, target in (
            ("edit_pair_f1", "edit_f1"),
            ("formed_f1", "formed_f1"),
            ("broken_f1", "broken_f1"),
            ("center_atom_f1", "center_f1"),
            ("invalid_rate", "invalid_rate"),
        ):
            row[f"{prefix}_{target}"] = float(state_metrics[source])

    axis_rows: list[dict[str, Any]] = []
    for coefficient in C_GRID:
        variant = _axis_variant(coefficient)
        values = metrics[variant]
        axis_rows.append(
            {
                "split": "val",
                "seed": int(seed),
                "lambda_align": float(lambda_align),
                "checkpoint": str(checkpoint_path),
                "c": float(coefficient),
                "top1": float(values["official_exact_match"]),
                "edit_f1": float(values["edit_pair_f1"]),
                "formed_f1": float(values["formed_f1"]),
                "broken_f1": float(values["broken_f1"]),
                "center_f1": float(values["center_atom_f1"]),
                "invalid_rate": float(values["invalid_rate"]),
            }
        )
    return row, axis_rows


def _lock_lambda(args: argparse.Namespace) -> None:
    run_dir = args.run_dir.resolve()
    _record_command(run_dir, sys.argv)
    specifications = json.loads(
        args.validation_inputs.resolve().read_text(encoding="utf-8")
    )
    if not isinstance(specifications, list):
        raise ValueError("validation-inputs must contain a JSON list.")
    rows: list[dict[str, Any]] = []
    axis_rows: list[dict[str, Any]] = []
    for specification in specifications:
        row, axes = _lambda_validation_row(
            summary_path=Path(specification["summary"]),
            checkpoint_path=Path(specification["checkpoint"]),
            lambda_align=float(specification["lambda_align"]),
            seed=int(specification["seed"]),
        )
        rows.append(row)
        axis_rows.extend(axes)
    validation = pd.DataFrame(rows).sort_values(
        ["seed", "lambda_align"]
    ).reset_index(drop=True)
    seed_rows = validation[validation["seed"].eq(int(args.seed))].copy()
    required = {0.03, 0.10, 0.30, 1.00}
    observed = set(seed_rows["lambda_align"].astype(float).tolist())
    missing = sorted(required.difference(observed))
    if missing:
        raise RuntimeError(f"Cannot lock lambda_star; missing lambdas={missing}.")
    lambda_one = seed_rows[
        np.isclose(seed_rows["lambda_align"], 1.0)
    ].iloc[0]
    extension_required = bool(
        float(lambda_one["exec_ratio"]) < 0.50
    )
    if extension_required and 3.0 not in observed:
        raise RuntimeError(
            "Prespecified lambda=3.0 extension is required before locking."
        )
    lock = select_lambda_star(seed_rows)
    selected = seed_rows[
        np.isclose(seed_rows["lambda_align"], lock["lambda_star"])
    ].iloc[0]
    lock.update(
        {
            "status": LOCKED_STATUS,
            "seed": int(args.seed),
            "selection_input": str(args.validation_inputs.resolve()),
            "selection_input_sha256": file_sha256(
                args.validation_inputs.resolve()
            ),
            "validation_rows_sha256": hashlib_text(
                seed_rows.to_csv(index=False)
            ),
            "extension_lambda_3_required": extension_required,
            "selected_checkpoint": str(selected["checkpoint"]),
            "selected_checkpoint_sha256": str(
                selected["checkpoint_sha256"]
            ),
            "locked_at_unix": time.time(),
        }
    )
    validation.to_csv(
        run_dir / "lambda_sweep_validation.csv",
        index=False,
    )
    seed_rows.to_csv(
        run_dir / "lambda_selection_validation.csv",
        index=False,
    )
    pd.DataFrame(axis_rows).sort_values(
        ["seed", "lambda_align", "c"]
    ).to_csv(run_dir / "axis_sweep_validation.csv", index=False)
    _json_dump(lock, run_dir / "lambda_star_lock.json")
    print(json.dumps(lock, indent=2, sort_keys=True), flush=True)


def _lock_decoders(args: argparse.Namespace) -> None:
    run_dir = args.run_dir.resolve()
    _record_command(run_dir, sys.argv)
    lambda_lock = json.loads(
        (run_dir / "lambda_star_lock.json").read_text(encoding="utf-8")
    )
    if lambda_lock.get("status") != LOCKED_STATUS:
        raise RuntimeError("Decoder lock requires a valid lambda_star lock.")
    inputs = json.loads(
        args.validation_inputs.resolve().read_text(encoding="utf-8")
    )
    if not isinstance(inputs, list):
        raise ValueError("Decoder validation inputs must be a JSON list.")
    target_rows: list[dict[str, Any]] = []
    dual_rows: list[dict[str, Any]] = []
    lock_entries: list[dict[str, Any]] = []
    observed_keys: set[tuple[str, int, float]] = set()
    for specification in inputs:
        regime = str(specification["regime"]).upper()
        if regime not in {"A", "B"}:
            raise ValueError(f"Unsupported decoder regime={regime}.")
        key = (
            regime,
            int(specification["seed"]),
            float(specification["lambda_align"]),
        )
        if key in observed_keys:
            raise RuntimeError(
                "Duplicate decoder validation record for "
                f"regime={key[0]}, seed={key[1]}, lambda={key[2]:g}."
            )
        observed_keys.add(key)
        natural_summary = json.loads(
            Path(specification["natural_validation_summary"]).read_text(
                encoding="utf-8"
            )
        )
        adapted_summary = json.loads(
            Path(specification["adapted_validation_summary"]).read_text(
                encoding="utf-8"
            )
        )
        training_summary = json.loads(
            Path(specification["training_summary"]).read_text(
                encoding="utf-8"
            )
        )
        if (
            str(natural_summary.get("split", "")).lower() != "val"
            or str(adapted_summary.get("split", "")).lower() != "val"
        ):
            raise RuntimeError(
                "Decoder checkpoint selection/qualification is validation-only."
            )
        if bool(training_summary.get("test_metrics_read_during_training")):
            raise RuntimeError("Decoder training summary reports test leakage.")
        natural_checkpoint = Path(natural_summary["checkpoint"]).resolve()
        training_source = Path(
            training_summary["source_checkpoint"]
        ).resolve()
        natural_sha = file_sha256(natural_checkpoint)
        if natural_sha != str(natural_summary["checkpoint_sha256"]):
            raise RuntimeError("Natural validation checkpoint hash mismatch.")
        if training_source != natural_checkpoint:
            raise RuntimeError(
                "Decoder adaptation source does not match its natural "
                "validation checkpoint."
            )
        if natural_sha != str(
            training_summary["source_checkpoint_sha256"]
        ):
            raise RuntimeError("Decoder adaptation source hash mismatch.")
        adapted_checkpoint = Path(training_summary["best_checkpoint"])
        adapted_sha = file_sha256(adapted_checkpoint)
        if adapted_sha != str(training_summary["best_checkpoint_sha256"]):
            raise RuntimeError("Decoder checkpoint hash mismatch.")
        if adapted_sha != str(adapted_summary["checkpoint_sha256"]):
            raise RuntimeError(
                "Adapted validation summary checkpoint hash mismatch."
            )
        natural = _summary_metric_map(natural_summary)
        adapted = _summary_metric_map(adapted_summary)
        natural_s1 = float(natural["full"]["official_exact_match"])
        natural_z = float(
            natural["target_encoder_oracle"]["official_exact_match"]
        )
        adapted_s1 = float(adapted["full"]["official_exact_match"])
        adapted_z = float(
            adapted["target_encoder_oracle"]["official_exact_match"]
        )
        common = {
            "split": "val",
            "label": str(specification["label"]),
            "seed": int(specification["seed"]),
            "lambda_align": float(specification["lambda_align"]),
            "regime": regime,
            "checkpoint": str(adapted_checkpoint.resolve()),
            "checkpoint_sha256": adapted_sha,
            "selected_epoch": int(training_summary["selected_epoch"]),
            "natural_s1_top1": natural_s1,
            "natural_z_target_top1": natural_z,
            "adapted_s1_top1": adapted_s1,
            "adapted_z_target_top1": adapted_z,
            "exec_ratio": (
                adapted_z / adapted_s1
                if adapted_s1 > 0.0
                else math.nan
            ),
            "s1_absolute_drop": natural_s1 - adapted_s1,
        }
        for state in STATE_ORDER:
            prefix = {
                "no_update": "s0",
                "parallel_only": "smid",
                "residual_only": "residual",
                "full": "s1",
                "target_encoder_oracle": "z_target",
            }[state]
            values = adapted[state]
            common[f"{prefix}_top1"] = float(
                values["official_exact_match"]
            )
            common[f"{prefix}_edit_f1"] = float(values["edit_pair_f1"])
            common[f"{prefix}_formed_f1"] = float(values["formed_f1"])
            common[f"{prefix}_center_f1"] = float(
                values["center_atom_f1"]
            )
            common[f"{prefix}_invalid_rate"] = float(
                values["invalid_rate"]
            )
        if regime == "B":
            qualified = bool(
                common["exec_ratio"] >= 0.80
                and common["s1_absolute_drop"] <= 0.02
            )
            common["qualified_decoder_executable_reference"] = qualified
            dual_rows.append(common)
        else:
            common["qualified_decoder_executable_reference"] = False
            target_rows.append(common)
        lock_entries.append(
            {
                "label": common["label"],
                "regime": regime,
                "seed": common["seed"],
                "lambda_align": common["lambda_align"],
                "source_checkpoint": str(natural_checkpoint),
                "source_checkpoint_sha256": natural_sha,
                "checkpoint": common["checkpoint"],
                "checkpoint_sha256": adapted_sha,
                "selected_epoch": common["selected_epoch"],
                "selection_metric": training_summary["selection_metric"],
                "validation_exec_ratio": common["exec_ratio"],
                "validation_s1_absolute_drop": common["s1_absolute_drop"],
                "qualified": bool(
                    common["qualified_decoder_executable_reference"]
                ),
            }
        )
    if not target_rows or not dual_rows:
        raise RuntimeError("Decoder lock requires both Decoder A and B records.")
    required_lambdas = {
        0.10,
        float(lambda_lock["lambda_star"]),
    }
    missing_controls: list[str] = []
    for required_lambda in sorted(required_lambdas):
        for regime in ("A", "B"):
            if not any(
                key_regime == regime
                and key_seed == int(args.seed)
                and np.isclose(key_lambda, required_lambda)
                for key_regime, key_seed, key_lambda in observed_keys
            ):
                missing_controls.append(
                    f"regime={regime},seed={args.seed},"
                    f"lambda={required_lambda:g}"
                )
    if missing_controls:
        raise RuntimeError(
            "Decoder lock is missing required validation controls: "
            + "; ".join(missing_controls)
        )
    pd.DataFrame(target_rows).to_csv(
        run_dir / "decoder_target_adaptation_validation.csv",
        index=False,
    )
    pd.DataFrame(dual_rows).to_csv(
        run_dir / "decoder_dual_interface_validation.csv",
        index=False,
    )
    lock = {
        "status": LOCKED_STATUS,
        "lambda_star": float(lambda_lock["lambda_star"]),
        "validation_inputs": str(args.validation_inputs.resolve()),
        "validation_inputs_sha256": file_sha256(
            args.validation_inputs.resolve()
        ),
        "qualification_rule": {
            "minimum_exec_ratio": 0.80,
            "maximum_s1_absolute_drop": 0.02,
        },
        "entries": lock_entries,
        "locked_at_unix": time.time(),
    }
    _json_dump(lock, run_dir / "decoder_checkpoint_lock.json")
    print(json.dumps(lock, indent=2, sort_keys=True), flush=True)


def _load_locked_sample_metrics(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if set(frame["split"].astype(str).str.lower().unique()) != {"test"}:
        raise RuntimeError(
            f"Paired test statistics received a non-test artifact: {path}"
        )
    required_variants = set(STATE_ORDER).union(
        {_axis_variant(coefficient) for coefficient in C_GRID}
    )
    observed = set(frame["variant"].astype(str).unique())
    missing = sorted(required_variants.difference(observed))
    if missing:
        raise RuntimeError(f"Missing variants in {path}: {missing}")
    reference_ids: np.ndarray | None = None
    for variant in sorted(required_variants):
        rows = frame[frame["variant"].eq(variant)].sort_values("sample_id")
        if rows["sample_id"].duplicated().any():
            raise RuntimeError(
                f"Duplicate sample IDs for {variant} in {path}."
            )
        ids = rows["sample_id"].to_numpy(dtype=np.int64)
        if reference_ids is None:
            reference_ids = ids
        elif not np.array_equal(reference_ids, ids):
            raise RuntimeError(
                f"Sample alignment mismatch for {variant} in {path}."
            )
    return frame


def _paired_statistics(args: argparse.Namespace) -> None:
    run_dir = args.run_dir.resolve()
    _record_command(run_dir, sys.argv)
    fixed_allowlist = _followup_checkpoint_allowlist(run_dir)
    if fixed_allowlist is None:
        fixed_allowlist = _fixed_checkpoint_decoder_allowlist(run_dir)
    if fixed_allowlist is None:
        lambda_lock = json.loads(
            (run_dir / "lambda_star_lock.json").read_text(encoding="utf-8")
        )
        if lambda_lock.get("status") != LOCKED_STATUS:
            raise RuntimeError("lambda_star lock is missing or invalid.")
        if args.require_decoder_lock:
            decoder_lock = json.loads(
                (run_dir / "decoder_checkpoint_lock.json").read_text(
                    encoding="utf-8"
                )
            )
            if decoder_lock.get("status") != LOCKED_STATUS:
                raise RuntimeError(
                    "Decoder checkpoint lock is missing or invalid."
                )

    inputs = json.loads(
        args.test_inputs.resolve().read_text(encoding="utf-8")
    )
    statistic_rows: list[dict[str, Any]] = []
    state_rows: list[dict[str, Any]] = []
    axis_rows: list[dict[str, Any]] = []
    bootstrap_seed_rows: list[dict[str, Any]] = []
    contrasts = (
        ("residual_only", "parallel_only", "residual_minus_smid"),
        ("full", "residual_only", "s1_minus_residual"),
        (
            "target_encoder_oracle",
            "parallel_only",
            "z_target_minus_smid",
        ),
    )
    global_ordered_ids: np.ndarray | None = None
    for specification in inputs:
        label = str(specification["label"])
        sample_metrics_path = Path(specification["sample_metrics"]).resolve()
        if fixed_allowlist is not None:
            checkpoint_sha256 = str(specification.get("checkpoint_sha256", ""))
            if checkpoint_sha256 not in fixed_allowlist:
                raise RuntimeError(
                    f"Fixed paired-statistic checkpoint is not locked: {label}."
                )
            if file_sha256(sample_metrics_path) != str(
                specification.get("sample_metrics_sha256", "")
            ):
                raise RuntimeError(
                    f"Fixed paired-statistic sample metrics changed: {label}."
                )
        frame = _load_locked_sample_metrics(
            sample_metrics_path
        )
        correctness: dict[str, np.ndarray] = {}
        ordered_ids: np.ndarray | None = None
        for variant in STATE_ORDER:
            rows = frame[frame["variant"].eq(variant)].sort_values(
                "sample_id"
            )
            ids = rows["sample_id"].to_numpy(dtype=np.int64)
            if ordered_ids is None:
                ordered_ids = ids
            elif not np.array_equal(ordered_ids, ids):
                raise RuntimeError(
                    f"Sample alignment mismatch for {label}/{variant}."
                )
            correctness[variant] = rows["official_correct"].to_numpy(
                dtype=np.int8
            )
        if ordered_ids is None:
            raise RuntimeError(f"No sample rows for {label}.")
        if global_ordered_ids is None:
            global_ordered_ids = ordered_ids
        elif not np.array_equal(global_ordered_ids, ordered_ids):
            raise RuntimeError(
                "Locked test sample IDs differ across paired-statistic "
                f"artifacts; mismatch at {label}."
            )
        np.savez_compressed(
            run_dir / f"correctness_{label}.npz",
            sample_id=ordered_ids,
            **correctness,
        )
        column_values: list[np.ndarray] = []
        column_metadata: list[dict[str, Any]] = []
        for left, right, contrast_name in contrasts:
            difference = (
                correctness[left].astype(np.float64)
                - correctness[right].astype(np.float64)
            )
            column_values.append(difference)
            column_metadata.append(
                {
                    "kind": "contrast",
                    "left_variant": left,
                    "right_variant": right,
                    "contrast": contrast_name,
                }
            )

        for variant in STATE_ORDER:
            column_values.append(correctness[variant].astype(np.float64))
            column_metadata.append(
                {
                    "kind": "state",
                    "variant": variant,
                    "metric": "official_correct",
                }
            )

        for coefficient in C_GRID:
            variant = _axis_variant(coefficient)
            rows = frame[frame["variant"].eq(variant)].sort_values(
                "sample_id"
            )
            axis_ids = rows["sample_id"].to_numpy(dtype=np.int64)
            if not np.array_equal(ordered_ids, axis_ids):
                raise RuntimeError(
                    f"Axis sample alignment mismatch for {label}/{variant}."
                )
            for metric in (
                "official_correct",
                "edit_pair_f1",
                "formed_f1",
                "center_atom_f1",
                "invalid_output",
            ):
                column_values.append(
                    rows[metric].to_numpy(dtype=np.float64)
                )
                column_metadata.append(
                    {
                        "kind": "axis",
                        "c": float(coefficient),
                        "metric": metric,
                    }
                )

        label_bootstrap_seed = int(
            hashlib_text(
                f"rebuttal_444_bootstrap\0{int(args.seed)}\0{label}"
            )[:8],
            16,
        )
        bootstrap = bootstrap_mean_matrix(
            np.column_stack(column_values),
            seed=label_bootstrap_seed,
            reps=int(args.bootstrap_reps),
        )
        bootstrap_seed_rows.append(
            {
                "label": label,
                "base_seed": int(args.seed),
                "derived_seed": label_bootstrap_seed,
                "bootstrap_reps": int(args.bootstrap_reps),
                "num_samples": int(bootstrap.n),
                "sample_id_sha256": tensor_sha256(
                    torch.from_numpy(ordered_ids.copy())
                ),
                "resampling_unit": "sample_id",
                "shared_resamples_across_label_metrics": True,
                "method": (
                    "exact nonparametric sample bootstrap via multinomial counts"
                ),
            }
        )
        for column_index, metadata in enumerate(column_metadata):
            stats = {
                "n": int(bootstrap.n),
                "mean": float(bootstrap.observed_mean[column_index]),
                "lower95": float(bootstrap.lower95[column_index]),
                "upper95": float(bootstrap.upper95[column_index]),
                "std": float(bootstrap.std[column_index]),
            }
            common = {
                "label": label,
                "seed": int(specification["seed"]),
                "lambda_align": float(specification["lambda_align"]),
                "decoder_regime": str(
                    specification.get("decoder_regime", "natural")
                ),
                "bootstrap_reps": int(args.bootstrap_reps),
                "bootstrap_base_seed": int(args.seed),
                "bootstrap_seed": label_bootstrap_seed,
                **stats,
            }
            if metadata["kind"] == "axis":
                axis_rows.append(
                    {
                        **common,
                        "c": metadata["c"],
                        "metric": metadata["metric"],
                    }
                )
                continue
            if metadata["kind"] == "state":
                state_rows.append(
                    {
                        **common,
                        "variant": metadata["variant"],
                        "metric": metadata["metric"],
                    }
                )
                continue

            contrast_name = str(metadata["contrast"])
            row = {
                **common,
                "contrast": contrast_name,
                "left_variant": metadata["left_variant"],
                "right_variant": metadata["right_variant"],
            }
            if contrast_name == "residual_minus_smid":
                residual = correctness["residual_only"]
                parallel = correctness["parallel_only"]
                discordant_residual_only = int(
                    np.sum((residual == 1) & (parallel == 0))
                )
                discordant_parallel_only = int(
                    np.sum((residual == 0) & (parallel == 1))
                )
                discordant_total = (
                    discordant_residual_only + discordant_parallel_only
                )
                p_value = (
                    float(
                        binomtest(
                            discordant_residual_only,
                            n=discordant_total,
                            p=0.5,
                            alternative="two-sided",
                        ).pvalue
                    )
                    if discordant_total > 0
                    else 1.0
                )
                row.update(
                    {
                        "mcnemar_residual_only_correct": (
                            discordant_residual_only
                        ),
                        "mcnemar_smid_only_correct": (
                            discordant_parallel_only
                        ),
                        "mcnemar_discordant_total": discordant_total,
                        "mcnemar_exact_two_sided_p": p_value,
                    }
                )
            statistic_rows.append(row)
    pd.DataFrame(statistic_rows).to_csv(
        run_dir / "paired_statistics.csv",
        index=False,
    )
    pd.DataFrame(axis_rows).to_csv(
        run_dir / "axis_curve_test_ci.csv",
        index=False,
    )
    pd.DataFrame(state_rows).to_csv(
        run_dir / "state_top1_test_ci.csv",
        index=False,
    )
    _json_dump(
        {
            "base_seed": int(args.seed),
            "bootstrap_reps": int(args.bootstrap_reps),
            "regimes": bootstrap_seed_rows,
        },
        run_dir / "bootstrap_seed_manifest.json",
    )
    print(
        f"Saved paired statistics for {len(inputs)} locked test regimes.",
        flush=True,
    )


@torch.no_grad()
def _extract_pooled_displacements(
    *,
    checkpoint: Path,
    split: str,
    h5_root: Path,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    realized_only: bool,
    max_samples: int = 0,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    model, _ = load_model(checkpoint, device)
    model.eval()
    dataset = _limit_dataset(
        load_h5_dataset(split, h5_root),
        max_samples,
    )
    loader = _loader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    ids: list[np.ndarray] = []
    chunks: dict[str, list[np.ndarray]] = {}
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
        candidates: dict[str, torch.Tensor] = {
            "realized": decomposition.delta,
        }
        if not realized_only:
            candidates.update(
                {
                    "parallel": decomposition.delta_parallel,
                    "residual": decomposition.delta_perp,
                    "target_g": decomposition.g,
                }
            )
            for coefficient in C_GRID:
                candidates[
                    f"axis_c_{float(coefficient):g}"
                ] = float(coefficient) * decomposition.g
        batch_n = int(state["s0_bld"].shape[0])
        ids.append(np.arange(offset, offset + batch_n, dtype=np.int64))
        offset += batch_n
        for name, value in candidates.items():
            pooled = masked_mean_pool(value, decomposition.mask)
            chunks.setdefault(name, []).append(
                pooled.detach().float().cpu().numpy()
            )
        if batch_index == 0 or (batch_index + 1) % 100 == 0:
            print(
                f"manifold-extract split={split} "
                f"batches={batch_index + 1}/{len(loader)} samples={offset}",
                flush=True,
            )
    if offset != len(dataset):
        raise RuntimeError(
            f"Manifold extraction saw {offset}/{len(dataset)} samples."
        )
    return np.concatenate(ids), {
        name: np.concatenate(values, axis=0)
        for name, values in chunks.items()
    }


def _nearest_distances(
    *,
    train_standardized: np.ndarray,
    query_standardized: np.ndarray,
    device: torch.device,
    chunk_size: int,
    self_query: bool,
) -> np.ndarray:
    train = torch.from_numpy(train_standardized).to(
        device=device,
        dtype=torch.float32,
    )
    train_norm_sq = train.square().sum(dim=1)
    output = np.empty(query_standardized.shape[0], dtype=np.float32)
    for start in range(0, query_standardized.shape[0], int(chunk_size)):
        end = min(start + int(chunk_size), query_standardized.shape[0])
        query = torch.from_numpy(query_standardized[start:end]).to(
            device=device,
            dtype=torch.float32,
        )
        distance_sq = (
            query.square().sum(dim=1, keepdim=True)
            + train_norm_sq.unsqueeze(0)
            - 2.0 * query @ train.transpose(0, 1)
        ).clamp_min_(0.0)
        if self_query:
            local = torch.arange(
                end - start,
                device=device,
                dtype=torch.long,
            )
            global_index = torch.arange(
                start,
                end,
                device=device,
                dtype=torch.long,
            )
            distance_sq[local, global_index] = torch.inf
        output[start:end] = (
            distance_sq.min(dim=1).values.sqrt().cpu().numpy()
        )
    return output


def _nearest_and_cosine(
    *,
    train_standardized: np.ndarray,
    train_raw: np.ndarray,
    query_standardized: np.ndarray,
    query_raw: np.ndarray,
    device: torch.device,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    train_std = torch.from_numpy(train_standardized).to(
        device=device,
        dtype=torch.float32,
    )
    train_std_norm_sq = train_std.square().sum(dim=1)
    train_unit = torch.from_numpy(train_raw).to(
        device=device,
        dtype=torch.float32,
    )
    train_unit = train_unit / train_unit.norm(
        dim=1,
        keepdim=True,
    ).clamp_min(EPSILON)
    distances = np.empty(query_raw.shape[0], dtype=np.float32)
    max_cosines = np.empty(query_raw.shape[0], dtype=np.float32)
    for start in range(0, query_raw.shape[0], int(chunk_size)):
        end = min(start + int(chunk_size), query_raw.shape[0])
        query_std = torch.from_numpy(
            query_standardized[start:end]
        ).to(device=device, dtype=torch.float32)
        distance_sq = (
            query_std.square().sum(dim=1, keepdim=True)
            + train_std_norm_sq.unsqueeze(0)
            - 2.0 * query_std @ train_std.transpose(0, 1)
        ).clamp_min_(0.0)
        distances[start:end] = (
            distance_sq.min(dim=1).values.sqrt().cpu().numpy()
        )
        query = torch.from_numpy(query_raw[start:end]).to(
            device=device,
            dtype=torch.float32,
        )
        query_norm = query.norm(dim=1, keepdim=True)
        query_unit = query / query_norm.clamp_min(EPSILON)
        cosine = (query_unit @ train_unit.transpose(0, 1)).max(
            dim=1
        ).values
        cosine = torch.where(
            query_norm.squeeze(1) > EPSILON,
            cosine,
            torch.zeros_like(cosine),
        )
        max_cosines[start:end] = cosine.cpu().numpy()
    return distances, max_cosines


def _manifold_reference(args: argparse.Namespace) -> None:
    output_dir = _ensure_dir(args.output_dir.resolve())
    run_dir = args.run_dir.resolve()
    _record_command(run_dir, sys.argv)
    checkpoint = args.checkpoint.resolve()
    device = torch.device(args.device)
    sample_ids, values = _extract_pooled_displacements(
        checkpoint=checkpoint,
        split="train",
        h5_root=args.h5_root,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        realized_only=True,
        max_samples=args.max_samples,
    )
    realized = values["realized"].astype(np.float32, copy=False)
    mean = realized.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = realized.std(axis=0, dtype=np.float64).astype(np.float32)
    clamped_dimensions = std < float(args.std_epsilon)
    std_safe = std.copy()
    std_safe[clamped_dimensions] = float(args.std_epsilon)
    standardized = (realized - mean) / std_safe
    nearest = _nearest_distances(
        train_standardized=standardized,
        query_standardized=standardized,
        device=device,
        chunk_size=args.search_chunk_size,
        self_query=True,
    )
    raw_norm = np.linalg.norm(realized, axis=1).astype(np.float32)
    reference_path = output_dir / "train_reference.npz"
    temporary_reference = output_dir / "train_reference.tmp.npz"
    np.savez(
        temporary_reference,
        sample_id=sample_ids,
        realized=realized,
        mean=mean,
        std=std_safe,
        nearest_neighbor_distance=nearest,
        raw_norm=raw_norm,
    )
    os.replace(temporary_reference, reference_path)
    metadata = {
        "kind": "train_only_realized_displacement_reference",
        "split": "train",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "reference": str(reference_path),
        "reference_sha256": file_sha256(reference_path),
        "num_samples": int(realized.shape[0]),
        "feature_dim": int(realized.shape[1]),
        "pooling": "masked mean over canonical active-target token mask",
        "standardization": "per-dimension train mean and population std",
        "std_epsilon": float(args.std_epsilon),
        "clamped_std_dimensions": int(clamped_dimensions.sum()),
        "nearest_neighbor": (
            "exact Euclidean distance in standardized graph-level space; "
            "leave-one-out for train reference distribution"
        ),
        "nearest_distance_summary": _descriptive(nearest),
        "raw_norm_summary": _descriptive(raw_norm),
    }
    _json_dump(metadata, output_dir / "reference_summary.json")
    print(f"Saved train-only manifold reference to {output_dir}", flush=True)


def _correctness_by_candidate(
    sample_metrics: pd.DataFrame,
) -> dict[str, np.ndarray]:
    variant_map = {
        "realized": "full",
        "parallel": "parallel_only",
        "residual": "residual_only",
        "target_g": "target_encoder_oracle",
        **{
            f"axis_c_{float(coefficient):g}": _axis_variant(coefficient)
            for coefficient in C_GRID
        },
    }
    output: dict[str, np.ndarray] = {}
    for candidate, variant in variant_map.items():
        rows = sample_metrics[
            sample_metrics["variant"].eq(variant)
        ].sort_values("sample_id")
        output[candidate] = rows["official_correct"].to_numpy(
            dtype=np.int8
        )
    return output


def _manifold_evaluate(args: argparse.Namespace) -> None:
    output_dir = _ensure_dir(args.output_dir.resolve())
    run_dir = args.run_dir.resolve()
    _record_command(run_dir, sys.argv)
    if args.split == "test":
        fixed_allowlist = _followup_checkpoint_allowlist(run_dir)
        if fixed_allowlist is None:
            fixed_allowlist = _fixed_checkpoint_decoder_allowlist(run_dir)
        if fixed_allowlist is not None:
            assert_checkpoint_sha256_is_locked(
                file_sha256(args.checkpoint.resolve()),
                fixed_allowlist,
            )
        else:
            lock = json.loads(
                (run_dir / "lambda_star_lock.json").read_text(encoding="utf-8")
            )
            if lock.get("status") != LOCKED_STATUS:
                raise RuntimeError(
                    "Test manifold evaluation requires lambda_star lock."
                )
    reference = np.load(args.reference.resolve())
    train_raw = np.asarray(reference["realized"], dtype=np.float32)
    train_mean = np.asarray(reference["mean"], dtype=np.float32)
    train_std = np.asarray(reference["std"], dtype=np.float32)
    train_standardized = (train_raw - train_mean) / train_std
    train_nearest = np.sort(
        np.asarray(
            reference["nearest_neighbor_distance"],
            dtype=np.float32,
        )
    )
    train_norm = np.sort(
        np.asarray(reference["raw_norm"], dtype=np.float32)
    )

    sample_ids, candidates = _extract_pooled_displacements(
        checkpoint=args.checkpoint.resolve(),
        split=args.split,
        h5_root=args.h5_root,
        device=torch.device(args.device),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        realized_only=False,
        max_samples=args.max_samples,
    )
    sample_metrics = pd.read_csv(args.sample_metrics.resolve())
    if set(sample_metrics["split"].astype(str).str.lower().unique()) != {
        args.split
    }:
        raise RuntimeError("Manifold correctness artifact split mismatch.")
    correctness = _correctness_by_candidate(sample_metrics)
    expected_ids = np.sort(
        sample_metrics[
            sample_metrics["variant"].eq("full")
        ]["sample_id"].to_numpy(dtype=np.int64)
    )
    if not np.array_equal(sample_ids, expected_ids):
        raise RuntimeError(
            "Manifold extraction and correctness artifacts are not aligned "
            "on sample_id."
        )
    rows: list[pd.DataFrame] = []
    aggregate_rows: list[dict[str, Any]] = []
    for candidate, raw in candidates.items():
        standardized = (raw - train_mean) / train_std
        distance, maximum_cosine = _nearest_and_cosine(
            train_standardized=train_standardized,
            train_raw=train_raw,
            query_standardized=standardized,
            query_raw=raw,
            device=torch.device(args.device),
            chunk_size=args.search_chunk_size,
        )
        norm = np.linalg.norm(raw, axis=1)
        distance_percentile = np.searchsorted(
            train_nearest,
            distance,
            side="right",
        ) / train_nearest.size
        norm_percentile = np.searchsorted(
            train_norm,
            norm,
            side="right",
        ) / train_norm.size
        correct = correctness[candidate]
        if correct.shape[0] != sample_ids.shape[0]:
            raise RuntimeError(
                f"Correctness alignment mismatch for {candidate}."
            )
        frame = pd.DataFrame(
            {
                "sample_id": sample_ids,
                "split": args.split,
                "candidate": candidate,
                "nearest_distance": distance,
                "distance_percentile": distance_percentile,
                "raw_norm": norm,
                "norm_percentile": norm_percentile,
                "max_cosine_to_train_realized": maximum_cosine,
                "official_correct": correct,
                "failure": 1 - correct,
            }
        )
        rows.append(frame)
        if np.std(distance) > 0.0 and np.std(1 - correct) > 0.0:
            correlation, correlation_p = pearsonr(
                distance.astype(np.float64),
                (1 - correct).astype(np.float64),
            )
        else:
            correlation, correlation_p = math.nan, math.nan
        aggregate_rows.append(
            {
                "label": args.label,
                "checkpoint": str(args.checkpoint.resolve()),
                "checkpoint_sha256": file_sha256(
                    args.checkpoint.resolve()
                ),
                "split": args.split,
                "candidate": candidate,
                "num_samples": int(raw.shape[0]),
                "nearest_distance_mean": float(distance.mean()),
                "nearest_distance_median": float(np.median(distance)),
                "distance_percentile_mean": float(
                    distance_percentile.mean()
                ),
                "raw_norm_mean": float(norm.mean()),
                "norm_percentile_mean": float(norm_percentile.mean()),
                "max_cosine_mean": float(maximum_cosine.mean()),
                "exact_match": float(correct.mean()),
                "distance_failure_correlation": float(correlation),
                "distance_failure_correlation_p": float(correlation_p),
            }
        )
        print(
            f"manifold candidate={candidate} "
            f"distance={distance.mean():.4f} "
            f"percentile={distance_percentile.mean():.4f}",
            flush=True,
        )
    sample_metrics_path = output_dir / "manifold_sample_metrics.csv.gz"
    temporary_sample_metrics = output_dir / (
        "manifold_sample_metrics.tmp.csv.gz"
    )
    pd.concat(rows, ignore_index=True).to_csv(
        temporary_sample_metrics,
        index=False,
        compression="gzip",
    )
    os.replace(temporary_sample_metrics, sample_metrics_path)
    diagnostics_path = output_dir / "manifold_diagnostics.csv"
    temporary_diagnostics = output_dir / "manifold_diagnostics.tmp.csv"
    pd.DataFrame(aggregate_rows).to_csv(
        temporary_diagnostics,
        index=False,
    )
    os.replace(temporary_diagnostics, diagnostics_path)
    _json_dump(
        {
            "label": args.label,
            "split": args.split,
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": file_sha256(
                args.checkpoint.resolve()
            ),
            "reference": str(args.reference.resolve()),
            "reference_sha256": file_sha256(args.reference.resolve()),
            "num_samples": int(sample_ids.shape[0]),
            "candidate_count": int(len(candidates)),
        },
        output_dir / "manifold_summary.json",
    )


def _axis_variant(coefficient: float) -> str:
    return f"axis_c_{float(coefficient):g}"


def _descriptive(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values, ddof=1)),
        "p10": float(np.quantile(values, 0.10)),
        "p25": float(np.quantile(values, 0.25)),
        "p75": float(np.quantile(values, 0.75)),
        "p90": float(np.quantile(values, 0.90)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def _geometry_rows(
    state: Mapping[str, Any],
    *,
    sample_offset: int,
) -> tuple[list[dict[str, Any]], Any]:
    result = canonical_decomposition(
        state["s0_bld"],
        state["s1_bld"],
        state["target_bld"],
        state["flow_mask_bld"],
        epsilon=EPSILON,
    )
    mask = result.mask
    pooled_s0 = masked_mean_pool(state["s0_bld"], mask)
    pooled_s1 = masked_mean_pool(state["s1_bld"], mask)
    pooled_target = masked_mean_pool(state["target_bld"], mask)
    legacy_delta = pooled_s1 - pooled_s0
    legacy_g = pooled_target - pooled_s0
    legacy_dot = (legacy_delta * legacy_g).sum(dim=-1)
    legacy_delta_norm = legacy_delta.norm(dim=-1)
    legacy_g_norm_sq = legacy_g.square().sum(dim=-1)
    legacy_g_norm = legacy_g_norm_sq.sqrt()
    legacy_rho = legacy_dot / (legacy_g_norm_sq + EPSILON)
    legacy_parallel = legacy_rho[:, None] * legacy_g
    legacy_perp = legacy_delta - legacy_parallel
    legacy_cosine = legacy_dot / (
        legacy_delta_norm.clamp_min(EPSILON)
        * legacy_g_norm.clamp_min(EPSILON)
    )

    rows: list[dict[str, Any]] = []
    batch_n = int(state["s0_bld"].shape[0])
    for index in range(batch_n):
        delta_norm = float(result.delta_norm[index].item())
        rows.append(
            {
                "sample_id": int(sample_offset + index),
                "rho": float(result.rho[index].item()),
                "cosine": float(result.cosine[index].item()),
                "delta_norm": delta_norm,
                "g_norm": float(result.g_norm[index].item()),
                "parallel_norm": float(result.parallel_norm[index].item()),
                "perp_norm": float(result.perp_norm[index].item()),
                "parallel_fraction": float(
                    result.parallel_norm[index].item() / max(delta_norm, EPSILON)
                ),
                "perp_fraction": float(
                    result.perp_norm[index].item() / max(delta_norm, EPSILON)
                ),
                "active_token_count": int(
                    mask[index].squeeze(-1).sum().item()
                ),
                "reconstruction_error": float(
                    result.reconstruction_error[index].item()
                ),
                "orthogonality_error": float(
                    result.orthogonality_error[index].item()
                ),
                "legacy_pooled_rho": float(legacy_rho[index].item()),
                "legacy_pooled_cosine": float(legacy_cosine[index].item()),
                "legacy_pooled_delta_norm": float(
                    legacy_delta_norm[index].item()
                ),
                "legacy_pooled_g_norm": float(legacy_g_norm[index].item()),
                "legacy_pooled_parallel_norm": float(
                    legacy_parallel[index].norm().item()
                ),
                "legacy_pooled_perp_norm": float(
                    legacy_perp[index].norm().item()
                ),
            }
        )
    return rows, result


def _aggregate(sample_df: pd.DataFrame) -> pd.DataFrame:
    return (
        sample_df.groupby(["split", "variant"], as_index=False)
        .agg(
            num_samples=("sample_id", "count"),
            official_exact_match=("official_correct", "mean"),
            edit_pair_f1=("edit_pair_f1", "mean"),
            formed_f1=("formed_f1", "mean"),
            broken_f1=("broken_f1", "mean"),
            center_atom_f1=("center_atom_f1", "mean"),
            invalid_rate=("invalid_output", "mean"),
        )
        .sort_values(["split", "variant"])
        .reset_index(drop=True)
    )


def _bootstrap_metrics(
    sample_df: pd.DataFrame,
    *,
    reps: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(int(seed))
    rows: list[dict[str, Any]] = []
    for variant in sorted(sample_df["variant"].unique().tolist()):
        sub = sample_df[sample_df["variant"].eq(variant)].sort_values("sample_id")
        for metric in REPORT_METRICS:
            rows.append(
                {
                    "variant": variant,
                    "metric": metric,
                    "aggregation": "sample-level mean bootstrap",
                    **bootstrap_values(
                        sub[metric].to_numpy(dtype=float),
                        rng,
                        int(reps),
                    ),
                }
            )
    return pd.DataFrame(rows)


def _assert_alias_rows(sample_df: pd.DataFrame) -> None:
    comparisons = (
        ("no_update", _axis_variant(0.0)),
        ("target_encoder_oracle", _axis_variant(1.0)),
    )
    columns = [
        "sample_id",
        "official_correct",
        "edit_pair_f1",
        "formed_f1",
        "broken_f1",
        "center_atom_f1",
        "invalid_output",
        "pred_smiles",
    ]
    for left_name, right_name in comparisons:
        left = (
            sample_df[sample_df["variant"].eq(left_name)]
            .sort_values("sample_id")[columns]
            .reset_index(drop=True)
        )
        right = (
            sample_df[sample_df["variant"].eq(right_name)]
            .sort_values("sample_id")[columns]
            .reset_index(drop=True)
        )
        if not left.equals(right):
            raise AssertionError(
                f"Graph-decoding convention mismatch: {left_name} != {right_name}."
            )


@torch.no_grad()
def _collect_evaluation(
    *,
    model: torch.nn.Module,
    dataset,
    split: str,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model.eval()
    rows: list[dict[str, Any]] = []
    geometry_rows: list[dict[str, Any]] = []
    offset = 0
    loader = _loader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
    )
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
        batch_geometry, decomposition = _geometry_rows(
            state,
            sample_offset=offset,
        )
        geometry_rows.extend(batch_geometry)
        states = endpoint_states(
            state["s0_bld"],
            state["s1_bld"],
            state["target_bld"],
            decomposition,
        )
        endpoints: dict[str, torch.Tensor] = dict(states)
        for coefficient in C_GRID:
            endpoints[_axis_variant(coefficient)] = axis_endpoint(
                state["s0_bld"],
                state["target_bld"],
                coefficient,
            )

        decoded: dict[str, Mapping[str, torch.Tensor]] = {}
        for variant, endpoint in endpoints.items():
            if variant == _axis_variant(0.0):
                decoded[variant] = decoded["no_update"]
            elif variant == _axis_variant(1.0):
                decoded[variant] = decoded["target_encoder_oracle"]
            else:
                decoded[variant] = _decode_endpoint_state(state, endpoint)

        batch_n = int(batch_cpu["rxn_type"].shape[0])
        for variant, sample_out in decoded.items():
            axis_c = (
                float(variant.removeprefix("axis_c_"))
                if variant.startswith("axis_c_")
                else math.nan
            )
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
                row["axis_c"] = axis_c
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
    geometry_df = pd.DataFrame(geometry_rows).sort_values(
        "sample_id"
    ).reset_index(drop=True)
    expected_samples = int(len(dataset))
    if geometry_df.shape[0] != expected_samples:
        raise RuntimeError(
            f"Geometry row count {geometry_df.shape[0]} != {expected_samples}."
        )
    expected_variants = len(STATE_ORDER) + len(C_GRID)
    if sample_df.shape[0] != expected_samples * expected_variants:
        raise RuntimeError(
            f"Metric row count {sample_df.shape[0]} != "
            f"{expected_samples * expected_variants}."
        )
    _assert_alias_rows(sample_df)
    return sample_df, geometry_df


def _evaluate(args: argparse.Namespace) -> None:
    output_dir = _ensure_dir(args.output_dir.resolve())
    run_dir = args.run_dir.resolve()
    _record_command(run_dir, sys.argv)
    _set_seed(args.seed)
    checkpoint = args.checkpoint.resolve()
    lambda_lock_status: str | None = None
    decoder_lock_status: str | None = None
    fixed_checkpoint_decoder_lock_status: str | None = None
    allowed_test_checkpoint_sha256: set[str] = set()
    if args.split == "test" and not args.baseline_gate:
        fixed_allowlist = _followup_checkpoint_allowlist(run_dir)
        if fixed_allowlist is None:
            fixed_allowlist = _fixed_checkpoint_decoder_allowlist(run_dir)
        if fixed_allowlist is not None:
            fixed_checkpoint_decoder_lock_status = "locked_on_validation"
            allowed_test_checkpoint_sha256.update(fixed_allowlist)
        lambda_lock_path = run_dir / "lambda_star_lock.json"
        decoder_lock_path = run_dir / "decoder_checkpoint_lock.json"
        if lambda_lock_path.exists():
            lambda_lock = json.loads(
                lambda_lock_path.read_text(encoding="utf-8")
            )
            lambda_lock_status = lambda_lock.get("status")
            lambda_input = Path(
                lambda_lock["selection_input"]
            ).resolve()
            if file_sha256(lambda_input) != str(
                lambda_lock["selection_input_sha256"]
            ):
                raise RuntimeError(
                    "lambda_star lock input changed before test evaluation."
                )
            lambda_selection_path = (
                run_dir / "lambda_selection_validation.csv"
            )
            lambda_selection_text = lambda_selection_path.read_text(
                encoding="utf-8"
            )
            if hashlib_text(lambda_selection_text) != str(
                lambda_lock["validation_rows_sha256"]
            ):
                raise RuntimeError(
                    "lambda_star selection table changed before test evaluation."
                )
            lambda_selection = pd.read_csv(lambda_selection_path)
            allowed_test_checkpoint_sha256.update(
                lambda_selection["checkpoint_sha256"].astype(str)
            )
        if decoder_lock_path.exists():
            decoder_lock = json.loads(
                decoder_lock_path.read_text(encoding="utf-8")
            )
            decoder_lock_status = decoder_lock.get("status")
            decoder_input = Path(
                decoder_lock["validation_inputs"]
            ).resolve()
            if file_sha256(decoder_input) != str(
                decoder_lock["validation_inputs_sha256"]
            ):
                raise RuntimeError(
                    "Decoder lock input changed before test evaluation."
                )
            for entry in decoder_lock["entries"]:
                allowed_test_checkpoint_sha256.add(
                    str(entry["checkpoint_sha256"])
                )
                allowed_test_checkpoint_sha256.add(
                    str(entry["source_checkpoint_sha256"])
                )
    assert_test_evaluation_is_locked(
        split=args.split,
        baseline_gate=args.baseline_gate,
        lambda_lock_status=lambda_lock_status,
        decoder_lock_status=decoder_lock_status,
        fixed_checkpoint_decoder_lock_status=(
            fixed_checkpoint_decoder_lock_status
        ),
    )
    if (
        args.split == "test"
        and not args.baseline_gate
    ):
        assert_checkpoint_sha256_is_locked(
            file_sha256(checkpoint),
            allowed_test_checkpoint_sha256,
        )
    model, cfg = load_model(checkpoint, torch.device(args.device))
    dataset = _limit_dataset(
        load_h5_dataset(args.split, args.h5_root),
        args.max_samples,
    )
    started = time.monotonic()
    sample_df, geometry_df = _collect_evaluation(
        model=model,
        dataset=dataset,
        split=args.split,
        device=torch.device(args.device),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    aggregate_df = _aggregate(sample_df)
    ci_df = _bootstrap_metrics(
        sample_df,
        reps=args.bootstrap_reps,
        seed=args.seed,
    )
    sample_df.to_csv(
        output_dir / "sample_metrics.csv.gz",
        index=False,
        compression="gzip",
    )
    geometry_df.to_csv(
        output_dir / "geometry_sample_metrics.csv.gz",
        index=False,
        compression="gzip",
    )
    aggregate_df.to_csv(output_dir / "aggregate_metrics.csv", index=False)
    ci_df.to_csv(output_dir / "bootstrap_ci.csv", index=False)

    canonical_columns = (
        "rho",
        "cosine",
        "delta_norm",
        "g_norm",
        "parallel_norm",
        "perp_norm",
        "parallel_fraction",
        "perp_fraction",
    )
    legacy_columns = (
        "legacy_pooled_rho",
        "legacy_pooled_cosine",
        "legacy_pooled_delta_norm",
        "legacy_pooled_g_norm",
        "legacy_pooled_parallel_norm",
        "legacy_pooled_perp_norm",
    )
    geometry_summary = {
        column: _descriptive(geometry_df[column].to_numpy(dtype=float))
        for column in (*canonical_columns, *legacy_columns)
    }
    geometry_summary["rho_fractions"] = {
        "rho_lt_0": float((geometry_df["rho"] < 0.0).mean()),
        "rho_between_0_and_1": float(
            (
                (geometry_df["rho"] >= 0.0)
                & (geometry_df["rho"] <= 1.0)
            ).mean()
        ),
        "rho_gt_1": float((geometry_df["rho"] > 1.0).mean()),
    }
    top1 = (
        aggregate_df.set_index("variant")["official_exact_match"].to_dict()
    )
    baseline_gate: dict[str, Any] | None = None
    if args.baseline_gate:
        baseline_gate = baseline_parity_gate(
            top1,
            EXPECTED_BASELINE_TOP1,
            tolerance=5e-4,
        )
        if baseline_gate["status"] != "PASS":
            _json_dump(
                baseline_gate,
                output_dir / "baseline_parity_gate.json",
            )
            raise RuntimeError("Baseline parity gate failed.")
        _json_dump(baseline_gate, output_dir / "baseline_parity_gate.json")

    summary = {
        "label": args.label,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "lambda_align": float(
            cfg.get("model", {}).get("flow_weight", math.nan)
        ),
        "split": args.split,
        "direction": "retro",
        "num_samples": int(len(dataset)),
        "num_metric_rows": int(sample_df.shape[0]),
        "s0_source": "raw_anchor",
        "canonical_epsilon": EPSILON,
        "axis_c_grid": list(C_GRID),
        "bootstrap_reps": int(args.bootstrap_reps),
        "bootstrap_seed": int(args.seed),
        "aggregate_metrics": aggregate_df.to_dict(orient="records"),
        "geometry_summary": geometry_summary,
        "max_reconstruction_error": float(
            geometry_df["reconstruction_error"].max()
        ),
        "max_orthogonality_error": float(
            geometry_df["orthogonality_error"].max()
        ),
        "baseline_gate": baseline_gate,
        "target_information_boundary": {
            **TARGET_INFORMATION_BOUNDARY,
            "runtime_product_side_input_assertion": True,
        },
        "elapsed_seconds": float(time.monotonic() - started),
    }
    _json_dump(summary, output_dir / "evaluation_summary.json")
    print(f"Saved locked evaluation to {output_dir}", flush=True)


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--seed", type=int, default=42)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Locked UniRxnAxis 4/4/4 rebuttal experiment runner."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    manifest = subparsers.add_parser("manifest")
    _add_common(manifest)
    manifest.set_defaults(func=_manifest)

    baseline = subparsers.add_parser("collate-baseline")
    _add_common(baseline)
    baseline.add_argument(
        "--evaluation-dir",
        type=Path,
        default=DEFAULT_RUN_DIR / "baseline" / "test",
    )
    baseline.add_argument(
        "--reference-summary",
        type=Path,
        default=BASELINE_REFERENCE_DIR / "evaluation_summary.json",
    )
    baseline.add_argument(
        "--reference-geometry",
        type=Path,
        default=BASELINE_REFERENCE_DIR / "geometry_sample_metrics.csv",
    )
    baseline.add_argument("--metric-tolerance", type=float, default=1e-12)
    baseline.add_argument("--geometry-tolerance", type=float, default=1e-6)
    baseline.set_defaults(func=_collate_baseline)

    train_alignment = subparsers.add_parser("train-alignment")
    _add_common(train_alignment)
    train_alignment.add_argument(
        "--protocol-checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
    )
    train_alignment.add_argument("--output-dir", type=Path, required=True)
    train_alignment.add_argument("--lambda-align", type=float, required=True)
    train_alignment.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    train_alignment.add_argument("--learning-rate", type=float, default=3e-4)
    train_alignment.add_argument("--weight-decay", type=float, default=1e-4)
    train_alignment.add_argument("--batch-size", type=int, default=256)
    train_alignment.add_argument("--eval-batch-size", type=int, default=128)
    train_alignment.add_argument("--num-workers", type=int, default=16)
    train_alignment.add_argument("--max-epochs", type=int, default=2000)
    train_alignment.add_argument("--eval-every", type=int, default=10)
    train_alignment.add_argument("--max-train-samples", type=int, default=0)
    train_alignment.add_argument("--max-val-samples", type=int, default=0)
    train_alignment.add_argument("--grad-clip-norm", type=float, default=1.0)
    train_alignment.add_argument(
        "--amp-enabled",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    train_alignment.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    train_alignment.set_defaults(func=_train_alignment)

    train_decoder = subparsers.add_parser("train-decoder")
    _add_common(train_decoder)
    train_decoder.add_argument("--output-dir", type=Path, required=True)
    train_decoder.add_argument(
        "--regime",
        choices=["A", "B", "C"],
        required=True,
    )
    train_decoder.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    train_decoder.add_argument("--learning-rate", type=float, default=1e-4)
    train_decoder.add_argument("--weight-decay", type=float, default=1e-4)
    train_decoder.add_argument("--batch-size", type=int, default=64)
    train_decoder.add_argument("--eval-batch-size", type=int, default=128)
    train_decoder.add_argument("--num-workers", type=int, default=4)
    train_decoder.add_argument("--max-epochs", type=int, default=5)
    train_decoder.add_argument("--min-epochs", type=int, default=2)
    train_decoder.add_argument("--patience", type=int, default=2)
    train_decoder.add_argument("--min-delta", type=float, default=1e-5)
    train_decoder.add_argument("--grad-clip-norm", type=float, default=1.0)
    train_decoder.add_argument(
        "--force-max-epochs",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    train_decoder.add_argument(
        "--save-every-epoch",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    train_decoder.add_argument("--max-train-samples", type=int, default=0)
    train_decoder.add_argument("--max-val-samples", type=int, default=0)
    train_decoder.add_argument(
        "--amp-enabled",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    train_decoder.set_defaults(func=_train_decoder)

    lock_lambda = subparsers.add_parser("lock-lambda")
    _add_common(lock_lambda)
    lock_lambda.add_argument(
        "--validation-inputs",
        type=Path,
        required=True,
        help=(
            "JSON list of validation summary/checkpoint/lambda/seed records."
        ),
    )
    lock_lambda.set_defaults(func=_lock_lambda)

    lock_decoders = subparsers.add_parser("lock-decoders")
    _add_common(lock_decoders)
    lock_decoders.add_argument(
        "--validation-inputs",
        type=Path,
        required=True,
    )
    lock_decoders.set_defaults(func=_lock_decoders)

    paired = subparsers.add_parser("paired-statistics")
    _add_common(paired)
    paired.add_argument("--test-inputs", type=Path, required=True)
    paired.add_argument("--bootstrap-reps", type=int, default=10000)
    paired.add_argument(
        "--require-decoder-lock",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    paired.set_defaults(func=_paired_statistics)

    manifold_reference = subparsers.add_parser("manifold-reference")
    _add_common(manifold_reference)
    manifold_reference.add_argument("--output-dir", type=Path, required=True)
    manifold_reference.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    manifold_reference.add_argument("--batch-size", type=int, default=128)
    manifold_reference.add_argument("--num-workers", type=int, default=4)
    manifold_reference.add_argument("--max-samples", type=int, default=0)
    manifold_reference.add_argument(
        "--search-chunk-size",
        type=int,
        default=128,
    )
    manifold_reference.add_argument("--std-epsilon", type=float, default=1e-6)
    manifold_reference.set_defaults(func=_manifold_reference)

    manifold_evaluate = subparsers.add_parser("manifold-evaluate")
    _add_common(manifold_evaluate)
    manifold_evaluate.add_argument(
        "--split",
        choices=["val", "test"],
        required=True,
    )
    manifold_evaluate.add_argument("--output-dir", type=Path, required=True)
    manifold_evaluate.add_argument("--reference", type=Path, required=True)
    manifold_evaluate.add_argument(
        "--sample-metrics",
        type=Path,
        required=True,
    )
    manifold_evaluate.add_argument("--label", type=str, required=True)
    manifold_evaluate.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    manifold_evaluate.add_argument("--batch-size", type=int, default=128)
    manifold_evaluate.add_argument("--num-workers", type=int, default=4)
    manifold_evaluate.add_argument("--max-samples", type=int, default=0)
    manifold_evaluate.add_argument(
        "--search-chunk-size",
        type=int,
        default=128,
    )
    manifold_evaluate.set_defaults(func=_manifold_evaluate)

    evaluate = subparsers.add_parser("evaluate")
    _add_common(evaluate)
    evaluate.add_argument("--split", choices=["val", "test"], required=True)
    evaluate.add_argument("--output-dir", type=Path, required=True)
    evaluate.add_argument("--label", type=str, required=True)
    evaluate.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    evaluate.add_argument("--batch-size", type=int, default=128)
    evaluate.add_argument("--num-workers", type=int, default=4)
    evaluate.add_argument("--max-samples", type=int, default=0)
    evaluate.add_argument("--bootstrap-reps", type=int, default=1000)
    evaluate.add_argument(
        "--baseline-gate",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    evaluate.set_defaults(func=_evaluate)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
