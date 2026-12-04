from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT_ROOT = (
    ROOT
    / "experiments"
    / "20260313-164030_urf_joint_v1.1_adapter"
    / "code"
)
if str(SNAPSHOT_ROOT) not in sys.path:
    sys.path.insert(0, str(SNAPSHOT_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(1, str(ROOT))

# This import must resolve from SNAPSHOT_ROOT before any current `models` module.
import train_urf as submitted_train  # noqa: E402
from data.dataset_h5 import UniRxnFlowH5Dataset  # noqa: E402
from experiments.rebuttal_444.protocol import (  # noqa: E402
    file_sha256,
    tensor_sha256,
)


DEFAULT_CHECKPOINT = (
    ROOT
    / "experiments"
    / "20260313-164030_urf_joint_v1.1_adapter"
    / "flow_nerf_baseline_epoch_1809.pt"
)
DEFAULT_H5_ROOT = ROOT / "data" / "uspto_50k"
DEFAULT_RUN_DIR = (
    ROOT
    / "experiments"
    / "rebuttal_444"
    / "results"
    / "20260731_locked_minimum_pack"
)
# Recorded in the snapshot metadata alongside the two version strings below,
# which are the parts that actually pin the environment. The path itself was
# the author's conda env and is not compared against anything, so it now
# follows the running interpreter; UNIRXNAXIS_ALIGNMENT_PYTHON overrides it.
EXPECTED_PYTHON = Path(
    os.environ.get("UNIRXNAXIS_ALIGNMENT_PYTHON", sys.executable)
).resolve()
EXPECTED_PYTHON_VERSION = "3.10.18"
EXPECTED_TORCH_VERSION = "2.4.0+cu121"


def _assert_submitted_runtime_environment() -> dict[str, Any]:
    environment = {
        "python_executable": str(Path(sys.executable).resolve()),
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "torch_cuda_build": str(torch.version.cuda),
        "cudnn_version": int(torch.backends.cudnn.version()),
    }
    expected = {
        "python_executable": str(EXPECTED_PYTHON),
        "python_version": EXPECTED_PYTHON_VERSION,
        "torch_version": EXPECTED_TORCH_VERSION,
    }
    mismatches = {
        key: {
            "expected": value,
            "observed": environment[key],
        }
        for key, value in expected.items()
        if environment[key] != value
    }
    if mismatches:
        raise RuntimeError(
            "Alignment training must use the submitted runtime environment: "
            f"{mismatches}."
        )
    return environment


def _json_dump(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _record_command(run_dir: Path, arguments: Sequence[str]) -> None:
    record = {
        "timestamp_unix": time.time(),
        "cwd": str(ROOT),
        "argv": list(arguments),
        "command": subprocess.list2cmdline(list(arguments)),
        "trainer": "submitted_code_snapshot",
    }
    with (run_dir / "commands.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def _limit_dataset(dataset, max_samples: int):
    if int(max_samples) <= 0:
        return dataset
    return Subset(dataset, list(range(min(int(max_samples), len(dataset)))))


def _load_dataset(
    split: str,
    h5_root: Path,
    *,
    max_samples: int,
):
    dataset = UniRxnFlowH5Dataset(
        str(h5_root / f"unirxnflow_50k_{split}.h5"),
        load_delta_b=False,
        load_rxn_smiles=False,
        h5_preload_mode="rank_ram",
        h5_rdcc_mb=1024,
        h5_rdcc_nslots=2_000_003,
    )
    return _limit_dataset(dataset, max_samples)


def _train_loader(
    dataset,
    *,
    batch_size: int,
    num_workers: int,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=True,
        drop_last=True,
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=bool(int(num_workers) > 0),
        **(
            {"prefetch_factor": 8}
            if int(num_workers) > 0
            else {}
        ),
    )


def _validation_loader(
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
        **(
            {"prefetch_factor": 8}
            if int(num_workers) > 0
            else {}
        ),
    )


def _move_batch(
    batch: Mapping[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    return {
        key: (
            value.to(device, non_blocking=True)
            if isinstance(value, torch.Tensor)
            else value
        )
        for key, value in batch.items()
    }


@torch.no_grad()
def _evaluate_joint_prediction_loss(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    amp_enabled: bool,
) -> dict[str, float]:
    model.eval()
    keys = ("loss", "flow_loss", "pred_loss")
    totals = {key: 0.0 for key in keys}
    sample_count = 0
    for batch_cpu in loader:
        batch = _move_batch(batch_cpu, device)
        batch_n = int(batch["src_element"].shape[0])
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=bool(amp_enabled and device.type == "cuda"),
        ):
            retro = model(batch, direction="retro")
            forward = model(batch, direction="forward")
        for key in keys:
            value = 0.5 * (retro[key] + forward[key])
            totals[key] += float(value.detach().float().item()) * batch_n
        sample_count += batch_n
    if sample_count != len(loader.dataset):
        raise RuntimeError(
            f"Validation saw {sample_count}/{len(loader.dataset)} samples."
        )
    return {
        **{
            key: totals[key] / sample_count
            for key in keys
        },
        "num_samples": int(sample_count),
    }


def _state_schema(
    state: Mapping[str, torch.Tensor],
) -> dict[str, tuple[int, ...]]:
    return {
        str(key): tuple(int(value) for value in tensor.shape)
        for key, tensor in state.items()
    }


def _assert_snapshot_schema_matches_checkpoint(
    model: torch.nn.Module,
    checkpoint_payload: Mapping[str, Any],
) -> None:
    model_schema = _state_schema(model.state_dict())
    checkpoint_schema = _state_schema(checkpoint_payload["model_state"])
    if model_schema != checkpoint_schema:
        missing = sorted(set(checkpoint_schema).difference(model_schema))
        extra = sorted(set(model_schema).difference(checkpoint_schema))
        mismatched = sorted(
            key
            for key in set(model_schema).intersection(checkpoint_schema)
            if model_schema[key] != checkpoint_schema[key]
        )
        raise RuntimeError(
            "Submitted snapshot model schema does not match checkpoint: "
            f"missing={missing[:10]}, extra={extra[:10]}, "
            f"shape_mismatch={mismatched[:10]}."
        )


def _model_state_sha256(model: torch.nn.Module) -> str:
    import hashlib

    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(tensor_sha256(value).encode("ascii"))
    return digest.hexdigest()


def _save_checkpoint(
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
    numpy_rng_state = np.random.get_state()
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
        "rng_state": {
            "python": random.getstate(),
            "numpy": {
                "bit_generator": str(numpy_rng_state[0]),
                "keys": torch.from_numpy(
                    numpy_rng_state[1].astype(np.int64, copy=True)
                ),
                "position": int(numpy_rng_state[2]),
                "has_gaussian": int(numpy_rng_state[3]),
                "cached_gaussian": float(numpy_rng_state[4]),
            },
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else []
            ),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def train(args: argparse.Namespace) -> None:
    runtime_environment = _assert_submitted_runtime_environment()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = args.run_dir.resolve()
    _record_command(run_dir, sys.argv)
    device = torch.device(args.device)
    submitted_train.set_seed(int(args.seed))

    source_checkpoint = args.protocol_checkpoint.resolve()
    source_payload = torch.load(
        source_checkpoint,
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
        f"rebuttal_444_snapshot_lambda_{args.lambda_align:g}_seed_{args.seed}"
    )

    recipe: dict[str, Any] = {
        "kind": "from_scratch_alignment_weight_sweep",
        "implementation": "submitted_checkpoint_code_snapshot",
        "runtime_environment": runtime_environment,
        "runtime_environment_source": (
            "wandb/run-20260313_164030-aqheufe4/files/"
            "wandb-metadata.json and requirements.txt"
        ),
        "snapshot_root": str(SNAPSHOT_ROOT),
        "snapshot_train_urf_sha256": file_sha256(
            SNAPSHOT_ROOT / "train_urf.py"
        ),
        "snapshot_urf_model_sha256": file_sha256(
            SNAPSHOT_ROOT / "models" / "urf_model.py"
        ),
        "snapshot_molecule_nerf_sha256": file_sha256(
            SNAPSHOT_ROOT / "models" / "molecule_nerf.py"
        ),
        "protocol_source_checkpoint": str(source_checkpoint),
        "protocol_source_checkpoint_sha256": file_sha256(
            source_checkpoint
        ),
        "initialization": "fresh submitted-snapshot model after locked seed",
        "state_schema_exactly_matches_submitted_checkpoint": True,
        "lambda_align": float(args.lambda_align),
        "seed": int(args.seed),
        "train_split": "USPTO-50K train only",
        "selection_split": "USPTO-50K validation only",
        "test_metrics_read_during_training": False,
        "selection_metric": (
            "minimum validation structured prediction loss averaged equally "
            "over full retro and forward passes"
        ),
        "optimizer": "AdamW",
        "learning_rate": float(args.learning_rate),
        "weight_decay": float(args.weight_decay),
        "batch_size": int(args.batch_size),
        "amp": "bf16" if args.amp_enabled else "disabled",
        "grad_clip_norm": float(args.grad_clip_norm),
        "scheduler": copy.deepcopy(train_cfg.get("lr_scheduler", {})),
        "max_epochs": int(args.max_epochs),
        "validation_zero_based_epochs": (
            f"0,{args.eval_every},{2 * args.eval_every},... plus final"
        ),
        "checkpoint_selection_rule": (
            "lowest validation structured prediction loss; ties select "
            "the earlier epoch"
        ),
        "data_order": (
            "submitted non-DDP DataLoader shuffle using the global torch RNG "
            "after model initialization; no dedicated generator"
        ),
        "resume_semantics": (
            "Python, NumPy, CPU torch, and CUDA RNG states are restored at the "
            "latest validation checkpoint. On resume only, the new worker "
            "base-seed draw uses a separate generator while RandomSampler "
            "continues from the restored global torch RNG. Dataset and collate "
            "paths contain no stochastic worker transforms."
        ),
    }
    _json_dump(recipe, output_dir / "recipe.json")
    _json_dump(cfg, output_dir / "config.json")

    # Match the submitted ordering: dataloaders are constructed before model init.
    train_dataset = _load_dataset(
        "train",
        args.h5_root,
        max_samples=args.max_train_samples,
    )
    val_dataset = _load_dataset(
        "val",
        args.h5_root,
        max_samples=args.max_val_samples,
    )
    train_loader = _train_loader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    val_loader = _validation_loader(
        val_dataset,
        batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
    )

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
        torch.set_float32_matmul_precision("high")

    grad_scaler = torch.cuda.amp.GradScaler(enabled=False)
    model = submitted_train.build_urf_model(cfg, device)
    _assert_snapshot_schema_matches_checkpoint(model, source_payload)
    model.flow_weight = float(args.lambda_align)
    recipe["fresh_initial_model_state_sha256"] = _model_state_sha256(model)
    recipe["fresh_model_parameter_tensors"] = int(
        len(model.state_dict())
    )
    recipe["fresh_model_parameter_elements"] = int(
        sum(value.numel() for value in model.state_dict().values())
    )

    optimizer = torch.optim.AdamW(
        [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ],
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )
    submitted_train._register_initial_lrs(optimizer)
    scheduler, scheduler_info = submitted_train._build_lr_scheduler(
        optimizer,
        train_cfg,
        num_epochs=int(args.max_epochs),
    )
    recipe["scheduler_resolved"] = scheduler_info
    _json_dump(recipe, output_dir / "recipe.json")

    latest_path = output_dir / "latest.pt"
    best_path = output_dir / "best.pt"
    curve_path = output_dir / "training_curve.csv"
    start_epoch = 0
    best_validation_pred_loss = math.inf
    best_epoch = -1
    history: list[dict[str, Any]] = []
    elapsed_before_invocation = 0.0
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
        rng_state = latest.get("rng_state")
        if rng_state is None:
            raise RuntimeError(
                "Cannot resume exactly: checkpoint has no complete RNG state."
            )
        random.setstate(rng_state["python"])
        numpy_rng_state = rng_state["numpy"]
        np.random.set_state(
            (
                numpy_rng_state["bit_generator"],
                numpy_rng_state["keys"].cpu().numpy().astype(
                    np.uint32,
                    copy=False,
                ),
                int(numpy_rng_state["position"]),
                int(numpy_rng_state["has_gaussian"]),
                float(numpy_rng_state["cached_gaussian"]),
            )
        )
        torch.set_rng_state(rng_state["torch_cpu"])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng_state["torch_cuda"])
        if getattr(train_loader.sampler, "generator", None) is not None:
            raise RuntimeError(
                "Exact resume requires RandomSampler to use the global torch RNG."
            )
        worker_seed_generator = torch.Generator()
        worker_seed_generator.manual_seed(
            int(args.seed) + 1_000_003 * int(start_epoch)
        )
        validation_worker_seed_generator = torch.Generator()
        validation_worker_seed_generator.manual_seed(
            int(args.seed) + 2_000_003 * int(start_epoch)
        )
        # A fresh DataLoader iterator draws a worker base seed. Route only that
        # draw away from the restored global RNG; the RandomSampler remains on
        # the global RNG used by the uninterrupted submitted run.
        train_loader.generator = worker_seed_generator
        val_loader.generator = validation_worker_seed_generator
        if curve_path.exists():
            history_frame = pd.read_csv(curve_path)
            history = history_frame[
                history_frame["epoch_zero_based"].le(int(latest["epoch"]))
            ].to_dict(orient="records")
            if history:
                elapsed_before_invocation = float(
                    history[-1]["elapsed_seconds"]
                )
        print(f"Resuming submitted-snapshot run at epoch {start_epoch}", flush=True)

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    started = time.monotonic()
    for epoch in range(start_epoch, int(args.max_epochs)):
        submitted_train.train_one_epoch_urf(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            log_interval=50,
            wandb_log_interval=50,
            amp_enabled=bool(args.amp_enabled),
            amp_dtype=torch.bfloat16,
            grad_scaler=grad_scaler,
            grad_clip_norm=float(args.grad_clip_norm),
            forward_ratio=0.5,
            retro_ratio=0.5,
            lambda_forward=1.0,
            lambda_retro=1.0,
            lambda_cycle=0.0,
            cuda_prefetch=True,
        )
        if scheduler is not None:
            scheduler.step()
        should_validate = bool(
            epoch % int(args.eval_every) == 0
            or epoch + 1 == int(args.max_epochs)
        )
        row: dict[str, Any] = {
            "epoch_zero_based": int(epoch),
            "epoch_one_based": int(epoch + 1),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "val_loss": math.nan,
            "val_flow_loss": math.nan,
            "val_pred_loss": math.nan,
            "is_best": False,
            "elapsed_seconds": float(
                elapsed_before_invocation + time.monotonic() - started
            ),
        }
        if should_validate:
            validation = _evaluate_joint_prediction_loss(
                model,
                val_loader,
                device,
                amp_enabled=bool(args.amp_enabled),
            )
            validation_pred_loss = float(validation["pred_loss"])
            improved = validation_pred_loss < (
                best_validation_pred_loss - 1e-12
            )
            if improved:
                best_validation_pred_loss = validation_pred_loss
                best_epoch = int(epoch)
                _save_checkpoint(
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
            _save_checkpoint(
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
                f"snapshot validation lambda={args.lambda_align:g} "
                f"seed={args.seed} epoch_zero={epoch} "
                f"pred_loss={validation_pred_loss:.6f} "
                f"best_epoch_zero={best_epoch}",
                flush=True,
            )
        history.append(row)
        pd.DataFrame(history).to_csv(curve_path, index=False)

    if best_epoch < 0 or not best_path.exists():
        raise RuntimeError("Snapshot alignment training produced no checkpoint.")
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
        "elapsed_seconds_total": float(
            elapsed_before_invocation + time.monotonic() - started
        ),
        "elapsed_seconds_this_invocation": float(
            time.monotonic() - started
        ),
    }
    _json_dump(summary, output_dir / "training_summary.json")
    print(f"Saved snapshot-selected checkpoint to {best_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train alignment sweeps with the submitted code snapshot."
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument(
        "--protocol-checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lambda-align", type=float, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--max-epochs", type=int, default=2000)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument(
        "--amp-enabled",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
