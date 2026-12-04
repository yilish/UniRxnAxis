from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import DEFAULT_CHECKPOINT  # noqa: E402
from experiments.rebuttal_444.protocol import (  # noqa: E402
    C_GRID,
    LOCKED_STATUS,
    file_sha256,
)


RUNNER = ROOT / "experiments" / "rebuttal_444" / "run.py"
FINALIZER = ROOT / "experiments" / "rebuttal_444" / "finalize.py"
ALIGNMENT_TRAINER = (
    ROOT
    / "experiments"
    / "rebuttal_444"
    / "train_alignment_snapshot.py"
)
# See run.py: was the author's conda env path, used only to launch a
# subprocess. UNIRXNAXIS_ALIGNMENT_PYTHON overrides it.
ALIGNMENT_PYTHON = Path(
    os.environ.get("UNIRXNAXIS_ALIGNMENT_PYTHON", sys.executable)
).resolve()
CONFIRMATION_SEEDS = (42, 43, 44)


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
    run_dir.mkdir(parents=True, exist_ok=True)
    command = [str(value) for value in arguments]
    record = {
        "timestamp_unix": time.time(),
        "cwd": str(ROOT),
        "argv": command,
        "command": subprocess.list2cmdline(command),
        "orchestrator": "rebuttal_444_workflow",
    }
    with (run_dir / "commands.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def _lambda_slug(value: float) -> str:
    return f"{float(value):g}".replace(".", "p").replace("-", "m")


def _label(kind: str, lambda_align: float, seed: int) -> str:
    return f"{kind}_lambda_{_lambda_slug(lambda_align)}_seed_{int(seed)}"


def _summary_checkpoint(summary_path: Path) -> Path | None:
    if not summary_path.exists():
        return None
    try:
        summary = _json_load(summary_path)
        if summary.get("status") != "complete":
            return None
        checkpoint = Path(summary["best_checkpoint"]).resolve()
        if not checkpoint.exists():
            return None
        if file_sha256(checkpoint) != str(summary["best_checkpoint_sha256"]):
            return None
        return checkpoint
    except (KeyError, OSError, ValueError, json.JSONDecodeError):
        return None


def _evaluation_complete(
    summary_path: Path,
    *,
    checkpoint: Path,
    split: str,
) -> bool:
    if not summary_path.exists():
        return False
    try:
        summary = _json_load(summary_path)
        return bool(
            str(summary["split"]).lower() == str(split).lower()
            and str(summary["checkpoint_sha256"]) == file_sha256(checkpoint)
            and int(summary["num_samples"]) > 0
            and all(
                (summary_path.parent / name).is_file()
                for name in (
                    "sample_metrics.csv.gz",
                    "geometry_sample_metrics.csv.gz",
                    "aggregate_metrics.csv",
                    "bootstrap_ci.csv",
                )
            )
        )
    except (KeyError, OSError, ValueError, json.JSONDecodeError):
        return False


def _manifold_reference_complete(
    reference_path: Path,
    *,
    checkpoint: Path,
) -> bool:
    summary_path = reference_path.parent / "reference_summary.json"
    if not reference_path.is_file() or not summary_path.is_file():
        return False
    try:
        summary = _json_load(summary_path)
        return bool(
            str(summary["split"]).lower() == "train"
            and str(summary["checkpoint_sha256"])
            == file_sha256(checkpoint)
            and str(summary["reference_sha256"])
            == file_sha256(reference_path)
            and int(summary["num_samples"]) > 0
        )
    except (KeyError, OSError, ValueError, json.JSONDecodeError):
        return False


def _manifold_evaluation_complete(
    output_dir: Path,
    *,
    checkpoint: Path,
    reference: Path,
    split: str,
) -> bool:
    summary_path = output_dir / "manifold_summary.json"
    diagnostics = output_dir / "manifold_diagnostics.csv"
    sample_metrics = output_dir / "manifold_sample_metrics.csv.gz"
    if not all(
        path.is_file()
        for path in (summary_path, diagnostics, sample_metrics)
    ):
        return False
    try:
        summary = _json_load(summary_path)
        return bool(
            str(summary["split"]).lower() == str(split).lower()
            and str(summary["checkpoint_sha256"])
            == file_sha256(checkpoint)
            and str(summary["reference_sha256"])
            == file_sha256(reference)
            and int(summary["num_samples"]) > 0
            and int(summary["candidate_count"]) == 4 + len(C_GRID)
        )
    except (KeyError, OSError, ValueError, json.JSONDecodeError):
        return False


class Workflow:
    def __init__(
        self,
        *,
        run_dir: Path,
        dry_run: bool,
        wait_for_pid: int,
    ) -> None:
        self.run_dir = run_dir.resolve()
        self.dry_run = bool(dry_run)
        self.wait_for_pid = int(wait_for_pid)
        self.baseline_checkpoint = DEFAULT_CHECKPOINT.resolve()
        self.natural: dict[tuple[float, int], dict[str, Path]] = {}
        self.decoders: dict[tuple[str, float, int], dict[str, Path]] = {}

    def _lock_matches_input(
        self,
        *,
        lock_path: Path,
        input_path: Path,
        input_field: str,
    ) -> bool:
        if not lock_path.exists() or not input_path.exists():
            return False
        try:
            lock = _json_load(lock_path)
            return bool(
                lock.get("status") == LOCKED_STATUS
                and Path(lock[input_field]).resolve()
                == input_path.resolve()
                and str(lock[f"{input_field}_sha256"])
                == file_sha256(input_path)
            )
        except (KeyError, OSError, ValueError, json.JSONDecodeError):
            return False

    def _new_test_artifacts_exist(self) -> bool:
        for root_name in ("alignment", "decoder"):
            root = self.run_dir / root_name
            if root.exists() and any(
                path.is_file()
                for path in root.glob("**/test/*")
            ):
                return True
        return False

    def _assert_lock_can_be_replaced(self, lock_path: Path) -> None:
        if lock_path.exists() and self._new_test_artifacts_exist():
            raise RuntimeError(
                "Refusing to replace a validation lock after new test "
                f"artifacts exist: {lock_path}"
            )

    def _run(
        self,
        arguments: Sequence[str | Path],
        *,
        log_path: Path,
    ) -> None:
        command = [str(value) for value in arguments]
        print(subprocess.list2cmdline(command), flush=True)
        if self.dry_run:
            return
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(
                f"\n# workflow launch unix={time.time():.6f}\n"
                f"# {subprocess.list2cmdline(command)}\n"
            )
            handle.flush()
            result = subprocess.run(
                command,
                cwd=ROOT,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if result.returncode != 0:
            raise RuntimeError(
                f"Command failed with exit={result.returncode}; see {log_path}"
            )

    def _runner_command(self, command: str) -> list[str]:
        return [
            sys.executable,
            str(RUNNER),
            command,
            "--run-dir",
            str(self.run_dir),
        ]

    def wait_for_existing_alignment(self) -> None:
        if self.wait_for_pid <= 0 or self.dry_run:
            return
        print(
            f"Waiting for existing alignment process pid={self.wait_for_pid}.",
            flush=True,
        )
        while True:
            try:
                os.kill(self.wait_for_pid, 0)
            except ProcessLookupError:
                break
            except PermissionError:
                pass
            time.sleep(60)
        print("Existing alignment process exited; resuming workflow.", flush=True)
        self.wait_for_pid = 0

    def ensure_alignment(self, lambda_align: float, seed: int) -> Path:
        key = (float(lambda_align), int(seed))
        if key == (0.1, 42):
            checkpoint = self.baseline_checkpoint
            val_dir = self.run_dir / "baseline" / "val"
            self.natural[key] = {
                "checkpoint": checkpoint,
                "validation_summary": val_dir / "evaluation_summary.json",
            }
            return checkpoint

        root = (
            self.run_dir
            / "alignment"
            / f"lambda_{float(lambda_align):g}"
            / f"seed_{int(seed)}"
        )
        train_dir = root / "train"
        summary_path = train_dir / "training_summary.json"
        checkpoint = _summary_checkpoint(summary_path)
        if checkpoint is None:
            self._run(
                [
                    ALIGNMENT_PYTHON,
                    ALIGNMENT_TRAINER,
                    "--run-dir",
                    self.run_dir,
                    "--output-dir",
                    train_dir,
                    "--lambda-align",
                    f"{float(lambda_align):g}",
                    "--seed",
                    str(int(seed)),
                    "--max-epochs",
                    "2000",
                    "--eval-every",
                    "10",
                    "--batch-size",
                    "256",
                    "--eval-batch-size",
                    "128",
                    "--num-workers",
                    "16",
                    "--amp-enabled",
                    "--resume",
                ],
                log_path=root / "train.log",
            )
            if not self.dry_run:
                checkpoint = _summary_checkpoint(summary_path)
                if checkpoint is None:
                    raise RuntimeError(
                        f"Alignment summary/checkpoint is incomplete: {train_dir}"
                    )
        if checkpoint is None:
            checkpoint = train_dir / "best.pt"
        latest = train_dir / "latest.pt"
        if not self.dry_run and latest.exists():
            latest.unlink()

        val_dir = root / "val"
        val_summary = val_dir / "evaluation_summary.json"
        if not _evaluation_complete(
            val_summary,
            checkpoint=checkpoint,
            split="val",
        ):
            self._run(
                [
                    *self._runner_command("evaluate"),
                    "--split",
                    "val",
                    "--checkpoint",
                    checkpoint,
                    "--output-dir",
                    val_dir,
                    "--label",
                    _label("natural", lambda_align, seed),
                    "--batch-size",
                    "128",
                    "--num-workers",
                    "4",
                    "--bootstrap-reps",
                    "1000",
                    "--seed",
                    str(int(seed)),
                ],
                log_path=root / "val.log",
            )
        self.natural[key] = {
            "checkpoint": checkpoint,
            "training_summary": summary_path,
            "validation_summary": val_summary,
        }
        return checkpoint

    def _baseline_validation_ready(self) -> None:
        path = self.run_dir / "baseline" / "val" / "evaluation_summary.json"
        if not _evaluation_complete(
            path,
            checkpoint=self.baseline_checkpoint,
            split="val",
        ):
            raise RuntimeError("Baseline validation parity artifact is missing.")
        self.ensure_alignment(0.1, 42)

    def coarse_alignment_and_lock(self) -> float:
        self._baseline_validation_ready()
        for lambda_align in (0.03, 0.30, 1.00):
            self.ensure_alignment(lambda_align, 42)
        if self.dry_run:
            self.ensure_alignment(3.0, 42)
            return 0.30
        one_summary = _json_load(
            self.natural[(1.0, 42)]["validation_summary"]
        )
        metrics = {
            str(row["variant"]): row
            for row in one_summary["aggregate_metrics"]
        }
        s1 = float(metrics["full"]["official_exact_match"])
        z_target = float(
            metrics["target_encoder_oracle"]["official_exact_match"]
        )
        if s1 <= 0.0:
            raise RuntimeError("lambda=1 validation S1 accuracy is zero.")
        if z_target / s1 < 0.50:
            self.ensure_alignment(3.0, 42)

        coarse_keys = sorted(
            [
                key
                for key in self.natural
                if key[1] == 42
                and key[0] in {0.03, 0.10, 0.30, 1.00, 3.00}
            ]
        )
        inputs = [
            {
                "summary": str(self.natural[key]["validation_summary"]),
                "checkpoint": str(self.natural[key]["checkpoint"]),
                "lambda_align": key[0],
                "seed": key[1],
            }
            for key in coarse_keys
        ]
        input_path = self.run_dir / "lambda_validation_inputs.json"
        if not self.dry_run:
            _json_dump(inputs, input_path)
        lock_path = self.run_dir / "lambda_star_lock.json"
        if self._lock_matches_input(
            lock_path=lock_path,
            input_path=input_path,
            input_field="selection_input",
        ):
            return float(_json_load(lock_path)["lambda_star"])
        self._assert_lock_can_be_replaced(lock_path)
        self._run(
            [
                *self._runner_command("lock-lambda"),
                "--validation-inputs",
                input_path,
                "--seed",
                "42",
            ],
            log_path=self.run_dir / "lambda_lock.log",
        )
        lock = _json_load(lock_path)
        if lock.get("status") != LOCKED_STATUS:
            raise RuntimeError("lambda_star lock is invalid.")
        return float(lock["lambda_star"])

    def ensure_decoder(
        self,
        regime: str,
        lambda_align: float,
        seed: int,
    ) -> Path:
        regime = str(regime).upper()
        source = self.ensure_alignment(lambda_align, seed)
        key = (regime, float(lambda_align), int(seed))
        root = (
            self.run_dir
            / "decoder"
            / f"regime_{regime}"
            / f"lambda_{float(lambda_align):g}"
            / f"seed_{int(seed)}"
        )
        train_dir = root / "train"
        training_summary = train_dir / "training_summary.json"
        checkpoint = _summary_checkpoint(training_summary)
        if checkpoint is None:
            self._run(
                [
                    *self._runner_command("train-decoder"),
                    "--checkpoint",
                    source,
                    "--output-dir",
                    train_dir,
                    "--regime",
                    regime,
                    "--seed",
                    str(int(seed)),
                    "--learning-rate",
                    "0.0001",
                    "--weight-decay",
                    "0.0001",
                    "--batch-size",
                    "64",
                    "--eval-batch-size",
                    "128",
                    "--num-workers",
                    "4",
                    "--max-epochs",
                    "5",
                    "--min-epochs",
                    "2",
                    "--patience",
                    "2",
                    "--min-delta",
                    "0.00001",
                ],
                log_path=root / "train.log",
            )
            if not self.dry_run:
                checkpoint = _summary_checkpoint(training_summary)
                if checkpoint is None:
                    raise RuntimeError(
                        f"Decoder summary/checkpoint is incomplete: {train_dir}"
                    )
        if checkpoint is None:
            checkpoint = train_dir / "best.pt"

        val_dir = root / "val"
        val_summary = val_dir / "evaluation_summary.json"
        if not _evaluation_complete(
            val_summary,
            checkpoint=checkpoint,
            split="val",
        ):
            self._run(
                [
                    *self._runner_command("evaluate"),
                    "--split",
                    "val",
                    "--checkpoint",
                    checkpoint,
                    "--output-dir",
                    val_dir,
                    "--label",
                    _label(f"decoder_{regime}", lambda_align, seed),
                    "--batch-size",
                    "128",
                    "--num-workers",
                    "4",
                    "--bootstrap-reps",
                    "1000",
                    "--seed",
                    str(int(seed)),
                ],
                log_path=root / "val.log",
            )
        self.decoders[key] = {
            "checkpoint": checkpoint,
            "training_summary": training_summary,
            "validation_summary": val_summary,
            "natural_validation_summary": self.natural[
                (float(lambda_align), int(seed))
            ]["validation_summary"],
        }
        return checkpoint

    def _decoder_lock_inputs(
        self,
        *,
        lambda_star: float,
        include_all_b_seeds: bool,
    ) -> list[dict[str, Any]]:
        required_lambdas = sorted({0.10, float(lambda_star)})
        inputs: list[dict[str, Any]] = []
        for lambda_align in required_lambdas:
            for regime in ("A", "B"):
                key = (regime, lambda_align, 42)
                record = self.decoders[key]
                inputs.append(
                    {
                        "label": _label(
                            f"decoder_{regime}",
                            lambda_align,
                            42,
                        ),
                        "regime": regime,
                        "seed": 42,
                        "lambda_align": lambda_align,
                        "natural_validation_summary": str(
                            record["natural_validation_summary"]
                        ),
                        "adapted_validation_summary": str(
                            record["validation_summary"]
                        ),
                        "training_summary": str(
                            record["training_summary"]
                        ),
                    }
                )
            if include_all_b_seeds:
                for seed in (43, 44):
                    record = self.decoders[("B", lambda_align, seed)]
                    inputs.append(
                        {
                            "label": _label(
                                "decoder_B",
                                lambda_align,
                                seed,
                            ),
                            "regime": "B",
                            "seed": seed,
                            "lambda_align": lambda_align,
                            "natural_validation_summary": str(
                                record["natural_validation_summary"]
                            ),
                            "adapted_validation_summary": str(
                                record["validation_summary"]
                            ),
                            "training_summary": str(
                                record["training_summary"]
                            ),
                        }
                    )
        return inputs

    def lock_seed42_decoders(self, lambda_star: float) -> None:
        for lambda_align in sorted({0.10, float(lambda_star)}):
            self.ensure_decoder("A", lambda_align, 42)
            self.ensure_decoder("B", lambda_align, 42)
        lock_path = self.run_dir / "decoder_checkpoint_lock.json"
        final_input_path = self.run_dir / "decoder_validation_inputs.json"
        if self._lock_matches_input(
            lock_path=lock_path,
            input_path=final_input_path,
            input_field="validation_inputs",
        ):
            return
        inputs = self._decoder_lock_inputs(
            lambda_star=lambda_star,
            include_all_b_seeds=False,
        )
        input_path = self.run_dir / "decoder_validation_inputs_seed42.json"
        if not self.dry_run:
            _json_dump(inputs, input_path)
        if self._lock_matches_input(
            lock_path=lock_path,
            input_path=input_path,
            input_field="validation_inputs",
        ):
            if not self.dry_run:
                shutil.copy2(
                    lock_path,
                    self.run_dir / "decoder_checkpoint_lock_seed42.json",
                )
            return
        self._assert_lock_can_be_replaced(lock_path)
        self._run(
            [
                *self._runner_command("lock-decoders"),
                "--validation-inputs",
                input_path,
                "--seed",
                "42",
            ],
            log_path=self.run_dir / "decoder_lock_seed42.log",
        )
        if not self.dry_run:
            shutil.copy2(
                self.run_dir / "decoder_checkpoint_lock.json",
                self.run_dir / "decoder_checkpoint_lock_seed42.json",
            )

    def smoke_new_paths(self) -> None:
        smoke_root = self.run_dir / "smoke" / "new_paths"
        marker = smoke_root / "smoke_summary.json"
        if marker.exists() and not self.dry_run:
            summary = _json_load(marker)
            if summary.get("status") == "PASS":
                return

        baseline_eval_dir = smoke_root / "baseline_val"
        baseline_eval = baseline_eval_dir / "evaluation_summary.json"
        if not _evaluation_complete(
            baseline_eval,
            checkpoint=self.baseline_checkpoint,
            split="val",
        ):
            self._run(
                [
                    *self._runner_command("evaluate"),
                    "--split",
                    "val",
                    "--checkpoint",
                    self.baseline_checkpoint,
                    "--output-dir",
                    baseline_eval_dir,
                    "--label",
                    "smoke_baseline_val",
                    "--device",
                    "cpu",
                    "--max-samples",
                    "8",
                    "--batch-size",
                    "4",
                    "--num-workers",
                    "0",
                    "--bootstrap-reps",
                    "100",
                ],
                log_path=smoke_root / "baseline_val.log",
            )

        decoder_records: list[dict[str, Any]] = []
        for regime in ("A", "B"):
            root = smoke_root / f"decoder_{regime}"
            train_dir = root / "train"
            training_summary = train_dir / "training_summary.json"
            self._run(
                [
                    *self._runner_command("train-decoder"),
                    "--checkpoint",
                    self.baseline_checkpoint,
                    "--output-dir",
                    train_dir,
                    "--regime",
                    regime,
                    "--device",
                    "cpu",
                    "--seed",
                    "42",
                    "--batch-size",
                    "8",
                    "--eval-batch-size",
                    "8",
                    "--num-workers",
                    "0",
                    "--max-epochs",
                    "1",
                    "--min-epochs",
                    "1",
                    "--patience",
                    "1",
                    "--max-train-samples",
                    "64",
                    "--max-val-samples",
                    "32",
                ],
                log_path=root / "train.log",
            )
            checkpoint = (
                train_dir / "best.pt"
                if self.dry_run
                else _summary_checkpoint(training_summary)
            )
            if checkpoint is None:
                raise RuntimeError(
                    f"Decoder {regime} smoke training did not complete."
                )
            eval_dir = root / "val"
            self._run(
                [
                    *self._runner_command("evaluate"),
                    "--split",
                    "val",
                    "--checkpoint",
                    checkpoint,
                    "--output-dir",
                    eval_dir,
                    "--label",
                    f"smoke_decoder_{regime}",
                    "--device",
                    "cpu",
                    "--max-samples",
                    "8",
                    "--batch-size",
                    "4",
                    "--num-workers",
                    "0",
                    "--bootstrap-reps",
                    "100",
                ],
                log_path=root / "val.log",
            )
            decoder_records.append(
                {
                    "regime": regime,
                    "training_summary": str(training_summary),
                    "evaluation_summary": str(
                        eval_dir / "evaluation_summary.json"
                    ),
                    "checkpoint_deleted_after_smoke": True,
                }
            )
            if not self.dry_run and checkpoint.exists():
                checkpoint.unlink()

        reference_dir = smoke_root / "manifold" / "train_reference"
        reference = reference_dir / "train_reference.npz"
        self._run(
            [
                *self._runner_command("manifold-reference"),
                "--checkpoint",
                self.baseline_checkpoint,
                "--output-dir",
                reference_dir,
                "--device",
                "cpu",
                "--max-samples",
                "32",
                "--batch-size",
                "8",
                "--num-workers",
                "0",
                "--search-chunk-size",
                "8",
            ],
            log_path=smoke_root / "manifold" / "reference.log",
        )
        manifold_dir = smoke_root / "manifold" / "val"
        self._run(
            [
                *self._runner_command("manifold-evaluate"),
                "--split",
                "val",
                "--checkpoint",
                self.baseline_checkpoint,
                "--reference",
                reference,
                "--sample-metrics",
                baseline_eval_dir / "sample_metrics.csv.gz",
                "--output-dir",
                manifold_dir,
                "--label",
                "smoke_manifold",
                "--device",
                "cpu",
                "--max-samples",
                "8",
                "--batch-size",
                "4",
                "--num-workers",
                "0",
                "--search-chunk-size",
                "8",
            ],
            log_path=smoke_root / "manifold" / "val.log",
        )
        if not self.dry_run:
            _json_dump(
                {
                    "status": "PASS",
                    "decoder_paths": decoder_records,
                    "manifold_reference_summary": str(
                        reference_dir / "reference_summary.json"
                    ),
                    "manifold_evaluation_summary": str(
                        manifold_dir / "manifold_summary.json"
                    ),
                    "completed_at_unix": time.time(),
                },
                marker,
            )

    def confirmation_and_final_decoder_lock(
        self,
        lambda_star: float,
    ) -> None:
        for lambda_align in sorted({0.10, float(lambda_star)}):
            for seed in (43, 44):
                self.ensure_alignment(lambda_align, seed)
                self.ensure_decoder("B", lambda_align, seed)
        inputs = self._decoder_lock_inputs(
            lambda_star=lambda_star,
            include_all_b_seeds=True,
        )
        input_path = self.run_dir / "decoder_validation_inputs.json"
        if not self.dry_run:
            _json_dump(inputs, input_path)
        lock_path = self.run_dir / "decoder_checkpoint_lock.json"
        if self._lock_matches_input(
            lock_path=lock_path,
            input_path=input_path,
            input_field="validation_inputs",
        ):
            return
        self._assert_lock_can_be_replaced(lock_path)
        self._run(
            [
                *self._runner_command("lock-decoders"),
                "--validation-inputs",
                input_path,
                "--seed",
                "42",
            ],
            log_path=self.run_dir / "decoder_lock.log",
        )

    def _ensure_test_evaluation(
        self,
        *,
        checkpoint: Path,
        output_dir: Path,
        label: str,
        seed: int,
    ) -> Path:
        summary = output_dir / "evaluation_summary.json"
        if not _evaluation_complete(
            summary,
            checkpoint=checkpoint,
            split="test",
        ):
            self._run(
                [
                    *self._runner_command("evaluate"),
                    "--split",
                    "test",
                    "--checkpoint",
                    checkpoint,
                    "--output-dir",
                    output_dir,
                    "--label",
                    label,
                    "--batch-size",
                    "128",
                    "--num-workers",
                    "4",
                    "--bootstrap-reps",
                    "1000",
                    "--seed",
                    str(int(seed)),
                ],
                log_path=output_dir.parent / "test.log",
            )
        return summary

    def locked_test_stage(self) -> list[dict[str, Any]]:
        baseline_test = (
            self.run_dir / "baseline" / "test" / "evaluation_summary.json"
        )
        if not _evaluation_complete(
            baseline_test,
            checkpoint=self.baseline_checkpoint,
            split="test",
        ):
            raise RuntimeError("Baseline test parity artifact is missing.")
        self.natural[(0.1, 42)]["test_summary"] = baseline_test

        for (lambda_align, seed), record in sorted(self.natural.items()):
            if (lambda_align, seed) == (0.1, 42):
                continue
            root = (
                self.run_dir
                / "alignment"
                / f"lambda_{lambda_align:g}"
                / f"seed_{seed}"
            )
            record["test_summary"] = self._ensure_test_evaluation(
                checkpoint=record["checkpoint"],
                output_dir=root / "test",
                label=_label("natural", lambda_align, seed),
                seed=seed,
            )

        decoder_inventory: list[dict[str, Any]] = []
        for (regime, lambda_align, seed), record in sorted(
            self.decoders.items()
        ):
            root = (
                self.run_dir
                / "decoder"
                / f"regime_{regime}"
                / f"lambda_{lambda_align:g}"
                / f"seed_{seed}"
            )
            record["test_summary"] = self._ensure_test_evaluation(
                checkpoint=record["checkpoint"],
                output_dir=root / "test",
                label=_label(f"decoder_{regime}", lambda_align, seed),
                seed=seed,
            )
            natural = self.natural[(lambda_align, seed)]
            decoder_inventory.append(
                {
                    "label": _label(
                        f"decoder_{regime}",
                        lambda_align,
                        seed,
                    ),
                    "regime": regime,
                    "seed": seed,
                    "lambda_align": lambda_align,
                    "training_summary": str(record["training_summary"]),
                    "natural_validation_summary": str(
                        natural["validation_summary"]
                    ),
                    "adapted_validation_summary": str(
                        record["validation_summary"]
                    ),
                    "natural_test_summary": str(natural["test_summary"]),
                    "adapted_test_summary": str(record["test_summary"]),
                }
            )
        return decoder_inventory

    def paired_statistics(
        self,
        decoder_inventory: Sequence[Mapping[str, Any]],
    ) -> None:
        inputs: list[dict[str, Any]] = []
        for (lambda_align, seed), record in sorted(self.natural.items()):
            inputs.append(
                {
                    "label": _label("natural", lambda_align, seed),
                    "seed": seed,
                    "lambda_align": lambda_align,
                    "decoder_regime": "natural",
                    "sample_metrics": str(
                        Path(record["test_summary"]).parent
                        / "sample_metrics.csv.gz"
                    ),
                }
            )
        for specification in decoder_inventory:
            inputs.append(
                {
                    "label": specification["label"],
                    "seed": specification["seed"],
                    "lambda_align": specification["lambda_align"],
                    "decoder_regime": specification["regime"],
                    "sample_metrics": str(
                        Path(specification["adapted_test_summary"]).parent
                        / "sample_metrics.csv.gz"
                    ),
                }
            )
        path = self.run_dir / "paired_test_inputs.json"
        if not self.dry_run:
            _json_dump(inputs, path)
        self._run(
            [
                *self._runner_command("paired-statistics"),
                "--test-inputs",
                path,
                "--bootstrap-reps",
                "10000",
                "--seed",
                "42",
                "--require-decoder-lock",
            ],
            log_path=self.run_dir / "paired_statistics.log",
        )

    def manifold_stage(self) -> list[dict[str, Any]]:
        inventory: list[dict[str, Any]] = []
        for (lambda_align, seed), record in sorted(self.natural.items()):
            root = (
                self.run_dir
                / "manifold"
                / f"lambda_{lambda_align:g}"
                / f"seed_{seed}"
            )
            reference_dir = root / "train_reference"
            reference = reference_dir / "train_reference.npz"
            if not _manifold_reference_complete(
                reference,
                checkpoint=record["checkpoint"],
            ):
                self._run(
                    [
                        *self._runner_command("manifold-reference"),
                        "--checkpoint",
                        record["checkpoint"],
                        "--output-dir",
                        reference_dir,
                        "--batch-size",
                        "128",
                        "--num-workers",
                        "4",
                        "--search-chunk-size",
                        "128",
                    ],
                    log_path=root / "train_reference.log",
                )
            for split in ("val", "test"):
                output_dir = root / split
                diagnostics = output_dir / "manifold_diagnostics.csv"
                if not _manifold_evaluation_complete(
                    output_dir,
                    checkpoint=record["checkpoint"],
                    reference=reference,
                    split=split,
                ):
                    self._run(
                        [
                            *self._runner_command("manifold-evaluate"),
                            "--split",
                            split,
                            "--checkpoint",
                            record["checkpoint"],
                            "--reference",
                            reference,
                            "--sample-metrics",
                            Path(
                                record[
                                    (
                                        "validation_summary"
                                        if split == "val"
                                        else "test_summary"
                                    )
                                ]
                            ).parent
                            / "sample_metrics.csv.gz",
                            "--output-dir",
                            output_dir,
                            "--label",
                            _label("natural", lambda_align, seed),
                            "--batch-size",
                            "128",
                            "--num-workers",
                            "4",
                            "--search-chunk-size",
                            "128",
                        ],
                        log_path=root / f"{split}_manifold.log",
                    )
                inventory.append(
                    {
                        "label": _label(
                            "natural",
                            lambda_align,
                            seed,
                        ),
                        "seed": seed,
                        "lambda_align": lambda_align,
                        "decoder_regime": "natural",
                        "split": split,
                        "diagnostics": str(diagnostics),
                    }
                )
        return inventory

    def final_inventory(
        self,
        *,
        decoder_inventory: Sequence[Mapping[str, Any]],
        manifold_inventory: Sequence[Mapping[str, Any]],
    ) -> Path:
        natural_inventory = [
            {
                "label": _label("natural", lambda_align, seed),
                "seed": seed,
                "lambda_align": lambda_align,
                "validation_summary": str(record["validation_summary"]),
                "test_summary": str(record["test_summary"]),
            }
            for (lambda_align, seed), record in sorted(self.natural.items())
        ]
        payload = {
            "natural_evaluations": natural_inventory,
            "decoder_evaluations": list(decoder_inventory),
            "manifold_evaluations": list(manifold_inventory),
            "paired_statistics": str(
                self.run_dir / "paired_statistics.csv"
            ),
        }
        path = self.run_dir / "finalization_inputs.json"
        if not self.dry_run:
            _json_dump(payload, path)
        return path

    def execute(self) -> None:
        _record_command(self.run_dir, sys.argv)
        self.wait_for_existing_alignment()
        lambda_star = self.coarse_alignment_and_lock()
        self.smoke_new_paths()
        self.lock_seed42_decoders(lambda_star)
        self.confirmation_and_final_decoder_lock(lambda_star)
        decoder_inventory = self.locked_test_stage()
        self.paired_statistics(decoder_inventory)
        manifold_inventory = self.manifold_stage()
        inventory_path = self.final_inventory(
            decoder_inventory=decoder_inventory,
            manifold_inventory=manifold_inventory,
        )
        test_command = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            ROOT / "experiments" / "rebuttal_444" / "test_protocol.py",
            ROOT / "experiments" / "rebuttal_444" / "test_finalize.py",
        ]
        _record_command(self.run_dir, test_command)
        self._run(
            test_command,
            log_path=self.run_dir / "final_protocol_tests.log",
        )
        self._run(
            [
                sys.executable,
                FINALIZER,
                "--run-dir",
                self.run_dir,
                "--inventory",
                inventory_path,
            ],
            log_path=self.run_dir / "finalize.log",
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resumable end-to-end runner for the locked 4/4/4 pack."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--wait-for-pid", type=int, default=0)
    parser.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    Workflow(
        run_dir=args.run_dir,
        dry_run=args.dry_run,
        wait_for_pid=args.wait_for_pid,
    ).execute()


if __name__ == "__main__":
    main()
