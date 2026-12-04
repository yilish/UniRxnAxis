from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.rebuttal_444 import protocol
from experiments.rebuttal_444 import run as runner


DEFAULT_CHECKPOINT = Path(
    "experiments/20260313-164030_urf_joint_v1.1_adapter/"
    "flow_nerf_baseline_epoch_1809.pt"
)
DEFAULT_COARSE_GRID = (
    0.0,
    0.25,
    0.5,
    0.75,
    1.0,
    1.25,
    1.5,
    2.0,
    2.5,
    3.0,
    4.0,
    5.0,
    6.0,
    8.0,
    10.0,
    12.0,
    16.0,
    20.0,
    24.0,
    32.0,
    48.0,
    64.0,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_grid(raw: str) -> tuple[float, ...]:
    values = tuple(sorted({float(piece) for piece in raw.split(",") if piece.strip()}))
    if not values:
        raise ValueError("The coefficient grid is empty.")
    if values[0] < 0.0 or not all(math.isfinite(value) for value in values):
        raise ValueError("All coefficients must be finite and non-negative.")
    if 0.0 not in values or 1.0 not in values:
        raise ValueError("The grid must contain c=0 and c=1 for alias checks.")
    return values


def _install_grid(grid: tuple[float, ...]) -> None:
    # run.py imports C_GRID by value, while axis_endpoint reads protocol.C_GRID
    # from its defining module. Update both names for this isolated evaluator.
    protocol.C_GRID = grid
    runner.C_GRID = grid


def _axis_frame(sample_df: pd.DataFrame, grid: tuple[float, ...]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for coefficient in grid:
        variant = runner._axis_variant(coefficient)
        frame = sample_df[sample_df["variant"].eq(variant)].copy()
        if frame.empty:
            raise RuntimeError(f"Missing decoded rows for {variant}.")
        frame["c"] = float(coefficient)
        frames.append(frame)
    axis = pd.concat(frames, ignore_index=True)
    if axis.duplicated(["c", "sample_id"]).any():
        raise RuntimeError("Duplicate coefficient/sample rows detected.")
    return axis.sort_values(["c", "sample_id"]).reset_index(drop=True)


def _curve_with_paired_ci(
    axis: pd.DataFrame,
    grid: tuple[float, ...],
    *,
    seed: int,
    reps: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    ordered_ids: np.ndarray | None = None
    columns: list[np.ndarray] = []
    extra_metrics: dict[float, dict[str, float]] = {}
    for coefficient in grid:
        frame = axis[axis["c"].eq(coefficient)].sort_values("sample_id")
        sample_ids = frame["sample_id"].to_numpy(dtype=np.int64)
        if ordered_ids is None:
            ordered_ids = sample_ids
        elif not np.array_equal(ordered_ids, sample_ids):
            raise RuntimeError(f"Sample alignment differs at c={coefficient:g}.")
        columns.append(frame["official_correct"].to_numpy(dtype=np.float64))
        extra_metrics[coefficient] = {
            "edit_pair_f1": float(frame["edit_pair_f1"].mean()),
            "formed_f1": float(frame["formed_f1"].mean()),
            "broken_f1": float(frame["broken_f1"].mean()),
            "center_atom_f1": float(frame["center_atom_f1"].mean()),
            "invalid_rate": float(frame["invalid_output"].mean()),
        }
    matrix = np.column_stack(columns)
    bootstrap = protocol.bootstrap_mean_matrix(matrix, seed=seed, reps=reps)
    observed = bootstrap.observed_mean
    peak_index = int(np.argmax(observed))
    peak_c = float(grid[peak_index])
    peak_top1 = float(observed[peak_index])
    paired_bootstrap = bootstrap.bootstrap_mean - bootstrap.bootstrap_mean[:, [peak_index]]
    paired_observed = observed - observed[peak_index]
    paired_lower = np.quantile(paired_bootstrap, 0.025, axis=0)
    paired_upper = np.quantile(paired_bootstrap, 0.975, axis=0)

    rows: list[dict[str, object]] = []
    for index, coefficient in enumerate(grid):
        values = matrix[:, index]
        rows.append(
            {
                "c": float(coefficient),
                "n": int(values.shape[0]),
                "correct": int(values.sum()),
                "top1": float(observed[index]),
                "top1_lower95": float(bootstrap.lower95[index]),
                "top1_upper95": float(bootstrap.upper95[index]),
                "delta_vs_observed_peak": float(paired_observed[index]),
                "delta_vs_observed_peak_lower95": float(paired_lower[index]),
                "delta_vs_observed_peak_upper95": float(paired_upper[index]),
                **extra_metrics[coefficient],
            }
        )
    curve = pd.DataFrame(rows)

    post_peak = curve[curve["c"].gt(peak_c)].reset_index(drop=True)
    confirmed_start: float | None = None
    if len(post_peak) >= 3:
        significant_below = post_peak[
            "delta_vs_observed_peak_upper95"
        ].lt(0.0).to_numpy()
        for start in range(len(significant_below) - 2):
            if bool(significant_below[start : start + 3].all()):
                confirmed_start = float(post_peak.iloc[start]["c"])
                break
    summary: dict[str, object] = {
        "observed_peak_c": peak_c,
        "observed_peak_top1": peak_top1,
        "three_point_significant_downturn_start_c": confirmed_start,
        "downturn_definition": (
            "earliest post-peak coefficient starting three consecutive sampled "
            "coefficients whose paired-bootstrap 95% upper bound versus the "
            "observed peak is below zero"
        ),
        "bootstrap_reps": int(reps),
        "bootstrap_seed": int(seed),
        "selection_note": (
            "The dense-grid range and resolution are selected on validation and "
            "frozen before test evaluation. The observed peak is reported "
            "descriptively within each split."
        ),
    }
    return curve, summary


def _plot(curve: pd.DataFrame, summary: dict[str, object], output_dir: Path) -> None:
    x = curve["c"].to_numpy(dtype=float)
    y = curve["top1"].to_numpy(dtype=float)
    lower = curve["top1_lower95"].to_numpy(dtype=float)
    upper = curve["top1_upper95"].to_numpy(dtype=float)
    peak_c = float(summary["observed_peak_c"])
    peak_top1 = float(summary["observed_peak_top1"])

    figure, panels = plt.subplots(
        1,
        2,
        figsize=(10.2, 4.25),
        sharey=True,
        gridspec_kw={"width_ratios": (1.35, 1.0)},
    )
    zoom_mask = x <= 6.0
    for panel, mask, title in (
        (panels[0], zoom_mask, "Peak region"),
        (panels[1], np.ones_like(x, dtype=bool), "Full sweep"),
    ):
        panel.plot(x[mask], y[mask], marker="o", markersize=3.5, linewidth=1.6)
        panel.fill_between(x[mask], lower[mask], upper[mask], alpha=0.18)
        panel.scatter([peak_c], [peak_top1], marker="*", s=120, zorder=4)
        panel.axvline(1.0, color="0.45", linestyle="--", linewidth=1.0)
        panel.set_xlabel("Target-axis coefficient c")
        panel.set_title(title)
        panel.grid(alpha=0.22)
    panels[0].set_xlim(-0.1, 6.1)
    panels[0].set_ylabel("Top-1 exact match")
    figure.suptitle("Direct decoding along S0 + c(z_target - S0)")
    figure.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        figure.savefig(output_dir / f"target_axis_sweep.{suffix}", dpi=220)
    plt.close(figure)


def _write_readme(curve: pd.DataFrame, summary: dict[str, object], output_dir: Path) -> None:
    lines = [
        "# Direct Target-Axis Sweep",
        "",
        "Endpoint: `S0 + c * (z_target - S0)` with the submitted checkpoint and frozen original decoder.",
        "",
        f"Observed peak: `c={float(summary['observed_peak_c']):g}`, top-1 `{float(summary['observed_peak_top1']):.4f}`.",
        "",
        f"Three-point significant downturn begins at: `{summary['three_point_significant_downturn_start_c']}`.",
        "",
        "| c | Top-1 | 95% CI | Correct / N | Delta vs peak (95% CI) | Invalid |",
        "|---:|---:|:---:|---:|:---:|---:|",
    ]
    for row in curve.itertuples(index=False):
        lines.append(
            f"| {row.c:g} | {row.top1:.4f} | "
            f"[{row.top1_lower95:.4f}, {row.top1_upper95:.4f}] | "
            f"{int(row.correct)} / {int(row.n)} | {row.delta_vs_observed_peak:+.4f} "
            f"[{row.delta_vs_observed_peak_lower95:+.4f}, "
            f"{row.delta_vs_observed_peak_upper95:+.4f}] | "
            f"{row.invalid_rate:.4f} |"
        )
    lines.extend(
        [
            "",
            "The downturn rule uses paired sample bootstrap confidence intervals and requires three consecutive post-peak coefficients below the observed peak.",
            "",
        ]
    )
    (output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=Path("data/uspto_50k"))
    parser.add_argument(
        "--grid",
        type=str,
        default=",".join(f"{value:g}" for value in DEFAULT_COARSE_GRID),
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260801)
    args = parser.parse_args()

    grid = _parse_grid(args.grid)
    _install_grid(grid)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.checkpoint.resolve()
    h5_root = args.h5_root.resolve()
    started = time.monotonic()

    device = torch.device(args.device)
    runner._set_seed(args.seed)
    model, _ = runner.load_model(checkpoint, device)
    model.eval()
    dataset = runner._limit_dataset(
        runner.load_h5_dataset(args.split, h5_root),
        args.max_samples,
    )
    sample_df, geometry_df = runner._collect_evaluation(
        model=model,
        dataset=dataset,
        split=args.split,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    axis = _axis_frame(sample_df, grid)
    curve, summary = _curve_with_paired_ci(
        axis,
        grid,
        seed=args.seed,
        reps=args.bootstrap_reps,
    )

    axis.to_csv(output_dir / "sample_metrics.csv.gz", index=False, compression="gzip")
    geometry_df.to_csv(
        output_dir / "geometry_sample_metrics.csv.gz",
        index=False,
        compression="gzip",
    )
    curve.to_csv(output_dir / "axis_curve_ci.csv", index=False)
    summary.update(
        {
            "split": args.split,
            "num_samples": int(len(dataset)),
            "grid": list(grid),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": _sha256(checkpoint),
            "h5_root": str(h5_root),
            "device": str(device),
            "elapsed_seconds": float(time.monotonic() - started),
        }
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _plot(curve, summary, output_dir)
    _write_readme(curve, summary, output_dir)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
