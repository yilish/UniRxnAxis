from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.rebuttal_444.protocol import (
    STATE_ORDER,
    bootstrap_mean_matrix,
)


DEFAULT_RUN_DIR = (
    ROOT
    / "experiments"
    / "rebuttal_444"
    / "results"
    / "20260731_fixed_baseline_decoder_controls"
)
DEFAULT_BASELINE_DIR = (
    ROOT
    / "experiments"
    / "rebuttal_444"
    / "results"
    / "20260731_locked_minimum_pack"
    / "baseline"
    / "test"
)
STATE_LABELS = {
    "no_update": "S0",
    "parallel_only": "Smid",
    "residual_only": "Residual",
    "full": "S1",
    "target_encoder_oracle": "z_target",
}
REGIME_LABELS = {
    "natural": "Natural",
    "A": "Decoder A",
    "B": "Decoder B",
}
REGIME_COLORS = {
    "natural": "#4C566A",
    "A": "#D55E00",
    "B": "#0072B2",
}


def _json_load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _metric_map(summary: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {
        str(row["variant"]): row
        for row in summary["aggregate_metrics"]
    }


def _evaluation_dirs(
    run_dir: Path,
    baseline_dir: Path,
) -> dict[str, Path]:
    return {
        "natural": baseline_dir,
        "A": (
            run_dir
            / "decoder"
            / "regime_A"
            / "lambda_0.1"
            / "seed_42"
            / "test"
        ),
        "B": (
            run_dir
            / "decoder"
            / "regime_B"
            / "lambda_0.1"
            / "seed_42"
            / "test"
        ),
    }


def _decoder_table(
    evaluation_dirs: Mapping[str, Path],
    state_ci: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for regime, directory in evaluation_dirs.items():
        summary = _json_load(directory / "evaluation_summary.json")
        metrics = _metric_map(summary)
        top1_ci = state_ci[
            state_ci["decoder_regime"].eq(regime)
        ].set_index(
            "variant"
        )
        for variant in STATE_ORDER:
            values = metrics[variant]
            interval = top1_ci.loc[variant]
            rows.append(
                {
                    "regime": regime,
                    "variant": variant,
                    "top1": float(values["official_exact_match"]),
                    "top1_lower95": float(interval["lower95"]),
                    "top1_upper95": float(interval["upper95"]),
                    "edit_pair_f1": float(values["edit_pair_f1"]),
                    "formed_f1": float(values["formed_f1"]),
                    "center_atom_f1": float(values["center_atom_f1"]),
                    "invalid_rate": float(values["invalid_rate"]),
                }
            )
    return pd.DataFrame(rows)


def _aligned_correctness(
    path: Path,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    frame = pd.read_csv(path)
    ids: np.ndarray | None = None
    values: dict[str, np.ndarray] = {}
    for variant in STATE_ORDER:
        rows = frame[frame["variant"].eq(variant)].sort_values("sample_id")
        current_ids = rows["sample_id"].to_numpy(dtype=np.int64, copy=True)
        if ids is None:
            ids = current_ids
        elif not np.array_equal(ids, current_ids):
            raise RuntimeError(f"Unaligned sample IDs in {path}/{variant}.")
        values[variant] = rows["official_correct"].to_numpy(
            dtype=np.float64,
            copy=True,
        )
    if ids is None:
        raise RuntimeError(f"No state rows in {path}.")
    return ids, values


def _cross_regime_deltas(
    evaluation_dirs: Mapping[str, Path],
    *,
    reps: int,
    base_seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    ids_by_regime: dict[str, np.ndarray] = {}
    values_by_regime: dict[str, dict[str, np.ndarray]] = {}
    for regime, directory in evaluation_dirs.items():
        ids, values = _aligned_correctness(directory / "sample_metrics.csv.gz")
        ids_by_regime[regime] = ids
        values_by_regime[regime] = values
    baseline_ids = ids_by_regime["natural"]
    rows: list[dict[str, Any]] = []
    seeds: list[dict[str, Any]] = []
    for regime in ("A", "B"):
        if not np.array_equal(baseline_ids, ids_by_regime[regime]):
            raise RuntimeError(f"Cross-regime sample mismatch for Decoder {regime}.")
        matrix = np.column_stack(
            [
                values_by_regime[regime][variant]
                - values_by_regime["natural"][variant]
                for variant in STATE_ORDER
            ]
        )
        seed = int(
            hashlib.sha256(
                f"fixed_decoder_cross\0{base_seed}\0{regime}".encode("ascii")
            ).hexdigest()[:8],
            16,
        )
        bootstrap = bootstrap_mean_matrix(matrix, seed=seed, reps=reps)
        seeds.append(
            {
                "comparison": f"decoder_{regime}_minus_natural",
                "seed": seed,
                "bootstrap_reps": reps,
                "num_samples": int(bootstrap.n),
            }
        )
        for index, variant in enumerate(STATE_ORDER):
            rows.append(
                {
                    "comparison": f"decoder_{regime}_minus_natural",
                    "variant": variant,
                    "n": int(bootstrap.n),
                    "bootstrap_reps": reps,
                    "bootstrap_seed": seed,
                    "mean": float(bootstrap.observed_mean[index]),
                    "lower95": float(bootstrap.lower95[index]),
                    "upper95": float(bootstrap.upper95[index]),
                    "std": float(bootstrap.std[index]),
                }
            )
    return pd.DataFrame(rows), {"base_seed": base_seed, "comparisons": seeds}


def _plot(
    *,
    run_dir: Path,
    decoder: pd.DataFrame,
    axis: pd.DataFrame,
    paired: pd.DataFrame,
    manifold: pd.DataFrame,
) -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "figure.dpi": 160,
            "savefig.bbox": "tight",
        }
    )
    figure, axes = plt.subplots(2, 2, figsize=(11.2, 7.2))

    ax = axes[0, 0]
    x = np.arange(len(STATE_ORDER), dtype=np.float64)
    width = 0.24
    for offset, regime in zip((-width, 0.0, width), REGIME_LABELS):
        rows = decoder[decoder["regime"].eq(regime)].set_index("variant").loc[
            list(STATE_ORDER)
        ]
        y = rows["top1"].to_numpy(dtype=np.float64)
        lower = rows["top1_lower95"].to_numpy(dtype=np.float64)
        upper = rows["top1_upper95"].to_numpy(dtype=np.float64)
        ax.bar(
            x + offset,
            y,
            width=width,
            color=REGIME_COLORS[regime],
            label=REGIME_LABELS[regime],
            yerr=np.vstack((y - lower, upper - y)),
            capsize=2,
            linewidth=0,
        )
    ax.set_xticks(x, [STATE_LABELS[state] for state in STATE_ORDER])
    ax.set_ylim(0.0, 0.72)
    ax.set_ylabel("Retro top-1")
    ax.set_title("a  Decoder-executable state controls", loc="left")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.6)
    ax.set_axisbelow(True)

    ax = axes[0, 1]
    official = axis[axis["metric"].eq("official_correct")]
    for regime in REGIME_LABELS:
        rows = official[official["decoder_regime"].eq(regime)].sort_values("c")
        c = rows["c"].to_numpy(dtype=np.float64)
        mean = rows["mean"].to_numpy(dtype=np.float64)
        lower = rows["lower95"].to_numpy(dtype=np.float64)
        upper = rows["upper95"].to_numpy(dtype=np.float64)
        ax.plot(
            c,
            mean,
            marker="o",
            markersize=3.5,
            linewidth=1.5,
            color=REGIME_COLORS[regime],
            label=REGIME_LABELS[regime],
        )
        ax.fill_between(c, lower, upper, color=REGIME_COLORS[regime], alpha=0.12)
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(0.0, 0.72)
    ax.set_xlabel("Target-axis coefficient c")
    ax.set_ylabel("Retro top-1")
    ax.set_title("b  Direct target-axis traversal", loc="left")
    ax.grid(color="#D8D8D8", linewidth=0.6)
    ax.set_axisbelow(True)

    ax = axes[1, 0]
    candidate_order = ["realized", "parallel", "residual", "target_g"]
    labels = ["Realized", "Parallel", "Residual", "Target g"]
    values = manifold.set_index("candidate").loc[candidate_order]
    colors = ["#4C566A", "#D55E00", "#009E73", "#CC79A7"]
    ax.bar(labels, values["distance_percentile_mean"], color=colors, width=0.66)
    ax.axhline(0.95, color="#555555", linestyle="--", linewidth=1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("Mean train-NN distance percentile")
    ax.set_title("c  Natural-decoder manifold diagnostic", loc="left")
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.6)
    ax.set_axisbelow(True)

    ax = axes[1, 1]
    decoder_indexed = decoder.set_index(["regime", "variant"])
    residual_gap = paired[paired["contrast"].eq("residual_minus_smid")]
    for regime in REGIME_LABELS:
        s1 = float(decoder_indexed.loc[(regime, "full"), "top1"])
        z_target = float(
            decoder_indexed.loc[(regime, "target_encoder_oracle"), "top1"]
        )
        row = residual_gap[residual_gap["decoder_regime"].eq(regime)].iloc[0]
        y = float(row["mean"])
        ax.errorbar(
            z_target / s1,
            y,
            yerr=[[y - float(row["lower95"])], [float(row["upper95"]) - y]],
            fmt="o",
            markersize=6,
            capsize=3,
            color=REGIME_COLORS[regime],
            label=REGIME_LABELS[regime],
        )
    ax.axvline(0.80, color="#555555", linestyle="--", linewidth=1.0)
    ax.axhline(0.0, color="#555555", linewidth=1.0)
    ax.axhline(0.15, color="#888888", linestyle=":", linewidth=1.0)
    ax.set_xlim(0.1, 1.1)
    ax.set_ylim(-0.14, 0.60)
    ax.set_xlabel("ExecRatio = Acc(z_target) / Acc(S1)")
    ax.set_ylabel("Residual top-1 minus Smid top-1")
    ax.set_title("d  Asymmetry versus endpoint executability", loc="left")
    ax.grid(color="#D8D8D8", linewidth=0.6)
    ax.set_axisbelow(True)

    figure.tight_layout()
    for extension in ("svg", "pdf", "png"):
        figure.savefig(
            run_dir / f"fixed_baseline_rebuttal_figure.{extension}",
            dpi=220,
        )
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    evaluation_dirs = _evaluation_dirs(run_dir, args.baseline_dir.resolve())
    state_ci = pd.read_csv(run_dir / "state_top1_test_ci.csv")
    decoder = _decoder_table(evaluation_dirs, state_ci)
    decoder.to_csv(run_dir / "decoder_control_test.csv", index=False)
    cross, seed_manifest = _cross_regime_deltas(
        evaluation_dirs,
        reps=int(args.bootstrap_reps),
        base_seed=int(args.seed),
    )
    cross.to_csv(run_dir / "decoder_pre_post_paired.csv", index=False)
    (run_dir / "cross_regime_bootstrap_seed_manifest.json").write_text(
        json.dumps(seed_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    axis = pd.read_csv(run_dir / "axis_curve_test_ci.csv")
    paired = pd.read_csv(run_dir / "paired_statistics.csv")
    manifold = pd.read_csv(
        run_dir
        / "manifold"
        / "baseline"
        / "test"
        / "manifold_diagnostics.csv"
    )
    _plot(
        run_dir=run_dir,
        decoder=decoder,
        axis=axis,
        paired=paired,
        manifold=manifold,
    )


if __name__ == "__main__":
    main()
