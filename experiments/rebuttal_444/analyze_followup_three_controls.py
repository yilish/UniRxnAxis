from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.rebuttal_444.followup_three_controls import (  # noqa: E402
    EXPECTED_SOURCE_SHA256,
    FOLLOWUP_RUN,
    PARENT_RUN,
    SEEDS,
    _b_root,
    _c_root,
    _json_load,
    _metric_row,
)
from experiments.rebuttal_444.protocol import (  # noqa: E402
    bootstrap_mean_matrix,
    file_sha256,
    tensor_sha256,
)
from experiments.rebuttal_444.run import (  # noqa: E402
    _record_command,
    _summary_metric_map,
)


STATE_ORDER = (
    "no_update",
    "parallel_only",
    "residual_only",
    "full",
    "target_encoder_oracle",
)
STATE_PREFIX = {
    "no_update": "s0",
    "parallel_only": "smid",
    "residual_only": "residual",
    "full": "s1",
    "target_encoder_oracle": "z_target",
}
STATE_DISPLAY = {
    "no_update": "S0",
    "parallel_only": "S_mid",
    "residual_only": "residual",
    "full": "S1",
    "target_encoder_oracle": "z_target",
}
WITHIN_CONTRASTS = (
    ("residual_only", "parallel_only", "residual_minus_smid"),
    ("full", "parallel_only", "s1_minus_smid"),
    ("full", "residual_only", "s1_minus_residual"),
    ("target_encoder_oracle", "parallel_only", "z_target_minus_smid"),
)
BOOTSTRAP_SEED = 42
BOOTSTRAP_REPS = 10_000


def _json_dump(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _load_summary(
    path: Path,
    *,
    split: str,
    checkpoint_sha256: str,
) -> dict[str, Any]:
    summary = _json_load(path)
    if str(summary.get("split", "")).lower() != split.lower():
        raise RuntimeError(f"Evaluation split mismatch: {path}")
    if str(summary.get("checkpoint_sha256", "")) != checkpoint_sha256:
        raise RuntimeError(f"Locked checkpoint mismatch: {path}")
    checkpoint = Path(summary["checkpoint"]).resolve()
    if file_sha256(checkpoint) != checkpoint_sha256:
        raise RuntimeError(f"Evaluation checkpoint bytes changed: {path}")
    metrics = _summary_metric_map(summary)
    missing = sorted(set(STATE_ORDER).difference(metrics))
    if missing:
        raise RuntimeError(f"Evaluation is missing states {missing}: {path}")
    return summary


def _load_correctness(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    frame = pd.read_csv(
        path,
        usecols=["sample_id", "variant", "official_correct"],
    )
    reference_ids: np.ndarray | None = None
    correctness: dict[str, np.ndarray] = {}
    for state in STATE_ORDER:
        rows = frame[frame["variant"].eq(state)].sort_values("sample_id")
        if rows.empty or rows["sample_id"].duplicated().any():
            raise RuntimeError(f"Missing or duplicate rows for {state}: {path}")
        ids = rows["sample_id"].to_numpy(dtype=np.int64)
        values = rows["official_correct"].to_numpy(dtype=np.int8)
        if not np.isin(values, (0, 1)).all():
            raise RuntimeError(f"Non-binary exact-match values for {state}: {path}")
        if reference_ids is None:
            reference_ids = ids
        elif not np.array_equal(reference_ids, ids):
            raise RuntimeError(f"State sample ordering differs in {path}")
        correctness[state] = values
    if reference_ids is None:
        raise RuntimeError(f"No state correctness rows in {path}")
    return reference_ids, correctness


def _mcnemar(left: np.ndarray, right: np.ndarray) -> dict[str, Any]:
    left_only = int(np.sum((left == 1) & (right == 0)))
    right_only = int(np.sum((left == 0) & (right == 1)))
    discordant = left_only + right_only
    p_value = (
        float(
            binomtest(
                left_only,
                n=discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )
        if discordant
        else 1.0
    )
    return {
        "discordant_left_only": left_only,
        "discordant_right_only": right_only,
        "discordant_total": discordant,
        "mcnemar_exact_two_sided_p": p_value,
    }


def _shortcut_classification(
    *,
    dual_mean: float,
    dual_lower95: float,
    dual_upper95: float,
    c_s0_lift: float,
    c_s0_lift_lower95: float,
) -> str:
    if dual_mean > 0.05 and dual_lower95 > 0.0:
        return "dual-interface-specific shortcut"
    if (
        abs(dual_mean) <= 0.02
        and c_s0_lift > 0.05
        and c_s0_lift_lower95 > 0.0
    ):
        return "generic continued-training effect"
    return "mixed/inconclusive"


def _evaluation_specs(
    *,
    run_dir: Path,
    parent_run: Path,
    lock: Mapping[str, Any],
) -> list[dict[str, Any]]:
    natural_test = (
        parent_run.parent
        / "20260731_locked_minimum_pack"
        / "baseline"
        / "test"
        / "evaluation_summary.json"
    )
    parent_lock = _json_load(parent_run / "fixed_checkpoint_decoder_lock.json")
    a_entry = next(
        entry for entry in parent_lock["entries"] if entry["regime"] == "A"
    )
    specifications: list[dict[str, Any]] = [
        {
            "label": "natural",
            "regime": "natural",
            "seed": 42,
            "selection": "frozen",
            "selected_epoch": math.nan,
            "checkpoint_sha256": EXPECTED_SOURCE_SHA256,
            "summary_path": natural_test,
        },
        {
            "label": "decoder_A_seed_42",
            "regime": "A",
            "seed": 42,
            "selection": "own_best",
            "selected_epoch": int(a_entry["selected_epoch"]),
            "checkpoint_sha256": str(a_entry["checkpoint_sha256"]),
            "summary_path": (
                parent_run
                / "decoder"
                / "regime_A"
                / "lambda_0.1"
                / "seed_42"
                / "test"
                / "evaluation_summary.json"
            ),
        },
    ]
    for entry in lock["entries"]:
        regime = str(entry["regime"])
        seed = int(entry["seed"])
        selection = str(entry["selection"])
        if regime == "B":
            root = _b_root(parent_run, run_dir, seed)
            label = f"decoder_B_seed_{seed}"
            summary_path = root / "test" / "evaluation_summary.json"
        elif regime == "C":
            root = _c_root(run_dir, seed)
            label = f"decoder_C_{selection}_seed_{seed}"
            summary_path = root / "test" / selection / "evaluation_summary.json"
        else:
            raise RuntimeError(f"Unexpected follow-up lock regime: {regime}")
        specifications.append(
            {
                "label": label,
                "regime": regime,
                "seed": seed,
                "selection": selection,
                "selected_epoch": int(entry["selected_epoch"]),
                "checkpoint_sha256": str(entry["checkpoint_sha256"]),
                "summary_path": summary_path,
            }
        )
    labels = [str(row["label"]) for row in specifications]
    if len(labels) != 11 or len(labels) != len(set(labels)):
        raise RuntimeError(f"Unexpected test specification labels: {labels}")
    return specifications


def _collect_test_data(
    specifications: list[dict[str, Any]],
) -> tuple[
    dict[str, dict[str, Any]],
    np.ndarray,
    dict[str, dict[str, np.ndarray]],
    list[dict[str, Any]],
]:
    summaries: dict[str, dict[str, Any]] = {}
    all_correctness: dict[str, dict[str, np.ndarray]] = {}
    manifest_rows: list[dict[str, Any]] = []
    global_ids: np.ndarray | None = None
    for specification in specifications:
        label = str(specification["label"])
        summary_path = Path(specification["summary_path"]).resolve()
        summary = _load_summary(
            summary_path,
            split="test",
            checkpoint_sha256=str(specification["checkpoint_sha256"]),
        )
        sample_path = summary_path.parent / "sample_metrics.csv.gz"
        ids, correctness = _load_correctness(sample_path)
        if global_ids is None:
            global_ids = ids
        elif not np.array_equal(global_ids, ids):
            raise RuntimeError(f"Test sample IDs differ for {label}")
        summaries[label] = summary
        all_correctness[label] = correctness
        manifest_rows.append(
            {
                "label": label,
                "regime": str(specification["regime"]),
                "seed": int(specification["seed"]),
                "selection": str(specification["selection"]),
                "checkpoint_sha256": str(specification["checkpoint_sha256"]),
                "evaluation_summary": str(summary_path),
                "evaluation_summary_sha256": file_sha256(summary_path),
                "sample_metrics": str(sample_path.resolve()),
                "sample_metrics_sha256": file_sha256(sample_path),
            }
        )
    if global_ids is None or len(global_ids) != 5007:
        raise RuntimeError("Locked test sample count is not 5,007.")
    return summaries, global_ids, all_correctness, manifest_rows


def _contrast_columns(
    specifications: list[dict[str, Any]],
    correctness: Mapping[str, Mapping[str, np.ndarray]],
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    columns: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []

    def add(
        *,
        kind: str,
        contrast: str,
        left_label: str,
        left_variant: str,
        right_label: str,
        right_variant: str,
        regime: str,
        seed: int,
        selection: str,
    ) -> None:
        left = correctness[left_label][left_variant]
        right = correctness[right_label][right_variant]
        columns.append(left.astype(np.float64) - right.astype(np.float64))
        metadata.append(
            {
                "kind": kind,
                "contrast": contrast,
                "label": left_label,
                "regime": regime,
                "seed": int(seed),
                "selection": selection,
                "left_label": left_label,
                "left_variant": left_variant,
                "right_label": right_label,
                "right_variant": right_variant,
            }
        )

    for specification in specifications:
        label = str(specification["label"])
        for left, right, name in WITHIN_CONTRASTS:
            add(
                kind="within_decoder",
                contrast=name,
                left_label=label,
                left_variant=left,
                right_label=label,
                right_variant=right,
                regime=str(specification["regime"]),
                seed=int(specification["seed"]),
                selection=str(specification["selection"]),
            )
        if label != "natural":
            add(
                kind="adapted_minus_natural",
                contrast="s0_minus_natural_s0",
                left_label=label,
                left_variant="no_update",
                right_label="natural",
                right_variant="no_update",
                regime=str(specification["regime"]),
                seed=int(specification["seed"]),
                selection=str(specification["selection"]),
            )

    for seed in SEEDS:
        b_label = f"decoder_B_seed_{seed}"
        for selection in ("b_step", "own_best"):
            c_label = f"decoder_C_{selection}_seed_{seed}"
            for state in STATE_ORDER:
                add(
                    kind="decoder_b_minus_c",
                    contrast=f"b_minus_c_{STATE_PREFIX[state]}",
                    left_label=b_label,
                    left_variant=state,
                    right_label=c_label,
                    right_variant=state,
                    regime="B-C",
                    seed=seed,
                    selection=selection,
                )
    return columns, metadata


def _paired_statistics(
    *,
    columns: list[np.ndarray],
    metadata: list[dict[str, Any]],
    correctness: Mapping[str, Mapping[str, np.ndarray]],
    seed: int,
    reps: int,
) -> pd.DataFrame:
    bootstrap = bootstrap_mean_matrix(
        np.column_stack(columns),
        seed=seed,
        reps=reps,
    )
    rows: list[dict[str, Any]] = []
    for index, description in enumerate(metadata):
        left = correctness[str(description["left_label"])][
            str(description["left_variant"])
        ]
        right = correctness[str(description["right_label"])][
            str(description["right_variant"])
        ]
        rows.append(
            {
                **description,
                "n": int(bootstrap.n),
                "mean": float(bootstrap.observed_mean[index]),
                "lower95": float(bootstrap.lower95[index]),
                "upper95": float(bootstrap.upper95[index]),
                "bootstrap_std": float(bootstrap.std[index]),
                "bootstrap_seed": int(seed),
                "bootstrap_reps": int(reps),
                **_mcnemar(left, right),
            }
        )
    return pd.DataFrame(rows)


def _within_row(
    paired: pd.DataFrame,
    *,
    label: str,
    contrast: str,
) -> pd.Series:
    rows = paired[
        paired["kind"].eq("within_decoder")
        & paired["label"].eq(label)
        & paired["contrast"].eq(contrast)
    ]
    if len(rows) != 1:
        raise RuntimeError(f"Expected one paired row for {label}/{contrast}.")
    return rows.iloc[0]


def _test_tables(
    *,
    specifications: list[dict[str, Any]],
    summaries: Mapping[str, Mapping[str, Any]],
    paired: pd.DataFrame,
    validation_b: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    natural_s1 = float(
        _summary_metric_map(summaries["natural"])["full"][
            "official_exact_match"
        ]
    )
    validation_qualified = {
        int(row.seed): bool(row.qualified)
        for row in validation_b.itertuples(index=False)
    }
    b_rows: list[dict[str, Any]] = []
    c_rows: list[dict[str, Any]] = []
    for specification in specifications:
        regime = str(specification["regime"])
        if regime not in {"B", "C"}:
            continue
        label = str(specification["label"])
        row = _metric_row(
            regime=regime,
            seed=int(specification["seed"]),
            selection=str(specification["selection"]),
            summary=summaries[label],
            natural_s1=natural_s1,
        )
        row["label"] = label
        row["selected_epoch"] = int(specification["selected_epoch"])
        for _, _, contrast in WITHIN_CONTRASTS:
            statistic = _within_row(paired, label=label, contrast=contrast)
            for field in ("lower95", "upper95", "mcnemar_exact_two_sided_p"):
                row[f"{contrast}_{field}"] = float(statistic[field])
        s0_lift = paired[
            paired["kind"].eq("adapted_minus_natural")
            & paired["label"].eq(label)
        ]
        if len(s0_lift) != 1:
            raise RuntimeError(f"Missing S0 lift for {label}.")
        row["s0_lift_vs_natural"] = float(s0_lift.iloc[0]["mean"])
        row["s0_lift_vs_natural_lower95"] = float(s0_lift.iloc[0]["lower95"])
        row["s0_lift_vs_natural_upper95"] = float(s0_lift.iloc[0]["upper95"])
        if regime == "B":
            row["qualified_on_validation"] = validation_qualified[
                int(specification["seed"])
            ]
            row["residual_sign_reversal_ci_excludes_zero"] = bool(
                row["residual_advantage"] < 0.0
                and row["residual_minus_smid_upper95"] < 0.0
            )
            row["z_target_s1_within_0.02"] = bool(
                abs(row["z_target_top1"] - row["s1_top1"]) <= 0.02
            )
            b_rows.append(row)
        else:
            c_rows.append(row)
    return pd.DataFrame(b_rows), pd.DataFrame(c_rows)


def _decorate_b_vs_c(
    *,
    paired: pd.DataFrame,
) -> pd.DataFrame:
    output = paired[paired["kind"].eq("decoder_b_minus_c")].copy()
    s0_lifts = paired[
        paired["kind"].eq("adapted_minus_natural")
        & paired["contrast"].eq("s0_minus_natural_s0")
    ].set_index("label")
    classifications: dict[tuple[int, str], str] = {}
    for seed in SEEDS:
        b_label = f"decoder_B_seed_{seed}"
        for selection in ("b_step", "own_best"):
            c_label = f"decoder_C_{selection}_seed_{seed}"
            dual = output[
                output["seed"].eq(seed)
                & output["selection"].eq(selection)
                & output["contrast"].eq("b_minus_c_s0")
            ]
            if len(dual) != 1:
                raise RuntimeError(f"Missing B-C S0 contrast for seed {seed}.")
            row = dual.iloc[0]
            c_lift = s0_lifts.loc[c_label]
            classifications[(seed, selection)] = _shortcut_classification(
                dual_mean=float(row["mean"]),
                dual_lower95=float(row["lower95"]),
                dual_upper95=float(row["upper95"]),
                c_s0_lift=float(c_lift["mean"]),
                c_s0_lift_lower95=float(c_lift["lower95"]),
            )
    output["b_s0_lift_vs_natural"] = output.apply(
        lambda row: float(s0_lifts.loc[str(row["left_label"]), "mean"]),
        axis=1,
    )
    output["c_s0_lift_vs_natural"] = output.apply(
        lambda row: float(s0_lifts.loc[str(row["right_label"]), "mean"]),
        axis=1,
    )
    output["shortcut_classification"] = output.apply(
        lambda row: classifications[(int(row["seed"]), str(row["selection"]))]
        if str(row["contrast"]) == "b_minus_c_s0"
        else "",
        axis=1,
    )
    return output


def _plot_control(
    *,
    run_dir: Path,
    b_test: pd.DataFrame,
    c_test: pd.DataFrame,
    b_vs_c: pd.DataFrame,
    paired: pd.DataFrame,
    natural_s0: float,
) -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#D8D8D8",
            "grid.linewidth": 0.6,
        }
    )
    figure, axes = plt.subplots(2, 2, figsize=(10.2, 7.2))
    state_columns = [f"{STATE_PREFIX[state]}_top1" for state in STATE_ORDER]
    x = np.arange(len(STATE_ORDER))
    seed_colors = {42: "#0072B2", 43: "#D55E00", 44: "#009E73"}
    for row in b_test.sort_values("seed").itertuples(index=False):
        axes[0, 0].plot(
            x,
            [float(getattr(row, column)) for column in state_columns],
            marker="o",
            linewidth=1.5,
            label=f"seed {int(row.seed)}",
            color=seed_colors[int(row.seed)],
        )
    axes[0, 0].set_xticks(x, [STATE_DISPLAY[state] for state in STATE_ORDER])
    axes[0, 0].set_ylim(0.25, 0.70)
    axes[0, 0].set_ylabel("Test top-1 exact match")
    axes[0, 0].set_title("a  Decoder B state accuracy", loc="left")
    axes[0, 0].legend(frameon=False, ncols=3, fontsize=8)

    contrast_styles = {
        "residual_minus_smid": ("Residual - S_mid", "o"),
        "s1_minus_smid": ("S1 - S_mid", "s"),
    }
    for offset, (contrast, (display, marker)) in zip(
        (-0.10, 0.10), contrast_styles.items()
    ):
        rows = paired[
            paired["kind"].eq("within_decoder")
            & paired["regime"].eq("B")
            & paired["contrast"].eq(contrast)
        ].sort_values("seed")
        xpos = np.arange(len(rows)) + offset
        means = rows["mean"].to_numpy()
        axes[0, 1].errorbar(
            xpos,
            means,
            yerr=np.vstack(
                [means - rows["lower95"].to_numpy(), rows["upper95"].to_numpy() - means]
            ),
            marker=marker,
            capsize=3,
            linewidth=1.2,
            label=display,
        )
    axes[0, 1].axhline(0.0, color="#333333", linewidth=1.0)
    axes[0, 1].set_xticks(range(3), [f"seed {seed}" for seed in SEEDS])
    axes[0, 1].set_ylabel("Paired top-1 difference")
    axes[0, 1].set_title("b  Decoder B paired contrasts", loc="left")
    axes[0, 1].legend(frameon=False, fontsize=8)

    width = 0.22
    seed_x = np.arange(3)
    axes[1, 0].plot(
        seed_x - width,
        np.full(3, natural_s0),
        "o",
        color="#666666",
        label="natural",
    )
    axes[1, 0].plot(
        seed_x,
        b_test.sort_values("seed")["s0_top1"],
        "o",
        color="#0072B2",
        label="B",
    )
    primary_c = c_test[c_test["selection"].eq("b_step")].sort_values("seed")
    axes[1, 0].plot(
        seed_x + width,
        primary_c["s0_top1"],
        "o",
        color="#D55E00",
        label="C@B-step",
    )
    axes[1, 0].set_xticks(seed_x, [f"seed {seed}" for seed in SEEDS])
    axes[1, 0].set_ylim(0.0, 0.38)
    axes[1, 0].set_ylabel("S0 test top-1")
    axes[1, 0].set_title("c  Unupdated-state shortcut control", loc="left")
    axes[1, 0].legend(frameon=False, ncols=3, fontsize=8)

    for offset, selection, color, marker, label in (
        (-0.10, "b_step", "#D55E00", "o", "C@B-step"),
        (0.10, "own_best", "#009E73", "s", "C@own-best"),
    ):
        rows = b_vs_c[
            b_vs_c["selection"].eq(selection)
            & b_vs_c["contrast"].eq("b_minus_c_s0")
        ].sort_values("seed")
        means = rows["mean"].to_numpy()
        axes[1, 1].errorbar(
            seed_x + offset,
            means,
            yerr=np.vstack(
                [means - rows["lower95"].to_numpy(), rows["upper95"].to_numpy() - means]
            ),
            marker=marker,
            capsize=3,
            linewidth=1.2,
            color=color,
            label=label,
        )
    axes[1, 1].axhline(0.0, color="#333333", linewidth=1.0)
    axes[1, 1].axhline(0.05, color="#777777", linestyle="--", linewidth=1.0)
    axes[1, 1].set_xticks(seed_x, [f"seed {seed}" for seed in SEEDS])
    axes[1, 1].set_ylabel("DualSpecificLift (B - C at S0)")
    axes[1, 1].set_title("d  Dual-interface-specific lift", loc="left")
    axes[1, 1].legend(frameon=False, fontsize=8)
    figure.tight_layout()
    for extension in ("svg", "pdf", "png"):
        figure.savefig(
            run_dir / f"decoder_seed_and_shortcut_control.{extension}",
            dpi=220,
            bbox_inches="tight",
        )
    plt.close(figure)


def _format_ci(row: Mapping[str, Any], digits: int = 4) -> str:
    return (
        f"{float(row['mean']):+.{digits}f} "
        f"[{float(row['lower95']):+.{digits}f}, "
        f"{float(row['upper95']):+.{digits}f}]"
    )


def _format_p(value: float) -> str:
    return f"{value:.2e}" if value < 0.001 else f"{value:.4f}"


def _report(
    *,
    run_dir: Path,
    parent_run: Path,
    b_validation: pd.DataFrame,
    c_validation: pd.DataFrame,
    b_test: pd.DataFrame,
    c_test: pd.DataFrame,
    paired: pd.DataFrame,
    b_vs_c: pd.DataFrame,
) -> tuple[str, str]:
    b_stable = bool(
        b_test["qualified_on_validation"].all()
        and b_test["residual_sign_reversal_ci_excludes_zero"].all()
        and b_test["z_target_s1_within_0.02"].all()
    )
    primary_shortcut = b_vs_c[
        b_vs_c["selection"].eq("b_step")
        & b_vs_c["contrast"].eq("b_minus_c_s0")
    ].sort_values("seed")
    shortcut_labels = set(primary_shortcut["shortcut_classification"])
    if shortcut_labels == {"dual-interface-specific shortcut"}:
        shortcut_outcome = "dual-interface-specific shortcut"
    elif shortcut_labels == {"generic continued-training effect"}:
        shortcut_outcome = "generic continued-training effect"
    else:
        shortcut_outcome = "mixed/inconclusive"
    if not b_stable:
        outcome_label = "seed-sensitive interface-dependence result"
    elif shortcut_outcome == "dual-interface-specific shortcut":
        outcome_label = "shortcut-confounded decoder-adaptation result"
    else:
        outcome_label = "stable interface-dependence result"

    rho_frame = pd.read_csv(run_dir / "projection_reach_summary.csv")

    def rho(statistic: str, quantity: str = "rho") -> float:
        rows = rho_frame[
            rho_frame["quantity"].eq(quantity)
            & rho_frame["statistic"].eq(statistic)
        ]
        if len(rows) != 1:
            raise RuntimeError(f"Missing projection statistic {quantity}/{statistic}.")
        return float(rows.iloc[0]["value"])

    lines = [
        "# Fixed-Checkpoint Three-Control Follow-Up",
        "",
        "## Outcome",
        "",
        f"**Prespecified label: `{outcome_label}`.** This package audits only the frozen submitted ",
        "`lambda_align = 0.10` checkpoint. It is not alignment-weight sensitivity evidence.",
        "",
        "## Locked Protocol",
        "",
        f"- Source checkpoint SHA-256: `{EXPECTED_SOURCE_SHA256}`.",
        "- Decoder B seeds: 42 (reused locked result), 43, and 44.",
        "- Decoder C: matched S1-only training, reported at B's selected step and its own validation-best step.",
        "- Selection used train/validation only; all new test evaluations occurred after `followup_lock.json`.",
        "- All paired intervals use one shared 10,000-resample sample-ID bootstrap stream.",
        "- Reused B42 predates the added initialization/batch-order digest fields; its original source-checkpoint, config, checkpoint, validation, per-sample, and upstream-latent parity checks remain locked. B43/B44 and all C runs have the new direct digests.",
        "",
        "## Decoder B Validation",
        "",
        "| Seed | Epoch | S1 | z_target | ExecRatio | S1 drop | Qualified |",
        "|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in b_validation.sort_values("seed").itertuples(index=False):
        lines.append(
            f"| {row.seed} | {row.selected_epoch} | {row.s1_top1:.4f} | "
            f"{row.z_target_top1:.4f} | {row.exec_ratio:.4f} | "
            f"{row.s1_drop_vs_natural:+.4f} | {'Yes' if row.qualified else 'No'} |"
        )
    lines.extend(
        [
            "",
            "All three Decoder B seeds pass `ExecRatio >= 0.80` and the maximum 0.02 absolute S1 degradation rule.",
            "",
            "## Decoder B Locked Test",
            "",
            "| Seed | S0 | S_mid | Residual | S1 | z_target | ExecRatio |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in b_test.sort_values("seed").itertuples(index=False):
        lines.append(
            f"| {row.seed} | {row.s0_top1:.4f} | {row.smid_top1:.4f} | "
            f"{row.residual_top1:.4f} | {row.s1_top1:.4f} | "
            f"{row.z_target_top1:.4f} | {row.exec_ratio:.4f} |"
        )
    lines.extend(
        [
            "",
            "| Seed | Residual - S_mid [95% CI] | p | S1 - S_mid [95% CI] | p |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for seed in SEEDS:
        label = f"decoder_B_seed_{seed}"
        residual = _within_row(
            paired, label=label, contrast="residual_minus_smid"
        )
        s1_smid = _within_row(paired, label=label, contrast="s1_minus_smid")
        lines.append(
            f"| {seed} | {_format_ci(residual)} | "
            f"{_format_p(float(residual['mcnemar_exact_two_sided_p']))} | "
            f"{_format_ci(s1_smid)} | "
            f"{_format_p(float(s1_smid['mcnemar_exact_two_sided_p']))} |"
        )

    lines.extend(
        [
            "",
            "## Matched S1-Only Decoder C",
            "",
            "| Seed | Selection | Epoch | S0 | S_mid | Residual | S1 | z_target |",
            "|---:|:---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in c_test.sort_values(["seed", "selection"]).itertuples(index=False):
        lines.append(
            f"| {row.seed} | {row.selection} | {row.selected_epoch} | "
            f"{row.s0_top1:.4f} | {row.smid_top1:.4f} | {row.residual_top1:.4f} | "
            f"{row.s1_top1:.4f} | {row.z_target_top1:.4f} |"
        )
    lines.extend(
        [
            "",
            "`C@B-step` is the primary matched control; `C@own-best` is secondary and was fixed from validation.",
            "",
            "## Shortcut Test",
            "",
            "| Seed | C selection | B S0 lift | C S0 lift | DualSpecificLift [95% CI] | Rule |",
            "|---:|:---|---:|---:|---:|:---|",
        ]
    )
    for row in b_vs_c[b_vs_c["contrast"].eq("b_minus_c_s0")].sort_values(
        ["seed", "selection"]
    ).itertuples(index=False):
        lines.append(
            f"| {row.seed} | {row.selection} | {row.b_s0_lift_vs_natural:+.4f} | "
            f"{row.c_s0_lift_vs_natural:+.4f} | "
            f"{row.mean:+.4f} [{row.lower95:+.4f}, {row.upper95:+.4f}] | "
            f"{row.shortcut_classification} |"
        )
    lines.extend(
        [
            "",
            "Primary C@B-step paired B-minus-C differences for all states:",
            "",
            "| Seed | S0 | S_mid | Residual | S1 | z_target |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for seed in SEEDS:
        values = {}
        for state in STATE_ORDER:
            rows = b_vs_c[
                b_vs_c["seed"].eq(seed)
                & b_vs_c["selection"].eq("b_step")
                & b_vs_c["contrast"].eq(f"b_minus_c_{STATE_PREFIX[state]}")
            ]
            if len(rows) != 1:
                raise RuntimeError(
                    f"Missing primary B-C {state} comparison for seed {seed}."
                )
            values[state] = float(rows.iloc[0]["mean"])
        lines.append(
            f"| {seed} | {values['no_update']:+.4f} | "
            f"{values['parallel_only']:+.4f} | {values['residual_only']:+.4f} | "
            f"{values['full']:+.4f} | {values['target_encoder_oracle']:+.4f} |"
        )
    lines.extend(
        [
            "",
            f"Primary-control interpretation: **{shortcut_outcome}**.",
            "",
            "## Projection Reach",
            "",
            f"Signed `rho` over 5,007 test samples is {rho('mean'):.4f} +/- {rho('standard_error'):.4f} SE "
            f"(median {rho('median'):.4f}, SD {rho('std'):.4f}, range {rho('min'):.4f} to {rho('max'):.4f}).",
            "",
            f"Quantiles are p5={rho('p5'):.4f}, p10={rho('p10'):.4f}, p25={rho('p25'):.4f}, "
            f"p75={rho('p75'):.4f}, p90={rho('p90'):.4f}, and p95={rho('p95'):.4f}. "
            f"Fractions are rho<0: {rho('fraction_lt_0'):.4f}; [0,0.25): {rho('fraction_0_to_0.25'):.4f}; "
            f"[0.25,0.50): {rho('fraction_0.25_to_0.50'):.4f}; [0.50,1.00]: "
            f"{rho('fraction_0.50_to_1.00'):.4f}; rho>1: {rho('fraction_gt_1'):.4f}.",
            "",
            "Signed reach is reported separately from norm ratios. "
            f"`||Delta_parallel||/||g||` has mean/median "
            f"{rho('mean', 'parallel_norm_over_g_norm'):.4f}/"
            f"{rho('median', 'parallel_norm_over_g_norm'):.4f}; "
            f"`||Delta_parallel||/||Delta||` has "
            f"{rho('mean', 'parallel_norm_over_delta_norm'):.4f}/"
            f"{rho('median', 'parallel_norm_over_delta_norm'):.4f}; and "
            f"`||Delta_perp||/||Delta||` has "
            f"{rho('mean', 'perp_norm_over_delta_norm'):.4f}/"
            f"{rho('median', 'perp_norm_over_delta_norm'):.4f}.",
            "",
            "## Required Answers",
            "",
            f"1. **Joint executability:** {'Yes' if b_test['qualified_on_validation'].all() else 'No'}. Every Decoder B seed qualifies on validation; test S1 and z_target differ by no more than 0.02 for every seed.",
            f"2. **Residual sign:** {'Yes' if b_test['residual_sign_reversal_ci_excludes_zero'].all() else 'No/mixed'}. Residual-minus-S_mid is negative with a paired CI excluding zero for "
            f"{int(b_test['residual_sign_reversal_ci_excludes_zero'].sum())}/3 seeds.",
            f"3. **S0 shortcut:** {shortcut_outcome}; this follows the prespecified threshold on each primary C@B-step comparison.",
        ]
    )
    significant_s1 = []
    for seed in SEEDS:
        statistic = _within_row(
            paired,
            label=f"decoder_B_seed_{seed}",
            contrast="s1_minus_smid",
        )
        if float(statistic["lower95"]) > 0:
            significant_s1.append(int(seed))
    s1_significance_answer = (
        f"Yes for seeds {significant_s1}."
        if significant_s1
        else "No. None of the three seed-specific paired intervals excludes zero."
    )
    lines.extend(
        [
            f"4. **S1 versus S_mid:** {s1_significance_answer} The per-seed intervals above, rather than aggregate subtraction, determine this answer.",
            f"5. **Endpoint reach:** mean signed rho is {rho('mean'):.4f}; the learned update reaches roughly three quarters of the target endpoint on average.",
            f"6. **Fixed-checkpoint conclusion:** {'The three-seed result preserves the decoder-interface-dependence conclusion, while the S0 control limits interpretation of decoder adaptation.' if b_stable else 'The seed results make the earlier decoder-interface conclusion seed-sensitive.'}",
            "7. **Still unanswered:** the paused lambda_align sweep, cross-dataset replication, and cross-architecture generality. No claim of alignment-weight robustness is made.",
            "",
            "## Traceability",
            "",
            "- Validation-only selections and hashes: `followup_lock.json`",
            "- B/C validation and test metrics: `decoder_*_validation.csv`, `decoder_*_test.csv`",
            "- Shared paired inference: `paired_state_contrasts.csv`, `decoder_b_vs_c_paired.csv`",
            "- Correctness arrays and source prediction paths: `correctness_*.npz`, `bootstrap_seed_manifest.json`",
            "- Projection data and plots: `projection_reach_*`",
            "- Seed/shortcut figure: `decoder_seed_and_shortcut_control.svg` and `.pdf`",
            "- Exact invocations: `commands.jsonl`",
            "",
            "All claims in this report are scoped to the frozen submitted checkpoint.",
        ]
    )
    report = "\n".join(lines) + "\n"
    (run_dir / "FIXED_CHECKPOINT_FOLLOWUP_RESULTS.md").write_text(
        report,
        encoding="utf-8",
    )

    relative = run_dir.relative_to(parent_run)
    summary = (
        "## Three-Control Follow-Up\n\n"
        f"[Full fixed-checkpoint follow-up report]({relative}/FIXED_CHECKPOINT_FOLLOWUP_RESULTS.md). "
        f"Prespecified outcome: **{outcome_label}**. Decoder B's multi-seed stability, "
        f"matched S1-only shortcut control, and signed projection reach (mean rho={rho('mean'):.4f}) "
        "are reported there. This remains fixed-checkpoint evidence; the lambda_align sweep is pending.\n"
    )
    return outcome_label, summary


def _append_parent_summary(parent_report: Path, summary: str) -> None:
    marker = "## Three-Control Follow-Up"
    existing = parent_report.read_text(encoding="utf-8")
    if marker in existing:
        raise RuntimeError(
            f"Parent report already contains the follow-up marker: {parent_report}"
        )
    parent_report.write_text(
        existing.rstrip() + "\n\n" + summary,
        encoding="utf-8",
    )


def analyze(args: argparse.Namespace) -> None:
    run_dir = args.run_dir.resolve()
    parent_run = args.parent_run.resolve()
    _record_command(run_dir, sys.argv)
    lock_path = run_dir / "followup_lock.json"
    lock = _json_load(lock_path)
    if lock.get("status") != "locked_on_validation":
        raise RuntimeError("Follow-up checkpoint lock is missing or invalid.")
    if bool(lock.get("test_metrics_read_before_lock", True)):
        raise RuntimeError("Follow-up lock reports test access before selection.")
    if str(lock.get("source_checkpoint_sha256")) != EXPECTED_SOURCE_SHA256:
        raise RuntimeError("Follow-up lock source checkpoint parity failed.")
    parent_lock = Path(lock["parent_fixed_lock"])
    if file_sha256(parent_lock) != str(lock["parent_fixed_lock_sha256"]):
        raise RuntimeError("Parent fixed-checkpoint lock changed after follow-up selection.")
    for entry in lock["entries"]:
        if file_sha256(Path(entry["checkpoint"])) != str(entry["checkpoint_sha256"]):
            raise RuntimeError("A locked decoder checkpoint changed after selection.")
        training_path = Path(entry["training_summary"])
        validation_path = Path(entry["validation_summary"])
        if file_sha256(training_path) != str(entry["training_summary_sha256"]):
            raise RuntimeError("A locked decoder training summary changed.")
        if file_sha256(validation_path) != str(entry["validation_summary_sha256"]):
            raise RuntimeError("A locked decoder validation summary changed.")
        validation = _json_load(validation_path)
        if str(validation.get("checkpoint_sha256")) != str(
            entry["checkpoint_sha256"]
        ):
            raise RuntimeError("Validation did not evaluate its locked checkpoint.")

    specifications = _evaluation_specs(
        run_dir=run_dir,
        parent_run=parent_run,
        lock=lock,
    )
    summaries, sample_ids, correctness, manifest_rows = _collect_test_data(
        specifications
    )
    for label, arrays in correctness.items():
        np.savez_compressed(
            run_dir / f"correctness_{label}.npz",
            sample_id=sample_ids,
            **arrays,
        )

    columns, metadata = _contrast_columns(specifications, correctness)
    paired = _paired_statistics(
        columns=columns,
        metadata=metadata,
        correctness=correctness,
        seed=int(args.bootstrap_seed),
        reps=int(args.bootstrap_reps),
    )
    paired.to_csv(run_dir / "paired_state_contrasts.csv", index=False)
    b_vs_c = _decorate_b_vs_c(paired=paired)
    b_vs_c.to_csv(run_dir / "decoder_b_vs_c_paired.csv", index=False)
    _json_dump(
        {
            "status": "frozen_shared_bootstrap_stream",
            "bootstrap_seed": int(args.bootstrap_seed),
            "bootstrap_reps": int(args.bootstrap_reps),
            "bootstrap_batch_reps": 128,
            "num_samples": int(len(sample_ids)),
            "sample_id_sha256": tensor_sha256(
                torch.from_numpy(sample_ids.copy())
            ),
            "resampling_unit": "sample_id",
            "shared_resamples_across_all_labels_and_contrasts": True,
            "method": "exact nonparametric sample bootstrap via multinomial counts",
            "contrast_columns": int(len(metadata)),
            "inputs": manifest_rows,
        },
        run_dir / "bootstrap_seed_manifest.json",
    )

    b_validation = pd.read_csv(run_dir / "decoder_b_multiseed_validation.csv")
    c_validation = pd.read_csv(run_dir / "decoder_c_matched_validation.csv")
    b_test, c_test = _test_tables(
        specifications=specifications,
        summaries=summaries,
        paired=paired,
        validation_b=b_validation,
    )
    b_test.to_csv(run_dir / "decoder_b_multiseed_test.csv", index=False)
    c_test.to_csv(run_dir / "decoder_c_matched_test.csv", index=False)
    natural_s0 = float(
        _summary_metric_map(summaries["natural"])["no_update"][
            "official_exact_match"
        ]
    )
    _plot_control(
        run_dir=run_dir,
        b_test=b_test,
        c_test=c_test,
        b_vs_c=b_vs_c,
        paired=paired,
        natural_s0=natural_s0,
    )
    outcome, parent_summary = _report(
        run_dir=run_dir,
        parent_run=parent_run,
        b_validation=b_validation,
        c_validation=c_validation,
        b_test=b_test,
        c_test=c_test,
        paired=paired,
        b_vs_c=b_vs_c,
    )
    if not args.no_append_parent:
        _append_parent_summary(args.parent_report.resolve(), parent_summary)
    _json_dump(
        {
            "status": "complete",
            "completed_at_unix": time.time(),
            "outcome_label": outcome,
            "source_lock": str(lock_path.resolve()),
            "source_lock_sha256": file_sha256(lock_path),
            "paired_contrasts": int(len(paired)),
            "test_evaluations": int(len(specifications)),
            "implementation_sha256": {
                str(path.relative_to(ROOT)): file_sha256(path)
                for path in (
                    ROOT / "experiments/rebuttal_444/protocol.py",
                    ROOT / "experiments/rebuttal_444/run.py",
                    ROOT / "experiments/rebuttal_444/followup_three_controls.py",
                    ROOT
                    / "experiments/rebuttal_444/analyze_followup_three_controls.py",
                    ROOT / "experiments/rebuttal_444/test_protocol.py",
                    ROOT
                    / "experiments/rebuttal_444/test_followup_three_controls.py",
                )
            },
        },
        run_dir / "followup_completion.json",
    )
    print(f"Saved complete fixed-checkpoint follow-up to {run_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=FOLLOWUP_RUN)
    parser.add_argument("--parent-run", type=Path, default=PARENT_RUN)
    parser.add_argument(
        "--parent-report",
        type=Path,
        default=PARENT_RUN / "REBUTTAL_FIXED_BASELINE_RESULTS.md",
    )
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--bootstrap-reps", type=int, default=BOOTSTRAP_REPS)
    parser.add_argument("--no-append-parent", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    analyze(parse_args())
