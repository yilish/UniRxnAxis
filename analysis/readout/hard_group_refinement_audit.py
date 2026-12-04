from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import DEFAULT_OUTPUT_ROOT, ensure_dir, markdown_table  # noqa: E402


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_hard_group_refinement_audit"
STAGE_SAMPLE_PATH = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_intermediate_state_decode" / "stage_sample_metrics.csv"
STAGE_ORDER = ("s0", "smid", "s1")
METRICS = {
    "official": "official_correct",
    "edit_count_match": "edit_count_match",
    "edit": "edit_pair_f1",
    "formed": "formed_f1",
    "broken": "broken_f1",
    "center": "center_atom_f1",
    "invalid": "invalid_output",
    "source_equal": "source_equal_output",
    "zero_edit": "zero_edit_output",
}
DIFFICULTY_METRICS = ("official", "edit", "formed", "center")
GROUP_TYPES = (
    "reaction_class",
    "bond_edit_count_bucket",
    "reaction_class_bond_edit_count_bucket",
    "s1_correctness",
    "s1_edit_count_match",
)
RELATIVE_GAIN_MIN_ABS_TOTAL = 0.05


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hard-group forward/retro refinement audit from stage decode metrics.")
    parser.add_argument("--stage-sample-path", type=Path, default=STAGE_SAMPLE_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--min-group-size", type=int, default=50)
    parser.add_argument("--top-k", type=int, default=5)
    return parser.parse_args()


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _fmt(x: Any, nd: int = 4) -> str:
    try:
        val = float(x)
    except Exception:
        return "n/a"
    if not math.isfinite(val):
        return "n/a"
    return f"{val:.{nd}f}"


def _safe_corr(x: Sequence[float], y: Sequence[float], method: str) -> tuple[float, float]:
    from scipy.stats import pearsonr, spearmanr

    a = pd.to_numeric(pd.Series(x), errors="coerce")
    b = pd.to_numeric(pd.Series(y), errors="coerce")
    mask = np.isfinite(a.to_numpy()) & np.isfinite(b.to_numpy())
    if int(mask.sum()) < 3:
        return float("nan"), float("nan")
    av = a.to_numpy()[mask]
    bv = b.to_numpy()[mask]
    if float(np.nanstd(av)) <= 1e-12 or float(np.nanstd(bv)) <= 1e-12:
        return float("nan"), float("nan")
    if method == "pearson":
        r, p = pearsonr(av, bv)
    elif method == "spearman":
        r, p = spearmanr(av, bv)
    else:
        raise ValueError(method)
    return float(r), float(p)


def _load_stage_sample(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["reaction_class"] = df["reaction_class"].astype(str)
    df["bond_edit_count_bucket"] = df["bond_edit_count_bucket"].astype(str)
    df["reaction_class_bond_edit_count_bucket"] = df["reaction_class"] + "|" + df["bond_edit_count_bucket"]

    s1 = df[df["stage"].astype(str).eq("s1")][["sample_id", "direction", "official_correct", "edit_count_match"]].copy()
    s1 = s1.rename(columns={"official_correct": "s1_correctness", "edit_count_match": "s1_edit_count_match"})
    s1["s1_correctness"] = np.where(s1["s1_correctness"].astype(int).eq(1), "s1_correct", "s1_wrong")
    s1["s1_edit_count_match"] = np.where(s1["s1_edit_count_match"].astype(int).eq(1), "s1_edit_count_match", "s1_edit_count_mismatch")
    return df.merge(s1, on=["sample_id", "direction"], how="left")


def build_grouped_stage_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows: List[pd.DataFrame] = []
    agg_map = {"num_samples": ("sample_id", "nunique")}
    for out_name, col in METRICS.items():
        agg_map[out_name] = (col, "mean")

    for group_type in GROUP_TYPES:
        grouped = (
            df.groupby(["direction", group_type, "stage"], dropna=False, as_index=False)
            .agg(**agg_map)
            .rename(columns={group_type: "group_value"})
        )
        grouped["group_type"] = group_type
        rows.append(grouped)

    out = pd.concat(rows, ignore_index=True)
    out["stage"] = pd.Categorical(out["stage"], categories=STAGE_ORDER, ordered=True)
    out = out.sort_values(["direction", "group_type", "group_value", "stage"]).reset_index(drop=True)
    out["stage"] = out["stage"].astype(str)
    return out


def build_gain_metrics(grouped: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    metric_names = list(METRICS.keys())
    for (direction, group_type, group_value), sub in grouped.groupby(["direction", "group_type", "group_value"], dropna=False):
        piv = sub.set_index("stage")
        if not set(STAGE_ORDER).issubset(set(piv.index)):
            continue
        row: Dict[str, Any] = {
            "direction": direction,
            "group_type": group_type,
            "group_value": str(group_value),
            "num_samples": int(piv.loc["s1", "num_samples"]),
        }
        for metric in metric_names:
            s0 = float(piv.loc["s0", metric])
            smid = float(piv.loc["smid", metric])
            s1 = float(piv.loc["s1", metric])
            row[f"s0_{metric}"] = s0
            row[f"smid_{metric}"] = smid
            row[f"s1_{metric}"] = s1
            row[f"{metric}_program_gain"] = smid - s0
            row[f"{metric}_residual_gain"] = s1 - smid
            row[f"{metric}_total_gain"] = s1 - s0
            row[f"{metric}_residual_relative_gain"] = (s1 - smid) / ((s1 - s0) + 1e-8)
            row[f"{metric}_residual_relative_gain_guarded"] = (
                (s1 - smid) / (s1 - s0) if abs(s1 - s0) >= RELATIVE_GAIN_MIN_ABS_TOTAL else float("nan")
            )
        for metric in DIFFICULTY_METRICS:
            row[f"{metric}_difficulty"] = 1.0 - row[f"s1_{metric}"]
            row[f"{metric}_smid_quality"] = row[f"smid_{metric}"]
            row[f"{metric}_s0_saturation"] = row[f"s0_{metric}"]
            row[f"{metric}_smid_saturation"] = row[f"smid_{metric}"]
        rows.append(row)
    return pd.DataFrame(rows)


def build_hard_easy(gain: pd.DataFrame, min_group_size: int, top_k: int) -> pd.DataFrame:
    rows: List[pd.DataFrame] = []
    focus_group_types = ("reaction_class", "bond_edit_count_bucket", "reaction_class_bond_edit_count_bucket")
    for direction in ("forward", "retro"):
        for group_type in focus_group_types:
            sub0 = gain[
                gain["direction"].astype(str).eq(direction)
                & gain["group_type"].astype(str).eq(group_type)
                & gain["num_samples"].ge(int(min_group_size))
            ].copy()
            if sub0.empty:
                continue
            for basis in ("official", "edit", "center"):
                metric_col = f"s1_{basis}"
                for selection, ascending in (("hard", True), ("easy", False)):
                    sub = sub0.sort_values([metric_col, "num_samples"], ascending=[ascending, False]).head(int(top_k)).copy()
                    sub["selection"] = selection
                    sub["difficulty_basis"] = basis
                    sub["rank"] = np.arange(1, len(sub) + 1)
                    rows.append(sub)
    if not rows:
        return pd.DataFrame()
    keep_cols = [
        "direction",
        "group_type",
        "group_value",
        "selection",
        "difficulty_basis",
        "rank",
        "num_samples",
    ]
    metric_cols = []
    for metric in DIFFICULTY_METRICS:
        metric_cols.extend(
            [
                f"s0_{metric}",
                f"smid_{metric}",
                f"s1_{metric}",
                f"{metric}_difficulty",
                f"{metric}_program_gain",
                f"{metric}_residual_gain",
                f"{metric}_residual_relative_gain_guarded",
            ]
        )
    return pd.concat(rows, ignore_index=True)[keep_cols + metric_cols]


def build_correlations(gain: pd.DataFrame, min_group_size: int) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    focus_group_types = ("reaction_class", "bond_edit_count_bucket", "reaction_class_bond_edit_count_bucket")
    for direction in ("forward", "retro"):
        for group_type in focus_group_types:
            sub = gain[
                gain["direction"].astype(str).eq(direction)
                & gain["group_type"].astype(str).eq(group_type)
                & gain["num_samples"].ge(int(min_group_size))
            ].copy()
            if len(sub) < 3:
                continue
            for metric in DIFFICULTY_METRICS:
                pairs = [
                    (f"{metric}_difficulty", f"{metric}_residual_gain"),
                    (f"{metric}_difficulty", f"{metric}_program_gain"),
                    (f"{metric}_smid_quality", f"{metric}_residual_gain"),
                    (f"{metric}_s0_saturation", f"{metric}_residual_gain"),
                    ("num_samples", f"{metric}_residual_gain"),
                ]
                for x_col, y_col in pairs:
                    for method in ("spearman", "pearson"):
                        r, p = _safe_corr(sub[x_col], sub[y_col], method)
                        rows.append(
                            {
                                "direction": direction,
                                "group_type": group_type,
                                "metric_family": metric,
                                "x_metric": x_col,
                                "y_metric": y_col,
                                "method": method,
                                "n_groups": int(len(sub)),
                                "correlation": r,
                                "p_value": p,
                            }
                        )

    rc = gain[gain["group_type"].astype(str).eq("reaction_class") & gain["num_samples"].ge(int(min_group_size))].copy()
    f = rc[rc["direction"].astype(str).eq("forward")].set_index("group_value")
    r = rc[rc["direction"].astype(str).eq("retro")].set_index("group_value")
    common = sorted(set(f.index) & set(r.index))
    for metric in DIFFICULTY_METRICS:
        if len(common) >= 3:
            for x_col, y_col, name in [
                (f"{metric}_difficulty", f"{metric}_difficulty", "cross_direction_difficulty"),
                (f"{metric}_residual_gain", f"{metric}_residual_gain", "cross_direction_residual_gain"),
            ]:
                xv = f.loc[common, x_col]
                yv = r.loc[common, y_col]
                for method in ("spearman", "pearson"):
                    corr, p = _safe_corr(xv, yv, method)
                    rows.append(
                        {
                            "direction": "forward_vs_retro",
                            "group_type": "reaction_class",
                            "metric_family": metric,
                            "x_metric": f"forward_{x_col}",
                            "y_metric": f"retro_{y_col}",
                            "method": method,
                            "n_groups": int(len(common)),
                            "correlation": corr,
                            "p_value": p,
                            "comparison": name,
                        }
                    )
    return pd.DataFrame(rows)


def _mean_by_selection(hard_easy: pd.DataFrame) -> pd.DataFrame:
    if hard_easy.empty:
        return pd.DataFrame()
    agg_cols = []
    for metric in DIFFICULTY_METRICS:
        agg_cols.extend(
            [
                f"smid_{metric}",
                f"s1_{metric}",
                f"{metric}_program_gain",
                f"{metric}_residual_gain",
                f"{metric}_residual_relative_gain_guarded",
            ]
        )
    return hard_easy.groupby(["direction", "group_type", "selection", "difficulty_basis"], as_index=False)[agg_cols].mean()


def _label_hardest(ax: plt.Axes, sub: pd.DataFrame, x_col: str, y_col: str, n: int = 4) -> None:
    lab = sub.sort_values(x_col, ascending=False).head(n)
    for _, r in lab.iterrows():
        ax.annotate(str(r["group_value"]), (r[x_col], r[y_col]), fontsize=8, xytext=(4, 4), textcoords="offset points")


def plot_scatter(gain: pd.DataFrame, direction: str, out_path: Path, min_group_size: int) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    specs = [("official", "#4f78a8"), ("edit", "#4f8a54"), ("center", "#7a5aa6")]
    for ax, (metric, color) in zip(axes, specs):
        sub = gain[
            gain["direction"].astype(str).eq(direction)
            & gain["group_type"].astype(str).eq("reaction_class_bond_edit_count_bucket")
            & gain["num_samples"].ge(int(min_group_size))
        ].copy()
        x_col = f"{metric}_difficulty"
        y_col = f"{metric}_residual_gain"
        ax.scatter(sub[x_col], sub[y_col], s=np.clip(sub["num_samples"], 20, 300), alpha=0.55, color=color, edgecolor="none")
        ax.axhline(0, color="black", lw=0.8, alpha=0.4)
        ax.set_xlabel(f"S1 {metric} difficulty")
        ax.set_ylabel(f"S1-Smid {metric} gain")
        ax.set_title(f"{direction} {metric}")
        ax.grid(True, alpha=0.25)
        _label_hardest(ax, sub, x_col, y_col)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_gain_comparison(gain: pd.DataFrame, out_path: Path, min_group_size: int) -> None:
    sub = gain[gain["group_type"].astype(str).eq("reaction_class") & gain["num_samples"].ge(int(min_group_size))].copy()
    classes = sorted(sub["group_value"].unique(), key=lambda x: int(x) if str(x).isdigit() else str(x))
    metrics = [("official", "Official residual gain"), ("edit", "Edit F1 residual gain"), ("center", "Center F1 residual gain")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4), sharex=True)
    x = np.arange(len(classes))
    width = 0.36
    for ax, (metric, title) in zip(axes, metrics):
        for offset, direction, color in [(-width / 2, "forward", "#4f78a8"), (width / 2, "retro", "#b55d60")]:
            vals = []
            dsub = sub[sub["direction"].astype(str).eq(direction)].set_index("group_value")
            for cls in classes:
                vals.append(float(dsub.loc[cls, f"{metric}_residual_gain"]) if cls in dsub.index else np.nan)
            ax.bar(x + offset, vals, width=width, label=direction, color=color, alpha=0.85)
        ax.axhline(0, color="black", lw=0.8, alpha=0.4)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.25)
        ax.set_xticks(x, classes)
        ax.set_xlabel("reaction_class")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_stage_trajectory(gain: pd.DataFrame, out_path: Path, min_group_size: int) -> None:
    candidates = []
    f = gain[
        gain["direction"].astype(str).eq("forward")
        & gain["group_type"].astype(str).eq("reaction_class_bond_edit_count_bucket")
        & gain["num_samples"].ge(int(min_group_size))
    ].copy()
    r = gain[
        gain["direction"].astype(str).eq("retro")
        & gain["group_type"].astype(str).eq("reaction_class")
        & gain["group_value"].astype(str).isin(["3", "6"])
        & gain["num_samples"].ge(int(min_group_size))
    ].copy()
    candidates.append(f.sort_values("s1_official", ascending=True).head(2))
    candidates.append(f.sort_values("official_residual_gain", ascending=False).head(2))
    candidates.append(r)
    sel = pd.concat(candidates, ignore_index=True).drop_duplicates(["direction", "group_type", "group_value"]).head(8)
    metrics = ["official", "edit", "formed", "center"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    axes = axes.ravel()
    x = np.arange(3)
    for ax, metric in zip(axes, metrics):
        for _, row in sel.iterrows():
            y = [row[f"s0_{metric}"], row[f"smid_{metric}"], row[f"s1_{metric}"]]
            label = f"{row['direction']} {row['group_value']}"
            ax.plot(x, y, marker="o", linewidth=1.6, alpha=0.8, label=label)
        ax.set_title(metric)
        ax.set_xticks(x, ["S0", "Smid", "S1"])
        ax.grid(True, axis="y", alpha=0.25)
    axes[-1].legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def selected_group_metrics(gain: pd.DataFrame, min_group_size: int) -> pd.DataFrame:
    rows: List[pd.DataFrame] = []
    f_rc = gain[
        gain["direction"].eq("forward") & gain["group_type"].eq("reaction_class") & gain["num_samples"].ge(int(min_group_size))
    ].copy()
    f_cb = gain[
        gain["direction"].eq("forward")
        & gain["group_type"].eq("reaction_class_bond_edit_count_bucket")
        & gain["num_samples"].ge(int(min_group_size))
    ].copy()
    r_rc = gain[gain["direction"].eq("retro") & gain["group_type"].eq("reaction_class") & gain["num_samples"].ge(int(min_group_size))].copy()
    r_bucket = gain[gain["direction"].eq("retro") & gain["group_type"].eq("bond_edit_count_bucket") & gain["num_samples"].ge(int(min_group_size))].copy()
    rows.extend(
        [
            f_rc.sort_values("s1_official").head(2).assign(selection_reason="forward_hardest_reaction_class"),
            f_cb.sort_values("s1_official").head(2).assign(selection_reason="forward_hardest_class_bucket"),
            f_cb.sort_values("official_residual_gain", ascending=False).head(1).assign(selection_reason="forward_visible_residual_gain"),
            f_cb.sort_values("official_residual_gain").head(1).assign(selection_reason="forward_small_or_negative_residual_gain"),
            r_rc[r_rc["group_value"].isin(["3", "6"])].assign(selection_reason="retro_focus_class_3_or_6"),
            r_bucket[r_bucket["group_value"].eq("3+")].assign(selection_reason="retro_focus_bond_edit_3plus"),
            r_rc.sort_values("s1_official").head(1).assign(selection_reason="retro_hardest_reaction_class"),
        ]
    )
    out = pd.concat([x for x in rows if not x.empty], ignore_index=True)
    out = out.drop_duplicates(["selection_reason", "direction", "group_type", "group_value"])
    keep = ["selection_reason", "direction", "group_type", "group_value", "num_samples"]
    for metric in DIFFICULTY_METRICS:
        keep.extend(
            [
                f"s0_{metric}",
                f"smid_{metric}",
                f"s1_{metric}",
                f"{metric}_program_gain",
                f"{metric}_residual_gain",
            ]
        )
    return out[keep]


def _stage_summary_md(grouped: pd.DataFrame) -> str:
    all_rows = grouped[grouped["group_type"].isin(["reaction_class", "bond_edit_count_bucket"])]
    rows = []
    for _, r in all_rows.head(30).iterrows():
        rows.append(
            [
                r["direction"],
                r["group_type"],
                r["group_value"],
                r["stage"],
                int(r["num_samples"]),
                _fmt(r["official"]),
                _fmt(r["edit"]),
                _fmt(r["formed"]),
                _fmt(r["center"]),
            ]
        )
    return "\n".join(
        [
            "# Grouped Stage Metrics",
            "",
            "Grouped S0/Smid/S1 metrics are aggregated from the full trusted test stage decode output.",
            "",
            markdown_table(["Dir", "Group", "Value", "Stage", "N", "Official", "Edit F1", "Formed F1", "Center F1"], rows),
        ]
    ) + "\n"


def _gain_summary_md(gain: pd.DataFrame, min_group_size: int) -> str:
    rows = []
    focus = gain[gain["group_type"].eq("reaction_class") & gain["num_samples"].ge(int(min_group_size))]
    for _, r in focus.sort_values(["direction", "s1_official"]).iterrows():
        rows.append(
            [
                r["direction"],
                r["group_value"],
                int(r["num_samples"]),
                _fmt(r["official_difficulty"]),
                _fmt(r["smid_official"]),
                _fmt(r["official_program_gain"]),
                _fmt(r["official_residual_gain"]),
                _fmt(r["edit_residual_gain"]),
                _fmt(r["center_residual_gain"]),
            ]
        )
    return "\n".join(
        [
            "# Grouped Difficulty/Gain Summary",
            "",
            markdown_table(
                ["Dir", "Class", "N", "Official difficulty", "Smid official", "Program gain", "Residual gain", "Edit residual", "Center residual"],
                rows,
            ),
        ]
    ) + "\n"


def _hard_easy_summary_md(hard_easy: pd.DataFrame) -> str:
    means = _mean_by_selection(hard_easy)
    rows = []
    if not means.empty:
        view = means[
            means["group_type"].isin(["reaction_class", "reaction_class_bond_edit_count_bucket"])
            & means["difficulty_basis"].isin(["official", "edit", "center"])
        ]
        for _, r in view.iterrows():
            basis = r["difficulty_basis"]
            rows.append(
                [
                    r["direction"],
                    r["group_type"],
                    r["selection"],
                    basis,
                    _fmt(r[f"smid_{basis}"]),
                    _fmt(r[f"{basis}_program_gain"]),
                    _fmt(r[f"{basis}_residual_gain"]),
                    _fmt(r[f"{basis}_residual_relative_gain_guarded"]),
                ]
            )
    return "\n".join(
        [
            "# Hard/Easy Group Summary",
            "",
            markdown_table(["Dir", "Group", "Selection", "Basis", "Mean Smid", "Mean program gain", "Mean residual gain", "Mean rel residual"], rows),
        ]
    ) + "\n"


def _corr_summary_md(corr: pd.DataFrame) -> str:
    rows = []
    focus = corr[
        corr["method"].eq("spearman")
        & corr["metric_family"].isin(["official", "edit", "center"])
        & corr["x_metric"].str.endswith("_difficulty")
        & corr["y_metric"].str.endswith("_residual_gain")
    ].copy()
    for _, r in focus.sort_values(["direction", "group_type", "metric_family"]).iterrows():
        rows.append([r["direction"], r["group_type"], r["metric_family"], int(r["n_groups"]), _fmt(r["correlation"]), f"{float(r['p_value']):.2e}" if math.isfinite(float(r["p_value"])) else "n/a"])
    return "\n".join(
        [
            "# Hard-Group Correlation Summary",
            "",
            "Spearman correlations between group difficulty and residual gain.",
            "",
            markdown_table(["Dir", "Group", "Metric", "N groups", "rho", "p"], rows),
        ]
    ) + "\n"


def _plot_summary_md() -> str:
    return "\n".join(
        [
            "# Hard-Group Plot Summary",
            "",
            "- `hard_group_refinement_scatter_forward.png`: forward class+bucket difficulty vs residual gain.",
            "- `hard_group_refinement_scatter_retro.png`: retro class+bucket difficulty vs residual gain.",
            "- `forward_retro_group_gain_comparison.png`: residual gain by reaction class in both directions.",
            "- `hard_group_stage_trajectory.png`: selected hard/visible groups across S0/Smid/S1.",
        ]
    ) + "\n"


def _selected_notes_md(selected: pd.DataFrame) -> str:
    lines = ["# Selected Hard Group Notes", ""]
    for _, r in selected.iterrows():
        lines.extend(
            [
                f"## {r['selection_reason']}: {r['direction']} {r['group_type']}={r['group_value']}",
                "",
                f"- N={int(r['num_samples'])}.",
                f"- Official S0/Smid/S1: {_fmt(r['s0_official'])} / {_fmt(r['smid_official'])} / {_fmt(r['s1_official'])}; program gain {_fmt(r['official_program_gain'])}, residual gain {_fmt(r['official_residual_gain'])}.",
                f"- Edit F1 S0/Smid/S1: {_fmt(r['s0_edit'])} / {_fmt(r['smid_edit'])} / {_fmt(r['s1_edit'])}; residual gain {_fmt(r['edit_residual_gain'])}.",
                f"- Formed F1 S0/Smid/S1: {_fmt(r['s0_formed'])} / {_fmt(r['smid_formed'])} / {_fmt(r['s1_formed'])}; residual gain {_fmt(r['formed_residual_gain'])}.",
                f"- Center F1 S0/Smid/S1: {_fmt(r['s0_center'])} / {_fmt(r['smid_center'])} / {_fmt(r['s1_center'])}; residual gain {_fmt(r['center_residual_gain'])}.",
                f"- Interpretation: {_interpret_group(r)}",
                "",
            ]
        )
    return "\n".join(lines)


def _interpret_group(r: pd.Series) -> str:
    direction = str(r["direction"])
    off_res = float(r["official_residual_gain"])
    edit_res = float(r["edit_residual_gain"])
    formed_smid = float(r["smid_formed"])
    if direction == "forward":
        if off_res > 0.02 or edit_res > 0.02:
            return "forward hard group shows a visible but smaller refinement gain."
        if formed_smid > 0.9:
            return "forward remains largely saturated; residual gain is small under official/proxy metrics."
        return "forward hard group has limited residual dynamics; likely constrained product-side behavior."
    if off_res > 0.1 or edit_res > 0.1:
        return "retro shows a clear refinement-level bottleneck relieved by S1."
    return "retro group is comparatively saturated or dominated by program-level effects."


def _final_note_md(gain: pd.DataFrame, corr: pd.DataFrame, hard_easy: pd.DataFrame, min_group_size: int) -> str:
    def corr_val(direction: str, group_type: str, metric: str) -> float:
        sub = corr[
            corr["direction"].eq(direction)
            & corr["group_type"].eq(group_type)
            & corr["metric_family"].eq(metric)
            & corr["x_metric"].eq(f"{metric}_difficulty")
            & corr["y_metric"].eq(f"{metric}_residual_gain")
            & corr["method"].eq("spearman")
        ]
        return float(sub["correlation"].iloc[0]) if not sub.empty else float("nan")

    f_cb = gain[
        gain["direction"].eq("forward")
        & gain["group_type"].eq("reaction_class_bond_edit_count_bucket")
        & gain["num_samples"].ge(int(min_group_size))
    ]
    r_cb = gain[
        gain["direction"].eq("retro")
        & gain["group_type"].eq("reaction_class_bond_edit_count_bucket")
        & gain["num_samples"].ge(int(min_group_size))
    ]
    f_res_visible = float((f_cb["official_residual_gain"] > 0.02).mean()) if not f_cb.empty else float("nan")
    r_res_visible = float((r_cb["official_residual_gain"] > 0.02).mean()) if not r_cb.empty else float("nan")
    f_off_rho = corr_val("forward", "reaction_class_bond_edit_count_bucket", "official")
    r_off_rho = corr_val("retro", "reaction_class_bond_edit_count_bucket", "official")
    f_edit_rho = corr_val("forward", "reaction_class_bond_edit_count_bucket", "edit")
    r_edit_rho = corr_val("retro", "reaction_class_bond_edit_count_bucket", "edit")

    if math.isfinite(f_off_rho) and f_off_rho > 0.2:
        forward_answer = "Forward hard groups recover a weak difficulty-dependent residual trend."
        template = "positive"
    elif (math.isfinite(f_res_visible) and f_res_visible > 0.0) or (math.isfinite(f_off_rho) and f_off_rho > 0.0):
        forward_answer = "Forward hard groups show isolated but not systematic residual dynamics."
        template = "mixed"
    else:
        forward_answer = "Forward remains mostly saturated even in hard groups."
        template = "negative"

    rows = [
        ["forward class+bucket", "official difficulty vs residual gain", _fmt(f_off_rho), _fmt(f_res_visible)],
        ["retro class+bucket", "official difficulty vs residual gain", _fmt(r_off_rho), _fmt(r_res_visible)],
        ["forward class+bucket", "edit difficulty vs residual gain", _fmt(f_edit_rho), ""],
        ["retro class+bucket", "edit difficulty vs residual gain", _fmt(r_edit_rho), ""],
    ]
    lines = [
        "# Hard-Group Refinement Audit Final Note",
        "",
        "## Answers",
        "",
        f"1. Forward hard groups: {forward_answer}",
        f"2. Retro hard groups show much stronger residual visibility: class+bucket visible residual fraction={_fmt(r_res_visible)}, compared with forward={_fmt(f_res_visible)}. The rank correlation itself is not necessarily positive: retro official difficulty/residual rho={_fmt(r_off_rho)}, forward rho={_fmt(f_off_rho)}.",
        f"3. Difficulty-residual correlation is metric-dependent: forward edit rho={_fmt(f_edit_rho)}, retro edit rho={_fmt(r_edit_rho)}.",
        "4. This partially supports the difficulty-dependent framing: forward has isolated hard-group residual effects, while retro provides the systematic mechanism window.",
        "5. If forward trends are weak, the interpretation is saturation under the official support policy, a more constrained product side, and weaker inverse ambiguity than retro.",
        "6. Paper examples should use retro class 3, retro class 6, retro bond_edit_count=3+, plus the forward class/bucket groups listed in `selected_hard_group_notes.md` when they show visible residual gain.",
        "",
        f"Conclusion type: `{template}`.",
        "",
        markdown_table(["Scope", "Correlation", "rho", "Visible residual fraction"], rows),
    ]
    if template == "positive":
        lines.append("\nRecommended wording: Forward globally saturates, but hard forward groups recover a weaker version of the retro-like program/refinement trend.")
    elif template == "mixed":
        lines.append("\nRecommended wording: Forward hard groups show only limited residual dynamics; the audit remains bidirectional geometrically, while retro is the primary mechanistic window.")
    else:
        lines.append("\nRecommended wording: Forward remains saturated even in hard groups; this reinforces that the visible refinement bottleneck is an inverse/retrieval-side phenomenon rather than symmetric forward behavior.")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    df = _load_stage_sample(args.stage_sample_path)
    grouped = build_grouped_stage_metrics(df)
    gain = build_gain_metrics(grouped)
    hard_easy = build_hard_easy(gain, int(args.min_group_size), int(args.top_k))
    corr = build_correlations(gain, int(args.min_group_size))
    selected = selected_group_metrics(gain, int(args.min_group_size))

    grouped.to_csv(out_dir / "grouped_stage_metrics.csv", index=False)
    gain.to_csv(out_dir / "grouped_difficulty_gain_metrics.csv", index=False)
    hard_easy.to_csv(out_dir / "hard_easy_group_comparison.csv", index=False)
    corr.to_csv(out_dir / "hard_group_correlation_metrics.csv", index=False)
    selected.to_csv(out_dir / "selected_hard_group_metrics.csv", index=False)

    plot_scatter(gain, "forward", out_dir / "hard_group_refinement_scatter_forward.png", int(args.min_group_size))
    plot_scatter(gain, "retro", out_dir / "hard_group_refinement_scatter_retro.png", int(args.min_group_size))
    plot_gain_comparison(gain, out_dir / "forward_retro_group_gain_comparison.png", int(args.min_group_size))
    plot_stage_trajectory(gain, out_dir / "hard_group_stage_trajectory.png", int(args.min_group_size))

    _write_text(out_dir / "grouped_stage_summary.md", _stage_summary_md(grouped))
    _write_text(out_dir / "grouped_difficulty_gain_summary.md", _gain_summary_md(gain, int(args.min_group_size)))
    _write_text(out_dir / "hard_easy_group_summary.md", _hard_easy_summary_md(hard_easy))
    _write_text(out_dir / "hard_group_correlation_summary.md", _corr_summary_md(corr))
    _write_text(out_dir / "hard_group_plot_summary.md", _plot_summary_md())
    _write_text(out_dir / "selected_hard_group_notes.md", _selected_notes_md(selected))
    _write_text(out_dir / "hard_group_refinement_audit_final_note.md", _final_note_md(gain, corr, hard_easy, int(args.min_group_size)))
    print(f"Saved hard-group refinement audit to {out_dir}")


if __name__ == "__main__":
    main()
