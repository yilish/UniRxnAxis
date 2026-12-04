from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import DEFAULT_OUTPUT_ROOT, ensure_dir, markdown_table


# The run whose outputs these defaults point at. It used to be hardcoded to
# the original rerun's tag, "20260506_062832_paper_rerun", which no other run
# has: invoked without flags this script then silently read one run's features
# and wrote into another run's directory. reproduce/run_audits.sh always passes
# --v2-dir, --delta-metrics and --output-dir, so the pipeline never saw it, but
# a hand invocation did. UNIRXNAXIS_RUN_TAG (set by reproduce/env.sh) now
# selects the run, and an unset tag leaves the defaults unresolved so the
# missing flag is an error instead of the wrong directory.
RUN_TAG = os.environ.get("UNIRXNAXIS_RUN_TAG")
RUN_ROOT = DEFAULT_OUTPUT_ROOT / RUN_TAG if RUN_TAG else None
V2_DIR = RUN_ROOT / "uspto50k_urf_k1_adaptive_residual_dosage_v2_raw_anchor" if RUN_ROOT else None
DELTA_METRICS = (
    RUN_ROOT / "uspto50k_urf_k1_delta_z_analysis_raw_anchor" / "delta_z_metrics.csv"
    if RUN_ROOT
    else None
)
OUT_DIR = RUN_ROOT / "uspto50k_urf_k1_residual_dosage_rescue_retune_raw_anchor" if RUN_ROOT else None


@dataclass(frozen=True)
class RuleParams:
    score_threshold: float
    margin_threshold: float
    min_consensus: int
    min_stability: float
    max_abs_edit_jump: float
    max_explosion: float
    max_program_atypicality_z: float
    max_latent_distance_q: float
    distance_penalty: float
    consensus_bonus: float
    margin_bonus: float
    geometry_bonus: float
    allow_down: int
    allow_up: int

    @property
    def name(self) -> str:
        return (
            f"retune_s{self.score_threshold:g}_m{self.margin_threshold:g}_c{self.min_consensus}"
            f"_st{self.min_stability:g}_j{self.max_abs_edit_jump:g}_e{self.max_explosion:g}"
            f"_p{self.max_program_atypicality_z:g}_dq{self.max_latent_distance_q:g}"
            f"_dp{self.distance_penalty:g}_cb{self.consensus_bonus:g}_mb{self.margin_bonus:g}"
            f"_gb{self.geometry_bonus:g}_d{self.allow_down}_u{self.allow_up}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retune residual dosage rescue rules on raw-anchor rerun features.")
    parser.add_argument("--v2-dir", type=Path, default=V2_DIR, required=V2_DIR is None)
    parser.add_argument("--delta-metrics", type=Path, default=DELTA_METRICS,
                        required=DELTA_METRICS is None)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR, required=OUT_DIR is None)
    parser.add_argument("--num-random", type=int, default=2500)
    parser.add_argument("--top-for-cv", type=int, default=200)
    parser.add_argument("--seed", type=int, default=17)
    return parser.parse_args()


def _zscore(s: pd.Series) -> pd.Series:
    vals = pd.to_numeric(s, errors="coerce")
    std = float(vals.std(skipna=True))
    if not math.isfinite(std) or std <= 1e-12:
        return pd.Series(np.zeros(len(vals)), index=s.index)
    return (vals - float(vals.mean(skipna=True))) / std


def _alpha_dir(alpha: float) -> str:
    if float(alpha) < 1.0:
        return "down"
    if float(alpha) > 1.0:
        return "up"
    return "stay"


def load_features(v2_dir: Path, delta_metrics: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    feats = pd.read_csv(v2_dir / "adaptive_alpha_v2_sample_alpha_features.csv")
    labels = pd.read_csv(v2_dir / "adaptive_alpha_v2_oracle_labels.csv")
    delta = pd.read_csv(delta_metrics)
    retro = delta[delta["direction"].eq("retro")][
        ["sample_id", "cosine_alignment", "delta_norm", "delta_perp_norm", "delta_perp_fraction"]
    ].rename(
        columns={
            "cosine_alignment": "retro_delta_cosine",
            "delta_norm": "retro_delta_norm",
            "delta_perp_norm": "retro_delta_perp_norm",
            "delta_perp_fraction": "retro_delta_perp_fraction",
        }
    )
    feats = feats.merge(retro, on="sample_id", how="left")
    return feats, labels, retro


def add_scores(feats: pd.DataFrame) -> pd.DataFrame:
    out = feats.copy()
    for col in [
        "residual_norm",
        "delta_z_perp_parallel_norm_ratio",
        "perp_parallel_norm_ratio",
        "program_atypicality",
        "combined_residual_instability_score",
        "retro_delta_cosine",
        "retro_delta_perp_fraction",
        "retro_delta_norm",
    ]:
        out[f"{col}_z"] = _zscore(out[col]) if col in out.columns else 0.0
    ratio_z = out["delta_z_perp_parallel_norm_ratio_z"] if "delta_z_perp_parallel_norm_ratio_z" in out.columns else out["perp_parallel_norm_ratio_z"]
    out["geometry_rescue_score"] = (
        0.5 * out["retro_delta_perp_fraction_z"]
        - 0.25 * out["retro_delta_cosine_z"]
        + 0.25 * ratio_z
        + 0.25 * out["combined_residual_instability_score_z"]
    )
    out["rule_base_score"] = (
        out["score_delta_vs_alpha1"].fillna(-999.0)
        + 0.03 * out["margin_delta_vs_alpha1"].fillna(0.0)
        + 0.01 * np.log1p(out["consensus_count"].fillna(0.0))
        - 0.4 * out["validity_delta_vs_alpha1"].clip(lower=0).fillna(0.0)
    )
    return out


def fixed_choices(sample_ids: Sequence[int], alpha: float, selector: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sample_id": [int(x) for x in sample_ids],
            "selected_alpha": float(alpha),
            "selector_score": 0.0,
            "policy_direction": _alpha_dir(alpha),
            "selector": selector,
        }
    )


def apply_rule(scored: pd.DataFrame, params: RuleParams) -> pd.DataFrame:
    sample = scored.drop_duplicates("sample_id")
    dist_cut = float(sample["latent_distance_from_s1"].quantile(params.max_latent_distance_q))
    base = fixed_choices(sample["sample_id"].tolist(), 1.0, params.name)
    cand = scored[~scored["alpha"].eq(1.0)].copy()
    if not params.allow_down:
        cand = cand[cand["alpha"].ge(1.0)]
    if not params.allow_up:
        cand = cand[cand["alpha"].le(1.0)]
    if cand.empty:
        return base
    cand["selector_score"] = (
        cand["rule_base_score"]
        + params.consensus_bonus * np.log1p(cand["consensus_count"].fillna(0.0))
        + params.margin_bonus * cand["predicted_edge_margin"].fillna(0.0)
        + params.geometry_bonus * cand["geometry_rescue_score"].fillna(0.0)
        - params.distance_penalty * cand["latent_distance_from_s1"].fillna(0.0)
    )
    mask = (
        cand["selector_score"].ge(params.score_threshold)
        & cand["predicted_edge_margin"].ge(params.margin_threshold)
        & cand["consensus_count"].ge(params.min_consensus)
        & cand["candidate_stability"].ge(params.min_stability)
        & cand["abs_edit_count_jump_vs_alpha1"].le(params.max_abs_edit_jump)
        & cand["edit_count_explosion_penalty"].le(params.max_explosion)
        & cand["program_atypicality_z"].le(params.max_program_atypicality_z)
        & cand["latent_distance_from_s1"].le(dist_cut)
        & cand["validity_not_worse_than_alpha1"].eq(1)
        & cand["source_equal_not_worse_than_alpha1"].eq(1)
        & cand["zero_edit_not_worse_than_alpha1"].eq(1)
    )
    cand = cand[mask]
    if cand.empty:
        return base
    cand = cand.sort_values(
        ["sample_id", "selector_score", "consensus_count", "candidate_stability", "distance_from_alpha1"],
        ascending=[True, False, False, False, True],
    )
    best = cand.drop_duplicates("sample_id", keep="first")[["sample_id", "alpha", "selector_score"]].rename(
        columns={"alpha": "selected_alpha"}
    )
    best["policy_direction"] = best["selected_alpha"].map(_alpha_dir)
    out = base.merge(best, on="sample_id", how="left", suffixes=("", "_best"))
    take = out["selected_alpha_best"].notna()
    out.loc[take, "selected_alpha"] = out.loc[take, "selected_alpha_best"]
    out.loc[take, "selector_score"] = out.loc[take, "selector_score_best"]
    out.loc[take, "policy_direction"] = out.loc[take, "policy_direction_best"]
    return out[["sample_id", "selected_alpha", "selector_score", "policy_direction", "selector"]]


def evaluate_choices(choices: pd.DataFrame, metrics: pd.DataFrame, selector_class: str) -> tuple[Dict[str, Any], pd.DataFrame]:
    eval_df = choices.merge(
        metrics,
        left_on=["sample_id", "selected_alpha"],
        right_on=["sample_id", "alpha"],
        how="left",
    )
    a1 = metrics[metrics["alpha"].eq(1.0)][["sample_id", "official_correct"]].rename(
        columns={"official_correct": "alpha1_official_correct"}
    )
    eval_df = eval_df.merge(a1, on="sample_id", how="left")
    rescued = int((eval_df["alpha1_official_correct"].eq(0) & eval_df["official_correct"].eq(1)).sum())
    broken = int((eval_df["alpha1_official_correct"].eq(1) & eval_df["official_correct"].eq(0)).sum())
    changed = eval_df["selected_alpha"].ne(1.0)
    row = {
        "selector": str(choices["selector"].iloc[0]),
        "selector_class": selector_class,
        "num_samples": int(eval_df["sample_id"].nunique()),
        "official_accuracy": float(eval_df["official_correct"].mean()),
        "edit_pair_f1": float(eval_df["edit_pair_f1"].mean()),
        "center_atom_f1": float(eval_df["center_atom_f1"].mean()),
        "formed_f1": float(eval_df["formed_f1"].mean()),
        "broken_f1": float(eval_df["broken_f1"].mean()),
        "rescued": rescued,
        "broken": broken,
        "net_gain": rescued - broken,
        "weighted_net_break2": rescued - 2 * broken,
        "weighted_net_break3": rescued - 3 * broken,
        "changed_fraction": float(changed.mean()),
        "rescue_precision": float(rescued / max(1, rescued + broken)),
        "mean_selected_alpha": float(eval_df["selected_alpha"].mean()),
        "down_fraction": float(eval_df["selected_alpha"].lt(1.0).mean()),
        "up_fraction": float(eval_df["selected_alpha"].gt(1.0).mean()),
    }
    return row, eval_df


def make_param_grid(num_random: int, seed: int) -> List[RuleParams]:
    rng = np.random.default_rng(seed)
    params: List[RuleParams] = []
    curated = [
        RuleParams(0.0005, 0.0, 2, 0.0, 8, 2, 10.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1, 1),
        RuleParams(0.001, 0.0, 2, 0.125, 4, 1, 10.0, 0.95, 0.0, 0.0, 0.0, 0.05, 1, 1),
        RuleParams(0.002, 0.2, 3, 0.25, 2, 1, 2.0, 0.90, 0.02, 0.005, 0.01, 0.05, 1, 1),
        RuleParams(0.005, 0.5, 4, 0.5, 1, 0, 1.5, 0.80, 0.05, 0.01, 0.01, 0.0, 1, 1),
        RuleParams(0.02, 0.8, 6, 0.75, 0, 0, 1.0, 0.40, 0.10, 0.0, 0.0, 0.0, 1, 1),
        RuleParams(0.05, 1.0, 8, 0.875, 0, 0, 0.5, 0.25, 0.20, 0.0, 0.0, 0.0, 1, 1),
        RuleParams(0.10, 1.0, 10, 0.875, 0, 0, 0.5, 0.25, 0.20, 0.0, 0.0, 0.0, 1, 1),
    ]
    params.extend(curated)
    choices = {
        "score_threshold": [-0.002, -0.001, 0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20],
        "margin_threshold": [0.0, 0.1, 0.3, 0.5, 0.8, 1.0],
        "min_consensus": [1, 2, 3, 4, 5, 6, 8, 10],
        "min_stability": [0.0, 0.125, 0.25, 0.5, 0.75, 0.875],
        "max_abs_edit_jump": [0, 1, 2, 4, 8],
        "max_explosion": [0, 1, 2, 4],
        "max_program_atypicality_z": [0.5, 1.0, 1.5, 2.0, 3.0, 10.0],
        "max_latent_distance_q": [0.25, 0.40, 0.50, 0.60, 0.75, 0.85, 0.95, 1.0],
        "distance_penalty": [0.0, 0.01, 0.03, 0.05, 0.10, 0.20],
        "consensus_bonus": [0.0, 0.002, 0.005, 0.01],
        "margin_bonus": [0.0, 0.005, 0.01, 0.02],
        "geometry_bonus": [0.0, 0.02, 0.05, 0.10],
        "allow_down": [0, 1],
        "allow_up": [0, 1],
    }
    keys = list(choices)
    seen = {p.name for p in params}
    while len(params) < num_random + len(curated):
        vals = {k: rng.choice(choices[k]).item() if hasattr(rng.choice(choices[k]), "item") else rng.choice(choices[k]) for k in keys}
        if not vals["allow_down"] and not vals["allow_up"]:
            continue
        p = RuleParams(**vals)
        if p.name not in seen:
            seen.add(p.name)
            params.append(p)
    return params


def eval_param_grid(scored: pd.DataFrame, metrics: pd.DataFrame, params: Sequence[RuleParams]) -> tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    rows = []
    choices_by_name: Dict[str, pd.DataFrame] = {}
    for idx, param in enumerate(params):
        choices = apply_rule(scored, param)
        row, _ = evaluate_choices(choices, metrics, "retuned_rule_full_test_diagnostic")
        row.update(asdict(param))
        rows.append(row)
        choices_by_name[param.name] = choices
        if (idx + 1) % 250 == 0:
            print(f"evaluated {idx + 1}/{len(params)} rule settings", flush=True)
    return pd.DataFrame(rows), choices_by_name


def cv_retuned_policy(
    metrics_df: pd.DataFrame,
    grid_metrics: pd.DataFrame,
    choices_by_name: Dict[str, pd.DataFrame],
    *,
    top_n: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sample_ids = np.array(sorted(metrics_df["sample_id"].unique()))
    rng = np.random.default_rng(seed)
    shuffled = sample_ids.copy()
    rng.shuffle(shuffled)
    folds = np.array_split(shuffled, 5)
    top_names = grid_metrics.sort_values(["weighted_net_break2", "official_accuracy", "rescued"], ascending=[False, False, False]).head(top_n)["selector"].tolist()
    fold_rows = []
    eval_parts = []
    for fold_id, test_ids in enumerate(folds):
        test_set = set(int(x) for x in test_ids)
        train_set = set(int(x) for x in sample_ids if int(x) not in test_set)
        best_name = None
        best_key = None
        for name in top_names:
            row, _ = evaluate_choices(
                choices_by_name[name][choices_by_name[name]["sample_id"].isin(train_set)],
                metrics_df[metrics_df["sample_id"].isin(train_set)],
                "retuned_rule_cv_train",
            )
            key = (row["weighted_net_break2"], row["official_accuracy"], row["rescued"], -row["broken"])
            if best_key is None or key > best_key:
                best_key = key
                best_name = name
        assert best_name is not None
        test_choices = choices_by_name[best_name][choices_by_name[best_name]["sample_id"].isin(test_set)].copy()
        test_choices["selector"] = f"cv_fold{fold_id}_{best_name}"
        row, eval_df = evaluate_choices(
            test_choices,
            metrics_df[metrics_df["sample_id"].isin(test_set)],
            "retuned_rule_5fold_policy_diagnostic",
        )
        row["fold"] = fold_id
        row["chosen_param"] = best_name
        fold_rows.append(row)
        eval_parts.append(eval_df)
    eval_all = pd.concat(eval_parts, ignore_index=True)
    pooled_choices = eval_all[["sample_id", "selected_alpha", "selector_score", "policy_direction"]].copy()
    pooled_choices["selector"] = "cv_retuned_rule_policy"
    pooled_row, pooled_eval = evaluate_choices(pooled_choices, metrics_df, "retuned_rule_5fold_policy_diagnostic")
    pooled_row["fold"] = "pooled"
    pooled_row["chosen_param"] = "fold_specific"
    fold_rows.append(pooled_row)
    return pd.DataFrame(fold_rows), pooled_eval


def failure_group_summary(eval_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in ["reaction_class", "bond_edit_count_bucket", "response_type"]:
        if col not in eval_df.columns:
            continue
        for val, sub in eval_df.groupby(col, dropna=False):
            rescued = int((sub["alpha1_official_correct"].eq(0) & sub["official_correct"].eq(1)).sum())
            broken = int((sub["alpha1_official_correct"].eq(1) & sub["official_correct"].eq(0)).sum())
            rows.append(
                {
                    "group_type": col,
                    "group_value": str(val),
                    "num_samples": int(sub["sample_id"].nunique()),
                    "official_accuracy": float(sub["official_correct"].mean()),
                    "rescued": rescued,
                    "broken": broken,
                    "net_gain": rescued - broken,
                    "changed_fraction": float(sub["selected_alpha"].ne(1.0).mean()),
                    "down_fraction": float(sub["selected_alpha"].lt(1.0).mean()),
                    "up_fraction": float(sub["selected_alpha"].gt(1.0).mean()),
                }
            )
    return pd.DataFrame(rows)


def constraint_frontier(metrics: pd.DataFrame) -> pd.DataFrame:
    rule = metrics[metrics["selector_class"].eq("retuned_rule_full_test_diagnostic")].copy()
    rows = []
    constraints = [
        ("broken_eq_0", rule[rule["broken"].eq(0)]),
        ("broken_le_2", rule[rule["broken"].le(2)]),
        ("broken_le_5", rule[rule["broken"].le(5)]),
        ("changed_le_0.10", rule[rule["changed_fraction"].le(0.10)]),
        ("changed_le_0.20", rule[rule["changed_fraction"].le(0.20)]),
        ("changed_le_0.50", rule[rule["changed_fraction"].le(0.50)]),
        ("precision_ge_0.80", rule[rule["rescue_precision"].ge(0.80)]),
        ("precision_ge_0.90", rule[rule["rescue_precision"].ge(0.90)]),
    ]
    for label, sub in constraints:
        if sub.empty:
            continue
        best = sub.sort_values(["weighted_net_break2", "official_accuracy", "rescued"], ascending=[False, False, False]).iloc[0]
        rec = {"constraint": label}
        for col in [
            "selector",
            "official_accuracy",
            "rescued",
            "broken",
            "net_gain",
            "weighted_net_break2",
            "changed_fraction",
            "rescue_precision",
            "mean_selected_alpha",
            "down_fraction",
            "up_fraction",
        ]:
            rec[col] = best[col]
        rows.append(rec)
    return pd.DataFrame(rows)


def plot_tradeoff(metrics: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(metrics["broken"], metrics["rescued"], c=metrics["changed_fraction"], cmap="viridis", alpha=0.55, s=18)
    ax.set_xlabel("alpha=1 correct broken")
    ax.set_ylabel("alpha=1 wrong rescued")
    ax.grid(True, alpha=0.3)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("changed fraction")
    fig.tight_layout()
    fig.savefig(out_dir / "retuned_rescue_break_tradeoff.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_alpha_distribution(eval_df: pd.DataFrame, out_dir: Path) -> None:
    dist = eval_df["selected_alpha"].value_counts(normalize=True).sort_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([str(x) for x in dist.index], dist.values, color="#4979a8")
    ax.set_xlabel("selected alpha")
    ax.set_ylabel("fraction")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "retuned_selected_alpha_distribution.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_summary(
    out_dir: Path,
    all_metrics: pd.DataFrame,
    cv_metrics: pd.DataFrame,
    group_df: pd.DataFrame,
    labels: pd.DataFrame,
    frontier: pd.DataFrame,
) -> None:
    fixed = all_metrics[all_metrics["selector"].eq("fixed_alpha_1")].iloc[0]
    best_weighted = all_metrics.sort_values(["weighted_net_break2", "official_accuracy", "rescued"], ascending=[False, False, False]).iloc[0]
    best_acc = all_metrics.sort_values(["official_accuracy", "weighted_net_break2", "rescued"], ascending=[False, False, False]).iloc[0]
    cv = cv_metrics[cv_metrics["fold"].astype(str).eq("pooled")].iloc[0]
    oracle_total = int(labels["alpha_correctable"].sum())
    table = markdown_table(
        ["selector", "official", "rescued", "broken", "net", "weighted b2", "changed", "mean alpha"],
        [
            ["fixed_alpha_1", f"{fixed.official_accuracy:.4f}", int(fixed.rescued), int(fixed.broken), int(fixed.net_gain), int(fixed.weighted_net_break2), f"{fixed.changed_fraction:.4f}", f"{fixed.mean_selected_alpha:.4f}"],
            ["best full-test weighted", f"{best_weighted.official_accuracy:.4f}", int(best_weighted.rescued), int(best_weighted.broken), int(best_weighted.net_gain), int(best_weighted.weighted_net_break2), f"{best_weighted.changed_fraction:.4f}", f"{best_weighted.mean_selected_alpha:.4f}"],
            ["best full-test accuracy", f"{best_acc.official_accuracy:.4f}", int(best_acc.rescued), int(best_acc.broken), int(best_acc.net_gain), int(best_acc.weighted_net_break2), f"{best_acc.changed_fraction:.4f}", f"{best_acc.mean_selected_alpha:.4f}"],
            ["5-fold retuned policy", f"{cv.official_accuracy:.4f}", int(cv.rescued), int(cv.broken), int(cv.net_gain), int(cv.weighted_net_break2), f"{cv.changed_fraction:.4f}", f"{cv.mean_selected_alpha:.4f}"],
        ],
    )
    top_groups = group_df.sort_values(["net_gain", "rescued"], ascending=[False, False]).head(12)
    group_table = markdown_table(
        ["group", "value", "n", "official", "rescued", "broken", "net", "changed"],
        [
            [r.group_type, r.group_value, int(r.num_samples), f"{r.official_accuracy:.4f}", int(r.rescued), int(r.broken), int(r.net_gain), f"{r.changed_fraction:.4f}"]
            for r in top_groups.itertuples(index=False)
        ],
    )
    frontier_table = markdown_table(
        ["constraint", "official", "rescued", "broken", "net", "changed", "precision"],
        [
            [
                r.constraint,
                f"{r.official_accuracy:.4f}",
                int(r.rescued),
                int(r.broken),
                int(r.net_gain),
                f"{r.changed_fraction:.4f}",
                f"{r.rescue_precision:.4f}",
            ]
            for r in frontier.itertuples(index=False)
        ],
    )
    text = "\n\n".join(
        [
            "# Residual Dosage Rescue Retune",
            "## Setup",
            "- Inputs are the raw-anchor rerun adaptive dosage v2 feature table and the retro delta-z geometry table.",
            "- This is a diagnostic retuning experiment: rule parameters are selected using the same test alpha sweep labels used for rescue/break evaluation. Treat the full-test best rows as search diagnostics, not deployable validation performance.",
            f"- Oracle-correctable alpha=1 wrong cases in the saved sweep: `{oracle_total}`.",
            "## Headline Metrics",
            table,
            "## Best Full-Test Weighted Rule Parameters",
            "\n".join([f"- `{k}`: `{v}`" for k, v in best_weighted.items() if k in RuleParams.__dataclass_fields__]),
            "## Constraint Frontier",
            frontier_table,
            "## Top Groups for the 5-fold Retuned Policy",
            group_table,
            "## Interpretation",
            "- Retuning can recover a small additional set of alpha-sensitive failures, but the rescue signal remains weak relative to the oracle-correctable pool.",
            "- The conservative number to discuss in the paper is the 5-fold retuned policy, while the full-test best rows should be described as diagnostic headroom from retuning on this embedding.",
        ]
    )
    (out_dir / "residual_dosage_rescue_retune_summary.md").write_text(text + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    feats, labels, retro = load_features(args.v2_dir, args.delta_metrics)
    scored = add_scores(feats)
    metrics = scored[
        [
            "sample_id",
            "alpha",
            "official_correct",
            "edit_pair_f1",
            "center_atom_f1",
            "formed_f1",
            "broken_f1",
            "reaction_class",
            "bond_edit_count_bucket",
            "response_type",
        ]
    ].copy()
    sample_ids = sorted(scored["sample_id"].unique().tolist())
    params = make_param_grid(args.num_random, args.seed)
    grid_metrics, choices_by_name = eval_param_grid(scored, metrics, params)

    baseline_rows = []
    eval_parts = []
    for alpha in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
        choices = fixed_choices(sample_ids, alpha, f"fixed_alpha_{alpha:g}")
        row, eval_df = evaluate_choices(choices, metrics, "fixed_baseline")
        baseline_rows.append(row)
        eval_parts.append(eval_df)
    all_metrics = pd.concat([pd.DataFrame(baseline_rows), grid_metrics], ignore_index=True)
    all_metrics.to_csv(out_dir / "retuned_rule_metrics.csv", index=False)
    pd.DataFrame([asdict(p) for p in params]).to_csv(out_dir / "retuned_rule_param_grid.csv", index=False)

    top_names = all_metrics[all_metrics["selector_class"].eq("retuned_rule_full_test_diagnostic")].sort_values(
        ["weighted_net_break2", "official_accuracy", "rescued"], ascending=[False, False, False]
    ).head(max(1, int(args.top_for_cv)))["selector"].tolist()
    top_eval_parts = []
    for name in top_names[:25]:
        row, eval_df = evaluate_choices(choices_by_name[name], metrics, "retuned_rule_full_test_diagnostic")
        top_eval_parts.append(eval_df)
    if top_eval_parts:
        pd.concat(top_eval_parts, ignore_index=True).to_csv(out_dir / "top_retuned_rule_selected_eval_rows.csv", index=False)

    cv_metrics, cv_eval = cv_retuned_policy(metrics, grid_metrics, choices_by_name, top_n=int(args.top_for_cv), seed=int(args.seed))
    cv_metrics.to_csv(out_dir / "retuned_rule_cv_metrics.csv", index=False)
    cv_eval.to_csv(out_dir / "retuned_rule_cv_selected_eval_rows.csv", index=False)
    group_df = failure_group_summary(cv_eval)
    group_df.to_csv(out_dir / "retuned_rule_cv_grouped_metrics.csv", index=False)
    frontier = constraint_frontier(all_metrics)
    frontier.to_csv(out_dir / "retuned_rule_constraint_frontier.csv", index=False)
    frontier_rows = [
        [
            r.constraint,
            f"{r.official_accuracy:.4f}",
            int(r.rescued),
            int(r.broken),
            int(r.net_gain),
            int(r.weighted_net_break2),
            f"{r.changed_fraction:.4f}",
            f"{r.rescue_precision:.4f}",
            r.selector,
        ]
        for r in frontier.itertuples(index=False)
    ]
    (out_dir / "retuned_rule_constraint_frontier.md").write_text(
        "# Retuned Rule Constraint Frontier\n\n"
        + markdown_table(
            ["constraint", "official", "rescued", "broken", "net", "weighted b2", "changed", "precision", "selector"],
            frontier_rows,
        )
        + "\n",
        encoding="utf-8",
    )
    labels.to_csv(out_dir / "retuned_rule_oracle_labels.csv", index=False)
    retro.to_csv(out_dir / "retuned_rule_delta_geometry_features.csv", index=False)

    plot_tradeoff(all_metrics[all_metrics["selector_class"].eq("retuned_rule_full_test_diagnostic")], out_dir)
    plot_alpha_distribution(cv_eval, out_dir)
    write_summary(out_dir, all_metrics, cv_metrics, group_df, labels, frontier)


if __name__ == "__main__":
    main()
