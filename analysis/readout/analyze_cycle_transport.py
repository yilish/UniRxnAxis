from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import DEFAULT_OUTPUT_ROOT, ensure_dir, json_dump, markdown_table  # noqa: E402


DELTA_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_delta_z_analysis"
FULLTEST_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_fulltest"
OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_cycle_transport"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cycle / transport analysis on paired forward-retro latent objects.")
    parser.add_argument("--delta-dir", type=Path, default=DELTA_DIR)
    parser.add_argument("--fulltest-dir", type=Path, default=FULLTEST_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--num-shuffles", type=int, default=20)
    parser.add_argument("--group-min-size", type=int, default=50)
    return parser.parse_args()


def _normalize_rows(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _similarity_matrix(fwd: torch.Tensor, retro: torch.Tensor, *, inverse: bool) -> torch.Tensor:
    sim = _normalize_rows(fwd) @ _normalize_rows(retro).T
    return -sim if bool(inverse) else sim


def _make_objects(payload: Dict[str, Dict[str, torch.Tensor]]) -> Dict[str, Dict[str, torch.Tensor]]:
    out: Dict[str, Dict[str, torch.Tensor]] = {"forward": {}, "retro": {}}
    for direction in ("forward", "retro"):
        delta = payload[direction]["delta_z"].float()
        perp = payload[direction]["delta_z_perp"].float()
        out[direction]["s0"] = payload[direction]["s0"].float()
        out[direction]["s1"] = payload[direction]["s1"].float()
        out[direction]["delta_z"] = delta
        out[direction]["delta_z_parallel"] = delta - perp
        out[direction]["delta_z_perp"] = perp
    return out


def _derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    perm = rng.permutation(n)
    if n <= 1:
        return perm
    fixed = np.where(perm == np.arange(n))[0]
    while fixed.size > 0:
        shift = rng.integers(1, n)
        perm[fixed] = perm[(fixed + shift) % n]
        fixed = np.where(perm == np.arange(n))[0]
    return perm


def _matched_vs_shuffled(
    fwd: torch.Tensor,
    retro: torch.Tensor,
    *,
    inverse: bool,
    num_shuffles: int,
    rng: np.random.Generator,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    sim = _similarity_matrix(fwd, retro, inverse=inverse).cpu().numpy()
    n = sim.shape[0]
    matched = sim[np.arange(n), np.arange(n)]
    neg_chunks: List[np.ndarray] = []
    for _ in range(int(num_shuffles)):
        perm = _derangement(n, rng)
        neg_chunks.append(sim[np.arange(n), perm])
    neg_stack = np.stack(neg_chunks, axis=1)
    neg = neg_stack.reshape(-1)

    labels = np.concatenate([np.ones_like(matched), np.zeros_like(neg)])
    scores = np.concatenate([matched, neg])
    auc = float(roc_auc_score(labels, scores))
    pooled = math.sqrt(max(1e-12, (matched.var(ddof=1) + neg.var(ddof=1)) / 2.0))
    effect = float((matched.mean() - neg.mean()) / pooled)

    per_sample = pd.DataFrame(
        {
            "sample_id": np.arange(n, dtype=int),
            "matched_score": matched,
            "negative_score_mean": neg_stack.mean(axis=1),
            "negative_score_std": neg_stack.std(axis=1),
            "margin_vs_neg_mean": matched - neg_stack.mean(axis=1),
        }
    )
    metrics = {
        "matched_mean": float(matched.mean()),
        "matched_std": float(matched.std(ddof=1)),
        "negative_mean": float(neg.mean()),
        "negative_std": float(neg.std(ddof=1)),
        "effect_size_d": effect,
        "roc_auc": auc,
    }
    return per_sample, metrics


def _retrieval_metrics(fwd: torch.Tensor, retro: torch.Tensor, *, inverse: bool) -> Dict[str, float]:
    sim = _similarity_matrix(fwd, retro, inverse=inverse)
    ranks = []
    for i in range(sim.shape[0]):
        order = torch.argsort(sim[i], descending=True)
        pos = int((order == i).nonzero(as_tuple=False)[0].item()) + 1
        ranks.append(pos)
    ranks_arr = np.asarray(ranks, dtype=np.int64)
    return {
        "recall_at_1": float(np.mean(ranks_arr <= 1)),
        "recall_at_5": float(np.mean(ranks_arr <= 5)),
        "mrr": float(np.mean(1.0 / ranks_arr)),
        "median_rank": float(np.median(ranks_arr)),
    }


def _retrieval_metrics_reverse(fwd: torch.Tensor, retro: torch.Tensor, *, inverse: bool) -> Dict[str, float]:
    return _retrieval_metrics(retro, fwd, inverse=inverse)


def _run_grouped_auc(
    labels: pd.Series,
    fwd: torch.Tensor,
    retro: torch.Tensor,
    *,
    group_min_size: int,
    num_shuffles: int,
    rng: np.random.Generator,
    group_type: str,
    object_name: str,
    inverse: bool,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for group_value, idx_series in labels.groupby(labels, dropna=True).groups.items():
        idx = np.asarray(list(idx_series), dtype=np.int64)
        unstable = len(idx) < int(group_min_size)
        if len(idx) < 2:
            rows.append(
                {
                    "group_type": group_type,
                    "group_value": str(group_value),
                    "object_name": object_name,
                    "scoring_mode": "inverse" if bool(inverse) else "direct",
                    "num_samples": int(len(idx)),
                    "unstable": True,
                    "roc_auc": float("nan"),
                    "effect_size_d": float("nan"),
                    "matched_mean": float("nan"),
                    "negative_mean": float("nan"),
                }
            )
            continue
        _, metrics = _matched_vs_shuffled(
            fwd[idx],
            retro[idx],
            inverse=inverse,
            num_shuffles=min(int(num_shuffles), max(2, len(idx) - 1)),
            rng=rng,
        )
        rows.append(
            {
                "group_type": group_type,
                "group_value": str(group_value),
                "object_name": object_name,
                "scoring_mode": "inverse" if bool(inverse) else "direct",
                "num_samples": int(len(idx)),
                "unstable": bool(unstable),
                "roc_auc": metrics["roc_auc"],
                "effect_size_d": metrics["effect_size_d"],
                "matched_mean": metrics["matched_mean"],
                "negative_mean": metrics["negative_mean"],
            }
        )
    return pd.DataFrame(rows)


def _fit_transfer_probe(train_x: torch.Tensor, train_labels: pd.Series, test_x: torch.Tensor, test_labels: pd.Series) -> Dict[str, object]:
    train_valid = ~pd.isna(train_labels)
    test_valid = ~pd.isna(test_labels)
    cats = sorted(pd.unique(train_labels[train_valid]).tolist())
    if len(cats) < 2:
        return {"status": "skipped", "reason": "degenerate_train_labels"}
    code_map = {c: i for i, c in enumerate(cats)}
    y_train = train_labels[train_valid].map(code_map)
    y_test = test_labels[test_valid].map(code_map)
    mask_test = ~pd.isna(y_test)
    if mask_test.sum() == 0:
        return {"status": "skipped", "reason": "no_test_labels"}
    x_train = train_x[train_valid.to_numpy()].numpy()
    x_test = test_x[test_valid.to_numpy()][mask_test.to_numpy()].numpy()
    y_train_np = y_train.to_numpy().astype(int)
    y_test_np = y_test[mask_test].to_numpy().astype(int)

    clf = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", RidgeClassifier(alpha=1.0)),
        ]
    )
    clf.fit(x_train, y_train_np)
    pred = clf.predict(x_test)
    return {
        "status": "ok",
        "accuracy": float(accuracy_score(y_test_np, pred)),
        "macro_f1": float(f1_score(y_test_np, pred, average="macro", zero_division=0)),
        "num_test_samples": int(len(y_test_np)),
        "num_classes": int(len(cats)),
    }


def _plot_matched_vs_shuffled(inverse_df: pd.DataFrame, direct_df: pd.DataFrame, plot_path: Path) -> None:
    order = ["s0", "s1", "delta_z", "delta_z_parallel", "delta_z_perp"]
    labels = ["S0", "S1", "Δz", "Δz_parallel", "Δz_perp"]
    inv = inverse_df.set_index("object_name")
    direct = direct_df.set_index("object_name")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(labels, [float(inv.loc[o, "roc_auc"]) for o in order], color="#1f77b4", alpha=0.85)
    axes[0].set_title("Inverse ROC AUC")
    axes[0].set_ylim(0.0, 1.0)
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(labels, [float(direct.loc[o, "roc_auc"]) for o in order], color="#d62728", alpha=0.85)
    axes[1].set_title("Direct ROC AUC")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Matched-vs-Shuffled Pairing Strength")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_retrieval(retrieval_df: pd.DataFrame, plot_path: Path) -> None:
    order = ["s0", "s1", "delta_z", "delta_z_parallel", "delta_z_perp"]
    labels = ["S0", "S1", "Δz", "Δz_parallel", "Δz_perp"]
    sub = retrieval_df[(retrieval_df["query_direction"] == "forward") & (retrieval_df["scoring_mode"] == "direct")].set_index("object_name")
    r1 = [float(sub.loc[o, "recall_at_1"]) for o in order]
    mrr = [float(sub.loc[o, "mrr"]) for o in order]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(labels, r1, color="#2ca02c", alpha=0.85)
    axes[0].set_title("Direct Forward->Retro Recall@1")
    axes[0].set_ylim(0.0, 1.0)
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(labels, mrr, color="#9467bd", alpha=0.85)
    axes[1].set_title("Direct Forward->Retro MRR")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Cycle / Transport Retrieval")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_grouped_cycle(grouped_df: pd.DataFrame, plot_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    for ax, group_type, xcol in zip(axes, ("reaction_class", "bond_edit_count_bucket"), ("group_value", "group_value")):
        sub = grouped_df[(grouped_df["group_type"] == group_type) & (~grouped_df["unstable"]) & (grouped_df["scoring_mode"] == "direct")].copy()
        pivot = sub.pivot(index=xcol, columns="object_name", values="roc_auc").reset_index().sort_values(xcol)
        x = np.arange(len(pivot))
        width = 0.35
        for offset, object_name, color in [(-width / 2, "delta_z", "#1f77b4"), (width / 2, "delta_z_perp", "#d62728")]:
            ax.bar(x + offset, pivot[object_name].to_numpy(), width=width, color=color, alpha=0.85, label=object_name)
        ax.set_xticks(x, pivot[xcol].astype(str).tolist(), rotation=45 if group_type == "reaction_class" else 0, ha="right")
        ax.set_ylim(0.0, 1.0)
        ax.set_title(group_type)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].legend()
    fig.suptitle("Grouped Direct Cycle AUC")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _summary_markdown(
    inverse_df: pd.DataFrame,
    direct_df: pd.DataFrame,
    retrieval_df: pd.DataFrame,
    grouped_df: pd.DataFrame,
    transfer_df: pd.DataFrame,
    *,
    num_shuffles: int,
) -> str:
    best_inverse = inverse_df.sort_values("roc_auc", ascending=False).iloc[0]
    best_direct = direct_df.sort_values("roc_auc", ascending=False).iloc[0]
    best_retrieval = retrieval_df[(retrieval_df["query_direction"] == "forward") & (retrieval_df["scoring_mode"] == "direct")].sort_values("recall_at_1", ascending=False).iloc[0]

    grouped_class = grouped_df[(grouped_df["group_type"] == "reaction_class") & (~grouped_df["unstable"]) & (grouped_df["object_name"] == "delta_z_perp") & (grouped_df["scoring_mode"] == "direct")].sort_values("roc_auc", ascending=False)
    grouped_bond = grouped_df[(grouped_df["group_type"] == "bond_edit_count_bucket") & (~grouped_df["unstable"]) & (grouped_df["object_name"] == "delta_z_perp") & (grouped_df["scoring_mode"] == "direct")].sort_values("roc_auc", ascending=False)
    top_class = grouped_class.iloc[0] if not grouped_class.empty else None
    low_class = grouped_class.iloc[-1] if not grouped_class.empty else None
    top_bond = grouped_bond.iloc[0] if not grouped_bond.empty else None
    low_bond = grouped_bond.iloc[-1] if not grouped_bond.empty else None

    inverse_table = markdown_table(
        ["object", "matched_mean", "negative_mean", "effect_size_d", "roc_auc"],
        [
            [row["object_name"], f"{row['matched_mean']:.4f}", f"{row['negative_mean']:.4f}", f"{row['effect_size_d']:.4f}", f"{row['roc_auc']:.4f}"]
            for _, row in inverse_df.sort_values("roc_auc", ascending=False).iterrows()
        ],
    )
    direct_table = markdown_table(
        ["object", "matched_mean", "negative_mean", "effect_size_d", "roc_auc"],
        [
            [row["object_name"], f"{row['matched_mean']:.4f}", f"{row['negative_mean']:.4f}", f"{row['effect_size_d']:.4f}", f"{row['roc_auc']:.4f}"]
            for _, row in direct_df.sort_values("roc_auc", ascending=False).iterrows()
        ],
    )
    retrieval_table = markdown_table(
        ["object", "forward->retro R@1", "forward->retro R@5", "forward->retro MRR", "retro->forward R@1"],
        [
            [
                obj,
                f"{float(retrieval_df[(retrieval_df['object_name'] == obj) & (retrieval_df['query_direction'] == 'forward') & (retrieval_df['scoring_mode'] == 'direct')].iloc[0]['recall_at_1']):.4f}",
                f"{float(retrieval_df[(retrieval_df['object_name'] == obj) & (retrieval_df['query_direction'] == 'forward') & (retrieval_df['scoring_mode'] == 'direct')].iloc[0]['recall_at_5']):.4f}",
                f"{float(retrieval_df[(retrieval_df['object_name'] == obj) & (retrieval_df['query_direction'] == 'forward') & (retrieval_df['scoring_mode'] == 'direct')].iloc[0]['mrr']):.4f}",
                f"{float(retrieval_df[(retrieval_df['object_name'] == obj) & (retrieval_df['query_direction'] == 'retro') & (retrieval_df['scoring_mode'] == 'direct')].iloc[0]['recall_at_1']):.4f}",
            ]
            for obj in ["s0", "s1", "delta_z", "delta_z_parallel", "delta_z_perp"]
        ],
    )

    lines = [
        "# Cycle / Transport Summary",
        "## Setup",
        "- Paired forward and retro latents come from the same reaction index on the full USPTO-50K test split.",
        "- Requested inverse score: `cos(x_fwd, -x_retro)`.",
        "- Sanity direct score: `cos(x_fwd, x_retro)`.",
        f"- Matched-vs-shuffled uses `{num_shuffles}` deranged negative shuffles per reaction.",
        "## Inverse Matched vs Shuffled",
        inverse_table,
        "## Direct Matched vs Shuffled",
        direct_table,
        "## Direct Retrieval",
        retrieval_table,
        "## Interpretation",
        f"- The requested inverse-cycle hypothesis is not supported. The best inverse object is `{best_inverse['object_name']}` but its ROC AUC is only `{best_inverse['roc_auc']:.4f}`, i.e. below chance.",
        f"- The paired structure is much stronger under direct transport. The best direct matched-vs-shuffled object is `{best_direct['object_name']}` with ROC AUC `{best_direct['roc_auc']:.4f}` and effect size `{best_direct['effect_size_d']:.4f}`.",
        f"- The best direct retrieval object is `{best_retrieval['object_name']}` with forward->retro Recall@1 `{best_retrieval['recall_at_1']:.4f}` and MRR `{best_retrieval['mrr']:.4f}`.",
    ]

    if top_class is not None and low_class is not None:
        lines.append(
            f"- For direct `Δz_perp`, the strongest stable reaction-class paired structure is class `{top_class['group_value']}` (AUC `{top_class['roc_auc']:.4f}`) and the weakest is class `{low_class['group_value']}` (AUC `{low_class['roc_auc']:.4f}`)."
        )
    if top_bond is not None and low_bond is not None:
        lines.append(
            f"- By bond-edit bucket on direct `Δz_perp`, the strongest paired structure is bucket `{top_bond['group_value']}` (AUC `{top_bond['roc_auc']:.4f}`) and the weakest is bucket `{low_bond['group_value']}` (AUC `{low_bond['roc_auc']:.4f}`)."
        )

    if not transfer_df.empty:
        best_transfer = transfer_df[(transfer_df["task"] == "reaction_class") & (transfer_df["status"] == "ok")].sort_values("macro_f1", ascending=False).iloc[0]
        lines.append(
            f"- Optional forward->retro probe transfer is also strongest for `{best_transfer['object_name']}` on reaction_class (macro-F1 `{best_transfer['macro_f1']:.4f}`), which is directionally consistent with the direct pairing results."
        )

    lines.extend(
        [
            "- Taken together, these results do not support a simple sign-flipped inverse shared object. They support a stronger same-sign paired transport structure.",
            "- The strongest candidate shared steering object is the representation that leads on both direct matched-vs-shuffled separation and direct cross-direction retrieval.",
            "- These results test paired forward/retro structure, not true mechanistic invertibility of chemistry.",
        ]
    )
    return "\n\n".join(lines)


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    rng = np.random.default_rng(42)

    payload = torch.load(args.delta_dir / "delta_z_vectors.pt", map_location="cpu")
    objects = _make_objects(payload)

    labels = pd.read_csv(DEFAULT_OUTPUT_ROOT / "uspto50k_urf_forward_test_0samples" / "labels.csv").sort_values("sample_id").reset_index(drop=True)
    correctness = pd.read_csv(args.fulltest_dir / "forward_final_correctness_labels.csv").sort_values("sample_id").reset_index(drop=True)
    labels["final_correctness"] = correctness["final_correctness"]
    if not np.array_equal(labels["sample_id"].to_numpy(), payload["forward"]["sample_id"].numpy()):
        raise RuntimeError("Label/sample alignment mismatch between labels.csv and delta_z_vectors.pt")

    inverse_rows: List[Dict[str, object]] = []
    direct_rows: List[Dict[str, object]] = []
    retrieval_rows: List[Dict[str, object]] = []
    grouped_rows: List[pd.DataFrame] = []
    inverse_per_sample_parts: List[pd.DataFrame] = []
    direct_per_sample_parts: List[pd.DataFrame] = []

    for object_name in ["s0", "s1", "delta_z", "delta_z_parallel", "delta_z_perp"]:
        inv_sample, inv_metrics = _matched_vs_shuffled(
            objects["forward"][object_name],
            objects["retro"][object_name],
            inverse=True,
            num_shuffles=int(args.num_shuffles),
            rng=rng,
        )
        inv_sample.insert(1, "object_name", object_name)
        inverse_per_sample_parts.append(inv_sample)
        inv_metrics["object_name"] = object_name
        inverse_rows.append(inv_metrics)

        dir_sample, dir_metrics = _matched_vs_shuffled(
            objects["forward"][object_name],
            objects["retro"][object_name],
            inverse=False,
            num_shuffles=int(args.num_shuffles),
            rng=rng,
        )
        dir_sample.insert(1, "object_name", object_name)
        direct_per_sample_parts.append(dir_sample)
        dir_metrics["object_name"] = object_name
        direct_rows.append(dir_metrics)

        for mode_name, inverse_flag in [("inverse", True), ("direct", False)]:
            fwd_ret = _retrieval_metrics(objects["forward"][object_name], objects["retro"][object_name], inverse=inverse_flag)
            fwd_ret.update({"object_name": object_name, "query_direction": "forward", "scoring_mode": mode_name})
            retrieval_rows.append(fwd_ret)
            rev_ret = _retrieval_metrics_reverse(objects["forward"][object_name], objects["retro"][object_name], inverse=inverse_flag)
            rev_ret.update({"object_name": object_name, "query_direction": "retro", "scoring_mode": mode_name})
            retrieval_rows.append(rev_ret)

    inverse_df = pd.DataFrame(inverse_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    direct_df = pd.DataFrame(direct_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    inverse_df.to_csv(out_dir / "inverse_similarity_metrics.csv", index=False)
    direct_df.to_csv(out_dir / "direct_similarity_metrics.csv", index=False)
    pd.concat(inverse_per_sample_parts, ignore_index=True).to_csv(out_dir / "inverse_similarity_per_sample.csv", index=False)
    pd.concat(direct_per_sample_parts, ignore_index=True).to_csv(out_dir / "direct_similarity_per_sample.csv", index=False)

    retrieval_df = pd.DataFrame(retrieval_rows).sort_values(["scoring_mode", "query_direction", "recall_at_1"], ascending=[True, True, False]).reset_index(drop=True)
    retrieval_df.to_csv(out_dir / "retrieval_metrics.csv", index=False)

    for object_name in ["delta_z", "delta_z_perp"]:
        for inverse_flag in (False, True):
            grouped_rows.append(
                _run_grouped_auc(
                    labels["reaction_class"],
                    objects["forward"][object_name],
                    objects["retro"][object_name],
                    group_min_size=int(args.group_min_size),
                    num_shuffles=int(args.num_shuffles),
                    rng=rng,
                    group_type="reaction_class",
                    object_name=object_name,
                    inverse=inverse_flag,
                )
            )
            grouped_rows.append(
                _run_grouped_auc(
                    labels["bond_edit_count_bucket"].astype(str),
                    objects["forward"][object_name],
                    objects["retro"][object_name],
                    group_min_size=int(args.group_min_size),
                    num_shuffles=int(args.num_shuffles),
                    rng=rng,
                    group_type="bond_edit_count_bucket",
                    object_name=object_name,
                    inverse=inverse_flag,
                )
            )
    grouped_df = pd.concat(grouped_rows, ignore_index=True)
    grouped_df[grouped_df["group_type"] == "reaction_class"].to_csv(out_dir / "grouped_cycle_by_class.csv", index=False)
    grouped_df[grouped_df["group_type"] == "bond_edit_count_bucket"].to_csv(out_dir / "grouped_cycle_by_bond_edit.csv", index=False)

    transfer_rows: List[Dict[str, object]] = []
    bond_labels = labels["bond_edit_count_bucket"].where(labels["bond_edit_count_bucket"].astype(str) != "0")
    for object_name in ["s0", "s1", "delta_z", "delta_z_perp"]:
        cls = _fit_transfer_probe(objects["forward"][object_name], labels["reaction_class"], objects["retro"][object_name], labels["reaction_class"])
        cls.update({"object_name": object_name, "task": "reaction_class"})
        transfer_rows.append(cls)

        bond = _fit_transfer_probe(objects["forward"][object_name], bond_labels, objects["retro"][object_name], bond_labels)
        bond.update({"object_name": object_name, "task": "bond_edit_count_bucket_1_2_3plus"})
        transfer_rows.append(bond)
    transfer_df = pd.DataFrame(transfer_rows)
    transfer_df.to_csv(out_dir / "cross_direction_transfer_metrics.csv", index=False)

    _plot_matched_vs_shuffled(inverse_df, direct_df, out_dir / "matched_vs_shuffled_plot.png")
    _plot_retrieval(retrieval_df, out_dir / "retrieval_comparison_plot.png")
    _plot_grouped_cycle(grouped_df, out_dir / "grouped_cycle_plot.png")

    summary = _summary_markdown(inverse_df, direct_df, retrieval_df, grouped_df, transfer_df, num_shuffles=int(args.num_shuffles))
    (out_dir / "retrieval_summary.md").write_text(summary, encoding="utf-8")
    (out_dir / "grouped_cycle_summary.md").write_text(summary, encoding="utf-8")
    (out_dir / "transfer_summary.md").write_text(summary, encoding="utf-8")
    json_dump(
        {
            "inverse_similarity_metrics": inverse_df.to_dict(orient="records"),
            "direct_similarity_metrics": direct_df.to_dict(orient="records"),
            "retrieval_metrics": retrieval_df.to_dict(orient="records"),
            "grouped_cycle_metrics": grouped_df.to_dict(orient="records"),
            "cross_direction_transfer_metrics": transfer_df.to_dict(orient="records"),
        },
        out_dir / "cycle_transport_summary.json",
    )
    print(f"Saved cycle / transport analysis to {out_dir}")


if __name__ == "__main__":
    main()
