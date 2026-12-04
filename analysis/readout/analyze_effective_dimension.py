from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import DEFAULT_OUTPUT_ROOT, ensure_dir, json_dump, markdown_table  # noqa: E402


DELTA_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_delta_z_analysis"
FULLTEST_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_fulltest"
OUTPUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_effective_dimension"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Geometry / effective-dimension analysis for K=1 URF test-set latents.")
    parser.add_argument("--delta-dir", type=Path, default=DELTA_DIR)
    parser.add_argument("--fulltest-dir", type=Path, default=FULLTEST_DIR)
    parser.add_argument("--forward-label-dir", type=Path, default=DEFAULT_OUTPUT_ROOT / "uspto50k_urf_forward_test_0samples")
    parser.add_argument("--retro-label-dir", type=Path, default=DEFAULT_OUTPUT_ROOT / "uspto50k_urf_retro_test_0samples")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--knn-k", type=int, default=20)
    return parser.parse_args()


def _object_rows(payload: Dict[str, Dict[str, torch.Tensor]]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for direction in ("forward", "retro"):
        for key, short_name in (
            ("s0", "S0"),
            ("s1", "S1"),
            ("delta_z", "DeltaZ"),
            ("delta_z_perp", "DeltaZPerp"),
        ):
            rows.append(
                {
                    "object_name": f"{direction}_{key}",
                    "direction": direction,
                    "kind": key,
                    "short_name": f"{direction[0].upper()}-{short_name}",
                    "x": payload[direction][key].float(),
                    "sample_id": payload[direction]["sample_id"].long(),
                }
            )
    return rows


def _cov_eigs(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    x_centered = x - x.mean(dim=0, keepdim=True)
    cov = (x_centered.T @ x_centered) / max(1, x.shape[0] - 1)
    eigvals = torch.linalg.eigvalsh(cov).flip(0).clamp_min(0.0)
    return eigvals


def _global_metrics(
    eigvals: torch.Tensor,
    *,
    object_name: str,
    direction: str,
    kind: str,
    num_samples: int,
) -> Dict[str, object]:
    eps = 1e-12
    total = float(eigvals.sum().item())
    if total <= 0:
        ratios = torch.zeros_like(eigvals)
    else:
        ratios = eigvals / total
    p = ratios[ratios > 0]
    entropy = float((-(p * torch.log(p + eps)).sum()).item()) if p.numel() else 0.0
    effective_rank = float(math.exp(entropy))
    participation_ratio = float((total * total) / max(float((eigvals.square().sum()).item()), eps))
    cumsum = ratios.cumsum(dim=0)

    def _topk(k: int) -> float:
        return float(ratios[: min(k, ratios.numel())].sum().item())

    def _n_for(threshold: float) -> int:
        if cumsum.numel() == 0:
            return 0
        idx = int(torch.searchsorted(cumsum, torch.tensor(threshold, dtype=cumsum.dtype)).item())
        return min(idx + 1, int(cumsum.numel()))

    return {
        "object_name": object_name,
        "direction": direction,
        "kind": kind,
        "num_samples": int(num_samples),
        "feature_dim": int(eigvals.numel()),
        "trace": total,
        "effective_rank": effective_rank,
        "participation_ratio": participation_ratio,
        "top1_trace_ratio": float(ratios[0].item()) if ratios.numel() else 0.0,
        "top5_trace_ratio": _topk(5),
        "top10_trace_ratio": _topk(10),
        "n_components_80": _n_for(0.80),
        "n_components_90": _n_for(0.90),
        "n_components_95": _n_for(0.95),
    }


def _mle_local_id(x: np.ndarray, *, k: int) -> np.ndarray:
    nbrs = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", algorithm="brute", n_jobs=-1)
    nbrs.fit(x)
    distances, _ = nbrs.kneighbors(x)
    d = np.maximum(distances[:, 1:], 1e-12)
    tk = d[:, -1:]
    logs = np.log(np.maximum(tk / d[:, :-1], 1e-12))
    denom = np.maximum(logs.mean(axis=1), 1e-12)
    return 1.0 / denom


def _plot_explained_variance(spectra_df: pd.DataFrame, plot_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
    colors = {"s0": "#1f77b4", "s1": "#d62728", "delta_z": "#2ca02c", "delta_z_perp": "#ff7f0e"}
    labels = {"s0": "S0", "s1": "S1", "delta_z": "Δz", "delta_z_perp": "Δz_perp"}
    for ax, direction in zip(axes, ("forward", "retro")):
        sub = spectra_df[spectra_df["direction"] == direction]
        for kind in ("s0", "s1", "delta_z", "delta_z_perp"):
            curve = sub[sub["kind"] == kind].sort_values("component_idx")
            ax.plot(
                curve["component_idx"],
                curve["cumulative_explained_variance"],
                linewidth=2,
                color=colors[kind],
                label=labels[kind],
            )
        ax.set_title(direction)
        ax.set_xlabel("Principal component")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Cumulative explained variance")
    axes[0].legend()
    fig.suptitle("Explained Variance Curves")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_effective_rank(global_df: pd.DataFrame, plot_path: Path) -> None:
    order = ["s0", "s1", "delta_z", "delta_z_perp"]
    labels = ["S0", "S1", "Δz", "Δz_perp"]
    colors = {"forward": "#1f77b4", "retro": "#d62728"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    metrics = [("effective_rank", "Effective Rank"), ("participation_ratio", "Participation Ratio")]
    x = np.arange(len(order))
    width = 0.35
    for ax, (key, title) in zip(axes, metrics):
        for offset, direction in zip((-width / 2, width / 2), ("forward", "retro")):
            sub = global_df[global_df["direction"] == direction].set_index("kind")
            heights = [float(sub.loc[k, key]) for k in order]
            ax.bar(x + offset, heights, width=width, color=colors[direction], alpha=0.8, label=direction)
        ax.set_title(title)
        ax.set_xticks(x, labels)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_local_id(local_df: pd.DataFrame, plot_path: Path) -> None:
    overall = local_df[local_df["group_type"] == "overall"].copy()
    order = ["s0", "s1", "delta_z", "delta_z_perp"]
    labels = ["S0", "S1", "Δz", "Δz_perp"]
    colors = {"forward": "#1f77b4", "retro": "#d62728"}
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(order))
    width = 0.35
    for offset, direction in zip((-width / 2, width / 2), ("forward", "retro")):
        sub = overall[overall["direction"] == direction].set_index("kind")
        heights = [float(sub.loc[k, "local_id_mean"]) for k in order]
        ax.bar(x + offset, heights, width=width, color=colors[direction], alpha=0.8, label=direction)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mean local ID")
    ax.set_title("Mean Local Intrinsic Dimension")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _summary_markdown(global_df: pd.DataFrame, local_df: pd.DataFrame, knn_k: int) -> str:
    overall_local = local_df[local_df["group_type"] == "overall"].copy()
    correctness_local = local_df[local_df["group_type"] == "final_correctness"].copy()

    def _g(direction: str, kind: str, metric: str) -> float:
        return float(global_df[(global_df["direction"] == direction) & (global_df["kind"] == kind)].iloc[0][metric])

    def _l(direction: str, kind: str) -> float:
        return float(overall_local[(overall_local["direction"] == direction) & (overall_local["kind"] == kind)].iloc[0]["local_id_mean"])

    def _lc(direction: str, kind: str, correctness: str) -> float:
        sub = correctness_local[
            (correctness_local["direction"] == direction)
            & (correctness_local["kind"] == kind)
            & (correctness_local["group_value"] == correctness)
        ]
        return float(sub.iloc[0]["local_id_mean"])

    table = markdown_table(
        [
            "object",
            "eff_rank",
            "participation_ratio",
            "top1/trace",
            "top10/trace",
            "mean_local_ID",
        ],
        [
            ["forward S0", f"{_g('forward', 's0', 'effective_rank'):.2f}", f"{_g('forward', 's0', 'participation_ratio'):.2f}", f"{_g('forward', 's0', 'top1_trace_ratio'):.4f}", f"{_g('forward', 's0', 'top10_trace_ratio'):.4f}", f"{_l('forward', 's0'):.2f}"],
            ["forward S1", f"{_g('forward', 's1', 'effective_rank'):.2f}", f"{_g('forward', 's1', 'participation_ratio'):.2f}", f"{_g('forward', 's1', 'top1_trace_ratio'):.4f}", f"{_g('forward', 's1', 'top10_trace_ratio'):.4f}", f"{_l('forward', 's1'):.2f}"],
            ["retro S0", f"{_g('retro', 's0', 'effective_rank'):.2f}", f"{_g('retro', 's0', 'participation_ratio'):.2f}", f"{_g('retro', 's0', 'top1_trace_ratio'):.4f}", f"{_g('retro', 's0', 'top10_trace_ratio'):.4f}", f"{_l('retro', 's0'):.2f}"],
            ["retro S1", f"{_g('retro', 's1', 'effective_rank'):.2f}", f"{_g('retro', 's1', 'participation_ratio'):.2f}", f"{_g('retro', 's1', 'top1_trace_ratio'):.4f}", f"{_g('retro', 's1', 'top10_trace_ratio'):.4f}", f"{_l('retro', 's1'):.2f}"],
            ["forward Δz", f"{_g('forward', 'delta_z', 'effective_rank'):.2f}", f"{_g('forward', 'delta_z', 'participation_ratio'):.2f}", f"{_g('forward', 'delta_z', 'top1_trace_ratio'):.4f}", f"{_g('forward', 'delta_z', 'top10_trace_ratio'):.4f}", f"{_l('forward', 'delta_z'):.2f}"],
            ["forward Δz_perp", f"{_g('forward', 'delta_z_perp', 'effective_rank'):.2f}", f"{_g('forward', 'delta_z_perp', 'participation_ratio'):.2f}", f"{_g('forward', 'delta_z_perp', 'top1_trace_ratio'):.4f}", f"{_g('forward', 'delta_z_perp', 'top10_trace_ratio'):.4f}", f"{_l('forward', 'delta_z_perp'):.2f}"],
            ["retro Δz", f"{_g('retro', 'delta_z', 'effective_rank'):.2f}", f"{_g('retro', 'delta_z', 'participation_ratio'):.2f}", f"{_g('retro', 'delta_z', 'top1_trace_ratio'):.4f}", f"{_g('retro', 'delta_z', 'top10_trace_ratio'):.4f}", f"{_l('retro', 'delta_z'):.2f}"],
            ["retro Δz_perp", f"{_g('retro', 'delta_z_perp', 'effective_rank'):.2f}", f"{_g('retro', 'delta_z_perp', 'participation_ratio'):.2f}", f"{_g('retro', 'delta_z_perp', 'top1_trace_ratio'):.4f}", f"{_g('retro', 'delta_z_perp', 'top10_trace_ratio'):.4f}", f"{_l('retro', 'delta_z_perp'):.2f}"],
        ],
    )

    f_s0_er, f_s1_er = _g("forward", "s0", "effective_rank"), _g("forward", "s1", "effective_rank")
    f_s0_pr, f_s1_pr = _g("forward", "s0", "participation_ratio"), _g("forward", "s1", "participation_ratio")
    f_s0_t1, f_s1_t1 = _g("forward", "s0", "top1_trace_ratio"), _g("forward", "s1", "top1_trace_ratio")
    f_s0_lid, f_s1_lid = _l("forward", "s0"), _l("forward", "s1")

    r_s0_er, r_s1_er = _g("retro", "s0", "effective_rank"), _g("retro", "s1", "effective_rank")
    r_s0_pr, r_s1_pr = _g("retro", "s0", "participation_ratio"), _g("retro", "s1", "participation_ratio")
    r_s0_t1, r_s1_t1 = _g("retro", "s0", "top1_trace_ratio"), _g("retro", "s1", "top1_trace_ratio")
    r_s0_lid, r_s1_lid = _l("retro", "s0"), _l("retro", "s1")

    f_dz_er, f_perp_er = _g("forward", "delta_z", "effective_rank"), _g("forward", "delta_z_perp", "effective_rank")
    r_dz_er, r_perp_er = _g("retro", "delta_z", "effective_rank"), _g("retro", "delta_z_perp", "effective_rank")
    f_dz_lid, f_perp_lid = _l("forward", "delta_z"), _l("forward", "delta_z_perp")
    r_dz_lid, r_perp_lid = _l("retro", "delta_z"), _l("retro", "delta_z_perp")

    f_wrong_perp, f_right_perp = _lc("forward", "delta_z_perp", "0"), _lc("forward", "delta_z_perp", "1")
    r_wrong_perp, r_right_perp = _lc("retro", "delta_z_perp", "0"), _lc("retro", "delta_z_perp", "1")

    def _endpoint_sentence(direction: str, s0_er: float, s1_er: float, s0_pr: float, s1_pr: float, s0_t1: float, s1_t1: float, s0_lid: float, s1_lid: float) -> str:
        er_delta = s1_er - s0_er
        pr_delta = s1_pr - s0_pr
        top1_delta = s1_t1 - s0_t1
        lid_delta = s1_lid - s0_lid
        if er_delta < 0 and pr_delta < 0 and top1_delta > 0:
            label = "geometric compaction/collapse"
            strength = "strong" if abs(er_delta) / max(s0_er, 1e-12) > 0.4 else "mild"
            interp = f"That is a {strength} collapse-like endpoint geometry."
        elif er_delta > 0 and pr_delta > 0 and top1_delta < 0:
            label = "spread/reorganization"
            interp = "That is more consistent with reorganization than collapse."
        else:
            label = "mixed reorganization"
            interp = "That is mixed geometry rather than a clean collapse/spread story."
        lid_word = "drops" if lid_delta < 0 else "rises"
        return (
            f"- `{direction} S1` shows {label}. From `S0 -> S1`, effective rank changes "
            f"`{s0_er:.2f} -> {s1_er:.2f}`, participation ratio `{s0_pr:.2f} -> {s1_pr:.2f}`, "
            f"and top-1 variance share `{s0_t1:.4f} -> {s1_t1:.4f}`; mean local ID {lid_word} "
            f"`{s0_lid:.2f} -> {s1_lid:.2f}`. {interp}"
        )

    return "\n\n".join(
        [
            "# Geometry Summary",
            "## Setup",
            "- Objects analyzed: forward/retro `S0`, `S1`, `Δz`, `Δz_perp` on the full USPTO-50K test split (`5007` samples).",
            "- Global geometry uses the covariance spectrum of centered features.",
            "- Effective rank: `exp(H(p))`, where `p_i = λ_i / sum_j λ_j`.",
            "- Participation ratio: `(sum_i λ_i)^2 / sum_i λ_i^2`.",
            f"- Local intrinsic dimension uses the Levina-Bickel kNN MLE estimator with `k={knn_k}`: `m(x)^-1 = (1/(k-1)) * sum_j log(T_k(x)/T_j(x))`.",
            "## Core Metrics",
            table,
            "## Answers",
            _endpoint_sentence("forward", f_s0_er, f_s1_er, f_s0_pr, f_s1_pr, f_s0_t1, f_s1_t1, f_s0_lid, f_s1_lid),
            _endpoint_sentence("retro", r_s0_er, r_s1_er, r_s0_pr, r_s1_pr, r_s0_t1, r_s1_t1, r_s0_lid, r_s1_lid),
            f"- `Δz_perp` occupies a much richer subspace than the full `Δz` in both directions. Forward: effective rank `{f_dz_er:.2f} -> {f_perp_er:.2f}`, mean local ID `{f_dz_lid:.2f} -> {f_perp_lid:.2f}`. Retro: effective rank `{r_dz_er:.2f} -> {r_perp_er:.2f}`, mean local ID `{r_dz_lid:.2f} -> {r_perp_lid:.2f}`. This supports the idea that the parallel update is low-dimensional commitment, while the residual carries higher-dimensional steering structure.",
            "- The geometry therefore supports `commitment + steering` better than either a pure collapse story or a pure isotropic reorganization story. The shared update direction is low-rank and anisotropic; the residual is much broader.",
            f"- The retro geometry only partially explains why the residual is more functionally important there. Retro does **not** have the larger residual subspace globally; forward `Δz_perp` is actually broader by these rank-like metrics. What retro does show is that `S1` itself stays less collapsed than forward `S1`, which is consistent with a decode path that remains more sensitive to structured residual steering.",
            f"- Grouped local-ID summaries by final correctness are not especially clean. For `Δz_perp`, wrong samples have slightly higher local ID than correct samples in both directions (forward `{f_wrong_perp:.2f}` vs `{f_right_perp:.2f}`, retro `{r_wrong_perp:.2f}` vs `{r_right_perp:.2f}`), so local dimensionality alone should not be read as a success signal.",
            "- Geometry should be treated as supporting evidence only: higher effective dimension does not by itself imply more semantic richness or better chemistry.",
        ]
    )


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)

    delta_payload = torch.load(args.delta_dir / "delta_z_vectors.pt", map_location="cpu")
    forward_labels = pd.read_csv(args.forward_label_dir / "labels.csv")
    retro_labels = pd.read_csv(args.retro_label_dir / "labels.csv")
    forward_correctness = pd.read_csv(args.fulltest_dir / "forward_final_correctness_labels.csv")
    retro_correctness = pd.read_csv(args.fulltest_dir / "retro_final_correctness_labels.csv")

    label_frames = {
        "forward": pd.DataFrame(
            {
                "sample_id": forward_labels["sample_id"],
                "reaction_class": forward_labels["reaction_class"],
                "final_correctness": forward_correctness["final_correctness"],
            }
        ),
        "retro": pd.DataFrame(
            {
                "sample_id": retro_labels["sample_id"],
                "reaction_class": retro_labels["reaction_class"],
                "final_correctness": retro_correctness["final_correctness"],
            }
        ),
    }

    objects = _object_rows(delta_payload)
    global_rows: List[Dict[str, object]] = []
    spectra_rows: List[Dict[str, object]] = []
    local_rows: List[Dict[str, object]] = []
    local_id_payload: Dict[str, List[float]] = {}

    for obj in objects:
        x = obj["x"]
        eigvals = _cov_eigs(x)
        global_rows.append(
            _global_metrics(
                eigvals,
                object_name=str(obj["object_name"]),
                direction=str(obj["direction"]),
                kind=str(obj["kind"]),
                num_samples=int(x.shape[0]),
            )
        )
        ratios = eigvals / eigvals.sum().clamp_min(1e-12)
        cumsum = ratios.cumsum(dim=0)
        for idx in range(int(eigvals.numel())):
            spectra_rows.append(
                {
                    "object_name": obj["object_name"],
                    "direction": obj["direction"],
                    "kind": obj["kind"],
                    "component_idx": idx + 1,
                    "eigenvalue": float(eigvals[idx].item()),
                    "explained_variance_ratio": float(ratios[idx].item()),
                    "cumulative_explained_variance": float(cumsum[idx].item()),
                }
            )

        local_id = _mle_local_id(x.numpy().astype(np.float64), k=int(args.knn_k))
        local_id_payload[str(obj["object_name"])] = local_id.tolist()

        labels = label_frames[str(obj["direction"])].copy()
        labels = labels.sort_values("sample_id").reset_index(drop=True)
        if not np.array_equal(labels["sample_id"].to_numpy(), obj["sample_id"].numpy()):
            raise RuntimeError(f"Label alignment mismatch for {obj['object_name']}")
        labels["local_id"] = local_id

        for group_type, group_col in (("overall", None), ("final_correctness", "final_correctness"), ("reaction_class", "reaction_class")):
            if group_col is None:
                subsets = [("all", labels)]
            else:
                subsets = [(str(v), sub) for v, sub in labels.groupby(group_col, dropna=True)]
            for group_value, sub in subsets:
                vals = sub["local_id"].to_numpy()
                local_rows.append(
                    {
                        "object_name": obj["object_name"],
                        "direction": obj["direction"],
                        "kind": obj["kind"],
                        "group_type": group_type,
                        "group_value": group_value,
                        "num_samples": int(len(vals)),
                        "local_id_mean": float(np.mean(vals)),
                        "local_id_std": float(np.std(vals)),
                        "local_id_median": float(np.median(vals)),
                    }
                )

    global_df = pd.DataFrame(global_rows).sort_values(["direction", "kind"]).reset_index(drop=True)
    spectra_df = pd.DataFrame(spectra_rows)
    local_df = pd.DataFrame(local_rows).sort_values(["direction", "kind", "group_type", "group_value"]).reset_index(drop=True)

    global_df.to_csv(out_dir / "global_dimension_metrics.csv", index=False)
    spectra_df.to_csv(out_dir / "eigenvalue_spectra.csv", index=False)
    local_df.to_csv(out_dir / "local_id_metrics.csv", index=False)

    _plot_explained_variance(spectra_df, out_dir / "explained_variance_curves.png")
    _plot_effective_rank(global_df, out_dir / "effective_rank_comparison.png")
    _plot_local_id(local_df, out_dir / "local_id_comparison.png")

    summary_text = _summary_markdown(global_df, local_df, int(args.knn_k))
    (out_dir / "geometry_summary.md").write_text(summary_text, encoding="utf-8")
    json_dump(
        {
            "global_dimension_metrics": global_df.to_dict(orient="records"),
            "local_id_overall": local_df[local_df["group_type"] == "overall"].to_dict(orient="records"),
        },
        out_dir / "geometry_summary.json",
    )
    json_dump(
        {
            "knn_k": int(args.knn_k),
            "per_object_local_id": local_id_payload,
        },
        out_dir / "local_id_payload.json",
    )
    print(f"Saved effective-dimension analysis to {out_dir}")


if __name__ == "__main__":
    main()
