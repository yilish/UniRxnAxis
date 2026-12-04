from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_H5_ROOT,
    DEFAULT_OUTPUT_ROOT,
    compute_direction_delta_z_batch,
    ensure_dir,
    json_dump,
    load_h5_dataset,
    load_model,
    markdown_table,
)


DEFAULT_OUTPUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_delta_z_analysis"
FULLTEST_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_fulltest"
FORWARD_RUN_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_forward_test_0samples"
RETRO_RUN_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_retro_test_0samples"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze URF update displacement delta z on USPTO-50K full test split.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fulltest-dir", type=Path, default=FULLTEST_DIR)
    parser.add_argument("--forward-run-dir", type=Path, default=FORWARD_RUN_DIR)
    parser.add_argument("--retro-run-dir", type=Path, default=RETRO_RUN_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument(
        "--s0-source",
        choices=["adapted", "raw_anchor"],
        default="raw_anchor",
        help="S0 definition for delta geometry: original adapted urf_step_0 or raw unadapted anchor_enc.",
    )
    return parser.parse_args()


def _load_run_labels(run_dir: Path) -> pd.DataFrame:
    labels_path = run_dir / "labels.csv"
    if labels_path.exists():
        return pd.read_csv(labels_path)
    payload = torch.load(run_dir / "hidden_dump.pt", map_location="cpu")
    return pd.DataFrame(payload.get("records", []))


def _move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            out[key] = value.to(device, non_blocking=True)
        else:
            out[key] = value
    if "src_mask" not in out and "src_element" in out:
        out["src_mask"] = out["src_element"].eq(0)
    if "tgt_mask" not in out and "tgt_element" in out:
        out["tgt_mask"] = out["tgt_element"].eq(0)
    return out


def _make_classifier() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", RidgeClassifier(alpha=1.0)),
        ]
    )


def _encode_series(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    valid = ~pd.isna(series)
    codes = pd.Categorical(series[valid]).codes
    return valid, pd.Series(codes, index=series[valid].index)


def _collect_delta_payload(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    direction: str,
    s0_source: str,
) -> Dict[str, Any]:
    tensor_keys = [
        "s0",
        "s1",
        "z_target",
        "delta_z",
        "g",
        "delta_z_perp",
        "cosine_alignment",
        "aligned_progress",
        "delta_norm",
        "g_norm",
        "delta_perp_norm",
        "flow_positions",
    ]
    chunks: Dict[str, List[torch.Tensor]] = {k: [] for k in tensor_keys}
    sample_id = 0
    sample_ids: List[int] = []
    for batch_cpu in loader:
        batch = _move_batch_to_device(batch_cpu, device)
        out = compute_direction_delta_z_batch(model, batch, direction=direction, s0_source=s0_source)
        batch_size = int(out["s0"].shape[0])
        sample_ids.extend(range(sample_id, sample_id + batch_size))
        sample_id += batch_size
        for key in tensor_keys:
            chunks[key].append(out[key])

    payload: Dict[str, Any] = {
        "direction": direction,
        "sample_id": torch.tensor(sample_ids, dtype=torch.long),
        "s0_source": str(s0_source),
    }
    for key in tensor_keys:
        payload[key] = torch.cat(chunks[key], dim=0)
    return payload


def _run_probe(
    features: torch.Tensor,
    labels: pd.Series,
    *,
    average: str,
    cv_folds: int,
    direction: str,
    feature_name: str,
    task_name: str,
) -> Dict[str, Any]:
    valid_mask, y_series = _encode_series(labels)
    x = features[valid_mask.to_numpy()].numpy()
    y = y_series.to_numpy().astype(int)
    unique, counts = pd.Series(y).value_counts().sort_index().index.to_numpy(), pd.Series(y).value_counts().to_numpy()
    if len(unique) < 2 or int(counts.min()) < 2:
        return {
            "task": task_name,
            "direction": direction,
            "feature_name": feature_name,
            "status": "skipped",
            "reason": "degenerate_labels",
            "num_samples": int(x.shape[0]),
            "num_classes": int(len(unique)),
        }

    n_splits = max(2, min(int(cv_folds), int(counts.min())))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    clf = _make_classifier()
    pred = cross_val_predict(clf, x, y, cv=cv, method="predict")
    return {
        "task": task_name,
        "direction": direction,
        "feature_name": feature_name,
        "status": "ok",
        "reason": None,
        "num_samples": int(x.shape[0]),
        "num_classes": int(len(unique)),
        "cv_folds": int(n_splits),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average=average, zero_division=0)),
    }


def _scalar_frame(
    payload: Dict[str, Any],
    *,
    reaction_class: pd.Series,
    bond_edit_bucket: pd.Series,
    final_correctness: pd.Series,
) -> pd.DataFrame:
    delta_norm = payload["delta_norm"].numpy()
    delta_perp_norm = payload["delta_perp_norm"].numpy()
    delta_perp_fraction = delta_perp_norm / np.clip(delta_norm, 1e-8, None)
    return pd.DataFrame(
        {
            "sample_id": payload["sample_id"].numpy().astype(int),
            "direction": payload["direction"],
            "reaction_class": reaction_class.to_numpy(),
            "bond_edit_count_bucket": bond_edit_bucket.to_numpy(),
            "final_correctness": final_correctness.to_numpy(),
            "cosine_alignment": payload["cosine_alignment"].numpy(),
            "aligned_progress": payload["aligned_progress"].numpy(),
            "delta_norm": delta_norm,
            "g_norm": payload["g_norm"].numpy(),
            "delta_perp_norm": delta_perp_norm,
            "delta_perp_fraction": delta_perp_fraction,
            "flow_positions": payload["flow_positions"].numpy().astype(int),
        }
    )


def _group_summary(metrics_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for direction in ("forward", "retro"):
        sub = metrics_df[metrics_df["direction"] == direction]
        rows.append(
            {
                "group_type": "direction",
                "group_value": direction,
                "num_samples": int(len(sub)),
                "cosine_alignment_mean": float(sub["cosine_alignment"].mean()),
                "cosine_alignment_sq_mean": float((sub["cosine_alignment"] ** 2).mean()),
                "aligned_progress_mean": float(sub["aligned_progress"].mean()),
                "delta_norm_mean": float(sub["delta_norm"].mean()),
                "g_norm_mean": float(sub["g_norm"].mean()),
                "delta_perp_norm_mean": float(sub["delta_perp_norm"].mean()),
                "delta_perp_fraction_mean": float(sub["delta_perp_fraction"].mean()),
                "delta_perp_fraction_sq_mean": float((sub["delta_perp_fraction"] ** 2).mean()),
                "delta_perp_norm_over_delta_norm_mean_ratio": float(
                    sub["delta_perp_norm"].mean() / max(float(sub["delta_norm"].mean()), 1e-8)
                ),
                "per_sample_identity_error_mean": float(
                    ((sub["cosine_alignment"] ** 2) + (sub["delta_perp_fraction"] ** 2) - 1.0).mean()
                ),
            }
        )
        for group_type in ("reaction_class", "bond_edit_count_bucket", "final_correctness"):
            grouped = (
                sub.groupby(group_type, dropna=True)[
                    [
                        "cosine_alignment",
                        "aligned_progress",
                        "delta_norm",
                        "g_norm",
                        "delta_perp_norm",
                        "delta_perp_fraction",
                    ]
                ]
                .mean()
                .reset_index()
            )
            count_map = sub[group_type].value_counts(dropna=True).to_dict()
            for _, row in grouped.iterrows():
                group_value = row[group_type]
                rows.append(
                    {
                        "group_type": group_type,
                        "group_value": str(group_value),
                        "direction": direction,
                        "num_samples": int(count_map.get(group_value, 0)),
                        "cosine_alignment_mean": float(row["cosine_alignment"]),
                        "aligned_progress_mean": float(row["aligned_progress"]),
                        "delta_norm_mean": float(row["delta_norm"]),
                        "g_norm_mean": float(row["g_norm"]),
                        "delta_perp_norm_mean": float(row["delta_perp_norm"]),
                        "delta_perp_fraction_mean": float(row["delta_perp_fraction"]),
                    }
                )
    return pd.DataFrame(rows)


def _plot_alignment(metrics_df: pd.DataFrame, plot_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    colors = {"forward": "#1f77b4", "retro": "#d62728"}
    panels = [
        ("cosine_alignment", "Cosine(Δz, g)"),
        ("aligned_progress", "<Δz, g> / ||g||"),
        ("delta_perp_norm", "||Δz_perp||"),
    ]
    for ax, (key, title) in zip(axes, panels):
        data = [metrics_df.loc[metrics_df["direction"] == d, key].to_numpy() for d in ("forward", "retro")]
        bp = ax.boxplot(data, tick_labels=["forward", "retro"], patch_artist=True, showfliers=False)
        for patch, direction in zip(bp["boxes"], ("forward", "retro")):
            patch.set_facecolor(colors[direction])
            patch.set_alpha(0.5)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("URF Update Alignment Statistics")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_probe_metrics(delta_df: pd.DataFrame, perp_df: pd.DataFrame, plot_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharey=False)
    task_metric = {
        "reaction_class": ("macro_f1", "Macro-F1"),
        "bond_edit_count_bucket_1_2_3plus": ("macro_f1", "Macro-F1"),
        "final_correctness": ("balanced_accuracy", "Balanced Accuracy"),
    }
    task_order = ["reaction_class", "bond_edit_count_bucket_1_2_3plus", "final_correctness"]
    labels = ["class", "bond_edit", "correctness"]
    colors = {"forward": "#1f77b4", "retro": "#d62728"}

    for ax, df, title in zip(axes, (delta_df, perp_df), ("Δz", "Δz_perp")):
        x = list(range(len(task_order)))
        width = 0.35
        for offset, direction in zip((-width / 2, width / 2), ("forward", "retro")):
            heights = []
            for task in task_order:
                metric_key, _ = task_metric[task]
                sub = df[(df["direction"] == direction) & (df["task"] == task) & (df["status"] == "ok")]
                heights.append(float(sub.iloc[0][metric_key]) if not sub.empty else float("nan"))
            ax.bar([i + offset for i in x], heights, width=width, color=colors[direction], alpha=0.75, label=direction)
        ax.set_xticks(x, labels)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].legend()
    axes[0].set_ylabel("Probe score")
    fig.suptitle("Linear Readout on URF Update vs Orthogonal Residual")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _fmt_probe_row(df: pd.DataFrame, direction: str, task: str, metric: str) -> str:
    sub = df[(df["direction"] == direction) & (df["task"] == task) & (df["status"] == "ok")]
    if sub.empty:
        return "n/a"
    return f"{float(sub.iloc[0][metric]):.4f}"


def _summary_markdown(
    scalar_df: pd.DataFrame,
    grouped_df: pd.DataFrame,
    delta_probe_df: pd.DataFrame,
    perp_probe_df: pd.DataFrame,
    *,
    s0_source: str,
) -> str:
    direction_rows = grouped_df[grouped_df["group_type"] == "direction"].copy()
    direction_table = markdown_table(
        [
            "direction",
            "mean cos(Δz,g)",
            "mean r_perp_i",
            "ratio mean norms",
            "mean cos_i^2 + mean r_perp_i^2",
        ],
        [
            [
                "forward",
                f"{float(direction_rows[direction_rows['group_value'] == 'forward']['cosine_alignment_mean'].iloc[0]):.4f}",
                f"{float(direction_rows[direction_rows['group_value'] == 'forward']['delta_perp_fraction_mean'].iloc[0]):.4f}",
                f"{float(direction_rows[direction_rows['group_value'] == 'forward']['delta_perp_norm_over_delta_norm_mean_ratio'].iloc[0]):.4f}",
                f"{float(direction_rows[direction_rows['group_value'] == 'forward']['cosine_alignment_sq_mean'].iloc[0] + direction_rows[direction_rows['group_value'] == 'forward']['delta_perp_fraction_sq_mean'].iloc[0]):.4f}",
            ],
            [
                "retro",
                f"{float(direction_rows[direction_rows['group_value'] == 'retro']['cosine_alignment_mean'].iloc[0]):.4f}",
                f"{float(direction_rows[direction_rows['group_value'] == 'retro']['delta_perp_fraction_mean'].iloc[0]):.4f}",
                f"{float(direction_rows[direction_rows['group_value'] == 'retro']['delta_perp_norm_over_delta_norm_mean_ratio'].iloc[0]):.4f}",
                f"{float(direction_rows[direction_rows['group_value'] == 'retro']['cosine_alignment_sq_mean'].iloc[0] + direction_rows[direction_rows['group_value'] == 'retro']['delta_perp_fraction_sq_mean'].iloc[0]):.4f}",
            ],
        ],
    )
    probe_table = markdown_table(
        ["direction", "task", "Δz", "Δz_perp"],
        [
            ["forward", "reaction_class", _fmt_probe_row(delta_probe_df, "forward", "reaction_class", "macro_f1"), _fmt_probe_row(perp_probe_df, "forward", "reaction_class", "macro_f1")],
            ["forward", "bond_edit_count", _fmt_probe_row(delta_probe_df, "forward", "bond_edit_count_bucket_1_2_3plus", "macro_f1"), _fmt_probe_row(perp_probe_df, "forward", "bond_edit_count_bucket_1_2_3plus", "macro_f1")],
            ["forward", "final_correctness", _fmt_probe_row(delta_probe_df, "forward", "final_correctness", "balanced_accuracy"), _fmt_probe_row(perp_probe_df, "forward", "final_correctness", "balanced_accuracy")],
            ["retro", "reaction_class", _fmt_probe_row(delta_probe_df, "retro", "reaction_class", "macro_f1"), _fmt_probe_row(perp_probe_df, "retro", "reaction_class", "macro_f1")],
            ["retro", "bond_edit_count", _fmt_probe_row(delta_probe_df, "retro", "bond_edit_count_bucket_1_2_3plus", "macro_f1"), _fmt_probe_row(perp_probe_df, "retro", "bond_edit_count_bucket_1_2_3plus", "macro_f1")],
            ["retro", "final_correctness", _fmt_probe_row(delta_probe_df, "retro", "final_correctness", "balanced_accuracy"), _fmt_probe_row(perp_probe_df, "retro", "final_correctness", "balanced_accuracy")],
        ],
    )

    forward_cos = float(direction_rows[direction_rows["group_value"] == "forward"]["cosine_alignment_mean"].iloc[0])
    retro_cos = float(direction_rows[direction_rows["group_value"] == "retro"]["cosine_alignment_mean"].iloc[0])
    forward_class_delta = _fmt_probe_row(delta_probe_df, "forward", "reaction_class", "macro_f1")
    forward_class_perp = _fmt_probe_row(perp_probe_df, "forward", "reaction_class", "macro_f1")
    retro_class_delta = _fmt_probe_row(delta_probe_df, "retro", "reaction_class", "macro_f1")
    retro_class_perp = _fmt_probe_row(perp_probe_df, "retro", "reaction_class", "macro_f1")

    if str(s0_source) == "raw_anchor":
        s0_note = (
            "- `S0` is the pooled raw unadapted `anchor_enc`; `S1` is the pooled task-adapted URF endpoint. "
            "Thus `Δz = S1 - S0` matches the decoder-facing endpoint displacement convention."
        )
        interpretation_lead = "under the raw-anchor S0 convention"
    else:
        s0_note = (
            "- `S0` and `S1` are the pooled task-adapted endpoint-side latents corresponding to `urf_step_0` and `urf_step_1`, "
            "so `Δz = S1 - S0` and `g = z_target - S0` live in the original readout endpoint space."
        )
        interpretation_lead = "under the adapted-S0 convention"

    return "\n\n".join(
        [
            "# Delta-z Summary",
            "## Setup",
            "- Full USPTO-50K test split (`5007` samples), frozen K=1 URF checkpoint.",
            "- `z_target` is defined exactly from the current URF endpoint-alignment objective: pooled `target_enc`, with the same `flow_mask = (~target_mask) & active_mask` used in `flow_loss`.",
            s0_note,
            "- Linear probes reuse the existing analysis style: 5-fold CV with a linear ridge classifier on frozen features.",
            "## Alignment Statistics",
            "`r_perp_i` is computed per sample as `||Δz_perp_i|| / ||Δz_i||`. The identity `cos_i^2 + r_perp_i^2 = 1` holds per sample; it should not be applied to `mean(cos_i)^2 + (mean ||Δz_perp|| / mean ||Δz||)^2`, which is a different aggregation.",
            direction_table,
            "## Probe Summary",
            probe_table,
            "## Interpretation",
            f"- `Δz` alignment {interpretation_lead}: `forward {forward_cos:.4f}`, `retro {retro_cos:.4f}`.",
            f"- `Δz` itself still carries readable reaction-specific structure. For `reaction_class`, macro-F1 is `forward {forward_class_delta}` and `retro {retro_class_delta}`.",
            f"- The orthogonal residual `Δz_perp` is the more reaction-specific component if it outperforms `Δz` on a task. Here that comparison is `forward {forward_class_perp}` vs `Δz {forward_class_delta}`, `retro {retro_class_perp}` vs `Δz {retro_class_delta}` for `reaction_class`.",
            "- This analysis does not prove that the update encodes chemically causal semantics. It only shows how much of the frozen latent update is linearly explained by endpoint-directed motion versus residual task-correlated structure.",
        ]
    )


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    fulltest_dir = ensure_dir(args.fulltest_dir)
    device = torch.device(args.device)

    model, cfg = load_model(args.checkpoint, device)
    dataset = load_h5_dataset("test", args.h5_root)
    loader = DataLoader(
        dataset,
        batch_size=int((cfg.get("eval", {}) or {}).get("batch_size", 128)),
        shuffle=False,
        num_workers=0,
    )

    forward_labels = _load_run_labels(args.forward_run_dir)
    retro_labels = _load_run_labels(args.retro_run_dir)
    forward_correctness = pd.read_csv(fulltest_dir / "forward_final_correctness_labels.csv")
    retro_correctness = pd.read_csv(fulltest_dir / "retro_final_correctness_labels.csv")

    forward_payload = _collect_delta_payload(model, loader, device, direction="forward", s0_source=args.s0_source)
    retro_payload = _collect_delta_payload(model, loader, device, direction="retro", s0_source=args.s0_source)

    torch.save(
        {
            "forward": forward_payload,
            "retro": retro_payload,
            "notes": {
                "z_target_definition": "pooled target_enc under the same flow_mask used by flow_loss",
                "s0_source": str(args.s0_source),
                "s0_definition": (
                    "pooled raw unadapted anchor_enc"
                    if str(args.s0_source) == "raw_anchor"
                    else "pooled task-adapted endpoint latent for urf_step_0"
                ),
                "s1_definition": "pooled task-adapted endpoint latent for final URF step",
            },
        },
        out_dir / "delta_z_vectors.pt",
    )

    forward_scalar = _scalar_frame(
        forward_payload,
        reaction_class=forward_labels["reaction_class"],
        bond_edit_bucket=forward_labels["bond_edit_count_bucket"],
        final_correctness=forward_correctness["final_correctness"],
    )
    retro_scalar = _scalar_frame(
        retro_payload,
        reaction_class=retro_labels["reaction_class"],
        bond_edit_bucket=retro_labels["bond_edit_count_bucket"],
        final_correctness=retro_correctness["final_correctness"],
    )
    scalar_df = pd.concat([forward_scalar, retro_scalar], ignore_index=True)
    scalar_df.to_csv(out_dir / "delta_z_metrics.csv", index=False)

    grouped_df = _group_summary(scalar_df)
    grouped_df.to_csv(out_dir / "delta_z_grouped_summary.csv", index=False)

    bond_forward = forward_labels["bond_edit_count_bucket"].where(
        forward_labels["bond_edit_count_bucket"].astype(str) != "0"
    )
    bond_retro = retro_labels["bond_edit_count_bucket"].where(
        retro_labels["bond_edit_count_bucket"].astype(str) != "0"
    )

    delta_probe_rows = [
        _run_probe(forward_payload["delta_z"], forward_labels["reaction_class"], average="macro", cv_folds=int(args.cv_folds), direction="forward", feature_name="delta_z", task_name="reaction_class"),
        _run_probe(forward_payload["delta_z"], bond_forward, average="macro", cv_folds=int(args.cv_folds), direction="forward", feature_name="delta_z", task_name="bond_edit_count_bucket_1_2_3plus"),
        _run_probe(forward_payload["delta_z"], forward_correctness["final_correctness"], average="macro", cv_folds=int(args.cv_folds), direction="forward", feature_name="delta_z", task_name="final_correctness"),
        _run_probe(retro_payload["delta_z"], retro_labels["reaction_class"], average="macro", cv_folds=int(args.cv_folds), direction="retro", feature_name="delta_z", task_name="reaction_class"),
        _run_probe(retro_payload["delta_z"], bond_retro, average="macro", cv_folds=int(args.cv_folds), direction="retro", feature_name="delta_z", task_name="bond_edit_count_bucket_1_2_3plus"),
        _run_probe(retro_payload["delta_z"], retro_correctness["final_correctness"], average="macro", cv_folds=int(args.cv_folds), direction="retro", feature_name="delta_z", task_name="final_correctness"),
    ]
    delta_probe_df = pd.DataFrame(delta_probe_rows)
    delta_probe_df.to_csv(out_dir / "delta_z_probe_metrics.csv", index=False)

    perp_probe_rows = [
        _run_probe(forward_payload["delta_z_perp"], forward_labels["reaction_class"], average="macro", cv_folds=int(args.cv_folds), direction="forward", feature_name="delta_z_perp", task_name="reaction_class"),
        _run_probe(forward_payload["delta_z_perp"], bond_forward, average="macro", cv_folds=int(args.cv_folds), direction="forward", feature_name="delta_z_perp", task_name="bond_edit_count_bucket_1_2_3plus"),
        _run_probe(forward_payload["delta_z_perp"], forward_correctness["final_correctness"], average="macro", cv_folds=int(args.cv_folds), direction="forward", feature_name="delta_z_perp", task_name="final_correctness"),
        _run_probe(retro_payload["delta_z_perp"], retro_labels["reaction_class"], average="macro", cv_folds=int(args.cv_folds), direction="retro", feature_name="delta_z_perp", task_name="reaction_class"),
        _run_probe(retro_payload["delta_z_perp"], bond_retro, average="macro", cv_folds=int(args.cv_folds), direction="retro", feature_name="delta_z_perp", task_name="bond_edit_count_bucket_1_2_3plus"),
        _run_probe(retro_payload["delta_z_perp"], retro_correctness["final_correctness"], average="macro", cv_folds=int(args.cv_folds), direction="retro", feature_name="delta_z_perp", task_name="final_correctness"),
    ]
    perp_probe_df = pd.DataFrame(perp_probe_rows)
    perp_probe_df.to_csv(out_dir / "delta_z_perp_probe_metrics.csv", index=False)

    _plot_alignment(scalar_df, out_dir / "delta_z_alignment.png")
    _plot_probe_metrics(delta_probe_df, perp_probe_df, out_dir / "delta_z_probe_comparison.png")

    summary_text = _summary_markdown(
        scalar_df,
        grouped_df,
        delta_probe_df,
        perp_probe_df,
        s0_source=args.s0_source,
    )
    (out_dir / "delta_z_summary.md").write_text(summary_text, encoding="utf-8")

    json_dump(
        {
            "direction_summary": grouped_df[grouped_df["group_type"] == "direction"].to_dict(orient="records"),
            "delta_z_probe_metrics": delta_probe_df.to_dict(orient="records"),
            "delta_z_perp_probe_metrics": perp_probe_df.to_dict(orient="records"),
            "s0_source": str(args.s0_source),
        },
        out_dir / "delta_z_summary.json",
    )

    print(f"Saved delta-z analysis to {out_dir}")


if __name__ == "__main__":
    main()
