from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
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
    ensure_dir,
    extract_direction_computation_stages,
    json_dump,
    load_h5_dataset,
    load_model,
    markdown_table,
)


DEFAULT_RUN_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_layerwise_class_readout"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Layer-wise encoder readout for reaction_class on USPTO-50K full test split.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--split", type=str, default="test", choices=["test"])
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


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


def _stage_short_name(name: str) -> str:
    if name.startswith("encoder_layer_"):
        return "E" + name.split("_")[-1]
    if name == "encoder_final":
        return "EncFinal"
    if name.startswith("urf_step_"):
        return "S" + name.split("_")[-1]
    return name


def _collect_direction_dump(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    direction: str,
) -> Dict[str, Any]:
    stage_names: List[str] | None = None
    pooled_chunks: List[List[torch.Tensor]] = []
    reaction_class_chunks: List[torch.Tensor] = []

    for batch_cpu in loader:
        batch = _move_batch_to_device(batch_cpu, device)
        out = extract_direction_computation_stages(model, batch, direction=direction)
        if stage_names is None:
            stage_names = list(out["stage_names"])
            pooled_chunks = [[] for _ in stage_names]
        elif stage_names != list(out["stage_names"]):
            raise RuntimeError(f"Stage name mismatch for direction={direction}")

        for idx, pooled in enumerate(out["stage_pooled"]):
            pooled_chunks[idx].append(pooled)
        reaction_class_chunks.append(batch_cpu["rxn_type"].detach().cpu().long())

    if stage_names is None:
        raise RuntimeError(f"No batches found for split dump direction={direction}")

    pooled_by_stage = [torch.cat(chunks, dim=0) for chunks in pooled_chunks]
    pooled_tensor = torch.stack(pooled_by_stage, dim=1)  # [N, S, D]
    reaction_class = torch.cat(reaction_class_chunks, dim=0)
    return {
        "direction": direction,
        "stage_names": stage_names,
        "stage_short_names": [_stage_short_name(x) for x in stage_names],
        "pooled_hidden": pooled_tensor,
        "reaction_class": reaction_class,
        "num_samples": int(pooled_tensor.shape[0]),
        "num_stages": int(pooled_tensor.shape[1]),
        "hidden_dim": int(pooled_tensor.shape[2]),
    }


def _run_reaction_class_probe(direction_dump: Dict[str, Any], cv_folds: int) -> pd.DataFrame:
    hidden = direction_dump["pooled_hidden"].numpy()
    y = direction_dump["reaction_class"].numpy().astype(int)
    rows: List[Dict[str, Any]] = []
    unique, counts = torch.tensor(y).unique(return_counts=True)
    if int(unique.numel()) < 2 or int(counts.min().item()) < 2:
        raise RuntimeError("reaction_class labels are degenerate for layer-wise probe")
    n_splits = max(2, min(int(cv_folds), int(counts.min().item())))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    clf = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                RidgeClassifier(alpha=1.0),
            ),
        ]
    )
    for stage_idx, stage_name in enumerate(direction_dump["stage_names"]):
        x = hidden[:, stage_idx, :]
        y_pred = cross_val_predict(clf, x, y, cv=cv, method="predict")
        row = {
            "direction": direction_dump["direction"],
            "stage_idx": int(stage_idx),
            "stage_name": stage_name,
            "stage_short_name": direction_dump["stage_short_names"][stage_idx],
            "status": "ok",
            "cv_folds": int(n_splits),
            "accuracy": float(accuracy_score(y, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, y_pred)),
            "macro_f1": float(f1_score(y, y_pred, average="macro", zero_division=0)),
            "reason": None,
        }
        rows.append(row)
    return pd.DataFrame(rows)


def _plot_metrics(metrics_df: pd.DataFrame, plot_path: Path) -> None:
    df = metrics_df[metrics_df["status"] == "ok"].copy()
    stage_order = (
        df[["stage_idx", "stage_short_name"]]
        .drop_duplicates()
        .sort_values("stage_idx")
    )
    x_ticks = stage_order["stage_idx"].tolist()
    x_labels = stage_order["stage_short_name"].tolist()

    fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharex=True)
    metrics = [("balanced_accuracy", "Balanced Accuracy"), ("macro_f1", "Macro-F1")]
    colors = {"forward": "#1f77b4", "retro": "#d62728"}
    for ax, (metric_key, metric_title) in zip(axes, metrics):
        for direction in ("forward", "retro"):
            sub = df[df["direction"] == direction].sort_values("stage_idx")
            ax.plot(
                sub["stage_idx"],
                sub[metric_key],
                marker="o",
                linewidth=2,
                color=colors[direction],
                label=direction,
            )
        ax.set_title(metric_title)
        ax.set_xticks(x_ticks, x_labels, rotation=45, ha="right")
        ax.set_ylim(0.5, 0.9)
        ax.grid(True, alpha=0.3)
    axes[0].legend()
    fig.suptitle("Layer-wise Reaction-Class Readout")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _stage_metric(df: pd.DataFrame, direction: str, stage_name: str, metric: str) -> float:
    sub = df[(df["direction"] == direction) & (df["stage_name"] == stage_name)]
    if sub.empty:
        return float("nan")
    return float(sub.iloc[0][metric])


def _progressive_text(df: pd.DataFrame, direction: str) -> str:
    enc = df[
        (df["direction"] == direction)
        & (df["stage_name"].str.startswith("encoder_layer_"))
        & (df["status"] == "ok")
    ].sort_values("stage_idx")
    vals = enc["macro_f1"].tolist()
    if len(vals) < 2:
        return "insufficient encoder layers to assess progression"
    num_up = sum(1 for a, b in zip(vals[:-1], vals[1:]) if b >= a)
    if num_up >= len(vals) - 2:
        return "mostly increases through encoder depth"
    if num_up <= 2:
        return "does not show a progressive increase through encoder depth"
    return "changes non-monotonically across encoder depth"


def _summary_markdown(metrics_df: pd.DataFrame, direction_dumps: Dict[str, Dict[str, Any]]) -> str:
    summary_rows = []
    for direction in ("forward", "retro"):
        sub = metrics_df[(metrics_df["direction"] == direction) & (metrics_df["status"] == "ok")].copy()
        for _, row in sub.iterrows():
            summary_rows.append(
                [
                    direction,
                    row["stage_short_name"],
                    f"{row['accuracy']:.4f}",
                    f"{row['balanced_accuracy']:.4f}",
                    f"{row['macro_f1']:.4f}",
                ]
            )

    interp_lines: List[str] = []
    for direction in ("forward", "retro"):
        sub = metrics_df[(metrics_df["direction"] == direction) & (metrics_df["status"] == "ok")].copy()
        peak = sub.loc[sub["macro_f1"].idxmax()]
        enc_final = _stage_metric(metrics_df, direction, "encoder_final", "macro_f1")
        step1 = _stage_metric(metrics_df, direction, "urf_step_1", "macro_f1")
        interp_lines.append(
            f"- `{direction}`: reaction_class readability { _progressive_text(metrics_df, direction) }; "
            f"macro-F1 peaks at `{peak['stage_name']}` ({peak['macro_f1']:.4f}), "
            f"`encoder_final` is `{enc_final:.4f}`, and `urf_step_1` is `{step1:.4f}`."
        )
        if pd.notna(enc_final) and pd.notna(step1):
            delta = step1 - max(
                sub[sub["stage_name"].str.startswith("encoder_layer_")]["macro_f1"].max(),
                enc_final,
            )
            interp_lines.append(
                f"- `{direction}`: relative to the encoder peak, `urf_step_1` changes macro-F1 by `{delta:.4f}`."
            )

    shared_layers = direction_dumps["forward"]["num_stages"] - 3
    return "\n\n".join(
        [
            "# Layer-wise Encoder Reaction-Class Readout",
            "## Setup",
            "\n".join(
                [
                    f"- Shared encoder depth for this checkpoint: `{shared_layers}` Transformer encoder layers.",
                    "- Forward uses the reactant-side source graph as encoder input; retro uses the product-side source graph.",
                    "- Stages included: every encoder layer output, `encoder_final`, `urf_step_0` (pre-URF state), and `urf_step_1` (post-URF state).",
                    "- `encoder_final` and `urf_step_0` are expected to coincide in the current implementation because URF starts from the final encoder output.",
                    "- Probe: 5-fold cross-validated linear ridge classifier on pooled graph embeddings over the full USPTO-50K test split (`5007` samples).",
                ]
            ),
            "## Metrics",
            markdown_table(
                ["Direction", "Stage", "Accuracy", "Balanced Acc", "Macro-F1"],
                summary_rows,
            ),
            "## Interpretation",
            "\n".join(interp_lines),
            "## Questions",
            "\n".join(
                [
                    "- Reaction-class readability can now be inspected layer by layer rather than only at the encoder/URF boundary.",
                    "- The main comparison to watch is the best encoder-stage readability versus `urf_step_1`.",
                    "- Similar forward/retro curves would suggest a shared encoder-depth effect; different curves would suggest direction-specific organization before the URF bottleneck.",
                ]
            ),
        ]
    )


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    device = torch.device(args.device)
    dump_path = out_dir / "layerwise_pooled_dump.pt"
    if dump_path.exists():
        direction_dumps = torch.load(dump_path, map_location="cpu")
    else:
        model, cfg = load_model(args.checkpoint, device)
        dataset = load_h5_dataset(args.split, args.h5_root)
        loader = DataLoader(
            dataset,
            batch_size=int((cfg.get("eval", {}) or {}).get("batch_size", 128)),
            shuffle=False,
            num_workers=0,
        )
        direction_dumps = {
            direction: _collect_direction_dump(model, loader, device, direction=direction)
            for direction in ("forward", "retro")
        }
        torch.save(direction_dumps, dump_path)
    metrics_df = pd.concat(
        [
            _run_reaction_class_probe(direction_dumps["forward"], cv_folds=int(args.cv_folds)),
            _run_reaction_class_probe(direction_dumps["retro"], cv_folds=int(args.cv_folds)),
        ],
        ignore_index=True,
    )
    metrics_csv = out_dir / "layerwise_reaction_class_metrics.csv"
    metrics_df.to_csv(metrics_csv, index=False)

    _plot_metrics(metrics_df, out_dir / "layerwise_reaction_class_plot.png")
    summary_md = _summary_markdown(metrics_df, direction_dumps)
    (out_dir / "layerwise_reaction_class_summary.md").write_text(summary_md, encoding="utf-8")

    json_dump(
        {
            "checkpoint": str(args.checkpoint),
            "split": args.split,
            "num_samples": int(direction_dumps["forward"]["num_samples"]),
            "forward_stage_names": direction_dumps["forward"]["stage_names"],
            "retro_stage_names": direction_dumps["retro"]["stage_names"],
            "metrics": metrics_df.to_dict(orient="records"),
        },
        out_dir / "layerwise_reaction_class_summary.json",
    )
    print(f"Saved layer-wise class readout to {out_dir}")


if __name__ == "__main__":
    main()
