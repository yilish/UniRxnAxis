from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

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
    compute_direction_target_similarity_batch,
    ensure_dir,
    json_dump,
    load_h5_dataset,
    load_model,
    markdown_table,
)


LAYERWISE_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_layerwise_class_readout"
FULLTEST_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_fulltest"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Layer-wise bond/correctness readout plus target-similarity analysis.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--layerwise-dir", type=Path, default=LAYERWISE_DIR)
    parser.add_argument("--fulltest-dir", type=Path, default=FULLTEST_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cv-folds", type=int, default=5)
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


def _run_stage_probe(
    pooled_hidden: torch.Tensor,
    labels: pd.Series,
    *,
    average: str,
    cv_folds: int,
    direction: str,
    stage_names: List[str],
    stage_short_names: List[str],
    task_name: str,
) -> pd.DataFrame:
    valid_mask, y_series = _encode_series(labels)
    x = pooled_hidden[valid_mask.to_numpy()].numpy()
    y = y_series.to_numpy().astype(int)
    unique, counts = pd.Series(y).value_counts().sort_index().index.to_numpy(), pd.Series(y).value_counts().to_numpy()
    if len(unique) < 2 or int(counts.min()) < 2:
        raise RuntimeError(f"Task {task_name} is degenerate for direction={direction}")
    n_splits = max(2, min(int(cv_folds), int(counts.min())))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    clf = _make_classifier()

    rows: List[Dict[str, Any]] = []
    for stage_idx, stage_name in enumerate(stage_names):
        pred = cross_val_predict(clf, x[:, stage_idx, :], y, cv=cv, method="predict")
        rows.append(
            {
                "task": task_name,
                "direction": direction,
                "stage_idx": int(stage_idx),
                "stage_name": stage_name,
                "stage_short_name": stage_short_names[stage_idx],
                "num_samples": int(x.shape[0]),
                "num_classes": int(len(unique)),
                "cv_folds": int(n_splits),
                "accuracy": float(accuracy_score(y, pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
                "macro_f1": float(f1_score(y, pred, average=average, zero_division=0)),
            }
        )
    return pd.DataFrame(rows)


def _compute_target_similarity(
    *,
    checkpoint_path: Path,
    h5_root: Path,
    device: torch.device,
) -> pd.DataFrame:
    model, cfg = load_model(checkpoint_path, device)
    dataset = load_h5_dataset("test", h5_root)
    loader = DataLoader(
        dataset,
        batch_size=int((cfg.get("eval", {}) or {}).get("batch_size", 128)),
        shuffle=False,
        num_workers=0,
    )
    rows: List[Dict[str, Any]] = []
    sample_id = 0
    for direction in ("forward", "retro"):
        for batch_cpu in loader:
            batch = _move_batch_to_device(batch_cpu, device)
            stats = compute_direction_target_similarity_batch(model, batch, direction=direction)
            batch_size = int(stats["mse_s0"].shape[0])
            for j in range(batch_size):
                rows.append(
                    {
                        "sample_id": int(sample_id + j),
                        "direction": direction,
                        "mse_s0": float(stats["mse_s0"][j].item()),
                        "mse_s1": float(stats["mse_s1"][j].item()),
                        "cos_s0": float(stats["cos_s0"][j].item()),
                        "cos_s1": float(stats["cos_s1"][j].item()),
                        "mse_delta": float(stats["mse_delta"][j].item()),
                        "cos_delta": float(stats["cos_delta"][j].item()),
                        "improved_mse": int(stats["improved_mse"][j].item()),
                        "improved_cos": int(stats["improved_cos"][j].item()),
                        "valid_positions": int(stats["valid_positions"][j].item()),
                    }
                )
            sample_id += batch_size
        sample_id = 0
    return pd.DataFrame(rows)


def _metric(df: pd.DataFrame, direction: str, stage_name: str, key: str) -> float:
    sub = df[(df["direction"] == direction) & (df["stage_name"] == stage_name)]
    return float(sub.iloc[0][key])


def main() -> None:
    args = parse_args()
    layerwise_dir = ensure_dir(args.layerwise_dir)
    fulltest_dir = ensure_dir(args.fulltest_dir)
    device = torch.device(args.device)

    payload = torch.load(layerwise_dir / "layerwise_pooled_dump.pt", map_location="cpu")

    forward_labels = pd.read_csv(DEFAULT_OUTPUT_ROOT / "uspto50k_urf_forward_test_0samples" / "labels.csv")
    retro_labels = pd.read_csv(DEFAULT_OUTPUT_ROOT / "uspto50k_urf_retro_test_0samples" / "labels.csv")
    forward_correctness = pd.read_csv(fulltest_dir / "forward_final_correctness_labels.csv")
    retro_correctness = pd.read_csv(fulltest_dir / "retro_final_correctness_labels.csv")
    class_metrics = pd.read_csv(layerwise_dir / "layerwise_reaction_class_metrics.csv")

    bond_forward = forward_labels["bond_edit_count_bucket"].where(
        forward_labels["bond_edit_count_bucket"].astype(str) != "0"
    )
    bond_retro = retro_labels["bond_edit_count_bucket"].where(
        retro_labels["bond_edit_count_bucket"].astype(str) != "0"
    )

    bond_metrics = pd.concat(
        [
            _run_stage_probe(
                payload["forward"]["pooled_hidden"],
                bond_forward,
                average="macro",
                cv_folds=int(args.cv_folds),
                direction="forward",
                stage_names=payload["forward"]["stage_names"],
                stage_short_names=payload["forward"]["stage_short_names"],
                task_name="bond_edit_count_bucket_1_2_3plus",
            ),
            _run_stage_probe(
                payload["retro"]["pooled_hidden"],
                bond_retro,
                average="macro",
                cv_folds=int(args.cv_folds),
                direction="retro",
                stage_names=payload["retro"]["stage_names"],
                stage_short_names=payload["retro"]["stage_short_names"],
                task_name="bond_edit_count_bucket_1_2_3plus",
            ),
        ],
        ignore_index=True,
    )
    bond_metrics.to_csv(layerwise_dir / "layerwise_bond_edit_count_metrics.csv", index=False)

    final_metrics = pd.concat(
        [
            _run_stage_probe(
                payload["forward"]["pooled_hidden"],
                forward_correctness["final_correctness"],
                average="macro",
                cv_folds=int(args.cv_folds),
                direction="forward",
                stage_names=payload["forward"]["stage_names"],
                stage_short_names=payload["forward"]["stage_short_names"],
                task_name="final_correctness",
            ),
            _run_stage_probe(
                payload["retro"]["pooled_hidden"],
                retro_correctness["final_correctness"],
                average="macro",
                cv_folds=int(args.cv_folds),
                direction="retro",
                stage_names=payload["retro"]["stage_names"],
                stage_short_names=payload["retro"]["stage_short_names"],
                task_name="final_correctness",
            ),
        ],
        ignore_index=True,
    )
    final_metrics.to_csv(layerwise_dir / "layerwise_final_correctness_metrics.csv", index=False)

    target_similarity_df = _compute_target_similarity(
        checkpoint_path=args.checkpoint,
        h5_root=args.h5_root,
        device=device,
    )
    target_similarity_df.to_csv(layerwise_dir / "target_similarity_per_sample.csv", index=False)

    target_summary_rows = []
    for direction in ("forward", "retro"):
        sub = target_similarity_df[target_similarity_df["direction"] == direction]
        target_summary_rows.append(
            {
                "direction": direction,
                "mse_s0_mean": float(sub["mse_s0"].mean()),
                "mse_s1_mean": float(sub["mse_s1"].mean()),
                "cos_s0_mean": float(sub["cos_s0"].mean()),
                "cos_s1_mean": float(sub["cos_s1"].mean()),
                "mse_improved_fraction": float(sub["improved_mse"].mean()),
                "cos_improved_fraction": float(sub["improved_cos"].mean()),
            }
        )
    target_summary = pd.DataFrame(target_summary_rows)
    target_summary.to_csv(layerwise_dir / "target_similarity_summary.csv", index=False)

    note_lines = [
        "# Encoder / URF Signal Note",
        "## Encoder Layers Form What?",
        "\n".join(
            [
                f"- `forward`: reaction_class macro-F1 grows from `E1={_metric(class_metrics, 'forward', 'encoder_layer_1', 'macro_f1'):.4f}` to `E8={_metric(class_metrics, 'forward', 'encoder_layer_8', 'macro_f1'):.4f}`.",
                f"- `retro`: reaction_class macro-F1 grows from `E1={_metric(class_metrics, 'retro', 'encoder_layer_1', 'macro_f1'):.4f}` to `E8={_metric(class_metrics, 'retro', 'encoder_layer_8', 'macro_f1'):.4f}`.",
                "- The encoder therefore appears to progressively organize a linearly readable reaction-class code, with the peak at the final encoder layer for both directions.",
            ]
        ),
        "## URF Step Preserves What?",
        "\n".join(
            [
                f"- `forward` target similarity: MSE `{target_summary_rows[0]['mse_s0_mean']:.4f} -> {target_summary_rows[0]['mse_s1_mean']:.4f}`, cosine `{target_summary_rows[0]['cos_s0_mean']:.4f} -> {target_summary_rows[0]['cos_s1_mean']:.4f}`.",
                f"- `retro` target similarity: MSE `{target_summary_rows[1]['mse_s0_mean']:.4f} -> {target_summary_rows[1]['mse_s1_mean']:.4f}`, cosine `{target_summary_rows[1]['cos_s0_mean']:.4f} -> {target_summary_rows[1]['cos_s1_mean']:.4f}`.",
                "- Relative to the endpoint-side target latent used by the URF objective, `S1` is more target-aligned than `S0` in both directions if MSE falls and cosine rises.",
            ]
        ),
        "## URF Step Discards Or Entangles What?",
        "\n".join(
            [
                f"- `forward` reaction_class drops from `S0={_metric(class_metrics, 'forward', 'urf_step_0', 'macro_f1'):.4f}` to `S1={_metric(class_metrics, 'forward', 'urf_step_1', 'macro_f1'):.4f}`.",
                f"- `retro` reaction_class drops from `S0={_metric(class_metrics, 'retro', 'urf_step_0', 'macro_f1'):.4f}` to `S1={_metric(class_metrics, 'retro', 'urf_step_1', 'macro_f1'):.4f}`.",
                f"- Bond-edit bucket readability also changes `forward: {_metric(bond_metrics, 'forward', 'urf_step_0', 'macro_f1'):.4f} -> {_metric(bond_metrics, 'forward', 'urf_step_1', 'macro_f1'):.4f}`, `retro: {_metric(bond_metrics, 'retro', 'urf_step_0', 'macro_f1'):.4f} -> {_metric(bond_metrics, 'retro', 'urf_step_1', 'macro_f1'):.4f}`.",
                f"- Final-correctness readability changes `forward: {_metric(final_metrics, 'forward', 'urf_step_0', 'balanced_accuracy'):.4f} -> {_metric(final_metrics, 'forward', 'urf_step_1', 'balanced_accuracy'):.4f}`, `retro: {_metric(final_metrics, 'retro', 'urf_step_0', 'balanced_accuracy'):.4f} -> {_metric(final_metrics, 'retro', 'urf_step_1', 'balanced_accuracy'):.4f}`.",
                "- On this checkpoint, `S1` appears to trade away linearly readable class structure and does not clearly convert that loss into more linearly readable bond-edit or correctness signals.",
            ]
        ),
        "## Does S1 Move Closer To Endpoint Even When Class Readability Drops?",
        "\n".join(
            [
                f"- `forward`: fraction with lower target-MSE at `S1` = `{target_summary_rows[0]['mse_improved_fraction']:.4f}`, fraction with higher target-cosine at `S1` = `{target_summary_rows[0]['cos_improved_fraction']:.4f}`.",
                f"- `retro`: fraction with lower target-MSE at `S1` = `{target_summary_rows[1]['mse_improved_fraction']:.4f}`, fraction with higher target-cosine at `S1` = `{target_summary_rows[1]['cos_improved_fraction']:.4f}`.",
                "- If these fractions are high while class readability drops, that supports the interpretation that the unified step behaves like a target-directed commitment step rather than a class-preserving one.",
            ]
        ),
    ]
    note_text = "\n\n".join(note_lines)
    (layerwise_dir / "encoder_urf_signal_note.md").write_text(note_text, encoding="utf-8")

    summary_payload = {
        "bond_edit_label_balance": {
            "forward": bond_forward.value_counts(dropna=True).sort_index().to_dict(),
            "retro": bond_retro.value_counts(dropna=True).sort_index().to_dict(),
        },
        "final_correctness_label_balance": {
            "forward": forward_correctness["final_correctness"].value_counts().sort_index().to_dict(),
            "retro": retro_correctness["final_correctness"].value_counts().sort_index().to_dict(),
        },
        "target_similarity_summary": target_summary_rows,
    }
    json_dump(summary_payload, layerwise_dir / "encoder_urf_signal_note.json")
    print(f"Saved layer-wise signal analysis to {layerwise_dir}")


if __name__ == "__main__":
    main()
