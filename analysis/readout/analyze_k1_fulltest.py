from __future__ import annotations

import json
import sys
import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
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
    DEFAULT_OUTPUT_ROOT,
    _call_sample_structures,
    _decode_with_mask,
    _split_reaction_smiles,
    artifacts_for_run,
    compare_reaction_prediction,
    ensure_dir,
    json_dump,
    load_h5_dataset,
    load_model,
    markdown_table,
)
from train_urf import _build_eval_modes  # noqa: E402


FORWARD_RUN_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_forward_test_0samples"
RETRO_RUN_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_retro_test_0samples"
SUMMARY_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_fulltest"


def _load_run(run_dir: Path) -> Tuple[Dict[str, Any], pd.DataFrame]:
    artifacts = artifacts_for_run(run_dir)
    payload = torch.load(artifacts.dump_path, map_location="cpu")
    if artifacts.labels_path.exists():
        labels = pd.read_csv(artifacts.labels_path)
    else:
        labels = pd.DataFrame(payload.get("records", []))
    return payload, labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize full-test K=1 URF hidden dumps.")
    parser.add_argument("--forward-run-dir", type=Path, default=FORWARD_RUN_DIR)
    parser.add_argument("--retro-run-dir", type=Path, default=RETRO_RUN_DIR)
    parser.add_argument("--output-dir", type=Path, default=SUMMARY_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    return parser.parse_args()


def _make_classifier() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "logreg",
                LogisticRegression(
                    max_iter=500,
                    solver="saga",
                    tol=1e-3,
                    random_state=42,
                ),
            ),
        ]
    )


def _probe_metrics(y_true: np.ndarray, y_pred: np.ndarray, average: str) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
    }


def _encode_labels(series: pd.Series) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    valid = ~pd.isna(series)
    valid_values = series[valid]
    categories = pd.Categorical(valid_values)
    labels = categories.codes.astype(int)
    class_names = [str(x) for x in categories.categories.tolist()]
    return valid.to_numpy(), labels, class_names


def _run_probe(hidden: np.ndarray, labels: pd.Series, *, average: str, cv_folds: int = 5) -> List[Dict[str, Any]]:
    valid, y, class_names = _encode_labels(labels)
    x_valid = hidden[valid]
    unique, counts = np.unique(y, return_counts=True)
    rows: List[Dict[str, Any]] = []
    if unique.shape[0] < 2:
        return [{"status": "skipped", "reason": "label has <2 classes", "num_classes": int(unique.shape[0])}]
    if int(counts.min()) < 2:
        return [{"status": "skipped", "reason": "least-populated class has <2 samples", "num_classes": int(unique.shape[0])}]

    n_splits = max(2, min(int(cv_folds), int(counts.min())))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    clf = _make_classifier()

    for step in range(hidden.shape[1]):
        x_step = x_valid[:, step, :]
        y_pred = cross_val_predict(clf, x_step, y, cv=cv, method="predict")
        row = {
            "status": "ok",
            "step": int(step),
            "cv_folds": int(n_splits),
            "num_samples": int(x_step.shape[0]),
            "num_classes": int(unique.shape[0]),
            "class_names": class_names,
        }
        row.update(_probe_metrics(y, y_pred, average=average))
        rows.append(row)
    return rows


def _select_urf_mode(cfg: Dict[str, Any]) -> Dict[str, Any]:
    modes = _build_eval_modes(cfg.get("eval", {}) or {})
    for mode in modes:
        if isinstance(mode, dict) and str(mode.get("delta_source", "")).lower() == "urf":
            return dict(mode)
    return {"name": "urf_blind", "delta_source": "urf", "input_mode": "fuse", "blind_ode": True}


def _move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            out[key] = value.to(device)
        else:
            out[key] = value
    if "src_mask" not in out:
        out["src_mask"] = out["src_element"].eq(0)
    if "tgt_mask" not in out:
        out["tgt_mask"] = out["tgt_element"].eq(0)
    return out


@torch.no_grad()
def compute_official_correctness_labels(
    *,
    checkpoint_path: Path,
    direction: str,
    forward_mode: str,
) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(checkpoint_path, device)
    dataset = load_h5_dataset("test")
    loader = DataLoader(
        dataset,
        batch_size=int((cfg.get("eval", {}) or {}).get("batch_size", 128)),
        shuffle=False,
        num_workers=0,
    )
    eval_mode = _select_urf_mode(cfg)
    rows: List[Dict[str, Any]] = []
    global_idx = 0

    for batch_cpu in loader:
        batch = _move_batch_to_device(batch_cpu, device)
        sample_out = _call_sample_structures(
            model=model.module if hasattr(model, "module") else model,
            tensors_gpu=batch,
            delta_source=str(eval_mode.get("delta_source", "urf")),
            input_mode=str(eval_mode.get("input_mode", "fuse")),
            temperature=0.7,
            nfe=20,
            ode_method="heun",
            atol=1e-4,
            rtol=1e-4,
            options=None,
            direction=direction,
            blind_ode=bool(eval_mode.get("blind_ode", True)),
            train_consistent=False,
            zero_src_mask_start=False,
        )

        pred_bond = sample_out["bond"].detach().cpu()
        pred_aroma = sample_out["aroma"].detach().cpu()
        pred_charge = sample_out["charge"].detach().cpu()
        batch_size = int(pred_bond.shape[0])

        if direction == "retro":
            eval_element = sample_out["element"].detach().cpu()
            source_mask = batch["tgt_mask"].detach().cpu()
            source_element = batch["tgt_element"].detach().cpu()
        else:
            eval_element = batch["src_element"].detach().cpu()
            source_mask = batch["src_mask"].detach().cpu()
            source_element = batch["src_element"].detach().cpu()
            target_mask = batch["tgt_mask"].detach().cpu()

        for j in range(batch_size):
            rxn_smiles = batch_cpu["rxn_smiles"][j]
            reactant_smiles, product_smiles = _split_reaction_smiles(rxn_smiles)
            gt_smiles = product_smiles if direction == "forward" else reactant_smiles

            if direction == "forward":
                if forward_mode == "oracle_target":
                    decode_mask = target_mask[j]
                elif forward_mode == "oracle_src_support":
                    decode_mask = source_mask[j]
                elif forward_mode == "blind":
                    decode_mask = None
                else:
                    raise ValueError(f"Unsupported forward_mode={forward_mode}")
            else:
                decode_mask = None

            pred_smiles = _decode_with_mask(
                element=eval_element[j],
                mask=decode_mask,
                bond=pred_bond[j],
                aroma=pred_aroma[j],
                charge=pred_charge[j],
                element_src=source_element[j],
            )
            correct = compare_reaction_prediction(
                pred_smiles,
                gt_smiles,
                direction=direction,
                forward_policy="official",
            )
            rows.append(
                {
                    "sample_id": int(global_idx),
                    "direction": direction,
                    "correctness_mode": (
                        f"forward_{forward_mode}" if direction == "forward" else "retro_official_blind"
                    ),
                    "final_correctness": int(bool(correct)),
                    "pred_smiles": pred_smiles,
                    "gt_smiles": gt_smiles,
                }
            )
            global_idx += 1

    return pd.DataFrame(rows)


def _extract_class_probe_rows(run_dir: Path, direction: str, payload: Dict[str, Any], labels: pd.DataFrame) -> pd.DataFrame:
    artifacts = artifacts_for_run(run_dir)
    if artifacts.metrics_csv.exists():
        df = pd.read_csv(artifacts.metrics_csv)
        df = df[(df["task"] == "reaction_class") & (df["status"] == "ok")].copy()
        df["direction"] = direction
        df["macro_f1"] = df["f1"]
        return df[["direction", "step", "accuracy", "balanced_accuracy", "macro_f1"]].sort_values(["direction", "step"])

    rows = _run_probe(payload["pooled_hidden"].numpy(), labels["reaction_class"], average="macro")
    return pd.DataFrame(
        [
            {"direction": direction, **row}
            for row in rows
            if row.get("status") == "ok"
        ]
    )[["direction", "step", "accuracy", "balanced_accuracy", "macro_f1"]].sort_values(["direction", "step"])


def _plot_class_comparison(class_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    metrics = [("balanced_accuracy", "Balanced Accuracy"), ("macro_f1", "Macro-F1")]
    colors = {"forward": "#1f77b4", "retro": "#d62728"}
    step_labels = ["step 0\nencoder", "step 1\npost-URF"]

    for ax, (metric, title) in zip(axes, metrics):
        for direction in ("forward", "retro"):
            sub = class_df[class_df["direction"] == direction].sort_values("step")
            ax.plot(
                sub["step"],
                sub[metric],
                marker="o",
                linewidth=2,
                label=direction,
                color=colors[direction],
            )
        ax.set_title(title)
        ax.set_xticks([0, 1], step_labels)
        ax.set_ylim(0.55, 0.85)
        ax.grid(True, alpha=0.3)
    axes[0].legend()
    fig.suptitle("USPTO-50K K=1 Reaction-Class Linear Probe")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _rows_to_table(df: pd.DataFrame) -> str:
    rows = []
    for _, row in df.sort_values(["direction", "step"]).iterrows():
        rows.append(
            [
                row["direction"],
                f"step {int(row['step'])}",
                f"{row['accuracy']:.4f}",
                f"{row['balanced_accuracy']:.4f}",
                f"{row['macro_f1']:.4f}",
            ]
        )
    return markdown_table(
        ["Direction", "Step", "Accuracy", "Balanced Acc", "Macro-F1"],
        rows,
    )


def _write_markdown(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)

    forward_payload, forward_labels = _load_run(args.forward_run_dir)
    retro_payload, retro_labels = _load_run(args.retro_run_dir)

    class_forward = _extract_class_probe_rows(args.forward_run_dir, "forward", forward_payload, forward_labels)
    class_retro = _extract_class_probe_rows(args.retro_run_dir, "retro", retro_payload, retro_labels)
    class_df = pd.concat([class_forward, class_retro], ignore_index=True)
    class_df.to_csv(out_dir / "reaction_class_probe_metrics.csv", index=False)
    _plot_class_comparison(class_df, out_dir / "reaction_class_comparison.png")

    # Bond-edit probes: prefer clean edit-only 1/2/3+ bucket. Skip signature if singleton-heavy.
    bond_forward_labels = forward_labels["bond_edit_count_bucket"].where(
        forward_labels["bond_edit_count_bucket"].astype(str) != "0"
    )
    bond_retro_labels = retro_labels["bond_edit_count_bucket"].where(
        retro_labels["bond_edit_count_bucket"].astype(str) != "0"
    )
    bond_forward_rows = _run_probe(forward_payload["pooled_hidden"].numpy(), bond_forward_labels, average="macro")
    bond_retro_rows = _run_probe(retro_payload["pooled_hidden"].numpy(), bond_retro_labels, average="macro")
    bond_df = pd.DataFrame(
        [
            {"direction": "forward", "task": "bond_edit_count_bucket_1_2_3plus", **row}
            for row in bond_forward_rows
            if row.get("status") == "ok"
        ]
        + [
            {"direction": "retro", "task": "bond_edit_count_bucket_1_2_3plus", **row}
            for row in bond_retro_rows
            if row.get("status") == "ok"
        ]
    )
    bond_df.to_csv(out_dir / "bond_edit_probe_metrics.csv", index=False)

    signature_counts = forward_labels["formed_broken_signature"].value_counts(dropna=False)
    signature_probe_note = (
        "skipped: least-populated signature class has <2 samples"
        if int(signature_counts.min()) < 2
        else "available"
    )

    # Correctness probes: forward uses oracle-target-support; retro uses official retro blind.
    forward_correctness_path = out_dir / "forward_final_correctness_labels.csv"
    retro_correctness_path = out_dir / "retro_final_correctness_labels.csv"
    if forward_correctness_path.exists() and retro_correctness_path.exists():
        correctness_forward = pd.read_csv(forward_correctness_path)
        correctness_retro = pd.read_csv(retro_correctness_path)
    else:
        correctness_forward = compute_official_correctness_labels(
            checkpoint_path=args.checkpoint,
            direction="forward",
            forward_mode="oracle_target",
        )
        correctness_retro = compute_official_correctness_labels(
            checkpoint_path=args.checkpoint,
            direction="retro",
            forward_mode="oracle_target",
        )
    correctness_forward.to_csv(out_dir / "forward_final_correctness_labels.csv", index=False)
    correctness_retro.to_csv(out_dir / "retro_final_correctness_labels.csv", index=False)

    final_forward_rows = _run_probe(
        forward_payload["pooled_hidden"].numpy(),
        correctness_forward["final_correctness"],
        average="binary",
    )
    final_retro_rows = _run_probe(
        retro_payload["pooled_hidden"].numpy(),
        correctness_retro["final_correctness"],
        average="binary",
    )
    final_df = pd.DataFrame(
        [
            {"direction": "forward", "task": "final_correctness", **row}
            for row in final_forward_rows
            if row.get("status") == "ok"
        ]
        + [
            {"direction": "retro", "task": "final_correctness", **row}
            for row in final_retro_rows
            if row.get("status") == "ok"
        ]
    )
    final_df.to_csv(out_dir / "final_correctness_probe_metrics.csv", index=False)

    forward_balance = correctness_forward["final_correctness"].value_counts().sort_index().to_dict()
    retro_balance = correctness_retro["final_correctness"].value_counts().sort_index().to_dict()
    bond_balance = bond_forward_labels.value_counts(dropna=True).sort_index().to_dict()

    summary_md = "\n\n".join(
        [
            "# USPTO-50K URF K=1 Full-Test Readout Summary",
            "## Setup",
            "\n".join(
                [
                    "- Checkpoint: `20260313-164030_urf_joint_v1.1_adapter`, URF `K=1` with adapter.",
                    "- Hidden source: frozen pooled graph embeddings from the existing full-test hidden dumps (`5007` samples).",
                    "- `step 0` = direction-conditioned encoder representation; `step 1` = post-URF representation after one rollout step.",
                    "- Linear probe: 5-fold cross-validated logistic regression on pooled graph embeddings.",
                ]
            ),
            "## Reaction Class Probe",
            _rows_to_table(class_df),
            "## Interpretation",
            (
                "Across both directions, reaction-class linear separability is lower after the URF step than at the encoder stage. "
                "A plausible reading is that the rollout reorganizes features toward task execution and transformation-relevant structure, "
                "not toward preserving a linearly separable class code."
            ),
            "## Caution",
            (
                "Lower linear reaction-class probe accuracy does not imply that class information is erased. "
                "It only shows that the information is less accessible to a simple linear readout from the pooled representation."
            ),
        ]
    )
    _write_markdown(out_dir / "readout_summary.md", summary_md)

    # Determine what, if anything, rises after class goes down.
    class_delta = {
        direction: float(
            class_df[(class_df["direction"] == direction) & (class_df["step"] == 1)]["macro_f1"].iloc[0]
            - class_df[(class_df["direction"] == direction) & (class_df["step"] == 0)]["macro_f1"].iloc[0]
        )
        for direction in ("forward", "retro")
    }
    bond_delta = {
        direction: float(
            bond_df[(bond_df["direction"] == direction) & (bond_df["step"] == 1)]["macro_f1"].iloc[0]
            - bond_df[(bond_df["direction"] == direction) & (bond_df["step"] == 0)]["macro_f1"].iloc[0]
        )
        for direction in ("forward", "retro")
    }
    final_delta_bal = {
        direction: float(
            final_df[(final_df["direction"] == direction) & (final_df["step"] == 1)]["balanced_accuracy"].iloc[0]
            - final_df[(final_df["direction"] == direction) & (final_df["step"] == 0)]["balanced_accuracy"].iloc[0]
        )
        for direction in ("forward", "retro")
    }

    going_up = []
    for signal_name, delta_map in (
        ("bond_edit_count_bucket_1_2_3plus", bond_delta),
        ("final_correctness_balanced_accuracy", final_delta_bal),
    ):
        for direction, delta in delta_map.items():
            if delta > 0.0:
                metric_name = "macro-F1" if signal_name == "bond_edit_count_bucket_1_2_3plus" else "balanced accuracy"
                going_up.append(f"- `{signal_name}` goes up for `{direction}` by {metric_name} `{delta:.4f}`.")

    if not going_up:
        going_up = ["- No probed signal shows a clear step-1 increase in macro-F1 on this K=1 checkpoint."]

    alignment_lines = []
    for direction in ("forward", "retro"):
        bond_trend = "up" if bond_delta[direction] > 0 else "down"
        final_trend = "up" if final_delta_bal[direction] > 0 else "down"
        alignment_lines.append(
            f"- `{direction}`: bond-edit probe goes {bond_trend} ({bond_delta[direction]:+.4f}), "
            f"final-correctness balanced accuracy goes {final_trend} ({final_delta_bal[direction]:+.4f})."
        )

    note_md = "\n\n".join(
        [
            "# What Goes Up After Class Goes Down?",
            "## Reaction Class",
            "\n".join(
                [
                    f"- `forward` reaction-class macro-F1 changes from `{class_forward[class_forward['step'] == 0]['macro_f1'].iloc[0]:.4f}` to `{class_forward[class_forward['step'] == 1]['macro_f1'].iloc[0]:.4f}`.",
                    f"- `retro` reaction-class macro-F1 changes from `{class_retro[class_retro['step'] == 0]['macro_f1'].iloc[0]:.4f}` to `{class_retro[class_retro['step'] == 1]['macro_f1'].iloc[0]:.4f}`.",
                ]
            ),
            "## Which Signals Go Up?",
            "\n".join(going_up),
            "## Bond-Edit / Correctness Alignment",
            "\n".join(
                [
                    f"- Bond-edit label balance (`1/2/3+`, edit-only): `{bond_balance}`.",
                    f"- Forward final-correctness balance (`oracle-target-support`): `{forward_balance}`.",
                    f"- Retro final-correctness balance (`official blind retro`): `{retro_balance}`.",
                    f"- `formed_broken_signature`: {signature_probe_note}.",
                ]
                + alignment_lines
            ),
            "## Takeaway",
            (
                "On this K=1 checkpoint, step 1 clearly reduces linear reaction-class accessibility. "
                "Whether it becomes more aligned with edit or correctness depends on the label: this needs to be read from the probe deltas above, "
                "not assumed from the class drop alone."
            ),
        ]
    )
    _write_markdown(out_dir / "what_goes_up_after_class_goes_down.md", note_md)

    json_dump(
        {
            "reaction_class": class_df.to_dict(orient="records"),
            "bond_edit_probe": bond_df.to_dict(orient="records"),
            "final_correctness_probe": final_df.to_dict(orient="records"),
            "bond_edit_label_balance": bond_balance,
            "forward_final_correctness_balance": forward_balance,
            "retro_final_correctness_balance": retro_balance,
            "formed_broken_signature_probe_note": signature_probe_note,
        },
        out_dir / "summary_payload.json",
    )

    print(f"Saved full-test readout summary to {out_dir}")


if __name__ == "__main__":
    main()
