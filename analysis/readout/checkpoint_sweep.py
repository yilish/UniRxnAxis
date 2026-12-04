from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import torch
import yaml
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Subset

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
    sample_indices_from_dataset,
)
from analysis.readout.eval_parallel_vs_residual import _eval_sample, _move_batch_to_device, _variant_sample_outputs  # noqa: E402


OUTPUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_grouped_and_sweep"
FULLTEST_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_fulltest"
EXPERIMENTS_DIR = ROOT / "experiments"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal checkpoint/objective sweep for URF mechanism analysis.")
    parser.add_argument("--experiments-dir", type=Path, default=EXPERIMENTS_DIR)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--subset-size", type=int, default=1000)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


SELECTED_EXPERIMENTS = {
    "20260313-164030_urf_joint_v1.1_adapter": "reference K=1 unified+adapter baseline",
    "20260315-222552_urf_joint_v1.1_adapter_rxn_class_token_prepend_forward_0.5_retro_0.5": "clean nearby K=1 unified+adapter variant with rxn-class token",
    "20260315-014143_urf_joint_v1.1_adapter_forward_1.0_retro_0.0": "negative control: adapter present but no joint retro training and no URF steps",
}


def _make_classifier() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", RidgeClassifier(alpha=1.0)),
        ]
    )


def _run_probe(x: torch.Tensor, labels: pd.Series, average: str) -> Optional[float]:
    valid = ~pd.isna(labels)
    x_np = x[valid.to_numpy()].numpy()
    y = pd.Categorical(labels[valid]).codes.astype(int)
    counts = pd.Series(y).value_counts()
    if len(counts) < 2 or int(counts.min()) < 2:
        return None
    n_splits = max(2, min(5, int(counts.min())))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    pred = cross_val_predict(_make_classifier(), x_np, y, cv=cv, method="predict")
    if average == "macro":
        return float(f1_score(y, pred, average="macro", zero_division=0))
    return float(balanced_accuracy_score(y, pred))


def _list_candidates(experiments_dir: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for cfg_path in sorted(experiments_dir.glob("*urf*/config.yaml")):
        exp_dir = cfg_path.parent
        pt_files = sorted(exp_dir.glob("flow_nerf_baseline_epoch_*.pt"))
        if not pt_files:
            continue
        cfg = yaml.safe_load(cfg_path.read_text())
        model = cfg.get("model", {})
        train = cfg.get("train", {})
        rxn_class = model.get("rxn_class", {}) or {}
        adapter = model.get("adapter", {}) or {}
        urf = model.get("urf", {}) or {}

        metrics_dir = exp_dir / "metrics"
        best_eval_epoch = None
        best_retro_acc = None
        best_forward_oracle = None
        best_forward_blind = None
        if metrics_dir.exists():
            best_score = None
            for mp in sorted(metrics_dir.glob("urf_eval_epoch_*.json")):
                obj = json.loads(mp.read_text())
                f = obj.get("forward", {}).get("urf_blind", {})
                r = obj.get("retro", {}).get("urf_blind", {})
                score = (
                    float(r.get("acc", -1.0)),
                    float(f.get("oracle_acc", -1.0)),
                    float(f.get("acc", -1.0)),
                )
                if best_score is None or score > best_score:
                    best_score = score
                    best_eval_epoch = int(obj.get("epoch", -1))
                    best_retro_acc = float(r.get("acc", float("nan")))
                    best_forward_oracle = float(f.get("oracle_acc", float("nan")))
                    best_forward_blind = float(f.get("acc", float("nan")))

        chosen_ckpt = pt_files[-1]
        if best_eval_epoch is not None:
            # Eval at epoch N usually corresponds to checkpoint epoch N-1 when saved every epoch.
            target = best_eval_epoch - 1
            best_dist = None
            for pt in pt_files:
                m = re.search(r"epoch_(\d+)\.pt$", pt.name)
                if not m:
                    continue
                epoch_num = int(m.group(1))
                dist = abs(epoch_num - target)
                if best_dist is None or dist < best_dist[0]:
                    best_dist = (dist, epoch_num, pt)
            if best_dist is not None:
                chosen_ckpt = best_dist[2]

        forward_ratio = float(train.get("forward_ratio", 0.0) or 0.0)
        retro_ratio = float(train.get("retro_ratio", 0.0) or 0.0)
        if forward_ratio > 0 and retro_ratio > 0:
            direction_support = "forward+retro"
        elif forward_ratio > 0:
            direction_support = "forward-only"
        elif retro_ratio > 0:
            direction_support = "retro-only"
        else:
            direction_support = "unknown"

        diffs: List[str] = []
        if int(urf.get("num_steps", 0) or 0) == 0:
            diffs.append("K=0")
        else:
            diffs.append(f"K={int(urf.get('num_steps', 0) or 0)}")
        if bool(adapter.get("enabled", False)):
            diffs.append("adapter")
        else:
            diffs.append("no-adapter")
        if bool(rxn_class.get("enabled", False)):
            if str(rxn_class.get("conditioning_type", "")) == "token":
                diffs.append("rxn-class-token")
            else:
                diffs.append("rxn-class-enabled")
        if forward_ratio > 0 and retro_ratio == 0:
            diffs.append("forward-only-training")

        exp_name = exp_dir.name
        rows.append(
            {
                "experiment_dir": exp_name,
                "checkpoint_path": str(chosen_ckpt),
                "config_name": str(cfg.get("experiment", {}).get("name", exp_name)),
                "direction_support": direction_support,
                "unified": bool(forward_ratio > 0 and retro_ratio > 0),
                "adapter": bool(adapter.get("enabled", False)),
                "k_value": int(urf.get("num_steps", 0) or 0),
                "flow_weight": float(model.get("flow_weight", float("nan"))),
                "objective_difference": "; ".join(diffs),
                "best_eval_epoch": best_eval_epoch,
                "best_retro_acc": best_retro_acc,
                "best_forward_oracle": best_forward_oracle,
                "best_forward_blind": best_forward_blind,
                "selected": exp_name in SELECTED_EXPERIMENTS,
                "selection_reason": SELECTED_EXPERIMENTS.get(exp_name, "not selected"),
            }
        )
    return pd.DataFrame(rows).sort_values(["selected", "best_retro_acc", "best_forward_oracle"], ascending=[False, False, False])


def _subset_loader(h5_root: Path, subset_size: int, batch_size: int) -> tuple[Subset, DataLoader, List[int]]:
    dataset = load_h5_dataset("test", h5_root)
    indices = sample_indices_from_dataset(dataset, max_samples=int(subset_size), stratify_by_class=True)
    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    return subset, loader, indices


def _analyze_checkpoint(
    checkpoint_path: Path,
    *,
    h5_root: Path,
    subset_size: int,
    device: torch.device,
    indices: Optional[List[int]] = None,
) -> Dict[str, Any]:
    model, cfg = load_model(checkpoint_path, device)
    dataset = load_h5_dataset("test", h5_root)
    if indices is None:
        indices = sample_indices_from_dataset(dataset, max_samples=int(subset_size), stratify_by_class=True)
    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=int((cfg.get("eval", {}) or {}).get("batch_size", 128)), shuffle=False, num_workers=0)

    full_labels = pd.read_csv(DEFAULT_OUTPUT_ROOT / "uspto50k_urf_retro_test_0samples" / "labels.csv").iloc[indices].reset_index(drop=True)

    retro_cos: List[float] = []
    retro_s0: List[torch.Tensor] = []
    retro_s1: List[torch.Tensor] = []
    retro_perp: List[torch.Tensor] = []
    sample_rows: List[Dict[str, Any]] = []
    sample_id = 0

    for batch_cpu_raw in loader:
        batch_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch_cpu_raw.items()}
        if "src_mask" not in batch_cpu and "src_element" in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu and "tgt_element" in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)

        retro_delta = compute_direction_delta_z_batch(model, batch, direction="retro")
        retro_cos.extend(retro_delta["cosine_alignment"].tolist())
        retro_s0.append(retro_delta["s0"])
        retro_s1.append(retro_delta["s1"])
        retro_perp.append(retro_delta["delta_z_perp"])

        variants = _variant_sample_outputs(model, batch, direction="retro")
        batch_size = int(batch_cpu_raw["rxn_type"].shape[0])
        for variant_name, variant_out in variants.items():
            for j in range(batch_size):
                single_batch = {}
                for key, value in batch_cpu.items():
                    if isinstance(value, torch.Tensor):
                        single_batch[key] = value[j : j + 1]
                    elif isinstance(value, list):
                        single_batch[key] = [value[j]]
                    else:
                        single_batch[key] = [value[j]]
                single_out = {k: v[j : j + 1] for k, v in variant_out.items()}
                eval_row = _eval_sample(batch_cpu=single_batch, sample_out=single_out, direction="retro")
                sample_rows.append(
                    {
                        "sample_id": int(sample_id + j),
                        "variant": variant_name,
                        "official_correct": int(eval_row["official_correct"]),
                    }
                )
        sample_id += batch_size

    s0 = torch.cat(retro_s0, dim=0)
    s1 = torch.cat(retro_s1, dim=0)
    perp = torch.cat(retro_perp, dim=0)
    sample_df = pd.DataFrame(sample_rows)
    acc_map = (
        sample_df.groupby("variant", as_index=False)["official_correct"]
        .mean()
        .set_index("variant")["official_correct"]
        .to_dict()
    )

    delta_norm = (s1 - s0).norm(dim=-1).mean().item()
    row: Dict[str, Any] = {
        "subset_size": int(len(indices)),
        "retro_alignment_cosine_mean": float(sum(retro_cos) / max(1, len(retro_cos))),
        "retro_delta_norm_mean": float(delta_norm),
        "retro_full_acc": float(acc_map.get("full", float("nan"))),
        "retro_parallel_only_acc": float(acc_map.get("parallel_only", float("nan"))),
        "retro_residual_only_acc": float(acc_map.get("residual_only", float("nan"))),
        "retro_no_update_acc": float(acc_map.get("no_update", float("nan"))),
    }
    if delta_norm < 1e-8:
        row.update(
            {
                "retro_s0_reaction_class_macro_f1": None,
                "retro_s1_reaction_class_macro_f1": None,
                "retro_delta_perp_reaction_class_macro_f1": None,
                "retro_delta_perp_bond_edit_macro_f1": None,
                "notes": "degenerate K=0/no-update checkpoint; URF update-based quantities not applicable",
            }
        )
        return row

    bond_labels = full_labels["bond_edit_count_bucket"].where(full_labels["bond_edit_count_bucket"].astype(str) != "0")
    row.update(
        {
            "retro_s0_reaction_class_macro_f1": _run_probe(s0, full_labels["reaction_class"], average="macro"),
            "retro_s1_reaction_class_macro_f1": _run_probe(s1, full_labels["reaction_class"], average="macro"),
            "retro_delta_perp_reaction_class_macro_f1": _run_probe(perp, full_labels["reaction_class"], average="macro"),
            "retro_delta_perp_bond_edit_macro_f1": _run_probe(perp, bond_labels, average="macro"),
            "notes": "",
        }
    )
    return row


def _summary_markdown(candidates: pd.DataFrame, sweep: pd.DataFrame) -> str:
    cand_rows = []
    for _, row in candidates.iterrows():
        cand_rows.append(
            [
                row["experiment_dir"],
                row["direction_support"],
                "yes" if row["unified"] else "no",
                "yes" if row["adapter"] else "no",
                int(row["k_value"]),
                row["objective_difference"],
                row["checkpoint_path"],
                row["selection_reason"],
            ]
        )
    sweep_rows = []
    for _, row in sweep.iterrows():
        sweep_rows.append(
            [
                row["experiment_dir"],
                f"{row['retro_full_acc']:.4f}" if pd.notna(row["retro_full_acc"]) else "n/a",
                f"{row['retro_parallel_only_acc']:.4f}" if pd.notna(row["retro_parallel_only_acc"]) else "n/a",
                f"{row['retro_residual_only_acc']:.4f}" if pd.notna(row["retro_residual_only_acc"]) else "n/a",
                f"{row['retro_no_update_acc']:.4f}" if pd.notna(row["retro_no_update_acc"]) else "n/a",
                f"{row['retro_alignment_cosine_mean']:.4f}" if pd.notna(row["retro_alignment_cosine_mean"]) else "n/a",
                f"{row['retro_delta_perp_reaction_class_macro_f1']:.4f}" if pd.notna(row["retro_delta_perp_reaction_class_macro_f1"]) else "n/a",
                f"{row['retro_delta_perp_bond_edit_macro_f1']:.4f}" if pd.notna(row["retro_delta_perp_bond_edit_macro_f1"]) else "n/a",
                row["notes"],
            ]
        )

    ref = sweep[sweep["experiment_dir"] == "20260313-164030_urf_joint_v1.1_adapter"].iloc[0]
    token = sweep[sweep["experiment_dir"] == "20260315-222552_urf_joint_v1.1_adapter_rxn_class_token_prepend_forward_0.5_retro_0.5"].iloc[0]
    k0 = sweep[sweep["experiment_dir"] == "20260315-014143_urf_joint_v1.1_adapter_forward_1.0_retro_0.0"].iloc[0]
    token_residual_gain = float(token["retro_full_acc"] - token["retro_parallel_only_acc"])
    token_update_gain = float(token["retro_full_acc"] - token["retro_no_update_acc"])
    ref_residual_gain = float(ref["retro_full_acc"] - ref["retro_parallel_only_acc"])
    ref_update_gain = float(ref["retro_full_acc"] - ref["retro_no_update_acc"])

    return "\n\n".join(
        [
            "# Checkpoint Sweep Summary",
            "## Candidate Table",
            markdown_table(
                ["experiment", "direction_support", "unified", "adapter", "K", "objective_difference", "checkpoint_path", "selection_reason"],
                cand_rows,
            ),
            "## Subset Mechanism Metrics",
            markdown_table(
                ["experiment", "retro_full", "parallel_only", "residual_only", "no_update", "mean cos(Δz,g)", "Δz_perp class F1", "Δz_perp bond F1", "notes"],
                sweep_rows,
            ),
            "## Interpretation",
            f"- The reference K=1 unified+adapter checkpoint shows a strong commitment-plus-steering signature on the retro subset: `full={ref['retro_full_acc']:.4f}`, `parallel_only={ref['retro_parallel_only_acc']:.4f}`, `residual_only={ref['retro_residual_only_acc']:.4f}`, `no_update={ref['retro_no_update_acc']:.4f}`. Dropping the residual costs `{ref_residual_gain:.4f}`, while dropping the entire update costs `{ref_update_gain:.4f}`.",
            f"- The nearby K=1 unified+adapter+rxn-class-token variant does **not** preserve the same clean decomposition. Its retro metrics are `full={token['retro_full_acc']:.4f}`, `parallel_only={token['retro_parallel_only_acc']:.4f}`, `residual_only={token['retro_residual_only_acc']:.4f}`, `no_update={token['retro_no_update_acc']:.4f}`, with much weaker alignment (`cos={token['retro_alignment_cosine_mean']:.4f}`). The gains from the residual and from the whole update shrink to `{token_residual_gain:.4f}` and `{token_update_gain:.4f}` respectively.",
            "- Because this variant explicitly injects an rxn-class token, its `Δz_perp` reaction-class probe is not directly comparable to the baseline and should be treated as confounded rather than as evidence of stronger steering.",
            f"- The K=0 forward-only control does not support a meaningful URF update decomposition: retro performance is near zero (`full={k0['retro_full_acc']:.4f}`) and update-based steering quantities are degenerate. That makes the baseline mechanism unlikely to be a generic artifact of the decoder alone.",
            "- A no-adapter K=4 candidate exists, but the only saved checkpoint in this repo is severely undertrained and not a clean comparison. It is kept in the candidate table but not used to support claims.",
            "- Overall, the sweep suggests the mechanism is not purely incidental, but it is also not invariant. It appears strongest in the plain K=1 unified+adapter setup, can be weakened or bypassed by explicit class-token conditioning, and disappears when the joint URF update is removed.",
        ]
    )


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    candidates = _list_candidates(args.experiments_dir)
    candidates.to_csv(out_dir / "checkpoint_candidate_table.csv", index=False)

    dataset = load_h5_dataset("test", args.h5_root)
    indices = sample_indices_from_dataset(dataset, max_samples=int(args.subset_size), stratify_by_class=True)
    device = torch.device(args.device)

    selected = candidates[candidates["selected"]].copy()
    sweep_rows: List[Dict[str, Any]] = []
    for _, row in selected.iterrows():
        ckpt = Path(row["checkpoint_path"])
        metrics = _analyze_checkpoint(
            ckpt,
            h5_root=args.h5_root,
            subset_size=int(args.subset_size),
            device=device,
            indices=indices,
        )
        metrics.update(
            {
                "experiment_dir": row["experiment_dir"],
                "checkpoint_path": row["checkpoint_path"],
                "config_name": row["config_name"],
                "k_value": row["k_value"],
                "unified": row["unified"],
                "adapter": row["adapter"],
                "selection_reason": row["selection_reason"],
            }
        )
        extra_notes = []
        if "rxn-class-token" in str(row["objective_difference"]):
            extra_notes.append("explicit rxn-class token makes class-readout comparisons confounded")
        if int(row["k_value"]) == 0:
            extra_notes.append("no URF update")
        if extra_notes:
            base_note = str(metrics.get("notes", "") or "")
            metrics["notes"] = "; ".join([x for x in [base_note] + extra_notes if x])
        sweep_rows.append(metrics)

    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(out_dir / "checkpoint_sweep_metrics.csv", index=False)
    summary = _summary_markdown(candidates, sweep_df)
    (out_dir / "checkpoint_sweep_summary.md").write_text(summary, encoding="utf-8")
    json_dump(
        {
            "candidate_table": candidates.to_dict(orient="records"),
            "checkpoint_sweep_metrics": sweep_df.to_dict(orient="records"),
        },
        out_dir / "checkpoint_sweep_summary.json",
    )
    print(f"Saved checkpoint sweep to {out_dir}")


if __name__ == "__main__":
    main()
