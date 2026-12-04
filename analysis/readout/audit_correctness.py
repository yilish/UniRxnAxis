from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (
    DEFAULT_CHECKPOINT,
    DEFAULT_H5_ROOT,
    DEFAULT_OUTPUT_ROOT,
    compare_reaction_prediction,
    derive_bond_edit_labels,
    ensure_dir,
    item_to_batch,
    json_dump,
    load_h5_dataset,
    load_model,
    markdown_table,
    official_eval_single,
    run_urf_inference,
)
from train_urf import _build_eval_modes
from utils.data_utils import evaluate_smiles, _split_reaction_smiles


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit correctness mismatch between official URF eval and readout pipeline.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--audit-samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-eval-batches", type=int, default=0, help="0 means full split")
    return parser.parse_args()


def _select_urf_mode(cfg: Dict[str, Any]) -> Dict[str, Any]:
    eval_cfg = cfg.get("eval", {}) or {}
    modes = _build_eval_modes(eval_cfg)
    for mode in modes:
        if isinstance(mode, dict) and str(mode.get("delta_source", "")).lower() == "urf":
            return dict(mode)
    for mode in modes:
        if isinstance(mode, dict) and "urf" in str(mode.get("name", "")).lower():
            return dict(mode)
    return {"name": "urf_blind", "delta_source": "urf", "input_mode": "fuse", "blind_ode": True}


def _confidence_proxy(analysis_out: Dict[str, Any]) -> float:
    vals = [
        analysis_out.get("element_margin_mean"),
        analysis_out.get("charge_margin_mean"),
        analysis_out.get("aroma_confidence_mean"),
    ]
    vals = [float(v) for v in vals if v is not None and pd.notna(v)]
    return float(sum(vals) / len(vals)) if vals else float("nan")


def _mismatch_causes(record: Dict[str, Any]) -> List[str]:
    causes: List[str] = []
    if bool(record["official_pred_smiles"] != record["analysis_pred_smiles"]):
        causes.append("incorrect_decoding_head_or_inference_mode")
    if bool(record["analysis_official_compare_correct"] != record["analysis_pipeline_correct"]):
        causes.append("canonicalization_or_fragment_compare_policy")
    if bool(record["analysis_matches_reactant_exact"]):
        causes.append("forward_vs_retro_or_target_alignment")
    return causes


def _direction_path_notes() -> List[str]:
    return [
        "- Direction routing is shared and consistent in `models/urf_model.py`: `_build_direction_context` maps `retro -> 0`, `forward -> 1`, and the same helper is used by URF rollout and decoder sampling.",
        "- There is no separate learned `task token` for forward vs retro in this URF path; direction enters through the shared direction embedding/sign context plus decoder direction bias.",
        "- Forward training masks disappearing slots out of bond supervision (`bond_tgt_mask = null_mask | target_mask_bool`) and sets `element_loss = 0` for forward, so the model is not explicitly trained to predict which source-side atoms should vanish at test time.",
        "- The readout/audit default for forward is now `oracle-src-support`: reconstruct on `src_mask` only, ignoring target-only slots because forward training never provided element-support supervision for those slots.",
        "- The old `oracle_acc` in training logs still corresponds to true target support (`tgt_mask`), which remains useful as a diagnostic but is no longer the default readout correctness target here.",
    ]


def _bond_edit_distribution(dataset, max_items: int | None = None) -> Dict[str, Any]:
    bucket_counter = Counter()
    signature_counter = Counter()
    count_counter = Counter()

    total = len(dataset) if max_items is None else min(len(dataset), int(max_items))
    for idx in range(total):
        item = dataset[idx]
        labels = derive_bond_edit_labels(item["src_bond"], item["tgt_bond"], item.get("delta_B"))
        bucket_counter[labels["bond_edit_count_bucket"]] += 1
        signature_counter[labels["formed_broken_signature"]] += 1
        count_counter[int(labels["bond_edit_count"])] += 1

    return {
        "num_samples": int(total),
        "bond_edit_count_distribution": {str(k): int(v) for k, v in sorted(count_counter.items())},
        "bond_edit_count_bucket_distribution": {str(k): int(v) for k, v in sorted(bucket_counter.items())},
        "top_formed_broken_signatures": [
            {"signature": str(sig), "count": int(cnt)}
            for sig, cnt in signature_counter.most_common(20)
        ],
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    run_dir = ensure_dir(args.output_root / f"uspto50k_correctness_audit_{args.split}")
    model, cfg = load_model(args.checkpoint, device)
    dataset = load_h5_dataset(args.split, args.h5_root)

    eval_mode = _select_urf_mode(cfg)
    eval_batch_size = int((cfg.get("eval", {}) or {}).get("batch_size", 128))
    eval_loader = DataLoader(dataset, batch_size=eval_batch_size, shuffle=False, num_workers=0)
    max_batches = None if int(args.max_eval_batches) <= 0 else int(args.max_eval_batches)
    official_metrics = evaluate_smiles(
        model=model,
        dataloader=eval_loader,
        device=device,
        eval_modes=[eval_mode],
        temperature=0.7,
        max_batches=max_batches,
        log_prefix="audit_forward",
        num_examples=0,
        epoch=int(torch.load(args.checkpoint, map_location="cpu").get("epoch", -1)),
        tag="audit_forward",
        disable_tqdm=False,
        nfe=20,
        ode_method="heun",
        atol=1e-4,
        rtol=1e-4,
        options=None,
        direction="forward",
        blind_ode_default=bool((cfg.get("eval", {}) or {}).get("blind_ode_default", True)),
        zero_src_mask_start_default=False,
    )
    official_mode_name = str(eval_mode.get("name", "urf_blind"))
    official_forward_acc = float(official_metrics[official_mode_name]["acc"])
    official_oracle_acc = float(official_metrics[official_mode_name].get("oracle_acc", float("nan")))

    rng = random.Random(int(args.seed))
    all_indices = list(range(len(dataset)))
    sample_ids = sorted(rng.sample(all_indices, k=min(int(args.audit_samples), len(all_indices))))

    rows: List[Dict[str, Any]] = []
    for sample_id in sample_ids:
        item = dataset[int(sample_id)]
        batch = item_to_batch(item, device)
        official = official_eval_single(
            model,
            batch,
            direction="forward",
            delta_source=str(eval_mode.get("delta_source", "urf")),
            input_mode=str(eval_mode.get("input_mode", "fuse")),
            blind_ode=bool(eval_mode.get("blind_ode", True)),
        )
        analysis = run_urf_inference(model, batch, direction="forward")
        reactant_smiles, product_smiles = _split_reaction_smiles(item["rxn_smiles"])
        analysis_official_compare = compare_reaction_prediction(
            analysis["pred_smiles"],
            product_smiles,
            direction="forward",
            forward_policy="official",
        )
        official_exact_compare = compare_reaction_prediction(
            official["pred_smiles"],
            product_smiles,
            direction="forward",
            forward_policy="exact",
        )
        record: Dict[str, Any] = {
            "sample_id": int(sample_id),
            "reactant_input": reactant_smiles,
            "ground_truth_product": product_smiles,
            "predicted_product": official["pred_smiles"],
            "official_pred_smiles": official["pred_smiles"],
            "official_blind_pred_smiles": official["blind_smiles"],
            "official_oracle_target_pred_smiles": official["oracle_target_smiles"],
            "official_oracle_src_support_pred_smiles": official["oracle_src_support_smiles"],
            "analysis_pred_smiles": analysis["pred_smiles"],
            "official_eval_correctness": int(official["correct"]),
            "official_blind_correctness": int(official["blind_correct"]),
            "official_oracle_target_correctness": int(official["oracle_target_correct"]),
            "official_oracle_src_support_correctness": int(official["oracle_src_support_correct"]),
            "analysis_pipeline_correctness": int(analysis["correct"]),
            "analysis_official_compare_correct": int(analysis_official_compare),
            "official_exact_compare_correct": int(official_exact_compare),
            "confidence_proxy": _confidence_proxy(analysis),
            "reaction_class": int(item["rxn_type"].item()) if isinstance(item["rxn_type"], torch.Tensor) else int(item["rxn_type"]),
            "official_pred_equals_analysis_pred": int(official["pred_smiles"] == analysis["pred_smiles"]),
            "analysis_matches_reactant_exact": int(
                compare_reaction_prediction(
                    analysis["pred_smiles"],
                    reactant_smiles,
                    direction="retro",
                    forward_policy="exact",
                )
            ),
            "official_matches_reactant_exact": int(
                compare_reaction_prediction(
                    official["pred_smiles"],
                    reactant_smiles,
                    direction="retro",
                    forward_policy="exact",
                )
            ),
            "bond_edit_count": analysis["bond_edit_count"],
            "bond_edit_count_bucket": analysis["bond_edit_count_bucket"],
            "formed_broken_signature": analysis["formed_broken_signature"],
        }
        causes = _mismatch_causes(
            {
                "official_pred_smiles": record["official_pred_smiles"],
                "analysis_pred_smiles": record["analysis_pred_smiles"],
                "analysis_official_compare_correct": record["analysis_official_compare_correct"],
                "analysis_pipeline_correct": record["analysis_pipeline_correctness"],
                "analysis_matches_reactant_exact": record["analysis_matches_reactant_exact"],
            }
        )
        record["mismatch_causes"] = ";".join(causes)
        rows.append(record)

    audit_df = pd.DataFrame(rows)
    audit_df.to_csv(run_dir / "audit_samples.csv", index=False)

    mismatch_df = audit_df[
        audit_df["official_eval_correctness"] != audit_df["analysis_pipeline_correctness"]
    ].copy()
    mismatch_df.to_csv(run_dir / "mismatch_report.csv", index=False)
    oracle_blind_gap_df = audit_df[
        (audit_df["official_oracle_target_correctness"] == 1)
        & (audit_df["official_blind_correctness"] == 0)
    ].copy()
    oracle_blind_gap_df.to_csv(run_dir / "oracle_blind_gap_report.csv", index=False)
    src_support_blind_gap_df = audit_df[
        (audit_df["official_oracle_src_support_correctness"] == 1)
        & (audit_df["official_blind_correctness"] == 0)
    ].copy()
    src_support_blind_gap_df.to_csv(run_dir / "oracle_src_support_blind_gap_report.csv", index=False)

    bond_dist = _bond_edit_distribution(dataset)
    json_dump(bond_dist, run_dir / "bond_edit_distribution.json")
    pd.DataFrame(bond_dist["top_formed_broken_signatures"]).to_csv(
        run_dir / "bond_edit_signature_topk.csv",
        index=False,
    )

    cause_counter = Counter()
    for causes in mismatch_df["mismatch_causes"].fillna(""):
        for cause in [c for c in str(causes).split(";") if c]:
            cause_counter[cause] += 1

    official_blind_audit_acc = float(audit_df["official_blind_correctness"].mean()) if len(audit_df) else float("nan")
    official_oracle_target_audit_acc = float(audit_df["official_oracle_target_correctness"].mean()) if len(audit_df) else float("nan")
    official_oracle_src_support_audit_acc = float(audit_df["official_oracle_src_support_correctness"].mean()) if len(audit_df) else float("nan")

    summary_sections = [
        "# Correctness Audit Summary",
        "## Aggregate",
        markdown_table(
            ["Metric", "Value"],
            [
                ["Official eval mode", official_mode_name],
                ["Official forward accuracy", f"{official_forward_acc:.4f}"],
                ["Official forward oracle accuracy", f"{official_oracle_acc:.4f}"],
                ["Audit sample count", len(audit_df)],
                ["Audit official blind accuracy", f"{official_blind_audit_acc:.4f}"],
                ["Audit official oracle-target accuracy", f"{official_oracle_target_audit_acc:.4f}"],
                ["Audit official oracle-src-support accuracy", f"{official_oracle_src_support_audit_acc:.4f}"],
                ["Mismatch count", len(mismatch_df)],
                ["Mismatch rate", f"{(len(mismatch_df) / max(1, len(audit_df))):.4f}"],
                ["Oracle-target-correct / blind-wrong count", len(oracle_blind_gap_df)],
                ["Oracle-src-support-correct / blind-wrong count", len(src_support_blind_gap_df)],
            ],
        ),
        "## Mismatch Causes",
        markdown_table(
            ["Cause", "Count"],
            [[cause, count] for cause, count in sorted(cause_counter.items())]
            or [["none", 0]],
        ),
        "## Interpretation",
        "\n".join(
            [
                "- `incorrect_decoding_head_or_inference_mode`: official `urf_blind` prediction differs from the earlier simplified readout prediction.",
                "- `canonicalization_or_fragment_compare_policy`: the old readout used forward exact fragment equality, while official forward eval uses GT-fragment subset matching.",
                "- `forward_vs_retro_or_target_alignment`: the simplified prediction matched the reactant side exactly, which would indicate target-side confusion.",
                "- `split index mismatch`: no evidence found; sample IDs were drawn directly from the same H5 split used for audit.",
                "- `canonicalization mismatch`: no independent evidence found beyond the forward comparison-policy mismatch, because both audit paths use the same demapped fragment canonicalizer when compared on the same policy.",
            ]
        ),
        "## Direction / Support-Mask Audit",
        "\n".join(_direction_path_notes()),
        "## Oracle-vs-Blind Gap",
        "\n".join(
            [
                "- `oracle_blind_gap_report.csv` contains cases where the same forward decoder output is correct under true target support (`tgt_mask`) but wrong under blind reconstruction.",
                "- `oracle_src_support_blind_gap_report.csv` contains the same comparison under the new default `oracle-src-support` reconstruction (`src_mask`).",
                "- In sampled cases, blind forward keeps source-side protecting / leaving-group atoms attached to the main product, while support-masked reconstruction removes those atoms and recovers the expected product core.",
            ]
        ),
        "## Bond Edit Distribution",
        markdown_table(
            ["Field", "Value"],
            [
                ["Samples", bond_dist["num_samples"]],
                ["Count distribution", bond_dist["bond_edit_count_distribution"]],
                ["Bucket distribution", bond_dist["bond_edit_count_bucket_distribution"]],
                ["Top signatures", bond_dist["top_formed_broken_signatures"][:10]],
            ],
        ),
    ]
    (run_dir / "audit_summary.md").write_text("\n\n".join(summary_sections), encoding="utf-8")

    json_dump(
        {
            "official_metrics": official_metrics,
            "official_forward_accuracy": official_forward_acc,
            "official_forward_oracle_accuracy": official_oracle_acc,
            "audit_official_blind_accuracy": official_blind_audit_acc,
            "audit_official_oracle_target_accuracy": official_oracle_target_audit_acc,
            "audit_official_oracle_src_support_accuracy": official_oracle_src_support_audit_acc,
            "audit_sample_ids": sample_ids,
            "mismatch_count": int(len(mismatch_df)),
            "oracle_target_blind_gap_count": int(len(oracle_blind_gap_df)),
            "oracle_src_support_blind_gap_count": int(len(src_support_blind_gap_df)),
            "mismatch_cause_counts": {str(k): int(v) for k, v in sorted(cause_counter.items())},
            "bond_edit_distribution": bond_dist,
        },
        run_dir / "audit_summary.json",
    )
    print(f"Saved audit outputs to {run_dir}")


if __name__ == "__main__":
    main()
