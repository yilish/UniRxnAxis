from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (
    DEFAULT_CHECKPOINT,
    DEFAULT_H5_ROOT,
    DEFAULT_OUTPUT_ROOT,
    artifacts_for_run,
    build_run_name,
    ensure_dir,
    item_to_batch,
    json_dump,
    load_h5_dataset,
    load_model,
    run_urf_inference,
    sample_indices_from_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dump frozen URF hidden states for a minimal USPTO-50K dry run.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--direction", type=str, default="forward", choices=["forward", "retro"])
    parser.add_argument("--max-samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-stratify", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    run_name = build_run_name(args.split, args.direction, args.max_samples)
    run_dir = ensure_dir(args.output_root / run_name)
    artifacts = artifacts_for_run(run_dir)

    model, cfg = load_model(args.checkpoint, device)
    dataset = load_h5_dataset(args.split, args.h5_root)
    sample_indices = sample_indices_from_dataset(
        dataset,
        max_samples=int(args.max_samples),
        stratify_by_class=not bool(args.no_stratify),
        seed=int(args.seed),
    )

    records: List[Dict[str, Any]] = []
    hidden_states = []
    pooled_hidden = []
    active_masks = []

    for sample_id in sample_indices:
        item = dataset[int(sample_id)]
        batch = item_to_batch(item, device)
        out = run_urf_inference(model, batch, direction=args.direction)

        hidden_states.append(out["traj"][:, 0])
        pooled_hidden.append(out["pooled_hidden"][0])
        active_masks.append(out["active_mask"][0])

        record = {
            "sample_id": int(sample_id),
            "split": str(args.split),
            "direction": str(args.direction),
            "final_correctness_policy": (
                "oracle_src_support_forward_official_subset"
                if str(args.direction).lower() == "forward"
                else "retro_exact"
            ),
            "reaction_class": int(out["reaction_class"]),
            "final_correctness": int(out["correct"]),
            "element_margin_mean": out["element_margin_mean"],
            "charge_margin_mean": out["charge_margin_mean"],
            "aroma_confidence_mean": out["aroma_confidence_mean"],
            "pred_smiles": out["pred_smiles"],
            "gt_smiles": out["gt_smiles"],
            "bond_edit_count": out["bond_edit_count"],
            "bond_edit_count_bucket": out["bond_edit_count_bucket"],
            "formed_broken_signature": out["formed_broken_signature"],
            "formed_count": out["formed_count"],
            "broken_count": out["broken_count"],
            "changed_order_count": out["changed_order_count"],
            "has_bond_edit": out["has_bond_edit"],
            "hidden_shape": list(out["hidden_shape"]),
        }
        records.append(record)

    payload = {
        "meta": {
            "checkpoint": str(args.checkpoint),
            "split": str(args.split),
            "direction": str(args.direction),
            "final_correctness_policy": (
                "oracle_src_support_forward_official_subset"
                if str(args.direction).lower() == "forward"
                else "retro_exact"
            ),
            "max_samples": int(args.max_samples),
            "selected_sample_ids": [int(x) for x in sample_indices],
            "model_config": cfg.get("model", {}),
        },
        "records": records,
        "hidden_states": torch.stack(hidden_states, dim=0),
        "pooled_hidden": torch.stack(pooled_hidden, dim=0),
        "active_masks": torch.stack(active_masks, dim=0),
    }
    torch.save(payload, artifacts.dump_path)

    json_dump(
        {
            "run_dir": str(run_dir),
            "dump_path": str(artifacts.dump_path),
            "num_records": len(records),
            "hidden_states_shape": list(payload["hidden_states"].shape),
            "pooled_hidden_shape": list(payload["pooled_hidden"].shape),
        },
        run_dir / "dump_manifest.json",
    )
    print(f"Saved hidden dump to {artifacts.dump_path}")


if __name__ == "__main__":
    main()
