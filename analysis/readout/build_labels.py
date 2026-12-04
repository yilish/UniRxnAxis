from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (
    DEFAULT_H5_ROOT,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_RAW_DATASET_DIR,
    artifacts_for_run,
    json_dump,
    markdown_table,
    summarize_h5_splits,
    summarize_raw_csv_dir,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build label tables and dataset summaries from a hidden-state dump.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DATASET_DIR)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifacts = artifacts_for_run(args.run_dir)
    payload = torch.load(artifacts.dump_path, map_location="cpu")

    records_df = pd.DataFrame(payload["records"])
    records_df["confidence_margin"] = records_df[
        ["element_margin_mean", "charge_margin_mean", "aroma_confidence_mean"]
    ].mean(axis=1, skipna=True)
    records_df.to_csv(artifacts.labels_path, index=False)

    # The raw class-bucket CSV directory (raw_50k_2048/uspto_50k_all.csv) is a
    # descriptive sidecar only: it is summarized into summary.md and
    # dataset_summary.json and is never used to build labels.csv, which is
    # already written above. The release does not ship it, so its absence
    # degrades the summary instead of failing the step.
    if (args.raw_dir / "uspto_50k_all.csv").exists():
        raw_summary = summarize_raw_csv_dir(args.raw_dir)
    else:
        raw_summary = {
            "raw_dir": str(args.raw_dir),
            "available": False,
            "csv_files": [],
            "columns": [],
            "reaction_fields": {
                "reaction_class": None,
                "reactants_products_primary": None,
                "reactants_products_indigotk": None,
                "reactants_products_indigo_auto": None,
            },
            "mapping_columns": [],
            "atom_mapped_available": False,
            "raw_split_names": [],
            "note": "raw class-bucket CSV directory not present; field summary skipped",
        }
    h5_summary = summarize_h5_splits(args.h5_root)
    hidden_shape = list(payload["hidden_states"].shape)
    pooled_shape = list(payload["pooled_hidden"].shape)

    class_rows = []
    for split_name, info in h5_summary.items():
        class_rows.append([split_name, info["num_samples"], ", ".join(info["keys"])])

    raw_rows = [
        ["CSV filenames", ", ".join(raw_summary["csv_files"])],
        ["Raw split names", ", ".join(raw_summary["raw_split_names"])],
        ["Reaction class field", raw_summary["reaction_fields"]["reaction_class"]],
        ["Primary mapped rxn field", raw_summary["reaction_fields"]["reactants_products_primary"]],
        ["Alt mapped rxn field", raw_summary["reaction_fields"]["reactants_products_indigotk"]],
        ["Auto-mapped rxn field", raw_summary["reaction_fields"]["reactants_products_indigo_auto"]],
        ["Atom-mapped reactions available", raw_summary["atom_mapped_available"]],
    ]

    dump_rows = [
        ["Hidden states tensor", hidden_shape],
        ["Pooled hidden tensor", pooled_shape],
        ["Num rollout steps", hidden_shape[1] if len(hidden_shape) >= 2 else "n/a"],
        ["Num samples", len(records_df)],
        ["Direction", payload["meta"]["direction"]],
        ["Split", payload["meta"]["split"]],
    ]

    label_rows = []
    for column in ("reaction_class", "final_correctness", "bond_edit_count_bucket", "formed_broken_signature", "has_bond_edit"):
        if column in records_df.columns:
            counts = records_df[column].value_counts(dropna=False).sort_index().to_dict()
            label_rows.append([column, counts])

    summary_md = "\n\n".join(
        [
            "# USPTO-50K URF Dry Run Summary",
            "## Raw dataset fields",
            markdown_table(["Field", "Value"], raw_rows),
            "## Existing H5 split views",
            markdown_table(["Split", "Num samples", "Keys"], class_rows),
            "## Hidden tensor shapes",
            markdown_table(["Artifact", "Value"], dump_rows),
            "## Label distributions",
            markdown_table(["Label", "Counts"], label_rows),
        ]
    )
    artifacts.summary_path.write_text(summary_md, encoding="utf-8")

    json_dump(
        {
            "raw_summary": raw_summary,
            "h5_summary": h5_summary,
            "hidden_states_shape": hidden_shape,
            "pooled_hidden_shape": pooled_shape,
            "num_records": len(records_df),
        },
        args.run_dir / "dataset_summary.json",
    )
    print(f"Saved labels to {artifacts.labels_path}")
    print(f"Saved summary to {artifacts.summary_path}")


if __name__ == "__main__":
    main()
