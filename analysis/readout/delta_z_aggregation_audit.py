#!/usr/bin/env python3
"""Aggregate the per-sample Delta-z geometry two ways, and check the identity.

Tables 3 and 14 of the paper both describe "how much of the update is
orthogonal to the endpoint direction", but they aggregate it differently, and
mixing the two is what produced the Figure 1 mismatch described in
REPRODUCIBILITY.md section 5.5:

    mean r_perp_i                      mean of the per-sample ratio
                                       ||Delta z_perp,i|| / ||Delta z_i||
                                       -> Table 3, pairs with mean cos_i
                                          under cos_i^2 + r_perp_i^2 = 1

    mean||Delta z_perp|| / mean||Delta z||   ratio of the two means, a norm
                                       budget over the whole set
                                       -> Table 14, does NOT satisfy that
                                          identity and must be labelled
                                          separately

This script reads the per-sample delta_z_metrics.csv written by
analyze_delta_z.py and emits both, per direction, plus the per-sample identity
residual so the distinction stays checkable rather than asserted.

The run the paper was written from produced delta_z_aggregation_audit.{csv,md}
from an ad-hoc snippet that was not kept. This is that step as a released
script; it recomputes the archived values from the same inputs.

Usage:
    python analysis/readout/delta_z_aggregation_audit.py \
        --delta-dir <run root>/uspto50k_urf_k1_delta_z_analysis_raw_anchor
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import markdown_table  # noqa: E402

COLUMNS = [
    "direction",
    "num_samples",
    "mean_cos",
    "mean_cos_sq",
    "mean_r_perp_per_sample",
    "mean_r_perp_sq",
    "ratio_mean_perp_norm_to_mean_delta_norm",
    "rms_perp_norm_to_delta_norm",
    "mean_cos_sq_plus_mean_r_perp_sq",
    "mean_cos_squared_plus_ratio_mean_norms_squared",
    "max_abs_per_sample_identity_error",
    "corr_delta_norm_r_perp",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--delta-dir",
        type=Path,
        required=True,
        help="the analyze_delta_z.py output directory holding delta_z_metrics.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="where to write the audit (default: --delta-dir, as in the original run)",
    )
    return parser.parse_args()


def aggregate_direction(group: pd.DataFrame, direction: str) -> dict:
    cos = group["cosine_alignment"].to_numpy(dtype=np.float64)
    delta_norm = group["delta_norm"].to_numpy(dtype=np.float64)
    perp_norm = group["delta_perp_norm"].to_numpy(dtype=np.float64)
    # r_perp_i is the per-sample ratio. delta_perp_fraction already holds it;
    # recomputing it from the norms keeps this script honest if that column is
    # ever derived differently upstream.
    r_perp = perp_norm / delta_norm

    mean_cos = float(cos.mean())
    mean_r_perp = float(r_perp.mean())
    ratio_of_means = float(perp_norm.mean() / delta_norm.mean())

    return {
        "direction": direction,
        "num_samples": int(len(group)),
        "mean_cos": mean_cos,
        "mean_cos_sq": float((cos**2).mean()),
        "mean_r_perp_per_sample": mean_r_perp,
        "mean_r_perp_sq": float((r_perp**2).mean()),
        "ratio_mean_perp_norm_to_mean_delta_norm": ratio_of_means,
        "rms_perp_norm_to_delta_norm": float(np.sqrt((perp_norm**2).mean() / (delta_norm**2).mean())),
        # The identity holds per sample, so it holds for the means of the
        # squares -- this column should read 1 to numerical tolerance.
        "mean_cos_sq_plus_mean_r_perp_sq": float((cos**2).mean() + (r_perp**2).mean()),
        # The same identity applied to the two aggregates the paper mixed.
        # This one is NOT 1, which is the whole point of the audit.
        "mean_cos_squared_plus_ratio_mean_norms_squared": float(mean_cos**2 + ratio_of_means**2),
        "max_abs_per_sample_identity_error": float(np.abs(cos**2 + r_perp**2 - 1.0).max()),
        "corr_delta_norm_r_perp": float(np.corrcoef(delta_norm, r_perp)[0, 1]),
    }


def main() -> None:
    args = parse_args()
    metrics_path = args.delta_dir / "delta_z_metrics.csv"
    if not metrics_path.exists():
        raise SystemExit(f"missing {metrics_path}; run analyze_delta_z.py first")

    metrics = pd.read_csv(metrics_path)
    out_dir = args.output_dir or args.delta_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        aggregate_direction(metrics[metrics["direction"] == direction], direction)
        for direction in ("forward", "retro")
        if (metrics["direction"] == direction).any()
    ]
    audit = pd.DataFrame(rows, columns=COLUMNS)
    audit.to_csv(out_dir / "delta_z_aggregation_audit.csv", index=False)

    md_rows = [
        [
            r["direction"],
            r["num_samples"],
            f"{r['mean_cos']:.4f}",
            f"{r['mean_r_perp_per_sample']:.4f}",
            f"{r['ratio_mean_perp_norm_to_mean_delta_norm']:.4f}",
            f"{r['mean_cos_sq_plus_mean_r_perp_sq']:.6f}",
            f"{r['max_abs_per_sample_identity_error']:.2e}",
        ]
        for r in rows
    ]
    summary = "\n\n".join(
        [
            "# Delta-z aggregation audit",
            markdown_table(
                [
                    "Direction",
                    "N",
                    "mean cos_i",
                    "mean r_perp_i",
                    "mean||perp||/mean||delta||",
                    "mean cos^2 + mean r_perp^2",
                    "max per-sample identity error",
                ],
                md_rows,
            ),
            "`mean cos_i` pairs with `mean r_perp_i` under the per-sample identity "
            "`cos_i^2 + r_perp_i^2 = 1` (Table 3). The norm-budget ratio "
            "`mean||Delta z_perp|| / mean||Delta z||` (Table 14) does not satisfy "
            "that identity and must be reported separately; pairing it with "
            "`mean cos_i` is the Figure 1 mismatch.",
        ]
    )
    (out_dir / "delta_z_aggregation_audit.md").write_text(summary, encoding="utf-8")

    print(audit.to_string(index=False))
    print(f"\nSaved aggregation audit to {out_dir}")


if __name__ == "__main__":
    main()
