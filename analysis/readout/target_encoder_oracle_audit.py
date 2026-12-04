from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_H5_ROOT,
    DEFAULT_OUTPUT_ROOT,
    ensure_dir,
    json_dump,
    load_h5_dataset,
    load_model,
    markdown_table,
)
from analysis.readout.eval_parallel_vs_residual import _eval_sample, _move_batch_to_device  # noqa: E402
from analysis.readout.intermediate_state_decode import (  # noqa: E402
    _sample_proxy_row,
    _single_sample_batch,
)
from analysis.readout.selective_ablation import _decode_endpoint_state, _extract_direction_state  # noqa: E402


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_target_encoder_oracle_raw_anchor"
VARIANT_ORDER = [
    "no_update",
    "parallel_only",
    "residual_only",
    "full",
    "target_encoder_oracle",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Decode target-encoder latent as an endpoint oracle audit.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=0, help="Optional smoke-test cap; 0 means full split.")
    parser.add_argument(
        "--s0-source",
        choices=["adapted", "raw_anchor"],
        default="raw_anchor",
        help="S0 convention for decomposition. This audit is intended to run with raw_anchor.",
    )
    return parser.parse_args()


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _endpoint_variants(state: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    return {
        "no_update": state["s0_bld"],
        "parallel_only": state["s0_bld"] + state["delta_parallel_bld"],
        "residual_only": state["s0_bld"] + state["delta_perp_bld"],
        "full": state["s1_bld"],
        "target_encoder_oracle": state["target_bld"],
    }


@torch.no_grad()
def _collect_sample_rows(
    *,
    model: torch.nn.Module,
    dataset,
    device: torch.device,
    batch_size: int,
    directions: Sequence[str],
    s0_source: str,
) -> pd.DataFrame:
    loader = torch.utils.data.DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    rows: List[Dict[str, Any]] = []
    offset = 0

    for batch_cpu_raw in loader:
        batch_cpu = {
            k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in batch_cpu_raw.items()
        }
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)
        batch_n = int(batch_cpu["rxn_type"].shape[0])

        for direction in directions:
            state = _extract_direction_state(model, batch, direction=direction, s0_source=s0_source)
            decoded = {
                variant: _decode_endpoint_state(state, endpoint)
                for variant, endpoint in _endpoint_variants(state).items()
            }
            for variant in VARIANT_ORDER:
                sample_out = decoded[variant]
                for j in range(batch_n):
                    single_batch = _single_sample_batch(batch_cpu, j)
                    single_out = {k: v[j : j + 1] for k, v in sample_out.items()}
                    eval_row = _eval_sample(
                        batch_cpu=single_batch,
                        sample_out=single_out,
                        direction=direction,
                    )
                    row = _sample_proxy_row(
                        batch_cpu=single_batch,
                        sample_out=single_out,
                        direction=direction,
                        eval_row=eval_row,
                        stage_name=variant,
                        sample_id=offset + j,
                    )
                    row["variant"] = row.pop("stage")
                    row["s0_source"] = str(s0_source)
                    row["pred_smiles"] = eval_row["pred_smiles"]
                    row["gt_smiles"] = eval_row["gt_smiles"]
                    rows.append(row)
        offset += batch_n
    return pd.DataFrame(rows)


def _ordered(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["variant"] = pd.Categorical(out["variant"], categories=VARIANT_ORDER, ordered=True)
    sort_cols = [c for c in ["direction", "group_type", "group_value", "variant"] if c in out.columns]
    out = out.sort_values(sort_cols).reset_index(drop=True)
    out["variant"] = out["variant"].astype(str)
    return out


def _aggregate_metrics(sample_df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "official_correct",
        "invalid_output",
        "source_equal_output",
        "zero_edit_output",
        "edit_count_match",
        "edit_count_abs_error",
        "edit_pair_precision",
        "edit_pair_recall",
        "edit_pair_f1",
        "formed_precision",
        "formed_recall",
        "formed_f1",
        "broken_precision",
        "broken_recall",
        "broken_f1",
        "center_atom_precision",
        "center_atom_recall",
        "center_atom_f1",
    ]
    grouped = (
        sample_df.groupby(["direction", "variant"], as_index=False)
        .agg(num_samples=("sample_id", "count"), **{c: (c, "mean") for c in cols})
        .rename(
            columns={
                "official_correct": "official_exact_match",
                "invalid_output": "invalid_rate",
                "source_equal_output": "source_equal_rate",
                "zero_edit_output": "zero_edit_rate",
                "edit_count_match": "edit_count_match_rate",
            }
        )
    )
    full_map = (
        grouped[grouped["variant"].eq("full")]
        .set_index("direction")["official_exact_match"]
        .to_dict()
    )
    grouped["official_delta_vs_full"] = grouped.apply(
        lambda r: float(r["official_exact_match"] - full_map[str(r["direction"])]),
        axis=1,
    )
    return _ordered(grouped)


def _aggregate_grouped_metrics(sample_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[pd.DataFrame] = []
    for group_type in ("reaction_class", "bond_edit_count_bucket"):
        agg = (
            sample_df.groupby(["direction", group_type, "variant"], as_index=False)
            .agg(
                num_samples=("sample_id", "count"),
                official_exact_match=("official_correct", "mean"),
                edit_pair_f1=("edit_pair_f1", "mean"),
                formed_f1=("formed_f1", "mean"),
                broken_f1=("broken_f1", "mean"),
                center_atom_f1=("center_atom_f1", "mean"),
                edit_count_match_rate=("edit_count_match", "mean"),
            )
            .rename(columns={group_type: "group_value"})
        )
        agg["group_type"] = group_type
        rows.append(agg)
    grouped = pd.concat(rows, ignore_index=True)
    full = grouped[grouped["variant"].eq("full")][
        ["direction", "group_type", "group_value", "official_exact_match", "edit_pair_f1", "center_atom_f1"]
    ].rename(
        columns={
            "official_exact_match": "full_official_exact_match",
            "edit_pair_f1": "full_edit_pair_f1",
            "center_atom_f1": "full_center_atom_f1",
        }
    )
    grouped = grouped.merge(full, on=["direction", "group_type", "group_value"], how="left")
    grouped["official_delta_vs_full"] = grouped["official_exact_match"] - grouped["full_official_exact_match"]
    grouped["edit_pair_f1_delta_vs_full"] = grouped["edit_pair_f1"] - grouped["full_edit_pair_f1"]
    grouped["center_atom_f1_delta_vs_full"] = grouped["center_atom_f1"] - grouped["full_center_atom_f1"]
    return _ordered(grouped)


def _metric(metrics_df: pd.DataFrame, direction: str, variant: str, metric: str) -> float:
    row = metrics_df[(metrics_df["direction"].eq(direction)) & (metrics_df["variant"].eq(variant))].iloc[0]
    return float(row[metric])


def _metrics_table(metrics_df: pd.DataFrame) -> str:
    return markdown_table(
        ["direction", "variant", "official", "edit F1", "formed F1", "broken F1", "center F1", "delta vs full"],
        [
            [
                row["direction"],
                row["variant"],
                f"{row['official_exact_match']:.4f}",
                f"{row['edit_pair_f1']:.4f}",
                f"{row['formed_f1']:.4f}",
                f"{row['broken_f1']:.4f}",
                f"{row['center_atom_f1']:.4f}",
                f"{row['official_delta_vs_full']:+.4f}",
            ]
            for _, row in metrics_df.iterrows()
        ],
    )


def _build_summary(metrics_df: pd.DataFrame, *, s0_source: str, command: str) -> str:
    f_full = _metric(metrics_df, "forward", "full", "official_exact_match")
    f_target = _metric(metrics_df, "forward", "target_encoder_oracle", "official_exact_match")
    r_full = _metric(metrics_df, "retro", "full", "official_exact_match")
    r_target = _metric(metrics_df, "retro", "target_encoder_oracle", "official_exact_match")
    f_gap = f_target - f_full
    r_gap = r_target - r_full
    near_full = abs(f_gap) <= 0.02 and abs(r_gap) <= 0.02

    if near_full:
        verdict = (
            "`z_target` oracle is close to `full S1` under the 2 pp tolerance used in this note. "
            "This would make the weak `parallel_only` result look primarily like insufficient learned progress along `g = z_target - S0`, "
            "rather than a decoder inability to read target encoder latents."
        )
    else:
        verdict = (
            "`z_target` oracle is not close to `full S1`. This supports the interpretation that `Enc(G_target)` is an "
            "alignment/audit reference, not a decoder-executable endpoint program; executable content comes from the learned "
            "source-conditioned transformation `T_theta,d(Enc(x))`."
        )

    lines = [
        "# Target Encoder Oracle Summary",
        "",
        "## Setup",
        "",
        f"- Command: `{command}`",
        f"- Split: USPTO-50K test; directions: forward and retro.",
        f"- S0 convention: `{s0_source}`.",
        "- Variants: `no_update = S0`, `parallel_only = S0 + Delta z_parallel`, `residual_only = S0 + Delta z_perp`, `full = S1`, `target_encoder_oracle = Enc(G_target)`.",
        "- `target_delta_oracle = S0 + (z_target - S0)` is algebraically identical to `target_encoder_oracle`, so it is omitted from the table.",
        "",
        "## Metrics",
        "",
        _metrics_table(metrics_df),
        "",
        "## Direct Answer",
        "",
        f"- Forward `full` vs `target_encoder_oracle`: `{f_full:.4f}` vs `{f_target:.4f}` (`target - full = {f_gap:+.4f}`).",
        f"- Retro `full` vs `target_encoder_oracle`: `{r_full:.4f}` vs `{r_target:.4f}` (`target - full = {r_gap:+.4f}`).",
        f"- Verdict: {verdict}",
        "",
        "## Interpretation",
        "",
        "- If `z_target` oracle is low, the decoder interface should not be described as a general auto-decoder over arbitrary encoder latents.",
        "- If `z_target` oracle is high, the endpoint-parallel weakness is better explained by weak learned progress in the target-reference direction.",
    ]
    return "\n".join(lines) + "\n"


def _build_narrative_note(metrics_df: pd.DataFrame) -> str:
    f_full = _metric(metrics_df, "forward", "full", "official_exact_match")
    f_target = _metric(metrics_df, "forward", "target_encoder_oracle", "official_exact_match")
    r_full = _metric(metrics_df, "retro", "full", "official_exact_match")
    r_target = _metric(metrics_df, "retro", "target_encoder_oracle", "official_exact_match")
    f_parallel = _metric(metrics_df, "forward", "parallel_only", "official_exact_match")
    r_parallel = _metric(metrics_df, "retro", "parallel_only", "official_exact_match")
    near_full = abs(f_target - f_full) <= 0.02 and abs(r_target - r_full) <= 0.02

    if near_full:
        risk = (
            "The target encoder oracle is close to the learned endpoint, so the main narrative risk is overstating the "
            "decoder-interface limitation. The cleaner statement is that the learned update does not place enough executable "
            "mass in the target-reference-aligned component by itself."
        )
    else:
        risk = (
            "The target encoder oracle is below the learned endpoint, so the main narrative risk is treating `Enc(G_target)` "
            "as an executable endpoint. The safer account is that it is an alignment reference for decomposing the learned "
            "update, while the decoder is calibrated to states produced by the source-conditioned transformation."
        )

    replacement = (
        "We decompose the learned update using the encoded target only as a reference. Specifically, with raw-anchor "
        "`S0 = Enc(G_source)`, we write `g = Enc(G_target) - S0` and split the learned endpoint update "
        "`Delta z = S1 - S0` into a component aligned with `g` and a residual component. This construction does not assume "
        "that `Enc(G_target)` is itself a decoder-executable endpoint. In a direct oracle audit, decoding `Enc(G_target)` "
        f"gives forward/retro exact match `{f_target:.4f}`/`{r_target:.4f}`, compared with `{f_full:.4f}`/`{r_full:.4f}` "
        "for the learned endpoint `S1`. Thus the target encoder latent is best interpreted as an alignment reference for "
        "measuring update geometry. The executable state is produced by the learned source-conditioned transformation and "
        "its task adapter; the residual term captures update content that is not explained by simple alignment with the "
        "target-reference direction."
    )
    if near_full:
        replacement = (
            "We decompose the learned update using the encoded target as a reference. With raw-anchor `S0 = Enc(G_source)`, "
            "we write `g = Enc(G_target) - S0` and split `Delta z = S1 - S0` into an aligned component and a residual "
            "component. The target-encoder oracle decodes near the learned endpoint, but the aligned component alone remains "
            f"much weaker (`parallel_only` forward/retro `{f_parallel:.4f}`/`{r_parallel:.4f}` versus `full` "
            f"`{f_full:.4f}`/`{r_full:.4f}`). This indicates that the learned transformation does not simply advance far "
            "enough in the target-reference direction; the residual component supplies additional executable update content "
            "needed by the decoder."
        )

    lines = [
        "# Target Encoder Oracle Narrative Note",
        "",
        "## Narrative Risk",
        "",
        risk,
        "",
        "## Section 4.2 Replacement Prose",
        "",
        replacement,
        "",
        "## Appendix Protocol Update",
        "",
        "Add this audit to the appendix protocol: decode `S0`, `S0 + Delta z_parallel`, `S0 + Delta z_perp`, `S1`, and `Enc(G_target)` under the raw-anchor convention on the same USPTO-50K test split, reporting official exact match and edit/formed/broken/center proxy metrics for forward and retro.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    if str(args.s0_source) != "raw_anchor":
        raise ValueError("This target-encoder oracle audit must be run with --s0-source raw_anchor.")

    out_dir = ensure_dir(args.output_dir)
    device = torch.device(args.device)
    model, _ = load_model(args.checkpoint, device)
    dataset = load_h5_dataset("test", args.h5_root)
    if int(args.max_samples) > 0:
        dataset = torch.utils.data.Subset(dataset, list(range(min(int(args.max_samples), len(dataset)))))

    sample_df = _collect_sample_rows(
        model=model,
        dataset=dataset,
        device=device,
        batch_size=int(args.eval_batch_size),
        directions=("forward", "retro"),
        s0_source=str(args.s0_source),
    )
    sample_df.to_csv(out_dir / "target_encoder_oracle_sample_metrics.csv", index=False)

    metrics_df = _aggregate_metrics(sample_df)
    metrics_df.to_csv(out_dir / "target_encoder_oracle_metrics.csv", index=False)

    grouped_df = _aggregate_grouped_metrics(sample_df)
    grouped_df.to_csv(out_dir / "target_encoder_oracle_grouped_metrics.csv", index=False)

    command = " ".join(sys.argv)
    _write_text(out_dir / "target_encoder_oracle_summary.md", _build_summary(metrics_df, s0_source=str(args.s0_source), command=command))
    _write_text(out_dir / "target_encoder_oracle_narrative_note.md", _build_narrative_note(metrics_df))
    json_dump(
        {
            "s0_source": str(args.s0_source),
            "variants": VARIANT_ORDER,
            "num_rows": int(sample_df.shape[0]),
            "metrics": metrics_df.to_dict(orient="records"),
        },
        out_dir / "target_encoder_oracle_summary.json",
    )
    print(f"Saved target-encoder oracle audit to {out_dir}")


if __name__ == "__main__":
    main()
