from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_H5_ROOT,
    DEFAULT_OUTPUT_ROOT,
    _decode_with_mask,
    _direction_keys,
    _split_reaction_smiles,
    compare_reaction_prediction,
    ensure_dir,
    json_dump,
    load_h5_dataset,
    load_model,
    markdown_table,
)


DEFAULT_OUTPUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_parallel_vs_residual"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Functional eval for URF parallel vs residual update components.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--s0-source",
        choices=["adapted", "raw_anchor"],
        default="raw_anchor",
        help="S0 definition for no_update/parallel/residual variants.",
    )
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


@torch.no_grad()
def _variant_sample_outputs(
    model: torch.nn.Module,
    batch: Dict[str, Any],
    *,
    direction: str,
    s0_source: str = "raw_anchor",
) -> Dict[str, Dict[str, torch.Tensor]]:
    base = model.module if hasattr(model, "module") else model
    direction_norm = str(direction).lower()
    s0_source_norm = str(s0_source).lower()
    if s0_source_norm not in {"adapted", "raw_anchor"}:
        raise ValueError("s0_source must be one of {'adapted', 'raw_anchor'}")
    keys = _direction_keys(direction_norm)

    anchor_key = keys["anchor_which"]
    target_key = keys["target_which"]
    decode_src_bond = batch[keys["decode_src_bond"]]
    decode_src_element = batch[keys["decode_src_element"]]
    raw_src_mask = batch[keys["raw_src_mask"]]

    rxn_class_ids = base._get_rxn_class_ids(
        batch,
        batch_size=int(batch[f"{anchor_key}_element"].shape[0]),
        device=batch[f"{anchor_key}_element"].device,
    )
    anchor_enc, anchor_mask = base._encode_graph(
        batch,
        which=anchor_key,
        rxn_class_ids=rxn_class_ids,
        rxn_class_debug=None,
    )
    target_enc, target_mask = base._encode_graph(
        batch,
        which=target_key,
        rxn_class_ids=rxn_class_ids,
        rxn_class_debug=None,
    )
    anchor_mask_bool = anchor_mask.bool() if anchor_mask.dtype != torch.bool else anchor_mask
    target_mask_bool = target_mask.bool() if target_mask.dtype != torch.bool else target_mask
    null_mask = base._build_nplusk_padding_mask(anchor_mask_bool, base.flow_train_dummy_slots)
    global_padding = anchor_mask_bool & target_mask_bool
    decoder_padding_mask = null_mask
    masks = base._build_window_masks(anchor_mask_bool)
    active_mask = masks["active_mask"]

    z_shared_bld, traj = base._run_urf(
        anchor_enc.permute(1, 0, 2),
        direction=direction_norm,
        null_mask=null_mask,
        rxn_class_ids=rxn_class_ids,
        rxn_class_debug=None,
    )
    if s0_source_norm == "raw_anchor":
        s0_bld = anchor_enc.permute(1, 0, 2)
    else:
        s0_bld, _ = base._apply_task_adapter(
            traj[0],
            direction=direction_norm,
            padding_mask=null_mask,
        )
    s1_bld, _ = base._apply_task_adapter(
        traj[-1],
        direction=direction_norm,
        padding_mask=null_mask,
    )
    target_bld = target_enc.permute(1, 0, 2)

    delta = s1_bld - s0_bld
    g = target_bld - s0_bld
    flow_mask = ((~target_mask_bool) & active_mask).unsqueeze(-1).float()
    g_masked = g * flow_mask
    delta_masked = delta * flow_mask
    dot = (delta_masked * g_masked).sum(dim=(1, 2))
    g_norm_sq = g_masked.square().sum(dim=(1, 2)).clamp_min(1e-8)
    proj_scale = dot / g_norm_sq
    delta_parallel = proj_scale[:, None, None] * g_masked
    delta_perp = delta - delta_parallel

    endpoint_variants = {
        "full": s1_bld,
        "no_update": s0_bld,
        "parallel_only": s0_bld + delta_parallel,
        "residual_only": s0_bld + delta_perp,
    }

    dir_id, _ = base._build_direction_context(
        direction=direction_norm,
        batch_size=anchor_enc.shape[1],
        device=anchor_enc.device,
        dtype=anchor_enc.dtype,
    )

    out: Dict[str, Dict[str, torch.Tensor]] = {}
    for variant_name, endpoint_bld in endpoint_variants.items():
        endpoint_lbd = endpoint_bld.permute(1, 0, 2)
        delta_lbd = endpoint_lbd - anchor_enc
        z_decode = base._compose_decoder_input(
            src_enc=anchor_enc,
            delta=delta_lbd,
            z1=endpoint_lbd,
            input_mode=str(base.decoder_cfg.input_mode or "fuse").lower(),
            delta_fuser=base.delta_fuser,
        )
        z_decode = base._inject_decoder_direction(z_decode, dir_id)
        z_decode = base._inject_decoder_rxn_class(z_decode, rxn_class_ids)
        z_decode = z_decode.masked_fill(decoder_padding_mask.transpose(0, 1).unsqueeze(-1), 0.0)
        sample_out = base._sample_decoder_heads(
            src_embedding=z_decode,
            src_bond=decode_src_bond,
            padding_mask=decoder_padding_mask,
            rxn_class_ids=rxn_class_ids,
        )

        if decode_src_element is not None and "element" in sample_out:
            src_element = decode_src_element.to(sample_out["element"].device).long()
            pred_element = sample_out["element"].long()
            keep_src_mask = src_element > 0
            locked_element = torch.where(keep_src_mask, src_element, pred_element)
            sample_out["element_raw"] = pred_element
            sample_out["element"] = locked_element
            if "pred_element" in sample_out:
                sample_out["pred_element_raw"] = sample_out["pred_element"]
                sample_out["pred_element"] = locked_element

        forward_no_growth_mask = None
        if direction_norm == "forward" and "element" in sample_out and raw_src_mask is not None:
            forward_no_growth_mask = raw_src_mask.to(sample_out["element"].device).bool()

        if "element" in sample_out:
            export_pad = decoder_padding_mask.to(sample_out["element"].device).bool()
            if forward_no_growth_mask is not None:
                export_pad = export_pad | forward_no_growth_mask
            sample_out["element"] = sample_out["element"].masked_fill(export_pad, 0)
            if "pred_element" in sample_out:
                sample_out["pred_element"] = sample_out["pred_element"].masked_fill(export_pad, 0)
            sample_out["export_padding_mask"] = export_pad

        out[variant_name] = {k: v.detach().cpu() for k, v in sample_out.items() if isinstance(v, torch.Tensor)}
    return out


def _eval_sample(
    *,
    batch_cpu: Dict[str, Any],
    sample_out: Dict[str, torch.Tensor],
    direction: str,
) -> Dict[str, Any]:
    direction_norm = str(direction).lower()
    keys = _direction_keys(direction_norm)
    rxn_smiles = batch_cpu["rxn_smiles"][0]
    reactant_smiles, product_smiles = _split_reaction_smiles(rxn_smiles)
    gt_smiles = product_smiles if keys["gt_side"] == "product" else reactant_smiles

    if direction_norm == "retro":
        eval_element = sample_out["element"]
        src_mask = batch_cpu["tgt_mask"]
        src_element_for_filter = batch_cpu["tgt_element"]
        end_mask = batch_cpu["src_mask"]
    else:
        eval_element = batch_cpu["src_element"]
        src_mask = batch_cpu["src_mask"]
        src_element_for_filter = batch_cpu["src_element"]
        end_mask = batch_cpu["tgt_mask"]

    pred_bond = sample_out["bond"]
    pred_aroma = sample_out["aroma"]
    pred_charge = sample_out["charge"]
    blind_smiles = _decode_with_mask(
        element=eval_element[0],
        mask=None,
        bond=pred_bond[0],
        aroma=pred_aroma[0],
        charge=pred_charge[0],
        element_src=src_element_for_filter[0],
    )
    oracle_target_smiles = _decode_with_mask(
        element=eval_element[0],
        mask=end_mask[0],
        bond=pred_bond[0],
        aroma=pred_aroma[0],
        charge=pred_charge[0],
        element_src=src_element_for_filter[0],
    )
    oracle_src_support_smiles = _decode_with_mask(
        element=eval_element[0],
        mask=src_mask[0],
        bond=pred_bond[0],
        aroma=pred_aroma[0],
        charge=pred_charge[0],
        element_src=src_element_for_filter[0],
    )
    pred_smiles = oracle_target_smiles if direction_norm == "forward" else blind_smiles
    correct = compare_reaction_prediction(
        pred_smiles,
        gt_smiles,
        direction=direction_norm,
        forward_policy="official",
    )
    return {
        "pred_smiles": pred_smiles,
        "gt_smiles": gt_smiles,
        "blind_smiles": blind_smiles,
        "oracle_target_smiles": oracle_target_smiles,
        "oracle_src_support_smiles": oracle_src_support_smiles,
        "official_correct": int(bool(correct)),
    }


def _plot_metrics(metrics_df: pd.DataFrame, plot_path: Path) -> None:
    import matplotlib.pyplot as plt

    order = ["full", "parallel_only", "residual_only", "no_update"]
    colors = {"forward": "#1f77b4", "retro": "#d62728"}
    fig, ax = plt.subplots(figsize=(8, 4))
    x = list(range(len(order)))
    width = 0.35
    for offset, direction in zip((-width / 2, width / 2), ("forward", "retro")):
        sub = metrics_df[metrics_df["direction"] == direction].set_index("variant")
        heights = [float(sub.loc[v, "accuracy"]) for v in order]
        ax.bar([i + offset for i in x], heights, width=width, color=colors[direction], alpha=0.8, label=direction)
    ax.set_xticks(x, order)
    ax.set_ylabel("Official accuracy")
    ax.set_title("Parallel vs Residual Functional Ablation")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _summary_markdown(metrics_df: pd.DataFrame, *, s0_source: str = "raw_anchor") -> str:
    table = markdown_table(
        ["direction", "variant", "accuracy", "drop_vs_full"],
        [
            [
                row["direction"],
                row["variant"],
                f"{row['accuracy']:.4f}",
                f"{row['drop_vs_full']:.4f}",
            ]
            for _, row in metrics_df.iterrows()
        ],
    )

    def _m(direction: str, variant: str) -> float:
        return float(metrics_df[(metrics_df["direction"] == direction) & (metrics_df["variant"] == variant)].iloc[0]["accuracy"])

    f_full, f_par, f_res, f_s0 = (_m("forward", v) for v in ["full", "parallel_only", "residual_only", "no_update"])
    r_full, r_par, r_res, r_s0 = (_m("retro", v) for v in ["full", "parallel_only", "residual_only", "no_update"])

    if str(s0_source) == "raw_anchor":
        s0_note = "- `S0/no_update` uses raw unadapted `anchor_enc`; `S1/full` uses the normal task-adapted endpoint latent."
    else:
        s0_note = "- `S0/no_update` uses the original task-adapted `urf_step_0` readout; `S1/full` uses the normal task-adapted endpoint latent."

    return "\n\n".join(
        [
            "# Functional Summary",
            "## Setup",
            "- Intervention point: the task-adapted endpoint latent `endpoint_lbd` immediately before `_compose_decoder_input(...)`.",
            s0_note,
            "- `full` uses the normal `S1` endpoint latent.",
            "- `parallel_only` keeps only the projection of the URF update onto the endpoint displacement direction.",
            "- `residual_only` drops that shared endpoint-directed component and keeps only the orthogonal residual.",
            "- `no_update` uses `S0` directly.",
            "- Forward uses the accepted official forward oracle-target-support correctness; retro uses the official blind-retro correctness.",
            "## Metrics",
            table,
            "## Interpretation",
            f"- Forward: `full={f_full:.4f}`, `parallel_only={f_par:.4f}`, `residual_only={f_res:.4f}`, `no_update={f_s0:.4f}`.",
            f"- Retro: `full={r_full:.4f}`, `parallel_only={r_par:.4f}`, `residual_only={r_res:.4f}`, `no_update={r_s0:.4f}`.",
            f"- The drop from `full` to `parallel_only` isolates the cost of removing the residual: forward `{(f_full - f_par):.4f}`, retro `{(r_full - r_par):.4f}`.",
            f"- The drop from `full` to `residual_only` isolates the cost of removing the shared endpoint-directed commitment: forward `{(f_full - f_res):.4f}`, retro `{(r_full - r_res):.4f}`.",
            "- If `parallel_only` stays close to `full`, then the endpoint-directed component is sufficient for most performance. If it falls meaningfully below `full`, then the orthogonal residual is functionally important despite its small norm.",
        ]
    )


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    device = torch.device(args.device)

    model, cfg = load_model(args.checkpoint, device)
    dataset = load_h5_dataset("test", args.h5_root)
    loader = DataLoader(
        dataset,
        batch_size=int((cfg.get("eval", {}) or {}).get("batch_size", 128)),
        shuffle=False,
        num_workers=0,
    )

    labels_forward = pd.read_csv(DEFAULT_OUTPUT_ROOT / "uspto50k_urf_forward_test_0samples" / "labels.csv")
    labels_retro = pd.read_csv(DEFAULT_OUTPUT_ROOT / "uspto50k_urf_retro_test_0samples" / "labels.csv")

    sample_rows: List[Dict[str, Any]] = []
    sample_id = 0
    for direction, labels_df in (("forward", labels_forward), ("retro", labels_retro)):
        for batch_cpu_raw in loader:
            batch_cpu = {
                k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                for k, v in batch_cpu_raw.items()
            }
            if "src_mask" not in batch_cpu and "src_element" in batch_cpu:
                batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
            if "tgt_mask" not in batch_cpu and "tgt_element" in batch_cpu:
                batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
            batch = _move_batch_to_device(batch_cpu_raw, device)
            variants = _variant_sample_outputs(model, batch, direction=direction, s0_source=args.s0_source)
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
                    eval_row = _eval_sample(batch_cpu=single_batch, sample_out=single_out, direction=direction)
                    label_row = labels_df.iloc[sample_id + j]
                    sample_rows.append(
                        {
                            "sample_id": int(sample_id + j),
                            "direction": direction,
                            "variant": variant_name,
                            "s0_source": str(args.s0_source),
                            "reaction_class": int(label_row["reaction_class"]),
                            "bond_edit_count_bucket": str(label_row["bond_edit_count_bucket"]),
                            "official_correct": int(eval_row["official_correct"]),
                            "pred_smiles": eval_row["pred_smiles"],
                            "gt_smiles": eval_row["gt_smiles"],
                        }
                    )
            sample_id += batch_size
        sample_id = 0

    sample_df = pd.DataFrame(sample_rows)
    sample_df.to_csv(out_dir / "sample_predictions.csv", index=False)

    metrics_df = (
        sample_df.groupby(["direction", "variant"], as_index=False)["official_correct"]
        .mean()
        .rename(columns={"official_correct": "accuracy"})
    )
    metrics_df["num_samples"] = sample_df.groupby(["direction", "variant"]).size().to_numpy()
    full_map = (
        metrics_df[metrics_df["variant"] == "full"]
        .set_index("direction")["accuracy"]
        .to_dict()
    )
    metrics_df["drop_vs_full"] = metrics_df.apply(lambda r: float(full_map[r["direction"]] - r["accuracy"]), axis=1)
    variant_order = pd.Categorical(metrics_df["variant"], categories=["full", "parallel_only", "residual_only", "no_update"], ordered=True)
    metrics_df = metrics_df.assign(_variant_order=variant_order).sort_values(["direction", "_variant_order"]).drop(columns="_variant_order")
    metrics_df.to_csv(out_dir / "metrics.csv", index=False)

    grouped_df = (
        sample_df[sample_df["bond_edit_count_bucket"] != "0"]
        .groupby(["direction", "variant", "reaction_class", "bond_edit_count_bucket"], as_index=False)["official_correct"]
        .mean()
        .rename(columns={"official_correct": "accuracy"})
    )
    grouped_df.to_csv(out_dir / "grouped_metrics.csv", index=False)

    _plot_metrics(metrics_df, out_dir / "parallel_vs_residual_accuracy.png")
    summary_text = _summary_markdown(metrics_df, s0_source=args.s0_source)
    (out_dir / "functional_summary.md").write_text(summary_text, encoding="utf-8")
    json_dump(
        {
            "metrics": metrics_df.to_dict(orient="records"),
            "s0_source": str(args.s0_source),
        },
        out_dir / "functional_summary.json",
    )
    print(f"Saved parallel-vs-residual eval to {out_dir}")


if __name__ == "__main__":
    main()
