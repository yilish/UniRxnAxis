from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import DEFAULT_CHECKPOINT, DEFAULT_H5_ROOT, DEFAULT_OUTPUT_ROOT, ensure_dir, json_dump, load_h5_dataset, load_model  # noqa: E402
from analysis.readout.eval_parallel_vs_residual import _eval_sample, _move_batch_to_device  # noqa: E402
from analysis.readout.local_subspace_steering import _sample_proxy_row, _sample_with_deltas, _simple_md_table, _write_text  # noqa: E402
from analysis.readout.selective_ablation import _batch_metadata, _build_loader, _decode_endpoint_state, _extract_direction_state  # noqa: E402


@dataclass
class MeanSpec:
    spec_id: str
    recipient_class: int
    donor_class: int
    family: str
    mean_parallel: torch.Tensor
    notes: str


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Targeted parallel-mean steering.")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_targeted_parallel_mean_type1_to_type3")
    p.add_argument("--recipient-class", type=int, default=3)
    p.add_argument("--donor-class", type=int, default=1)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--train-batch-size", type=int, default=256)
    p.add_argument("--eval-batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _slice_state(state: Dict[str, Any], local_idx: np.ndarray) -> Dict[str, Any]:
    idx = torch.as_tensor(local_idx, device=state["s0_bld"].device, dtype=torch.long)
    out = dict(state)
    out["anchor_enc"] = state["anchor_enc"][:, idx]
    out["s0_bld"] = state["s0_bld"][idx]
    out["s1_bld"] = state["s1_bld"][idx]
    out["target_bld"] = state["target_bld"][idx]
    out["delta_parallel_bld"] = state["delta_parallel_bld"][idx]
    out["delta_perp_bld"] = state["delta_perp_bld"][idx]
    out["flow_mask_bld"] = state["flow_mask_bld"][idx]
    out["decoder_padding_mask"] = state["decoder_padding_mask"][idx]
    out["decode_src_bond"] = state["decode_src_bond"][idx]
    out["decode_src_element"] = state["decode_src_element"][idx] if state["decode_src_element"] is not None else None
    out["raw_src_mask"] = state["raw_src_mask"][idx] if state["raw_src_mask"] is not None else None
    out["rxn_class_ids"] = state["rxn_class_ids"][idx]
    out["dir_id"] = state["dir_id"][idx]
    return out


def _collect_parallel_means(
    model: torch.nn.Module,
    dataset,
    *,
    device: torch.device,
    batch_size: int,
    classes: List[int],
) -> Dict[int, torch.Tensor]:
    sums: Dict[int, torch.Tensor] = {}
    counts: Dict[int, torch.Tensor] = {}
    for batch_cpu_raw in _build_loader(dataset, batch_size=batch_size, shuffle=False):
        batch_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch_cpu_raw.items()}
        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch, direction="retro")
        meta = _batch_metadata(batch_cpu)
        rc_arr = np.asarray(meta["reaction_class"], dtype=int)
        delta_parallel = state["delta_parallel_bld"].detach().cpu().float()
        flow_mask = state["flow_mask_bld"].detach().cpu().float()
        for rc in classes:
            idx = np.where(rc_arr == rc)[0]
            if idx.size == 0:
                continue
            part = delta_parallel[idx] * flow_mask[idx]
            mask = flow_mask[idx]
            if rc not in sums:
                sums[rc] = part.sum(dim=0)
                counts[rc] = mask.sum(dim=0)
            else:
                sums[rc] += part.sum(dim=0)
                counts[rc] += mask.sum(dim=0)
    means = {}
    for rc in classes:
        denom = counts[rc].clamp_min(1e-6)
        means[rc] = sums[rc] / denom
    return means


def _make_random_like(mean_parallel: torch.Tensor, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    rnd = torch.randn(mean_parallel.shape, generator=gen, dtype=mean_parallel.dtype)
    rnd = rnd / rnd.norm().clamp_min(1e-8)
    rnd = rnd * mean_parallel.norm().clamp_min(1e-8)
    return rnd


def _aggregate(sample_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for spec_id, sub in sample_df.groupby("spec_id", sort=False):
        spec = sub.iloc[0]
        for alpha, part in sub.groupby("alpha", sort=True):
            rows.append(
                {
                    "spec_id": spec_id,
                    "recipient_class": int(spec["recipient_class"]),
                    "donor_class": int(spec["donor_class"]),
                    "family": str(spec["family"]),
                    "alpha": float(alpha),
                    "n": int(part.shape[0]),
                    "official_accuracy": float(part["official_correct"].mean()),
                    "edit_count_match": float(part["edit_count_match"].mean()),
                    "edit_pair_f1": float(part["edit_pair_f1"].mean()),
                    "formed_f1": float(part["formed_f1"].mean()),
                    "broken_f1": float(part["broken_f1"].mean()),
                    "center_atom_f1": float(part["center_atom_f1"].mean()),
                }
            )
    out = pd.DataFrame(rows)
    base = out[out["alpha"] == 0.0].rename(
        columns={
            "official_accuracy": "baseline_official_accuracy",
            "edit_count_match": "baseline_edit_count_match",
            "edit_pair_f1": "baseline_edit_pair_f1",
            "formed_f1": "baseline_formed_f1",
            "broken_f1": "baseline_broken_f1",
            "center_atom_f1": "baseline_center_atom_f1",
        }
    )
    out = out.merge(
        base[
            [
                "spec_id",
                "baseline_official_accuracy",
                "baseline_edit_count_match",
                "baseline_edit_pair_f1",
                "baseline_formed_f1",
                "baseline_broken_f1",
                "baseline_center_atom_f1",
            ]
        ],
        on="spec_id",
        how="left",
    )
    for name in ["official_accuracy", "edit_count_match", "edit_pair_f1", "formed_f1", "broken_f1", "center_atom_f1"]:
        out[f"{name}_delta_vs_alpha0"] = out[name] - out[f"baseline_{name}"]
    return out


def _plot(metrics_df: pd.DataFrame, out_path: Path) -> None:
    colors = {"same_mean": (30, 98, 180), "donor_mean": (214, 39, 40), "random_same_norm": (44, 160, 44)}
    labels = {"same_mean": "Same mean", "donor_mean": "Donor mean", "random_same_norm": "Random"}
    panels = [("official_accuracy", "Accuracy"), ("edit_pair_f1", "Edit-Pair F1"), ("center_atom_f1", "Center F1")]
    w, h = 1180, 360
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    draw.text((20, 12), "Parallel mean steering", fill="black", font=font)
    alphas = sorted(metrics_df["alpha"].unique().tolist())
    for i, (metric, title) in enumerate(panels):
        x, y, pw, ph = 20 + i * 385, 40, 360, 280
        draw.rectangle([x, y, x + pw, y + ph], outline="black", width=1)
        draw.text((x + 6, y - 16), title, fill="black", font=font)
        vals = metrics_df[metric].tolist()
        y_min = max(0.0, min(vals) - 0.05)
        y_max = min(1.0, max(vals) + 0.05)
        ax_left, ax_right, ax_top, ax_bottom = x + 36, x + pw - 10, y + 18, y + ph - 28
        draw.line([ax_left, ax_top, ax_left, ax_bottom], fill="black", width=1)
        draw.line([ax_left, ax_bottom, ax_right, ax_bottom], fill="black", width=1)
        for alpha in alphas:
            frac = (alpha - min(alphas)) / (max(alphas) - min(alphas))
            xx = int(ax_left + frac * (ax_right - ax_left))
            draw.line([xx, ax_bottom, xx, ax_bottom + 4], fill="black", width=1)
            draw.text((xx - 10, ax_bottom + 6), f"{alpha:g}", fill="black", font=font)
        for fam in ["same_mean", "donor_mean", "random_same_norm"]:
            fam_df = metrics_df[metrics_df["family"] == fam].sort_values("alpha")
            pts = []
            for row in fam_df.itertuples(index=False):
                fx = (float(row.alpha) - min(alphas)) / (max(alphas) - min(alphas))
                fy = (float(getattr(row, metric)) - y_min) / max(1e-8, y_max - y_min)
                pts.append((int(ax_left + fx * (ax_right - ax_left)), int(ax_bottom - fy * (ax_bottom - ax_top))))
            if len(pts) >= 2:
                draw.line(pts, fill=colors[fam], width=2)
            for px, py in pts:
                draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=colors[fam], outline=colors[fam])
        lx, ly = x + pw - 120, y + 8
        for j, fam in enumerate(["same_mean", "donor_mean", "random_same_norm"]):
            yy = ly + 14 * j
            draw.line([lx, yy + 5, lx + 16, yy + 5], fill=colors[fam], width=2)
            draw.text((lx + 22, yy), labels[fam], fill="black", font=font)
    img.save(out_path)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    device = torch.device(args.device)
    model, _ = load_model(args.checkpoint, device=device)
    train_dataset = load_h5_dataset("train", args.h5_root)
    test_dataset = load_h5_dataset("test", args.h5_root)

    means = _collect_parallel_means(
        model,
        train_dataset,
        device=device,
        batch_size=int(args.train_batch_size),
        classes=[int(args.recipient_class), int(args.donor_class)],
    )
    rand_mean = _make_random_like(means[int(args.donor_class)], seed=int(args.seed) + 1234)

    specs = [
        MeanSpec(f"recipient_{args.recipient_class}_same_mean", int(args.recipient_class), int(args.recipient_class), "same_mean", means[int(args.recipient_class)], "class mean delta_parallel"),
        MeanSpec(f"recipient_{args.recipient_class}_donor_{args.donor_class}_mean", int(args.recipient_class), int(args.donor_class), "donor_mean", means[int(args.donor_class)], "donor class mean delta_parallel"),
        MeanSpec(f"recipient_{args.recipient_class}_random_mean", int(args.recipient_class), -1, "random_same_norm", rand_mean, "random same-norm parallel mean"),
    ]
    pd.DataFrame(
        [{"spec_id": s.spec_id, "recipient_class": s.recipient_class, "donor_class": s.donor_class, "family": s.family, "notes": s.notes} for s in specs]
    ).to_csv(out_dir / "targeted_parallel_mean_metadata.csv", index=False)

    alphas = [-0.5, 0.0, 0.5]
    sample_rows: List[Dict[str, Any]] = []
    offset = 0
    for batch_cpu_raw in _build_loader(test_dataset, batch_size=int(args.eval_batch_size), shuffle=False):
        batch_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch_cpu_raw.items()}
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        meta = _batch_metadata(batch_cpu)
        rc_arr = np.asarray(meta["reaction_class"], dtype=int)
        local_idx = np.where(rc_arr == int(args.recipient_class))[0]
        if local_idx.size == 0:
            offset += len(rc_arr)
            continue
        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch, direction="retro")
        rc_state = _slice_state(state, local_idx)
        baseline_all = _decode_endpoint_state(state, state["s0_bld"] + state["delta_parallel_bld"] + state["delta_perp_bld"])
        baseline_out = {k: v[local_idx] for k, v in baseline_all.items()}
        for spec in specs:
            steer = spec.mean_parallel.to(device=device, dtype=rc_state["delta_parallel_bld"].dtype).unsqueeze(0)
            steer = steer * rc_state["flow_mask_bld"]
            for alpha in alphas:
                if float(alpha) == 0.0:
                    sample_out = baseline_out
                else:
                    endpoint = rc_state["s0_bld"] + rc_state["delta_parallel_bld"] + float(alpha) * steer + rc_state["delta_perp_bld"]
                    sample_out = _decode_endpoint_state(rc_state, endpoint)
                for j, gj in enumerate(local_idx.tolist()):
                    single_batch = {k: (v[gj:gj+1] if isinstance(v, torch.Tensor) else [v[gj]]) for k, v in batch_cpu.items()}
                    eval_row = _eval_sample(batch_cpu=single_batch, sample_out={k: v[j:j+1] for k, v in sample_out.items()}, direction="retro")
                    proxy = _sample_proxy_row(batch_cpu=single_batch, sample_out={k: v[j:j+1] for k, v in sample_out.items()}, direction="retro", eval_row=eval_row, sample_id=offset + gj)
                    sample_rows.append({"spec_id": spec.spec_id, "recipient_class": spec.recipient_class, "donor_class": spec.donor_class, "family": spec.family, "alpha": float(alpha), **proxy})
        offset += len(rc_arr)

    sample_df = pd.DataFrame(sample_rows)
    sample_df = _sample_with_deltas(sample_df)
    sample_df.to_csv(out_dir / "targeted_parallel_mean_sample_rows.csv", index=False)
    metrics_df = _aggregate(sample_df)
    metrics_df.to_csv(out_dir / "targeted_parallel_mean_metrics.csv", index=False)
    _plot(metrics_df, out_dir / "targeted_parallel_mean_plot.png")
    rows = []
    for fam in ["same_mean", "donor_mean", "random_same_norm"]:
        fam_df = metrics_df[metrics_df["family"] == fam].set_index("alpha")
        rows.append([fam, f"{fam_df.loc[-0.5,'official_accuracy']:.4f}", f"{fam_df.loc[-0.5,'edit_pair_f1']:.4f}", f"{fam_df.loc[0.5,'official_accuracy']:.4f}", f"{fam_df.loc[0.5,'edit_pair_f1']:.4f}"])
    _write_text(out_dir / "targeted_parallel_mean_summary.md", "\n".join([
        "# Targeted Parallel Mean Steering Summary",
        "",
        f"- recipient class: `{int(args.recipient_class)}`",
        f"- donor class: `{int(args.donor_class)}`",
        "- intervention: keep `Δz_perp` fixed, steer only by adding a class mean `Δz_parallel` template.",
        "",
        _simple_md_table(["family", "Acc@-0.5", "Edit@-0.5", "Acc@+0.5", "Edit@+0.5"], rows),
        "",
    ]) + "\n")
    json_dump({"recipient_class": int(args.recipient_class), "donor_class": int(args.donor_class), "num_rows": int(sample_df.shape[0])}, out_dir / "targeted_parallel_mean_summary.json")


if __name__ == "__main__":
    main()
