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
from analysis.readout.lowrank_and_amplitude import _fit_random_subspace, _fit_target_pca_subspace, _subspace_projection  # noqa: E402
from analysis.readout.selective_ablation import _batch_metadata, _build_loader, _collect_delta_perp_features, _decode_endpoint_state, _extract_direction_state  # noqa: E402


@dataclass
class Spec:
    spec_id: str
    recipient_class: int
    donor_class: int
    family: str
    rank: int
    basis: np.ndarray
    notes: str


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Targeted residual subspace swap.")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_targeted_subspace_swap_type1_to_type3")
    p.add_argument("--recipient-class", type=int, default=3)
    p.add_argument("--donor-class", type=int, default=1)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--train-batch-size", type=int, default=256)
    p.add_argument("--eval-batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _slice_state(state: Dict[str, Any], local_idx: np.ndarray) -> Dict[str, Any]:
    idx = torch.as_tensor(local_idx, device=state["s0_bld"].device, dtype=torch.long)
    out = dict(state)
    for k in ["s0_bld", "s1_bld", "target_bld", "delta_parallel_bld", "delta_perp_bld", "flow_mask_bld", "decoder_padding_mask", "decode_src_bond", "rxn_class_ids", "dir_id"]:
        out[k] = state[k][idx]
    out["anchor_enc"] = state["anchor_enc"][:, idx]
    out["decode_src_element"] = state["decode_src_element"][idx] if state["decode_src_element"] is not None else None
    out["raw_src_mask"] = state["raw_src_mask"][idx] if state["raw_src_mask"] is not None else None
    return out


def _aggregate(sample_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for spec_id, sub in sample_df.groupby("spec_id", sort=False):
        spec = sub.iloc[0]
        for alpha, part in sub.groupby("alpha", sort=True):
            rows.append(
                {
                    "spec_id": spec_id,
                    "recipient_class": int(spec["recipient_class"]),
                    "donor_class": int(spec["donor_class"]),
                    "family": str(spec["family"]),
                    "rank": int(spec["rank"]),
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
        on=["spec_id"],
        how="left",
    )
    for name in ["official_accuracy", "edit_count_match", "edit_pair_f1", "formed_f1", "broken_f1", "center_atom_f1"]:
        out[f"{name}_delta_vs_alpha0"] = out[name] - out[f"baseline_{name}"]
    return out


def _plot(metrics_df: pd.DataFrame, out_path: Path) -> None:
    colors = {"same_class": (30, 98, 180), "donor_class": (214, 39, 40), "random_same_rank": (44, 160, 44)}
    labels = {"same_class": "Same-class", "donor_class": "Donor-class", "random_same_rank": "Random"}
    panels = [("official_accuracy", "Accuracy"), ("edit_pair_f1", "Edit-Pair F1"), ("center_atom_f1", "Center F1")]
    w, h = 1180, 360
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    draw.text((20, 12), "Targeted subspace swap", fill="black", font=font)
    for i, (metric, title) in enumerate(panels):
        x, y, pw, ph = 20 + i * 385, 40, 360, 280
        sub = metrics_df.copy()
        draw.rectangle([x, y, x + pw, y + ph], outline="black", width=1)
        draw.text((x + 6, y - 16), title, fill="black", font=font)
        vals = sub[metric].tolist()
        y_min = max(0.0, min(vals) - 0.05)
        y_max = min(1.0, max(vals) + 0.05)
        ax_left, ax_right, ax_top, ax_bottom = x + 36, x + pw - 10, y + 18, y + ph - 28
        draw.line([ax_left, ax_top, ax_left, ax_bottom], fill="black", width=1)
        draw.line([ax_left, ax_bottom, ax_right, ax_bottom], fill="black", width=1)
        alphas = sorted(metrics_df["alpha"].unique().tolist())
        for alpha in alphas:
            frac = (alpha - min(alphas)) / (max(alphas) - min(alphas))
            xx = int(ax_left + frac * (ax_right - ax_left))
            draw.line([xx, ax_bottom, xx, ax_bottom + 4], fill="black", width=1)
            draw.text((xx - 10, ax_bottom + 6), f"{alpha:g}", fill="black", font=font)
        for fam in ["same_class", "donor_class", "random_same_rank"]:
            fam_df = sub[sub["family"] == fam].sort_values("alpha")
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
        for j, fam in enumerate(["same_class", "donor_class", "random_same_rank"]):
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

    train_features = _collect_delta_perp_features(model, train_dataset, direction="retro", device=device, batch_size=int(args.train_batch_size))
    features = np.stack(train_features["feature"].to_numpy()).astype(np.float32)
    labels = train_features["reaction_class"].tolist()
    dim = int(features.shape[1])
    same_basis = _fit_target_pca_subspace(features, labels, target_value=int(args.recipient_class), rank=int(args.rank))
    donor_basis = _fit_target_pca_subspace(features, labels, target_value=int(args.donor_class), rank=int(args.rank))
    rand_basis = _fit_random_subspace(dim, rank=int(args.rank), seed=int(args.seed) + 999)
    specs = [
        Spec(f"recipient_{args.recipient_class}_same_r{args.rank}", int(args.recipient_class), int(args.recipient_class), "same_class", int(args.rank), same_basis, "recipient own learned subspace"),
        Spec(f"recipient_{args.recipient_class}_donor_{args.donor_class}_r{args.rank}", int(args.recipient_class), int(args.donor_class), "donor_class", int(args.rank), donor_basis, "targeted donor learned subspace"),
        Spec(f"recipient_{args.recipient_class}_random_r{args.rank}", int(args.recipient_class), -1, "random_same_rank", int(args.rank), rand_basis, "random control"),
    ]
    pd.DataFrame([{"spec_id": s.spec_id, "recipient_class": s.recipient_class, "donor_class": s.donor_class, "family": s.family, "rank": s.rank, "notes": s.notes} for s in specs]).to_csv(out_dir / "targeted_subspace_swap_metadata.csv", index=False)

    sample_rows: List[Dict[str, Any]] = []
    offset = 0
    alphas = [-0.5, 0.0, 0.5]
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
        proj_cache = {}
        for s in specs:
            basis = torch.as_tensor(s.basis, device=device, dtype=state["delta_perp_bld"].dtype)
            proj_cache[s.family] = _subspace_projection(rc_state["delta_perp_bld"], rc_state["flow_mask_bld"], basis)
        for s in specs:
            for alpha in alphas:
                if float(alpha) == 0.0:
                    sample_out = baseline_out
                else:
                    endpoint = rc_state["s0_bld"] + rc_state["delta_parallel_bld"] + rc_state["delta_perp_bld"] + float(alpha) * proj_cache[s.family]
                    sample_out = _decode_endpoint_state(rc_state, endpoint)
                for j, gj in enumerate(local_idx.tolist()):
                    single_batch = {k: (v[gj:gj+1] if isinstance(v, torch.Tensor) else [v[gj]]) for k, v in batch_cpu.items()}
                    eval_row = _eval_sample(batch_cpu=single_batch, sample_out={k: v[j:j+1] for k, v in sample_out.items()}, direction="retro")
                    proxy = _sample_proxy_row(batch_cpu=single_batch, sample_out={k: v[j:j+1] for k, v in sample_out.items()}, direction="retro", eval_row=eval_row, sample_id=offset + gj)
                    sample_rows.append({"spec_id": s.spec_id, "recipient_class": s.recipient_class, "donor_class": s.donor_class, "family": s.family, "rank": s.rank, "alpha": float(alpha), **proxy})
        offset += len(rc_arr)

    sample_df = pd.DataFrame(sample_rows)
    sample_df = _sample_with_deltas(sample_df)
    sample_df.to_csv(out_dir / "targeted_subspace_swap_sample_rows.csv", index=False)
    metrics_df = _aggregate(sample_df)
    metrics_df.to_csv(out_dir / "targeted_subspace_swap_metrics.csv", index=False)
    _plot(metrics_df, out_dir / "targeted_subspace_swap_plot.png")
    rows = []
    for fam in ["same_class", "donor_class", "random_same_rank"]:
        fam_df = metrics_df[metrics_df["family"] == fam].set_index("alpha")
        rows.append([fam, f"{fam_df.loc[-0.5,'official_accuracy']:.4f}", f"{fam_df.loc[-0.5,'edit_pair_f1']:.4f}", f"{fam_df.loc[0.5,'official_accuracy']:.4f}", f"{fam_df.loc[0.5,'edit_pair_f1']:.4f}"])
    _write_text(out_dir / "targeted_subspace_swap_summary.md", "\n".join([
        "# Targeted Subspace Swap Summary",
        "",
        f"- recipient class: `{int(args.recipient_class)}`",
        f"- donor class: `{int(args.donor_class)}`",
        f"- rank: `{int(args.rank)}`",
        "",
        _simple_md_table(["family", "Acc@-0.5", "Edit@-0.5", "Acc@+0.5", "Edit@+0.5"], rows),
        "",
    ]) + "\n")
    json_dump({"recipient_class": int(args.recipient_class), "donor_class": int(args.donor_class), "num_rows": int(sample_df.shape[0])}, out_dir / "targeted_subspace_swap_summary.json")


if __name__ == "__main__":
    main()
