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

from analysis.readout.common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_H5_ROOT,
    DEFAULT_OUTPUT_ROOT,
    ensure_dir,
    json_dump,
    load_h5_dataset,
    load_model,
)
from analysis.readout.eval_parallel_vs_residual import _eval_sample, _move_batch_to_device  # noqa: E402
from analysis.readout.local_subspace_steering import (  # noqa: E402
    _sample_proxy_row,
    _sample_with_deltas,
    _simple_md_table,
    _write_text,
)
from analysis.readout.lowrank_and_amplitude import (  # noqa: E402
    _fit_random_subspace,
    _fit_target_pca_subspace,
    _subspace_projection,
)
from analysis.readout.selective_ablation import (  # noqa: E402
    _batch_metadata,
    _build_loader,
    _collect_delta_perp_features,
    _decode_endpoint_state,
    _extract_direction_state,
)


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_shared_unique_subspace_steering"
TARGET_CLASSES = [3, 6]
ALPHAS = [-0.5, 0.0, 0.5]
FULL_RANK = 16
PART_RANK = 8
FAMILY_ORDER = ["same_full", "swapped_full", "shared_overlap", "recipient_unique", "random_r8"]
FAMILY_LABEL = {
    "same_full": "Same full-r16",
    "swapped_full": "Swapped full-r16",
    "shared_overlap": "Shared overlap-r8",
    "recipient_unique": "Recipient unique-r8",
    "random_r8": "Random-r8",
}
COLORS = {
    "same_full": (30, 98, 180),
    "swapped_full": (214, 39, 40),
    "shared_overlap": (148, 103, 189),
    "recipient_unique": (255, 127, 14),
    "random_r8": (44, 160, 44),
}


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
    parser = argparse.ArgumentParser(description="Shared-vs-unique residual-subspace steering.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--train-batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _orth(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2 or min(arr.shape) == 0:
        raise ValueError("Expected non-empty 2D array for orthonormalization.")
    q, _ = np.linalg.qr(arr)
    return np.asarray(q, dtype=np.float32)


def _principal_overlap(Ua: np.ndarray, Ub: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = np.asarray(Ua, dtype=np.float32).T @ np.asarray(Ub, dtype=np.float32)
    left, s, right_t = np.linalg.svd(m, full_matrices=False)
    return left.astype(np.float32), s.astype(np.float32), right_t.astype(np.float32)


def _residualize_against(base: np.ndarray, against: np.ndarray, out_rank: int) -> np.ndarray:
    resid = np.asarray(base, dtype=np.float32) - np.asarray(against, dtype=np.float32) @ (
        np.asarray(against, dtype=np.float32).T @ np.asarray(base, dtype=np.float32)
    )
    q, _ = np.linalg.qr(resid)
    q = np.asarray(q, dtype=np.float32)
    r = min(int(out_rank), int(q.shape[1]))
    return q[:, :r]


def _slice_state_for_indices(state: Dict[str, Any], local_idx: np.ndarray) -> Dict[str, Any]:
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


def _aggregate(sample_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for spec_id, sub in sample_df.groupby("spec_id", sort=False):
        spec = sub.iloc[0]
        for alpha, alpha_df in sub.groupby("alpha", sort=True):
            rows.append(
                {
                    "spec_id": spec_id,
                    "recipient_class": int(spec["recipient_class"]),
                    "donor_class": int(spec["donor_class"]),
                    "family": str(spec["family"]),
                    "rank": int(spec["rank"]),
                    "alpha": float(alpha),
                    "eval_group": "recipient",
                    "n": int(alpha_df.shape[0]),
                    "official_accuracy": float(alpha_df["official_correct"].mean()),
                    "edit_count_match": float(alpha_df["edit_count_match"].mean()),
                    "edit_pair_f1": float(alpha_df["edit_pair_f1"].mean()),
                    "formed_f1": float(alpha_df["formed_f1"].mean()),
                    "broken_f1": float(alpha_df["broken_f1"].mean()),
                    "center_atom_f1": float(alpha_df["center_atom_f1"].mean()),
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
                "eval_group",
                "baseline_official_accuracy",
                "baseline_edit_count_match",
                "baseline_edit_pair_f1",
                "baseline_formed_f1",
                "baseline_broken_f1",
                "baseline_center_atom_f1",
            ]
        ],
        on=["spec_id", "eval_group"],
        how="left",
    )
    for name in ["official_accuracy", "edit_count_match", "edit_pair_f1", "formed_f1", "broken_f1", "center_atom_f1"]:
        out[f"{name}_delta_vs_alpha0"] = out[name] - out[f"baseline_{name}"]
    return out


def _plot(metrics_df: pd.DataFrame, out_path: Path) -> None:
    w, h = 1220, 820
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    panels = [
        (3, "official_accuracy", "Accuracy"),
        (3, "edit_pair_f1", "Edit-Pair F1"),
        (3, "center_atom_f1", "Center F1"),
        (6, "official_accuracy", "Accuracy"),
        (6, "edit_pair_f1", "Edit-Pair F1"),
        (6, "center_atom_f1", "Center F1"),
    ]
    coords = [
        (30, 50, 370, 320),
        (420, 50, 370, 320),
        (810, 50, 370, 320),
        (30, 430, 370, 320),
        (420, 430, 370, 320),
        (810, 430, 370, 320),
    ]
    draw.text((30, 16), "Shared-vs-unique residual-subspace steering", fill="black", font=font)
    for (rc, metric, title), (x, y, pw, ph) in zip(panels, coords):
        sub = metrics_df[(metrics_df["recipient_class"] == rc) & (metrics_df["eval_group"] == "recipient")].copy()
        draw.rectangle([x, y, x + pw, y + ph], outline="black", width=1)
        draw.text((x + 6, y - 16), f"class {rc} | {title}", fill="black", font=font)
        values = sub[metric].tolist()
        y_min = min(values) if values else 0.0
        y_max = max(values) if values else 1.0
        if math.isclose(y_min, y_max):
            y_min -= 0.05
            y_max += 0.05
        y_min = max(0.0, y_min - 0.05)
        y_max = min(1.0, y_max + 0.05)
        ax_left = x + 36
        ax_right = x + pw - 10
        ax_top = y + 18
        ax_bottom = y + ph - 28
        draw.line([ax_left, ax_top, ax_left, ax_bottom], fill="black", width=1)
        draw.line([ax_left, ax_bottom, ax_right, ax_bottom], fill="black", width=1)
        for alpha in ALPHAS:
            frac = (alpha - min(ALPHAS)) / (max(ALPHAS) - min(ALPHAS))
            xx = int(ax_left + frac * (ax_right - ax_left))
            draw.line([xx, ax_bottom, xx, ax_bottom + 4], fill="black", width=1)
            draw.text((xx - 10, ax_bottom + 6), f"{alpha:g}", fill="black", font=font)
        for tick in np.linspace(y_min, y_max, 4):
            frac = (tick - y_min) / max(1e-8, y_max - y_min)
            yy = int(ax_bottom - frac * (ax_bottom - ax_top))
            draw.line([ax_left - 4, yy, ax_left, yy], fill="black", width=1)
            draw.text((x + 2, yy - 6), f"{tick:.2f}", fill="black", font=font)
        for family in FAMILY_ORDER:
            fam = sub[sub["family"] == family].sort_values("alpha")
            pts = []
            for row in fam.itertuples(index=False):
                fx = (float(row.alpha) - min(ALPHAS)) / (max(ALPHAS) - min(ALPHAS))
                fy = (float(getattr(row, metric)) - y_min) / max(1e-8, y_max - y_min)
                pts.append((int(ax_left + fx * (ax_right - ax_left)), int(ax_bottom - fy * (ax_bottom - ax_top))))
            if len(pts) >= 2:
                draw.line(pts, fill=COLORS[family], width=2)
            for px, py in pts:
                draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=COLORS[family], outline=COLORS[family])
        legend_x = x + pw - 150
        legend_y = y + 8
        for i, family in enumerate(FAMILY_ORDER):
            yy = legend_y + i * 14
            draw.line([legend_x, yy + 5, legend_x + 16, yy + 5], fill=COLORS[family], width=2)
            draw.text((legend_x + 22, yy), FAMILY_LABEL[family], fill="black", font=font)
    img.save(out_path)


def _summary_md(angle_df: pd.DataFrame, metrics_df: pd.DataFrame, shared_rank: int) -> str:
    angle_rows = []
    for row in angle_df.itertuples(index=False):
        angle_rows.append([int(row.idx), f"{float(row.cosine):.4f}", f"{float(row.angle_deg):.2f}"])
    metric_rows = []
    sub = metrics_df[metrics_df["eval_group"] == "recipient"].copy()
    for rc in TARGET_CLASSES:
        rc_sub = sub[sub["recipient_class"] == rc]
        for family in FAMILY_ORDER:
            fam = rc_sub[rc_sub["family"] == family].set_index("alpha").sort_index()
            metric_rows.append(
                [
                    rc,
                    FAMILY_LABEL[family],
                    f"{fam.loc[-0.5, 'official_accuracy']:.4f}",
                    f"{fam.loc[-0.5, 'edit_pair_f1']:.4f}",
                    f"{fam.loc[0.5, 'official_accuracy']:.4f}",
                    f"{fam.loc[0.5, 'edit_pair_f1']:.4f}",
                ]
            )
    return "\n".join(
        [
            "# Shared-vs-Unique Subspace Steering Summary",
            "",
            f"- full learned subspaces: `U3`, `U6`, both rank `{FULL_RANK}`.",
            f"- shared overlap basis: top `{shared_rank}` canonical overlap directions.",
            f"- recipient unique basis: residualized recipient complement, rank `{PART_RANK}`.",
            "",
            "## Principal Angles",
            "",
            _simple_md_table(["idx", "cosine", "angle_deg"], angle_rows),
            "",
            "## Steering Table",
            "",
            _simple_md_table(["recipient", "family", "Acc@-0.5", "Edit@-0.5", "Acc@+0.5", "Edit@+0.5"], metric_rows),
            "",
        ]
    ) + "\n"


def _final_note(metrics_df: pd.DataFrame, angle_df: pd.DataFrame, shared_rank: int) -> str:
    sub = metrics_df[metrics_df["eval_group"] == "recipient"].copy()

    def row(rc: int, family: str, alpha: float) -> pd.Series:
        df = sub[(sub["recipient_class"] == rc) & (sub["family"] == family) & (sub["alpha"] == alpha)]
        return df.iloc[0]

    c3_same_n = row(3, "same_full", -0.5)
    c3_swap_n = row(3, "swapped_full", -0.5)
    c3_shared_n = row(3, "shared_overlap", -0.5)
    c3_unique_n = row(3, "recipient_unique", -0.5)
    c3_rand_n = row(3, "random_r8", -0.5)
    c6_same_p = row(6, "same_full", 0.5)
    c6_swap_p = row(6, "swapped_full", 0.5)
    c6_shared_p = row(6, "shared_overlap", 0.5)
    c6_unique_p = row(6, "recipient_unique", 0.5)
    c6_rand_p = row(6, "random_r8", 0.5)
    mean_cos = float(angle_df["cosine"].iloc[:shared_rank].mean())
    return "\n".join(
        [
            "# Shared-vs-Unique Subspace Steering Final Note",
            "",
            f"1. `U3` 和 `U6` 的 top-{shared_rank} canonical overlap 平均 cosine 是 `{mean_cos:.4f}`，说明这两类 learned residual subspace 里确实有一块共享几何，而不只是完全分离的类特异方向。",
            f"2. class 3 recipient 在 suppressive 端 (`alpha=-0.5`) 的对比最关键：same full / swapped full / shared overlap / recipient unique / random-r8 的 official 是 `{c3_same_n['official_accuracy']:.4f}` / `{c3_swap_n['official_accuracy']:.4f}` / `{c3_shared_n['official_accuracy']:.4f}` / `{c3_unique_n['official_accuracy']:.4f}` / `{c3_rand_n['official_accuracy']:.4f}`。如果 shared overlap 更像 swapped，而 unique 更像 same-class 特有响应，就说明 swap 结果主要来自共享残差几何。",
            f"3. class 6 recipient 在 amplification 端 (`alpha=+0.5`) 也能看共享 vs 特异：same full / swapped full / shared overlap / recipient unique / random-r8 的 official 是 `{c6_same_p['official_accuracy']:.4f}` / `{c6_swap_p['official_accuracy']:.4f}` / `{c6_shared_p['official_accuracy']:.4f}` / `{c6_unique_p['official_accuracy']:.4f}` / `{c6_rand_p['official_accuracy']:.4f}`。",
            "4. 当前最干净的解释取决于 shared overlap 是否已经复现了大部分 swap 效应，以及 recipient unique 是否仍然保留额外类条件性。如果是，那说明 `Δz_perp` 的 steering 子空间可以拆成共享 refinement geometry 和较弱的类特异补充，而不是纯粹的单一类标签方向。",
        ]
    ) + "\n"


@torch.no_grad()
def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    device = torch.device(args.device)

    model, _ = load_model(args.checkpoint, device=device)
    train_dataset = load_h5_dataset("train", args.h5_root)
    test_dataset = load_h5_dataset("test", args.h5_root)

    train_features = _collect_delta_perp_features(
        model,
        train_dataset,
        direction="retro",
        device=device,
        batch_size=int(args.train_batch_size),
    )
    features = np.stack(train_features["feature"].to_numpy()).astype(np.float32)
    labels = train_features["reaction_class"].tolist()
    U3 = _fit_target_pca_subspace(features, labels, target_value=3, rank=FULL_RANK)
    U6 = _fit_target_pca_subspace(features, labels, target_value=6, rank=FULL_RANK)
    left, cosines, right_t = _principal_overlap(U3, U6)
    shared_rank = PART_RANK
    shared3 = U3 @ left[:, :shared_rank]
    shared6 = U6 @ right_t.T[:, :shared_rank]
    shared = _orth(shared3 + shared6)[:, :shared_rank]
    unique3 = _residualize_against(U3, shared, out_rank=PART_RANK)
    unique6 = _residualize_against(U6, shared, out_rank=PART_RANK)
    rand8_3 = _fit_random_subspace(U3.shape[0], rank=PART_RANK, seed=int(args.seed) + 803)
    rand8_6 = _fit_random_subspace(U3.shape[0], rank=PART_RANK, seed=int(args.seed) + 806)

    angle_df = pd.DataFrame(
        [{"idx": i + 1, "cosine": float(c), "angle_deg": float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))} for i, c in enumerate(cosines.tolist())]
    )
    angle_df.to_csv(out_dir / "subspace_principal_angles.csv", index=False)

    specs = [
        Spec("recipient_3_same_full_r16", 3, 3, "same_full", FULL_RANK, U3, "class3 full learned subspace"),
        Spec("recipient_3_swapped_full_r16", 3, 6, "swapped_full", FULL_RANK, U6, "class3 recipient with class6 full learned subspace"),
        Spec("recipient_3_shared_overlap_r8", 3, 36, "shared_overlap", PART_RANK, shared, "shared top canonical overlap subspace"),
        Spec("recipient_3_unique_r8", 3, 3, "recipient_unique", PART_RANK, unique3, "class3 unique complement after removing shared overlap"),
        Spec("recipient_3_random_r8", 3, -1, "random_r8", PART_RANK, rand8_3, "random rank-8 control"),
        Spec("recipient_6_same_full_r16", 6, 6, "same_full", FULL_RANK, U6, "class6 full learned subspace"),
        Spec("recipient_6_swapped_full_r16", 6, 3, "swapped_full", FULL_RANK, U3, "class6 recipient with class3 full learned subspace"),
        Spec("recipient_6_shared_overlap_r8", 6, 36, "shared_overlap", PART_RANK, shared, "shared top canonical overlap subspace"),
        Spec("recipient_6_unique_r8", 6, 6, "recipient_unique", PART_RANK, unique6, "class6 unique complement after removing shared overlap"),
        Spec("recipient_6_random_r8", 6, -1, "random_r8", PART_RANK, rand8_6, "random rank-8 control"),
    ]
    pd.DataFrame(
        [
            {
                "spec_id": s.spec_id,
                "recipient_class": s.recipient_class,
                "donor_class": s.donor_class,
                "family": s.family,
                "rank": s.rank,
                "notes": s.notes,
            }
            for s in specs
        ]
    ).to_csv(out_dir / "shared_unique_subspace_metadata.csv", index=False)

    basis_map = {(s.recipient_class, s.family): s for s in specs}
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
        keep_mask = np.isin(rc_arr, np.asarray(TARGET_CLASSES))
        if not keep_mask.any():
            offset += len(rc_arr)
            continue
        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch, direction="retro")
        batch_n = int(state["delta_perp_bld"].shape[0])
        baseline_all = _decode_endpoint_state(state, state["s0_bld"] + state["delta_parallel_bld"] + state["delta_perp_bld"])
        proj_cache: Dict[tuple[int, str], torch.Tensor] = {}
        for rc in TARGET_CLASSES:
            local_idx = np.where(rc_arr == rc)[0]
            if local_idx.size == 0:
                continue
            for family in FAMILY_ORDER:
                spec = basis_map[(rc, family)]
                basis = torch.as_tensor(spec.basis, device=device, dtype=state["delta_perp_bld"].dtype)
                proj_cache[(rc, family)] = _subspace_projection(
                    state["delta_perp_bld"][local_idx],
                    state["flow_mask_bld"][local_idx],
                    basis,
                )
        for rc in TARGET_CLASSES:
            local_idx = np.where(rc_arr == rc)[0]
            if local_idx.size == 0:
                continue
            rc_state = _slice_state_for_indices(state, local_idx)
            baseline_out = {k: v[local_idx] for k, v in baseline_all.items()}
            for family in FAMILY_ORDER:
                spec = basis_map[(rc, family)]
                proj = proj_cache[(rc, family)]
                for alpha in ALPHAS:
                    if float(alpha) == 0.0:
                        sample_out = baseline_out
                    else:
                        endpoint = rc_state["s0_bld"] + rc_state["delta_parallel_bld"] + rc_state["delta_perp_bld"] + float(alpha) * proj
                        sample_out = _decode_endpoint_state(rc_state, endpoint)
                    for j, global_j in enumerate(local_idx.tolist()):
                        single_batch = {k: (v[global_j : global_j + 1] if isinstance(v, torch.Tensor) else [v[global_j]]) for k, v in batch_cpu.items()}
                        eval_row = _eval_sample(
                            batch_cpu=single_batch,
                            sample_out={k: v[j : j + 1] for k, v in sample_out.items()},
                            direction="retro",
                        )
                        proxy = _sample_proxy_row(
                            batch_cpu=single_batch,
                            sample_out={k: v[j : j + 1] for k, v in sample_out.items()},
                            direction="retro",
                            eval_row=eval_row,
                            sample_id=offset + global_j,
                        )
                        sample_rows.append(
                            {
                                "spec_id": spec.spec_id,
                                "recipient_class": rc,
                                "donor_class": spec.donor_class,
                                "family": family,
                                "rank": spec.rank,
                                "alpha": float(alpha),
                                "eval_group": "recipient",
                                **proxy,
                            }
                        )
        offset += batch_n

    sample_df = pd.DataFrame(sample_rows)
    sample_df = _sample_with_deltas(sample_df)
    sample_df.to_csv(out_dir / "shared_unique_subspace_sample_rows.csv", index=False)
    metrics_df = _aggregate(sample_df)
    metrics_df.to_csv(out_dir / "shared_unique_subspace_metrics.csv", index=False)
    _plot(metrics_df, out_dir / "shared_unique_subspace_plot.png")
    _write_text(out_dir / "shared_unique_subspace_summary.md", _summary_md(angle_df, metrics_df, shared_rank))
    _write_text(out_dir / "shared_unique_subspace_final_note.md", _final_note(metrics_df, angle_df, shared_rank))
    json_dump({"shared_rank": int(shared_rank), "num_specs": int(len(specs))}, out_dir / "shared_unique_subspace_summary.json")


if __name__ == "__main__":
    main()
