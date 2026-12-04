from __future__ import annotations

import argparse
import io
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_H5_ROOT,
    DEFAULT_OUTPUT_ROOT,
    ensure_dir,
    load_h5_dataset,
    load_model,
    markdown_table,
)
from analysis.readout.eval_parallel_vs_residual import _eval_sample, _move_batch_to_device  # noqa: E402
from analysis.readout.intermediate_state_decode import _sample_proxy_row  # noqa: E402
from analysis.readout.node_residual_audit import (  # noqa: E402
    _bucket,
    _degree_baseline_score,
    _draw_mol_panel,
    _mass_ratio,
    _normalizations,
    _safe_auc_ap,
    _structural_masks,
    _topk_idx,
)
from analysis.readout.selective_ablation import _decode_endpoint_state, _extract_direction_state  # noqa: E402


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_mechanism_card_faithfulness"
COMPONENTS = ("perp", "parallel", "total")
TOPKS = (1, 3, 5)
METRIC_COLS = [
    "official_correct",
    "invalid_output",
    "source_equal_output",
    "zero_edit_output",
    "edit_count_match",
    "edit_pair_f1",
    "formed_f1",
    "broken_f1",
    "center_atom_f1",
]
DROP_METRICS = ["official_correct", "edit_pair_f1", "formed_f1", "broken_f1", "center_atom_f1"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Residual Mechanism Card faithfulness via top-k atom DeltaH_perp suppression."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-batch-size", type=int, default=96)
    parser.add_argument("--max-samples", type=int, default=0, help="0 means full test split.")
    parser.add_argument("--directions", type=str, default="retro")
    parser.add_argument("--random-repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cards", type=int, default=12)
    return parser.parse_args()


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _selected_dataset(dataset, max_samples: int):
    if int(max_samples) <= 0 or int(max_samples) >= len(dataset):
        return dataset, list(range(len(dataset)))
    indices = list(range(int(max_samples)))
    return Subset(dataset, indices), indices


def _single_sample_batch(batch_cpu: Dict[str, Any], idx: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in batch_cpu.items():
        if isinstance(value, torch.Tensor):
            out[key] = value[idx : idx + 1]
        elif isinstance(value, list):
            out[key] = [value[idx]]
        else:
            out[key] = [value[idx]]
    return out


def _component_vectors(state: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    total = state["s1_bld"] - state["s0_bld"]
    return {
        "total": total,
        "parallel": state["delta_parallel_bld"],
        "perp": state["delta_perp_bld"],
    }


def _random_choice(indices: np.ndarray, k: int, *, seed: int) -> np.ndarray:
    idx = np.asarray(indices, dtype=np.int64)
    if idx.size == 0:
        return idx
    rng = np.random.default_rng(int(seed))
    take = min(int(k), int(idx.size))
    return np.sort(rng.choice(idx, size=take, replace=False))


def _variant_specs(random_repeats: int) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = [
        {"ablation_target": "baseline_full", "k": 0, "seed": -1},
        {"ablation_target": "baseline_smid_no_perp", "k": 0, "seed": -1},
    ]
    for k in TOPKS:
        for target in ("topk_perp", "topk_parallel", "topk_total", "high_degree"):
            specs.append({"ablation_target": target, "k": int(k), "seed": -1})
        for seed in range(int(random_repeats)):
            specs.append({"ablation_target": "random_active", "k": int(k), "seed": int(seed)})
            specs.append({"ablation_target": "random_noncenter", "k": int(k), "seed": int(seed)})
    return specs


def _selected_atoms_for_spec(
    *,
    spec: Dict[str, Any],
    sample_id: int,
    scores: Dict[str, np.ndarray],
    degree_score: np.ndarray,
    active: np.ndarray,
    masks: Dict[str, Any],
    seed_base: int,
) -> np.ndarray:
    target = str(spec["ablation_target"])
    k = int(spec["k"])
    if k <= 0 or target.startswith("baseline"):
        return np.asarray([], dtype=np.int64)
    if target == "topk_perp":
        return _topk_idx(scores["perp"], active, k)
    if target == "topk_parallel":
        return _topk_idx(scores["parallel"], active, k)
    if target == "topk_total":
        return _topk_idx(scores["total"], active, k)
    if target == "high_degree":
        return _topk_idx(degree_score, active, k)
    if target == "random_active":
        pool = np.where(active.astype(bool))[0]
        return _random_choice(pool, k, seed=seed_base + sample_id * 1009 + int(spec["seed"]) * 97 + k * 13)
    if target == "random_noncenter":
        pool = np.where(active.astype(bool) & (~masks["reaction_center_atom"].astype(bool)))[0]
        return _random_choice(pool, k, seed=seed_base + sample_id * 1103 + int(spec["seed"]) * 101 + k * 17)
    raise ValueError(f"Unsupported ablation target {target!r}")


def _decode_for_spec(
    *,
    state: Dict[str, Any],
    selected_by_sample: List[np.ndarray],
    spec: Dict[str, Any],
) -> Dict[str, torch.Tensor]:
    target = str(spec["ablation_target"])
    if target == "baseline_full":
        return _decode_endpoint_state(state, state["s1_bld"])
    if target == "baseline_smid_no_perp":
        return _decode_endpoint_state(state, state["s0_bld"] + state["delta_parallel_bld"])

    modified_perp = state["delta_perp_bld"].clone()
    for j, atom_idx in enumerate(selected_by_sample):
        if len(atom_idx):
            idx = torch.as_tensor(atom_idx, device=modified_perp.device, dtype=torch.long)
            idx = idx[idx < modified_perp.shape[1]]
            if idx.numel() > 0:
                modified_perp[j, idx, :] = 0.0
    endpoint = state["s0_bld"] + state["delta_parallel_bld"] + modified_perp * state["flow_mask_bld"]
    return _decode_endpoint_state(state, endpoint)


def _proxy_for_sample(
    *,
    batch_cpu: Dict[str, Any],
    sample_out: Dict[str, torch.Tensor],
    direction: str,
    sample_id: int,
    stage_name: str,
) -> Dict[str, Any]:
    eval_row = _eval_sample(batch_cpu=batch_cpu, sample_out=sample_out, direction=direction)
    return _sample_proxy_row(
        batch_cpu=batch_cpu,
        sample_out=sample_out,
        direction=direction,
        eval_row=eval_row,
        stage_name=stage_name,
        sample_id=sample_id,
    )


def _node_rows_for_sample(
    *,
    sample_id: int,
    direction: str,
    reaction_class: int,
    bucket: str,
    scores: Dict[str, np.ndarray],
    degree_score: np.ndarray,
    active: np.ndarray,
    masks: Dict[str, Any],
) -> Iterable[Dict[str, Any]]:
    rng = np.random.default_rng(31337 + sample_id)
    random_score = rng.random(len(active))
    score_map = {
        "DeltaH_perp": scores["perp"],
        "DeltaH_parallel": scores["parallel"],
        "DeltaH_total": scores["total"],
        "atom_degree": degree_score,
        "random": random_score,
    }
    for score_name, score in score_map.items():
        norms = _normalizations(np.asarray(score, dtype=np.float64), active)
        for atom_idx in np.where(active.astype(bool))[0].tolist():
            row = {
                "sample_id": int(sample_id),
                "direction": direction,
                "reaction_class": int(reaction_class),
                "bond_edit_count_bucket": str(bucket),
                "score_name": score_name,
                "atom_idx": int(atom_idx),
                "score": float(score[atom_idx]),
                "score_mass_fraction": float(norms["mass_fraction"][atom_idx]),
                "active_atom": int(bool(masks["active_atom"][atom_idx])),
                "reaction_center_atom": int(bool(masks["reaction_center_atom"][atom_idx])),
                "formed_atom": int(bool(masks["formed_atom"][atom_idx])),
                "broken_atom": int(bool(masks["broken_atom"][atom_idx])),
                "changed_order_atom": int(bool(masks["changed_order_atom"][atom_idx])),
                "edit_atom": int(bool(masks["edit_atom"][atom_idx])),
            }
            yield row


def _sample_score_row(
    *,
    sample_id: int,
    direction: str,
    reaction_class: int,
    masks: Dict[str, Any],
    scores: Dict[str, np.ndarray],
    degree_score: np.ndarray,
    active: np.ndarray,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "sample_id": int(sample_id),
        "direction": direction,
        "reaction_class": int(reaction_class),
        "bond_edit_count": int(masks["bond_edit_count"]),
        "bond_edit_count_bucket": _bucket(int(masks["bond_edit_count"])),
        "active_atom_count": int(masks["active_atom"].sum()),
        "reaction_center_atom_count": int(masks["reaction_center_atom"].sum()),
        "formed_atom_count": int(masks["formed_atom"].sum()),
        "broken_atom_count": int(masks["broken_atom"].sum()),
        "changed_order_atom_count": int(masks["changed_order_atom"].sum()),
        "edit_atom_count": int(masks["edit_atom"].sum()),
        "formed_bond_count": int(masks["formed_bond_count"]),
        "broken_bond_count": int(masks["broken_bond_count"]),
        "changed_order_bond_count": int(masks["changed_order_bond_count"]),
    }
    for name, score in [("perp", scores["perp"]), ("parallel", scores["parallel"]), ("total", scores["total"]), ("degree", degree_score)]:
        active_score = np.asarray(score, dtype=np.float64)[active.astype(bool)]
        row[f"{name}_score_sum"] = float(active_score.sum()) if active_score.size else 0.0
        row[f"{name}_score_mean"] = float(active_score.mean()) if active_score.size else np.nan
        row[f"{name}_score_max"] = float(active_score.max()) if active_score.size else np.nan
        row[f"{name}_center_mass_ratio"] = _mass_ratio(score, masks["reaction_center_atom"], active)
        row[f"{name}_edit_mass_ratio"] = _mass_ratio(score, masks["edit_atom"], active)
        for k in TOPKS:
            top = _topk_idx(score, active, k)
            row[f"{name}_top{k}_center_hit"] = int(bool(masks["reaction_center_atom"][top].any())) if len(top) else 0
            row[f"{name}_top{k}_edit_hit"] = int(bool(masks["edit_atom"][top].any())) if len(top) else 0
            row[f"{name}_top{k}_atoms"] = ",".join(str(int(x)) for x in top.tolist())
    return row


@torch.no_grad()
def collect_ablation_rows(
    *,
    model: torch.nn.Module,
    dataset,
    selected_ids: Sequence[int],
    directions: Sequence[str],
    device: torch.device,
    batch_size: int,
    random_repeats: int,
    seed: int,
) -> Dict[str, pd.DataFrame]:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    specs = _variant_specs(random_repeats)
    sample_rows: List[Dict[str, Any]] = []
    score_rows: List[Dict[str, Any]] = []
    node_rows: List[Dict[str, Any]] = []
    offset = 0

    for batch_cpu_raw in loader:
        batch_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch_cpu_raw.items()}
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)
        batch_n = int(batch_cpu["rxn_type"].shape[0])
        global_ids = [int(selected_ids[offset + j]) for j in range(batch_n)]

        for direction in directions:
            state = _extract_direction_state(model, batch, direction=direction)
            comp = _component_vectors(state)
            score_batch = {name: tensor.detach().norm(dim=-1).cpu().numpy() for name, tensor in comp.items()}
            active_batch = state["flow_mask_bld"].squeeze(-1).detach().cpu().numpy().astype(bool)

            per_sample_cache: List[Dict[str, Any]] = []
            for j in range(batch_n):
                sample_id = int(global_ids[j])
                active = active_batch[j].astype(bool)
                masks = _structural_masks(
                    batch_cpu["src_bond"][j],
                    batch_cpu["tgt_bond"][j],
                    batch_cpu["src_element"][j],
                    batch_cpu["tgt_element"][j],
                    active,
                )
                reaction_class = int(batch_cpu["rxn_type"][j].item())
                bucket = _bucket(int(masks["bond_edit_count"]))
                degree_score = _degree_baseline_score(batch_cpu, j)
                scores = {name: score_batch[name][j].astype(np.float64) for name in COMPONENTS}
                per_sample_cache.append(
                    {
                        "sample_id": sample_id,
                        "active": active,
                        "masks": masks,
                        "scores": scores,
                        "degree_score": degree_score,
                        "reaction_class": reaction_class,
                        "bucket": bucket,
                    }
                )
                score_rows.append(
                    _sample_score_row(
                        sample_id=sample_id,
                        direction=direction,
                        reaction_class=reaction_class,
                        masks=masks,
                        scores=scores,
                        degree_score=degree_score,
                        active=active,
                    )
                )
                node_rows.extend(
                    _node_rows_for_sample(
                        sample_id=sample_id,
                        direction=direction,
                        reaction_class=reaction_class,
                        bucket=bucket,
                        scores=scores,
                        degree_score=degree_score,
                        active=active,
                        masks=masks,
                    )
                )

            selected_cache: Dict[tuple[str, int, int], List[np.ndarray]] = {}
            for spec in specs:
                key = (str(spec["ablation_target"]), int(spec["k"]), int(spec["seed"]))
                selected = [
                    _selected_atoms_for_spec(
                        spec=spec,
                        sample_id=rec["sample_id"],
                        scores=rec["scores"],
                        degree_score=rec["degree_score"],
                        active=rec["active"],
                        masks=rec["masks"],
                        seed_base=int(seed),
                    )
                    for rec in per_sample_cache
                ]
                selected_cache[key] = selected
                sample_out = _decode_for_spec(state=state, selected_by_sample=selected, spec=spec)
                stage_name = str(spec["ablation_target"])
                for j in range(batch_n):
                    single_batch = _single_sample_batch(batch_cpu, j)
                    single_out = {k: v[j : j + 1] for k, v in sample_out.items()}
                    proxy = _proxy_for_sample(
                        batch_cpu=single_batch,
                        sample_out=single_out,
                        direction=direction,
                        sample_id=per_sample_cache[j]["sample_id"],
                        stage_name=stage_name,
                    )
                    atom_idx = selected[j]
                    masks = per_sample_cache[j]["masks"]
                    proxy.update(
                        {
                            "ablation_target": str(spec["ablation_target"]),
                            "k": int(spec["k"]),
                            "seed": int(spec["seed"]),
                            "selected_atom_count": int(len(atom_idx)),
                            "selected_atoms": ",".join(str(int(x)) for x in atom_idx.tolist()),
                            "selected_center_hit": int(bool(masks["reaction_center_atom"][atom_idx].any())) if len(atom_idx) else 0,
                            "selected_edit_hit": int(bool(masks["edit_atom"][atom_idx].any())) if len(atom_idx) else 0,
                            "selected_formed_hit": int(bool(masks["formed_atom"][atom_idx].any())) if len(atom_idx) else 0,
                            "selected_broken_hit": int(bool(masks["broken_atom"][atom_idx].any())) if len(atom_idx) else 0,
                        }
                    )
                    sample_rows.append(proxy)
        offset += batch_n
        print(f"processed {offset}/{len(selected_ids)} samples", flush=True)

    return {
        "sample": pd.DataFrame(sample_rows),
        "score": pd.DataFrame(score_rows),
        "node": pd.DataFrame(node_rows),
    }


def aggregate_metrics(sample_df: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    grouped = (
        sample_df.groupby(["direction", "k", "ablation_target"], as_index=False)
        .agg(
            num_rows=("sample_id", "count"),
            num_samples=("sample_id", "nunique"),
            official_accuracy=("official_correct", "mean"),
            invalid_rate=("invalid_output", "mean"),
            source_equal_rate=("source_equal_output", "mean"),
            zero_edit_rate=("zero_edit_output", "mean"),
            edit_count_match=("edit_count_match", "mean"),
            edit_pair_f1=("edit_pair_f1", "mean"),
            formed_f1=("formed_f1", "mean"),
            broken_f1=("broken_f1", "mean"),
            center_atom_f1=("center_atom_f1", "mean"),
            selected_center_hit_rate=("selected_center_hit", "mean"),
            selected_edit_hit_rate=("selected_edit_hit", "mean"),
        )
        .sort_values(["direction", "k", "ablation_target"])
        .reset_index(drop=True)
    )
    grouped.to_csv(out_dir / "topk_residual_atom_ablation_metrics.csv", index=False)

    drop_rows: List[Dict[str, Any]] = []
    for direction, sub in grouped.groupby("direction"):
        base = sub[sub["ablation_target"].eq("baseline_full")]
        if base.empty:
            continue
        base_row = base.iloc[0]
        for _, row in sub[~sub["ablation_target"].str.startswith("baseline")].iterrows():
            out = {
                "direction": direction,
                "k": int(row["k"]),
                "ablation_target": row["ablation_target"],
                "num_samples": int(row["num_samples"]),
                "official_drop": float(base_row["official_accuracy"] - row["official_accuracy"]),
                "edit_pair_f1_drop": float(base_row["edit_pair_f1"] - row["edit_pair_f1"]),
                "formed_f1_drop": float(base_row["formed_f1"] - row["formed_f1"]),
                "broken_f1_drop": float(base_row["broken_f1"] - row["broken_f1"]),
                "center_atom_f1_drop": float(base_row["center_atom_f1"] - row["center_atom_f1"]),
                "selected_center_hit_rate": float(row["selected_center_hit_rate"]),
                "selected_edit_hit_rate": float(row["selected_edit_hit_rate"]),
            }
            drop_rows.append(out)
    drop_df = pd.DataFrame(drop_rows)
    drop_df.to_csv(out_dir / "faithfulness_drop_metrics.csv", index=False)
    return grouped, drop_df


def detection_and_baselines(node_df: pd.DataFrame, drop_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    label_cols = ["reaction_center_atom", "edit_atom", "formed_atom", "broken_atom"]
    for (direction, score_name), sub in node_df.groupby(["direction", "score_name"], sort=False):
        for target_label in label_cols:
            y = sub[target_label].astype(int).to_numpy()
            s = sub["score"].astype(float).to_numpy()
            auc, ap = _safe_auc_ap(y, s)
            for k in TOPKS:
                hit_values: List[int] = []
                for _, ss in sub.groupby("sample_id", sort=False):
                    mask = ss[target_label].to_numpy(dtype=bool)
                    if not mask.any():
                        continue
                    order = np.argsort(-ss["score"].to_numpy(dtype=np.float64), kind="mergesort")
                    kk = min(int(k), len(order))
                    hit_values.append(int(bool(mask[order[:kk]].any())) if kk else 0)
                rows.append(
                    {
                        "direction": direction,
                        "score_name": score_name,
                        "target_label": target_label,
                        "k": int(k),
                        "center_detection_auroc": auc if target_label == "reaction_center_atom" else np.nan,
                        "center_detection_auprc": ap if target_label == "reaction_center_atom" else np.nan,
                        f"{target_label}_auroc": auc,
                        f"{target_label}_auprc": ap,
                        "topk_hit_rate": float(np.mean(hit_values)) if hit_values else np.nan,
                    }
                )
    out = pd.DataFrame(rows)
    map_target = {
        "DeltaH_perp": "topk_perp",
        "DeltaH_parallel": "topk_parallel",
        "DeltaH_total": "topk_total",
        "atom_degree": "high_degree",
        "random": "random_active",
    }
    if not drop_df.empty:
        dd = drop_df.rename(columns={"ablation_target": "mapped_target"}).copy()
        out["mapped_target"] = out["score_name"].map(map_target)
        out = out.merge(
            dd[
                [
                    "direction",
                    "k",
                    "mapped_target",
                    "official_drop",
                    "edit_pair_f1_drop",
                    "formed_f1_drop",
                    "broken_f1_drop",
                    "center_atom_f1_drop",
                ]
            ],
            on=["direction", "k", "mapped_target"],
            how="left",
        ).drop(columns=["mapped_target"])
    out.to_csv(out_dir / "explanation_baseline_comparison.csv", index=False)
    return out


def _plot_drops(drop_df: pd.DataFrame, path: Path) -> None:
    if drop_df.empty:
        return
    focus = drop_df[
        (drop_df["direction"].eq("retro"))
        & (drop_df["ablation_target"].isin(["topk_perp", "topk_parallel", "topk_total", "random_active", "random_noncenter", "high_degree"]))
    ].copy()
    if focus.empty:
        return
    label_map = {
        "topk_perp": "perp top-k",
        "topk_parallel": "parallel top-k",
        "topk_total": "total top-k",
        "random_active": "random active",
        "random_noncenter": "random noncenter",
        "high_degree": "degree top-k",
    }
    order = ["topk_perp", "topk_parallel", "topk_total", "high_degree", "random_active", "random_noncenter"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    for ax, metric in zip(axes, ["edit_pair_f1_drop", "center_atom_f1_drop"]):
        width = 0.13
        xs = np.arange(len(TOPKS))
        for i, target in enumerate(order):
            sub = focus[focus["ablation_target"].eq(target)].sort_values("k")
            vals = [float(sub[sub["k"].eq(k)][metric].mean()) if not sub[sub["k"].eq(k)].empty else np.nan for k in TOPKS]
            ax.bar(xs + (i - 2.5) * width, vals, width=width, label=label_map[target])
        ax.set_xticks(xs)
        ax.set_xticklabels([str(k) for k in TOPKS])
        ax.set_xlabel("k")
        ax.set_ylabel(metric)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_title("Edit-pair F1 drop")
    axes[1].set_title("Center-atom F1 drop")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def grouped_analysis(sample_df: pd.DataFrame, score_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    baseline = sample_df[sample_df["ablation_target"].eq("baseline_full")].copy()
    score = score_df[score_df["direction"].eq("retro")].drop_duplicates(["sample_id", "direction"]).copy()
    if not score.empty:
        med_center = float(score["perp_center_mass_ratio"].median())
        med_entropy_proxy = float((1.0 - score["perp_top3_center_hit"].astype(float)).median())
        score["residual_localization_group"] = np.where(
            (score["perp_center_mass_ratio"] >= med_center) & (score["perp_top3_center_hit"].eq(1)),
            "residual-localized",
            "residual-diffuse",
        )
        baseline = baseline.merge(
            score[["sample_id", "direction", "residual_localization_group"]],
            on=["sample_id", "direction"],
            how="left",
        )
    baseline["correctness_group"] = np.where(baseline["official_correct"].eq(1), "correct", "wrong")

    rows: List[Dict[str, Any]] = []
    group_defs: List[tuple[str, pd.Series]] = [
        ("all=all", pd.Series(True, index=baseline.index)),
    ]
    for cls in sorted(baseline["reaction_class"].dropna().unique().tolist()):
        group_defs.append((f"reaction_class={int(cls)}", baseline["reaction_class"].eq(cls)))
    for bucket in ["1", "2", "3+"]:
        group_defs.append((f"bond_edit_count_bucket={bucket}", baseline["bond_edit_count_bucket"].astype(str).eq(bucket)))
    for val in ["correct", "wrong"]:
        group_defs.append((f"correctness={val}", baseline["correctness_group"].eq(val)))
    for val in ["residual-localized", "residual-diffuse"]:
        if "residual_localization_group" in baseline:
            group_defs.append((f"residual_localization={val}", baseline["residual_localization_group"].eq(val)))

    for group_name, mask in group_defs:
        base_sub = baseline[mask].copy()
        if base_sub.empty:
            continue
        for k in TOPKS:
            for target in ["topk_perp", "random_active", "random_noncenter", "topk_parallel", "topk_total", "high_degree"]:
                ab = sample_df[
                    (sample_df["direction"].eq("retro"))
                    & (sample_df["k"].eq(k))
                    & (sample_df["ablation_target"].eq(target))
                    & (sample_df["sample_id"].isin(base_sub["sample_id"]))
                ].copy()
                if ab.empty:
                    continue
                row: Dict[str, Any] = {
                    "direction": "retro",
                    "group": group_name,
                    "k": int(k),
                    "ablation_target": target,
                    "num_samples": int(base_sub["sample_id"].nunique()),
                    "topk_center_hit_rate": float(ab["selected_center_hit"].mean()),
                    "topk_edit_hit_rate": float(ab["selected_edit_hit"].mean()),
                }
                for metric in DROP_METRICS:
                    base_val = float(base_sub[metric].mean())
                    ab_val = float(ab[metric].mean())
                    drop_name = "official_drop" if metric == "official_correct" else f"{metric}_drop"
                    row[drop_name] = base_val - ab_val
                rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:
        gaps = []
        for (group, k), sub in out.groupby(["group", "k"], sort=False):
            perp = sub[sub["ablation_target"].eq("topk_perp")]
            rand = sub[sub["ablation_target"].eq("random_active")]
            if perp.empty or rand.empty:
                continue
            p = perp.iloc[0]
            r = rand.iloc[0]
            gaps.append(
                {
                    "direction": "retro",
                    "group": group,
                    "k": int(k),
                    "ablation_target": "topk_perp_vs_random_active_gap",
                    "num_samples": int(p["num_samples"]),
                    "official_drop": float(p["official_drop"] - r["official_drop"]),
                    "edit_pair_f1_drop": float(p["edit_pair_f1_drop"] - r["edit_pair_f1_drop"]),
                    "formed_f1_drop": float(p["formed_f1_drop"] - r["formed_f1_drop"]),
                    "broken_f1_drop": float(p["broken_f1_drop"] - r["broken_f1_drop"]),
                    "center_atom_f1_drop": float(p["center_atom_f1_drop"] - r["center_atom_f1_drop"]),
                    "topk_center_hit_rate": float(p["topk_center_hit_rate"]),
                    "topk_edit_hit_rate": float(p["topk_edit_hit_rate"]),
                }
            )
        if gaps:
            out = pd.concat([out, pd.DataFrame(gaps)], ignore_index=True)
    out.to_csv(out_dir / "faithfulness_grouped_metrics.csv", index=False)
    return out


def _metric_value(df: pd.DataFrame, target: str, k: int, metric: str) -> float:
    sub = df[(df["ablation_target"].eq(target)) & (df["k"].eq(k))]
    if sub.empty or metric not in sub:
        return float("nan")
    return float(sub.iloc[0][metric])


def write_summaries(
    *,
    out_dir: Path,
    metrics: pd.DataFrame,
    drop_df: pd.DataFrame,
    grouped_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    score_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    card_manifest: pd.DataFrame,
) -> None:
    full = metrics[metrics["ablation_target"].eq("baseline_full")]
    smid = metrics[metrics["ablation_target"].eq("baseline_smid_no_perp")]
    setup_lines = [
        "# Faithfulness Input Summary",
        "",
        "- Split: trusted original USPTO-50K H5 test split.",
        "- Direction priority: RETRO. No Schneider/TPL data and no retraining.",
        "- Intervention: selected atom rows in sequence-level DeltaH_perp are zeroed, then endpoint is reconstructed as `S0 + DeltaH_parallel + modified DeltaH_perp` and decoded through the repo endpoint decoder.",
        "- Structural labels are computed directly from H5 source/target bond tensors intersected with the direction-specific active token support.",
        "",
    ]
    if not score_df.empty:
        overall = (
            score_df.groupby("direction", as_index=False)
            .agg(
                num_samples=("sample_id", "count"),
                active_atom_count_mean=("active_atom_count", "mean"),
                center_atom_count_mean=("reaction_center_atom_count", "mean"),
                edit_atom_count_mean=("edit_atom_count", "mean"),
                formed_atom_count_mean=("formed_atom_count", "mean"),
                broken_atom_count_mean=("broken_atom_count", "mean"),
                top3_perp_center_hit=("perp_top3_center_hit", "mean"),
                top3_perp_edit_hit=("perp_top3_edit_hit", "mean"),
            )
        )
        setup_lines.append(
            markdown_table(
                ["direction", "n", "active atoms", "center atoms", "edit atoms", "formed atoms", "broken atoms", "perp top3 center hit", "perp top3 edit hit"],
                [
                    [
                        r.direction,
                        int(r.num_samples),
                        f"{r.active_atom_count_mean:.2f}",
                        f"{r.center_atom_count_mean:.2f}",
                        f"{r.edit_atom_count_mean:.2f}",
                        f"{r.formed_atom_count_mean:.2f}",
                        f"{r.broken_atom_count_mean:.2f}",
                        f"{r.top3_perp_center_hit:.3f}",
                        f"{r.top3_perp_edit_hit:.3f}",
                    ]
                    for r in overall.itertuples(index=False)
                ],
            )
        )
    _write_text(out_dir / "faithfulness_input_summary.md", "\n".join(setup_lines) + "\n")

    rows = []
    for k in TOPKS:
        rows.append(
            [
                k,
                f"{_metric_value(drop_df, 'topk_perp', k, 'official_drop'):.4f}",
                f"{_metric_value(drop_df, 'topk_perp', k, 'edit_pair_f1_drop'):.4f}",
                f"{_metric_value(drop_df, 'topk_perp', k, 'formed_f1_drop'):.4f}",
                f"{_metric_value(drop_df, 'topk_perp', k, 'center_atom_f1_drop'):.4f}",
                f"{_metric_value(drop_df, 'random_active', k, 'edit_pair_f1_drop'):.4f}",
                f"{_metric_value(drop_df, 'topk_parallel', k, 'edit_pair_f1_drop'):.4f}",
                f"{_metric_value(drop_df, 'topk_total', k, 'edit_pair_f1_drop'):.4f}",
            ]
        )
    _write_text(
        out_dir / "topk_residual_atom_ablation_summary.md",
        "\n\n".join(
            [
                "# Top-k Residual Atom Ablation Summary",
                markdown_table(
                    ["k", "perp official drop", "perp edit drop", "perp formed drop", "perp center drop", "random edit drop", "parallel edit drop", "total edit drop"],
                    rows,
                ),
                "Positive drops mean the zero-out intervention hurt the full-S1 baseline. Random rows average over the configured random seeds.",
            ]
        )
        + "\n",
    )

    _write_text(
        out_dir / "faithfulness_comparison_summary.md",
        "\n\n".join(
            [
                "# Faithfulness Comparison Summary",
                "Main comparison: top-k DeltaH_perp atom suppression versus random, DeltaH_parallel, DeltaH_total, and degree controls.",
                markdown_table(
                    ["k", "perp-center hit", "perp-edit hit", "perp edit drop", "random edit drop", "parallel edit drop", "degree edit drop"],
                    [
                        [
                            k,
                            f"{_metric_value(drop_df, 'topk_perp', k, 'selected_center_hit_rate'):.3f}",
                            f"{_metric_value(drop_df, 'topk_perp', k, 'selected_edit_hit_rate'):.3f}",
                            f"{_metric_value(drop_df, 'topk_perp', k, 'edit_pair_f1_drop'):.4f}",
                            f"{_metric_value(drop_df, 'random_active', k, 'edit_pair_f1_drop'):.4f}",
                            f"{_metric_value(drop_df, 'topk_parallel', k, 'edit_pair_f1_drop'):.4f}",
                            f"{_metric_value(drop_df, 'high_degree', k, 'edit_pair_f1_drop'):.4f}",
                        ]
                        for k in TOPKS
                    ],
                ),
                "Interpretation should emphasize model-side causal sensitivity, not true chemical mechanism. The intervention changes decoder-facing latent states, not atoms in the input molecule.",
            ]
        )
        + "\n",
    )

    grouped_focus = grouped_df[
        (grouped_df["ablation_target"].isin(["topk_perp", "random_active", "topk_perp_vs_random_active_gap"]))
        & (grouped_df["k"].eq(3))
    ].copy()
    grouped_focus = grouped_focus.sort_values(["group", "ablation_target"]).head(80)
    _write_text(
        out_dir / "faithfulness_grouped_summary.md",
        "\n\n".join(
            [
                "# Faithfulness Grouped Summary",
                "Rows below focus on k=3 for top-k DeltaH_perp, random-active control, and their gap.",
                markdown_table(
                    ["group", "target", "n", "official drop", "edit drop", "formed drop", "center drop", "center hit", "edit hit"],
                    [
                        [
                            r.group,
                            r.ablation_target,
                            int(r.num_samples),
                            f"{r.official_drop:.4f}",
                            f"{r.edit_pair_f1_drop:.4f}",
                            f"{r.formed_f1_drop:.4f}",
                            f"{r.center_atom_f1_drop:.4f}",
                            f"{r.topk_center_hit_rate:.3f}",
                            f"{r.topk_edit_hit_rate:.3f}",
                        ]
                        for r in grouped_focus.itertuples(index=False)
                    ],
                )
                if not grouped_focus.empty
                else "No grouped rows.",
            ]
        )
        + "\n",
    )

    comp = comparison_df[
        (comparison_df["target_label"].eq("reaction_center_atom")) & (comparison_df["k"].eq(3))
    ].copy()
    _write_text(
        out_dir / "explanation_baseline_comparison_summary.md",
        "\n\n".join(
            [
                "# Explanation Baseline Comparison",
                "Detector metrics use node scores against H5 tensor center labels; ablation drops use the same score family's top-k atom intervention where applicable.",
                markdown_table(
                    ["score", "AUROC", "AUPRC", "top3 center hit", "official drop", "edit drop", "center drop"],
                    [
                        [
                            r.score_name,
                            f"{r.center_detection_auroc:.3f}" if pd.notna(r.center_detection_auroc) else "nan",
                            f"{r.center_detection_auprc:.3f}" if pd.notna(r.center_detection_auprc) else "nan",
                            f"{r.topk_hit_rate:.3f}" if pd.notna(r.topk_hit_rate) else "nan",
                            f"{r.official_drop:.4f}" if hasattr(r, "official_drop") and pd.notna(r.official_drop) else "nan",
                            f"{r.edit_pair_f1_drop:.4f}" if hasattr(r, "edit_pair_f1_drop") and pd.notna(r.edit_pair_f1_drop) else "nan",
                            f"{r.center_atom_f1_drop:.4f}" if hasattr(r, "center_atom_f1_drop") and pd.notna(r.center_atom_f1_drop) else "nan",
                        ]
                        for r in comp.itertuples(index=False)
                    ],
                )
                if not comp.empty
                else "No comparison rows.",
            ]
        )
        + "\n",
    )

    strength = "weak"
    edit_gap_k3 = _metric_value(drop_df, "topk_perp", 3, "edit_pair_f1_drop") - _metric_value(drop_df, "random_active", 3, "edit_pair_f1_drop")
    center_gap_k3 = _metric_value(drop_df, "topk_perp", 3, "center_atom_f1_drop") - _metric_value(drop_df, "random_active", 3, "center_atom_f1_drop")
    parallel_gap_k3 = _metric_value(drop_df, "topk_perp", 3, "edit_pair_f1_drop") - _metric_value(drop_df, "topk_parallel", 3, "edit_pair_f1_drop")
    total_gap_k3 = _metric_value(drop_df, "topk_perp", 3, "edit_pair_f1_drop") - _metric_value(drop_df, "topk_total", 3, "edit_pair_f1_drop")
    if (
        math.isfinite(edit_gap_k3)
        and math.isfinite(center_gap_k3)
        and math.isfinite(parallel_gap_k3)
        and math.isfinite(total_gap_k3)
        and edit_gap_k3 > 0.01
        and center_gap_k3 > 0.01
        and parallel_gap_k3 >= -0.005
        and total_gap_k3 >= -0.005
    ):
        strength = "strong"
    elif math.isfinite(edit_gap_k3) and edit_gap_k3 > 0 and math.isfinite(center_gap_k3) and center_gap_k3 > 0:
        strength = "moderate"
    conclusion = {
        "strong": "Residual Mechanism Cards provide a faithful model-side reaction-center audit in this checkpoint: top DeltaH_perp atoms are both label-localized and causally sensitive under zero-out.",
        "moderate": "Residual Mechanism Cards provide useful diagnostic evidence, but the top-k DeltaH_perp intervention is not a complete causal explanation for every local output.",
        "weak": "The heatmaps are diagnostic, but faithfulness remains limited under the tested atom-level zero-out intervention.",
    }[strength]
    _write_text(
        out_dir / "mechanism_card_faithfulness_final_note.md",
        "\n\n".join(
            [
                "# Mechanism Card Faithfulness Final Note",
                "## Scope",
                "- Frozen checkpoint, trusted USPTO-50K H5, official repo decode/eval path, no Schneider/TPL, no retraining.",
                "- The core evidence is full-test tensor/proxy statistics. Figures are illustrative examples.",
                "## Answers",
                f"1. Faithfulness: k=3 DeltaH_perp edit-pair drop is `{_metric_value(drop_df, 'topk_perp', 3, 'edit_pair_f1_drop'):.4f}` versus random-active `{_metric_value(drop_df, 'random_active', 3, 'edit_pair_f1_drop'):.4f}`, parallel `{_metric_value(drop_df, 'topk_parallel', 3, 'edit_pair_f1_drop'):.4f}`, total `{_metric_value(drop_df, 'topk_total', 3, 'edit_pair_f1_drop'):.4f}`, degree `{_metric_value(drop_df, 'high_degree', 3, 'edit_pair_f1_drop'):.4f}`.",
                f"2. Local structures affected: formed drop `{_metric_value(drop_df, 'topk_perp', 3, 'formed_f1_drop'):.4f}`, broken drop `{_metric_value(drop_df, 'topk_perp', 3, 'broken_f1_drop'):.4f}`, center drop `{_metric_value(drop_df, 'topk_perp', 3, 'center_atom_f1_drop'):.4f}`, official drop `{_metric_value(drop_df, 'topk_perp', 3, 'official_drop'):.4f}`.",
                "3. Correct/wrong card contrast is represented in `mechanism_card_faithfulness_manifest.csv`: correct-localized, wrong-mislocalized, wrong-centerlocalized, and correct-diffuse buckets are selected when examples exist.",
                "4. Chemist-facing value: the card shows where the model placed its final local update, whether those atoms coincide with H5 edit/center atoms, and whether suppressing those atom updates changes the local decoded edit pattern.",
                "5. Caution: this is a model-side causal audit of decoder-facing residual states, not a claim that the heatmap recovers the true chemical mechanism. Because DeltaH_parallel/DeltaH_total top-k controls are at least as damaging on some local metrics, the evidence supports diagnostic faithfulness but not uniqueness of DeltaH_perp as the only causal explanation.",
                f"## Conclusion\n{conclusion}",
            ]
        )
        + "\n",
    )


def _select_card_examples(sample_df: pd.DataFrame, score_df: pd.DataFrame, cards: int) -> pd.DataFrame:
    base = sample_df[(sample_df["direction"].eq("retro")) & (sample_df["ablation_target"].eq("baseline_full"))].copy()
    ab = sample_df[
        (sample_df["direction"].eq("retro")) & (sample_df["ablation_target"].eq("topk_perp")) & (sample_df["k"].eq(3))
    ].copy()
    if base.empty or ab.empty:
        return pd.DataFrame()
    ab_cols = [
        "sample_id",
        "direction",
        "official_correct",
        "edit_pair_f1",
        "center_atom_f1",
        "selected_center_hit",
        "selected_edit_hit",
        "selected_atoms",
    ]
    merged = base.merge(
        ab[ab_cols],
        on=["sample_id", "direction"],
        suffixes=("_full", "_ablated"),
        how="inner",
    )
    score_cols = [
        "sample_id",
        "direction",
        "perp_center_mass_ratio",
        "perp_top3_center_hit",
        "perp_top3_edit_hit",
    ]
    score = score_df[score_df["direction"].eq("retro")].drop_duplicates(["sample_id", "direction"])
    score = score[[c for c in score_cols if c in score.columns]]
    merged = merged.merge(score, on=["sample_id", "direction"], how="left")
    if "selected_center_hit_ablated" in merged.columns:
        merged["selected_center_hit"] = merged["selected_center_hit_ablated"]
    if "selected_edit_hit_ablated" in merged.columns:
        merged["selected_edit_hit"] = merged["selected_edit_hit_ablated"]
    if "selected_atoms_ablated" in merged.columns:
        merged["selected_atoms"] = merged["selected_atoms_ablated"]
    merged["reaction_class_full"] = merged["reaction_class"]
    merged["bond_edit_count_bucket_full"] = merged["bond_edit_count_bucket"]
    merged["edit_pair_drop"] = merged["edit_pair_f1_full"] - merged["edit_pair_f1_ablated"]
    merged["center_drop"] = merged["center_atom_f1_full"] - merged["center_atom_f1_ablated"]
    med_center = float(merged["perp_center_mass_ratio"].median()) if merged["perp_center_mass_ratio"].notna().any() else 0.0
    med_entropy = float((1.0 - merged["perp_top3_center_hit"].astype(float)).median())
    picks: List[pd.DataFrame] = []
    used: set[int] = set()
    criteria = [
        (
            "correct_localized",
            merged["official_correct_full"].eq(1)
            & (merged["perp_center_mass_ratio"] >= med_center)
            & merged["selected_center_hit"].eq(1)
            & (merged["edit_pair_drop"] > 0),
            "edit_pair_drop",
            False,
            3,
        ),
        (
            "wrong_mislocalized",
            merged["official_correct_full"].eq(0)
            & merged["bond_edit_count"].gt(0)
            & ((merged["selected_center_hit"].eq(0)) | (merged["perp_center_mass_ratio"] < med_center)),
            "perp_center_mass_ratio",
            True,
            3,
        ),
        (
            "wrong_centerlocalized",
            merged["official_correct_full"].eq(0)
            & merged["bond_edit_count"].gt(0)
            & merged["selected_center_hit"].eq(1)
            & (merged["perp_center_mass_ratio"] >= med_center),
            "perp_center_mass_ratio",
            False,
            3,
        ),
        (
            "correct_diffuse",
            merged["official_correct_full"].eq(1)
            & merged["bond_edit_count"].gt(0)
            & ((merged["selected_center_hit"].eq(0)) | (merged["perp_center_mass_ratio"] < med_center)),
            "perp_center_mass_ratio",
            True,
            3,
        ),
    ]
    for tag, mask, sort_col, asc, n in criteria:
        sub = merged[mask & (~merged["sample_id"].isin(used))].copy()
        if sort_col in sub:
            sub = sub.sort_values(sort_col, ascending=asc)
        take = sub.head(n).copy()
        take["card_category"] = tag
        used.update(int(x) for x in take["sample_id"].tolist())
        picks.append(take)
        if sum(len(x) for x in picks) >= int(cards):
            break
    if not picks:
        return pd.DataFrame()
    return pd.concat(picks, ignore_index=True).head(int(cards))


@torch.no_grad()
def make_faithfulness_cards(
    *,
    model: torch.nn.Module,
    dataset_full,
    selected: pd.DataFrame,
    out_dir: Path,
    device: torch.device,
) -> pd.DataFrame:
    fig_dir = ensure_dir(out_dir / "figures")
    rows: List[Dict[str, Any]] = []
    if selected.empty:
        pd.DataFrame(rows).to_csv(out_dir / "mechanism_card_faithfulness_manifest.csv", index=False)
        return pd.DataFrame(rows)

    for rec in selected.itertuples(index=False):
        sample_id = int(rec.sample_id)
        item = dataset_full[sample_id]
        batch_cpu = {k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else [v]) for k, v in item.items()}
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu, device)
        state = _extract_direction_state(model, batch, direction="retro")
        comp = _component_vectors(state)
        scores = {name: comp[name].detach().norm(dim=-1).cpu().numpy()[0] for name in COMPONENTS}
        active = state["flow_mask_bld"].squeeze(-1).detach().cpu().numpy()[0].astype(bool)
        masks = _structural_masks(
            batch_cpu["src_bond"][0],
            batch_cpu["tgt_bond"][0],
            batch_cpu["src_element"][0],
            batch_cpu["tgt_element"][0],
            active,
        )
        top = _topk_idx(scores["perp"], active, 3)
        modified = state["delta_perp_bld"].clone()
        if len(top):
            idx = torch.as_tensor(top, device=modified.device, dtype=torch.long)
            idx = idx[idx < modified.shape[1]]
            modified[0, idx, :] = 0.0
        s1_out = _decode_endpoint_state(state, state["s1_bld"])
        smid_out = _decode_endpoint_state(state, state["s0_bld"] + state["delta_parallel_bld"])
        ablated_out = _decode_endpoint_state(state, state["s0_bld"] + state["delta_parallel_bld"] + modified * state["flow_mask_bld"])

        s1_proxy = _proxy_for_sample(batch_cpu=batch_cpu, sample_out=s1_out, direction="retro", sample_id=sample_id, stage_name="s1")
        smid_proxy = _proxy_for_sample(batch_cpu=batch_cpu, sample_out=smid_out, direction="retro", sample_id=sample_id, stage_name="smid")
        ab_proxy = _proxy_for_sample(batch_cpu=batch_cpu, sample_out=ablated_out, direction="retro", sample_id=sample_id, stage_name="topk_perp_k3_zero")

        center_atoms = np.where(masks["reaction_center_atom"])[0].tolist()
        edit_pairs = masks["formed_pairs"] + masks["broken_pairs"] + masks["changed_pairs"]
        panels = [
            _draw_mol_panel("Source product", batch_cpu["tgt_element"][0], batch_cpu["tgt_bond"][0], batch_cpu["tgt_aroma"][0], batch_cpu["tgt_charge"][0], batch_cpu["tgt_mask"][0], center_atoms, edit_pairs),
            _draw_mol_panel("GT target reactant", batch_cpu["src_element"][0], batch_cpu["src_bond"][0], batch_cpu["src_aroma"][0], batch_cpu["src_charge"][0], batch_cpu["src_mask"][0], center_atoms, edit_pairs),
            _draw_mol_panel("S1 decode", s1_out["element"][0], s1_out["bond"][0], s1_out["aroma"][0], s1_out["charge"][0], s1_out.get("export_padding_mask", batch_cpu["src_mask"])[0], center_atoms, edit_pairs),
            _draw_mol_panel("Top3 perp zeroed", ablated_out["element"][0], ablated_out["bond"][0], ablated_out["aroma"][0], ablated_out["charge"][0], ablated_out.get("export_padding_mask", batch_cpu["src_mask"])[0], center_atoms, edit_pairs),
            _draw_mol_panel("DeltaH_parallel norm", batch_cpu["tgt_element"][0], batch_cpu["tgt_bond"][0], batch_cpu["tgt_aroma"][0], batch_cpu["tgt_charge"][0], batch_cpu["tgt_mask"][0], center_atoms, edit_pairs, scores["parallel"]),
            _draw_mol_panel("DeltaH_perp norm", batch_cpu["tgt_element"][0], batch_cpu["tgt_bond"][0], batch_cpu["tgt_aroma"][0], batch_cpu["tgt_charge"][0], batch_cpu["tgt_mask"][0], center_atoms, edit_pairs, scores["perp"]),
        ]
        W, H = 3 * 360, 2 * 300 + 220
        canvas = Image.new("RGB", (W, H), "white")
        for idx_panel, panel in enumerate(panels):
            canvas.paste(panel, ((idx_panel % 3) * 360, (idx_panel // 3) * 300))
        draw = ImageDraw.Draw(canvas)
        y = 602
        category = str(rec.card_category)
        caption = (
            f"{category} sample={sample_id} class={int(rec.reaction_class_full)} bucket={rec.bond_edit_count_bucket_full} "
            f"center_mass={float(rec.perp_center_mass_ratio):.3f} edit_drop={float(rec.edit_pair_drop):.3f} center_drop={float(rec.center_drop):.3f}"
        )
        draw.text((10, y), caption, fill="black")
        draw.text((10, y + 22), f"Smid: official={smid_proxy['official_correct']} editF1={smid_proxy['edit_pair_f1']:.3f} centerF1={smid_proxy['center_atom_f1']:.3f}", fill="black")
        draw.text((10, y + 42), f"S1: official={s1_proxy['official_correct']} editF1={s1_proxy['edit_pair_f1']:.3f} centerF1={s1_proxy['center_atom_f1']:.3f}", fill="black")
        draw.text((10, y + 62), f"Ablated: official={ab_proxy['official_correct']} editF1={ab_proxy['edit_pair_f1']:.3f} centerF1={ab_proxy['center_atom_f1']:.3f}", fill="black")
        draw.text((10, y + 86), "Top residual atoms: atom | perp | parallel | center/edit/formed/broken", fill="black")
        for line_i, atom_idx in enumerate(top.tolist()):
            line = (
                f"{int(atom_idx):>3} | {scores['perp'][atom_idx]:.4f} | {scores['parallel'][atom_idx]:.4f} | "
                f"{int(masks['reaction_center_atom'][atom_idx])}/{int(masks['edit_atom'][atom_idx])}/"
                f"{int(masks['formed_atom'][atom_idx])}/{int(masks['broken_atom'][atom_idx])}"
            )
            draw.text((20, y + 108 + 18 * line_i), line, fill="black")
        draw.text((10, y + 170), "Caption: card is faithful when high DeltaH_perp atoms hit edit/center labels and zeroing them degrades local proxies.", fill="black")
        filename = f"{category}_{sample_id}.png"
        path = fig_dir / filename
        canvas.save(path)
        rows.append(
            {
                "sample_id": sample_id,
                "direction": "retro",
                "card_category": category,
                "reaction_class": int(rec.reaction_class_full),
                "bond_edit_count_bucket": str(rec.bond_edit_count_bucket_full),
                "official_before": int(s1_proxy["official_correct"]),
                "official_after_top3_perp_zero": int(ab_proxy["official_correct"]),
                "edit_pair_f1_before": float(s1_proxy["edit_pair_f1"]),
                "edit_pair_f1_after": float(ab_proxy["edit_pair_f1"]),
                "center_atom_f1_before": float(s1_proxy["center_atom_f1"]),
                "center_atom_f1_after": float(ab_proxy["center_atom_f1"]),
                "top3_atoms": ",".join(str(int(x)) for x in top.tolist()),
                "top3_center_hit": int(bool(masks["reaction_center_atom"][top].any())) if len(top) else 0,
                "top3_edit_hit": int(bool(masks["edit_atom"][top].any())) if len(top) else 0,
                "perp_center_mass_ratio": float(rec.perp_center_mass_ratio),
                "figure_path": str(path),
                "s1_pred_smiles": str(s1_proxy.get("pred_smiles", "")),
                "ablated_pred_smiles": str(ab_proxy.get("pred_smiles", "")),
            }
        )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_dir / "mechanism_card_faithfulness_manifest.csv", index=False)
    _write_text(
        out_dir / "mechanism_card_faithfulness_summary.md",
        "\n\n".join(
            [
                "# Mechanism Card Faithfulness Summary",
                "Cards are selected after the full tensor/proxy run and should be treated as illustrative case studies.",
                markdown_table(
                    ["category", "sample", "class", "bucket", "official before/after", "edit F1 before/after", "center F1 before/after", "top3 hit"],
                    [
                        [
                            r.card_category,
                            int(r.sample_id),
                            int(r.reaction_class),
                            r.bond_edit_count_bucket,
                            f"{int(r.official_before)}/{int(r.official_after_top3_perp_zero)}",
                            f"{r.edit_pair_f1_before:.3f}/{r.edit_pair_f1_after:.3f}",
                            f"{r.center_atom_f1_before:.3f}/{r.center_atom_f1_after:.3f}",
                            f"center={int(r.top3_center_hit)}, edit={int(r.top3_edit_hit)}",
                        ]
                        for r in manifest.itertuples(index=False)
                    ],
                )
                if not manifest.empty
                else "No cards selected.",
            ]
        )
        + "\n",
    )
    return manifest


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    ensure_dir(out_dir / "cache")
    directions = tuple(d.strip().lower() for d in str(args.directions).split(",") if d.strip())
    for d in directions:
        if d not in {"retro", "forward"}:
            raise ValueError(f"Unsupported direction={d!r}")
    device = torch.device(args.device)

    model, _ = load_model(args.checkpoint, device)
    dataset_full = load_h5_dataset("test", args.h5_root)
    dataset, selected_ids = _selected_dataset(dataset_full, int(args.max_samples))

    payload = collect_ablation_rows(
        model=model,
        dataset=dataset,
        selected_ids=selected_ids,
        directions=directions,
        device=device,
        batch_size=int(args.eval_batch_size),
        random_repeats=int(args.random_repeats),
        seed=int(args.seed),
    )
    sample_df = payload["sample"]
    score_df = payload["score"]
    node_df = payload["node"]

    sample_df.to_csv(out_dir / "cache" / "faithfulness_ablation_sample_metrics.csv", index=False)
    score_df.to_csv(out_dir / "faithfulness_node_score_stats.csv", index=False)
    node_df.to_csv(out_dir / "cache" / "faithfulness_node_scores_long.csv", index=False)

    metrics, drop_df = aggregate_metrics(sample_df, out_dir)
    comparison_df = detection_and_baselines(node_df, drop_df, out_dir)
    _plot_drops(drop_df, out_dir / "faithfulness_barplot.png")
    grouped_df = grouped_analysis(sample_df, score_df, out_dir)

    selected_cards = _select_card_examples(sample_df, score_df, int(args.cards))
    card_manifest = make_faithfulness_cards(
        model=model,
        dataset_full=dataset_full,
        selected=selected_cards,
        out_dir=out_dir,
        device=device,
    )
    write_summaries(
        out_dir=out_dir,
        metrics=metrics,
        drop_df=drop_df,
        grouped_df=grouped_df,
        baseline_df=sample_df[sample_df["ablation_target"].eq("baseline_full")].copy(),
        score_df=score_df,
        comparison_df=comparison_df,
        card_manifest=card_manifest,
    )
    print(f"Saved mechanism-card faithfulness outputs to {out_dir}")


if __name__ == "__main__":
    main()
