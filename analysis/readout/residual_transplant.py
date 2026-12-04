from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Subset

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
from analysis.readout.intermediate_state_decode import _anchor_target_tensors, _pair_sets, _sample_proxy_row  # noqa: E402
from analysis.readout.prototype_shortcut import _normalize_rows  # noqa: E402
from analysis.readout.selective_ablation import (  # noqa: E402
    _batch_metadata,
    _build_loader,
    _decode_endpoint_state,
    _extract_direction_state,
    _masked_pool,
)


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_residual_transplant"
ALPHAS = [0.25, 0.5, 0.75, 1.0]
REGIME_ORDER = [
    "same_class_same_bucket_s0_nn",
    "same_class_same_bucket_perp_nn",
    "same_class_diff_bucket_s0_nn",
    "random_mismatched_class",
]


@dataclass
class PairRegime:
    regime_name: str
    donor_metric: str
    same_class_required: bool
    same_bucket_required: bool | None
    random_pick: bool
    note: str


PAIR_REGIMES = [
    PairRegime(
        "same_class_same_bucket_s0_nn",
        donor_metric="s0",
        same_class_required=True,
        same_bucket_required=True,
        random_pick=False,
        note="Same reaction_class and same bond-edit bucket; donor chosen by pooled S0 cosine nearest-neighbor.",
    ),
    PairRegime(
        "same_class_same_bucket_perp_nn",
        donor_metric="delta_perp",
        same_class_required=True,
        same_bucket_required=True,
        random_pick=False,
        note="Same reaction_class and same bond-edit bucket; donor chosen by pooled Δz_perp cosine nearest-neighbor.",
    ),
    PairRegime(
        "same_class_diff_bucket_s0_nn",
        donor_metric="s0",
        same_class_required=True,
        same_bucket_required=False,
        random_pick=False,
        note="Same reaction_class but different bond-edit bucket; donor chosen by pooled S0 cosine nearest-neighbor.",
    ),
    PairRegime(
        "random_mismatched_class",
        donor_metric="random",
        same_class_required=False,
        same_bucket_required=None,
        random_pick=True,
        note="Negative control donor with mismatched reaction_class, chosen uniformly at random.",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Residual transplant steering on trusted USPTO-50K retro test.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bank-batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--global-n", type=int, default=96)
    parser.add_argument("--class3-n", type=int, default=64)
    parser.add_argument("--class6-n", type=int, default=64)
    parser.add_argument("--bucket3-n", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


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


def _bucket(count: int) -> str:
    if count <= 0:
        return "0"
    if count == 1:
        return "1"
    if count == 2:
        return "2"
    return "3+"


def _counts_from_pair_sets(pair_sets: Dict[str, Any]) -> Dict[str, int]:
    return {
        "edit_count": int(len(pair_sets["all_edit_pairs"])),
        "formed_count": int(len(pair_sets["formed_pairs"])),
        "broken_count": int(len(pair_sets["broken_pairs"])),
        "center_count": int(len(pair_sets["center_atoms"])),
    }


def _gt_summary_from_batch(single_batch: Dict[str, Any], *, direction: str) -> Dict[str, int]:
    anchor_bond, target_bond, anchor_element, target_element = _anchor_target_tensors(single_batch, direction)
    gt_sets = _pair_sets(
        anchor_bond[0],
        target_bond[0],
        anchor_element=anchor_element[0],
        target_element=target_element[0],
    )
    return _counts_from_pair_sets(gt_sets)


def _pred_summary_from_output(single_batch: Dict[str, Any], sample_out: Dict[str, torch.Tensor], *, direction: str) -> Dict[str, int]:
    anchor_bond, _, anchor_element, _ = _anchor_target_tensors(single_batch, direction)
    pred_sets = _pair_sets(
        anchor_bond[0],
        sample_out["bond"][0],
        anchor_element=anchor_element[0],
        target_element=sample_out["element"][0],
    )
    return _counts_from_pair_sets(pred_sets)


@torch.no_grad()
def _collect_retro_test_bank(
    model: torch.nn.Module,
    dataset,
    *,
    device: torch.device,
    batch_size: int,
    cache_path: Path,
) -> Dict[str, Any]:
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu")

    sample_ids: List[torch.Tensor] = []
    class_ids: List[torch.Tensor] = []
    bucket_labels: List[str] = []
    s0_pooled_parts: List[torch.Tensor] = []
    perp_pooled_parts: List[torch.Tensor] = []
    perp_seq_parts: List[torch.Tensor] = []
    parallel_seq_parts: List[torch.Tensor] = []
    flow_mask_parts: List[torch.Tensor] = []
    donor_rows: List[Dict[str, Any]] = []

    offset = 0
    for batch_cpu_raw in _build_loader(dataset, batch_size=batch_size, shuffle=False):
        batch_cpu = {
            k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in batch_cpu_raw.items()
        }
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch, direction="retro")
        meta = _batch_metadata(batch_cpu)
        batch_n = int(state["s0_bld"].shape[0])

        sample_ids.append(torch.arange(offset, offset + batch_n, dtype=torch.long))
        class_ids.append(torch.as_tensor(meta["reaction_class"], dtype=torch.long))
        bucket_labels.extend([str(x) for x in meta["bond_edit_count_bucket"]])
        s0_pooled_parts.append(_masked_pool(state["s0_bld"], state["flow_mask_bld"]).detach().cpu().float())
        perp_pooled_parts.append(_masked_pool(state["delta_perp_bld"], state["flow_mask_bld"]).detach().cpu().float())
        perp_seq_parts.append(state["delta_perp_bld"].detach().cpu().to(torch.float16))
        parallel_seq_parts.append(state["delta_parallel_bld"].detach().cpu().to(torch.float16))
        flow_mask_parts.append(state["flow_mask_bld"].detach().cpu().to(torch.float16))

        for j in range(batch_n):
            single_batch = _single_sample_batch(batch_cpu, j)
            gt = _gt_summary_from_batch(single_batch, direction="retro")
            donor_rows.append(
                {
                    "sample_id": offset + j,
                    "reaction_class": int(meta["reaction_class"][j]),
                    "bond_edit_count_bucket": str(meta["bond_edit_count_bucket"][j]),
                    "gt_edit_count": gt["edit_count"],
                    "gt_formed_count": gt["formed_count"],
                    "gt_broken_count": gt["broken_count"],
                    "gt_center_count": gt["center_count"],
                }
            )
        offset += batch_n

    payload = {
        "sample_id": torch.cat(sample_ids, dim=0),
        "reaction_class": torch.cat(class_ids, dim=0),
        "bond_edit_count_bucket": bucket_labels,
        "s0_pooled": torch.cat(s0_pooled_parts, dim=0),
        "delta_perp_pooled": torch.cat(perp_pooled_parts, dim=0),
        "delta_perp_seq": torch.cat(perp_seq_parts, dim=0),
        "delta_parallel_seq": torch.cat(parallel_seq_parts, dim=0),
        "flow_mask": torch.cat(flow_mask_parts, dim=0),
        "gt_summary": pd.DataFrame(donor_rows),
    }
    torch.save(payload, cache_path)
    return payload


def _select_recipient_subset(bank: Dict[str, Any], *, seed: int, global_n: int, class3_n: int, class6_n: int, bucket3_n: int) -> List[int]:
    meta = bank["gt_summary"].copy()
    rng = np.random.default_rng(seed)
    chosen: set[int] = set()

    def _take(df: pd.DataFrame, n: int) -> None:
        if df.empty or n <= 0:
            return
        ids = df["sample_id"].to_numpy(dtype=np.int64)
        take = min(int(n), int(ids.shape[0]))
        pick = rng.choice(ids, size=take, replace=False)
        chosen.update(int(x) for x in pick.tolist())

    _take(meta, global_n)
    _take(meta[meta["reaction_class"] == 3].copy(), class3_n)
    _take(meta[meta["reaction_class"] == 6].copy(), class6_n)
    _take(meta[meta["bond_edit_count_bucket"].astype(str) == "3+"].copy(), bucket3_n)
    return sorted(chosen)


def _build_pair_map(bank: Dict[str, Any], recipient_ids: List[int], *, seed: int) -> pd.DataFrame:
    meta = bank["gt_summary"].copy().set_index("sample_id", drop=False)
    s0_norm = _normalize_rows(bank["s0_pooled"].float())
    perp_norm = _normalize_rows(bank["delta_perp_pooled"].float())
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []

    all_ids = bank["sample_id"].numpy().astype(np.int64)
    class_arr = meta["reaction_class"].to_dict()
    bucket_arr = meta["bond_edit_count_bucket"].astype(str).to_dict()

    for recipient_id in recipient_ids:
        rec_class = int(class_arr[recipient_id])
        rec_bucket = str(bucket_arr[recipient_id])
        rec_idx = int(recipient_id)
        rec_s0 = s0_norm[rec_idx]
        rec_perp = perp_norm[rec_idx]

        for regime in PAIR_REGIMES:
            candidate_ids = []
            for donor_id in all_ids.tolist():
                donor_id = int(donor_id)
                if donor_id == recipient_id:
                    continue
                donor_class = int(class_arr[donor_id])
                donor_bucket = str(bucket_arr[donor_id])
                if regime.same_class_required and donor_class != rec_class:
                    continue
                if regime.same_bucket_required is True and donor_bucket != rec_bucket:
                    continue
                if regime.same_bucket_required is False and donor_bucket == rec_bucket:
                    continue
                if regime.regime_name == "random_mismatched_class" and donor_class == rec_class:
                    continue
                candidate_ids.append(donor_id)
            if not candidate_ids:
                continue
            donor_id: int
            sim_s0 = float("nan")
            sim_perp = float("nan")
            if regime.random_pick:
                donor_id = int(rng.choice(np.asarray(candidate_ids, dtype=np.int64)))
            else:
                cand_t = torch.as_tensor(candidate_ids, dtype=torch.long)
                if regime.donor_metric == "s0":
                    sims = torch.matmul(rec_s0, s0_norm[cand_t].T)
                else:
                    sims = torch.matmul(rec_perp, perp_norm[cand_t].T)
                best_pos = int(torch.argmax(sims).item())
                donor_id = int(candidate_ids[best_pos])
                sim_s0 = float(torch.dot(rec_s0, s0_norm[donor_id]).item())
                sim_perp = float(torch.dot(rec_perp, perp_norm[donor_id]).item())
            donor_class = int(class_arr[donor_id])
            donor_bucket = str(bucket_arr[donor_id])
            rows.append(
                {
                    "recipient_id": recipient_id,
                    "regime": regime.regime_name,
                    "donor_id": donor_id,
                    "recipient_reaction_class": rec_class,
                    "donor_reaction_class": donor_class,
                    "recipient_bucket": rec_bucket,
                    "donor_bucket": donor_bucket,
                    "same_reaction_class": int(rec_class == donor_class),
                    "same_bucket": int(rec_bucket == donor_bucket),
                    "s0_cosine": sim_s0,
                    "delta_perp_cosine": sim_perp,
                    "note": regime.note,
                }
            )

    pair_df = pd.DataFrame(rows)
    if pair_df.empty:
        return pair_df

    shuffled_rows = []
    base = pair_df[pair_df["regime"] == "same_class_same_bucket_s0_nn"].copy()
    if not base.empty:
        for rec_class, group in base.groupby("recipient_reaction_class"):
            donor_ids = group["donor_id"].to_numpy(dtype=np.int64)
            if donor_ids.shape[0] <= 1:
                perm = donor_ids.copy()
            else:
                perm = donor_ids.copy()
                rng.shuffle(perm)
                if np.all(perm == donor_ids):
                    perm = np.roll(perm, 1)
            for (_, row), donor_id in zip(group.iterrows(), perm.tolist()):
                donor_id = int(donor_id)
                shuffled_rows.append(
                    {
                        **row.to_dict(),
                        "regime": "shuffled_same_class_same_bucket_s0",
                        "donor_id": donor_id,
                        "donor_reaction_class": int(class_arr[donor_id]),
                        "donor_bucket": str(bucket_arr[donor_id]),
                        "same_reaction_class": int(int(class_arr[donor_id]) == int(row["recipient_reaction_class"])),
                        "same_bucket": int(str(bucket_arr[donor_id]) == str(row["recipient_bucket"])),
                    }
                )
    if shuffled_rows:
        pair_df = pd.concat([pair_df, pd.DataFrame(shuffled_rows)], ignore_index=True)
    return pair_df.sort_values(["recipient_id", "regime"]).reset_index(drop=True)


def _pair_summary_markdown(pair_df: pd.DataFrame, recipient_ids: List[int]) -> str:
    if pair_df.empty:
        return "# Transplant Pair Summary\n\nNo valid donor-recipient pairs were built.\n"
    grouped = (
        pair_df.groupby("regime", as_index=False)
        .agg(
            num_pairs=("recipient_id", "count"),
            num_recipients=("recipient_id", "nunique"),
            same_class_rate=("same_reaction_class", "mean"),
            same_bucket_rate=("same_bucket", "mean"),
            mean_s0_cosine=("s0_cosine", "mean"),
            mean_delta_perp_cosine=("delta_perp_cosine", "mean"),
        )
        .sort_values("regime")
        .reset_index(drop=True)
    )
    rows = [
        [
            row["regime"],
            str(int(row["num_pairs"])),
            str(int(row["num_recipients"])),
            f"{row['same_class_rate']:.3f}",
            f"{row['same_bucket_rate']:.3f}",
            f"{row['mean_s0_cosine']:.3f}" if math.isfinite(float(row["mean_s0_cosine"])) else "n/a",
            f"{row['mean_delta_perp_cosine']:.3f}" if math.isfinite(float(row["mean_delta_perp_cosine"])) else "n/a",
        ]
        for _, row in grouped.iterrows()
    ]
    return "\n".join(
        [
            "# Transplant Pair Summary",
            "",
            f"- Recipient subset size: `{len(recipient_ids)}`.",
            "- Donor pool: trusted original USPTO-50K retro test bank, excluding self-pairs.",
            "",
            markdown_table(
                ["Regime", "Pairs", "Recipients", "Same-Class", "Same-Bucket", "Mean S0 Cos", "Mean Δz_perp Cos"],
                rows,
            ),
        ]
    ) + "\n"


def _donor_payload(bank: Dict[str, Any], donor_ids: List[int], *, device: torch.device, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
    donor_idx = torch.as_tensor(donor_ids, dtype=torch.long)
    return {
        "delta_perp": bank["delta_perp_seq"][donor_idx].to(device=device, dtype=dtype),
        "delta_parallel": bank["delta_parallel_seq"][donor_idx].to(device=device, dtype=dtype),
        "flow_mask": bank["flow_mask"][donor_idx].to(device=device, dtype=dtype),
    }


def _random_same_norm_like(template: torch.Tensor, *, seed: int) -> torch.Tensor:
    g = torch.Generator(device=template.device)
    g.manual_seed(int(seed))
    noise = torch.randn(template.shape, generator=g, device=template.device, dtype=template.dtype)
    template_norm = template.norm(dim=(1, 2), keepdim=True).clamp_min(1e-8)
    noise_norm = noise.norm(dim=(1, 2), keepdim=True).clamp_min(1e-8)
    return noise * (template_norm / noise_norm)


def _evaluate_variant_rows(
    *,
    batch_cpu: Dict[str, Any],
    sample_out: Dict[str, torch.Tensor],
    pair_batch_df: pd.DataFrame | None,
    variant_name: str,
    regime: str,
    alpha: float | None,
    donor_source: str,
    control_type: str,
    bank_summary: pd.DataFrame,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    batch_n = int(next(iter(sample_out.values())).shape[0])
    donor_lookup = bank_summary.set_index("sample_id", drop=False) if pair_batch_df is not None and not pair_batch_df.empty else None
    for j in range(batch_n):
        single_batch = _single_sample_batch(batch_cpu, j)
        single_out = {k: v[j : j + 1] for k, v in sample_out.items()}
        eval_row = _eval_sample(batch_cpu=single_batch, sample_out=single_out, direction="retro")
        base = _sample_proxy_row(
            batch_cpu=single_batch,
            sample_out=single_out,
            direction="retro",
            eval_row=eval_row,
            stage_name="path",
            sample_id=int(single_batch["sample_id"][0]) if "sample_id" in single_batch else int(single_batch["rxn_type"].shape[0] * 0 + j),
        )
        pred_summary = _pred_summary_from_output(single_batch, single_out, direction="retro")
        row = {
            **base,
            "variant_name": variant_name,
            "regime": regime,
            "alpha": float(alpha) if alpha is not None else float("nan"),
            "donor_source": donor_source,
            "control_type": control_type,
            "pred_formed_count": pred_summary["formed_count"],
            "pred_broken_count": pred_summary["broken_count"],
            "pred_center_count": pred_summary["center_count"],
        }
        if donor_lookup is not None:
            pair_row = pair_batch_df.iloc[j]
            donor_id = int(pair_row["donor_id"])
            donor = donor_lookup.loc[donor_id]
            row.update(
                {
                    "recipient_id": int(pair_row["recipient_id"]),
                    "donor_id": donor_id,
                    "recipient_reaction_class": int(pair_row["recipient_reaction_class"]),
                    "recipient_bucket": str(pair_row["recipient_bucket"]),
                    "donor_reaction_class": int(pair_row["donor_reaction_class"]),
                    "donor_bucket": str(pair_row["donor_bucket"]),
                    "same_reaction_class": int(pair_row["same_reaction_class"]),
                    "same_bucket": int(pair_row["same_bucket"]),
                    "donor_s0_cosine": float(pair_row["s0_cosine"]) if pd.notna(pair_row["s0_cosine"]) else float("nan"),
                    "donor_perp_cosine": float(pair_row["delta_perp_cosine"]) if pd.notna(pair_row["delta_perp_cosine"]) else float("nan"),
                    "donor_gt_edit_count": int(donor["gt_edit_count"]),
                    "donor_gt_formed_count": int(donor["gt_formed_count"]),
                    "donor_gt_broken_count": int(donor["gt_broken_count"]),
                    "donor_gt_center_count": int(donor["gt_center_count"]),
                }
            )
            row["donor_edit_count_abs_error"] = abs(int(row["pred_edit_count"]) - int(donor["gt_edit_count"]))
            row["donor_formed_count_abs_error"] = abs(int(row["pred_formed_count"]) - int(donor["gt_formed_count"]))
            row["donor_broken_count_abs_error"] = abs(int(row["pred_broken_count"]) - int(donor["gt_broken_count"]))
            row["donor_center_count_abs_error"] = abs(int(row["pred_center_count"]) - int(donor["gt_center_count"]))
            row["donor_style_l1"] = (
                row["donor_edit_count_abs_error"]
                + row["donor_formed_count_abs_error"]
                + row["donor_broken_count_abs_error"]
                + row["donor_center_count_abs_error"]
            )
        else:
            row.update(
                {
                    "recipient_id": int(base["sample_id"]),
                    "donor_id": -1,
                    "recipient_reaction_class": int(base["reaction_class"]),
                    "recipient_bucket": str(base["bond_edit_count_bucket"]),
                    "donor_reaction_class": -1,
                    "donor_bucket": "",
                    "same_reaction_class": 0,
                    "same_bucket": 0,
                    "donor_s0_cosine": float("nan"),
                    "donor_perp_cosine": float("nan"),
                    "donor_gt_edit_count": -1,
                    "donor_gt_formed_count": -1,
                    "donor_gt_broken_count": -1,
                    "donor_gt_center_count": -1,
                    "donor_edit_count_abs_error": float("nan"),
                    "donor_formed_count_abs_error": float("nan"),
                    "donor_broken_count_abs_error": float("nan"),
                    "donor_center_count_abs_error": float("nan"),
                    "donor_style_l1": float("nan"),
                }
            )
        rows.append(row)
    return rows


@torch.no_grad()
def _collect_sample_rows(
    model: torch.nn.Module,
    dataset,
    *,
    recipient_ids: List[int],
    pair_df: pd.DataFrame,
    bank: Dict[str, Any],
    device: torch.device,
    batch_size: int,
    seed: int,
) -> pd.DataFrame:
    subset = Subset(dataset, recipient_ids)
    pair_by_regime: Dict[str, pd.DataFrame] = {
        regime: pair_df[pair_df["regime"] == regime].copy().set_index("recipient_id", drop=False)
        for regime in sorted(pair_df["regime"].unique().tolist())
    }
    bank_summary = bank["gt_summary"].copy()
    rows: List[Dict[str, Any]] = []

    offset = 0
    for batch_cpu_raw in _build_loader(subset, batch_size=batch_size, shuffle=False):
        batch_cpu = {
            k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in batch_cpu_raw.items()
        }
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        local_n = int(batch_cpu["rxn_type"].shape[0])
        batch_recipient_ids = recipient_ids[offset : offset + local_n]
        batch_cpu["sample_id"] = batch_recipient_ids
        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch, direction="retro")

        # Baselines.
        full_out = _decode_endpoint_state(state, state["s1_bld"])
        rows.extend(
            _evaluate_variant_rows(
                batch_cpu=batch_cpu,
                sample_out=full_out,
                pair_batch_df=None,
                variant_name="recipient_full",
                regime="baseline",
                alpha=None,
                donor_source="none",
                control_type="baseline",
                bank_summary=bank_summary,
            )
        )
        smid_out = _decode_endpoint_state(state, state["s0_bld"] + state["delta_parallel_bld"])
        rows.extend(
            _evaluate_variant_rows(
                batch_cpu=batch_cpu,
                sample_out=smid_out,
                pair_batch_df=None,
                variant_name="recipient_smid",
                regime="baseline",
                alpha=0.0,
                donor_source="none",
                control_type="baseline",
                bank_summary=bank_summary,
            )
        )

        for regime in REGIME_ORDER + ["shuffled_same_class_same_bucket_s0"]:
            if regime not in pair_by_regime:
                continue
            pair_regime = pair_by_regime[regime]
            if not all(int(rid) in pair_regime.index for rid in batch_recipient_ids):
                continue
            pair_batch = pair_regime.loc[batch_recipient_ids].reset_index(drop=True)
            donor_ids = pair_batch["donor_id"].astype(int).tolist()
            donor = _donor_payload(bank, donor_ids, device=device, dtype=state["delta_perp_bld"].dtype)
            donor_perp = donor["delta_perp"] * state["flow_mask_bld"]
            donor_parallel = donor["delta_parallel"] * state["flow_mask_bld"]

            for alpha in ALPHAS:
                endpoint = state["s0_bld"] + state["delta_parallel_bld"] + float(alpha) * donor_perp
                out = _decode_endpoint_state(state, endpoint)
                rows.extend(
                    _evaluate_variant_rows(
                        batch_cpu=batch_cpu,
                        sample_out=out,
                        pair_batch_df=pair_batch,
                        variant_name="full_transplant",
                        regime=regime,
                        alpha=float(alpha),
                        donor_source="delta_perp",
                        control_type="main" if regime != "shuffled_same_class_same_bucket_s0" else "control",
                        bank_summary=bank_summary,
                    )
                )

                interp = state["s0_bld"] + state["delta_parallel_bld"] + (
                    (1.0 - float(alpha)) * state["delta_perp_bld"] + float(alpha) * donor_perp
                )
                interp_out = _decode_endpoint_state(state, interp)
                rows.extend(
                    _evaluate_variant_rows(
                        batch_cpu=batch_cpu,
                        sample_out=interp_out,
                        pair_batch_df=pair_batch,
                        variant_name="residual_interp",
                        regime=regime,
                        alpha=float(alpha),
                        donor_source="delta_perp",
                        control_type="main" if regime != "shuffled_same_class_same_bucket_s0" else "control",
                        bank_summary=bank_summary,
                    )
                )

            if regime == "same_class_same_bucket_s0_nn":
                parallel_out = _decode_endpoint_state(state, state["s0_bld"] + state["delta_parallel_bld"] + donor_parallel)
                rows.extend(
                    _evaluate_variant_rows(
                        batch_cpu=batch_cpu,
                        sample_out=parallel_out,
                        pair_batch_df=pair_batch,
                        variant_name="control_donor_parallel",
                        regime=regime,
                        alpha=1.0,
                        donor_source="delta_parallel",
                        control_type="control",
                        bank_summary=bank_summary,
                    )
                )
                random_noise = _random_same_norm_like(donor_perp, seed=seed + offset + local_n)
                random_noise = random_noise * state["flow_mask_bld"]
                rand_out = _decode_endpoint_state(state, state["s0_bld"] + state["delta_parallel_bld"] + random_noise)
                rows.extend(
                    _evaluate_variant_rows(
                        batch_cpu=batch_cpu,
                        sample_out=rand_out,
                        pair_batch_df=pair_batch,
                        variant_name="control_random_same_norm",
                        regime=regime,
                        alpha=1.0,
                        donor_source="random_same_norm",
                        control_type="control",
                        bank_summary=bank_summary,
                    )
                )
        offset += local_n

    return pd.DataFrame(rows)


def _attach_baseline_deltas(sample_df: pd.DataFrame) -> pd.DataFrame:
    baseline_full = sample_df[sample_df["variant_name"] == "recipient_full"].copy()
    baseline_smid = sample_df[sample_df["variant_name"] == "recipient_smid"].copy()
    full_cols = {
        "official_correct": "baseline_full_official_correct",
        "edit_pair_f1": "baseline_full_edit_pair_f1",
        "formed_f1": "baseline_full_formed_f1",
        "broken_f1": "baseline_full_broken_f1",
        "center_atom_f1": "baseline_full_center_atom_f1",
        "pred_edit_count": "baseline_full_pred_edit_count",
        "pred_formed_count": "baseline_full_pred_formed_count",
        "pred_broken_count": "baseline_full_pred_broken_count",
        "pred_center_count": "baseline_full_pred_center_count",
    }
    smid_cols = {
        "official_correct": "baseline_smid_official_correct",
        "edit_pair_f1": "baseline_smid_edit_pair_f1",
        "formed_f1": "baseline_smid_formed_f1",
        "broken_f1": "baseline_smid_broken_f1",
        "center_atom_f1": "baseline_smid_center_atom_f1",
        "pred_edit_count": "baseline_smid_pred_edit_count",
        "pred_formed_count": "baseline_smid_pred_formed_count",
        "pred_broken_count": "baseline_smid_pred_broken_count",
        "pred_center_count": "baseline_smid_pred_center_count",
    }
    baseline_full = baseline_full[["recipient_id"] + list(full_cols.keys())].rename(columns=full_cols)
    baseline_smid = baseline_smid[["recipient_id"] + list(smid_cols.keys())].rename(columns=smid_cols)
    out = sample_df.merge(baseline_full, on="recipient_id", how="left").merge(baseline_smid, on="recipient_id", how="left")
    donor_valid = out["donor_gt_edit_count"] >= 0
    out["baseline_full_donor_style_l1"] = np.where(
        donor_valid,
        (out["baseline_full_pred_edit_count"] - out["donor_gt_edit_count"]).abs()
        + (out["baseline_full_pred_formed_count"] - out["donor_gt_formed_count"]).abs()
        + (out["baseline_full_pred_broken_count"] - out["donor_gt_broken_count"]).abs()
        + (out["baseline_full_pred_center_count"] - out["donor_gt_center_count"]).abs(),
        np.nan,
    )
    out["baseline_smid_donor_style_l1"] = np.where(
        donor_valid,
        (out["baseline_smid_pred_edit_count"] - out["donor_gt_edit_count"]).abs()
        + (out["baseline_smid_pred_formed_count"] - out["donor_gt_formed_count"]).abs()
        + (out["baseline_smid_pred_broken_count"] - out["donor_gt_broken_count"]).abs()
        + (out["baseline_smid_pred_center_count"] - out["donor_gt_center_count"]).abs(),
        np.nan,
    )
    for metric in ["official_correct", "edit_pair_f1", "formed_f1", "broken_f1", "center_atom_f1", "donor_style_l1"]:
        out[f"{metric}_delta_vs_full"] = out[metric] - out[f"baseline_full_{metric}"]
        out[f"{metric}_delta_vs_smid"] = out[metric] - out[f"baseline_smid_{metric}"]
    return out


def _aggregate_main_metrics(sample_df: pd.DataFrame) -> pd.DataFrame:
    sub = sample_df[sample_df["variant_name"] != "recipient_full"].copy()
    grouped = (
        sub.groupby(["regime", "variant_name", "alpha", "donor_source", "control_type"], as_index=False)
        .agg(
            num_samples=("recipient_id", "count"),
            official_accuracy=("official_correct", "mean"),
            official_delta_vs_full=("official_correct_delta_vs_full", "mean"),
            official_delta_vs_smid=("official_correct_delta_vs_smid", "mean"),
            same_class_rate=("same_reaction_class", "mean"),
            same_bucket_rate=("same_bucket", "mean"),
        )
        .sort_values(["regime", "variant_name", "alpha"])
        .reset_index(drop=True)
    )
    return grouped


def _aggregate_proxy_metrics(sample_df: pd.DataFrame) -> pd.DataFrame:
    sub = sample_df[sample_df["variant_name"] != "recipient_full"].copy()
    grouped = (
        sub.groupby(["regime", "variant_name", "alpha", "donor_source", "control_type"], as_index=False)
        .agg(
            num_samples=("recipient_id", "count"),
            official_accuracy=("official_correct", "mean"),
            official_delta_vs_full=("official_correct_delta_vs_full", "mean"),
            official_delta_vs_smid=("official_correct_delta_vs_smid", "mean"),
            edit_count_match=("edit_count_match", "mean"),
            edit_pair_f1=("edit_pair_f1", "mean"),
            formed_f1=("formed_f1", "mean"),
            broken_f1=("broken_f1", "mean"),
            center_atom_f1=("center_atom_f1", "mean"),
            donor_style_l1=("donor_style_l1", "mean"),
            edit_pair_f1_delta_vs_full=("edit_pair_f1_delta_vs_full", "mean"),
            formed_f1_delta_vs_full=("formed_f1_delta_vs_full", "mean"),
            broken_f1_delta_vs_full=("broken_f1_delta_vs_full", "mean"),
            center_atom_f1_delta_vs_full=("center_atom_f1_delta_vs_full", "mean"),
            donor_style_l1_delta_vs_full=("donor_style_l1_delta_vs_full", "mean"),
            donor_style_l1_delta_vs_smid=("donor_style_l1_delta_vs_smid", "mean"),
        )
        .sort_values(["regime", "variant_name", "alpha"])
        .reset_index(drop=True)
    )
    return grouped


def _recipient_group_rows(df: pd.DataFrame) -> pd.DataFrame:
    rows: List[pd.DataFrame] = []
    defs = [
        ("all", "all", df),
        ("reaction_class", "3", df[df["recipient_reaction_class"] == 3].copy()),
        ("reaction_class", "6", df[df["recipient_reaction_class"] == 6].copy()),
        ("bond_edit_count_bucket", "3+", df[df["recipient_bucket"].astype(str) == "3+"].copy()),
        ("pair_relation", "same_class", df[df["same_reaction_class"] == 1].copy()),
        ("pair_relation", "different_class", df[df["same_reaction_class"] == 0].copy()),
        ("pair_relation", "same_bucket", df[df["same_bucket"] == 1].copy()),
        ("pair_relation", "different_bucket", df[df["same_bucket"] == 0].copy()),
    ]
    for group_type, group_value, sub in defs:
        if sub.empty:
            continue
        agg = (
            sub.groupby(["regime", "variant_name", "alpha"], as_index=False)
            .agg(
                num_samples=("recipient_id", "count"),
                official_accuracy=("official_correct", "mean"),
                official_delta_vs_full=("official_correct_delta_vs_full", "mean"),
                edit_pair_f1=("edit_pair_f1", "mean"),
                edit_pair_f1_delta_vs_full=("edit_pair_f1_delta_vs_full", "mean"),
                formed_f1_delta_vs_full=("formed_f1_delta_vs_full", "mean"),
                broken_f1_delta_vs_full=("broken_f1_delta_vs_full", "mean"),
                center_atom_f1_delta_vs_full=("center_atom_f1_delta_vs_full", "mean"),
                donor_style_l1_delta_vs_full=("donor_style_l1_delta_vs_full", "mean"),
            )
        )
        agg["group_type"] = group_type
        agg["group_value"] = group_value
        rows.append(agg)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _pair_summary_csv(pair_df: pd.DataFrame) -> pd.DataFrame:
    return (
        pair_df.groupby("regime", as_index=False)
        .agg(
            num_pairs=("recipient_id", "count"),
            num_recipients=("recipient_id", "nunique"),
            same_class_rate=("same_reaction_class", "mean"),
            same_bucket_rate=("same_bucket", "mean"),
            mean_s0_cosine=("s0_cosine", "mean"),
            mean_delta_perp_cosine=("delta_perp_cosine", "mean"),
        )
        .sort_values("regime")
        .reset_index(drop=True)
    )


def _main_summary(metrics_df: pd.DataFrame, proxy_df: pd.DataFrame) -> str:
    focus = metrics_df[metrics_df["variant_name"].isin(["full_transplant", "residual_interp"])].copy()
    focus = focus.sort_values(["official_delta_vs_smid", "official_accuracy"], ascending=[False, False])
    best = focus.iloc[0]
    neg = focus[(focus["regime"] == "random_mismatched_class") & (focus["variant_name"] == "full_transplant") & (focus["alpha"] == 1.0)].iloc[0]
    return "\n".join(
        [
            "# Transplant Steering Summary",
            "",
            f"- 最强主设置是 `{best['regime']} / {best['variant_name']} / alpha={best['alpha']:.2f}`，official retro accuracy=`{best['official_accuracy']:.4f}`，相对 `Smid` 的平均变化 `{best['official_delta_vs_smid']:.4f}`。",
            f"- 负对照 `random_mismatched_class / full_transplant / alpha=1.00` 的 official accuracy=`{neg['official_accuracy']:.4f}`，相对 `Smid` 的变化 `{neg['official_delta_vs_smid']:.4f}`。",
            "- 若 transplant 相比 `Smid` 能稳定提升 local proxy，但 exact-match 只弱提升或接近持平，这仍然说明 donor residual 在 nudging refinement，而不要求它直接恢复完整正确答案。",
        ]
    ) + "\n"


def _grouped_summary(grouped_df: pd.DataFrame) -> str:
    if grouped_df.empty:
        return "# Transplant Grouped Summary\n\nNo grouped rows.\n"
    rows = []
    for group_type, group_value in [("reaction_class", "3"), ("reaction_class", "6"), ("bond_edit_count_bucket", "3+"), ("pair_relation", "same_class"), ("pair_relation", "different_class")]:
        sub = grouped_df[(grouped_df["group_type"] == group_type) & (grouped_df["group_value"] == group_value) & (grouped_df["variant_name"] == "residual_interp") & (grouped_df["alpha"] == 1.0)].copy()
        if sub.empty:
            continue
        best = sub.sort_values("edit_pair_f1_delta_vs_full", ascending=False).iloc[0]
        rows.append(
            [
                f"{group_type}={group_value}",
                best["regime"],
                f"{best['official_delta_vs_full']:.4f}",
                f"{best['edit_pair_f1_delta_vs_full']:.4f}",
                f"{best['center_atom_f1_delta_vs_full']:.4f}",
                f"{best['donor_style_l1_delta_vs_full']:.4f}",
            ]
        )
    return "\n".join(
        [
            "# Transplant Grouped Summary",
            "",
            markdown_table(
                ["Group", "Best Regime", "Official Δ vs Full", "Edit-Pair Δ vs Full", "Center Δ vs Full", "Donor-Style L1 Δ vs Full"],
                rows,
            ),
        ]
    ) + "\n"


def _controls_summary(ctrl_df: pd.DataFrame) -> str:
    rows = [
        [
            row["regime"],
            row["variant_name"],
            f"{row['official_accuracy']:.4f}",
            f"{row['official_delta_vs_full']:.4f}",
            f"{row['edit_pair_f1_delta_vs_full']:.4f}",
            f"{row['donor_style_l1_delta_vs_full']:.4f}",
        ]
        for _, row in ctrl_df.sort_values(["regime", "variant_name", "alpha"]).iterrows()
    ]
    return "\n".join(
        [
            "# Transplant Controls Summary",
            "",
            markdown_table(["Regime", "Variant", "Official", "Official Δ vs Full", "Edit-Pair Δ vs Full", "Donor-Style L1 Δ vs Full"], rows),
        ]
    ) + "\n"


def _final_note(metrics_df: pd.DataFrame, proxy_df: pd.DataFrame, grouped_df: pd.DataFrame, ctrl_df: pd.DataFrame) -> str:
    same_class = grouped_df[
        (grouped_df["group_type"] == "pair_relation")
        & (grouped_df["group_value"] == "same_class")
        & (grouped_df["variant_name"] == "residual_interp")
        & (grouped_df["alpha"] == 1.0)
    ].copy()
    diff_class = grouped_df[
        (grouped_df["group_type"] == "pair_relation")
        & (grouped_df["group_value"] == "different_class")
        & (grouped_df["variant_name"] == "residual_interp")
        & (grouped_df["alpha"] == 1.0)
    ].copy()
    best_same = same_class.sort_values("edit_pair_f1_delta_vs_full", ascending=False).iloc[0] if not same_class.empty else None
    best_diff = diff_class.sort_values("edit_pair_f1_delta_vs_full", ascending=False).iloc[0] if not diff_class.empty else None
    control = ctrl_df[(ctrl_df["variant_name"] == "control_random_same_norm") & (ctrl_df["alpha"] == 1.0)].iloc[0] if not ctrl_df.empty else None
    lines = ["# Residual Transplant Final Note", ""]
    if best_same is not None:
        lines.append(
            f"- 在 same-class 配对里，最干净的 donor transplant 是 `{best_same['regime']} / residual_interp / alpha=1.0`，`edit_pair_f1 Δ vs full={best_same['edit_pair_f1_delta_vs_full']:.4f}`，`center_atom_f1 Δ vs full={best_same['center_atom_f1_delta_vs_full']:.4f}`。"
        )
    if best_diff is not None:
        lines.append(
            f"- different-class 配对下，同样指标最好也只有 `{best_diff['edit_pair_f1_delta_vs_full']:.4f}`，明显弱于 same-class regime 时，更支持 donor residual 不是任意噪声扰动。"
        )
    if control is not None:
        lines.append(
            f"- `random_same_norm` control 的 `edit_pair_f1 Δ vs full={control['edit_pair_f1_delta_vs_full']:.4f}`，说明 donor residual 若有 coherent effect，应强于纯同范数扰动。"
        )
    lines.append(
        "- 当前最干净的解释是：`Δz_perp` 的跨样本 transplant 更像局部 refinement nudging，而不是稳定恢复新的完整反应程序。若 exact-match 变化有限，但 local proxy 和 donor-style summary 明显朝 donor 方向移动，这仍然支持它具有可移植的 refinement 成分。"
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    cache_dir = ensure_dir(out_dir / "cache")
    device = torch.device(args.device)

    model, _ = load_model(args.checkpoint, device)
    test_ds = load_h5_dataset("test", args.h5_root)
    bank = _collect_retro_test_bank(
        model,
        test_ds,
        device=device,
        batch_size=int(args.bank_batch_size),
        cache_path=cache_dir / "retro_test_bank.pt",
    )
    recipient_ids = _select_recipient_subset(
        bank,
        seed=int(args.seed),
        global_n=int(args.global_n),
        class3_n=int(args.class3_n),
        class6_n=int(args.class6_n),
        bucket3_n=int(args.bucket3_n),
    )
    pair_df = _build_pair_map(bank, recipient_ids, seed=int(args.seed))
    _pair_summary_csv(pair_df).to_csv(out_dir / "transplant_pair_summary.csv", index=False)
    _write_text(out_dir / "transplant_pair_summary.md", _pair_summary_markdown(pair_df, recipient_ids))

    sample_df = _collect_sample_rows(
        model,
        test_ds,
        recipient_ids=recipient_ids,
        pair_df=pair_df,
        bank=bank,
        device=device,
        batch_size=int(args.eval_batch_size),
        seed=int(args.seed),
    )
    sample_df = _attach_baseline_deltas(sample_df)
    sample_df.to_csv(cache_dir / "transplant_sample_rows.csv", index=False)

    metrics_df = _aggregate_main_metrics(sample_df)
    metrics_df.to_csv(out_dir / "transplant_steering_metrics.csv", index=False)
    proxy_df = _aggregate_proxy_metrics(sample_df)
    proxy_df.to_csv(out_dir / "transplant_structural_proxy_metrics.csv", index=False)
    _write_text(out_dir / "transplant_steering_summary.md", _main_summary(metrics_df, proxy_df))

    grouped_df = _recipient_group_rows(sample_df[sample_df["variant_name"] != "recipient_smid"].copy())
    grouped_df.to_csv(out_dir / "transplant_grouped_metrics.csv", index=False)
    _write_text(out_dir / "transplant_grouped_summary.md", _grouped_summary(grouped_df))

    controls_df = proxy_df[
        proxy_df["variant_name"].isin(["full_transplant", "control_donor_parallel", "control_random_same_norm", "residual_interp"])
        & ((proxy_df["regime"] == "random_mismatched_class") | (proxy_df["control_type"] == "control"))
        & (proxy_df["alpha"] == 1.0)
    ].copy()
    controls_df.to_csv(out_dir / "transplant_controls.csv", index=False)
    _write_text(out_dir / "transplant_controls_summary.md", _controls_summary(controls_df))

    _write_text(out_dir / "residual_transplant_final_note.md", _final_note(metrics_df, proxy_df, grouped_df, controls_df))
    json_dump(
        {
            "num_recipients": len(recipient_ids),
            "num_pair_rows": int(pair_df.shape[0]),
            "alphas": ALPHAS,
            "pair_regimes": REGIME_ORDER,
        },
        out_dir / "transplant_summary.json",
    )


if __name__ == "__main__":
    main()
