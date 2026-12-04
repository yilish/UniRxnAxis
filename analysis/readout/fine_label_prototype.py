from __future__ import annotations

import argparse
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from torch.utils.data import DataLoader, Dataset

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
from analysis.readout.lowrank_and_amplitude import (  # noqa: E402
    _fit_target_pca_subspace,
    _subspace_projection,
)
from analysis.readout.selective_ablation import (  # noqa: E402
    _decode_endpoint_state,
    _evaluate_correctness_batch,
    _extract_direction_state,
    _masked_pool,
    _move_batch_to_device,
    _write_markdown,
)


RDLogger.DisableLog("rdApp.*")

FINE_TSV = ROOT / "data" / "schneider50k_fine_level.tsv"
OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_fine_label_prototype"


@dataclass
class VariantSpec:
    variant_name: str
    granularity: str
    prototype_kind: str | None
    note: str


@dataclass
class BlendSpec:
    variant_name: str
    alpha: float


class IndexedDataset(Dataset):
    def __init__(self, base_dataset, sample_ids: List[int]) -> None:
        self.base_dataset = base_dataset
        self.sample_ids = [int(x) for x in sample_ids]

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample_id = int(self.sample_ids[idx])
        item = dict(self.base_dataset[sample_id])
        item["sample_id"] = sample_id
        return item


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-label prototype analysis on matched probe subset.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--fine-tsv", type=Path, default=FINE_TSV)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--fine-cutoff", type=int, default=8)
    parser.add_argument("--subspace-rank", type=int, default=2)
    return parser.parse_args()


def _acc(num: int, den: int) -> float:
    return float(num / den) if int(den) > 0 else float("nan")


def _normalize_rows(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _canon_unmapped_smiles(smi: str) -> str:
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        return str(smi)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True)


def _canon_reaction_pair(value: str, *, mode: str) -> str | None:
    try:
        if mode == "rxn":
            left, right = str(value).split(">>")
        elif mode == "original_rxn":
            parts = str(value).split(">")
            if len(parts) != 3:
                return None
            left, right = parts[0], parts[2]
        else:
            raise ValueError(f"Unsupported mode={mode!r}")
    except ValueError:
        return None

    def _canon_side(side: str) -> str:
        if not side:
            return ""
        return ".".join(sorted(_canon_unmapped_smiles(part) for part in side.split(".")))

    return _canon_side(left) + ">>" + _canon_side(right)


def _build_fine_lookup(fine_df: pd.DataFrame) -> tuple[Dict[str, Dict[str, Any]], pd.DataFrame]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for _, row in fine_df.iterrows():
        key = _canon_reaction_pair(str(row["original_rxn"]), mode="original_rxn")
        if key is None:
            continue
        grouped[key].append(
            {
                "fine_label": str(row["rxn_class"]),
                "split": str(row["split"]),
                "source": str(row["source"]),
            }
        )

    lookup: Dict[str, Dict[str, Any]] = {}
    rows: List[Dict[str, Any]] = []
    for key, entries in grouped.items():
        fine_counts = Counter(entry["fine_label"] for entry in entries)
        split_counts = Counter(entry["split"] for entry in entries)
        best_label = sorted(fine_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        best_split = sorted(split_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        ambiguous = int(len(fine_counts) > 1)
        lookup[key] = {
            "fine_label": best_label,
            "major_class": int(best_label.split(".")[0]),
            "tsv_majority_split": best_split,
            "num_tsv_rows": int(len(entries)),
            "num_distinct_fine_labels": int(len(fine_counts)),
            "ambiguous": ambiguous,
        }
        rows.append(
            {
                "canonical_key": key,
                "majority_fine_label": best_label,
                "majority_split": best_split,
                "num_tsv_rows": int(len(entries)),
                "num_distinct_fine_labels": int(len(fine_counts)),
                "ambiguous": ambiguous,
            }
        )
    return lookup, pd.DataFrame(rows)


def _align_current_h5(
    *,
    h5_root: Path,
    lookup: Dict[str, Dict[str, Any]],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for split in ("train", "val", "test"):
        dataset = load_h5_dataset(split, h5_root)
        for sample_id in range(len(dataset)):
            item = dataset[sample_id]
            rxn_smiles = str(item["rxn_smiles"])
            key = _canon_reaction_pair(rxn_smiles, mode="rxn")
            payload = lookup.get(key)
            rows.append(
                {
                    "split": split,
                    "sample_id": int(sample_id),
                    "coarse_class": int(item["rxn_type"]),
                    "canonical_key": key,
                    "matched": payload is not None,
                    "fine_label": None if payload is None else payload["fine_label"],
                    "fine_major_class": None if payload is None else int(payload["major_class"]),
                    "tsv_majority_split": None if payload is None else payload["tsv_majority_split"],
                    "alignment_ambiguous": None if payload is None else int(payload["ambiguous"]),
                }
            )
    return pd.DataFrame(rows)


def _build_counts_table(
    fine_df: pd.DataFrame,
    aligned_df: pd.DataFrame,
    *,
    fine_cutoff: int,
) -> pd.DataFrame:
    matched = aligned_df[aligned_df["matched"]].copy()
    raw_counts = fine_df["rxn_class"].astype(str).value_counts()
    split_counts = (
        matched.groupby(["split", "fine_label"]).size().unstack(fill_value=0)
        if not matched.empty
        else pd.DataFrame()
    )
    labels = sorted(set(raw_counts.index) | set(matched["fine_label"].dropna().astype(str).unique().tolist()))
    rows: List[Dict[str, Any]] = []
    matched_total = matched["fine_label"].astype(str).value_counts()
    for label in labels:
        rows.append(
            {
                "fine_label": label,
                "major_class": int(label.split(".")[0]),
                "tsv_total_count": int(raw_counts.get(label, 0)),
                "matched_total_count": int(matched_total.get(label, 0)),
                "matched_train_count": int(split_counts.loc["train", label]) if "train" in split_counts.index and label in split_counts.columns else 0,
                "matched_val_count": int(split_counts.loc["val", label]) if "val" in split_counts.index and label in split_counts.columns else 0,
                "matched_test_count": int(split_counts.loc["test", label]) if "test" in split_counts.index and label in split_counts.columns else 0,
                "kept_cutoff": bool(int(matched_total.get(label, 0)) >= int(fine_cutoff)),
            }
        )
    return pd.DataFrame(rows).sort_values(["kept_cutoff", "matched_total_count", "fine_label"], ascending=[False, False, True]).reset_index(drop=True)


def _collect_bank(
    model: torch.nn.Module,
    *,
    h5_root: Path,
    matched_df: pd.DataFrame,
    device: torch.device,
    batch_size: int,
) -> Dict[str, Any]:
    aligned = matched_df[matched_df["matched"]].copy().sort_values(["split", "sample_id"]).reset_index(drop=True)
    by_split = {split: aligned[aligned["split"] == split].copy() for split in aligned["split"].unique()}

    meta_rows: List[Dict[str, Any]] = []
    s0_parts: List[torch.Tensor] = []
    delta_pool_parts: List[torch.Tensor] = []
    delta_seq_parts: List[torch.Tensor] = []
    flow_mask_parts: List[torch.Tensor] = []

    for split, split_df in by_split.items():
        dataset = load_h5_dataset(split, h5_root)
        indexed_dataset = IndexedDataset(dataset, split_df["sample_id"].astype(int).tolist())
        loader = DataLoader(indexed_dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
        split_lookup = {
            int(row["sample_id"]): row
            for _, row in split_df.iterrows()
        }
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
            state = _extract_direction_state(model, batch, direction="retro")
            sample_ids = batch_cpu["sample_id"].numpy().astype(int).tolist()
            pooled_s0 = _masked_pool(state["s0_bld"], state["flow_mask_bld"]).detach().cpu().float()
            pooled_delta = _masked_pool(state["delta_perp_bld"], state["flow_mask_bld"]).detach().cpu().float()

            for sample_id in sample_ids:
                row = split_lookup[int(sample_id)]
                meta_rows.append(
                    {
                        "global_id": f"{split}:{int(sample_id)}",
                        "split": split,
                        "sample_id": int(sample_id),
                        "coarse_class": int(row["coarse_class"]),
                        "fine_label": str(row["fine_label"]),
                        "fine_major_class": int(row["fine_major_class"]),
                    }
                )

            s0_parts.append(pooled_s0)
            delta_pool_parts.append(pooled_delta)
            delta_seq_parts.append(state["delta_perp_bld"].detach().cpu().float())
            flow_mask_parts.append(state["flow_mask_bld"].detach().cpu().float())

    return {
        "meta": pd.DataFrame(meta_rows),
        "s0_pooled": torch.cat(s0_parts, dim=0),
        "delta_perp_pooled": torch.cat(delta_pool_parts, dim=0),
        "delta_perp_seq": torch.cat(delta_seq_parts, dim=0),
        "flow_mask": torch.cat(flow_mask_parts, dim=0),
    }


def _fit_mean_prototypes(
    seq: torch.Tensor,
    flow_mask: torch.Tensor,
    labels: List[Any],
) -> Dict[Any, torch.Tensor]:
    grouped: Dict[Any, List[int]] = defaultdict(list)
    for idx, label in enumerate(labels):
        grouped[label].append(int(idx))
    out: Dict[Any, torch.Tensor] = {}
    for label, idx in grouped.items():
        idx_t = torch.as_tensor(idx, dtype=torch.long)
        seq_sub = seq[idx_t]
        mask_sub = flow_mask[idx_t]
        denom = mask_sub.sum(dim=0).clamp_min(1.0)
        out[label] = (seq_sub * mask_sub).sum(dim=0) / denom
    return out


def _fit_subspace_bases(
    feature_df: pd.DataFrame,
    *,
    label_col: str,
    rank: int,
) -> Dict[Any, np.ndarray]:
    features = np.stack(feature_df["feature"].to_numpy())
    labels = feature_df[label_col].tolist()
    bases: Dict[Any, np.ndarray] = {}
    for target_value in sorted(pd.unique(feature_df[label_col]).tolist(), key=str):
        bases[target_value] = _fit_target_pca_subspace(
            features,
            labels,
            target_value=target_value,
            rank=int(rank),
        )
    return bases


def _variant_specs() -> List[VariantSpec]:
    return [
        VariantSpec("full", "baseline", None, "S1 = S0 + parallel + original residual"),
        VariantSpec("residual_only", "baseline", None, "S0 + original residual"),
        VariantSpec("parallel_only", "baseline", None, "S0 + parallel"),
        VariantSpec("no_update", "baseline", None, "S0 only"),
        VariantSpec("fine_mean_prototype", "fine", "mean", "Full-bank fine-label mean prototype"),
        VariantSpec("fine_nn_prototype", "fine", "nn", "Full-bank fine-label NN prototype by pooled S0 cosine, self excluded"),
        VariantSpec("fine_subspace_projection", "fine", "subspace", "Full-bank fine-label subspace projection"),
        VariantSpec("coarse_mean_prototype", "coarse", "mean", "Matched-subset coarse-class mean prototype"),
        VariantSpec("coarse_nn_prototype", "coarse", "nn", "Matched-subset coarse-class NN prototype by pooled S0 cosine, self excluded"),
        VariantSpec("coarse_subspace_projection", "coarse", "subspace", "Matched-subset coarse-class subspace projection"),
    ]


def _gather_mean(
    *,
    labels: List[Any],
    prototypes: Dict[Any, torch.Tensor],
    flow_mask_bld: torch.Tensor,
) -> torch.Tensor:
    rows = [prototypes[label].detach().cpu() for label in labels]
    proto = torch.stack(rows, dim=0).to(device=flow_mask_bld.device, dtype=flow_mask_bld.dtype)
    return proto * flow_mask_bld


def _gather_nn(
    *,
    labels: List[Any],
    query_ids: List[str],
    query_pooled_s0: torch.Tensor,
    bank_meta: pd.DataFrame,
    bank_s0_norm: torch.Tensor,
    bank_seq: torch.Tensor,
    label_col: str,
    flow_mask_bld: torch.Tensor,
) -> torch.Tensor:
    outputs = torch.zeros(
        flow_mask_bld.shape[0],
        flow_mask_bld.shape[1],
        bank_seq.shape[-1],
        device=flow_mask_bld.device,
        dtype=flow_mask_bld.dtype,
    )
    query_norm = _normalize_rows(query_pooled_s0.detach().cpu().float())
    for row_idx, (label, query_id) in enumerate(zip(labels, query_ids)):
        candidate_idx = bank_meta.index[bank_meta[label_col] == label].to_numpy(dtype=np.int64)
        if candidate_idx.size == 0:
            raise RuntimeError(f"No NN candidates for label={label!r}")
        candidate_idx = np.asarray([idx for idx in candidate_idx if str(bank_meta.iloc[idx]["global_id"]) != str(query_id)], dtype=np.int64)
        if candidate_idx.size == 0:
            raise RuntimeError(f"Only self candidate remains for label={label!r}, query={query_id!r}")
        sims = (query_norm[row_idx : row_idx + 1] @ bank_s0_norm[candidate_idx].T).squeeze(0)
        best = int(candidate_idx[int(torch.argmax(sims).item())])
        outputs[row_idx] = bank_seq[best].to(device=outputs.device, dtype=outputs.dtype) * flow_mask_bld[row_idx]
    return outputs


def _gather_subspace(
    *,
    labels: List[Any],
    delta_perp_bld: torch.Tensor,
    flow_mask_bld: torch.Tensor,
    bases: Dict[Any, np.ndarray],
) -> torch.Tensor:
    out = torch.zeros_like(delta_perp_bld)
    for label in sorted(set(labels), key=str):
        idx = [i for i, x in enumerate(labels) if x == label]
        basis = torch.as_tensor(bases[label], device=delta_perp_bld.device, dtype=delta_perp_bld.dtype)
        out[idx] = _subspace_projection(delta_perp_bld[idx], flow_mask_bld[idx], basis)
    return out


def _compute_variant_residual(
    spec: VariantSpec,
    *,
    state: Dict[str, Any],
    query_ids: List[str],
    fine_labels: List[str],
    coarse_labels: List[int],
    bank_meta: pd.DataFrame,
    bank_s0_norm: torch.Tensor,
    bank_seq: torch.Tensor,
    fine_mean: Dict[str, torch.Tensor],
    coarse_mean: Dict[int, torch.Tensor],
    fine_basis: Dict[str, np.ndarray],
    coarse_basis: Dict[int, np.ndarray],
) -> torch.Tensor:
    flow_mask_bld = state["flow_mask_bld"]
    delta_perp_bld = state["delta_perp_bld"]
    query_pooled_s0 = _masked_pool(state["s0_bld"], state["flow_mask_bld"]).detach().cpu().float()

    if spec.variant_name == "full":
        return state["delta_parallel_bld"] + delta_perp_bld
    if spec.variant_name == "residual_only":
        return delta_perp_bld
    if spec.variant_name == "parallel_only":
        return torch.zeros_like(delta_perp_bld)
    if spec.variant_name == "no_update":
        return torch.zeros_like(delta_perp_bld)
    if spec.variant_name == "fine_mean_prototype":
        return _gather_mean(labels=fine_labels, prototypes=fine_mean, flow_mask_bld=flow_mask_bld)
    if spec.variant_name == "coarse_mean_prototype":
        return _gather_mean(labels=coarse_labels, prototypes=coarse_mean, flow_mask_bld=flow_mask_bld)
    if spec.variant_name == "fine_nn_prototype":
        return _gather_nn(
            labels=fine_labels,
            query_ids=query_ids,
            query_pooled_s0=query_pooled_s0,
            bank_meta=bank_meta,
            bank_s0_norm=bank_s0_norm,
            bank_seq=bank_seq,
            label_col="fine_label",
            flow_mask_bld=flow_mask_bld,
        )
    if spec.variant_name == "coarse_nn_prototype":
        return _gather_nn(
            labels=coarse_labels,
            query_ids=query_ids,
            query_pooled_s0=query_pooled_s0,
            bank_meta=bank_meta,
            bank_s0_norm=bank_s0_norm,
            bank_seq=bank_seq,
            label_col="coarse_class",
            flow_mask_bld=flow_mask_bld,
        )
    if spec.variant_name == "fine_subspace_projection":
        return _gather_subspace(
            labels=fine_labels,
            delta_perp_bld=delta_perp_bld,
            flow_mask_bld=flow_mask_bld,
            bases=fine_basis,
        )
    if spec.variant_name == "coarse_subspace_projection":
        return _gather_subspace(
            labels=coarse_labels,
            delta_perp_bld=delta_perp_bld,
            flow_mask_bld=flow_mask_bld,
            bases=coarse_basis,
        )
    raise ValueError(f"Unsupported variant={spec.variant_name!r}")


def _collect_sample_correctness(
    model: torch.nn.Module,
    *,
    h5_root: Path,
    eval_df: pd.DataFrame,
    bank_meta: pd.DataFrame,
    bank_s0_norm: torch.Tensor,
    bank_seq: torch.Tensor,
    fine_mean: Dict[str, torch.Tensor],
    coarse_mean: Dict[int, torch.Tensor],
    fine_basis: Dict[str, np.ndarray],
    coarse_basis: Dict[int, np.ndarray],
    device: torch.device,
    batch_size: int,
    variants: List[VariantSpec],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for split in sorted(eval_df["split"].unique()):
        split_df = eval_df[eval_df["split"] == split].copy().sort_values("sample_id").reset_index(drop=True)
        dataset = load_h5_dataset(split, h5_root)
        loader = DataLoader(
            IndexedDataset(dataset, split_df["sample_id"].astype(int).tolist()),
            batch_size=int(batch_size),
            shuffle=False,
            num_workers=0,
        )
        split_lookup = {
            int(row["sample_id"]): row
            for _, row in split_df.iterrows()
        }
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
            state = _extract_direction_state(model, batch, direction="retro")
            sample_ids = batch_cpu["sample_id"].numpy().astype(int).tolist()
            query_rows = [split_lookup[sample_id] for sample_id in sample_ids]
            query_ids = [str(row["global_id"]) for row in query_rows]
            fine_labels = [str(row["fine_label"]) for row in query_rows]
            coarse_labels = [int(row["coarse_class"]) for row in query_rows]

            for spec in variants:
                if spec.variant_name == "full":
                    endpoint = state["s1_bld"]
                elif spec.variant_name == "residual_only":
                    endpoint = state["s0_bld"] + state["delta_perp_bld"]
                elif spec.variant_name == "parallel_only":
                    endpoint = state["s0_bld"] + state["delta_parallel_bld"]
                elif spec.variant_name == "no_update":
                    endpoint = state["s0_bld"]
                else:
                    residual_variant = _compute_variant_residual(
                        spec,
                        state=state,
                        query_ids=query_ids,
                        fine_labels=fine_labels,
                        coarse_labels=coarse_labels,
                        bank_meta=bank_meta,
                        bank_s0_norm=bank_s0_norm,
                        bank_seq=bank_seq,
                        fine_mean=fine_mean,
                        coarse_mean=coarse_mean,
                        fine_basis=fine_basis,
                        coarse_basis=coarse_basis,
                    )
                    endpoint = state["s0_bld"] + state["delta_parallel_bld"] + residual_variant

                sample_out = _decode_endpoint_state(state, endpoint)
                correct = _evaluate_correctness_batch(batch_cpu, sample_out, direction="retro")
                for j, row in enumerate(query_rows):
                    rows.append(
                        {
                            "variant": spec.variant_name,
                            "granularity": spec.granularity,
                            "prototype_kind": spec.prototype_kind,
                            "global_id": str(row["global_id"]),
                            "split": str(row["split"]),
                            "sample_id": int(row["sample_id"]),
                            "coarse_class": int(row["coarse_class"]),
                            "fine_label": str(row["fine_label"]),
                            "fine_major_class": int(row["fine_major_class"]),
                            "official_correct": int(correct[j]),
                        }
                    )
    return pd.DataFrame(rows)


def _summarize_variants(
    sample_df: pd.DataFrame,
    *,
    label_col: str,
    variants: Iterable[str],
) -> pd.DataFrame:
    full = sample_df[sample_df["variant"] == "full"].set_index("global_id")["official_correct"]
    residual = sample_df[sample_df["variant"] == "residual_only"].set_index("global_id")["official_correct"]

    rows: List[Dict[str, Any]] = []
    subset = sample_df[sample_df["variant"].isin(list(variants))].copy()
    for variant in sorted(subset["variant"].unique().tolist()):
        var_df = subset[subset["variant"] == variant].copy()
        overall = float(var_df["official_correct"].mean())
        rows.append(
            {
                "scope": "overall",
                "variant": variant,
                "label_col": label_col,
                "group_value": "__overall__",
                "overall_accuracy": overall,
                "target_accuracy": overall,
                "non_target_accuracy": float("nan"),
                "drop_vs_full": float(full.mean()) - overall,
                "drop_vs_residual_only": float(residual.mean()) - overall,
                "num_target": int(len(var_df)),
                "num_non_target": 0,
            }
        )
        labels = sorted(pd.unique(var_df[label_col]).tolist(), key=str)
        for label in labels:
            on = var_df[var_df[label_col] == label]
            off = var_df[var_df[label_col] != label]
            full_on = full[on["global_id"]].mean()
            residual_on = residual[on["global_id"]].mean()
            rows.append(
                {
                    "scope": "label",
                    "variant": variant,
                    "label_col": label_col,
                    "group_value": str(label),
                    "overall_accuracy": overall,
                    "target_accuracy": float(on["official_correct"].mean()),
                    "non_target_accuracy": float(off["official_correct"].mean()) if not off.empty else float("nan"),
                    "drop_vs_full": float(full.mean()) - overall,
                    "drop_vs_residual_only": float(residual.mean()) - overall,
                    "drop_vs_full_target": float(full_on) - float(on["official_correct"].mean()),
                    "drop_vs_residual_only_target": float(residual_on) - float(on["official_correct"].mean()),
                    "num_target": int(len(on)),
                    "num_non_target": int(len(off)),
                }
            )
    return pd.DataFrame(rows)


def _compare_coarse_vs_fine(
    sample_df: pd.DataFrame,
    *,
    coarse_label_col: str,
    fine_label_col: str,
) -> pd.DataFrame:
    full_mean = float(sample_df[sample_df["variant"] == "full"]["official_correct"].mean())
    residual_mean = float(sample_df[sample_df["variant"] == "residual_only"]["official_correct"].mean())

    coarse_to_variant = {
        "mean": "coarse_mean_prototype",
        "nn": "coarse_nn_prototype",
        "subspace": "coarse_subspace_projection",
    }
    fine_to_variant = {
        "mean": "fine_mean_prototype",
        "nn": "fine_nn_prototype",
        "subspace": "fine_subspace_projection",
    }
    rows: List[Dict[str, Any]] = []
    for prototype_kind in ("mean", "nn", "subspace"):
        for granularity, variant, label_col in [
            ("coarse", coarse_to_variant[prototype_kind], coarse_label_col),
            ("fine", fine_to_variant[prototype_kind], fine_label_col),
        ]:
            sub = sample_df[sample_df["variant"] == variant].copy()
            overall = float(sub["official_correct"].mean())
            macro_target = float(sub.groupby(label_col)["official_correct"].mean().mean())
            rows.append(
                {
                    "prototype_kind": prototype_kind,
                    "granularity": granularity,
                    "variant": variant,
                    "overall_accuracy": overall,
                    "macro_target_accuracy": macro_target,
                    "drop_vs_full": full_mean - overall,
                    "drop_vs_residual_only": residual_mean - overall,
                    "num_eval_samples": int(len(sub)),
                    "num_eval_groups": int(sub[label_col].nunique()),
                }
            )
    return pd.DataFrame(rows).sort_values(["prototype_kind", "granularity"]).reset_index(drop=True)


def _evaluate_blends(
    sample_df: pd.DataFrame,
    *,
    best_variants: List[str],
    alphas: List[float],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for variant_name in best_variants:
        base = sample_df[sample_df["variant"] == variant_name].set_index("global_id")
        full = sample_df[sample_df["variant"] == "full"].set_index("global_id")
        residual = sample_df[sample_df["variant"] == "residual_only"].set_index("global_id")
        for alpha in alphas:
            if float(alpha) == 0.0:
                correct = full["official_correct"]
            elif float(alpha) == 1.0:
                correct = base["official_correct"]
            else:
                # Approximate blend outcome through actual blended sweep handled elsewhere.
                # Placeholder path should not be used.
                raise RuntimeError("Interpolated blends must be computed from model rollout, not from cached correctness.")
            rows.append(
                {
                    "variant_name": variant_name,
                    "alpha": float(alpha),
                    "overall_accuracy": float(correct.mean()),
                    "macro_fine_label_accuracy": float(base.groupby("fine_label")["official_correct"].mean().mean()) if float(alpha) == 1.0 else float(full.groupby("fine_label")["official_correct"].mean().mean()),
                    "drop_vs_full": float(full["official_correct"].mean()) - float(correct.mean()),
                    "drop_vs_residual_only": float(residual["official_correct"].mean()) - float(correct.mean()),
                }
            )
    return pd.DataFrame(rows)


def _evaluate_actual_blends(
    model: torch.nn.Module,
    *,
    h5_root: Path,
    eval_df: pd.DataFrame,
    bank_meta: pd.DataFrame,
    bank_s0_norm: torch.Tensor,
    bank_seq: torch.Tensor,
    fine_mean: Dict[str, torch.Tensor],
    coarse_mean: Dict[int, torch.Tensor],
    fine_basis: Dict[str, np.ndarray],
    coarse_basis: Dict[int, np.ndarray],
    best_variants: List[str],
    device: torch.device,
    batch_size: int,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    variant_map = {spec.variant_name: spec for spec in _variant_specs()}

    for split in sorted(eval_df["split"].unique()):
        split_df = eval_df[eval_df["split"] == split].copy().sort_values("sample_id").reset_index(drop=True)
        dataset = load_h5_dataset(split, h5_root)
        loader = DataLoader(
            IndexedDataset(dataset, split_df["sample_id"].astype(int).tolist()),
            batch_size=int(batch_size),
            shuffle=False,
            num_workers=0,
        )
        split_lookup = {
            int(row["sample_id"]): row
            for _, row in split_df.iterrows()
        }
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
            state = _extract_direction_state(model, batch, direction="retro")
            sample_ids = batch_cpu["sample_id"].numpy().astype(int).tolist()
            query_rows = [split_lookup[sample_id] for sample_id in sample_ids]
            query_ids = [str(row["global_id"]) for row in query_rows]
            fine_labels = [str(row["fine_label"]) for row in query_rows]
            coarse_labels = [int(row["coarse_class"]) for row in query_rows]
            original = state["delta_perp_bld"]

            prototype_cache: Dict[str, torch.Tensor] = {}
            for variant_name in best_variants:
                prototype_cache[variant_name] = _compute_variant_residual(
                    variant_map[variant_name],
                    state=state,
                    query_ids=query_ids,
                    fine_labels=fine_labels,
                    coarse_labels=coarse_labels,
                    bank_meta=bank_meta,
                    bank_s0_norm=bank_s0_norm,
                    bank_seq=bank_seq,
                    fine_mean=fine_mean,
                    coarse_mean=coarse_mean,
                    fine_basis=fine_basis,
                    coarse_basis=coarse_basis,
                )

            for variant_name in best_variants:
                proto = prototype_cache[variant_name]
                for alpha in alphas:
                    blended = (1.0 - float(alpha)) * original + float(alpha) * proto
                    endpoint = state["s0_bld"] + state["delta_parallel_bld"] + blended
                    out = _decode_endpoint_state(state, endpoint)
                    correct = _evaluate_correctness_batch(batch_cpu, out, direction="retro")
                    for j, row in enumerate(query_rows):
                        rows.append(
                            {
                                "variant_name": variant_name,
                                "alpha": float(alpha),
                                "global_id": str(row["global_id"]),
                                "fine_label": str(row["fine_label"]),
                                "official_correct": int(correct[j]),
                            }
                        )
    if not rows:
        return pd.DataFrame()
    sample_blend_df = pd.DataFrame(rows)
    out_rows: List[Dict[str, Any]] = []
    for (variant_name, alpha), sub in sample_blend_df.groupby(["variant_name", "alpha"], as_index=False):
        out_rows.append(
            {
                "variant_name": variant_name,
                "alpha": float(alpha),
                "overall_accuracy": float(sub["official_correct"].mean()),
                "macro_fine_label_accuracy": float(sub.groupby("fine_label")["official_correct"].mean().mean()),
                "num_eval_samples": int(len(sub)),
                "num_eval_labels": int(sub["fine_label"].nunique()),
            }
        )
    return pd.DataFrame(out_rows).sort_values(["variant_name", "alpha"]).reset_index(drop=True)


def _plot_blends(blend_df: pd.DataFrame, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    for ax, metric in zip(axes, ("overall_accuracy", "macro_fine_label_accuracy")):
        for variant_name, sub in blend_df.groupby("variant_name"):
            sub = sub.sort_values("alpha")
            ax.plot(sub["alpha"], sub[metric], marker="o", label=variant_name)
        ax.set_title(metric)
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_xlabel("alpha")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _alignment_summary_markdown(
    alignment_df: pd.DataFrame,
    counts_df: pd.DataFrame,
    lookup_df: pd.DataFrame,
    *,
    fine_cutoff: int,
) -> str:
    total_rows = int(len(alignment_df))
    matched = alignment_df[alignment_df["matched"]].copy()
    split_rows = []
    for split in ("train", "val", "test"):
        sub = alignment_df[alignment_df["split"] == split]
        matched_sub = sub[sub["matched"]]
        split_rows.append([split, len(sub), len(matched_sub), f"{len(matched_sub) / max(1, len(sub)):.4f}"])
    kept = counts_df[counts_df["kept_cutoff"]].copy()
    top_rows = [
        [
            row["fine_label"],
            row["major_class"],
            row["matched_total_count"],
            row["matched_test_count"],
        ]
        for _, row in kept.head(20).iterrows()
    ]
    crosstab = pd.crosstab(matched["coarse_class"], matched["fine_major_class"])
    diagonal_hits = int(sum(int(crosstab.loc[idx, idx]) for idx in crosstab.index if idx in crosstab.columns))
    return "\n\n".join(
        [
            "# Fine Label Alignment Summary",
            "## Setup",
            "- 对齐键：`original_rxn` 与当前 H5 `rxn_smiles` 都先去 atom-map，再 canonicalize reactant/product，两侧都丢弃 reagent 段，仅保留 `reactants>>products`。",
            "- `schneider50k_fine_level.tsv` 只当作 probe label 源，不再追求 train/test 去泄露。",
            "- 当同一 canonical key 在 TSV 里对应多个 fine label 时，用多数投票取 majority fine label；这一步是启发式的。",
            "## Coverage",
            markdown_table(["split", "num_h5_rows", "num_matched", "matched_fraction"], split_rows),
            f"- 当前 H5 总行数：`{total_rows}`，matched 行数：`{len(matched)}`。",
            f"- TSV canonical key 数：`{len(lookup_df)}`；其中 ambiguous key 数：`{int(lookup_df['ambiguous'].sum())}`。",
            f"- coarse class 与 matched fine major class 的对角一致数：`{diagonal_hits}/{len(matched)}`。",
            f"- 采用的 fine-label cutoff：`matched_total_count >= {fine_cutoff}`。",
            f"- cutoff 后保留 fine labels：`{len(kept)}` 个；覆盖 matched 总样本 ` {int(kept['matched_total_count'].sum())}` 行，覆盖 matched test ` {int(kept['matched_test_count'].sum())}` 行。",
            "## Kept fine labels",
            markdown_table(["fine_label", "major_class", "matched_total", "matched_test"], top_rows),
        ]
    )


def _replacement_summary_markdown(
    fine_metrics: pd.DataFrame,
    coarse_metrics: pd.DataFrame,
) -> str:
    overall_fine = fine_metrics[fine_metrics["scope"] == "overall"].copy().sort_values("overall_accuracy", ascending=False)
    key_rows = [
        [row["variant"], f"{row['overall_accuracy']:.4f}", f"{row['drop_vs_full']:.4f}", f"{row['drop_vs_residual_only']:.4f}"]
        for _, row in overall_fine.iterrows()
    ]
    fine_label_rows = fine_metrics[(fine_metrics["scope"] == "label") & (fine_metrics["variant"].isin(["fine_mean_prototype", "fine_nn_prototype", "fine_subspace_projection"]))].copy()
    avg_target = (
        fine_label_rows.groupby("variant", as_index=False)
        .agg(
            macro_target_accuracy=("target_accuracy", "mean"),
            mean_drop_vs_full_target=("drop_vs_full_target", "mean"),
            mean_drop_vs_residual_target=("drop_vs_residual_only_target", "mean"),
        )
        .sort_values("macro_target_accuracy", ascending=False)
    )
    target_rows = [
        [
            row["variant"],
            f"{row['macro_target_accuracy']:.4f}",
            f"{row['mean_drop_vs_full_target']:.4f}",
            f"{row['mean_drop_vs_residual_target']:.4f}",
        ]
        for _, row in avg_target.iterrows()
    ]
    return "\n\n".join(
        [
            "# Fine Prototype Replacement Summary",
            "## Overall rows",
            markdown_table(["variant", "overall_accuracy", "drop_vs_full", "drop_vs_residual_only"], key_rows),
            "## Fine-label macro target summary",
            markdown_table(["variant", "macro_target_accuracy", "mean_drop_vs_full_target", "mean_drop_vs_residual_target"], target_rows),
            "## Interpretation",
            "- 这些结果只在 matched probe subset 上成立，不应外推为全 USPTO-50K。",
            "- 如果 `fine_subspace_projection` 明显高于 `fine_mean_prototype` / `fine_nn_prototype`，说明 finer reaction-family label 更适合保留原 residual 的投影，而不适合直接模板替换。",
        ]
    )


def _blend_summary_markdown(blend_df: pd.DataFrame) -> str:
    rows = [
        [
            row["variant_name"],
            f"{row['alpha']:.2f}",
            f"{row['overall_accuracy']:.4f}",
            f"{row['macro_fine_label_accuracy']:.4f}",
        ]
        for _, row in blend_df.iterrows()
    ]
    return "\n\n".join(
        [
            "# Fine Prototype Blend Summary",
            markdown_table(["variant_name", "alpha", "overall_accuracy", "macro_fine_label_accuracy"], rows),
            "更有信息量的问题不是 fine prototype 是否完全无效，而是 `alpha` 提高时性能是否迅速偏离 `full`。若很快下滑，则说明 steering residual 仍比 fine-label family 更细。",
        ]
    )


def _coarse_vs_fine_summary_markdown(comp_df: pd.DataFrame) -> str:
    rows = [
        [
            row["prototype_kind"],
            row["granularity"],
            f"{row['overall_accuracy']:.4f}",
            f"{row['macro_target_accuracy']:.4f}",
            f"{row['drop_vs_full']:.4f}",
            f"{row['drop_vs_residual_only']:.4f}",
        ]
        for _, row in comp_df.iterrows()
    ]
    return "\n\n".join(
        [
            "# Coarse vs Fine Prototype Summary",
            markdown_table(
                ["prototype_kind", "granularity", "overall_accuracy", "macro_target_accuracy", "drop_vs_full", "drop_vs_residual_only"],
                rows,
            ),
            "若 fine 版本稳定优于 coarse 版本，说明 coarse reaction_class 的确过粗；若 improvement 仍有限，则更支持 steering residual 比当前 fine-level reaction-family label 还要更细。",
        ]
    )


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    cache_dir = ensure_dir(out_dir / "cache")
    device = torch.device(args.device)

    fine_df = pd.read_csv(args.fine_tsv, sep="\t")
    lookup, lookup_df = _build_fine_lookup(fine_df)
    aligned_df = _align_current_h5(h5_root=args.h5_root, lookup=lookup)
    counts_df = _build_counts_table(fine_df, aligned_df, fine_cutoff=int(args.fine_cutoff))
    counts_df.to_csv(out_dir / "fine_label_counts.csv", index=False)

    aligned_df.to_csv(out_dir / "alignment_rows.csv", index=False)
    alignment_md = _alignment_summary_markdown(aligned_df, counts_df, lookup_df, fine_cutoff=int(args.fine_cutoff))
    _write_markdown(out_dir / "fine_label_alignment_summary.md", alignment_md)

    kept_labels = set(counts_df[counts_df["kept_cutoff"]]["fine_label"].astype(str).tolist())
    matched_kept = aligned_df[aligned_df["matched"] & aligned_df["fine_label"].astype(str).isin(kept_labels)].copy().reset_index(drop=True)
    matched_kept["global_id"] = matched_kept.apply(lambda row: f"{row['split']}:{int(row['sample_id'])}", axis=1)

    model, _ = load_model(args.checkpoint, device)
    bank = _collect_bank(
        model,
        h5_root=args.h5_root,
        matched_df=matched_kept,
        device=device,
        batch_size=int(args.batch_size),
    )
    bank_meta = bank["meta"].copy().reset_index(drop=True)
    bank_meta["bank_index"] = np.arange(len(bank_meta), dtype=np.int64)
    bank_s0_norm = _normalize_rows(bank["s0_pooled"].float())
    bank_seq = bank["delta_perp_seq"].float()

    feature_df = bank_meta.copy()
    feature_df["feature"] = list(bank["delta_perp_pooled"].numpy().astype(np.float32))
    fine_mean = _fit_mean_prototypes(bank_seq, bank["flow_mask"].float(), bank_meta["fine_label"].astype(str).tolist())
    coarse_mean = _fit_mean_prototypes(bank_seq, bank["flow_mask"].float(), bank_meta["coarse_class"].astype(int).tolist())
    fine_basis = _fit_subspace_bases(feature_df, label_col="fine_label", rank=int(args.subspace_rank))
    coarse_basis = _fit_subspace_bases(feature_df, label_col="coarse_class", rank=int(args.subspace_rank))

    eval_df = bank_meta[bank_meta["split"] == "test"].copy().reset_index(drop=True)
    variants = _variant_specs()
    sample_df = _collect_sample_correctness(
        model,
        h5_root=args.h5_root,
        eval_df=eval_df,
        bank_meta=bank_meta,
        bank_s0_norm=bank_s0_norm,
        bank_seq=bank_seq,
        fine_mean=fine_mean,
        coarse_mean=coarse_mean,
        fine_basis=fine_basis,
        coarse_basis=coarse_basis,
        device=device,
        batch_size=int(args.batch_size),
        variants=variants,
    )
    sample_df.to_csv(out_dir / "sample_level_correctness.csv", index=False)

    fine_variants = ["full", "residual_only", "parallel_only", "no_update", "fine_mean_prototype", "fine_nn_prototype", "fine_subspace_projection"]
    coarse_variants = ["full", "residual_only", "parallel_only", "no_update", "coarse_mean_prototype", "coarse_nn_prototype", "coarse_subspace_projection"]
    fine_metrics = _summarize_variants(sample_df, label_col="fine_label", variants=fine_variants)
    coarse_metrics = _summarize_variants(sample_df, label_col="coarse_class", variants=coarse_variants)
    fine_metrics.to_csv(out_dir / "fine_prototype_replacement_metrics.csv", index=False)

    best_fine_overall = (
        fine_metrics[(fine_metrics["scope"] == "overall") & (fine_metrics["variant"].str.startswith("fine_"))]
        .sort_values("overall_accuracy", ascending=False)
        .head(2)
    )
    best_variants = best_fine_overall["variant"].tolist()
    blend_df = _evaluate_actual_blends(
        model,
        h5_root=args.h5_root,
        eval_df=eval_df,
        bank_meta=bank_meta,
        bank_s0_norm=bank_s0_norm,
        bank_seq=bank_seq,
        fine_mean=fine_mean,
        coarse_mean=coarse_mean,
        fine_basis=fine_basis,
        coarse_basis=coarse_basis,
        best_variants=best_variants,
        device=device,
        batch_size=int(args.batch_size),
    )
    fine_overall = fine_metrics[fine_metrics["scope"] == "overall"].set_index("variant")["overall_accuracy"]
    residual_overall = float(fine_overall["residual_only"])
    full_overall = float(fine_overall["full"])
    blend_df["drop_vs_full"] = full_overall - blend_df["overall_accuracy"]
    blend_df["drop_vs_residual_only"] = residual_overall - blend_df["overall_accuracy"]
    blend_df.to_csv(out_dir / "fine_prototype_blend_metrics.csv", index=False)

    comp_df = _compare_coarse_vs_fine(sample_df, coarse_label_col="coarse_class", fine_label_col="fine_label")
    comp_df.to_csv(out_dir / "coarse_vs_fine_prototype_comparison.csv", index=False)

    _write_markdown(out_dir / "fine_prototype_replacement_summary.md", _replacement_summary_markdown(fine_metrics, coarse_metrics))
    _write_markdown(out_dir / "fine_prototype_blend_summary.md", _blend_summary_markdown(blend_df))
    _write_markdown(out_dir / "coarse_vs_fine_summary.md", _coarse_vs_fine_summary_markdown(comp_df))

    try:
        _plot_blends(blend_df, out_dir / "fine_prototype_blend_plot.png")
    except Exception as exc:  # pragma: no cover - plotting is best-effort
        (out_dir / "plot_warning.txt").write_text(
            f"Blend plot skipped due to error: {exc}\n",
            encoding="utf-8",
        )

    json_dump(
        {
            "fine_cutoff": int(args.fine_cutoff),
            "subspace_rank": int(args.subspace_rank),
            "num_matched_total": int(aligned_df["matched"].sum()),
            "num_matched_kept_total": int(len(matched_kept)),
            "num_eval_rows": int(len(eval_df)),
            "best_fine_variants_for_blend": best_variants,
        },
        out_dir / "fine_label_prototype_summary.json",
    )


if __name__ == "__main__":
    main()
