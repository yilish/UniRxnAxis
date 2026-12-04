from __future__ import annotations

import argparse
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_H5_ROOT,
    DEFAULT_OUTPUT_ROOT,
    _decode_with_mask,
    _direction_keys,
    _smiles_frag_set,
    _split_reaction_smiles,
    compare_reaction_prediction,
    derive_bond_edit_labels,
    ensure_dir,
    load_h5_dataset,
    load_model,
    markdown_table,
)
from analysis.readout.mechanism_card_causal_audit import _decode_endpoint_state_with_scores  # noqa: E402
from analysis.readout.selective_ablation import _extract_direction_state  # noqa: E402
from utils.data_utils import canonicalize_and_demap  # noqa: E402


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_topk_graph_candidate_ranking"
STOCHASTIC_OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_topk_graph_candidate_ranking_stochastic"
LATENT_PERTURB_OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_topk_graph_candidate_ranking_latent_perturb"
GAUSSIAN_V2_OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_topk_graph_candidate_ranking_gaussian_v2"
S0_NODE_NOISE_OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_topk_s0_node_noise_sampling"
GUIDED_AUG_OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_topk_guided_candidate_augmentation"
DEFAULT_SENSITIVITY = [
    (6, 2, 10),
    (10, 3, 20),
    (15, 3, 20),
    (10, 2, 20),
    (10, 3, 50),
]


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    origin: str
    edits: Tuple[Tuple[int, int, int, int], ...]  # i, j, old_order, new_order
    bond: np.ndarray
    element: np.ndarray | None = None
    aroma: np.ndarray | None = None
    charge: np.ndarray | None = None
    export_padding_mask: np.ndarray | None = None
    source_temp: float | None = None
    noise_seed: int | None = None
    temp_norm: float | None = None
    latent_distance_from_s1: float | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deterministic graph-level top-k candidate ranking sanity experiment for URF/FlowNERF."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--direction", choices=["retro", "forward"], default="retro")
    parser.add_argument("--split", choices=["test", "val", "train"], default="test")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--max-samples", type=int, default=1024, help="0 means full split for candidate ranking.")
    parser.add_argument(
        "--official-sanity-max-samples",
        type=int,
        default=0,
        help="0 means full split. Use a positive value only for smoke tests.",
    )
    parser.add_argument("--top-m-edges", type=int, default=10)
    parser.add_argument("--max-edit-size", type=int, default=3)
    parser.add_argument("--beam-size", type=int, default=20)
    parser.add_argument("--max-candidates-per-sample", type=int, default=100)
    parser.add_argument("--orders-per-edge", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-sensitivity", action="store_true")
    parser.add_argument("--sensitivity-max-samples", type=int, default=512)
    parser.add_argument("--min-full-retro-official-top1", type=float, default=0.63)
    parser.add_argument("--max-full-retro-official-top1", type=float, default=0.66)
    parser.add_argument("--run-stochastic", action="store_true", help="Run stochastic candidate augmentation experiment.")
    parser.add_argument("--stochastic-only", action="store_true", help="Only run stochastic outputs, not deterministic output files.")
    parser.add_argument("--stochastic-output-dir", type=Path, default=STOCHASTIC_OUT_DIR)
    parser.add_argument("--stochastic-top-m-values", type=str, default="20,30")
    parser.add_argument("--stochastic-temperatures", type=str, default="0.5,1.0,1.5,2.0")
    parser.add_argument("--stochastic-num-samples-values", type=str, default="100,200")
    parser.add_argument("--stochastic-max-samples", type=int, default=128)
    parser.add_argument("--stochastic-sensitivity-max-samples", type=int, default=512)
    parser.add_argument(
        "--stochastic-full-config",
        type=str,
        default="20:1.0:200",
        help="Single M:T:num_samples config for optional full test, or empty to skip.",
    )
    parser.add_argument("--stochastic-run-full", action="store_true", help="Run full split for --stochastic-full-config.")
    parser.add_argument("--stochastic-edit-size-policy", choices=["uniform"], default="uniform")
    parser.add_argument("--run-latent-perturb", action="store_true", help="Run latent perturbation candidate augmentation.")
    parser.add_argument("--latent-perturb-only", action="store_true", help="Only run latent perturbation outputs.")
    parser.add_argument("--latent-perturb-output-dir", type=Path, default=LATENT_PERTURB_OUT_DIR)
    parser.add_argument("--latent-perturb-max-samples", type=int, default=128)
    parser.add_argument("--latent-perturb-sensitivity-max-samples", type=int, default=512)
    parser.add_argument("--latent-perturb-alphas", type=str, default="0,0.25,0.5,0.75,1,1.25,1.5,2")
    parser.add_argument("--latent-perturb-sigmas", type=str, default="0.01,0.025,0.05,0.1")
    parser.add_argument("--latent-perturb-gaussian-samples-values", type=str, default="20,50")
    parser.add_argument("--latent-perturb-full-improvement-threshold", type=float, default=0.01)
    parser.add_argument("--latent-perturb-force-full", action="store_true")
    parser.add_argument("--run-gaussian-v2", action="store_true", help="Run Gaussian latent noise sampling v2.")
    parser.add_argument("--gaussian-v2-only", action="store_true", help="Only run Gaussian latent noise sampling v2 outputs.")
    parser.add_argument("--gaussian-v2-output-dir", type=Path, default=GAUSSIAN_V2_OUT_DIR)
    parser.add_argument("--gaussian-v2-max-samples", type=int, default=64)
    parser.add_argument("--gaussian-v2-sensitivity-max-samples", type=int, default=512)
    parser.add_argument("--gaussian-v2-base-states", type=str, default="S0,Smid,S1")
    parser.add_argument("--gaussian-v2-smoke-sigmas", type=str, default="0.01,0.05")
    parser.add_argument("--gaussian-v2-sigmas", type=str, default="0.005,0.01,0.025,0.05,0.1,0.2")
    parser.add_argument("--gaussian-v2-smoke-num-samples", type=int, default=20)
    parser.add_argument("--gaussian-v2-num-samples", type=int, default=200)
    parser.add_argument("--gaussian-v2-seeds", type=str, default="0")
    parser.add_argument("--gaussian-v2-full-improvement-threshold", type=float, default=0.005)
    parser.add_argument("--gaussian-v2-force-full", action="store_true")
    parser.add_argument("--gaussian-v2-alphas", type=str, default="0,0.25,0.5,0.75,1,1.25,1.5,2")
    parser.add_argument("--gaussian-v2-decode-chunk-size", type=int, default=10)
    parser.add_argument("--run-s0-node-noise", action="store_true", help="Run S0 token/node-level Gaussian noisy URF inference.")
    parser.add_argument("--s0-node-noise-only", action="store_true", help="Only run S0 token/node-level noise outputs.")
    parser.add_argument("--s0-node-noise-output-dir", type=Path, default=S0_NODE_NOISE_OUT_DIR)
    parser.add_argument("--s0-node-noise-max-samples", type=int, default=64)
    parser.add_argument("--s0-node-noise-sensitivity-max-samples", type=int, default=512)
    parser.add_argument("--s0-node-noise-smoke-temps", type=str, default="0,10,50,100")
    parser.add_argument("--s0-node-noise-temps", type=str, default="0,1,2,5,10,20,30,50,75,100")
    parser.add_argument("--s0-node-noise-smoke-samples-per-temp", type=int, default=5)
    parser.add_argument("--s0-node-noise-samples-per-temp", type=int, default=20)
    parser.add_argument("--s0-node-noise-alphas", type=str, default="0,0.25,0.5,0.75,1,1.25,1.5,2")
    parser.add_argument("--s0-node-noise-beta-values", type=str, default="0,0.05,0.1,0.2")
    parser.add_argument("--s0-node-noise-gamma-values", type=str, default="0,0.01,0.05,0.1")
    parser.add_argument("--s0-node-noise-lambda-invalid-values", type=str, default="0,10")
    parser.add_argument("--s0-node-noise-decode-chunk-size", type=int, default=10)
    parser.add_argument("--s0-node-noise-clip-ratio", type=float, default=3.0)
    parser.add_argument("--s0-node-noise-full-improvement-threshold", type=float, default=0.005)
    parser.add_argument("--s0-node-noise-force-full", action="store_true")
    parser.add_argument("--s0-node-noise-full-ranking-limit", type=int, default=2)
    parser.add_argument("--run-guided-augmentation", action="store_true", help="Run dense residual, residual jitter, and guided-edge augmentation.")
    parser.add_argument("--guided-augmentation-only", action="store_true", help="Only run guided augmentation outputs.")
    parser.add_argument("--guided-augmentation-output-dir", type=Path, default=GUIDED_AUG_OUT_DIR)
    parser.add_argument("--guided-augmentation-max-samples", type=int, default=128)
    parser.add_argument("--guided-augmentation-sensitivity-max-samples", type=int, default=512)
    parser.add_argument("--guided-dense-alpha-start", type=float, default=-0.25)
    parser.add_argument("--guided-dense-alpha-stop", type=float, default=2.0)
    parser.add_argument("--guided-dense-alpha-step", type=float, default=0.1)
    parser.add_argument("--guided-jitter-alphas", type=str, default="0.25,0.5,0.75,1.0,1.25")
    parser.add_argument("--guided-jitter-epsilons", type=str, default="0.02,0.05,0.1")
    parser.add_argument("--guided-jitter-samples", type=int, default=20)
    parser.add_argument("--guided-jitter-decode-chunk-size", type=int, default=10)
    parser.add_argument("--guided-top-residual-atoms", type=int, default=6)
    parser.add_argument("--guided-max-incident-edges", type=int, default=30)
    parser.add_argument("--guided-full-improvement-threshold", type=float, default=0.005)
    parser.add_argument("--guided-force-full", action="store_true")
    return parser.parse_args()


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def _move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in batch.items():
        out[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    if "src_mask" not in out:
        out["src_mask"] = out["src_element"].eq(0)
    if "tgt_mask" not in out:
        out["tgt_mask"] = out["tgt_element"].eq(0)
    return out


def _batch_to_cpu(batch: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in batch.items():
        out[key] = value.detach().cpu() if isinstance(value, torch.Tensor) else value
    if "src_mask" not in out:
        out["src_mask"] = out["src_element"].eq(0)
    if "tgt_mask" not in out:
        out["tgt_mask"] = out["tgt_element"].eq(0)
    return out


def _selected_dataset(dataset, max_samples: int) -> Tuple[Any, List[int]]:
    n = len(dataset)
    if int(max_samples) <= 0 or int(max_samples) >= n:
        return dataset, list(range(n))
    ids = list(range(int(max_samples)))
    return Subset(dataset, ids), ids


def _canonical_frag_string(smiles: str) -> str:
    parts: List[str] = []
    for frag in str(smiles or "").split("."):
        frag = frag.strip()
        if not frag:
            continue
        canon = canonicalize_and_demap(frag)
        if not canon:
            return ""
        parts.append(canon)
    return ".".join(sorted(parts))


def _decode_candidate_smiles(
    *,
    direction: str,
    batch_cpu: Dict[str, Any],
    sample_idx: int,
    sample_out: Dict[str, torch.Tensor],
    bond_np: np.ndarray,
) -> Tuple[str, bool, str]:
    direction_norm = str(direction).lower()
    bond = torch.as_tensor(bond_np)
    if direction_norm == "retro":
        element = sample_out["element"][sample_idx]
        mask = None
        element_src = batch_cpu["tgt_element"][sample_idx]
    else:
        element = batch_cpu["src_element"][sample_idx]
        mask = batch_cpu["src_mask"][sample_idx]
        element_src = batch_cpu["src_element"][sample_idx]

    smiles = _decode_with_mask(
        element=element,
        mask=mask,
        bond=bond,
        aroma=sample_out["aroma"][sample_idx],
        charge=sample_out["charge"][sample_idx],
        element_src=element_src,
    )
    canon = _canonical_frag_string(smiles)
    return smiles, bool(canon), canon


def _decode_candidate_smiles_from_candidate(
    *,
    direction: str,
    batch_cpu: Dict[str, Any],
    sample_idx: int,
    sample_out: Dict[str, torch.Tensor],
    candidate: Candidate,
) -> Tuple[str, bool, str]:
    direction_norm = str(direction).lower()
    bond = torch.as_tensor(candidate.bond)
    if direction_norm == "retro":
        element = (
            torch.as_tensor(candidate.element)
            if candidate.element is not None
            else sample_out["element"][sample_idx]
        )
        aroma = (
            torch.as_tensor(candidate.aroma)
            if candidate.aroma is not None
            else sample_out["aroma"][sample_idx]
        )
        charge = (
            torch.as_tensor(candidate.charge)
            if candidate.charge is not None
            else sample_out["charge"][sample_idx]
        )
        mask = None
        element_src = batch_cpu["tgt_element"][sample_idx]
    else:
        element = batch_cpu["src_element"][sample_idx]
        aroma = sample_out["aroma"][sample_idx]
        charge = sample_out["charge"][sample_idx]
        mask = batch_cpu["src_mask"][sample_idx]
        element_src = batch_cpu["src_element"][sample_idx]
    smiles = _decode_with_mask(
        element=element,
        mask=mask,
        bond=bond,
        aroma=aroma,
        charge=charge,
        element_src=element_src,
    )
    canon = _canonical_frag_string(smiles)
    return smiles, bool(canon), canon


def _candidate_cache_key(candidate: Candidate) -> bytes:
    parts = [candidate.bond.astype(np.int8, copy=False).tobytes()]
    for value in (candidate.element, candidate.aroma, candidate.charge, candidate.export_padding_mask):
        if value is None:
            parts.append(b"<none>")
        else:
            parts.append(np.asarray(value).astype(np.int16, copy=False).tobytes())
    return b"|".join(parts)


def _gt_and_src_smiles(batch_cpu: Dict[str, Any], sample_idx: int, direction: str) -> Tuple[str, str]:
    rxn_smiles = batch_cpu["rxn_smiles"][sample_idx]
    reactant_smiles, product_smiles = _split_reaction_smiles(rxn_smiles)
    if str(direction).lower() == "retro":
        return reactant_smiles, product_smiles
    return product_smiles, reactant_smiles


def _score_stats(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def run_official_top1_sanity(
    *,
    model: torch.nn.Module,
    dataset,
    selected_ids: Sequence[int],
    device: torch.device,
    direction: str,
    split: str,
    batch_size: int,
    out_dir: Path,
) -> pd.DataFrame:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    rows: List[Dict[str, Any]] = []
    offset = 0
    direction_norm = str(direction).lower()
    keys = _direction_keys(direction_norm)
    model.eval()

    for batch_raw in tqdm(loader, desc=f"official-top1-{direction_norm}"):
        batch_cpu = _batch_to_cpu(batch_raw)
        batch = _move_batch_to_device(batch_raw, device)
        sample_out = model.sample_structures(
            batch,
            temperature=0.7,
            nfe=20,
            ode_method="heun",
            direction=direction_norm,
            blind_ode=True,
            train_consistent=False,
            zero_src_mask_start=False,
        )
        sample_out_cpu = {k: v.detach().cpu() for k, v in sample_out.items() if isinstance(v, torch.Tensor)}
        bsz = int(batch_cpu["rxn_type"].shape[0])
        for j in range(bsz):
            sample_id = int(selected_ids[offset + j])
            gt_smiles, src_smiles = _gt_and_src_smiles(batch_cpu, j, direction_norm)
            if direction_norm == "retro":
                eval_element = sample_out_cpu["element"][j]
                mask = None
                element_src = batch_cpu["tgt_element"][j]
            else:
                eval_element = batch_cpu["src_element"][j]
                mask = batch_cpu["src_mask"][j]
                element_src = batch_cpu["src_element"][j]
            pred_smiles = _decode_with_mask(
                element=eval_element,
                mask=mask,
                bond=sample_out_cpu["bond"][j],
                aroma=sample_out_cpu["aroma"][j],
                charge=sample_out_cpu["charge"][j],
                element_src=element_src,
            )
            correct = compare_reaction_prediction(
                pred_smiles,
                gt_smiles,
                direction=direction_norm,
                forward_policy="official",
            )
            pred_set, pred_canon = _smiles_frag_set(pred_smiles)
            src_set, _ = _smiles_frag_set(src_smiles)
            pred_bond = sample_out_cpu["bond"][j].numpy()
            src_bond = batch_cpu[keys["decode_src_bond"]][j].numpy()
            active = sample_out_cpu["element"][j].numpy() > 0
            diff = np.triu(np.abs(pred_bond.astype(np.int16) - src_bond.astype(np.int16)), k=1)
            active_pair = np.outer(active, active)
            rows.append(
                {
                    "sample_id": sample_id,
                    "direction": direction_norm,
                    "split": split,
                    "official_pred_smiles": pred_smiles,
                    "official_pred_canonical": pred_canon,
                    "gt_smiles": gt_smiles,
                    "gt_canonical": _canonical_frag_string(gt_smiles),
                    "official_top1_exact_match": int(bool(correct)),
                    "invalid": int(not bool(pred_canon)),
                    "source_equal": int(bool(pred_set) and pred_set == src_set),
                    "zero_edit": int(not bool((diff * active_pair).any())),
                }
            )
        offset += bsz

    df = pd.DataFrame(rows)
    summary = pd.DataFrame(
        [
            {
                "direction": direction_norm,
                "split": split,
                "sample_count": int(len(df)),
                "official_top1_exact_match": float(df["official_top1_exact_match"].mean()),
                "invalid_rate": float(df["invalid"].mean()),
                "source_equal_rate": float(df["source_equal"].mean()),
                "zero_edit_rate": float(df["zero_edit"].mean()),
            }
        ]
    )
    summary.to_csv(out_dir / "topk_official_top1_sanity.csv", index=False)
    _write_text(
        out_dir / "topk_official_top1_sanity.md",
        "\n".join(
            [
                "# Official Top-1 Sanity",
                "",
                markdown_table(
                    [
                        "direction",
                        "split",
                        "n",
                        "official top-1",
                        "invalid rate",
                        "source-equal rate",
                        "zero-edit rate",
                    ],
                    [
                        [
                            direction_norm,
                            split,
                            int(len(df)),
                            f"{summary.iloc[0]['official_top1_exact_match']:.4f}",
                            f"{summary.iloc[0]['invalid_rate']:.4f}",
                            f"{summary.iloc[0]['source_equal_rate']:.4f}",
                            f"{summary.iloc[0]['zero_edit_rate']:.4f}",
                        ]
                    ],
                ),
                "",
                "This sanity uses the repository's deterministic URF `sample_structures` decode path on trusted H5 data.",
            ]
        ),
    )
    return summary


def _edge_operations(
    *,
    src_bond: np.ndarray,
    bond_score: np.ndarray,
    active: np.ndarray,
    top_m_edges: int,
    orders_per_edge: int,
) -> List[Dict[str, Any]]:
    pair_rows: List[Tuple[float, int, int]] = []
    n = int(src_bond.shape[0])
    for i in range(n):
        if not active[i]:
            continue
        for j in range(i + 1, n):
            if not active[j]:
                continue
            old = int(round(float(src_bond[i, j])))
            raw = float(bond_score[i, j])
            pair_rows.append((abs(raw - old), i, j))
    pair_rows.sort(key=lambda x: (-x[0], x[1], x[2]))

    ops: List[Dict[str, Any]] = []
    for evidence, i, j in pair_rows[: max(0, int(top_m_edges))]:
        old = int(round(float(src_bond[i, j])))
        raw = float(bond_score[i, j])
        order_rows = []
        for new in range(5):
            if new == old:
                continue
            order_rows.append((abs(float(new) - raw), new))
        order_rows.sort(key=lambda x: (x[0], x[1]))
        edge_ops = []
        for dist, new in order_rows[: max(1, int(orders_per_edge))]:
            if old == 0 and new > 0:
                edit_type = "formed"
            elif old > 0 and new == 0:
                edit_type = "broken"
            else:
                edit_type = "changed_order"
            edge_ops.append(
                {
                    "i": int(i),
                    "j": int(j),
                    "old": int(old),
                    "new": int(new),
                    "raw": raw,
                    "evidence": float(evidence),
                    "local_score": float(-dist * dist + 0.01 * evidence),
                    "edit_type": edit_type,
                }
            )
        ops.extend(edge_ops)
    ops.sort(key=lambda r: (-float(r["evidence"]), -float(r["local_score"]), int(r["i"]), int(r["j"]), int(r["new"])))
    return ops


def _apply_edits(src_bond: np.ndarray, edits: Sequence[Tuple[int, int, int, int]]) -> np.ndarray:
    bond = np.array(src_bond, copy=True)
    for i, j, _old, new in edits:
        bond[i, j] = new
        bond[j, i] = new
    np.fill_diagonal(bond, 0)
    return bond


def _beam_candidates(
    *,
    src_bond: np.ndarray,
    ops: Sequence[Dict[str, Any]],
    max_edit_size: int,
    beam_size: int,
    max_candidates: int,
) -> List[Candidate]:
    states: List[Tuple[float, Tuple[Tuple[int, int, int, int], ...], frozenset[Tuple[int, int]]]] = [
        (0.0, tuple(), frozenset())
    ]
    by_edge: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    for op in ops:
        by_edge.setdefault((int(op["i"]), int(op["j"])), []).append(op)

    edge_keys = sorted(
        by_edge.keys(),
        key=lambda ij: (-max(float(op["evidence"]) for op in by_edge[ij]), ij[0], ij[1]),
    )
    for edge in edge_keys:
        expanded = list(states)
        for score, edits, used in states:
            if len(edits) >= int(max_edit_size) or edge in used:
                continue
            for op in by_edge[edge]:
                edit = (int(op["i"]), int(op["j"]), int(op["old"]), int(op["new"]))
                expanded.append((score + float(op["local_score"]), tuple(list(edits) + [edit]), used | {edge}))
        expanded.sort(key=lambda x: (-x[0], len(x[1]), x[1]))
        states = expanded[: max(1, int(beam_size))]

    states = [s for s in states if len(s[1]) > 0]
    states.sort(key=lambda x: (-x[0], len(x[1]), x[1]))
    out: List[Candidate] = []
    seen = set()
    for _score, edits, _used in states:
        key = tuple(edits)
        if key in seen:
            continue
        seen.add(key)
        bond = _apply_edits(src_bond, edits)
        out.append(Candidate(candidate_id=f"enum_{len(out)}", origin="enumerated", edits=edits, bond=bond))
        if len(out) >= int(max_candidates):
            break
    return out


def _official_candidate(src_bond: np.ndarray, official_bond: np.ndarray) -> Candidate:
    delta = np.triu(official_bond.astype(np.int16) - src_bond.astype(np.int16), k=1)
    ii, jj = np.where(delta != 0)
    edits = tuple(
        (int(i), int(j), int(round(float(src_bond[i, j]))), int(round(float(official_bond[i, j]))))
        for i, j in zip(ii.tolist(), jj.tolist())
    )
    return Candidate(candidate_id="official_argmax", origin="official_argmax", edits=edits, bond=np.array(official_bond, copy=True))


def _source_candidate(src_bond: np.ndarray) -> Candidate:
    return Candidate(candidate_id="source_no_edit", origin="source_no_edit", edits=tuple(), bond=np.array(src_bond, copy=True))


def _candidate_scores(
    *,
    candidate_bond: np.ndarray,
    src_bond: np.ndarray,
    bond_score: np.ndarray,
    active: np.ndarray,
    edits: Sequence[Tuple[int, int, int, int]],
) -> Dict[str, float]:
    active_pair = np.triu(np.outer(active.astype(bool), active.astype(bool)), k=1).astype(bool)
    diff_full = (candidate_bond.astype(np.float64) - bond_score.astype(np.float64)) ** 2
    full_score = -float(diff_full[active_pair].sum())

    if len(edits) == 0:
        simple = 0.0
        edit_mse = 0.0
    else:
        vals = []
        evidence = []
        for i, j, old, new in edits:
            vals.append((float(new) - float(bond_score[i, j])) ** 2)
            evidence.append(abs(float(bond_score[i, j]) - float(old)))
        edit_mse = float(np.sum(vals))
        simple = -edit_mse + 0.01 * float(np.sum(evidence))

    return {
        "simple_edit_score": float(simple),
        "full_reconstruction_score": float(full_score),
        "edit_edge_mse": float(edit_mse),
        "edit_size_penalty": float(len(edits)),
    }


def _rank_candidates(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    ranked = df.copy()
    ranked["rank_score"] = ranked[score_col].astype(float)
    ranked = ranked.sort_values(
        ["valid", "rank_score", "sanitize_problem_count", "edit_size", "canonical_smiles", "candidate_id"],
        ascending=[False, False, True, True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    return ranked


def process_candidates(
    *,
    model: torch.nn.Module,
    dataset,
    selected_ids: Sequence[int],
    device: torch.device,
    direction: str,
    split: str,
    batch_size: int,
    top_m_edges: int,
    max_edit_size: int,
    beam_size: int,
    max_candidates_per_sample: int,
    orders_per_edge: int,
    desc: str,
) -> Dict[str, pd.DataFrame]:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    direction_norm = str(direction).lower()
    keys = _direction_keys(direction_norm)

    score_meta_rows: List[Dict[str, Any]] = []
    pool_rows: List[Dict[str, Any]] = []
    score_rows: List[Dict[str, Any]] = []
    dedup_rows: List[Dict[str, Any]] = []
    eval_rows: List[Dict[str, Any]] = []
    success_rows: List[Dict[str, Any]] = []
    missing_rows: List[Dict[str, Any]] = []
    ranked_score_rows: List[Dict[str, Any]] = []

    score_values: List[float] = []
    offset = 0
    model.eval()

    for batch_raw in tqdm(loader, desc=desc):
        batch_cpu = _batch_to_cpu(batch_raw)
        batch = _move_batch_to_device(batch_raw, device)
        state = _extract_direction_state(model, batch, direction=direction_norm)
        decoded = _decode_endpoint_state_with_scores(state, state["s1_bld"])
        sample_out = {k: v.detach().cpu() for k, v in decoded.items() if isinstance(v, torch.Tensor)}
        bsz = int(batch_cpu["rxn_type"].shape[0])

        for j in range(bsz):
            sample_id = int(selected_ids[offset + j])
            src_bond = batch_cpu[keys["decode_src_bond"]][j].numpy().astype(np.int16)
            gt_bond = batch_cpu["src_bond" if direction_norm == "retro" else "tgt_bond"][j].numpy().astype(np.int16)
            official_bond = sample_out["bond"][j].numpy().astype(np.int16)
            bond_score = sample_out["bond_score"][j].numpy().astype(np.float64)
            active = (sample_out["element"][j].numpy() > 0) & (~sample_out["export_padding_mask"][j].numpy().astype(bool))
            if direction_norm == "retro":
                # Blind retro result2mol can still use connected predicted dummy atoms.
                active = sample_out["element"][j].numpy() > 0

            active_pair = np.triu(np.outer(active, active), k=1).astype(bool)
            score_values.extend(bond_score[active_pair].reshape(-1).tolist())
            score_meta_rows.append(
                {
                    "sample_id": sample_id,
                    "direction": direction_norm,
                    "score_tensor_shape": "x".join(str(x) for x in bond_score.shape),
                    "score_mean_active_pairs": float(np.mean(bond_score[active_pair])) if active_pair.any() else float("nan"),
                    "score_std_active_pairs": float(np.std(bond_score[active_pair])) if active_pair.any() else float("nan"),
                    "score_min_active_pairs": float(np.min(bond_score[active_pair])) if active_pair.any() else float("nan"),
                    "score_max_active_pairs": float(np.max(bond_score[active_pair])) if active_pair.any() else float("nan"),
                }
            )

            ops = _edge_operations(
                src_bond=src_bond,
                bond_score=bond_score,
                active=active,
                top_m_edges=top_m_edges,
                orders_per_edge=orders_per_edge,
            )
            enum_candidates = _beam_candidates(
                src_bond=src_bond,
                ops=ops,
                max_edit_size=max_edit_size,
                beam_size=beam_size,
                max_candidates=max_candidates_per_sample,
            )
            raw_candidates = [_source_candidate(src_bond), _official_candidate(src_bond, official_bond)] + enum_candidates

            gt_smiles, src_smiles = _gt_and_src_smiles(batch_cpu, j, direction_norm)
            gt_canon = _canonical_frag_string(gt_smiles)
            official_smiles, official_valid, official_canon = _decode_candidate_smiles(
                direction=direction_norm,
                batch_cpu=batch_cpu,
                sample_idx=j,
                sample_out=sample_out,
                bond_np=official_bond,
            )
            official_correct = compare_reaction_prediction(
                official_smiles,
                gt_smiles,
                direction=direction_norm,
                forward_policy="official",
            )

            cand_records: List[Dict[str, Any]] = []
            seen_bond_keys = set()
            generation_failure = 0
            for cand in raw_candidates:
                bond_key = cand.bond.astype(np.int8).tobytes()
                duplicate_graph = int(bond_key in seen_bond_keys)
                seen_bond_keys.add(bond_key)
                try:
                    pred_smiles, valid, canon = _decode_candidate_smiles(
                        direction=direction_norm,
                        batch_cpu=batch_cpu,
                        sample_idx=j,
                        sample_out=sample_out,
                        bond_np=cand.bond,
                    )
                except Exception:
                    generation_failure += 1
                    pred_smiles, valid, canon = "", False, ""
                scores = _candidate_scores(
                    candidate_bond=cand.bond,
                    src_bond=src_bond,
                    bond_score=bond_score,
                    active=active,
                    edits=cand.edits,
                )
                edit_types = []
                for _i, _j, old, new in cand.edits:
                    if old == 0 and new > 0:
                        edit_types.append("formed")
                    elif old > 0 and new == 0:
                        edit_types.append("broken")
                    else:
                        edit_types.append("changed_order")
                rec = {
                    "sample_id": sample_id,
                    "direction": direction_norm,
                    "split": split,
                    "candidate_id": cand.candidate_id,
                    "origin": cand.origin,
                    "pred_smiles": pred_smiles,
                    "canonical_smiles": canon,
                    "gt_canonical": gt_canon,
                    "valid": int(bool(valid)),
                    "sanitize_problem_count": int(not bool(valid)),
                    "duplicate_graph": duplicate_graph,
                    "edit_size": int(len(cand.edits)),
                    "edit_signature": ";".join(f"{i}-{j}:{old}>{new}" for i, j, old, new in cand.edits),
                    "formed_count": int(edit_types.count("formed")),
                    "broken_count": int(edit_types.count("broken")),
                    "changed_order_count": int(edit_types.count("changed_order")),
                    "is_gt": int(bool(gt_canon) and canon == gt_canon),
                    "is_official_argmax": int(cand.origin == "official_argmax"),
                    **scores,
                }
                cand_records.append(rec)

            cand_df = pd.DataFrame(cand_records)
            # Deduplicate by canonical precursor set, keeping the best reconstruction score for each string.
            valid_first = cand_df.sort_values(
                ["valid", "full_reconstruction_score", "sanitize_problem_count", "edit_size", "candidate_id"],
                ascending=[False, False, True, True, True],
                kind="mergesort",
            )
            dedup_df = valid_first.drop_duplicates(subset=["canonical_smiles"], keep="first").copy()
            if "" in set(dedup_df["canonical_smiles"].tolist()):
                # Keep at most one invalid empty candidate and rank it after valid candidates.
                pass

            for score_col in ("full_reconstruction_score", "simple_edit_score"):
                ranked = _rank_candidates(dedup_df, score_col)
                top_canons = ranked["canonical_smiles"].head(5).tolist()
                rank_gt = ranked.index[ranked["canonical_smiles"] == gt_canon].tolist()
                gt_rank = int(rank_gt[0] + 1) if rank_gt and gt_canon else -1
                top1_canon = str(ranked.iloc[0]["canonical_smiles"]) if len(ranked) else ""
                ranked_top1_equals_official = int(bool(top1_canon) and bool(official_canon) and top1_canon == official_canon)
                eval_rows.append(
                    {
                        "direction": direction_norm,
                        "split": split,
                        "sample_id": sample_id,
                        "ranking_score_name": score_col,
                        "official_top1_exact_match": int(bool(official_correct)),
                        "ranked_top1_exact_match": int(bool(gt_canon) and top1_canon == gt_canon),
                        "top3_exact_match": int(bool(gt_canon) and gt_canon in top_canons[:3]),
                        "top5_exact_match": int(bool(gt_canon) and gt_canon in top_canons[:5]),
                        "candidate_pool_oracle": int(bool(gt_canon) and gt_canon in set(dedup_df["canonical_smiles"].tolist())),
                        "ranked_top1_equals_official_top1": ranked_top1_equals_official,
                        "gt_rank": gt_rank,
                        "valid_rate": float(dedup_df["valid"].mean()) if len(dedup_df) else 0.0,
                        "unique_candidates": int(len(dedup_df)),
                    }
                )
                if score_col == "full_reconstruction_score":
                    ranked_score_rows.extend(ranked.to_dict("records"))
                if score_col == "full_reconstruction_score" and 1 < gt_rank <= 5:
                    top1_pred = str(ranked.iloc[0]["canonical_smiles"]) if len(ranked) else ""
                    gt_score = float(ranked.iloc[gt_rank - 1]["rank_score"])
                    top_score = float(ranked.iloc[0]["rank_score"])
                    bond_labels = derive_bond_edit_labels(src_bond, gt_bond)
                    success_rows.append(
                        {
                            "sample_id": sample_id,
                            "rank_of_gt": gt_rank,
                            "top1_prediction": top1_pred,
                            "gt": gt_canon,
                            "score_gap_top1_minus_gt": float(top_score - gt_score),
                            "reaction_class": int(batch_cpu["rxn_type"][j].item()),
                            "bond_edit_count_bucket": bond_labels["bond_edit_count_bucket"],
                            "failure_mode": "ranking_error_gt_in_top5",
                        }
                    )

            gt_in_pool = int(bool(gt_canon) and gt_canon in set(dedup_df["canonical_smiles"].tolist()))
            if not gt_in_pool:
                gt_delta = np.triu(gt_bond.astype(np.int16) - src_bond.astype(np.int16), k=1)
                ii, jj = np.where(gt_delta != 0)
                selected_edges = {(int(op["i"]), int(op["j"])) for op in ops}
                gt_edges = {(int(i), int(j)) for i, j in zip(ii.tolist(), jj.tolist())}
                missing_edges = sorted(gt_edges - selected_edges)
                reason = "unknown"
                if len(gt_edges) > int(max_edit_size):
                    reason = "edit_size_gt_max_edit_size"
                elif missing_edges:
                    reason = "missing_gt_edit_edge_not_in_top_m"
                elif not bool(gt_canon):
                    reason = "invalid_gt_canonicalization"
                missing_rows.append(
                    {
                        "sample_id": sample_id,
                        "reason": reason,
                        "missing_gt_edit_edge_not_in_top_m": int(bool(missing_edges)),
                        "missing_edges": ";".join(f"{i}-{j}" for i, j in missing_edges[:12]),
                        "invalid_candidate": 0,
                        "edit_size_gt_max_edit_size": int(len(gt_edges) > int(max_edit_size)),
                        "atom_charge_aroma_mismatch": int(False),
                        "gt_edit_size": int(len(gt_edges)),
                    }
                )

            pool_rows.append(
                {
                    "sample_id": sample_id,
                    "direction": direction_norm,
                    "raw_candidates": int(len(raw_candidates)),
                    "valid_candidates": int(cand_df["valid"].sum()) if len(cand_df) else 0,
                    "unique_candidates": int(len(dedup_df)),
                    "official_top1_in_candidate_pool": 1,
                    "official_top1_valid_after_canonicalization": int(bool(official_valid)),
                    "gt_in_candidate_pool": int(gt_in_pool),
                    "generation_failure_count": int(generation_failure),
                    "formed_candidate_ops": int(sum(1 for op in ops if op["edit_type"] == "formed")),
                    "broken_candidate_ops": int(sum(1 for op in ops if op["edit_type"] == "broken")),
                    "changed_order_candidate_ops": int(sum(1 for op in ops if op["edit_type"] == "changed_order")),
                }
            )
            dedup_rows.append(
                {
                    "sample_id": sample_id,
                    "direction": direction_norm,
                    "raw_candidates": int(len(cand_df)),
                    "unique_canonical_candidates": int(len(dedup_df)),
                    "duplicates_removed": int(len(cand_df) - len(dedup_df)),
                    "invalid_candidates": int((cand_df["valid"] == 0).sum()) if len(cand_df) else 0,
                    "dedup_policy": "canonical_precursor_set_keep_best_full_reconstruction_score",
                }
            )
            score_rows.extend(cand_df.to_dict("records"))
        offset += bsz

    return {
        "score_tensor_stats": pd.DataFrame(score_meta_rows),
        "candidate_pool_stats": pd.DataFrame(pool_rows),
        "candidate_scores": pd.DataFrame(score_rows),
        "dedup_stats": pd.DataFrame(dedup_rows),
        "eval_per_sample": pd.DataFrame(eval_rows),
        "ranked_full_scores": pd.DataFrame(ranked_score_rows),
        "success_cases": pd.DataFrame(success_rows),
        "missing_gt_cases": pd.DataFrame(missing_rows),
        "global_score_stats": pd.DataFrame([{"direction": direction_norm, **_score_stats(score_values)}]),
    }


def _aggregate_eval(eval_df: pd.DataFrame) -> pd.DataFrame:
    if len(eval_df) == 0:
        return pd.DataFrame()
    return (
        eval_df.groupby(["direction", "split", "ranking_score_name"], as_index=False)
        .agg(
            n=("sample_id", "count"),
            official_top1=("official_top1_exact_match", "mean"),
            ranked_top1=("ranked_top1_exact_match", "mean"),
            top3=("top3_exact_match", "mean"),
            top5=("top5_exact_match", "mean"),
            candidate_pool_oracle=("candidate_pool_oracle", "mean"),
            ranked_top1_equals_official=("ranked_top1_equals_official_top1", "mean"),
            valid_rate=("valid_rate", "mean"),
            avg_unique_candidates=("unique_candidates", "mean"),
        )
        .sort_values(["direction", "ranking_score_name"])
    )


def _parse_int_values(text: str) -> List[int]:
    return [int(x.strip()) for x in str(text).split(",") if x.strip()]


def _parse_float_values(text: str) -> List[float]:
    return [float(x.strip()) for x in str(text).split(",") if x.strip()]


def _parse_stochastic_full_config(text: str) -> Tuple[int, float, int] | None:
    s = str(text or "").strip()
    if not s:
        return None
    parts = s.split(":")
    if len(parts) != 3:
        raise ValueError("--stochastic-full-config must use M:T:num_samples, e.g. 20:1.0:200")
    return int(parts[0]), float(parts[1]), int(parts[2])


def _softmax_np(values: np.ndarray, temperature: float) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    temp = max(float(temperature), 1e-6)
    z = arr / temp
    z = z - np.max(z)
    p = np.exp(z)
    denom = float(p.sum())
    if not math.isfinite(denom) or denom <= 0:
        return np.ones_like(arr, dtype=np.float64) / max(1, arr.size)
    return p / denom


def _top_edge_pool(
    *,
    src_bond: np.ndarray,
    bond_score: np.ndarray,
    active: np.ndarray,
    top_m_edges: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    n = int(src_bond.shape[0])
    for i in range(n):
        if not active[i]:
            continue
        for j in range(i + 1, n):
            if not active[j]:
                continue
            old = int(round(float(src_bond[i, j])))
            raw = float(bond_score[i, j])
            rows.append({"i": int(i), "j": int(j), "old": old, "raw": raw, "evidence": abs(raw - old)})
    rows.sort(key=lambda r: (-float(r["evidence"]), int(r["i"]), int(r["j"])))
    return rows[: max(1, int(top_m_edges))]


def _sample_new_order(old: int, raw: float, temperature: float, rng: np.random.Generator) -> int:
    orders = np.asarray([x for x in range(5) if x != int(old)], dtype=np.int64)
    # Higher score means closer to the continuous decoder target-bond value.
    logits = -np.square(orders.astype(np.float64) - float(raw))
    probs = _softmax_np(logits, temperature)
    return int(rng.choice(orders, p=probs))


def _sample_stochastic_candidates(
    *,
    src_bond: np.ndarray,
    bond_score: np.ndarray,
    active: np.ndarray,
    top_m_edges: int,
    temperature: float,
    num_samples: int,
    rng: np.random.Generator,
) -> List[Candidate]:
    edge_pool = _top_edge_pool(src_bond=src_bond, bond_score=bond_score, active=active, top_m_edges=top_m_edges)
    if not edge_pool:
        return []
    weights = np.asarray([float(r["evidence"]) for r in edge_pool], dtype=np.float64)
    probs = _softmax_np(weights, temperature)
    candidates: List[Candidate] = []
    seen = set()
    for draw_idx in range(max(0, int(num_samples))):
        edit_size = int(rng.choice(np.asarray([1, 2, 3, 4], dtype=np.int64)))
        edit_size = min(edit_size, len(edge_pool))
        chosen_idx = rng.choice(np.arange(len(edge_pool)), size=edit_size, replace=False, p=probs)
        edits = []
        for idx in sorted(int(x) for x in chosen_idx.tolist()):
            row = edge_pool[idx]
            i = int(row["i"])
            j = int(row["j"])
            old = int(row["old"])
            new = _sample_new_order(old, float(row["raw"]), temperature, rng)
            edits.append((i, j, old, new))
        edits_t = tuple(edits)
        if edits_t in seen:
            continue
        seen.add(edits_t)
        candidates.append(
            Candidate(
                candidate_id=f"stochastic_{draw_idx}",
                origin="stochastic_sample",
                edits=edits_t,
                bond=_apply_edits(src_bond, edits_t),
            )
        )
    return candidates


def _candidate_records_for_pool(
    *,
    candidates: Sequence[Candidate],
    direction: str,
    split: str,
    sample_id: int,
    batch_cpu: Dict[str, Any],
    sample_idx: int,
    sample_out: Dict[str, torch.Tensor],
    src_bond: np.ndarray,
    gt_bond: np.ndarray,
    bond_score: np.ndarray,
    active: np.ndarray,
    gt_canon: str,
    decode_cache: Dict[bytes, Tuple[str, bool, str]] | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, int]:
    cand_records: List[Dict[str, Any]] = []
    seen_bond_keys = set()
    generation_failure = 0
    direction_norm = str(direction).lower()
    for cand in candidates:
        bond_key = _candidate_cache_key(cand)
        duplicate_graph = int(bond_key in seen_bond_keys)
        seen_bond_keys.add(bond_key)
        if decode_cache is not None and bond_key in decode_cache:
            pred_smiles, valid, canon = decode_cache[bond_key]
        else:
            try:
                pred_smiles, valid, canon = _decode_candidate_smiles_from_candidate(
                    direction=direction_norm,
                    batch_cpu=batch_cpu,
                    sample_idx=sample_idx,
                    sample_out=sample_out,
                    candidate=cand,
                )
            except Exception:
                generation_failure += 1
                pred_smiles, valid, canon = "", False, ""
            if decode_cache is not None:
                decode_cache[bond_key] = (pred_smiles, bool(valid), canon)
        scores = _candidate_scores(
            candidate_bond=cand.bond,
            src_bond=src_bond,
            bond_score=bond_score,
            active=active,
            edits=cand.edits,
        )
        edit_types = []
        for _i, _j, old, new in cand.edits:
            if old == 0 and new > 0:
                edit_types.append("formed")
            elif old > 0 and new == 0:
                edit_types.append("broken")
            else:
                edit_types.append("changed_order")
        cand_records.append(
            {
                "sample_id": int(sample_id),
                "direction": direction_norm,
                "split": split,
                "candidate_id": cand.candidate_id,
                "origin": cand.origin,
                "pred_smiles": pred_smiles,
                "canonical_smiles": canon,
                "gt_canonical": gt_canon,
                "valid": int(bool(valid)),
                "sanitize_problem_count": int(not bool(valid)),
                "duplicate_graph": duplicate_graph,
                "edit_size": int(len(cand.edits)),
                "edit_signature": ";".join(f"{i}-{j}:{old}>{new}" for i, j, old, new in cand.edits),
                "formed_count": int(edit_types.count("formed")),
                "broken_count": int(edit_types.count("broken")),
                "changed_order_count": int(edit_types.count("changed_order")),
                "is_gt": int(bool(gt_canon) and canon == gt_canon),
                "is_official_argmax": int(cand.origin == "official_argmax"),
                "source_temp": float(cand.source_temp) if cand.source_temp is not None else float("nan"),
                "noise_seed": int(cand.noise_seed) if cand.noise_seed is not None else -1,
                "temp_norm": float(cand.temp_norm) if cand.temp_norm is not None else 0.0,
                "latent_distance_from_s1": float(cand.latent_distance_from_s1)
                if cand.latent_distance_from_s1 is not None
                else 0.0,
                **scores,
            }
        )

    cand_df = pd.DataFrame(cand_records)
    if len(cand_df) == 0:
        return cand_df, cand_df, generation_failure
    valid_first = cand_df.sort_values(
        ["valid", "full_reconstruction_score", "sanitize_problem_count", "edit_size", "candidate_id"],
        ascending=[False, False, True, True, True],
        kind="mergesort",
    )
    dedup_df = valid_first.drop_duplicates(subset=["canonical_smiles"], keep="first").copy()
    _ = gt_bond
    return cand_df, dedup_df, generation_failure


def _eval_ranked_pool(
    *,
    dedup_df: pd.DataFrame,
    gt_canon: str,
    official_correct: bool,
    official_canon: str,
) -> Dict[str, Any]:
    if len(dedup_df) == 0:
        return {
            "official_top1_exact_match": int(bool(official_correct)),
            "ranked_top1_exact_match": 0,
            "top3_exact_match": 0,
            "top5_exact_match": 0,
            "candidate_pool_oracle": 0,
            "ranked_top1_equals_official_top1": 0,
            "gt_rank": -1,
            "valid_rate": 0.0,
            "unique_candidates": 0,
            "top1_canonical": "",
        }
    ranked = _rank_candidates(dedup_df, "full_reconstruction_score")
    top_canons = ranked["canonical_smiles"].head(5).tolist()
    rank_gt = ranked.index[ranked["canonical_smiles"] == gt_canon].tolist()
    gt_rank = int(rank_gt[0] + 1) if rank_gt and gt_canon else -1
    top1_canon = str(ranked.iloc[0]["canonical_smiles"]) if len(ranked) else ""
    return {
        "official_top1_exact_match": int(bool(official_correct)),
        "ranked_top1_exact_match": int(bool(gt_canon) and top1_canon == gt_canon),
        "top3_exact_match": int(bool(gt_canon) and gt_canon in top_canons[:3]),
        "top5_exact_match": int(bool(gt_canon) and gt_canon in top_canons[:5]),
        "candidate_pool_oracle": int(bool(gt_canon) and gt_canon in set(dedup_df["canonical_smiles"].tolist())),
        "ranked_top1_equals_official_top1": int(bool(top1_canon) and bool(official_canon) and top1_canon == official_canon),
        "gt_rank": gt_rank,
        "valid_rate": float(dedup_df["valid"].mean()) if len(dedup_df) else 0.0,
        "unique_candidates": int(len(dedup_df)),
        "top1_canonical": top1_canon,
    }


def _missing_gt_row(
    *,
    sample_id: int,
    src_bond: np.ndarray,
    gt_bond: np.ndarray,
    selected_edges: set[Tuple[int, int]],
    max_edit_size: int,
) -> Dict[str, Any]:
    gt_delta = np.triu(gt_bond.astype(np.int16) - src_bond.astype(np.int16), k=1)
    ii, jj = np.where(gt_delta != 0)
    gt_edges = {(int(i), int(j)) for i, j in zip(ii.tolist(), jj.tolist())}
    missing_edges = sorted(gt_edges - selected_edges)
    reason = "unknown"
    if len(gt_edges) > int(max_edit_size):
        reason = "edit_size_gt_max_edit_size"
    elif missing_edges:
        reason = "missing_gt_edit_edge_not_in_sampling_pool"
    return {
        "sample_id": int(sample_id),
        "reason": reason,
        "missing_gt_edit_edge_not_in_top_m": int(bool(missing_edges)),
        "missing_edges": ";".join(f"{i}-{j}" for i, j in missing_edges[:12]),
        "invalid_candidate": 0,
        "edit_size_gt_max_edit_size": int(len(gt_edges) > int(max_edit_size)),
        "atom_charge_aroma_mismatch": int(False),
        "gt_edit_size": int(len(gt_edges)),
    }


def process_stochastic_candidates(
    *,
    model: torch.nn.Module,
    dataset,
    selected_ids: Sequence[int],
    device: torch.device,
    direction: str,
    split: str,
    batch_size: int,
    deterministic_top_m_edges: int,
    deterministic_max_edit_size: int,
    deterministic_beam_size: int,
    max_candidates_per_sample: int,
    orders_per_edge: int,
    settings: Sequence[Tuple[int, float, int]],
    seed: int,
    desc: str,
) -> Dict[str, pd.DataFrame]:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    direction_norm = str(direction).lower()
    keys = _direction_keys(direction_norm)
    eval_rows: List[Dict[str, Any]] = []
    pool_rows: List[Dict[str, Any]] = []
    missing_rows: List[Dict[str, Any]] = []
    offset = 0
    model.eval()
    start_time = time.perf_counter()

    for batch_raw in tqdm(loader, desc=desc):
        batch_cpu = _batch_to_cpu(batch_raw)
        batch = _move_batch_to_device(batch_raw, device)
        state = _extract_direction_state(model, batch, direction=direction_norm)
        decoded = _decode_endpoint_state_with_scores(state, state["s1_bld"])
        sample_out = {k: v.detach().cpu() for k, v in decoded.items() if isinstance(v, torch.Tensor)}
        bsz = int(batch_cpu["rxn_type"].shape[0])

        for j in range(bsz):
            sample_id = int(selected_ids[offset + j])
            src_bond = batch_cpu[keys["decode_src_bond"]][j].numpy().astype(np.int16)
            gt_bond = batch_cpu["src_bond" if direction_norm == "retro" else "tgt_bond"][j].numpy().astype(np.int16)
            official_bond = sample_out["bond"][j].numpy().astype(np.int16)
            bond_score = sample_out["bond_score"][j].numpy().astype(np.float64)
            active = (sample_out["element"][j].numpy() > 0) & (~sample_out["export_padding_mask"][j].numpy().astype(bool))
            if direction_norm == "retro":
                active = sample_out["element"][j].numpy() > 0

            gt_smiles, _src_smiles = _gt_and_src_smiles(batch_cpu, j, direction_norm)
            gt_canon = _canonical_frag_string(gt_smiles)
            official_smiles, official_valid, official_canon = _decode_candidate_smiles(
                direction=direction_norm,
                batch_cpu=batch_cpu,
                sample_idx=j,
                sample_out=sample_out,
                bond_np=official_bond,
            )
            official_correct = compare_reaction_prediction(
                official_smiles,
                gt_smiles,
                direction=direction_norm,
                forward_policy="official",
            )
            decode_cache: Dict[bytes, Tuple[str, bool, str]] = {}

            det_ops = _edge_operations(
                src_bond=src_bond,
                bond_score=bond_score,
                active=active,
                top_m_edges=deterministic_top_m_edges,
                orders_per_edge=orders_per_edge,
            )
            det_candidates = (
                [_source_candidate(src_bond), _official_candidate(src_bond, official_bond)]
                + _beam_candidates(
                    src_bond=src_bond,
                    ops=det_ops,
                    max_edit_size=deterministic_max_edit_size,
                    beam_size=deterministic_beam_size,
                    max_candidates=max_candidates_per_sample,
                )
            )
            _det_cand_df, det_dedup_df, det_failures = _candidate_records_for_pool(
                candidates=det_candidates,
                direction=direction_norm,
                split=split,
                sample_id=sample_id,
                batch_cpu=batch_cpu,
                sample_idx=j,
                sample_out=sample_out,
                src_bond=src_bond,
                gt_bond=gt_bond,
                bond_score=bond_score,
                active=active,
                gt_canon=gt_canon,
                decode_cache=decode_cache,
            )
            det_eval = _eval_ranked_pool(
                dedup_df=det_dedup_df,
                gt_canon=gt_canon,
                official_correct=official_correct,
                official_canon=official_canon,
            )

            for top_m_edges, temperature, num_samples in settings:
                setting_name = f"M{int(top_m_edges)}_T{float(temperature):g}_N{int(num_samples)}"
                rng = np.random.default_rng(int(seed) + sample_id * 1009 + int(top_m_edges) * 37 + int(num_samples) * 13 + int(round(float(temperature) * 1000)))
                stoch_candidates = _sample_stochastic_candidates(
                    src_bond=src_bond,
                    bond_score=bond_score,
                    active=active,
                    top_m_edges=top_m_edges,
                    temperature=temperature,
                    num_samples=num_samples,
                    rng=rng,
                )
                combined = list(det_candidates) + stoch_candidates
                cand_df, dedup_df, failures = _candidate_records_for_pool(
                    candidates=combined,
                    direction=direction_norm,
                    split=split,
                    sample_id=sample_id,
                    batch_cpu=batch_cpu,
                    sample_idx=j,
                    sample_out=sample_out,
                    src_bond=src_bond,
                    gt_bond=gt_bond,
                    bond_score=bond_score,
                    active=active,
                    gt_canon=gt_canon,
                    decode_cache=decode_cache,
                )
                stoch_eval = _eval_ranked_pool(
                    dedup_df=dedup_df,
                    gt_canon=gt_canon,
                    official_correct=official_correct,
                    official_canon=official_canon,
                )
                eval_rows.append(
                    {
                        "direction": direction_norm,
                        "split": split,
                        "sample_id": sample_id,
                        "setting": setting_name,
                        "top_M_edges": int(top_m_edges),
                        "temperature": float(temperature),
                        "num_samples_per_reaction": int(num_samples),
                        "official_top1_exact_match": int(bool(official_correct)),
                        "deterministic_ranked_top1": int(det_eval["ranked_top1_exact_match"]),
                        "deterministic_top3": int(det_eval["top3_exact_match"]),
                        "deterministic_top5": int(det_eval["top5_exact_match"]),
                        "deterministic_oracle": int(det_eval["candidate_pool_oracle"]),
                        "stochastic_ranked_top1": int(stoch_eval["ranked_top1_exact_match"]),
                        "stochastic_top3": int(stoch_eval["top3_exact_match"]),
                        "stochastic_top5": int(stoch_eval["top5_exact_match"]),
                        "stochastic_oracle": int(stoch_eval["candidate_pool_oracle"]),
                        "ranked_top1_equals_official_top1": int(stoch_eval["ranked_top1_equals_official_top1"]),
                        "oracle_top5_gap": int(stoch_eval["candidate_pool_oracle"]) - int(stoch_eval["top5_exact_match"]),
                        "gt_rank": int(stoch_eval["gt_rank"]),
                    }
                )
                pool_rows.append(
                    {
                        "direction": direction_norm,
                        "split": split,
                        "sample_id": sample_id,
                        "setting": setting_name,
                        "top_M_edges": int(top_m_edges),
                        "temperature": float(temperature),
                        "num_samples_per_reaction": int(num_samples),
                        "raw_sampled_candidates": int(len(stoch_candidates)),
                        "raw_combined_candidates": int(len(combined)),
                        "valid_candidates": int(cand_df["valid"].sum()) if len(cand_df) else 0,
                        "unique_candidates": int(len(dedup_df)),
                        "gt_in_pool": int(stoch_eval["candidate_pool_oracle"]),
                        "official_top1_in_pool": 1,
                        "official_top1_valid_after_canonicalization": int(bool(official_valid)),
                        "generation_failure_count": int(failures + det_failures),
                    }
                )
                if int(stoch_eval["candidate_pool_oracle"]) == 0:
                    edge_pool = _top_edge_pool(
                        src_bond=src_bond,
                        bond_score=bond_score,
                        active=active,
                        top_m_edges=top_m_edges,
                    )
                    row = _missing_gt_row(
                        sample_id=sample_id,
                        src_bond=src_bond,
                        gt_bond=gt_bond,
                        selected_edges={(int(r["i"]), int(r["j"])) for r in edge_pool},
                        max_edit_size=4,
                    )
                    row.update(
                        {
                            "direction": direction_norm,
                            "split": split,
                            "setting": setting_name,
                            "top_M_edges": int(top_m_edges),
                            "temperature": float(temperature),
                            "num_samples_per_reaction": int(num_samples),
                        }
                    )
                    missing_rows.append(row)
        offset += bsz

    elapsed = float(time.perf_counter() - start_time)
    meta = pd.DataFrame(
        [
            {
                "direction": direction_norm,
                "split": split,
                "n": int(len(selected_ids)),
                "num_settings": int(len(settings)),
                "runtime_seconds": elapsed,
                "seconds_per_reaction_setting": elapsed / max(1, int(len(selected_ids)) * int(len(settings))),
            }
        ]
    )
    return {
        "eval_per_sample": pd.DataFrame(eval_rows),
        "candidate_pool_stats": pd.DataFrame(pool_rows),
        "missing_gt_cases": pd.DataFrame(missing_rows),
        "runtime": meta,
    }


def _aggregate_stochastic_eval(eval_df: pd.DataFrame, pool_df: pd.DataFrame, runtime_df: pd.DataFrame) -> pd.DataFrame:
    if len(eval_df) == 0:
        return pd.DataFrame()
    metrics = (
        eval_df.groupby(["direction", "split", "setting", "top_M_edges", "temperature", "num_samples_per_reaction"], as_index=False)
        .agg(
            n=("sample_id", "count"),
            official_top1=("official_top1_exact_match", "mean"),
            deterministic_ranked_top1=("deterministic_ranked_top1", "mean"),
            deterministic_top3=("deterministic_top3", "mean"),
            deterministic_top5=("deterministic_top5", "mean"),
            deterministic_oracle=("deterministic_oracle", "mean"),
            stochastic_ranked_top1=("stochastic_ranked_top1", "mean"),
            stochastic_top3=("stochastic_top3", "mean"),
            stochastic_top5=("stochastic_top5", "mean"),
            stochastic_oracle=("stochastic_oracle", "mean"),
            ranked_top1_equals_official=("ranked_top1_equals_official_top1", "mean"),
            oracle_top5_gap=("oracle_top5_gap", "mean"),
        )
    )
    pool = (
        pool_df.groupby(["setting"], as_index=False)
        .agg(
            avg_raw_sampled_candidates=("raw_sampled_candidates", "mean"),
            avg_valid_candidates=("valid_candidates", "mean"),
            avg_unique_candidates=("unique_candidates", "mean"),
            gt_in_pool_rate=("gt_in_pool", "mean"),
            generation_failures=("generation_failure_count", "sum"),
        )
    )
    out = metrics.merge(pool, on="setting", how="left")
    runtime_seconds = float(runtime_df["runtime_seconds"].iloc[0]) if len(runtime_df) else float("nan")
    n_settings = max(1, int(len(out)))
    out["runtime_seconds_total_run"] = runtime_seconds
    out["runtime_seconds_est_per_setting"] = runtime_seconds / n_settings
    return out.sort_values(["stochastic_top5", "stochastic_oracle", "setting"], ascending=[False, False, True])


def _stochastic_settings_from_args(args: argparse.Namespace) -> List[Tuple[int, float, int]]:
    settings = []
    for top_m in _parse_int_values(args.stochastic_top_m_values):
        for temperature in _parse_float_values(args.stochastic_temperatures):
            for num_samples in _parse_int_values(args.stochastic_num_samples_values):
                settings.append((int(top_m), float(temperature), int(num_samples)))
    return settings


def write_stochastic_outputs(
    *,
    out_dir: Path,
    args: argparse.Namespace,
    smoke_outputs: Dict[str, pd.DataFrame],
    sensitivity_outputs: Dict[str, pd.DataFrame],
    full_outputs: Dict[str, pd.DataFrame] | None,
) -> None:
    smoke_metrics = _aggregate_stochastic_eval(
        smoke_outputs["eval_per_sample"], smoke_outputs["candidate_pool_stats"], smoke_outputs["runtime"]
    )
    sensitivity_metrics = _aggregate_stochastic_eval(
        sensitivity_outputs["eval_per_sample"], sensitivity_outputs["candidate_pool_stats"], sensitivity_outputs["runtime"]
    )
    full_metrics = (
        _aggregate_stochastic_eval(full_outputs["eval_per_sample"], full_outputs["candidate_pool_stats"], full_outputs["runtime"])
        if full_outputs is not None
        else pd.DataFrame()
    )

    main_metrics = full_metrics if len(full_metrics) else smoke_metrics
    main_metrics.to_csv(out_dir / "stochastic_topk_eval_metrics.csv", index=False)
    sensitivity_metrics.to_csv(out_dir / "stochastic_topk_sensitivity_metrics.csv", index=False)

    pool_frames = []
    for label, outputs in [("smoke", smoke_outputs), ("sensitivity", sensitivity_outputs), ("full", full_outputs)]:
        if outputs is None:
            continue
        df = outputs["candidate_pool_stats"].copy()
        df["run_scope"] = label
        pool_frames.append(df)
    pd.concat(pool_frames, ignore_index=True).to_csv(out_dir / "stochastic_candidate_pool_stats.csv", index=False)

    missing_frames = []
    for label, outputs in [("smoke", smoke_outputs), ("sensitivity", sensitivity_outputs), ("full", full_outputs)]:
        if outputs is None:
            continue
        df = outputs["missing_gt_cases"].copy()
        df["run_scope"] = label
        missing_frames.append(df)
    if missing_frames:
        pd.concat(missing_frames, ignore_index=True).to_csv(out_dir / "stochastic_missing_gt_cases.csv", index=False)
    else:
        pd.DataFrame().to_csv(out_dir / "stochastic_missing_gt_cases.csv", index=False)

    rows = []
    for _, r in sensitivity_metrics.head(12).iterrows():
        rows.append(
            [
                r["setting"],
                int(r["n"]),
                f"{r['official_top1']:.4f}",
                f"{r['deterministic_top5']:.4f}",
                f"{r['deterministic_oracle']:.4f}",
                f"{r['stochastic_top5']:.4f}",
                f"{r['stochastic_oracle']:.4f}",
                f"{r['avg_unique_candidates']:.2f}",
                f"{r['runtime_seconds_est_per_setting']:.1f}",
            ]
        )
    _write_text(
        out_dir / "stochastic_topk_summary.md",
        "\n".join(
            [
                "# Stochastic Top-k Summary",
                "",
                "- Scope: RETRO-first stochastic graph candidate augmentation on trusted USPTO-50K H5.",
                "- Candidate sampling: top-M active atom pairs by decoder edit/reconstruction evidence; edge sets sampled without replacement with softmax(score / T); edit-set size sampled uniformly from {1,2,3,4}.",
                "- Final pool includes source/no-edit, official deterministic argmax, deterministic candidates, and stochastic sampled candidates.",
                "- Ranking uses the existing full decoder reconstruction score. It is not a probability or likelihood.",
                "",
                markdown_table(
                    [
                        "setting",
                        "n",
                        "official_top1",
                        "det_top5",
                        "det_oracle",
                        "stoch_top5",
                        "stoch_oracle",
                        "avg_unique",
                        "runtime_s_per_setting",
                    ],
                    rows,
                ),
            ]
        ),
    )

    best = main_metrics.iloc[0] if len(main_metrics) else sensitivity_metrics.iloc[0]
    oracle_improve = float(best["stochastic_oracle"] - best["deterministic_oracle"])
    top5_improve = float(best["stochastic_top5"] - best["deterministic_top5"])
    if oracle_improve > 0.005 and top5_improve <= 0.005:
        bottleneck = "ranking/scoring is the bottleneck: stochastic sampling improves coverage more than ranked top-5."
    elif oracle_improve <= 0.005:
        bottleneck = "candidate generation remains the bottleneck: stochastic sampling does not materially improve pool coverage."
    else:
        bottleneck = "both candidate coverage and ranked top-5 improve under stochastic augmentation."
    recommendation = "appendix/internal sanity only; do not use as main-paper leaderboard claim."
    _write_text(
        out_dir / "stochastic_topk_final_note.md",
        "\n".join(
            [
                "# Stochastic Top-k Final Note",
                "",
                f"Best reported setting: `{best['setting']}` on n=`{int(best['n'])}`.",
                f"1. Candidate-pool oracle improvement: deterministic `{best['deterministic_oracle']:.4f}` -> stochastic `{best['stochastic_oracle']:.4f}` (delta `{oracle_improve:.4f}`).",
                f"2. Ranked top-5 improvement: deterministic `{best['deterministic_top5']:.4f}` -> stochastic `{best['stochastic_top5']:.4f}` (delta `{top5_improve:.4f}`).",
                f"3. Bottleneck read: {bottleneck}",
                f"4. Reporting recommendation: {recommendation}",
                "5. Caveats: this is non-AR graph enumeration, not SMILES beam search; reconstruction score is not calibrated likelihood; comparisons to SMILES beam top-k are not apples-to-apples; mechanistic analyses remain based on official deterministic top-1.",
            ]
        ),
    )


def _candidate_from_decoded(
    decoded: Dict[str, torch.Tensor],
    sample_idx: int,
    *,
    candidate_id: str,
    origin: str,
) -> Candidate:
    return Candidate(
        candidate_id=candidate_id,
        origin=origin,
        edits=tuple(),
        bond=decoded["bond"][sample_idx].detach().cpu().numpy().astype(np.int16),
        element=decoded["element"][sample_idx].detach().cpu().numpy().astype(np.int16)
        if "element" in decoded
        else None,
        aroma=decoded["aroma"][sample_idx].detach().cpu().numpy().astype(np.int16)
        if "aroma" in decoded
        else None,
        charge=decoded["charge"][sample_idx].detach().cpu().numpy().astype(np.int16)
        if "charge" in decoded
        else None,
        export_padding_mask=decoded["export_padding_mask"][sample_idx].detach().cpu().numpy().astype(np.int16)
        if "export_padding_mask" in decoded
        else None,
    )


def _masked_noise_like(
    reference_bld: torch.Tensor,
    flow_mask_bld: torch.Tensor,
    residual_bld: torch.Tensor,
    sigma: float,
    generator: torch.Generator,
) -> torch.Tensor:
    noise = torch.randn(
        reference_bld.shape,
        generator=generator,
        device=reference_bld.device,
        dtype=reference_bld.dtype,
    )
    mask = flow_mask_bld.to(device=reference_bld.device, dtype=reference_bld.dtype)
    noise = noise * mask
    residual = residual_bld.to(device=reference_bld.device, dtype=reference_bld.dtype) * mask
    noise_norm = noise.square().sum(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)
    residual_norm = residual.square().sum(dim=(1, 2), keepdim=True).sqrt()
    return noise / noise_norm * residual_norm * float(sigma)


@torch.no_grad()
def _decode_dosage_candidates(
    *,
    state: Dict[str, Any],
    alphas: Sequence[float],
) -> Dict[float, Dict[str, torch.Tensor]]:
    smid = state["s0_bld"] + state["delta_parallel_bld"]
    out: Dict[float, Dict[str, torch.Tensor]] = {}
    for alpha in alphas:
        endpoint = smid + float(alpha) * state["delta_perp_bld"]
        decoded = _decode_endpoint_state_with_scores(state, endpoint)
        out[float(alpha)] = {k: v.detach().cpu() for k, v in decoded.items() if isinstance(v, torch.Tensor)}
    return out


@torch.no_grad()
def _decode_gaussian_candidates(
    *,
    state: Dict[str, Any],
    sigma: float,
    num_samples: int,
    seed: int,
) -> List[Dict[str, torch.Tensor]]:
    device = state["s1_bld"].device
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    outs: List[Dict[str, torch.Tensor]] = []
    for _ in range(int(num_samples)):
        perturb = _masked_noise_like(
            state["s1_bld"],
            state["flow_mask_bld"],
            state["delta_perp_bld"],
            sigma=float(sigma),
            generator=generator,
        )
        decoded = _decode_endpoint_state_with_scores(state, state["s1_bld"] + perturb)
        outs.append({k: v.detach().cpu() for k, v in decoded.items() if isinstance(v, torch.Tensor)})
    return outs


def _latent_settings_from_args(args: argparse.Namespace) -> List[Tuple[float, int]]:
    return [
        (float(sigma), int(n))
        for sigma in _parse_float_values(args.latent_perturb_sigmas)
        for n in _parse_int_values(args.latent_perturb_gaussian_samples_values)
    ]


def process_latent_perturb_candidates(
    *,
    model: torch.nn.Module,
    dataset,
    selected_ids: Sequence[int],
    device: torch.device,
    direction: str,
    split: str,
    batch_size: int,
    deterministic_top_m_edges: int,
    deterministic_max_edit_size: int,
    deterministic_beam_size: int,
    max_candidates_per_sample: int,
    orders_per_edge: int,
    alphas: Sequence[float],
    gaussian_settings: Sequence[Tuple[float, int]],
    seed: int,
    desc: str,
) -> Dict[str, pd.DataFrame]:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    direction_norm = str(direction).lower()
    if direction_norm != "retro":
        raise ValueError("Latent perturbation sanity is RETRO-only.")
    keys = _direction_keys(direction_norm)
    eval_rows: List[Dict[str, Any]] = []
    pool_rows: List[Dict[str, Any]] = []
    offset = 0
    model.eval()
    start_time = time.perf_counter()

    for batch_raw in tqdm(loader, desc=desc):
        batch_cpu = _batch_to_cpu(batch_raw)
        batch = _move_batch_to_device(batch_raw, device)
        state = _extract_direction_state(model, batch, direction=direction_norm)
        s1_decoded = _decode_endpoint_state_with_scores(state, state["s1_bld"])
        sample_out = {k: v.detach().cpu() for k, v in s1_decoded.items() if isinstance(v, torch.Tensor)}
        dosage_decoded = _decode_dosage_candidates(state=state, alphas=alphas)
        gaussian_decoded: Dict[Tuple[float, int], List[Dict[str, torch.Tensor]]] = {}
        for sigma, num_samples in gaussian_settings:
            gaussian_decoded[(float(sigma), int(num_samples))] = _decode_gaussian_candidates(
                state=state,
                sigma=float(sigma),
                num_samples=int(num_samples),
                seed=int(seed) + offset * 7919 + int(round(float(sigma) * 100000)) + int(num_samples) * 17,
            )

        bsz = int(batch_cpu["rxn_type"].shape[0])
        for j in range(bsz):
            sample_id = int(selected_ids[offset + j])
            src_bond = batch_cpu[keys["decode_src_bond"]][j].numpy().astype(np.int16)
            gt_bond = batch_cpu["src_bond"][j].numpy().astype(np.int16)
            official_bond = sample_out["bond"][j].numpy().astype(np.int16)
            bond_score = sample_out["bond_score"][j].numpy().astype(np.float64)
            active = sample_out["element"][j].numpy() > 0
            gt_smiles, _src_smiles = _gt_and_src_smiles(batch_cpu, j, direction_norm)
            gt_canon = _canonical_frag_string(gt_smiles)
            official_smiles, official_valid, official_canon = _decode_candidate_smiles(
                direction=direction_norm,
                batch_cpu=batch_cpu,
                sample_idx=j,
                sample_out=sample_out,
                bond_np=official_bond,
            )
            official_correct = compare_reaction_prediction(
                official_smiles,
                gt_smiles,
                direction=direction_norm,
                forward_policy="official",
            )
            decode_cache: Dict[bytes, Tuple[str, bool, str]] = {}

            det_ops = _edge_operations(
                src_bond=src_bond,
                bond_score=bond_score,
                active=active,
                top_m_edges=deterministic_top_m_edges,
                orders_per_edge=orders_per_edge,
            )
            det_candidates = (
                [_source_candidate(src_bond), _official_candidate(src_bond, official_bond)]
                + _beam_candidates(
                    src_bond=src_bond,
                    ops=det_ops,
                    max_edit_size=deterministic_max_edit_size,
                    beam_size=deterministic_beam_size,
                    max_candidates=max_candidates_per_sample,
                )
            )
            dosage_candidates = [
                _candidate_from_decoded(
                    decoded,
                    j,
                    candidate_id=f"dosage_alpha_{alpha:g}",
                    origin=f"latent_dosage_alpha_{alpha:g}",
                )
                for alpha, decoded in dosage_decoded.items()
            ]

            _det_df, det_dedup, det_failures = _candidate_records_for_pool(
                candidates=det_candidates,
                direction=direction_norm,
                split=split,
                sample_id=sample_id,
                batch_cpu=batch_cpu,
                sample_idx=j,
                sample_out=sample_out,
                src_bond=src_bond,
                gt_bond=gt_bond,
                bond_score=bond_score,
                active=active,
                gt_canon=gt_canon,
                decode_cache=decode_cache,
            )
            _dos_df, dosage_dedup, dosage_failures = _candidate_records_for_pool(
                candidates=list(det_candidates) + dosage_candidates,
                direction=direction_norm,
                split=split,
                sample_id=sample_id,
                batch_cpu=batch_cpu,
                sample_idx=j,
                sample_out=sample_out,
                src_bond=src_bond,
                gt_bond=gt_bond,
                bond_score=bond_score,
                active=active,
                gt_canon=gt_canon,
                decode_cache=decode_cache,
            )
            det_eval = _eval_ranked_pool(
                dedup_df=det_dedup,
                gt_canon=gt_canon,
                official_correct=official_correct,
                official_canon=official_canon,
            )
            dosage_eval = _eval_ranked_pool(
                dedup_df=dosage_dedup,
                gt_canon=gt_canon,
                official_correct=official_correct,
                official_canon=official_canon,
            )

            for sigma, num_samples in gaussian_settings:
                setting_name = f"sigma{float(sigma):g}_N{int(num_samples)}"
                gaussian_candidates = [
                    _candidate_from_decoded(
                        decoded,
                        j,
                        candidate_id=f"gaussian_sigma_{float(sigma):g}_{draw_idx}",
                        origin=f"latent_gaussian_sigma_{float(sigma):g}",
                    )
                    for draw_idx, decoded in enumerate(gaussian_decoded[(float(sigma), int(num_samples))])
                ]
                _gau_df, gaussian_dedup, gaussian_failures = _candidate_records_for_pool(
                    candidates=list(det_candidates) + gaussian_candidates,
                    direction=direction_norm,
                    split=split,
                    sample_id=sample_id,
                    batch_cpu=batch_cpu,
                    sample_idx=j,
                    sample_out=sample_out,
                    src_bond=src_bond,
                    gt_bond=gt_bond,
                    bond_score=bond_score,
                    active=active,
                    gt_canon=gt_canon,
                    decode_cache=decode_cache,
                )
                _all_df, all_dedup, all_failures = _candidate_records_for_pool(
                    candidates=list(det_candidates) + dosage_candidates + gaussian_candidates,
                    direction=direction_norm,
                    split=split,
                    sample_id=sample_id,
                    batch_cpu=batch_cpu,
                    sample_idx=j,
                    sample_out=sample_out,
                    src_bond=src_bond,
                    gt_bond=gt_bond,
                    bond_score=bond_score,
                    active=active,
                    gt_canon=gt_canon,
                    decode_cache=decode_cache,
                )
                gaussian_eval = _eval_ranked_pool(
                    dedup_df=gaussian_dedup,
                    gt_canon=gt_canon,
                    official_correct=official_correct,
                    official_canon=official_canon,
                )
                all_eval = _eval_ranked_pool(
                    dedup_df=all_dedup,
                    gt_canon=gt_canon,
                    official_correct=official_correct,
                    official_canon=official_canon,
                )

                eval_rows.append(
                    {
                        "direction": direction_norm,
                        "split": split,
                        "sample_id": sample_id,
                        "setting": setting_name,
                        "sigma": float(sigma),
                        "gaussian_samples": int(num_samples),
                        "official_top1_exact_match": int(bool(official_correct)),
                        "deterministic_top5": int(det_eval["top5_exact_match"]),
                        "deterministic_oracle": int(det_eval["candidate_pool_oracle"]),
                        "dosage_top5": int(dosage_eval["top5_exact_match"]),
                        "dosage_oracle": int(dosage_eval["candidate_pool_oracle"]),
                        "gaussian_top5": int(gaussian_eval["top5_exact_match"]),
                        "gaussian_oracle": int(gaussian_eval["candidate_pool_oracle"]),
                        "all_perturb_top5": int(all_eval["top5_exact_match"]),
                        "all_perturb_oracle": int(all_eval["candidate_pool_oracle"]),
                        "all_oracle_top5_gap": int(all_eval["candidate_pool_oracle"]) - int(all_eval["top5_exact_match"]),
                    }
                )
                for pool_name, dedup, raw_count, failures, eval_payload in (
                    ("deterministic", det_dedup, len(det_candidates), det_failures, det_eval),
                    ("dosage", dosage_dedup, len(det_candidates) + len(dosage_candidates), dosage_failures, dosage_eval),
                    ("gaussian", gaussian_dedup, len(det_candidates) + len(gaussian_candidates), gaussian_failures, gaussian_eval),
                    ("all_perturb", all_dedup, len(det_candidates) + len(dosage_candidates) + len(gaussian_candidates), all_failures, all_eval),
                ):
                    pool_rows.append(
                        {
                            "direction": direction_norm,
                            "split": split,
                            "sample_id": sample_id,
                            "setting": setting_name,
                            "pool_name": pool_name,
                            "sigma": float(sigma),
                            "gaussian_samples": int(num_samples),
                            "raw_candidates": int(raw_count),
                            "unique_candidates": int(len(dedup)),
                            "valid_rate": float(dedup["valid"].mean()) if len(dedup) else 0.0,
                            "gt_in_pool": int(eval_payload["candidate_pool_oracle"]),
                            "top5_hit": int(eval_payload["top5_exact_match"]),
                            "official_top1_valid_after_canonicalization": int(bool(official_valid)),
                            "generation_failure_count": int(failures),
                        }
                    )
        offset += bsz

    elapsed = float(time.perf_counter() - start_time)
    return {
        "eval_per_sample": pd.DataFrame(eval_rows),
        "candidate_pool_stats": pd.DataFrame(pool_rows),
        "runtime": pd.DataFrame(
            [
                {
                    "direction": direction_norm,
                    "split": split,
                    "n": int(len(selected_ids)),
                    "num_settings": int(len(gaussian_settings)),
                    "runtime_seconds": elapsed,
                    "seconds_per_reaction_setting": elapsed / max(1, int(len(selected_ids)) * int(len(gaussian_settings))),
                }
            ]
        ),
    }


def _aggregate_latent_eval(outputs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    eval_df = outputs["eval_per_sample"]
    pool_df = outputs["candidate_pool_stats"]
    runtime_df = outputs["runtime"]
    if len(eval_df) == 0:
        return pd.DataFrame()
    metrics = (
        eval_df.groupby(["direction", "split", "setting", "sigma", "gaussian_samples"], as_index=False)
        .agg(
            n=("sample_id", "count"),
            official_top1=("official_top1_exact_match", "mean"),
            deterministic_top5=("deterministic_top5", "mean"),
            deterministic_oracle=("deterministic_oracle", "mean"),
            dosage_top5=("dosage_top5", "mean"),
            dosage_oracle=("dosage_oracle", "mean"),
            gaussian_top5=("gaussian_top5", "mean"),
            gaussian_oracle=("gaussian_oracle", "mean"),
            all_perturb_top5=("all_perturb_top5", "mean"),
            all_perturb_oracle=("all_perturb_oracle", "mean"),
            all_oracle_top5_gap=("all_oracle_top5_gap", "mean"),
        )
    )
    pool = (
        pool_df.groupby(["setting", "pool_name"], as_index=False)
        .agg(
            avg_unique_valid_candidates=("unique_candidates", "mean"),
            avg_valid_rate=("valid_rate", "mean"),
            gt_in_pool_rate=("gt_in_pool", "mean"),
        )
        .pivot(index="setting", columns="pool_name", values=["avg_unique_valid_candidates", "avg_valid_rate", "gt_in_pool_rate"])
    )
    pool.columns = [f"{a}_{b}" for a, b in pool.columns]
    pool = pool.reset_index()
    out = metrics.merge(pool, on="setting", how="left")
    runtime_seconds = float(runtime_df["runtime_seconds"].iloc[0]) if len(runtime_df) else float("nan")
    n_settings = max(1, int(len(out)))
    out["runtime_seconds_total_run"] = runtime_seconds
    out["runtime_seconds_est_per_setting"] = runtime_seconds / n_settings
    return out.sort_values(["all_perturb_oracle", "all_perturb_top5", "setting"], ascending=[False, False, True])


def write_latent_perturb_outputs(
    *,
    out_dir: Path,
    smoke_outputs: Dict[str, pd.DataFrame],
    sensitivity_outputs: Dict[str, pd.DataFrame],
    full_outputs: Dict[str, pd.DataFrame] | None,
    full_skipped_reason: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    smoke_metrics = _aggregate_latent_eval(smoke_outputs)
    sensitivity_metrics = _aggregate_latent_eval(sensitivity_outputs)
    full_metrics = _aggregate_latent_eval(full_outputs) if full_outputs is not None else pd.DataFrame()
    main_metrics = full_metrics if len(full_metrics) else sensitivity_metrics
    main_metrics.to_csv(out_dir / "latent_perturb_topk_metrics.csv", index=False)
    sensitivity_metrics.to_csv(out_dir / "latent_perturb_sensitivity_metrics.csv", index=False)

    pool_frames = []
    for scope, outputs in (("smoke", smoke_outputs), ("sensitivity", sensitivity_outputs), ("full", full_outputs)):
        if outputs is None:
            continue
        df = outputs["candidate_pool_stats"].copy()
        df["run_scope"] = scope
        pool_frames.append(df)
    pd.concat(pool_frames, ignore_index=True).to_csv(out_dir / "latent_perturb_candidate_pool_stats.csv", index=False)

    rows = []
    for _, r in sensitivity_metrics.head(12).iterrows():
        rows.append(
            [
                r["setting"],
                int(r["n"]),
                f"{r['official_top1']:.4f}",
                f"{r['deterministic_top5']:.4f}",
                f"{r['deterministic_oracle']:.4f}",
                f"{r['dosage_top5']:.4f}",
                f"{r['dosage_oracle']:.4f}",
                f"{r['gaussian_top5']:.4f}",
                f"{r['gaussian_oracle']:.4f}",
                f"{r['all_perturb_top5']:.4f}",
                f"{r['all_perturb_oracle']:.4f}",
                f"{r['runtime_seconds_est_per_setting']:.1f}",
            ]
        )
    _write_text(
        out_dir / "latent_perturb_sensitivity_summary.md",
        "\n".join(
            [
                "# Latent Perturbation Sensitivity Summary",
                "",
                "- Scope: RETRO-only latent perturbation candidate augmentation on trusted USPTO-50K H5.",
                "- Dosage states: `Smid + alpha * Delta_z_perp`.",
                "- Gaussian states: `S1 + sigma * noise`, with noise norm scaled relative to per-sample `||Delta_z_perp||`.",
                "- Residual-subspace perturbation was skipped because no stable residual PCA basis is part of the existing top-k pipeline.",
                "- Ranking uses the existing S1 decoder reconstruction score; it is not a probability or likelihood.",
                "",
                markdown_table(
                    [
                        "setting",
                        "n",
                        "official_top1",
                        "det_top5",
                        "det_oracle",
                        "dosage_top5",
                        "dosage_oracle",
                        "gauss_top5",
                        "gauss_oracle",
                        "all_top5",
                        "all_oracle",
                        "runtime_s_per_setting",
                    ],
                    rows,
                ),
            ]
        ),
    )

    best = main_metrics.iloc[0] if len(main_metrics) else sensitivity_metrics.iloc[0]
    oracle_improve = float(best["all_perturb_oracle"] - best["deterministic_oracle"])
    top5_improve = float(best["all_perturb_top5"] - best["deterministic_top5"])
    edge_sampling_note = "stochastic edge-sampling comparison unavailable in this output directory."
    edge_metrics_path = STOCHASTIC_OUT_DIR / "stochastic_topk_eval_metrics.csv"
    if edge_metrics_path.exists():
        edge_metrics = pd.read_csv(edge_metrics_path)
        if len(edge_metrics):
            edge_best = edge_metrics.iloc[0]
            edge_oracle_delta = float(edge_best["stochastic_oracle"] - edge_best["deterministic_oracle"])
            edge_top5_delta = float(edge_best["stochastic_top5"] - edge_best["deterministic_top5"])
            edge_sampling_note = (
                f"latent oracle delta `{oracle_improve:.4f}` vs stochastic edge-sampling delta "
                f"`{edge_oracle_delta:.4f}`; latent top-5 delta `{top5_improve:.4f}` vs edge-sampling "
                f"top-5 delta `{edge_top5_delta:.4f}`."
            )
    if oracle_improve > 0.005 and top5_improve <= 0.005:
        bottleneck = "ranking/scoring is the bottleneck: latent perturbation improves coverage more than ranked top-5."
    elif oracle_improve <= 0.005:
        bottleneck = "non-AR top-k candidate generation remains weak: latent perturbation does not materially improve pool coverage."
    else:
        bottleneck = "latent perturbation improves both coverage and ranked top-5, but this remains a sanity protocol."
    _write_text(
        out_dir / "latent_perturb_topk_final_note.md",
        "\n".join(
            [
                "# Latent Perturbation Top-k Final Note",
                "",
                f"Best reported setting: `{best['setting']}` on n=`{int(best['n'])}`.",
                f"1. Candidate-pool oracle vs deterministic: `{best['deterministic_oracle']:.4f}` -> `{best['all_perturb_oracle']:.4f}` (delta `{oracle_improve:.4f}`).",
                f"2. Ranked top-5 vs deterministic: `{best['deterministic_top5']:.4f}` -> `{best['all_perturb_top5']:.4f}` (delta `{top5_improve:.4f}`).",
                f"3. Edge-sampling comparison: {edge_sampling_note}",
                f"4. Bottleneck read: {bottleneck}",
                f"5. Full-test policy: {full_skipped_reason}",
                "6. Recommendation: top-k should remain appendix/internal sanity only, not a leaderboard claim.",
                "7. Caveats: latent perturbation candidates are not SMILES beam search; decoder reconstruction score is not calibrated likelihood; main mechanistic analyses still use official deterministic top-1.",
            ]
        ),
    )
    return smoke_metrics, sensitivity_metrics, full_metrics


def _parse_base_states(text: str) -> List[str]:
    allowed = {"S0": "S0", "SMID": "Smid", "S1": "S1"}
    out: List[str] = []
    for raw in str(text or "").split(","):
        key = raw.strip()
        if not key:
            continue
        norm = key.upper()
        if norm not in allowed:
            raise ValueError(f"Unsupported Gaussian v2 base state `{key}`. Expected S0, Smid, or S1.")
        value = allowed[norm]
        if value not in out:
            out.append(value)
    return out


def _base_state_bld(state: Dict[str, Any], base_state: str) -> torch.Tensor:
    name = str(base_state)
    if name == "S0":
        return state["s0_bld"]
    if name == "Smid":
        return state["s0_bld"] + state["delta_parallel_bld"]
    if name == "S1":
        return state["s1_bld"]
    raise ValueError(f"Unsupported Gaussian v2 base state `{base_state}`.")


def _expand_decoder_state_batch_major(state: Dict[str, Any], repeats: int) -> Dict[str, Any]:
    out = dict(state)
    r = int(repeats)
    out["anchor_enc"] = state["anchor_enc"].repeat_interleave(r, dim=1)
    for key in ("decoder_padding_mask", "decode_src_bond", "decode_src_element", "raw_src_mask", "rxn_class_ids", "dir_id"):
        value = state.get(key)
        if isinstance(value, torch.Tensor):
            out[key] = value.repeat_interleave(r, dim=0)
    return out


@torch.no_grad()
def _decode_gaussian_v2_candidates(
    *,
    state: Dict[str, Any],
    base_state: str,
    sigma_scale: float,
    num_samples: int,
    seed: int,
    chunk_size: int,
) -> List[Dict[str, torch.Tensor]]:
    base_bld = _base_state_bld(state, base_state)
    device = base_bld.device
    dtype = base_bld.dtype
    bsz = int(base_bld.shape[0])
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    outs: List[Dict[str, torch.Tensor]] = []
    remaining = int(num_samples)
    chunk = max(1, int(chunk_size))
    mask = state["flow_mask_bld"].to(device=device, dtype=dtype).unsqueeze(1)
    residual = state["delta_perp_bld"].to(device=device, dtype=dtype).unsqueeze(1) * mask
    residual_norm = residual.square().sum(dim=(2, 3), keepdim=True).sqrt()
    while remaining > 0:
        draw_count = min(chunk, remaining)
        noise = torch.randn(
            (bsz, draw_count, base_bld.shape[1], base_bld.shape[2]),
            generator=generator,
            device=device,
            dtype=dtype,
        )
        noise = noise * mask
        noise_norm = noise.square().sum(dim=(2, 3), keepdim=True).sqrt().clamp_min(1e-8)
        perturb = noise / noise_norm * residual_norm * float(sigma_scale)
        endpoint = (base_bld.unsqueeze(1) + perturb).reshape(bsz * draw_count, base_bld.shape[1], base_bld.shape[2])
        expanded_state = _expand_decoder_state_batch_major(state, draw_count)
        decoded = _decode_endpoint_state_with_scores(expanded_state, endpoint)
        for draw_idx in range(draw_count):
            per_draw: Dict[str, torch.Tensor] = {}
            for key, value in decoded.items():
                if not isinstance(value, torch.Tensor):
                    continue
                per_draw[key] = value.reshape(bsz, draw_count, *value.shape[1:])[:, draw_idx].detach().cpu()
            outs.append(per_draw)
        remaining -= draw_count
    return outs


def _gaussian_v2_setting_name(base_state: str, sigma_scale: float, num_samples: int, seed: int) -> str:
    return f"{base_state}_sigma{float(sigma_scale):g}_N{int(num_samples)}_seed{int(seed)}"


def _eval_to_rows(
    *,
    direction: str,
    split: str,
    sample_id: int,
    setting: str,
    base_state: str,
    sigma_scale: float,
    num_samples: int,
    seed: int,
    pool_variant: str,
    eval_payload: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "direction": direction,
        "split": split,
        "sample_id": int(sample_id),
        "setting": setting,
        "base_state": base_state,
        "sigma_scale": float(sigma_scale),
        "num_samples_per_reaction": int(num_samples),
        "seed": int(seed),
        "pool_variant": pool_variant,
        "official_top1_exact_match": int(eval_payload["official_top1_exact_match"]),
        "ranked_top1": int(eval_payload["ranked_top1_exact_match"]),
        "top3": int(eval_payload["top3_exact_match"]),
        "top5": int(eval_payload["top5_exact_match"]),
        "candidate_pool_oracle": int(eval_payload["candidate_pool_oracle"]),
        "oracle_top5_gap": int(eval_payload["candidate_pool_oracle"]) - int(eval_payload["top5_exact_match"]),
        "ranked_top1_equals_official_top1": int(eval_payload["ranked_top1_equals_official_top1"]),
        "gt_rank": int(eval_payload["gt_rank"]),
        "valid_rate": float(eval_payload["valid_rate"]),
        "unique_candidates": int(eval_payload["unique_candidates"]),
    }


def process_gaussian_v2_candidates(
    *,
    model: torch.nn.Module,
    dataset,
    selected_ids: Sequence[int],
    device: torch.device,
    direction: str,
    split: str,
    batch_size: int,
    deterministic_top_m_edges: int,
    deterministic_max_edit_size: int,
    deterministic_beam_size: int,
    max_candidates_per_sample: int,
    orders_per_edge: int,
    alphas: Sequence[float],
    base_states: Sequence[str],
    sigma_scales: Sequence[float],
    num_samples: int,
    seeds: Sequence[int],
    decode_chunk_size: int,
    desc: str,
) -> Dict[str, pd.DataFrame]:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    direction_norm = str(direction).lower()
    if direction_norm != "retro":
        raise ValueError("Gaussian latent noise sampling v2 is RETRO-only.")
    keys = _direction_keys(direction_norm)
    eval_rows: List[Dict[str, Any]] = []
    pool_rows: List[Dict[str, Any]] = []
    missing_rows: List[Dict[str, Any]] = []
    runtime_rows: List[Dict[str, Any]] = []
    offset = 0
    model.eval()
    run_start = time.perf_counter()

    for batch_raw in tqdm(loader, desc=desc):
        batch_cpu = _batch_to_cpu(batch_raw)
        batch = _move_batch_to_device(batch_raw, device)
        state = _extract_direction_state(model, batch, direction=direction_norm)
        s1_decoded = _decode_endpoint_state_with_scores(state, state["s1_bld"])
        sample_out = {k: v.detach().cpu() for k, v in s1_decoded.items() if isinstance(v, torch.Tensor)}
        dosage_decoded = _decode_dosage_candidates(state=state, alphas=alphas)
        bsz = int(batch_cpu["rxn_type"].shape[0])

        contexts: List[Dict[str, Any]] = []
        for j in range(bsz):
            sample_id = int(selected_ids[offset + j])
            src_bond = batch_cpu[keys["decode_src_bond"]][j].numpy().astype(np.int16)
            gt_bond = batch_cpu["src_bond"][j].numpy().astype(np.int16)
            official_bond = sample_out["bond"][j].numpy().astype(np.int16)
            bond_score = sample_out["bond_score"][j].numpy().astype(np.float64)
            active = sample_out["element"][j].numpy() > 0
            gt_smiles, _src_smiles = _gt_and_src_smiles(batch_cpu, j, direction_norm)
            gt_canon = _canonical_frag_string(gt_smiles)
            official_smiles, official_valid, official_canon = _decode_candidate_smiles(
                direction=direction_norm,
                batch_cpu=batch_cpu,
                sample_idx=j,
                sample_out=sample_out,
                bond_np=official_bond,
            )
            official_correct = compare_reaction_prediction(
                official_smiles,
                gt_smiles,
                direction=direction_norm,
                forward_policy="official",
            )
            decode_cache: Dict[bytes, Tuple[str, bool, str]] = {}
            det_ops = _edge_operations(
                src_bond=src_bond,
                bond_score=bond_score,
                active=active,
                top_m_edges=deterministic_top_m_edges,
                orders_per_edge=orders_per_edge,
            )
            det_candidates = (
                [_source_candidate(src_bond), _official_candidate(src_bond, official_bond)]
                + _beam_candidates(
                    src_bond=src_bond,
                    ops=det_ops,
                    max_edit_size=deterministic_max_edit_size,
                    beam_size=deterministic_beam_size,
                    max_candidates=max_candidates_per_sample,
                )
            )
            dosage_candidates = [
                _candidate_from_decoded(
                    decoded,
                    j,
                    candidate_id=f"dosage_alpha_{alpha:g}",
                    origin=f"latent_dosage_alpha_{alpha:g}",
                )
                for alpha, decoded in dosage_decoded.items()
            ]
            _det_df, det_dedup, det_failures = _candidate_records_for_pool(
                candidates=det_candidates,
                direction=direction_norm,
                split=split,
                sample_id=sample_id,
                batch_cpu=batch_cpu,
                sample_idx=j,
                sample_out=sample_out,
                src_bond=src_bond,
                gt_bond=gt_bond,
                bond_score=bond_score,
                active=active,
                gt_canon=gt_canon,
                decode_cache=decode_cache,
            )
            _dos_df, dosage_dedup, dosage_failures = _candidate_records_for_pool(
                candidates=list(det_candidates) + dosage_candidates,
                direction=direction_norm,
                split=split,
                sample_id=sample_id,
                batch_cpu=batch_cpu,
                sample_idx=j,
                sample_out=sample_out,
                src_bond=src_bond,
                gt_bond=gt_bond,
                bond_score=bond_score,
                active=active,
                gt_canon=gt_canon,
                decode_cache=decode_cache,
            )
            det_eval = _eval_ranked_pool(
                dedup_df=det_dedup,
                gt_canon=gt_canon,
                official_correct=official_correct,
                official_canon=official_canon,
            )
            dosage_eval = _eval_ranked_pool(
                dedup_df=dosage_dedup,
                gt_canon=gt_canon,
                official_correct=official_correct,
                official_canon=official_canon,
            )
            contexts.append(
                {
                    "j": j,
                    "sample_id": sample_id,
                    "src_bond": src_bond,
                    "gt_bond": gt_bond,
                    "bond_score": bond_score,
                    "active": active,
                    "gt_canon": gt_canon,
                    "official_valid": official_valid,
                    "official_canon": official_canon,
                    "official_correct": official_correct,
                    "decode_cache": decode_cache,
                    "det_candidates": det_candidates,
                    "dosage_candidates": dosage_candidates,
                    "det_dedup": det_dedup,
                    "dosage_dedup": dosage_dedup,
                    "det_eval": det_eval,
                    "dosage_eval": dosage_eval,
                    "det_failures": det_failures,
                    "dosage_failures": dosage_failures,
                }
            )

        for sigma_scale in sigma_scales:
            for seed in seeds:
                all_gaussian_by_sample: Dict[int, List[Candidate]] = {int(ctx["sample_id"]): [] for ctx in contexts}
                all_gaussian_failures_by_sample: Dict[int, int] = {int(ctx["sample_id"]): 0 for ctx in contexts}
                for base_idx, base_state in enumerate(base_states):
                    setting = _gaussian_v2_setting_name(base_state, float(sigma_scale), int(num_samples), int(seed))
                    setting_start = time.perf_counter()
                    decoded_draws = _decode_gaussian_v2_candidates(
                        state=state,
                        base_state=base_state,
                        sigma_scale=float(sigma_scale),
                        num_samples=int(num_samples),
                        seed=int(seed) + offset * 7919 + base_idx * 104729 + int(round(float(sigma_scale) * 1000000)),
                        chunk_size=int(decode_chunk_size),
                    )
                    runtime_rows.append(
                        {
                            "direction": direction_norm,
                            "split": split,
                            "setting": setting,
                            "base_state": base_state,
                            "sigma_scale": float(sigma_scale),
                            "num_samples_per_reaction": int(num_samples),
                            "seed": int(seed),
                            "batch_offset": int(offset),
                            "batch_size": int(bsz),
                            "runtime_seconds": float(time.perf_counter() - setting_start),
                        }
                    )
                    for ctx in contexts:
                        j = int(ctx["j"])
                        sample_id = int(ctx["sample_id"])
                        gaussian_candidates = [
                            _candidate_from_decoded(
                                decoded,
                                j,
                                candidate_id=f"gaussian_v2_{base_state}_sigma_{float(sigma_scale):g}_{draw_idx}",
                                origin=f"gaussian_v2_{base_state}_sigma_{float(sigma_scale):g}",
                            )
                            for draw_idx, decoded in enumerate(decoded_draws)
                        ]
                        all_gaussian_by_sample[sample_id].extend(gaussian_candidates)
                        _gau_df, gaussian_dedup, gaussian_failures = _candidate_records_for_pool(
                            candidates=list(ctx["det_candidates"]) + gaussian_candidates,
                            direction=direction_norm,
                            split=split,
                            sample_id=sample_id,
                            batch_cpu=batch_cpu,
                            sample_idx=j,
                            sample_out=sample_out,
                            src_bond=ctx["src_bond"],
                            gt_bond=ctx["gt_bond"],
                            bond_score=ctx["bond_score"],
                            active=ctx["active"],
                            gt_canon=ctx["gt_canon"],
                            decode_cache=ctx["decode_cache"],
                        )
                        _dg_df, dosage_gaussian_dedup, dosage_gaussian_failures = _candidate_records_for_pool(
                            candidates=list(ctx["det_candidates"]) + list(ctx["dosage_candidates"]) + gaussian_candidates,
                            direction=direction_norm,
                            split=split,
                            sample_id=sample_id,
                            batch_cpu=batch_cpu,
                            sample_idx=j,
                            sample_out=sample_out,
                            src_bond=ctx["src_bond"],
                            gt_bond=ctx["gt_bond"],
                            bond_score=ctx["bond_score"],
                            active=ctx["active"],
                            gt_canon=ctx["gt_canon"],
                            decode_cache=ctx["decode_cache"],
                        )
                        all_gaussian_failures_by_sample[sample_id] += int(gaussian_failures)
                        gaussian_eval = _eval_ranked_pool(
                            dedup_df=gaussian_dedup,
                            gt_canon=ctx["gt_canon"],
                            official_correct=ctx["official_correct"],
                            official_canon=ctx["official_canon"],
                        )
                        dosage_gaussian_eval = _eval_ranked_pool(
                            dedup_df=dosage_gaussian_dedup,
                            gt_canon=ctx["gt_canon"],
                            official_correct=ctx["official_correct"],
                            official_canon=ctx["official_canon"],
                        )
                        for pool_variant, dedup, raw_count, failures, eval_payload in (
                            ("deterministic", ctx["det_dedup"], len(ctx["det_candidates"]), ctx["det_failures"], ctx["det_eval"]),
                            (
                                "residual_dosage",
                                ctx["dosage_dedup"],
                                len(ctx["det_candidates"]) + len(ctx["dosage_candidates"]),
                                ctx["dosage_failures"],
                                ctx["dosage_eval"],
                            ),
                            ("gaussian", gaussian_dedup, len(ctx["det_candidates"]) + len(gaussian_candidates), gaussian_failures, gaussian_eval),
                            (
                                "residual_dosage_gaussian",
                                dosage_gaussian_dedup,
                                len(ctx["det_candidates"]) + len(ctx["dosage_candidates"]) + len(gaussian_candidates),
                                dosage_gaussian_failures,
                                dosage_gaussian_eval,
                            ),
                        ):
                            eval_rows.append(
                                _eval_to_rows(
                                    direction=direction_norm,
                                    split=split,
                                    sample_id=sample_id,
                                    setting=setting,
                                    base_state=base_state,
                                    sigma_scale=float(sigma_scale),
                                    num_samples=int(num_samples),
                                    seed=int(seed),
                                    pool_variant=pool_variant,
                                    eval_payload=eval_payload,
                                )
                            )
                            pool_rows.append(
                                {
                                    "direction": direction_norm,
                                    "split": split,
                                    "sample_id": sample_id,
                                    "setting": setting,
                                    "base_state": base_state,
                                    "sigma_scale": float(sigma_scale),
                                    "num_samples_per_reaction": int(num_samples),
                                    "seed": int(seed),
                                    "pool_variant": pool_variant,
                                    "raw_candidates": int(raw_count),
                                    "unique_candidates": int(len(dedup)),
                                    "valid_rate": float(dedup["valid"].mean()) if len(dedup) else 0.0,
                                    "gt_in_pool": int(eval_payload["candidate_pool_oracle"]),
                                    "top5_hit": int(eval_payload["top5_exact_match"]),
                                    "official_top1_valid_after_canonicalization": int(bool(ctx["official_valid"])),
                                    "generation_failure_count": int(failures),
                                }
                            )
                        if int(gaussian_eval["candidate_pool_oracle"]) == 0:
                            missing_rows.append(
                                {
                                    "direction": direction_norm,
                                    "split": split,
                                    "sample_id": sample_id,
                                    "setting": setting,
                                    "base_state": base_state,
                                    "sigma_scale": float(sigma_scale),
                                    "num_samples_per_reaction": int(num_samples),
                                    "seed": int(seed),
                                    "pool_variant": "gaussian",
                                    "reason": "gt_not_in_canonical_pool_after_latent_decode",
                                }
                            )

                all_setting = _gaussian_v2_setting_name("all_gaussian", float(sigma_scale), int(num_samples), int(seed))
                for ctx in contexts:
                    j = int(ctx["j"])
                    sample_id = int(ctx["sample_id"])
                    all_gaussian_candidates = all_gaussian_by_sample[sample_id]
                    _all_g_df, all_g_dedup, all_g_failures = _candidate_records_for_pool(
                        candidates=list(ctx["det_candidates"]) + all_gaussian_candidates,
                        direction=direction_norm,
                        split=split,
                        sample_id=sample_id,
                        batch_cpu=batch_cpu,
                        sample_idx=j,
                        sample_out=sample_out,
                        src_bond=ctx["src_bond"],
                        gt_bond=ctx["gt_bond"],
                        bond_score=ctx["bond_score"],
                        active=ctx["active"],
                        gt_canon=ctx["gt_canon"],
                        decode_cache=ctx["decode_cache"],
                    )
                    _all_dg_df, all_dg_dedup, all_dg_failures = _candidate_records_for_pool(
                        candidates=list(ctx["det_candidates"]) + list(ctx["dosage_candidates"]) + all_gaussian_candidates,
                        direction=direction_norm,
                        split=split,
                        sample_id=sample_id,
                        batch_cpu=batch_cpu,
                        sample_idx=j,
                        sample_out=sample_out,
                        src_bond=ctx["src_bond"],
                        gt_bond=ctx["gt_bond"],
                        bond_score=ctx["bond_score"],
                        active=ctx["active"],
                        gt_canon=ctx["gt_canon"],
                        decode_cache=ctx["decode_cache"],
                    )
                    all_g_eval = _eval_ranked_pool(
                        dedup_df=all_g_dedup,
                        gt_canon=ctx["gt_canon"],
                        official_correct=ctx["official_correct"],
                        official_canon=ctx["official_canon"],
                    )
                    all_dg_eval = _eval_ranked_pool(
                        dedup_df=all_dg_dedup,
                        gt_canon=ctx["gt_canon"],
                        official_correct=ctx["official_correct"],
                        official_canon=ctx["official_canon"],
                    )
                    for pool_variant, dedup, raw_count, failures, eval_payload in (
                        (
                            "all_gaussian",
                            all_g_dedup,
                            len(ctx["det_candidates"]) + len(all_gaussian_candidates),
                            all_g_failures,
                            all_g_eval,
                        ),
                        (
                            "residual_dosage_all_gaussian",
                            all_dg_dedup,
                            len(ctx["det_candidates"]) + len(ctx["dosage_candidates"]) + len(all_gaussian_candidates),
                            all_dg_failures,
                            all_dg_eval,
                        ),
                    ):
                        eval_rows.append(
                            _eval_to_rows(
                                direction=direction_norm,
                                split=split,
                                sample_id=sample_id,
                                setting=all_setting,
                                base_state="all_gaussian",
                                sigma_scale=float(sigma_scale),
                                num_samples=int(num_samples),
                                seed=int(seed),
                                pool_variant=pool_variant,
                                eval_payload=eval_payload,
                            )
                        )
                        pool_rows.append(
                            {
                                "direction": direction_norm,
                                "split": split,
                                "sample_id": sample_id,
                                "setting": all_setting,
                                "base_state": "all_gaussian",
                                "sigma_scale": float(sigma_scale),
                                "num_samples_per_reaction": int(num_samples),
                                "seed": int(seed),
                                "pool_variant": pool_variant,
                                "raw_candidates": int(raw_count),
                                "unique_candidates": int(len(dedup)),
                                "valid_rate": float(dedup["valid"].mean()) if len(dedup) else 0.0,
                                "gt_in_pool": int(eval_payload["candidate_pool_oracle"]),
                                "top5_hit": int(eval_payload["top5_exact_match"]),
                                "official_top1_valid_after_canonicalization": int(bool(ctx["official_valid"])),
                                "generation_failure_count": int(failures),
                            }
                        )
                    if int(all_g_eval["candidate_pool_oracle"]) == 0:
                        missing_rows.append(
                            {
                                "direction": direction_norm,
                                "split": split,
                                "sample_id": sample_id,
                                "setting": all_setting,
                                "base_state": "all_gaussian",
                                "sigma_scale": float(sigma_scale),
                                "num_samples_per_reaction": int(num_samples),
                                "seed": int(seed),
                                "pool_variant": "all_gaussian",
                                "reason": "gt_not_in_canonical_pool_after_latent_decode",
                            }
                        )
        offset += bsz

    total_elapsed = float(time.perf_counter() - run_start)
    runtime_rows.append(
        {
            "direction": direction_norm,
            "split": split,
            "setting": "__total__",
            "base_state": "__total__",
            "sigma_scale": float("nan"),
            "num_samples_per_reaction": int(num_samples),
            "seed": -1,
            "batch_offset": -1,
            "batch_size": int(len(selected_ids)),
            "runtime_seconds": total_elapsed,
        }
    )
    return {
        "eval_per_sample": pd.DataFrame(eval_rows),
        "candidate_pool_stats": pd.DataFrame(pool_rows),
        "missing_gt_cases": pd.DataFrame(missing_rows),
        "runtime": pd.DataFrame(runtime_rows),
    }


def _aggregate_gaussian_v2_eval(outputs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    eval_df = outputs["eval_per_sample"]
    if len(eval_df) == 0:
        return pd.DataFrame()
    metrics = (
        eval_df.groupby(
            ["direction", "split", "setting", "base_state", "sigma_scale", "num_samples_per_reaction", "seed", "pool_variant"],
            as_index=False,
        )
        .agg(
            n=("sample_id", "count"),
            official_top1=("official_top1_exact_match", "mean"),
            ranked_top1=("ranked_top1", "mean"),
            top3=("top3", "mean"),
            top5=("top5", "mean"),
            candidate_pool_oracle=("candidate_pool_oracle", "mean"),
            oracle_top5_gap=("oracle_top5_gap", "mean"),
            ranked_top1_equals_official=("ranked_top1_equals_official_top1", "mean"),
            avg_valid_rate=("valid_rate", "mean"),
            avg_unique_valid_candidates=("unique_candidates", "mean"),
        )
    )
    runtime_df = outputs["runtime"]
    total_runtime = float(runtime_df.loc[runtime_df["setting"] == "__total__", "runtime_seconds"].sum()) if len(runtime_df) else float("nan")
    metrics["runtime_seconds_total_run"] = total_runtime
    return metrics.sort_values(["candidate_pool_oracle", "top5", "setting", "pool_variant"], ascending=[False, False, True, True])


def _gaussian_v2_baseline_row(metrics: pd.DataFrame, pool_variant: str) -> pd.Series:
    rows = metrics[metrics["pool_variant"] == pool_variant]
    if len(rows) == 0:
        raise ValueError(f"Missing Gaussian v2 pool variant `{pool_variant}`.")
    return rows.iloc[0]


def write_gaussian_v2_outputs(
    *,
    out_dir: Path,
    smoke_outputs: Dict[str, pd.DataFrame],
    sensitivity_outputs: Dict[str, pd.DataFrame],
    full_outputs: Dict[str, pd.DataFrame] | None,
    full_skipped_reason: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    smoke_metrics = _aggregate_gaussian_v2_eval(smoke_outputs)
    sensitivity_metrics = _aggregate_gaussian_v2_eval(sensitivity_outputs)
    full_metrics = _aggregate_gaussian_v2_eval(full_outputs) if full_outputs is not None else pd.DataFrame()
    main_metrics = full_metrics if len(full_metrics) else sensitivity_metrics
    main_metrics.to_csv(out_dir / "gaussian_v2_topk_eval_metrics.csv", index=False)
    sensitivity_metrics.to_csv(out_dir / "gaussian_v2_sensitivity_metrics.csv", index=False)

    pool_frames = []
    runtime_frames = []
    missing_frames = []
    for scope, outputs in (("smoke", smoke_outputs), ("sensitivity", sensitivity_outputs), ("full", full_outputs)):
        if outputs is None:
            continue
        pool = outputs["candidate_pool_stats"].copy()
        pool["run_scope"] = scope
        pool_frames.append(pool)
        runtime = outputs["runtime"].copy()
        runtime["run_scope"] = scope
        runtime_frames.append(runtime)
        missing = outputs["missing_gt_cases"].copy()
        missing["run_scope"] = scope
        missing_frames.append(missing)
    pd.concat(pool_frames, ignore_index=True).to_csv(out_dir / "gaussian_v2_candidate_pool_stats.csv", index=False)
    pd.concat(runtime_frames, ignore_index=True).to_csv(out_dir / "gaussian_v2_runtime_stats.csv", index=False)
    if missing_frames:
        pd.concat(missing_frames, ignore_index=True).to_csv(out_dir / "gaussian_v2_missing_gt_cases.csv", index=False)
    else:
        pd.DataFrame().to_csv(out_dir / "gaussian_v2_missing_gt_cases.csv", index=False)

    sens_gaussian = sensitivity_metrics[sensitivity_metrics["pool_variant"].isin(["gaussian", "all_gaussian"])].copy()
    sens_gaussian = sens_gaussian.sort_values(["candidate_pool_oracle", "top5", "setting"], ascending=[False, False, True])
    rows = []
    for _, r in sens_gaussian.head(18).iterrows():
        rows.append(
            [
                r["setting"],
                r["base_state"],
                r["pool_variant"],
                int(r["n"]),
                f"{r['official_top1']:.4f}",
                f"{r['top5']:.4f}",
                f"{r['candidate_pool_oracle']:.4f}",
                f"{r['avg_unique_valid_candidates']:.2f}",
                f"{r['avg_valid_rate']:.4f}",
            ]
        )
    _write_text(
        out_dir / "gaussian_v2_summary.md",
        "\n".join(
            [
                "# Gaussian V2 Latent Sampling Summary",
                "",
                "- Scope: RETRO-only Gaussian latent noise sampling on trusted original USPTO-50K H5.",
                "- Base states: `S0`, `Smid = S0 + Delta_z_parallel`, and `S1`.",
                "- Noise policy: per-sample residual-norm scaled Gaussian, `sigma_scale * ||Delta_z_perp_i|| * randn_unit`, under the flow mask.",
                "- Residual dosage baseline uses `Smid + alpha * Delta_z_perp`.",
                "- Ranking uses the existing decoder reconstruction score; it is not a probability or likelihood.",
                "",
                markdown_table(
                    ["setting", "base_state", "pool", "n", "official_top1", "top5", "oracle", "avg_unique", "valid_rate"],
                    rows,
                ),
            ]
        ),
    )

    det = _gaussian_v2_baseline_row(main_metrics, "deterministic")
    dosage = _gaussian_v2_baseline_row(main_metrics, "residual_dosage")
    gaussian_rows = main_metrics[main_metrics["pool_variant"].isin(["gaussian", "all_gaussian"])].copy()
    best_gaussian = gaussian_rows.sort_values(["candidate_pool_oracle", "top5", "setting"], ascending=[False, False, True]).iloc[0]
    combo_rows = main_metrics[main_metrics["pool_variant"].isin(["residual_dosage_gaussian", "residual_dosage_all_gaussian"])].copy()
    best_combo = combo_rows.sort_values(["candidate_pool_oracle", "top5", "setting"], ascending=[False, False, True]).iloc[0]
    gaussian_oracle_delta = float(best_gaussian["candidate_pool_oracle"] - det["candidate_pool_oracle"])
    gaussian_top5_delta = float(best_gaussian["top5"] - det["top5"])
    combo_vs_dosage_oracle = float(best_combo["candidate_pool_oracle"] - dosage["candidate_pool_oracle"])
    combo_vs_dosage_top5 = float(best_combo["top5"] - dosage["top5"])
    s0_best = gaussian_rows[gaussian_rows["base_state"] == "S0"].sort_values(["candidate_pool_oracle", "top5"], ascending=[False, False]).head(1)
    smid_best = gaussian_rows[gaussian_rows["base_state"] == "Smid"].sort_values(["candidate_pool_oracle", "top5"], ascending=[False, False]).head(1)
    s1_best = gaussian_rows[gaussian_rows["base_state"] == "S1"].sort_values(["candidate_pool_oracle", "top5"], ascending=[False, False]).head(1)
    base_answers = []
    for label, row_df in (("S0", s0_best), ("Smid", smid_best), ("S1", s1_best)):
        if len(row_df):
            row = row_df.iloc[0]
            base_answers.append(
                f"- {label}: best oracle `{row['candidate_pool_oracle']:.4f}`, top5 `{row['top5']:.4f}`, delta oracle vs deterministic `{float(row['candidate_pool_oracle'] - det['candidate_pool_oracle']):.4f}`."
            )
    if gaussian_oracle_delta < 0.005:
        interpretation = (
            "Gaussian noise around S0/Smid/S1 does not generate useful top-k diversity. Effective candidates arise primarily along "
            "the learned residual refinement trajectory `Smid + alpha * Delta_z_perp`, supporting a structured residual candidate manifold."
        )
    elif gaussian_oracle_delta < float(dosage["candidate_pool_oracle"] - det["candidate_pool_oracle"]):
        interpretation = "Gaussian perturbation provides minor additional diversity, but residual dosage remains the dominant useful candidate source."
    else:
        interpretation = (
            "The local latent neighborhood contains additional valid candidates beyond the residual trajectory; these remain model-internal "
            "perturbation candidates and are not comparable to SMILES beam search."
        )
    bottleneck = (
        "ranking/scoring is the bottleneck for Gaussian candidates."
        if gaussian_oracle_delta >= 0.005 and gaussian_top5_delta < 0.005
        else "Gaussian candidate generation/coverage is the main limiter."
        if gaussian_oracle_delta < 0.005
        else "Gaussian improves both coverage and ranked top-5 in this sanity protocol."
    )
    _write_text(
        out_dir / "gaussian_v2_final_note.md",
        "\n".join(
            [
                "# Gaussian V2 Top-k Final Note",
                "",
                f"Reported scope: n=`{int(det['n'])}`, split=`{det['split']}`, RETRO only.",
                f"1. Deterministic baseline: top5 `{det['top5']:.4f}`, oracle `{det['candidate_pool_oracle']:.4f}`.",
                f"2. Residual dosage baseline: top5 `{dosage['top5']:.4f}`, oracle `{dosage['candidate_pool_oracle']:.4f}`.",
                f"3. Best Gaussian result: `{best_gaussian['setting']}` / `{best_gaussian['pool_variant']}`, top5 `{best_gaussian['top5']:.4f}`, oracle `{best_gaussian['candidate_pool_oracle']:.4f}`.",
                f"4. Residual dosage + Gaussian result: `{best_combo['setting']}` / `{best_combo['pool_variant']}`, top5 `{best_combo['top5']:.4f}`, oracle `{best_combo['candidate_pool_oracle']:.4f}`.",
                f"5. Gaussian delta vs deterministic: top5 `{gaussian_top5_delta:.4f}`, oracle `{gaussian_oracle_delta:.4f}`.",
                f"6. Gaussian added beyond residual dosage: top5 `{combo_vs_dosage_top5:.4f}`, oracle `{combo_vs_dosage_oracle:.4f}`.",
                "",
                "Base-state answers:",
                *base_answers,
                "",
                f"Interpretation: {interpretation}",
                f"Bottleneck read: {bottleneck}",
                f"Full-test policy: {full_skipped_reason}",
                "Recommendation: appendix/internal sanity only; not a leaderboard claim.",
                "Caveats: Gaussian latent candidates are not SMILES beam search; decoder reconstruction score is not calibrated likelihood; comparisons to SMILES beam top-k are not apples-to-apples; mechanistic analyses remain based on official deterministic top-1.",
            ]
        ),
    )

    plot_df = sensitivity_metrics[sensitivity_metrics["pool_variant"].isin(["gaussian", "all_gaussian"])].copy()
    if len(plot_df):
        fig, ax = plt.subplots(figsize=(10, 4.8))
        for (base_state, pool_variant), sub in plot_df.groupby(["base_state", "pool_variant"]):
            sub = sub.sort_values("sigma_scale")
            label = f"{base_state}/{pool_variant}"
            ax.plot(sub["sigma_scale"], sub["candidate_pool_oracle"], marker="o", label=label)
        ax.set_xscale("log")
        ax.set_xlabel("sigma_scale")
        ax.set_ylabel("Candidate-pool oracle")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "gaussian_v2_sensitivity_plot.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    return smoke_metrics, sensitivity_metrics, full_metrics


def _s0_temperature_rows(temps: Sequence[float], samples_per_temp: int, seed: int, clip_ratio: float) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "temp": float(temp),
                "samples_per_temp": int(samples_per_temp),
                "base_seed": int(seed),
                "noise_scale": "temp/100 * per-token ||Delta_z_perp|| * unit_gaussian",
                "active_mask": "flow_mask_bld",
                "clip_ratio": float(clip_ratio),
            }
            for temp in temps
        ]
    )


@torch.no_grad()
def _decode_s0_node_noise_candidates(
    *,
    state: Dict[str, Any],
    temps: Sequence[float],
    samples_per_temp: int,
    seed: int,
    chunk_size: int,
    clip_ratio: float,
) -> Dict[float, List[Dict[str, torch.Tensor]]]:
    base = state["base"]
    direction = str(state["direction"]).lower()
    device = state["s0_bld"].device
    h0_bld = state["anchor_enc"].permute(1, 0, 2)
    mask_bld = state["flow_mask_bld"].to(device=device, dtype=h0_bld.dtype)
    residual_bld = state["delta_perp_bld"].to(device=device, dtype=h0_bld.dtype) * mask_bld
    token_residual_norm = residual_bld.square().sum(dim=-1, keepdim=True).sqrt()
    h0_token_norm = h0_bld.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    s1_bld = state["s1_bld"].to(device=device, dtype=h0_bld.dtype)
    residual_norm_sample = residual_bld.square().sum(dim=(1, 2)).sqrt().clamp_min(1e-8)
    out: Dict[float, List[Dict[str, torch.Tensor]]] = {}
    chunk = max(1, int(chunk_size))

    for temp in temps:
        temp_f = float(temp)
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed) + int(round(temp_f * 1000)) * 1009)
        decoded_rows: List[Dict[str, torch.Tensor]] = []
        remaining = int(samples_per_temp)
        draw_offset = 0
        while remaining > 0:
            draw_count = min(chunk, remaining)
            noise = torch.randn(
                (h0_bld.shape[0], draw_count, h0_bld.shape[1], h0_bld.shape[2]),
                generator=generator,
                device=device,
                dtype=h0_bld.dtype,
            )
            noise = noise * mask_bld.unsqueeze(1)
            noise_norm = noise.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
            unit = noise / noise_norm
            perturb = unit * token_residual_norm.unsqueeze(1) * (temp_f / 100.0)
            noisy_h0 = h0_bld.unsqueeze(1) + perturb
            if float(clip_ratio) > 0:
                noisy_norm = noisy_h0.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
                max_norm = h0_token_norm.unsqueeze(1) * float(clip_ratio)
                scale = torch.minimum(torch.ones_like(noisy_norm), max_norm / noisy_norm)
                noisy_h0 = torch.where(mask_bld.unsqueeze(1).bool(), noisy_h0 * scale, noisy_h0)
            flat_h0 = noisy_h0.reshape(h0_bld.shape[0] * draw_count, h0_bld.shape[1], h0_bld.shape[2])
            expanded_state = _expand_decoder_state_batch_major(state, draw_count)
            null_mask = state["decoder_padding_mask"].repeat_interleave(draw_count, dim=0)
            rxn_class_ids = (
                state["rxn_class_ids"].repeat_interleave(draw_count, dim=0)
                if isinstance(state.get("rxn_class_ids"), torch.Tensor)
                else None
            )
            z_shared, _traj = base._run_urf(
                flat_h0,
                direction=direction,
                null_mask=null_mask,
                rxn_class_ids=rxn_class_ids,
                rxn_class_debug=None,
            )
            endpoint, _adapter_debug = base._apply_task_adapter(
                z_shared,
                direction=direction,
                padding_mask=null_mask,
            )
            decoded = _decode_endpoint_state_with_scores(expanded_state, endpoint)
            endpoint_view = endpoint.reshape(h0_bld.shape[0], draw_count, h0_bld.shape[1], h0_bld.shape[2])
            distance = ((endpoint_view - s1_bld.unsqueeze(1)) * mask_bld.unsqueeze(1)).square().sum(dim=(2, 3)).sqrt()
            distance = distance / residual_norm_sample.unsqueeze(1)
            noise_ratio = (perturb.square().sum(dim=(2, 3)).sqrt() / residual_norm_sample.unsqueeze(1)).detach().cpu()
            for draw_idx in range(draw_count):
                per_draw: Dict[str, torch.Tensor] = {}
                for key, value in decoded.items():
                    if not isinstance(value, torch.Tensor):
                        continue
                    per_draw[key] = value.reshape(h0_bld.shape[0], draw_count, *value.shape[1:])[:, draw_idx].detach().cpu()
                per_draw["_source_temp"] = torch.full((h0_bld.shape[0],), temp_f, dtype=torch.float32)
                per_draw["_noise_seed"] = torch.full((h0_bld.shape[0],), draw_offset + draw_idx, dtype=torch.long)
                per_draw["_temp_norm"] = noise_ratio[:, draw_idx].float()
                per_draw["_latent_distance_from_s1"] = distance[:, draw_idx].detach().cpu().float()
                decoded_rows.append(per_draw)
            draw_offset += draw_count
            remaining -= draw_count
        out[temp_f] = decoded_rows
    return out


def _candidate_from_s0_noise_decoded(
    decoded: Dict[str, torch.Tensor],
    sample_idx: int,
    *,
    temp: float,
    draw_idx: int,
) -> Candidate:
    return Candidate(
        candidate_id=f"s0_noise_temp_{float(temp):g}_seed_{draw_idx}",
        origin=f"s0_noise_temp_{float(temp):g}",
        edits=tuple(),
        bond=decoded["bond"][sample_idx].detach().cpu().numpy().astype(np.int16),
        element=decoded["element"][sample_idx].detach().cpu().numpy().astype(np.int16),
        aroma=decoded["aroma"][sample_idx].detach().cpu().numpy().astype(np.int16),
        charge=decoded["charge"][sample_idx].detach().cpu().numpy().astype(np.int16),
        export_padding_mask=decoded["export_padding_mask"][sample_idx].detach().cpu().numpy().astype(np.int16),
        source_temp=float(temp),
        noise_seed=int(decoded.get("_noise_seed", torch.full((sample_idx + 1,), draw_idx))[sample_idx].item()),
        temp_norm=float(decoded.get("_temp_norm", torch.zeros(sample_idx + 1))[sample_idx].item()),
        latent_distance_from_s1=float(
            decoded.get("_latent_distance_from_s1", torch.zeros(sample_idx + 1))[sample_idx].item()
        ),
    )


def _s0_dedup_with_counts(cand_df: pd.DataFrame) -> pd.DataFrame:
    if len(cand_df) == 0:
        return cand_df
    valid_first = cand_df.sort_values(
        ["valid", "full_reconstruction_score", "sanitize_problem_count", "edit_size", "candidate_id"],
        ascending=[False, False, True, True, True],
        kind="mergesort",
    )
    dedup = valid_first.drop_duplicates(subset=["canonical_smiles"], keep="first").copy()
    grouped = cand_df.groupby("canonical_smiles", dropna=False).agg(
        generation_count=("candidate_id", "count"),
        min_temp_norm=("temp_norm", "min"),
        min_latent_distance_from_s1=("latent_distance_from_s1", "min"),
        min_source_temp=("source_temp", "min"),
    )
    sources = cand_df.groupby("canonical_smiles", dropna=False)["origin"].apply(lambda s: ";".join(sorted(set(map(str, s)))))
    dedup = dedup.merge(grouped, left_on="canonical_smiles", right_index=True, how="left")
    dedup = dedup.merge(sources.rename("source_origins"), left_on="canonical_smiles", right_index=True, how="left")
    dedup["generation_count"] = dedup["generation_count"].fillna(1).astype(int)
    for col in ("min_temp_norm", "min_latent_distance_from_s1", "min_source_temp"):
        dedup[col] = dedup[col].fillna(0.0).astype(float)
    return dedup


def _candidate_records_for_s0_pool(
    *,
    candidates: Sequence[Candidate],
    direction: str,
    split: str,
    sample_id: int,
    batch_cpu: Dict[str, Any],
    sample_idx: int,
    sample_out: Dict[str, torch.Tensor],
    src_bond: np.ndarray,
    gt_bond: np.ndarray,
    bond_score: np.ndarray,
    active: np.ndarray,
    gt_canon: str,
    decode_cache: Dict[bytes, Tuple[str, bool, str]],
) -> Tuple[pd.DataFrame, pd.DataFrame, int]:
    cand_df, _dedup_unused, failures = _candidate_records_for_pool(
        candidates=candidates,
        direction=direction,
        split=split,
        sample_id=sample_id,
        batch_cpu=batch_cpu,
        sample_idx=sample_idx,
        sample_out=sample_out,
        src_bond=src_bond,
        gt_bond=gt_bond,
        bond_score=bond_score,
        active=active,
        gt_canon=gt_canon,
        decode_cache=decode_cache,
    )
    return cand_df, _s0_dedup_with_counts(cand_df), failures


def _rank_s0_candidates(
    dedup_df: pd.DataFrame,
    *,
    ranking_name: str,
    beta: float,
    gamma: float,
    lambda_invalid: float,
) -> pd.DataFrame:
    ranked = dedup_df.copy()
    if len(ranked) == 0:
        ranked["rank_score"] = []
        ranked["rank"] = []
        return ranked
    base_score = ranked["full_reconstruction_score"].astype(float)
    frequency_bonus = float(beta) * np.log1p(ranked.get("generation_count", 1).astype(float))
    temp_penalty = float(gamma) * ranked.get("min_temp_norm", 0.0).astype(float)
    invalid_penalty = float(lambda_invalid) * ranked["sanitize_problem_count"].astype(float)
    if ranking_name == "reconstruction_score":
        score = base_score
    elif ranking_name == "validity_penalty":
        score = base_score - invalid_penalty
    elif ranking_name == "frequency_score":
        score = base_score + frequency_bonus
    elif ranking_name == "trajectory_proximity_score":
        score = base_score - temp_penalty
    elif ranking_name == "hybrid_score":
        score = base_score + frequency_bonus - temp_penalty - invalid_penalty
    else:
        raise ValueError(f"Unknown S0 noise ranking function `{ranking_name}`.")
    ranked["rank_score"] = score
    ranked = ranked.sort_values(
        ["rank_score", "valid", "sanitize_problem_count", "edit_size", "canonical_smiles", "candidate_id"],
        ascending=[False, False, True, True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    return ranked


def _eval_s0_ranked_pool(
    *,
    dedup_df: pd.DataFrame,
    gt_canon: str,
    official_correct: bool,
    official_canon: str,
    ranking_name: str,
    beta: float,
    gamma: float,
    lambda_invalid: float,
) -> Dict[str, Any]:
    ranked = _rank_s0_candidates(
        dedup_df,
        ranking_name=ranking_name,
        beta=beta,
        gamma=gamma,
        lambda_invalid=lambda_invalid,
    )
    if len(ranked) == 0:
        return {
            "official_top1_exact_match": int(bool(official_correct)),
            "ranked_top1_exact_match": 0,
            "top3_exact_match": 0,
            "top5_exact_match": 0,
            "top10_exact_match": 0,
            "candidate_pool_oracle": 0,
            "oracle_top5_gap": 0,
            "ranked_top1_equals_official_top1": 0,
            "gt_rank": -1,
            "valid_rate": 0.0,
            "unique_candidates": 0,
            "top1_canonical": "",
            "top1_origin": "",
        }
    top_canons = ranked["canonical_smiles"].head(10).tolist()
    rank_gt = ranked.index[ranked["canonical_smiles"] == gt_canon].tolist()
    gt_rank = int(rank_gt[0] + 1) if rank_gt and gt_canon else -1
    top1_canon = str(ranked.iloc[0]["canonical_smiles"]) if len(ranked) else ""
    top1_origin = str(ranked.iloc[0].get("origin", ""))
    oracle = int(bool(gt_canon) and gt_canon in set(dedup_df["canonical_smiles"].tolist()))
    top5 = int(bool(gt_canon) and gt_canon in top_canons[:5])
    return {
        "official_top1_exact_match": int(bool(official_correct)),
        "ranked_top1_exact_match": int(bool(gt_canon) and top1_canon == gt_canon),
        "top3_exact_match": int(bool(gt_canon) and gt_canon in top_canons[:3]),
        "top5_exact_match": top5,
        "top10_exact_match": int(bool(gt_canon) and gt_canon in top_canons[:10]),
        "candidate_pool_oracle": oracle,
        "oracle_top5_gap": int(oracle - top5),
        "ranked_top1_equals_official_top1": int(bool(top1_canon) and bool(official_canon) and top1_canon == official_canon),
        "gt_rank": gt_rank,
        "valid_rate": float(dedup_df["valid"].mean()) if len(dedup_df) else 0.0,
        "unique_candidates": int(len(dedup_df)),
        "top1_canonical": top1_canon,
        "top1_origin": top1_origin,
    }


def _s0_ranking_grid(beta_values: Sequence[float], gamma_values: Sequence[float], lambda_values: Sequence[float]) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = [
        {"ranking_name": "reconstruction_score", "beta": 0.0, "gamma": 0.0, "lambda_invalid": 0.0},
    ]
    for lam in lambda_values:
        specs.append({"ranking_name": "validity_penalty", "beta": 0.0, "gamma": 0.0, "lambda_invalid": float(lam)})
    for beta in beta_values:
        specs.append({"ranking_name": "frequency_score", "beta": float(beta), "gamma": 0.0, "lambda_invalid": 0.0})
    for gamma in gamma_values:
        specs.append({"ranking_name": "trajectory_proximity_score", "beta": 0.0, "gamma": float(gamma), "lambda_invalid": 0.0})
    for beta in beta_values:
        for gamma in gamma_values:
            for lam in lambda_values:
                specs.append(
                    {
                        "ranking_name": "hybrid_score",
                        "beta": float(beta),
                        "gamma": float(gamma),
                        "lambda_invalid": float(lam),
                    }
                )
    seen = set()
    uniq: List[Dict[str, Any]] = []
    for spec in specs:
        key = (spec["ranking_name"], float(spec["beta"]), float(spec["gamma"]), float(spec["lambda_invalid"]))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(spec)
    return uniq


def _s0_pool_eval_rows(
    *,
    direction: str,
    split: str,
    sample_id: int,
    pool_name: str,
    eval_payload: Dict[str, Any],
    spec: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "direction": direction,
        "split": split,
        "sample_id": int(sample_id),
        "pool_name": pool_name,
        "ranking_name": spec["ranking_name"],
        "beta": float(spec["beta"]),
        "gamma": float(spec["gamma"]),
        "lambda_invalid": float(spec["lambda_invalid"]),
        "official_top1_exact_match": int(eval_payload["official_top1_exact_match"]),
        "ranked_top1": int(eval_payload["ranked_top1_exact_match"]),
        "top3": int(eval_payload["top3_exact_match"]),
        "top5": int(eval_payload["top5_exact_match"]),
        "top10": int(eval_payload["top10_exact_match"]),
        "candidate_pool_oracle": int(eval_payload["candidate_pool_oracle"]),
        "oracle_top5_gap": int(eval_payload["oracle_top5_gap"]),
        "ranked_top1_equals_official_top1": int(eval_payload["ranked_top1_equals_official_top1"]),
        "gt_rank": int(eval_payload["gt_rank"]),
        "valid_rate": float(eval_payload["valid_rate"]),
        "unique_candidates": int(eval_payload["unique_candidates"]),
        "top1_origin": eval_payload.get("top1_origin", ""),
    }


def process_s0_node_noise_candidates(
    *,
    model: torch.nn.Module,
    dataset,
    selected_ids: Sequence[int],
    device: torch.device,
    direction: str,
    split: str,
    batch_size: int,
    deterministic_top_m_edges: int,
    deterministic_max_edit_size: int,
    deterministic_beam_size: int,
    max_candidates_per_sample: int,
    orders_per_edge: int,
    alphas: Sequence[float],
    temps: Sequence[float],
    samples_per_temp: int,
    ranking_specs: Sequence[Dict[str, Any]],
    seed: int,
    decode_chunk_size: int,
    clip_ratio: float,
    desc: str,
) -> Dict[str, pd.DataFrame]:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    direction_norm = str(direction).lower()
    if direction_norm != "retro":
        raise ValueError("S0 node-noise candidate sampling is RETRO-only.")
    keys = _direction_keys(direction_norm)
    eval_rows: List[Dict[str, Any]] = []
    pool_rows: List[Dict[str, Any]] = []
    temp_rows: List[Dict[str, Any]] = []
    missing_rows: List[Dict[str, Any]] = []
    gt_not_top5_rows: List[Dict[str, Any]] = []
    noise_stats_rows: List[Dict[str, Any]] = []
    runtime_rows: List[Dict[str, Any]] = []
    offset = 0
    model.eval()
    run_start = time.perf_counter()

    for batch_raw in tqdm(loader, desc=desc):
        batch_cpu = _batch_to_cpu(batch_raw)
        batch = _move_batch_to_device(batch_raw, device)
        state = _extract_direction_state(model, batch, direction=direction_norm)
        s1_decoded = _decode_endpoint_state_with_scores(state, state["s1_bld"])
        sample_out = {k: v.detach().cpu() for k, v in s1_decoded.items() if isinstance(v, torch.Tensor)}
        dosage_decoded = _decode_dosage_candidates(state=state, alphas=alphas)
        noise_start = time.perf_counter()
        noise_decoded = _decode_s0_node_noise_candidates(
            state=state,
            temps=temps,
            samples_per_temp=int(samples_per_temp),
            seed=int(seed) + offset * 7919,
            chunk_size=int(decode_chunk_size),
            clip_ratio=float(clip_ratio),
        )
        runtime_rows.append(
            {
                "direction": direction_norm,
                "split": split,
                "batch_offset": int(offset),
                "batch_size": int(batch_cpu["rxn_type"].shape[0]),
                "temps": ";".join(f"{float(t):g}" for t in temps),
                "samples_per_temp": int(samples_per_temp),
                "runtime_seconds": float(time.perf_counter() - noise_start),
            }
        )
        bsz = int(batch_cpu["rxn_type"].shape[0])
        for j in range(bsz):
            sample_id = int(selected_ids[offset + j])
            src_bond = batch_cpu[keys["decode_src_bond"]][j].numpy().astype(np.int16)
            gt_bond = batch_cpu["src_bond"][j].numpy().astype(np.int16)
            official_bond = sample_out["bond"][j].numpy().astype(np.int16)
            bond_score = sample_out["bond_score"][j].numpy().astype(np.float64)
            active = sample_out["element"][j].numpy() > 0
            gt_smiles, _src_smiles = _gt_and_src_smiles(batch_cpu, j, direction_norm)
            gt_canon = _canonical_frag_string(gt_smiles)
            official_smiles, official_valid, official_canon = _decode_candidate_smiles(
                direction=direction_norm,
                batch_cpu=batch_cpu,
                sample_idx=j,
                sample_out=sample_out,
                bond_np=official_bond,
            )
            official_correct = compare_reaction_prediction(
                official_smiles,
                gt_smiles,
                direction=direction_norm,
                forward_policy="official",
            )
            decode_cache: Dict[bytes, Tuple[str, bool, str]] = {}
            det_ops = _edge_operations(
                src_bond=src_bond,
                bond_score=bond_score,
                active=active,
                top_m_edges=deterministic_top_m_edges,
                orders_per_edge=orders_per_edge,
            )
            det_candidates = (
                [_source_candidate(src_bond), _official_candidate(src_bond, official_bond)]
                + _beam_candidates(
                    src_bond=src_bond,
                    ops=det_ops,
                    max_edit_size=deterministic_max_edit_size,
                    beam_size=deterministic_beam_size,
                    max_candidates=max_candidates_per_sample,
                )
            )
            dosage_candidates = [
                _candidate_from_decoded(
                    decoded,
                    j,
                    candidate_id=f"dosage_alpha_{alpha:g}",
                    origin=f"dosage_alpha_{alpha:g}",
                )
                for alpha, decoded in dosage_decoded.items()
            ]
            noise_candidates: List[Candidate] = []
            per_temp_candidates: Dict[float, List[Candidate]] = {}
            for temp in temps:
                rows = []
                for draw_idx, decoded in enumerate(noise_decoded[float(temp)]):
                    cand = _candidate_from_s0_noise_decoded(decoded, j, temp=float(temp), draw_idx=draw_idx)
                    rows.append(cand)
                    noise_candidates.append(cand)
                    noise_stats_rows.append(
                        {
                            "direction": direction_norm,
                            "split": split,
                            "sample_id": sample_id,
                            "temp": float(temp),
                            "noise_seed": int(cand.noise_seed if cand.noise_seed is not None else draw_idx),
                            "temp_norm": float(cand.temp_norm if cand.temp_norm is not None else 0.0),
                            "latent_distance_from_s1": float(
                                cand.latent_distance_from_s1 if cand.latent_distance_from_s1 is not None else 0.0
                            ),
                        }
                    )
                per_temp_candidates[float(temp)] = rows

            pool_defs = {
                "deterministic": list(det_candidates),
                "deterministic_residual_dosage": list(det_candidates) + dosage_candidates,
                "deterministic_s0_noise": list(det_candidates) + noise_candidates,
                "deterministic_residual_dosage_s0_noise": list(det_candidates) + dosage_candidates + noise_candidates,
            }
            pool_dedups: Dict[str, pd.DataFrame] = {}
            pool_failures: Dict[str, int] = {}
            pool_raw_counts: Dict[str, int] = {}
            for pool_name, candidates in pool_defs.items():
                cand_df, dedup_df, failures = _candidate_records_for_s0_pool(
                    candidates=candidates,
                    direction=direction_norm,
                    split=split,
                    sample_id=sample_id,
                    batch_cpu=batch_cpu,
                    sample_idx=j,
                    sample_out=sample_out,
                    src_bond=src_bond,
                    gt_bond=gt_bond,
                    bond_score=bond_score,
                    active=active,
                    gt_canon=gt_canon,
                    decode_cache=decode_cache,
                )
                pool_dedups[pool_name] = dedup_df
                pool_failures[pool_name] = int(failures)
                pool_raw_counts[pool_name] = int(len(candidates))
                pool_rows.append(
                    {
                        "direction": direction_norm,
                        "split": split,
                        "sample_id": sample_id,
                        "pool_name": pool_name,
                        "raw_candidates": int(len(candidates)),
                        "valid_candidates": int(cand_df["valid"].sum()) if len(cand_df) else 0,
                        "unique_valid_candidates": int(len(dedup_df)),
                        "valid_rate": float(dedup_df["valid"].mean()) if len(dedup_df) else 0.0,
                        "gt_in_pool": int(bool(gt_canon) and gt_canon in set(dedup_df["canonical_smiles"].tolist())),
                        "official_top1_valid_after_canonicalization": int(bool(official_valid)),
                        "generation_failure_count": int(failures),
                    }
                )
            for temp, temp_candidates in per_temp_candidates.items():
                temp_cand_df, temp_dedup, temp_failures = _candidate_records_for_s0_pool(
                    candidates=temp_candidates,
                    direction=direction_norm,
                    split=split,
                    sample_id=sample_id,
                    batch_cpu=batch_cpu,
                    sample_idx=j,
                    sample_out=sample_out,
                    src_bond=src_bond,
                    gt_bond=gt_bond,
                    bond_score=bond_score,
                    active=active,
                    gt_canon=gt_canon,
                    decode_cache=decode_cache,
                )
                temp_rank = _eval_s0_ranked_pool(
                    dedup_df=temp_dedup,
                    gt_canon=gt_canon,
                    official_correct=official_correct,
                    official_canon=official_canon,
                    ranking_name="reconstruction_score",
                    beta=0.0,
                    gamma=0.0,
                    lambda_invalid=0.0,
                )
                temp_rows.append(
                    {
                        "direction": direction_norm,
                        "split": split,
                        "sample_id": sample_id,
                        "temp": float(temp),
                        "raw_candidates": int(len(temp_candidates)),
                        "valid_rate": float(temp_dedup["valid"].mean()) if len(temp_dedup) else 0.0,
                        "unique_rate": float(len(temp_dedup) / max(1, len(temp_candidates))),
                        "duplicate_rate": float(1.0 - len(temp_dedup) / max(1, len(temp_candidates))),
                        "avg_reconstruction_score": float(temp_dedup["full_reconstruction_score"].mean()) if len(temp_dedup) else float("nan"),
                        "gt_in_pool": int(temp_rank["candidate_pool_oracle"]),
                        "ranked_alone_top5": int(temp_rank["top5_exact_match"]),
                        "avg_distance_from_s1": float(temp_cand_df["latent_distance_from_s1"].mean()) if len(temp_cand_df) else 0.0,
                        "avg_edit_size": float(temp_dedup["edit_size"].mean()) if len(temp_dedup) else 0.0,
                        "invalid_rate": float(1.0 - temp_dedup["valid"].mean()) if len(temp_dedup) else 1.0,
                        "generation_failure_count": int(temp_failures),
                    }
                )

            for pool_name, dedup_df in pool_dedups.items():
                for spec in ranking_specs:
                    ev = _eval_s0_ranked_pool(
                        dedup_df=dedup_df,
                        gt_canon=gt_canon,
                        official_correct=official_correct,
                        official_canon=official_canon,
                        ranking_name=spec["ranking_name"],
                        beta=float(spec["beta"]),
                        gamma=float(spec["gamma"]),
                        lambda_invalid=float(spec["lambda_invalid"]),
                    )
                    eval_rows.append(
                        _s0_pool_eval_rows(
                            direction=direction_norm,
                            split=split,
                            sample_id=sample_id,
                            pool_name=pool_name,
                            eval_payload=ev,
                            spec=spec,
                        )
                    )
                    if (
                        pool_name == "deterministic_residual_dosage_s0_noise"
                        and spec["ranking_name"] == "reconstruction_score"
                        and int(ev["candidate_pool_oracle"]) == 0
                    ):
                        missing_rows.append(
                            {
                                "direction": direction_norm,
                                "split": split,
                                "sample_id": sample_id,
                                "pool_name": pool_name,
                                "reason": "gt_not_in_canonical_pool_after_s0_node_noise",
                                "candidate_generated_but_invalid": 0,
                                "duplicate_removed": 0,
                                "edit_size_too_large": int(derive_bond_edit_labels(src_bond, gt_bond)["bond_edit_count"] > 4),
                                "atom_charge_aroma_mismatch": 0,
                            }
                        )
                    if (
                        pool_name == "deterministic_residual_dosage_s0_noise"
                        and spec["ranking_name"] == "reconstruction_score"
                        and int(ev["candidate_pool_oracle"]) == 1
                        and int(ev["top5_exact_match"]) == 0
                    ):
                        ranked = _rank_s0_candidates(
                            dedup_df,
                            ranking_name=spec["ranking_name"],
                            beta=float(spec["beta"]),
                            gamma=float(spec["gamma"]),
                            lambda_invalid=float(spec["lambda_invalid"]),
                        )
                        gt_rows = ranked[ranked["canonical_smiles"] == gt_canon]
                        top = ranked.iloc[0] if len(ranked) else {}
                        gt_row = gt_rows.iloc[0] if len(gt_rows) else {}
                        gt_not_top5_rows.append(
                            {
                                "direction": direction_norm,
                                "split": split,
                                "sample_id": sample_id,
                                "gt_rank": int(ev["gt_rank"]),
                                "gt_candidate_source": str(gt_row.get("source_origins", "")),
                                "gt_candidate_temp": float(gt_row.get("min_source_temp", float("nan"))),
                                "top1_source": str(top.get("source_origins", top.get("origin", ""))),
                                "score_gap_top1_minus_gt": float(top.get("rank_score", 0.0) - gt_row.get("rank_score", 0.0))
                                if len(ranked) and len(gt_rows)
                                else float("nan"),
                                "ranking_failure": 1,
                            }
                        )
        offset += bsz

    runtime_rows.append(
        {
            "direction": direction_norm,
            "split": split,
            "batch_offset": -1,
            "batch_size": int(len(selected_ids)),
            "temps": ";".join(f"{float(t):g}" for t in temps),
            "samples_per_temp": int(samples_per_temp),
            "runtime_seconds": float(time.perf_counter() - run_start),
        }
    )
    return {
        "eval_per_sample": pd.DataFrame(eval_rows),
        "candidate_pool_stats": pd.DataFrame(pool_rows),
        "temperature_diagnostics": pd.DataFrame(temp_rows),
        "missing_gt_cases": pd.DataFrame(missing_rows),
        "gt_in_pool_not_top5": pd.DataFrame(gt_not_top5_rows),
        "noise_stats": pd.DataFrame(noise_stats_rows),
        "runtime": pd.DataFrame(runtime_rows),
    }


def _aggregate_s0_eval(outputs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    eval_df = outputs["eval_per_sample"]
    if len(eval_df) == 0:
        return pd.DataFrame()
    runtime_df = outputs["runtime"]
    total_runtime = float(runtime_df.loc[runtime_df["batch_offset"] == -1, "runtime_seconds"].sum()) if len(runtime_df) else float("nan")
    out = (
        eval_df.groupby(["direction", "split", "pool_name", "ranking_name", "beta", "gamma", "lambda_invalid"], as_index=False)
        .agg(
            n=("sample_id", "count"),
            official_top1=("official_top1_exact_match", "mean"),
            ranked_top1=("ranked_top1", "mean"),
            top3=("top3", "mean"),
            top5=("top5", "mean"),
            top10=("top10", "mean"),
            candidate_pool_oracle=("candidate_pool_oracle", "mean"),
            oracle_top5_gap=("oracle_top5_gap", "mean"),
            ranked_top1_equals_official=("ranked_top1_equals_official_top1", "mean"),
            valid_rate=("valid_rate", "mean"),
            avg_unique_valid_candidates=("unique_candidates", "mean"),
        )
    )
    out["runtime_seconds_total_run"] = total_runtime
    return out.sort_values(["pool_name", "top5", "candidate_pool_oracle"], ascending=[True, False, False])


def _aggregate_s0_pool(outputs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    pool = outputs["candidate_pool_stats"]
    if len(pool) == 0:
        return pd.DataFrame()
    return (
        pool.groupby(["direction", "split", "pool_name"], as_index=False)
        .agg(
            n=("sample_id", "count"),
            avg_raw_candidates=("raw_candidates", "mean"),
            avg_valid_candidates=("valid_candidates", "mean"),
            avg_unique_valid_candidates=("unique_valid_candidates", "mean"),
            valid_rate=("valid_rate", "mean"),
            gt_in_pool_rate=("gt_in_pool", "mean"),
            generation_failure_count=("generation_failure_count", "sum"),
        )
    )


def _aggregate_s0_temperature(outputs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    temp = outputs["temperature_diagnostics"]
    if len(temp) == 0:
        return pd.DataFrame()
    return (
        temp.groupby(["direction", "split", "temp"], as_index=False)
        .agg(
            n=("sample_id", "count"),
            valid_rate=("valid_rate", "mean"),
            unique_rate=("unique_rate", "mean"),
            duplicate_rate=("duplicate_rate", "mean"),
            avg_reconstruction_score=("avg_reconstruction_score", "mean"),
            gt_in_pool_contribution=("gt_in_pool", "mean"),
            ranked_alone_top5=("ranked_alone_top5", "mean"),
            avg_distance_from_s1=("avg_distance_from_s1", "mean"),
            avg_edit_size=("avg_edit_size", "mean"),
            invalid_rate=("invalid_rate", "mean"),
            generation_failure_count=("generation_failure_count", "sum"),
        )
    )


def write_s0_node_noise_outputs(
    *,
    out_dir: Path,
    args: argparse.Namespace,
    smoke_outputs: Dict[str, pd.DataFrame],
    sensitivity_outputs: Dict[str, pd.DataFrame],
    full_outputs: Dict[str, pd.DataFrame] | None,
    full_skipped_reason: str,
    ranking_specs: Sequence[Dict[str, Any]],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    smoke_metrics = _aggregate_s0_eval(smoke_outputs)
    sensitivity_metrics = _aggregate_s0_eval(sensitivity_outputs)
    full_metrics = _aggregate_s0_eval(full_outputs) if full_outputs is not None else pd.DataFrame()
    main_metrics = full_metrics if len(full_metrics) else sensitivity_metrics
    main_metrics.to_csv(out_dir / "s0_node_noise_topk_metrics.csv", index=False)
    sensitivity_metrics.to_csv(out_dir / "s0_noise_ranking_sensitivity_metrics.csv", index=False)
    oracle = (
        main_metrics.sort_values(["pool_name", "candidate_pool_oracle", "top5"], ascending=[True, False, False])
        .groupby(["direction", "split", "pool_name"], as_index=False)
        .head(1)[
            [
                "direction",
                "split",
                "pool_name",
                "n",
                "candidate_pool_oracle",
                "top5",
                "oracle_top5_gap",
                "avg_unique_valid_candidates",
            ]
        ]
    )
    oracle.to_csv(out_dir / "s0_node_noise_oracle_metrics.csv", index=False)

    pool_frames = []
    temp_frames = []
    missing_frames = []
    gt_gap_frames = []
    noise_frames = []
    runtime_frames = []
    for scope, outputs in (("smoke", smoke_outputs), ("sensitivity", sensitivity_outputs), ("full", full_outputs)):
        if outputs is None:
            continue
        for frames, key in (
            (pool_frames, "candidate_pool_stats"),
            (temp_frames, "temperature_diagnostics"),
            (missing_frames, "missing_gt_cases"),
            (gt_gap_frames, "gt_in_pool_not_top5"),
            (noise_frames, "noise_stats"),
            (runtime_frames, "runtime"),
        ):
            df = outputs[key].copy()
            df["run_scope"] = scope
            frames.append(df)
    pd.concat(pool_frames, ignore_index=True).to_csv(out_dir / "s0_node_noise_candidate_pool_stats.csv", index=False)
    pd.concat(temp_frames, ignore_index=True).to_csv(out_dir / "s0_node_noise_temperature_diagnostics.csv", index=False)
    pd.concat(missing_frames, ignore_index=True).to_csv(out_dir / "s0_noise_missing_gt_cases.csv", index=False)
    pd.concat(gt_gap_frames, ignore_index=True).to_csv(out_dir / "s0_noise_gt_in_pool_not_top5.csv", index=False)
    pd.concat(noise_frames, ignore_index=True).to_csv(out_dir / "s0_node_noise_stats.csv", index=False)
    pd.concat(runtime_frames, ignore_index=True).to_csv(out_dir / "s0_node_noise_runtime_stats.csv", index=False)

    _s0_temperature_rows(
        _parse_float_values(args.s0_node_noise_temps),
        int(args.s0_node_noise_samples_per_temp),
        int(args.seed),
        float(args.s0_node_noise_clip_ratio),
    ).to_csv(out_dir / "s0_node_noise_temperature_config.csv", index=False)

    _write_text(
        out_dir / "s0_node_noise_input_summary.md",
        "\n".join(
            [
                "# S0 Node Noise Input Summary",
                "",
                "- Perturbation target: token/node-level `H0 = anchor_enc.permute(1, 0, 2)` before `_run_urf`, not a pooled S0 vector.",
                "- Noise injection: active `flow_mask_bld` tokens only; padding/masked tokens receive zero noise.",
                "- Temperature: per-token residual-norm scaled Gaussian, `(temp / 100) * ||Delta_z_perp_ij|| * unit_gaussian_ij`.",
                f"- Norm clipping: noisy token norm is clipped to `{float(args.s0_node_noise_clip_ratio):g}x` the original H0 token norm when positive.",
                "- Re-inference: every noisy H0 is passed through `_run_urf(..., direction='retro')`, then the retro task adapter, then the same decoder helper used by official decoder-facing analyses.",
                "- Decoder anchor: the original source encoding remains the decoder source context; only the URF initial token state is perturbed.",
                "- Limitation: the residual norm used for scaling is the existing decoder-facing token residual `Delta_z_perp`; it is not a separately learned noise calibration.",
            ]
        ),
    )

    ranking_rows = [
        [s["ranking_name"], f"{float(s['beta']):g}", f"{float(s['gamma']):g}", f"{float(s['lambda_invalid']):g}"]
        for s in ranking_specs
    ]
    _write_text(
        out_dir / "s0_noise_ranking_function_summary.md",
        "\n".join(
            [
                "# S0 Noise Ranking Function Summary",
                "",
                "- All ranking functions are GT-free. GT exact match is used only for evaluation and oracle metrics.",
                "- `reconstruction_score`: existing full decoder reconstruction score.",
                "- `validity_penalty`: reconstruction score minus invalid/sanitize penalty.",
                "- `frequency_score`: reconstruction score plus `beta * log(1 + generation_count)`.",
                "- `trajectory_proximity_score`: reconstruction score minus `gamma * temp_norm`.",
                "- `hybrid_score`: reconstruction score plus frequency bonus minus temp/proximity and validity penalties.",
                "- The 512 sensitivity set is a tuning/analysis subset, so selected ranking settings carry a tuning-on-subset caveat.",
                "",
                markdown_table(["ranking", "beta", "gamma", "lambda_invalid"], ranking_rows[:40]),
            ]
        ),
    )

    temp_metrics = _aggregate_s0_temperature(sensitivity_outputs)
    temp_rows_md = []
    for _, r in temp_metrics.iterrows():
        temp_rows_md.append(
            [
                f"{r['temp']:g}",
                f"{r['valid_rate']:.4f}",
                f"{r['unique_rate']:.4f}",
                f"{r['duplicate_rate']:.4f}",
                f"{r['gt_in_pool_contribution']:.4f}",
                f"{r['ranked_alone_top5']:.4f}",
                f"{r['avg_distance_from_s1']:.4f}",
            ]
        )
    _write_text(
        out_dir / "s0_node_noise_temperature_summary.md",
        "\n".join(
            [
                "# S0 Node Noise Temperature Summary",
                "",
                markdown_table(
                    ["temp", "valid_rate", "unique_rate", "duplicate_rate", "GT_in_pool", "ranked_alone_top5", "dist_from_S1"],
                    temp_rows_md,
                ),
                "",
                "Low temperatures are expected to duplicate deterministic behavior; high temperatures are interpreted as off-manifold if validity drops or distance from S1 grows without oracle gain.",
            ]
        ),
    )
    if len(temp_metrics):
        fig, ax1 = plt.subplots(figsize=(9, 4.8))
        x = temp_metrics["temp"].astype(float)
        ax1.plot(x, temp_metrics["valid_rate"], marker="o", label="valid rate")
        ax1.plot(x, temp_metrics["unique_rate"], marker="o", label="unique rate")
        ax1.plot(x, temp_metrics["gt_in_pool_contribution"], marker="o", label="GT in pool")
        ax1.set_xlabel("temperature")
        ax1.set_ylabel("rate")
        ax1.set_ylim(0, 1)
        ax1.grid(True, alpha=0.25)
        ax1.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "s0_node_noise_temperature_plot.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    summary_metrics = main_metrics.sort_values(["pool_name", "top5", "candidate_pool_oracle"], ascending=[True, False, False])
    rows = []
    for _, r in summary_metrics.groupby("pool_name", as_index=False).head(3).iterrows():
        rows.append(
            [
                r["pool_name"],
                r["ranking_name"],
                f"{r['beta']:.2g}",
                f"{r['gamma']:.2g}",
                f"{r['lambda_invalid']:.2g}",
                int(r["n"]),
                f"{r['official_top1']:.4f}",
                f"{r['ranked_top1']:.4f}",
                f"{r['top3']:.4f}",
                f"{r['top5']:.4f}",
                f"{r['candidate_pool_oracle']:.4f}",
                f"{r['avg_unique_valid_candidates']:.2f}",
            ]
        )
    _write_text(
        out_dir / "s0_node_noise_eval_summary.md",
        "\n".join(
            [
                "# S0 Node Noise Evaluation Summary",
                "",
                markdown_table(
                    [
                        "pool",
                        "ranking",
                        "beta",
                        "gamma",
                        "lambda",
                        "n",
                        "official_top1",
                        "ranked_top1",
                        "top3",
                        "top5",
                        "oracle",
                        "avg_unique",
                    ],
                    rows,
                ),
                "",
                "Baselines for comparison: official top1 `0.6441`, deterministic top5 `0.6681`, deterministic oracle `0.6715`, residual dosage top5 `0.6964`, residual dosage oracle `0.7018`.",
            ]
        ),
    )

    _write_text(
        out_dir / "s0_noise_error_analysis_summary.md",
        "\n".join(
            [
                "# S0 Noise Error Analysis Summary",
                "",
                markdown_table(
                    ["case file", "rows"],
                    [
                        ["s0_noise_missing_gt_cases.csv", int(len(pd.concat(missing_frames, ignore_index=True)))],
                        ["s0_noise_gt_in_pool_not_top5.csv", int(len(pd.concat(gt_gap_frames, ignore_index=True)))],
                    ],
                ),
                "",
                "Missing-GT attribution is conservative: exact GT edge support under noisy latent decoding is not directly observable, so rows primarily mark GT absence from the canonical candidate pool and whether the GT edit count is large.",
            ]
        ),
    )

    det = main_metrics[main_metrics["pool_name"] == "deterministic"].sort_values("top5", ascending=False).iloc[0]
    dosage = main_metrics[main_metrics["pool_name"] == "deterministic_residual_dosage"].sort_values("top5", ascending=False).iloc[0]
    noise = main_metrics[main_metrics["pool_name"] == "deterministic_s0_noise"].sort_values(["top5", "candidate_pool_oracle"], ascending=False).iloc[0]
    combo = main_metrics[main_metrics["pool_name"] == "deterministic_residual_dosage_s0_noise"].sort_values(["top5", "candidate_pool_oracle"], ascending=False).iloc[0]
    noise_oracle_delta = float(noise["candidate_pool_oracle"] - det["candidate_pool_oracle"])
    noise_top5_delta = float(noise["top5"] - det["top5"])
    combo_oracle_delta = float(combo["candidate_pool_oracle"] - dosage["candidate_pool_oracle"])
    combo_top5_delta = float(combo["top5"] - dosage["top5"])
    ranking_gap = float(combo["candidate_pool_oracle"] - combo["top5"])
    useful_temps = temp_metrics[temp_metrics["gt_in_pool_contribution"] >= temp_metrics["gt_in_pool_contribution"].max() - 1e-9]["temp"].tolist() if len(temp_metrics) else []
    if noise_oracle_delta >= 0.005 and noise_top5_delta < 0.005:
        conclusion = "S0 node-level noise improves coverage, but ranking/scoring is the bottleneck."
    elif combo_oracle_delta < 0.005 and combo_top5_delta < 0.005:
        conclusion = "S0 noise adds little beyond residual dosage; useful candidates remain mainly generated by the structured residual trajectory."
    else:
        conclusion = "S0 node-level noise provides additional valid diversity, but remains an appendix/internal top-k protocol with caveats."
    _write_text(
        out_dir / "s0_node_noise_topk_final_note.md",
        "\n".join(
            [
                "# S0 Node Noise Top-k Final Note",
                "",
                f"Reported scope: n=`{int(det['n'])}`, RETRO only.",
                f"1. S0 noise oracle vs deterministic: `{det['candidate_pool_oracle']:.4f}` -> `{noise['candidate_pool_oracle']:.4f}` (delta `{noise_oracle_delta:.4f}`).",
                f"2. S0 noise ranked top5 vs deterministic: `{det['top5']:.4f}` -> `{noise['top5']:.4f}` (delta `{noise_top5_delta:.4f}`).",
                f"3. Useful temp range by sensitivity GT-in-pool contribution: `{', '.join(f'{float(t):g}' for t in useful_temps)}`.",
                f"4. S0 noise beyond residual dosage: top5 delta `{combo_top5_delta:.4f}`, oracle delta `{combo_oracle_delta:.4f}`.",
                f"5. Ranking bottleneck: oracle-top5 gap for best combined pool is `{ranking_gap:.4f}`.",
                f"6. Residual-trajectory read: {conclusion}",
                "7. Reporting recommendation: appendix/internal sanity only; not main text or leaderboard.",
                f"Full-test policy: {full_skipped_reason}",
                "Caveats: S0 noisy inference candidates are not SMILES beam search; decoder reconstruction score is not calibrated likelihood; ranking is GT-free but sensitivity selection is a tuning-on-subset analysis; main mechanistic analyses remain based on official deterministic top-1.",
            ]
        ),
    )
    return smoke_metrics, sensitivity_metrics, full_metrics


def _dense_alpha_grid(start: float, stop: float, step: float) -> List[float]:
    vals = [float(x) for x in np.round(np.arange(float(start), float(stop) + 1e-9, float(step)), 10).tolist()]
    if not any(abs(v - float(stop)) < 1e-9 for v in vals):
        vals.append(float(stop))
    return sorted(set(round(v, 10) for v in vals))


def _edge_operations_for_pairs(
    *,
    src_bond: np.ndarray,
    bond_score: np.ndarray,
    edge_pairs: Sequence[Tuple[int, int]],
    orders_per_edge: int,
) -> List[Dict[str, Any]]:
    ops: List[Dict[str, Any]] = []
    for i, j in sorted({(min(int(i), int(j)), max(int(i), int(j))) for i, j in edge_pairs if int(i) != int(j)}):
        old = int(round(float(src_bond[i, j])))
        raw = float(bond_score[i, j])
        evidence = abs(raw - old)
        order_rows = []
        for new in range(5):
            if new == old:
                continue
            order_rows.append((abs(float(new) - raw), new))
        order_rows.sort(key=lambda x: (x[0], x[1]))
        for dist, new in order_rows[: max(1, int(orders_per_edge))]:
            if old == 0 and new > 0:
                edit_type = "formed"
            elif old > 0 and new == 0:
                edit_type = "broken"
            else:
                edit_type = "changed_order"
            ops.append(
                {
                    "i": int(i),
                    "j": int(j),
                    "old": int(old),
                    "new": int(new),
                    "raw": raw,
                    "evidence": float(evidence),
                    "local_score": float(-float(dist) * float(dist) + 0.01 * evidence),
                    "edit_type": edit_type,
                }
            )
    ops.sort(key=lambda r: (-float(r["evidence"]), -float(r["local_score"]), int(r["i"]), int(r["j"]), int(r["new"])))
    return ops


def _mechanism_guided_edge_operations(
    *,
    src_bond: np.ndarray,
    bond_score: np.ndarray,
    active: np.ndarray,
    residual_norm: np.ndarray,
    top_m_edges: int,
    top_residual_atoms: int,
    max_incident_edges: int,
    orders_per_edge: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    base_edges = _top_edge_pool(src_bond=src_bond, bond_score=bond_score, active=active, top_m_edges=top_m_edges)
    base_pairs = {(int(r["i"]), int(r["j"])) for r in base_edges}
    active_idx = np.where(active.astype(bool))[0].tolist()
    atom_rows = [(float(residual_norm[i]), int(i)) for i in active_idx]
    atom_rows.sort(key=lambda x: (-x[0], x[1]))
    top_atoms = [idx for _score, idx in atom_rows[: max(0, int(top_residual_atoms))]]
    incident_rows: List[Tuple[float, int, int]] = []
    for i in top_atoms:
        for j in active_idx:
            if i == j:
                continue
            a, b = (i, j) if i < j else (j, i)
            old = int(round(float(src_bond[a, b])))
            evidence = abs(float(bond_score[a, b]) - old)
            incident_rows.append((evidence, a, b))
    incident_rows.sort(key=lambda x: (-x[0], x[1], x[2]))
    incident_pairs = {(int(i), int(j)) for _e, i, j in incident_rows[: max(0, int(max_incident_edges))]}
    all_pairs = sorted(base_pairs | incident_pairs)
    ops = _edge_operations_for_pairs(src_bond=src_bond, bond_score=bond_score, edge_pairs=all_pairs, orders_per_edge=orders_per_edge)
    meta = {
        "top_residual_atoms": ";".join(str(x) for x in top_atoms),
        "base_edge_count": int(len(base_pairs)),
        "incident_edge_count": int(len(incident_pairs)),
        "union_edge_count": int(len(all_pairs)),
        "gradient_atoms_enabled": 0,
    }
    return ops, meta


@torch.no_grad()
def _decode_residual_jitter_candidates(
    *,
    state: Dict[str, Any],
    alphas: Sequence[float],
    epsilons: Sequence[float],
    samples_per_setting: int,
    seed: int,
    chunk_size: int,
) -> Dict[Tuple[float, float], List[Dict[str, torch.Tensor]]]:
    smid = state["s0_bld"] + state["delta_parallel_bld"]
    delta = state["delta_perp_bld"]
    mask = state["flow_mask_bld"].to(device=delta.device, dtype=delta.dtype)
    delta_masked = delta * mask
    delta_norm = delta_masked.square().sum(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)
    device = delta.device
    dtype = delta.dtype
    bsz = int(delta.shape[0])
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    out: Dict[Tuple[float, float], List[Dict[str, torch.Tensor]]] = {}
    chunk = max(1, int(chunk_size))
    for alpha in alphas:
        base_endpoint = smid + float(alpha) * delta
        for eps in epsilons:
            rows: List[Dict[str, torch.Tensor]] = []
            remaining = int(samples_per_setting)
            while remaining > 0:
                draw_count = min(chunk, remaining)
                noise = torch.randn(
                    (bsz, draw_count, delta.shape[1], delta.shape[2]),
                    generator=generator,
                    device=device,
                    dtype=dtype,
                )
                noise = noise * mask.unsqueeze(1)
                dot = (noise * delta_masked.unsqueeze(1)).sum(dim=(2, 3), keepdim=True)
                denom = delta_masked.square().sum(dim=(1, 2), keepdim=True).unsqueeze(1).clamp_min(1e-8)
                orth = noise - dot / denom * delta_masked.unsqueeze(1)
                orth = orth * mask.unsqueeze(1)
                orth_norm = orth.square().sum(dim=(2, 3), keepdim=True).sqrt().clamp_min(1e-8)
                perturb = orth / orth_norm * delta_norm.unsqueeze(1) * float(eps)
                endpoint = (base_endpoint.unsqueeze(1) + perturb).reshape(bsz * draw_count, delta.shape[1], delta.shape[2])
                expanded_state = _expand_decoder_state_batch_major(state, draw_count)
                decoded = _decode_endpoint_state_with_scores(expanded_state, endpoint)
                for draw_idx in range(draw_count):
                    per_draw: Dict[str, torch.Tensor] = {}
                    for key, value in decoded.items():
                        if not isinstance(value, torch.Tensor):
                            continue
                        per_draw[key] = value.reshape(bsz, draw_count, *value.shape[1:])[:, draw_idx].detach().cpu()
                    rows.append(per_draw)
                remaining -= draw_count
            out[(float(alpha), float(eps))] = rows
    return out


def process_guided_augmentation_candidates(
    *,
    model: torch.nn.Module,
    dataset,
    selected_ids: Sequence[int],
    device: torch.device,
    direction: str,
    split: str,
    batch_size: int,
    deterministic_top_m_edges: int,
    deterministic_max_edit_size: int,
    deterministic_beam_size: int,
    max_candidates_per_sample: int,
    orders_per_edge: int,
    dense_alphas: Sequence[float],
    jitter_alphas: Sequence[float],
    jitter_epsilons: Sequence[float],
    jitter_samples: int,
    jitter_chunk_size: int,
    top_residual_atoms: int,
    max_incident_edges: int,
    seed: int,
    desc: str,
) -> Dict[str, pd.DataFrame]:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    direction_norm = str(direction).lower()
    if direction_norm != "retro":
        raise ValueError("Guided candidate augmentation is RETRO-only.")
    keys = _direction_keys(direction_norm)
    eval_rows: List[Dict[str, Any]] = []
    pool_rows: List[Dict[str, Any]] = []
    guided_rows: List[Dict[str, Any]] = []
    runtime_rows: List[Dict[str, Any]] = []
    offset = 0
    start = time.perf_counter()
    model.eval()

    for batch_raw in tqdm(loader, desc=desc):
        batch_cpu = _batch_to_cpu(batch_raw)
        batch = _move_batch_to_device(batch_raw, device)
        state = _extract_direction_state(model, batch, direction=direction_norm)
        s1_decoded = _decode_endpoint_state_with_scores(state, state["s1_bld"])
        sample_out = {k: v.detach().cpu() for k, v in s1_decoded.items() if isinstance(v, torch.Tensor)}
        dense_decoded = _decode_dosage_candidates(state=state, alphas=dense_alphas)
        jitter_decoded = _decode_residual_jitter_candidates(
            state=state,
            alphas=jitter_alphas,
            epsilons=jitter_epsilons,
            samples_per_setting=int(jitter_samples),
            seed=int(seed) + offset * 7919,
            chunk_size=int(jitter_chunk_size),
        )
        bsz = int(batch_cpu["rxn_type"].shape[0])
        residual_norm_cpu = (
            (state["delta_perp_bld"] * state["flow_mask_bld"]).detach().cpu().square().sum(dim=-1).sqrt().numpy()
        )
        for j in range(bsz):
            sample_id = int(selected_ids[offset + j])
            src_bond = batch_cpu[keys["decode_src_bond"]][j].numpy().astype(np.int16)
            gt_bond = batch_cpu["src_bond"][j].numpy().astype(np.int16)
            official_bond = sample_out["bond"][j].numpy().astype(np.int16)
            bond_score = sample_out["bond_score"][j].numpy().astype(np.float64)
            active = sample_out["element"][j].numpy() > 0
            gt_smiles, _src_smiles = _gt_and_src_smiles(batch_cpu, j, direction_norm)
            gt_canon = _canonical_frag_string(gt_smiles)
            official_smiles, official_valid, official_canon = _decode_candidate_smiles(
                direction=direction_norm,
                batch_cpu=batch_cpu,
                sample_idx=j,
                sample_out=sample_out,
                bond_np=official_bond,
            )
            official_correct = compare_reaction_prediction(
                official_smiles,
                gt_smiles,
                direction=direction_norm,
                forward_policy="official",
            )
            decode_cache: Dict[bytes, Tuple[str, bool, str]] = {}

            det_ops = _edge_operations(
                src_bond=src_bond,
                bond_score=bond_score,
                active=active,
                top_m_edges=deterministic_top_m_edges,
                orders_per_edge=orders_per_edge,
            )
            det_candidates = (
                [_source_candidate(src_bond), _official_candidate(src_bond, official_bond)]
                + _beam_candidates(
                    src_bond=src_bond,
                    ops=det_ops,
                    max_edit_size=deterministic_max_edit_size,
                    beam_size=deterministic_beam_size,
                    max_candidates=max_candidates_per_sample,
                )
            )
            dense_candidates = [
                _candidate_from_decoded(
                    decoded,
                    j,
                    candidate_id=f"dense_alpha_{alpha:g}",
                    origin=f"dense_alpha_{alpha:g}",
                )
                for alpha, decoded in dense_decoded.items()
            ]
            jitter_candidates: List[Candidate] = []
            for (alpha, eps), decoded_rows in jitter_decoded.items():
                for draw_idx, decoded in enumerate(decoded_rows):
                    jitter_candidates.append(
                        _candidate_from_decoded(
                            decoded,
                            j,
                            candidate_id=f"jitter_alpha_{alpha:g}_eps_{eps:g}_{draw_idx}",
                            origin=f"jitter_alpha_{alpha:g}_eps_{eps:g}",
                        )
                    )
            guided_ops, guided_meta = _mechanism_guided_edge_operations(
                src_bond=src_bond,
                bond_score=bond_score,
                active=active,
                residual_norm=residual_norm_cpu[j],
                top_m_edges=deterministic_top_m_edges,
                top_residual_atoms=top_residual_atoms,
                max_incident_edges=max_incident_edges,
                orders_per_edge=orders_per_edge,
            )
            guided_edge_candidates = (
                [_source_candidate(src_bond), _official_candidate(src_bond, official_bond)]
                + _beam_candidates(
                    src_bond=src_bond,
                    ops=guided_ops,
                    max_edit_size=deterministic_max_edit_size,
                    beam_size=deterministic_beam_size,
                    max_candidates=max_candidates_per_sample,
                )
            )
            guided_rows.append({"sample_id": sample_id, "direction": direction_norm, "split": split, **guided_meta})

            pool_defs = {
                "deterministic": list(det_candidates),
                "dense_residual": list(det_candidates) + dense_candidates,
                "residual_jitter": list(det_candidates) + dense_candidates + jitter_candidates,
                "mechanism_guided_edges": list(guided_edge_candidates),
                "all_guided": list(guided_edge_candidates) + dense_candidates + jitter_candidates,
            }
            for pool_name, candidates in pool_defs.items():
                _cand_df, dedup_df, failures = _candidate_records_for_pool(
                    candidates=candidates,
                    direction=direction_norm,
                    split=split,
                    sample_id=sample_id,
                    batch_cpu=batch_cpu,
                    sample_idx=j,
                    sample_out=sample_out,
                    src_bond=src_bond,
                    gt_bond=gt_bond,
                    bond_score=bond_score,
                    active=active,
                    gt_canon=gt_canon,
                    decode_cache=decode_cache,
                )
                ev = _eval_ranked_pool(
                    dedup_df=dedup_df,
                    gt_canon=gt_canon,
                    official_correct=official_correct,
                    official_canon=official_canon,
                )
                eval_rows.append(
                    {
                        "direction": direction_norm,
                        "split": split,
                        "sample_id": sample_id,
                        "pool_name": pool_name,
                        "official_top1_exact_match": int(bool(official_correct)),
                        "ranked_top1": int(ev["ranked_top1_exact_match"]),
                        "top3": int(ev["top3_exact_match"]),
                        "top5": int(ev["top5_exact_match"]),
                        "candidate_pool_oracle": int(ev["candidate_pool_oracle"]),
                        "oracle_top5_gap": int(ev["candidate_pool_oracle"]) - int(ev["top5_exact_match"]),
                        "ranked_top1_equals_official_top1": int(ev["ranked_top1_equals_official_top1"]),
                        "gt_rank": int(ev["gt_rank"]),
                        "valid_rate": float(ev["valid_rate"]),
                        "unique_candidates": int(ev["unique_candidates"]),
                    }
                )
                pool_rows.append(
                    {
                        "direction": direction_norm,
                        "split": split,
                        "sample_id": sample_id,
                        "pool_name": pool_name,
                        "raw_candidates": int(len(candidates)),
                        "unique_candidates": int(len(dedup_df)),
                        "valid_rate": float(dedup_df["valid"].mean()) if len(dedup_df) else 0.0,
                        "gt_in_pool": int(ev["candidate_pool_oracle"]),
                        "top5_hit": int(ev["top5_exact_match"]),
                        "official_top1_valid_after_canonicalization": int(bool(official_valid)),
                        "generation_failure_count": int(failures),
                    }
                )
        offset += bsz
    runtime_rows.append(
        {
            "direction": direction_norm,
            "split": split,
            "n": int(len(selected_ids)),
            "runtime_seconds": float(time.perf_counter() - start),
            "dense_alpha_count": int(len(dense_alphas)),
            "jitter_candidate_count": int(len(jitter_alphas) * len(jitter_epsilons) * int(jitter_samples)),
        }
    )
    return {
        "eval_per_sample": pd.DataFrame(eval_rows),
        "candidate_pool_stats": pd.DataFrame(pool_rows),
        "guided_edge_stats": pd.DataFrame(guided_rows),
        "runtime": pd.DataFrame(runtime_rows),
    }


def _aggregate_guided_eval(outputs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    eval_df = outputs["eval_per_sample"]
    pool_df = outputs["candidate_pool_stats"]
    runtime_df = outputs["runtime"]
    if len(eval_df) == 0:
        return pd.DataFrame()
    metrics = (
        eval_df.groupby(["direction", "split", "pool_name"], as_index=False)
        .agg(
            n=("sample_id", "count"),
            official_top1=("official_top1_exact_match", "mean"),
            ranked_top1=("ranked_top1", "mean"),
            top3=("top3", "mean"),
            top5=("top5", "mean"),
            candidate_pool_oracle=("candidate_pool_oracle", "mean"),
            oracle_top5_gap=("oracle_top5_gap", "mean"),
            ranked_top1_equals_official=("ranked_top1_equals_official_top1", "mean"),
            valid_rate=("valid_rate", "mean"),
            avg_unique_candidates=("unique_candidates", "mean"),
        )
    )
    pool = (
        pool_df.groupby("pool_name", as_index=False)
        .agg(avg_raw_candidates=("raw_candidates", "mean"), generation_failure_count=("generation_failure_count", "sum"))
    )
    out = metrics.merge(pool, on="pool_name", how="left")
    out["runtime_seconds_total_run"] = float(runtime_df["runtime_seconds"].iloc[0]) if len(runtime_df) else float("nan")
    return out.sort_values(["candidate_pool_oracle", "top5", "pool_name"], ascending=[False, False, True])


def write_guided_augmentation_outputs(
    *,
    out_dir: Path,
    smoke_outputs: Dict[str, pd.DataFrame],
    sensitivity_outputs: Dict[str, pd.DataFrame],
    full_outputs: Dict[str, pd.DataFrame] | None,
    dense_alphas: Sequence[float],
    jitter_alphas: Sequence[float],
    jitter_epsilons: Sequence[float],
    jitter_samples: int,
    full_skipped_reason: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    smoke_metrics = _aggregate_guided_eval(smoke_outputs)
    sensitivity_metrics = _aggregate_guided_eval(sensitivity_outputs)
    full_metrics = _aggregate_guided_eval(full_outputs) if full_outputs is not None else pd.DataFrame()
    main_metrics = full_metrics if len(full_metrics) else sensitivity_metrics
    main_metrics.to_csv(out_dir / "guided_aug_topk_metrics.csv", index=False)
    sensitivity_metrics.to_csv(out_dir / "guided_aug_sensitivity_metrics.csv", index=False)
    frames = []
    guided_frames = []
    runtime_frames = []
    for scope, outputs in (("smoke", smoke_outputs), ("sensitivity", sensitivity_outputs), ("full", full_outputs)):
        if outputs is None:
            continue
        pool = outputs["candidate_pool_stats"].copy()
        pool["run_scope"] = scope
        frames.append(pool)
        guided = outputs["guided_edge_stats"].copy()
        guided["run_scope"] = scope
        guided_frames.append(guided)
        runtime = outputs["runtime"].copy()
        runtime["run_scope"] = scope
        runtime_frames.append(runtime)
    pd.concat(frames, ignore_index=True).to_csv(out_dir / "guided_aug_candidate_pool_stats.csv", index=False)
    pd.concat(guided_frames, ignore_index=True).to_csv(out_dir / "guided_aug_edge_expansion_stats.csv", index=False)
    pd.concat(runtime_frames, ignore_index=True).to_csv(out_dir / "guided_aug_runtime_stats.csv", index=False)

    rows = []
    for _, r in main_metrics.iterrows():
        rows.append(
            [
                r["pool_name"],
                int(r["n"]),
                f"{r['official_top1']:.4f}",
                f"{r['ranked_top1']:.4f}",
                f"{r['top3']:.4f}",
                f"{r['top5']:.4f}",
                f"{r['candidate_pool_oracle']:.4f}",
                f"{r['oracle_top5_gap']:.4f}",
                f"{r['avg_unique_candidates']:.2f}",
                f"{r['avg_raw_candidates']:.1f}",
            ]
        )
    _write_text(
        out_dir / "guided_aug_summary.md",
        "\n".join(
            [
                "# Guided Candidate Augmentation Summary",
                "",
                f"- Dense residual alpha grid: `{min(dense_alphas):g}` to `{max(dense_alphas):g}`, count `{len(dense_alphas)}`.",
                f"- Residual trajectory + orthogonal jitter: alpha `{', '.join(f'{a:g}' for a in jitter_alphas)}`, epsilon `{', '.join(f'{e:g}' for e in jitter_epsilons)}`, `{int(jitter_samples)}` samples each.",
                "- Mechanism-guided edge expansion: decoder top-M union edges incident to top residual-norm atoms.",
                "- Gradient atoms are not enabled in this run; residual-norm atoms are used as the stable mechanism proxy.",
                "- Ranking uses the existing decoder reconstruction score; it is not a probability or likelihood.",
                "",
                markdown_table(
                    ["pool", "n", "official_top1", "ranked_top1", "top3", "top5", "oracle", "oracle_top5_gap", "avg_unique", "avg_raw"],
                    rows,
                ),
            ]
        ),
    )
    det = main_metrics[main_metrics["pool_name"] == "deterministic"].iloc[0]
    dense = main_metrics[main_metrics["pool_name"] == "dense_residual"].iloc[0]
    jitter = main_metrics[main_metrics["pool_name"] == "residual_jitter"].iloc[0]
    guided = main_metrics[main_metrics["pool_name"] == "mechanism_guided_edges"].iloc[0]
    all_row = main_metrics[main_metrics["pool_name"] == "all_guided"].iloc[0]
    _write_text(
        out_dir / "guided_aug_final_note.md",
        "\n".join(
            [
                "# Guided Candidate Augmentation Final Note",
                "",
                f"Reported scope: n=`{int(det['n'])}`, RETRO only.",
                f"1. Dense residual vs deterministic: top5 `{det['top5']:.4f}` -> `{dense['top5']:.4f}`, oracle `{det['candidate_pool_oracle']:.4f}` -> `{dense['candidate_pool_oracle']:.4f}`.",
                f"2. Residual jitter vs dense residual: top5 `{dense['top5']:.4f}` -> `{jitter['top5']:.4f}`, oracle `{dense['candidate_pool_oracle']:.4f}` -> `{jitter['candidate_pool_oracle']:.4f}`.",
                f"3. Mechanism-guided edge expansion: top5 `{guided['top5']:.4f}`, oracle `{guided['candidate_pool_oracle']:.4f}`.",
                f"4. All guided pool: top5 `{all_row['top5']:.4f}`, oracle `{all_row['candidate_pool_oracle']:.4f}`, oracle-top5 gap `{all_row['oracle_top5_gap']:.4f}`.",
                f"5. Full-test policy: {full_skipped_reason}",
                "6. Recommendation: appendix/internal sanity only; not a leaderboard claim.",
                "7. Caveats: this is non-AR graph/latent candidate augmentation, not SMILES beam search; decoder reconstruction score is not calibrated likelihood; gradient atom expansion was not used because residual-norm atoms are the stable available mechanism proxy; main mechanistic analyses remain based on official deterministic top-1.",
            ]
        ),
    )
    return smoke_metrics, sensitivity_metrics, full_metrics


def _write_main_outputs(out_dir: Path, args: argparse.Namespace, outputs: Dict[str, pd.DataFrame], eval_metrics: pd.DataFrame) -> None:
    outputs["score_tensor_stats"].to_csv(out_dir / "topk_score_tensor_stats.csv", index=False)
    outputs["candidate_pool_stats"].to_csv(out_dir / "topk_candidate_pool_stats.csv", index=False)
    outputs["candidate_scores"].to_csv(out_dir / "topk_candidate_scores.csv", index=False)
    outputs["dedup_stats"].to_csv(out_dir / "topk_dedup_stats.csv", index=False)
    outputs["success_cases"].to_csv(out_dir / "topk_success_cases.csv", index=False)
    outputs["missing_gt_cases"].to_csv(out_dir / "topk_missing_gt_cases.csv", index=False)
    eval_metrics.to_csv(out_dir / "topk_eval_metrics.csv", index=False)

    score_stats = outputs["global_score_stats"].iloc[0].to_dict()
    _write_text(
        out_dir / "topk_score_metadata.md",
        "\n".join(
            [
                "# Decoder Score Metadata",
                "",
                "- Score tensor: `bond_score`, shape `[L, L]` per sample after selecting the batch row.",
                "- Meaning: continuous predicted target-bond value from `M_decoder.bond_decoder(..., return_logits=True)`.",
                "- Relationship to official decode: official deterministic bond graph is `round(bond_score)` clamped to bond orders 0-4, with the same decoder-facing S1 state and export policy.",
                "- Caveat: this is a reconstruction score/value, not a calibrated probability or log-likelihood.",
                "",
                markdown_table(
                    ["direction", "mean", "std", "min", "max"],
                    [[args.direction, f"{score_stats['mean']:.4f}", f"{score_stats['std']:.4f}", f"{score_stats['min']:.4f}", f"{score_stats['max']:.4f}"]],
                ),
            ]
        ),
    )

    pool = outputs["candidate_pool_stats"]
    _write_text(
        out_dir / "topk_candidate_generation_summary.md",
        "\n".join(
            [
                "# Candidate Generation Summary",
                "",
                f"- top_M_edges: `{args.top_m_edges}`",
                f"- max_edit_size: `{args.max_edit_size}`",
                f"- beam_size: `{args.beam_size}`",
                f"- max_candidates_per_sample: `{args.max_candidates_per_sample}`",
                "- Candidate edit orders are derived deterministically from nearest integer bond orders to the continuous target-bond score.",
                "- The official argmax graph is forcibly inserted into every candidate pool.",
                "",
                markdown_table(
                    ["metric", "value"],
                    [
                        ["avg raw candidates", f"{pool['raw_candidates'].mean():.2f}"],
                        ["avg valid candidates", f"{pool['valid_candidates'].mean():.2f}"],
                        ["avg unique candidates", f"{pool['unique_candidates'].mean():.2f}"],
                        ["official top-1 in pool", f"{pool['official_top1_in_candidate_pool'].mean():.4f}"],
                        ["GT in pool", f"{pool['gt_in_candidate_pool'].mean():.4f}"],
                        ["generation failures", int(pool["generation_failure_count"].sum())],
                    ],
                ),
            ]
        ),
    )

    _write_text(
        out_dir / "topk_candidate_scoring_summary.md",
        "\n".join(
            [
                "# Candidate Scoring Summary",
                "",
                "- `simple_edit_score`: deterministic edit-local score over selected edited edges, using closeness to the continuous decoder target-bond value plus a small edit-evidence term.",
                "- `full_reconstruction_score`: negative squared error between the full candidate bond matrix and the decoder continuous target-bond values over active pairs.",
                "- Invalid candidates are not assigned a probability; ranking places valid unique candidates before invalid candidates.",
                "- Scores are decoder reconstruction scores, not calibrated likelihoods.",
            ]
        ),
    )

    dedup = outputs["dedup_stats"]
    _write_text(
        out_dir / "topk_canonicalization_summary.md",
        "\n".join(
            [
                "# Canonicalization And Dedup Summary",
                "",
                "- Molecules are converted through the repository `result2mol` path used by official decode utilities.",
                "- RDKit canonicalization removes atom mapping and ignores stereochemistry, matching the existing eval policy.",
                "- Retrosynthesis precursor components are split on `.`, canonicalized independently, sorted, and rejoined.",
                "- Dedup policy: keep the best full-reconstruction candidate for each canonical precursor set.",
                "- Ranking policy: valid unique candidates first, then higher decoder reconstruction score, fewer sanitize problems, smaller edit size, deterministic canonical string.",
                "",
                markdown_table(
                    ["avg raw", "avg unique", "avg removed", "avg invalid"],
                    [[f"{dedup['raw_candidates'].mean():.2f}", f"{dedup['unique_canonical_candidates'].mean():.2f}", f"{dedup['duplicates_removed'].mean():.2f}", f"{dedup['invalid_candidates'].mean():.2f}"]],
                ),
            ]
        ),
    )

    rows = []
    for _, r in eval_metrics.iterrows():
        rows.append(
            [
                r["direction"],
                r["split"],
                r["ranking_score_name"],
                int(r["n"]),
                f"{r['official_top1']:.4f}",
                f"{r['ranked_top1']:.4f}",
                f"{r['top3']:.4f}",
                f"{r['top5']:.4f}",
                f"{r['valid_rate']:.4f}",
                f"{r['avg_unique_candidates']:.2f}",
            ]
        )
    _write_text(
        out_dir / "topk_eval_summary.md",
        "\n".join(
            [
                "# Top-k Evaluation Summary",
                "",
                markdown_table(
                    [
                        "direction",
                        "split",
                        "ranker",
                        "n",
                        "official_top1",
                        "ranked_top1",
                        "top3",
                        "top5",
                        "valid_rate",
                        "avg_unique_candidates",
                    ],
                    rows,
                ),
                "",
                "Ranked top-1 can differ from official deterministic top-1 because candidate ranking deduplicates graph candidates and scores complete candidate graphs under a separately defined reconstruction score. It does not replace the official top-1 used by mechanistic analyses.",
            ]
        ),
    )

    success = outputs["success_cases"]
    missing = outputs["missing_gt_cases"]
    _write_text(
        out_dir / "topk_error_inspection_summary.md",
        "\n".join(
            [
                "# Error Inspection Summary",
                "",
                markdown_table(
                    ["case type", "count"],
                    [
                        ["GT in top-5 but not top-1", int(len(success))],
                        ["GT not in candidate pool", int(len(missing))],
                    ],
                ),
                "",
                "Failure attribution is heuristic: `missing_gt_edit_edge_not_in_top_m` and `edit_size_gt_max_edit_size` are detected from H5 bond tensors; atom/charge/aroma mismatch is not exhaustively diagnosed.",
            ]
        ),
    )


def run_sensitivity(
    *,
    args: argparse.Namespace,
    model: torch.nn.Module,
    base_dataset,
    base_ids: Sequence[int],
    device: torch.device,
    out_dir: Path,
) -> pd.DataFrame:
    n = len(base_ids)
    max_n = int(args.sensitivity_max_samples)
    if max_n > 0 and n > max_n:
        dataset = Subset(base_dataset, list(range(max_n))) if not isinstance(base_dataset, Subset) else Subset(base_dataset.dataset, list(base_ids[:max_n]))
        selected_ids = list(base_ids[:max_n])
    else:
        dataset = base_dataset
        selected_ids = list(base_ids)

    rows: List[Dict[str, Any]] = []
    for top_m, max_edit, beam in DEFAULT_SENSITIVITY:
        outs = process_candidates(
            model=model,
            dataset=dataset,
            selected_ids=selected_ids,
            device=device,
            direction=args.direction,
            split=args.split,
            batch_size=args.batch_size,
            top_m_edges=top_m,
            max_edit_size=max_edit,
            beam_size=beam,
            max_candidates_per_sample=args.max_candidates_per_sample,
            orders_per_edge=args.orders_per_edge,
            desc=f"sensitivity-M{top_m}-E{max_edit}-B{beam}",
        )
        metrics = _aggregate_eval(outs["eval_per_sample"])
        metrics = metrics[metrics["ranking_score_name"] == "full_reconstruction_score"].copy()
        for _, r in metrics.iterrows():
            rows.append(
                {
                    "direction": args.direction,
                    "split": args.split,
                    "n": int(r["n"]),
                    "top_M_edges": int(top_m),
                    "max_edit_size": int(max_edit),
                    "beam_size": int(beam),
                    "ranked_top1": float(r["ranked_top1"]),
                    "top3": float(r["top3"]),
                    "top5": float(r["top5"]),
                    "candidate_pool_oracle": float(r["candidate_pool_oracle"]),
                    "avg_unique_candidates": float(r["avg_unique_candidates"]),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "topk_sensitivity_metrics.csv", index=False)
    _write_text(
        out_dir / "topk_sensitivity_summary.md",
        "\n".join(
            [
                "# Sensitivity Summary",
                "",
                "Small deterministic sensitivity sweep over graph enumeration settings. These rows use `full_reconstruction_score` ranking.",
                "",
                markdown_table(
                    ["top_M_edges", "max_edit_size", "beam_size", "n", "ranked_top1", "top3", "top5", "oracle", "avg_unique"],
                    [
                        [
                            int(r.top_M_edges),
                            int(r.max_edit_size),
                            int(r.beam_size),
                            int(r.n),
                            f"{r.ranked_top1:.4f}",
                            f"{r.top3:.4f}",
                            f"{r.top5:.4f}",
                            f"{r.candidate_pool_oracle:.4f}",
                            f"{r.avg_unique_candidates:.2f}",
                        ]
                        for r in df.itertuples(index=False)
                    ],
                ),
            ]
        ),
    )
    if len(df):
        labels = [f"M{r.top_M_edges}/E{r.max_edit_size}/B{r.beam_size}" for r in df.itertuples(index=False)]
        x = np.arange(len(df))
        fig, ax = plt.subplots(figsize=(max(7, len(df) * 1.2), 4))
        ax.plot(x, df["ranked_top1"], marker="o", label="ranked top-1")
        ax.plot(x, df["top3"], marker="o", label="top-3")
        ax.plot(x, df["top5"], marker="o", label="top-5")
        ax.plot(x, df["candidate_pool_oracle"], marker="o", label="pool oracle")
        ax.set_xticks(x, labels, rotation=30, ha="right")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Exact match")
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "topk_sensitivity_plot.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    return df


def _write_final_note(out_dir: Path, eval_metrics: pd.DataFrame, sens_df: pd.DataFrame | None) -> None:
    primary = eval_metrics[eval_metrics["ranking_score_name"] == "full_reconstruction_score"]
    row = primary.iloc[0] if len(primary) else eval_metrics.iloc[0]
    unstable = False
    if sens_df is not None and len(sens_df) > 1:
        unstable = float(sens_df["top5"].max() - sens_df["top5"].min()) > 0.03
    limiter = "candidate generation coverage"
    if float(row.get("candidate_pool_oracle", 0.0)) - float(row.get("top5", 0.0)) > 0.05:
        limiter = "scoring/ranking"
    elif float(row.get("candidate_pool_oracle", 0.0)) < 0.75:
        limiter = "candidate generation coverage"

    conclusion = (
        "Top-k candidate generation is sensitive to enumeration/scoring choices; report official top-1 in the main paper and keep top-k as internal sanity."
        if unstable
        else "A deterministic graph candidate ranking can be reported for appendix context, with non-AR caveats."
    )
    _write_text(
        out_dir / "topk_graph_candidate_ranking_final_note.md",
        "\n".join(
            [
                "# Top-k Graph Candidate Ranking Final Note",
                "",
                f"1. Reproducible top-k definition: yes, as deterministic graph-level enumeration plus decoder reconstruction-score ranking. It is not SMILES beam search.",
                f"2. Top-3 / Top-5: `{row['top3']:.4f}` / `{row['top5']:.4f}` for `{row['ranking_score_name']}` on n=`{int(row['n'])}`.",
                f"3. Ranked top-1 vs official top-1: ranked `{row['ranked_top1']:.4f}`, official `{row['official_top1']:.4f}`, ranked-top1-equals-official `{row['ranked_top1_equals_official']:.4f}`.",
                f"4. Main limiter: {limiter}. Pool oracle is `{row['candidate_pool_oracle']:.4f}`.",
                "5. Main-paper suitability: no. This is not a main contribution or SOTA leaderboard claim.",
                "6. Recommended placement: appendix/internal sanity only.",
                "7. Caveats: non-AR graph enumeration is not autoregressive SMILES beam search; decoder score is not calibrated likelihood; literature top-k may not be apples-to-apples; all mechanistic analysis remains based on official deterministic top-1.",
                "",
                conclusion,
            ]
        ),
    )


def main() -> None:
    args = parse_args()
    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    if bool(args.guided_augmentation_only):
        out_dir = ensure_dir(args.guided_augmentation_output_dir)
    elif bool(args.s0_node_noise_only):
        out_dir = ensure_dir(args.s0_node_noise_output_dir)
    elif bool(args.gaussian_v2_only):
        out_dir = ensure_dir(args.gaussian_v2_output_dir)
    elif bool(args.latent_perturb_only):
        out_dir = ensure_dir(args.latent_perturb_output_dir)
    elif bool(args.stochastic_only):
        out_dir = ensure_dir(args.stochastic_output_dir)
    else:
        out_dir = ensure_dir(args.output_dir)
    device = torch.device(args.device)
    model, _cfg = load_model(args.checkpoint, device)
    model.eval()

    full_dataset = load_h5_dataset(args.split, args.h5_root)
    sanity_dataset, sanity_ids = _selected_dataset(full_dataset, int(args.official_sanity_max_samples))
    sanity = run_official_top1_sanity(
        model=model,
        dataset=sanity_dataset,
        selected_ids=sanity_ids,
        device=device,
        direction=args.direction,
        split=args.split,
        batch_size=args.batch_size,
        out_dir=out_dir,
    )
    official_top1 = float(sanity.iloc[0]["official_top1_exact_match"])
    if (
        args.direction == "retro"
        and args.split == "test"
        and int(args.official_sanity_max_samples) <= 0
        and not (float(args.min_full_retro_official_top1) <= official_top1 <= float(args.max_full_retro_official_top1))
    ):
        raise RuntimeError(
            f"Official retro full-test top-1 sanity failed: got {official_top1:.4f}, "
            f"expected around 0.6441. Stop before top-k candidate ranking."
        )

    if (
        not bool(args.stochastic_only)
        and not bool(args.latent_perturb_only)
        and not bool(args.gaussian_v2_only)
        and not bool(args.s0_node_noise_only)
        and not bool(args.guided_augmentation_only)
    ):
        rank_dataset, rank_ids = _selected_dataset(full_dataset, int(args.max_samples))
        outputs = process_candidates(
            model=model,
            dataset=rank_dataset,
            selected_ids=rank_ids,
            device=device,
            direction=args.direction,
            split=args.split,
            batch_size=args.batch_size,
            top_m_edges=args.top_m_edges,
            max_edit_size=args.max_edit_size,
            beam_size=args.beam_size,
            max_candidates_per_sample=args.max_candidates_per_sample,
            orders_per_edge=args.orders_per_edge,
            desc="topk-candidates",
        )
        eval_metrics = _aggregate_eval(outputs["eval_per_sample"])
        _write_main_outputs(out_dir, args, outputs, eval_metrics)

        sens_df = None
        if not bool(args.skip_sensitivity):
            sens_df = run_sensitivity(
                args=args,
                model=model,
                base_dataset=rank_dataset,
                base_ids=rank_ids,
                device=device,
                out_dir=out_dir,
            )
        _write_final_note(out_dir, eval_metrics, sens_df)
        print(f"Saved top-k graph candidate ranking outputs to {out_dir}")

    if bool(args.run_stochastic) or bool(args.stochastic_only):
        stochastic_out_dir = ensure_dir(args.stochastic_output_dir)
        settings = _stochastic_settings_from_args(args)
        if len(settings) == 0:
            raise ValueError("No stochastic settings provided.")
        smoke_dataset, smoke_ids = _selected_dataset(full_dataset, int(args.stochastic_max_samples))
        smoke_outputs = process_stochastic_candidates(
            model=model,
            dataset=smoke_dataset,
            selected_ids=smoke_ids,
            device=device,
            direction=args.direction,
            split=args.split,
            batch_size=args.batch_size,
            deterministic_top_m_edges=args.top_m_edges,
            deterministic_max_edit_size=args.max_edit_size,
            deterministic_beam_size=args.beam_size,
            max_candidates_per_sample=args.max_candidates_per_sample,
            orders_per_edge=args.orders_per_edge,
            settings=settings,
            seed=int(args.seed),
            desc="stochastic-smoke",
        )
        sensitivity_dataset, sensitivity_ids = _selected_dataset(full_dataset, int(args.stochastic_sensitivity_max_samples))
        sensitivity_outputs = process_stochastic_candidates(
            model=model,
            dataset=sensitivity_dataset,
            selected_ids=sensitivity_ids,
            device=device,
            direction=args.direction,
            split=args.split,
            batch_size=args.batch_size,
            deterministic_top_m_edges=args.top_m_edges,
            deterministic_max_edit_size=args.max_edit_size,
            deterministic_beam_size=args.beam_size,
            max_candidates_per_sample=args.max_candidates_per_sample,
            orders_per_edge=args.orders_per_edge,
            settings=settings,
            seed=int(args.seed),
            desc="stochastic-sensitivity",
        )
        full_outputs = None
        full_config = _parse_stochastic_full_config(args.stochastic_full_config)
        if bool(args.stochastic_run_full) and full_config is not None:
            full_outputs = process_stochastic_candidates(
                model=model,
                dataset=full_dataset,
                selected_ids=list(range(len(full_dataset))),
                device=device,
                direction=args.direction,
                split=args.split,
                batch_size=args.batch_size,
                deterministic_top_m_edges=args.top_m_edges,
                deterministic_max_edit_size=args.max_edit_size,
                deterministic_beam_size=args.beam_size,
                max_candidates_per_sample=args.max_candidates_per_sample,
                orders_per_edge=args.orders_per_edge,
                settings=[full_config],
                seed=int(args.seed),
                desc="stochastic-full",
            )
        write_stochastic_outputs(
            out_dir=stochastic_out_dir,
            args=args,
            smoke_outputs=smoke_outputs,
            sensitivity_outputs=sensitivity_outputs,
            full_outputs=full_outputs,
        )
        print(f"Saved stochastic top-k graph candidate ranking outputs to {stochastic_out_dir}")

    if bool(args.run_latent_perturb) or bool(args.latent_perturb_only):
        if args.direction != "retro":
            raise ValueError("Latent perturbation candidate augmentation is RETRO-only.")
        latent_out_dir = ensure_dir(args.latent_perturb_output_dir)
        alphas = _parse_float_values(args.latent_perturb_alphas)
        gaussian_settings = _latent_settings_from_args(args)
        if not alphas:
            raise ValueError("No latent perturbation alphas provided.")
        if not gaussian_settings:
            raise ValueError("No latent perturbation Gaussian settings provided.")

        smoke_dataset, smoke_ids = _selected_dataset(full_dataset, int(args.latent_perturb_max_samples))
        smoke_outputs = process_latent_perturb_candidates(
            model=model,
            dataset=smoke_dataset,
            selected_ids=smoke_ids,
            device=device,
            direction=args.direction,
            split=args.split,
            batch_size=args.batch_size,
            deterministic_top_m_edges=args.top_m_edges,
            deterministic_max_edit_size=args.max_edit_size,
            deterministic_beam_size=args.beam_size,
            max_candidates_per_sample=args.max_candidates_per_sample,
            orders_per_edge=args.orders_per_edge,
            alphas=alphas,
            gaussian_settings=gaussian_settings,
            seed=int(args.seed),
            desc="latent-perturb-smoke",
        )
        sensitivity_dataset, sensitivity_ids = _selected_dataset(full_dataset, int(args.latent_perturb_sensitivity_max_samples))
        sensitivity_outputs = process_latent_perturb_candidates(
            model=model,
            dataset=sensitivity_dataset,
            selected_ids=sensitivity_ids,
            device=device,
            direction=args.direction,
            split=args.split,
            batch_size=args.batch_size,
            deterministic_top_m_edges=args.top_m_edges,
            deterministic_max_edit_size=args.max_edit_size,
            deterministic_beam_size=args.beam_size,
            max_candidates_per_sample=args.max_candidates_per_sample,
            orders_per_edge=args.orders_per_edge,
            alphas=alphas,
            gaussian_settings=gaussian_settings,
            seed=int(args.seed),
            desc="latent-perturb-sensitivity",
        )
        sensitivity_metrics = _aggregate_latent_eval(sensitivity_outputs)
        best = sensitivity_metrics.iloc[0]
        improvement = float(best["all_perturb_oracle"] - best["deterministic_oracle"])
        full_outputs = None
        full_reason = (
            f"Full test skipped because sensitivity oracle improvement `{improvement:.4f}` "
            f"is below threshold `{float(args.latent_perturb_full_improvement_threshold):.4f}`."
        )
        if bool(args.latent_perturb_force_full) or improvement >= float(args.latent_perturb_full_improvement_threshold):
            full_setting = [(float(best["sigma"]), int(best["gaussian_samples"]))]
            full_outputs = process_latent_perturb_candidates(
                model=model,
                dataset=full_dataset,
                selected_ids=list(range(len(full_dataset))),
                device=device,
                direction=args.direction,
                split=args.split,
                batch_size=args.batch_size,
                deterministic_top_m_edges=args.top_m_edges,
                deterministic_max_edit_size=args.max_edit_size,
                deterministic_beam_size=args.beam_size,
                max_candidates_per_sample=args.max_candidates_per_sample,
                orders_per_edge=args.orders_per_edge,
                alphas=alphas,
                gaussian_settings=full_setting,
                seed=int(args.seed),
                desc="latent-perturb-full",
            )
            full_reason = (
                f"Full test run for best sensitivity setting `sigma{float(best['sigma']):g}_N{int(best['gaussian_samples'])}` "
                f"because improvement `{improvement:.4f}` met threshold or was forced."
            )
        write_latent_perturb_outputs(
            out_dir=latent_out_dir,
            smoke_outputs=smoke_outputs,
            sensitivity_outputs=sensitivity_outputs,
            full_outputs=full_outputs,
            full_skipped_reason=full_reason,
        )
        print(f"Saved latent perturbation top-k outputs to {latent_out_dir}")

    if bool(args.run_gaussian_v2) or bool(args.gaussian_v2_only):
        if args.direction != "retro":
            raise ValueError("Gaussian latent noise sampling v2 is RETRO-only.")
        gaussian_out_dir = ensure_dir(args.gaussian_v2_output_dir)
        alphas = _parse_float_values(args.gaussian_v2_alphas)
        base_states = _parse_base_states(args.gaussian_v2_base_states)
        smoke_sigmas = _parse_float_values(args.gaussian_v2_smoke_sigmas)
        sensitivity_sigmas = _parse_float_values(args.gaussian_v2_sigmas)
        seeds = _parse_int_values(args.gaussian_v2_seeds)
        if not alphas:
            raise ValueError("No Gaussian v2 residual dosage alphas provided.")
        if not base_states:
            raise ValueError("No Gaussian v2 base states provided.")
        if not smoke_sigmas or not sensitivity_sigmas:
            raise ValueError("No Gaussian v2 sigma settings provided.")
        if not seeds:
            raise ValueError("No Gaussian v2 seeds provided.")

        smoke_dataset, smoke_ids = _selected_dataset(full_dataset, int(args.gaussian_v2_max_samples))
        smoke_outputs = process_gaussian_v2_candidates(
            model=model,
            dataset=smoke_dataset,
            selected_ids=smoke_ids,
            device=device,
            direction=args.direction,
            split=args.split,
            batch_size=args.batch_size,
            deterministic_top_m_edges=args.top_m_edges,
            deterministic_max_edit_size=args.max_edit_size,
            deterministic_beam_size=args.beam_size,
            max_candidates_per_sample=args.max_candidates_per_sample,
            orders_per_edge=args.orders_per_edge,
            alphas=alphas,
            base_states=base_states,
            sigma_scales=smoke_sigmas,
            num_samples=int(args.gaussian_v2_smoke_num_samples),
            seeds=seeds[:1],
            decode_chunk_size=int(args.gaussian_v2_decode_chunk_size),
            desc="gaussian-v2-smoke",
        )
        sensitivity_dataset, sensitivity_ids = _selected_dataset(full_dataset, int(args.gaussian_v2_sensitivity_max_samples))
        sensitivity_outputs = process_gaussian_v2_candidates(
            model=model,
            dataset=sensitivity_dataset,
            selected_ids=sensitivity_ids,
            device=device,
            direction=args.direction,
            split=args.split,
            batch_size=args.batch_size,
            deterministic_top_m_edges=args.top_m_edges,
            deterministic_max_edit_size=args.max_edit_size,
            deterministic_beam_size=args.beam_size,
            max_candidates_per_sample=args.max_candidates_per_sample,
            orders_per_edge=args.orders_per_edge,
            alphas=alphas,
            base_states=base_states,
            sigma_scales=sensitivity_sigmas,
            num_samples=int(args.gaussian_v2_num_samples),
            seeds=seeds,
            decode_chunk_size=int(args.gaussian_v2_decode_chunk_size),
            desc="gaussian-v2-sensitivity",
        )
        sensitivity_metrics = _aggregate_gaussian_v2_eval(sensitivity_outputs)
        gaussian_pool = sensitivity_metrics[sensitivity_metrics["pool_variant"].isin(["gaussian", "all_gaussian"])].copy()
        gaussian_pool = gaussian_pool.sort_values(["candidate_pool_oracle", "top5", "setting"], ascending=[False, False, True])
        best = gaussian_pool.iloc[0]
        det_row = sensitivity_metrics[sensitivity_metrics["pool_variant"] == "deterministic"].iloc[0]
        improvement = float(best["candidate_pool_oracle"] - det_row["candidate_pool_oracle"])
        full_outputs = None
        full_reason = (
            f"Full Gaussian run skipped because best 512-sample Gaussian oracle improvement `{improvement:.4f}` "
            f"is below threshold `{float(args.gaussian_v2_full_improvement_threshold):.4f}`."
        )
        if bool(args.gaussian_v2_force_full) or improvement >= float(args.gaussian_v2_full_improvement_threshold):
            full_base_states = base_states if str(best["base_state"]) == "all_gaussian" else [str(best["base_state"])]
            full_outputs = process_gaussian_v2_candidates(
                model=model,
                dataset=full_dataset,
                selected_ids=list(range(len(full_dataset))),
                device=device,
                direction=args.direction,
                split=args.split,
                batch_size=args.batch_size,
                deterministic_top_m_edges=args.top_m_edges,
                deterministic_max_edit_size=args.max_edit_size,
                deterministic_beam_size=args.beam_size,
                max_candidates_per_sample=args.max_candidates_per_sample,
                orders_per_edge=args.orders_per_edge,
                alphas=alphas,
                base_states=full_base_states,
                sigma_scales=[float(best["sigma_scale"])],
                num_samples=int(best["num_samples_per_reaction"]),
                seeds=[int(best["seed"])],
                decode_chunk_size=int(args.gaussian_v2_decode_chunk_size),
                desc="gaussian-v2-full",
            )
            full_reason = (
                f"Full test run for best 512-sample Gaussian setting `{best['setting']}` "
                f"because oracle improvement `{improvement:.4f}` met threshold or was forced."
            )
        write_gaussian_v2_outputs(
            out_dir=gaussian_out_dir,
            smoke_outputs=smoke_outputs,
            sensitivity_outputs=sensitivity_outputs,
            full_outputs=full_outputs,
            full_skipped_reason=full_reason,
        )
        print(f"Saved Gaussian v2 top-k outputs to {gaussian_out_dir}")

    if bool(args.run_s0_node_noise) or bool(args.s0_node_noise_only):
        if args.direction != "retro":
            raise ValueError("S0 node-noise candidate generation is RETRO-only.")
        s0_out_dir = ensure_dir(args.s0_node_noise_output_dir)
        alphas = _parse_float_values(args.s0_node_noise_alphas)
        smoke_temps = _parse_float_values(args.s0_node_noise_smoke_temps)
        sensitivity_temps = _parse_float_values(args.s0_node_noise_temps)
        ranking_specs = _s0_ranking_grid(
            _parse_float_values(args.s0_node_noise_beta_values),
            _parse_float_values(args.s0_node_noise_gamma_values),
            _parse_float_values(args.s0_node_noise_lambda_invalid_values),
        )
        if not alphas:
            raise ValueError("No S0 node-noise residual dosage alphas provided.")
        if not smoke_temps or not sensitivity_temps:
            raise ValueError("No S0 node-noise temperature settings provided.")

        smoke_dataset, smoke_ids = _selected_dataset(full_dataset, int(args.s0_node_noise_max_samples))
        smoke_outputs = process_s0_node_noise_candidates(
            model=model,
            dataset=smoke_dataset,
            selected_ids=smoke_ids,
            device=device,
            direction=args.direction,
            split=args.split,
            batch_size=args.batch_size,
            deterministic_top_m_edges=args.top_m_edges,
            deterministic_max_edit_size=args.max_edit_size,
            deterministic_beam_size=args.beam_size,
            max_candidates_per_sample=args.max_candidates_per_sample,
            orders_per_edge=args.orders_per_edge,
            alphas=alphas,
            temps=smoke_temps,
            samples_per_temp=int(args.s0_node_noise_smoke_samples_per_temp),
            ranking_specs=[{"ranking_name": "reconstruction_score", "beta": 0.0, "gamma": 0.0, "lambda_invalid": 0.0}],
            seed=int(args.seed),
            decode_chunk_size=int(args.s0_node_noise_decode_chunk_size),
            clip_ratio=float(args.s0_node_noise_clip_ratio),
            desc="s0-node-noise-smoke",
        )
        sensitivity_dataset, sensitivity_ids = _selected_dataset(full_dataset, int(args.s0_node_noise_sensitivity_max_samples))
        sensitivity_outputs = process_s0_node_noise_candidates(
            model=model,
            dataset=sensitivity_dataset,
            selected_ids=sensitivity_ids,
            device=device,
            direction=args.direction,
            split=args.split,
            batch_size=args.batch_size,
            deterministic_top_m_edges=args.top_m_edges,
            deterministic_max_edit_size=args.max_edit_size,
            deterministic_beam_size=args.beam_size,
            max_candidates_per_sample=args.max_candidates_per_sample,
            orders_per_edge=args.orders_per_edge,
            alphas=alphas,
            temps=sensitivity_temps,
            samples_per_temp=int(args.s0_node_noise_samples_per_temp),
            ranking_specs=ranking_specs,
            seed=int(args.seed),
            decode_chunk_size=int(args.s0_node_noise_decode_chunk_size),
            clip_ratio=float(args.s0_node_noise_clip_ratio),
            desc="s0-node-noise-sensitivity",
        )
        sensitivity_metrics = _aggregate_s0_eval(sensitivity_outputs)
        det_best = (
            sensitivity_metrics[sensitivity_metrics["pool_name"] == "deterministic"]
            .sort_values(["top5", "candidate_pool_oracle"], ascending=False)
            .iloc[0]
        )
        noise_best = (
            sensitivity_metrics[sensitivity_metrics["pool_name"] == "deterministic_s0_noise"]
            .sort_values(["top5", "candidate_pool_oracle"], ascending=False)
            .iloc[0]
        )
        oracle_improvement = float(noise_best["candidate_pool_oracle"] - det_best["candidate_pool_oracle"])
        top5_improvement = float(noise_best["top5"] - det_best["top5"])
        full_outputs = None
        full_reason = (
            f"Full S0 node-noise run skipped because 512-sample oracle improvement `{oracle_improvement:.4f}` "
            f"and top5 improvement `{top5_improvement:.4f}` are below threshold `{float(args.s0_node_noise_full_improvement_threshold):.4f}`."
        )
        if (
            bool(args.s0_node_noise_force_full)
            or oracle_improvement >= float(args.s0_node_noise_full_improvement_threshold)
            or top5_improvement >= float(args.s0_node_noise_full_improvement_threshold)
        ):
            top_specs = (
                sensitivity_metrics[
                    sensitivity_metrics["pool_name"].isin(
                        ["deterministic_s0_noise", "deterministic_residual_dosage_s0_noise"]
                    )
                ]
                .sort_values(["top5", "candidate_pool_oracle"], ascending=False)
                .drop_duplicates(subset=["ranking_name", "beta", "gamma", "lambda_invalid"])
                .head(max(1, int(args.s0_node_noise_full_ranking_limit)))
            )
            full_specs = [
                {
                    "ranking_name": str(r["ranking_name"]),
                    "beta": float(r["beta"]),
                    "gamma": float(r["gamma"]),
                    "lambda_invalid": float(r["lambda_invalid"]),
                }
                for _, r in top_specs.iterrows()
            ]
            if not any(s["ranking_name"] == "reconstruction_score" for s in full_specs):
                full_specs.append({"ranking_name": "reconstruction_score", "beta": 0.0, "gamma": 0.0, "lambda_invalid": 0.0})
            full_outputs = process_s0_node_noise_candidates(
                model=model,
                dataset=full_dataset,
                selected_ids=list(range(len(full_dataset))),
                device=device,
                direction=args.direction,
                split=args.split,
                batch_size=args.batch_size,
                deterministic_top_m_edges=args.top_m_edges,
                deterministic_max_edit_size=args.max_edit_size,
                deterministic_beam_size=args.beam_size,
                max_candidates_per_sample=args.max_candidates_per_sample,
                orders_per_edge=args.orders_per_edge,
                alphas=alphas,
                temps=sensitivity_temps,
                samples_per_temp=int(args.s0_node_noise_samples_per_temp),
                ranking_specs=full_specs,
                seed=int(args.seed),
                decode_chunk_size=int(args.s0_node_noise_decode_chunk_size),
                clip_ratio=float(args.s0_node_noise_clip_ratio),
                desc="s0-node-noise-full",
            )
            full_reason = (
                f"Full test run because 512-sample S0 node-noise oracle delta `{oracle_improvement:.4f}` "
                f"or top5 delta `{top5_improvement:.4f}` met threshold or was forced. "
                "Full ranking settings: "
                + ", ".join(
                    f"{s['ranking_name']}(beta={float(s['beta']):g},gamma={float(s['gamma']):g},lambda={float(s['lambda_invalid']):g})"
                    for s in full_specs
                )
                + "."
            )
        write_s0_node_noise_outputs(
            out_dir=s0_out_dir,
            args=args,
            smoke_outputs=smoke_outputs,
            sensitivity_outputs=sensitivity_outputs,
            full_outputs=full_outputs,
            full_skipped_reason=full_reason,
            ranking_specs=ranking_specs,
        )
        print(f"Saved S0 node-noise top-k outputs to {s0_out_dir}")

    if bool(args.run_guided_augmentation) or bool(args.guided_augmentation_only):
        if args.direction != "retro":
            raise ValueError("Guided candidate augmentation is RETRO-only.")
        guided_out_dir = ensure_dir(args.guided_augmentation_output_dir)
        dense_alphas = _dense_alpha_grid(
            float(args.guided_dense_alpha_start),
            float(args.guided_dense_alpha_stop),
            float(args.guided_dense_alpha_step),
        )
        jitter_alphas = _parse_float_values(args.guided_jitter_alphas)
        jitter_epsilons = _parse_float_values(args.guided_jitter_epsilons)
        if not dense_alphas or not jitter_alphas or not jitter_epsilons:
            raise ValueError("Guided augmentation needs non-empty dense alpha, jitter alpha, and jitter epsilon settings.")
        smoke_dataset, smoke_ids = _selected_dataset(full_dataset, int(args.guided_augmentation_max_samples))
        smoke_outputs = process_guided_augmentation_candidates(
            model=model,
            dataset=smoke_dataset,
            selected_ids=smoke_ids,
            device=device,
            direction=args.direction,
            split=args.split,
            batch_size=args.batch_size,
            deterministic_top_m_edges=args.top_m_edges,
            deterministic_max_edit_size=args.max_edit_size,
            deterministic_beam_size=args.beam_size,
            max_candidates_per_sample=args.max_candidates_per_sample,
            orders_per_edge=args.orders_per_edge,
            dense_alphas=dense_alphas,
            jitter_alphas=jitter_alphas,
            jitter_epsilons=jitter_epsilons,
            jitter_samples=int(args.guided_jitter_samples),
            jitter_chunk_size=int(args.guided_jitter_decode_chunk_size),
            top_residual_atoms=int(args.guided_top_residual_atoms),
            max_incident_edges=int(args.guided_max_incident_edges),
            seed=int(args.seed),
            desc="guided-aug-smoke",
        )
        sensitivity_dataset, sensitivity_ids = _selected_dataset(full_dataset, int(args.guided_augmentation_sensitivity_max_samples))
        sensitivity_outputs = process_guided_augmentation_candidates(
            model=model,
            dataset=sensitivity_dataset,
            selected_ids=sensitivity_ids,
            device=device,
            direction=args.direction,
            split=args.split,
            batch_size=args.batch_size,
            deterministic_top_m_edges=args.top_m_edges,
            deterministic_max_edit_size=args.max_edit_size,
            deterministic_beam_size=args.beam_size,
            max_candidates_per_sample=args.max_candidates_per_sample,
            orders_per_edge=args.orders_per_edge,
            dense_alphas=dense_alphas,
            jitter_alphas=jitter_alphas,
            jitter_epsilons=jitter_epsilons,
            jitter_samples=int(args.guided_jitter_samples),
            jitter_chunk_size=int(args.guided_jitter_decode_chunk_size),
            top_residual_atoms=int(args.guided_top_residual_atoms),
            max_incident_edges=int(args.guided_max_incident_edges),
            seed=int(args.seed),
            desc="guided-aug-sensitivity",
        )
        sensitivity_metrics = _aggregate_guided_eval(sensitivity_outputs)
        det = sensitivity_metrics[sensitivity_metrics["pool_name"] == "deterministic"].iloc[0]
        best = sensitivity_metrics.sort_values(["candidate_pool_oracle", "top5"], ascending=False).iloc[0]
        improvement = float(best["candidate_pool_oracle"] - det["candidate_pool_oracle"])
        full_outputs = None
        full_reason = (
            f"Full guided augmentation run skipped because best 512-sample oracle improvement `{improvement:.4f}` "
            f"is below threshold `{float(args.guided_full_improvement_threshold):.4f}`."
        )
        if bool(args.guided_force_full) or improvement >= float(args.guided_full_improvement_threshold):
            full_outputs = process_guided_augmentation_candidates(
                model=model,
                dataset=full_dataset,
                selected_ids=list(range(len(full_dataset))),
                device=device,
                direction=args.direction,
                split=args.split,
                batch_size=args.batch_size,
                deterministic_top_m_edges=args.top_m_edges,
                deterministic_max_edit_size=args.max_edit_size,
                deterministic_beam_size=args.beam_size,
                max_candidates_per_sample=args.max_candidates_per_sample,
                orders_per_edge=args.orders_per_edge,
                dense_alphas=dense_alphas,
                jitter_alphas=jitter_alphas,
                jitter_epsilons=jitter_epsilons,
                jitter_samples=int(args.guided_jitter_samples),
                jitter_chunk_size=int(args.guided_jitter_decode_chunk_size),
                top_residual_atoms=int(args.guided_top_residual_atoms),
                max_incident_edges=int(args.guided_max_incident_edges),
                seed=int(args.seed),
                desc="guided-aug-full",
            )
            full_reason = (
                f"Full test run because best 512-sample guided oracle delta `{improvement:.4f}` "
                f"met threshold or was forced."
            )
        write_guided_augmentation_outputs(
            out_dir=guided_out_dir,
            smoke_outputs=smoke_outputs,
            sensitivity_outputs=sensitivity_outputs,
            full_outputs=full_outputs,
            dense_alphas=dense_alphas,
            jitter_alphas=jitter_alphas,
            jitter_epsilons=jitter_epsilons,
            jitter_samples=int(args.guided_jitter_samples),
            full_skipped_reason=full_reason,
        )
        print(f"Saved guided candidate augmentation outputs to {guided_out_dir}")


if __name__ == "__main__":
    main()
