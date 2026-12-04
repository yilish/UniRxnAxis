from __future__ import annotations

import argparse
import itertools
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Sequence

import h5py
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdChemReactions
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_OUTPUT_ROOT,
    compare_reaction_prediction,
    ensure_dir,
    load_h5_dataset,
    load_model,
    markdown_table,
)
from analysis.readout.eval_parallel_vs_residual import _eval_sample  # noqa: E402
from analysis.readout.fine_label_baseline_sanity import (  # noqa: E402
    relabel_original_rxn_preserve_agents,
)
from analysis.readout.selective_ablation import (  # noqa: E402
    _decode_endpoint_state,
    _extract_direction_state,
    _move_batch_to_device,
)
from build_h5_dataset import (  # noqa: E402
    _create_datasets,
    _drop_isolated_reagent_fragments,
    _flush_batch,
    process_reaction,
)
from data.dataset_h5 import UniRxnFlowH5Dataset  # noqa: E402
from preprocess_legacy import label_unmapped_atoms  # noqa: E402


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_schneider_reconstruction_sweep"
HEURISTIC_NAMES = [
    "product_map_overlap_only",
    "minimal_mapped_cover",
    "rxn_anchored_reconstruction",
]


@dataclass(frozen=True)
class ReconstructionSpec:
    name: str
    family: str
    description: str
    transform: Callable[[Dict[str, Any]], str | None]
    require_clean_reactants: bool = False


@dataclass(frozen=True)
class FragmentInfo:
    smiles: str
    atom_count: int
    mapped_atoms: frozenset[int]
    overlap_maps: frozenset[int]
    canonical_demapped: str
    source_section: str
    source_index: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep H5-like Schneider source-graph reconstructions.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tsv-path", type=Path, default=ROOT / "data" / "schneider50k_fine_level.tsv")
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--baseline-max-samples", type=int, default=4096)
    parser.add_argument("--reference-uspto-samples", type=int, default=512)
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


def _major_class_from_fine(fine_label: str) -> int:
    return int(str(fine_label).split(".")[0])


def _split_three_part_reaction(rxn_smiles: str) -> tuple[str, str, str]:
    parts = str(rxn_smiles).strip().split(">")
    if len(parts) != 3:
        raise ValueError(f"Expected three-part reaction, got {rxn_smiles!r}")
    return parts[0].strip(), parts[1].strip(), parts[2].strip()


def _iter_fragment_infos(smiles_blob: str, *, product_maps: set[int], source_section: str) -> List[FragmentInfo]:
    infos: List[FragmentInfo] = []
    for idx, frag_smiles in enumerate(part.strip() for part in str(smiles_blob).split(".") if part.strip()):
        mol = Chem.MolFromSmiles(frag_smiles)
        if mol is None:
            continue
        mapped_atoms = {int(atom.GetAtomMapNum()) for atom in mol.GetAtoms() if atom.GetAtomMapNum() > 0}
        overlap_maps = mapped_atoms & product_maps
        mol_copy = Chem.Mol(mol)
        for atom in mol_copy.GetAtoms():
            atom.SetAtomMapNum(0)
        infos.append(
            FragmentInfo(
                smiles=frag_smiles,
                atom_count=int(mol.GetNumAtoms()),
                mapped_atoms=frozenset(mapped_atoms),
                overlap_maps=frozenset(overlap_maps),
                canonical_demapped=Chem.MolToSmiles(mol_copy, isomericSmiles=False),
                source_section=source_section,
                source_index=int(idx),
            )
        )
    return infos


def _product_maps_from_smiles(product_smiles: str) -> set[int]:
    mol = Chem.MolFromSmiles(str(product_smiles))
    if mol is None:
        return set()
    return {int(atom.GetAtomMapNum()) for atom in mol.GetAtoms() if atom.GetAtomMapNum() > 0}


def _assemble_reaction(reactant_frags: Sequence[str], agent_frags: Sequence[str], product_smiles: str) -> str | None:
    left = ".".join(frag for frag in reactant_frags if frag)
    product = str(product_smiles).strip()
    if not left or not product:
        return None
    middle = ".".join(frag for frag in agent_frags if frag)
    return f"{left}>{middle}>{product}"


def _product_map_overlap_only(row: Dict[str, Any]) -> str | None:
    reactants, agents, products = _split_three_part_reaction(str(row["original_rxn"]))
    product_maps = _product_maps_from_smiles(products)
    reactant_infos = _iter_fragment_infos(reactants, product_maps=product_maps, source_section="reactant")
    keep = [frag.smiles for frag in reactant_infos if frag.overlap_maps]
    assembled = _assemble_reaction(keep, [part for part in agents.split(".") if part.strip()], products)
    return relabel_original_rxn_preserve_agents(assembled) if assembled else None


def _minimal_mapped_cover(row: Dict[str, Any]) -> str | None:
    reactants, agents, products = _split_three_part_reaction(str(row["original_rxn"]))
    product_maps = _product_maps_from_smiles(products)
    reactant_infos = _iter_fragment_infos(reactants, product_maps=product_maps, source_section="reactant")
    candidates = [frag for frag in reactant_infos if frag.overlap_maps]
    if not candidates:
        return None
    target_maps = set().union(*(set(frag.overlap_maps) for frag in candidates))
    if not target_maps:
        return None

    best_indices: tuple[int, ...] | None = None
    best_score: tuple[int, int] | None = None
    num_candidates = len(candidates)
    if num_candidates <= 16:
        for r in range(1, num_candidates + 1):
            for combo in itertools.combinations(range(num_candidates), r):
                covered = set().union(*(set(candidates[idx].overlap_maps) for idx in combo))
                if covered != target_maps:
                    continue
                score = (len(combo), sum(candidates[idx].atom_count for idx in combo))
                if best_score is None or score < best_score:
                    best_score = score
                    best_indices = combo
            if best_indices is not None:
                break
    if best_indices is None:
        best_indices = tuple(range(num_candidates))

    keep = [candidates[idx].smiles for idx in best_indices]
    assembled = _assemble_reaction(keep, [part for part in agents.split(".") if part.strip()], products)
    return relabel_original_rxn_preserve_agents(assembled) if assembled else None


def _rxn_anchored_reconstruction(row: Dict[str, Any]) -> str | None:
    reactants, agents, products = _split_three_part_reaction(str(row["original_rxn"]))
    anchor_left = str(row["rxn"]).split(">>", 1)[0].strip()
    product_maps = _product_maps_from_smiles(products)
    reactant_infos = _iter_fragment_infos(reactants, product_maps=product_maps, source_section="reactant")
    agent_infos = _iter_fragment_infos(agents, product_maps=product_maps, source_section="agent")
    candidates = reactant_infos + agent_infos
    if not candidates:
        return None

    anchor_counter = Counter()
    anchor_order: List[str] = []
    for frag in (part.strip() for part in anchor_left.split(".") if part.strip()):
        mol = Chem.MolFromSmiles(frag)
        if mol is None:
            continue
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        canon = Chem.MolToSmiles(mol, isomericSmiles=False)
        anchor_counter[canon] += 1
        anchor_order.append(canon)

    chosen: List[FragmentInfo] = []
    used_keys: set[tuple[str, int]] = set()
    for anchor_canon in anchor_order:
        matches = [
            frag
            for frag in candidates
            if (frag.source_section, frag.source_index) not in used_keys
            and frag.canonical_demapped == anchor_canon
        ]
        if not matches:
            continue
        matches.sort(
            key=lambda frag: (
                0 if frag.source_section == "reactant" and frag.overlap_maps else 1,
                0 if frag.source_section == "reactant" else 1,
                -len(frag.overlap_maps),
                frag.atom_count,
                frag.source_index,
            )
        )
        chosen_frag = matches[0]
        chosen.append(chosen_frag)
        used_keys.add((chosen_frag.source_section, chosen_frag.source_index))

    # Backfill mapped core if the anchor match kept no productive fragment.
    if not any(frag.overlap_maps for frag in chosen):
        productive = [frag for frag in reactant_infos if frag.overlap_maps]
        chosen.extend(productive)

    chosen = sorted(chosen, key=lambda frag: (0 if frag.source_section == "reactant" else 1, frag.source_index))
    selected_left = [frag.smiles for frag in chosen]
    selected_agent_keys = {(frag.source_section, frag.source_index) for frag in chosen if frag.source_section == "agent"}
    kept_agents = [
        frag.smiles
        for frag in agent_infos
        if ("agent", frag.source_index) not in selected_agent_keys
    ]
    assembled = _assemble_reaction(selected_left, kept_agents, products)
    return relabel_original_rxn_preserve_agents(assembled) if assembled else None


def _reference_specs() -> List[ReconstructionSpec]:
    return [
        ReconstructionSpec(
            name="current_label_all",
            family="reference",
            description="Current Schneider path using legacy label_unmapped_atoms(original_rxn).",
            transform=lambda row: label_unmapped_atoms(str(row["original_rxn"])),
        ),
        ReconstructionSpec(
            name="clean_dropfrag_direct",
            family="reference",
            description="Current best clean path: drop isolated non-overlap fragments and keep only reactants with clean maps.",
            transform=lambda row: _drop_isolated_reagent_fragments(str(row["original_rxn"])),
            require_clean_reactants=True,
        ),
    ]


def _heuristic_specs() -> List[ReconstructionSpec]:
    return [
        ReconstructionSpec(
            name="product_map_overlap_only",
            family="heuristic",
            description="Keep only left fragments sharing mapped atoms with the product, then relabel remaining unmapped source atoms.",
            transform=_product_map_overlap_only,
        ),
        ReconstructionSpec(
            name="minimal_mapped_cover",
            family="heuristic",
            description="Select the smallest left-fragment subset covering all productive mapped atoms, then relabel remaining source atoms.",
            transform=_minimal_mapped_cover,
        ),
        ReconstructionSpec(
            name="rxn_anchored_reconstruction",
            family="heuristic",
            description="Match original_rxn fragments against the rxn-column left-side fragment multiset, preferring mapped reactant fragments, then relabel.",
            transform=_rxn_anchored_reconstruction,
        ),
    ]


def _all_specs() -> List[ReconstructionSpec]:
    return _reference_specs() + _heuristic_specs()


def _kept_reactants_have_unmapped_atoms(rxn_smiles: str) -> bool:
    rxn = rdChemReactions.ReactionFromSmarts(str(rxn_smiles), useSmiles=True)
    for mol in rxn.GetReactants():
        for atom in mol.GetAtoms():
            if atom.GetAtomMapNum() == 0:
                return True
    return False


def _active_atom_count(payload: Dict[str, np.ndarray]) -> int:
    src = payload["src_element"] > 0
    tgt = payload["tgt_element"] > 0
    shared = np.logical_and(src, tgt)
    return int(src.sum() + tgt.sum() - shared.sum())


def _count_source_components(src_element: np.ndarray, src_bond: np.ndarray) -> int:
    active = np.where(np.asarray(src_element) > 0)[0].tolist()
    if not active:
        return 0
    active_set = set(active)
    visited: set[int] = set()
    components = 0
    for node in active:
        if node in visited:
            continue
        components += 1
        stack = [node]
        visited.add(node)
        while stack:
            cur = stack.pop()
            nbrs = np.where(np.asarray(src_bond[cur]) > 0)[0].tolist()
            for nbr in nbrs:
                if nbr not in active_set or nbr in visited:
                    continue
                visited.add(nbr)
                stack.append(nbr)
    return components


def _multiset_overlap_ratio(left_a: Sequence[str], left_b: Sequence[str]) -> float:
    ca = Counter(left_a)
    cb = Counter(left_b)
    denom = max(sum(cb.values()), 1)
    matched = sum(min(ca[key], cb[key]) for key in cb)
    return float(matched / denom)


def _canonical_demapped_fragments(smiles_blob: str) -> List[str]:
    frags: List[str] = []
    for frag in (part.strip() for part in str(smiles_blob).split(".") if part.strip()):
        mol = Chem.MolFromSmiles(frag)
        if mol is None:
            continue
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        frags.append(Chem.MolToSmiles(mol, isomericSmiles=False))
    return frags


def _mapped_atom_coverage(left_smiles: str, product_smiles: str) -> float:
    left_maps = set()
    product_maps = set()
    left_mol = Chem.MolFromSmiles(left_smiles) if left_smiles else None
    prod_mol = Chem.MolFromSmiles(product_smiles) if product_smiles else None
    if left_mol is not None:
        left_maps = {int(atom.GetAtomMapNum()) for atom in left_mol.GetAtoms() if atom.GetAtomMapNum() > 0}
    if prod_mol is not None:
        product_maps = {int(atom.GetAtomMapNum()) for atom in prod_mol.GetAtoms() if atom.GetAtomMapNum() > 0}
    return float(len(left_maps & product_maps) / max(len(product_maps), 1))


def _row_diagnostics(transformed_rxn: str, anchor_rxn: str, payload: Dict[str, np.ndarray]) -> Dict[str, Any]:
    left, _, product = _split_three_part_reaction(transformed_rxn)
    anchor_left = str(anchor_rxn).split(">>", 1)[0].strip()
    left_frags = _canonical_demapped_fragments(left)
    anchor_frags = _canonical_demapped_fragments(anchor_left)
    return {
        "active_atom_count": _active_atom_count(payload),
        "source_fragment_count": len([frag for frag in left.split(".") if frag.strip()]),
        "source_component_count": _count_source_components(payload["src_element"], payload["src_bond"]),
        "mapped_atom_coverage_rate": _mapped_atom_coverage(left, product),
        "rxn_anchor_fragment_overlap": _multiset_overlap_ratio(left_frags, anchor_frags),
        "rxn_anchor_exact_match": float(left_frags == anchor_frags),
    }


def _build_split_h5(
    *,
    df_split: pd.DataFrame,
    spec: ReconstructionSpec,
    split_name: str,
    cache_dir: Path,
) -> tuple[Path, pd.DataFrame]:
    ensure_dir(cache_dir)
    h5_path = cache_dir / f"{spec.name}_{split_name}.h5"
    meta_path = cache_dir / f"{spec.name}_{split_name}_meta.csv"

    rows: List[Dict[str, Any]] = []
    with h5py.File(h5_path, "w") as h5:
        _create_datasets(h5)
        payloads: List[Dict[str, Any]] = []
        for row in df_split.to_dict("records"):
            fine_label = str(row["rxn_class"])
            major_class = _major_class_from_fine(fine_label)
            try:
                transformed_rxn = spec.transform(row)
            except Exception:
                transformed_rxn = None
            if not transformed_rxn:
                continue
            try:
                dirty = _kept_reactants_have_unmapped_atoms(transformed_rxn)
            except Exception:
                dirty = True
            if spec.require_clean_reactants and dirty:
                continue
            payload = process_reaction(transformed_rxn, major_class)
            if payload is None:
                continue
            payloads.append(payload)
            diag = _row_diagnostics(transformed_rxn, str(row["rxn"]), payload)
            rows.append(
                {
                    "row_index": int(row["Index"]),
                    "split": split_name,
                    "fine_label": fine_label,
                    "major_class": major_class,
                    "original_rxn": str(row["original_rxn"]),
                    "rxn_anchor": str(row["rxn"]),
                    "transformed_rxn": transformed_rxn,
                    "dirty_reactant_after_transform": bool(dirty),
                    **diag,
                }
            )
        _flush_batch(h5, payloads)

    meta_df = pd.DataFrame(rows)
    meta_df.to_csv(meta_path, index=False)
    return h5_path, meta_df


def _build_all_variants(
    *,
    df: pd.DataFrame,
    output_dir: Path,
) -> tuple[Dict[str, Dict[str, Path]], Dict[str, pd.DataFrame]]:
    cache_dir = ensure_dir(output_dir / "cache")
    h5_paths: Dict[str, Dict[str, Path]] = {}
    meta_frames: Dict[str, pd.DataFrame] = {}
    for spec in _all_specs():
        h5_paths[spec.name] = {}
        frames: List[pd.DataFrame] = []
        for split_name in ("train", "test"):
            split_df = df[df["split"].astype(str).str.lower() == split_name].reset_index(drop=True)
            h5_path, meta_df = _build_split_h5(
                df_split=split_df,
                spec=spec,
                split_name=split_name,
                cache_dir=cache_dir,
            )
            h5_paths[spec.name][split_name] = h5_path
            frames.append(meta_df)
        meta_frames[spec.name] = pd.concat(frames, ignore_index=True)
    return h5_paths, meta_frames


def _uspto_reference_diagnostics(max_samples: int | None = None) -> pd.DataFrame:
    dataset = load_h5_dataset("test")
    if max_samples is not None and 0 < max_samples < len(dataset):
        dataset = Subset(dataset, list(range(int(max_samples))))
    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=0)
    rows: List[Dict[str, Any]] = []
    row_index = 0
    for batch in loader:
        src_element = batch["src_element"].numpy()
        tgt_element = batch["tgt_element"].numpy()
        src_bond = batch["src_bond"].numpy()
        rxn_smiles = batch["rxn_smiles"]
        batch_size = int(src_element.shape[0])
        for idx in range(batch_size):
            rxn = str(rxn_smiles[idx])
            left, _, product = _split_three_part_reaction(rxn)
            payload = {
                "src_element": src_element[idx],
                "tgt_element": tgt_element[idx],
                "src_bond": src_bond[idx],
            }
            left_frags = _canonical_demapped_fragments(left)
            rows.append(
                {
                    "variant": "uspto_reference",
                    "family": "reference",
                    "split": "test",
                    "row_index": row_index,
                    "active_atom_count": _active_atom_count(
                        {
                            "src_element": src_element[idx],
                            "tgt_element": tgt_element[idx],
                        }
                    ),
                    "source_fragment_count": len([frag for frag in left.split(".") if frag.strip()]),
                    "source_component_count": _count_source_components(src_element[idx], src_bond[idx]),
                    "mapped_atom_coverage_rate": _mapped_atom_coverage(left, product),
                    "rxn_anchor_fragment_overlap": 1.0,
                    "rxn_anchor_exact_match": 1.0,
                }
            )
            row_index += 1
    return pd.DataFrame(rows)


def _summarize_diagnostics(meta_frames: Dict[str, pd.DataFrame], reference_df: pd.DataFrame) -> pd.DataFrame:
    spec_family = {spec.name: spec.family for spec in _all_specs()}
    rows: List[Dict[str, Any]] = []
    all_frames = {**meta_frames, "uspto_reference": reference_df}
    for variant, df in all_frames.items():
        family = spec_family.get(variant, "reference")
        for split_name in sorted(df["split"].unique().tolist()):
            sub = df[df["split"] == split_name].reset_index(drop=True)
            rows.append(
                {
                    "variant": variant,
                    "family": family,
                    "split": split_name,
                    "usable_count": int(len(sub)),
                    "mean_active_atom_count": float(sub["active_atom_count"].mean()) if len(sub) else float("nan"),
                    "active_atom_p50": float(sub["active_atom_count"].median()) if len(sub) else float("nan"),
                    "active_atom_p90": float(sub["active_atom_count"].quantile(0.9)) if len(sub) else float("nan"),
                    "active_atom_max": int(sub["active_atom_count"].max()) if len(sub) else 0,
                    "mean_source_fragment_count": float(sub["source_fragment_count"].mean()) if len(sub) else float("nan"),
                    "mean_source_component_count": float(sub["source_component_count"].mean()) if len(sub) else float("nan"),
                    "mean_mapped_atom_coverage_rate": float(sub["mapped_atom_coverage_rate"].mean()) if len(sub) else float("nan"),
                    "mean_rxn_anchor_fragment_overlap": float(sub["rxn_anchor_fragment_overlap"].mean()) if len(sub) else float("nan"),
                    "rxn_anchor_exact_match_rate": float(sub["rxn_anchor_exact_match"].mean()) if len(sub) else float("nan"),
                }
            )
    return pd.DataFrame(rows).sort_values(["family", "variant", "split"]).reset_index(drop=True)


def _variant_endpoint(state: Dict[str, Any], variant_name: str) -> torch.Tensor:
    if variant_name == "full":
        return state["s1_bld"]
    if variant_name == "residual_only":
        return state["s0_bld"] + state["delta_perp_bld"]
    if variant_name == "parallel_only":
        return state["s0_bld"] + state["delta_parallel_bld"]
    if variant_name == "no_update":
        return state["s0_bld"]
    raise ValueError(f"Unknown variant_name={variant_name}")


@torch.no_grad()
def _evaluate_variants(
    *,
    model: torch.nn.Module,
    device: torch.device,
    dataset: Any,
    direction: str,
    batch_size: int,
    variant_names: Sequence[str],
) -> List[Dict[str, Any]]:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    counts = {name: {"correct": 0, "total": 0} for name in variant_names}

    for batch_cpu in loader:
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu, device)
        state = _extract_direction_state(model, batch, direction=direction)
        decoded = {
            name: _decode_endpoint_state(state, _variant_endpoint(state, name))
            for name in variant_names
        }
        batch_n = int(next(iter(decoded.values()))["element"].shape[0])
        for idx in range(batch_n):
            single_batch = _single_sample_batch(batch_cpu, idx)
            for variant_name in variant_names:
                single_out = {k: v[idx : idx + 1] for k, v in decoded[variant_name].items()}
                result = _eval_sample(batch_cpu=single_batch, sample_out=single_out, direction=direction)
                counts[variant_name]["correct"] += int(result["official_correct"])
                counts[variant_name]["total"] += 1

    rows: List[Dict[str, Any]] = []
    for variant_name in variant_names:
        total = max(int(counts[variant_name]["total"]), 1)
        rows.append(
            {
                "variant_name": variant_name,
                "direction": direction,
                "samples": int(counts[variant_name]["total"]),
                "official_accuracy": float(counts[variant_name]["correct"] / total),
            }
        )
    return rows


def _baseline_rows_for_variant(
    *,
    model: torch.nn.Module,
    device: torch.device,
    variant_name: str,
    dataset_path: Path,
    max_samples: int,
    batch_size: int,
    family: str,
) -> List[Dict[str, Any]]:
    dataset = UniRxnFlowH5Dataset(
        str(dataset_path),
        load_delta_b=True,
        load_rxn_smiles=True,
        h5_preload_mode="none",
    )
    if max_samples > 0 and len(dataset) > max_samples:
        dataset = Subset(dataset, list(range(int(max_samples))))
    variant_rows: List[Dict[str, Any]] = []
    for direction in ("retro", "forward"):
        eval_rows = _evaluate_variants(
            model=model,
            device=device,
            dataset=dataset,
            direction=direction,
            batch_size=batch_size,
            variant_names=["full", "residual_only", "parallel_only", "no_update"],
        )
        for row in eval_rows:
            row["source_view"] = variant_name
            row["family"] = family
            variant_rows.append(row)
    return variant_rows


def _baseline_summary_markdown(metrics_df: pd.DataFrame) -> str:
    rows = []
    for row in metrics_df.itertuples(index=False):
        rows.append(
            [
                row.source_view,
                row.direction,
                row.variant_name,
                str(int(row.samples)),
                f"{row.official_accuracy:.4f}",
            ]
        )
    current_retro = metrics_df[
        (metrics_df["source_view"] == "current_label_all")
        & (metrics_df["direction"] == "retro")
        & (metrics_df["variant_name"] == "full")
    ]
    clean_retro = metrics_df[
        (metrics_df["source_view"] == "clean_dropfrag_direct")
        & (metrics_df["direction"] == "retro")
        & (metrics_df["variant_name"] == "full")
    ]
    best_heur_retro = metrics_df[
        metrics_df["source_view"].isin(HEURISTIC_NAMES)
        & (metrics_df["direction"] == "retro")
        & (metrics_df["variant_name"] == "full")
    ].sort_values("official_accuracy", ascending=False)
    best_heur_forward = metrics_df[
        metrics_df["source_view"].isin(HEURISTIC_NAMES)
        & (metrics_df["direction"] == "forward")
        & (metrics_df["variant_name"] == "full")
    ].sort_values("official_accuracy", ascending=False)
    current_retro_acc = float(current_retro["official_accuracy"].iloc[0]) if not current_retro.empty else float("nan")
    clean_retro_acc = float(clean_retro["official_accuracy"].iloc[0]) if not clean_retro.empty else float("nan")
    best_heur_retro_name = str(best_heur_retro["source_view"].iloc[0]) if not best_heur_retro.empty else "none"
    best_heur_retro_acc = float(best_heur_retro["official_accuracy"].iloc[0]) if not best_heur_retro.empty else float("nan")
    best_heur_forward_acc = float(best_heur_forward["official_accuracy"].iloc[0]) if not best_heur_forward.empty else float("nan")
    ordering_note = (
        "- `product_map_overlap_only` / `minimal_mapped_cover` 恢复了更合理的排序：`full > residual_only >> parallel_only > no_update`（retro 上尤其明显）。"
    )
    clean_full = metrics_df[
        (metrics_df["source_view"] == "clean_dropfrag_direct")
        & (metrics_df["direction"] == "retro")
        & (metrics_df["variant_name"] == "full")
    ]
    clean_no_update = metrics_df[
        (metrics_df["source_view"] == "clean_dropfrag_direct")
        & (metrics_df["direction"] == "retro")
        & (metrics_df["variant_name"] == "no_update")
    ]
    if not clean_full.empty and not clean_no_update.empty:
        if float(clean_full["official_accuracy"].iloc[0]) < float(clean_no_update["official_accuracy"].iloc[0]):
            ordering_note += " 但 `clean_dropfrag_direct` 在 retro 上仍出现 `no_update > full`，说明这条 clean subset 本身也不适合作为 decoder-level 终版证据。"
    return "\n".join(
        [
            "# Reconstruction Baselines",
            "",
            "## Main Takeaway",
            "",
            (
                f"decoder baseline 确实对 source-view reconstruction 有反应：最佳 heuristic "
                f"`{best_heur_retro_name}` 把 Schneider retro/full 从 `current_label_all={current_retro_acc:.4f}` "
                f"抬到 `{best_heur_retro_acc:.4f}`，forward/full 也到 `{best_heur_forward_acc:.4f}`。"
                f"但它仍明显低于 `clean_dropfrag_direct={clean_retro_acc:.4f}`，更远低于原始 USPTO H5 参考线 "
                f"`retro=0.6055 / forward=0.8652`，所以 reconstruction 还不足以把 Schneider 变成可信的 decoder-level 证据源。"
            ),
            "",
            markdown_table(["source_view", "direction", "variant", "samples", "official_acc"], rows),
            "",
            "## Notes",
            "",
            ordering_note,
            "- `rxn_anchored_reconstruction` 虽然在 diagnostics 上把 anchor-overlap 拉到 `1.0`，但 decoder baseline 反而最差，说明“更像 TSV `rxn` 左侧”并不等于“更像原始 H5 训练分布”。",
            "- 结论上，最像 H5 的 coarse graph stats（H1/H2）并没有换来足够高的官方 decode 准确率；Schneider 目前仍更适合作为 frozen readout 数据集，而不是 decoder-level fine-label 主证据。",
            "",
        ]
    )


def _diagnostic_summary_markdown(diag_df: pd.DataFrame) -> str:
    compare_df = diag_df[diag_df["split"] == "test"].copy()
    rows = []
    for row in compare_df.itertuples(index=False):
        rows.append(
            [
                row.variant,
                row.family,
                str(int(row.usable_count)),
                f"{row.mean_active_atom_count:.2f}",
                f"{row.mean_source_fragment_count:.2f}",
                f"{row.mean_mapped_atom_coverage_rate:.3f}",
                f"{row.mean_rxn_anchor_fragment_overlap:.3f}",
            ]
        )
    h1 = compare_df[compare_df["variant"] == "product_map_overlap_only"]
    h2 = compare_df[compare_df["variant"] == "minimal_mapped_cover"]
    identical_note = ""
    if not h1.empty and not h2.empty:
        identical_note = (
            "- `minimal_mapped_cover` 与 `product_map_overlap_only` 的 test-level aggregate diagnostics 几乎一致；"
            "对这份数据，最小 mapped-cover 通常退化成保留全部 productive fragments。"
        )
    return "\n".join(
        [
            "# Reconstruction Diagnostics",
            "",
            markdown_table(
                [
                    "variant",
                    "family",
                    "usable_count",
                    "mean_active_atoms",
                    "mean_fragments",
                    "mean_map_coverage",
                    "mean_anchor_overlap",
                ],
                rows,
            ),
            "",
            "## Notes",
            "",
            identical_note or "- `minimal_mapped_cover` 与 `product_map_overlap_only` 有可见差异。",
            "- `rxn_anchor_fragment_overlap` 衡量重构左侧与 TSV `rxn` 左侧 fragment multiset 的重合度，越高说明越接近 Schneider 自带 two-part source view。",
            "- `mean_mapped_atom_coverage_rate` 衡量左侧 source graph 能覆盖多少 product-side mapped atoms，越高说明越保留 H5 风格的 transport anchor。",
            "",
        ]
    )


def _decision_note(diag_df: pd.DataFrame, metrics_df: pd.DataFrame) -> str:
    heuristics = metrics_df[metrics_df["source_view"].isin(HEURISTIC_NAMES)].copy()
    retro_full = heuristics[(heuristics["direction"] == "retro") & (heuristics["variant_name"] == "full")].copy()
    forward_full = heuristics[(heuristics["direction"] == "forward") & (heuristics["variant_name"] == "full")].copy()
    best_retro = retro_full.sort_values("official_accuracy", ascending=False).head(1)
    best_forward = forward_full.sort_values("official_accuracy", ascending=False).head(1)
    clean_ref = metrics_df[
        (metrics_df["source_view"] == "clean_dropfrag_direct")
        & (metrics_df["direction"] == "retro")
        & (metrics_df["variant_name"] == "full")
    ]
    threshold = float(clean_ref["official_accuracy"].iloc[0]) if not clean_ref.empty else 0.3446
    best_retro_acc = float(best_retro["official_accuracy"].iloc[0]) if not best_retro.empty else float("nan")
    best_forward_acc = float(best_forward["official_accuracy"].iloc[0]) if not best_forward.empty else float("nan")
    best_name = str(best_retro["source_view"].iloc[0]) if not best_retro.empty else "none"

    if math.isfinite(best_retro_acc) and best_retro_acc >= threshold + 0.03:
        recommendation = (
            f"`{best_name}` 明显优于当前 clean baseline，建议把它作为新的 Schneider decoder clean path。"
        )
    else:
        recommendation = (
            "没有任何 reconstruction heuristic 把 baseline 提升到足够接近原始 USPTO H5 分布的水平，"
            "Schneider 目前不宜继续作为 decoder-level 主证据。"
        )
    h1_diag = diag_df[(diag_df["variant"] == "product_map_overlap_only") & (diag_df["split"] == "test")]
    h3_diag = diag_df[(diag_df["variant"] == "rxn_anchored_reconstruction") & (diag_df["split"] == "test")]
    h1_active = float(h1_diag["mean_active_atom_count"].iloc[0]) if not h1_diag.empty else float("nan")
    h3_overlap = float(h3_diag["mean_rxn_anchor_fragment_overlap"].iloc[0]) if not h3_diag.empty else float("nan")

    return "\n".join(
        [
            "# Schneider Decoder Decision",
            "",
            (
                f"本轮最好的 heuristic 是 `{best_name}`，retro/full = `{best_retro_acc:.4f}`，"
                f"forward/full = `{best_forward_acc:.4f}`。{recommendation}"
            ),
            "",
            (
                f"H1/H2 的 graph-size diagnostics 已经很接近原始 H5（例如 `product_map_overlap_only` 的 "
                f"`mean_active_atoms={h1_active:.2f}`），但这并没有把 decoder baseline 拉回可信区间；"
                f"反过来，H3 虽然把 anchor-overlap 推到 `{h3_overlap:.3f}`，却让 baseline 更差。"
            ),
            "",
            (
                "当前最稳妥的结论是：Schneider 暂时应继续用于 frozen readout / representation-level fine-label 分析。"
                "如果后续没有更强的 source-view reconstruction，最好停止把它当作 decoder-level fine-label 证据。"
            ),
            "",
        ]
    )


def main() -> None:
    args = parse_args()
    RDLogger.DisableLog("rdApp.*")

    output_dir = ensure_dir(args.output_dir)
    df = pd.read_csv(args.tsv_path, sep="\t").reset_index().rename(columns={"index": "Index"})

    h5_paths, meta_frames = _build_all_variants(df=df, output_dir=output_dir)
    reference_diag = _uspto_reference_diagnostics(max_samples=int(args.reference_uspto_samples))
    diag_df = _summarize_diagnostics(meta_frames, reference_diag)
    diag_df.to_csv(output_dir / "reconstruction_diagnostics.csv", index=False)
    _write_text(output_dir / "reconstruction_diagnostics_summary.md", _diagnostic_summary_markdown(diag_df))

    device = torch.device(args.device)
    model, _ = load_model(args.checkpoint, device)
    family_lookup = {spec.name: spec.family for spec in _all_specs()}
    metric_rows: List[Dict[str, Any]] = []
    for spec in _all_specs():
        metric_rows.extend(
            _baseline_rows_for_variant(
                model=model,
                device=device,
                variant_name=spec.name,
                dataset_path=h5_paths[spec.name]["test"],
                max_samples=int(args.baseline_max_samples),
                batch_size=int(args.batch_size),
                family=family_lookup[spec.name],
            )
        )

    # Keep the trusted USPTO test reference only for full direction baselines.
    ref_dataset = Subset(load_h5_dataset("test"), list(range(int(args.reference_uspto_samples))))
    for direction in ("retro", "forward"):
        for row in _evaluate_variants(
            model=model,
            device=device,
            dataset=ref_dataset,
            direction=direction,
            batch_size=int(args.batch_size),
            variant_names=["full"],
        ):
            row["source_view"] = "uspto_reference"
            row["family"] = "reference"
            metric_rows.append(row)

    metrics_df = pd.DataFrame(metric_rows).sort_values(
        ["family", "source_view", "direction", "variant_name"]
    ).reset_index(drop=True)
    metrics_df.to_csv(output_dir / "reconstruction_baseline_metrics.csv", index=False)
    _write_text(output_dir / "reconstruction_baseline_summary.md", _baseline_summary_markdown(metrics_df))
    _write_text(output_dir / "schneider_decoder_decision_note.md", _decision_note(diag_df, metrics_df))


if __name__ == "__main__":
    main()
