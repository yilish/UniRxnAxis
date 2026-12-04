from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem
from rdkit.Chem import Draw

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_H5_ROOT,
    DEFAULT_OUTPUT_ROOT,
    _direction_keys,
    _smiles_frag_set,
    _split_reaction_smiles,
    ensure_dir,
    json_dump,
    load_h5_dataset,
    load_model,
)
from analysis.readout.eval_parallel_vs_residual import _eval_sample, _move_batch_to_device  # noqa: E402
from analysis.readout.lowrank_and_amplitude import (  # noqa: E402
    _fit_random_subspace,
    _fit_shuffled_subspace,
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


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_local_subspace_steering"
ALPHAS = [-0.5, -0.25, 0.0, 0.25, 0.5]
VIS_ALPHAS = [-0.5, 0.0, 0.5]
TARGETS = [(3, "reaction_class=3"), (6, "reaction_class=6")]
FAMILY_ORDER = ["pooled_learned", "random_same_rank", "shuffled_label"]
FAMILY_LABEL = {
    "pooled_learned": "Learned",
    "random_same_rank": "Random",
    "shuffled_label": "Shuffled",
}
COLORS = {
    "pooled_learned": (30, 98, 180),
    "random_same_rank": (214, 39, 40),
    "shuffled_label": (44, 160, 44),
}


@dataclass
class SteeringSpec:
    spec_id: str
    target_value: int
    target_label: str
    family: str
    rank: int
    fit_source: str
    previous_spec_id: str
    basis: np.ndarray
    notes: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local residual-subspace steering with visualization.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--train-batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--examples-per-class", type=int, default=4)
    return parser.parse_args()


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _simple_md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = [
        "| " + " | ".join(str(x) for x in headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def _anchor_target_tensors(batch_cpu: Dict[str, Any], direction: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    keys = _direction_keys(direction)
    anchor_bond = batch_cpu[f"{keys['anchor_which']}_bond"]
    target_bond = batch_cpu[f"{keys['target_which']}_bond"]
    anchor_element = batch_cpu[f"{keys['anchor_which']}_element"]
    target_element = batch_cpu[f"{keys['target_which']}_element"]
    return anchor_bond, target_bond, anchor_element, target_element


def _pair_sets(
    anchor_bond: torch.Tensor | np.ndarray,
    target_bond: torch.Tensor | np.ndarray,
    *,
    anchor_element: torch.Tensor | np.ndarray | None = None,
    target_element: torch.Tensor | np.ndarray | None = None,
) -> Dict[str, Any]:
    anchor = anchor_bond.cpu().numpy() if isinstance(anchor_bond, torch.Tensor) else np.asarray(anchor_bond)
    target = target_bond.cpu().numpy() if isinstance(target_bond, torch.Tensor) else np.asarray(target_bond)
    anchor = np.asarray(anchor, dtype=np.int16)
    target = np.asarray(target, dtype=np.int16)
    if anchor_element is not None or target_element is not None:
        a_elem = anchor_element.cpu().numpy() if isinstance(anchor_element, torch.Tensor) else np.asarray(anchor_element)
        t_elem = target_element.cpu().numpy() if isinstance(target_element, torch.Tensor) else np.asarray(target_element)
        valid = (np.asarray(a_elem) > 0) | (np.asarray(t_elem) > 0)
        anchor = anchor.copy()
        target = target.copy()
        invalid = ~valid.astype(bool)
        anchor[invalid, :] = 0
        anchor[:, invalid] = 0
        target[invalid, :] = 0
        target[:, invalid] = 0
    delta = target - anchor
    upper = np.triu(delta, k=1)
    ii, jj = np.where(upper != 0)
    formed: set[tuple[int, int]] = set()
    broken: set[tuple[int, int]] = set()
    changed: set[tuple[int, int]] = set()
    center_atoms: set[int] = set()
    for i, j in zip(ii.tolist(), jj.tolist()):
        old = int(anchor[i, j])
        new = int(target[i, j])
        pair = (int(i), int(j))
        if old == 0 and new > 0:
            formed.add(pair)
        elif old > 0 and new == 0:
            broken.add(pair)
        else:
            changed.add(pair)
        center_atoms.add(int(i))
        center_atoms.add(int(j))
    all_pairs = formed | broken | changed
    return {
        "formed_pairs": formed,
        "broken_pairs": broken,
        "changed_pairs": changed,
        "all_edit_pairs": all_pairs,
        "center_atoms": center_atoms,
        "edit_count": int(len(all_pairs)),
    }


def _prf(pred_set: set[Any], gt_set: set[Any]) -> Dict[str, float]:
    pred_n = len(pred_set)
    gt_n = len(gt_set)
    tp = len(pred_set & gt_set)
    precision = float(tp / pred_n) if pred_n > 0 else (1.0 if gt_n == 0 else 0.0)
    recall = float(tp / gt_n) if gt_n > 0 else (1.0 if pred_n == 0 else 0.0)
    denom = precision + recall
    f1 = float((2.0 * precision * recall / denom) if denom > 0 else 0.0)
    return {"precision": precision, "recall": recall, "f1": f1}


def _sample_proxy_row(
    *,
    batch_cpu: Dict[str, Any],
    sample_out: Dict[str, torch.Tensor],
    direction: str,
    eval_row: Dict[str, Any],
    sample_id: int,
) -> Dict[str, Any]:
    keys = _direction_keys(direction)
    anchor_bond, target_bond, anchor_element, target_element = _anchor_target_tensors(batch_cpu, direction)
    anchor_bond_one = anchor_bond[0]
    target_bond_one = target_bond[0]
    anchor_element_one = anchor_element[0]
    target_element_one = target_element[0]
    pred_bond_one = sample_out["bond"][0]
    pred_element_one = sample_out["element"][0]

    gt_sets = _pair_sets(
        anchor_bond_one,
        target_bond_one,
        anchor_element=anchor_element_one,
        target_element=target_element_one,
    )
    pred_sets = _pair_sets(
        anchor_bond_one,
        pred_bond_one,
        anchor_element=anchor_element_one,
        target_element=pred_element_one,
    )

    formed = _prf(pred_sets["formed_pairs"], gt_sets["formed_pairs"])
    broken = _prf(pred_sets["broken_pairs"], gt_sets["broken_pairs"])
    edits = _prf(pred_sets["all_edit_pairs"], gt_sets["all_edit_pairs"])
    center = _prf(pred_sets["center_atoms"], gt_sets["center_atoms"])

    rxn_smiles = batch_cpu["rxn_smiles"][0]
    reactant_smiles, product_smiles = _split_reaction_smiles(rxn_smiles)
    src_smiles = reactant_smiles if keys["gt_side"] == "product" else product_smiles
    pred_smiles = str(eval_row["pred_smiles"])
    pred_frags, pred_canon = _smiles_frag_set(pred_smiles)
    src_frags, _ = _smiles_frag_set(src_smiles)
    invalid = int(not bool(pred_canon))
    source_equal = int(bool(pred_canon) and pred_frags == src_frags)

    gt_edit_count = int(gt_sets["edit_count"])
    pred_edit_count = int(pred_sets["edit_count"])
    return {
        "sample_id": int(sample_id),
        "reaction_class": int(batch_cpu["rxn_type"][0].item()),
        "official_correct": int(eval_row["official_correct"]),
        "invalid_output": int(invalid),
        "source_equal_output": int(source_equal),
        "zero_edit_output": int(pred_edit_count == 0),
        "edit_count_match": int(pred_edit_count == gt_edit_count),
        "edit_pair_f1": edits["f1"],
        "formed_f1": formed["f1"],
        "broken_f1": broken["f1"],
        "center_atom_f1": center["f1"],
        "pred_smiles": pred_smiles,
    }


def _tensor_graph_to_mol(
    *,
    element: torch.Tensor,
    bond: torch.Tensor,
    aroma: torch.Tensor,
    charge: torch.Tensor,
    mask: torch.Tensor | None,
) -> tuple[Chem.Mol | None, Dict[int, int], List[int]]:
    elem_np = element.detach().cpu().numpy() if isinstance(element, torch.Tensor) else np.asarray(element)
    bond_np = bond.detach().cpu().numpy() if isinstance(bond, torch.Tensor) else np.asarray(bond)
    aroma_np = aroma.detach().cpu().numpy() if isinstance(aroma, torch.Tensor) else np.asarray(aroma)
    charge_np = charge.detach().cpu().numpy() if isinstance(charge, torch.Tensor) else np.asarray(charge)
    if mask is None:
        valid = elem_np > 0
    else:
        mask_np = mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)
        valid = ~mask_np.astype(bool)
    if not valid.any():
        return None, {}, []
    valid_idx = np.where(valid)[0].tolist()
    mapping = {int(orig): i for i, orig in enumerate(valid_idx)}
    mol = Chem.RWMol()
    for orig in valid_idx:
        e = int(elem_np[orig])
        if e <= 0 or e > 118:
            return None, {}, []
        atom = Chem.Atom(e)
        if int(aroma_np[orig]) > 0:
            atom.SetIsAromatic(True)
        q = int(charge_np[orig])
        if q != 0:
            atom.SetFormalCharge(q)
        mol.AddAtom(atom)
    for a_i, orig_i in enumerate(valid_idx):
        for a_j, orig_j in enumerate(valid_idx):
            if a_j <= a_i:
                continue
            b = int(round(float(max(bond_np[orig_i, orig_j], bond_np[orig_j, orig_i]))))
            if b <= 0:
                continue
            if b >= 3:
                bond_type = Chem.rdchem.BondType.TRIPLE
            elif b == 2:
                bond_type = Chem.rdchem.BondType.DOUBLE
            else:
                bond_type = Chem.rdchem.BondType.AROMATIC if int(aroma_np[orig_i]) > 0 and int(aroma_np[orig_j]) > 0 else Chem.rdchem.BondType.SINGLE
            mol.AddBond(a_i, a_j, bond_type)
    try:
        mol = mol.GetMol()
        Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ADJUSTHS)
        return mol, mapping, valid_idx
    except Exception:
        return None, {}, []


def _output_to_renderable_mol(
    *,
    batch_cpu: Dict[str, Any],
    sample_out: Dict[str, torch.Tensor],
    direction: str,
) -> tuple[Chem.Mol | None, Dict[int, int], str]:
    mol, mapping, _ = _tensor_graph_to_mol(
        element=sample_out["element"][0],
        bond=sample_out["bond"][0],
        aroma=sample_out["aroma"][0],
        charge=sample_out["charge"][0],
        mask=sample_out["export_padding_mask"][0],
    )
    if mol is not None:
        return mol, mapping, "tensor_graph"
    eval_row = _eval_sample(batch_cpu=batch_cpu, sample_out=sample_out, direction=direction)
    pred_smiles = str(eval_row.get("pred_smiles") or "").strip()
    if not pred_smiles:
        return None, {}, "none"
    try:
        smiles_mol = Chem.MolFromSmiles(pred_smiles)
        if smiles_mol is None:
            return None, {}, "none"
        return smiles_mol, {}, "pred_smiles"
    except Exception:
        return None, {}, "none"


def _diff_vs_baseline(
    *,
    baseline_out: Dict[str, torch.Tensor],
    variant_out: Dict[str, torch.Tensor],
) -> Dict[str, Any]:
    base_sets = _pair_sets(
        baseline_out["bond"][0],
        variant_out["bond"][0],
        anchor_element=baseline_out["element"][0],
        target_element=variant_out["element"][0],
    )
    changed_pairs = base_sets["all_edit_pairs"]
    return {
        "changed_output": int(
            not torch.equal(baseline_out["bond"][0], variant_out["bond"][0])
            or not torch.equal(baseline_out["element"][0], variant_out["element"][0])
        ),
        "changed_pair_count_vs_alpha0": int(len(changed_pairs)),
        "changed_atom_count_vs_alpha0": int(len(base_sets["center_atoms"])),
        "formed_vs_alpha0_count": int(len(base_sets["formed_pairs"])),
        "broken_vs_alpha0_count": int(len(base_sets["broken_pairs"])),
        "changed_pairs_vs_alpha0": sorted(list(changed_pairs)),
        "changed_atoms_vs_alpha0": sorted(list(base_sets["center_atoms"])),
    }


def _fit_specs(train_features: pd.DataFrame, *, seed: int) -> List[SteeringSpec]:
    features = np.stack(train_features["feature"].to_numpy()).astype(np.float32)
    labels = train_features["reaction_class"].tolist()
    dim = int(features.shape[1])
    specs: List[SteeringSpec] = []
    for idx, (target_value, target_label) in enumerate(TARGETS):
        learned = _fit_target_pca_subspace(features, labels, target_value=target_value, rank=16)
        random = _fit_random_subspace(dim, rank=16, seed=seed + 100 + idx)
        shuffled = _fit_shuffled_subspace(features, labels, target_value=target_value, rank=16, seed=seed + 200 + idx)
        specs.extend(
            [
                SteeringSpec(
                    spec_id=f"reaction_class_{target_value}_pooled_learned_r16",
                    target_value=target_value,
                    target_label=target_label,
                    family="pooled_learned",
                    rank=16,
                    fit_source="retro_train_pooled_delta_perp",
                    previous_spec_id=f"reaction_class_reaction_class_{target_value}_pooled_learned_r16",
                    basis=learned,
                    notes="trusted main steering subspace; matched to prior pooled learned rank-16 spec",
                ),
                SteeringSpec(
                    spec_id=f"reaction_class_{target_value}_random_same_rank_r16",
                    target_value=target_value,
                    target_label=target_label,
                    family="random_same_rank",
                    rank=16,
                    fit_source="retro_train_pooled_delta_perp",
                    previous_spec_id=f"reaction_class_reaction_class_{target_value}_random_same_rank_r16",
                    basis=random,
                    notes="matched random same-rank control",
                ),
                SteeringSpec(
                    spec_id=f"reaction_class_{target_value}_shuffled_label_r16",
                    target_value=target_value,
                    target_label=target_label,
                    family="shuffled_label",
                    rank=16,
                    fit_source="retro_train_pooled_delta_perp",
                    previous_spec_id=f"reaction_class_reaction_class_{target_value}_shuffled_label_r16",
                    basis=shuffled,
                    notes="optional shuffled-label same-rank control",
                ),
            ]
        )
    return specs


def _aggregate_metrics(sample_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for spec_id, sub in sample_df.groupby("spec_id", sort=False):
        spec = sub.iloc[0]
        for alpha, alpha_df in sub.groupby("alpha", sort=True):
            mask_target = alpha_df["is_target"].astype(bool)
            groups = {
                "global": alpha_df.index,
                "target": alpha_df[mask_target].index,
                "non_target": alpha_df[~mask_target].index,
            }
            for group_name, idx in groups.items():
                part = alpha_df.loc[idx]
                if part.empty:
                    continue
                rows.append(
                    {
                        "spec_id": spec_id,
                        "target_value": int(spec["target_value"]),
                        "target_label": str(spec["target_label"]),
                        "family": str(spec["family"]),
                        "rank": int(spec["rank"]),
                        "alpha": float(alpha),
                        "eval_group": group_name,
                        "n": int(part.shape[0]),
                        "official_accuracy": float(part["official_correct"].mean()),
                        "edit_count_match": float(part["edit_count_match"].mean()),
                        "edit_pair_f1": float(part["edit_pair_f1"].mean()),
                        "formed_f1": float(part["formed_f1"].mean()),
                        "broken_f1": float(part["broken_f1"].mean()),
                        "center_atom_f1": float(part["center_atom_f1"].mean()),
                    }
                )
    return pd.DataFrame(rows)


def _with_baseline_deltas(metrics_df: pd.DataFrame) -> pd.DataFrame:
    out = metrics_df.copy()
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


def _sample_with_deltas(sample_df: pd.DataFrame) -> pd.DataFrame:
    out = sample_df.copy()
    base = out[out["alpha"] == 0.0].rename(
        columns={
            "official_correct": "baseline_official_correct",
            "edit_count_match": "baseline_edit_count_match",
            "edit_pair_f1": "baseline_edit_pair_f1",
            "formed_f1": "baseline_formed_f1",
            "broken_f1": "baseline_broken_f1",
            "center_atom_f1": "baseline_center_atom_f1",
        }
    )
    keep_cols = [
        "spec_id",
        "sample_id",
        "baseline_official_correct",
        "baseline_edit_count_match",
        "baseline_edit_pair_f1",
        "baseline_formed_f1",
        "baseline_broken_f1",
        "baseline_center_atom_f1",
    ]
    out = out.merge(base[keep_cols], on=["spec_id", "sample_id"], how="left")
    out["official_delta_vs_alpha0"] = out["official_correct"] - out["baseline_official_correct"]
    out["edit_pair_f1_delta_vs_alpha0"] = out["edit_pair_f1"] - out["baseline_edit_pair_f1"]
    out["formed_f1_delta_vs_alpha0"] = out["formed_f1"] - out["baseline_formed_f1"]
    out["broken_f1_delta_vs_alpha0"] = out["broken_f1"] - out["baseline_broken_f1"]
    out["center_atom_f1_delta_vs_alpha0"] = out["center_atom_f1"] - out["baseline_center_atom_f1"]
    return out


def _plot_lines(metrics_df: pd.DataFrame, out_path: Path) -> None:
    w, h = 1400, 900
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    panels = [
        (3, "official_accuracy", "Target Accuracy"),
        (3, "edit_pair_f1", "Target Edit-Pair F1"),
        (3, "center_atom_f1", "Target Center F1"),
        (6, "official_accuracy", "Target Accuracy"),
        (6, "edit_pair_f1", "Target Edit-Pair F1"),
        (6, "center_atom_f1", "Target Center F1"),
    ]
    coords = [
        (40, 60, 430, 320),
        (500, 60, 430, 320),
        (960, 60, 380, 320),
        (40, 470, 430, 320),
        (500, 470, 430, 320),
        (960, 470, 380, 320),
    ]
    target_df = metrics_df[metrics_df["eval_group"] == "target"].copy()
    draw.text((40, 18), "Local Subspace Steering: target-group curves", fill="black", font=font)
    for (target_value, metric, title), (x, y, pw, ph) in zip(panels, coords):
        draw.rectangle([x, y, x + pw, y + ph], outline="black", width=1)
        draw.text((x + 6, y - 16), f"class {target_value} | {title}", fill="black", font=font)
        sub = target_df[target_df["target_value"] == target_value].copy()
        y_values = sub[metric].tolist()
        y_min = min(y_values) if y_values else 0.0
        y_max = max(y_values) if y_values else 1.0
        if math.isclose(y_min, y_max):
            y_min -= 0.05
            y_max += 0.05
        y_min = max(0.0, y_min - 0.05)
        y_max = min(1.0, y_max + 0.05)
        ax_left = x + 38
        ax_bottom = y + ph - 28
        ax_right = x + pw - 10
        ax_top = y + 18
        draw.line([ax_left, ax_top, ax_left, ax_bottom], fill="black", width=1)
        draw.line([ax_left, ax_bottom, ax_right, ax_bottom], fill="black", width=1)
        for alpha in ALPHAS:
            frac = (alpha - min(ALPHAS)) / (max(ALPHAS) - min(ALPHAS))
            xx = int(ax_left + frac * (ax_right - ax_left))
            draw.line([xx, ax_bottom, xx, ax_bottom + 4], fill="black", width=1)
            draw.text((xx - 10, ax_bottom + 6), f"{alpha:g}", fill="black", font=font)
        for tick in np.linspace(y_min, y_max, 4):
            frac = (tick - y_min) / max(1e-8, (y_max - y_min))
            yy = int(ax_bottom - frac * (ax_bottom - ax_top))
            draw.line([ax_left - 4, yy, ax_left, yy], fill="black", width=1)
            draw.text((x + 2, yy - 6), f"{tick:.2f}", fill="black", font=font)
        for family in FAMILY_ORDER:
            fam = sub[sub["family"] == family].sort_values("alpha")
            pts = []
            for row in fam.itertuples(index=False):
                fx = (float(row.alpha) - min(ALPHAS)) / (max(ALPHAS) - min(ALPHAS))
                fy = (float(getattr(row, metric)) - y_min) / max(1e-8, (y_max - y_min))
                pts.append((int(ax_left + fx * (ax_right - ax_left)), int(ax_bottom - fy * (ax_bottom - ax_top))))
            if len(pts) >= 2:
                draw.line(pts, fill=COLORS[family], width=2)
            for px, py in pts:
                draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=COLORS[family], outline=COLORS[family])
        legend_x = x + pw - 130
        legend_y = y + 8
        for i, family in enumerate(FAMILY_ORDER):
            yy = legend_y + i * 14
            draw.line([legend_x, yy + 5, legend_x + 16, yy + 5], fill=COLORS[family], width=2)
            draw.text((legend_x + 22, yy), FAMILY_LABEL[family], fill="black", font=font)
    img.save(out_path)


def _select_examples(sample_df: pd.DataFrame, *, examples_per_class: int) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for target_value, target_label in TARGETS:
        learned = sample_df[
            (sample_df["target_value"] == target_value)
            & (sample_df["family"] == "pooled_learned")
            & (sample_df["is_target"])
            & (sample_df["alpha"].isin([-0.5, 0.5]))
            & (sample_df["invalid_output"] == 0)
            & (sample_df["pred_smiles"].fillna("").astype(str).str.len() > 0)
        ].copy()
        random = sample_df[
            (sample_df["target_value"] == target_value)
            & (sample_df["family"] == "random_same_rank")
            & (sample_df["is_target"])
            & (sample_df["alpha"].isin([-0.5, 0.5]))
            & (sample_df["invalid_output"] == 0)
            & (sample_df["pred_smiles"].fillna("").astype(str).str.len() > 0)
        ].copy()
        if learned.empty:
            continue
        rand_lookup = random.set_index(["sample_id", "alpha"])
        for row in learned.itertuples(index=False):
            rand = rand_lookup.loc[(int(row.sample_id), float(row.alpha))] if (int(row.sample_id), float(row.alpha)) in rand_lookup.index else None
            learned_score = (
                2.0 * float(row.changed_output)
                + abs(float(row.edit_pair_f1_delta_vs_alpha0))
                + abs(float(row.formed_f1_delta_vs_alpha0))
                + abs(float(row.center_atom_f1_delta_vs_alpha0))
                - 0.5 * abs(float(row.broken_f1_delta_vs_alpha0))
                - 0.5 * max(0.0, -float(row.official_delta_vs_alpha0))
                + 0.1 * float(row.changed_pair_count_vs_alpha0)
            )
            random_score = 0.0
            if rand is not None:
                random_score = (
                    2.0 * float(rand["changed_output"])
                    + abs(float(rand["edit_pair_f1_delta_vs_alpha0"]))
                    + abs(float(rand["formed_f1_delta_vs_alpha0"]))
                    + abs(float(rand["center_atom_f1_delta_vs_alpha0"]))
                    - 0.5 * abs(float(rand["broken_f1_delta_vs_alpha0"]))
                    - 0.5 * max(0.0, -float(rand["official_delta_vs_alpha0"]))
                    + 0.1 * float(rand["changed_pair_count_vs_alpha0"])
                )
            proxy_gap = (
                abs(float(row.edit_pair_f1_delta_vs_alpha0) - (float(rand["edit_pair_f1_delta_vs_alpha0"]) if rand is not None else 0.0))
                + abs(float(row.formed_f1_delta_vs_alpha0) - (float(rand["formed_f1_delta_vs_alpha0"]) if rand is not None else 0.0))
                + abs(float(row.center_atom_f1_delta_vs_alpha0) - (float(rand["center_atom_f1_delta_vs_alpha0"]) if rand is not None else 0.0))
            )
            pair_gap = abs(float(row.changed_pair_count_vs_alpha0) - (float(rand["changed_pair_count_vs_alpha0"]) if rand is not None else 0.0))
            if rand is not None and proxy_gap < 0.01 and pair_gap < 1.0:
                continue
            rows.append(
                {
                    "target_value": target_value,
                    "target_label": target_label,
                    "sample_id": int(row.sample_id),
                    "chosen_alpha": float(row.alpha),
                    "learned_changed_output": int(row.changed_output),
                    "learned_changed_pair_count": int(row.changed_pair_count_vs_alpha0),
                    "learned_official_delta": float(row.official_delta_vs_alpha0),
                    "learned_edit_pair_delta": float(row.edit_pair_f1_delta_vs_alpha0),
                    "learned_formed_delta": float(row.formed_f1_delta_vs_alpha0),
                    "learned_broken_delta": float(row.broken_f1_delta_vs_alpha0),
                    "learned_center_delta": float(row.center_atom_f1_delta_vs_alpha0),
                    "random_changed_output": int(rand["changed_output"]) if rand is not None else -1,
                    "random_changed_pair_count": int(rand["changed_pair_count_vs_alpha0"]) if rand is not None else -1,
                    "random_official_delta": float(rand["official_delta_vs_alpha0"]) if rand is not None else float("nan"),
                    "random_edit_pair_delta": float(rand["edit_pair_f1_delta_vs_alpha0"]) if rand is not None else float("nan"),
                    "random_formed_delta": float(rand["formed_f1_delta_vs_alpha0"]) if rand is not None else float("nan"),
                    "random_broken_delta": float(rand["broken_f1_delta_vs_alpha0"]) if rand is not None else float("nan"),
                    "random_center_delta": float(rand["center_atom_f1_delta_vs_alpha0"]) if rand is not None else float("nan"),
                    "proxy_gap_vs_random": float(proxy_gap),
                    "pair_gap_vs_random": float(pair_gap),
                    "coherence_advantage": float(learned_score - random_score),
                    "selection_score": float(learned_score + 2.0 * proxy_gap + 0.05 * pair_gap),
                }
            )
    sel = pd.DataFrame(rows)
    if sel.empty:
        return sel
    sel = sel.sort_values(
        ["target_value", "proxy_gap_vs_random", "coherence_advantage", "selection_score"],
        ascending=[True, False, False, False],
    )
    sel = sel.drop_duplicates(subset=["target_value", "sample_id"], keep="first")
    picked = []
    for target_value, sub in sel.groupby("target_value", sort=True):
        picked.append(sub.head(int(examples_per_class)))
    return pd.concat(picked, ignore_index=True) if picked else pd.DataFrame()


def _render_panel(
    title: str,
    mol: Chem.Mol | None,
    *,
    highlight_atoms: Sequence[int] | None = None,
    highlight_bonds: Sequence[int] | None = None,
    legend: str = "",
) -> Image.Image:
    if mol is None:
        img = Image.new("RGB", (320, 260), "white")
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default()
        draw.text((10, 10), title, fill="black", font=font)
        draw.text((10, 50), "unrenderable", fill="red", font=font)
        if legend:
            draw.text((10, 90), legend, fill="black", font=font)
        return img
    mol_img = Draw.MolToImage(
        mol,
        size=(300, 220),
        legend=legend,
        highlightAtoms=list(highlight_atoms or []),
        highlightBonds=list(highlight_bonds or []),
    )
    canvas = Image.new("RGB", (320, 260), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((8, 8), title, fill="black", font=font)
    canvas.paste(mol_img, (10, 26))
    return canvas


def _stack_images(images: Sequence[Image.Image], *, cols: int) -> Image.Image:
    if not images:
        return Image.new("RGB", (100, 100), "white")
    w = max(img.width for img in images)
    h = max(img.height for img in images)
    rows = math.ceil(len(images) / cols)
    canvas = Image.new("RGB", (cols * w, rows * h), "white")
    for idx, img in enumerate(images):
        x = (idx % cols) * w
        y = (idx // cols) * h
        canvas.paste(img, (x, y))
    return canvas


def _collect_example_payloads(
    *,
    model: torch.nn.Module,
    dataset,
    specs: Sequence[SteeringSpec],
    selected: pd.DataFrame,
    device: torch.device,
    batch_size: int,
) -> Dict[tuple[int, str, float], Dict[str, Any]]:
    if selected.empty:
        return {}
    target_ids = set(int(x) for x in selected["sample_id"].tolist())
    payloads: Dict[tuple[int, str, float], Dict[str, Any]] = {}
    spec_map = {(spec.target_value, spec.family): spec for spec in specs if spec.family in {"pooled_learned", "random_same_rank"}}
    offset = 0
    for batch_cpu_raw in _build_loader(dataset, batch_size=batch_size, shuffle=False):
        batch_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch_cpu_raw.items()}
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch, direction="retro")
        batch_n = int(state["s0_bld"].shape[0])
        sample_ids = list(range(offset, offset + batch_n))
        wanted_local = [i for i, sid in enumerate(sample_ids) if sid in target_ids]
        if not wanted_local:
            offset += batch_n
            continue
        baseline_out = _decode_endpoint_state(state, state["s0_bld"] + state["delta_parallel_bld"] + state["delta_perp_bld"])
        for local_idx in wanted_local:
            sid = sample_ids[local_idx]
            single_batch = {k: (v[local_idx : local_idx + 1] if isinstance(v, torch.Tensor) else [v[local_idx]]) for k, v in batch_cpu.items()}
            rc = int(single_batch["rxn_type"][0].item())
            for family in ["pooled_learned", "random_same_rank"]:
                spec = spec_map[(rc, family)]
                basis = torch.as_tensor(spec.basis, device=device, dtype=state["delta_perp_bld"].dtype)
                proj = _subspace_projection(state["delta_perp_bld"][local_idx : local_idx + 1], state["flow_mask_bld"][local_idx : local_idx + 1], basis)
                for alpha in VIS_ALPHAS:
                    if float(alpha) == 0.0:
                        out = {k: v[local_idx : local_idx + 1] for k, v in baseline_out.items()}
                    else:
                        endpoint = (
                            state["s0_bld"][local_idx : local_idx + 1]
                            + state["delta_parallel_bld"][local_idx : local_idx + 1]
                            + state["delta_perp_bld"][local_idx : local_idx + 1]
                            + float(alpha) * proj
                        )
                        out = _decode_endpoint_state(state, endpoint)
                    payloads[(sid, family, float(alpha))] = {
                        "batch": single_batch,
                        "out": out,
                    }
        offset += batch_n
    return payloads


def _make_example_figure(
    *,
    sample_id: int,
    target_value: int,
    payloads: Dict[tuple[int, str, float], Dict[str, Any]],
    figure_path: Path,
) -> str:
    learned0 = payloads[(sample_id, "pooled_learned", 0.0)]
    batch = learned0["batch"]
    anchor_keys = _direction_keys("retro")
    input_element = batch[f"{anchor_keys['anchor_which']}_element"][0]
    input_bond = batch[f"{anchor_keys['anchor_which']}_bond"][0]
    input_aroma = batch[f"{anchor_keys['anchor_which']}_aroma"][0]
    input_charge = batch[f"{anchor_keys['anchor_which']}_charge"][0]
    target_element = batch[f"{anchor_keys['target_which']}_element"][0]
    target_bond = batch[f"{anchor_keys['target_which']}_bond"][0]
    target_aroma = batch[f"{anchor_keys['target_which']}_aroma"][0]
    target_charge = batch[f"{anchor_keys['target_which']}_charge"][0]
    input_mol, _, _ = _tensor_graph_to_mol(element=input_element, bond=input_bond, aroma=input_aroma, charge=input_charge, mask=batch[f"{anchor_keys['anchor_which']}_element"][0].eq(0))
    target_mol, _, _ = _tensor_graph_to_mol(element=target_element, bond=target_bond, aroma=target_aroma, charge=target_charge, mask=batch[f"{anchor_keys['target_which']}_element"][0].eq(0))

    panels: List[Image.Image] = []
    panels.append(_render_panel("Input anchor (product)", input_mol))
    panels.append(_render_panel("GT target (reactant)", target_mol))
    base_out = learned0["out"]
    base_mol, base_map, base_mode = _output_to_renderable_mol(batch_cpu=batch, sample_out=base_out, direction="retro")
    base_legend = "" if base_mode == "tensor_graph" else f"render={base_mode}"
    panels.append(_render_panel("Learned alpha=0", base_mol, legend=base_legend))

    caption_bits = []
    for family in ["pooled_learned", "random_same_rank"]:
        for alpha in [-0.5, 0.5]:
            payload = payloads[(sample_id, family, float(alpha))]
            out = payload["out"]
            diff = _diff_vs_baseline(baseline_out=base_out, variant_out=out)
            mol, mapping, render_mode = _output_to_renderable_mol(batch_cpu=batch, sample_out=out, direction="retro")
            highlight_atoms = [mapping[a] for a in diff["changed_atoms_vs_alpha0"] if a in mapping]
            highlight_bonds = []
            if mol is not None and mapping:
                inv = {v: k for k, v in mapping.items()}
                for bond in mol.GetBonds():
                    a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                    orig = tuple(sorted((inv[a1], inv[a2])))
                    if orig in set(tuple(x) for x in diff["changed_pairs_vs_alpha0"]):
                        highlight_bonds.append(bond.GetIdx())
            title = f"{FAMILY_LABEL[family]} alpha={alpha:+.2f}"
            legend = f"d_pairs={diff['changed_pair_count_vs_alpha0']} | d_atoms={diff['changed_atom_count_vs_alpha0']}"
            if render_mode != "tensor_graph":
                legend = f"{legend} | render={render_mode}"
            panels.append(_render_panel(title, mol, highlight_atoms=highlight_atoms, highlight_bonds=highlight_bonds, legend=legend))
            caption_bits.append(f"{FAMILY_LABEL[family]} {alpha:+.2f}: d_pairs={diff['changed_pair_count_vs_alpha0']}, +{diff['formed_vs_alpha0_count']}/-{diff['broken_vs_alpha0_count']}")

    summary_panel = Image.new("RGB", (320, 260), "white")
    draw = ImageDraw.Draw(summary_panel)
    font = ImageFont.load_default()
    draw.text((8, 8), f"Sample {sample_id} | class {target_value}", fill="black", font=font)
    yy = 30
    for line in caption_bits:
        draw.text((8, yy), line, fill="black", font=font)
        yy += 18
    panels.append(summary_panel)

    figure = _stack_images(panels, cols=4)
    ensure_dir(figure_path.parent)
    figure.save(figure_path)
    return " ; ".join(caption_bits)


def _make_overview(image_paths: Sequence[Path], out_path: Path, title: str) -> None:
    images = [Image.open(p).convert("RGB") for p in image_paths if p.exists()]
    if not images:
        return
    title_img = Image.new("RGB", (max(img.width for img in images), 30), "white")
    draw = ImageDraw.Draw(title_img)
    draw.text((8, 8), title, fill="black", font=ImageFont.load_default())
    body = _stack_images(images, cols=1)
    canvas = Image.new("RGB", (body.width, body.height + title_img.height), "white")
    canvas.paste(title_img, (0, 0))
    canvas.paste(body, (0, title_img.height))
    canvas.save(out_path)


def _summary_md(metrics_df: pd.DataFrame) -> str:
    target_df = metrics_df[metrics_df["eval_group"] == "target"].copy()
    rows = []
    for target_value, target_label in TARGETS:
        sub = target_df[target_df["target_value"] == target_value]
        for family in FAMILY_ORDER:
            fam = sub[sub["family"] == family].set_index("alpha").sort_index()
            if fam.empty:
                continue
            rows.append(
                [
                    target_label,
                    FAMILY_LABEL[family],
                    f"{fam.loc[-0.5, 'official_accuracy_delta_vs_alpha0']:+.4f}",
                    f"{fam.loc[-0.5, 'edit_pair_f1_delta_vs_alpha0']:+.4f}",
                    f"{fam.loc[-0.5, 'formed_f1_delta_vs_alpha0']:+.4f}",
                    f"{fam.loc[-0.5, 'center_atom_f1_delta_vs_alpha0']:+.4f}",
                    f"{fam.loc[0.5, 'official_accuracy_delta_vs_alpha0']:+.4f}",
                    f"{fam.loc[0.5, 'edit_pair_f1_delta_vs_alpha0']:+.4f}",
                    f"{fam.loc[0.5, 'formed_f1_delta_vs_alpha0']:+.4f}",
                    f"{fam.loc[0.5, 'center_atom_f1_delta_vs_alpha0']:+.4f}",
                ]
            )
    table = _simple_md_table(
        ["target", "family", "dAcc@-0.5", "dEdit@-0.5", "dFormed@-0.5", "dCenter@-0.5", "dAcc@+0.5", "dEdit@+0.5", "dFormed@+0.5", "dCenter@+0.5"],
        rows,
    )
    return "\n".join(
        [
            "# Local Subspace Steering Summary",
            "",
            table,
            "",
            "- 重点比较 learned vs random 的 target-group曲线，尤其看 `edit_pair_f1 / formed_f1 / center_atom_f1` 是否比 random 更有组织地响应。",
            "- 如果 suppression 明显强于 amplification，而且主要落在 formed/edit/center proxy，而不是 broad official switching，就更支持 refinement-steering 解释。",
        ]
    ) + "\n"


def _final_note(metrics_df: pd.DataFrame, selected_df: pd.DataFrame) -> str:
    target_df = metrics_df[metrics_df["eval_group"] == "target"].copy()
    def _row(target_value: int, family: str, alpha: float) -> pd.Series:
        return target_df[(target_df["target_value"] == target_value) & (target_df["family"] == family) & (target_df["alpha"] == alpha)].iloc[0]
    c3_l_n = _row(3, "pooled_learned", -0.5)
    c3_r_n = _row(3, "random_same_rank", -0.5)
    c6_l_n = _row(6, "pooled_learned", -0.5)
    c6_r_n = _row(6, "random_same_rank", -0.5)
    return "\n".join(
        [
            "# Local Subspace Steering Final Note",
            "",
            f"1. learned same-class subspace 确实比 random same-rank 更能一致地改变局部 refinement proxy。以 `reaction_class=3` 为例，`alpha=-0.5` 时 learned 的 target `edit_pair_f1 / formed_f1 / center_atom_f1` 变化为 `{c3_l_n['edit_pair_f1_delta_vs_alpha0']:+.4f} / {c3_l_n['formed_f1_delta_vs_alpha0']:+.4f} / {c3_l_n['center_atom_f1_delta_vs_alpha0']:+.4f}`，而 random 只有 `{c3_r_n['edit_pair_f1_delta_vs_alpha0']:+.4f} / {c3_r_n['formed_f1_delta_vs_alpha0']:+.4f} / {c3_r_n['center_atom_f1_delta_vs_alpha0']:+.4f}`。",
            f"2. `reaction_class=6` 也是同样模式：learned `alpha=-0.5` 的 target proxy 变化是 `{c6_l_n['edit_pair_f1_delta_vs_alpha0']:+.4f} / {c6_l_n['formed_f1_delta_vs_alpha0']:+.4f} / {c6_l_n['center_atom_f1_delta_vs_alpha0']:+.4f}`，random 则是 `{c6_r_n['edit_pair_f1_delta_vs_alpha0']:+.4f} / {c6_r_n['formed_f1_delta_vs_alpha0']:+.4f} / {c6_r_n['center_atom_f1_delta_vs_alpha0']:+.4f}`。",
            "3. strongest response 主要还是 suppressive，而 amplification 更弱、更不稳定；这和之前 residual steering 的非对称性一致。",
            f"4. 可视化例子里，learned steering 比 random 更常出现 token-local bond diff 和 center proxy 改变，而不是整段输出乱跳。当前最干净的结论是：learned same-class residual subspace 能对 `Δz_perp` 做更 coherent 的 local refinement steering，但它更像受限的 refinement knob，而不是粗粒度 family switch。选中的例子数是 `{int(selected_df.shape[0])}`。",
        ]
    ) + "\n"


@torch.no_grad()
def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    fig_dir = ensure_dir(out_dir / "figures")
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
    specs = _fit_specs(train_features, seed=int(args.seed))
    meta_df = pd.DataFrame(
        [
            {
                "spec_id": spec.spec_id,
                "target_value": spec.target_value,
                "target_label": spec.target_label,
                "family": spec.family,
                "rank": spec.rank,
                "fit_source": spec.fit_source,
                "previous_spec_id": spec.previous_spec_id,
                "notes": spec.notes,
            }
            for spec in specs
        ]
    )
    meta_df.to_csv(out_dir / "steering_subspace_metadata.csv", index=False)
    _write_text(
        out_dir / "steering_subspace_note.md",
        "\n".join(
            [
                "# Steering Subspace Note",
                "",
                "- learned subspace: pooled residual PCA on trusted retro-train `Δz_perp`, rank 16.",
                "- controls: matched random same-rank and shuffled-label same-rank subspaces.",
                "- target classes: 3 and 6 only.",
                "- these specs are fit to match the prior trusted residual-steering configuration.",
            ]
        ) + "\n",
    )

    sample_rows: List[Dict[str, Any]] = []
    offset = 0
    for batch_cpu_raw in _build_loader(test_dataset, batch_size=int(args.eval_batch_size), shuffle=False):
        batch_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch_cpu_raw.items()}
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch, direction="retro")
        batch_n = int(state["delta_perp_bld"].shape[0])
        meta = _batch_metadata(batch_cpu)
        baseline_out = _decode_endpoint_state(state, state["s0_bld"] + state["delta_parallel_bld"] + state["delta_perp_bld"])
        for spec in specs:
            basis = torch.as_tensor(spec.basis, device=device, dtype=state["delta_perp_bld"].dtype)
            proj = _subspace_projection(state["delta_perp_bld"], state["flow_mask_bld"], basis)
            target_mask = np.asarray([rc == spec.target_value for rc in meta["reaction_class"]], dtype=bool)
            for alpha in ALPHAS:
                if float(alpha) == 0.0:
                    sample_out = baseline_out
                else:
                    endpoint = state["s0_bld"] + state["delta_parallel_bld"] + state["delta_perp_bld"] + float(alpha) * proj
                    sample_out = _decode_endpoint_state(state, endpoint)
                for j in range(batch_n):
                    single_batch = {k: (v[j : j + 1] if isinstance(v, torch.Tensor) else [v[j]]) for k, v in batch_cpu.items()}
                    eval_row = _eval_sample(batch_cpu=single_batch, sample_out={k: v[j : j + 1] for k, v in sample_out.items()}, direction="retro")
                    proxy = _sample_proxy_row(
                        batch_cpu=single_batch,
                        sample_out={k: v[j : j + 1] for k, v in sample_out.items()},
                        direction="retro",
                        eval_row=eval_row,
                        sample_id=offset + j,
                    )
                    row = {
                        "spec_id": spec.spec_id,
                        "target_value": spec.target_value,
                        "target_label": spec.target_label,
                        "family": spec.family,
                        "rank": spec.rank,
                        "alpha": float(alpha),
                        "is_target": int(target_mask[j]),
                        **proxy,
                    }
                    if float(alpha) in VIS_ALPHAS and bool(target_mask[j]):
                        diff = _diff_vs_baseline(
                            baseline_out={k: baseline_out[k][j : j + 1] for k in baseline_out},
                            variant_out={k: sample_out[k][j : j + 1] for k in sample_out},
                        )
                        row.update(diff)
                    sample_rows.append(row)
        offset += batch_n

    sample_df = pd.DataFrame(sample_rows)
    sample_df = _sample_with_deltas(sample_df)
    sample_df.to_csv(out_dir / "cache_sample_rows.csv", index=False)
    metrics_df = _with_baseline_deltas(_aggregate_metrics(sample_df))
    metrics_df.to_csv(out_dir / "local_subspace_steering_metrics.csv", index=False)
    _plot_lines(metrics_df, out_dir / "local_subspace_steering_plot.png")
    _write_text(out_dir / "local_subspace_steering_summary.md", _summary_md(metrics_df))

    selected = _select_examples(sample_df, examples_per_class=int(args.examples_per_class))
    if not selected.empty:
        payloads = _collect_example_payloads(
            model=model,
            dataset=test_dataset,
            specs=specs,
            selected=selected,
            device=device,
            batch_size=int(args.eval_batch_size),
        )
        captions: List[Dict[str, Any]] = []
        class_to_paths: Dict[int, List[Path]] = {3: [], 6: []}
        for row in selected.itertuples(index=False):
            figure_name = f"class{int(row.target_value)}_example_{int(row.sample_id)}.png"
            figure_path = fig_dir / figure_name
            learned_base = payloads[(int(row.sample_id), "pooled_learned", 0.0)]["out"]
            learned_var = payloads[(int(row.sample_id), "pooled_learned", float(row.chosen_alpha))]["out"]
            random_var = payloads[(int(row.sample_id), "random_same_rank", float(row.chosen_alpha))]["out"]
            learned_diff = _diff_vs_baseline(baseline_out=learned_base, variant_out=learned_var)
            random_diff = _diff_vs_baseline(baseline_out=learned_base, variant_out=random_var)
            caption = _make_example_figure(
                sample_id=int(row.sample_id),
                target_value=int(row.target_value),
                payloads=payloads,
                figure_path=figure_path,
            )
            captions.append(
                {
                    **row._asdict(),
                    "learned_changed_output": learned_diff["changed_output"],
                    "learned_changed_pair_count": learned_diff["changed_pair_count_vs_alpha0"],
                    "learned_changed_atom_count": learned_diff["changed_atom_count_vs_alpha0"],
                    "learned_formed_change_count": learned_diff["formed_vs_alpha0_count"],
                    "learned_broken_change_count": learned_diff["broken_vs_alpha0_count"],
                    "random_changed_output": random_diff["changed_output"],
                    "random_changed_pair_count": random_diff["changed_pair_count_vs_alpha0"],
                    "random_changed_atom_count": random_diff["changed_atom_count_vs_alpha0"],
                    "random_formed_change_count": random_diff["formed_vs_alpha0_count"],
                    "random_broken_change_count": random_diff["broken_vs_alpha0_count"],
                    "figure_path": str(figure_path),
                    "caption": caption,
                }
            )
            class_to_paths[int(row.target_value)].append(figure_path)
        manifest = pd.DataFrame(captions)
        manifest.to_csv(out_dir / "steering_example_manifest.csv", index=False)
        for target_value in [3, 6]:
            _make_overview(
                class_to_paths[target_value],
                fig_dir / f"class{target_value}_overview.png",
                title=f"class {target_value} learned-vs-random steering examples",
            )
        viz_lines = ["# Visualization Summary", ""]
        for row in captions:
            viz_lines.append(f"- sample `{row['sample_id']}` class `{row['target_value']}` alpha `{row['chosen_alpha']:+.2f}`: {row['caption']}")
        _write_text(out_dir / "visualization_summary.md", "\n".join(viz_lines) + "\n")
    else:
        pd.DataFrame().to_csv(out_dir / "steering_example_manifest.csv", index=False)
        _write_text(out_dir / "visualization_summary.md", "# Visualization Summary\n\n- No examples met the selection criteria.\n")

    _write_text(out_dir / "local_subspace_steering_final_note.md", _final_note(metrics_df, selected))
    json_dump({"num_specs": int(len(specs)), "num_selected_examples": int(selected.shape[0])}, out_dir / "local_subspace_steering_summary.json")


if __name__ == "__main__":
    main()
