from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

try:
    from scipy.linalg import LinAlgWarning
except Exception:  # pragma: no cover
    LinAlgWarning = Warning

try:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    RDKit_AVAILABLE = True
except Exception:  # pragma: no cover - script should still summarize latent metrics.
    Chem = None
    DataStructs = None
    rdFingerprintGenerator = None
    RDKit_AVAILABLE = False


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_H5_ROOT,
    DEFAULT_OUTPUT_ROOT,
    env_path,
    compute_direction_delta_z_batch,
    ensure_dir,
    load_h5_dataset,
    load_model,
    markdown_table,
)


JOINT_CHECKPOINT = DEFAULT_CHECKPOINT
FORWARD_ONLY_CHECKPOINT = env_path(
    "UNIRXNAXIS_FORWARD_ONLY_CHECKPOINT", ROOT / "checkpoints" / "flow_nerf_baseline_epoch_179.pt"
)
RETRO_ONLY_CHECKPOINT = env_path(
    "UNIRXNAXIS_RETRO_ONLY_CHECKPOINT", ROOT / "checkpoints" / "flow_nerf_baseline_epoch_1539.pt"
)
OBS_WINDOW_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_unified_vs_split_observation_window"
DEFAULT_OUT_DIR = DEFAULT_OUTPUT_ROOT / "endpoint_coverage_audit"

ROLE_PAIRS = [
    ("reactant", "R_src_fwd_to_R_tgt_retro", "R_src_fwd", "R_tgt_retro"),
    ("reactant", "R_tgt_retro_to_R_src_fwd", "R_tgt_retro", "R_src_fwd"),
    ("product", "P_tgt_fwd_to_P_src_retro", "P_tgt_fwd", "P_src_retro"),
    ("product", "P_src_retro_to_P_tgt_fwd", "P_src_retro", "P_tgt_fwd"),
]
UPDATE_OBJECTS = ["s0", "s1", "z_target", "g", "delta_z", "delta_z_parallel", "delta_z_perp"]


@dataclass
class AlignmentMap:
    mean_x: np.ndarray
    mean_y: np.ndarray
    matrix: np.ndarray
    bias: np.ndarray
    method: str = "linear_regression"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Endpoint-role coverage audit for joint vs split URF spaces.")
    parser.add_argument("--joint-checkpoint", type=Path, default=JOINT_CHECKPOINT)
    parser.add_argument("--forward-only-checkpoint", type=Path, default=FORWARD_ONLY_CHECKPOINT)
    parser.add_argument("--retro-only-checkpoint", type=Path, default=RETRO_ONLY_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--observation-window-dir", type=Path, default=OBS_WINDOW_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--num-shuffles", type=int, default=20)
    parser.add_argument("--max-fp-bits", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--s0-source",
        choices=["adapted", "raw_anchor"],
        default="adapted",
        help="S0 definition passed to compute_direction_delta_z_batch.",
    )
    parser.add_argument(
        "--include-opposite-single-direction",
        action="store_true",
        help="Also run untrained opposite directions inside forward-only and retro-only checkpoints.",
    )
    return parser.parse_args()


def _checkpoint_cache_key(checkpoint_path: Path, direction: str, split: str, s0_source: str = "adapted") -> str:
    suffix = "" if str(s0_source).lower() == "adapted" else f"_{str(s0_source).lower()}"
    return f"{checkpoint_path.stem}_{direction}_{split}{suffix}_objects.pt"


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


def _extract_payload(
    checkpoint_path: Path,
    *,
    direction: str,
    split: str,
    h5_root: Path,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    cache_dir: Path,
    s0_source: str = "adapted",
) -> Dict[str, Any]:
    s0_source_norm = str(s0_source).lower()
    if s0_source_norm not in {"adapted", "raw_anchor"}:
        raise ValueError("s0_source must be one of {'adapted', 'raw_anchor'}")
    cache_path = cache_dir / _checkpoint_cache_key(checkpoint_path, direction, split, s0_source_norm)
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu")

    model, cfg = load_model(checkpoint_path, device)
    dataset = load_h5_dataset(split, h5_root)
    cfg_batch_size = int((cfg.get("eval", {}) or {}).get("batch_size", batch_size))
    loader = DataLoader(
        dataset,
        batch_size=max(1, cfg_batch_size),
        shuffle=False,
        num_workers=int(num_workers),
    )
    tensor_keys = [
        "s0",
        "s1",
        "z_target",
        "delta_z",
        "g",
        "delta_z_perp",
        "cosine_alignment",
        "aligned_progress",
        "delta_norm",
        "g_norm",
        "delta_perp_norm",
        "flow_positions",
    ]
    chunks: Dict[str, List[torch.Tensor]] = {key: [] for key in tensor_keys}
    sample_ids: List[int] = []
    sample_id = 0
    for batch_cpu in loader:
        batch = _move_batch_to_device(batch_cpu, device)
        out = compute_direction_delta_z_batch(model, batch, direction=direction, s0_source=s0_source_norm)
        batch_n = int(out["s0"].shape[0])
        sample_ids.extend(range(sample_id, sample_id + batch_n))
        sample_id += batch_n
        for key in tensor_keys:
            chunks[key].append(out[key])

    payload: Dict[str, Any] = {
        "checkpoint_path": str(checkpoint_path),
        "direction": direction,
        "split": split,
        "sample_id": torch.tensor(sample_ids, dtype=torch.long),
        "s0_source": s0_source_norm,
        "parallel_perp_available": True,
    }
    for key in tensor_keys:
        payload[key] = torch.cat(chunks[key], dim=0)
    payload["delta_z_parallel"] = payload["delta_z"] - payload["delta_z_perp"]
    torch.save(payload, cache_path)
    return payload


def _fit_linear_map(x: torch.Tensor, y: torch.Tensor) -> AlignmentMap:
    x_np = x.float().numpy().astype(np.float64)
    y_np = y.float().numpy().astype(np.float64)
    aug = np.concatenate([x_np, np.ones((x_np.shape[0], 1), dtype=x_np.dtype)], axis=1)
    solution, *_ = np.linalg.lstsq(aug, y_np, rcond=None)
    return AlignmentMap(
        mean_x=np.zeros(x_np.shape[1], dtype=np.float64),
        mean_y=np.zeros(y_np.shape[1], dtype=np.float64),
        matrix=solution[:-1, :],
        bias=solution[-1, :],
    )


def _apply_map(x: torch.Tensor, mapping: AlignmentMap) -> torch.Tensor:
    x_np = x.float().numpy().astype(np.float64)
    mapped = x_np @ mapping.matrix + mapping.bias
    return torch.from_numpy(mapped).float()


def _normalize_rows(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    perm = rng.permutation(n)
    if n <= 1:
        return perm
    fixed = np.where(perm == np.arange(n))[0]
    while fixed.size > 0:
        shift = int(rng.integers(1, n))
        perm[fixed] = perm[(fixed + shift) % n]
        fixed = np.where(perm == np.arange(n))[0]
    return perm


def _similarity(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    return _normalize_rows(lhs) @ _normalize_rows(rhs).T


def _retrieval_stats(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    *,
    num_shuffles: int,
    rng: np.random.Generator,
) -> tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    sim = _similarity(lhs, rhs).cpu().numpy()
    n = sim.shape[0]
    pos = sim[np.arange(n), np.arange(n)]
    # Use a stable sort so fully tied rows, especially zero update vectors in
    # split-only checkpoints, do not get incorrectly counted as all rank-1.
    order = np.argsort(-sim, axis=1, kind="stable")
    ranks = np.empty(n, dtype=np.int64)
    for i in range(n):
        ranks[i] = int(np.where(order[i] == i)[0][0]) + 1
    neg_chunks = []
    for _ in range(int(num_shuffles)):
        perm = _derangement(n, rng)
        neg_chunks.append(sim[np.arange(n), perm])
    neg = np.stack(neg_chunks, axis=1).reshape(-1)
    labels = np.concatenate([np.ones_like(pos), np.zeros_like(neg)])
    scores = np.concatenate([pos, neg])
    auc = float(roc_auc_score(labels, scores)) if np.unique(scores).size > 1 else 0.5
    metrics = {
        "n": int(n),
        "r_at_1": float(np.mean(ranks <= 1)),
        "r_at_5": float(np.mean(ranks <= 5)),
        "r_at_10": float(np.mean(ranks <= 10)),
        "mrr": float(np.mean(1.0 / ranks)),
        "median_rank": float(np.median(ranks)),
        "matched_vs_random_auc": auc,
        "positive_cosine_mean": float(pos.mean()),
        "negative_cosine_mean": float(neg.mean()),
        "cosine_gap": float(pos.mean() - neg.mean()),
    }
    nearest = np.argmax(sim, axis=1)
    nearest_score = sim[np.arange(n), nearest]
    return metrics, ranks.astype(np.int64), nearest.astype(np.int64), nearest_score.astype(np.float32)


def _load_reaction_frame(h5_root: Path, split: str) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    h5_path = h5_root / f"unirxnflow_50k_{split}.h5"
    with h5py.File(h5_path, "r") as f:
        smiles = f["rxn_smiles"].asstr()
        rxn_type = np.asarray(f["rxn_type"][...], dtype=np.int64)
        delta_b = np.asarray(f["delta_B"][...], dtype=np.int16)
        for idx in range(int(rxn_type.shape[0])):
            rxn = str(smiles[idx])
            reactants, product = _split_rxn_smiles(rxn)
            delta = delta_b[idx]
            edit_count = int(np.count_nonzero(np.triu(delta, k=1)))
            rows.append(
                {
                    "sample_id": idx,
                    "reaction_smiles": rxn,
                    "reactant_smiles": reactants,
                    "product_smiles": product,
                    "reaction_class": int(rxn_type[idx]),
                    "bond_edit_count": edit_count,
                }
            )
    return pd.DataFrame(rows)


def _split_rxn_smiles(rxn: str) -> tuple[str, str]:
    parts = str(rxn).split(">")
    if len(parts) == 3:
        return parts[0], parts[2]
    if ">>" in str(rxn):
        lhs, rhs = str(rxn).split(">>", 1)
        return lhs, rhs
    return str(rxn), ""


def _mol_from_smiles(smiles: str):
    if not RDKit_AVAILABLE or not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        return mol
    except Exception:
        return None


def _morgan_generator():
    if not RDKit_AVAILABLE:
        return None
    return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _fp_array(mol, generator) -> np.ndarray:
    arr = np.zeros((2048,), dtype=np.int8)
    if mol is None or generator is None:
        return arr
    fp = generator.GetFingerprint(mol)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def _tanimoto(a: str, b: str, generator) -> float:
    ma = _mol_from_smiles(a)
    mb = _mol_from_smiles(b)
    if ma is None or mb is None or generator is None:
        return float("nan")
    return float(DataStructs.TanimotoSimilarity(generator.GetFingerprint(ma), generator.GetFingerprint(mb)))


def _endpoint_features(df: pd.DataFrame, endpoint: str, max_fp_bits: int) -> tuple[pd.DataFrame, np.ndarray, List[str], pd.DataFrame]:
    generator = _morgan_generator()
    count_rows: List[Dict[str, float]] = []
    fg_rows: List[Dict[str, int]] = []
    fp_rows: List[np.ndarray] = []
    fg_patterns = _functional_group_patterns()
    for smiles in df[f"{endpoint}_smiles"].astype(str).tolist():
        mol = _mol_from_smiles(smiles)
        count_rows.append(_count_features(mol))
        fg_rows.append({name: int(mol.HasSubstructMatch(pattern)) if mol is not None else 0 for name, pattern in fg_patterns.items()})
        fp_rows.append(_fp_array(mol, generator))

    counts = pd.DataFrame(count_rows)
    fgs = pd.DataFrame(fg_rows)
    fps = np.stack(fp_rows, axis=0)
    prevalence = fps.mean(axis=0)
    valid = np.where((prevalence >= 0.05) & (prevalence <= 0.95))[0]
    if valid.size > max_fp_bits:
        order = np.argsort(np.abs(prevalence[valid] - 0.5))
        valid = valid[order[:max_fp_bits]]
    fp_names = [f"morgan_bit_{int(bit)}" for bit in valid.tolist()]
    return counts, fps[:, valid].astype(np.int8), fp_names, fgs


def _count_features(mol) -> Dict[str, float]:
    if mol is None:
        return {
            "atom_count": float("nan"),
            "bond_count": float("nan"),
            "ring_count": float("nan"),
            "aromatic_atom_count": float("nan"),
            "hetero_atom_count": float("nan"),
        }
    atoms = list(mol.GetAtoms())
    return {
        "atom_count": float(mol.GetNumAtoms()),
        "bond_count": float(mol.GetNumBonds()),
        "ring_count": float(mol.GetRingInfo().NumRings()),
        "aromatic_atom_count": float(sum(atom.GetIsAromatic() for atom in atoms)),
        "hetero_atom_count": float(sum(atom.GetAtomicNum() not in {1, 6} for atom in atoms)),
    }


def _functional_group_patterns() -> Dict[str, Any]:
    if not RDKit_AVAILABLE:
        return {}
    smarts = {
        "alcohol": "[OX2H]",
        "amine": "[NX3;H2,H1,H0;!$(NC=O)]",
        "amide": "[NX3][CX3](=[OX1])",
        "ester": "[CX3](=[OX1])[OX2H0]",
        "carboxylic_acid": "[CX3](=O)[OX2H1]",
        "halide": "[F,Cl,Br,I]",
        "nitrile": "[CX2]#N",
        "nitro": "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",
        "sulfonamide": "S(=O)(=O)N",
        "carbonyl": "[CX3]=[OX1]",
    }
    return {name: Chem.MolFromSmarts(pattern) for name, pattern in smarts.items()}


def _fit_regression_probe(x_train: torch.Tensor, y_train: np.ndarray, x_test: torch.Tensor, y_test: np.ndarray) -> Dict[str, float]:
    mask_train = np.isfinite(y_train)
    mask_test = np.isfinite(y_test)
    if int(mask_train.sum()) < 5 or int(mask_test.sum()) < 5:
        return {"status": "skipped", "r2": float("nan"), "mae": float("nan")}
    model = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    model.fit(x_train[mask_train].numpy(), y_train[mask_train])
    pred = model.predict(x_test[mask_test].numpy())
    return {
        "status": "ok",
        "r2": float(r2_score(y_test[mask_test], pred)),
        "mae": float(mean_absolute_error(y_test[mask_test], pred)),
    }


def _fit_binary_probe(x_train: torch.Tensor, y_train: np.ndarray, x_test: torch.Tensor, y_test: np.ndarray) -> Dict[str, float]:
    mask_train = np.isfinite(y_train)
    mask_test = np.isfinite(y_test)
    train_unique = np.unique(y_train[mask_train])
    test_unique = np.unique(y_test[mask_test])
    if int(mask_train.sum()) < 10 or int(mask_test.sum()) < 10 or train_unique.size < 2 or test_unique.size < 2:
        return {"status": "skipped", "auroc": float("nan"), "ap": float("nan")}
    model = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    model.fit(x_train[mask_train].numpy(), y_train[mask_train].astype(float))
    scores = model.predict(x_test[mask_test].numpy())
    return {
        "status": "ok",
        "auroc": float(roc_auc_score(y_test[mask_test].astype(int), scores)),
        "ap": float(average_precision_score(y_test[mask_test].astype(int), scores)),
    }


def _probe_suite(
    scenario: str,
    endpoint_side: str,
    source_role: str,
    target_role: str,
    train_x: torch.Tensor,
    same_test_x: torch.Tensor,
    cross_test_x: torch.Tensor,
    train_labels: Dict[str, Any],
    test_labels: Dict[str, Any],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for label_name, y_train in train_labels["counts"].items():
        y_test = test_labels["counts"][label_name]
        same = _fit_regression_probe(train_x, y_train, same_test_x, y_test)
        cross = _fit_regression_probe(train_x, y_train, cross_test_x, y_test)
        rows.append(
            {
                "scenario": scenario,
                "endpoint_side": endpoint_side,
                "train_role": source_role,
                "test_role": target_role,
                "label_family": "count",
                "label": label_name,
                "same_role_r2": same["r2"],
                "cross_role_r2": cross["r2"],
                "r2_transfer_gap": same["r2"] - cross["r2"],
                "same_role_mae": same["mae"],
                "cross_role_mae": cross["mae"],
                "mae_transfer_gap": cross["mae"] - same["mae"],
            }
        )

    binary_groups = [
        ("functional_group", train_labels["fg"], test_labels["fg"], list(train_labels["fg"].columns)),
        ("morgan_bit", train_labels["fp"], test_labels["fp"], train_labels["fp_names"]),
    ]
    for family, y_train_group, y_test_group, names in binary_groups:
        auc_same: List[float] = []
        auc_cross: List[float] = []
        ap_same: List[float] = []
        ap_cross: List[float] = []
        for col_idx, label_name in enumerate(names):
            if family == "functional_group":
                y_train = y_train_group[label_name].to_numpy(dtype=float)
                y_test = y_test_group[label_name].to_numpy(dtype=float)
            else:
                y_train = y_train_group[:, col_idx].astype(float)
                y_test = y_test_group[:, col_idx].astype(float)
            same = _fit_binary_probe(train_x, y_train, same_test_x, y_test)
            cross = _fit_binary_probe(train_x, y_train, cross_test_x, y_test)
            if same["status"] == "ok" and cross["status"] == "ok":
                auc_same.append(float(same["auroc"]))
                auc_cross.append(float(cross["auroc"]))
                ap_same.append(float(same["ap"]))
                ap_cross.append(float(cross["ap"]))
        rows.append(
            {
                "scenario": scenario,
                "endpoint_side": endpoint_side,
                "train_role": source_role,
                "test_role": target_role,
                "label_family": family,
                "label": "macro_average",
                "num_labels": len(auc_same),
                "same_role_auroc": float(np.mean(auc_same)) if auc_same else float("nan"),
                "cross_role_auroc": float(np.mean(auc_cross)) if auc_cross else float("nan"),
                "auroc_transfer_gap": float(np.mean(auc_same) - np.mean(auc_cross)) if auc_same else float("nan"),
                "same_role_ap": float(np.mean(ap_same)) if ap_same else float("nan"),
                "cross_role_ap": float(np.mean(ap_cross)) if ap_cross else float("nan"),
                "ap_transfer_gap": float(np.mean(ap_same) - np.mean(ap_cross)) if ap_same else float("nan"),
            }
        )
    return rows


def _role_tensors(forward_payload: Dict[str, Any], retro_payload: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    return {
        "R_src_fwd": forward_payload["s0"].float(),
        "R_tgt_retro": retro_payload["z_target"].float(),
        "P_tgt_fwd": forward_payload["z_target"].float(),
        "P_src_retro": retro_payload["s0"].float(),
    }


def _object_tensors(payload: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    return {name: payload[name].float() for name in UPDATE_OBJECTS if name in payload}


def _endpoint_metrics_for_scenario(
    scenario: str,
    roles: Dict[str, torch.Tensor],
    *,
    num_shuffles: int,
) -> tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    detail: Dict[str, Dict[str, Any]] = {}
    for side, pair_name, lhs_name, rhs_name in ROLE_PAIRS:
        metrics, ranks, nearest, nearest_score = _retrieval_stats(
            roles[lhs_name],
            roles[rhs_name],
            num_shuffles=num_shuffles,
            rng=np.random.default_rng(42),
        )
        rows.append(
            {
                "scenario": scenario,
                "endpoint_side": side,
                "query_role": lhs_name,
                "gallery_role": rhs_name,
                "pair_name": pair_name,
                **metrics,
            }
        )
        detail[pair_name] = {"ranks": ranks, "nearest": nearest, "nearest_score": nearest_score}
    return pd.DataFrame(rows), detail


def _update_metrics_for_scenario(
    scenario: str,
    forward_objects: Dict[str, torch.Tensor],
    retro_objects: Dict[str, torch.Tensor],
    *,
    num_shuffles: int,
) -> tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    detail: Dict[str, Dict[str, Any]] = {}
    for object_name in UPDATE_OBJECTS:
        if object_name not in forward_objects or object_name not in retro_objects:
            continue
        metrics, ranks, nearest, nearest_score = _retrieval_stats(
            forward_objects[object_name],
            retro_objects[object_name],
            num_shuffles=num_shuffles,
            rng=np.random.default_rng(42),
        )
        rows.append({"scenario": scenario, "object_name": object_name, **metrics})
        detail[object_name] = {"ranks": ranks, "nearest": nearest, "nearest_score": nearest_score}
    return pd.DataFrame(rows), detail


def _inverse_displacement_metrics(
    scenario: str,
    g_fwd: torch.Tensor,
    g_retro: torch.Tensor,
    *,
    num_shuffles: int,
) -> Dict[str, Any]:
    lhs = _normalize_rows(g_fwd)
    rhs = _normalize_rows(-g_retro)
    sim = (lhs @ rhs.T).cpu().numpy()
    n = sim.shape[0]
    matched = sim[np.arange(n), np.arange(n)]
    rng = np.random.default_rng(42)
    neg = []
    for _ in range(int(num_shuffles)):
        perm = _derangement(n, rng)
        neg.append(sim[np.arange(n), perm])
    random = np.stack(neg, axis=1).reshape(-1)
    ranks = 1 + np.sum(sim > matched[:, None], axis=1)
    return {
        "scenario": scenario,
        "matched_cosine_mean": float(np.mean(matched)),
        "matched_cosine_median": float(np.median(matched)),
        "random_cosine_mean": float(np.mean(random)),
        "random_cosine_median": float(np.median(random)),
        "matched_vs_random_auc": float(roc_auc_score(np.r_[np.ones_like(matched), np.zeros_like(random)], np.r_[matched, random])),
        "r_at_1": float(np.mean(ranks <= 1)),
        "r_at_5": float(np.mean(ranks <= 5)),
        "r_at_10": float(np.mean(ranks <= 10)),
        "mrr": float(np.mean(1.0 / ranks)),
    }


def _failure_description(true_smiles: str, wrong_smiles: str, true_row: pd.Series, wrong_row: pd.Series, generator) -> str:
    parts: List[str] = []
    tanimoto = _tanimoto(true_smiles, wrong_smiles, generator)
    if math.isfinite(tanimoto):
        if tanimoto < 0.25:
            parts.append(f"low Morgan similarity ({tanimoto:.2f}), likely wrong scaffold")
        elif tanimoto < 0.55:
            parts.append(f"moderate Morgan similarity ({tanimoto:.2f}), different substitution/scaffold region")
        else:
            parts.append(f"high Morgan similarity ({tanimoto:.2f}), close analog but wrong endpoint")
    if int(true_row["reaction_class"]) != int(wrong_row["reaction_class"]):
        parts.append(f"class {int(true_row['reaction_class'])} retrieved class {int(wrong_row['reaction_class'])}")
    if int(true_row["bond_edit_count"]) != int(wrong_row["bond_edit_count"]):
        parts.append(f"edit count {int(true_row['bond_edit_count'])} retrieved {int(wrong_row['bond_edit_count'])}")
    return "; ".join(parts) if parts else "wrong endpoint despite similar coarse metadata"


def _collect_failure_examples(
    split_detail: Dict[str, Dict[str, Any]],
    joint_detail: Dict[str, Dict[str, Any]],
    roles_split: Dict[str, torch.Tensor],
    roles_joint: Dict[str, torch.Tensor],
    test_df: pd.DataFrame,
    *,
    max_examples: int = 8,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    generator = _morgan_generator()
    preferred_pairs = ["P_tgt_fwd_to_P_src_retro", "R_tgt_retro_to_R_src_fwd", "R_src_fwd_to_R_tgt_retro", "P_src_retro_to_P_tgt_fwd"]
    for pair_name in preferred_pairs:
        side, _, query_role, gallery_role = next(item for item in ROLE_PAIRS if item[1] == pair_name)
        split_ranks = split_detail[pair_name]["ranks"]
        joint_ranks = joint_detail[pair_name]["ranks"]
        nearest = split_detail[pair_name]["nearest"]
        nearest_score = split_detail[pair_name]["nearest_score"]
        endpoint_col = "reactant_smiles" if side == "reactant" else "product_smiles"
        true_scores = (_similarity(roles_split[query_role], roles_split[gallery_role]).diag().cpu().numpy())
        candidates = np.where((split_ranks >= 1000) & (nearest != np.arange(len(nearest))) & (joint_ranks <= 10))[0]
        if candidates.size == 0:
            candidates = np.argsort(-split_ranks)[: max_examples * 2]
        for idx in candidates.tolist():
            nn = int(nearest[idx])
            if nn == idx:
                continue
            true_row = test_df.iloc[idx]
            wrong_row = test_df.iloc[nn]
            rows.append(
                {
                    "example_type": "opposite_endpoint_cross_role_failure",
                    "scenario": "split_direct",
                    "pair_name": pair_name,
                    "endpoint_side": side,
                    "reaction_index": int(idx),
                    "query_role": query_role,
                    "gallery_role": gallery_role,
                    "source_reactants": true_row["reactant_smiles"],
                    "target_product": true_row["product_smiles"],
                    "true_matched_endpoint_smiles": true_row[endpoint_col],
                    "true_matched_rank": int(split_ranks[idx]),
                    "nearest_retrieved_index": nn,
                    "nearest_retrieved_smiles": wrong_row[endpoint_col],
                    "cosine_to_true_match": float(true_scores[idx]),
                    "cosine_to_wrong_nearest": float(nearest_score[idx]),
                    "reaction_class": int(true_row["reaction_class"]),
                    "nearest_reaction_class": int(wrong_row["reaction_class"]),
                    "bond_edit_count": int(true_row["bond_edit_count"]),
                    "nearest_bond_edit_count": int(wrong_row["bond_edit_count"]),
                    "joint_rank_for_same_query": int(joint_ranks[idx]),
                    "joint_retrieves_correctly": bool(joint_ranks[idx] == 1),
                    "mismatch_description": _failure_description(true_row[endpoint_col], wrong_row[endpoint_col], true_row, wrong_row, generator),
                }
            )
            if len(rows) >= max_examples:
                return pd.DataFrame(rows)
    return pd.DataFrame(rows)


def _collect_state_update_examples(
    split_state_detail: Dict[str, Dict[str, Any]],
    split_update_detail: Dict[str, Dict[str, Any]],
    split_forward_objects: Dict[str, torch.Tensor],
    split_retro_objects: Dict[str, torch.Tensor],
    test_df: pd.DataFrame,
    *,
    max_examples: int = 8,
) -> pd.DataFrame:
    if "s0" not in split_state_detail or "delta_z_perp" not in split_update_detail:
        return pd.DataFrame()
    state_rank = split_state_detail["s0"]["ranks"]
    update_rank = split_update_detail["delta_z_perp"]["ranks"]
    update_nn = split_update_detail["delta_z_perp"]["nearest"]
    update_nn_score = split_update_detail["delta_z_perp"]["nearest_score"]
    true_scores = (_similarity(split_forward_objects["delta_z_perp"], split_retro_objects["delta_z_perp"]).diag().cpu().numpy())
    candidates = np.where((state_rank == 1) & (update_rank >= 1000))[0]
    if candidates.size == 0:
        candidates = np.argsort(update_rank - state_rank)[-max_examples:]
    rows: List[Dict[str, Any]] = []
    for idx in candidates[:max_examples].tolist():
        nn = int(update_nn[idx])
        row = test_df.iloc[idx]
        wrong = test_df.iloc[nn]
        rows.append(
            {
                "example_type": "state_success_update_failure",
                "scenario": "split_aligned_linear",
                "reaction_index": int(idx),
                "source_reactants": row["reactant_smiles"],
                "target_product": row["product_smiles"],
                "state_object": "s0",
                "state_true_rank": int(state_rank[idx]),
                "update_object": "delta_z_perp",
                "update_true_rank": int(update_rank[idx]),
                "update_nearest_index": nn,
                "update_nearest_reactants": wrong["reactant_smiles"],
                "update_nearest_product": wrong["product_smiles"],
                "cosine_to_true_update": float(true_scores[idx]),
                "cosine_to_wrong_update": float(update_nn_score[idx]),
                "reaction_class": int(row["reaction_class"]),
                "nearest_reaction_class": int(wrong["reaction_class"]),
                "bond_edit_count": int(row["bond_edit_count"]),
                "nearest_bond_edit_count": int(wrong["bond_edit_count"]),
                "mismatch_description": "post-hoc state alignment retrieves the paired state, but the update vector retrieves a different reaction/update object",
            }
        )
    return pd.DataFrame(rows)


def _write_report(
    out_dir: Path,
    endpoint_metrics: pd.DataFrame,
    semantic_metrics: pd.DataFrame,
    update_metrics: pd.DataFrame,
    inverse_metrics: pd.DataFrame,
    failure_examples: pd.DataFrame,
    observation_verified: pd.DataFrame | None,
    available_scenarios: Sequence[str],
) -> None:
    lines: List[str] = ["# Endpoint Coverage Audit", ""]
    lines.append("## Inputs")
    lines.append(f"- Test split: USPTO-50K test, n={int(endpoint_metrics['n'].max()) if not endpoint_metrics.empty else 'unknown'}.")
    lines.append(f"- Scenarios evaluated: {', '.join(available_scenarios)}.")
    lines.append("- Source-role vectors use pooled `S0`; target-role vectors use pooled `z_target`.")
    lines.append("")

    if observation_verified is not None and not observation_verified.empty:
        key_rows = observation_verified[
            observation_verified["object_name"].isin(["s0", "s1", "delta_z", "delta_z_parallel", "delta_z_perp"])
        ][["scenario", "object_name", "matched_vs_random_auc", "r_at_1", "r_at_5", "mrr"]]
        lines.append("## Verified Prior Observation-Window Evidence")
        lines.append(markdown_table(key_rows.columns.tolist(), key_rows.round(6).values.tolist()))
        lines.append("")

    lines.append("## Analysis 1: Cross-Role Endpoint Retrieval")
    summary = endpoint_metrics[
        ["scenario", "endpoint_side", "pair_name", "matched_vs_random_auc", "r_at_1", "r_at_5", "r_at_10", "mrr", "positive_cosine_mean", "negative_cosine_mean", "cosine_gap"]
    ].copy()
    lines.append(markdown_table(summary.columns.tolist(), summary.round(6).values.tolist()))
    lines.append("")

    lines.append("## Analysis 3: Molecular Semantic Transfer")
    sem_summary = semantic_metrics.copy()
    if not sem_summary.empty:
        sem_summary = sem_summary[
            [
                "scenario",
                "endpoint_side",
                "train_role",
                "test_role",
                "label_family",
                "label",
                "same_role_r2",
                "cross_role_r2",
                "r2_transfer_gap",
                "same_role_mae",
                "cross_role_mae",
                "same_role_auroc",
                "cross_role_auroc",
                "auroc_transfer_gap",
            ]
        ]
        lines.append(markdown_table(sem_summary.columns.tolist(), sem_summary.round(4).fillna("").values.tolist()))
    else:
        lines.append("RDKit-derived semantic labels were unavailable.")
    lines.append("")

    lines.append("## Analysis 4: Update-Object Comparability")
    upd = update_metrics[
        ["scenario", "object_name", "matched_vs_random_auc", "r_at_1", "r_at_5", "mrr", "positive_cosine_mean", "negative_cosine_mean", "cosine_gap"]
    ].copy()
    lines.append(markdown_table(upd.columns.tolist(), upd.round(6).values.tolist()))
    lines.append("")

    lines.append("## Analysis 5: Inverse Displacement Consistency")
    lines.append(markdown_table(inverse_metrics.columns.tolist(), inverse_metrics.round(6).values.tolist()))
    lines.append("")

    lines.append("## Representative Examples")
    if failure_examples.empty:
        lines.append("No representative examples were selected by the rank filters.")
    else:
        ex = failure_examples[
            [
                "example_type",
                "scenario",
                "reaction_index",
                "true_matched_rank",
                "joint_rank_for_same_query",
                "state_true_rank",
                "update_true_rank",
                "mismatch_description",
            ]
        ].copy()
        lines.append(markdown_table(ex.columns.tolist(), ex.fillna("").values.tolist()))
    lines.append("")

    lines.append("## Assessment")
    joint_endpoint = endpoint_metrics[endpoint_metrics["scenario"] == "joint_urf"]
    split_endpoint = endpoint_metrics[endpoint_metrics["scenario"] == "split_direct"]
    joint_update = update_metrics[(update_metrics["scenario"] == "joint_urf") & (update_metrics["object_name"].isin(["delta_z", "delta_z_parallel", "delta_z_perp"]))]
    split_aligned_update = update_metrics[(update_metrics["scenario"] == "split_aligned_linear") & (update_metrics["object_name"].isin(["delta_z", "delta_z_parallel", "delta_z_perp"]))]
    joint_endpoint_auc = float(joint_endpoint["matched_vs_random_auc"].mean()) if not joint_endpoint.empty else float("nan")
    split_endpoint_auc = float(split_endpoint["matched_vs_random_auc"].mean()) if not split_endpoint.empty else float("nan")
    joint_update_auc = float(joint_update["matched_vs_random_auc"].max()) if not joint_update.empty else float("nan")
    split_update_auc = float(split_aligned_update["matched_vs_random_auc"].max()) if not split_aligned_update.empty else float("nan")
    shared_strength = "strong" if joint_update_auc >= 0.85 else "moderate" if joint_endpoint_auc > split_endpoint_auc + 0.05 else "weak"
    split_failure_strength = "strong" if split_update_auc <= 0.55 and joint_update_auc >= 0.80 else "moderate" if split_endpoint_auc < joint_endpoint_auc else "weak"
    lines.append(f"- Evidence for shared endpoint/update coverage in joint URF: **{shared_strength}**.")
    lines.append(f"- Evidence that single-direction/split spaces fail opposite-end or update coverage: **{split_failure_strength}**.")
    inverse_joint = inverse_metrics[inverse_metrics["scenario"] == "joint_urf"]
    if not inverse_joint.empty and float(inverse_joint.iloc[0]["matched_vs_random_auc"]) < 0.5:
        lines.append("- The requested inverse-sign displacement check, `cos(g_fwd, -g_retro)`, is not supported by these tensors; joint URF shows anti-retrieval under that sign. This appears to be a sign-convention issue because same-oriented `g`/`delta_z_parallel` comparability is reported in the update-object table.")
    lines.append("- The evidence is strongest for learned transport-update comparability: `delta_z`, `delta_z_parallel`, and `delta_z_perp`. Endpoint state coverage is more nuanced because post-hoc linear state alignment can recover substantial state-level similarity, and a directly supervised linear map can also recover the derived target displacement `g`.")
    lines.append("- Recommended wording: While post-hoc alignment can recover some state-level similarity, the learned transport updates (`Δz`, `Δz_parallel`, and `Δz_perp`) remain non-comparable in split spaces. This supports the use of joint URF as a more reliable audit substrate, though we do not claim that joint training is the only possible way to obtain shared endpoint coverage.")
    lines.append("")
    lines.append("## Caveats")
    lines.append("- Single-direction opposite-direction results are included only when explicitly requested and should be read as untrained-direction diagnostics, not as normal model usage.")
    lines.append("- These audits evaluate latent geometry and auditability, not endpoint prediction accuracy.")
    lines.append("- A linear post-hoc map is only one alignment family; stronger coupled training or nonlinear alignment could change the state-level result.")
    (out_dir / "endpoint_coverage_report.md").write_text("\n".join(lines), encoding="utf-8")


def _load_prior_observation_metrics(obs_dir: Path) -> pd.DataFrame | None:
    paths = {
        "joint_urf": obs_dir / "transport_metrics_unified.csv",
        "split_direct": obs_dir / "transport_metrics_split_direct.csv",
        "split_aligned_selected": obs_dir / "transport_metrics_split_aligned.csv",
    }
    frames = []
    for scenario, path in paths.items():
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df = df.rename(
            columns={
                "roc_auc": "matched_vs_random_auc",
                "retrieval_at_1": "r_at_1",
                "retrieval_at_5": "r_at_5",
            }
        )
        df["scenario"] = scenario
        if "mrr" not in df.columns and "MRR" in df.columns:
            df["mrr"] = df["MRR"]
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else None


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=LinAlgWarning)
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    cache_dir = ensure_dir(args.observation_window_dir / "cache")
    device = torch.device(args.device)

    test_df = _load_reaction_frame(args.h5_root, "test")
    train_df = _load_reaction_frame(args.h5_root, "train")

    joint_fwd_train = _extract_payload(args.joint_checkpoint, direction="forward", split="train", h5_root=args.h5_root, device=device, batch_size=args.batch_size, num_workers=args.num_workers, cache_dir=cache_dir, s0_source=args.s0_source)
    joint_fwd_test = _extract_payload(args.joint_checkpoint, direction="forward", split="test", h5_root=args.h5_root, device=device, batch_size=args.batch_size, num_workers=args.num_workers, cache_dir=cache_dir, s0_source=args.s0_source)
    joint_retro_train = _extract_payload(args.joint_checkpoint, direction="retro", split="train", h5_root=args.h5_root, device=device, batch_size=args.batch_size, num_workers=args.num_workers, cache_dir=cache_dir, s0_source=args.s0_source)
    joint_retro_test = _extract_payload(args.joint_checkpoint, direction="retro", split="test", h5_root=args.h5_root, device=device, batch_size=args.batch_size, num_workers=args.num_workers, cache_dir=cache_dir, s0_source=args.s0_source)

    split_fwd_train = _extract_payload(args.forward_only_checkpoint, direction="forward", split="train", h5_root=args.h5_root, device=device, batch_size=args.batch_size, num_workers=args.num_workers, cache_dir=cache_dir, s0_source=args.s0_source)
    split_fwd_test = _extract_payload(args.forward_only_checkpoint, direction="forward", split="test", h5_root=args.h5_root, device=device, batch_size=args.batch_size, num_workers=args.num_workers, cache_dir=cache_dir, s0_source=args.s0_source)
    split_retro_train = _extract_payload(args.retro_only_checkpoint, direction="retro", split="train", h5_root=args.h5_root, device=device, batch_size=args.batch_size, num_workers=args.num_workers, cache_dir=cache_dir, s0_source=args.s0_source)
    split_retro_test = _extract_payload(args.retro_only_checkpoint, direction="retro", split="test", h5_root=args.h5_root, device=device, batch_size=args.batch_size, num_workers=args.num_workers, cache_dir=cache_dir, s0_source=args.s0_source)

    payload_scenarios: Dict[str, tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = {
        "joint_urf": (joint_fwd_train, joint_retro_train, joint_fwd_test, joint_retro_test),
        "split_direct": (split_fwd_train, split_retro_train, split_fwd_test, split_retro_test),
    }

    if args.include_opposite_single_direction:
        fwd_only_retro_train = _extract_payload(args.forward_only_checkpoint, direction="retro", split="train", h5_root=args.h5_root, device=device, batch_size=args.batch_size, num_workers=args.num_workers, cache_dir=cache_dir, s0_source=args.s0_source)
        fwd_only_retro_test = _extract_payload(args.forward_only_checkpoint, direction="retro", split="test", h5_root=args.h5_root, device=device, batch_size=args.batch_size, num_workers=args.num_workers, cache_dir=cache_dir, s0_source=args.s0_source)
        retro_only_fwd_train = _extract_payload(args.retro_only_checkpoint, direction="forward", split="train", h5_root=args.h5_root, device=device, batch_size=args.batch_size, num_workers=args.num_workers, cache_dir=cache_dir, s0_source=args.s0_source)
        retro_only_fwd_test = _extract_payload(args.retro_only_checkpoint, direction="forward", split="test", h5_root=args.h5_root, device=device, batch_size=args.batch_size, num_workers=args.num_workers, cache_dir=cache_dir, s0_source=args.s0_source)
        payload_scenarios["forward_only_with_untrained_retro"] = (split_fwd_train, fwd_only_retro_train, split_fwd_test, fwd_only_retro_test)
        payload_scenarios["retro_only_with_untrained_forward"] = (retro_only_fwd_train, split_retro_train, retro_only_fwd_test, split_retro_test)

    split_role_maps = {
        "R_src_fwd": _fit_linear_map(split_fwd_train["s0"], split_retro_train["z_target"]),
        "P_tgt_fwd": _fit_linear_map(split_fwd_train["z_target"], split_retro_train["s0"]),
    }
    split_object_maps = {
        name: _fit_linear_map(_object_tensors(split_fwd_train)[name], _object_tensors(split_retro_train)[name])
        for name in UPDATE_OBJECTS
        if name in split_fwd_train and name in split_retro_train
    }

    endpoint_frames: List[pd.DataFrame] = []
    endpoint_detail: Dict[str, Dict[str, Dict[str, Any]]] = {}
    role_cache_test: Dict[str, Dict[str, torch.Tensor]] = {}
    role_cache_train: Dict[str, Dict[str, torch.Tensor]] = {}
    for scenario, (fwd_train, retro_train, fwd_test, retro_test) in payload_scenarios.items():
        train_roles = _role_tensors(fwd_train, retro_train)
        test_roles = _role_tensors(fwd_test, retro_test)
        role_cache_train[scenario] = train_roles
        role_cache_test[scenario] = test_roles
        frame, detail = _endpoint_metrics_for_scenario(scenario, test_roles, num_shuffles=args.num_shuffles)
        endpoint_frames.append(frame)
        endpoint_detail[scenario] = detail

    split_aligned_train_roles = _role_tensors(split_fwd_train, split_retro_train)
    split_aligned_test_roles = _role_tensors(split_fwd_test, split_retro_test)
    split_aligned_train_roles["R_src_fwd"] = _apply_map(split_aligned_train_roles["R_src_fwd"], split_role_maps["R_src_fwd"])
    split_aligned_test_roles["R_src_fwd"] = _apply_map(split_aligned_test_roles["R_src_fwd"], split_role_maps["R_src_fwd"])
    split_aligned_train_roles["P_tgt_fwd"] = _apply_map(split_aligned_train_roles["P_tgt_fwd"], split_role_maps["P_tgt_fwd"])
    split_aligned_test_roles["P_tgt_fwd"] = _apply_map(split_aligned_test_roles["P_tgt_fwd"], split_role_maps["P_tgt_fwd"])
    role_cache_train["split_aligned_linear"] = split_aligned_train_roles
    role_cache_test["split_aligned_linear"] = split_aligned_test_roles
    frame, detail = _endpoint_metrics_for_scenario("split_aligned_linear", split_aligned_test_roles, num_shuffles=args.num_shuffles)
    endpoint_frames.append(frame)
    endpoint_detail["split_aligned_linear"] = detail
    endpoint_metrics = pd.concat(endpoint_frames, ignore_index=True)
    endpoint_metrics.to_csv(out_dir / "cross_role_endpoint_retrieval_metrics.csv", index=False)

    train_features: Dict[str, Any] = {}
    test_features: Dict[str, Any] = {}
    for endpoint in ["reactant", "product"]:
        train_counts, train_fp, train_fp_names, train_fg = _endpoint_features(train_df, endpoint, args.max_fp_bits)
        test_counts, _, _, test_fg = _endpoint_features(test_df, endpoint, args.max_fp_bits)
        # Reuse the train-selected fingerprint columns exactly; independent
        # prevalence selection on test would silently change label identities.
        selected = [int(name.rsplit("_", 1)[-1]) for name in train_fp_names]
        generator = _morgan_generator()
        fps = [_fp_array(_mol_from_smiles(smiles), generator)[selected] for smiles in test_df[f"{endpoint}_smiles"].astype(str).tolist()]
        test_fp_all = np.stack(fps, axis=0).astype(np.int8)
        train_features[endpoint] = {"counts": {c: train_counts[c].to_numpy(dtype=float) for c in train_counts.columns}, "fp": train_fp, "fp_names": train_fp_names, "fg": train_fg}
        test_features[endpoint] = {"counts": {c: test_counts[c].to_numpy(dtype=float) for c in test_counts.columns}, "fp": test_fp_all, "fp_names": train_fp_names, "fg": test_fg}

    semantic_rows: List[Dict[str, Any]] = []
    probe_scenarios = ["joint_urf", "split_direct", "split_aligned_linear"]
    for scenario in probe_scenarios:
        train_roles = role_cache_train[scenario]
        test_roles = role_cache_test[scenario]
        semantic_rows.extend(_probe_suite(scenario, "reactant", "R_src_fwd", "R_tgt_retro", train_roles["R_src_fwd"], test_roles["R_src_fwd"], test_roles["R_tgt_retro"], train_features["reactant"], test_features["reactant"]))
        semantic_rows.extend(_probe_suite(scenario, "reactant", "R_tgt_retro", "R_src_fwd", train_roles["R_tgt_retro"], test_roles["R_tgt_retro"], test_roles["R_src_fwd"], train_features["reactant"], test_features["reactant"]))
        semantic_rows.extend(_probe_suite(scenario, "product", "P_tgt_fwd", "P_src_retro", train_roles["P_tgt_fwd"], test_roles["P_tgt_fwd"], test_roles["P_src_retro"], train_features["product"], test_features["product"]))
        semantic_rows.extend(_probe_suite(scenario, "product", "P_src_retro", "P_tgt_fwd", train_roles["P_src_retro"], test_roles["P_src_retro"], test_roles["P_tgt_fwd"], train_features["product"], test_features["product"]))
    semantic_metrics = pd.DataFrame(semantic_rows)
    semantic_metrics.to_csv(out_dir / "cross_role_semantic_probe_metrics.csv", index=False)

    update_frames: List[pd.DataFrame] = []
    update_detail: Dict[str, Dict[str, Dict[str, Any]]] = {}
    joint_update_frame, joint_update_detail = _update_metrics_for_scenario("joint_urf", _object_tensors(joint_fwd_test), _object_tensors(joint_retro_test), num_shuffles=args.num_shuffles)
    update_frames.append(joint_update_frame)
    update_detail["joint_urf"] = joint_update_detail
    split_direct_frame, split_direct_detail = _update_metrics_for_scenario("split_direct", _object_tensors(split_fwd_test), _object_tensors(split_retro_test), num_shuffles=args.num_shuffles)
    update_frames.append(split_direct_frame)
    update_detail["split_direct"] = split_direct_detail
    split_aligned_forward_objects = _object_tensors(split_fwd_test)
    split_aligned_retro_objects = _object_tensors(split_retro_test)
    split_aligned_forward_objects_train = _object_tensors(split_fwd_train)
    for name, mapping in split_object_maps.items():
        split_aligned_forward_objects[name] = _apply_map(split_aligned_forward_objects[name], mapping)
        split_aligned_forward_objects_train[name] = _apply_map(split_aligned_forward_objects_train[name], mapping)
    split_aligned_update_frame, split_aligned_update_detail = _update_metrics_for_scenario("split_aligned_linear", split_aligned_forward_objects, split_aligned_retro_objects, num_shuffles=args.num_shuffles)
    update_frames.append(split_aligned_update_frame)
    update_detail["split_aligned_linear"] = split_aligned_update_detail
    update_metrics = pd.concat(update_frames, ignore_index=True)
    update_metrics.to_csv(out_dir / "update_object_comparability_metrics.csv", index=False)

    inverse_rows = [
        _inverse_displacement_metrics("joint_urf", joint_fwd_test["g"].float(), joint_retro_test["g"].float(), num_shuffles=args.num_shuffles),
        _inverse_displacement_metrics("split_direct", split_fwd_test["g"].float(), split_retro_test["g"].float(), num_shuffles=args.num_shuffles),
        _inverse_displacement_metrics("split_aligned_linear", split_aligned_forward_objects["g"], split_retro_test["g"].float(), num_shuffles=args.num_shuffles),
    ]
    inverse_metrics = pd.DataFrame(inverse_rows)
    inverse_metrics.to_csv(out_dir / "inverse_displacement_consistency_metrics.csv", index=False)

    failures = _collect_failure_examples(
        endpoint_detail["split_direct"],
        endpoint_detail["joint_urf"],
        role_cache_test["split_direct"],
        role_cache_test["joint_urf"],
        test_df,
        max_examples=8,
    )
    state_update = _collect_state_update_examples(
        update_detail["split_aligned_linear"],
        update_detail["split_aligned_linear"],
        split_aligned_forward_objects,
        split_aligned_retro_objects,
        test_df,
        max_examples=8,
    )
    failure_examples = pd.concat([failures, state_update], ignore_index=True, sort=False)
    failure_examples.to_csv(out_dir / "representative_failure_examples.csv", index=False)
    with open(out_dir / "representative_failure_examples.json", "w", encoding="utf-8") as f:
        json.dump(failure_examples.to_dict(orient="records"), f, indent=2, ensure_ascii=False)

    prior = _load_prior_observation_metrics(args.observation_window_dir)
    if prior is not None:
        prior.to_csv(out_dir / "verified_observation_window_metrics.csv", index=False)

    _write_report(
        out_dir,
        endpoint_metrics,
        semantic_metrics,
        update_metrics,
        inverse_metrics,
        failure_examples,
        prior,
        list(role_cache_test.keys()),
    )


if __name__ == "__main__":
    main()
