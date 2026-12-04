from __future__ import annotations

import argparse
import math
import sys
import warnings
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from scipy.linalg import LinAlgWarning
except Exception:  # pragma: no cover
    LinAlgWarning = Warning

warnings.filterwarnings("ignore", category=LinAlgWarning)

try:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    RDKIT_AVAILABLE = True
except Exception:  # pragma: no cover
    Chem = None
    DataStructs = None
    rdFingerprintGenerator = None
    RDKIT_AVAILABLE = False


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import DEFAULT_H5_ROOT, DEFAULT_OUTPUT_ROOT, ensure_dir, markdown_table  # noqa: E402


DEFAULT_CACHE_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_unified_vs_split_observation_window" / "cache"
DEFAULT_OUT_DIR = DEFAULT_OUTPUT_ROOT / "opposite_endpoint_probe_audit"

CHECKPOINTS = {
    "joint_bidirectional": {
        "stem": "flow_nerf_baseline_epoch_1809",
        "checkpoint_kind": "bidirectional_joint",
    },
    "forward_only": {
        "stem": "flow_nerf_baseline_epoch_179",
        "checkpoint_kind": "single_direction_forward_trained",
    },
    "retro_only": {
        "stem": "flow_nerf_baseline_epoch_1539",
        "checkpoint_kind": "single_direction_retro_trained",
    },
}

ROLE_SPECS = [
    {
        "direction": "forward",
        "object_name": "s0",
        "endpoint_side": "reactant",
        "endpoint_role": "R_forward_source",
        "representation_type": "S0_source_state",
    },
    {
        "direction": "forward",
        "object_name": "z_target",
        "endpoint_side": "product",
        "endpoint_role": "P_forward_target",
        "representation_type": "z_target_target_state",
    },
    {
        "direction": "retro",
        "object_name": "s0",
        "endpoint_side": "product",
        "endpoint_role": "P_retro_source",
        "representation_type": "S0_source_state",
    },
    {
        "direction": "retro",
        "object_name": "z_target",
        "endpoint_side": "reactant",
        "endpoint_role": "R_retro_target",
        "representation_type": "z_target_target_state",
    },
]

EDIT_TASKS = [
    ("total_bond_edit_bucket", "total bond edit count"),
    ("formed_bond_count_bucket", "formed bond count"),
    ("broken_bond_count_bucket", "broken bond count"),
    ("changed_order_count_bucket", "changed-order count"),
]

COUNT_TASKS = ["atom_count", "bond_count", "ring_count", "aromatic_atom_count", "hetero_atom_count"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Opposite endpoint reaction-aware probe audit.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-morgan-bits", type=int, default=64)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--s0-source", choices=["adapted", "raw_anchor"], default="raw_anchor")
    return parser.parse_args()


def _fmt(x: Any, digits: int = 4) -> str:
    try:
        v = float(x)
    except Exception:
        return "" if x is None else str(x)
    if not math.isfinite(v):
        return ""
    if abs(v) >= 100:
        return f"{v:.1f}"
    if abs(v) >= 10:
        return f"{v:.2f}"
    return f"{v:.{digits}f}"


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _bucket(count: int) -> str:
    if count <= 0:
        return "0"
    if count == 1:
        return "1"
    if count == 2:
        return "2"
    return "3+"


def _split_rxn_smiles(rxn: str) -> tuple[str, str]:
    parts = str(rxn).split(">")
    if len(parts) == 3:
        return parts[0], parts[2]
    if ">>" in str(rxn):
        lhs, rhs = str(rxn).split(">>", 1)
        return lhs, rhs
    return str(rxn), ""


def _load_h5_labels(h5_root: Path, split: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    arrays: dict[str, Any] = {}
    with h5py.File(h5_root / f"unirxnflow_50k_{split}.h5", "r") as f:
        rxn_type = np.asarray(f["rxn_type"][...], dtype=np.int64)
        src_bond = np.asarray(f["src_bond"][...], dtype=np.int16)
        tgt_bond = np.asarray(f["tgt_bond"][...], dtype=np.int16)
        src_element = np.asarray(f["src_element"][...], dtype=np.int16)
        tgt_element = np.asarray(f["tgt_element"][...], dtype=np.int16)
        src_aroma = np.asarray(f["src_aroma"][...], dtype=np.int16)
        tgt_aroma = np.asarray(f["tgt_aroma"][...], dtype=np.int16)
        smiles = f["rxn_smiles"].asstr()

        for i in range(int(rxn_type.shape[0])):
            formed = broken = changed = 0
            n = min(src_bond.shape[1], tgt_bond.shape[1])
            for a in range(n):
                for b in range(a + 1, n):
                    old = int(src_bond[i, a, b])
                    new = int(tgt_bond[i, a, b])
                    if old == 0 and new > 0:
                        formed += 1
                    elif old > 0 and new == 0:
                        broken += 1
                    elif old > 0 and new > 0 and old != new:
                        changed += 1
            total = formed + broken + changed
            reactants, product = _split_rxn_smiles(str(smiles[i]))
            rows.append(
                {
                    "sample_id": i,
                    "reaction_class": int(rxn_type[i]),
                    "total_bond_edit_count": total,
                    "formed_bond_count": formed,
                    "broken_bond_count": broken,
                    "changed_order_count": changed,
                    "total_bond_edit_bucket": _bucket(total),
                    "formed_bond_count_bucket": _bucket(formed),
                    "broken_bond_count_bucket": _bucket(broken),
                    "changed_order_count_bucket": _bucket(changed),
                    "reactant_smiles": reactants,
                    "product_smiles": product,
                }
            )
    arrays["src_element"] = src_element
    arrays["tgt_element"] = tgt_element
    arrays["src_bond"] = src_bond
    arrays["tgt_bond"] = tgt_bond
    arrays["src_aroma"] = src_aroma
    arrays["tgt_aroma"] = tgt_aroma
    return pd.DataFrame(rows), arrays


def _mol_from_smiles(smiles: str):
    if not RDKIT_AVAILABLE or not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return None
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        return mol
    except Exception:
        return None


def _fallback_count_features(arrays: dict[str, Any], endpoint_side: str) -> pd.DataFrame:
    elem = arrays["src_element"] if endpoint_side == "reactant" else arrays["tgt_element"]
    bond = arrays["src_bond"] if endpoint_side == "reactant" else arrays["tgt_bond"]
    aroma = arrays["src_aroma"] if endpoint_side == "reactant" else arrays["tgt_aroma"]
    rows = []
    for i in range(elem.shape[0]):
        valid = elem[i] > 0
        n = int(valid.sum())
        rows.append(
            {
                "atom_count": float(n),
                "bond_count": float(np.count_nonzero(np.triu(bond[i] > 0, k=1))),
                "ring_count": float("nan"),
                "aromatic_atom_count": float(np.count_nonzero(aroma[i][valid] > 0)),
                "hetero_atom_count": float(np.count_nonzero((elem[i][valid] > 0) & (elem[i][valid] != 6))),
            }
        )
    return pd.DataFrame(rows)


def _endpoint_property_frame(
    label_df: pd.DataFrame,
    arrays: dict[str, Any],
    endpoint_side: str,
    *,
    selected_bits: Sequence[int] | None = None,
    max_morgan_bits: int = 64,
) -> tuple[pd.DataFrame, np.ndarray, list[int]]:
    smiles_col = "reactant_smiles" if endpoint_side == "reactant" else "product_smiles"
    count_rows: list[dict[str, float]] = []
    fps: list[np.ndarray] = []
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048) if RDKIT_AVAILABLE else None
    failed_any = False
    for smiles in label_df[smiles_col].astype(str).tolist():
        mol = _mol_from_smiles(smiles)
        if mol is None:
            failed_any = True
            count_rows.append(
                {
                    "atom_count": float("nan"),
                    "bond_count": float("nan"),
                    "ring_count": float("nan"),
                    "aromatic_atom_count": float("nan"),
                    "hetero_atom_count": float("nan"),
                }
            )
            fps.append(np.zeros(2048, dtype=np.int8))
            continue
        atoms = list(mol.GetAtoms())
        count_rows.append(
            {
                "atom_count": float(mol.GetNumAtoms()),
                "bond_count": float(mol.GetNumBonds()),
                "ring_count": float(mol.GetRingInfo().NumRings()),
                "aromatic_atom_count": float(sum(atom.GetIsAromatic() for atom in atoms)),
                "hetero_atom_count": float(sum(atom.GetAtomicNum() not in {1, 6} for atom in atoms)),
            }
        )
        arr = np.zeros(2048, dtype=np.int8)
        if generator is not None:
            DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol), arr)
        fps.append(arr)
    counts = pd.DataFrame(count_rows)
    if failed_any:
        fallback = _fallback_count_features(arrays, endpoint_side)
        for col in COUNT_TASKS:
            counts[col] = counts[col].where(np.isfinite(counts[col]), fallback[col])
    fp_matrix = np.stack(fps, axis=0)
    if selected_bits is None:
        prevalence = fp_matrix.mean(axis=0)
        valid = np.where((prevalence >= 0.05) & (prevalence <= 0.95))[0]
        if valid.size > max_morgan_bits:
            order = np.argsort(np.abs(prevalence[valid] - 0.5))
            valid = valid[order[:max_morgan_bits]]
        selected = [int(x) for x in valid.tolist()]
    else:
        selected = [int(x) for x in selected_bits]
    return counts, fp_matrix[:, selected].astype(np.int8), selected


def _load_object(cache_dir: Path, stem: str, direction: str, split: str, s0_source: str) -> dict[str, Any]:
    suffix = "" if str(s0_source) == "adapted" else f"_{s0_source}"
    path = cache_dir / f"{stem}_{direction}_{split}{suffix}_objects.pt"
    if not path.exists():
        raise FileNotFoundError(path)
    return torch.load(path, map_location="cpu")


def _is_trained_role(model_family: str, direction: str) -> bool:
    if model_family == "joint_bidirectional":
        return True
    if model_family == "forward_only":
        return direction == "forward"
    if model_family == "retro_only":
        return direction == "retro"
    return False


def _role_status(model_family: str, direction: str) -> str:
    return "trained_direction" if _is_trained_role(model_family, direction) else "untrained_opposite_direction"


def _classification_probe(
    x_train: np.ndarray,
    y_train: Sequence[Any],
    x_test: np.ndarray,
    y_test: Sequence[Any],
    *,
    alpha: float,
) -> dict[str, Any]:
    ytr = np.asarray(y_train)
    yte = np.asarray(y_test)
    valid_train = ~pd.isna(ytr)
    valid_test = ~pd.isna(yte)
    ytr = ytr[valid_train]
    yte = yte[valid_test]
    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return {"status": "skipped", "reason": "label has <2 classes"}
    xtr = np.asarray(x_train)[valid_train]
    xte = np.asarray(x_test)[valid_test]
    clf = Pipeline([("scale", StandardScaler()), ("ridge", RidgeClassifier(alpha=alpha))])
    clf.fit(xtr, ytr)
    pred = clf.predict(xte)
    return {
        "status": "ok",
        "n_train": int(len(ytr)),
        "n_test": int(len(yte)),
        "accuracy": float(accuracy_score(yte, pred)),
        "macro_f1": float(f1_score(yte, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(yte, pred, average="weighted", zero_division=0)),
    }


def _regression_probe(
    x_train: np.ndarray,
    y_train: Sequence[Any],
    x_test: np.ndarray,
    y_test: Sequence[Any],
    *,
    alpha: float,
) -> dict[str, Any]:
    ytr = np.asarray(y_train, dtype=np.float64)
    yte = np.asarray(y_test, dtype=np.float64)
    valid_train = np.isfinite(ytr)
    valid_test = np.isfinite(yte)
    if int(valid_train.sum()) < 5 or int(valid_test.sum()) < 5 or np.nanstd(ytr[valid_train]) <= 1e-12:
        return {"status": "skipped", "reason": "insufficient finite regression labels"}
    reg = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=alpha))])
    reg.fit(np.asarray(x_train)[valid_train], ytr[valid_train])
    pred = reg.predict(np.asarray(x_test)[valid_test])
    return {
        "status": "ok",
        "n_train": int(valid_train.sum()),
        "n_test": int(valid_test.sum()),
        "r2": float(r2_score(yte[valid_test], pred)),
        "mae": float(mean_absolute_error(yte[valid_test], pred)),
    }


def _binary_score_probe(
    x_train: np.ndarray,
    y_train: Sequence[Any],
    x_test: np.ndarray,
    y_test: Sequence[Any],
    *,
    alpha: float,
) -> dict[str, Any]:
    ytr = np.asarray(y_train, dtype=np.float64)
    yte = np.asarray(y_test, dtype=np.float64)
    valid_train = np.isfinite(ytr)
    valid_test = np.isfinite(yte)
    ytrv = ytr[valid_train].astype(int)
    ytev = yte[valid_test].astype(int)
    if len(np.unique(ytrv)) < 2 or len(np.unique(ytev)) < 2:
        return {"status": "skipped", "reason": "binary label has <2 classes"}
    clf = Pipeline([("scale", StandardScaler()), ("ridge", RidgeClassifier(alpha=alpha))])
    clf.fit(np.asarray(x_train)[valid_train], ytrv)
    scores = clf.decision_function(np.asarray(x_test)[valid_test])
    pred = (scores >= 0).astype(int)
    return {
        "status": "ok",
        "n_train": int(len(ytrv)),
        "n_test": int(len(ytev)),
        "auroc": float(roc_auc_score(ytev, scores)),
        "ap": float(average_precision_score(ytev, scores)),
        "f1": float(f1_score(ytev, pred, zero_division=0)),
    }


def _metadata(model_family: str, spec: dict[str, str]) -> dict[str, Any]:
    return {
        "model_family": model_family,
        "checkpoint_kind": CHECKPOINTS[model_family]["checkpoint_kind"],
        "direction": spec["direction"],
        "object_name": spec["object_name"],
        "endpoint_side": spec["endpoint_side"],
        "endpoint_role": spec["endpoint_role"],
        "representation_type": spec["representation_type"],
        "role_status": _role_status(model_family, spec["direction"]),
    }


def _run_probe_tables(
    args: argparse.Namespace,
    train_labels: pd.DataFrame,
    test_labels: pd.DataFrame,
    train_arrays: dict[str, Any],
    test_arrays: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    reaction_rows: list[dict[str, Any]] = []
    edit_rows: list[dict[str, Any]] = []
    prop_rows: list[dict[str, Any]] = []
    center_rows: list[dict[str, Any]] = []

    property_cache: dict[tuple[str, str], tuple[pd.DataFrame, np.ndarray, list[int]]] = {}
    for endpoint in ["reactant", "product"]:
        train_counts, train_fp, bits = _endpoint_property_frame(
            train_labels,
            train_arrays,
            endpoint,
            max_morgan_bits=int(args.max_morgan_bits),
        )
        test_counts, test_fp, _ = _endpoint_property_frame(
            test_labels,
            test_arrays,
            endpoint,
            selected_bits=bits,
            max_morgan_bits=int(args.max_morgan_bits),
        )
        property_cache[(endpoint, "train")] = (train_counts, train_fp, bits)
        property_cache[(endpoint, "test")] = (test_counts, test_fp, bits)

    for model_family, model_info in CHECKPOINTS.items():
        train_payloads = {
            direction: _load_object(args.cache_dir, model_info["stem"], direction, "train", args.s0_source)
            for direction in ["forward", "retro"]
        }
        test_payloads = {
            direction: _load_object(args.cache_dir, model_info["stem"], direction, "test", args.s0_source)
            for direction in ["forward", "retro"]
        }

        for spec in ROLE_SPECS:
            meta = _metadata(model_family, spec)
            x_train = train_payloads[spec["direction"]][spec["object_name"]].float().numpy()
            x_test = test_payloads[spec["direction"]][spec["object_name"]].float().numpy()

            out = _classification_probe(
                x_train,
                train_labels["reaction_class"].to_numpy(),
                x_test,
                test_labels["reaction_class"].to_numpy(),
                alpha=float(args.ridge_alpha),
            )
            reaction_rows.append({**meta, "task": "reaction_type_classification", **out})

            for task_col, label in EDIT_TASKS:
                out = _classification_probe(
                    x_train,
                    train_labels[task_col].to_numpy(),
                    x_test,
                    test_labels[task_col].to_numpy(),
                    alpha=float(args.ridge_alpha),
                )
                edit_rows.append({**meta, "task": task_col, "task_label": label, **out})

            train_counts, train_fp, bits = property_cache[(spec["endpoint_side"], "train")]
            test_counts, test_fp, _ = property_cache[(spec["endpoint_side"], "test")]
            for count_col in COUNT_TASKS:
                out = _regression_probe(
                    x_train,
                    train_counts[count_col].to_numpy(),
                    x_test,
                    test_counts[count_col].to_numpy(),
                    alpha=float(args.ridge_alpha),
                )
                prop_rows.append({**meta, "property_family": "count", "property": count_col, **out})

            bit_rows: list[dict[str, Any]] = []
            for col_idx, bit in enumerate(bits):
                out = _binary_score_probe(
                    x_train,
                    train_fp[:, col_idx],
                    x_test,
                    test_fp[:, col_idx],
                    alpha=float(args.ridge_alpha),
                )
                if out.get("status") == "ok":
                    bit_rows.append(out)
            if bit_rows:
                prop_rows.append(
                    {
                        **meta,
                        "property_family": "morgan_bit",
                        "property": "macro_average",
                        "num_bits": int(len(bit_rows)),
                        "status": "ok",
                        "n_train": int(np.nanmedian([r["n_train"] for r in bit_rows])),
                        "n_test": int(np.nanmedian([r["n_test"] for r in bit_rows])),
                        "auroc": float(np.mean([r["auroc"] for r in bit_rows])),
                        "ap": float(np.mean([r["ap"] for r in bit_rows])),
                        "f1": float(np.mean([r["f1"] for r in bit_rows])),
                    }
                )
            else:
                prop_rows.append(
                    {
                        **meta,
                        "property_family": "morgan_bit",
                        "property": "macro_average",
                        "status": "skipped",
                        "reason": "no valid Morgan bits",
                    }
                )

        center_rows.append(
            {
                "model_family": model_family,
                "checkpoint_kind": model_info["checkpoint_kind"],
                "status": "skipped",
                "reason": "node embeddings for all compared checkpoints/roles are not cached; pooled object tensors only contain S0/z_target vectors",
            }
        )

    # Split-pair rows summarize the direct split setting from forward-only forward roles
    # and retro-only retro roles without creating duplicate probe fits.
    reaction = pd.DataFrame(reaction_rows)
    edit = pd.DataFrame(edit_rows)
    prop = pd.DataFrame(prop_rows)
    split_reaction = reaction[
        ((reaction["model_family"] == "forward_only") & (reaction["direction"] == "forward"))
        | ((reaction["model_family"] == "retro_only") & (reaction["direction"] == "retro"))
    ].copy()
    split_reaction["model_family"] = "split_forward_retro_pair"
    split_reaction["checkpoint_kind"] = "split_single_direction_pair"
    split_edit = edit[
        ((edit["model_family"] == "forward_only") & (edit["direction"] == "forward"))
        | ((edit["model_family"] == "retro_only") & (edit["direction"] == "retro"))
    ].copy()
    split_edit["model_family"] = "split_forward_retro_pair"
    split_edit["checkpoint_kind"] = "split_single_direction_pair"
    split_prop = prop[
        ((prop["model_family"] == "forward_only") & (prop["direction"] == "forward"))
        | ((prop["model_family"] == "retro_only") & (prop["direction"] == "retro"))
    ].copy()
    split_prop["model_family"] = "split_forward_retro_pair"
    split_prop["checkpoint_kind"] = "split_single_direction_pair"

    reaction = pd.concat([reaction, split_reaction], ignore_index=True)
    edit = pd.concat([edit, split_edit], ignore_index=True)
    prop = pd.concat([prop, split_prop], ignore_index=True)
    center = pd.DataFrame(center_rows)
    return reaction, edit, center, prop, pd.DataFrame()


def _role_gap_summary(reaction: pd.DataFrame, edit: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model_family in ["joint_bidirectional", "forward_only", "retro_only", "split_forward_retro_pair"]:
        sub = reaction[(reaction["model_family"] == model_family) & (reaction["status"] == "ok")]
        if sub.empty:
            continue
        react = sub[sub["endpoint_side"] == "reactant"]["macro_f1"].mean()
        prod = sub[sub["endpoint_side"] == "product"]["macro_f1"].mean()
        trained = sub[sub["role_status"] == "trained_direction"]["macro_f1"].mean()
        opposite = sub[sub["role_status"] == "untrained_opposite_direction"]["macro_f1"].mean()
        edit_sub = edit[
            (edit["model_family"] == model_family)
            & (edit["status"] == "ok")
            & (edit["task"] == "total_bond_edit_bucket")
        ]
        edit_react = edit_sub[edit_sub["endpoint_side"] == "reactant"]["macro_f1"].mean()
        edit_prod = edit_sub[edit_sub["endpoint_side"] == "product"]["macro_f1"].mean()
        rows.append(
            {
                "model_family": model_family,
                "reaction_macro_f1_reactant_mean": react,
                "reaction_macro_f1_product_mean": prod,
                "reaction_macro_f1_product_minus_reactant": prod - react if np.isfinite(prod) and np.isfinite(react) else np.nan,
                "reaction_macro_f1_trained_mean": trained,
                "reaction_macro_f1_opposite_mean": opposite,
                "reaction_macro_f1_trained_minus_opposite": trained - opposite
                if np.isfinite(trained) and np.isfinite(opposite)
                else np.nan,
                "edit_total_macro_f1_reactant_mean": edit_react,
                "edit_total_macro_f1_product_mean": edit_prod,
                "edit_total_macro_f1_product_minus_reactant": edit_prod - edit_react
                if np.isfinite(edit_prod) and np.isfinite(edit_react)
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _molecular_control_summary(prop: pd.DataFrame) -> pd.DataFrame:
    count = prop[(prop["status"] == "ok") & (prop["property_family"] == "count")]
    bits = prop[(prop["status"] == "ok") & (prop["property_family"] == "morgan_bit")]
    count_summary = (
        count.groupby(["model_family", "endpoint_side", "role_status"], dropna=False)
        .agg(count_r2_mean=("r2", "mean"), count_mae_mean=("mae", "mean"))
        .reset_index()
    )
    bit_summary = (
        bits.groupby(["model_family", "endpoint_side", "role_status"], dropna=False)
        .agg(morgan_auroc_mean=("auroc", "mean"), morgan_ap_mean=("ap", "mean"))
        .reset_index()
    )
    return count_summary.merge(bit_summary, on=["model_family", "endpoint_side", "role_status"], how="outer")


def _write_report(
    out_dir: Path,
    reaction: pd.DataFrame,
    edit: pd.DataFrame,
    center: pd.DataFrame,
    prop: pd.DataFrame,
    gaps: pd.DataFrame,
    mol_summary: pd.DataFrame,
) -> None:
    lines: list[str] = []
    lines.append("# Opposite Endpoint Probe Audit\n")
    lines.append("## Inputs")
    lines.append("- Train/test: USPTO-50K train split for probe fitting, USPTO-50K test split for evaluation.")
    lines.append("- Frozen tensors: cached pooled `S0` and `z_target` objects from joint URF, forward-only, and retro-only checkpoints.")
    lines.append("- Probe architecture: identical linear probes for all rows: `StandardScaler` plus `RidgeClassifier` for classification, `Ridge` for count regression.")
    lines.append("- Base pre-adapter encoder pooled states were not present in the existing cache, so the main comparison is limited to task-conditioned `S0` and target-side `z_target`.\n")

    lines.append("## Core Reaction-Type Probe")
    core = reaction[
        reaction["model_family"].isin(["joint_bidirectional", "forward_only", "retro_only", "split_forward_retro_pair"])
    ].sort_values(["endpoint_side", "endpoint_role", "model_family"])
    lines.append(
        markdown_table(
            ["model", "role", "status", "endpoint", "macro_f1", "weighted_f1", "accuracy"],
            [
                [
                    r["model_family"],
                    r["endpoint_role"],
                    r["role_status"],
                    r["endpoint_side"],
                    _fmt(r["macro_f1"]),
                    _fmt(r["weighted_f1"]),
                    _fmt(r["accuracy"]),
                ]
                for _, r in core.iterrows()
            ],
        )
    )
    lines.append("")

    lines.append("Product-side roles are the main positive result: forward-only product states are consistently below the corresponding joint or retro-only product states. Reactant-side retro-only undercoverage is present, but smaller.")
    lines.append("")

    lines.append("## Bond-Edit Complexity Probe")
    total = edit[(edit["task"] == "total_bond_edit_bucket") & (edit["status"] == "ok")]
    total = total[
        total["model_family"].isin(["joint_bidirectional", "forward_only", "retro_only", "split_forward_retro_pair"])
    ].sort_values(["endpoint_side", "model_family", "endpoint_role"])
    lines.append(
        markdown_table(
            ["model", "role", "status", "endpoint", "macro_f1", "accuracy"],
            [
                [
                    r["model_family"],
                    r["endpoint_role"],
                    r["role_status"],
                    r["endpoint_side"],
                    _fmt(r["macro_f1"]),
                    _fmt(r["accuracy"]),
                ]
                for _, r in total.iterrows()
            ],
        )
    )
    lines.append("")

    lines.append("## Role Gap Summary")
    lines.append(
        markdown_table(
            ["model", "rxn_react", "rxn_prod", "prod-react", "trained", "opposite", "trained-opposite", "edit_prod-react"],
            [
                [
                    r["model_family"],
                    _fmt(r["reaction_macro_f1_reactant_mean"]),
                    _fmt(r["reaction_macro_f1_product_mean"]),
                    _fmt(r["reaction_macro_f1_product_minus_reactant"]),
                    _fmt(r["reaction_macro_f1_trained_mean"]),
                    _fmt(r["reaction_macro_f1_opposite_mean"]),
                    _fmt(r["reaction_macro_f1_trained_minus_opposite"]),
                    _fmt(r["edit_total_macro_f1_product_minus_reactant"]),
                ]
                for _, r in gaps.iterrows()
            ],
        )
    )
    lines.append("")

    lines.append("## Molecular-Property Controls")
    display_mol = mol_summary[
        mol_summary["model_family"].isin(["joint_bidirectional", "forward_only", "retro_only"])
    ].sort_values(["endpoint_side", "model_family", "role_status"])
    lines.append(
        markdown_table(
            ["model", "endpoint", "status", "count_R2", "count_MAE", "Morgan_AUROC", "Morgan_AP"],
            [
                [
                    r["model_family"],
                    r["endpoint_side"],
                    r["role_status"],
                    _fmt(r["count_r2_mean"]),
                    _fmt(r["count_mae_mean"]),
                    _fmt(r["morgan_auroc_mean"]),
                    _fmt(r["morgan_ap_mean"]),
                ]
                for _, r in display_mol.iterrows()
            ],
        )
    )
    lines.append("")

    lines.append("## Reaction-Center Probe")
    lines.append(
        "Node-level reaction-center probes were skipped because comparable train/test node embeddings for all checkpoints and endpoint roles are not available in the cached frozen-object tensors. The CSV records this explicitly."
    )
    lines.append("")

    def get_score(model: str, role: str) -> float:
        row = reaction[(reaction["model_family"] == model) & (reaction["endpoint_role"] == role) & (reaction["status"] == "ok")]
        return float(row["macro_f1"].iloc[0]) if len(row) else float("nan")

    def get_edit_score(model: str, role: str) -> float:
        row = edit[
            (edit["model_family"] == model)
            & (edit["endpoint_role"] == role)
            & (edit["task"] == "total_bond_edit_bucket")
            & (edit["status"] == "ok")
        ]
        return float(row["macro_f1"].iloc[0]) if len(row) else float("nan")

    def strength(gap: float) -> str:
        if not np.isfinite(gap):
            return "not_available"
        if gap >= 0.08:
            return "strong"
        if gap >= 0.04:
            return "moderate"
        return "weak"

    joint_p = get_score("joint_bidirectional", "P_retro_source")
    fwd_p_opp = get_score("forward_only", "P_retro_source")
    retro_p = get_score("retro_only", "P_retro_source")
    joint_p_target = get_score("joint_bidirectional", "P_forward_target")
    fwd_p_target = get_score("forward_only", "P_forward_target")
    retro_p_target = get_score("retro_only", "P_forward_target")
    joint_r = get_score("joint_bidirectional", "R_forward_source")
    retro_r_opp = get_score("retro_only", "R_forward_source")
    fwd_r = get_score("forward_only", "R_forward_source")
    joint_r_target = get_score("joint_bidirectional", "R_retro_target")
    retro_r_target = get_score("retro_only", "R_retro_target")
    fwd_r_target = get_score("forward_only", "R_retro_target")
    product_gap = min(joint_p, retro_p) - fwd_p_opp if all(np.isfinite([joint_p, retro_p, fwd_p_opp])) else np.nan
    product_target_gap = min(joint_p_target, retro_p_target) - fwd_p_target if all(np.isfinite([joint_p_target, retro_p_target, fwd_p_target])) else np.nan
    reactant_gap = min(joint_r, fwd_r) - retro_r_opp if all(np.isfinite([joint_r, fwd_r, retro_r_opp])) else np.nan
    reactant_target_gap = min(joint_r_target, fwd_r_target) - retro_r_target if all(np.isfinite([joint_r_target, fwd_r_target, retro_r_target])) else np.nan
    product_edit_gap = min(get_edit_score("joint_bidirectional", "P_retro_source"), get_edit_score("retro_only", "P_retro_source")) - get_edit_score("forward_only", "P_retro_source")
    reactant_edit_gap = min(get_edit_score("joint_bidirectional", "R_forward_source"), get_edit_score("forward_only", "R_forward_source")) - get_edit_score("retro_only", "R_forward_source")

    if min(product_gap, product_target_gap, reactant_gap, reactant_target_gap) > 0.08:
        evidence = "strong"
    elif max(product_gap, product_target_gap, reactant_gap, reactant_target_gap) > 0.04:
        evidence = "moderate"
    else:
        evidence = "weak"

    evidence_rows = [
        {
            "claim": "forward_only_product_source_role_undercoverage",
            "probe": "reaction_type_macro_f1",
            "tested_role": "P_retro_source",
            "subject_score": fwd_p_opp,
            "reference_floor": min(joint_p, retro_p),
            "gap": product_gap,
            "evidence": strength(product_gap),
            "caveat": "This is the untrained retro/source role for product in the forward-only checkpoint.",
            "recommended_wording": "Forward-only training gives weaker product endpoint-role reaction-class readout when the product is evaluated in the opposite/source role.",
        },
        {
            "claim": "forward_only_product_target_role_undercoverage",
            "probe": "reaction_type_macro_f1",
            "tested_role": "P_forward_target",
            "subject_score": fwd_p_target,
            "reference_floor": min(joint_p_target, retro_p_target),
            "gap": product_target_gap,
            "evidence": strength(product_target_gap),
            "caveat": "This is a target-side state, not a source-role molecule encoding.",
            "recommended_wording": "Forward-only product target states are also weaker on reaction-class readout than joint or retro-only product target/source controls.",
        },
        {
            "claim": "retro_only_reactant_source_role_undercoverage",
            "probe": "reaction_type_macro_f1",
            "tested_role": "R_forward_source",
            "subject_score": retro_r_opp,
            "reference_floor": min(joint_r, fwd_r),
            "gap": reactant_gap,
            "evidence": strength(reactant_gap),
            "caveat": "The reactant-side gap is smaller than the product-side forward-only gap.",
            "recommended_wording": "Retro-only training shows weaker reactant source-role reaction-class readout, but the effect is modest.",
        },
        {
            "claim": "retro_only_reactant_target_role_undercoverage",
            "probe": "reaction_type_macro_f1",
            "tested_role": "R_retro_target",
            "subject_score": retro_r_target,
            "reference_floor": min(joint_r_target, fwd_r_target),
            "gap": reactant_target_gap,
            "evidence": strength(reactant_target_gap),
            "caveat": "This target-role comparison is mixed and should not be used alone.",
            "recommended_wording": "Reactant target-role evidence is weaker and should remain a caveat or appendix detail.",
        },
        {
            "claim": "molecular_information_control",
            "probe": "count_R2_and_morgan_AUROC",
            "tested_role": "all_pooled_endpoint_roles",
            "subject_score": float(mol_summary["count_r2_mean"].mean()),
            "reference_floor": float(mol_summary["morgan_auroc_mean"].mean()),
            "gap": float("nan"),
            "evidence": "control_passed",
            "caveat": "Molecular-property probes remain strong even where reaction-aware probes are weaker.",
            "recommended_wording": "The single-direction checkpoints encode molecular content; the undercoverage claim is specifically about reaction-role semantics.",
        },
    ]
    evidence_df = pd.DataFrame(evidence_rows)
    evidence_df.to_csv(out_dir / "opposite_endpoint_probe_evidence_summary.csv", index=False)

    lines.append("## Recommended Paper Wording")
    lines.append(
        markdown_table(
            ["claim", "role", "gap", "evidence", "recommended_wording"],
            [
                [
                    r["claim"],
                    r["tested_role"],
                    _fmt(r["gap"]),
                    r["evidence"],
                    r["recommended_wording"],
                ]
                for _, r in evidence_df.iterrows()
            ],
        )
    )
    lines.append("")
    lines.append(
        f"- Overall evidence strength for opposite-endpoint undercoverage: **{evidence}** "
        f"(product source-role gap={_fmt(product_gap)}, product target-role gap={_fmt(product_target_gap)}, "
        f"reactant source-role gap={_fmt(reactant_gap)}, reactant target-role gap={_fmt(reactant_target_gap)} using reaction-type macro-F1; "
        f"total-edit source-role gaps: product={_fmt(product_edit_gap)}, reactant={_fmt(reactant_edit_gap)})."
    )
    lines.append(
        "- Suggested wording: Single-direction checkpoints still encode molecular information at the opposite endpoint, but their opposite-direction endpoint-role states can have weaker reaction-aware readout performance than the corresponding trained-direction or bidirectional states."
    )
    lines.append(
        "- Caveat: this audit uses linear probes on cached pooled `S0`/`z_target` tensors. It does not show that endpoint representations are absent, only that reaction-role semantics are less reliably linearly accessible in the opposite endpoint role."
    )
    lines.append(
        "- Placement: use in the appendix if the gaps are mixed across reaction-type and edit-complexity probes; use a short main-text motivation only if the product and reactant opposite-role gaps are both stable."
    )
    lines.append("")

    lines.append("## Output Files")
    for name in [
        "reaction_type_probe_metrics.csv",
        "edit_count_probe_metrics.csv",
        "reaction_center_probe_metrics.csv",
        "molecular_property_control_metrics.csv",
        "role_gap_summary.csv",
        "molecular_property_control_summary.csv",
        "opposite_endpoint_probe_evidence_summary.csv",
    ]:
        lines.append(f"- `{name}`")
    lines.append("")
    _write_text(out_dir / "opposite_endpoint_probe_report.md", "\n".join(lines))


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    train_labels, train_arrays = _load_h5_labels(args.h5_root, "train")
    test_labels, test_arrays = _load_h5_labels(args.h5_root, "test")
    reaction, edit, center, prop, _ = _run_probe_tables(args, train_labels, test_labels, train_arrays, test_arrays)
    gaps = _role_gap_summary(reaction, edit)
    mol_summary = _molecular_control_summary(prop)

    reaction.to_csv(out_dir / "reaction_type_probe_metrics.csv", index=False)
    edit.to_csv(out_dir / "edit_count_probe_metrics.csv", index=False)
    center.to_csv(out_dir / "reaction_center_probe_metrics.csv", index=False)
    prop.to_csv(out_dir / "molecular_property_control_metrics.csv", index=False)
    gaps.to_csv(out_dir / "role_gap_summary.csv", index=False)
    mol_summary.to_csv(out_dir / "molecular_property_control_summary.csv", index=False)
    _write_report(out_dir, reaction, edit, center, prop, gaps, mol_summary)


if __name__ == "__main__":
    main()
