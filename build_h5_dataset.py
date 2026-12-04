#!/usr/bin/env python3
"""
build_h5_dataset.py

Preprocesses USPTO-50k atom-mapped reaction SMILES into a dense,
globally-padded HDF5 dataset for UniRxnFlow.

Physical direction : src = Reactant,  tgt = Product.

Global Index Allocation (0 … N_MAX-1):
  [0,              N_core)                          → core atoms  (R ∩ P, sorted)
  [N_core,         N_core + N_leaving)              → leaving atoms (R \\ P, sorted)
  [N_core+N_leav,  N_core + N_leaving + N_incoming) → incoming atoms (P \\ R, sorted)
  [total_active,   N_MAX)                           → Null Dummies (EMPTY_TOKEN = 0)
"""

import os
import numpy as np
import pandas as pd
import h5py
from rdkit import Chem
from rdkit.Chem import rdchem
from tqdm import tqdm

# ── Hyperparameters ────────────────────────────────────────────────────────────
N_MAX       = 128
EMPTY_TOKEN = 0
CHUNK_SIZE  = 512

BOND_VAL = {
    rdchem.BondType.SINGLE:   1,
    rdchem.BondType.DOUBLE:   2,
    rdchem.BondType.TRIPLE:   3,
    rdchem.BondType.AROMATIC: 1,  # treated as single for delta_B stability; aroma stored separately
}

SPLITS = {
    "train": (
        "data/uspto_50k/uspto50k_train.csv",
        "data/uspto_50k/unirxnflow_50k_train.h5",
    ),
    "val": (
        "data/uspto_50k/uspto50k_val.csv",
        "data/uspto_50k/unirxnflow_50k_val.h5",
    ),
    "test": (
        "data/uspto_50k/uspto50k_test.csv",
        "data/uspto_50k/unirxnflow_50k_test.h5",
    ),
}

USPTO_MIT_SPLITS = {
    "train": (
        "data/uspto_mit/train.txt",
        "data/uspto_mit/unirxnflow_mit_train.h5",
    ),
    "val": (
        "data/uspto_mit/valid.txt",
        "data/uspto_mit/unirxnflow_mit_val.h5",
    ),
    "test": (
        "data/uspto_mit/test.txt",
        "data/uspto_mit/unirxnflow_mit_test.h5",
    ),
}

RXN_COL           = "reactants>reagents>production"
TYPE_COL_OPTIONS  = ["rxn_Class", "class"]   # checked in order


# ── Reaction processing ────────────────────────────────────────────────────────

def _atom_map(mol: Chem.Mol) -> dict:
    """Return {map_num: Atom} for every mapped atom (map_num > 0)."""
    return {
        a.GetAtomMapNum(): a
        for a in mol.GetAtoms()
        if a.GetAtomMapNum() > 0
    }


def _fill_adj(mol: Chem.Mol, adj: np.ndarray, gidx: dict) -> None:
    """
    Populate a symmetric adjacency matrix in-place.
    Only bonds where BOTH endpoints have a global index are written.
    """
    for bond in mol.GetBonds():
        mn1 = bond.GetBeginAtom().GetAtomMapNum()
        mn2 = bond.GetEndAtom().GetAtomMapNum()
        if mn1 not in gidx or mn2 not in gidx:
            continue
        bval = BOND_VAL.get(bond.GetBondType(), 1)
        if bval == 0:
            continue
        i, j = gidx[mn1], gidx[mn2]
        adj[i, j] = bval
        adj[j, i] = bval


def _extract_rxn_smiles_from_line(line: str) -> str | None:
    """
    USPTO-MIT lines are plain text reaction records with no header.
    The first whitespace-delimited field is the reaction SMILES; any trailing
    bond-edit annotation is ignored.
    """
    stripped = line.strip()
    if not stripped:
        return None
    return stripped.split()[0]


def _drop_isolated_reagent_fragments(rxn_smiles: str) -> str | None:
    """
    Remove disconnected reactant-side fragments whose mapped atoms never appear
    in the product. This strips solvent/reagent-only molecules while preserving
    leaving groups that are attached to a productive fragment.
    """
    parts = rxn_smiles.strip().split(">")
    if len(parts) != 3:
        return None

    reactants, reagents, products = parts
    if not reactants or not products:
        return None

    mol_P = Chem.MolFromSmiles(products)
    if mol_P is None:
        return None
    product_maps = set(_atom_map(mol_P))

    kept_fragments = []
    for frag_smiles in reactants.split("."):
        frag_smiles = frag_smiles.strip()
        if not frag_smiles:
            continue
        frag = Chem.MolFromSmiles(frag_smiles)
        if frag is None:
            return None
        frag_maps = set(_atom_map(frag))
        if frag_maps & product_maps:
            kept_fragments.append(frag_smiles)

    if not kept_fragments:
        return None

    return ">".join((".".join(kept_fragments), reagents, products))


def process_uspto_mit_reaction_line(line: str, rxn_type: int = 0):
    """
    Process one USPTO-MIT plain-text line.
    The line contains a reaction SMILES plus optional trailing annotation.
    """
    rxn_smiles = _extract_rxn_smiles_from_line(line)
    if rxn_smiles is None:
        return None

    filtered = _drop_isolated_reagent_fragments(rxn_smiles)
    if filtered is None:
        return None

    return process_reaction(filtered, rxn_type)


def process_reaction(rxn_smiles: str, rxn_type: int):
    """
    Process one atom-mapped reaction string.
    Returns a feature dict, or None if the sample should be dropped.
    """
    parts = rxn_smiles.strip().split(">")
    if len(parts) != 3:
        return None

    mol_R = Chem.MolFromSmiles(parts[0])
    mol_P = Chem.MolFromSmiles(parts[2])
    if mol_R is None or mol_P is None:
        return None

    map_R = _atom_map(mol_R)
    map_P = _atom_map(mol_P)
    if not map_R or not map_P:
        return None

    # ── Categorize atom sets ───────────────────────────────────────────────────
    set_R = set(map_R)
    set_P = set(map_P)

    core_maps     = sorted(set_R & set_P)   # R ∩ P
    leaving_maps  = sorted(set_R - set_P)   # R \ P
    incoming_maps = sorted(set_P - set_R)   # P \ R

    total_active = len(core_maps) + len(leaving_maps) + len(incoming_maps)

    if total_active > N_MAX:
        return None

    # ── Global index: core → leaving → incoming ────────────────────────────────
    all_mapnums = core_maps + leaving_maps + incoming_maps
    gidx = {mn: i for i, mn in enumerate(all_mapnums)}

    # ── Node feature arrays (N_MAX, init = EMPTY_TOKEN = 0) ───────────────────
    src_element = np.zeros(N_MAX, dtype=np.int32)
    src_charge  = np.zeros(N_MAX, dtype=np.int32)
    src_aroma   = np.zeros(N_MAX, dtype=np.int8)

    tgt_element = np.zeros(N_MAX, dtype=np.int32)
    tgt_charge  = np.zeros(N_MAX, dtype=np.int32)
    tgt_aroma   = np.zeros(N_MAX, dtype=np.int8)

    # src (Reactant): core atoms + leaving atoms are present in mol_R
    for mn in core_maps + leaving_maps:
        atom = map_R[mn]
        gi = gidx[mn]
        src_element[gi] = atom.GetAtomicNum()
        src_charge[gi]  = atom.GetFormalCharge()
        src_aroma[gi]   = int(atom.GetIsAromatic())

    # tgt (Product): core atoms + incoming atoms are present in mol_P
    for mn in core_maps + incoming_maps:
        atom = map_P[mn]
        gi = gidx[mn]
        tgt_element[gi] = atom.GetAtomicNum()
        tgt_charge[gi]  = atom.GetFormalCharge()
        tgt_aroma[gi]   = int(atom.GetIsAromatic())

    # ── Adjacency matrices [N_MAX, N_MAX] ─────────────────────────────────────
    src_bond = np.zeros((N_MAX, N_MAX), dtype=np.int8)
    tgt_bond = np.zeros((N_MAX, N_MAX), dtype=np.int8)
    _fill_adj(mol_R, src_bond, gidx)
    _fill_adj(mol_P, tgt_bond, gidx)

    # delta_B = tgt_bond − src_bond; range [−4, 4] → safe for int8
    delta_B = (tgt_bond.astype(np.int16) - src_bond.astype(np.int16)).astype(np.int8)

    return {
        "rxn_smiles":  rxn_smiles,
        "rxn_type":    np.int32(rxn_type),
        "src_element": src_element,
        "src_charge":  src_charge,
        "src_aroma":   src_aroma,
        "src_bond":    src_bond,
        "tgt_element": tgt_element,
        "tgt_charge":  tgt_charge,
        "tgt_aroma":   tgt_aroma,
        "tgt_bond":    tgt_bond,
        "delta_B":     delta_B,
    }


# ── HDF5 helpers ───────────────────────────────────────────────────────────────

# Numeric datasets: (name, dtype, shape-suffix)
# shape-suffix () → 1-D scalar per sample; (N,) → vector; (N,N) → matrix
_NUM_SPECS = [
    ("rxn_type",    "i4",  ()),
    ("src_element", "i4",  (N_MAX,)),
    ("src_charge",  "i4",  (N_MAX,)),
    ("src_aroma",   "i1",  (N_MAX,)),
    ("src_bond",    "i1",  (N_MAX, N_MAX)),
    ("tgt_element", "i4",  (N_MAX,)),
    ("tgt_charge",  "i4",  (N_MAX,)),
    ("tgt_aroma",   "i1",  (N_MAX,)),
    ("tgt_bond",    "i1",  (N_MAX, N_MAX)),
    ("delta_B",     "i1",  (N_MAX, N_MAX)),
]

_GZ = dict(compression="gzip", compression_opts=4)


def _create_datasets(h5f: h5py.File) -> None:
    # Variable-length UTF-8 strings
    h5f.create_dataset(
        "rxn_smiles", shape=(0,), maxshape=(None,),
        dtype=h5py.string_dtype(encoding="utf-8"), **_GZ,
    )
    # Numeric / boolean datasets
    for name, dtype, extra in _NUM_SPECS:
        shape    = (0,) + extra
        maxshape = (None,) + extra
        h5f.create_dataset(name, shape=shape, maxshape=maxshape,
                           dtype=dtype, **_GZ)


def _flush_batch(h5f: h5py.File, batch: list) -> None:
    if not batch:
        return
    n = len(batch)

    # Strings
    ds = h5f["rxn_smiles"]
    old = ds.shape[0]
    ds.resize(old + n, axis=0)
    ds[old: old + n] = [s["rxn_smiles"] for s in batch]

    # Numerics — np.array handles scalars, vectors, and matrices uniformly
    for name, _, _ in _NUM_SPECS:
        ds = h5f[name]
        old = ds.shape[0]
        ds.resize(old + n, axis=0)
        ds[old: old + n] = np.array([s[name] for s in batch])


# ── Per-split processing ───────────────────────────────────────────────────────

def _find_col(df: pd.DataFrame, candidates: list, path: str) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(
        f"Reaction-type column not found in {path}.\n"
        f"  Tried: {candidates}\n"
        f"  Available: {list(df.columns)}"
    )


def process_split(split: str, csv_path: str, h5_path: str):
    df = pd.read_csv(csv_path)

    rxn_col  = RXN_COL if RXN_COL in df.columns else df.columns[2]
    type_col = _find_col(df, TYPE_COL_OPTIONS, csv_path)

    total = saved = dropped = 0
    batch: list = []

    with h5py.File(h5_path, "w") as h5f:
        _create_datasets(h5f)

        for _, row in tqdm(df.iterrows(), total=len(df),
                           desc=f"[{split:>5}]", unit="rxn", dynamic_ncols=True):
            total += 1
            try:
                rxn_type = int(row[type_col])
            except (ValueError, TypeError):
                rxn_type = 0

            result = process_reaction(str(row[rxn_col]), rxn_type)

            if result is None:
                dropped += 1
                continue

            batch.append(result)
            saved += 1

            if len(batch) >= CHUNK_SIZE:
                _flush_batch(h5f, batch)
                batch.clear()

        _flush_batch(h5f, batch)   # flush remainder

    return total, saved, dropped


def process_plaintext_split(split: str, txt_path: str, h5_path: str):
    """
    Process a plain-text split where each line is a reaction record.
    This is the format used by data/uspto_mit/*.txt.
    """
    total = saved = dropped = 0
    batch: list = []

    with open(txt_path, "r", encoding="utf-8") as f_in, h5py.File(h5_path, "w") as h5f:
        _create_datasets(h5f)
        for line in tqdm(f_in, desc=f"[{split:>5}]", unit="rxn", dynamic_ncols=True):
            total += 1
            result = process_uspto_mit_reaction_line(line, rxn_type=0)
            if result is None:
                dropped += 1
                continue

            batch.append(result)
            saved += 1

            if len(batch) >= CHUNK_SIZE:
                _flush_batch(h5f, batch)
                batch.clear()

        _flush_batch(h5f, batch)

    return total, saved, dropped


def build_uspto_mit_splits():
    """
    Build UniRxnFlow H5 files for the plain-text USPTO-MIT splits.
    """
    base = os.path.dirname(os.path.abspath(__file__))
    grand = {"total": 0, "saved": 0, "dropped": 0}

    for split, (txt_rel, h5_rel) in USPTO_MIT_SPLITS.items():
        txt_path = os.path.join(base, txt_rel)
        h5_path = os.path.join(base, h5_rel)
        os.makedirs(os.path.dirname(h5_path), exist_ok=True)

        total, saved, dropped = process_plaintext_split(split, txt_path, h5_path)
        grand["total"] += total
        grand["saved"] += saved
        grand["dropped"] += dropped

        drop_pct = dropped / total * 100 if total else 0
        print(
            f"  [mit/{split:>5}]  Total={total:>6}  "
            f"Saved={saved:>6}  Dropped={dropped:>4} ({drop_pct:.2f}%)"
        )

    print()
    print("=" * 52)
    t, s, d = grand["total"], grand["saved"], grand["dropped"]
    print(f"  MIT TOTAL   : {t:>6}")
    print(f"  SAVED       : {s:>6}  ({s / t * 100:.2f}%)" if t else "  SAVED       :      0")
    print(f"  DROPPED     : {d:>6}  ({d / t * 100:.2f}%)" if t else "  DROPPED     :      0")
    print("=" * 52)


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    base = os.path.dirname(os.path.abspath(__file__))

    grand = {"total": 0, "saved": 0, "dropped": 0}

    for split, (csv_rel, h5_rel) in SPLITS.items():
        csv_path = os.path.join(base, csv_rel)
        h5_path  = os.path.join(base, h5_rel)
        os.makedirs(os.path.dirname(h5_path), exist_ok=True)

        total, saved, dropped = process_split(split, csv_path, h5_path)
        grand["total"]   += total
        grand["saved"]   += saved
        grand["dropped"] += dropped

        drop_pct = dropped / total * 100 if total else 0
        print(
            f"  [{split:>5}]  Total={total:>6}  "
            f"Saved={saved:>6}  Dropped={dropped:>4} ({drop_pct:.2f}%)"
        )

    print()
    print("=" * 52)
    t, s, d = grand["total"], grand["saved"], grand["dropped"]
    print(f"  GRAND TOTAL : {t:>6}")
    print(f"  SAVED       : {s:>6}  ({s / t * 100:.2f}%)")
    print(f"  DROPPED     : {d:>6}  ({d / t * 100:.2f}%)")
    print("=" * 52)


if __name__ == "__main__":
    main()
