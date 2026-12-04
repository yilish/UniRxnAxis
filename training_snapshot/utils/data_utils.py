import random
import math
import os
import shutil
import hashlib
from typing import Dict, Any, Tuple, Optional
import pickle

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset, Sampler
from torch.utils.data.distributed import DistributedSampler
import h5py
from data.dataset_h5 import UniRxnFlowH5Dataset

def _dist_info():
    if dist.is_available() and dist.is_initialized():
        return True, dist.get_rank(), dist.get_world_size()
    return False, 0, 1


def _local_h5_cache_dir(cfg: Dict[str, Any]) -> str:
    cache_dir = str(cfg["data"].get("h5_local_cache_dir", "") or "").strip()
    if cache_dir:
        return cache_dir
    tmp_root = os.environ.get("TMPDIR") or os.environ.get("SLURM_TMPDIR") or "/tmp"
    return os.path.join(tmp_root, "unirxnflow_h5_cache")


def _local_h5_cache_path(src_path: str, mode: str, cache_dir: str) -> str:
    src_abs = os.path.abspath(src_path)
    stem, ext = os.path.splitext(os.path.basename(src_abs))
    suffix = hashlib.sha1(src_abs.encode("utf-8")).hexdigest()[:10]
    if mode == "copy":
        fname = f"{stem}.{suffix}{ext}"
    else:
        fname = f"{stem}.{suffix}.fast{ext}"
    return os.path.join(cache_dir, fname)


def _local_h5_is_fresh(src_path: str, dst_path: str) -> bool:
    if not os.path.isfile(dst_path):
        return False
    try:
        return os.path.getmtime(dst_path) >= os.path.getmtime(src_path)
    except OSError:
        return False


def _copy_h5_to_local(src_path: str, dst_path: str) -> None:
    tmp_path = f"{dst_path}.tmp"
    shutil.copy2(src_path, tmp_path)
    os.replace(tmp_path, dst_path)


def _repack_h5_uncompressed(src_path: str, dst_path: str) -> None:
    tmp_path = f"{dst_path}.tmp"
    with h5py.File(src_path, "r") as src, h5py.File(tmp_path, "w", libver="latest") as dst:
        for k, v in src.attrs.items():
            dst.attrs[k] = v

        for name in src.keys():
            src_ds = src[name]
            if not isinstance(src_ds, h5py.Dataset):
                continue
            if src_ds.shape == ():
                dst.create_dataset(name, data=src_ds[()], dtype=src_ds.dtype)
                continue

            create_kwargs = {
                "shape": src_ds.shape,
                "dtype": src_ds.dtype,
            }
            if src_ds.maxshape is not None:
                create_kwargs["maxshape"] = src_ds.maxshape
            if src_ds.chunks is not None:
                create_kwargs["chunks"] = src_ds.chunks
            try:
                fillvalue = src_ds.fillvalue
            except Exception:
                fillvalue = None
            if fillvalue is not None:
                create_kwargs["fillvalue"] = fillvalue

            dst_ds = dst.create_dataset(name, **create_kwargs)
            for k, v in src_ds.attrs.items():
                dst_ds.attrs[k] = v

            block = src_ds.chunks[0] if src_ds.chunks else min(1024, src_ds.shape[0])
            block = max(1, int(block))
            for start in range(0, src_ds.shape[0], block):
                stop = min(src_ds.shape[0], start + block)
                dst_ds[start:stop] = src_ds[start:stop]
    os.replace(tmp_path, dst_path)


def _ensure_local_h5(src_path: str, mode: str, cache_dir: str, rank: int, ddp_on: bool) -> str:
    mode = str(mode).lower()
    if mode in {"", "none", "off", "false", "0"}:
        return src_path

    if mode not in {"copy", "repack_uncompressed"}:
        raise ValueError(f"Unsupported data.h5_local_mode={mode!r}")

    os.makedirs(cache_dir, exist_ok=True)
    dst_path = _local_h5_cache_path(src_path, mode, cache_dir)

    if (not ddp_on) or rank == 0:
        if not _local_h5_is_fresh(src_path, dst_path):
            print(f"[Data] staging H5 ({mode}): {src_path} -> {dst_path}")
            if mode == "copy":
                _copy_h5_to_local(src_path, dst_path)
            else:
                _repack_h5_uncompressed(src_path, dst_path)
        else:
            print(f"[Data] reusing local H5 cache: {dst_path}")

    if ddp_on:
        dist.barrier()

    return dst_path


class H5ChunkShuffleSampler(Sampler[int]):
    """
    Shuffle by H5 chunk, iterate sequentially within each chunk.
    This preserves much better locality for gzip-compressed HDF5 row reads.
    """
    def __init__(self, dataset, chunk_size: int = 128, seed: int = 0, drop_last: bool = True):
        self.dataset = dataset
        self.chunk_size = int(max(1, chunk_size))
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        self.num_full_chunks = len(dataset) // self.chunk_size
        self.tail_start = self.num_full_chunks * self.chunk_size
        self.num_samples = self.num_full_chunks * self.chunk_size
        if not self.drop_last:
            self.num_samples = len(dataset)

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __iter__(self):
        chunk_ids = list(range(self.num_full_chunks))
        rng = random.Random(self.seed + self.epoch)
        rng.shuffle(chunk_ids)

        indices = []
        for cid in chunk_ids:
            start = cid * self.chunk_size
            indices.extend(range(start, start + self.chunk_size))

        if not self.drop_last and self.tail_start < len(self.dataset):
            indices.extend(range(self.tail_start, len(self.dataset)))

        return iter(indices)

    def __len__(self):
        return self.num_samples


class H5ChunkDistributedSampler(Sampler[int]):
    """
    DDP sampler that shuffles H5 chunks (not individual rows) and assigns
    a whole-number of chunks to each rank, preserving row locality.
    """
    def __init__(
        self,
        dataset,
        num_replicas: int,
        rank: int,
        chunk_size: int = 128,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = True,
    ):
        self.dataset = dataset
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.chunk_size = int(max(1, chunk_size))
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0

        self.num_full_chunks = len(dataset) // self.chunk_size
        if self.num_full_chunks <= 0:
            self.num_chunks = 0
            self.chunks_per_rank = 0
            self.num_samples = 0
            return

        if self.drop_last:
            self.num_chunks = (self.num_full_chunks // self.num_replicas) * self.num_replicas
        else:
            self.num_chunks = int(math.ceil(self.num_full_chunks / self.num_replicas)) * self.num_replicas
        self.chunks_per_rank = self.num_chunks // self.num_replicas
        self.num_samples = self.chunks_per_rank * self.chunk_size

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __iter__(self):
        if self.num_chunks == 0:
            return iter(())

        chunk_ids = list(range(self.num_full_chunks))
        if self.shuffle:
            rng = random.Random(self.seed + self.epoch)
            rng.shuffle(chunk_ids)

        if self.drop_last:
            chunk_ids = chunk_ids[:self.num_chunks]
        else:
            if len(chunk_ids) < self.num_chunks:
                pad = self.num_chunks - len(chunk_ids)
                chunk_ids.extend(chunk_ids[:pad])

        rank_chunks = chunk_ids[self.rank:self.num_chunks:self.num_replicas]
        indices = []
        for cid in rank_chunks:
            start = cid * self.chunk_size
            indices.extend(range(start, start + self.chunk_size))
        return iter(indices)

    def __len__(self):
        return self.num_samples

def build_dataloaders(
    cfg: Dict[str, Any],
    ddp_on: bool,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """
    返回:
      - train_loader: full train
      - eval_loader:  eval set
      - overfit_loader: train 的小子集（只用于 eval）

    优先使用 H5：若 data.train_h5_path 与 data.eval_h5_path 存在，则用 UniRxnFlowH5Dataset，
    固定尺寸 [128, 128]，无需 collate_fn。
    """
    ddp_on, rank, world_size = _dist_info()
    train_batch_size = cfg["train"]["batch_size"]
    eval_batch_size  = cfg["eval"]["batch_size"]
    num_workers = int(cfg["data"].get("num_workers", 4))
    pin_memory = bool(cfg["data"].get("pin_memory", True))
    prefetch_factor = int(cfg["data"].get("prefetch_factor", 4))
    h5_chunked_sampler = bool(cfg["data"].get("h5_chunked_sampler", False))
    h5_chunk_size = int(cfg["data"].get("h5_chunk_size", 128))
    h5_rdcc_mb = int(cfg["data"].get("h5_rdcc_mb", 256))
    h5_rdcc_nslots = int(cfg["data"].get("h5_rdcc_nslots", 1_000_003))
    h5_swmr = bool(cfg["data"].get("h5_swmr", True))
    h5_disable_locking = bool(cfg["data"].get("h5_disable_locking", True))
    h5_local_mode = str(cfg["data"].get("h5_local_mode", "none") or "none").lower()
    h5_local_cache_dir = _local_h5_cache_dir(cfg)
    h5_preload_mode = str(cfg["data"].get("h5_preload_mode", "none") or "none").lower()
    train_seed = int(cfg["train"].get("seed", 42))

    dl_common = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": (num_workers > 0),
    }
    if num_workers > 0:
        dl_common["prefetch_factor"] = prefetch_factor

    train_h5_path = cfg["data"].get("train_h5_path", None)
    eval_h5_path  = cfg["data"].get("eval_h5_path", None)
    load_delta_b = bool(cfg["data"].get("load_delta_b", False))
    load_rxn_smiles_train = bool(cfg["data"].get("load_rxn_smiles_train", False))
    load_rxn_smiles_eval = bool(cfg["data"].get("load_rxn_smiles_eval", True))

    if train_h5_path is not None and eval_h5_path is not None:
        # H5 pipeline: fixed-size tensors, default collation
        train_h5_path = _ensure_local_h5(train_h5_path, h5_local_mode, h5_local_cache_dir, rank, ddp_on)
        eval_h5_path = _ensure_local_h5(eval_h5_path, h5_local_mode, h5_local_cache_dir, rank, ddp_on)
        if rank == 0:
            print(
                f"[Data] H5 train: {train_h5_path}, eval: {eval_h5_path} "
                f"(local_mode={h5_local_mode}, preload_mode={h5_preload_mode})"
            )
        train_dataset = UniRxnFlowH5Dataset(
            train_h5_path,
            load_delta_b=load_delta_b,
            load_rxn_smiles=load_rxn_smiles_train,
            h5_preload_mode=h5_preload_mode,
            h5_rdcc_mb=h5_rdcc_mb,
            h5_rdcc_nslots=h5_rdcc_nslots,
            h5_swmr=h5_swmr,
            h5_disable_locking=h5_disable_locking,
        )
        eval_dataset  = UniRxnFlowH5Dataset(
            eval_h5_path,
            load_delta_b=load_delta_b,
            load_rxn_smiles=load_rxn_smiles_eval,
            h5_preload_mode=h5_preload_mode,
            h5_rdcc_mb=h5_rdcc_mb,
            h5_rdcc_nslots=h5_rdcc_nslots,
            h5_swmr=h5_swmr,
            h5_disable_locking=h5_disable_locking,
        )
        if rank == 0:
            print(f"[Data] Train size = {len(train_dataset)}, Eval size = {len(eval_dataset)}")

        train_sampler = None
        if ddp_on:
            if h5_chunked_sampler:
                train_sampler = H5ChunkDistributedSampler(
                    train_dataset,
                    num_replicas=world_size,
                    rank=rank,
                    chunk_size=h5_chunk_size,
                    shuffle=True,
                    seed=train_seed,
                    drop_last=True,
                )
            else:
                train_sampler = DistributedSampler(
                    train_dataset,
                    num_replicas=world_size,
                    rank=rank,
                    shuffle=True,
                    drop_last=True,
                )
        elif h5_chunked_sampler:
            train_sampler = H5ChunkShuffleSampler(
                train_dataset,
                chunk_size=h5_chunk_size,
                seed=train_seed,
                drop_last=True,
            )
        train_loader = DataLoader(
            train_dataset,
            batch_size=train_batch_size,
            sampler=train_sampler,
            shuffle=False if train_sampler is not None else True,
            **dl_common,
            drop_last=True,
        )

        eval_sampler = None
        if ddp_on:
            eval_sampler = DistributedSampler(
                eval_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=False,
                drop_last=False,
            )
        eval_loader = DataLoader(
            eval_dataset,
            batch_size=eval_batch_size,
            sampler=eval_sampler,
            shuffle=False,
            **dl_common,
        )

        overfit_subset_size = cfg["data"].get("overfit_subset_size", 0)
        overfit_loader = None
        if (not ddp_on or rank == 0) and overfit_subset_size and overfit_subset_size > 0:
            n_overfit = min(overfit_subset_size, len(train_dataset))
            overfit_source = train_dataset
            # Overfit eval runs through evaluate_smiles, so rxn_smiles should be present.
            if load_rxn_smiles_eval and (not load_rxn_smiles_train):
                overfit_source = UniRxnFlowH5Dataset(
                    train_h5_path,
                    load_delta_b=load_delta_b,
                    load_rxn_smiles=True,
                    h5_preload_mode=h5_preload_mode,
                    h5_rdcc_mb=h5_rdcc_mb,
                    h5_rdcc_nslots=h5_rdcc_nslots,
                    h5_swmr=h5_swmr,
                    h5_disable_locking=h5_disable_locking,
                )
            overfit_dataset = Subset(overfit_source, list(range(n_overfit)))
            if rank == 0:
                print(f"[Data] Overfit subset size = {n_overfit}")
            overfit_loader = DataLoader(
                overfit_dataset,
                batch_size=eval_batch_size,
                shuffle=False,
                **dl_common,
            )
    else:
        # Legacy pickle pipeline (optional: keep if you still need it)
        from data.uspto_main_product import USPTOReact2MainProduct, collate_fn
        train_pickle_path = cfg["data"].get("train_pickle_path", None)
        eval_pickle_path = cfg["data"].get("eval_pickle_path", None)
        if train_pickle_path is not None and eval_pickle_path is not None:
            if rank == 0:
                print(f"[Data] Loading train data from {train_pickle_path}")
            with open(train_pickle_path, "rb") as f:
                train_data = pickle.load(f)
            if rank == 0:
                print(f"[Data] Loading eval data from {eval_pickle_path}")
            with open(eval_pickle_path, "rb") as f:
                eval_data = pickle.load(f)
            if rank == 0:
                print(f"[Data] Train size = {len(train_data)}, Eval size = {len(eval_data)}")
        else:
            data_path = cfg["data"].get("pickle_path", "data/all_reactions_data_with_segmentation_mask.pickle")
            with open(data_path, "rb") as f:
                data_list = pickle.load(f)
            if rank == 0:
                print(f"[Data] Loaded {len(data_list)} reactions from {data_path}")
            split_seed = int(cfg["data"].get("split_seed", cfg["train"]["seed"]))
            indices = list(range(len(data_list)))
            rng = random.Random(split_seed)
            rng.shuffle(indices)
            train_ratio = cfg["data"].get("train_ratio", 0.9)
            eval_ratio = cfg["data"].get("eval_ratio", 0.1)
            split = int(len(indices) * train_ratio)
            eval_split = split + int(len(indices) * eval_ratio)
            train_data = [data_list[i] for i in indices[:split]]
            eval_data  = [data_list[i] for i in indices[split:eval_split]]
            if rank == 0:
                print(f"[Data] Train size = {len(train_data)}, Eval size = {len(eval_data)}")

        train_dataset = USPTOReact2MainProduct(data_list=train_data, if_shuffle=False)
        train_sampler = None
        if ddp_on:
            train_sampler = DistributedSampler(
                train_dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True
            )
        train_loader = DataLoader(
            train_dataset,
            batch_size=train_batch_size,
            sampler=train_sampler,
            shuffle=False,
            collate_fn=collate_fn,
            **dl_common,
            drop_last=True,
        )
        eval_dataset = USPTOReact2MainProduct(data_list=eval_data, if_shuffle=False)
        eval_sampler = None
        if ddp_on:
            eval_sampler = DistributedSampler(
                eval_dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False
            )
        eval_loader = DataLoader(
            eval_dataset,
            batch_size=eval_batch_size,
            sampler=eval_sampler,
            shuffle=False,
            collate_fn=collate_fn,
            **dl_common,
        )
        overfit_subset_size = cfg["data"].get("overfit_subset_size", 0)
        overfit_loader = None
        if (not ddp_on or rank == 0) and overfit_subset_size and overfit_subset_size > 0:
            sub_data = train_data[:overfit_subset_size]
            if rank == 0:
                print(f"[Data] Overfit subset size = {len(sub_data)}")
            overfit_dataset = USPTOReact2MainProduct(data_list=sub_data, if_shuffle=False)
            overfit_loader = DataLoader(
                overfit_dataset,
                batch_size=eval_batch_size,
                shuffle=False,
                collate_fn=collate_fn,
                **dl_common,
            )

    if rank == 0:
        try:
            sampler_len = len(train_sampler) if train_sampler is not None else len(train_dataset)
        except Exception:
            sampler_len = None
        print(
            f"[DL DEBUG] ddp_on={ddp_on} world_size={world_size} "
            f"train_len={len(train_dataset)} sampler={type(train_sampler).__name__ if train_sampler else None} "
            f"sampler_len={sampler_len} batch_size(per_gpu)={train_batch_size} len(train_loader)={len(train_loader)}"
        )
    return train_loader, eval_loader, overfit_loader
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
import numpy as np
import torch
import wandb

# 你自己的工具函数：
# from your_module import result2mol, visualize

from rdkit.Chem import Draw
import numpy as np
from rdkit.Chem import AllChem
from rdkit import Chem
import torch
import os
import json
import pdb

            
def mol2array(mol):
    img = Draw.MolToImage(mol, kekulize=False)
    array = np.array(img)[:, :, 0:3]
    return array

def check(smile):
    smile = smile.split('.')
    smile.sort(key = len)
    try:
        mol = Chem.MolFromSmiles(smile[-1], sanitize=False)
        Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        return True
    except Exception:
        return False

def mol2file(m, name):
    AllChem.Compute2DCoords(m)
    img = Draw.MolToImage(m)
    Draw.MolToFile(m, os.path.join('./img', name))


def result2mol(args):  # for multiprocessing workers
    try:
        # Backward-compatible unpack:
        #   legacy: (element, mask, bond, aroma, charge, reactant)
        #   new:    (..., reactant, element_src)
        if len(args) == 6:
            element, mask, bond, aroma, charge, reactant = args
            element_src = None
        elif len(args) == 7:
            element, mask, bond, aroma, charge, reactant, element_src = args
        else:
            raise ValueError(f"result2mol expects 6 or 7 args, got {len(args)}")

        # ── Convert all inputs to numpy eagerly ──────────────────────────────
        elem_np = (
            element.cpu().numpy() if isinstance(element, torch.Tensor) else np.asarray(element)
        )
        chg_np = (
            charge.cpu().numpy() if isinstance(charge, torch.Tensor) else np.asarray(charge)
        )
        bond_np = (
            bond.cpu().numpy() if isinstance(bond, torch.Tensor) else np.asarray(bond, dtype=float)
        )
        aroma_np = (
            aroma.cpu().numpy() if isinstance(aroma, torch.Tensor) else np.asarray(aroma)
        )
        src_elem_np = None
        if element_src is not None:
            src_elem_np = (
                element_src.cpu().numpy()
                if isinstance(element_src, torch.Tensor)
                else np.asarray(element_src)
            )

        mask_np = None
        if mask is None:
            # Blind decode: candidate validity starts from model's element prediction.
            valid = elem_np > 0
        else:
            mask_np = (
                mask.cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)
            )
            valid = ~mask_np.astype(bool)  # True = active atom slot

        # ── Isolated atom filter (blind-only hallucination cleanup) ───────────
        # Apply ONLY when mask=None (blind inference).
        # Remove nodes that:
        #   1) are not in source graph (element_src==0), and
        #   2) have zero predicted degree.
        # This removes typical dummy-slot junk like ".F.F.F..." / "[MgH2]..."
        # while keeping connected novel LG fragments intact.
        if mask_np is None and bond_np.ndim == 2 and bond_np.shape[0] == bond_np.shape[1]:
            bond_ord = np.rint(bond_np).astype(np.int32, copy=False)
            bond_ord = np.maximum(bond_ord, 0)
            np.fill_diagonal(bond_ord, 0)
            pred_degree = bond_ord.sum(axis=0)

            if src_elem_np is not None and src_elem_np.shape == elem_np.shape:
                from_source = src_elem_np > 0
                island_hallucination = (~from_source) & (pred_degree == 0)
                valid = valid & (~island_hallucination)

        if not valid.any():
            return None, "", False

        # ── Slice all node/edge arrays to the valid sub-graph ────────────────
        f_elem = elem_np[valid]
        f_chg = chg_np[valid]
        f_aroma = aroma_np[valid]
        f_bond = bond_np[valid][:, valid]
        if reactant is not None:
            r_np = (reactant.cpu().numpy() if isinstance(reactant, torch.Tensor) else np.asarray(reactant))
            f_reactant = r_np[valid]
        else:
            f_reactant = None
        n = int(valid.sum())

        # ── Build RDKit molecule from filtered arrays ─────────────────────────
        mol = Chem.RWMol()
        for i in range(n):
            e = int(f_elem[i])
            if e <= 0 or e > 118:
                return None, "", False
            atom = Chem.Atom(e)
            if int(f_aroma[i]) > 0:
                atom.SetIsAromatic(True)
            if f_reactant is not None and f_reactant[i]:
                atom.SetAtomMapNum(i + 1)
            mol.AddAtom(atom)

        for i in range(n):
            for j in range(i + 1, n):
                b_ij = int(round(float(f_bond[i][j])))
                b_ji = int(round(float(f_bond[j][i])))
                b = max(b_ij, b_ji)
                if b <= 0:
                    continue
                if b >= 3:
                    bond_type = Chem.rdchem.BondType.TRIPLE
                elif b == 2:
                    bond_type = Chem.rdchem.BondType.DOUBLE
                else:
                    bond_type = (
                        Chem.rdchem.BondType.AROMATIC
                        if int(f_aroma[i]) > 0 and int(f_aroma[j]) > 0
                        else Chem.rdchem.BondType.SINGLE
                    )
                mol.AddBond(i, j, bond_type)

        for i in range(n):
            q = int(f_chg[i])
            if q != 0:
                mol.GetAtomWithIdx(i).SetFormalCharge(q)

        mol = mol.GetMol()
        Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ADJUSTHS)
        smile = Chem.MolToSmiles(mol)
        return mol, smile, check(smile)
    except Exception:
        return None, "", False

def visualize(element, mask, bond, aroma, charge, reactant=None):
    mol, smile, _ = result2mol((element, mask, bond, aroma, charge, reactant))
    array = mol2array(mol)
    return array, smile
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from tqdm import tqdm
import numpy as np
import torch
import wandb


def _viz_noop(*args, **kwargs):
    return None


try:
    from utils.viz import log_tsne_delta
    from utils.viz import log_tsne_reaction_field
    from utils.viz import log_tsne_by_type
    from utils.viz import log_tsne_true_flow_by_type
    from utils.viz import log_cos_hist
    from utils.viz import (
        log_norm_stats_by_type,
        log_path_similarity_by_type,
        log_delta_diagnostics,
    )
except Exception:
    # Visualization is optional; keep training/eval functional when matplotlib
    # binary deps are unavailable on the runtime host.
    log_tsne_delta = _viz_noop
    log_tsne_reaction_field = _viz_noop
    log_tsne_by_type = _viz_noop
    log_tsne_true_flow_by_type = _viz_noop
    log_cos_hist = _viz_noop
    log_norm_stats_by_type = _viz_noop
    log_path_similarity_by_type = _viz_noop
    log_delta_diagnostics = _viz_noop

# 你已有的 result2mol
# from xxx import result2mol


@contextmanager
def override_decoder_cfg(model, delta_source=None, input_mode=None):
    """
    临时覆盖 model.decoder_cfg.delta_source / input_mode（如果存在），退出后恢复。
    """
    old = deepcopy(getattr(model, "decoder_cfg", None))
    try:
        if not hasattr(model, "decoder_cfg") or model.decoder_cfg is None:
            yield
            return
        if delta_source is not None:
            model.decoder_cfg.delta_source = delta_source
        if input_mode is not None:
            model.decoder_cfg.input_mode = input_mode
        yield
    finally:
        if old is not None:
            model.decoder_cfg = old


def _parse_mode(mode, blind_ode_default: bool = False):
    """
    支持：
      - "tf" / "flow" / "ode" / "ode_blind" / "tf_blind" / "flowb_ode_blind"
      - {"name": "...", "delta_source": "...", "input_mode": "...", "blind_ode": ...}
    返回: (mode_name_for_log, delta_source, input_mode, blind_ode)
    """
    if isinstance(mode, dict):
        name = str(mode.get("name", "custom"))
        name_l = name.lower()
        blind_from_name = name_l in {"ode_blind", "tf_blind", "flowb_ode_blind"}
        blind_ode = bool(mode.get("blind_ode", (blind_from_name or bool(blind_ode_default))))
        if "delta_source" in mode and mode.get("delta_source") is not None:
            delta_source = mode.get("delta_source")
        elif name_l == "ode_blind":
            delta_source = "ode"
        elif name_l == "tf_blind":
            delta_source = "tf"
        elif name_l == "flowb_ode_blind":
            delta_source = "flowb_ode"
        else:
            delta_source = None
        return name, delta_source, mode.get("input_mode", None), blind_ode

    s = str(mode).lower()
    if s == "ode_blind":
        return "ode_blind", "ode", None, True
    if s == "tf_blind":
        return "tf_blind", "tf", None, True
    if s == "flowb_ode_blind":
        return "flowb_ode_blind", "flowb_ode", None, True
    # 简写：把 s 当 delta_source；input_mode 默认 None（沿用模型配置）
    return s, s, None, bool(blind_ode_default)


def _call_sample_structures(
    model,
    tensors_gpu,
    delta_source,
    input_mode,
    temperature,
    nfe=20,
    ode_method="heun",
    atol=1e-4,
    rtol=1e-4,
    options=None,
    direction: str = "forward",
    blind_ode: bool = False,
    train_consistent: bool = False,
    zero_src_mask_start: bool = False,
):
    """
    使用 decoder_cfg 控制 sample_structures
    """
    if str(delta_source).lower() == "flowb_ode":
        flowb_sampler = getattr(model, "sample_structures_flowb", None)
        if flowb_sampler is None:
            raise RuntimeError(
                "Eval mode requires `model.sample_structures_flowb`, but it is missing. "
                "Please run with the FlowB wrapper attached."
            )
        return flowb_sampler(
            tensors=tensors_gpu,
            temperature=temperature,
            nfe=nfe,
            ode_method=ode_method,
            atol=atol,
            rtol=rtol,
            options=options,
            direction=direction,
            blind_ode=blind_ode,
            train_consistent=train_consistent,
            zero_src_mask_start=zero_src_mask_start,
        )

    # 使用 override decoder_cfg
    if hasattr(model, "decoder_cfg") and (getattr(model, "decoder_cfg", None) is not None):
        with override_decoder_cfg(model, delta_source=delta_source, input_mode=input_mode):
            res = model.sample_structures(
                tensors=tensors_gpu,
                temperature=temperature,
                nfe=nfe,
                ode_method=ode_method,
                atol=atol,
                rtol=rtol,
                options=options,
                direction=direction,
                blind_ode=blind_ode,
                train_consistent=train_consistent,
                zero_src_mask_start=zero_src_mask_start,
            )
            return res
    else:
        # 如果没有 decoder_cfg，直接调用
        return model.sample_structures(
            tensors=tensors_gpu,
            temperature=temperature,
            nfe=nfe,
            ode_method=ode_method,
            atol=atol,
            rtol=rtol,
            options=options,
            direction=direction,
            blind_ode=blind_ode,
            train_consistent=train_consistent,
            zero_src_mask_start=zero_src_mask_start,
        )


def _split_reaction_smiles(rxn_smiles: str):
    """Return (reactant_smiles, product_smiles) from 'A>>B' or 'A>B>C'."""
    s = str(rxn_smiles).strip()
    if ">>" in s:
        left, right = s.split(">>", 1)
        return left.strip(), right.strip()
    parts = s.split(">")
    if len(parts) >= 3:
        return parts[0].strip(), parts[2].strip()
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    return s, s


def canonicalize_and_demap(smi_string: str) -> str:
    """Parse SMILES, remove atom-mapping, and return canonical SMILES."""
    mol = Chem.MolFromSmiles(str(smi_string))
    if mol is None:
        return ""
    for atom in mol.GetAtoms():
        if atom.HasProp("molAtomMapNumber"):
            atom.ClearProp("molAtomMapNumber")
        atom.SetAtomMapNum(0)
    # This benchmark does not model stereochemistry explicitly, so compare on
    # achiral canonical SMILES to avoid systematic false negatives.
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def _smiles_frag_set(smi_string: str):
    """Return canonical fragment set for order-invariant reaction comparison."""
    canon = canonicalize_and_demap(smi_string)
    if not canon:
        return set(), ""
    return {frag for frag in canon.split(".") if frag}, canon


def _hist_add(counter: dict, values):
    """Accumulate a sparse integer histogram."""
    if values is None:
        return
    if isinstance(values, torch.Tensor):
        vals = values.reshape(-1).tolist()
    else:
        vals = list(values)
    for v in vals:
        k = int(v)
        counter[k] = int(counter.get(k, 0)) + 1


def _hist_to_json(counter: dict) -> dict:
    """Return a JSON-friendly sparse histogram with numeric keys sorted as strings."""
    return {str(k): int(counter[k]) for k in sorted(counter.keys())}


def _masked_correct_total(equal_mask: torch.Tensor, active_mask: torch.Tensor) -> Tuple[int, int]:
    """Return integer (correct, total) counts for a boolean equality mask."""
    active_mask = active_mask.bool()
    total = int(active_mask.sum().item())
    if total <= 0:
        return 0, 0
    correct = int(equal_mask[active_mask].sum().item())
    return correct, total


def _graph_breakdown_counts(
    pred_element: torch.Tensor,
    gt_element: torch.Tensor,
    pred_bond: torch.Tensor,
    gt_bond: torch.Tensor,
    start_mask: torch.Tensor,
    target_mask: torch.Tensor,
    export_padding_mask: Optional[torch.Tensor] = None,
) -> Dict[str, int]:
    """Partition graph accuracy into element/core/LG/cross-bond components."""
    start_mask_bool = start_mask.bool()
    target_mask_bool = target_mask.bool()
    if export_padding_mask is None:
        visible_mask = ~(start_mask_bool & target_mask_bool)
    else:
        visible_mask = ~export_padding_mask.bool()

    core_mask = (~start_mask_bool) & visible_mask
    lg_mask = start_mask_bool & (~target_mask_bool) & visible_mask

    element_equal = pred_element.long() == gt_element.long()
    element_correct, element_total = _masked_correct_total(element_equal, visible_mask)

    pred_bond_int = pred_bond.round().clamp(min=0, max=4).long()
    gt_bond_int = gt_bond.long()
    bond_equal = pred_bond_int == gt_bond_int

    _, L = pred_element.shape
    upper_tri = torch.triu(
        torch.ones((L, L), dtype=torch.bool, device=pred_element.device),
        diagonal=1,
    ).unsqueeze(0)
    core_pair_mask = (core_mask.unsqueeze(2) & core_mask.unsqueeze(1)) & upper_tri
    lg_pair_mask = (lg_mask.unsqueeze(2) & lg_mask.unsqueeze(1)) & upper_tri
    cross_pair_mask = (
        (
            (core_mask.unsqueeze(2) & lg_mask.unsqueeze(1))
            | (lg_mask.unsqueeze(2) & core_mask.unsqueeze(1))
        )
        & upper_tri
    )

    core_bond_correct, core_bond_total = _masked_correct_total(bond_equal, core_pair_mask)
    lg_bond_correct, lg_bond_total = _masked_correct_total(bond_equal, lg_pair_mask)
    cross_bond_correct, cross_bond_total = _masked_correct_total(bond_equal, cross_pair_mask)
    lg_wrong_mask = lg_pair_mask & (~bond_equal)
    lg_wrong_total = int(lg_wrong_mask.sum().item())
    lg_false_positive = int((lg_wrong_mask & (gt_bond_int == 0) & (pred_bond_int > 0)).sum().item())
    lg_false_negative = int((lg_wrong_mask & (gt_bond_int > 0) & (pred_bond_int == 0)).sum().item())
    lg_bond_type_error = int((lg_wrong_mask & (gt_bond_int > 0) & (pred_bond_int > 0)).sum().item())

    return {
        "element_correct": element_correct,
        "element_total": element_total,
        "core_bond_correct": core_bond_correct,
        "core_bond_total": core_bond_total,
        "lg_bond_correct": lg_bond_correct,
        "lg_bond_total": lg_bond_total,
        "lg_bond_wrong_total": lg_wrong_total,
        "lg_bond_false_positive": lg_false_positive,
        "lg_bond_false_negative": lg_false_negative,
        "lg_bond_type_error": lg_bond_type_error,
        "cross_bond_correct": cross_bond_correct,
        "cross_bond_total": cross_bond_total,
    }


@torch.no_grad()
def evaluate_smiles(
    model,
    dataloader,
    device,
    eval_modes=None,
    temperature: float = 0.7,
    max_batches: int = None,
    log_prefix: str = "val",
    num_examples: int = 8,
    epoch: int = None,
    tag: str = "val",
    disable_tqdm: bool = False,
    nfe: int = 20,
    ode_method: str = "heun",
    atol: float = 1e-4,
    rtol: float = 1e-4,
    options: dict = None,
    direction: str = "forward",
    blind_ode_default: bool = False,
    zero_src_mask_start_default: bool = False,
):
    """
    多模式评估（强制保留 TF）+ 保留你那套可视化 + wandb examples table。
    direction:
      - "forward": compare prediction to Product side of rxn_smiles
      - "retro":   compare prediction to Reactant side of rxn_smiles
    """
    base = model.module if hasattr(model, "module") else model
    base.eval()
    model.eval()
    direction = str(direction).lower()
    if direction not in {"forward", "retro"}:
        raise ValueError(f"direction must be 'forward' or 'retro', got {direction}")

    # ---- modes ----
    if eval_modes is None:
        eval_modes = ["tf"]
    # 强制保留 TF
    # has_tf = any((m == "tf") or (isinstance(m, dict) and m.get("name") == "tf") for m in eval_modes)
    # if not has_tf:
    #     eval_modes = ["tf"] + list(eval_modes)

    try:
        pool = ProcessPoolExecutor(2)
    except Exception as e:
        from concurrent.futures import ThreadPoolExecutor
        print(f"[WARN] ProcessPoolExecutor unavailable ({e}); fallback to ThreadPoolExecutor.")
        pool = ThreadPoolExecutor(2)
    all_results = {}

    # 只做一次可视化（避免每个 mode 都打一遍，太吵）
    did_viz = False

    for mode in eval_modes:
        mode_name, delta_source, input_mode, blind_ode = _parse_mode(
            mode, blind_ode_default=blind_ode_default
        )
        train_consistent = bool(mode.get("train_consistent", False)) if isinstance(mode, dict) else False
        zero_src_mask_start = (
            bool(mode.get("zero_src_mask_start", zero_src_mask_start_default))
            if isinstance(mode, dict)
            else bool(zero_src_mask_start_default)
        )
        true_cnt = 0
        copy_src_cnt = 0
        oracle_true_cnt = 0
        blind_true_cnt = 0
        cnt = 0
        stats_sample_cnt = 0
        example_records = []
        pred_length_sum = 0
        gt_length_sum = 0
        pred_dummy_count_sum = 0
        gt_dummy_count_sum = 0
        dummy_slot_total = 0
        dummy_wrong_total = 0
        pred_length_hist = {}
        gt_length_hist = {}
        length_delta_hist = {}
        pred_dummy_count_hist = {}
        gt_dummy_count_hist = {}
        dummy_count_delta_hist = {}
        dummy_pred_element_hist = {}
        dummy_gt_element_hist = {}
        dummy_wrong_pred_element_hist = {}
        dummy_wrong_gt_element_hist = {}
        element_correct_total = 0
        element_slot_total = 0
        core_bond_correct_total = 0
        core_bond_pair_total = 0
        lg_bond_correct_total = 0
        lg_bond_pair_total = 0
        lg_bond_wrong_total = 0
        lg_bond_false_positive_total = 0
        lg_bond_false_negative_total = 0
        lg_bond_type_error_total = 0
        cross_bond_correct_total = 0
        cross_bond_pair_total = 0
        tag = f"{log_prefix}_{mode_name}"
        pbar = tqdm(dataloader, desc=f"SMILES-Eval({log_prefix},{mode_name},{tag})", disable=disable_tqdm)

        for batch_idx, batch in enumerate(pbar):
            if max_batches is not None and batch_idx >= max_batches:
                break

            # ===== 合成 tensors dict（CPU）=====
            if isinstance(batch, dict) and ("src_element" in batch or "element" in batch):
                tensors = dict(batch)
                if "element" not in tensors:
                    tensors["element"] = tensors["src_element"]
                if "src_mask" not in tensors:
                    tensors["src_mask"] = (tensors["src_element"] == 0)
                if "tgt_mask" not in tensors:
                    tensors["tgt_mask"] = (tensors["tgt_element"] == 0)
            else:
                tensors = {}
                for k, v in batch.reactant.data.items():
                    tensors[k] = v
                if hasattr(batch.condition, "data") and isinstance(batch.condition.data, dict):
                    for k, v in batch.condition.data.items():
                        tensors[k] = v

            element_src = tensors.get("src_element", tensors["element"])
            src_mask  = tensors["src_mask"]
            tgt_mask  = tensors["tgt_mask"]
            condition_embedding = None
            if "condition_embedding" in tensors:
                condition_embedding = tensors["condition_embedding"]
            B, L = element_src.shape
            cnt += B

            # ===== tensors to GPU（喂给模型）=====
            tensors_gpu = {}
            for k, v in tensors.items():
                if isinstance(v, torch.Tensor):
                    tensors_gpu[k] = v.to(device)
                elif isinstance(v, list) and len(v) > 0 and isinstance(v[0], torch.Tensor):
                    tensors_gpu[k] = [t.to(device) for t in v]
                else:
                    tensors_gpu[k] = v
            if batch_idx == 0:
                delta_true_g, delta_pred_g, z0_graph, zhat_graph, r_type = base.get_graph_delta_true_pred_z0_zhat(tensors_gpu)
                log_delta_diagnostics(delta_true_g, delta_pred_g, flow_scale=base.flow_scale, tag=f"{tag}", step=epoch) 
            else:
                delta_true_g = None
                delta_pred_g = None
                z0_graph = None
                zhat_graph = None
                r_type = None
            # ===== 你的可视化：只打一次（epoch%10==2 且 batch0）=====
            if (not did_viz) and (batch_idx == 0) and (epoch is not None) and (epoch % 10 == 2):
                # 这里按你原逻辑：用 GPU tensors 调 get_graph_delta...
                
                log_tsne_delta(
                    delta_true=delta_true_g,
                    delta_pred=delta_pred_g,
                    r_type=r_type,
                    tag=f"tsne/{tag}",
                    step=epoch,
                )
                log_tsne_reaction_field(z0_graph=z0_graph, zhat_graph=zhat_graph, r_type=r_type, tag=f"{tag}", step=epoch)
                log_tsne_by_type(delta_true_g, r_type, tag=f"{tag}_true")
                log_tsne_true_flow_by_type(delta_true_g, delta_pred_g, r_type, tag=f"{tag}_both")
                log_cos_hist(delta_true_g, delta_pred_g, tag=f"{tag}")

                log_norm_stats_by_type(
                    delta_true=delta_true_g,
                    delta_pred=delta_pred_g,
                    r_type=r_type,
                    tag=f"{tag}",
                    step=epoch,
                    max_types=12,
                    make_hist_images=True,
                )
                log_path_similarity_by_type(V=delta_pred_g, r_type=r_type, tag=f"{tag}/pred", step=epoch)
                log_path_similarity_by_type(V=delta_true_g, r_type=r_type, tag=f"{tag}/true", step=epoch)

                did_viz = True

            # ===== 1) GT SMILES from rxn_smiles (direction-aware) =====
            rxn_smiles_batch = tensors.get("rxn_smiles", [""] * B)
            if isinstance(rxn_smiles_batch, (str, bytes)):
                rxn_smiles_batch = [rxn_smiles_batch] * B
            elif not isinstance(rxn_smiles_batch, (list, tuple)):
                rxn_smiles_batch = [str(rxn_smiles_batch)] * B

            src_smiles = []
            tgt_smiles = []
            src_frag_sets = []
            gt_frag_sets = []
            has_non_empty_rxn = any(str(x).strip() for x in rxn_smiles_batch)
            if has_non_empty_rxn:
                for i in range(B):
                    rxn_i = rxn_smiles_batch[i] if i < len(rxn_smiles_batch) else ""
                    reactant_smiles, product_smiles = _split_reaction_smiles(rxn_i)
                    if direction == "retro":
                        raw_src = product_smiles
                        raw_gt = reactant_smiles
                    else:
                        raw_src = reactant_smiles
                        raw_gt = product_smiles
                    src_set, src_canon = _smiles_frag_set(raw_src)
                    gt_set, gt_canon = _smiles_frag_set(raw_gt)
                    src_smiles.append(src_canon if src_canon else raw_src)
                    tgt_smiles.append(gt_canon if gt_canon else raw_gt)
                    src_frag_sets.append(src_set)
                    gt_frag_sets.append(gt_set)
            else:
                # Fallback when rxn_smiles is unavailable: reconstruct source/target
                # directly from graph tensors so GT debug/accuracy does not collapse.
                if direction == "retro":
                    src_element_f = tensors["tgt_element"]
                    src_mask_f = tensors.get("tgt_mask", (tensors["tgt_element"] == 0))
                    src_bond_f = tensors["tgt_bond"]
                    src_aroma_f = tensors["tgt_aroma"]
                    src_charge_f = tensors["tgt_charge"]

                    gt_element_f = tensors["src_element"]
                    gt_mask_f = tensors.get("src_mask", (tensors["src_element"] == 0))
                    gt_bond_f = tensors["src_bond"]
                    gt_aroma_f = tensors["src_aroma"]
                    gt_charge_f = tensors["src_charge"]
                else:
                    src_element_f = tensors["src_element"]
                    src_mask_f = tensors.get("src_mask", (tensors["src_element"] == 0))
                    src_bond_f = tensors["src_bond"]
                    src_aroma_f = tensors["src_aroma"]
                    src_charge_f = tensors["src_charge"]

                    gt_element_f = tensors["tgt_element"]
                    gt_mask_f = tensors.get("tgt_mask", (tensors["tgt_element"] == 0))
                    gt_bond_f = tensors["tgt_bond"]
                    gt_aroma_f = tensors["tgt_aroma"]
                    gt_charge_f = tensors["tgt_charge"]

                arg_list_src = [
                    (src_element_f[j], src_mask_f[j], src_bond_f[j], src_aroma_f[j], src_charge_f[j], None)
                    for j in range(B)
                ]
                arg_list_gt = [
                    (gt_element_f[j], gt_mask_f[j], gt_bond_f[j], gt_aroma_f[j], gt_charge_f[j], None)
                    for j in range(B)
                ]
                src_results = list(pool.map(result2mol, arg_list_src, chunksize=16))
                gt_results = list(pool.map(result2mol, arg_list_gt, chunksize=16))

                for i in range(B):
                    src_raw = src_results[i][1]
                    gt_raw = gt_results[i][1]
                    src_set, src_canon = _smiles_frag_set(src_raw)
                    gt_set, gt_canon = _smiles_frag_set(gt_raw)
                    src_smiles.append(src_canon if src_canon else src_raw)
                    tgt_smiles.append(gt_canon if gt_canon else gt_raw)
                    src_frag_sets.append(src_set)
                    gt_frag_sets.append(gt_set)

            # ===== 2) 预测结构（关键：按 mode 切换）=====
            sample_out = _call_sample_structures(
                model=base,
                tensors_gpu=tensors_gpu,
                delta_source=delta_source,
                input_mode=input_mode,
                temperature=temperature,
                nfe=nfe,
                ode_method=ode_method,
                atol=atol,
                rtol=rtol,
                options=options,
                direction=direction,
                blind_ode=blind_ode,
                train_consistent=train_consistent,
                zero_src_mask_start=zero_src_mask_start,
            )

            # ===== 2a) Element / length diagnostics (JSON-friendly sparse stats) =====
            if "element" in sample_out:
                pred_element_stats = sample_out["element"].cpu().long()
                if direction == "retro":
                    start_mask_stats = tensors["tgt_mask"].cpu().bool()
                    gt_mask_stats = tensors["src_mask"].cpu().bool()
                    gt_element_stats = tensors["src_element"].cpu().long()
                else:
                    start_mask_stats = tensors["src_mask"].cpu().bool()
                    gt_mask_stats = tensors["tgt_mask"].cpu().bool()
                    gt_element_stats = tensors["tgt_element"].cpu().long()

                B_stats, L_stats = pred_element_stats.shape
                stats_sample_cnt += B_stats
                idx_stats = torch.arange(L_stats).unsqueeze(0).expand(B_stats, L_stats)
                num_dummy_stats = int(getattr(base, "flow_train_dummy_slots", 20))
                start_lens_stats = (~start_mask_stats).sum(dim=1)
                eval_lens_stats = (start_lens_stats + num_dummy_stats).clamp_max(L_stats)
                visible_mask_stats = idx_stats < eval_lens_stats.unsqueeze(1)
                dummy_mask_stats = (idx_stats >= start_lens_stats.unsqueeze(1)) & visible_mask_stats

                pred_len_batch = ((pred_element_stats > 0) & visible_mask_stats).sum(dim=1)
                gt_len_batch = (~gt_mask_stats).sum(dim=1)
                pred_dummy_batch = ((pred_element_stats > 0) & dummy_mask_stats).sum(dim=1)
                gt_dummy_batch = ((gt_element_stats > 0) & dummy_mask_stats).sum(dim=1)

                pred_length_sum += int(pred_len_batch.sum().item())
                gt_length_sum += int(gt_len_batch.sum().item())
                pred_dummy_count_sum += int(pred_dummy_batch.sum().item())
                gt_dummy_count_sum += int(gt_dummy_batch.sum().item())
                _hist_add(pred_length_hist, pred_len_batch)
                _hist_add(gt_length_hist, gt_len_batch)
                _hist_add(length_delta_hist, (pred_len_batch - gt_len_batch))
                _hist_add(pred_dummy_count_hist, pred_dummy_batch)
                _hist_add(gt_dummy_count_hist, gt_dummy_batch)
                _hist_add(dummy_count_delta_hist, (pred_dummy_batch - gt_dummy_batch))

                if bool(dummy_mask_stats.any().item()):
                    pred_dummy_flat = pred_element_stats[dummy_mask_stats]
                    gt_dummy_flat = gt_element_stats[dummy_mask_stats]
                    wrong_dummy_mask = pred_dummy_flat != gt_dummy_flat
                    dummy_slot_total += int(pred_dummy_flat.numel())
                    dummy_wrong_total += int(wrong_dummy_mask.sum().item())
                    _hist_add(dummy_pred_element_hist, pred_dummy_flat)
                    _hist_add(dummy_gt_element_hist, gt_dummy_flat)
                    if bool(wrong_dummy_mask.any().item()):
                        _hist_add(dummy_wrong_pred_element_hist, pred_dummy_flat[wrong_dummy_mask])
                        _hist_add(dummy_wrong_gt_element_hist, gt_dummy_flat[wrong_dummy_mask])

            # Direction-aware element source:
            # - retro: must use predicted elements for hallucinated dummy nodes
            # - forward: keep original atom identities from source graph
            if direction == "retro" and "element" in sample_out:
                eval_element = sample_out["element"].cpu()
            else:
                eval_element = element_src.cpu()
            # Source graph prior for island filtering in result2mol:
            # retro uses Product (tgt) as decode source; forward uses Reactant (src).
            src_element_for_filter = (
                tensors["tgt_element"] if direction == "retro" else tensors.get("src_element", tensors["element"])
            ).cpu()
            pred_bond   = sample_out["bond"].cpu()
            pred_aroma  = sample_out["aroma"].cpu()
            pred_charge = sample_out["charge"].cpu()
            if direction == "retro":
                start_mask_eval = tensors["tgt_mask"].cpu().bool()
                target_mask_eval = tensors["src_mask"].cpu().bool()
                gt_element_eval = tensors["src_element"].cpu().long()
                gt_bond_eval = tensors["src_bond"].cpu().long()
            else:
                start_mask_eval = tensors["src_mask"].cpu().bool()
                target_mask_eval = tensors["tgt_mask"].cpu().bool()
                gt_element_eval = tensors["tgt_element"].cpu().long()
                gt_bond_eval = tensors["tgt_bond"].cpu().long()
            export_padding_mask = sample_out.get("export_padding_mask")
            if isinstance(export_padding_mask, torch.Tensor):
                export_padding_mask = export_padding_mask.cpu().bool()
            else:
                export_padding_mask = None
            graph_counts = _graph_breakdown_counts(
                pred_element=eval_element.long(),
                gt_element=gt_element_eval,
                pred_bond=pred_bond,
                gt_bond=gt_bond_eval,
                start_mask=start_mask_eval,
                target_mask=target_mask_eval,
                export_padding_mask=export_padding_mask,
            )
            element_correct_total += graph_counts["element_correct"]
            element_slot_total += graph_counts["element_total"]
            core_bond_correct_total += graph_counts["core_bond_correct"]
            core_bond_pair_total += graph_counts["core_bond_total"]
            lg_bond_correct_total += graph_counts["lg_bond_correct"]
            lg_bond_pair_total += graph_counts["lg_bond_total"]
            lg_bond_wrong_total += graph_counts["lg_bond_wrong_total"]
            lg_bond_false_positive_total += graph_counts["lg_bond_false_positive"]
            lg_bond_false_negative_total += graph_counts["lg_bond_false_negative"]
            lg_bond_type_error_total += graph_counts["lg_bond_type_error"]
            cross_bond_correct_total += graph_counts["cross_bond_correct"]
            cross_bond_pair_total += graph_counts["cross_bond_total"]

            arg_list_pred = [
                (
                    eval_element[j],
                    None if blind_ode else src_mask[j],
                    pred_bond[j],
                    pred_aroma[j],
                    pred_charge[j],
                    None,
                    src_element_for_filter[j],
                )
                for j in range(B)
            ]
            pred_results = list(pool.map(result2mol, arg_list_pred, chunksize=16))
            pred_smiles = []
            pred_frag_sets = []
            for item in pred_results:
                pred_set, pred_canon = _smiles_frag_set(item[1])
                pred_frag_sets.append(pred_set)
                pred_smiles.append(pred_canon if pred_canon else item[1])

            # ===== Dual result2mol for blind_ode mode =====
            if blind_ode:
                end_mask_key = "src_mask" if direction == "retro" else "tgt_mask"
                end_mask_t = tensors.get(end_mask_key)   # [B, L] bool, CPU

                # Route A: Oracle — give result2mol the true end_mask
                arg_oracle = [
                    (eval_element[j],
                     end_mask_t[j] if end_mask_t is not None else src_mask[j],
                     pred_bond[j], pred_aroma[j], pred_charge[j], None, src_element_for_filter[j])
                    for j in range(B)
                ]
                oracle_results = list(pool.map(result2mol, arg_oracle, chunksize=16))

                # Route B: Blind — mask=None → valid = element > 0
                arg_blind = [
                    (eval_element[j], None, pred_bond[j], pred_aroma[j], pred_charge[j], None, src_element_for_filter[j])
                    for j in range(B)
                ]
                blind_results = list(pool.map(result2mol, arg_blind, chunksize=16))
            else:
                oracle_results = blind_results = None

            # ===== 3) 逐样本计数 + 前 k 个例子 =====
            for j in range(B):
                gt_frags = gt_frag_sets[j]
                src_frags = src_frag_sets[j]
                pred_frags = pred_frag_sets[j]
                if len(gt_frags) == 0:
                    ok = False
                elif direction == "forward":
                    # Forward: allow predicted byproducts as long as GT products are present.
                    ok = gt_frags.issubset(pred_frags)
                else:
                    # Retro: require exact reactant fragment set match.
                    ok = (gt_frags == pred_frags)
                if ok:
                    true_cnt += 1
                if len(src_frags) > 0 and pred_frags == src_frags:
                    copy_src_cnt += 1

                # Oracle/blind counting (only populated when blind_ode=True)
                if oracle_results is not None:
                    _, oracle_smi, _ = oracle_results[j]
                    oracle_frags, _ = _smiles_frag_set(oracle_smi)
                    match_oracle = (oracle_frags == gt_frag_sets[j]) if direction == "retro" \
                                   else gt_frag_sets[j].issubset(oracle_frags)
                    if match_oracle:
                        oracle_true_cnt += 1

                if blind_results is not None:
                    _, blind_smi, _ = blind_results[j]
                    blind_frags, _ = _smiles_frag_set(blind_smi)
                    match_blind = (blind_frags == gt_frag_sets[j]) if direction == "retro" \
                                  else gt_frag_sets[j].issubset(blind_frags)
                    if match_blind:
                        blind_true_cnt += 1

                if batch_idx == 0 and j < 2:
                    gt_smi = tgt_smiles[j]
                    pred_smi = pred_smiles[j]
                    print(f"\n[DEBUG] Direction: {direction}")
                    print(f"[DEBUG] GT SMILES:   {gt_smi}")
                    print(f"[DEBUG] PRED SMILES: {pred_smi}")

                if len(example_records) < num_examples:
                    example_records.append({
                        "global_idx": cnt - B + j,
                        "src": src_smiles[j],
                        "tgt": tgt_smiles[j],
                        "pred": pred_smiles[j],
                        "correct": ok,
                    })

            if cnt > 0:
                acc = true_cnt / cnt
                pbar.set_postfix(acc=f"{acc:.4f}")

        # ===== 4) wandb table + acc per mode =====
        if len(example_records) > 0 and wandb.run is not None:
            table = wandb.Table(columns=["epoch", "mode", "idx", "correct", "src", "tgt", "pred"])
            for rec in example_records:
                table.add_data(
                    epoch if epoch is not None else -1,
                    mode_name,
                    int(rec["global_idx"]),
                    bool(rec["correct"]),
                    rec["src"],
                    rec["tgt"],
                    rec["pred"],
                )
            wandb.log({f"{log_prefix}/{direction}/smiles_examples_{mode_name}": table})

        acc = (true_cnt / cnt) if cnt > 0 else 0.0
        copy_src_acc = (copy_src_cnt / cnt) if cnt > 0 else 0.0
        oracle_acc = oracle_true_cnt / max(cnt, 1)   # 0.0 for non-blind modes
        blind_acc  = blind_true_cnt  / max(cnt, 1)   # 0.0 for non-blind modes
        graph_breakdown = {
            "element_acc": (
                float(element_correct_total / element_slot_total) if element_slot_total > 0 else 0.0
            ),
            "element_correct": int(element_correct_total),
            "element_total": int(element_slot_total),
            "core_internal_bond_acc": (
                float(core_bond_correct_total / core_bond_pair_total) if core_bond_pair_total > 0 else 0.0
            ),
            "core_internal_bond_correct": int(core_bond_correct_total),
            "core_internal_bond_total": int(core_bond_pair_total),
            "lg_internal_bond_acc": (
                float(lg_bond_correct_total / lg_bond_pair_total) if lg_bond_pair_total > 0 else 0.0
            ),
            "lg_internal_bond_correct": int(lg_bond_correct_total),
            "lg_internal_bond_total": int(lg_bond_pair_total),
            "lg_internal_bond_wrong_total": int(lg_bond_wrong_total),
            "lg_internal_false_positive_error": int(lg_bond_false_positive_total),
            "lg_internal_false_positive_error_ratio": (
                float(lg_bond_false_positive_total / lg_bond_wrong_total) if lg_bond_wrong_total > 0 else 0.0
            ),
            "lg_internal_false_negative_error": int(lg_bond_false_negative_total),
            "lg_internal_false_negative_error_ratio": (
                float(lg_bond_false_negative_total / lg_bond_wrong_total) if lg_bond_wrong_total > 0 else 0.0
            ),
            "lg_internal_bond_type_error": int(lg_bond_type_error_total),
            "lg_internal_bond_type_error_ratio": (
                float(lg_bond_type_error_total / lg_bond_wrong_total) if lg_bond_wrong_total > 0 else 0.0
            ),
            "core_lg_cross_bond_acc": (
                float(cross_bond_correct_total / cross_bond_pair_total) if cross_bond_pair_total > 0 else 0.0
            ),
            "core_lg_cross_bond_correct": int(cross_bond_correct_total),
            "core_lg_cross_bond_total": int(cross_bond_pair_total),
        }
        if wandb.run is not None:
            _wlog = {
                f"{log_prefix}/{direction}/smiles_acc_{mode_name}": acc,
                f"{log_prefix}/{direction}/copy_src_acc_{mode_name}": copy_src_acc,
                f"{log_prefix}/{direction}/element_acc_{mode_name}": graph_breakdown["element_acc"],
                f"{log_prefix}/{direction}/core_internal_bond_acc_{mode_name}": graph_breakdown["core_internal_bond_acc"],
                f"{log_prefix}/{direction}/lg_internal_bond_acc_{mode_name}": graph_breakdown["lg_internal_bond_acc"],
                f"{log_prefix}/{direction}/lg_internal_false_positive_error_ratio_{mode_name}": graph_breakdown["lg_internal_false_positive_error_ratio"],
                f"{log_prefix}/{direction}/lg_internal_bond_type_error_ratio_{mode_name}": graph_breakdown["lg_internal_bond_type_error_ratio"],
                f"{log_prefix}/{direction}/core_lg_cross_bond_acc_{mode_name}": graph_breakdown["core_lg_cross_bond_acc"],
            }
            if blind_ode:
                _wlog[f"{log_prefix}/{direction}/oracle_acc_{mode_name}"] = oracle_acc
                _wlog[f"{log_prefix}/{direction}/blind_acc_{mode_name}"] = blind_acc
            wandb.log(_wlog)
        _print_extra = ""
        if blind_ode:
            _print_extra = f" | oracle_acc = {oracle_acc:.4f} | blind_acc = {blind_acc:.4f}"
        print(
            f"[SMILES-Eval][{log_prefix}][{direction}][{mode_name}] "
            f"accuracy = {acc:.4f} | copy_src_acc = {copy_src_acc:.4f}{_print_extra}"
        )
        print(
            f"[SMILES-Eval][{log_prefix}][{direction}][{mode_name}] "
            f"element_acc = {graph_breakdown['element_acc']:.4f} | "
            f"core_internal_bond_acc = {graph_breakdown['core_internal_bond_acc']:.4f} | "
            f"lg_internal_bond_acc = {graph_breakdown['lg_internal_bond_acc']:.4f} | "
            f"core_lg_cross_bond_acc = {graph_breakdown['core_lg_cross_bond_acc']:.4f}"
        )
        print(
            f"[SMILES-Eval][{log_prefix}][{direction}][{mode_name}] "
            f"lg_internal_errors = {graph_breakdown['lg_internal_bond_wrong_total']} | "
            f"false_positive = {graph_breakdown['lg_internal_false_positive_error']} "
            f"({graph_breakdown['lg_internal_false_positive_error_ratio']:.4f}) | "
            f"false_negative = {graph_breakdown['lg_internal_false_negative_error']} "
            f"({graph_breakdown['lg_internal_false_negative_error_ratio']:.4f}) | "
            f"bond_type_error = {graph_breakdown['lg_internal_bond_type_error']} "
            f"({graph_breakdown['lg_internal_bond_type_error_ratio']:.4f})"
        )

        all_results[mode_name] = {
            "acc": acc,
            "copy_src_acc": copy_src_acc,
            "oracle_acc": oracle_acc,
            "blind_acc": blind_acc,
            "mode": mode_name,
            "direction": direction,
            "graph_breakdown": graph_breakdown,
            "element_stats": {
                "num_samples": int(stats_sample_cnt),
                "dummy_slot_total": int(dummy_slot_total),
                "dummy_wrong_total": int(dummy_wrong_total),
                "dummy_slot_acc": (
                    float((dummy_slot_total - dummy_wrong_total) / max(dummy_slot_total, 1))
                    if dummy_slot_total > 0 else 0.0
                ),
                "pred_length_mean": (
                    float(pred_length_sum / max(stats_sample_cnt, 1))
                    if stats_sample_cnt > 0 else 0.0
                ),
                "gt_length_mean": (
                    float(gt_length_sum / max(stats_sample_cnt, 1))
                    if stats_sample_cnt > 0 else 0.0
                ),
                "pred_dummy_count_mean": (
                    float(pred_dummy_count_sum / max(stats_sample_cnt, 1))
                    if stats_sample_cnt > 0 else 0.0
                ),
                "gt_dummy_count_mean": (
                    float(gt_dummy_count_sum / max(stats_sample_cnt, 1))
                    if stats_sample_cnt > 0 else 0.0
                ),
                "pred_length_hist": _hist_to_json(pred_length_hist),
                "gt_length_hist": _hist_to_json(gt_length_hist),
                "length_delta_hist": _hist_to_json(length_delta_hist),
                "pred_dummy_count_hist": _hist_to_json(pred_dummy_count_hist),
                "gt_dummy_count_hist": _hist_to_json(gt_dummy_count_hist),
                "dummy_count_delta_hist": _hist_to_json(dummy_count_delta_hist),
                "dummy_pred_element_hist": _hist_to_json(dummy_pred_element_hist),
                "dummy_gt_element_hist": _hist_to_json(dummy_gt_element_hist),
                "dummy_wrong_pred_element_hist": _hist_to_json(dummy_wrong_pred_element_hist),
                "dummy_wrong_gt_element_hist": _hist_to_json(dummy_wrong_gt_element_hist),
            },
        }

    return all_results


@torch.no_grad()
def evaluate_smiles_topn(
    model,
    dataloader,
    device,
    eval_modes=None,
    temperature: float = 0.7,
    max_batches: int = None,
    log_prefix: str = "val",
    epoch: int = None,
    disable_tqdm: bool = False,
    nfe: int = 5,
    ode_method: str = "heun",
    direction: str = "retro",
    top_n: int = 10,
    blind_ode_default: bool = False,
    zero_src_mask_start_default: bool = False,
):
    """Generative Top-N accuracy evaluation.

    Because ``dummy_noise_scale > 0`` each call to ``sample_structures`` draws a
    fresh Gaussian noise vector for the dummy (leaving-group) slots, producing a
    stochastically different reactant candidate.  We call the model ``top_n`` times
    per batch and collect one SMILES per sample per run.

    Metrics computed per mode
    ─────────────────────────
      Top-1 : ground-truth reactant == candidate generated in run 1
      Top-3 : ground-truth reactant ∈ {candidates from runs 1…3}
      Top-5 : ground-truth reactant ∈ {candidates from runs 1…5}

    All comparisons use canonical, achiral, atom-map-free SMILES fragment sets
    (same as evaluate_smiles) so ordering of multi-component reactant sets does
    not matter.

    Args:
        model        : FlowNERFModel (or DDP-wrapped).
        dataloader   : yields H5 or legacy batches with rxn_smiles.
        device       : torch.device.
        eval_modes   : list of mode dicts / mode-name strings (same format as evaluate_smiles).
        temperature  : decoder sampling temperature.
        max_batches  : cap the number of batches to evaluate (recommended — this is top_n× slower).
        log_prefix   : prefix for wandb keys.
        epoch        : current epoch (for wandb).
        disable_tqdm : suppress progress bar.
        nfe          : ODE function evaluations per sample.
        ode_method   : ODE solver ("heun", "rk4", …).
        direction    : "retro" or "forward".
        top_n        : number of stochastic samples to generate per product.

    Returns:
        dict[mode_name] → {"top1_acc": float, "top3_acc": float, "top5_acc": float}
    """
    base = model.module if hasattr(model, "module") else model
    base.eval()
    model.eval()
    direction = str(direction).lower()
    if direction not in {"forward", "retro"}:
        raise ValueError(f"direction must be 'forward' or 'retro', got {direction}")

    if eval_modes is None:
        eval_modes = ["ode_delta"]

    try:
        pool = ProcessPoolExecutor(2)
    except Exception as e:
        from concurrent.futures import ThreadPoolExecutor
        print(f"[WARN] ProcessPoolExecutor unavailable ({e}); fallback to ThreadPoolExecutor.")
        pool = ThreadPoolExecutor(2)

    all_results = {}

    for mode in eval_modes:
        mode_name, delta_source, input_mode, blind_ode = _parse_mode(
            mode, blind_ode_default=blind_ode_default
        )
        train_consistent = bool(mode.get("train_consistent", False)) if isinstance(mode, dict) else False
        zero_src_mask_start = (
            bool(mode.get("zero_src_mask_start", zero_src_mask_start_default))
            if isinstance(mode, dict)
            else bool(zero_src_mask_start_default)
        )

        hit_1 = 0
        hit_3 = 0
        hit_5 = 0
        cnt = 0

        pbar = tqdm(
            dataloader,
            desc=f"TopN-Eval({log_prefix},{mode_name},N={top_n})",
            disable=disable_tqdm,
        )

        for batch_idx, batch in enumerate(pbar):
            if max_batches is not None and batch_idx >= max_batches:
                break

            # ── Build tensors dict ───────────────────────────────────────────
            if isinstance(batch, dict) and ("src_element" in batch or "element" in batch):
                tensors = dict(batch)
                if "element" not in tensors:
                    tensors["element"] = tensors["src_element"]
                if "src_mask" not in tensors:
                    tensors["src_mask"] = (tensors["src_element"] == 0)
                if "tgt_mask" not in tensors:
                    tensors["tgt_mask"] = (tensors["tgt_element"] == 0)
            else:
                tensors = {}
                for k, v in batch.reactant.data.items():
                    tensors[k] = v

            element_src = tensors.get("src_element", tensors["element"])
            src_mask = tensors["src_mask"]
            B, L = element_src.shape
            cnt += B

            tensors_gpu = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in tensors.items()
            }

            # ── Ground-truth SMILES ──────────────────────────────────────────
            rxn_smiles_batch = tensors.get("rxn_smiles", [""] * B)
            if isinstance(rxn_smiles_batch, (str, bytes)):
                rxn_smiles_batch = [rxn_smiles_batch] * B
            elif not isinstance(rxn_smiles_batch, (list, tuple)):
                rxn_smiles_batch = [str(rxn_smiles_batch)] * B

            gt_frag_sets = []
            for i in range(B):
                rxn_i = rxn_smiles_batch[i] if i < len(rxn_smiles_batch) else ""
                reactant_smiles, product_smiles = _split_reaction_smiles(rxn_i)
                raw_gt = reactant_smiles if direction == "retro" else product_smiles
                gt_set, _ = _smiles_frag_set(raw_gt)
                gt_frag_sets.append(gt_set)

            # ── Sample top_n times ───────────────────────────────────────────
            # all_pred_frag_sets[b][n] = fragment set for sample b, run n
            all_pred_frag_sets = [[] for _ in range(B)]

            for _n in range(top_n):
                sample_out = _call_sample_structures(
                    model=base,
                    tensors_gpu=tensors_gpu,
                    delta_source=delta_source,
                    input_mode=input_mode,
                    temperature=temperature,
                    nfe=nfe,
                    ode_method=ode_method,
                    direction=direction,
                    blind_ode=blind_ode,
                    train_consistent=train_consistent,
                    zero_src_mask_start=zero_src_mask_start,
                )

                if direction == "retro" and "element" in sample_out:
                    eval_element = sample_out["element"].cpu()
                else:
                    eval_element = element_src.cpu()
                src_element_for_filter = (
                    tensors["tgt_element"] if direction == "retro" else tensors.get("src_element", tensors["element"])
                ).cpu()

                pred_bond   = sample_out["bond"].cpu()
                pred_aroma  = sample_out["aroma"].cpu()
                pred_charge = sample_out["charge"].cpu()

                arg_list = [
                    (
                        eval_element[j],
                        None if blind_ode else src_mask[j],
                        pred_bond[j],
                        pred_aroma[j],
                        pred_charge[j],
                        None,
                        src_element_for_filter[j],
                    )
                    for j in range(B)
                ]
                pred_results = list(pool.map(result2mol, arg_list, chunksize=16))

                for j, item in enumerate(pred_results):
                    pred_set, _ = _smiles_frag_set(item[1])
                    all_pred_frag_sets[j].append(pred_set)

            # ── Count hits ──────────────────────────────────────────────────
            for j in range(B):
                gt = gt_frag_sets[j]
                if not gt:
                    # No ground truth available; skip to avoid inflating denom.
                    cnt -= 1
                    continue
                preds = all_pred_frag_sets[j]  # length = top_n

                # Retro: exact fragment-set equality; Forward: subset match
                def _match(pred_set):
                    if direction == "retro":
                        return pred_set == gt
                    return gt.issubset(pred_set)

                if len(preds) >= 1 and _match(preds[0]):
                    hit_1 += 1
                if any(_match(p) for p in preds[:3]):
                    hit_3 += 1
                if any(_match(p) for p in preds[:5]):
                    hit_5 += 1

            if cnt > 0:
                pbar.set_postfix(top1=f"{hit_1/cnt:.3f}", top5=f"{hit_5/cnt:.3f}")

        # ── Final metrics ────────────────────────────────────────────────────
        top1_acc = (hit_1 / cnt) if cnt > 0 else 0.0
        top3_acc = (hit_3 / cnt) if cnt > 0 else 0.0
        top5_acc = (hit_5 / cnt) if cnt > 0 else 0.0

        print(
            f"[TopN-Eval][{log_prefix}][{direction}][{mode_name}] "
            f"Top-1={top1_acc:.4f} | Top-3={top3_acc:.4f} | Top-5={top5_acc:.4f}  "
            f"(N={top_n}, batches={batch_idx+1})"
        )

        if wandb.run is not None:
            wandb.log({
                f"{log_prefix}/{direction}/top1_acc_{mode_name}": top1_acc,
                f"{log_prefix}/{direction}/top3_acc_{mode_name}": top3_acc,
                f"{log_prefix}/{direction}/top5_acc_{mode_name}": top5_acc,
                "epoch": epoch,
            })

        all_results[mode_name] = {
            "top1_acc": top1_acc,
            "top3_acc": top3_acc,
            "top5_acc": top5_acc,
        }

    return all_results
