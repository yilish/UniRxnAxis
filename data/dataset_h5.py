import os

import torch
from torch.utils.data import Dataset
import h5py
import numpy as np

class UniRxnFlowH5Dataset(Dataset):
    def __init__(
        self,
        h5_path: str,
        load_delta_b: bool = False,
        load_rxn_smiles: bool = True,
        h5_preload_mode: str = "none",
        h5_rdcc_mb: int = 256,
        h5_rdcc_nslots: int = 1_000_003,
        h5_swmr: bool = True,
        h5_disable_locking: bool = True,
    ):
        """
        极简 HDF5 Dataset。
        初始化时只读取数据长度，不保持文件句柄，完美兼容多进程 DataLoader。
        """
        self.h5_path = h5_path
        self.load_delta_b = bool(load_delta_b)
        self.load_rxn_smiles = bool(load_rxn_smiles)
        self.h5_preload_mode = str(h5_preload_mode or "none").lower()
        self.h5_file = None  # 留空，等 worker 启动后在 __getitem__ 中懒加载
        self._cache = None
        self.h5_rdcc_nbytes = int(max(1, h5_rdcc_mb)) * 1024 * 1024
        self.h5_rdcc_nslots = int(max(1024, h5_rdcc_nslots))
        self.h5_swmr = bool(h5_swmr)
        self.h5_disable_locking = bool(h5_disable_locking)

        if self.h5_disable_locking:
            # Shared filesystems often serialize metadata locking aggressively.
            os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

        # 快速探测一下数据集大小和可选字段
        with h5py.File(self.h5_path, 'r') as f:
            self.length   = f['rxn_type'].shape[0]
            self.has_mask = 'loss_mask' in f   # [BUG-FIX 1] loss_mask 是可选字段
            self.has_delta_b = 'delta_B' in f
            self.has_rxn_smiles = 'rxn_smiles' in f
            if self.h5_preload_mode == "rank_ram":
                self._cache = self._preload_into_ram(f)
            elif self.h5_preload_mode not in {"none", "off", "false", "0"}:
                raise ValueError(
                    f"Unsupported h5_preload_mode={self.h5_preload_mode!r}. "
                    "Expected one of: none | rank_ram"
                )

    def __len__(self) -> int:
        return self.length

    def _preload_into_ram(self, f: h5py.File) -> dict:
        """
        Preload required datasets once per rank into host RAM.
        On Linux DataLoader's default `fork` workers will share these pages
        read-only via copy-on-write, so workers no longer hit HDF5 in steady-state.
        """
        cache = {
            'rxn_type': np.asarray(f['rxn_type'][...]),
            'src_element': np.asarray(f['src_element'][...]),
            'src_charge': np.asarray(f['src_charge'][...]),
            'src_aroma': np.asarray(f['src_aroma'][...]),
            'src_bond': np.asarray(f['src_bond'][...]),
            'tgt_element': np.asarray(f['tgt_element'][...]),
            'tgt_charge': np.asarray(f['tgt_charge'][...]),
            'tgt_aroma': np.asarray(f['tgt_aroma'][...]),
            'tgt_bond': np.asarray(f['tgt_bond'][...]),
        }
        if self.has_mask:
            cache['loss_mask'] = np.asarray(f['loss_mask'][...], dtype=np.bool_)
        if self.load_delta_b and self.has_delta_b:
            cache['delta_B'] = np.asarray(f['delta_B'][...])
        if self.load_rxn_smiles and self.has_rxn_smiles:
            cache['rxn_smiles'] = np.asarray(f['rxn_smiles'].asstr()[...], dtype=object)
        return cache

    def __getitem__(self, idx: int) -> dict:
        if self._cache is not None:
            cache = self._cache

            item = {
                'rxn_type': torch.as_tensor(cache['rxn_type'][idx]),
                'src_element': torch.from_numpy(cache['src_element'][idx]),
                'src_charge': torch.from_numpy(cache['src_charge'][idx]),
                'src_aroma': torch.from_numpy(cache['src_aroma'][idx]),
                'src_bond': torch.from_numpy(cache['src_bond'][idx]),
                'tgt_element': torch.from_numpy(cache['tgt_element'][idx]),
                'tgt_charge': torch.from_numpy(cache['tgt_charge'][idx]),
                'tgt_aroma': torch.from_numpy(cache['tgt_aroma'][idx]),
                'tgt_bond': torch.from_numpy(cache['tgt_bond'][idx]),
            }

            if self.has_mask:
                item['loss_mask'] = torch.from_numpy(cache['loss_mask'][idx]).bool()
            if self.load_delta_b and self.has_delta_b:
                item['delta_B'] = torch.from_numpy(cache['delta_B'][idx])
            if self.load_rxn_smiles and self.has_rxn_smiles:
                item['rxn_smiles'] = cache['rxn_smiles'][idx]
            return item

        # 【核心技巧】多进程 worker 第一次被分配任务时，自己单独打开一个文件句柄
        if self.h5_file is None:
            open_kwargs = {
                "mode": "r",
                "rdcc_nbytes": self.h5_rdcc_nbytes,
                "rdcc_nslots": self.h5_rdcc_nslots,
            }
            if self.h5_swmr:
                open_kwargs["libver"] = "latest"
                open_kwargs["swmr"] = True
            if self.h5_disable_locking:
                open_kwargs["locking"] = False
            try:
                self.h5_file = h5py.File(self.h5_path, **open_kwargs)
            except (TypeError, ValueError) as e:
                # Older h5py/HDF5 stacks may reject `locking=...` even if h5py
                # accepts the keyword, so retry without it.
                if "locking" not in open_kwargs:
                    raise
                open_kwargs.pop("locking", None)
                try:
                    self.h5_file = h5py.File(self.h5_path, **open_kwargs)
                except Exception:
                    raise e

        f = self.h5_file

        def _to_tensor(x):
            # h5py returns numpy scalar/ndarray; from_numpy avoids an extra copy.
            if isinstance(x, np.ndarray):
                return torch.from_numpy(x)
            return torch.as_tensor(x)

        # 直接切片读取，转为 Tensor。
        # 保持 H5 原始 dtype，减少 worker 端 dtype 转换开销；
        # 类型转换尽量推迟到模型侧在 GPU 上完成。
        item = {
            # 类别与条件
            'rxn_type':    _to_tensor(f['rxn_type'][idx]),

            # Source (Reactant 端)
            'src_element': _to_tensor(f['src_element'][idx]),
            'src_charge':  _to_tensor(f['src_charge'][idx]),
            'src_aroma':   _to_tensor(f['src_aroma'][idx]),
            'src_bond':    _to_tensor(f['src_bond'][idx]),

            # Target (Product 端)
            'tgt_element': _to_tensor(f['tgt_element'][idx]),
            'tgt_charge':  _to_tensor(f['tgt_charge'][idx]),
            'tgt_aroma':   _to_tensor(f['tgt_aroma'][idx]),
            'tgt_bond':    _to_tensor(f['tgt_bond'][idx]),
        }

        # [BUG-FIX 1] loss_mask 是可选字段（新版 schema 未写入）
        if self.has_mask:
            item['loss_mask'] = _to_tensor(f['loss_mask'][idx]).bool()

        # delta_B is optional and unused in the current training forward.
        if self.load_delta_b and self.has_delta_b:
            item['delta_B'] = _to_tensor(f['delta_B'][idx])

        if self.load_rxn_smiles and self.has_rxn_smiles:
            raw = f['rxn_smiles'][idx]
            item['rxn_smiles'] = raw if isinstance(raw, str) else raw.decode('utf-8')

        return item
