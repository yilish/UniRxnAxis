from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.distributed as dist
from rdkit import RDLogger
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from train_urf import (
    _extract_model_state_dict,
    _strip_known_prefixes,
    _to_jsonable,
    build_urf_model,
    cleanup_distributed,
    init_distributed,
    is_main_process,
    load_config,
    run_eval_urf,
)


RDLogger.DisableLog("rdApp.*")


def load_model_checkpoint(
    checkpoint_path: Path,
    model,
    *,
    strict: bool = False,
) -> Dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict, source_key = _extract_model_state_dict(checkpoint)
    state_dict, prefix_action = _strip_known_prefixes(state_dict)
    missing, unexpected = model.load_state_dict(state_dict, strict=bool(strict))
    return {
        "source_key": source_key,
        "prefix_action": prefix_action,
        "missing": list(missing),
        "unexpected": list(unexpected),
        "epoch": int(checkpoint.get("epoch", -1)),
    }


def save_eval_summary(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(payload), f, indent=2, ensure_ascii=False)


def _build_full_eval_loader(eval_loader: DataLoader) -> DataLoader:
    num_workers = int(getattr(eval_loader, "num_workers", 0))
    kwargs: Dict[str, Any] = {
        "batch_size": int(getattr(eval_loader, "batch_size", 1)),
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": bool(getattr(eval_loader, "pin_memory", False)),
        "drop_last": False,
        "persistent_workers": bool(getattr(eval_loader, "persistent_workers", False)),
    }
    if num_workers > 0:
        prefetch_factor = getattr(eval_loader, "prefetch_factor", None)
        if prefetch_factor is not None:
            kwargs["prefetch_factor"] = int(prefetch_factor)
    collate_fn = getattr(eval_loader, "collate_fn", None)
    if collate_fn is not None:
        kwargs["collate_fn"] = collate_fn
    return DataLoader(eval_loader.dataset, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description="URF v1 evaluation")
    parser.add_argument("--config", type=Path, default=Path("configs/urf_joint_v1.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--strict", action="store_true", help="strict checkpoint loading")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional metrics output path (default: <ckpt_dir>/urf_eval_summary.json)",
    )
    parser.add_argument("--ddp", action="store_true", help="use DDP dataloader partitioning")
    args = parser.parse_args()

    from utils.data_utils import build_dataloaders

    ddp_on, rank, world_size, local_rank = init_distributed()
    cfg = load_config(args.config)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    data_ddp = bool(ddp_on or args.ddp)
    _, eval_loader, _ = build_dataloaders(cfg, data_ddp)
    if ddp_on and is_main_process() and isinstance(getattr(eval_loader, "sampler", None), DistributedSampler):
        eval_loader = _build_full_eval_loader(eval_loader)
        logging.info("[Eval] rank0 rebuilt non-partitioned eval loader under DDP.")

    model = build_urf_model(cfg, device)
    ckpt_info = load_model_checkpoint(args.checkpoint, model, strict=bool(args.strict))

    if is_main_process():
        logging.info(
            "[Checkpoint] loaded "
            f"(path={args.checkpoint}, source_key={ckpt_info['source_key']}, "
            f"prefix_action={ckpt_info['prefix_action']}, missing={len(ckpt_info['missing'])}, "
            f"unexpected={len(ckpt_info['unexpected'])}, epoch={ckpt_info['epoch']})"
        )

    eval_epoch = max(0, int(ckpt_info.get("epoch", -1)))
    payload = None
    if is_main_process():
        payload = run_eval_urf(
            base_model=model,
            eval_loader=eval_loader,
            device=device,
            cfg=cfg,
            epoch=eval_epoch,
            exp_dir=None,
        )

        output_path = args.output
        if output_path is None:
            output_path = args.checkpoint.resolve().parent / "urf_eval_summary.json"

        summary = {
            "config": str(args.config),
            "checkpoint": str(args.checkpoint),
            "checkpoint_info": ckpt_info,
            "metrics": payload,
        }
        save_eval_summary(output_path, summary)
        logging.info(f"[Eval] saved summary: {output_path}")

    if ddp_on:
        dist.barrier()
    cleanup_distributed()


if __name__ == "__main__":
    main()
