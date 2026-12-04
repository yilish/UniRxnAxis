from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import shutil
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.distributed as dist
import yaml
from rdkit import RDLogger
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from models.urf_model import AdapterConfig, DecoderConfig, ReactionClassConfig, SimpleArgs, URFModel
from utils.save_checkpoint import save_checkpoint
from utils.seed import set_seed

try:
    import wandb  # type: ignore
    WANDB_AVAILABLE = True
except Exception as e:  # pragma: no cover - runtime compatibility fallback
    WANDB_AVAILABLE = False

    class _WandbStub:
        run = None

        def init(self, *args, **kwargs):
            logging.warning(f"[Wandb] disabled due to import error: {e}")
            return None

        def log(self, *args, **kwargs):
            return None

        def finish(self):
            return None

    wandb = _WandbStub()  # type: ignore


RDLogger.DisableLog("rdApp.*")


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_dist() else 0


def is_main_process() -> bool:
    return get_rank() == 0


def unwrap_model(m):
    return m.module if hasattr(m, "module") else m


def init_distributed():
    if "RANK" not in os.environ:
        return False, 0, 1, 0
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        try:
            dist.init_process_group(
                backend="nccl",
                init_method="env://",
                device_id=torch.device("cuda", local_rank),
            )
        except TypeError:
            # Backward-compatible fallback for older torch versions.
            dist.init_process_group(backend="nccl", init_method="env://")
    else:
        dist.init_process_group(backend="gloo", init_method="env://")
    dist.barrier()
    return True, rank, world_size, local_rank


def cleanup_distributed():
    if is_dist():
        dist.barrier()
        dist.destroy_process_group()


def _batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = {
        k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }
    if "src_mask" not in out and "src_element" in out:
        out["src_mask"] = out["src_element"].eq(0)
    if "tgt_mask" not in out and "tgt_element" in out:
        out["tgt_mask"] = out["tgt_element"].eq(0)
    return out


def _legacy_batch_to_flat(batch, device: torch.device) -> Dict[str, Any]:
    r = batch.reactant.data if hasattr(batch.reactant, "data") else batch.reactant
    c = batch.condition.data if hasattr(batch.condition, "data") else batch.condition
    flat = {}
    for k, v in r.items():
        flat[k] = v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
    for k, v in c.items():
        flat[k] = v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
    flat["product_latent"] = batch.product_latent.to(device, non_blocking=True)
    flat["product_token"] = batch.product_token.to(device, non_blocking=True)
    if "element" not in flat and "src_element" in flat:
        flat["element"] = flat["src_element"]
    if "src_mask" not in flat and "src_element" in flat:
        flat["src_mask"] = flat["src_element"].eq(0)
    if "tgt_mask" not in flat and "tgt_element" in flat:
        flat["tgt_mask"] = flat["tgt_element"].eq(0)
    return flat


def _resolve_amp_dtype(name: str):
    mode = str(name or "bf16").lower()
    if mode in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if mode in {"fp16", "float16", "half"}:
        return torch.float16
    raise ValueError(f"Unknown train.amp_dtype={name!r}. Expected one of: bf16 | fp16")


def _build_full_eval_loader(eval_loader: DataLoader) -> DataLoader:
    """Rebuild a non-partitioned eval loader from an existing loader."""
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


def _register_initial_lrs(optimizer: torch.optim.Optimizer) -> None:
    for group in optimizer.param_groups:
        if "initial_lr" not in group:
            group["initial_lr"] = float(group["lr"])


def _build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    train_cfg: Dict[str, Any],
    *,
    num_epochs: int,
) -> tuple[Optional[torch.optim.lr_scheduler.LRScheduler], Dict[str, Any]]:
    cfg = train_cfg.get("lr_scheduler", {}) or {}
    sch_type = str(cfg.get("type", "none")).lower()
    if sch_type in {"", "none", "off", "false", "0"}:
        return None, {"type": "none"}

    warmup_epochs = max(0, int(cfg.get("warmup_epochs", 0)))
    warmup_start_factor = float(cfg.get("warmup_start_factor", 0.1))
    warmup_start_factor = min(1.0, max(1e-4, warmup_start_factor))
    gamma = float(cfg.get("gamma", 0.5))
    min_lr = float(cfg.get("min_lr", 0.0))

    if sch_type == "cosine":
        decay_epochs = max(1, int(num_epochs) - warmup_epochs)
        main_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=decay_epochs,
            eta_min=min_lr,
        )
        info = {
            "type": "cosine",
            "warmup_epochs": int(warmup_epochs),
            "warmup_start_factor": float(warmup_start_factor),
            "t_max": int(decay_epochs),
            "min_lr": float(min_lr),
        }
    elif sch_type == "step":
        step_size = max(1, int(cfg.get("step_size", 50)))
        main_sched = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=step_size,
            gamma=gamma,
        )
        info = {
            "type": "step",
            "warmup_epochs": int(warmup_epochs),
            "warmup_start_factor": float(warmup_start_factor),
            "step_size": int(step_size),
            "gamma": float(gamma),
        }
    elif sch_type in {"multistep", "multi_step"}:
        raw_milestones = cfg.get("milestones", [100, 200])
        milestones = sorted({int(x) for x in raw_milestones if int(x) > 0})
        if not milestones:
            milestones = [max(1, int(num_epochs) // 2)]
        main_sched = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=milestones,
            gamma=gamma,
        )
        info = {
            "type": "multistep",
            "warmup_epochs": int(warmup_epochs),
            "warmup_start_factor": float(warmup_start_factor),
            "milestones": milestones,
            "gamma": float(gamma),
        }
    else:
        raise ValueError(
            f"Unsupported train.lr_scheduler.type={sch_type!r}. "
            "Expected one of: none | cosine | step | multistep"
        )

    if warmup_epochs > 0:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=warmup_start_factor,
            end_factor=1.0,
            total_iters=warmup_epochs,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_sched, main_sched],
            milestones=[warmup_epochs],
        )
    else:
        scheduler = main_sched

    return scheduler, info


class CudaBatchPrefetcher:
    """Overlap CPU dataloader work and H2D copies with GPU compute."""

    def __init__(self, dataloader: DataLoader, device: torch.device) -> None:
        self._iter = iter(dataloader)
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.next_batch = None
        self._preload()

    def _move_to_device(self, batch: Any) -> Dict[str, Any]:
        if "src_element" in batch or "element" in batch:
            return _batch_to_device(batch, self.device)
        return _legacy_batch_to_flat(batch, self.device)

    def _preload(self) -> None:
        try:
            batch = next(self._iter)
        except StopIteration:
            self.next_batch = None
            return
        with torch.cuda.stream(self.stream):
            self.next_batch = self._move_to_device(batch)

    def __iter__(self):
        return self

    def __next__(self) -> Dict[str, Any]:
        torch.cuda.current_stream(self.device).wait_stream(self.stream)
        batch = self.next_batch
        if batch is None:
            raise StopIteration
        self._preload()
        return batch


def load_config(path: Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_experiment(cfg: Dict[str, Any]) -> Path:
    base_dir = Path(cfg.get("experiment", {}).get("output_dir", "experiments"))
    base_dir.mkdir(exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    exp_name = cfg.get("experiment", {}).get("name", "unnamed")
    exp_dir = base_dir / f"{timestamp}_{exp_name}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    with (exp_dir / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    with (exp_dir / "cmd.txt").open("w", encoding="utf-8") as f:
        f.write(" ".join(sys.argv) + "\n")
    return exp_dir


def setup_logging(exp_dir: Path) -> None:
    log_file = exp_dir / "train.log"
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    for h in list(logger.handlers):
        logger.removeHandler(h)
    formatter = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(fh)
    logger.addHandler(ch)


def save_model_summary(exp_dir: Path, model: torch.nn.Module) -> None:
    with (exp_dir / "model.txt").open("w", encoding="utf-8") as f:
        f.write(str(model) + "\n")


def save_wandb_info(exp_dir: Path) -> None:
    run = getattr(wandb, "run", None)
    if run is None:
        return
    info = {
        "project": getattr(run, "project", None),
        "entity": getattr(run, "entity", None),
        "name": getattr(run, "name", None),
        "id": getattr(run, "id", None),
        "url": getattr(run, "url", None),
    }
    with (exp_dir / "wandb_run.txt").open("w", encoding="utf-8") as f:
        f.write("\n".join(f"{k}: {v}" for k, v in info.items()) + "\n")


def snapshot_code(exp_dir: Path, root_dir: Path) -> None:
    code_dir = exp_dir / "code"
    code_dir.mkdir(exist_ok=True)
    src_train = root_dir / "train_urf.py"
    if src_train.is_file():
        shutil.copy2(src_train, code_dir / "train_urf.py")
    src_eval = root_dir / "eval_urf.py"
    if src_eval.is_file():
        shutil.copy2(src_eval, code_dir / "eval_urf.py")
    for sub in ("models", "utils", "configs"):
        src = root_dir / sub
        dst = code_dir / sub
        if src.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)


def _extract_model_state_dict(checkpoint: Any) -> tuple[dict, str]:
    if isinstance(checkpoint, dict):
        for key in ("model_state", "state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key], key
        if checkpoint and all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
            return checkpoint, "raw"
    raise ValueError("Checkpoint does not contain a recognized model state dict.")


def _strip_known_prefixes(state_dict: dict) -> tuple[dict, str]:
    prefixes = ["module.", "_orig_mod.", "base.", "model."]
    cleaned = dict(state_dict)
    actions = []
    for prefix in prefixes:
        if any(k.startswith(prefix) for k in cleaned.keys()):
            trial = {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in cleaned.items()}
            if len(set(trial.keys())) == len(cleaned):
                cleaned = trial
                actions.append(prefix.rstrip("."))
    action_str = " -> ".join(actions) if actions else "none"
    return cleaned, action_str


def load_partial_checkpoint_init(
    checkpoint_path: Path,
    model,
    *,
    strict: bool = False,
) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict, source_key = _extract_model_state_dict(checkpoint)
    state_dict, prefix_action = _strip_known_prefixes(state_dict)

    base_model = unwrap_model(model)
    missing_keys, unexpected_keys = base_model.load_state_dict(state_dict, strict=bool(strict))

    return {
        "source_key": source_key,
        "prefix_action": prefix_action,
        "missing_keys": list(missing_keys),
        "unexpected_keys": list(unexpected_keys),
    }


def load_checkpoint_for_resume(
    checkpoint_path: Path,
    model,
    optimizer,
    device: torch.device,
) -> tuple[int, Optional[dict]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict, source_key = _extract_model_state_dict(checkpoint)
    state_dict, prefix_action = _strip_known_prefixes(state_dict)

    missing_keys, unexpected_keys = unwrap_model(model).load_state_dict(state_dict, strict=False)
    if is_main_process():
        logging.info(
            f"[Resume] model loaded (source_key={source_key}, prefix_action={prefix_action}, "
            f"missing={len(missing_keys)}, unexpected={len(unexpected_keys)})"
        )

    if "optimizer_state" in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            if is_main_process():
                logging.info("[Resume] optimizer state loaded.")
        except Exception as e:
            if is_main_process():
                logging.warning(f"[Resume] failed to load optimizer state: {e}")
    else:
        if is_main_process():
            logging.warning("[Resume] optimizer_state not found in checkpoint.")

    start_epoch = int(checkpoint.get("epoch", -1)) + 1
    checkpoint_cfg = checkpoint.get("config", None)
    return start_epoch, checkpoint_cfg


def _to_jsonable(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _to_jsonable(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_to_jsonable(x) for x in v]
    if isinstance(v, torch.Tensor):
        if v.numel() == 1:
            return float(v.item())
        return v.detach().cpu().tolist()
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    return str(v)


def _build_eval_modes(eval_cfg: Dict[str, Any]) -> list:
    modes = eval_cfg.get("decoder_eval_modes", None)
    if modes:
        return list(modes)
    return [
        {"name": "tf_blind", "delta_source": "tf", "input_mode": "fuse", "blind_ode": True},
        {"name": "urf_blind", "delta_source": "urf", "input_mode": "fuse", "blind_ode": True},
    ]


def _validate_eval_modes(modes: list) -> None:
    supported = {"tf", "urf", "enc"}
    for mode in modes:
        if isinstance(mode, dict):
            ds = mode.get("delta_source", None)
            if ds is None:
                name = str(mode.get("name", "")).lower()
                if name.endswith("_blind"):
                    ds = name[:-6]
                else:
                    ds = name
        else:
            ds = str(mode)
        ds = str(ds).lower()
        if ds not in supported:
            raise ValueError(
                f"Unsupported eval delta_source={ds!r}. URF eval supports only {sorted(supported)}."
            )


@torch.no_grad()
def run_eval_urf(
    base_model: URFModel,
    eval_loader: DataLoader,
    device: torch.device,
    cfg: Dict[str, Any],
    *,
    epoch: int,
    exp_dir: Optional[Path],
) -> Dict[str, Any]:
    from utils.data_utils import evaluate_smiles

    eval_cfg = cfg.get("eval", {})
    eval_modes = _build_eval_modes(eval_cfg)
    _validate_eval_modes(eval_modes)
    max_eval_batches = eval_cfg.get("max_batches", None)
    blind_ode_default = bool(eval_cfg.get("blind_ode_default", True))

    per_direction: Dict[str, Any] = {}
    for direction in ("forward", "retro"):
        per_direction[direction] = evaluate_smiles(
            model=base_model,
            dataloader=eval_loader,
            device=device,
            eval_modes=eval_modes,
            temperature=0.7,
            max_batches=max_eval_batches,
            log_prefix=f"val_{direction}",
            num_examples=8,
            epoch=epoch,
            tag=f"val_{direction}",
            disable_tqdm=False,
            ode_method="heun",
            direction=direction,
            blind_ode_default=blind_ode_default,
            zero_src_mask_start_default=False,
        )

    overall: Dict[str, float] = {}
    mode_names = set(per_direction["forward"].keys()) | set(per_direction["retro"].keys())
    for mode_name in mode_names:
        f_md = per_direction["forward"].get(mode_name, {})
        r_md = per_direction["retro"].get(mode_name, {})
        if isinstance(f_md, dict) and isinstance(r_md, dict) and ("acc" in f_md) and ("acc" in r_md):
            overall[f"{mode_name}/acc_mean"] = 0.5 * (float(f_md["acc"]) + float(r_md["acc"]))

    metrics_payload = {
        "epoch": int(epoch),
        "overall": overall,
        "forward": per_direction["forward"],
        "retro": per_direction["retro"],
    }

    if exp_dir is not None:
        metrics_dir = exp_dir / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = metrics_dir / f"urf_eval_epoch_{int(epoch):04d}.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(_to_jsonable(metrics_payload), f, indent=2, ensure_ascii=False)
        logging.info(f"[Eval] saved per-direction metrics: {metrics_path}")

    if wandb.run is not None and is_main_process():
        log_dict = {"epoch": int(epoch)}
        for direction, md_all in per_direction.items():
            for mode_name, md in md_all.items():
                if isinstance(md, dict):
                    for key in ("acc", "copy_src_acc", "oracle_acc", "blind_acc"):
                        if key in md:
                            log_dict[f"acc/{direction}_{mode_name}_{key}"] = float(md[key])
        for k, v in overall.items():
            log_dict[f"acc/overall_{k}"] = float(v)
        wandb.log(log_dict)

    if is_main_process():
        logging.info(f"[Eval][Epoch {epoch}] overall: {overall}")
        for direction in ("forward", "retro"):
            quick = {
                m: md.get("acc", None)
                for m, md in per_direction[direction].items()
                if isinstance(md, dict)
            }
            logging.info(f"[Eval][Epoch {epoch}] {direction}: {quick}")

    return metrics_payload


def build_urf_model(cfg: Dict[str, Any], device: torch.device) -> URFModel:
    model_cfg = cfg.get("model", {})
    urf_cfg = model_cfg.get("urf", {}) or {}
    dec_cfg = model_cfg.get("decoder", {}) or {}
    adp_cfg = model_cfg.get("adapter", {}) or {}
    rxn_cls_cfg = model_cfg.get("rxn_class", {}) or {}

    decoder_cfg = DecoderConfig(
        delta_source=str(dec_cfg.get("delta_source", "urf")),
        input_mode=str(dec_cfg.get("input_mode", "fuse")),
    )
    adapter_cfg = AdapterConfig(
        enabled=bool(adp_cfg.get("enabled", True)),
        type=str(adp_cfg.get("type", "attention")),
        hidden_dim=adp_cfg.get("hidden_dim", None),
        num_layers=int(adp_cfg.get("num_layers", 1)),
        dropout=float(adp_cfg.get("dropout", 0.1)),
        num_heads=int(adp_cfg.get("num_heads", 8)),
        debug_stats=bool(adp_cfg.get("debug_stats", False)),
    )
    reaction_class_cfg = ReactionClassConfig(
        enabled=bool(rxn_cls_cfg.get("enabled", False)),
        conditioning_type=str(
            rxn_cls_cfg.get("conditioning_type", rxn_cls_cfg.get("mode", "bias"))
        ),
        num_classes=int(rxn_cls_cfg.get("num_classes", 10)),
        embedding_dim=rxn_cls_cfg.get("embedding_dim", None),
        token_dim=rxn_cls_cfg.get("token_dim", None),
        token_position=str(rxn_cls_cfg.get("token_position", "prepend")),
        inject_encoder=bool(rxn_cls_cfg.get("inject_encoder", False)),
        inject_urf=bool(rxn_cls_cfg.get("inject_urf", True)),
        inject_decoder=bool(rxn_cls_cfg.get("inject_decoder", True)),
        share_token_proj=bool(rxn_cls_cfg.get("share_token_proj", False)),
        strict_missing=bool(rxn_cls_cfg.get("strict_missing", True)),
        debug_stats=bool(rxn_cls_cfg.get("debug_stats", False)),
    )

    model = URFModel(
        latent_dim=int(model_cfg.get("latent_dim", 256)),
        time_embed_dim=int(model_cfg.get("time_embed_dim", 64)),
        ntoken=int(model_cfg.get("ntoken", 128)),
        args=SimpleArgs(),
        flow_weight=float(model_cfg.get("flow_weight", 0.1)),
        decoder_cfg=decoder_cfg,
        backbone_dropout=float(model_cfg.get("backbone_dropout", 0.1)),
        flow_train_dummy_slots=int(model_cfg.get("flow_train_dummy_slots", 20)),
        pretrain_bond_tgt_mask_mode=str(model_cfg.get("pretrain_bond_tgt_mask_mode", "target_valid")),
        pretrain_bond_cc_weight=float(model_cfg.get("pretrain_bond_cc_weight", 1.0)),
        pretrain_bond_cd_weight=float(model_cfg.get("pretrain_bond_cd_weight", 1.0)),
        pretrain_bond_dd_weight=float(model_cfg.get("pretrain_bond_dd_weight", 1.0)),
        pretrain_bond_dd_positive_weight=float(model_cfg.get("pretrain_bond_dd_positive_weight", 1.0)),
        dummy_element_zero_weight=float(model_cfg.get("dummy_element_zero_weight", 1.0)),
        decoder_use_direction=bool(model_cfg.get("decoder_use_direction", True)),
        decoder_direction_scale=float(model_cfg.get("decoder_direction_scale", 0.1)),
        urf_num_steps=int(urf_cfg.get("num_steps", 4)),
        urf_direction_condition=str(urf_cfg.get("direction_condition", "embedding")),
        urf_share_parameters=bool(urf_cfg.get("share_parameters", True)),
        urf_hidden_dim=urf_cfg.get("hidden_dim", None),
        urf_num_layers=int(urf_cfg.get("num_layers", 2)),
        urf_nhead=int(urf_cfg.get("nhead", 8)),
        urf_dropout=float(urf_cfg.get("dropout", 0.0)),
        bond_decoder_depth=int(model_cfg.get("bond_decoder_depth", 3)),
        bond_decoder_ff_mult=int(model_cfg.get("bond_decoder_ff_mult", 2)),
        adapter_cfg=adapter_cfg,
        reaction_class_cfg=reaction_class_cfg,
    ).to(device)
    return model


def train_one_epoch_urf(
    model,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    epoch: int,
    log_interval: int,
    wandb_log_interval: int,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    grad_scaler: Optional[torch.cuda.amp.GradScaler],
    grad_clip_norm: float,
    forward_ratio: float,
    retro_ratio: float,
    lambda_forward: float,
    lambda_retro: float,
    lambda_cycle: float,
    cuda_prefetch: bool,
) -> None:
    model.train()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    for n, p in model.named_parameters():
        if p.requires_grad:
            setattr(p, "_debug_name", n)
    use_prefetch = bool(cuda_prefetch and device.type == "cuda")
    iterator = CudaBatchPrefetcher(dataloader, device) if use_prefetch else dataloader
    skipped_nonfinite = 0

    for step, batch in enumerate(iterator):
        if not use_prefetch:
            if "src_element" in batch or "element" in batch:
                batch = _batch_to_device(batch, device)
            else:
                batch = _legacy_batch_to_flat(batch, device)

        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=True)
            if bool(amp_enabled) and device.type == "cuda"
            else nullcontext()
        )

        with amp_ctx:
            outputs = model(
                batch,
                joint=True,
                forward_ratio=float(forward_ratio),
                retro_ratio=float(retro_ratio),
                lambda_forward=float(lambda_forward),
                lambda_retro=float(lambda_retro),
                lambda_cycle=float(lambda_cycle),
            )
            loss = outputs["loss"]
        if not torch.isfinite(loss).all():
            skipped_nonfinite += 1
            if is_main_process():
                logging.warning(
                    "[Numeric] skip step due to non-finite loss at epoch=%d step=%d "
                    "(flow=%.6f pred=%.6f flow_scale=%.6f)",
                    int(epoch),
                    int(step),
                    float(outputs.get("flow_loss", torch.zeros((), device=loss.device)).detach().float().item()),
                    float(outputs.get("pred_loss", torch.zeros((), device=loss.device)).detach().float().item()),
                    float(unwrap_model(model).flow_scale.detach().float().item()),
                )
            optimizer.zero_grad(set_to_none=True)
            continue

        optimizer.zero_grad(set_to_none=True)
        if grad_scaler is not None and grad_scaler.is_enabled():
            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            bad_grad = any(
                (p.grad is not None) and (not torch.isfinite(p.grad).all())
                for p in trainable_params
            )
            if bad_grad:
                skipped_nonfinite += 1
                if is_main_process():
                    logging.warning(
                        "[Numeric] skip optimizer step due to non-finite grad at epoch=%d step=%d "
                        "(loss=%.6f flow_scale=%.6f)",
                        int(epoch),
                        int(step),
                        float(loss.detach().float().item()),
                        float(unwrap_model(model).flow_scale.detach().float().item()),
                    )
                optimizer.zero_grad(set_to_none=True)
                grad_scaler.update()
                continue
            if float(grad_clip_norm) > 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=float(grad_clip_norm))
            grad_scaler.step(optimizer)
            grad_scaler.update()
        else:
            loss.backward()
            bad_grad = any(
                (p.grad is not None) and (not torch.isfinite(p.grad).all())
                for p in trainable_params
            )
            if bad_grad:
                skipped_nonfinite += 1
                if is_main_process():
                    logging.warning(
                        "[Numeric] skip optimizer step due to non-finite grad at epoch=%d step=%d "
                        "(loss=%.6f flow_scale=%.6f)",
                        int(epoch),
                        int(step),
                        float(loss.detach().float().item()),
                        float(unwrap_model(model).flow_scale.detach().float().item()),
                    )
                optimizer.zero_grad(set_to_none=True)
                continue
            if float(grad_clip_norm) > 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=float(grad_clip_norm))
            optimizer.step()

        do_text_log = is_main_process() and (step % max(1, int(log_interval)) == 0)
        do_wandb_log = is_main_process() and (wandb.run is not None) and (step % max(1, int(wandb_log_interval)) == 0)

        if do_text_log or do_wandb_log:
            total_loss = float(loss.detach().item())
            flow_loss = float(outputs.get("flow_loss", torch.zeros((), device=loss.device)).detach().item())
            pred_loss = float(outputs.get("pred_loss", torch.zeros((), device=loss.device)).detach().item())
            bond_loss = float(outputs.get("bond_loss", torch.zeros((), device=loss.device)).detach().item())
            element_loss = float(outputs.get("element_loss", torch.zeros((), device=loss.device)).detach().item())
            aroma_loss = float(outputs.get("aroma_loss", torch.zeros((), device=loss.device)).detach().item())
            charge_loss = float(outputs.get("charge_loss", torch.zeros((), device=loss.device)).detach().item())
            cycle_loss = float(outputs.get("cycle_loss", torch.zeros((), device=loss.device)).detach().item())
            retro_loss = float(outputs.get("retro_loss", torch.zeros((), device=loss.device)).detach().item())
            forward_loss = float(outputs.get("forward_loss", torch.zeros((), device=loss.device)).detach().item())
            b_retro = int(outputs.get("batch_size_retro", torch.tensor(0, device=loss.device)).detach().item())
            b_fwd = int(outputs.get("batch_size_forward", torch.tensor(0, device=loss.device)).detach().item())
            flow_scale = float(unwrap_model(model).flow_scale.detach().float().item())

        if do_text_log:
            logging.info(
                f"[Epoch {epoch} Step {step}] "
                f"total={total_loss:.4f} flow={flow_loss:.4f} pred={pred_loss:.4f} "
                f"bond={bond_loss:.4f} elem={element_loss:.4f} aroma={aroma_loss:.4f} charge={charge_loss:.4f} "
                f"cycle={cycle_loss:.4f} retro={retro_loss:.4f} fwd={forward_loss:.4f} "
                f"split(r={b_retro},f={b_fwd}) flow_scale={flow_scale:.4f} "
                f"skip_nf={skipped_nonfinite} lr={optimizer.param_groups[0]['lr']:.2e}"
            )

        if do_wandb_log:
            wandb.log(
                {
                    "train/epoch": int(epoch),
                    "train/step": int(step),
                    "loss/total": total_loss,
                    "loss/flow": flow_loss,
                    "loss/pred": pred_loss,
                    "loss/bond": bond_loss,
                    "loss/element": element_loss,
                    "loss/aroma": aroma_loss,
                    "loss/charge": charge_loss,
                    "loss/cycle": cycle_loss,
                    "loss/retro": retro_loss,
                    "loss/forward": forward_loss,
                    "train/batch_retro": b_retro,
                    "train/batch_forward": b_fwd,
                    "train/flow_scale": flow_scale,
                    "train/skipped_nonfinite": int(skipped_nonfinite),
                    "lr": optimizer.param_groups[0]["lr"],
                }
            )


def _joint_direction_may_be_skipped(
    *,
    forward_ratio: float,
    retro_ratio: float,
) -> bool:
    """Whether joint sampling can fully skip one directional branch."""
    return float(forward_ratio) <= 0.0 or float(retro_ratio) <= 0.0


def _urf_dynamics_may_be_skipped(
    *,
    decoder_delta_source: str,
    urf_num_steps: int,
) -> bool:
    """Whether URF parameters can become fully unused in the current setup."""
    return str(decoder_delta_source).lower() == "urf" and int(urf_num_steps) <= 0


def main() -> None:
    parser = argparse.ArgumentParser(description="URF v1 joint training")
    parser.add_argument("--config", type=Path, default=Path("configs/urf_joint_v1.yaml"))
    parser.add_argument("--ddp", action="store_true", help="use DDP (torchrun)")
    parser.add_argument("--resume", type=Path, default=None, help="resume checkpoint")
    parser.add_argument("--init-ckpt", type=Path, default=None, help="partial init checkpoint")
    parser.add_argument("--init-ckpt-strict", action="store_true", help="strict init loading")
    args = parser.parse_args()

    from utils.data_utils import build_dataloaders

    ddp_on, rank, world_size, local_rank = init_distributed()
    cfg = load_config(args.config)
    train_cfg = cfg.get("train", {})
    model_cfg = cfg.get("model", {})
    urf_cfg = model_cfg.get("urf", {}) or {}
    decoder_cfg = model_cfg.get("decoder", {}) or {}

    amp_enabled_cfg = bool(train_cfg.get("amp_enabled", False))
    amp_dtype_cfg = str(train_cfg.get("amp_dtype", "bf16"))
    allow_tf32 = bool(train_cfg.get("allow_tf32", True))
    cudnn_benchmark = bool(train_cfg.get("cudnn_benchmark", True))
    ddp_find_unused_parameters = bool(train_cfg.get("ddp_find_unused_parameters", False))
    ddp_gradient_as_bucket_view = bool(train_cfg.get("ddp_gradient_as_bucket_view", True))
    ddp_bucket_cap_mb = int(train_cfg.get("ddp_bucket_cap_mb", 64))
    forward_ratio = float(train_cfg.get("forward_ratio", 0.5))
    retro_ratio = float(train_cfg.get("retro_ratio", 0.5))
    lambda_forward = float(train_cfg.get("lambda_forward", 1.0))
    lambda_retro = float(train_cfg.get("lambda_retro", 1.0))
    lambda_cycle = float(train_cfg.get("lambda_cycle", 0.0))
    cuda_prefetch = bool(train_cfg.get("cuda_prefetch", True))
    compile_cfg = train_cfg.get("torch_compile", {}) or {}
    compile_enabled = bool(compile_cfg.get("enabled", False))
    compile_mode = str(compile_cfg.get("mode", "max-autotune"))
    compile_fullgraph = bool(compile_cfg.get("fullgraph", False))
    compile_dynamic = bool(compile_cfg.get("dynamic", True))
    enable_flash_sdp = bool(train_cfg.get("enable_flash_sdp", False))
    enable_mem_efficient_sdp = bool(train_cfg.get("enable_mem_efficient_sdp", False))
    urf_num_steps = int(urf_cfg.get("num_steps", 4))
    decoder_delta_source = str(decoder_cfg.get("delta_source", "urf"))

    base_seed = int(train_cfg.get("seed", 42))
    set_seed(base_seed + rank)

    if is_main_process():
        exp_dir = setup_experiment(cfg)
        setup_logging(exp_dir)
        snapshot_code(exp_dir, Path(__file__).resolve().parent)
        cfg["_exp_dir"] = str(exp_dir)
        logging.info(f"Experiment dir: {exp_dir}")
    else:
        exp_dir = None

    if ddp_on:
        dist.barrier()

    if is_main_process() and bool(cfg.get("experiment", {}).get("wandb", False)):
        wandb.init(
            project=cfg.get("experiment", {}).get("project", "uni_rxn"),
            name=cfg.get("experiment", {}).get("name", "urf_joint_v1"),
            config=cfg,
            mode="online",
        )

    data_ddp = bool(ddp_on or args.ddp)
    train_loader, eval_loader, _ = build_dataloaders(cfg, data_ddp)
    if ddp_on and is_main_process() and isinstance(getattr(eval_loader, "sampler", None), DistributedSampler):
        eval_loader = _build_full_eval_loader(eval_loader)
        logging.info("[Eval] rank0 rebuilt non-partitioned eval loader under DDP.")

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(amp_enabled_cfg and device.type == "cuda")
    amp_dtype = _resolve_amp_dtype(amp_dtype_cfg)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        torch.backends.cudnn.benchmark = cudnn_benchmark
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(enable_flash_sdp)
        if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
            torch.backends.cuda.enable_mem_efficient_sdp(enable_mem_efficient_sdp)
        if hasattr(torch.backends.cuda, "enable_math_sdp"):
            torch.backends.cuda.enable_math_sdp(not (enable_flash_sdp or enable_mem_efficient_sdp))
        try:
            torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
        except Exception:
            pass

    grad_scaler = torch.cuda.amp.GradScaler(enabled=bool(amp_enabled and amp_dtype == torch.float16))

    base_model = build_urf_model(cfg, device)
    if is_main_process():
        save_model_summary(exp_dir, base_model)

    init_ckpt_path: Optional[Path] = None
    init_ckpt_strict = bool(train_cfg.get("init_ckpt_strict", False))
    if args.init_ckpt is not None:
        init_ckpt_path = args.init_ckpt
        init_ckpt_strict = bool(args.init_ckpt_strict)
    else:
        cfg_init_ckpt = str(train_cfg.get("init_ckpt_path", "")).strip()
        if cfg_init_ckpt:
            init_ckpt_path = Path(cfg_init_ckpt)

    if args.resume is not None and init_ckpt_path is not None and is_main_process():
        logging.info("[Checkpoint] --resume set; skip init checkpoint loading.")

    if init_ckpt_path is not None and args.resume is None:
        load_info = load_partial_checkpoint_init(
            init_ckpt_path,
            base_model,
            strict=init_ckpt_strict,
        )
        if is_main_process():
            logging.info(
                "[Checkpoint] partial init load done "
                f"(path={init_ckpt_path}, source_key={load_info['source_key']}, "
                f"prefix_action={load_info['prefix_action']}, "
                f"missing={len(load_info['missing_keys'])}, "
                f"unexpected={len(load_info['unexpected_keys'])}, strict={init_ckpt_strict})"
            )

    if compile_enabled and hasattr(torch, "compile"):
        try:
            base_model = torch.compile(
                base_model,
                mode=compile_mode,
                fullgraph=compile_fullgraph,
                dynamic=compile_dynamic,
            )
            if is_main_process():
                logging.info(
                    "[Perf] torch.compile enabled "
                    f"(mode={compile_mode}, fullgraph={compile_fullgraph}, dynamic={compile_dynamic})"
                )
        except Exception as e:
            if is_main_process():
                logging.warning(f"[Perf] torch.compile failed, fallback to eager: {e}")

    if ddp_on and _joint_direction_may_be_skipped(
        forward_ratio=forward_ratio,
        retro_ratio=retro_ratio,
    ):
        if not ddp_find_unused_parameters and is_main_process():
            logging.info(
                "[DDP] auto-enabling find_unused_parameters because joint ratios "
                "can skip one direction entirely "
                f"(forward_ratio={forward_ratio:.3f}, retro_ratio={retro_ratio:.3f})."
            )
        ddp_find_unused_parameters = True

    if ddp_on and _urf_dynamics_may_be_skipped(
        decoder_delta_source=decoder_delta_source,
        urf_num_steps=urf_num_steps,
    ):
        if not ddp_find_unused_parameters and is_main_process():
            logging.info(
                "[DDP] auto-enabling find_unused_parameters because URF dynamics "
                "are bypassed "
                f"(decoder.delta_source={decoder_delta_source}, urf.num_steps={urf_num_steps})."
            )
        ddp_find_unused_parameters = True

    if ddp_on:
        model = DDP(
            base_model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=ddp_find_unused_parameters,
            gradient_as_bucket_view=ddp_gradient_as_bucket_view,
            bucket_cap_mb=ddp_bucket_cap_mb,
        )
    else:
        model = base_model

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(train_cfg.get("learning_rate", 3e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    _register_initial_lrs(optimizer)

    start_epoch = 0
    if args.resume is not None:
        start_epoch, _ = load_checkpoint_for_resume(args.resume, model, optimizer, device)
        _register_initial_lrs(optimizer)
        if ddp_on:
            dist.barrier()
            start_tensor = torch.tensor([start_epoch], dtype=torch.long, device=device)
            dist.broadcast(start_tensor, src=0)
            start_epoch = int(start_tensor.item())
        if is_main_process():
            logging.info(f"[Resume] start_epoch={start_epoch}")

    num_epochs = int(train_cfg.get("num_epochs", 200))
    log_interval = int(train_cfg.get("log_interval", 10))
    wandb_log_interval = int(train_cfg.get("wandb_log_interval", 10))
    grad_clip_norm = float(train_cfg.get("grad_clip_norm", 1.0))
    scheduler, scheduler_info = _build_lr_scheduler(
        optimizer,
        train_cfg,
        num_epochs=num_epochs,
    )
    if scheduler is not None and start_epoch > 0:
        for _ in range(int(start_epoch)):
            scheduler.step()

    if is_main_process():
        logging.info(
            "[JointStep] ratios: "
            f"forward_ratio={forward_ratio:.3f}, retro_ratio={retro_ratio:.3f}; "
            f"lambdas: forward={lambda_forward:.3f}, retro={lambda_retro:.3f}, cycle={lambda_cycle:.3f}"
        )
        logging.info(f"[LR] scheduler={scheduler_info}")
        logging.info(
            "[Perf] cuda_prefetch=%s compile=%s",
            bool(cuda_prefetch and device.type == "cuda"),
            bool(compile_enabled),
        )
        logging.info(
            "[Perf] sdp flash=%s mem_efficient=%s math=%s",
            bool(enable_flash_sdp),
            bool(enable_mem_efficient_sdp),
            bool(not (enable_flash_sdp or enable_mem_efficient_sdp)),
        )

    eval_cfg = cfg.get("eval", {})
    eval_enabled = bool(eval_cfg.get("enabled", True))
    eval_interval = int(eval_cfg.get("eval_interval", 10))

    for epoch in range(start_epoch, num_epochs):
        if ddp_on and isinstance(train_loader.sampler, DistributedSampler):
            train_loader.sampler.set_epoch(epoch)

        train_one_epoch_urf(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            log_interval=log_interval,
            wandb_log_interval=wandb_log_interval,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            grad_scaler=grad_scaler,
            grad_clip_norm=grad_clip_norm,
            forward_ratio=forward_ratio,
            retro_ratio=retro_ratio,
            lambda_forward=lambda_forward,
            lambda_retro=lambda_retro,
            lambda_cycle=lambda_cycle,
            cuda_prefetch=cuda_prefetch,
        )
        if scheduler is not None:
            scheduler.step()

        ckpt_interval = int(train_cfg.get("ckpt_interval", 10))
        if is_main_process() and bool(train_cfg.get("save_last_ckpt", True)) and (epoch + 1) % max(1, ckpt_interval) == 0:
            save_dir = cfg.get("_exp_dir", train_cfg.get("save_dir", "checkpoints"))
            save_checkpoint(unwrap_model(model), optimizer, cfg, epoch + 1, save_dir=save_dir)

        eval_due = bool(eval_enabled and (epoch % max(1, eval_interval) == 0))
        if eval_due and is_main_process():
            eval_loader_to_use = eval_loader
            eval_subset_ratio = eval_cfg.get("eval_subset_ratio", None)
            if eval_subset_ratio is not None and float(eval_subset_ratio) < 1.0:
                eval_dataset = eval_loader.dataset
                total_size = len(eval_dataset)
                subset_size = int(total_size * float(eval_subset_ratio))
                subset_dataset = Subset(eval_dataset, list(range(subset_size)))
                eval_loader_to_use = DataLoader(
                    subset_dataset,
                    batch_size=int(eval_cfg.get("batch_size", 128)),
                    shuffle=False,
                    num_workers=cfg.get("data", {}).get("num_workers", 4),
                    pin_memory=True,
                )
                logging.info(f"[Eval] using subset {subset_size}/{total_size}")

            run_eval_urf(
                base_model=unwrap_model(model),
                eval_loader=eval_loader_to_use,
                device=device,
                cfg=cfg,
                epoch=epoch,
                exp_dir=Path(exp_dir) if exp_dir is not None else None,
            )

        if eval_due and ddp_on:
            dist.barrier()

    if is_main_process():
        if bool(train_cfg.get("save_checkpoint", True)):
            save_dir = cfg.get("_exp_dir", train_cfg.get("save_dir", "checkpoints"))
            save_checkpoint(unwrap_model(model), optimizer, cfg, num_epochs, save_dir=save_dir)
        if exp_dir is not None:
            save_wandb_info(exp_dir)

    if wandb.run is not None:
        wandb.finish()

    cleanup_distributed()


if __name__ == "__main__":
    main()
