from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .molecule_nerf import MoleculeVAE

LOGGER = logging.getLogger(__name__)


@dataclass
class DecoderConfig:
    """Decoder interface config used by training and evaluate_smiles override."""

    delta_source: str = "urf"  # urf | tf | enc
    input_mode: str = "fuse"   # fuse | add | delta | z1


@dataclass
class AdapterConfig:
    """Task adapter config inserted after shared URF rollout."""

    enabled: bool = True
    type: str = "attention"  # attention | mlp
    hidden_dim: Optional[int] = None
    num_layers: int = 1
    dropout: float = 0.1
    num_heads: int = 8
    debug_stats: bool = False


@dataclass
class ReactionClassConfig:
    """Discrete reaction-class conditioning config."""

    enabled: bool = False
    conditioning_type: str = "bias"  # bias | token | both
    num_classes: int = 10
    embedding_dim: Optional[int] = None
    token_dim: Optional[int] = None
    token_position: str = "prepend"  # prepend | append
    inject_encoder: bool = False
    inject_urf: bool = True
    inject_decoder: bool = True
    share_token_proj: bool = False
    strict_missing: bool = True
    debug_stats: bool = False


class SimpleArgs:
    """Minimal args namespace required by MoleculeVAE."""

    def __init__(self) -> None:
        self.local_rank = 0
        self.vae = False
        self.action = False
        self.use_solvent = False
        self.use_catalyst = False
        self.use_temp = False
        self.beta = 0.0


class URFResidualBlock(nn.Module):
    """Single residual latent dynamics block with direction conditioning."""

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int,
        nhead: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(latent_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=latent_dim,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.ln2 = nn.LayerNorm(latent_dim)
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
            nn.Dropout(dropout),
        )
        self.cond_proj = nn.Linear(latent_dim, latent_dim)
        # Reaction-class FiLM: zero-init keeps startup behavior close to the
        # previous additive-only conditioning path until training learns a use.
        self.class_film = nn.Linear(latent_dim, 4 * latent_dim)
        nn.init.zeros_(self.class_film.weight)
        nn.init.zeros_(self.class_film.bias)

    def forward(
        self,
        z: torch.Tensor,              # [B, L, D]
        dir_ctx: torch.Tensor,        # [B, D]
        padding_mask: Optional[torch.Tensor],  # [B, L], True=padding
        rxn_class_ctx: Optional[torch.Tensor] = None,  # [B, D]
    ) -> torch.Tensor:
        cond = self.cond_proj(dir_ctx).unsqueeze(1)
        if rxn_class_ctx is not None:
            gamma1, beta1, gamma2, beta2 = self.class_film(rxn_class_ctx).chunk(4, dim=-1)
            gamma1 = gamma1.unsqueeze(1)
            beta1 = beta1.unsqueeze(1)
            gamma2 = gamma2.unsqueeze(1)
            beta2 = beta2.unsqueeze(1)
        else:
            gamma1 = beta1 = gamma2 = beta2 = None

        h = self.ln1(z + cond)
        if gamma1 is not None:
            h = h * (1.0 + gamma1) + beta1
        attn_out, _ = self.attn(h, h, h, key_padding_mask=padding_mask)
        z = z + attn_out

        h2 = self.ln2(z + cond)
        if gamma2 is not None:
            h2 = h2 * (1.0 + gamma2) + beta2
        z = z + self.mlp(h2)
        return z


class URFStack(nn.Module):
    """One URF transition f_theta applied at each step."""

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int,
        num_layers: int,
        nhead: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                URFResidualBlock(
                    latent_dim=latent_dim,
                    hidden_dim=hidden_dim,
                    nhead=nhead,
                    dropout=dropout,
                )
                for _ in range(max(1, int(num_layers)))
            ]
        )

    def forward(
        self,
        z: torch.Tensor,
        dir_ctx: torch.Tensor,
        padding_mask: Optional[torch.Tensor],
        rxn_class_ctx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = z
        for layer in self.layers:
            out = layer(
                out,
                dir_ctx=dir_ctx,
                padding_mask=padding_mask,
                rxn_class_ctx=rxn_class_ctx,
            )
        return out


def _resolve_valid_num_heads(embed_dim: int, requested: int) -> int:
    req = max(1, int(requested))
    upper = max(1, min(req, int(embed_dim)))
    for cand in range(upper, 0, -1):
        if embed_dim % cand == 0:
            return cand
    return 1


class AttentionAdapterLayer(nn.Module):
    """LN -> MHA residual -> LN -> MLP residual."""

    def __init__(
        self,
        *,
        latent_dim: int,
        hidden_dim: int,
        num_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(latent_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=latent_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ln2 = nn.LayerNorm(latent_dim)
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        z: torch.Tensor,                              # [B, L, D]
        padding_mask: Optional[torch.Tensor] = None,  # [B, L]
    ) -> torch.Tensor:
        h = self.ln1(z)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=padding_mask)
        z = z + attn_out
        h2 = self.ln2(z)
        z = z + self.mlp(h2)
        return z


class MLPAdapterLayer(nn.Module):
    """Two-layer MLP residual adapter block."""

    def __init__(
        self,
        *,
        latent_dim: int,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(latent_dim)
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        z: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        _ = padding_mask
        return z + self.mlp(self.ln(z))


class TaskAdapter(nn.Module):
    """Stack of lightweight task-specific refinement blocks."""

    def __init__(
        self,
        *,
        latent_dim: int,
        adapter_type: str,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        num_heads: int,
    ) -> None:
        super().__init__()
        atype = str(adapter_type).lower()
        n_layers = max(1, int(num_layers))
        blocks = []
        if atype == "attention":
            for _ in range(n_layers):
                blocks.append(
                    AttentionAdapterLayer(
                        latent_dim=latent_dim,
                        hidden_dim=hidden_dim,
                        num_heads=num_heads,
                        dropout=dropout,
                    )
                )
        elif atype == "mlp":
            for _ in range(n_layers):
                blocks.append(
                    MLPAdapterLayer(
                        latent_dim=latent_dim,
                        hidden_dim=hidden_dim,
                        dropout=dropout,
                    )
                )
        else:
            raise ValueError(f"Unsupported adapter type={adapter_type!r}; expected 'attention' or 'mlp'")
        self.blocks = nn.ModuleList(blocks)

    def forward(
        self,
        z: torch.Tensor,
        *,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = z
        for blk in self.blocks:
            out = blk(out, padding_mask=padding_mask)
        return out


class URFModel(nn.Module):
    """Unified Reaction Flow (URF) v1 model.

    - Shared graph encoder
    - Shared latent dynamics field (URF)
    - Direction-specific readout through shared decoder heads
    - Joint forward/retro training via `joint_step`
    """

    def __init__(
        self,
        *,
        latent_dim: int,
        time_embed_dim: int,
        ntoken: int = 128,
        args: Optional[SimpleArgs] = None,
        flow_weight: float = 0.1,
        decoder_cfg: Optional[DecoderConfig] = None,
        backbone_dropout: float = 0.1,
        flow_train_dummy_slots: int = 20,
        pretrain_bond_tgt_mask_mode: str = "target_valid",
        pretrain_bond_cc_weight: float = 1.0,
        pretrain_bond_cd_weight: float = 1.0,
        pretrain_bond_dd_weight: float = 1.0,
        pretrain_bond_dd_positive_weight: float = 1.0,
        dummy_element_zero_weight: float = 1.0,
        decoder_use_direction: bool = True,
        decoder_direction_scale: float = 0.1,
        urf_num_steps: int = 4,
        urf_direction_condition: str = "embedding",  # embedding | sign
        urf_share_parameters: bool = True,
        urf_hidden_dim: Optional[int] = None,
        urf_num_layers: int = 2,
        urf_nhead: int = 8,
        urf_dropout: float = 0.0,
        bond_decoder_depth: int = 3,
        bond_decoder_ff_mult: int = 2,
        adapter_cfg: Optional[AdapterConfig] = None,
        reaction_class_cfg: Optional[ReactionClassConfig] = None,
    ) -> None:
        super().__init__()

        if args is None:
            args = SimpleArgs()

        self.latent_dim = int(latent_dim)
        self.time_embed_dim = int(time_embed_dim)  # kept for config parity
        self.ntoken = int(ntoken)

        self.backbone = MoleculeVAE(
            args=args,
            ntoken=self.ntoken,
            dim=self.latent_dim,
            nlayer=8,
            nhead=8,
            dropout=float(backbone_dropout),
            bond_decoder_depth=max(1, int(bond_decoder_depth)),
            bond_decoder_ff_mult=max(1, int(bond_decoder_ff_mult)),
        )
        # URF v1 does not use latent_head in the train path; freeze to keep DDP
        # with find_unused_parameters=False stable and avoid redundant optimizer state.
        latent_head = getattr(self.backbone.M_decoder, "latent_head", None)
        if isinstance(latent_head, nn.Module):
            for p in latent_head.parameters():
                p.requires_grad = False

        if decoder_cfg is None:
            decoder_cfg = DecoderConfig()
        self.decoder_cfg = decoder_cfg

        self.flow_weight = float(flow_weight)
        self.flow_train_dummy_slots = max(0, int(flow_train_dummy_slots))
        self.pretrain_bond_tgt_mask_mode = str(pretrain_bond_tgt_mask_mode).lower()
        self.pretrain_bond_cc_weight = float(pretrain_bond_cc_weight)
        self.pretrain_bond_cd_weight = float(pretrain_bond_cd_weight)
        self.pretrain_bond_dd_weight = float(pretrain_bond_dd_weight)
        self.pretrain_bond_dd_positive_weight = float(pretrain_bond_dd_positive_weight)
        self.dummy_element_zero_weight = float(dummy_element_zero_weight)

        self.decoder_use_direction = bool(decoder_use_direction)
        self.decoder_direction_scale = float(decoder_direction_scale)
        self.register_buffer(
            "decoder_direction_basis",
            torch.linspace(-1.0, 1.0, steps=self.latent_dim).view(1, 1, self.latent_dim),
        )

        self.urf_num_steps = max(0, int(urf_num_steps))
        self.urf_direction_condition = str(urf_direction_condition).lower()
        if self.urf_direction_condition not in {"embedding", "sign"}:
            raise ValueError(
                "urf_direction_condition must be one of {'embedding','sign'}, "
                f"got {urf_direction_condition}"
            )

        self.urf_share_parameters = bool(urf_share_parameters)
        hidden_dim = int(urf_hidden_dim) if urf_hidden_dim is not None else int(2 * self.latent_dim)

        if reaction_class_cfg is None:
            reaction_class_cfg = ReactionClassConfig()
        self.reaction_class_cfg = reaction_class_cfg
        self.rxn_class_enabled = bool(reaction_class_cfg.enabled)
        self.rxn_class_conditioning_type = self._normalize_rxn_conditioning_type(
            getattr(reaction_class_cfg, "conditioning_type", "bias")
        )
        self.rxn_class_use_bias = self.rxn_class_conditioning_type in {"bias", "both"}
        self.rxn_class_use_token = self.rxn_class_conditioning_type in {"token", "both"}
        self.rxn_class_num_classes = max(1, int(reaction_class_cfg.num_classes))
        self.rxn_class_embedding_dim = (
            int(reaction_class_cfg.embedding_dim)
            if reaction_class_cfg.embedding_dim is not None
            else int(self.latent_dim)
        )
        self.rxn_class_token_dim = (
            int(reaction_class_cfg.token_dim)
            if reaction_class_cfg.token_dim is not None
            else int(self.latent_dim)
        )
        if self.rxn_class_token_dim <= 0:
            raise ValueError(f"rxn_class.token_dim must be > 0, got {self.rxn_class_token_dim}")
        self.rxn_class_token_position = str(reaction_class_cfg.token_position).lower()
        if self.rxn_class_token_position not in {"prepend", "append"}:
            raise ValueError(
                "rxn_class.token_position must be one of {'prepend','append'}, "
                f"got {reaction_class_cfg.token_position}"
            )
        self.rxn_class_inject_encoder = bool(reaction_class_cfg.inject_encoder)
        self.rxn_class_inject_urf = bool(reaction_class_cfg.inject_urf)
        self.rxn_class_inject_decoder = bool(reaction_class_cfg.inject_decoder)
        self.rxn_class_share_token_proj = bool(reaction_class_cfg.share_token_proj)
        self.rxn_class_strict_missing = bool(reaction_class_cfg.strict_missing)
        self.rxn_class_debug_stats = bool(reaction_class_cfg.debug_stats)

        if adapter_cfg is None:
            adapter_cfg = AdapterConfig()
        self.adapter_cfg = adapter_cfg
        self.adapter_enabled = bool(adapter_cfg.enabled)
        self.adapter_type = str(adapter_cfg.type).lower()
        self.adapter_debug_stats = bool(adapter_cfg.debug_stats)
        self.adapter_num_layers = max(1, int(adapter_cfg.num_layers))
        self.adapter_hidden_dim = (
            int(adapter_cfg.hidden_dim)
            if adapter_cfg.hidden_dim is not None
            else int(self.latent_dim)
        )
        self.adapter_num_heads_requested = max(1, int(adapter_cfg.num_heads))
        self.adapter_num_heads = _resolve_valid_num_heads(
            embed_dim=self.latent_dim,
            requested=self.adapter_num_heads_requested,
        )

        if self.urf_direction_condition == "embedding":
            self.dir_embed = nn.Embedding(2, self.latent_dim)  # 0=retro, 1=forward
            nn.init.normal_(self.dir_embed.weight, mean=0.0, std=0.02)
        else:
            self.register_buffer(
                "dir_sign_basis",
                torch.ones(1, self.latent_dim),
            )
            self.dir_embed = None

        if self.urf_share_parameters:
            self.urf_shared = URFStack(
                latent_dim=self.latent_dim,
                hidden_dim=hidden_dim,
                num_layers=int(urf_num_layers),
                nhead=int(urf_nhead),
                dropout=float(urf_dropout),
            )
            self.urf_per_step = None
        else:
            self.urf_shared = None
            self.urf_per_step = nn.ModuleList(
                [
                    URFStack(
                        latent_dim=self.latent_dim,
                        hidden_dim=hidden_dim,
                        num_layers=int(urf_num_layers),
                        nhead=int(urf_nhead),
                        dropout=float(urf_dropout),
                    )
                    for _ in range(self.urf_num_steps)
                ]
            )

        if self.adapter_enabled:
            if self.adapter_type not in {"attention", "mlp"}:
                raise ValueError(
                    "adapter.type must be one of {'attention','mlp'}, "
                    f"got {adapter_cfg.type}"
                )
            self.forward_adapter = TaskAdapter(
                latent_dim=self.latent_dim,
                adapter_type=self.adapter_type,
                hidden_dim=self.adapter_hidden_dim,
                num_layers=self.adapter_num_layers,
                dropout=float(adapter_cfg.dropout),
                num_heads=self.adapter_num_heads,
            )
            self.retro_adapter = TaskAdapter(
                latent_dim=self.latent_dim,
                adapter_type=self.adapter_type,
                hidden_dim=self.adapter_hidden_dim,
                num_layers=self.adapter_num_layers,
                dropout=float(adapter_cfg.dropout),
                num_heads=self.adapter_num_heads,
            )
        else:
            self.forward_adapter = nn.Identity()
            self.retro_adapter = nn.Identity()

        if self.rxn_class_enabled:
            self.rxn_class_embed = nn.Embedding(
                self.rxn_class_num_classes + 1,
                self.rxn_class_embedding_dim,
                padding_idx=0,
            )
            nn.init.normal_(self.rxn_class_embed.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.rxn_class_embed.weight[0].zero_()
            self.rxn_class_urf_proj = (
                nn.Linear(self.rxn_class_embedding_dim, self.latent_dim)
                if self.rxn_class_use_bias and self.rxn_class_inject_urf
                else None
            )
            self.rxn_class_decoder_proj = (
                nn.Linear(self.rxn_class_embedding_dim, self.latent_dim)
                if self.rxn_class_use_bias and self.rxn_class_inject_decoder
                else None
            )
            token_targets_enabled = (
                self.rxn_class_use_token
                and (
                    self.rxn_class_inject_encoder
                    or self.rxn_class_inject_urf
                    or self.rxn_class_inject_decoder
                )
            )
            if self.rxn_class_use_token and token_targets_enabled:
                self.rxn_class_token_base_proj = nn.Linear(
                    self.rxn_class_embedding_dim,
                    self.rxn_class_token_dim,
                )
                self.rxn_class_token_position_embed = nn.Embedding(2, self.rxn_class_token_dim)
                nn.init.normal_(self.rxn_class_token_position_embed.weight, mean=0.0, std=0.02)
                if self.rxn_class_share_token_proj:
                    self.rxn_class_token_shared_proj = nn.Linear(
                        self.rxn_class_token_dim,
                        self.latent_dim,
                    )
                    self.rxn_class_encoder_token_proj = None
                    self.rxn_class_urf_token_proj = None
                    self.rxn_class_decoder_token_proj = None
                else:
                    self.rxn_class_token_shared_proj = None
                    self.rxn_class_encoder_token_proj = (
                        nn.Linear(self.rxn_class_token_dim, self.latent_dim)
                        if self.rxn_class_inject_encoder
                        else None
                    )
                    self.rxn_class_urf_token_proj = (
                        nn.Linear(self.rxn_class_token_dim, self.latent_dim)
                        if self.rxn_class_inject_urf
                        else None
                    )
                    self.rxn_class_decoder_token_proj = (
                        nn.Linear(self.rxn_class_token_dim, self.latent_dim)
                        if self.rxn_class_inject_decoder
                        else None
                    )
            else:
                self.rxn_class_token_base_proj = None
                self.rxn_class_token_position_embed = None
                self.rxn_class_token_shared_proj = None
                self.rxn_class_encoder_token_proj = None
                self.rxn_class_urf_token_proj = None
                self.rxn_class_decoder_token_proj = None
            if not (
                (self.rxn_class_use_bias and (self.rxn_class_inject_urf or self.rxn_class_inject_decoder))
                or token_targets_enabled
            ):
                LOGGER.warning(
                    "rxn_class.enabled=True but all configured conditioning targets are disabled; "
                    "reaction-class conditioning will be inert."
                )
        else:
            self.rxn_class_embed = None
            self.rxn_class_urf_proj = None
            self.rxn_class_decoder_proj = None
            self.rxn_class_token_base_proj = None
            self.rxn_class_token_position_embed = None
            self.rxn_class_token_shared_proj = None
            self.rxn_class_encoder_token_proj = None
            self.rxn_class_urf_token_proj = None
            self.rxn_class_decoder_token_proj = None

        if self.adapter_enabled and self.adapter_type == "attention":
            if self.adapter_num_heads != self.adapter_num_heads_requested:
                LOGGER.warning(
                    "adapter.num_heads=%d is not divisible with latent_dim=%d; falling back to %d",
                    self.adapter_num_heads_requested,
                    self.latent_dim,
                    self.adapter_num_heads,
                )
            else:
                LOGGER.info(
                    "adapter.attention heads=%d (latent_dim=%d)",
                    self.adapter_num_heads,
                    self.latent_dim,
                )

        self.delta_fuser = nn.Sequential(
            nn.Linear(self.latent_dim * 2, self.latent_dim * 2),
            nn.SiLU(),
            nn.Linear(self.latent_dim * 2, self.latent_dim),
        )

        # Kept for logging compatibility with evaluate_smiles diagnostics.
        # Not trained in URF v1: an unconstrained trainable scalar can destabilize
        # long runs and is not part of the intended objective.
        self.flow_scale = nn.Parameter(torch.tensor(1.0), requires_grad=False)

    # ---------------------------------------------------------------------
    # Utility helpers
    # ---------------------------------------------------------------------

    @staticmethod
    def _normalize_rxn_conditioning_type(conditioning_type: str) -> str:
        ctype = str(conditioning_type or "bias").lower()
        if ctype not in {"bias", "token", "both"}:
            raise ValueError(
                "rxn_class.conditioning_type must be one of {'bias','token','both'}, "
                f"got {conditioning_type}"
            )
        return ctype

    @staticmethod
    def _direction_to_id(direction: str) -> int:
        d = str(direction).lower()
        if d == "retro":
            return 0
        if d == "forward":
            return 1
        raise ValueError(f"direction must be 'forward' or 'retro', got {direction}")

    def _build_direction_context(
        self,
        direction: str,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dir_id_val = self._direction_to_id(direction)
        dir_id = torch.full((batch_size,), dir_id_val, device=device, dtype=torch.long)

        if self.urf_direction_condition == "embedding":
            dir_ctx = self.dir_embed(dir_id).to(dtype=dtype)
        else:
            sign = 1.0 if dir_id_val == 0 else -1.0
            dir_ctx = sign * self.dir_sign_basis.to(device=device, dtype=dtype).expand(batch_size, -1)
        return dir_id, dir_ctx

    def _rxn_class_token_enabled_for(self, target: str) -> bool:
        if (not self.rxn_class_enabled) or (not self.rxn_class_use_token):
            return False
        target_norm = str(target).lower()
        if target_norm == "encoder":
            return bool(self.rxn_class_inject_encoder)
        if target_norm == "urf":
            return bool(self.rxn_class_inject_urf)
        if target_norm == "decoder":
            return bool(self.rxn_class_inject_decoder)
        raise ValueError(f"Unknown reaction-class token target={target}")

    def _rxn_class_bias_enabled_for(self, target: str) -> bool:
        if (not self.rxn_class_enabled) or (not self.rxn_class_use_bias):
            return False
        target_norm = str(target).lower()
        if target_norm == "urf":
            return bool(self.rxn_class_inject_urf)
        if target_norm == "decoder":
            return bool(self.rxn_class_inject_decoder)
        if target_norm == "encoder":
            return False
        raise ValueError(f"Unknown reaction-class bias target={target}")

    def _get_rxn_class_token_proj(self, target: str) -> Optional[nn.Module]:
        if not self._rxn_class_token_enabled_for(target):
            return None
        if self.rxn_class_token_shared_proj is not None:
            return self.rxn_class_token_shared_proj
        target_norm = str(target).lower()
        if target_norm == "encoder":
            return self.rxn_class_encoder_token_proj
        if target_norm == "urf":
            return self.rxn_class_urf_token_proj
        if target_norm == "decoder":
            return self.rxn_class_decoder_token_proj
        raise ValueError(f"Unknown reaction-class token target={target}")

    def _get_rxn_class_ids(
        self,
        tensors: Dict[str, Any],
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        raw = tensors.get("rxn_type", None)
        if raw is None:
            if self.rxn_class_enabled and self.rxn_class_strict_missing:
                raise KeyError("Reaction-class conditioning requires `rxn_type` in tensors")
            return torch.zeros(batch_size, device=device, dtype=torch.long)

        if isinstance(raw, torch.Tensor):
            ids = raw.to(device=device, dtype=torch.long)
        else:
            ids = torch.as_tensor(raw, device=device, dtype=torch.long)

        if ids.ndim == 0:
            ids = ids.view(1)
        if ids.ndim == 2 and ids.shape[-1] == 1:
            ids = ids.squeeze(-1)
        if ids.ndim != 1:
            raise ValueError(f"`rxn_type` must be rank-1 or scalar, got shape={tuple(ids.shape)}")
        if ids.shape[0] == 1 and batch_size > 1:
            ids = ids.expand(batch_size)
        elif ids.shape[0] != batch_size:
            raise ValueError(
                f"`rxn_type` batch mismatch: expected {batch_size}, got {int(ids.shape[0])}"
            )

        valid = (ids >= 1) & (ids <= self.rxn_class_num_classes)
        if self.rxn_class_enabled and self.rxn_class_strict_missing and not bool(valid.all().item()):
            bad = ids[~valid].detach().cpu().tolist()[:8]
            raise ValueError(
                f"`rxn_type` must be within [1, {self.rxn_class_num_classes}] when strict_missing=True; "
                f"got invalid values {bad}"
            )
        if not bool(valid.all().item()):
            ids = torch.where(valid, ids, torch.zeros_like(ids))
        return ids

    def _get_rxn_class_embedding(
        self,
        rxn_class_ids: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if (not self.rxn_class_enabled) or self.rxn_class_embed is None:
            return torch.zeros(
                rxn_class_ids.shape[0],
                self.rxn_class_embedding_dim,
                device=rxn_class_ids.device,
                dtype=dtype,
            )
        emb = self.rxn_class_embed(rxn_class_ids.long())
        return emb.to(dtype=dtype)

    def _get_rxn_class_bias(
        self,
        rxn_class_ids: torch.Tensor,
        *,
        target: str,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        target_norm = str(target).lower()
        if target_norm == "urf":
            proj = self.rxn_class_urf_proj if self._rxn_class_bias_enabled_for("urf") else None
        elif target_norm == "decoder":
            proj = self.rxn_class_decoder_proj if self._rxn_class_bias_enabled_for("decoder") else None
        else:
            raise ValueError(f"Unknown reaction-class target={target}")

        if (not self.rxn_class_enabled) or proj is None:
            return torch.zeros(
                rxn_class_ids.shape[0],
                self.latent_dim,
                device=rxn_class_ids.device,
                dtype=dtype,
            )

        emb = self._get_rxn_class_embedding(
            rxn_class_ids,
            dtype=proj.weight.dtype,
        )
        return proj(emb).to(dtype=dtype)

    def _get_rxn_class_token(
        self,
        rxn_class_ids: torch.Tensor,
        *,
        target: str,
        dtype: torch.dtype,
        batch_first: bool,
    ) -> Optional[torch.Tensor]:
        proj = self._get_rxn_class_token_proj(target)
        if (not self.rxn_class_enabled) or proj is None or self.rxn_class_token_base_proj is None:
            return None

        emb = self._get_rxn_class_embedding(
            rxn_class_ids,
            dtype=self.rxn_class_token_base_proj.weight.dtype,
        )
        token_basis = self.rxn_class_token_base_proj(emb)
        if self.rxn_class_token_position_embed is not None:
            pos_id = 0 if self.rxn_class_token_position == "prepend" else 1
            pos = torch.full(
                (rxn_class_ids.shape[0],),
                pos_id,
                device=rxn_class_ids.device,
                dtype=torch.long,
            )
            token_basis = token_basis + self.rxn_class_token_position_embed(pos)
        token = proj(token_basis.to(dtype=proj.weight.dtype))
        valid = (rxn_class_ids > 0).to(device=token.device, dtype=token.dtype).unsqueeze(-1)
        token = token * valid
        token = token.to(dtype=dtype)
        return token.unsqueeze(1) if batch_first else token.unsqueeze(0)

    def _insert_condition_token(
        self,
        seq: torch.Tensor,
        padding_mask: Optional[torch.Tensor],
        token: Optional[torch.Tensor],
        *,
        batch_first: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], bool]:
        if token is None:
            return seq, padding_mask, False
        if seq.dim() != 3:
            raise ValueError(f"seq must be rank-3, got shape={tuple(seq.shape)}")

        seq_dim = 1 if batch_first else 0
        seq_out = (
            torch.cat([token, seq], dim=seq_dim)
            if self.rxn_class_token_position == "prepend"
            else torch.cat([seq, token], dim=seq_dim)
        )

        if padding_mask is None:
            return seq_out, None, True

        token_mask = torch.zeros(
            padding_mask.shape[0],
            1,
            device=padding_mask.device,
            dtype=padding_mask.dtype,
        )
        mask_out = (
            torch.cat([token_mask, padding_mask], dim=1)
            if self.rxn_class_token_position == "prepend"
            else torch.cat([padding_mask, token_mask], dim=1)
        )
        return seq_out, mask_out, True

    def _strip_condition_token(
        self,
        seq: torch.Tensor,
        *,
        batch_first: bool,
        inserted: bool,
    ) -> torch.Tensor:
        if not inserted:
            return seq
        seq_dim = 1 if batch_first else 0
        if self.rxn_class_token_position == "prepend":
            return seq.narrow(seq_dim, 1, seq.shape[seq_dim] - 1)
        return seq.narrow(seq_dim, 0, seq.shape[seq_dim] - 1)

    @staticmethod
    def _mean_token_norm(token: Optional[torch.Tensor]) -> torch.Tensor:
        if token is None:
            return torch.zeros(())
        token_flat = token.squeeze(1) if token.dim() == 3 and token.shape[1] == 1 else token.squeeze(0)
        return torch.linalg.vector_norm(token_flat, dim=-1).mean()

    def _update_rxn_class_token_debug(
        self,
        debug_store: Optional[Dict[str, torch.Tensor]],
        *,
        target: str,
        token: Optional[torch.Tensor],
        inserted: bool,
        seq_len_in: int,
        seq_len_aug: int,
        seq_len_out: int,
    ) -> None:
        if debug_store is None:
            return
        device = None
        dtype = torch.float32
        if token is not None:
            device = token.device
            dtype = token.dtype
        elif debug_store:
            first_val = next(iter(debug_store.values()))
            if isinstance(first_val, torch.Tensor):
                device = first_val.device
                dtype = first_val.dtype
        if device is None:
            device = self.flow_scale.device

        prefix = f"rxn_class_{target}"
        debug_store[f"{prefix}_token_inserted"] = torch.tensor(
            1.0 if inserted else 0.0,
            device=device,
            dtype=dtype,
        )
        debug_store[f"{prefix}_seq_len_in"] = torch.tensor(float(seq_len_in), device=device, dtype=dtype)
        debug_store[f"{prefix}_seq_len_aug"] = torch.tensor(float(seq_len_aug), device=device, dtype=dtype)
        debug_store[f"{prefix}_seq_len_out"] = torch.tensor(float(seq_len_out), device=device, dtype=dtype)
        if token is not None:
            debug_store[f"{prefix}_token_norm"] = self._mean_token_norm(token).to(device=device, dtype=dtype)

    def _inject_decoder_rxn_class(
        self,
        z_input: torch.Tensor,
        rxn_class_ids: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if rxn_class_ids is None:
            return z_input
        if z_input.dim() != 3:
            raise ValueError(f"z_input must be rank-3, got shape={tuple(z_input.shape)}")

        bsz = int(rxn_class_ids.shape[0])
        bias = self._get_rxn_class_bias(
            rxn_class_ids,
            target="decoder",
            dtype=z_input.dtype,
        )
        if z_input.shape[1] == bsz:  # [L,B,D]
            bias = bias.unsqueeze(0)
        elif z_input.shape[0] == bsz:  # [B,L,D]
            bias = bias.unsqueeze(1)
        else:
            raise ValueError(
                f"Cannot align rxn_class_ids(B={bsz}) with z_input shape={tuple(z_input.shape)}"
            )
        return z_input + bias

    def _summarize_rxn_class_bias_norm(
        self,
        rxn_class_ids: torch.Tensor,
        *,
        target: str,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        bias = self._get_rxn_class_bias(rxn_class_ids, target=target, dtype=dtype)
        return torch.linalg.vector_norm(bias, dim=-1).mean()

    def _inject_decoder_direction(
        self,
        z_input: torch.Tensor,              # [L,B,D] or [B,L,D]
        dir_id: Optional[torch.Tensor],     # [B]
    ) -> torch.Tensor:
        if (not self.decoder_use_direction) or dir_id is None:
            return z_input
        if z_input.dim() != 3:
            raise ValueError(f"z_input must be rank-3, got shape={tuple(z_input.shape)}")

        if dir_id.dim() == 2 and dir_id.shape[-1] == 1:
            dir_id = dir_id.squeeze(-1)
        if dir_id.dim() != 1:
            raise ValueError(f"dir_id must be [B] or [B,1], got {tuple(dir_id.shape)}")

        bsz = dir_id.shape[0]
        sign = torch.where(dir_id.long() == 0, 1.0, -1.0).to(device=z_input.device, dtype=z_input.dtype)
        basis = self.decoder_direction_basis.to(device=z_input.device, dtype=z_input.dtype)

        if z_input.shape[1] == bsz:  # [L,B,D]
            bias = sign.view(1, bsz, 1) * basis
        elif z_input.shape[0] == bsz:  # [B,L,D]
            bias = sign.view(bsz, 1, 1) * basis
        else:
            raise ValueError(f"Cannot align dir_id(B={bsz}) with z_input shape={tuple(z_input.shape)}")
        return z_input + float(self.decoder_direction_scale) * bias

    @staticmethod
    def _resolve_encode_mask(mask: torch.Tensor, mask_mode: str, dummy_slots: int) -> torch.Tensor:
        mode = str(mask_mode or "default").lower()
        if mode in {"default", "src", "raw"}:
            return mask
        if mode in {"all", "unmask", "full", "none"}:
            return torch.zeros_like(mask, dtype=torch.bool)
        if mode in {"nplus20", "n+20"}:
            bsz, seqlen = mask.shape
            n_lens = (~mask).sum(dim=1)
            eval_lens = (n_lens + int(dummy_slots)).clamp_max(seqlen)
            idx = torch.arange(seqlen, device=mask.device).unsqueeze(0).expand(bsz, seqlen)
            return idx >= eval_lens.unsqueeze(1)
        raise ValueError(f"Unknown encode mask_mode={mask_mode}")

    def _get_encoder_inputs(
        self,
        tensors: Dict[str, Any],
        *,
        which: str,
        mask_mode_override: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        if which == "src":
            elem = tensors["src_element"]
            aroma = tensors["src_aroma"]
            charge = tensors["src_charge"]
            mask = tensors.get("src_mask")
            bond = tensors.get("src_bond")
            default_mode = "src"
        elif which == "tgt":
            elem = tensors["tgt_element"]
            aroma = tensors["tgt_aroma"]
            charge = tensors["tgt_charge"]
            mask = tensors.get("tgt_mask")
            bond = tensors.get("tgt_bond")
            default_mode = "default"
        else:
            raise ValueError(f"encode(which=...) must be 'src' or 'tgt', got {which}")

        elem = elem.long()
        charge = charge.long()
        aroma = aroma.long() if aroma.dtype != torch.bool else aroma.long()
        if mask is None:
            mask = (elem == 0)
        mask = mask.bool() if mask.dtype != torch.bool else mask
        enc_mask = self._resolve_encode_mask(
            mask=mask,
            mask_mode=str(mask_mode_override if mask_mode_override is not None else default_mode),
            dummy_slots=int(self.flow_train_dummy_slots),
        )
        return elem, aroma, charge, bond, mask, enc_mask

    def _encode_graph(
        self,
        tensors: Dict[str, Any],
        *,
        which: str,
        mask_mode_override: Optional[str] = None,
        rxn_class_ids: Optional[torch.Tensor] = None,
        rxn_class_debug: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self._rxn_class_token_enabled_for("encoder"):
            if mask_mode_override is not None:
                return self.backbone.encode(
                    tensors,
                    which=which,
                    mask_mode=str(mask_mode_override),
                    dummy_slots=int(self.flow_train_dummy_slots),
                )
            if which == "src":
                return self.backbone.encode(
                    tensors,
                    which="src",
                    mask_mode="src",
                    dummy_slots=int(self.flow_train_dummy_slots),
                )
            return self.backbone.encode(tensors, which=which)

        elem, aroma, charge, bond, mask, enc_mask = self._get_encoder_inputs(
            tensors,
            which=which,
            mask_mode_override=mask_mode_override,
        )
        embedding = self.backbone.M_encoder.atom_encoder(elem, aroma, charge, bond=bond)
        token = None
        if rxn_class_ids is not None:
            token = self._get_rxn_class_token(
                rxn_class_ids,
                target="encoder",
                dtype=embedding.dtype,
                batch_first=False,
            )
        encoder_input, enc_mask_aug, inserted = self._insert_condition_token(
            embedding,
            enc_mask,
            token,
            batch_first=False,
        )
        encoder_output = self.backbone.M_encoder.transformer_encoder(
            encoder_input,
            src_key_padding_mask=enc_mask_aug,
        )
        encoder_output = self._strip_condition_token(
            encoder_output,
            batch_first=False,
            inserted=inserted,
        )
        if self.rxn_class_debug_stats and self._rxn_class_token_enabled_for("encoder"):
            self._update_rxn_class_token_debug(
                rxn_class_debug,
                target="encoder",
                token=token,
                inserted=inserted,
                seq_len_in=int(embedding.shape[0]),
                seq_len_aug=int(encoder_input.shape[0]),
                seq_len_out=int(encoder_output.shape[0]),
            )
        return encoder_output, mask

    @staticmethod
    def _compose_decoder_input(
        src_enc: torch.Tensor,   # [L, B, D]
        delta: torch.Tensor,     # [L, B, D]
        z1: torch.Tensor,        # [L, B, D]
        input_mode: str,
        delta_fuser: nn.Module,
    ) -> torch.Tensor:
        mode = str(input_mode).lower()
        if mode == "fuse":
            l, b, d = src_enc.shape
            z0_flat = src_enc.reshape(l * b, d)
            d_flat = delta.reshape(l * b, d)
            return delta_fuser(torch.cat([z0_flat, d_flat], dim=-1)).view(l, b, d)
        if mode == "add":
            return src_enc + delta
        if mode == "delta":
            return delta
        if mode == "z1":
            return z1
        raise ValueError(f"Unknown decoder input_mode={input_mode}")

    def _run_decoder_transformer(
        self,
        z_input: torch.Tensor,             # [L, B, D]
        padding_mask: torch.Tensor,        # [B, L]
        *,
        rxn_class_ids: Optional[torch.Tensor],
        rxn_class_debug: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        token = None
        if rxn_class_ids is not None:
            token = self._get_rxn_class_token(
                rxn_class_ids,
                target="decoder",
                dtype=z_input.dtype,
                batch_first=False,
            )
        decoder_input, padding_mask_aug, inserted = self._insert_condition_token(
            z_input,
            padding_mask,
            token,
            batch_first=False,
        )
        encoder_output = self.backbone.M_decoder.transformer_encoder(
            decoder_input,
            src_key_padding_mask=padding_mask_aug,
        )
        encoder_output = self._strip_condition_token(
            encoder_output,
            batch_first=False,
            inserted=inserted,
        )
        if self.rxn_class_debug_stats and self._rxn_class_token_enabled_for("decoder"):
            self._update_rxn_class_token_debug(
                rxn_class_debug,
                target="decoder",
                token=token,
                inserted=inserted,
                seq_len_in=int(z_input.shape[0]),
                seq_len_aug=int(decoder_input.shape[0]),
                seq_len_out=int(encoder_output.shape[0]),
            )
        return encoder_output

    def _sample_decoder_heads(
        self,
        *,
        src_embedding: torch.Tensor,      # [L, B, D]
        src_bond: torch.Tensor,           # [B, L, L]
        padding_mask: torch.Tensor,       # [B, L]
        rxn_class_ids: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        encoder_output = self._run_decoder_transformer(
            src_embedding,
            padding_mask,
            rxn_class_ids=rxn_class_ids,
            rxn_class_debug=None,
        )
        dec = self.backbone.M_decoder
        bond = dec.bond_decoder(encoder_output, src_bond, padding_mask)
        out = {"bond": bond}
        pred_element = torch.argmax(dec.element_head(encoder_output), dim=-1).permute(1, 0).long()
        out["pred_element"] = pred_element
        out["element"] = pred_element

        encoder_output_bdl = encoder_output.permute(1, 2, 0)
        aroma_logit = dec.aroma_head(encoder_output_bdl)
        out["aroma"] = (aroma_logit.squeeze(1) > 0).long()
        out["charge"] = (torch.argmax(dec.charge_head(encoder_output_bdl), dim=1) - 6).long()
        return out

    @staticmethod
    def _build_nplusk_padding_mask(mask_bool: torch.Tensor, k: int) -> torch.Tensor:
        bsz, seqlen = mask_bool.shape
        n_lens = (~mask_bool).sum(dim=1)
        eval_lens = (n_lens + int(k)).clamp_max(seqlen)
        idx = torch.arange(seqlen, device=mask_bool.device).unsqueeze(0).expand(bsz, seqlen)
        return idx >= eval_lens.unsqueeze(1)

    def _build_window_masks(self, anchor_mask_bool: torch.Tensor) -> Dict[str, torch.Tensor]:
        null_mask = self._build_nplusk_padding_mask(anchor_mask_bool, self.flow_train_dummy_slots)
        active_mask = ~null_mask
        n_lens = (~anchor_mask_bool).sum(dim=1)
        idx = torch.arange(anchor_mask_bool.shape[1], device=anchor_mask_bool.device).unsqueeze(0)
        core_mask = idx < n_lens.unsqueeze(1)
        dummy_mask = active_mask & (~core_mask)
        return {
            "null_mask": null_mask,
            "active_mask": active_mask,
            "core_mask": core_mask,
            "dummy_mask": dummy_mask,
        }

    def _apply_task_adapter(
        self,
        z_bld: torch.Tensor,                    # [B, L, D]
        *,
        direction: str,
        padding_mask: Optional[torch.Tensor],  # [B, L]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if not self.adapter_enabled:
            return z_bld, {}

        d = str(direction).lower()
        if d == "forward":
            adapter = self.forward_adapter
        elif d == "retro":
            adapter = self.retro_adapter
        else:
            raise ValueError(f"direction must be 'forward' or 'retro', got {direction}")

        z_task = adapter(z_bld, padding_mask=padding_mask)
        if padding_mask is not None:
            z_task = z_task.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        if not self.adapter_debug_stats:
            return z_task, {}

        if padding_mask is None:
            valid = torch.ones(z_bld.shape[:2], device=z_bld.device, dtype=z_bld.dtype)
        else:
            valid = (~padding_mask).to(dtype=z_bld.dtype)
        denom = valid.sum().clamp_min(1.0)

        z_shared_norm_tok = torch.linalg.vector_norm(z_bld, dim=-1)
        z_task_norm_tok = torch.linalg.vector_norm(z_task, dim=-1)
        z_delta_norm_tok = torch.linalg.vector_norm(z_task - z_bld, dim=-1)
        cosine_tok = F.cosine_similarity(z_bld, z_task, dim=-1, eps=1e-8)

        z_shared_norm = (z_shared_norm_tok * valid).sum() / denom
        z_task_norm = (z_task_norm_tok * valid).sum() / denom
        z_delta_norm = (z_delta_norm_tok * valid).sum() / denom
        z_task_delta_ratio = z_delta_norm / (z_shared_norm + 1e-8)
        z_task_cosine = (cosine_tok * valid).sum() / denom
        z_task_cosine = torch.nan_to_num(z_task_cosine, nan=0.0, posinf=1.0, neginf=-1.0)

        return z_task, {
            "z_shared_norm": z_shared_norm,
            "z_task_norm": z_task_norm,
            "z_task_delta_ratio": z_task_delta_ratio,
            "z_task_cosine": z_task_cosine,
        }

    def _dummy_element_loss(
        self,
        element_nll: torch.Tensor,  # [B, L]
        tgt_element: torch.Tensor,  # [B, L]
        dummy_mask: torch.Tensor,   # [B, L]
    ) -> torch.Tensor:
        weight = dummy_mask.float()
        zero_w = float(self.dummy_element_zero_weight)
        if zero_w != 1.0:
            zero_mask = (tgt_element == 0) & dummy_mask
            weight = weight + zero_mask.float() * (zero_w - 1.0)
        denom = weight.sum().clamp_min(1.0)
        return (element_nll * weight).sum() / denom

    @staticmethod
    def _slice_batch(
        tensors: Dict[str, Any],
        idx: torch.Tensor,
        full_batch_size: int,
    ) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in tensors.items():
            if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == int(full_batch_size):
                out[k] = v.index_select(0, idx)
            elif isinstance(v, list) and len(v) == int(full_batch_size):
                out[k] = [v[int(i)] for i in idx.tolist()]
            else:
                out[k] = v
        return out

    # ---------------------------------------------------------------------
    # URF dynamics
    # ---------------------------------------------------------------------

    def _run_urf(
        self,
        z0_bld: torch.Tensor,          # [B, L, D]
        direction: str,
        null_mask: torch.Tensor,       # [B, L]
        rxn_class_ids: Optional[torch.Tensor] = None,
        rxn_class_debug: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = z0_bld.shape[0]
        _, dir_ctx = self._build_direction_context(
            direction=direction,
            batch_size=bsz,
            device=z0_bld.device,
            dtype=z0_bld.dtype,
        )
        rxn_class_ctx = None
        if rxn_class_ids is not None and self._rxn_class_bias_enabled_for("urf"):
            rxn_class_ctx = self._get_rxn_class_bias(
                rxn_class_ids,
                target="urf",
                dtype=z0_bld.dtype,
            )
        urf_token = None
        if rxn_class_ids is not None:
            urf_token = self._get_rxn_class_token(
                rxn_class_ids,
                target="urf",
                dtype=z0_bld.dtype,
                batch_first=True,
            )
        if self.rxn_class_debug_stats and self._rxn_class_token_enabled_for("urf"):
            seq_aug_len = int(z0_bld.shape[1] + (1 if urf_token is not None else 0))
            self._update_rxn_class_token_debug(
                rxn_class_debug,
                target="urf",
                token=urf_token,
                inserted=urf_token is not None,
                seq_len_in=int(z0_bld.shape[1]),
                seq_len_aug=seq_aug_len,
                seq_len_out=int(z0_bld.shape[1]),
            )

        z = z0_bld
        traj = [z]
        # K=1 works through the same loop; no special casing.
        for step in range(self.urf_num_steps):
            z_in, mask_in, token_inserted = self._insert_condition_token(
                z,
                null_mask,
                urf_token,
                batch_first=True,
            )
            if self.urf_share_parameters:
                z_next_full = self.urf_shared(
                    z_in,
                    dir_ctx=dir_ctx,
                    padding_mask=mask_in,
                    rxn_class_ctx=rxn_class_ctx,
                )
            else:
                z_next_full = self.urf_per_step[step](
                    z_in,
                    dir_ctx=dir_ctx,
                    padding_mask=mask_in,
                    rxn_class_ctx=rxn_class_ctx,
                )
            z_next = self._strip_condition_token(
                z_next_full,
                batch_first=True,
                inserted=token_inserted,
            )
            flow_scale = torch.nan_to_num(
                self.flow_scale.to(device=z.device, dtype=z.dtype),
                nan=1.0,
                posinf=2.0,
                neginf=-2.0,
            ).clamp(min=-2.0, max=2.0)
            z = z + flow_scale * (z_next - z)
            z = z.masked_fill(null_mask.unsqueeze(-1), 0.0)
            traj.append(z)

        return z, torch.stack(traj, dim=0)  # [(K+1), B, L, D]

    # ---------------------------------------------------------------------
    # Core directional computation
    # ---------------------------------------------------------------------

    def _directional_step(self, tensors: Dict[str, Any], direction: str) -> Dict[str, torch.Tensor]:
        direction_norm = str(direction).lower()
        if direction_norm not in {"forward", "retro"}:
            raise ValueError(f"direction must be 'forward' or 'retro', got {direction}")

        if direction_norm == "retro":
            anchor_which = "tgt"  # Product
            target_which = "src"  # Reactant
            anchor_bond_key = "tgt_bond"
            target_bond_key = "src_bond"
            tgt_element_key = "src_element"
            tgt_aroma_key = "src_aroma"
            tgt_charge_key = "src_charge"
        else:
            anchor_which = "src"  # Reactant
            target_which = "tgt"  # Product
            anchor_bond_key = "src_bond"
            target_bond_key = "tgt_bond"
            tgt_element_key = "tgt_element"
            tgt_aroma_key = "tgt_aroma"
            tgt_charge_key = "tgt_charge"

        anchor_elem = tensors[f"{anchor_which}_element"]
        rxn_class_ids = self._get_rxn_class_ids(
            tensors,
            batch_size=int(anchor_elem.shape[0]),
            device=anchor_elem.device,
        )
        rxn_class_debug: Dict[str, torch.Tensor] = {}

        anchor_enc, anchor_mask = self._encode_graph(
            tensors,
            which=anchor_which,
            rxn_class_ids=rxn_class_ids,
            rxn_class_debug=rxn_class_debug if self.rxn_class_debug_stats else None,
        )
        target_enc, target_mask = self._encode_graph(
            tensors,
            which=target_which,
            rxn_class_ids=rxn_class_ids,
            rxn_class_debug=None,
        )

        anchor_mask_bool = anchor_mask.bool() if anchor_mask.dtype != torch.bool else anchor_mask
        target_mask_bool = target_mask.bool() if target_mask.dtype != torch.bool else target_mask
        masks = self._build_window_masks(anchor_mask_bool)
        null_mask = masks["null_mask"]
        active_mask = masks["active_mask"]
        core_mask = masks["core_mask"]
        dummy_mask = masks["dummy_mask"]

        anchor_bld = anchor_enc.permute(1, 0, 2)  # [B, L, D]
        dir_id, _ = self._build_direction_context(
            direction=direction_norm,
            batch_size=anchor_bld.shape[0],
            device=anchor_bld.device,
            dtype=anchor_bld.dtype,
        )

        delta_source = str(self.decoder_cfg.delta_source or "urf").lower()
        adapter_debug: Dict[str, torch.Tensor] = {}
        if delta_source == "urf":
            z_shared_bld, _ = self._run_urf(
                anchor_bld,
                direction=direction_norm,
                null_mask=null_mask,
                rxn_class_ids=rxn_class_ids,
                rxn_class_debug=rxn_class_debug if self.rxn_class_debug_stats else None,
            )
            endpoint_bld, adapter_debug = self._apply_task_adapter(
                z_shared_bld,
                direction=direction_norm,
                padding_mask=null_mask,
            )
            endpoint_lbd = endpoint_bld.permute(1, 0, 2)
        elif delta_source == "tf":
            endpoint_lbd = target_enc
            endpoint_bld = endpoint_lbd.permute(1, 0, 2)
        elif delta_source == "enc":
            endpoint_lbd = anchor_enc
            endpoint_bld = endpoint_lbd.permute(1, 0, 2)
        else:
            raise ValueError(
                "URFModel supports decoder.delta_source in {'urf','tf','enc'}; "
                f"got {self.decoder_cfg.delta_source}"
            )

        delta_lbd = endpoint_lbd - anchor_enc
        z_decode = self._compose_decoder_input(
            src_enc=anchor_enc,
            delta=delta_lbd,
            z1=endpoint_lbd,
            input_mode=str(self.decoder_cfg.input_mode or "fuse").lower(),
            delta_fuser=self.delta_fuser,
        )
        z_decode = z_decode.masked_fill(null_mask.transpose(0, 1).unsqueeze(-1), 0.0)
        z_decode = self._inject_decoder_direction(z_decode, dir_id)
        z_decode = self._inject_decoder_rxn_class(z_decode, rxn_class_ids)

        if self.rxn_class_enabled and self.rxn_class_debug_stats:
            if self._rxn_class_bias_enabled_for("urf"):
                rxn_class_debug["rxn_class_urf_bias_norm"] = self._summarize_rxn_class_bias_norm(
                    rxn_class_ids,
                    target="urf",
                    dtype=anchor_bld.dtype,
                )
            if self._rxn_class_bias_enabled_for("decoder"):
                rxn_class_debug["rxn_class_decoder_bias_norm"] = self._summarize_rxn_class_bias_norm(
                    rxn_class_ids,
                    target="decoder",
                    dtype=z_decode.dtype,
                )

        dec = self.backbone.M_decoder
        ce_none = nn.CrossEntropyLoss(reduction="none")
        bce_none = nn.BCEWithLogitsLoss(reduction="none")

        encoder_output = self._run_decoder_transformer(
            z_decode,
            null_mask,
            rxn_class_ids=rxn_class_ids,
            rxn_class_debug=rxn_class_debug if self.rxn_class_debug_stats else None,
        )

        anchor_bond = tensors[anchor_bond_key]
        gt_bond = tensors[target_bond_key]
        if self.pretrain_bond_tgt_mask_mode in {"nplus20_all", "all_nplus20", "full_nplus20"}:
            bond_tgt_mask = null_mask
        else:
            bond_tgt_mask = null_mask | target_mask_bool

        bond_result = dec.bond_decoder(
            encoder_output,
            anchor_bond,
            null_mask,
            gt_bond,
            bond_tgt_mask,
            core_mask=core_mask,
            dummy_mask=dummy_mask,
            return_partition_losses=True,
        )
        raw_bond_loss = bond_result["bond_loss"].mean()
        bond_loss_cc = bond_result.get("bond_loss_cc", torch.zeros_like(raw_bond_loss)).mean()
        bond_loss_cd = bond_result.get("bond_loss_cd", torch.zeros_like(raw_bond_loss)).mean()
        bond_loss_dd = bond_result.get("bond_loss_dd", torch.zeros_like(raw_bond_loss)).mean()
        bond_loss_dd_pos = bond_result.get("bond_loss_dd_pos", torch.zeros_like(raw_bond_loss)).mean()
        if {"bond_loss_cc", "bond_loss_cd", "bond_loss_dd"}.issubset(bond_result.keys()):
            bond_loss = (
                float(self.pretrain_bond_cc_weight) * bond_loss_cc
                + float(self.pretrain_bond_cd_weight) * bond_loss_cd
                + float(self.pretrain_bond_dd_weight)
                * (bond_loss_dd + (float(self.pretrain_bond_dd_positive_weight) - 1.0) * bond_loss_dd_pos)
            )
        else:
            bond_loss = raw_bond_loss

        # Node supervision mask: active nodes; forward excludes disappearing slots.
        node_sup_mask = active_mask.clone()
        if direction_norm == "forward":
            forward_drop_mask = (~anchor_mask_bool) & target_mask_bool
            node_sup_mask = node_sup_mask & (~forward_drop_mask)

        active_w = node_sup_mask.float()
        active_denom = active_w.sum().clamp_min(1.0)

        enc_bdl = encoder_output.permute(1, 2, 0)  # [B, D, L]
        charge_logit = dec.charge_head(enc_bdl)
        tgt_charge = tensors[tgt_charge_key].long() + 6
        charge_nll = ce_none(charge_logit, tgt_charge)
        charge_loss = (charge_nll * active_w).sum() / active_denom

        aroma_logit = dec.aroma_head(enc_bdl).squeeze(1)
        tgt_aroma_raw = tensors[tgt_aroma_key]
        tgt_aroma = tgt_aroma_raw.float() if tgt_aroma_raw.dtype == torch.bool else tgt_aroma_raw.bool().float()
        aroma_bce = bce_none(aroma_logit, tgt_aroma)
        aroma_loss = (aroma_bce * active_w).sum() / active_denom

        if direction_norm == "retro":
            tgt_element = tensors[tgt_element_key].long()
            element_logit = dec.element_head(encoder_output).permute(1, 2, 0)  # [B, ntoken, L]
            element_nll = ce_none(element_logit, tgt_element)
            element_loss = self._dummy_element_loss(element_nll, tgt_element, dummy_mask)
        else:
            element_loss = torch.zeros((), device=anchor_enc.device, dtype=anchor_enc.dtype)

        pred_loss = bond_loss + charge_loss + aroma_loss + element_loss

        # Endpoint latent alignment loss (URF-only); keeps interface parity with flow_loss.
        if delta_source == "urf":
            flow_mask = ((~target_mask_bool) & active_mask).unsqueeze(-1).float()
            flow_denom = flow_mask.sum().clamp_min(1.0)
            flow_loss = (((endpoint_bld - target_enc.permute(1, 0, 2)) ** 2) * flow_mask).sum() / flow_denom
        else:
            flow_loss = torch.zeros((), device=anchor_enc.device, dtype=anchor_enc.dtype)

        total_loss = pred_loss + float(self.flow_weight) * flow_loss
        out = {
            "loss": total_loss,
            "flow_loss": flow_loss,
            "pred_loss": pred_loss,
            "bond_loss": bond_loss,
            "bond_loss_cc": bond_loss_cc,
            "bond_loss_cd": bond_loss_cd,
            "bond_loss_dd": bond_loss_dd,
            "element_loss": element_loss,
            "aroma_loss": aroma_loss,
            "charge_loss": charge_loss,
        }
        if adapter_debug:
            out.update(adapter_debug)
        if rxn_class_debug:
            out.update(rxn_class_debug)
        return out

    # ---------------------------------------------------------------------
    # Public train/eval interfaces
    # ---------------------------------------------------------------------

    def forward(
        self,
        tensors: Dict[str, Any],
        direction: str = "forward",
        *,
        joint: bool = False,
        forward_ratio: float = 0.5,
        retro_ratio: float = 0.5,
        lambda_forward: float = 1.0,
        lambda_retro: float = 1.0,
        lambda_cycle: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        if bool(joint):
            return self.joint_step(
                tensors=tensors,
                forward_ratio=float(forward_ratio),
                retro_ratio=float(retro_ratio),
                lambda_forward=float(lambda_forward),
                lambda_retro=float(lambda_retro),
                lambda_cycle=float(lambda_cycle),
            )
        return self._directional_step(tensors=tensors, direction=direction)

    def joint_step(
        self,
        tensors: Dict[str, Any],
        *,
        forward_ratio: float = 0.5,
        retro_ratio: float = 0.5,
        lambda_forward: float = 1.0,
        lambda_retro: float = 1.0,
        lambda_cycle: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """Single-batch joint training.

        Splits one batch into retro/forward sub-batches and aggregates losses.
        """
        if "src_element" in tensors:
            batch_size = int(tensors["src_element"].shape[0])
            device = tensors["src_element"].device
            dtype = tensors["src_element"].dtype
        elif "element" in tensors:
            batch_size = int(tensors["element"].shape[0])
            device = tensors["element"].device
            dtype = tensors["element"].dtype
        else:
            raise KeyError("joint_step requires `src_element` or `element` in tensors")

        if batch_size <= 0:
            z = torch.zeros((), device=device, dtype=torch.float32)
            return {
                "loss": z,
                "flow_loss": z,
                "pred_loss": z,
                "bond_loss": z,
                "bond_loss_cc": z,
                "bond_loss_cd": z,
                "bond_loss_dd": z,
                "element_loss": z,
                "aroma_loss": z,
                "charge_loss": z,
                "cycle_loss": z,
                "retro_loss": z,
                "forward_loss": z,
                "batch_size_retro": torch.tensor(0, device=device),
                "batch_size_forward": torch.tensor(0, device=device),
            }

        ratio_sum = max(1e-8, float(forward_ratio) + float(retro_ratio))
        retro_frac = float(retro_ratio) / ratio_sum
        b_retro = int(round(batch_size * retro_frac))

        # Keep both directions represented when possible.
        if batch_size >= 2 and float(forward_ratio) > 0 and float(retro_ratio) > 0:
            b_retro = max(1, min(batch_size - 1, b_retro))
        else:
            b_retro = max(0, min(batch_size, b_retro))

        perm = torch.randperm(batch_size, device=device)
        retro_idx = perm[:b_retro]
        forward_idx = perm[b_retro:]

        zero = torch.zeros((), device=device, dtype=torch.float32)

        if b_retro > 0:
            retro_batch = self._slice_batch(tensors, retro_idx, full_batch_size=batch_size)
            retro_out = self._directional_step(retro_batch, direction="retro")
        else:
            retro_out = {
                "loss": zero,
                "flow_loss": zero,
                "pred_loss": zero,
                "bond_loss": zero,
                "bond_loss_cc": zero,
                "bond_loss_cd": zero,
                "bond_loss_dd": zero,
                "element_loss": zero,
                "aroma_loss": zero,
                "charge_loss": zero,
            }

        if batch_size - b_retro > 0:
            forward_batch = self._slice_batch(tensors, forward_idx, full_batch_size=batch_size)
            forward_out = self._directional_step(forward_batch, direction="forward")
        else:
            forward_out = {
                "loss": zero,
                "flow_loss": zero,
                "pred_loss": zero,
                "bond_loss": zero,
                "bond_loss_cc": zero,
                "bond_loss_cd": zero,
                "bond_loss_dd": zero,
                "element_loss": zero,
                "aroma_loss": zero,
                "charge_loss": zero,
            }

        w_retro = float(lambda_retro) if b_retro > 0 else 0.0
        w_forward = float(lambda_forward) if (batch_size - b_retro) > 0 else 0.0
        w_sum = max(1e-8, w_retro + w_forward)

        cycle_loss = zero * float(lambda_cycle)  # placeholder for future cycle term

        def combine(key: str) -> torch.Tensor:
            return (w_retro * retro_out[key] + w_forward * forward_out[key]) / w_sum

        total_loss = combine("loss") + cycle_loss

        out = {
            "loss": total_loss,
            "flow_loss": combine("flow_loss"),
            "pred_loss": combine("pred_loss"),
            "bond_loss": combine("bond_loss"),
            "bond_loss_cc": combine("bond_loss_cc"),
            "bond_loss_cd": combine("bond_loss_cd"),
            "bond_loss_dd": combine("bond_loss_dd"),
            "element_loss": combine("element_loss"),
            "aroma_loss": combine("aroma_loss"),
            "charge_loss": combine("charge_loss"),
            "cycle_loss": cycle_loss,
            "retro_loss": retro_out["loss"],
            "forward_loss": forward_out["loss"],
            "batch_size_retro": torch.tensor(int(b_retro), device=device),
            "batch_size_forward": torch.tensor(int(batch_size - b_retro), device=device),
        }
        optional_scalar_keys = sorted(
            (set(retro_out.keys()) & set(forward_out.keys())) - set(out.keys())
        )
        for k in optional_scalar_keys:
            if not (
                isinstance(retro_out[k], torch.Tensor)
                and isinstance(forward_out[k], torch.Tensor)
                and retro_out[k].ndim == 0
                and forward_out[k].ndim == 0
            ):
                continue
            if (k in retro_out) and (k in forward_out):
                out[k] = (w_retro * retro_out[k] + w_forward * forward_out[k]) / w_sum
                out[f"retro_{k}"] = retro_out[k]
                out[f"forward_{k}"] = forward_out[k]
        return out

    @torch.no_grad()
    def get_graph_delta_true_pred_z0_zhat(
        self,
        tensors: Dict[str, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Compatibility hook used by evaluate_smiles diagnostics."""
        src_elem = tensors["src_element"]
        rxn_class_ids = self._get_rxn_class_ids(
            tensors,
            batch_size=int(src_elem.shape[0]),
            device=src_elem.device,
        )
        src_enc, src_mask = self._encode_graph(
            tensors,
            which="src",
            rxn_class_ids=rxn_class_ids,
            rxn_class_debug=None,
        )
        tgt_enc, _ = self._encode_graph(
            tensors,
            which="tgt",
            rxn_class_ids=rxn_class_ids,
            rxn_class_debug=None,
        )

        src_mask_bool = src_mask.bool() if src_mask.dtype != torch.bool else src_mask
        null_mask = self._build_nplusk_padding_mask(src_mask_bool, self.flow_train_dummy_slots)
        active = (~null_mask).float()

        z0_bld = src_enc.permute(1, 0, 2)
        zhat_bld, _ = self._run_urf(
            z0_bld,
            direction="forward",
            null_mask=null_mask,
            rxn_class_ids=rxn_class_ids,
        )
        zhat = zhat_bld.permute(1, 0, 2)

        delta_true = tgt_enc - src_enc
        delta_pred = zhat - src_enc

        denom = active.sum(dim=1, keepdim=True).clamp_min(1.0)

        def pool(x_lbd: torch.Tensor) -> torch.Tensor:
            x_bld = x_lbd.permute(1, 0, 2)
            return (x_bld * active.unsqueeze(-1)).sum(dim=1) / denom

        delta_true_g = pool(delta_true)
        delta_pred_g = pool(delta_pred)
        z0_graph = pool(src_enc)
        zhat_graph = pool(zhat)

        r_type = tensors.get("rxn_type")
        if r_type is not None and isinstance(r_type, torch.Tensor):
            r_type = r_type.to(src_enc.device)

        return delta_true_g, delta_pred_g, z0_graph, zhat_graph, r_type

    @torch.no_grad()
    def sample_structures(
        self,
        tensors: Dict[str, Any],
        temperature: float = 1.0,
        nfe: int = 20,
        ode_method: str = "heun",
        atol: float = 1e-4,
        rtol: float = 1e-4,
        options: Optional[Dict[str, Any]] = None,
        direction: str = "forward",
        blind_ode: bool = False,
        train_consistent: bool = False,
        zero_src_mask_start: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Inference entry compatible with evaluate_smiles.

        URF v1 supports decoder.delta_source in {tf, urf, enc}.
        ODE-related args are accepted for API compatibility but ignored.
        """
        _ = nfe
        _ = ode_method
        _ = atol
        _ = rtol
        _ = options
        _ = train_consistent
        _ = zero_src_mask_start

        direction_norm = str(direction).lower()
        if direction_norm not in {"forward", "retro"}:
            raise ValueError(f"direction must be 'forward' or 'retro', got {direction}")

        if direction_norm == "retro":
            anchor_which = "tgt"
            target_which = "src"
            decode_src_bond = tensors.get("tgt_bond")
            decode_src_element = tensors.get("tgt_element")
            raw_src_mask = tensors.get("tgt_mask")
        else:
            anchor_which = "src"
            target_which = "tgt"
            decode_src_bond = tensors.get("src_bond")
            decode_src_element = tensors.get("src_element", tensors.get("element"))
            raw_src_mask = tensors.get("src_mask")

        if decode_src_bond is None:
            raise KeyError(f"Missing source bond matrix for direction='{direction_norm}'")

        rxn_class_ids = self._get_rxn_class_ids(
            tensors,
            batch_size=int(tensors[f"{anchor_which}_element"].shape[0]),
            device=tensors[f"{anchor_which}_element"].device,
        )
        anchor_enc, anchor_mask = self._encode_graph(
            tensors,
            which=anchor_which,
            rxn_class_ids=rxn_class_ids,
            rxn_class_debug=None,
        )
        anchor_mask_bool = anchor_mask.bool() if anchor_mask.dtype != torch.bool else anchor_mask
        null_mask = self._build_nplusk_padding_mask(anchor_mask_bool, self.flow_train_dummy_slots)

        # For blind eval, keep strict N+20 export window. Otherwise, use oracle union mask.
        target_mask = tensors.get(f"{target_which}_mask")
        if target_mask is None:
            target_mask_bool = torch.zeros_like(anchor_mask_bool)
        else:
            target_mask_bool = target_mask.bool() if target_mask.dtype != torch.bool else target_mask
        global_padding = anchor_mask_bool & target_mask_bool
        decoder_padding_mask = null_mask if bool(blind_ode) else global_padding

        delta_source = str(self.decoder_cfg.delta_source or "urf").lower()
        input_mode = str(self.decoder_cfg.input_mode or "fuse").lower()

        if delta_source == "urf":
            z_shared_bld, _ = self._run_urf(
                anchor_enc.permute(1, 0, 2),
                direction=direction_norm,
                null_mask=null_mask,
                rxn_class_ids=rxn_class_ids,
            )
            endpoint_bld, _ = self._apply_task_adapter(
                z_shared_bld,
                direction=direction_norm,
                padding_mask=null_mask,
            )
            endpoint_lbd = endpoint_bld.permute(1, 0, 2)
            delta = endpoint_lbd - anchor_enc
            z_decode = self._compose_decoder_input(
                src_enc=anchor_enc,
                delta=delta,
                z1=endpoint_lbd,
                input_mode=input_mode,
                delta_fuser=self.delta_fuser,
            )
        elif delta_source == "tf":
            target_enc, _ = self._encode_graph(
                tensors,
                which=target_which,
                rxn_class_ids=rxn_class_ids,
                rxn_class_debug=None,
            )
            delta = target_enc - anchor_enc
            z_decode = self._compose_decoder_input(
                src_enc=anchor_enc,
                delta=delta,
                z1=target_enc,
                input_mode=input_mode,
                delta_fuser=self.delta_fuser,
            )
        elif delta_source == "enc":
            z_decode = anchor_enc
        else:
            raise ValueError(
                "Unsupported eval mode for URFModel: decoder.delta_source must be one of "
                "{'tf','urf','enc'}. "
                f"Got {self.decoder_cfg.delta_source}."
            )

        dir_id, _ = self._build_direction_context(
            direction=direction_norm,
            batch_size=anchor_enc.shape[1],
            device=anchor_enc.device,
            dtype=anchor_enc.dtype,
        )
        z_decode = self._inject_decoder_direction(z_decode, dir_id)
        z_decode = self._inject_decoder_rxn_class(z_decode, rxn_class_ids)
        z_decode = z_decode.masked_fill(decoder_padding_mask.transpose(0, 1).unsqueeze(-1), 0.0)

        sample_out = self._sample_decoder_heads(
            src_embedding=z_decode,
            src_bond=decode_src_bond,
            padding_mask=decoder_padding_mask,
            rxn_class_ids=rxn_class_ids,
        )

        # Lock non-dummy atoms to source identity.
        if decode_src_element is not None and "element" in sample_out:
            src_element = decode_src_element.to(sample_out["element"].device).long()
            pred_element = sample_out["element"].long()
            keep_src_mask = src_element > 0
            locked_element = torch.where(keep_src_mask, src_element, pred_element)
            sample_out["element_raw"] = pred_element
            sample_out["element"] = locked_element
            if "pred_element" in sample_out:
                sample_out["pred_element_raw"] = sample_out["pred_element"]
                sample_out["pred_element"] = locked_element

        # Forward no-growth export policy.
        forward_no_growth_mask = None
        if direction_norm == "forward" and "element" in sample_out and raw_src_mask is not None:
            forward_no_growth_mask = (
                raw_src_mask.to(sample_out["element"].device).bool()
                if raw_src_mask.dtype != torch.bool
                else raw_src_mask.to(sample_out["element"].device)
            )

        if "element" in sample_out:
            export_pad = (
                decoder_padding_mask.to(sample_out["element"].device).bool()
                if decoder_padding_mask.dtype != torch.bool
                else decoder_padding_mask.to(sample_out["element"].device)
            )
            if forward_no_growth_mask is not None:
                export_pad = export_pad | forward_no_growth_mask
            sample_out["element"] = sample_out["element"].masked_fill(export_pad, 0)
            if "pred_element" in sample_out:
                sample_out["pred_element"] = sample_out["pred_element"].masked_fill(export_pad, 0)
            sample_out["export_padding_mask"] = export_pad

        return sample_out
