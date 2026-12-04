"""
flow_nerf_model.py — Bidirectional Continuous Flow Matching over molecular graphs.

Architecture overview
─────────────────────
                     ┌──────────────────────────────────────────┐
  src (Reactant) ──▶ │  MoleculeVAE.encode  →  src_enc [L,B,D] │
  tgt (Product)  ──▶ │  MoleculeVAE.encode  →  tgt_enc [L,B,D] │
                     └──────────────────────────────────────────┘
                                    │
                        ┌───────────▼──────────┐
                        │     _flow_forward     │  FlowHead learns v_θ(z_t,t) ≈ z1-z0
                        │  (unconditional FM)   │  loss = MSE(v_pred, z1-z0) on valid nodes
                        └───────────┬──────────┘
                                    │ delta_z_hat [L,B,D]
                        ┌───────────▼──────────┐
                        │ _build_decoder_embed  │  fuse(z0, Δz) → decoder input
                        └───────────┬──────────┘
                                    │
                        ┌───────────▼──────────┐
                        │  MoleculeDecoder      │  predict tgt_bond / aroma / charge
                        └───────────┬──────────┘
                                    │
                        total_loss = flow_weight * flow_loss + decoder_loss

Tensor layout convention
────────────────────────
  Backbone (MoleculeVAE) uses seq-major:  [L, B, D]
  Flow matching internally uses batch-major [B, L, D] for scatter/gather ops,
  then permutes back before returning.
  src_mask / tgt_mask: [B, L], True = padding (will be ignored in loss).
"""
from __future__ import annotations

from typing import Dict, Any, Tuple, Optional

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .molecule_nerf import MoleculeVAE

from dataclasses import dataclass

# torchdiffeq is optional; required only for adaptive ODE solvers (dopri5, adams).
try:
    import torchdiffeq
    TORCHDIFFEQ_AVAILABLE = True
except ImportError:
    TORCHDIFFEQ_AVAILABLE = False
    torchdiffeq = None


# ──────────────────────────────────────────────────────────────────────────────
# Configuration dataclasses
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class DecoderConfig:
    """Controls how the predicted Δz is turned into the decoder's input embedding.

    delta_source options
    ────────────────────
      "tf"    — teacher-forcing: use the ground-truth Δz = tgt_enc - src_enc.
                Fastest; used during early training.
      "flow"  — use the single-step flow prediction Δz_hat from _flow_forward.
      "ode"   — numerically integrate dz/dt = v_θ(z,t) from t=0→1 with `nfe` steps.
                Most accurate at inference; expensive during training.
      "euler" — single Euler step from t=0: z1 = z0 + v_θ(z0, 0).
      "enc"   — pass src_enc directly (no-op delta; useful for ablation).

    input_mode options
    ──────────────────
      "fuse"  — delta_fuser(concat(z0, Δz)) → [L,B,D].  Learnable mixing.
      "add"   — z0 + Δz.  Simple residual.
      "delta" — Δz only.
      "z1"    — z0 + Δz (alias for add, but uses the resolved z1 variable).
    """
    delta_source: str = "tf"
    input_mode: str = "fuse"
    ode_method: str = "heun"   # solver for delta_source="ode": "heun"|"rk4"|"dopri5"


@dataclass
class FlowSamplingConfig:
    """Controls the distribution of interpolation times t ~ p(t) ∈ [0,1].

    Supported strategies
    ────────────────────
      "uniform"              — t ~ U(0,1).  Standard FM baseline.
      "edge"                 — t concentrated near t=0 ("left"), t=1 ("right"),
                               or both endpoints ("both") within ±edge_eps.
                               Useful to improve boundary accuracy.
      "mixture_edge_uniform" — mixture: p fraction from edge, (1-p) from uniform.
      "beta"                 — t ~ Beta(beta_a, beta_b).  a=b<1 gives U-shaped
                               distribution, emphasising both endpoints.
    """
    t_sampling: str = "uniform"

    # "edge" / "mixture_edge_uniform" parameters
    edge_eps: float = 0.05          # half-width of the endpoint neighbourhood
    edge_sides: str = "left"        # which endpoint(s): "left" | "right" | "both"
    edge_mix_prob: float = 0.5      # fraction of edge samples in mixture mode

    # "beta" parameters
    beta_a: float = 0.5
    beta_b: float = 0.5

    # Optional numeric safety clamp (currently unused, reserved)
    t_min: float = 1e-4
    t_max: float = 1.0 - 1e-4


class SimpleArgs:
    """Minimal stand-in for the full training args namespace.
    Passed to MoleculeVAE; disables VAE / action / solvent / catalyst branches.
    """
    def __init__(self):
        self.local_rank = 0
        self.vae = False
        self.action = False
        self.use_solvent = False
        self.use_catalyst = False
        self.use_temp = False
        self.beta = 0.0


# ──────────────────────────────────────────────────────────────────────────────
# Utility modules
# ──────────────────────────────────────────────────────────────────────────────

class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal positional encoding repurposed for scalar time t ∈ [0,1].

    Embeds a batch of scalars t ∈ ℝ^N into ℝ^{N×dim} using
        emb[i] = [sin(t·ω_0), …, sin(t·ω_{d/2-1}), cos(t·ω_0), …]
    where frequencies ω_k = exp(k · -log(10000) / (d/2-1)).
    """
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        half_dim = dim // 2
        emb = math.log(10000.0) / (half_dim - 1)
        freq = torch.exp(torch.arange(half_dim, dtype=torch.float32) * -emb)
        self.register_buffer("freq", freq)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # Accept both [N] and [N,1] shaped inputs
        if t.dim() == 2:
            t = t.squeeze(-1)
        args = t[:, None] * self.freq[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        # Pad to exact dim if half_dim*2 < dim (odd dim)
        if emb.size(-1) < self.dim:
            pad = torch.zeros(emb.size(0), self.dim - emb.size(-1), device=emb.device)
            emb = torch.cat([emb, pad], dim=-1)
        return emb


class AdaLNBlock(nn.Module):
    """Single transformer block with DiT-style Adaptive LayerNorm (AdaLN).

    Replaces standard learned LN with condition-modulated scale/shift:
        h_out = γ(c) * LayerNorm(h) + β(c)
    where c is a per-molecule conditioning vector [B, D].

    Zero-initialization of the modulation weights ensures the block starts as
    identity, matching the DiT stability recipe.

    Mask convention: ``key_padding_mask`` follows PyTorch convention
      (True = IGNORE, False = ATTEND).
    """

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        # elementwise_affine=False: LN has no learned scale/shift; AdaLN provides them
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        # Modulation MLPs: c → (γ, β); zero-init for identity start
        self.adaLN_attn = nn.Linear(d_model, 2 * d_model)
        self.adaLN_ff   = nn.Linear(d_model, 2 * d_model)
        nn.init.zeros_(self.adaLN_attn.weight); nn.init.zeros_(self.adaLN_attn.bias)
        nn.init.zeros_(self.adaLN_ff.weight);   nn.init.zeros_(self.adaLN_ff.bias)

    def forward(
        self,
        h: torch.Tensor,                           # [B, L, D]
        c: torch.Tensor,                           # [B, D]  conditioning vector
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        c_ = c.unsqueeze(1)                        # [B, 1, D] for broadcasting
        # ── Self-attention sublayer ────────────────────────────────────────
        gamma1, beta1 = self.adaLN_attn(c_).chunk(2, dim=-1)   # each [B, 1, D]
        h_attn = gamma1 * self.norm1(h) + beta1
        attn_out, _ = self.attn(h_attn, h_attn, h_attn, key_padding_mask=key_padding_mask)
        h = h + self.attn_drop(attn_out)
        # ── FFN sublayer ───────────────────────────────────────────────────
        gamma2, beta2 = self.adaLN_ff(c_).chunk(2, dim=-1)     # each [B, 1, D]
        h_ff = gamma2 * self.norm2(h) + beta2
        h = h + self.ff(h_ff)
        return h


class AttentionFlowHead(nn.Module):
    """Attention-augmented flow matching velocity head.

    Supports two time-conditioning modes selected by ``use_adaln``:

    Standard (use_adaln=False)
    ──────────────────────────
    A linear projection maps t_emb [B, T] → [B, 1, D] and is ADDED to z_t
    before Pre-LN TransformerEncoderLayer blocks.

    AdaLN (use_adaln=True)  — DiT-style
    ─────────────────────────────────────
    t_emb is projected to a per-molecule conditioning vector c [B, D] via an
    MLP.  Each AdaLNBlock uses c to predict per-sample scale (γ) and shift (β)
    for its LayerNorm:  h_out = γ·LN(h) + β.
    Weights are zero-initialised so every block starts as identity.

    Mask convention (both modes)
    ────────────────────────────
    ``padding_mask`` ≡ ``src_key_padding_mask``:
      True  → IGNORE (null dummies absent in BOTH src and tgt)
      False → ATTEND (backbone atoms and leaving-group dummies)

    Args:
        latent_dim      : node embedding dimensionality D.
        time_embed_dim  : sinusoidal time embedding width T.
        hidden_dim      : feedforward / MLP hidden width (typically 2·D).
        n_attn_layers   : number of transformer blocks.
        nhead           : attention heads; must divide latent_dim.
        dropout         : dropout inside attention and feedforward layers.
        use_adaln       : if True, use AdaLN blocks; otherwise standard Pre-LN.
    """

    def __init__(
        self,
        latent_dim: int,
        time_embed_dim: int,
        hidden_dim: int,
        n_attn_layers: int = 2,
        nhead: int = 8,
        dropout: float = 0.0,
        use_adaln: bool = False,
    ):
        super().__init__()
        self.use_adaln = use_adaln

        if use_adaln:
            # Project t_emb → conditioning vector c [B, D]
            self.cond_proj = nn.Sequential(
                nn.Linear(time_embed_dim, latent_dim),
                nn.SiLU(),
                nn.Linear(latent_dim, latent_dim),
            )
            self.attn_layers = nn.ModuleList([
                AdaLNBlock(latent_dim, nhead, hidden_dim, dropout)
                for _ in range(n_attn_layers)
            ])
        else:
            # Additive time conditioning (original behaviour)
            self.time_proj = nn.Linear(time_embed_dim, latent_dim)
            self.attn_layers = nn.ModuleList([
                nn.TransformerEncoderLayer(
                    d_model=latent_dim,
                    nhead=nhead,
                    dim_feedforward=hidden_dim,
                    dropout=dropout,
                    batch_first=True,
                    norm_first=True,    # Pre-LN
                )
                for _ in range(n_attn_layers)
            ])

        # Optional conditioning interfaces:
        # - anchor_z: start-point latent (z_start) for the trajectory.
        # - dir_id  : direction token (0=retro, 1=forward).
        # Zero-init keeps backward compatibility when loading older checkpoints.
        self.anchor_proj = nn.Linear(2 * latent_dim, latent_dim)
        self.dir_embed = nn.Embedding(2, latent_dim)
        nn.init.zeros_(self.anchor_proj.weight)
        nn.init.zeros_(self.anchor_proj.bias)
        nn.init.zeros_(self.dir_embed.weight)

        # Final velocity projection MLP (shared by both paths)
        self.out_proj = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(
        self,
        z_t: torch.Tensor,                            # [B, L, D]
        t_emb: torch.Tensor,                          # [B, T]
        padding_mask: Optional[torch.Tensor] = None,  # [B, L] True=ignore
        anchor_z: Optional[torch.Tensor] = None,      # [B, L, D]
        dir_id: Optional[torch.Tensor] = None,        # [B] in {0,1}
    ) -> torch.Tensor:                                 # [B, L, D]
        h = z_t
        if anchor_z is not None:
            if anchor_z.shape != z_t.shape:
                raise ValueError(
                    f"anchor_z shape must match z_t: got {anchor_z.shape} vs {z_t.shape}"
                )
            h = h + self.anchor_proj(torch.cat([z_t, anchor_z], dim=-1))

        if dir_id is not None:
            if dir_id.dim() == 2 and dir_id.shape[-1] == 1:
                dir_id = dir_id.squeeze(-1)
            if dir_id.dim() != 1 or dir_id.shape[0] != z_t.shape[0]:
                raise ValueError(
                    f"dir_id must be [B] (or [B,1]); got shape {dir_id.shape}, B={z_t.shape[0]}"
                )
            dir_bias = self.dir_embed(dir_id.long()).unsqueeze(1)  # [B,1,D]
            h = h + dir_bias

        if self.use_adaln:
            c = self.cond_proj(t_emb)                 # [B, D]
            for block in self.attn_layers:
                h = block(h, c, key_padding_mask=padding_mask)
        else:
            t_cond = self.time_proj(t_emb).unsqueeze(1)   # [B, 1, D]
            h = h + t_cond
            for layer in self.attn_layers:
                h = layer(h, src_key_padding_mask=padding_mask)

        return self.out_proj(h)  # [B, L, D]


# ──────────────────────────────────────────────────────────────────────────────
# Main model
# ──────────────────────────────────────────────────────────────────────────────

class FlowNERFModel(nn.Module):
    """Bidirectional Flow Matching model for reaction prediction.

    Wraps a frozen MoleculeVAE backbone with a trainable flow matching head.
    At training time:
      1. Encode src (reactant) and tgt (product) → node embeddings.
      2. Fit v_θ via MSE on valid (non-padding) nodes.
      3. Build a decoder embedding from the predicted Δz.
      4. Decode → bond / charge / aromaticity predictions.

    Trainable parameters (backbone frozen by default):
      flow_head, time_embed, delta_fuser, flow_scale,
      decoder output heads (bond_decoder, charge_head, aroma_head, latent_head),
      all LayerNorm layers.
    """

    def __init__(
        self,
        latent_dim: int,
        time_embed_dim: int,
        ntoken: int = 128,              # max number of atoms (padding target)
        args: SimpleArgs | None = None,
        flow_weight: float = 1e-2,      # λ_flow: weight on flow loss term
        detach_encoder_for_flow: bool = True,  # stop grad from flow → encoder
        decoder_cfg: DecoderConfig = None,
        flow_sampling_cfg: FlowSamplingConfig = None,
        fm_sigma: float = 0.05,         # noise std for FM interpolation z_t
        dummy_noise_scale: float = 1.0, # std of ADDITIVE noise on dummy (leaving-group) slots;
                                        # preserves encoder's positional embedding while adding
                                        # stochasticity for diverse generation. Never use pure
                                        # replacement (randn) — that destroys positional encoding.
        nfe: int = 20,                  # number of function evaluations for ODE
        backbone_dropout: float = 0.1,  # dropout in Transformer encoder/decoder layers
        flow_n_attn_layers: int = 2,    # self-attention layers in AttentionFlowHead
        flow_attn_dropout: float = 0.0, # dropout inside AttentionFlowHead attention layers
        flow_use_adaln: bool = False,   # if True, use DiT-style AdaLN in flow head blocks
        use_decoupled_retro_flow: bool = False,  # retro-only decoupled local flow toggle
        flow_train_mask_mode: str = "nplus20",  # "union" | "nplus20" | "all" for training flow loss
        flow_train_dummy_slots: int = 20,       # dummy buffer size when using nplus20 (ignored by "all")
        src_encoder_mask_mode: str = "src",     # "src" | "nplus20" | "all" for source-graph encoder attention
        src_encoder_dummy_slots: int = 20,      # dummy buffer size when src_encoder_mask_mode="nplus20"
        pretrain_bond_tgt_mask_mode: str = "target_valid",  # "target_valid" | "nplus20_all"
        pretrain_bond_cc_weight: float = 1.0,   # CC weight in pretrain_tf bond loss
        pretrain_bond_cd_weight: float = 1.0,   # CD weight in pretrain_tf bond loss
        pretrain_bond_dd_weight: float = 1.0,   # DD weight in pretrain_tf bond loss
        pretrain_bond_dd_positive_weight: float = 1.0,  # extra multiplier on DD gt-positive edges
        pretrain_endpoint_mode: str = "tf_delta",  # "tf_delta" | "decoupled_core_static" | "src_noise_decode"
        pretrain_endpoint_noise_scale: float = 1.0,  # std of shared Gaussian base in decoupled pretrain
        pretrain_tf_eval_noise_seed: int = 1234,  # deterministic noise seed for tf sampling parity
        pretrain_dummy_zero_with_pe: bool = False,  # in pretrain_tf, force dummy input to 0 then add PE on dummy slots
        pretrain_dummy_pe_scale: float = 0.1,  # scale for dummy-only positional encoding injection
        dummy_element_zero_weight: float = 1.0,  # upweight target element=0 on dummy slots
        decoupled_flow_loss_scope: str = "window",  # "window" | "dummy" in decoupled retro flow
        decoupled_align_teacher_mode: str = "full_target",  # "full_target" | "dummy_teacher"
        bond_decoder_depth: int = 3,    # depth of each inc/dec branch in BondDecoder
        bond_decoder_ff_mult: int = 2,  # FF expansion ratio in BondDecoder branch blocks
        decoder_use_direction: bool = False,  # inject explicit direction bias into decoder input
        decoder_direction_scale: float = 0.1, # scale for decoder direction bias
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.time_embed_dim = time_embed_dim
        self.ntoken = ntoken
        self.nfe = nfe

        if args is None:
            args = SimpleArgs()
        self.args = args

        self.bond_decoder_depth = max(1, int(bond_decoder_depth))
        self.bond_decoder_ff_mult = max(1, int(bond_decoder_ff_mult))

        # ── Backbone (frozen by default) ───────────────────────────────────────
        self.backbone = MoleculeVAE(
            args=self.args,
            ntoken=self.ntoken,
            dim=self.latent_dim,
            nlayer=8,
            nhead=8,
            dropout=backbone_dropout,
            bond_decoder_depth=self.bond_decoder_depth,
            bond_decoder_ff_mult=self.bond_decoder_ff_mult,
        )

        # ── Flow matching components (trainable) ───────────────────────────────
        self.time_embed = SinusoidalTimeEmbedding(time_embed_dim)
        # AttentionFlowHead: nhead must divide latent_dim (256 / 8 = 32 ✓)
        self.flow_head = AttentionFlowHead(
            latent_dim=latent_dim,
            time_embed_dim=time_embed_dim,
            hidden_dim=2*latent_dim,
            n_attn_layers=flow_n_attn_layers,
            nhead=8,
            dropout=flow_attn_dropout,
            use_adaln=flow_use_adaln,
        )
        # Optional second velocity head for sanity variant-2 (t<0.5 vs t>=0.5).
        self.flow_head_upper = AttentionFlowHead(
            latent_dim=latent_dim,
            time_embed_dim=time_embed_dim,
            hidden_dim=2*latent_dim,
            n_attn_layers=flow_n_attn_layers,
            nhead=8,
            dropout=flow_attn_dropout,
            use_adaln=flow_use_adaln,
        )
        self._flow_sanity_split_head_initialized = False
        # Learnable global scale factor on the predicted velocity
        self.flow_scale = nn.Parameter(torch.tensor(1.0))

        self.flow_weight = float(flow_weight)
        self.detach_encoder_for_flow = detach_encoder_for_flow
        self.fm_sigma = float(fm_sigma)
        self.dummy_noise_scale = float(dummy_noise_scale)
        self.decoder_use_direction = bool(decoder_use_direction)
        self.decoder_direction_scale = float(decoder_direction_scale)
        if self.decoder_direction_scale < 0:
            raise ValueError(
                f"decoder_direction_scale must be >= 0, got {decoder_direction_scale}"
            )
        # Deterministic basis for direction bias (no extra trainable params).
        self.register_buffer(
            "decoder_direction_basis",
            torch.linspace(-1.0, 1.0, steps=self.latent_dim).view(1, 1, self.latent_dim),
        )
        self.use_decoupled_retro_flow = bool(use_decoupled_retro_flow)
        self.flow_train_mask_mode = str(flow_train_mask_mode).lower()
        self.flow_train_dummy_slots = int(flow_train_dummy_slots)
        if self.flow_train_mask_mode not in {"union", "nplus20", "n+20", "all"}:
            raise ValueError(
                f"flow_train_mask_mode must be 'union', 'nplus20', or 'all', got {flow_train_mask_mode}"
            )
        if self.flow_train_dummy_slots < 0:
            raise ValueError(f"flow_train_dummy_slots must be >= 0, got {flow_train_dummy_slots}")
        self.src_encoder_mask_mode = str(src_encoder_mask_mode).lower()
        self.src_encoder_dummy_slots = int(src_encoder_dummy_slots)
        if self.src_encoder_mask_mode not in {"src", "default", "nplus20", "n+20", "all"}:
            raise ValueError(
                "src_encoder_mask_mode must be one of "
                "{'src','default','nplus20','all'}, "
                f"got {src_encoder_mask_mode}"
            )
        if self.src_encoder_dummy_slots < 0:
            raise ValueError(f"src_encoder_dummy_slots must be >= 0, got {src_encoder_dummy_slots}")
        self.pretrain_bond_tgt_mask_mode = str(pretrain_bond_tgt_mask_mode).lower()
        if self.pretrain_bond_tgt_mask_mode not in {
            "target_valid",
            "nplus20_all",
            "all_nplus20",
            "full_nplus20",
        }:
            raise ValueError(
                "pretrain_bond_tgt_mask_mode must be one of "
                "{'target_valid','nplus20_all'}, "
                f"got {pretrain_bond_tgt_mask_mode}"
            )
        self.pretrain_bond_cc_weight = float(pretrain_bond_cc_weight)
        self.pretrain_bond_cd_weight = float(pretrain_bond_cd_weight)
        self.pretrain_bond_dd_weight = float(pretrain_bond_dd_weight)
        self.pretrain_bond_dd_positive_weight = float(pretrain_bond_dd_positive_weight)
        if self.pretrain_bond_dd_positive_weight <= 0:
            raise ValueError(
                f"pretrain_bond_dd_positive_weight must be > 0, got {pretrain_bond_dd_positive_weight}"
            )
        self.pretrain_endpoint_mode = str(pretrain_endpoint_mode).lower()
        if self.pretrain_endpoint_mode not in {"tf_delta", "decoupled_core_static", "src_noise_decode"}:
            raise ValueError(
                "pretrain_endpoint_mode must be one of "
                "{'tf_delta','decoupled_core_static','src_noise_decode'}, "
                f"got {pretrain_endpoint_mode}"
            )
        self.pretrain_endpoint_noise_scale = float(pretrain_endpoint_noise_scale)
        if self.pretrain_endpoint_noise_scale < 0:
            raise ValueError(
                f"pretrain_endpoint_noise_scale must be >= 0, got {pretrain_endpoint_noise_scale}"
            )
        self.pretrain_tf_eval_noise_seed = int(pretrain_tf_eval_noise_seed)
        self.pretrain_dummy_zero_with_pe = bool(pretrain_dummy_zero_with_pe)
        self.pretrain_dummy_pe_scale = float(pretrain_dummy_pe_scale)
        if self.pretrain_dummy_pe_scale < 0:
            raise ValueError(
                f"pretrain_dummy_pe_scale must be >= 0, got {pretrain_dummy_pe_scale}"
            )
        self.dummy_element_zero_weight = float(dummy_element_zero_weight)
        if self.dummy_element_zero_weight <= 0:
            raise ValueError(
                f"dummy_element_zero_weight must be > 0, got {dummy_element_zero_weight}"
            )
        self.decoupled_flow_loss_scope = str(decoupled_flow_loss_scope).lower()
        if self.decoupled_flow_loss_scope not in {"window", "dummy"}:
            raise ValueError(
                "decoupled_flow_loss_scope must be one of "
                "{'window','dummy'}, "
                f"got {decoupled_flow_loss_scope}"
            )
        self.decoupled_align_teacher_mode = str(decoupled_align_teacher_mode).lower()
        if self.decoupled_align_teacher_mode not in {"full_target", "dummy_teacher"}:
            raise ValueError(
                "decoupled_align_teacher_mode must be one of "
                "{'full_target','dummy_teacher'}, "
                f"got {decoupled_align_teacher_mode}"
            )

        if flow_sampling_cfg is None:
            flow_sampling_cfg = FlowSamplingConfig()
        elif isinstance(flow_sampling_cfg, dict):
            flow_sampling_cfg = FlowSamplingConfig(**flow_sampling_cfg)
        self.flow_sampling_cfg = flow_sampling_cfg

        # ── delta_fuser: MLP(z0 ‖ Δz) → decoder input (trainable) ────────────
        self.delta_fuser = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim * 2),
            nn.SiLU(),
            nn.Linear(latent_dim * 2, latent_dim),
        )

        if decoder_cfg is None:
            decoder_cfg = DecoderConfig()
        self.decoder_cfg = decoder_cfg

        self.set_trainable_modules()

    # ──────────────────────────────────────────────────────────────────────────
    # Parameter freeze / unfreeze
    # ──────────────────────────────────────────────────────────────────────────

    def set_trainable_modules(self):
        """Freeze backbone; unfreeze flow head, time embedding, delta fuser, and decoder output heads."""
        # Start from fully frozen
        for p in self.parameters():
            p.requires_grad = False

        # Flow matching components are always trainable
        for p in self.flow_head.parameters():
            p.requires_grad = True
        for p in self.time_embed.parameters():
            p.requires_grad = True
        for p in self.delta_fuser.parameters():
            p.requires_grad = True
        self.flow_scale.requires_grad = True

        # Unfreeze decoder output heads so bond/charge/aroma predictions can adapt
        if hasattr(self.backbone, "M_decoder"):
            dec = self.backbone.M_decoder
            for attr in ("bond_decoder", "element_head", "charge_head", "aroma_head", "latent_head"):
                if hasattr(dec, attr):
                    for p in getattr(dec, attr).parameters():
                        p.requires_grad = True

        # Always unfreeze LayerNorm (stabilises fine-tuning)
        for m in self.modules():
            if isinstance(m, nn.LayerNorm):
                for p in m.parameters():
                    p.requires_grad = True

        # Keep the optional sanity-only split head frozen in normal training.
        for p in self.flow_head_upper.parameters():
            p.requires_grad = False

    def freeze_for_stage2(self) -> dict:
        """Stage 2: freeze the entire model; unfreeze ONLY flow_head.

        Returns a dict with counts for logging:
          {"frozen": <n_frozen_params>, "trainable": <n_trainable_params>, "total": <n_total_params>}
        """
        for p in self.parameters():
            p.requires_grad = False
        for p in self.flow_head.parameters():
            p.requires_grad = True
        frozen    = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        trainable = sum(p.numel() for p in self.parameters() if     p.requires_grad)
        return {"frozen": frozen, "trainable": trainable, "total": frozen + trainable}

    def _init_flow_sanity_split_head(self) -> None:
        """Initialize the t>=0.5 sanity head from the main flow head once."""
        if self._flow_sanity_split_head_initialized:
            return
        with torch.no_grad():
            self.flow_head_upper.load_state_dict(self.flow_head.state_dict(), strict=True)
        self._flow_sanity_split_head_initialized = True

    def freeze_for_flow_sanity(self, variant: int = 3) -> dict:
        """Freeze all modules and unfreeze only flow-head related parameters."""
        v = int(variant)
        if v not in {1, 2, 3, 4, 5}:
            raise ValueError(f"flow_sanity variant must be one of {{1,2,3,4,5}}, got {variant}")

        for p in self.parameters():
            p.requires_grad = False

        for p in self.flow_head.parameters():
            p.requires_grad = True
        for p in self.time_embed.parameters():
            p.requires_grad = True
        self.flow_scale.requires_grad = True

        if v == 2:
            self._init_flow_sanity_split_head()
            for p in self.flow_head_upper.parameters():
                p.requires_grad = True

        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"frozen": frozen, "trainable": trainable, "total": frozen + trainable}

    def freeze_for_linear_probe_heads_only(self) -> dict:
        """Freeze all modules and unfreeze decoder attribute heads only.

        Trainable modules:
          - M_decoder.element_head
          - M_decoder.bond_decoder
          - M_decoder.charge_head
          - M_decoder.aroma_head
        """
        for p in self.parameters():
            p.requires_grad = False
        if hasattr(self.backbone, "M_decoder"):
            dec = self.backbone.M_decoder
            for attr in ("element_head", "bond_decoder", "charge_head", "aroma_head"):
                if hasattr(dec, attr):
                    for p in getattr(dec, attr).parameters():
                        p.requires_grad = True
        delta_fuser_params = list(self.delta_fuser.parameters())
        for p in delta_fuser_params:
            p.requires_grad = True
        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"frozen": frozen, "trainable": trainable, "total": frozen + trainable}

    def unfreeze_all(self) -> dict:
        """Unfreeze all parameters for full-network fine-tuning."""
        for p in self.parameters():
            p.requires_grad = True
        for p in self.backbone.M_encoder.parameters():
            p.requires_grad = False
        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"frozen": frozen, "trainable": trainable, "total": frozen + trainable}

    # ──────────────────────────────────────────────────────────────────────────
    # Time sampling
    # ──────────────────────────────────────────────────────────────────────────

    def _sample_t(self, N: int, device: torch.device) -> torch.Tensor:
        """Sample N interpolation times t ∈ [0,1] according to FlowSamplingConfig."""
        cfg = self.flow_sampling_cfg
        if cfg is None:
            mode = "uniform"
        elif isinstance(cfg, dict):
            mode = (cfg.get("t_sampling") or "uniform").lower()
        else:
            mode = (cfg.t_sampling or "uniform").lower()

        if mode == "uniform":
            t = torch.rand(N, device=device)

        elif mode == "edge":
            # Concentrate samples near t=0, t=1, or both endpoints
            eps = float(cfg.get("edge_eps") if isinstance(cfg, dict) else cfg.edge_eps)
            edge_sides = cfg.get("edge_sides") if isinstance(cfg, dict) else cfg.edge_sides
            if edge_sides == "left":
                t = eps * torch.rand(N, device=device)
            elif edge_sides == "right":
                t = 1.0 - eps * torch.rand(N, device=device)
            elif edge_sides == "both":
                u = torch.rand(N, device=device)
                left = eps * torch.rand(N, device=device)
                right = 1.0 - eps * torch.rand(N, device=device)
                t = torch.where(u < 0.5, left, right)
            else:
                raise ValueError(f"Unknown edge_sides={edge_sides}")

        elif mode == "mixture_edge_uniform":
            # p fraction from edge neighbourhood, (1-p) from uniform
            p = float(cfg.get("edge_mix_prob") if isinstance(cfg, dict) else cfg.edge_mix_prob)
            eps = float(cfg.get("edge_eps") if isinstance(cfg, dict) else cfg.edge_eps)
            edge_sides = cfg.get("edge_sides") if isinstance(cfg, dict) else cfg.edge_sides
            u = torch.rand(N, device=device)
            t_uni = torch.rand(N, device=device)
            if edge_sides == "left":
                t_edge = eps * torch.rand(N, device=device)
            elif edge_sides == "right":
                t_edge = 1.0 - eps * torch.rand(N, device=device)
            elif edge_sides == "both":
                u2 = torch.rand(N, device=device)
                left = eps * torch.rand(N, device=device)
                right = 1.0 - eps * torch.rand(N, device=device)
                t_edge = torch.where(u2 < 0.5, left, right)
            else:
                raise ValueError(f"Unknown edge_sides={edge_sides}")
            t = torch.where(u < p, t_edge, t_uni)

        elif mode == "beta":
            # Beta(a,b) with a=b<1 emphasises both endpoints
            a = float(cfg.get("beta_a") if isinstance(cfg, dict) else cfg.beta_a)
            b = float(cfg.get("beta_b") if isinstance(cfg, dict) else cfg.beta_b)
            dist = torch.distributions.Beta(a, b)
            t = dist.sample((N,)).to(device)

        else:
            raise ValueError(f"Unknown t_sampling={mode}")

        return t

    # ──────────────────────────────────────────────────────────────────────────
    # Encoding
    # ──────────────────────────────────────────────────────────────────────────

    def _encode_src_tgt_nodes(
        self,
        tensors: Dict[str, Any],
        src_mask_mode_override: Optional[str] = None,
        tgt_mask_mode_override: Optional[str] = None,
        dummy_slots_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode reactant and product graphs.
        Returns (src_enc, tgt_enc, src_mask, tgt_mask), all detached from backbone
        if detach_encoder_for_flow=True (applied later in _flow_forward).
        """
        src_enc, src_mask = self._encode_graph(
            tensors,
            which="src",
            mask_mode_override=src_mask_mode_override,
            dummy_slots_override=dummy_slots_override,
        )  # [L,B,D], [B,L]
        tgt_enc, tgt_mask = self._encode_graph(
            tensors,
            which="tgt",
            mask_mode_override=tgt_mask_mode_override,
            dummy_slots_override=dummy_slots_override,
        )
        return src_enc, tgt_enc, src_mask, tgt_mask

    def _encode_graph(
        self,
        tensors: Dict[str, Any],
        which: str = "src",
        mask_mode_override: Optional[str] = None,
        dummy_slots_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode one graph with optional source-side mask expansion policy."""
        dummy_slots = (
            int(self.src_encoder_dummy_slots)
            if dummy_slots_override is None
            else int(dummy_slots_override)
        )
        if mask_mode_override is not None:
            return self.backbone.encode(
                tensors,
                which=which,
                mask_mode=str(mask_mode_override),
                dummy_slots=dummy_slots,
            )
        if which == "src":
            return self.backbone.encode(
                tensors,
                which="src",
                mask_mode=self.src_encoder_mask_mode,
                dummy_slots=dummy_slots,
            )
        return self.backbone.encode(tensors, which=which)

    @staticmethod
    def _swap_src_tgt_tensors(tensors: Dict[str, Any]) -> Dict[str, Any]:
        """Swap all `src_*` and `tgt_*` keys in a tensor dict (same as train-time swap)."""
        swapped: Dict[str, Any] = {}
        for k, v in tensors.items():
            if k.startswith("src_"):
                swapped["tgt_" + k[4:]] = v
            elif k.startswith("tgt_"):
                swapped["src_" + k[4:]] = v
            else:
                swapped[k] = v
        return swapped

    @torch.no_grad()
    def get_graph_delta_true_pred_z0_zhat(
        self, tensors: Dict[str, Any]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Graph-level tensors for eval/viz: delta_true, delta_pred, z0, zhat, r_type.

        Pools node-level [L, B, D] to graph-level [B, D] by averaging over valid (non-padding) nodes.
        Returns:
            delta_true_g: [B, D] ground-truth Δz = mean over valid nodes of (tgt_enc - src_enc)
            delta_pred_g: [B, D] flow-predicted Δz (same pooling)
            z0_graph:    [B, D] pooled src_enc
            zhat_graph:  [B, D] pooled (src_enc + delta_z_hat)
            r_type:      [B] or None, reaction type from tensors (e.g. rxn_type)
        """
        src_enc, tgt_enc, src_mask, tgt_mask = self._encode_src_tgt_nodes(tensors)
        delta_z_true = tgt_enc - src_enc
        _, delta_z_hat = self._flow_forward(
            src_enc,
            tgt_enc,
            src_mask,
            tgt_mask,
            flow_mask_mode=self.flow_train_mask_mode,
            dummy_slots=self.flow_train_dummy_slots,
        )

        # Pool over active nodes under the same mask policy used for flow prediction.
        src_bool = src_mask.bool() if src_mask.dtype != torch.bool else src_mask
        tgt_bool = tgt_mask.bool() if tgt_mask.dtype != torch.bool else tgt_mask
        global_padding = self._build_flow_padding_mask(
            src_bool,
            tgt_bool,
            mode=self.flow_train_mask_mode,
            dummy_slots=self.flow_train_dummy_slots,
        )
        valid = (~global_padding).float()  # [B, L], 1 = active under selected flow mask policy
        denom = valid.sum(dim=1, keepdim=True).clamp(min=1e-8)

        def pool(x: torch.Tensor) -> torch.Tensor:
            # x [L, B, D] -> [B, D]
            return (x.permute(1, 0, 2) * valid.unsqueeze(-1)).sum(dim=1) / denom.squeeze(-1).unsqueeze(-1)

        delta_true_g = pool(delta_z_true)
        delta_pred_g = pool(delta_z_hat)
        z0_graph = pool(src_enc)
        zhat_graph = pool(src_enc + delta_z_hat)

        r_type = tensors.get("rxn_type")
        if r_type is not None and isinstance(r_type, torch.Tensor):
            r_type = r_type.to(src_enc.device)

        return delta_true_g, delta_pred_g, z0_graph, zhat_graph, r_type

    # ──────────────────────────────────────────────────────────────────────────
    # Flow velocity interface
    # ──────────────────────────────────────────────────────────────────────────

    def flow_v(
        self,
        z_t: torch.Tensor,                         # [B, L, D]  batch-major
        t_emb: torch.Tensor,                       # [B, T]     one embedding per molecule
        padding_mask: Optional[torch.Tensor] = None,  # [B, L]  True=ignore (null dummies)
        anchor_z: Optional[torch.Tensor] = None,       # [B, L, D]
        dir_id: Optional[torch.Tensor] = None,         # [B] in {0,1}
    ) -> torch.Tensor:                              # [B, L, D]
        """Compute scaled velocity  v = flow_scale · AttentionFlowHead(z_t, t_emb, mask).

        Args:
            z_t         : [B, L, D]  node embeddings at interpolation time t.
            t_emb       : [B, T]     sinusoidal time embedding, one per molecule.
            padding_mask: [B, L] bool, True = null-dummy position to IGNORE in attention.
                          Dummy (leaving-group) nodes must be False so they can attend.
        Returns:
            v           : [B, L, D]  predicted transport velocity for all positions.
        """
        return self.flow_scale * self.flow_head(
            z_t=z_t,
            t_emb=t_emb,
            padding_mask=padding_mask,
            anchor_z=anchor_z,
            dir_id=dir_id,
        )

    @staticmethod
    def _direction_to_id(direction: Optional[str]) -> Optional[int]:
        if direction is None:
            return None
        direction_norm = str(direction).lower()
        if direction_norm == "retro":
            return 0
        if direction_norm == "forward":
            return 1
        raise ValueError(f"direction must be 'forward' or 'retro', got {direction}")

    def _build_dir_id_batch(
        self,
        direction: Optional[str],
        batch_size: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        dir_id = self._direction_to_id(direction)
        if dir_id is None:
            return None
        return torch.full((batch_size,), dir_id, device=device, dtype=torch.long)

    def _inject_decoder_direction(
        self,
        z_input: torch.Tensor,              # [L,B,D] or [B,L,D]
        dir_id: Optional[torch.Tensor],     # [B] (0=retro,1=forward)
    ) -> torch.Tensor:
        """Inject explicit direction bias into decoder input."""
        if (not self.decoder_use_direction) or dir_id is None:
            return z_input
        if z_input.dim() != 3:
            raise ValueError(f"z_input must be rank-3, got shape={tuple(z_input.shape)}")
        if dir_id.dim() == 2 and dir_id.shape[-1] == 1:
            dir_id = dir_id.squeeze(-1)
        if dir_id.dim() != 1:
            raise ValueError(f"dir_id must be [B] or [B,1], got shape={tuple(dir_id.shape)}")

        B = dir_id.shape[0]
        sign = torch.where(dir_id.long() == 0, 1.0, -1.0).to(device=z_input.device, dtype=z_input.dtype)
        basis = self.decoder_direction_basis.to(device=z_input.device, dtype=z_input.dtype)
        scale = float(self.decoder_direction_scale)

        if z_input.shape[1] == B:      # [L, B, D]
            bias = sign.view(1, B, 1) * basis
        elif z_input.shape[0] == B:    # [B, L, D]
            bias = sign.view(B, 1, 1) * basis
        else:
            raise ValueError(
                f"Cannot align dir_id(B={B}) with z_input shape={tuple(z_input.shape)}"
            )
        return z_input + scale * bias

    # ──────────────────────────────────────────────────────────────────────────
    # Core flow matching forward
    # ──────────────────────────────────────────────────────────────────────────

    def _build_nplusk_padding_mask(self, src_mask_bool: torch.Tensor, k: int = 20) -> torch.Tensor:
        """Build [B,L] padding mask from source length with fixed dummy buffer (N+k)."""
        B, L = src_mask_bool.shape
        n_lens = (~src_mask_bool).sum(dim=1)               # [B]
        eval_lens = (n_lens + int(k)).clamp_max(L)         # [B]
        idx = torch.arange(L, device=src_mask_bool.device).unsqueeze(0).expand(B, L)
        return idx >= eval_lens.unsqueeze(1)               # [B, L], True=padding

    def _build_flow_padding_mask(
        self,
        src_mask_bool: torch.Tensor,
        tgt_mask_bool: Optional[torch.Tensor] = None,
        mode: str = "union",
        dummy_slots: int = 20,
    ) -> torch.Tensor:
        """Build [B,L] flow/ODE padding mask under the configured policy.

        Returns bool mask with True=padding (masked), False=active.
        """
        mode_norm = str(mode or "union").lower()
        if mode_norm in {"all", "unmask", "full", "none"}:
            return torch.zeros_like(src_mask_bool, dtype=torch.bool)
        if mode_norm in {"nplus20", "n+20"}:
            return self._build_nplusk_padding_mask(src_mask_bool, k=dummy_slots)
        if mode_norm == "union":
            if tgt_mask_bool is not None:
                return src_mask_bool & tgt_mask_bool
            return src_mask_bool
        raise ValueError(f"Unknown flow_mask_mode={mode}")

    def _build_dummy_positional_prior(
        self,
        seq_len: int,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return the per-slot positional prior used to seed dummy-node flow starts."""
        pos_mod = self.backbone.M_encoder.atom_encoder.position_embedding
        pe = pos_mod.pe[:seq_len].to(device=device, dtype=dtype)  # [L, 1, D]
        return pe.expand(seq_len, batch_size, -1)                # [L, B, D]

    def _build_pretrain_decoupled_endpoints(
        self,
        src_enc: torch.Tensor,        # [L, B, D]
        tgt_enc: torch.Tensor,        # [L, B, D]
        src_mask_bool: torch.Tensor,  # [B, L]
        dummy_slots: int,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build explicit latent endpoints for decoupled Stage-1 pretraining."""
        L, B, _ = src_enc.shape
        device = src_enc.device
        dtype = src_enc.dtype

        n_lens = (~src_mask_bool).sum(dim=1)  # [B]
        eval_lens = (n_lens + int(dummy_slots)).clamp_max(L)
        idx = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        null_mask = idx >= eval_lens.unsqueeze(1)
        dummy_mask = (idx >= n_lens.unsqueeze(1)) & (~null_mask)
        core_mask = idx < n_lens.unsqueeze(1)
        active_mask = ~null_mask

        # Shared Gaussian base with additive positional prior.
        pe = self._build_dummy_positional_prior(
            seq_len=L,
            batch_size=B,
            device=device,
            dtype=dtype,
        )
        if generator is None:
            noise = torch.randn_like(src_enc)
        else:
            noise = torch.randn(
                src_enc.shape,
                generator=generator,
                device=device,
                dtype=dtype,
            )
        shared_base = pe + self.pretrain_endpoint_noise_scale * noise
        z0 = shared_base.clone()
        z1 = shared_base.clone()

        core_mask_lbd = core_mask.transpose(0, 1).unsqueeze(-1)   # [L, B, 1]
        dummy_mask_lbd = dummy_mask.transpose(0, 1).unsqueeze(-1) # [L, B, 1]
        z0 = torch.where(core_mask_lbd, src_enc, z0)
        z1 = torch.where(core_mask_lbd, src_enc, z1)
        z1 = torch.where(dummy_mask_lbd, tgt_enc, z1)

        if self.pretrain_endpoint_mode == "decoupled_core_static" and not getattr(self, "_printed_pretrain_endpoint_debug", False):
            delta_norm = (z1 - z0).norm(dim=-1).transpose(0, 1)  # [B, L]

            def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> float:
                denom = mask.float().sum().clamp_min(1.0)
                return float((x * mask.float()).sum().item() / denom.item())

            print("\n" + "=" * 50)
            print("[DEBUG] Pretrain Decoupled Endpoint Diagnostics:")
            print(
                f"mean_counts core={core_mask.float().sum(dim=1).mean().item():.2f} "
                f"dummy={dummy_mask.float().sum(dim=1).mean().item():.2f} "
                f"null={null_mask.float().sum(dim=1).mean().item():.2f}"
            )
            print(
                f"delta_norm mean(core/dummy/null)="
                f"{_masked_mean(delta_norm, core_mask):.4f}/"
                f"{_masked_mean(delta_norm, dummy_mask):.4f}/"
                f"{_masked_mean(delta_norm, null_mask):.4f}"
            )
            print("=" * 50 + "\n")
            self._printed_pretrain_endpoint_debug = True

        return z0, z1, core_mask, dummy_mask, null_mask, active_mask

    def _build_pretrain_src_noise_decode_input(
        self,
        src_enc: torch.Tensor,        # [L, B, D]
        src_mask_bool: torch.Tensor,  # [B, L]
        dummy_slots: int,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build Stage-1 ablation input: core=Enc(P), dummy/null=noise+PE, no Enc(R)."""
        L, B, _ = src_enc.shape
        device = src_enc.device
        dtype = src_enc.dtype

        n_lens = (~src_mask_bool).sum(dim=1)  # [B]
        eval_lens = (n_lens + int(dummy_slots)).clamp_max(L)
        idx = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        null_mask = idx >= eval_lens.unsqueeze(1)
        dummy_mask = (idx >= n_lens.unsqueeze(1)) & (~null_mask)
        core_mask = idx < n_lens.unsqueeze(1)
        active_mask = ~null_mask

        pe = self._build_dummy_positional_prior(
            seq_len=L,
            batch_size=B,
            device=device,
            dtype=dtype,
        )
        if generator is None:
            noise = torch.randn_like(src_enc)
        else:
            noise = torch.randn(
                src_enc.shape,
                generator=generator,
                device=device,
                dtype=dtype,
            )
        shared_base = pe + self.pretrain_endpoint_noise_scale * noise
        z_input = shared_base.clone()
        core_mask_lbd = core_mask.transpose(0, 1).unsqueeze(-1)  # [L, B, 1]
        z_input = torch.where(core_mask_lbd, src_enc, z_input)

        if self.pretrain_endpoint_mode == "src_noise_decode" and not getattr(self, "_printed_pretrain_src_noise_debug", False):
            z_norm = z_input.norm(dim=-1).transpose(0, 1)  # [B, L]

            def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> float:
                denom = mask.float().sum().clamp_min(1.0)
                return float((x * mask.float()).sum().item() / denom.item())

            print("\n" + "=" * 50)
            print("[DEBUG] Pretrain Src-Noise Decode Diagnostics:")
            print(
                f"mean_counts core={core_mask.float().sum(dim=1).mean().item():.2f} "
                f"dummy={dummy_mask.float().sum(dim=1).mean().item():.2f} "
                f"null={null_mask.float().sum(dim=1).mean().item():.2f}"
            )
            print(
                f"z_input_norm mean(core/dummy/null)="
                f"{_masked_mean(z_norm, core_mask):.4f}/"
                f"{_masked_mean(z_norm, dummy_mask):.4f}/"
                f"{_masked_mean(z_norm, null_mask):.4f}"
            )
            print("=" * 50 + "\n")
            self._printed_pretrain_src_noise_debug = True

        return z_input, core_mask, dummy_mask, null_mask, active_mask

    def _build_decoupled_retro_flow_state(
        self,
        src_enc: torch.Tensor,        # [L, B, D]
        tgt_enc: torch.Tensor,        # [L, B, D]
        src_mask_bool: torch.Tensor,  # [B, L]
        tgt_mask_bool: torch.Tensor,  # [B, L]
        dummy_slots: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build decoupled retro FM endpoints and masks over the N+20 window."""
        L, B, D = src_enc.shape
        device = src_enc.device
        dtype = src_enc.dtype

        ode_padding_mask = self._build_nplusk_padding_mask(src_mask_bool, k=dummy_slots)  # [B, L]
        window_mask = ~ode_padding_mask
        src_bld = src_enc.permute(1, 0, 2)  # [B, L, D]
        tgt_bld = tgt_enc.permute(1, 0, 2)
        pe_bld = self._build_dummy_positional_prior(
            seq_len=L,
            batch_size=B,
            device=device,
            dtype=dtype,
        ).permute(1, 0, 2)  # [B, L, D]

        # PE is ADDED to the z0 base distribution (noise), never concatenated.
        z0_bld = pe_bld + torch.randn_like(src_bld)
        z1_bld = z0_bld.clone()

        is_core = (~src_mask_bool) & (~tgt_mask_bool) & window_mask
        is_active_dummy = src_mask_bool & (~tgt_mask_bool) & window_mask
        is_padding_dummy = src_mask_bool & tgt_mask_bool & window_mask
        move_mask = is_active_dummy

        z0_bld = torch.where(is_core.unsqueeze(-1), src_bld, z0_bld)
        z1_bld = torch.where(is_core.unsqueeze(-1), src_bld, z1_bld)
        z1_bld = torch.where(is_active_dummy.unsqueeze(-1), tgt_bld, z1_bld)

        # Out-of-window slots are irrelevant to the decoupled FM objective; keep them inert.
        outside_mask = (~window_mask).unsqueeze(-1)
        z0_bld = z0_bld.masked_fill(outside_mask, 0.0)
        z1_bld = z1_bld.masked_fill(outside_mask, 0.0)

        if self.use_decoupled_retro_flow and not getattr(self, "_printed_decoupled_retro_flow_debug", False):
            cover_ok = bool(((is_core | is_active_dummy | is_padding_dummy) == window_mask).all().item())
            disjoint_ok = bool(
                ((is_core & is_active_dummy).sum() == 0)
                and ((is_core & is_padding_dummy).sum() == 0)
                and ((is_active_dummy & is_padding_dummy).sum() == 0)
            )
            v_target = z1_bld - z0_bld
            v_norm = v_target.norm(dim=-1)

            def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> float:
                denom = mask.float().sum().clamp_min(1.0)
                return float((x * mask.float()).sum().item() / denom.item())

            print("\n" + "=" * 50)
            print("[DEBUG] Decoupled Retro Flow Diagnostics:")
            print(
                f"mean_counts core={is_core.float().sum(dim=1).mean().item():.2f} "
                f"active_dummy={is_active_dummy.float().sum(dim=1).mean().item():.2f} "
                f"padding_dummy={is_padding_dummy.float().sum(dim=1).mean().item():.2f}"
            )
            print(
                f"partition_checks cover_window={cover_ok} disjoint={disjoint_ok} "
                f"window_mean={window_mask.float().sum(dim=1).mean().item():.2f}"
            )
            print(
                f"target_vnorm mean(core/active/padding)="
                f"{_masked_mean(v_norm, is_core):.4f}/"
                f"{_masked_mean(v_norm, is_active_dummy):.4f}/"
                f"{_masked_mean(v_norm, is_padding_dummy):.4f}"
            )
            print("=" * 50 + "\n")
            self._printed_decoupled_retro_flow_debug = True

        return (
            z0_bld,
            z1_bld,
            window_mask,
            is_core,
            is_active_dummy,
            is_padding_dummy,
            ode_padding_mask,
            move_mask,
        )

    def _build_decoupled_retro_source_rollout_state(
        self,
        src_enc: torch.Tensor,        # [L, B, D]
        src_mask_bool: torch.Tensor,  # [B, L]
        dummy_slots: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build the source-only decoupled rollout start used by ODE/Euler inference paths."""
        L, B, D = src_enc.shape
        device = src_enc.device
        dtype = src_enc.dtype

        ode_padding_mask = self._build_nplusk_padding_mask(src_mask_bool, k=dummy_slots)
        window_mask = ~ode_padding_mask
        src_bld = src_enc.permute(1, 0, 2)  # [B, L, D]
        pe_bld = self._build_dummy_positional_prior(
            seq_len=L,
            batch_size=B,
            device=device,
            dtype=dtype,
        ).permute(1, 0, 2)

        z0_bld = pe_bld + torch.randn_like(src_bld)
        core_mask = (~src_mask_bool) & window_mask
        move_mask = src_mask_bool & window_mask
        z0_bld = torch.where(core_mask.unsqueeze(-1), src_bld, z0_bld)
        z0_bld = z0_bld.masked_fill((~window_mask).unsqueeze(-1), 0.0)
        return z0_bld.permute(1, 0, 2), ode_padding_mask, move_mask, window_mask

    def _build_decoupled_align_teacher_latent(
        self,
        src_enc: torch.Tensor,        # [L, B, D]
        tgt_enc: torch.Tensor,        # [L, B, D]
        src_mask_bool: torch.Tensor,  # [B, L]
        tgt_mask_bool: torch.Tensor,  # [B, L]
        dummy_slots: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build Stage-3 teacher latent: core fixed, only active dummy gets target latent."""
        z0_roll, ode_padding_mask, move_mask, window_mask = self._build_decoupled_retro_source_rollout_state(
            src_enc,
            src_mask_bool,
            dummy_slots=dummy_slots,
        )
        z_teacher_bld = z0_roll.permute(1, 0, 2).clone()  # [B, L, D]
        tgt_bld = tgt_enc.permute(1, 0, 2)
        is_active_dummy = src_mask_bool & (~tgt_mask_bool) & window_mask
        dummy_window_mask = src_mask_bool & window_mask
        z_teacher_bld = torch.where(is_active_dummy.unsqueeze(-1), tgt_bld, z_teacher_bld)
        return z0_roll, z_teacher_bld, ode_padding_mask, move_mask, window_mask, dummy_window_mask

    def _flow_forward(
        self,
        src_enc: torch.Tensor,                     # [L, B, D]
        tgt_enc: torch.Tensor,                     # [L, B, D]
        src_mask: torch.Tensor,                    # [B, L] True=padding (src graph)
        tgt_mask: Optional[torch.Tensor] = None,   # [B, L] True=padding (tgt graph)
        flow_mask_mode: str = "union",             # "union" | "nplus20" | "all"
        dummy_slots: int = 20,                     # used only when flow_mask_mode="nplus20"
        direction: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Node-level Flow Matching (legacy or decoupled-retro mode)."""
        L, B, D = src_enc.shape
        device = src_enc.device
        dir_id_batch = self._build_dir_id_batch(direction, B, device)

        # Optionally stop gradient from flowing back into the encoder
        src_fm = src_enc.detach() if self.detach_encoder_for_flow else src_enc
        tgt_fm = tgt_enc.detach() if self.detach_encoder_for_flow else tgt_enc

        # ── 1. Structural masks ────────────────────────────────────────────────
        src_mask_bool = src_mask.bool() if src_mask.dtype != torch.bool else src_mask
        tgt_mask_bool = None
        if tgt_mask is not None:
            tgt_mask_bool = tgt_mask.bool() if tgt_mask.dtype != torch.bool else tgt_mask

        if not self.use_decoupled_retro_flow:
            # Legacy FM: all active nodes along the chosen mask policy follow the straight path.
            z0 = src_fm.permute(1, 0, 2)   # [B, L, D]
            z1 = tgt_fm.permute(1, 0, 2)

            mode = str(flow_mask_mode or "union").lower()
            global_padding = self._build_flow_padding_mask(
                src_mask_bool,
                tgt_mask_bool,
                mode=mode,
                dummy_slots=dummy_slots,
            )
            valid_mask = (~global_padding).bool()   # [B, L] True = active atom for FM loss

            if mode in {"nplus20", "n+20"} and not getattr(self, "_printed_flow_mask_debug", False):
                flow_active_lens = (~global_padding).sum(dim=1)
                expected_lens = ((~src_mask_bool).sum(dim=1) + int(dummy_slots)).clamp_max(src_mask_bool.shape[1])
                exact_match = bool((flow_active_lens == expected_lens).all().item())
                print("\n" + "=" * 50)
                print("[DEBUG] Train Flow Mask (N+20) Diagnostics:")
                print(
                    f"all(flow_active == clamp(src_len+{int(dummy_slots)})) = {exact_match} "
                    f"(first8 flow={flow_active_lens[:8].tolist()}, expected={expected_lens[:8].tolist()})"
                )
                print("=" * 50 + "\n")
                self._printed_flow_mask_debug = True
            if mode in {"all", "unmask", "full", "none"} and not getattr(self, "_printed_flow_mask_all_debug", False):
                flow_active_lens = (~global_padding).sum(dim=1)
                expected_lens = torch.full_like(flow_active_lens, src_mask_bool.shape[1])
                exact_match = bool((flow_active_lens == expected_lens).all().item())
                print("\n" + "=" * 50)
                print("[DEBUG] Train Flow Mask (ALL) Diagnostics:")
                print(
                    f"all(flow_active == L) = {exact_match} "
                    f"(first8 flow={flow_active_lens[:8].tolist()}, L={src_mask_bool.shape[1]})"
                )
                print("=" * 50 + "\n")
                self._printed_flow_mask_all_debug = True

            # Legacy dummy prior: preserve encoded product latent and add small noise only
            # on leaving-group slots that are real in the target graph.
            if tgt_mask_bool is not None:
                dummy_mask = src_mask_bool & (~tgt_mask_bool)
                if dummy_mask.any():
                    dummy_noise = torch.randn_like(z0) * self.dummy_noise_scale
                    z0 = torch.where(dummy_mask.unsqueeze(-1), z0 + dummy_noise, z0)

            if valid_mask.sum() == 0:
                return torch.zeros([], device=device), torch.zeros_like(src_enc)

            t = self._sample_t(B, device=device)
            t_emb = self.time_embed(t)
            t_bld = t.view(B, 1, 1)
            zt = (1.0 - t_bld) * z0 + t_bld * z1
            if self.fm_sigma > 0:
                zt = zt + self.fm_sigma * torch.randn_like(z0)
            v_target = z1 - z0
            v_pred = self.flow_v(
                z_t=zt,
                t_emb=t_emb,
                padding_mask=global_padding,
                anchor_z=z0,
                dir_id=dir_id_batch,
            )

            valid_3d = valid_mask.unsqueeze(-1).float()
            n_valid = valid_mask.float().sum().clamp_min(1.0)
            flow_loss = ((v_pred - v_target).pow(2) * valid_3d).sum() / n_valid
            delta_full = (v_pred * valid_3d).permute(1, 0, 2)
            return flow_loss, delta_full

        # ── 2. Decoupled retro FM (N+20 only) ──────────────────────────────────
        if tgt_mask_bool is None:
            tgt_mask_bool = src_mask_bool.clone()

        (
            z0_bld,
            z1_bld,
            window_mask,
            _is_core,
            is_active_dummy,
            _is_padding_dummy,
            ode_padding_mask,
            _move_mask,
        ) = self._build_decoupled_retro_flow_state(
            src_fm,
            tgt_fm,
            src_mask_bool,
            tgt_mask_bool,
            dummy_slots=int(dummy_slots),
        )

        if window_mask.sum() == 0:
            return torch.zeros([], device=device), torch.zeros_like(src_enc)

        t = self._sample_t(B, device=device)
        t_emb = self.time_embed(t)
        t_bld = t.view(B, 1, 1)

        zt = z0_bld.clone()
        active_zt = (1.0 - t_bld) * z0_bld + t_bld * z1_bld
        if self.fm_sigma > 0:
            active_zt = active_zt + self.fm_sigma * torch.randn_like(active_zt)
        zt = torch.where(is_active_dummy.unsqueeze(-1), active_zt, zt)

        v_target = z1_bld - z0_bld
        v_pred = self.flow_v(
            z_t=zt,
            t_emb=t_emb,
            padding_mask=ode_padding_mask,
            anchor_z=z0_bld,
            dir_id=dir_id_batch,
        )

        dummy_window_mask = (is_active_dummy | _is_padding_dummy)
        if self.decoupled_flow_loss_scope == "dummy":
            loss_mask = dummy_window_mask
            delta_mask = dummy_window_mask
        else:
            loss_mask = window_mask
            delta_mask = window_mask

        loss_mask_3d = loss_mask.unsqueeze(-1).float()
        n_loss = loss_mask.float().sum().clamp_min(1.0)
        flow_loss = ((v_pred - v_target).pow(2) * loss_mask_3d).sum() / n_loss
        delta_full = (v_pred * delta_mask.unsqueeze(-1).float()).permute(1, 0, 2)
        return flow_loss, delta_full

    # ──────────────────────────────────────────────────────────────────────────
    # Decoder embedding builder
    # ──────────────────────────────────────────────────────────────────────────

    def _compose_decoder_input(
        self,
        src_enc: torch.Tensor,   # [L, B, D]
        delta: torch.Tensor,     # [L, B, D]
        z1: torch.Tensor,        # [L, B, D]
        input_mode: str,         # "fuse" | "add" | "delta" | "z1"
    ) -> torch.Tensor:
        """Compose MoleculeDecoder input from source latent and transport residual."""
        if input_mode == "fuse":
            # Learned linear mixing of (z0, Δz): most expressive option.
            L, B, D = src_enc.shape
            z0_flat = src_enc.reshape(L * B, D)
            d_flat = delta.reshape(L * B, D)
            return self.delta_fuser(torch.cat([z0_flat, d_flat], dim=-1)).view(L, B, D)
        if input_mode == "add":
            return src_enc + delta           # simple residual
        if input_mode == "delta":
            return delta                     # delta only (ablation)
        if input_mode == "z1":
            return z1                        # decoded directly from endpoint latent
        raise ValueError(f"Unknown decoder input_mode={input_mode}")

    def _normalize_downstream_latent(self, z: torch.Tensor) -> torch.Tensor:
        """Apply the shared latent bottleneck used before downstream decoder heads."""
        return F.layer_norm(z, normalized_shape=(z.shape[-1],))

    def _dummy_element_loss(
        self,
        element_nll: torch.Tensor,  # [B, L]
        tgt_element: torch.Tensor,  # [B, L]
        dummy_mask: torch.Tensor,   # [B, L] bool
    ) -> torch.Tensor:
        """Element CE on dummy slots, with optional extra weight on empty-slot targets."""
        weight = dummy_mask.float()
        zero_w = float(self.dummy_element_zero_weight)
        if zero_w != 1.0:
            zero_mask = (tgt_element == 0) & dummy_mask
            weight = weight + zero_mask.float() * (zero_w - 1.0)
        denom = weight.sum().clamp_min(1.0)
        return (element_nll * weight).sum() / denom

    def _build_decoder_embedding(
        self,
        src_enc: torch.Tensor,                   # [L, B, D]  source node embeddings
        tgt_enc: torch.Tensor,                   # [L, B, D]  target node embeddings (teacher-forcing)
        src_mask: torch.Tensor,                  # [B, L]     True=padding (src graph)
        delta_z_true: torch.Tensor,              # [L, B, D]  ground-truth Δz = tgt_enc - src_enc
        delta_z_flow: torch.Tensor,              # [L, B, D]  predicted Δz from _flow_forward
        nfe: int = None,
        ode_method: str = "heun",
        atol: float = 1e-4,
        rtol: float = 1e-4,
        options: Optional[Dict] = None,
        t_start: float = 0.0,
        t_end: float = 1.0,
        tgt_mask: Optional[torch.Tensor] = None,  # [B, L]   True=padding (tgt graph)
        direction: Optional[str] = None,
    ) -> torch.Tensor:
        """Build the embedding passed into MoleculeDecoder.

        Selects the delta source (tf/flow/ode/euler/enc) and input mode (fuse/add/delta/z1).
        See DecoderConfig for the semantics of each combination.
        Integration can run in either time direction via (t_start, t_end).

        tgt_mask is used to compute global_padding so that ODE/Euler integration
        does not skip dummy (leaving-group) positions that are absent in src but
        real in tgt.
        """
        cfg = self.decoder_cfg
        delta_source = (cfg.delta_source or "tf").lower()
        input_mode = (cfg.input_mode or "fuse").lower()

        if nfe is None:
            nfe = self.nfe

        src_bool = src_mask.bool() if src_mask.dtype != torch.bool else src_mask
        tgt_bool = None
        if tgt_mask is not None:
            tgt_bool = tgt_mask.bool() if tgt_mask.dtype != torch.bool else tgt_mask
        dir_id_batch = self._build_dir_id_batch(direction, src_enc.shape[1], src_enc.device)
        src_decode_base = src_enc

        # ── Resolve Δz and z1 based on delta_source ───────────────────────────
        if delta_source == "tf":
            # Teacher-forcing: use ground-truth target encodings
            delta = delta_z_true
            z1 = tgt_enc
        elif delta_source == "flow":
            # Single-step flow prediction (no ODE integration)
            delta = delta_z_flow
            z1 = src_enc + delta
        elif delta_source == "ode":
            # Keep ODE start consistent with zero-start training semantics on
            # source-masked slots (LG + padding): start from exact zeros there.
            src_ode_start = src_enc.masked_fill(
                src_bool.transpose(0, 1).unsqueeze(-1),
                0.0,
            )
            src_decode_base = src_ode_start
            # Full ODE integration from t_start to t_end.
            if self.use_decoupled_retro_flow:
                z0_local, ode_mask, move_mask, _ = self._build_decoupled_retro_source_rollout_state(
                    src_ode_start,
                    src_bool,
                    dummy_slots=int(self.flow_train_dummy_slots),
                )
                z1 = self._integrate_ode_z1(
                    z0_local,
                    ode_mask,
                    n_steps=nfe,
                    method=ode_method,
                    atol=atol,
                    rtol=rtol,
                    options=options,
                    t_start=t_start,
                    t_end=t_end,
                    move_mask=move_mask,
                    anchor_z=z0_local,
                    dir_id=dir_id_batch,
                )
            else:
                # global_padding marks positions absent in BOTH src and tgt (null dummies).
                if tgt_bool is not None:
                    ode_mask = src_bool & tgt_bool
                else:
                    ode_mask = src_bool
                z1 = self._integrate_ode_z1(
                    src_ode_start,
                    ode_mask,
                    n_steps=nfe,
                    method=ode_method,
                    atol=atol,
                    rtol=rtol,
                    options=options,
                    t_start=t_start,
                    t_end=t_end,
                    anchor_z=src_ode_start,
                    dir_id=dir_id_batch,
                )
            delta = z1 - src_ode_start
        elif delta_source == "euler":
            # Match ODE path semantics: zero source-masked slots at t=0.
            src_ode_start = src_enc.masked_fill(
                src_bool.transpose(0, 1).unsqueeze(-1),
                0.0,
            )
            src_decode_base = src_ode_start
            # Single Euler step from t_start to t_end.
            if self.use_decoupled_retro_flow:
                z0_local, ode_mask, move_mask, _ = self._build_decoupled_retro_source_rollout_state(
                    src_ode_start,
                    src_bool,
                    dummy_slots=int(self.flow_train_dummy_slots),
                )
                z1 = self._one_step_euler(
                    z0_local,
                    ode_mask,
                    t_start=t_start,
                    t_end=t_end,
                    move_mask=move_mask,
                    anchor_z=z0_local,
                    dir_id=dir_id_batch,
                )
            else:
                if tgt_bool is not None:
                    ode_mask = src_bool & tgt_bool
                else:
                    ode_mask = src_bool
                z1 = self._one_step_euler(
                    src_ode_start,
                    ode_mask,
                    t_start=t_start,
                    t_end=t_end,
                    anchor_z=src_ode_start,
                    dir_id=dir_id_batch,
                )
            delta = z1 - src_ode_start
        elif delta_source == "enc":
            # Pass-through: decoder sees the raw source encoding (no flow)
            return src_enc
        else:
            raise ValueError(f"Unknown decoder_cfg.delta_source={cfg.delta_source}")

        z_decode = self._compose_decoder_input(src_enc=src_decode_base, delta=delta, z1=z1, input_mode=input_mode)
        return self._inject_decoder_direction(z_decode, dir_id_batch)

    # ──────────────────────────────────────────────────────────────────────────
    # Main training forward
    # ──────────────────────────────────────────────────────────────────────────

    def forward(self, tensors: Dict[str, Any], direction: str = "forward") -> Dict[str, torch.Tensor]:
        """Full training forward: encode → flow → decode → losses.

        Args:
            tensors: flat batch dict (from DataLoader).
                Required keys: element, src_bond, src_aroma, src_charge, src_mask,
                src_segment, tgt_bond, tgt_aroma, tgt_charge, tgt_mask, tgt_segment.
            direction: "forward" or "retro".
                Used for conditional loss composition (element_loss is active only in retro).

        Returns:
            {
              "loss"       : flow_weight * flow_loss + decoder_loss,
              "flow_loss"  : scalar FM MSE loss,
              "pred_loss"  : scalar decoder loss (bond + aroma + charge),
              "bond_loss"  : bond type cross-entropy,
              "element_loss": atomic number cross-entropy,
              "aroma_loss" : aromaticity BCE,
              "charge_loss": formal charge cross-entropy,
            }
        """
        direction = str(direction).lower()
        if direction not in ("forward", "retro"):
            raise ValueError(f"direction must be 'forward' or 'retro', got {direction}")

        # ── 1. Encode both graphs ──────────────────────────────────────────────
        src_enc, tgt_enc, src_mask, tgt_mask = self._encode_src_tgt_nodes(tensors)
        delta_z_true = tgt_enc - src_enc   # ground-truth transport direction

        # ── 2. Flow matching loss + predicted delta ────────────────────────────
        # Pass tgt_mask so _flow_forward can compute global_padding and include
        # dummy (leaving-group) nodes in the flow objective.
        flow_loss, delta_z_hat = self._flow_forward(
            src_enc,
            tgt_enc,
            src_mask,
            tgt_mask,
            flow_mask_mode=self.flow_train_mask_mode,
            dummy_slots=self.flow_train_dummy_slots,
            direction=direction,
        )

        # ── 3. Build decoder input embedding ──────────────────────────────────
        ode_method = self.decoder_cfg.ode_method if hasattr(self.decoder_cfg, "ode_method") else "heun"
        src_for_decoder = self._build_decoder_embedding(
            src_enc=src_enc,
            tgt_enc=tgt_enc,
            src_mask=src_mask,
            tgt_mask=tgt_mask,
            delta_z_true=delta_z_true,
            delta_z_flow=delta_z_hat,
            nfe=self.nfe,
            ode_method=ode_method,
            direction=direction,
        )

        # ── 4. Decode: predict tgt_bond / tgt_aroma / tgt_charge ──────────────
        result = self.backbone.M_decoder(
            src_for_decoder,
            tensors["src_bond"],
            tensors["src_mask"],
            latent=None,
            tgt_bond=tensors["tgt_bond"],
            tgt_aroma=tensors["tgt_aroma"],
            tgt_charge=tensors["tgt_charge"],
            tgt_mask=tensors["tgt_mask"],
            loss_mask=tensors.get("loss_mask"),
            tgt_element=tensors.get("tgt_element"),
        )

        # ── 5. Combine losses ──────────────────────────────────────────────────
        bond_loss = result["bond_loss"].mean()
        aroma_loss = result["aroma_loss"].mean()
        charge_loss = result["charge_loss"].mean()
        pred_loss = bond_loss + aroma_loss + charge_loss

        if direction == "retro" and "element_loss" in result:
            element_loss = result["element_loss"].mean()
        else:
            element_loss = torch.zeros((), device=src_enc.device, dtype=pred_loss.dtype)

        total_loss = self.flow_weight * flow_loss + pred_loss + element_loss

        return {
            "loss":        total_loss,
            "flow_loss":   flow_loss,
            "pred_loss":   pred_loss,
            "bond_loss":   bond_loss,
            "element_loss": element_loss,
            "aroma_loss":  aroma_loss,
            "charge_loss": charge_loss,
        }

    def pretrain_tf_step(
        self,
        tensors: Dict[str, Any],
        tf_direction: str = "bi",
    ) -> Dict[str, torch.Tensor]:
        """Phase-1 teacher-forcing pretraining for the graph autoencoder.

        Receptive-field policy per sample:
          - core   : [0, n)
          - dummy  : [n, n+20)
          - null   : [n+20, L)

        Masking / loss policy:
          - Transformer attention: mask null nodes only.
          - element_loss: dummy nodes only.
          - charge_loss / aroma_loss: core + dummy (active) nodes.
          - bond_loss: active x active sub-matrix via null_mask.

        Flow matching / ODE are bypassed in this step. Three input modes exist:
          - tf_delta: standard teacher forcing (delta = tgt_enc - src_enc)
          - decoupled_core_static: explicit z0/z1 with zero core displacement and
            dummy-only target injection, then delta = z1 - z0
          - src_noise_decode: ablation mode; core=Enc(R), dummy/null=noise+PE,
            fed directly into the decoder trunk without using Enc(P)
          In the first two cases, decoder_cfg.input_mode (including delta_fuser/fuse)
          is respected.

        Direction policy (non-src_noise_decode modes):
          - tf_direction="bi": batch split, first B//2 retro and rest forward.
          - tf_direction="retro": full batch Product->Reactant.
          - tf_direction="forward": full batch Reactant->Product.
          Halves are concatenated and processed in one transformer pass.
        """
        cfg = self.decoder_cfg
        input_mode = (cfg.input_mode or "fuse").lower()
        num_dummy = 20
        dec = self.backbone.M_decoder
        ce_none = nn.CrossEntropyLoss(reduction="none")
        bce_none = nn.BCEWithLogitsLoss(reduction="none")
        tf_direction = str(tf_direction).lower()
        if tf_direction not in {"bi", "retro", "forward"}:
            raise ValueError(
                "tf_direction must be one of {'bi','retro','forward'}, "
                f"got {tf_direction}"
            )

        # ── src_noise_decode: forward-only ablation mode (early return) ──────
        if self.pretrain_endpoint_mode == "src_noise_decode":
            if tf_direction != "forward":
                raise ValueError(
                    "pretrain_endpoint_mode='src_noise_decode' only supports "
                    "tf_direction='forward'."
                )
            src_enc, src_mask_enc = self._encode_graph(tensors, which="src")
            device = src_enc.device
            src_mask = tensors.get("src_mask", src_mask_enc).to(device)
            src_mask_bool = src_mask.bool() if src_mask.dtype != torch.bool else src_mask
            z_input, core_mask, dummy_mask, null_mask, active_mask = (
                self._build_pretrain_src_noise_decode_input(
                    src_enc, src_mask_bool, dummy_slots=num_dummy,
                )
            )
            # src_noise_decode is forward-only.
            dir_id = torch.ones((z_input.shape[1],), device=z_input.device, dtype=torch.long)
            z_input = self._inject_decoder_direction(z_input, dir_id)
            encoder_output = dec.transformer_encoder(z_input, src_key_padding_mask=null_mask)

            tgt_element = tensors["tgt_element"].long().to(device)
            tgt_mask_real = tensors.get("tgt_mask", null_mask).to(device)
            tgt_mask_real = tgt_mask_real.bool() if tgt_mask_real.dtype != torch.bool else tgt_mask_real
            # Forward-only pretrain: source-only (disappearing) slots are not
            # supervised by node-attribute losses.
            forward_drop_mask = (~src_mask_bool) & tgt_mask_real
            node_sup_mask = active_mask & (~forward_drop_mask)
            dummy_sup_mask = dummy_mask & node_sup_mask
            element_logit = dec.element_head(encoder_output).permute(1, 2, 0)
            element_nll = ce_none(element_logit, tgt_element)
            element_loss = self._dummy_element_loss(element_nll, tgt_element, dummy_sup_mask)

            if self.pretrain_bond_tgt_mask_mode in {"nplus20_all", "all_nplus20", "full_nplus20"}:
                bond_tgt_mask = null_mask
            else:
                bond_tgt_mask = null_mask | tgt_mask_real
            bond_result = dec.bond_decoder(
                encoder_output,
                tensors["src_bond"].to(device),
                null_mask,
                tensors["tgt_bond"].to(device),
                bond_tgt_mask,
                core_mask=core_mask,
                dummy_mask=dummy_mask,
                return_partition_losses=True,
            )
            active_w = node_sup_mask.float()
            active_denom = active_w.sum().clamp_min(1.0)
            raw_bond_loss = bond_result["bond_loss"].mean()
            bond_loss_cc = bond_result["bond_loss_cc"].mean() if "bond_loss_cc" in bond_result else torch.zeros_like(raw_bond_loss)
            bond_loss_cd = bond_result["bond_loss_cd"].mean() if "bond_loss_cd" in bond_result else torch.zeros_like(raw_bond_loss)
            bond_loss_dd = bond_result["bond_loss_dd"].mean() if "bond_loss_dd" in bond_result else torch.zeros_like(raw_bond_loss)
            bond_loss_dd_pos = bond_result["bond_loss_dd_pos"].mean() if "bond_loss_dd_pos" in bond_result else torch.zeros_like(raw_bond_loss)
            w_cc = float(self.pretrain_bond_cc_weight)
            w_cd = float(self.pretrain_bond_cd_weight)
            w_dd = float(self.pretrain_bond_dd_weight)
            w_dd_pos = float(self.pretrain_bond_dd_positive_weight)
            if {"bond_loss_cc", "bond_loss_cd", "bond_loss_dd"}.issubset(bond_result.keys()):
                bond_loss = (
                    w_cc * bond_loss_cc
                    + w_cd * bond_loss_cd
                    + w_dd * (bond_loss_dd + (w_dd_pos - 1.0) * bond_loss_dd_pos)
                )
            else:
                bond_loss = raw_bond_loss

            enc_bdl = encoder_output.permute(1, 2, 0)
            charge_logit = dec.charge_head(enc_bdl)
            tgt_charge = tensors["tgt_charge"].long().to(device) + 6
            charge_nll = ce_none(charge_logit, tgt_charge)
            charge_loss = (charge_nll * active_w).sum() / active_denom

            aroma_logit = dec.aroma_head(enc_bdl).squeeze(1)
            tgt_aroma = tensors["tgt_aroma"].to(device)
            tgt_aroma = tgt_aroma.float() if tgt_aroma.dtype == torch.bool else tgt_aroma.bool().float()
            aroma_bce = bce_none(aroma_logit, tgt_aroma)
            aroma_loss = (aroma_bce * active_w).sum() / active_denom

            pred_loss = element_loss + bond_loss + charge_loss + aroma_loss
            flow_loss = torch.zeros((), device=device, dtype=pred_loss.dtype)
            return {
                "loss": pred_loss,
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

        # ── Bidirectional in-batch split (retro + fwd halves) ────────────────
        src_enc, tgt_enc, src_mask_enc, tgt_mask_enc = self._encode_src_tgt_nodes(tensors)
        device = src_enc.device

        src_mask = tensors.get("src_mask", src_mask_enc).to(device)
        src_mask_bool = src_mask.bool() if src_mask.dtype != torch.bool else src_mask
        tgt_mask = tensors.get("tgt_mask", tgt_mask_enc).to(device)
        tgt_mask_bool = tgt_mask.bool() if tgt_mask.dtype != torch.bool else tgt_mask

        B = src_mask_bool.shape[0]
        if tf_direction == "bi":
            B_retro = B // 2
        elif tf_direction == "retro":
            B_retro = B
        else:
            B_retro = 0

        def _build_half(
            anchor_enc_h: torch.Tensor,       # [L, b, D]
            target_enc_h: torch.Tensor,       # [L, b, D]
            anchor_mask_bool_h: torch.Tensor, # [b, L]
        ):
            """Build decoder z_input and region masks for one direction half."""
            L, b, D = anchor_enc_h.shape
            if b == 0:
                zeros_bl = torch.zeros(0, L, device=device, dtype=torch.bool)
                zeros_lbd = torch.zeros(L, 0, D, device=device, dtype=anchor_enc_h.dtype)
                return zeros_lbd, zeros_bl, zeros_bl, zeros_bl, zeros_bl

            if self.pretrain_endpoint_mode == "decoupled_core_static":
                z0, z1, core_h, dummy_h, null_h, active_h = self._build_pretrain_decoupled_endpoints(
                    anchor_enc_h, target_enc_h, anchor_mask_bool_h, dummy_slots=num_dummy,
                )
                delta_h = z1 - z0
                z_input_h = self._compose_decoder_input(anchor_enc_h, delta_h, z1, input_mode)
            else:
                # tf_delta: standard teacher-forced delta path
                n_lens_h = (~anchor_mask_bool_h).sum(dim=1)
                eval_lens_h = (n_lens_h + num_dummy).clamp_max(L)
                idx = torch.arange(L, device=device).unsqueeze(0).expand(b, L)
                null_h = idx >= eval_lens_h.unsqueeze(1)
                dummy_h = (idx >= n_lens_h.unsqueeze(1)) & (~null_h)
                core_h = idx < n_lens_h.unsqueeze(1)
                active_h = ~null_h
                delta_h = target_enc_h - anchor_enc_h
                z_input_h = self._compose_decoder_input(anchor_enc_h, delta_h, target_enc_h, input_mode)

            # Optional Stage-1 stabilization:
            # enforce dummy slots to carry no anchor/target latent content, then
            # inject positional signal only on dummy slots.
            if self.pretrain_dummy_zero_with_pe:
                dummy_lbd = dummy_h.transpose(0, 1).unsqueeze(-1)  # [L, b, 1]
                z_input_h = z_input_h.masked_fill(dummy_lbd, 0.0)
                pe = self.backbone.M_encoder.atom_encoder.position_embedding(z_input_h.shape[0])
                pe = pe.to(device=z_input_h.device, dtype=z_input_h.dtype)
                z_input_h = z_input_h + (
                    float(self.pretrain_dummy_pe_scale) * pe * dummy_lbd.to(dtype=z_input_h.dtype)
                )

            return z_input_h, null_h, dummy_h, core_h, active_h

        # Retro half (anchor=Product → predict Reactant)
        z_in_r, null_r, dummy_r, core_r, active_r = _build_half(
            tgt_enc[:, :B_retro, :],
            src_enc[:, :B_retro, :],
            tgt_mask_bool[:B_retro],
        )
        # Forward half (anchor=Reactant → predict Product)
        z_in_f, null_f, dummy_f, core_f, active_f = _build_half(
            src_enc[:, B_retro:, :],
            tgt_enc[:, B_retro:, :],
            src_mask_bool[B_retro:],
        )

        # Concatenate along batch dimension for a single forward pass
        z_input    = torch.cat([z_in_r,  z_in_f],  dim=1)  # [L, B, D]
        null_mask  = torch.cat([null_r,  null_f],   dim=0)  # [B, L]
        dummy_mask = torch.cat([dummy_r, dummy_f],  dim=0)
        core_mask  = torch.cat([core_r,  core_f],   dim=0)
        active_mask = torch.cat([active_r, active_f], dim=0)
        dir_id = torch.cat(
            [
                torch.zeros((B_retro,), device=device, dtype=torch.long),
                torch.ones((B - B_retro,), device=device, dtype=torch.long),
            ],
            dim=0,
        )
        z_input = self._inject_decoder_direction(z_input, dir_id)

        # Combined labels: retro half predicts Reactant, fwd half predicts Product
        src_element = tensors["src_element"].long().to(device)  # [B, L]
        tgt_element = tensors["tgt_element"].long().to(device)
        src_charge  = tensors["src_charge"].long().to(device)
        tgt_charge  = tensors["tgt_charge"].long().to(device)
        src_aroma   = tensors["src_aroma"].to(device)
        tgt_aroma   = tensors["tgt_aroma"].to(device)
        src_bond    = tensors["src_bond"].to(device)
        tgt_bond    = tensors["tgt_bond"].to(device)

        comb_element     = torch.cat([src_element[:B_retro], tgt_element[B_retro:]], dim=0)
        comb_charge      = torch.cat([src_charge[:B_retro],  tgt_charge[B_retro:]],  dim=0)
        comb_aroma_raw   = torch.cat([src_aroma[:B_retro],   tgt_aroma[B_retro:]],   dim=0)
        comb_anchor_bond = torch.cat([tgt_bond[:B_retro],    src_bond[B_retro:]],    dim=0)
        comb_target_bond = torch.cat([src_bond[:B_retro],    tgt_bond[B_retro:]],    dim=0)

        # Single decoder trunk forward pass
        encoder_output = dec.transformer_encoder(
            z_input,
            src_key_padding_mask=null_mask,
        )  # [L, B, D]

        # Forward-half disappearing LG slots:
        # present in Reactant(start) but absent in Product(target).
        # Exclude them from node-attribute supervision to avoid
        # conflicting delete-vs-generate signals in bidirectional TF.
        forward_drop_mask = torch.zeros_like(active_mask)
        if B_retro < B:
            fwd_drop = (~src_mask_bool[B_retro:]) & tgt_mask_bool[B_retro:]
            forward_drop_mask[B_retro:] = fwd_drop
        node_sup_mask = active_mask & (~forward_drop_mask)
        dummy_sup_mask = dummy_mask & node_sup_mask

        # ── Element loss: dummy nodes only ───────────────────────────────────
        element_logit = dec.element_head(encoder_output).permute(1, 2, 0)  # [B, ntoken, L]
        element_nll = ce_none(element_logit, comb_element)
        element_loss = self._dummy_element_loss(element_nll, comb_element, dummy_sup_mask)

        # ── Bond loss ─────────────────────────────────────────────────────────
        # target_valid: supervise active x active ∩ tgt-valid
        # nplus20_all : supervise full active x active, ignoring tgt padding
        if self.pretrain_bond_tgt_mask_mode in {"nplus20_all", "all_nplus20", "full_nplus20"}:
            bond_tgt_mask = null_mask
        else:
            # retro: target mol = Reactant → use src_mask_bool
            # fwd:   target mol = Product  → use tgt_mask_bool
            comb_tgt_mol_mask = torch.cat(
                [src_mask_bool[:B_retro], tgt_mask_bool[B_retro:]], dim=0
            )
            bond_tgt_mask = null_mask | comb_tgt_mol_mask
        bond_result = dec.bond_decoder(
            encoder_output,
            comb_anchor_bond,
            null_mask,
            comb_target_bond,
            bond_tgt_mask,
            core_mask=core_mask,
            dummy_mask=dummy_mask,
            return_partition_losses=True,
        )
        active_w = node_sup_mask.float()
        raw_bond_loss = bond_result["bond_loss"].mean()
        bond_loss_cc = bond_result["bond_loss_cc"].mean() if "bond_loss_cc" in bond_result else torch.zeros_like(raw_bond_loss)
        bond_loss_cd = bond_result["bond_loss_cd"].mean() if "bond_loss_cd" in bond_result else torch.zeros_like(raw_bond_loss)
        bond_loss_dd = bond_result["bond_loss_dd"].mean() if "bond_loss_dd" in bond_result else torch.zeros_like(raw_bond_loss)
        bond_loss_dd_pos = bond_result["bond_loss_dd_pos"].mean() if "bond_loss_dd_pos" in bond_result else torch.zeros_like(raw_bond_loss)
        w_cc = float(self.pretrain_bond_cc_weight)
        w_cd = float(self.pretrain_bond_cd_weight)
        w_dd = float(self.pretrain_bond_dd_weight)
        w_dd_pos = float(self.pretrain_bond_dd_positive_weight)
        # Pretrain-only weighted partition loss; with all weights=1 it reduces to original bond_loss.
        if {"bond_loss_cc", "bond_loss_cd", "bond_loss_dd"}.issubset(bond_result.keys()):
            bond_loss = (
                w_cc * bond_loss_cc
                + w_cd * bond_loss_cd
                + w_dd * (bond_loss_dd + (w_dd_pos - 1.0) * bond_loss_dd_pos)
            )
        else:
            bond_loss = raw_bond_loss

        # ── Charge/Aroma losses: active nodes (core + dummy) ────────────────
        enc_bdl = encoder_output.permute(1, 2, 0)  # [B, D, L]
        active_denom = active_w.sum().clamp_min(1.0)

        charge_logit = dec.charge_head(enc_bdl)                         # [B, 13, L]
        comb_charge_shifted = comb_charge + 6                           # [B, L]
        charge_nll = ce_none(charge_logit, comb_charge_shifted)
        charge_loss = (charge_nll * active_w).sum() / active_denom

        aroma_logit = dec.aroma_head(enc_bdl).squeeze(1)                # [B, L]
        comb_aroma = comb_aroma_raw.float() if comb_aroma_raw.dtype == torch.bool else comb_aroma_raw.bool().float()
        aroma_bce = bce_none(aroma_logit, comb_aroma)
        aroma_loss = (aroma_bce * active_w).sum() / active_denom

        pred_loss = element_loss + bond_loss + charge_loss + aroma_loss
        flow_loss = torch.zeros((), device=device, dtype=pred_loss.dtype)
        total_loss = pred_loss

        return {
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

    def linear_probe_step(self, tensors: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Linear probing: push z0 -> z1_hat through flow head, then train heads only.

        Design intent:
          - Feature path uses flow dynamics (ODE integration) with N+20 mask.
          - Only decoder attribute heads are expected to be trainable externally
            (via ``freeze_for_linear_probe_heads_only``).
          - Objective excludes flow loss; this probes linear separability of the
            flowed latent representation for downstream attributes.
        """
        src_enc, _, src_mask_enc, _ = self._encode_src_tgt_nodes(tensors)
        src_mask_bool = src_mask_enc.bool() if src_mask_enc.dtype != torch.bool else src_mask_enc

        # Force N+20 policy for linear-probe flow propagation.
        num_dummy = int(self.flow_train_dummy_slots)
        null_mask = self._build_nplusk_padding_mask(src_mask_bool, k=num_dummy)  # [B, L], True=padding

        # Freeze representation path semantics: no gradient needed through flow/backbone.
        z0 = src_enc.detach()
        ode_method = self.decoder_cfg.ode_method if hasattr(self.decoder_cfg, "ode_method") else "heun"
        nfe = max(1, int(getattr(self, "nfe", 5)))
        with torch.no_grad():
            if self.use_decoupled_retro_flow:
                z0_roll, rollout_mask, move_mask, _ = self._build_decoupled_retro_source_rollout_state(
                    z0,
                    src_mask_bool,
                    dummy_slots=num_dummy,
                )
            else:
                z0_roll = z0
                rollout_mask = null_mask
                move_mask = None
            z1_hat = self._integrate_ode_z1(
                z0_roll,
                src_mask=rollout_mask,
                n_steps=nfe,
                method=ode_method,
                move_mask=move_mask,
            )  # [L, B, D]
            delta_hat = z1_hat - z0
            z_input = self._compose_decoder_input(
                z0,
                delta_hat,
                z1_hat,
                input_mode="fuse",
            )

        device = z_input.device
        src_mask_bool = src_mask_bool.to(device)
        null_mask = null_mask.to(device)
        B, L = src_mask_bool.shape

        # Node partitions from source length under N+20 policy.
        n_lens = (~src_mask_bool).sum(dim=1)  # [B]
        eval_lens = (n_lens + num_dummy).clamp_max(L)
        idx = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        dummy_mask = (idx >= n_lens.unsqueeze(1)) & (~null_mask)
        active_mask = ~null_mask

        dec = self.backbone.M_decoder
        ce_none = nn.CrossEntropyLoss(reduction="none")
        bce_none = nn.BCEWithLogitsLoss(reduction="none")

        encoder_output = dec.transformer_encoder(
            z_input,
            src_key_padding_mask=null_mask,
        )  # [L, B, D]

        # Element loss: dummy nodes only.
        tgt_element = tensors["tgt_element"].long().to(device)
        element_logit = dec.element_head(encoder_output).permute(1, 2, 0)
        element_nll = ce_none(element_logit, tgt_element)
        element_loss = self._dummy_element_loss(element_nll, tgt_element, dummy_mask)

        # Bond loss: active x active ∩ target-valid.
        tgt_mask_real = tensors.get("tgt_mask", null_mask).to(device)
        tgt_mask_real = tgt_mask_real.bool() if tgt_mask_real.dtype != torch.bool else tgt_mask_real
        bond_tgt_mask = null_mask | tgt_mask_real
        bond_result = dec.bond_decoder(
            encoder_output,
            tensors["src_bond"].to(device),
            null_mask,
            tensors["tgt_bond"].to(device),
            bond_tgt_mask,
        )
        bond_loss = bond_result["bond_loss"].mean()

        # Charge/Aroma losses: active nodes (core + dummy).
        enc_bdl = encoder_output.permute(1, 2, 0)
        active_w = active_mask.float()
        active_denom = active_w.sum().clamp_min(1.0)

        charge_logit = dec.charge_head(enc_bdl)
        tgt_charge = tensors["tgt_charge"].long().to(device) + 6
        charge_nll = ce_none(charge_logit, tgt_charge)
        charge_loss = (charge_nll * active_w).sum() / active_denom

        aroma_logit = dec.aroma_head(enc_bdl).squeeze(1)
        tgt_aroma = tensors["tgt_aroma"].to(device)
        tgt_aroma = tgt_aroma.float() if tgt_aroma.dtype == torch.bool else tgt_aroma.bool().float()
        aroma_bce = bce_none(aroma_logit, tgt_aroma)
        aroma_loss = (aroma_bce * active_w).sum() / active_denom

        pred_loss = element_loss + bond_loss + charge_loss + aroma_loss
        flow_loss = torch.zeros((), device=device, dtype=pred_loss.dtype)
        total_loss = pred_loss

        return {
            "loss": total_loss,
            "flow_loss": flow_loss,
            "pred_loss": pred_loss,
            "bond_loss": bond_loss,
            "element_loss": element_loss,
            "aroma_loss": aroma_loss,
            "charge_loss": charge_loss,
        }

    def multitask_joint_step(
        self,
        tensors: Dict[str, Any],
        direction: str = "forward",
        lambda_flow: float = 1.0,
        lambda_bond: float = 1.0,
        lambda_element: float = 1.0,
        lambda_charge: float = 1.0,
        lambda_aroma: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """Full-network multi-task objective with explicit per-loss weights."""
        base = self.forward(tensors, direction=direction)
        device = base["loss"].device
        dtype = base["loss"].dtype
        zero = torch.zeros((), device=device, dtype=dtype)

        flow_loss = base.get("flow_loss", zero)
        bond_loss = base.get("bond_loss", zero)
        element_loss = base.get("element_loss", zero)
        charge_loss = base.get("charge_loss", zero)
        aroma_loss = base.get("aroma_loss", zero)

        aux_loss = bond_loss + element_loss + charge_loss + aroma_loss
        total_loss = (
            float(lambda_flow) * flow_loss
            + float(lambda_bond) * bond_loss
            + float(lambda_element) * element_loss
            + float(lambda_charge) * charge_loss
            + float(lambda_aroma) * aroma_loss
        )
        out = dict(base)
        out["loss"] = total_loss
        out["pred_loss"] = aux_loss
        out["aux_loss"] = aux_loss
        return out

    # ──────────────────────────────────────────────────────────────────────────
    # Joint fine-tuning (Stage 2+)
    # ──────────────────────────────────────────────────────────────────────────

    def flow_align_step(
        self,
        tensors: Dict[str, Any],
        direction: str = "forward",
        zero_src_mask_start: bool = False,
        flow_loss_mode: str = "legacy",
        lambda_align: float = 0.1,
        lambda_flow: float = 1.0,
        lambda_bond: float = 1.0,
        lambda_element: float = 1.0,
        lambda_charge: float = 1.0,
        lambda_aroma: float = 1.0,
        align_nfe: int = 5,
        align_ode_method: str = "euler",
        current_epoch: int = 1,
        latent_ss_enabled: bool = True,
        latent_ss_warmup_epochs: int = 100,
        latent_ss_transition_epochs: int = 100,
        latent_ss_sample_level: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Flow-only training step: flow loss + align loss with pretrain-style masking.

        Intended usage:
          - Optimizer only updates flow-related parameters
            (flow_head / time_embed / delta_fuser / flow_scale).
          - Decoder/encoder remain frozen.

        Loss/mask policy mirrors ``pretrain_tf_step`` and ``joint_finetune_step``:
          - Transformer attention: strict n+20
          - element_loss: dummy nodes only
          - bond_loss: active x active (via null_mask)
          - charge/aroma: active nodes (core + dummy)

        Latent scheduled sampling for downstream heads:
          - Phase 1 (epoch <= k):       p_z_hat = 0
          - Phase 2 (k < epoch <= k+n): p_z_hat linearly ramps from 0 to 1
          - Phase 3 (epoch > k+n):      p_z_hat = 1
          - With probability p_z_hat, selected samples use a configurable ODE rollout
            (align_nfe / align_ode_method) from z0.
          - Otherwise they use teacher-forcing z1_true.
          - The predicted branch runs under no_grad to block discrete-head gradients into the flow backbone.
          - The final mixed latent is LayerNorm-normalized before being sent downstream.
        """
        # For align-only finetuning, enforce strict N+20 policy end-to-end:
        # encoder(src/tgt) + flow path + decoder path all use the same receptive field.
        num_dummy = int(self.flow_train_dummy_slots)
        flow_mode = "nplus20"

        # Build one shared mask and reuse it for flow loss + ODE + decoder,
        # ensuring mask consistency across all sub-paths.
        src_enc, tgt_enc, src_mask_enc, tgt_mask_enc = self._encode_src_tgt_nodes(
            tensors,
            src_mask_mode_override="nplus20",
            tgt_mask_mode_override="nplus20",
            dummy_slots_override=num_dummy,
        )
        src_mask_bool = src_mask_enc.bool() if src_mask_enc.dtype != torch.bool else src_mask_enc
        tgt_mask_bool = tgt_mask_enc.bool() if tgt_mask_enc is not None and tgt_mask_enc.dtype != torch.bool else tgt_mask_enc
        shared_mask = self._build_flow_padding_mask(
            src_mask_bool,
            tgt_mask_bool,
            mode=flow_mode,
            dummy_slots=num_dummy,
        )  # [B, L], True=padding

        # ── Path 1: Flow MSE ──────────────────────────────────────────────────
        flow_loss_mode_norm = str(flow_loss_mode).lower()
        if flow_loss_mode_norm not in {"legacy", "sanity_v1"}:
            raise ValueError(
                f"flow_loss_mode must be one of {{legacy, sanity_v1}}, got {flow_loss_mode}"
            )
        if flow_loss_mode_norm == "legacy":
            flow_loss, _ = self._flow_forward(
                src_enc,
                tgt_enc,
                src_mask_enc,
                tgt_mask_enc,
                flow_mask_mode=flow_mode,
                dummy_slots=num_dummy,
                direction=direction,
            )
        else:
            # Sanity-v1 objective:
            #   z0 = [z0(core), 0(LG), 0(null)]
            #   z1 = [z1(core), z1(LG), 0(null)]
            # with strict N+20 supervision and per-dim normalised MSE.
            z0_fm = src_enc.detach() if self.detach_encoder_for_flow else src_enc
            z1_fm = tgt_enc.detach() if self.detach_encoder_for_flow else tgt_enc
            z0_bld = z0_fm.permute(1, 0, 2)  # [B, L, D]
            z1_bld = z1_fm.permute(1, 0, 2)  # [B, L, D]
            window_mask = ~shared_mask
            core_mask = (~src_mask_bool) & (~tgt_mask_bool) & window_mask
            lg_mask = src_mask_bool & (~tgt_mask_bool) & window_mask

            z0_eff = torch.zeros_like(z0_bld)
            z1_eff = torch.zeros_like(z1_bld)
            core_3d = core_mask.unsqueeze(-1)
            lg_3d = lg_mask.unsqueeze(-1)
            z0_eff = torch.where(core_3d, z0_bld, z0_eff)
            z1_eff = torch.where(core_3d, z1_bld, z1_eff)
            z1_eff = torch.where(lg_3d, z1_bld, z1_eff)

            B = src_mask_bool.shape[0]
            t = self._sample_t(B, device=src_enc.device)
            t_emb = self.time_embed(t)
            t_bld = t.view(B, 1, 1)
            x_t = (1.0 - t_bld) * z0_eff + t_bld * z1_eff
            u_t = z1_eff - z0_eff
            active_3d = window_mask.unsqueeze(-1).float()
            if self.fm_sigma > 0:
                x_t = x_t + self.fm_sigma * torch.randn_like(x_t) * active_3d
            dir_id_batch = self._build_dir_id_batch(direction, B, src_enc.device)
            v_pred = self.flow_v(
                z_t=x_t,
                t_emb=t_emb,
                padding_mask=shared_mask,
                anchor_z=z0_eff,
                dir_id=dir_id_batch,
            )
            n_active = active_3d.sum().clamp_min(1.0)
            d_scale = float(v_pred.shape[-1])
            flow_loss = ((v_pred - u_t).pow(2) * active_3d).sum() / (n_active * d_scale)

        # Pure flow stage: skip expensive ODE/decoder alignment path entirely.
        if float(lambda_align) <= 0.0:
            zero = torch.zeros((), device=flow_loss.device, dtype=flow_loss.dtype)
            weighted_flow_loss = float(lambda_flow) * flow_loss
            return {
                "loss":         weighted_flow_loss,
                "flow_loss":    flow_loss,
                "flow_loss_weighted": weighted_flow_loss,
                "align_loss":   zero,
                "align_loss_weighted": zero,
                "pred_loss":    zero,
                "latent_ss_prob": zero,
                "latent_ss_pred_ratio": zero,
                "endpoint_pred_ratio": zero,
                "endpoint_mse_all": zero,
                "endpoint_mse_core": zero,
                "endpoint_mse_lg": zero,
                "endpoint_mse_null": zero,
                "bond_loss":    zero,
                "bond_loss_cc": zero,
                "bond_loss_cd": zero,
                "bond_loss_dd": zero,
                "element_loss": zero,
                "aroma_loss":   zero,
                "charge_loss":  zero,
            }

        # ── Path 2: build z_for_downstream for multi-task heads ───────────────
        # Keep encoder frozen in this path.
        z0 = src_enc.detach() if self.detach_encoder_for_flow else src_enc
        if bool(zero_src_mask_start):
            # Explicitly zero source-masked slots in z0 (dummy/LG + padding),
            # so ODE always starts from a clean zero baseline on non-core region.
            z0 = z0.masked_fill(src_mask_bool.transpose(0, 1).unsqueeze(-1), 0.0)
        teacher_dummy_window_mask = None
        z_teacher_bld = None
        if self.use_decoupled_retro_flow:
            if self.decoupled_align_teacher_mode == "dummy_teacher":
                (
                    z0_roll,
                    z_teacher_bld,
                    rollout_mask,
                    rollout_move_mask,
                    _rollout_window_mask,
                    teacher_dummy_window_mask,
                ) = self._build_decoupled_align_teacher_latent(
                    z0,
                    tgt_enc,
                    src_mask_bool,
                    tgt_mask_bool,
                    dummy_slots=num_dummy,
                )
            else:
                z0_roll, rollout_mask, rollout_move_mask, _ = self._build_decoupled_retro_source_rollout_state(
                    z0,
                    src_mask_bool,
                    dummy_slots=num_dummy,
                )
        else:
            z0_roll = z0
            rollout_mask = shared_mask
            rollout_move_mask = None
        src_for_decode = z0
        device = src_for_decode.device
        B = src_mask_bool.shape[0]
        dir_id_batch = self._build_dir_id_batch(direction, B, device)

        # Three-phase curriculum for p_z_hat:
        #   1) warmup:     100% teacher forcing
        #   2) transition: linearly ramp predicted-latent usage
        #   3) final:      100% predicted-latent simulation
        warmup_ep = max(0, int(latent_ss_warmup_epochs))
        transition_ep = max(1, int(latent_ss_transition_epochs))
        ep = max(1, int(current_epoch))
        if ep <= warmup_ep:
            ss_prob = 0.0
        elif ep <= warmup_ep + transition_ep:
            ss_prob = float(ep - warmup_ep) / float(transition_ep)
            ss_prob = min(1.0, max(0.0, ss_prob))
        else:
            ss_prob = 1.0

        if bool(latent_ss_enabled):
            # Teacher-forcing endpoint z1_true from target encoder.
            z1_true_bld = (
                z_teacher_bld
                if z_teacher_bld is not None
                else tgt_enc.permute(1, 0, 2)
            )  # [B, L, D]
            z_mixed_bld = z1_true_bld.clone()

            # Scheduled Sampling gate (sample-level preferred): [B].
            if bool(latent_ss_sample_level):
                pred_mask = torch.rand(B, device=device) < ss_prob
            else:
                use_pred = bool(torch.rand((), device=device).item() < ss_prob)
                pred_mask = torch.full((B,), use_pred, device=device, dtype=torch.bool)

            # For the selected subset, run the configured ODE rollout under no_grad.
            if bool(pred_mask.any().item()):
                with torch.no_grad():
                    z0_sel = z0_roll[:, pred_mask, :]            # [L, B_sel, D]
                    shared_mask_sel = rollout_mask[pred_mask]    # [B_sel, L]
                    move_mask_sel = (
                        rollout_move_mask[pred_mask]
                        if rollout_move_mask is not None
                        else None
                    )
                    z1_pred_sel = self._integrate_ode_z1(
                        z0_sel,
                        src_mask=shared_mask_sel,
                        n_steps=max(1, int(align_nfe)),
                        method=str(align_ode_method),
                        move_mask=move_mask_sel,
                        anchor_z=z0_sel,
                        dir_id=dir_id_batch[pred_mask] if dir_id_batch is not None else None,
                    ).permute(1, 0, 2)  # [B_sel, L, D]
                if teacher_dummy_window_mask is not None:
                    dummy_sel = teacher_dummy_window_mask[pred_mask].unsqueeze(-1)
                    z_mixed_sel = z_mixed_bld[pred_mask]
                    z_mixed_bld[pred_mask] = torch.where(dummy_sel, z1_pred_sel, z_mixed_sel)
                else:
                    z_mixed_bld[pred_mask] = z1_pred_sel

            ss_pred_ratio = pred_mask.float().mean()
            ss_prob_out = ss_prob
        else:
            # Optional fallback: pure predicted endpoint from ODE.
            with torch.no_grad():
                z_mixed_bld = self._integrate_ode_z1(
                    z0_roll,
                    src_mask=rollout_mask,
                    n_steps=max(1, int(align_nfe)),
                    method=str(align_ode_method),
                    move_mask=rollout_move_mask,
                    anchor_z=z0_roll,
                    dir_id=dir_id_batch,
                ).permute(1, 0, 2)  # [B, L, D]
            ss_pred_ratio = torch.ones((), device=device, dtype=src_for_decode.dtype)
            ss_prob_out = 1.0

        z_pred_endpoint_bld = z_mixed_bld
        z1_true_endpoint_bld = (
            z_teacher_bld
            if z_teacher_bld is not None
            else tgt_enc.permute(1, 0, 2)
        )

        def _masked_endpoint_mse(mask_2d: torch.Tensor) -> torch.Tensor:
            mask_3d = mask_2d.unsqueeze(-1).to(device=device, dtype=z_pred_endpoint_bld.dtype)
            denom = mask_3d.sum().clamp_min(1.0) * float(z_pred_endpoint_bld.shape[-1])
            return (((z_pred_endpoint_bld - z1_true_endpoint_bld).pow(2)) * mask_3d).sum() / denom

        window_mask = ~shared_mask
        endpoint_core_mask = (~src_mask_bool) & (~tgt_mask_bool) & window_mask
        endpoint_lg_mask = src_mask_bool & (~tgt_mask_bool) & window_mask
        endpoint_null_mask = window_mask & (~endpoint_core_mask) & (~endpoint_lg_mask)
        endpoint_mse_all = _masked_endpoint_mse(window_mask)
        endpoint_mse_core = _masked_endpoint_mse(endpoint_core_mask)
        endpoint_mse_lg = _masked_endpoint_mse(endpoint_lg_mask)
        endpoint_mse_null = _masked_endpoint_mse(endpoint_null_mask)

        # Critical stabilization: normalize BOTH teacher-forced and predicted latents
        # with the exact same LayerNorm bottleneck before downstream heads see them.
        z_mixed_bld = self._normalize_downstream_latent(z_mixed_bld)  # [B, L, D]
        z_for_downstream = z_mixed_bld.permute(1, 0, 2)  # [L, B, D]

        delta_hat = z_for_downstream - src_for_decode
        z_input = self._compose_decoder_input(
            src_for_decode,
            delta_hat,
            z_for_downstream,
            input_mode="fuse",
        )
        device = z_input.device

        # ── Partitions from source length under the shared mask policy ────────
        src_mask_bool = src_mask_bool.to(device)
        null_mask = shared_mask.to(device)
        B, L = src_mask_bool.shape
        n_lens = (~src_mask_bool).sum(dim=1)  # [B]
        idx = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        core_mask = idx < n_lens.unsqueeze(1)                      # [B, L]
        dummy_mask = (idx >= n_lens.unsqueeze(1)) & (~null_mask)   # [B, L]
        active_mask = ~null_mask                                   # [B, L]

        dec = self.backbone.M_decoder
        ce_none = nn.CrossEntropyLoss(reduction="none")
        bce_none = nn.BCEWithLogitsLoss(reduction="none")

        encoder_output = dec.transformer_encoder(
            z_input,
            src_key_padding_mask=null_mask,
        )  # [L, B, D]

        # Element loss: dummy nodes only.
        tgt_element = tensors["tgt_element"].long().to(device)           # [B, L]
        element_logit = dec.element_head(encoder_output).permute(1, 2, 0)  # [B, ntoken, L]
        element_nll = ce_none(element_logit, tgt_element)                # [B, L]
        element_loss = self._dummy_element_loss(element_nll, tgt_element, dummy_mask)

        # Bond loss: active x active ∩ target-valid.
        tgt_mask_real = tensors.get("tgt_mask", null_mask).to(device)
        tgt_mask_real = tgt_mask_real.bool() if tgt_mask_real.dtype != torch.bool else tgt_mask_real
        bond_tgt_mask = null_mask | tgt_mask_real
        bond_result = dec.bond_decoder(
            encoder_output,
            tensors["src_bond"].to(device),
            null_mask,
            tensors["tgt_bond"].to(device),
            bond_tgt_mask,
            core_mask=core_mask,
            dummy_mask=dummy_mask,
            return_partition_losses=True,
        )
        raw_bond_loss = bond_result["bond_loss"].mean()
        bond_loss_cc = bond_result["bond_loss_cc"].mean() if "bond_loss_cc" in bond_result else torch.zeros_like(raw_bond_loss)
        bond_loss_cd = bond_result["bond_loss_cd"].mean() if "bond_loss_cd" in bond_result else torch.zeros_like(raw_bond_loss)
        bond_loss_dd = bond_result["bond_loss_dd"].mean() if "bond_loss_dd" in bond_result else torch.zeros_like(raw_bond_loss)
        bond_loss_dd_pos = bond_result["bond_loss_dd_pos"].mean() if "bond_loss_dd_pos" in bond_result else torch.zeros_like(raw_bond_loss)
        if {"bond_loss_cc", "bond_loss_cd", "bond_loss_dd"}.issubset(bond_result.keys()):
            bond_loss = (
                float(self.pretrain_bond_cc_weight) * bond_loss_cc
                + float(self.pretrain_bond_cd_weight) * bond_loss_cd
                + float(self.pretrain_bond_dd_weight) * (
                    bond_loss_dd
                    + (float(self.pretrain_bond_dd_positive_weight) - 1.0) * bond_loss_dd_pos
                )
            )
        else:
            bond_loss = raw_bond_loss

        # Charge/Aroma losses: active nodes (core + dummy).
        enc_bdl = encoder_output.permute(1, 2, 0)  # [B, D, L]
        active_w = active_mask.float()
        active_denom = active_w.sum().clamp_min(1.0)

        charge_logit = dec.charge_head(enc_bdl)                         # [B, 13, L]
        tgt_charge = tensors["tgt_charge"].long().to(device) + 6        # [B, L]
        charge_nll = ce_none(charge_logit, tgt_charge)                  # [B, L]
        charge_loss = (charge_nll * active_w).sum() / active_denom

        aroma_logit = dec.aroma_head(enc_bdl).squeeze(1)                # [B, L]
        tgt_aroma = tensors["tgt_aroma"].to(device)
        tgt_aroma = tgt_aroma.float() if tgt_aroma.dtype == torch.bool else tgt_aroma.bool().float()
        aroma_bce = bce_none(aroma_logit, tgt_aroma)                    # [B, L]
        aroma_loss = (aroma_bce * active_w).sum() / active_denom

        align_loss = element_loss + bond_loss + charge_loss + aroma_loss
        weighted_flow_loss = float(lambda_flow) * flow_loss
        weighted_align_loss = (
            float(lambda_bond) * bond_loss
            + float(lambda_element) * element_loss
            + float(lambda_charge) * charge_loss
            + float(lambda_aroma) * aroma_loss
        )
        total_loss = weighted_flow_loss + float(lambda_align) * weighted_align_loss

        return {
            "loss":         total_loss,
            "flow_loss":    flow_loss,
            "flow_loss_weighted": weighted_flow_loss,
            "align_loss":   align_loss,
            "align_loss_weighted": weighted_align_loss,
            "pred_loss":    align_loss,  # alias for logging compatibility
            "latent_ss_prob": torch.tensor(ss_prob_out, device=device, dtype=flow_loss.dtype),
            "latent_ss_pred_ratio": ss_pred_ratio.to(device=device, dtype=flow_loss.dtype),
            "endpoint_pred_ratio": ss_pred_ratio.to(device=device, dtype=flow_loss.dtype),
            "endpoint_mse_all": endpoint_mse_all.detach().to(device=device, dtype=flow_loss.dtype),
            "endpoint_mse_core": endpoint_mse_core.detach().to(device=device, dtype=flow_loss.dtype),
            "endpoint_mse_lg": endpoint_mse_lg.detach().to(device=device, dtype=flow_loss.dtype),
            "endpoint_mse_null": endpoint_mse_null.detach().to(device=device, dtype=flow_loss.dtype),
            "bond_loss":    bond_loss,
            "bond_loss_cc": bond_loss_cc,
            "bond_loss_cd": bond_loss_cd,
            "bond_loss_dd": bond_loss_dd,
            "element_loss": element_loss,
            "aroma_loss":   aroma_loss,
            "charge_loss":  charge_loss,
        }

    def joint_finetune_step(
        self,
        tensors: Dict[str, Any],
        direction: str = "forward",
        epoch: int = 0,
        curriculum_topo_epoch: int = 45,
        lambda_align: float = 0.1,
        lambda_flow: float = 1.0,
        lambda_bond: float = 1.0,
        lambda_element: float = 1.0,
        lambda_charge: float = 1.0,
        lambda_aroma: float = 1.0,
        align_nfe: int = 5,
        align_ode_method: str = "euler",
    ) -> Dict[str, torch.Tensor]:
        """Joint finetune step with pretrain-style masking/losses and ODE decoder input.

        Loss / mask construction intentionally mirrors ``pretrain_tf_step``:
          - Transformer attention: mask null nodes only (n+20 receptive field from src length)
          - element_loss: dummy nodes only
          - bond_loss: active x active via null_mask
          - charge_loss / aroma_loss: active nodes (core + dummy)

        Difference from teacher forcing:
          ODE integrates source latent to ``z1_hat``; decoder input is built by
          fusing ``(src_enc, z1_hat - src_enc)`` through ``delta_fuser``.
        """
        _ = epoch
        _ = curriculum_topo_epoch

        # ── Path 1: Flow MSE (same as before) ────────────────────────────────
        src_enc, tgt_enc, src_mask_enc, tgt_mask_enc = self._encode_src_tgt_nodes(tensors)
        flow_loss, _ = self._flow_forward(
            src_enc,
            tgt_enc,
            src_mask_enc,
            tgt_mask_enc,
            flow_mask_mode=self.flow_train_mask_mode,
            dummy_slots=self.flow_train_dummy_slots,
            direction=direction,
        )

        # ── Path 2: ODE z1_hat -> delta_fuser -> decoder ─────────────────────
        src_mask_bool = src_mask_enc.bool() if src_mask_enc.dtype != torch.bool else src_mask_enc
        tgt_mask_bool = tgt_mask_enc.bool() if tgt_mask_enc is not None and tgt_mask_enc.dtype != torch.bool else tgt_mask_enc
        global_padding = src_mask_bool & tgt_mask_bool if tgt_mask_bool is not None else src_mask_bool

        z0 = src_enc.detach() if self.detach_encoder_for_flow else src_enc
        dir_id_batch = self._build_dir_id_batch(direction, src_enc.shape[1], src_enc.device)
        if self.use_decoupled_retro_flow:
            z0_roll, rollout_mask, rollout_move_mask, _ = self._build_decoupled_retro_source_rollout_state(
                z0,
                src_mask_bool,
                dummy_slots=int(self.flow_train_dummy_slots),
            )
        else:
            z0_roll = z0
            rollout_mask = global_padding
            rollout_move_mask = None
        with torch.no_grad():
            z1_hat = self._integrate_ode_z1(
                z0_roll,
                src_mask=rollout_mask,
                n_steps=align_nfe,
                method=align_ode_method,
                move_mask=rollout_move_mask,
                anchor_z=z0_roll,
                dir_id=dir_id_batch,
            )  # [L, B, D]

        # Keep alignment gradients off the flow path.
        z1_hat_detached = z1_hat.detach()
        z1_hat_detached.requires_grad_(True)
        src_for_decode = src_enc.detach() if self.detach_encoder_for_flow else src_enc
        delta_hat = z1_hat_detached - src_for_decode
        z_input = self._compose_decoder_input(
            src_for_decode,
            delta_hat,
            z1_hat_detached,
            input_mode="fuse",
        )
        device = z_input.device

        # ── Pretrain-style mask construction from src length (n + 20) ───────
        src_mask = tensors.get("src_mask", src_mask_enc).to(device)
        src_mask = src_mask.bool() if src_mask.dtype != torch.bool else src_mask
        B, L = src_mask.shape

        n_lens = (~src_mask).sum(dim=1)  # [B]
        num_dummy = 20
        eval_lens = (n_lens + num_dummy).clamp_max(L)  # [B]

        idx = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        null_mask = idx >= eval_lens.unsqueeze(1)                  # [B, L]
        core_mask = idx < n_lens.unsqueeze(1)                      # [B, L]
        dummy_mask = (idx >= n_lens.unsqueeze(1)) & (~null_mask)   # [B, L]
        active_mask = ~null_mask                                   # [B, L]

        dec = self.backbone.M_decoder
        ce_none = nn.CrossEntropyLoss(reduction="none")
        bce_none = nn.BCEWithLogitsLoss(reduction="none")

        encoder_output = dec.transformer_encoder(
            z_input,
            src_key_padding_mask=null_mask,
        )  # [L, B, D]

        # Element loss: dummy nodes only.
        tgt_element = tensors["tgt_element"].long().to(device)           # [B, L]
        element_logit = dec.element_head(encoder_output).permute(1, 2, 0)  # [B, ntoken, L]
        element_nll = ce_none(element_logit, tgt_element)                # [B, L]
        element_loss = self._dummy_element_loss(element_nll, tgt_element, dummy_mask)

        # Bond loss: active x active ∩ target-valid.
        tgt_mask_real = tensors.get("tgt_mask", null_mask).to(device)
        tgt_mask_real = tgt_mask_real.bool() if tgt_mask_real.dtype != torch.bool else tgt_mask_real
        bond_tgt_mask = null_mask | tgt_mask_real
        bond_result = dec.bond_decoder(
            encoder_output,
            tensors["src_bond"].to(device),
            null_mask,
            tensors["tgt_bond"].to(device),
            bond_tgt_mask,
            core_mask=core_mask,
            dummy_mask=dummy_mask,
            return_partition_losses=True,
        )
        raw_bond_loss = bond_result["bond_loss"].mean()
        bond_loss_cc = bond_result["bond_loss_cc"].mean() if "bond_loss_cc" in bond_result else torch.zeros_like(raw_bond_loss)
        bond_loss_cd = bond_result["bond_loss_cd"].mean() if "bond_loss_cd" in bond_result else torch.zeros_like(raw_bond_loss)
        bond_loss_dd = bond_result["bond_loss_dd"].mean() if "bond_loss_dd" in bond_result else torch.zeros_like(raw_bond_loss)
        bond_loss_dd_pos = bond_result["bond_loss_dd_pos"].mean() if "bond_loss_dd_pos" in bond_result else torch.zeros_like(raw_bond_loss)
        if {"bond_loss_cc", "bond_loss_cd", "bond_loss_dd"}.issubset(bond_result.keys()):
            bond_loss = (
                float(self.pretrain_bond_cc_weight) * bond_loss_cc
                + float(self.pretrain_bond_cd_weight) * bond_loss_cd
                + float(self.pretrain_bond_dd_weight) * (
                    bond_loss_dd
                    + (float(self.pretrain_bond_dd_positive_weight) - 1.0) * bond_loss_dd_pos
                )
            )
        else:
            bond_loss = raw_bond_loss

        # Charge/Aroma losses: active nodes (core + dummy).
        enc_bdl = encoder_output.permute(1, 2, 0)  # [B, D, L]
        active_w = active_mask.float()
        active_denom = active_w.sum().clamp_min(1.0)

        charge_logit = dec.charge_head(enc_bdl)                         # [B, 13, L]
        tgt_charge = tensors["tgt_charge"].long().to(device) + 6        # [B, L]
        charge_nll = ce_none(charge_logit, tgt_charge)                  # [B, L]
        charge_loss = (charge_nll * active_w).sum() / active_denom

        aroma_logit = dec.aroma_head(enc_bdl).squeeze(1)                # [B, L]
        tgt_aroma = tensors["tgt_aroma"].to(device)
        tgt_aroma = tgt_aroma.float() if tgt_aroma.dtype == torch.bool else tgt_aroma.bool().float()
        aroma_bce = bce_none(aroma_logit, tgt_aroma)                    # [B, L]
        aroma_loss = (aroma_bce * active_w).sum() / active_denom

        align_loss = element_loss + bond_loss + charge_loss + aroma_loss
        weighted_flow_loss = float(lambda_flow) * flow_loss
        weighted_align_loss = (
            float(lambda_bond) * bond_loss
            + float(lambda_element) * element_loss
            + float(lambda_charge) * charge_loss
            + float(lambda_aroma) * aroma_loss
        )
        total_loss = weighted_flow_loss + float(lambda_align) * weighted_align_loss

        return {
            "loss":         total_loss,
            "flow_loss":    flow_loss,
            "flow_loss_weighted": weighted_flow_loss,
            "align_loss":   align_loss,
            "align_loss_weighted": weighted_align_loss,
            "pred_loss":    align_loss,  # alias for logging compatibility
            "bond_loss":    bond_loss,
            "bond_loss_cc": bond_loss_cc,
            "bond_loss_cd": bond_loss_cd,
            "bond_loss_dd": bond_loss_dd,
            "element_loss": element_loss,
            "aroma_loss":   aroma_loss,
            "charge_loss":  charge_loss,
        }

    # ──────────────────────────────────────────────────────────────────────────
    # Inference helpers
    # ──────────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def decode_from_latent(
        self,
        z_t: torch.Tensor,      # [L, B, D]  latent to decode from
        src_bond: torch.Tensor,
        src_mask: torch.Tensor,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Run the decoder head on a given latent tensor.  Returns raw logits."""
        out = self.backbone.M_decoder.forward_logits(
            src_embedding=z_t,
            src_bond=src_bond,
            padding_mask=src_mask,
            temperature=temperature,
        )
        return out

    @torch.no_grad()
    def sample_structures(
        self,
        tensors: Dict[str, Any],
        temperature: float = 1.0,
        nfe: int = 20,
        ode_method: str = "heun",
        atol: float = 1e-4,
        rtol: float = 1e-4,
        options: Optional[Dict] = None,
        direction: str = "forward",
        blind_ode: bool = False,
        train_consistent: bool = False,
        zero_src_mask_start: bool = False,
    ):
        """End-to-end sampling with unified forward-only ODE direction.

        After Batch Swapping unification, the flow head ALWAYS maps src→tgt in the
        forward direction (t: 0 → 1), regardless of task direction:

          direction="forward": reactant(z0, t=0) -> product(z1, t=1),  integrate t: 0 -> 1.
          direction="retro":   product(z0, t=0)  -> reactant(z1, t=1), integrate t: 0 -> 1.
                               (Product is the start state; Reactant is the generated end state.)

        The retro case is made consistent with training by selecting `start_which="tgt"`
        (which maps to the Product graph in the unswapped batch), mirroring the Batch
        Swapping trick applied in train_one_epoch.

        When ``train_consistent=True``, inference is forced to the same N+20 receptive
        field policy used in align-step training:
          - start/target encoder masks: N+20
          - flow/ODE mask: N+20
          - decoder padding mask: N+20
          - downstream latent bottleneck: same LayerNorm before decoder heads
        """
        task_direction = str(direction).lower()
        if task_direction not in ("forward", "retro"):
            raise ValueError(f"direction must be 'forward' or 'retro', got {direction}")

        # Optional train-consistent inference interface:
        # for retro, explicitly apply the same src/tgt swap used in train_one_epoch,
        # then run the unified forward-direction sampler.
        runtime_tensors = tensors
        runtime_direction = task_direction
        if bool(train_consistent) and task_direction == "retro":
            runtime_tensors = self._swap_src_tgt_tensors(tensors)
            runtime_direction = "forward"

        # Pick which graph is the integration start state and which bond matrix is the decoder prior.
        if runtime_direction == "forward":
            start_which, target_which = "src", "tgt"
            t_start, t_end = 0.0, 1.0
            decode_src_bond = runtime_tensors.get("src_bond")
            decode_src_element = runtime_tensors.get("src_element")
        else:
            # Retro: Product is z0 (t=0), Reactant is z1 (t=1).
            # start_which="tgt" selects the Product graph from the unswapped batch,
            # mirroring the Batch Swapping trick used in training.
            # Integration is FORWARD (t: 0 -> 1), consistent with how the flow was trained.
            start_which, target_which = "tgt", "src"
            t_start, t_end = 0.0, 1.0   # FIXED: was (1.0, 0.0) — leftover reverse-ODE hack
            decode_src_bond = runtime_tensors.get("tgt_bond")
            decode_src_element = runtime_tensors.get("tgt_element")

        if decode_src_bond is None:
            raise KeyError(f"Missing bond matrix for direction='{task_direction}'")

        # Resolve delta_source early so we can choose a train/infer-consistent
        # masking policy per decode mode.
        cfg = self.decoder_cfg
        delta_source = (cfg.delta_source or "tf").lower()
        input_mode = (cfg.input_mode or "fuse").lower()

        # For Stage-1 pretrain TF parity, keep encoder masks in their raw
        # semantics (same as pretrain_tf_step) even when train_consistent=True.
        tf_pretrain_parity = bool(delta_source == "tf" and train_consistent)

        # Train-consistent inference: force encoder side to N+20 for both start and target,
        # except when we intentionally mirror Stage-1 TF behavior.
        force_nplus20 = bool(train_consistent and (not tf_pretrain_parity))
        nplus20_dummy_slots = int(self.flow_train_dummy_slots)
        enc_mask_override = "nplus20" if force_nplus20 else None
        enc_dummy_override = nplus20_dummy_slots if force_nplus20 else None

        start_enc, start_mask = self._encode_graph(
            runtime_tensors,
            which=start_which,
            mask_mode_override=enc_mask_override,
            dummy_slots_override=enc_dummy_override,
        )

        start_mask_bool = start_mask.bool().to(start_mask.device)
        dir_id_batch = self._build_dir_id_batch(task_direction, start_enc.shape[1], start_enc.device)
        raw_start_mask_key = f"{start_which}_mask"
        raw_start_mask = runtime_tensors.get(raw_start_mask_key)
        if raw_start_mask is None:
            raw_start_mask_bool = start_mask_bool
        else:
            raw_start_mask_bool = (
                raw_start_mask.to(start_mask.device).bool()
                if raw_start_mask.dtype != torch.bool
                else raw_start_mask.to(start_mask.device)
            )
        # TF pretrain path uses the raw anchor mask to define core/dummy/null.
        anchor_mask_for_window = raw_start_mask_bool if delta_source == "tf" else start_mask_bool

        # Optional inference-time zero-start override:
        # for selected delta_source paths, force LG/padding slots (start_mask=True)
        # to start from exact zeros before flow/ODE rollout and decoder composition.
        apply_zero_src_mask_start = bool(zero_src_mask_start) and delta_source in {"ode", "euler", "flow"}
        start_enc_runtime = start_enc
        if apply_zero_src_mask_start:
            start_enc_runtime = start_enc.masked_fill(
                start_mask_bool.transpose(0, 1).unsqueeze(-1),
                0.0,
            )
            if not getattr(self, "_printed_infer_zero_start_debug", False):
                zero_counts = start_mask_bool.sum(dim=1)
                print("\n" + "=" * 50)
                print("[DEBUG] Inference zero_src_mask_start enabled:")
                print(
                    f"delta_source={delta_source} "
                    f"mean_zero_slots={zero_counts.float().mean().item():.2f} "
                    f"(first8={zero_counts[:8].tolist()})"
                )
                print("=" * 50 + "\n")
                self._printed_infer_zero_start_debug = True

        # Resolve end-mask once; decoder/flow masking can then switch between
        # oracle (global_padding) and blind (dynamic n+20) without branching by
        # delta_source.
        end_mask_key = "tgt_mask" if runtime_direction == "forward" else "src_mask"
        end_mask = runtime_tensors.get(end_mask_key)
        if end_mask is None:
            end_mask = torch.zeros_like(start_mask, dtype=torch.bool)
        end_mask = end_mask.bool().to(start_mask.device)

        # Oracle mask: True only for null dummies absent in BOTH start and end.
        global_padding_mask = start_mask_bool & end_mask  # [B, L]

        # Blind/train-consistent mask: bound receptive field to
        # (known input atoms + fixed dummy buffer).
        dynamic_blind_mask = None
        need_dynamic_window = bool(blind_ode or force_nplus20 or delta_source == "tf")
        if need_dynamic_window:
            B, L = anchor_mask_for_window.shape
            device = anchor_mask_for_window.device
            src_lens = (~anchor_mask_for_window).sum(dim=1)   # [B]
            num_dummy = int(nplus20_dummy_slots)
            eval_lens = (src_lens + num_dummy).clamp_max(L)   # [B]
            idx = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
            dynamic_blind_mask = idx >= eval_lens.unsqueeze(1)  # [B, L]

        # Decoder should use dynamic blind mask whenever blind mode is requested
        # (including tf_blind), otherwise oracle end-mask.
        if dynamic_blind_mask is not None:
            flow_mask = dynamic_blind_mask
            decoder_padding_mask = dynamic_blind_mask
        else:
            flow_mask = global_padding_mask
            decoder_padding_mask = global_padding_mask

        target_enc = None
        target_mask_enc = None
        if delta_source in ("tf", "flow"):
            try:
                # Stage-1 decoupled TF parity:
                # training encodes the target graph with its raw tgt_mask, not N+20.
                # Keep Stage-3 dummy-teacher behavior unchanged (that path is explicitly
                # train-consistent and should still use N+20 on both sides).
                target_mask_override = enc_mask_override
                target_dummy_override = enc_dummy_override
                if delta_source == "tf" and tf_pretrain_parity:
                    target_mask_override = None
                    target_dummy_override = None
                elif (
                    delta_source == "tf"
                    and self.pretrain_endpoint_mode == "decoupled_core_static"
                    and not (
                        self.use_decoupled_retro_flow
                        and bool(train_consistent)
                        and self.decoupled_align_teacher_mode == "dummy_teacher"
                    )
                ):
                    target_mask_override = None
                    target_dummy_override = None
                target_enc, target_mask_enc = self._encode_graph(
                    runtime_tensors,
                    which=target_which,
                    mask_mode_override=target_mask_override,
                    dummy_slots_override=target_dummy_override,
                )
            except KeyError:
                # Target features missing → fall back to ODE.
                delta_source = "ode"
                if dynamic_blind_mask is None:
                    flow_mask = start_mask_bool
                    decoder_padding_mask = start_mask_bool

        # One-time mask diagnostics for ODE/Euler sampling path.
        if delta_source in ("ode", "euler") and not getattr(self, "_printed_ode_mask_debug", False):
            start_lens = (~start_mask_bool).sum(dim=1)   # [B]
            end_lens = (~end_mask).sum(dim=1)            # [B]
            flow_active_lens = (~flow_mask).sum(dim=1)   # [B]

            print("\n" + "=" * 50)
            print("[DEBUG] ODE Flow Mask Diagnostics:")
            print(
                f"direction={task_direction} runtime_direction={runtime_direction} "
                f"train_consistent={bool(train_consistent)} blind_ode={bool(dynamic_blind_mask is not None)}"
            )
            print(f"mask shape: {flow_mask.shape}")
            print(
                f"lens mean -> start={start_lens.float().mean().item():.2f}, "
                f"end={end_lens.float().mean().item():.2f}, "
                f"flow_active={flow_active_lens.float().mean().item():.2f}"
            )
            print(
                f"lens min/max -> flow_active=({flow_active_lens.min().item()}, "
                f"{flow_active_lens.max().item()})"
            )
            if dynamic_blind_mask is not None:
                expected_lens = (start_lens + int(nplus20_dummy_slots)).clamp_max(flow_mask.shape[1])
                exact_match = bool((flow_active_lens == expected_lens).all().item())
                print(
                    f"N+20 check: all(flow_active == clamp(start+{int(nplus20_dummy_slots)})) = {exact_match} "
                    f"(first8 flow={flow_active_lens[:8].tolist()}, expected={expected_lens[:8].tolist()})"
                )
            else:
                union_lens = (~(start_mask_bool & end_mask)).sum(dim=1)
                exact_match = bool((flow_active_lens == union_lens).all().item())
                print(
                    f"oracle check: all(flow_active == union(start,end)) = {exact_match} "
                    f"(first8 flow={flow_active_lens[:8].tolist()}, union={union_lens[:8].tolist()})"
                )
            print("=" * 50 + "\n")
            self._printed_ode_mask_debug = True

        if self.use_decoupled_retro_flow:
            local_flow_start, decoupled_ode_mask, decoupled_move_mask, _ = self._build_decoupled_retro_source_rollout_state(
                start_enc_runtime,
                start_mask_bool,
                dummy_slots=int(nplus20_dummy_slots),
            )
        else:
            local_flow_start = start_enc_runtime
            decoupled_ode_mask = flow_mask
            decoupled_move_mask = None

        if delta_source == "tf":
            if (
                self.use_decoupled_retro_flow
                and bool(train_consistent)
                and self.decoupled_align_teacher_mode == "dummy_teacher"
            ):
                teacher_tgt_mask = (
                    target_mask_enc.bool().to(start_mask_bool.device)
                    if target_mask_enc is not None
                    else end_mask
                )
                (
                    _z0_tf,
                    z_teacher_bld,
                    _teacher_ode_mask,
                    _teacher_move_mask,
                    _teacher_window_mask,
                    _teacher_dummy_window_mask,
                ) = self._build_decoupled_align_teacher_latent(
                    start_enc,
                    target_enc,
                    start_mask_bool,
                    teacher_tgt_mask,
                    dummy_slots=int(nplus20_dummy_slots),
                )
                z_teacher = self._normalize_downstream_latent(z_teacher_bld.permute(1, 0, 2))
                delta = z_teacher - start_enc
                z_decode = self._compose_decoder_input(start_enc, delta, z_teacher, input_mode)
            elif self.pretrain_endpoint_mode == "decoupled_core_static":
                tf_noise_gen = torch.Generator(device="cuda" if start_enc.is_cuda else "cpu")
                tf_noise_gen.manual_seed(int(self.pretrain_tf_eval_noise_seed))
                z0_tf, z1_tf, _core_mask_tf, _dummy_mask_tf, _null_mask_tf, _active_mask_tf = self._build_pretrain_decoupled_endpoints(
                    start_enc,
                    target_enc,
                    anchor_mask_for_window,
                    dummy_slots=int(nplus20_dummy_slots),
                    generator=tf_noise_gen,
                )
                delta = z1_tf - z0_tf
                z_decode = self._compose_decoder_input(start_enc, delta, z1_tf, input_mode)
            else:
                z_end = target_enc
                if force_nplus20:
                    z_end = self._normalize_downstream_latent(z_end)
                delta = z_end - start_enc
                z_decode = self._compose_decoder_input(start_enc, delta, z_end, input_mode)
        elif delta_source == "flow":
            flow_mode = "nplus20" if force_nplus20 else "union"
            _, delta = self._flow_forward(
                start_enc_runtime,
                target_enc,
                start_mask_bool,
                end_mask,
                flow_mask_mode=flow_mode,
                dummy_slots=self.flow_train_dummy_slots,
                direction=task_direction,
            )
            z_end = start_enc_runtime + delta
            if force_nplus20:
                z_end = self._normalize_downstream_latent(z_end)
                delta = z_end - start_enc_runtime
            z_decode = self._compose_decoder_input(start_enc_runtime, delta, z_end, input_mode)
        elif delta_source == "ode":
            # flow_mask = global_padding_mask (start & end) — null-dummy slots are masked;
            # leaving-group positions are unmasked and freely transported by the ODE.
            z_end = self._integrate_ode_z1(
                local_flow_start,
                decoupled_ode_mask,
                n_steps=nfe,
                method=ode_method,
                atol=atol,
                rtol=rtol,
                options=options,
                t_start=t_start,
                t_end=t_end,
                move_mask=decoupled_move_mask,
                anchor_z=local_flow_start,
                dir_id=dir_id_batch,
            )
            if force_nplus20:
                z_end = self._normalize_downstream_latent(z_end)
            delta = z_end - start_enc_runtime
            z_decode = self._compose_decoder_input(start_enc_runtime, delta, z_end, input_mode)
        elif delta_source == "euler":
            z_end = self._one_step_euler(
                local_flow_start,
                decoupled_ode_mask,
                t_start=t_start,
                t_end=t_end,
                move_mask=decoupled_move_mask,
                anchor_z=local_flow_start,
                dir_id=dir_id_batch,
            )
            if force_nplus20:
                z_end = self._normalize_downstream_latent(z_end)
            delta = z_end - start_enc_runtime
            z_decode = self._compose_decoder_input(start_enc_runtime, delta, z_end, input_mode)
        elif delta_source == "enc":
            if self.pretrain_endpoint_mode == "src_noise_decode":
                enc_noise_gen = torch.Generator(device="cuda" if start_enc.is_cuda else "cpu")
                enc_noise_gen.manual_seed(int(self.pretrain_tf_eval_noise_seed))
                z_decode, _core_mask_enc, _dummy_mask_enc, _null_mask_enc, _active_mask_enc = self._build_pretrain_src_noise_decode_input(
                    start_enc,
                    start_mask_bool,
                    dummy_slots=int(nplus20_dummy_slots),
                    generator=enc_noise_gen,
                )
            else:
                z_decode = start_enc
        else:
            raise ValueError(f"Unknown decoder_cfg.delta_source={cfg.delta_source}")

        # Keep TF inference consistent with Stage-1 pretrain dummy-input policy.
        if delta_source == "tf" and self.pretrain_dummy_zero_with_pe:
            L, B, _ = z_decode.shape
            mask_anchor = anchor_mask_for_window.to(z_decode.device)
            n_lens = (~mask_anchor).sum(dim=1)  # [B]
            eval_lens = (n_lens + int(nplus20_dummy_slots)).clamp_max(L)
            idx = torch.arange(L, device=z_decode.device).unsqueeze(0).expand(B, L)
            null_mask_tf = idx >= eval_lens.unsqueeze(1)
            dummy_mask_tf = (idx >= n_lens.unsqueeze(1)) & (~null_mask_tf)
            dummy_lbd = dummy_mask_tf.transpose(0, 1).unsqueeze(-1)
            z_decode = z_decode.masked_fill(dummy_lbd, 0.0)
            pe = self.backbone.M_encoder.atom_encoder.position_embedding(z_decode.shape[0])
            pe = pe.to(device=z_decode.device, dtype=z_decode.dtype)
            z_decode = z_decode + (
                float(self.pretrain_dummy_pe_scale) * pe * dummy_lbd.to(dtype=z_decode.dtype)
            )

        # Check if we are in an ODE mode to print diagnostics once
        if delta_source in ("ode", "euler") and not getattr(self, '_printed_ode_debug', False):
            print("\n" + "="*50)
            print("[DEBUG] ODE Tensor State (z_decode) before Decoder:")
            print(f"Shape: {z_decode.shape}")
            print(f"Contains NaN: {torch.isnan(z_decode).any().item()}")
            print(f"Contains Inf: {torch.isinf(z_decode).any().item()}")
            if not torch.isnan(z_decode).any() and not torch.isinf(z_decode).any():
                print(f"Min:  {z_decode.min().item():.4f}")
                print(f"Max:  {z_decode.max().item():.4f}")
                print(f"Mean: {z_decode.mean().item():.4f}")
                print(f"Std:  {z_decode.std().item():.4f}")
            print("="*50 + "\n")
            self._printed_ode_debug = True

        # Keep decoder conditioning consistent with Stage-1/3 training.
        # task_direction is the semantic task label (retro/forward), even when
        # train_consistent retro internally swaps src/tgt tensors.
        z_decode = self._inject_decoder_direction(z_decode, dir_id_batch)

        sample_out = self.backbone.M_decoder.sample(
            src_embedding=z_decode,
            src_bond=decode_src_bond,
            padding_mask=decoder_padding_mask,
            temperature=temperature,
        )

        # Element locking: only infer on dummy slots (element==0) from the decode source graph.
        # Non-dummy atoms keep their original atomic number to prevent unnecessary backbone edits.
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

        # Forward inference policy: do not grow brand-new atoms.
        # Any source-padding slot remains element=0 regardless of predicted logits.
        forward_no_growth_mask = None
        if task_direction == "forward" and "element" in sample_out:
            raw_src_mask = tensors.get("src_mask", None)
            if raw_src_mask is not None:
                forward_no_growth_mask = (
                    raw_src_mask.to(sample_out["element"].device).bool()
                    if raw_src_mask.dtype != torch.bool
                    else raw_src_mask.to(sample_out["element"].device)
                )

        # Hard-stop masked slots from exported molecules.
        # forward: decoder null mask OR source-padding mask.
        # retro:   decoder null mask only.
        if "element" in sample_out:
            export_pad = None
            if decoder_padding_mask is not None:
                export_pad = (
                    decoder_padding_mask.to(sample_out["element"].device).bool()
                    if decoder_padding_mask.dtype != torch.bool
                    else decoder_padding_mask.to(sample_out["element"].device)
                )
            if forward_no_growth_mask is not None:
                export_pad = (
                    forward_no_growth_mask
                    if export_pad is None
                    else (export_pad | forward_no_growth_mask)
                )
            if export_pad is not None:
                sample_out["element"] = sample_out["element"].masked_fill(export_pad, 0)
                if "pred_element" in sample_out:
                    sample_out["pred_element"] = sample_out["pred_element"].masked_fill(export_pad, 0)
                sample_out["export_padding_mask"] = export_pad

        return sample_out

    # ──────────────────────────────────────────────────────────────────────────
    # ODE integration helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _compute_velocity(
        self,
        z: torch.Tensor,        # [L, B, D]
        t: torch.Tensor,        # [B]  current time for each batch element
        src_mask: torch.Tensor, # [B, L] True = masked (IGNORE in attention + zero velocity)
        move_mask: Optional[torch.Tensor] = None, # [B, L] True = slot is allowed to move
        anchor_z: Optional[torch.Tensor] = None,  # [L, B, D] start-point anchor
        dir_id: Optional[torch.Tensor] = None,    # [B] in {0,1}
    ) -> torch.Tensor:
        """Evaluate v_θ(z, t) for all nodes.

        src_mask convention:
          True  → slot is masked: ignored by attention AND velocity zeroed out
          False → slot is active: attends freely, velocity unrestricted

        When ``move_mask`` is provided, only those slots keep non-zero velocity
        after the flow head. This is how local-flow mode keeps core atoms static
        while allowing only dummy slots to move.

        During training this mask is produced by _flow_forward according to the
        configured flow mask policy (union or nplus20). Non-blind ODE inference
        typically uses the union/global padding mask.
        """
        L, B, D = z.shape
        t_emb = self.time_embed(t)               # [B, T]
        z_batch = z.permute(1, 0, 2)             # [B, L, D]
        anchor_batch = None
        if anchor_z is not None:
            if anchor_z.shape != z.shape:
                raise ValueError(f"anchor_z shape must match z: got {anchor_z.shape} vs {z.shape}")
            anchor_batch = anchor_z.permute(1, 0, 2)

        # src_key_padding_mask: True = ignore → AttentionFlowHead sees this directly
        v_batch = self.flow_v(
            z_t=z_batch,
            t_emb=t_emb,
            padding_mask=src_mask,
            anchor_z=anchor_batch,
            dir_id=dir_id,
        )                                        # [B, L, D]

        # Zero masked positions by direct tensor masking. This keeps core velocity
        # exactly at zero in decoupled mode while remaining cheap inside ODE loops.
        keep_mask = ~src_mask
        if move_mask is not None:
            move = move_mask.bool() if move_mask.dtype != torch.bool else move_mask
            keep_mask = keep_mask & move
        v_batch = v_batch.masked_fill(~keep_mask.unsqueeze(-1), 0.0)
        return v_batch.permute(1, 0, 2)          # [L, B, D]

    def _velocity_fn_for_torchdiffeq(
        self,
        t: torch.Tensor,
        z_flat: torch.Tensor,   # [B*L, D]  torchdiffeq's state vector
        src_mask: torch.Tensor,
        move_mask: Optional[torch.Tensor],
        anchor_z: Optional[torch.Tensor],
        dir_id: Optional[torch.Tensor],
        L: int, B: int, D: int,
    ) -> torch.Tensor:
        """Adapter that makes _compute_velocity compatible with torchdiffeq's
        signature  f(t, y) → dy/dt  where y is a flat [B*L, D] tensor."""
        # torchdiffeq may pass a scalar tensor or a plain float
        t_val = t.item() if isinstance(t, torch.Tensor) else float(t)
        t_batch = torch.full((B,), t_val, device=z_flat.device, dtype=z_flat.dtype)
        z = z_flat.view(B, L, D).permute(1, 0, 2)   # → [L, B, D]
        v = self._compute_velocity(
            z,
            t_batch,
            src_mask,
            move_mask=move_mask,
            anchor_z=anchor_z,
            dir_id=dir_id,
        )
        return v.permute(1, 0, 2).reshape(B * L, D)  # → [B*L, D]

    def _integrate_ode_z1_torchdiffeq(
        self,
        z0: torch.Tensor,         # [L, B, D]
        src_mask: torch.Tensor,
        move_mask: Optional[torch.Tensor] = None,
        method: str = "dopri5",
        atol: float = 1e-4,
        rtol: float = 1e-4,
        options: Optional[Dict] = None,
        t_start: float = 0.0,
        t_end: float = 1.0,
        anchor_z: Optional[torch.Tensor] = None,
        dir_id: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Integrate dz/dt = v_θ(z,t) from t_start to t_end using an adaptive ODE solver.
        Falls back to odeint if odeint_adjoint fails (e.g. during inference).
        """
        if not TORCHDIFFEQ_AVAILABLE:
            raise ImportError("torchdiffeq is not available. pip install torchdiffeq")

        L, B, D = z0.shape
        device = z0.device
        z0_flat = z0.permute(1, 0, 2).reshape(B * L, D)
        anchor_ref = z0 if anchor_z is None else anchor_z

        def ode_func(t, z_flat):
            return self._velocity_fn_for_torchdiffeq(
                t, z_flat, src_mask, move_mask, anchor_ref, dir_id, L, B, D
            )

        # Important for retro mode: t_span can be descending (e.g., [1.0, 0.0]).
        t_span = torch.tensor([t_start, t_end], device=device, dtype=z0.dtype)
        if options is None:
            options = {}

        try:
            # adjoint saves memory during training; adjoint_params=() = no adjoint grads
            traj = torchdiffeq.odeint_adjoint(
                ode_func, z0_flat, t_span,
                atol=atol, rtol=rtol, method=method, options=options,
                adjoint_params=()
            )
        except Exception:
            traj = torchdiffeq.odeint(
                ode_func, z0_flat, t_span,
                atol=atol, rtol=rtol, method=method, options=options
            )

        # traj shape: [2, B*L, D] — take the final endpoint at t_end.
        z1_flat = traj[-1]
        return z1_flat.view(B, L, D).permute(1, 0, 2)

    def _integrate_ode_z1_rk4(
        self,
        z0: torch.Tensor,   # [L, B, D]
        src_mask: torch.Tensor,
        move_mask: Optional[torch.Tensor] = None,
        n_steps: int = 20,
        t_start: float = 0.0,
        t_end: float = 1.0,
        anchor_z: Optional[torch.Tensor] = None,
        dir_id: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fixed-step 4th-order Runge-Kutta integration of dz/dt = v_θ(z,t)."""
        _, B, _ = z0.shape
        device = z0.device
        z = z0.clone()
        anchor_ref = z0 if anchor_z is None else anchor_z
        dt = (t_end - t_start) / n_steps

        for i in range(n_steps):
            # Use true chronological t values; in retro mode this decreases from 1 -> 0.
            t = torch.full((B,), t_start + i * dt, device=device, dtype=z.dtype)
            k1 = self._compute_velocity(z,               t,          src_mask, move_mask=move_mask, anchor_z=anchor_ref, dir_id=dir_id)
            k2 = self._compute_velocity(z + 0.5*dt*k1,  t + 0.5*dt, src_mask, move_mask=move_mask, anchor_z=anchor_ref, dir_id=dir_id)
            k3 = self._compute_velocity(z + 0.5*dt*k2,  t + 0.5*dt, src_mask, move_mask=move_mask, anchor_z=anchor_ref, dir_id=dir_id)
            k4 = self._compute_velocity(z + dt*k3,       t + dt,     src_mask, move_mask=move_mask, anchor_z=anchor_ref, dir_id=dir_id)
            z = z + (dt / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4)

        return z

    def _one_step_euler(
        self,
        z0: torch.Tensor,   # [L, B, D]
        src_mask: torch.Tensor,
        t_start: float = 0.0,
        t_end: float = 1.0,
        move_mask: Optional[torch.Tensor] = None,
        anchor_z: Optional[torch.Tensor] = None,
        dir_id: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Single Euler step from t_start to t_end.
        Cheap approximation; useful as a fast decoder_source.
        """
        _, B, _ = z0.shape
        dt = t_end - t_start
        t = torch.full((B,), t_start, device=z0.device, dtype=z0.dtype)
        anchor_ref = z0 if anchor_z is None else anchor_z
        v = self._compute_velocity(z0, t, src_mask, move_mask=move_mask, anchor_z=anchor_ref, dir_id=dir_id)
        return z0 + dt * v

    def _integrate_ode_z1(
        self,
        z0: torch.Tensor,
        src_mask: torch.Tensor,
        n_steps: int = 20,
        method: str = "heun",
        atol: float = 1e-4,
        rtol: float = 1e-4,
        options: Optional[Dict] = None,
        t_start: float = 0.0,
        t_end: float = 1.0,
        move_mask: Optional[torch.Tensor] = None,
        anchor_z: Optional[torch.Tensor] = None,
        dir_id: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Unified ODE integrator.  Dispatches by method name:
          "rk4"          → _integrate_ode_z1_rk4 (fixed-step)
          "heun"         → Heun / improved Euler (fixed-step, default)
          "dopri5"/"adams"/other + torchdiffeq installed → adaptive solver
        """
        if method in ("dopri5", "adams") or (
            method not in ("rk4", "heun", "euler") and TORCHDIFFEQ_AVAILABLE
        ):
            return self._integrate_ode_z1_torchdiffeq(
                z0, src_mask, move_mask=move_mask, method=method, atol=atol, rtol=rtol, options=options,
                t_start=t_start, t_end=t_end,
                anchor_z=anchor_z, dir_id=dir_id,
            )
        if method == "rk4":
            return self._integrate_ode_z1_rk4(
                z0,
                src_mask,
                move_mask=move_mask,
                n_steps=n_steps,
                t_start=t_start,
                t_end=t_end,
                anchor_z=anchor_z,
                dir_id=dir_id,
            )

        # ── Heun (improved Euler, 2nd-order): default ──────────────────────────
        _, B, _ = z0.shape
        device = z0.device
        z = z0.clone()
        anchor_ref = z0 if anchor_z is None else anchor_z
        dt = (t_end - t_start) / n_steps

        for i in range(n_steps):
            # Keep the flow_head's time input aligned with true chronological time.
            t = torch.full((B,), t_start + i * dt, device=device, dtype=z.dtype)
            v0 = self._compute_velocity(
                z,
                t,
                src_mask,
                move_mask=move_mask,
                anchor_z=anchor_ref,
                dir_id=dir_id,
            )
            z_euler = z + dt * v0
            v1 = self._compute_velocity(
                z_euler,
                t + dt,
                src_mask,
                move_mask=move_mask,
                anchor_z=anchor_ref,
                dir_id=dir_id,
            )
            z = z + 0.5 * dt * (v0 + v1)   # trapezoidal update

        return z

    def flow_sanity_step(
        self,
        tensors: Dict[str, Any],
        direction: str = "retro",
        variant: int = 3,
        flow_mask_mode: Optional[str] = None,
        dummy_slots: Optional[int] = None,
        core_weight: float = 1.0,
        lg_weight: float = 0.1,
        null_weight: float = 0.1,
        lg_schedule: str = "vshape_noise",
    ) -> Dict[str, torch.Tensor]:
        """Flow-only sanity objective with selectable velocity supervision variants.

        Variants:
          1) Global linear path on all active nodes: z_t=(1-t)z0+t*z1, target v=z1-z0.
          2) Current piecewise path, but two flow heads split by time (t<0.5 / t>=0.5).
          3) Current piecewise path with a single shared flow head (default BPF behavior).
          4) Core: src_enc->tgt_enc; LG: N(0,1)->src_enc[LG] (Reactant LG).
          5) Core: src_enc->tgt_enc; LG: 0->N(0,1).

        LG schedule options (for variants 2/3):
          - "vshape_noise": 0->N(0,1)->z1[LG] (original BPF-like V-shape)
          - "late_ramp"   : t<0.5 keep 0; t>=0.5 linearly 0->z1[LG]

        Note: variants 4/5 are direction-agnostic and use raw src/tgt semantics
        from the batch (src=Reactant, tgt=Product).
        """
        direction_norm = str(direction).lower()
        if direction_norm not in {"forward", "retro"}:
            raise ValueError(f"direction must be 'forward' or 'retro', got {direction}")
        variant_norm = int(variant)
        if variant_norm not in {1, 2, 3, 4, 5}:
            raise ValueError(f"flow_sanity variant must be one of {{1,2,3,4,5}}, got {variant}")
        w_core = float(core_weight)
        w_lg = float(lg_weight)
        w_null = float(null_weight)
        if w_core < 0.0 or w_lg < 0.0 or w_null < 0.0:
            raise ValueError(
                f"flow_sanity weights must be non-negative, got core={w_core}, lg={w_lg}, null={w_null}"
            )
        lg_schedule_norm = str(lg_schedule).lower()
        if lg_schedule_norm not in {"vshape_noise", "late_ramp"}:
            raise ValueError(
                f"flow_sanity lg_schedule must be one of {{vshape_noise, late_ramp}}, got {lg_schedule}"
            )

        src_enc, tgt_enc, src_mask, tgt_mask = self._encode_src_tgt_nodes(tensors)
        src_mask_bool = src_mask.bool() if src_mask.dtype != torch.bool else src_mask
        tgt_mask_bool = tgt_mask.bool() if tgt_mask.dtype != torch.bool else tgt_mask

        # Align endpoint semantics with training direction.
        if direction_norm == "retro":
            z0_enc, z1_enc = tgt_enc, src_enc
            z0_mask_bool, z1_mask_bool = tgt_mask_bool, src_mask_bool
        else:
            z0_enc, z1_enc = src_enc, tgt_enc
            z0_mask_bool, z1_mask_bool = src_mask_bool, tgt_mask_bool

        z0_fm = z0_enc.detach() if self.detach_encoder_for_flow else z0_enc
        z1_fm = z1_enc.detach() if self.detach_encoder_for_flow else z1_enc
        _, B, _ = z0_fm.shape
        device = z0_fm.device
        dir_id_val = 0 if direction_norm == "retro" else 1
        dir_id_batch = torch.full((B,), dir_id_val, device=device, dtype=torch.long)
        num_dummy = int(self.flow_train_dummy_slots if dummy_slots is None else dummy_slots)
        # Sanity mode always uses strict N+20 as flow/attention window.
        if variant_norm in {4, 5}:
            null_mask = self._build_nplusk_padding_mask(src_mask_bool, k=num_dummy)  # [B, L], True=padding
        else:
            null_mask = self._build_nplusk_padding_mask(z0_mask_bool, k=num_dummy)    # [B, L], True=padding
        window_mask = ~null_mask
        # Product-LG slots (absent in z0/product, present in z1/reactant under retro semantics).
        product_lg_mask = z0_mask_bool & (~z1_mask_bool) & window_mask
        true_padding_mask = z0_mask_bool & z1_mask_bool & window_mask
        pure_null_zero_mask = null_mask | true_padding_mask
        pure_null_zero_lbd = pure_null_zero_mask.unsqueeze(-1)
        # Used by paths that require product-side LG slots to start from zeros.
        null_zero_mask = pure_null_zero_mask | product_lg_mask
        null_zero_lbd = null_zero_mask.unsqueeze(-1)

        def _zero_out(dtype: torch.dtype) -> Dict[str, torch.Tensor]:
            z = torch.zeros([], device=device, dtype=dtype)
            return {
                "loss": z,
                "flow_loss": z,
                "flow_loss_t0_05": z,
                "flow_loss_t05_1": z,
                "core_loss": z,
                "null_loss": z,
                "lg_loss": z,
                "core_loss_t0_05": z,
                "core_loss_t05_1": z,
                "null_loss_t0_05": z,
                "null_loss_t05_1": z,
                "lg_loss_t0_05": z,
                "lg_loss_t05_1": z,
                "pred_loss": z,
                "bond_loss": z,
                "element_loss": z,
                "aroma_loss": z,
                "charge_loss": z,
            }

        def _phase_reduce(sample_loss: torch.Tensor, t_vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            left = t_vec < 0.5
            right = ~left
            z = torch.zeros((), device=sample_loss.device, dtype=sample_loss.dtype)
            left_loss = sample_loss[left].mean() if bool(left.any().item()) else z
            right_loss = sample_loss[right].mean() if bool(right.any().item()) else z
            return left_loss, right_loss

        # ── Variant 4/5: core(src->tgt) + custom LG paths (direction-agnostic) ──
        if variant_norm in {4, 5}:
            src_fm = src_enc.detach() if self.detach_encoder_for_flow else src_enc
            tgt_fm = tgt_enc.detach() if self.detach_encoder_for_flow else tgt_enc
            src_bld = src_fm.permute(1, 0, 2)  # [B, L, D]
            tgt_bld = tgt_fm.permute(1, 0, 2)  # [B, L, D]
            core_mask = (~src_mask_bool) & (~tgt_mask_bool) & window_mask    # [B, L]
            lg_mask = (~src_mask_bool) & tgt_mask_bool & window_mask          # [B, L]
            if window_mask.sum() == 0:
                return _zero_out(src_bld.dtype)

            core_3d = core_mask.unsqueeze(-1)
            lg_3d = lg_mask.unsqueeze(-1)
            noise = torch.randn_like(src_bld)

            start = torch.zeros_like(src_bld)
            end = torch.zeros_like(src_bld)
            # Core: src -> tgt
            start = torch.where(core_3d, src_bld, start)
            end = torch.where(core_3d, tgt_bld, end)
            if variant_norm == 4:
                # LG: N(0,1) -> Reactant[LG] (= src_bld on LG slots)
                start = torch.where(lg_3d, noise, start)
                end = torch.where(lg_3d, src_bld, end)
            else:
                # LG: 0 -> N(0,1)
                end = torch.where(lg_3d, noise, end)

            t = self._sample_t(B, device=device)
            t_emb = self.time_embed(t)
            t_bld = t.view(B, 1, 1)
            X_t = (1.0 - t_bld) * start + t_bld * end
            U_t = end - start
            # Null slots remain zero; supervise full N+20 window (null targets are 0-velocity).
            X_t = X_t.masked_fill((~window_mask).unsqueeze(-1), 0.0)
            U_t = U_t.masked_fill((~window_mask).unsqueeze(-1), 0.0)
            active_3d = window_mask.unsqueeze(-1).float()
            if self.fm_sigma > 0:
                X_t = X_t + self.fm_sigma * torch.randn_like(X_t) * active_3d
            V_pred = self.flow_v(
                z_t=X_t,
                t_emb=t_emb,
                padding_mask=null_mask,
                anchor_z=start,
                dir_id=dir_id_batch,
            )
            d_scale = float(V_pred.shape[-1])
            core_3d_f = core_mask.unsqueeze(-1).float()
            lg_3d_f = lg_mask.unsqueeze(-1).float()
            null_3d_f = (window_mask & (~core_mask) & (~lg_mask)).unsqueeze(-1).float()
            n_core = core_3d_f.sum().clamp_min(1.0)
            n_lg = lg_3d_f.sum().clamp_min(1.0)
            n_null = null_3d_f.sum().clamp_min(1.0)
            core_loss = ((V_pred - U_t).pow(2) * core_3d_f).sum() / (n_core * d_scale)
            lg_loss = ((V_pred - U_t).pow(2) * lg_3d_f).sum() / (n_lg * d_scale)
            null_loss = ((V_pred - U_t).pow(2) * null_3d_f).sum() / (n_null * d_scale)
            n_active = active_3d.sum().clamp_min(1.0)
            flow_loss = ((V_pred - U_t).pow(2) * active_3d).sum() / n_active
            core_sample = ((V_pred - U_t).pow(2) * core_3d_f).sum(dim=(1, 2)) / (core_3d_f.sum(dim=(1, 2)).clamp_min(1.0) * d_scale)
            lg_sample = ((V_pred - U_t).pow(2) * lg_3d_f).sum(dim=(1, 2)) / (lg_3d_f.sum(dim=(1, 2)).clamp_min(1.0) * d_scale)
            null_sample = ((V_pred - U_t).pow(2) * null_3d_f).sum(dim=(1, 2)) / (null_3d_f.sum(dim=(1, 2)).clamp_min(1.0) * d_scale)
            sample_loss = ((V_pred - U_t).pow(2) * active_3d).sum(dim=(1, 2)) / active_3d.sum(dim=(1, 2)).clamp_min(1.0)
            flow_loss_t0_05, flow_loss_t05_1 = _phase_reduce(sample_loss, t)
            core_loss_t0_05, core_loss_t05_1 = _phase_reduce(core_sample, t)
            lg_loss_t0_05, lg_loss_t05_1 = _phase_reduce(lg_sample, t)
            null_loss_t0_05, null_loss_t05_1 = _phase_reduce(null_sample, t)
            out = _zero_out(flow_loss.dtype)
            out["loss"] = flow_loss
            out["flow_loss"] = flow_loss
            out["flow_loss_t0_05"] = flow_loss_t0_05
            out["flow_loss_t05_1"] = flow_loss_t05_1
            out["core_loss"] = core_loss
            out["null_loss"] = null_loss
            out["lg_loss"] = lg_loss
            out["core_loss_t0_05"] = core_loss_t0_05
            out["core_loss_t05_1"] = core_loss_t05_1
            out["null_loss_t0_05"] = null_loss_t0_05
            out["null_loss_t05_1"] = null_loss_t05_1
            out["lg_loss_t0_05"] = lg_loss_t0_05
            out["lg_loss_t05_1"] = lg_loss_t05_1
            return out

        z0 = z0_fm.permute(1, 0, 2)  # [B, L, D]
        z1 = z1_fm.permute(1, 0, 2)  # [B, L, D]
        t = self._sample_t(B, device=device)  # [B]
        t_emb = self.time_embed(t)            # [B, T]
        t_bld = t.view(B, 1, 1)               # [B, 1, 1]

        if variant_norm == 1:
            if window_mask.sum() == 0:
                return _zero_out(z0.dtype)

            # Explicit endpoint construction:
            #   z0 = [z0(core), 0(LG), 0(null)]
            #   z1 = [z1(core), z1(LG), 0(null)]
            core_mask = (~z0_mask_bool) & (~z1_mask_bool) & window_mask
            lg_mask = product_lg_mask
            core_3d_bool = core_mask.unsqueeze(-1)
            lg_3d_bool = lg_mask.unsqueeze(-1)
            z0_eff = torch.zeros_like(z0)
            z1_eff = torch.zeros_like(z1)
            z0_eff = torch.where(core_3d_bool, z0, z0_eff)
            z1_eff = torch.where(core_3d_bool, z1, z1_eff)
            z1_eff = torch.where(lg_3d_bool, z1, z1_eff)
            X_t = (1.0 - t_bld) * z0_eff + t_bld * z1_eff
            U_t = z1_eff - z0_eff
            active_3d = window_mask.unsqueeze(-1).float()
            if self.fm_sigma > 0:
                X_t = X_t + self.fm_sigma * torch.randn_like(X_t) * active_3d
            V_pred = self.flow_v(
                z_t=X_t,
                t_emb=t_emb,
                padding_mask=null_mask,
                anchor_z=z0_eff,
                dir_id=dir_id_batch,
            )
            d_scale = float(V_pred.shape[-1])
            core_3d = core_mask.unsqueeze(-1).float()
            lg_3d = lg_mask.unsqueeze(-1).float()
            null_3d = (window_mask & (~core_mask) & (~lg_mask)).unsqueeze(-1).float()
            n_core = core_3d.sum().clamp_min(1.0)
            n_lg = lg_3d.sum().clamp_min(1.0)
            n_null = null_3d.sum().clamp_min(1.0)
            core_loss = ((V_pred - U_t).pow(2) * core_3d).sum() / (n_core * d_scale)
            lg_loss = ((V_pred - U_t).pow(2) * lg_3d).sum() / (n_lg * d_scale)
            null_loss = ((V_pred - U_t).pow(2) * null_3d).sum() / (n_null * d_scale)
            # Keep variant-1 optimization scale consistent with v2/v3:
            # optimize weighted, per-region normalised losses.
            flow_loss = w_core * core_loss + w_lg * lg_loss + w_null * null_loss
            core_sample = ((V_pred - U_t).pow(2) * core_3d).sum(dim=(1, 2)) / (core_3d.sum(dim=(1, 2)).clamp_min(1.0) * d_scale)
            lg_sample = ((V_pred - U_t).pow(2) * lg_3d).sum(dim=(1, 2)) / (lg_3d.sum(dim=(1, 2)).clamp_min(1.0) * d_scale)
            null_sample = ((V_pred - U_t).pow(2) * null_3d).sum(dim=(1, 2)) / (null_3d.sum(dim=(1, 2)).clamp_min(1.0) * d_scale)
            sample_loss = w_core * core_sample + w_lg * lg_sample + w_null * null_sample
            flow_loss_t0_05, flow_loss_t05_1 = _phase_reduce(sample_loss, t)
            core_loss_t0_05, core_loss_t05_1 = _phase_reduce(core_sample, t)
            lg_loss_t0_05, lg_loss_t05_1 = _phase_reduce(lg_sample, t)
            null_loss_t0_05, null_loss_t05_1 = _phase_reduce(null_sample, t)
        else:
            # Current BPF piecewise target construction (core + leaving-group regions).
            is_core = (~z0_mask_bool) & (~z1_mask_bool) & window_mask  # [B, L]
            is_lg = product_lg_mask                                     # [B, L]
            active_3d = window_mask.unsqueeze(-1).float()
            if active_3d.sum() <= 0:
                return _zero_out(z0.dtype)

            is_core_3d = is_core.unsqueeze(-1)
            is_lg_3d = is_lg.unsqueeze(-1)
            z0_bpf = z0.masked_fill(null_zero_lbd, 0.0)
            t_lt_half = (t < 0.5).view(B, 1, 1)

            X_core = torch.where(
                t_lt_half,
                (1.0 - 2.0 * t_bld) * z0_bpf + 2.0 * t_bld * z1,
                z1,
            )
            U_core = torch.where(
                t_lt_half,
                2.0 * (z1 - z0_bpf),
                torch.zeros_like(z1),
            )
            if lg_schedule_norm == "late_ramp":
                # Requested schedule: t<0.5 keep LG at 0; t>=0.5 ramp 0->z1.
                X_lg = torch.where(
                    t_lt_half,
                    torch.zeros_like(z1),
                    (2.0 * t_bld - 1.0) * z1,
                )
                U_lg = torch.where(
                    t_lt_half,
                    torch.zeros_like(z1),
                    2.0 * z1,
                )
            else:
                Z = torch.randn_like(z1)
                X_lg = torch.where(
                    t_lt_half,
                    2.0 * t_bld * Z,
                    (2.0 - 2.0 * t_bld) * Z + (2.0 * t_bld - 1.0) * z1,
                )
                U_lg = torch.where(
                    t_lt_half,
                    2.0 * Z,
                    2.0 * (z1 - Z),
                )

            X_t = torch.zeros_like(z0)
            U_t = torch.zeros_like(z0)
            X_t = torch.where(is_core_3d, X_core, X_t)
            U_t = torch.where(is_core_3d, U_core, U_t)
            X_t = torch.where(is_lg_3d, X_lg, X_t)
            U_t = torch.where(is_lg_3d, U_lg, U_t)
            # Keep pure null region exactly zero.
            X_t = X_t.masked_fill(pure_null_zero_lbd, 0.0)
            U_t = U_t.masked_fill(pure_null_zero_lbd, 0.0)

            if self.fm_sigma > 0:
                # Do not perturb pure null region; keep it fixed at 0.
                active_noise_3d = (is_core | is_lg).unsqueeze(-1).float()
                X_t = X_t + self.fm_sigma * torch.randn_like(X_t) * active_noise_3d

            anchor_flow = z0_bpf
            if variant_norm == 2:
                self._init_flow_sanity_split_head()
                V_pred = torch.zeros_like(X_t)
                t_lt_batch = t < 0.5
                if bool(t_lt_batch.any().item()):
                    V_pred[t_lt_batch] = self.flow_scale * self.flow_head(
                        z_t=X_t[t_lt_batch],
                        t_emb=t_emb[t_lt_batch],
                        padding_mask=null_mask[t_lt_batch],
                        anchor_z=anchor_flow[t_lt_batch],
                        dir_id=dir_id_batch[t_lt_batch],
                    )
                t_ge_batch = ~t_lt_batch
                if bool(t_ge_batch.any().item()):
                    V_pred[t_ge_batch] = self.flow_scale * self.flow_head_upper(
                        z_t=X_t[t_ge_batch],
                        t_emb=t_emb[t_ge_batch],
                        padding_mask=null_mask[t_ge_batch],
                        anchor_z=anchor_flow[t_ge_batch],
                        dir_id=dir_id_batch[t_ge_batch],
                    )
            else:
                V_pred = self.flow_v(
                    z_t=X_t,
                    t_emb=t_emb,
                    padding_mask=null_mask,
                    anchor_z=anchor_flow,
                    dir_id=dir_id_batch,
                )

            # Variant 2/3 stabilization:
            # - core term learns the piecewise transport
            # - null term softly enforces zero velocity on null slots
            # - divide by latent_dim so loss scale is comparable across D
            d_scale = float(V_pred.shape[-1])
            core_3d = is_core.unsqueeze(-1).float()
            lg_3d = product_lg_mask.unsqueeze(-1).float()
            null_3d = (window_mask & (~is_core) & (~product_lg_mask)).unsqueeze(-1).float()
            n_core = core_3d.sum().clamp_min(1.0)
            n_lg = lg_3d.sum().clamp_min(1.0)
            n_null = null_3d.sum().clamp_min(1.0)
            core_loss = ((V_pred - U_t).pow(2) * core_3d).sum() / (n_core * d_scale)
            lg_loss = ((V_pred - U_t).pow(2) * lg_3d).sum() / (n_lg * d_scale)
            null_loss = ((V_pred - U_t).pow(2) * null_3d).sum() / (n_null * d_scale)
            flow_loss = w_core * core_loss + w_lg * lg_loss + w_null * null_loss
            core_sample = ((V_pred - U_t).pow(2) * core_3d).sum(dim=(1, 2)) / (core_3d.sum(dim=(1, 2)).clamp_min(1.0) * d_scale)
            lg_sample = ((V_pred - U_t).pow(2) * lg_3d).sum(dim=(1, 2)) / (lg_3d.sum(dim=(1, 2)).clamp_min(1.0) * d_scale)
            null_sample = ((V_pred - U_t).pow(2) * null_3d).sum(dim=(1, 2)) / (null_3d.sum(dim=(1, 2)).clamp_min(1.0) * d_scale)
            sample_loss = w_core * core_sample + w_lg * lg_sample + w_null * null_sample
            flow_loss_t0_05, flow_loss_t05_1 = _phase_reduce(sample_loss, t)
            core_loss_t0_05, core_loss_t05_1 = _phase_reduce(core_sample, t)
            lg_loss_t0_05, lg_loss_t05_1 = _phase_reduce(lg_sample, t)
            null_loss_t0_05, null_loss_t05_1 = _phase_reduce(null_sample, t)

        out = _zero_out(flow_loss.dtype)
        out["loss"] = flow_loss
        out["flow_loss"] = flow_loss
        out["flow_loss_t0_05"] = flow_loss_t0_05
        out["flow_loss_t05_1"] = flow_loss_t05_1
        out["core_loss"] = core_loss
        out["null_loss"] = null_loss
        out["lg_loss"] = lg_loss
        out["core_loss_t0_05"] = core_loss_t0_05
        out["core_loss_t05_1"] = core_loss_t05_1
        out["null_loss_t0_05"] = null_loss_t0_05
        out["null_loss_t05_1"] = null_loss_t05_1
        out["lg_loss_t0_05"] = lg_loss_t0_05
        out["lg_loss_t05_1"] = lg_loss_t05_1
        return out

    # ──────────────────────────────────────────────────────────────────────────
    # BPF (Bidirectional Piecewise Flow) methods
    # ──────────────────────────────────────────────────────────────────────────

    def _bpf_flow_forward(
        self,
        z0_enc: torch.Tensor,              # [L,B,D] z₀=Product  (enc from tgt field)
        z1_enc: torch.Tensor,              # [L,B,D] z₁=Reactant (enc from src field)
        z0_mask: torch.Tensor,             # [B,L] True=padding (Product)
        z1_mask: Optional[torch.Tensor],   # [B,L] True=padding (Reactant)
        flow_mask_mode: str = "nplus20",
        dummy_slots: int = 20,
        direction: str = "retro",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """BPF piecewise velocity field training step.

        Encodes a straight path for core atoms (shared by Product and Reactant)
        and a V-shaped path (0 → Z → z₁) for leaving-group (LG) atoms that are
        absent in the Product (z₀) but present in the Reactant (z₁).

        Convention:
          z₀ = Product  (t=0)  ← enc from tgt field, first argument
          z₁ = Reactant (t=1)  ← enc from src field
          is_core : atoms in both Product AND Reactant
          is_lg   : atoms in Reactant but NOT in Product (leaving groups)

        Returns:
          (flow_loss, v_pred) where v_pred is [L,B,D].
        """
        _, B, _ = z0_enc.shape
        device = z0_enc.device
        dir_id_batch = self._build_dir_id_batch(direction, B, device)

        # Optionally detach encoder output from the flow gradient path.
        z0_fm = z0_enc.detach() if self.detach_encoder_for_flow else z0_enc
        z1_fm = z1_enc.detach() if self.detach_encoder_for_flow else z1_enc

        # ── Masks ─────────────────────────────────────────────────────────────
        z0_mask_bool = z0_mask.bool() if z0_mask.dtype != torch.bool else z0_mask
        if z1_mask is not None:
            z1_mask_bool = z1_mask.bool() if z1_mask.dtype != torch.bool else z1_mask
        else:
            z1_mask_bool = z0_mask_bool.clone()

        # null_mask: positions completely outside the active N+k window.
        null_mask = self._build_flow_padding_mask(
            z0_mask_bool, z1_mask_bool, mode=flow_mask_mode, dummy_slots=dummy_slots
        )  # [B, L]

        # core: atoms in both Product (z₀) AND Reactant (z₁), within active window.
        is_core = (~z0_mask_bool) & (~z1_mask_bool) & (~null_mask)   # [B, L]
        # lg  : atoms in Reactant (z₁) but NOT in Product (z₀) = leaving groups.
        is_lg  = z0_mask_bool & (~z1_mask_bool) & (~null_mask)       # [B, L]

        if (is_core | is_lg).sum() == 0:
            return torch.zeros([], device=device), torch.zeros_like(z0_enc)

        # Permute to [B, L, D] for broadcasting with [B, 1, 1] time tensors.
        z0 = z0_fm.permute(1, 0, 2)   # [B, L, D]
        z1 = z1_fm.permute(1, 0, 2)   # [B, L, D]

        # Product latent with LG positions zeroed (Product has no atoms there).
        is_lg_3d  = is_lg.unsqueeze(-1)   # [B, L, 1]
        z0_bpf = z0.masked_fill(is_lg_3d, 0.0)   # [B, L, D]

        # Random Gaussian midpoint variable.
        Z = torch.randn_like(z1)   # [B, L, D]

        # Sample time and build broadcasts.
        t     = self._sample_t(B, device)       # [B]
        t_emb = self.time_embed(t)              # [B, T]
        t_bld = t.view(B, 1, 1)                # [B, 1, 1]
        t_lt_half = (t < 0.5).view(B, 1, 1)   # [B, 1, 1]

        # ── Piecewise interpolation ───────────────────────────────────────────
        # Core Stage 1 (t<0.5): 2× speed drift z₀→z₁, reaches z₁ at t=0.5.
        # Core Stage 2 (t≥0.5): anchored at z₁ (zero velocity).
        X_core = torch.where(
            t_lt_half,
            (1.0 - 2.0 * t_bld) * z0_bpf + 2.0 * t_bld * z1,   # Stage 1: drift
            z1,                                                    # Stage 2: anchored
        )  # [B, L, D]
        U_core = torch.where(
            t_lt_half,
            2.0 * (z1 - z0_bpf),          # Stage 1: double-speed drift velocity
            torch.zeros_like(z1),          # Stage 2: zero velocity
        )  # [B, L, D]

        # LG: V-shaped  0 → Z → z₁  (piecewise linear).
        X_lg = torch.where(
            t_lt_half,
            2.0 * t_bld * Z,
            (2.0 - 2.0 * t_bld) * Z + (2.0 * t_bld - 1.0) * z1,
        )  # [B, L, D]
        U_lg = torch.where(
            t_lt_half,
            2.0 * Z,
            2.0 * (z1 - Z),
        )  # [B, L, D]

        # ── Assemble X_t and U_t (zero-init; fill core/LG) ───────────────────
        X_t = torch.zeros_like(z0)   # [B, L, D]
        U_t = torch.zeros_like(z0)   # [B, L, D]

        is_core_3d = is_core.unsqueeze(-1)   # [B, L, 1]
        X_t = torch.where(is_core_3d, X_core, X_t)
        U_t = torch.where(is_core_3d, U_core, U_t)
        X_t = torch.where(is_lg_3d,   X_lg,  X_t)
        U_t = torch.where(is_lg_3d,   U_lg,  U_t)

        # fm_sigma perturbation on active positions only.
        if self.fm_sigma > 0:
            active_3d = (is_core | is_lg).unsqueeze(-1).float()
            X_t = X_t + self.fm_sigma * torch.randn_like(X_t) * active_3d

        # ── Velocity prediction ───────────────────────────────────────────────
        V_pred = self.flow_v(
            z_t=X_t,
            t_emb=t_emb,
            padding_mask=null_mask,
            anchor_z=z0_bpf,
            dir_id=dir_id_batch,
        )  # [B, L, D]

        # Flow loss: only on active positions (core + LG); null positions excluded.
        active_3d = (is_core | is_lg).unsqueeze(-1).float()   # [B, L, 1]
        n_active  = active_3d.sum().clamp_min(1.0)
        flow_loss = ((V_pred - U_t).pow(2) * active_3d).sum() / n_active

        return flow_loss, V_pred.permute(1, 0, 2)   # loss, [L, B, D]

    def bpf_step(
        self,
        tensors: Dict[str, Any],
        current_epoch: int = 0,
        latent_ss_enabled: bool = True,
        latent_ss_warmup_epochs: int = 100,
        latent_ss_transition_epochs: int = 100,
        latent_ss_sample_level: bool = True,
        align_nfe: int = 3,
        align_ode_method: str = "heun",
        decoder_weight: float = 1.0,
        decoder_mask_mode: str = "raw_tgt",
    ) -> Dict[str, torch.Tensor]:
        """BPF in-batch-split training step with latent scheduled sampling.

        decoder_weight controls the two-phase training schedule:
          0.0 → flow-only phase: skip split, ODE, and decoder entirely.
          1.0 → full phase: flow_loss + decoder_losses (default).
        Use bpf_align_start_epoch in the training loop to switch between phases.

        In the raw (un-swapped) batch:
          src field = Reactant = z₁ (t=1)
          tgt field = Product  = z₀ (t=0)

        Each batch is split in half (no coin-flip):
          First  B//2 samples → Retro  (Product → Reactant); element_loss enabled.
          Second B//2 samples → Forward (Reactant → Product); element_loss disabled.
        Losses are combined weighted by actual half-batch sizes.

        Latent scheduled sampling (latent_ss):
          epoch ≤ warmup               : 100 % teacher forcing (GT latent)
          warmup < epoch ≤ warmup+trans: linearly ramp ODE usage from 0 → 1
          epoch > warmup + trans       : 100 % ODE-predicted latent

        Returns the same dict format as forward(), plus latent_ss diagnostics.
        """
        # ── 1. Encode ─────────────────────────────────────────────────────────
        src_enc, tgt_enc, src_mask, tgt_mask = self._encode_src_tgt_nodes(tensors)
        z1_enc, z1_mask = src_enc, src_mask   # Reactant (N+20 encoder mask)
        z0_enc, z0_mask = tgt_enc, tgt_mask   # Product  (raw padding mask)
        _, B, _ = z0_enc.shape
        device  = z0_enc.device

        # ── 2. BPF flow loss ──────────────────────────────────────────────────
        flow_loss, _ = self._bpf_flow_forward(
            z0_enc, z1_enc, z0_mask, z1_mask,
            flow_mask_mode=self.flow_train_mask_mode,
            dummy_slots=int(self.flow_train_dummy_slots),
        )

        # ── Flow-only shortcut (decoder_weight == 0) ──────────────────────────
        if decoder_weight <= 0.0:
            zeros = flow_loss.new_zeros(())
            return {
                "loss":                 self.flow_weight * flow_loss,
                "flow_loss":            flow_loss,
                "pred_loss":            zeros,
                "bond_loss":            zeros,
                "element_loss":         zeros,
                "aroma_loss":           zeros,
                "charge_loss":          zeros,
                "latent_ss_prob":       zeros,
                "latent_ss_pred_ratio": zeros,
            }

        # ── 3. Latent-SS schedule ─────────────────────────────────────────────
        warmup_ep    = max(0, int(latent_ss_warmup_epochs))
        transition_ep = max(1, int(latent_ss_transition_epochs))
        ep = max(1, int(current_epoch))
        if ep <= warmup_ep:
            ss_prob = 0.0
        elif ep <= warmup_ep + transition_ep:
            ss_prob = min(1.0, max(0.0, float(ep - warmup_ep) / float(transition_ep)))
        else:
            ss_prob = 1.0

        # ── 4. In-batch split ─────────────────────────────────────────────────
        # First  B//2 samples → Retro:   anchor=Product(z₀), target=Reactant(z₁), +element_loss.
        # Second B//2 samples → Forward: anchor=Reactant(z₁), target=Product(z₀),  no element_loss.
        B_retro = B // 2
        B_fwd   = B - B_retro
        dummy_slots = int(self.flow_train_dummy_slots)
        cfg        = self.decoder_cfg
        input_mode = (cfg.input_mode or "fuse").lower()
        decoder_mask_mode_norm = str(decoder_mask_mode or "raw_tgt").lower()
        loss_mask  = tensors.get("loss_mask")

        def _run_half(
            anchor_enc_h, target_enc_h,
            anchor_dec_mask_h, anchor_ode_raw_mask_h,
            anchor_bond_h, gt_bond_h, gt_aroma_h, gt_charge_h, gt_mask_h,
            gt_element_h, loss_mask_h,
            is_retro_h, t_ode_start_h, t_ode_end_h,
        ):
            """Run ODE + decode for one half-batch.

            Returns dict: pred_loss, bond_loss, aroma_loss, charge_loss,
                          element_loss, ss_pred_ratio.
            """
            b = anchor_enc_h.shape[1]   # [L, b, D]
            if b == 0:
                z = flow_loss.new_zeros(())
                return dict(pred_loss=z, bond_loss=z, aroma_loss=z,
                            charge_loss=z, element_loss=z, ss_pred_ratio=z)

            # Build ODE padding mask from raw (non-N+20) anchor mask.
            anchor_ode_bool = (
                anchor_ode_raw_mask_h.bool()
                if anchor_ode_raw_mask_h.dtype != torch.bool
                else anchor_ode_raw_mask_h
            )
            ode_padding_mask = self._build_nplusk_padding_mask(anchor_ode_bool, k=dummy_slots)
            gt_mask_bool_h = (
                gt_mask_h.bool() if gt_mask_h.dtype != torch.bool else gt_mask_h
            )
            # True null slots outside the N+20 window (padding in both anchor and target).
            outside_true_padding = ode_padding_mask & anchor_ode_bool & gt_mask_bool_h
            outside_true_padding_lbd = outside_true_padding.T.unsqueeze(-1)  # [L, b, 1]
            if decoder_mask_mode_norm in {"nplus20", "n+20"}:
                decoder_tgt_mask_h = ode_padding_mask
            elif decoder_mask_mode_norm in {"raw_tgt", "target_valid", "tgt"}:
                decoder_tgt_mask_h = gt_mask_bool_h
            else:
                raise ValueError(
                    f"Unknown decoder_mask_mode={decoder_mask_mode}. "
                    "Expected 'raw_tgt' or 'nplus20'."
                )

            if is_retro_h:
                # Zero LG slots so ODE starts from 0 at those positions (matches training).
                lg_slots     = anchor_ode_bool & (~ode_padding_mask)
                lg_slots_lbd = lg_slots.T.unsqueeze(-1)   # [L, b, 1]
                ode_start    = anchor_enc_h.masked_fill(lg_slots_lbd, 0.0)
            else:
                ode_start = anchor_enc_h   # Reactant fully known at t=1.
            # Explicitly zero true padding slots outside the rollout window.
            ode_start = ode_start.masked_fill(outside_true_padding_lbd, 0.0)

            # Latent scheduled sampling.
            z_target_h = target_enc_h   # [L, b, D]
            if latent_ss_enabled:
                if latent_ss_sample_level:
                    pred_mask_h = torch.rand(b, device=device) < ss_prob
                else:
                    use_pred = float(torch.rand((), device=device).item()) < ss_prob
                    pred_mask_h = torch.full((b,), use_pred, device=device, dtype=torch.bool)

                if pred_mask_h.any():
                    with torch.no_grad():
                        z0_sel_h       = ode_start[:, pred_mask_h, :]
                        ode_mask_sel_h = ode_padding_mask[pred_mask_h]
                        z_hat_sel_h    = self._integrate_ode_z1(
                            z0_sel_h, ode_mask_sel_h,
                            n_steps=max(1, int(align_nfe)),
                            method=align_ode_method,
                            t_start=t_ode_start_h,
                            t_end=t_ode_end_h,
                        )
                        # Keep outside-window true padding strictly zero after ODE rollout.
                        outside_true_padding_sel = outside_true_padding[pred_mask_h]
                        if outside_true_padding_sel.any():
                            z_hat_sel_h = z_hat_sel_h.masked_fill(
                                outside_true_padding_sel.T.unsqueeze(-1), 0.0
                            )
                    z_t_bld = z_target_h.permute(1, 0, 2).clone()   # [b, L, D]
                    z_t_bld[pred_mask_h] = z_hat_sel_h.permute(1, 0, 2)
                    z_target_h = z_t_bld.permute(1, 0, 2)           # [L, b, D]

                ss_ratio_h = pred_mask_h.float().mean()
            else:
                ss_ratio_h = torch.zeros((), device=device)

            # Keep true padding slots inert regardless of teacher/pred latent source.
            z_target_h = z_target_h.masked_fill(outside_true_padding_lbd, 0.0)

            # Build decoder input and decode.
            delta_h         = z_target_h - anchor_enc_h
            decoder_input_h = self._compose_decoder_input(
                anchor_enc_h, delta_h, z_target_h, input_mode
            )
            result_h = self.backbone.M_decoder(
                decoder_input_h,
                anchor_bond_h,
                anchor_dec_mask_h,
                latent=None,
                tgt_bond=gt_bond_h,
                tgt_aroma=gt_aroma_h,
                tgt_charge=gt_charge_h,
                tgt_mask=decoder_tgt_mask_h,
                loss_mask=loss_mask_h,
                tgt_element=gt_element_h,
            )

            bond_h   = result_h["bond_loss"].mean()
            aroma_h  = result_h["aroma_loss"].mean()
            charge_h = result_h["charge_loss"].mean()
            pred_h   = bond_h + aroma_h + charge_h

            if is_retro_h and gt_element_h is not None and "element_loss" in result_h:
                elem_h = result_h["element_loss"].mean()
            else:
                elem_h = flow_loss.new_zeros(())

            return dict(pred_loss=pred_h, bond_loss=bond_h, aroma_loss=aroma_h,
                        charge_loss=charge_h, element_loss=elem_h, ss_pred_ratio=ss_ratio_h)

        # ── 5. Run retro half ─────────────────────────────────────────────────
        src_elem = tensors.get("src_element")
        retro = _run_half(
            anchor_enc_h=z0_enc[:, :B_retro, :],
            target_enc_h=z1_enc[:, :B_retro, :],
            anchor_dec_mask_h=tgt_mask[:B_retro],
            anchor_ode_raw_mask_h=tgt_mask[:B_retro],
            anchor_bond_h=tensors["tgt_bond"][:B_retro],
            gt_bond_h=tensors["src_bond"][:B_retro],
            gt_aroma_h=tensors["src_aroma"][:B_retro],
            gt_charge_h=tensors["src_charge"][:B_retro],
            gt_mask_h=tensors["src_mask"][:B_retro],
            gt_element_h=(src_elem[:B_retro] if src_elem is not None else None),
            loss_mask_h=(loss_mask[:B_retro] if loss_mask is not None else None),
            is_retro_h=True,
            t_ode_start_h=0.0, t_ode_end_h=1.0,
        )

        # ── 6. Run forward half ───────────────────────────────────────────────
        fwd = _run_half(
            anchor_enc_h=z1_enc[:, B_retro:, :],
            target_enc_h=z0_enc[:, B_retro:, :],
            anchor_dec_mask_h=tensors["src_mask"][B_retro:].to(device),
            # Must use raw Reactant mask, NOT the N+20 encoder mask (avoids N+40).
            anchor_ode_raw_mask_h=tensors["src_mask"][B_retro:].to(device),
            anchor_bond_h=tensors["src_bond"][B_retro:],
            gt_bond_h=tensors["tgt_bond"][B_retro:],
            gt_aroma_h=tensors["tgt_aroma"][B_retro:],
            gt_charge_h=tensors["tgt_charge"][B_retro:],
            gt_mask_h=tensors["tgt_mask"][B_retro:],
            gt_element_h=None,   # forward: no element loss
            loss_mask_h=(loss_mask[B_retro:] if loss_mask is not None else None),
            is_retro_h=False,
            t_ode_start_h=1.0, t_ode_end_h=0.0,
        )

        # ── 7. Combine losses (weighted by actual half-batch sizes) ───────────
        w_retro = B_retro / B
        w_fwd   = B_fwd   / B

        pred_loss    = w_retro * retro["pred_loss"]    + w_fwd * fwd["pred_loss"]
        bond_loss    = w_retro * retro["bond_loss"]    + w_fwd * fwd["bond_loss"]
        aroma_loss   = w_retro * retro["aroma_loss"]   + w_fwd * fwd["aroma_loss"]
        charge_loss  = w_retro * retro["charge_loss"]  + w_fwd * fwd["charge_loss"]
        element_loss = w_retro * retro["element_loss"]   # forward has no element loss
        ss_pred_ratio = (
            w_retro * retro["ss_pred_ratio"] + w_fwd * fwd["ss_pred_ratio"]
        ).to(device=device, dtype=flow_loss.dtype)

        total_loss = self.flow_weight * flow_loss + pred_loss + element_loss

        return {
            "loss":                total_loss,
            "flow_loss":           flow_loss,
            "pred_loss":           pred_loss,
            "bond_loss":           bond_loss,
            "element_loss":        element_loss,
            "aroma_loss":          aroma_loss,
            "charge_loss":         charge_loss,
            "latent_ss_prob":      torch.tensor(ss_prob, device=device, dtype=flow_loss.dtype),
            "latent_ss_pred_ratio": ss_pred_ratio,
            "retro_loss": w_retro * retro["pred_loss"] ,
            "forward_loss": w_fwd * fwd["pred_loss"],
        }

    @torch.no_grad()
    def bpf_sample_structures(
        self,
        tensors: Dict[str, Any],
        task: str = "retro",           # "retro" | "forward"
        sigma: float = 1.0,            # midpoint diversity scaling
        tau: float = 1.0,              # decode temperature (overrides temperature when ≠ 1.0)
        temperature: float = 1.0,      # backward-compat alias for tau
        nfe: int = 20,
        ode_method: str = "heun",
        atol: float = 1e-4,
        rtol: float = 1e-4,
        options: Optional[Dict] = None,
        blind_ode: bool = False,
        train_consistent: bool = False,
    ) -> Dict:
        """Two-phase BPF ODE sampling.

        Phase 1: integrate the flow from the starting graph to t_mid (=0.5).
        Phase 2: continue from t_mid to the endpoint.

        For retro  (Product → Reactant): t_start=0.0, t_mid=0.5, t_end=1.0.
        For forward (Reactant → Product): t_start=1.0, t_mid=0.5, t_end=0.0.

        sigma ≠ 1.0 scales LG positions at the midpoint around the batch mean,
        introducing diversity in the generated leaving-group placement.
        """
        task = str(task).lower()
        if task not in ("retro", "forward"):
            raise ValueError(f"task must be 'retro' or 'forward', got {task}")

        decode_temperature = temperature if tau == 1.0 else tau
        force_nplus20      = bool(train_consistent)
        _ = blind_ode   # BPF always uses N+20 window; blind_ode kept for API compat

        if task == "retro":
            init_which          = "tgt"    # start from Product
            t_start_1, t_mid, t_end = 0.0, 0.5, 1.0
            decode_src_bond_key = "tgt_bond"
            decode_src_elem_key = "tgt_element"
        else:
            init_which          = "src"    # start from Reactant
            t_start_1, t_mid, t_end = 1.0, 0.5, 0.0
            decode_src_bond_key = "src_bond"
            decode_src_elem_key = "src_element"

        # ── Encode start graph ────────────────────────────────────────────────
        enc_mask_override  = "nplus20" if force_nplus20 else None
        enc_dummy_override = int(self.flow_train_dummy_slots) if force_nplus20 else None
        start_enc, start_mask = self._encode_graph(
            tensors,
            which=init_which,
            mask_mode_override=enc_mask_override,
            dummy_slots_override=enc_dummy_override,
        )
        start_mask_bool = start_mask.bool()
        dir_id_batch = self._build_dir_id_batch(task, start_enc.shape[1], start_enc.device)

        # ── Build ODE and decoder padding mask (N+20 of start) ────────────────
        # Must use the RAW molecule mask (not the encoder-expanded N+20 mask) to
        # avoid double-expansion: N+20 of (N+20) = N+40.
        # For retro  (init_which="tgt"): _encode_graph returns raw tgt_mask → OK as-is.
        # For forward (init_which="src"): _encode_graph returns N+20 src_mask →
        #   must fall back to the raw tensors["src_mask"] for correct window size.
        dummy_slots = int(self.flow_train_dummy_slots)
        if task == "retro":
            raw_start_mask_bool = start_mask_bool          # raw Product mask ✓
        else:
            _raw = tensors.get("src_mask", start_mask)
            raw_start_mask_bool = (
                _raw.to(start_enc.device).bool()
                if _raw.dtype != torch.bool
                else _raw.to(start_enc.device)
            )
        ode_padding_mask = self._build_nplusk_padding_mask(raw_start_mask_bool, k=dummy_slots)
        decoder_padding_mask = ode_padding_mask

        # ── Identify LG slots and initialise start state ──────────────────────
        # LG slots: padding in the start graph but within the N+20 active window.
        lg_slots = start_mask_bool & (~ode_padding_mask)   # [B, L]
        lg_slots_lbd = lg_slots.T.unsqueeze(-1)            # [L, B, 1]

        if task == "retro":
            # Zero-out LG positions: Product has no atoms there; the ODE transports
            # them from 0 (t=0) through noise Z (t=0.5) to z₁ (t=1).
            start_enc_init = start_enc.masked_fill(lg_slots_lbd, 0.0)
        else:
            start_enc_init = start_enc   # Reactant is fully known at t=1.

        # ── Phase 1: t_start_1 → t_mid ───────────────────────────────────────
        X_mid = self._integrate_ode_z1(
            start_enc_init,
            ode_padding_mask,
            n_steps=max(1, nfe // 2),
            method=ode_method,
            atol=atol,
            rtol=rtol,
            options=options,
            t_start=t_start_1,
            t_end=t_mid,
            dir_id=dir_id_batch,
        )

        # ── Sigma scaling of LG midpoint (introduces diversity) ───────────────
        if sigma != 1.0 and lg_slots.any():
            # Scale deviations of LG positions around the batch mean.
            batch_mean = X_mid.mean(dim=1, keepdim=True)   # [L, 1, D]
            X_mid_scaled = batch_mean + sigma * (X_mid - batch_mean)
            X_mid = torch.where(lg_slots_lbd, X_mid_scaled, X_mid)

        # ── Phase 2: t_mid → t_end ───────────────────────────────────────────
        X_pred = self._integrate_ode_z1(
            X_mid,
            ode_padding_mask,
            n_steps=max(1, nfe - nfe // 2),
            method=ode_method,
            atol=atol,
            rtol=rtol,
            options=options,
            t_start=t_mid,
            t_end=t_end,
            dir_id=dir_id_batch,
        )

        # ── Build decoder input ───────────────────────────────────────────────
        cfg = self.decoder_cfg
        input_mode   = (cfg.input_mode or "fuse").lower()
        delta_pred   = X_pred - start_enc
        z_decode     = self._compose_decoder_input(start_enc, delta_pred, X_pred, input_mode)
        z_decode     = self._inject_decoder_direction(z_decode, dir_id_batch)

        decode_src_bond    = tensors.get(decode_src_bond_key)
        decode_src_element = tensors.get(decode_src_elem_key)

        sample_out = self.backbone.M_decoder.sample(
            src_embedding=z_decode,
            src_bond=decode_src_bond,
            padding_mask=decoder_padding_mask,
            temperature=decode_temperature,
        )

        # ── Element locking: keep known atoms from the start graph ────────────
        if decode_src_element is not None and "element" in sample_out:
            src_element  = decode_src_element.to(sample_out["element"].device).long()
            pred_element = sample_out["element"].long()
            keep_src_mask = src_element > 0
            locked_element = torch.where(keep_src_mask, src_element, pred_element)
            sample_out["element_raw"] = pred_element
            sample_out["element"]     = locked_element
            if "pred_element" in sample_out:
                sample_out["pred_element_raw"] = sample_out["pred_element"]
                sample_out["pred_element"]     = locked_element

        # Forward inference policy: no new atoms on source-padding slots.
        forward_no_growth_mask = None
        if task == "forward" and "element" in sample_out:
            forward_no_growth_mask = raw_start_mask_bool.to(sample_out["element"].device).bool()

        # ── Export mask: null/padding (+ forward no-growth slots) ─────────────
        if "element" in sample_out:
            export_pad = None
            if decoder_padding_mask is not None:
                export_pad = decoder_padding_mask.to(sample_out["element"].device).bool()
            if forward_no_growth_mask is not None:
                export_pad = (
                    forward_no_growth_mask
                    if export_pad is None
                    else (export_pad | forward_no_growth_mask)
                )
            if export_pad is not None:
                sample_out["element"] = sample_out["element"].masked_fill(export_pad, 0)
                if "pred_element" in sample_out:
                    sample_out["pred_element"] = sample_out["pred_element"].masked_fill(export_pad, 0)
                sample_out["export_padding_mask"] = export_pad

        return sample_out

    # ──────────────────────────────────────────────────────────────────────────
    # Graph-level pooling
    # ──────────────────────────────────────────────────────────────────────────

    def _pool_graph(
        self,
        encoder_output: torch.Tensor,  # [L, B, D]
        mask: torch.Tensor,            # [B, L] True=padding
    ) -> torch.Tensor:
        """Masked mean pooling over valid nodes → graph-level embedding [B, D]."""
        x = encoder_output.permute(1, 0, 2)         # [B, L, D]
        valid = (~mask).unsqueeze(-1).float()        # [B, L, 1]
        x = x * valid
        denom = valid.sum(dim=1).clamp_min(1.0)     # [B, 1]
        return x.sum(dim=1) / denom                  # [B, D]
