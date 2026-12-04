from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn

try:
    from torchdiffeq import odeint as _default_odeint
except ImportError:  # pragma: no cover - optional dependency
    _default_odeint = None


class Bidirectional_FlowB(nn.Module):
    """Bidirectional Flow Matching module for LG generation/annihilation.

    Notes:
    - This module assumes all flow masks are already aligned to the full latent
      length (typically N+20 in your pipeline).
    - Element-loss masking ([N, N+20]) is intentionally left to the caller.
    """

    def __init__(
        self,
        net: nn.Module,
        *,
        ode_solver: Optional[Callable] = None,
        ode_method: str = "dopri5",
        ode_rtol: float = 1e-5,
        ode_atol: float = 1e-5,
        annihilation_threshold: float = 0.05,
        forward_time_reverse: bool = True,
    ) -> None:
        super().__init__()
        self.net = net
        self.ode_solver = ode_solver if ode_solver is not None else _default_odeint
        self.ode_method = ode_method
        self.ode_rtol = float(ode_rtol)
        self.ode_atol = float(ode_atol)
        self.annihilation_threshold = float(annihilation_threshold)
        self.forward_time_reverse = bool(forward_time_reverse)

    def forward(
        self,
        z0: torch.Tensor,
        z1: torch.Tensor,
        mask_lg: torch.Tensor,
        direction_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.forward_train(
            z0=z0,
            z1=z1,
            mask_lg=mask_lg,
            direction_override=direction_override,
        )

    def forward_train(
        self,
        z0: torch.Tensor,
        z1: torch.Tensor,
        mask_lg: torch.Tensor,
        direction_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Bidirectional training objective on LG subspace only."""
        self._validate_inputs(z0=z0, z1=z1, mask_lg=mask_lg)

        batch_size = z0.shape[0]
        lg_mask = mask_lg.bool()
        lg_mask_3d = lg_mask.unsqueeze(-1)
        lg_mask_f = lg_mask_3d.to(dtype=z0.dtype)

        # +1: retro (0 -> z1_lg), -1: forward (z1_lg -> 0)
        if direction_override is None:
            is_retro = torch.rand(batch_size, device=z0.device) < 0.5
            direction = torch.where(
                is_retro,
                torch.ones(batch_size, device=z0.device, dtype=torch.long),
                -torch.ones(batch_size, device=z0.device, dtype=torch.long),
            )
        else:
            direction = direction_override.to(device=z0.device)
            if direction.ndim == 2 and direction.shape[-1] == 1:
                direction = direction.squeeze(-1)
            if direction.ndim != 1 or direction.shape[0] != batch_size:
                raise ValueError(
                    "`direction_override` must be [B] or [B,1], "
                    f"got {tuple(direction.shape)} for batch size {batch_size}"
                )
            direction = direction.long()
            valid = (direction == 1) | (direction == -1)
            if not bool(valid.all().item()):
                raise ValueError("`direction_override` values must be +1 or -1.")
            is_retro = direction > 0
        is_retro_3d = is_retro.view(batch_size, 1, 1)

        z1_lg = z1 * lg_mask_f
        context = torch.where(is_retro_3d, z0, z1)

        if self.forward_time_reverse:
            # Unified field for both directions:
            #   x(t) = t * g, v*(t)=+g,  g=z1_lg.
            # Retro integrates t:0->1 (0->g); Forward integrates t:1->0 (g->0).
            t_base = torch.rand(batch_size, 1, 1, device=z0.device, dtype=z0.dtype)
            t_forward = 1.0 - t_base
            t = torch.where(is_retro_3d, t_base, t_forward)
            x_t = t * z1_lg
            u_target = z1_lg
        else:
            # Legacy behavior (forward uses 0->1 with start=g, end=0).
            zeros = torch.zeros_like(z1_lg)
            start_state = torch.where(is_retro_3d, zeros, z1_lg)
            end_state = torch.where(is_retro_3d, z1_lg, zeros)
            t = torch.rand(batch_size, 1, 1, device=z0.device, dtype=z0.dtype)
            x_t = (1.0 - t) * start_state + t * end_state
            u_target = end_state - start_state

        pred_v = self.net(x_t, t, context, direction)
        pred_v = pred_v * lg_mask_f

        return self._masked_mse(pred=pred_v, target=u_target, mask_3d=lg_mask_3d)

    @torch.no_grad()
    def evaluate_bidirectional(
        self,
        z0: torch.Tensor,
        z1: torch.Tensor,
        mask_lg: torch.Tensor,
        *,
        steps: int = 50,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run retro and forward ODE evaluation, then stitch hybrid latents.

        Returns:
            hybrid_z1: Product core + generated Reactant LG (retro path)
            hybrid_z0: Reactant core + annihilated Product LG (forward path)
        """
        self._validate_inputs(z0=z0, z1=z1, mask_lg=mask_lg)
        if self.ode_solver is None:
            raise ImportError(
                "torchdiffeq is not installed and no custom ode_solver was provided."
            )
        if steps < 2:
            raise ValueError(f"`steps` must be >= 2, got {steps}")

        batch_size = z0.shape[0]
        lg_mask = mask_lg.bool()
        lg_mask_3d = lg_mask.unsqueeze(-1)
        lg_mask_f = lg_mask_3d.to(dtype=z0.dtype)
        non_lg_mask_f = (~lg_mask_3d).to(dtype=z0.dtype)

        t_span_retro = torch.linspace(0.0, 1.0, steps=steps, device=z0.device, dtype=z0.dtype)
        if self.forward_time_reverse:
            t_span_forward = torch.linspace(1.0, 0.0, steps=steps, device=z0.device, dtype=z0.dtype)
        else:
            t_span_forward = torch.linspace(0.0, 1.0, steps=steps, device=z0.device, dtype=z0.dtype)

        # Sub-task A: Retro (LG generation): 0 -> z1_lg with context z0, direction +1
        x0_retro = torch.zeros_like(z0)
        retro_traj = self._integrate(
            x0=x0_retro,
            t_span=t_span_retro,
            context=z0,
            direction=1,
            lg_mask_3d=lg_mask_3d,
            batch_size=batch_size,
        )
        z1_lg_pred = retro_traj[-1] * lg_mask_f
        hybrid_z1 = z0 * non_lg_mask_f + z1_lg_pred * lg_mask_f

        # Sub-task B: Forward (LG annihilation): z1_lg -> 0 with context z1, direction -1
        x0_forward = z1 * lg_mask_f
        forward_traj = self._integrate(
            x0=x0_forward,
            t_span=t_span_forward,
            context=z1,
            direction=-1,
            lg_mask_3d=lg_mask_3d,
            batch_size=batch_size,
        )
        z0_lg_pred = forward_traj[-1] * lg_mask_f
        l2_norm = torch.linalg.vector_norm(z0_lg_pred, ord=2, dim=-1)
        annihilate_mask = (l2_norm < self.annihilation_threshold) & lg_mask
        z0_lg_pred = z0_lg_pred.masked_fill(annihilate_mask.unsqueeze(-1), 0.0)
        hybrid_z0 = z1 * non_lg_mask_f + z0_lg_pred * lg_mask_f

        return hybrid_z1, hybrid_z0

    def _integrate(
        self,
        x0: torch.Tensor,
        t_span: torch.Tensor,
        context: torch.Tensor,
        direction: int,
        lg_mask_3d: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        lg_mask_f = lg_mask_3d.to(dtype=x0.dtype)
        direction_batch = torch.full(
            (batch_size,),
            fill_value=direction,
            device=x0.device,
            dtype=torch.long,
        )

        def ode_func(t_scalar: torch.Tensor, x_t: torch.Tensor) -> torch.Tensor:
            t_input = t_scalar.reshape(1, 1, 1).to(device=x_t.device, dtype=x_t.dtype)
            t_input = t_input.expand(batch_size, 1, 1)
            v_t = self.net(x_t, t_input, context, direction_batch)
            return v_t * lg_mask_f

        return self.ode_solver(
            ode_func,
            x0,
            t_span,
            method=self.ode_method,
            rtol=self.ode_rtol,
            atol=self.ode_atol,
        )

    @staticmethod
    def _masked_mse(
        pred: torch.Tensor,
        target: torch.Tensor,
        mask_3d: torch.Tensor,
    ) -> torch.Tensor:
        mask_f = mask_3d.to(dtype=pred.dtype)
        err2 = (pred - target).pow(2) * mask_f
        denom = (mask_f.sum() * pred.shape[-1]).clamp_min(1.0)
        return err2.sum() / denom

    @staticmethod
    def _validate_inputs(
        z0: torch.Tensor,
        z1: torch.Tensor,
        mask_lg: torch.Tensor,
    ) -> None:
        if z0.ndim != 3 or z1.ndim != 3:
            raise ValueError(f"`z0`/`z1` must be [B,L,D], got {z0.shape} and {z1.shape}")
        if z0.shape != z1.shape:
            raise ValueError(f"`z0` and `z1` must share shape, got {z0.shape} vs {z1.shape}")
        if mask_lg.ndim != 2:
            raise ValueError(f"`mask_lg` must be [B,L], got {mask_lg.shape}")
        if mask_lg.shape[0] != z0.shape[0] or mask_lg.shape[1] != z0.shape[1]:
            raise ValueError(
                "mask_lg shape must align with latent length (use full N+20 mask). "
                f"Got mask {mask_lg.shape} vs latent {z0.shape[:2]}"
            )
