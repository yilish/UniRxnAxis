from __future__ import annotations

import numpy as np
import torch

from experiments.rebuttal_444.latent_interface_procrustes import (
    apply_interface_map,
    fit_procrustes_from_moments,
)


def _moments(x: np.ndarray, y: np.ndarray) -> dict[str, object]:
    return {
        "count": x.shape[0],
        "sum_x": x.sum(axis=0),
        "sum_y": y.sum(axis=0),
        "sum_xx": x.T @ x,
        "sum_yy": y.T @ y,
        "sum_xy": x.T @ y,
    }


def test_procrustes_recovers_shared_orthogonal_affine_map() -> None:
    rng = np.random.default_rng(19)
    x = rng.normal(size=(2000, 8))
    q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    bias = rng.normal(size=8)
    y = x @ q + bias
    fitted = fit_procrustes_from_moments(**_moments(x, y))
    np.testing.assert_allclose(fitted["rotation"], q, atol=1e-10)
    np.testing.assert_allclose(fitted["bias"], bias, atol=1e-10)
    assert fitted["mapped_mse"] < 1e-10


def test_interface_map_preserves_inactive_slots_exactly() -> None:
    z = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8)
    mask = torch.tensor([[[1.0], [0.0], [1.0]]])
    rotation = torch.eye(8)
    bias = torch.ones(8)
    mapped = apply_interface_map(z, mask, rotation, bias)
    torch.testing.assert_close(mapped[:, 0], z[:, 0] + 1.0)
    torch.testing.assert_close(mapped[:, 1], z[:, 1])
    torch.testing.assert_close(mapped[:, 2], z[:, 2] + 1.0)
