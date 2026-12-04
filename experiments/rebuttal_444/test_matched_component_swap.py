from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.rebuttal_444.matched_component_swap import (
    _bond_transition_fingerprint,
    build_matched_derangement,
)


def _frame() -> pd.DataFrame:
    size = 12
    return pd.DataFrame(
        {
            "reaction_class": np.repeat([1, 2], size // 2),
            "anchor_atom_count": np.tile([10, 10, 11], 4),
            "target_active_count": np.tile([11, 11, 12], 4),
            "decoder_active_count": np.tile([18, 18, 19], 4),
            "parallel_norm": np.linspace(0.1, 0.2, size),
            "residual_norm": np.linspace(0.2, 0.3, size),
            "parallel_distance_percentile": np.linspace(0.8, 0.9, size),
            "residual_distance_percentile": np.linspace(0.4, 0.6, size),
            "parallel_maximum_cosine": np.linspace(0.1, 0.2, size),
            "residual_maximum_cosine": np.linspace(0.2, 0.3, size),
        }
    )


def test_derangement_is_class_preserving_bijection_without_fixed_points() -> None:
    frame = _frame()
    permutation = build_matched_derangement(
        frame,
        component="residual",
        seed=9,
        jitter_scale=0.05,
    )
    assert np.unique(permutation).size == frame.shape[0]
    assert not np.any(permutation == np.arange(frame.shape[0]))
    np.testing.assert_array_equal(
        frame["reaction_class"].to_numpy(),
        frame["reaction_class"].to_numpy()[permutation],
    )


def test_bond_transition_fingerprint_is_permutation_invariant() -> None:
    src = np.zeros((4, 4), dtype=np.int64)
    tgt = src.copy()
    tgt[0, 1] = tgt[1, 0] = 1
    tgt[2, 3] = tgt[3, 2] = 2
    permutation = np.asarray([2, 0, 3, 1])
    first = _bond_transition_fingerprint(src, tgt)
    second = _bond_transition_fingerprint(
        src[np.ix_(permutation, permutation)],
        tgt[np.ix_(permutation, permutation)],
    )
    np.testing.assert_array_equal(first, second)
