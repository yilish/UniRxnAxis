from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.rebuttal_444.followup_three_controls import (  # noqa: E402
    _effective_updates,
    _validate_training_match,
)
from experiments.rebuttal_444.analyze_followup_three_controls import (  # noqa: E402
    _mcnemar,
    _shortcut_classification,
)


def _training(regime: str) -> dict:
    common = {
        "source_checkpoint_sha256": "source",
        "optimizer": "AdamW",
        "learning_rate": 1e-4,
        "weight_decay": 1e-4,
        "batch_size": 64,
        "amp": "bf16",
        "grad_clip_norm": 1.0,
        "scheduler": "constant",
        "max_epochs": 5,
        "completed_epochs": 5,
        "seed": 43,
        "train_samples": 40008,
        "validation_samples": 5001,
        "optimizer_updates": 3125,
        "trainable_parameter_names": ["decoder.weight"],
        "decoder_initialization_sha256": "decoder-init",
        "frozen_initialization_sha256": "frozen-init",
        "batch_order_epoch_1_sha256": "batch-order",
        "frozen_parameter_verification": {
            "upstream_latents_bitwise_unchanged": True,
            "upstream_latent_hashes_before": {"s0": "same"},
        },
    }
    if regime == "B":
        common.update(
            {
                "interfaces": ["z_target", "S1"],
                "z_target_training_exposure": True,
            }
        )
    else:
        common.update(
            {
                "interfaces": ["S1", "S1"],
                "z_target_training_exposure": False,
            }
        )
    return common


def test_matched_decoder_c_checks_all_mechanical_controls() -> None:
    b_training = _training("B")
    c_training = _training("C")
    result = _validate_training_match(
        seed=43,
        b_training=b_training,
        c_training=c_training,
    )
    assert result["optimizer_updates"] == 3125
    assert result["initialization_hash_compared"] is True
    assert result["batch_order_hash_compared"] is True

    contaminated = copy.deepcopy(c_training)
    contaminated["interfaces"] = ["S1", "z_target"]
    contaminated["z_target_training_exposure"] = True
    with pytest.raises(RuntimeError, match="wrong interfaces"):
        _validate_training_match(
            seed=43,
            b_training=b_training,
            c_training=contaminated,
        )

    wrong_updates = copy.deepcopy(c_training)
    wrong_updates["optimizer_updates"] -= 1
    with pytest.raises(RuntimeError, match="update mismatch"):
        _validate_training_match(
            seed=43,
            b_training=b_training,
            c_training=wrong_updates,
        )


def test_effective_updates_supports_legacy_seed_42_summary() -> None:
    legacy = {
        "train_samples": 40008,
        "batch_size": 64,
        "completed_epochs": 5,
    }
    assert _effective_updates(legacy) == 3125


def test_shortcut_classification_uses_prespecified_thresholds() -> None:
    assert _shortcut_classification(
        dual_mean=0.051,
        dual_lower95=0.010,
        dual_upper95=0.090,
        c_s0_lift=0.01,
        c_s0_lift_lower95=-0.01,
    ) == "dual-interface-specific shortcut"
    assert _shortcut_classification(
        dual_mean=0.020,
        dual_lower95=-0.005,
        dual_upper95=0.040,
        c_s0_lift=0.06,
        c_s0_lift_lower95=0.03,
    ) == "generic continued-training effect"
    assert _shortcut_classification(
        dual_mean=0.05,
        dual_lower95=0.01,
        dual_upper95=0.08,
        c_s0_lift=0.01,
        c_s0_lift_lower95=-0.01,
    ) == "mixed/inconclusive"


def test_exact_mcnemar_tracks_both_discordant_directions() -> None:
    left = np.asarray([1, 1, 1, 0, 0, 1], dtype=np.int8)
    right = np.asarray([0, 0, 1, 1, 0, 0], dtype=np.int8)
    result = _mcnemar(left, right)
    assert result["discordant_left_only"] == 3
    assert result["discordant_right_only"] == 1
    assert result["discordant_total"] == 4
    assert result["mcnemar_exact_two_sided_p"] == pytest.approx(0.625)
