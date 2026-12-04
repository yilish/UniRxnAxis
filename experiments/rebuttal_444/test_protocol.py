from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.rebuttal_444.protocol import (
    C_GRID,
    EPSILON,
    LOCKED_STATUS,
    assert_checkpoint_sha256_is_locked,
    assert_retro_decoder_inputs_are_product_side,
    assert_test_evaluation_is_locked,
    assert_paired_alignment,
    axis_endpoint,
    baseline_parity_gate,
    bootstrap_mean_matrix,
    canonical_decomposition,
    decoder_training_interfaces,
    endpoint_states,
    equal_interface_loss,
    select_decoder_checkpoint,
    select_lambda_star,
    tensor_sha256,
)
from experiments.rebuttal_444.run import _assert_alias_rows


def _fixture() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(42)
    s0 = torch.randn(4, 6, 8, generator=generator, dtype=torch.float64)
    s1 = s0 + torch.randn(4, 6, 8, generator=generator, dtype=torch.float64)
    z_target = s0 + torch.randn(4, 6, 8, generator=generator, dtype=torch.float64)
    mask = torch.tensor(
        [
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 0],
        ],
        dtype=torch.bool,
    )
    return s0, s1, z_target, mask


def test_canonical_decomposition_reconstructs_and_is_orthogonal() -> None:
    s0, s1, z_target, mask = _fixture()
    result = canonical_decomposition(s0, s1, z_target, mask)
    reconstructed = result.delta_parallel + result.delta_perp
    torch.testing.assert_close(reconstructed, s1 - s0, rtol=0.0, atol=1e-12)
    assert float(result.reconstruction_error.max()) <= 1e-12
    scale = (result.parallel_norm * result.perp_norm).clamp_min(1.0)
    assert bool(torch.all(result.orthogonality_error <= 1e-5 * scale))


def test_rho_uses_token_level_masked_inner_product() -> None:
    s0, s1, z_target, mask = _fixture()
    result = canonical_decomposition(s0, s1, z_target, mask)
    active = mask.unsqueeze(-1).to(dtype=s0.dtype)
    delta = (s1 - s0) * active
    target_axis = (z_target - s0) * active
    expected = (delta * target_axis).sum(dim=(1, 2)) / (
        target_axis.square().sum(dim=(1, 2)) + EPSILON
    )
    torch.testing.assert_close(result.rho, expected, rtol=0.0, atol=1e-12)


def test_inactive_slots_follow_existing_decoder_convention() -> None:
    s0, s1, z_target, mask = _fixture()
    result = canonical_decomposition(s0, s1, z_target, mask)
    inactive = (~mask).unsqueeze(-1).expand_as(s0)
    assert torch.count_nonzero(result.delta_parallel[inactive]) == 0
    torch.testing.assert_close(
        result.delta_perp[inactive],
        (s1 - s0)[inactive],
        rtol=0.0,
        atol=0.0,
    )


def test_zero_target_axis_is_finite() -> None:
    s0, s1, _, mask = _fixture()
    result = canonical_decomposition(s0, s1, s0.clone(), mask)
    assert torch.isfinite(result.rho).all()
    assert torch.count_nonzero(result.rho) == 0


def test_endpoint_states_match_locked_definitions() -> None:
    s0, s1, z_target, mask = _fixture()
    result = canonical_decomposition(s0, s1, z_target, mask)
    states = endpoint_states(s0, s1, z_target, result)
    torch.testing.assert_close(states["no_update"], s0)
    torch.testing.assert_close(states["full"], s1)
    torch.testing.assert_close(states["target_encoder_oracle"], z_target)
    torch.testing.assert_close(
        states["parallel_only"],
        s0 + result.delta_parallel,
    )
    torch.testing.assert_close(
        states["residual_only"],
        s0 + result.delta_perp,
    )


def test_axis_grid_is_deterministic_and_has_natural_endpoints() -> None:
    s0, _, z_target, _ = _fixture()
    outputs = [axis_endpoint(s0, z_target, coefficient) for coefficient in C_GRID]
    torch.testing.assert_close(outputs[0], s0)
    torch.testing.assert_close(outputs[C_GRID.index(1.0)], z_target)
    with pytest.raises(ValueError):
        axis_endpoint(s0, z_target, 0.33)


def test_decoder_b_loss_is_exactly_equal_weight() -> None:
    s1_loss = torch.tensor(2.0, requires_grad=True)
    z_loss = torch.tensor(6.0, requires_grad=True)
    loss = equal_interface_loss(s1_loss, z_loss)
    assert float(loss.detach()) == 4.0
    loss.backward()
    assert float(s1_loss.grad) == 0.5
    assert float(z_loss.grad) == 0.5


def test_decoder_c_duplicates_s1_and_never_uses_z_target() -> None:
    assert decoder_training_interfaces("B") == ("z_target", "S1")
    assert decoder_training_interfaces("C") == ("S1", "S1")
    assert "z_target" not in decoder_training_interfaces("C")


def test_bootstrap_mean_matrix_shares_paired_resamples() -> None:
    values = np.column_stack(
        [
            np.arange(6, dtype=np.float64),
            np.arange(6, dtype=np.float64),
            np.ones(6, dtype=np.float64),
        ]
    )
    result = bootstrap_mean_matrix(values, seed=42, reps=1000, batch_reps=31)
    np.testing.assert_allclose(result.observed_mean, [2.5, 2.5, 1.0])
    np.testing.assert_array_equal(
        result.bootstrap_mean[:, 0],
        result.bootstrap_mean[:, 1],
    )
    np.testing.assert_allclose(result.lower95[2], 1.0)
    np.testing.assert_allclose(result.upper95[2], 1.0)
    assert result.n == 6
    assert result.reps == 1000
    assert result.seed == 42


def test_upstream_tensor_hash_detects_mutation() -> None:
    value = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    before = tensor_sha256(value)
    assert tensor_sha256(value.clone()) == before
    value[0, 0] += 1
    assert tensor_sha256(value) != before


def test_paired_alignment_rejects_reordering_and_duplicates() -> None:
    left = pd.DataFrame(
        {"sample_id": [0, 1], "variant": ["full", "full"], "correct": [1, 0]}
    )
    assert_paired_alignment(left, left.copy())
    with pytest.raises(AssertionError):
        assert_paired_alignment(left, left.iloc[::-1].reset_index(drop=True))
    with pytest.raises(AssertionError):
        assert_paired_alignment(pd.concat([left, left.iloc[[0]]]), left)


def test_lambda_selection_is_validation_only() -> None:
    rows = pd.DataFrame(
        {
            "split": ["val", "val", "val"],
            "lambda_align": [0.1, 0.3, 1.0],
            "s1_top1": [0.64, 0.63, 0.61],
            "z_target_top1": [0.11, 0.55, 0.60],
            "exec_ratio": [0.17, 0.87, 0.98],
        }
    )
    selected = select_lambda_star(rows)
    assert selected["lambda_star"] == 0.3
    contaminated = rows.copy()
    contaminated.loc[0, "split"] = "test"
    with pytest.raises(ValueError):
        select_lambda_star(contaminated)


def test_decoder_selection_uses_locked_validation_metric() -> None:
    rows = pd.DataFrame(
        {
            "split": ["val", "val"],
            "epoch": [1, 2],
            "z_target_loss": [0.3, 0.2],
            "mean_interface_loss": [0.1, 0.4],
            "s1_loss": [0.8, 0.7],
        }
    )
    assert select_decoder_checkpoint(rows, "A")["epoch"] == 2
    assert select_decoder_checkpoint(rows, "B")["epoch"] == 1
    assert select_decoder_checkpoint(rows, "C")["epoch"] == 2
    rows.loc[0, "split"] = "test"
    with pytest.raises(ValueError):
        select_decoder_checkpoint(rows, "B")


def test_decoder_selection_can_keep_epoch_zero_initialization() -> None:
    rows = pd.DataFrame(
        {
            "split": ["val", "val", "val"],
            "epoch": [0, 1, 2],
            "z_target_loss": [0.2, 0.3, 0.2],
            "mean_interface_loss": [0.1, 0.2, 0.1],
        }
    )
    assert select_decoder_checkpoint(rows, "A")["epoch"] == 0
    assert select_decoder_checkpoint(rows, "B")["epoch"] == 0


def test_baseline_parity_gate_is_explicit_and_complete() -> None:
    expected = {"full": 0.64, "no_update": 0.04}
    passing = baseline_parity_gate(
        {"full": 0.6401, "no_update": 0.0399},
        expected,
        tolerance=5e-4,
    )
    assert passing["status"] == "PASS"
    failing = baseline_parity_gate(
        {"full": 0.63, "no_update": 0.04},
        expected,
        tolerance=5e-4,
    )
    assert failing["status"] == "FAIL"
    with pytest.raises(ValueError, match="Missing baseline parity"):
        baseline_parity_gate({"full": 0.64}, expected, tolerance=5e-4)


def test_new_test_evaluation_requires_both_validation_locks() -> None:
    assert_test_evaluation_is_locked(
        split="val",
        baseline_gate=False,
        lambda_lock_status=None,
        decoder_lock_status=None,
    )
    assert_test_evaluation_is_locked(
        split="test",
        baseline_gate=True,
        lambda_lock_status=None,
        decoder_lock_status=None,
    )
    with pytest.raises(RuntimeError, match="lambda_star"):
        assert_test_evaluation_is_locked(
            split="test",
            baseline_gate=False,
            lambda_lock_status=None,
            decoder_lock_status=LOCKED_STATUS,
        )
    with pytest.raises(RuntimeError, match="decoder"):
        assert_test_evaluation_is_locked(
            split="test",
            baseline_gate=False,
            lambda_lock_status=LOCKED_STATUS,
            decoder_lock_status=None,
        )
    assert_test_evaluation_is_locked(
        split="test",
        baseline_gate=False,
        lambda_lock_status=LOCKED_STATUS,
        decoder_lock_status=LOCKED_STATUS,
    )
    assert_test_evaluation_is_locked(
        split="test",
        baseline_gate=False,
        lambda_lock_status=None,
        decoder_lock_status=None,
        fixed_checkpoint_decoder_lock_status="locked_on_validation",
    )
    with pytest.raises(RuntimeError, match="lambda_star"):
        assert_test_evaluation_is_locked(
            split="test",
            baseline_gate=False,
            lambda_lock_status=None,
            decoder_lock_status=None,
            fixed_checkpoint_decoder_lock_status="draft",
        )
    assert_checkpoint_sha256_is_locked("locked", ["other", "locked"])
    with pytest.raises(RuntimeError, match="allowlist"):
        assert_checkpoint_sha256_is_locked("unseen", ["locked"])


def test_retro_decoder_direct_inputs_are_product_side() -> None:
    product_bond = torch.arange(9).reshape(1, 3, 3)
    product_element = torch.arange(3).reshape(1, 3)
    batch = {
        "tgt_bond": product_bond,
        "tgt_element": product_element,
    }
    state = {
        "direction": "retro",
        "decode_src_bond": product_bond.clone(),
        "decode_src_element": product_element.clone(),
    }
    assert_retro_decoder_inputs_are_product_side(state, batch)
    state["decode_src_element"][0, 0] = 99
    with pytest.raises(AssertionError, match="decode_src_element"):
        assert_retro_decoder_inputs_are_product_side(state, batch)


def test_graph_decoding_aliases_use_identical_conventions() -> None:
    rows = []
    for variant in (
        "no_update",
        "axis_c_0",
        "target_encoder_oracle",
        "axis_c_1",
    ):
        for sample_id in (0, 1):
            endpoint_group = (
                "s0"
                if variant in {"no_update", "axis_c_0"}
                else "target"
            )
            rows.append(
                {
                    "variant": variant,
                    "sample_id": sample_id,
                    "official_correct": sample_id,
                    "edit_pair_f1": 0.25 * sample_id,
                    "formed_f1": 0.5 * sample_id,
                    "broken_f1": 0.75 * sample_id,
                    "center_atom_f1": float(sample_id),
                    "invalid_output": 0,
                    "pred_smiles": f"{endpoint_group}-{sample_id}",
                }
            )
    frame = pd.DataFrame(rows)
    _assert_alias_rows(frame)
    frame.loc[
        frame["variant"].eq("axis_c_1")
        & frame["sample_id"].eq(0),
        "pred_smiles",
    ] = "different"
    with pytest.raises(AssertionError, match="Graph-decoding convention"):
        _assert_alias_rows(frame)
