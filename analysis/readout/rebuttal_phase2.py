from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_H5_ROOT,
    DEFAULT_OUTPUT_ROOT,
    ensure_dir,
    json_dump,
    load_h5_dataset,
    load_model,
)
from analysis.readout.eval_parallel_vs_residual import (  # noqa: E402
    _eval_sample,
    _move_batch_to_device,
)
from analysis.readout.intermediate_state_decode import (  # noqa: E402
    _sample_proxy_row,
    _single_sample_batch,
)
from analysis.readout.paper_results_polish import bootstrap_values  # noqa: E402
from analysis.readout.selective_ablation import (  # noqa: E402
    _decode_endpoint_state,
    _extract_direction_state,
)


DEFAULT_OUTPUT_DIR = DEFAULT_OUTPUT_ROOT / "20260731_rebuttal_phase2"
DEFAULT_REPRODUCTION_GATE = (
    DEFAULT_OUTPUT_ROOT
    / "20260731_rebuttal_phase1"
    / "exp_a"
    / "lambda_0.1"
    / "eval"
    / "evaluation_summary.json"
)
DOSAGE_C = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)
HE1_VARIANTS = ("no_update", "parallel_only", "residual_only", "full")
HE1_METRICS = ("official_correct", "edit_pair_f1", "formed_f1", "center_atom_f1")
DOSAGE_METRICS = ("official_correct", "edit_pair_f1", "center_atom_f1")
TABLE4_EXPECTED = {
    "no_update": 0.0405,
    "parallel_only": 0.0997,
    "residual_only": 0.6303,
    "full": 0.6441,
    "target_encoder_oracle": 0.1110,
}


def _set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _limit_dataset(dataset, max_samples: int):
    if int(max_samples) <= 0:
        return dataset
    return Subset(dataset, list(range(min(int(max_samples), len(dataset)))))


def _loader(dataset, *, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=bool(int(num_workers) > 0),
    )


def _json_records(frame: pd.DataFrame) -> List[Dict[str, Any]]:
    return json.loads(frame.to_json(orient="records"))


def _check_reproduction_gate(
    *,
    checkpoint_sha256: str,
    gate_path: Path,
    require_full_split: bool,
) -> Dict[str, Any]:
    if not gate_path.exists():
        raise FileNotFoundError(
            f"Phase-2 reproduction gate is missing: {gate_path}. "
            "Run the audited lambda=0.1 five-state evaluation before Phase 2."
        )
    payload = json.loads(gate_path.read_text(encoding="utf-8"))
    if str(payload.get("checkpoint_sha256")) != str(checkpoint_sha256):
        raise RuntimeError(
            "Reproduction-gate checkpoint hash does not match the requested Phase-2 checkpoint."
        )
    if require_full_split and int(payload.get("num_samples", -1)) != 5007:
        raise RuntimeError("Reproduction gate did not use the required 5,007-sample test split.")

    aggregate = {
        str(row["variant"]): float(row["official_exact_match"])
        for row in payload["aggregate_metrics"]
    }
    ci_map = {
        str(row["variant"]): row
        for row in payload["bootstrap_ci"]
        if row["quantity_type"] == "decode_metric"
        and row["metric"] == "official_correct"
    }
    checks: Dict[str, Any] = {}
    for variant, expected in TABLE4_EXPECTED.items():
        if variant not in aggregate or variant not in ci_map:
            raise RuntimeError(f"Reproduction gate is missing {variant}.")
        observed = aggregate[variant]
        ci = ci_map[variant]
        within_ci = float(ci["lower95"]) <= float(expected) <= float(ci["upper95"])
        rounded_match = abs(observed - float(expected)) <= 5e-4
        checks[variant] = {
            "expected": float(expected),
            "observed": float(observed),
            "lower95": float(ci["lower95"]),
            "upper95": float(ci["upper95"]),
            "expected_within_ci": bool(within_ci),
            "matches_rounded_table4": bool(rounded_match),
        }
        if not (within_ci and rounded_match):
            raise RuntimeError(
                f"Reproduction gate failed for {variant}: expected={expected}, "
                f"observed={observed}, CI=[{ci['lower95']}, {ci['upper95']}]."
            )
    return {
        "status": "PASS",
        "source": str(gate_path.resolve()),
        "checkpoint_sha256": str(checkpoint_sha256),
        "num_samples": int(payload["num_samples"]),
        "bootstrap_reps": int(payload["bootstrap_reps"]),
        "checks": checks,
    }


def _masked_flat_norm(x_bld: torch.Tensor, mask_bld: torch.Tensor) -> torch.Tensor:
    return ((x_bld.float() * mask_bld.float()).square().sum(dim=(1, 2))).sqrt()


def _masked_cosine(
    a_bld: torch.Tensor,
    b_bld: torch.Tensor,
    mask_bld: torch.Tensor,
) -> torch.Tensor:
    a = a_bld.float() * mask_bld.float()
    b = b_bld.float() * mask_bld.float()
    dot = (a * b).sum(dim=(1, 2))
    denom = _masked_flat_norm(a, mask_bld) * _masked_flat_norm(b, mask_bld)
    out = dot / denom.clamp_min(1e-12)
    return torch.where(denom > 1e-12, out, torch.full_like(out, float("nan")))


def _safe_ratio(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    out = numerator / denominator.clamp_min(1e-12)
    return torch.where(
        denominator > 1e-12,
        out,
        torch.full_like(out, float("nan")),
    )


def _he1_decomposition(
    state: Mapping[str, Any],
) -> tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    s0 = state["s0_bld"]
    he1 = state["z_shared_bld"]
    s1 = state["s1_bld"]
    mask = state["flow_mask_bld"].float()
    delta = s1 - s0
    he1_delta = he1 - s0

    delta_masked = delta * mask
    axis_masked = he1_delta * mask
    dot = (delta_masked.float() * axis_masked.float()).sum(dim=(1, 2))
    axis_norm_sq = axis_masked.float().square().sum(dim=(1, 2))
    scale = dot / axis_norm_sq.clamp_min(1e-12)
    parallel = scale[:, None, None].to(axis_masked.dtype) * axis_masked
    parallel = torch.where(
        (axis_norm_sq > 1e-12)[:, None, None],
        parallel,
        torch.zeros_like(parallel),
    )
    residual = delta - parallel

    delta_norm = _masked_flat_norm(delta, mask)
    he1_delta_norm = _masked_flat_norm(he1_delta, mask)
    adapter_distance_norm = _masked_flat_norm(s1 - he1, mask)
    parallel_norm = _masked_flat_norm(parallel, mask)
    residual_norm = _masked_flat_norm(residual, mask)
    diagnostics = {
        "cos_he1_delta_vs_delta": _masked_cosine(he1_delta, delta, mask),
        "he1_delta_norm": he1_delta_norm,
        "delta_norm": delta_norm,
        "he1_delta_norm_ratio": _safe_ratio(he1_delta_norm, delta_norm),
        "adapter_distance_norm": adapter_distance_norm,
        "adapter_distance_ratio": _safe_ratio(adapter_distance_norm, delta_norm),
        "parallel_norm_ratio": _safe_ratio(parallel_norm, delta_norm),
        "residual_norm_ratio": _safe_ratio(residual_norm, delta_norm),
        "axis_norm_zero": axis_norm_sq <= 1e-12,
        "delta_norm_zero": delta_norm <= 1e-12,
    }
    endpoints = {
        "no_update": s0,
        "parallel_only": s0 + parallel,
        "residual_only": s0 + residual,
        "full": s1,
    }
    checks = {
        "reconstruction_max_abs_error": (parallel + residual - delta).abs().max(),
        "masked_orthogonality_max_abs_cos": _masked_cosine(
            residual,
            he1_delta,
            mask,
        ).abs().nan_to_num(0.0).max(),
    }
    return {**endpoints, **diagnostics}, checks


def _proxy_row(
    *,
    batch_cpu: Dict[str, Any],
    decoded: Dict[str, torch.Tensor],
    sample_idx: int,
    sample_id: int,
    stage_name: str,
) -> Dict[str, Any]:
    single_batch = _single_sample_batch(batch_cpu, sample_idx)
    single_out = {
        key: value[sample_idx : sample_idx + 1]
        for key, value in decoded.items()
    }
    eval_row = _eval_sample(
        batch_cpu=single_batch,
        sample_out=single_out,
        direction="retro",
    )
    row = _sample_proxy_row(
        batch_cpu=single_batch,
        sample_out=single_out,
        direction="retro",
        eval_row=eval_row,
        stage_name=stage_name,
        sample_id=sample_id,
    )
    row["pred_smiles"] = eval_row["pred_smiles"]
    row["gt_smiles"] = eval_row["gt_smiles"]
    return row


@torch.no_grad()
def _collect_phase2(
    *,
    model: torch.nn.Module,
    dataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, float]]:
    loader = _loader(dataset, batch_size=batch_size, num_workers=num_workers)
    he1_rows: List[Dict[str, Any]] = []
    dosage_rows: List[Dict[str, Any]] = []
    diagnostic_rows: List[Dict[str, Any]] = []
    sample_offset = 0
    reconstruction_error = 0.0
    orthogonality_error = 0.0

    for batch_idx, batch_cpu_raw in enumerate(loader):
        batch_cpu = {
            key: (value.detach().cpu() if isinstance(value, torch.Tensor) else value)
            for key, value in batch_cpu_raw.items()
        }
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(
            model,
            batch,
            direction="retro",
            s0_source="raw_anchor",
        )
        phase2_state, checks = _he1_decomposition(state)
        reconstruction_error = max(
            reconstruction_error,
            float(checks["reconstruction_max_abs_error"].detach().cpu().item()),
        )
        orthogonality_error = max(
            orthogonality_error,
            float(checks["masked_orthogonality_max_abs_cos"].detach().cpu().item()),
        )

        delta = state["s1_bld"] - state["s0_bld"]
        endpoint_map: Dict[str, torch.Tensor] = {
            "no_update": phase2_state["no_update"],
            "parallel_only": phase2_state["parallel_only"],
            "residual_only": phase2_state["residual_only"],
            "full": phase2_state["full"],
        }
        dosage_endpoint_key: Dict[float, str] = {
            0.0: "no_update",
            1.0: "full",
        }
        for c in DOSAGE_C:
            if c in dosage_endpoint_key:
                continue
            key = f"dosage_{c:g}"
            endpoint_map[key] = state["s0_bld"] + float(c) * delta
            dosage_endpoint_key[float(c)] = key

        decoded = {
            key: _decode_endpoint_state(state, endpoint)
            for key, endpoint in endpoint_map.items()
        }
        batch_n = int(batch_cpu["rxn_type"].shape[0])
        diagnostic_cpu = {
            key: value.detach().cpu()
            for key, value in phase2_state.items()
            if key
            in {
                "cos_he1_delta_vs_delta",
                "he1_delta_norm",
                "delta_norm",
                "he1_delta_norm_ratio",
                "adapter_distance_norm",
                "adapter_distance_ratio",
                "parallel_norm_ratio",
                "residual_norm_ratio",
                "axis_norm_zero",
                "delta_norm_zero",
            }
        }

        for local_idx in range(batch_n):
            sample_id = sample_offset + local_idx
            proxy_cache = {
                key: _proxy_row(
                    batch_cpu=batch_cpu,
                    decoded=value,
                    sample_idx=local_idx,
                    sample_id=sample_id,
                    stage_name=key,
                )
                for key, value in decoded.items()
            }
            for variant in HE1_VARIANTS:
                row = dict(proxy_cache[variant])
                row.pop("stage", None)
                row["variant"] = variant
                he1_rows.append(row)
            for c in DOSAGE_C:
                row = dict(proxy_cache[dosage_endpoint_key[float(c)]])
                row.pop("stage", None)
                row["c"] = float(c)
                dosage_rows.append(row)
            diagnostic_rows.append(
                {
                    "sample_id": int(sample_id),
                    **{
                        key: (
                            bool(value[local_idx].item())
                            if value.dtype == torch.bool
                            else float(value[local_idx].item())
                        )
                        for key, value in diagnostic_cpu.items()
                    },
                }
            )
        sample_offset += batch_n
        if batch_idx == 0 or (batch_idx + 1) % 10 == 0:
            print(
                f"phase2 batches={batch_idx + 1}/{len(loader)} samples={sample_offset}",
                flush=True,
            )

    if sample_offset != len(dataset):
        raise RuntimeError(
            f"Phase-2 collector saw {sample_offset} samples, expected {len(dataset)}."
        )
    return (
        pd.DataFrame(he1_rows),
        pd.DataFrame(dosage_rows),
        pd.DataFrame(diagnostic_rows),
        {
            "reconstruction_max_abs_error": float(reconstruction_error),
            "masked_orthogonality_max_abs_cos": float(orthogonality_error),
        },
    )


def _aggregate_decode(
    sample_df: pd.DataFrame,
    *,
    group_col: str,
    group_order: Sequence[Any],
    metrics: Sequence[str],
) -> pd.DataFrame:
    out = (
        sample_df.groupby(group_col, as_index=False)
        .agg(num_samples=("sample_id", "count"), **{metric: (metric, "mean") for metric in metrics})
    )
    order = {value: idx for idx, value in enumerate(group_order)}
    out["_order"] = out[group_col].map(order)
    return out.sort_values("_order").drop(columns="_order").reset_index(drop=True)


def _bootstrap_decode(
    sample_df: pd.DataFrame,
    *,
    group_col: str,
    group_order: Sequence[Any],
    metrics: Sequence[str],
    rng: np.random.Generator,
    reps: int,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for group_value in group_order:
        sub = sample_df[sample_df[group_col].eq(group_value)].sort_values("sample_id")
        if sub["sample_id"].duplicated().any():
            raise RuntimeError(f"Duplicate sample IDs for {group_col}={group_value}.")
        for metric in metrics:
            rows.append(
                {
                    group_col: group_value,
                    "metric": metric,
                    "aggregation": "sample-level mean bootstrap",
                    **bootstrap_values(
                        sub[metric].to_numpy(dtype=float),
                        rng,
                        int(reps),
                    ),
                }
            )
    return pd.DataFrame(rows)


def _bootstrap_ratio(
    numerator: np.ndarray,
    denominator: np.ndarray,
    *,
    rng: np.random.Generator,
    reps: int,
) -> Dict[str, float]:
    num = np.asarray(numerator, dtype=float)
    den = np.asarray(denominator, dtype=float)
    valid = np.isfinite(num) & np.isfinite(den)
    num = num[valid]
    den = den[valid]
    n = int(num.shape[0])
    point_denom = float(den.mean())
    if n == 0 or point_denom <= 0:
        return {
            "n": n,
            "ratio": math.nan,
            "lower95": math.nan,
            "upper95": math.nan,
            "std": math.nan,
        }
    idx = rng.integers(0, n, size=(int(reps), n))
    sampled_den = den[idx].mean(axis=1)
    ratios = num[idx].mean(axis=1) / np.clip(sampled_den, 1e-12, None)
    return {
        "n": n,
        "ratio": float(num.mean() / point_denom),
        "lower95": float(np.quantile(ratios, 0.025)),
        "upper95": float(np.quantile(ratios, 0.975)),
        "std": float(ratios.std(ddof=1)),
    }


def _summarize(
    *,
    he1_df: pd.DataFrame,
    dosage_df: pd.DataFrame,
    diagnostics_df: pd.DataFrame,
    reps: int,
    seed: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    he1_aggregate = _aggregate_decode(
        he1_df,
        group_col="variant",
        group_order=HE1_VARIANTS,
        metrics=HE1_METRICS,
    )
    he1_ci = _bootstrap_decode(
        he1_df,
        group_col="variant",
        group_order=HE1_VARIANTS,
        metrics=HE1_METRICS,
        rng=rng,
        reps=reps,
    )
    dosage_aggregate = _aggregate_decode(
        dosage_df,
        group_col="c",
        group_order=DOSAGE_C,
        metrics=DOSAGE_METRICS,
    )
    dosage_ci = _bootstrap_decode(
        dosage_df,
        group_col="c",
        group_order=DOSAGE_C,
        metrics=DOSAGE_METRICS,
        rng=rng,
        reps=reps,
    )

    he1_top1 = he1_df.pivot(
        index="sample_id",
        columns="variant",
        values="official_correct",
    ).sort_index()
    asymmetry_values = (
        he1_top1["residual_only"] - he1_top1["parallel_only"]
    ).to_numpy(dtype=float)
    asymmetry = bootstrap_values(asymmetry_values, rng, int(reps))
    residual_utility_ratio = _bootstrap_ratio(
        he1_top1["residual_only"].to_numpy(dtype=float),
        he1_top1["full"].to_numpy(dtype=float),
        rng=rng,
        reps=reps,
    )

    gate_metrics = (
        "cos_he1_delta_vs_delta",
        "he1_delta_norm_ratio",
        "adapter_distance_norm",
        "adapter_distance_ratio",
        "parallel_norm_ratio",
        "residual_norm_ratio",
    )
    gate_rows = []
    for metric in gate_metrics:
        gate_rows.append(
            {
                "metric": metric,
                "aggregation": "sample-level mean bootstrap",
                **bootstrap_values(
                    diagnostics_df[metric].to_numpy(dtype=float),
                    rng,
                    int(reps),
                ),
            }
        )
    gate_ci = pd.DataFrame(gate_rows)
    cosine = diagnostics_df["cos_he1_delta_vs_delta"].to_numpy(dtype=float)
    cosine = cosine[np.isfinite(cosine)]
    cosine_distribution = {
        "n": int(cosine.shape[0]),
        "min": float(np.min(cosine)),
        "q25": float(np.quantile(cosine, 0.25)),
        "median": float(np.median(cosine)),
        "q75": float(np.quantile(cosine, 0.75)),
        "max": float(np.max(cosine)),
    }

    he1_point = he1_aggregate.set_index("variant")
    smid_top1 = float(he1_point.loc["parallel_only", "official_correct"])
    full_top1 = float(he1_point.loc["full", "official_correct"])
    residual_top1 = float(he1_point.loc["residual_only", "official_correct"])
    degeneracy_reasons: List[str] = []
    if smid_top1 < 0.05:
        degeneracy_reasons.append("Smid' top-1 is below 5%.")
    if float(residual_utility_ratio["ratio"]) > 0.98:
        degeneracy_reasons.append(
            "Residual-only top-1 exceeds 98% of full-S1 top-1."
        )

    c0 = dosage_df[dosage_df["c"].eq(0.0)].sort_values("sample_id")
    c1 = dosage_df[dosage_df["c"].eq(1.0)].sort_values("sample_id")
    s0 = he1_df[he1_df["variant"].eq("no_update")].sort_values("sample_id")
    full = he1_df[he1_df["variant"].eq("full")].sort_values("sample_id")
    parity_cols = list(HE1_METRICS)
    c0_s0_parity = bool(
        np.array_equal(c0[parity_cols].to_numpy(), s0[parity_cols].to_numpy())
    )
    c1_s1_parity = bool(
        np.array_equal(c1[parity_cols].to_numpy(), full[parity_cols].to_numpy())
    )
    if not (c0_s0_parity and c1_s1_parity):
        raise RuntimeError("Dosage endpoint parity failed at c=0 or c=1.")

    return {
        "he1_aggregate": he1_aggregate,
        "he1_ci": he1_ci,
        "dosage_aggregate": dosage_aggregate,
        "dosage_ci": dosage_ci,
        "gate_ci": gate_ci,
        "cosine_distribution": cosine_distribution,
        "asymmetry_gap": asymmetry,
        "residual_utility_ratio": residual_utility_ratio,
        "degeneracy_flag": bool(degeneracy_reasons),
        "degeneracy_reasons": degeneracy_reasons,
        "sanity": {
            "smid_top1": smid_top1,
            "residual_top1": residual_top1,
            "full_top1": full_top1,
            "c0_equals_s0_per_sample": c0_s0_parity,
            "c1_equals_s1_per_sample": c1_s1_parity,
        },
    }


def _write_outputs(
    *,
    output_dir: Path,
    checkpoint: Path,
    checkpoint_sha256: str,
    cfg: Dict[str, Any],
    reproduction_gate: Dict[str, Any],
    he1_df: pd.DataFrame,
    dosage_df: pd.DataFrame,
    diagnostics_df: pd.DataFrame,
    numerical_checks: Dict[str, float],
    summary: Dict[str, Any],
    args: argparse.Namespace,
) -> None:
    he1_df.to_csv(output_dir / "he1_sample_metrics.csv", index=False)
    dosage_df.to_csv(output_dir / "delta_z_sweep_sample_metrics.csv", index=False)
    diagnostics_df.to_csv(output_dir / "ad_gate_sample_metrics.csv", index=False)
    summary["he1_aggregate"].to_csv(output_dir / "he1_aggregate_metrics.csv", index=False)
    summary["he1_ci"].to_csv(output_dir / "he1_bootstrap_ci.csv", index=False)
    summary["dosage_aggregate"].to_csv(output_dir / "delta_z_sweep_aggregate_metrics.csv", index=False)
    summary["dosage_ci"].to_csv(output_dir / "delta_z_sweep_bootstrap_ci.csv", index=False)
    summary["gate_ci"].to_csv(output_dir / "ad_gate_bootstrap_ci.csv", index=False)

    payload = {
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": str(checkpoint_sha256),
        "config": {
            "model_dim": int(cfg["model"]["latent_dim"]),
            "sequence_length": int(cfg["model"]["ntoken"]),
            "urf_num_steps": int(cfg["model"]["urf"]["num_steps"]),
            "flow_weight": float(cfg["model"]["flow_weight"]),
            "decoder_input_mode": str(cfg["model"]["decoder"]["input_mode"]),
            "adapter_enabled": bool(cfg["model"]["adapter"]["enabled"]),
        },
        "split": "retro test",
        "num_samples": int(diagnostics_df.shape[0]),
        "s0_source": "raw_anchor",
        "active_target_mask": "(~target_mask) & active_mask",
        "bootstrap_reps": int(args.bootstrap_reps),
        "bootstrap_seed": int(args.seed),
        "model_frozen": True,
        "he1_extraction": (
            "He1 is z_shared_bld returned by _run_urf(anchor_enc, direction='retro'), "
            "equivalently the K=1 trajectory endpoint, before _apply_task_adapter."
        ),
        "decoder_interface": (
            "_decode_endpoint_state constructs delta=endpoint-anchor_enc and calls "
            "_compose_decoder_input in fuse mode, i.e. ffuse([S0 || endpoint-S0]), "
            "then the unchanged frozen decoder."
        ),
        "axis_selection": "Fixed He1 axis from the model forward chain; no search, tuning, or selection.",
        "reproduction_gate": reproduction_gate,
        "ad_gate": {
            "bootstrap": _json_records(summary["gate_ci"]),
            "cosine_distribution": summary["cosine_distribution"],
            "zero_axis_samples": int(diagnostics_df["axis_norm_zero"].sum()),
            "zero_delta_samples": int(diagnostics_df["delta_norm_zero"].sum()),
        },
        "he1_decomposition": {
            "aggregate_metrics": _json_records(summary["he1_aggregate"]),
            "bootstrap_ci": _json_records(summary["he1_ci"]),
            "asymmetry_gap": summary["asymmetry_gap"],
            "residual_utility_ratio": summary["residual_utility_ratio"],
            "degeneracy_flag": summary["degeneracy_flag"],
            "degeneracy_reasons": summary["degeneracy_reasons"],
        },
        "delta_z_sweep": {
            "c_values": [float(c) for c in DOSAGE_C],
            "aggregate_metrics": _json_records(summary["dosage_aggregate"]),
            "bootstrap_ci": _json_records(summary["dosage_ci"]),
        },
        "self_checks": {
            **summary["sanity"],
            **numerical_checks,
        },
    }
    json_dump(payload, output_dir / "phase2_summary.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase-2 frozen He1 executable-axis audit and realized-delta dosage sweep."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--reproduction-gate",
        type=Path,
        default=DEFAULT_REPRODUCTION_GATE,
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--bootstrap-reps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Smoke-test cap; zero uses all 5,007 test samples.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)
    checkpoint = args.checkpoint.resolve()
    device = torch.device(args.device)
    _set_seed(args.seed)

    checkpoint_sha256 = _sha256(checkpoint)
    reproduction_gate = _check_reproduction_gate(
        checkpoint_sha256=checkpoint_sha256,
        gate_path=args.reproduction_gate.resolve(),
        require_full_split=True,
    )
    json_dump(reproduction_gate, output_dir / "reproduction_gate.json")
    print("Phase-2 reproduction gate: PASS", flush=True)

    model, cfg = load_model(checkpoint, device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if model.training or any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("Phase-2 model freeze guard failed.")
    if str(cfg["model"]["decoder"]["input_mode"]).lower() != "fuse":
        raise RuntimeError("Phase-2 He1 ffuse audit requires decoder.input_mode='fuse'.")
    if int(cfg["model"]["urf"]["num_steps"]) != 1:
        raise RuntimeError("Phase-2 He1 definition requires the audited K=1 checkpoint.")

    dataset = _limit_dataset(load_h5_dataset("test", args.h5_root), args.max_samples)
    if int(args.max_samples) <= 0 and len(dataset) != 5007:
        raise RuntimeError(f"Expected 5,007 test samples, found {len(dataset)}.")
    he1_df, dosage_df, diagnostics_df, numerical_checks = _collect_phase2(
        model=model,
        dataset=dataset,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    summary = _summarize(
        he1_df=he1_df,
        dosage_df=dosage_df,
        diagnostics_df=diagnostics_df,
        reps=args.bootstrap_reps,
        seed=args.seed,
    )

    expected_s0 = reproduction_gate["checks"]["no_update"]["observed"]
    expected_s1 = reproduction_gate["checks"]["full"]["observed"]
    observed = summary["he1_aggregate"].set_index("variant")
    if int(args.max_samples) <= 0:
        if abs(float(observed.loc["no_update", "official_correct"]) - expected_s0) > 1e-12:
            raise RuntimeError("Phase-2 S0 decode does not match the reproduction gate.")
        if abs(float(observed.loc["full", "official_correct"]) - expected_s1) > 1e-12:
            raise RuntimeError("Phase-2 S1 decode does not match the reproduction gate.")
    else:
        gate_samples_path = args.reproduction_gate.resolve().parent / "sample_metrics.csv"
        if gate_samples_path.exists():
            gate_samples = pd.read_csv(gate_samples_path)
            compare_cols = ["official_correct", "edit_pair_f1", "formed_f1", "center_atom_f1"]
            for variant in ("no_update", "full"):
                expected_rows = (
                    gate_samples[
                        gate_samples["variant"].eq(variant)
                        & gate_samples["sample_id"].lt(len(dataset))
                    ]
                    .sort_values("sample_id")
                    .reset_index(drop=True)
                )
                observed_rows = (
                    he1_df[he1_df["variant"].eq(variant)]
                    .sort_values("sample_id")
                    .reset_index(drop=True)
                )
                if not np.allclose(
                    expected_rows[compare_cols].to_numpy(dtype=float),
                    observed_rows[compare_cols].to_numpy(dtype=float),
                    rtol=0.0,
                    atol=1e-12,
                    equal_nan=True,
                ):
                    raise RuntimeError(
                        f"Phase-2 smoke decode does not match Phase-1 {variant} rows."
                    )

    _write_outputs(
        output_dir=output_dir,
        checkpoint=checkpoint,
        checkpoint_sha256=checkpoint_sha256,
        cfg=cfg,
        reproduction_gate=reproduction_gate,
        he1_df=he1_df,
        dosage_df=dosage_df,
        diagnostics_df=diagnostics_df,
        numerical_checks=numerical_checks,
        summary=summary,
        args=args,
    )
    print(f"Saved Phase-2 results to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
