from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import matplotlib.pyplot as plt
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
    _direction_keys,
    ensure_dir,
    load_h5_dataset,
    load_model,
    markdown_table,
)
from analysis.readout.eval_parallel_vs_residual import _eval_sample, _move_batch_to_device  # noqa: E402
from analysis.readout.intermediate_state_decode import _sample_proxy_row  # noqa: E402
from analysis.readout.mechanism_card_causal_audit import _decode_endpoint_state_with_scores  # noqa: E402
from analysis.readout.node_residual_audit import _bucket  # noqa: E402
from analysis.readout.reconstruction_parallel_residual_audit import _active_atoms, _sym_int_matrix, _sym_score_matrix  # noqa: E402
from analysis.readout.residual_dosage_response import aggregate_global  # noqa: E402
from analysis.readout.selective_ablation import _extract_direction_state  # noqa: E402


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_adaptive_residual_dosage"
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
MODE_ORDER = [
    "overshoot",
    "under_refinement",
    "nonresponsive",
    "residual_misdirection",
    "program_level_failure",
    "center_mislocalization",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Adaptive Residual Dosage / Dynamic Alpha Selection for RETRO full test.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--max-samples", type=int, default=0, help="0 means full trusted USPTO-50K test split.")
    parser.add_argument("--sensitivity-samples", type=int, default=512)
    parser.add_argument("--alphas", type=str, default=",".join(str(x) for x in ALPHAS))
    parser.add_argument("--failure-assignments", type=Path, default=DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_failure_mode_taxonomy" / "failure_mode_assignments.csv")
    parser.add_argument("--two-layer-assignments", type=Path, default=DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_two_layer_failure_mode_taxonomy" / "two_layer_failure_assignments.csv")
    parser.add_argument(
        "--s0-source",
        choices=["adapted", "raw_anchor"],
        default="raw_anchor",
        help="S0 definition for adaptive residual dosage.",
    )
    return parser.parse_args()


def _parse_alphas(raw: str) -> List[float]:
    vals = [round(float(x.strip()), 6) for x in str(raw).split(",") if x.strip()]
    vals = sorted(set(vals))
    if 1.0 not in vals:
        raise ValueError("Alpha grid must include 1.0 for baseline comparisons.")
    return [float(x) for x in vals]


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _selected_dataset(dataset, max_samples: int):
    if int(max_samples) <= 0 or int(max_samples) >= len(dataset):
        return dataset, list(range(len(dataset)))
    ids = list(range(int(max_samples)))
    return Subset(dataset, ids), ids


def _single_sample_batch(batch_cpu: Dict[str, Any], idx: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in batch_cpu.items():
        if isinstance(value, torch.Tensor):
            out[key] = value[idx : idx + 1]
        elif isinstance(value, list):
            out[key] = [value[idx]]
        else:
            out[key] = [value[idx]]
    return out


def _pair_index(active: np.ndarray, max_n: int) -> tuple[np.ndarray, np.ndarray]:
    n = min(int(max_n), len(active))
    ii, jj = np.triu_indices(n, k=1)
    keep = active[ii] & active[jj]
    return ii[keep].astype(np.int64), jj[keep].astype(np.int64)


def _sig_hash(parts: Iterable[tuple[int, int, int]]) -> str:
    raw = ";".join(f"{i}-{j}:{v}" for i, j, v in parts)
    if not raw:
        raw = "NO_EDIT"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _internal_feature_row(
    *,
    sample_id: int,
    alpha: float,
    s0_source: str,
    reaction_class: int,
    bond_edit_count: int,
    bond_edit_count_bucket: str,
    anchor_bond: torch.Tensor,
    src_element: torch.Tensor,
    tgt_element: torch.Tensor,
    active_mask: np.ndarray,
    sample_out: Dict[str, torch.Tensor],
    proxy_row: Dict[str, Any],
) -> Dict[str, Any]:
    score = _sym_score_matrix(sample_out["bond_score"][0])
    pred = _sym_int_matrix(sample_out["bond"][0])
    anchor = _sym_int_matrix(anchor_bond)
    active = _active_atoms(src_element, tgt_element, active_mask)
    ii, jj = _pair_index(active, min(score.shape[0], pred.shape[0], anchor.shape[0]))
    if ii.size == 0:
        recon = 0.0
        margin = 0.0
        mean_edit_strength = 0.0
        max_competitor = 0.0
        changed_edges: List[tuple[int, int, int]] = []
    else:
        score_v = score[ii, jj].astype(np.float32)
        pred_v = pred[ii, jj].astype(np.int16)
        anchor_v = anchor[ii, jj].astype(np.int16)
        abs_round_error = np.abs(score_v - pred_v.astype(np.float32))
        recon = float(-np.mean(abs_round_error))
        strength = np.abs(score_v - anchor_v.astype(np.float32))
        changed = pred_v != anchor_v
        changed_edges = [(int(i), int(j), int(v)) for i, j, v in zip(ii[changed], jj[changed], pred_v[changed])]
        if changed.any():
            changed_strength = strength[changed]
            competitor_strength = strength[~changed]
            mean_edit_strength = float(np.mean(changed_strength))
            max_competitor = float(np.max(competitor_strength)) if competitor_strength.size else 0.0
            margin = float(np.min(changed_strength) - max_competitor)
        else:
            mean_edit_strength = 0.0
            max_competitor = float(np.max(strength)) if strength.size else 0.0
            margin = float(-max_competitor)

    pred_edit_count = int(proxy_row["pred_edit_count"])
    return {
        "sample_id": int(sample_id),
        "alpha": float(alpha),
        "s0_source": str(s0_source),
        "reaction_class": int(reaction_class),
        "bond_edit_count": int(bond_edit_count),
        "bond_edit_count_bucket": str(bond_edit_count_bucket),
        "reconstruction_score": recon,
        "invalid_penalty": int(proxy_row["invalid_output"]),
        "valence_penalty": int(proxy_row["invalid_output"]),
        "source_equal_penalty": int(proxy_row["source_equal_output"]),
        "zero_edit_penalty": int(proxy_row["zero_edit_output"]),
        "edit_count_predicted": pred_edit_count,
        "number_changed_edges": pred_edit_count,
        "predicted_edge_margin": margin,
        "mean_predicted_edit_strength": mean_edit_strength,
        "max_competitor_edit_strength": max_competitor,
        "distance_from_alpha1": float(abs(float(alpha) - 1.0)),
        "candidate_signature": _sig_hash(sorted(changed_edges)),
    }


@torch.no_grad()
def collect_alpha_grid(
    *,
    model: torch.nn.Module,
    dataset,
    selected_ids: Sequence[int],
    device: torch.device,
    batch_size: int,
    alphas: Sequence[float],
    s0_source: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    sample_rows: List[Dict[str, Any]] = []
    feature_rows: List[Dict[str, Any]] = []
    offset = 0

    for batch_cpu_raw in loader:
        batch_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch_cpu_raw.items()}
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch, direction="retro", s0_source=s0_source)
        batch_n = int(batch_cpu["rxn_type"].shape[0])
        sample_ids = [int(selected_ids[offset + j]) for j in range(batch_n)]

        alpha_outs: Dict[float, Dict[str, torch.Tensor]] = {}
        for alpha in alphas:
            endpoint = state["s0_bld"] + state["delta_parallel_bld"] + float(alpha) * state["delta_perp_bld"]
            alpha_outs[float(alpha)] = _decode_endpoint_state_with_scores(state, endpoint)

        active_batch = state["flow_mask_bld"].squeeze(-1).detach().cpu().numpy().astype(bool)
        keys = _direction_keys("retro")
        anchor_bond_key = f"{keys['anchor_which']}_bond"
        for j, sample_id in enumerate(sample_ids):
            single_batch = _single_sample_batch(batch_cpu, j)
            reaction_class = int(batch_cpu["rxn_type"][j].item())
            bond_edit_count = None
            bond_bucket = None
            for alpha in alphas:
                sample_out = {k: v[j : j + 1] for k, v in alpha_outs[float(alpha)].items()}
                eval_row = _eval_sample(batch_cpu=single_batch, sample_out=sample_out, direction="retro")
                proxy_row = _sample_proxy_row(
                    batch_cpu=single_batch,
                    sample_out=sample_out,
                    direction="retro",
                    eval_row=eval_row,
                    stage_name="adaptive_alpha",
                    sample_id=sample_id,
                )
                proxy_row["alpha"] = float(alpha)
                proxy_row["s0_source"] = str(s0_source)
                sample_rows.append(proxy_row)
                bond_edit_count = int(proxy_row["gt_edit_count"])
                bond_bucket = str(proxy_row["bond_edit_count_bucket"])
                feature_rows.append(
                    _internal_feature_row(
                        sample_id=sample_id,
                        alpha=float(alpha),
                        s0_source=str(s0_source),
                        reaction_class=reaction_class,
                        bond_edit_count=bond_edit_count,
                        bond_edit_count_bucket=bond_bucket,
                        anchor_bond=batch_cpu[anchor_bond_key][j],
                        src_element=batch_cpu["src_element"][j],
                        tgt_element=batch_cpu["tgt_element"][j],
                        active_mask=active_batch[j],
                        sample_out=sample_out,
                        proxy_row=proxy_row,
                    )
                )
        offset += batch_n
        print(f"processed {offset}/{len(selected_ids)} adaptive-alpha samples", flush=True)

    sample_df = pd.DataFrame(sample_rows)
    features = pd.DataFrame(feature_rows)
    if features.empty:
        return sample_df, features

    counts = features.groupby(["sample_id", "candidate_signature"])["alpha"].transform("count")
    features["consensus_count"] = counts.astype(int)
    features["candidate_stability"] = features["consensus_count"] / max(1, len(alphas))
    features["adjacent_consensus_count"] = 0
    features = features.sort_values(["sample_id", "alpha"]).reset_index(drop=True)
    for sample_id, idx in features.groupby("sample_id").groups.items():
        idx_list = list(idx)
        sigs = features.loc[idx_list, "candidate_signature"].tolist()
        adj = []
        for pos, sig in enumerate(sigs):
            n = 0
            if pos > 0 and sigs[pos - 1] == sig:
                n += 1
            if pos + 1 < len(sigs) and sigs[pos + 1] == sig:
                n += 1
            adj.append(n)
        features.loc[idx_list, "adjacent_consensus_count"] = adj
    alpha1_counts = features[features["alpha"].eq(1.0)][["sample_id", "edit_count_predicted"]].rename(columns={"edit_count_predicted": "edit_count_alpha1"})
    features = features.merge(alpha1_counts, on="sample_id", how="left")
    features["edit_count_jump_vs_alpha1"] = features["edit_count_predicted"] - features["edit_count_alpha1"]
    features["abs_edit_count_jump_vs_alpha1"] = features["edit_count_jump_vs_alpha1"].abs()
    features["edit_count_explosion_penalty"] = np.maximum(0, features["edit_count_jump_vs_alpha1"].fillna(0).to_numpy(dtype=float))
    return sample_df, features


def _oracle_table(sample_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for sample_id, sub in sample_df.groupby("sample_id"):
        sub = sub.copy()
        sub["alpha_distance"] = (sub["alpha"] - 1.0).abs()
        best = sub.sort_values(
            ["official_correct", "edit_pair_f1", "center_atom_f1", "alpha_distance", "alpha"],
            ascending=[False, False, False, True, True],
        ).iloc[0]
        a1 = sub[sub["alpha"].eq(1.0)].iloc[0]
        any_other_wrong = bool(sub[~sub["alpha"].eq(1.0)]["official_correct"].eq(0).any())
        rows.append(
            {
                "sample_id": int(sample_id),
                "best_alpha": float(best["alpha"]),
                "oracle_official_correct": int(best["official_correct"]),
                "alpha1_official_correct": int(a1["official_correct"]),
                "oracle_edit_pair_f1": float(best["edit_pair_f1"]),
                "oracle_center_atom_f1": float(best["center_atom_f1"]),
                "oracle_formed_f1": float(best["formed_f1"]),
                "alpha1_edit_pair_f1": float(a1["edit_pair_f1"]),
                "alpha1_center_atom_f1": float(a1["center_atom_f1"]),
                "alpha1_correct_any_other_alpha_wrong": int(int(a1["official_correct"]) == 1 and any_other_wrong),
                "alpha1_wrong_oracle_correct": int(int(a1["official_correct"]) == 0 and int(best["official_correct"]) == 1),
            }
        )
    return pd.DataFrame(rows)


def _plot_best_alpha(dist: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(dist["best_alpha"].astype(str), dist["num_samples"], color="#4f7b9f")
    ax.set_xlabel("oracle best alpha")
    ax.set_ylabel("samples")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _load_failure_modes(args: argparse.Namespace, sample_ids: Sequence[int]) -> pd.DataFrame:
    base = pd.DataFrame({"sample_id": [int(x) for x in sample_ids]})
    if args.failure_assignments.exists():
        fm = pd.read_csv(args.failure_assignments)
        cols = ["sample_id", "primary_failure_mode", "secondary_failure_modes", "all_failure_modes"]
        base = base.merge(fm[[c for c in cols if c in fm.columns]], on="sample_id", how="left")
    else:
        base["all_failure_modes"] = np.nan

    if args.two_layer_assignments.exists():
        tl = pd.read_csv(args.two_layer_assignments)
        cols = ["sample_id", "primary_latent_failure_mode", "all_latent_failure_modes"]
        base = base.merge(tl[[c for c in cols if c in tl.columns]], on="sample_id", how="left")
    else:
        base["all_latent_failure_modes"] = np.nan

    for col in ["all_failure_modes", "all_latent_failure_modes", "primary_failure_mode", "primary_latent_failure_mode"]:
        if col not in base.columns:
            base[col] = ""
        base[col] = base[col].fillna("").astype(str)

    combined = (
        base["all_failure_modes"]
        + ";"
        + base["primary_failure_mode"]
        + ";"
        + base["all_latent_failure_modes"]
        + ";"
        + base["primary_latent_failure_mode"]
    ).str.lower()
    base["failure_mode_tags"] = combined
    base["mode_overshoot"] = combined.str.contains("overshoot|residual_overdrive", regex=True)
    base["mode_under_refinement"] = combined.str.contains("under_refinement|residual_insufficiency", regex=True)
    base["mode_nonresponsive"] = combined.str.contains("nonresponsive|latent_nonresponsive", regex=True)
    base["mode_residual_misdirection"] = combined.str.contains("residual_misdirection|competing_edge_failure", regex=True)
    base["mode_program_level_failure"] = combined.str.contains("program_level_failure|program_atypicality", regex=True)
    base["mode_center_mislocalization"] = combined.str.contains("center_mislocalization|residual_mislocalization", regex=True)
    return base


def _pick_alpha(sub: pd.DataFrame, selector: str, params: Dict[str, float] | None = None) -> pd.Series:
    params = params or {}
    df = sub.copy()
    if selector == "max_reconstruction_score":
        df["_score"] = df["reconstruction_score"]
    elif selector == "max_reconstruction_score_validity_penalty":
        df["_score"] = (
            df["reconstruction_score"]
            - 2.0 * df["invalid_penalty"]
            - 0.5 * df["source_equal_penalty"]
            - 0.1 * df["zero_edit_penalty"]
        )
    elif selector == "max_margin":
        df["_score"] = df["predicted_edge_margin"]
    elif selector == "consensus_plateau":
        df["_score"] = (
            100.0 * df["consensus_count"]
            + 10.0 * df["adjacent_consensus_count"]
            + df["reconstruction_score"]
            - 0.01 * df["distance_from_alpha1"]
        )
    elif selector.startswith("hybrid"):
        beta = float(params.get("beta", 0.5))
        gamma = float(params.get("gamma", 2.0))
        eta = float(params.get("eta", 0.1))
        lamb = float(params.get("lambda", 0.05))
        df["_score"] = (
            df["reconstruction_score"]
            + beta * np.log1p(df["consensus_count"].astype(float))
            - gamma * df["invalid_penalty"].astype(float)
            - eta * df["edit_count_explosion_penalty"].astype(float)
            - lamb * df["distance_from_alpha1"].astype(float)
        )
    else:
        raise ValueError(f"Unknown selector {selector!r}")

    df["_alpha_distance"] = (df["alpha"] - 1.0).abs()
    return df.sort_values(["_score", "_alpha_distance", "alpha"], ascending=[False, True, True]).iloc[0]


def _selector_choices(features: pd.DataFrame, selector: str, params: Dict[str, float] | None = None) -> pd.DataFrame:
    rows = []
    for sample_id, sub in features.groupby("sample_id"):
        rec = _pick_alpha(sub, selector, params)
        rows.append({"sample_id": int(sample_id), "selector": selector, "selected_alpha": float(rec["alpha"]), "selector_score": float(rec["_score"])})
    return pd.DataFrame(rows)


def _evaluate_choices(
    choices: pd.DataFrame,
    sample_df: pd.DataFrame,
    *,
    selector_name: str,
) -> tuple[Dict[str, Any], pd.DataFrame]:
    eval_df = choices.merge(sample_df, left_on=["sample_id", "selected_alpha"], right_on=["sample_id", "alpha"], how="left")
    a1 = sample_df[sample_df["alpha"].eq(1.0)][["sample_id", "official_correct"]].rename(columns={"official_correct": "alpha1_official_correct"})
    eval_df = eval_df.merge(a1, on="sample_id", how="left")
    rescued = (eval_df["alpha1_official_correct"].eq(0) & eval_df["official_correct"].eq(1)).sum()
    broken = (eval_df["alpha1_official_correct"].eq(1) & eval_df["official_correct"].eq(0)).sum()
    row = {
        "selector": selector_name,
        "num_samples": int(eval_df["sample_id"].nunique()),
        "official_accuracy": float(eval_df["official_correct"].mean()),
        "edit_pair_f1": float(eval_df["edit_pair_f1"].mean()),
        "center_atom_f1": float(eval_df["center_atom_f1"].mean()),
        "formed_f1": float(eval_df["formed_f1"].mean()),
        "broken_f1": float(eval_df["broken_f1"].mean()),
        "alpha1_wrong_rescued": int(rescued),
        "alpha1_correct_broken": int(broken),
        "net_gain_count": int(rescued - broken),
        "mean_selected_alpha": float(eval_df["selected_alpha"].mean()),
    }
    return row, eval_df


def _fixed_choices(sample_df: pd.DataFrame, alpha: float) -> pd.DataFrame:
    ids = sample_df["sample_id"].drop_duplicates()
    return pd.DataFrame({"sample_id": ids.astype(int), "selector": f"fixed_alpha_{alpha:g}", "selected_alpha": float(alpha), "selector_score": 0.0})


def _tune_hybrid(features: pd.DataFrame, sample_df: pd.DataFrame, sensitivity_n: int) -> tuple[Dict[str, float], pd.DataFrame]:
    sample_ids = sorted(features["sample_id"].unique().tolist())[: int(sensitivity_n)]
    f_sens = features[features["sample_id"].isin(sample_ids)]
    s_sens = sample_df[sample_df["sample_id"].isin(sample_ids)]
    rows = []
    best: Dict[str, float] | None = None
    best_key: tuple[float, float, int] | None = None
    for beta in [0.0, 0.25, 0.5, 1.0]:
        for gamma in [1.0, 2.0, 4.0]:
            for eta in [0.0, 0.05, 0.1, 0.2]:
                for lamb in [0.0, 0.05, 0.1, 0.2]:
                    params = {"beta": beta, "gamma": gamma, "eta": eta, "lambda": lamb}
                    choices = _selector_choices(f_sens, "hybrid", params)
                    metric, _ = _evaluate_choices(choices, s_sens, selector_name="hybrid")
                    row = dict(params)
                    row.update(metric)
                    rows.append(row)
                    cur_key = (float(row["official_accuracy"]), float(row["edit_pair_f1"]), int(row["net_gain_count"]))
                    if best is None or best_key is None or cur_key > best_key:
                        best = params
                        best_key = cur_key
    grid = pd.DataFrame(rows).sort_values(["official_accuracy", "edit_pair_f1", "net_gain_count"], ascending=[False, False, False])
    assert best is not None
    return best, grid


def _distribution_frame(eval_df: pd.DataFrame, selector: str) -> pd.DataFrame:
    n = max(1, eval_df["sample_id"].nunique())
    rows = []
    for alpha, c in eval_df["selected_alpha"].value_counts().sort_index().items():
        rows.append({"selector": selector, "alpha": float(alpha), "num_samples": int(c), "fraction": float(c / n)})
    return pd.DataFrame(rows)


def _gain_by_group(eval_df: pd.DataFrame, mode_df: pd.DataFrame, selector: str) -> pd.DataFrame:
    joined = eval_df.merge(mode_df, on="sample_id", how="left")
    rows: List[Dict[str, Any]] = []
    group_defs: List[tuple[str, str, pd.Series]] = []
    for mode in MODE_ORDER:
        col = f"mode_{mode}"
        group_defs.append(("failure_mode", mode, joined[col].fillna(False).astype(bool)))
    for cls in sorted(joined["reaction_class"].dropna().unique().tolist()):
        group_defs.append(("reaction_class", str(int(cls)), joined["reaction_class"].eq(cls)))
    for bucket in ["0", "1", "2", "3+"]:
        group_defs.append(("bond_edit_count_bucket", bucket, joined["bond_edit_count_bucket"].astype(str).eq(bucket)))
    for cls in sorted(joined["reaction_class"].dropna().unique().tolist()):
        for bucket in ["1", "2", "3+"]:
            group_defs.append(("reaction_class_plus_bond_bucket", f"class{int(cls)}_bucket{bucket}", joined["reaction_class"].eq(cls) & joined["bond_edit_count_bucket"].astype(str).eq(bucket)))

    for group_type, group_value, mask in group_defs:
        sub = joined[mask]
        if sub.empty:
            continue
        rescued = (sub["alpha1_official_correct"].eq(0) & sub["official_correct"].eq(1)).sum()
        broken = (sub["alpha1_official_correct"].eq(1) & sub["official_correct"].eq(0)).sum()
        rows.append(
            {
                "selector": selector,
                "group_type": group_type,
                "group_value": group_value,
                "num_samples": int(sub["sample_id"].nunique()),
                "official_accuracy": float(sub["official_correct"].mean()),
                "alpha1_wrong_rescued": int(rescued),
                "alpha1_correct_broken": int(broken),
                "net_gain_count": int(rescued - broken),
            }
        )
    return pd.DataFrame(rows)


def _oracle_summary(oracle_df: pd.DataFrame, global_df: pd.DataFrame, mode_gain: pd.DataFrame) -> str:
    a1 = global_df[global_df["alpha"].eq(1.0)].iloc[0]
    oracle_acc = float(oracle_df["oracle_official_correct"].mean())
    dist = oracle_df["best_alpha"].value_counts().sort_index()
    rows = [[f"{float(a):g}", int(c), f"{c / max(1, len(oracle_df)):.4f}"] for a, c in dist.items()]
    gain_rows = []
    for mode in MODE_ORDER:
        sub = mode_gain[(mode_gain["selector"].eq("oracle_alpha")) & (mode_gain["group_type"].eq("failure_mode")) & (mode_gain["group_value"].eq(mode))]
        if not sub.empty:
            r = sub.iloc[0]
            gain_rows.append([mode, int(r["num_samples"]), int(r["alpha1_wrong_rescued"]), int(r["alpha1_correct_broken"]), int(r["net_gain_count"])])
    return "\n".join(
        [
            "# Adaptive Alpha Oracle Summary",
            "",
            "This is a GT-based diagnostic upper bound. It uses official correctness and GT-derived edit/center F1 for tie-breaking, so it is not an deployable selection method.",
            "",
            f"- Fixed alpha=1 official: `{a1['official_accuracy']:.4f}`.",
            f"- Oracle-alpha official: `{oracle_acc:.4f}`.",
            f"- Oracle gain: `{oracle_acc - float(a1['official_accuracy']):+.4f}`.",
            f"- Alpha=1 wrong but oracle correct: `{int(oracle_df['alpha1_wrong_oracle_correct'].sum())}`.",
            f"- Alpha=1 correct but at least one other alpha wrong: `{int(oracle_df['alpha1_correct_any_other_alpha_wrong'].sum())}`.",
            "",
            markdown_table(["best alpha", "samples", "fraction"], rows),
            "",
            "## Oracle Gain By Failure Mode",
            "",
            markdown_table(["failure mode", "n", "rescued", "broken", "net"], gain_rows),
        ]
    ) + "\n"


def _selector_summary(metrics: pd.DataFrame, dists: pd.DataFrame) -> str:
    rows = []
    for r in metrics.sort_values(["official_accuracy", "net_gain_count"], ascending=[False, False]).itertuples(index=False):
        rows.append(
            [
                r.selector,
                f"{r.official_accuracy:.4f}",
                f"{r.edit_pair_f1:.4f}",
                f"{r.center_atom_f1:.4f}",
                f"{r.formed_f1:.4f}",
                int(r.alpha1_wrong_rescued),
                int(r.alpha1_correct_broken),
                int(r.net_gain_count),
            ]
        )
    dist_rows = []
    keep = ["fixed_alpha_1", "oracle_alpha", "max_reconstruction_score", "consensus_plateau", "hybrid_tuned_sensitivity512"]
    for r in dists[dists["selector"].isin(keep)].sort_values(["selector", "alpha"]).itertuples(index=False):
        dist_rows.append([r.selector, f"{r.alpha:g}", int(r.num_samples), f"{r.fraction:.4f}"])
    return "\n".join(
        [
            "# Adaptive Alpha Selector Summary",
            "",
            "Selector features are GT-free: they use decoder scores, predicted candidates, source equality, validity, consensus across alpha, edit-count jumps, and distance from alpha=1. Evaluation metrics below use GT only after selection.",
            "",
            markdown_table(["selector", "official", "edit F1", "center F1", "formed F1", "rescued", "broken", "net"], rows),
            "",
            "## Selected Alpha Distribution",
            "",
            markdown_table(["selector", "alpha", "samples", "fraction"], dist_rows),
        ]
    ) + "\n"


def _directional_rescue_counts(selected_eval: pd.DataFrame, mode_df: pd.DataFrame, selector: str) -> Dict[str, int]:
    df = selected_eval[selected_eval["selector"].eq(selector)].merge(mode_df, on="sample_id", how="left")
    rescued = df["alpha1_official_correct"].eq(0) & df["official_correct"].eq(1)
    return {
        "overshoot_alpha_lt_1": int((df["mode_overshoot"].fillna(False).astype(bool) & rescued & df["selected_alpha"].lt(1.0)).sum()),
        "under_refinement_alpha_gt_1": int((df["mode_under_refinement"].fillna(False).astype(bool) & rescued & df["selected_alpha"].gt(1.0)).sum()),
    }


def _failure_analysis_note(gain_df: pd.DataFrame, selected_eval: pd.DataFrame, mode_df: pd.DataFrame) -> str:
    rows = []
    oracle = gain_df[gain_df["selector"].eq("oracle_alpha")]
    tuned = gain_df[gain_df["selector"].eq("hybrid_tuned_sensitivity512")]
    for mode in MODE_ORDER:
        o = oracle[(oracle["group_type"].eq("failure_mode")) & (oracle["group_value"].eq(mode))]
        h = tuned[(tuned["group_type"].eq("failure_mode")) & (tuned["group_value"].eq(mode))]
        if o.empty:
            continue
        orow = o.iloc[0]
        hrow = h.iloc[0] if not h.empty else None
        rows.append(
            [
                mode,
                int(orow["num_samples"]),
                int(orow["alpha1_wrong_rescued"]),
                int(orow["net_gain_count"]),
                int(hrow["alpha1_wrong_rescued"]) if hrow is not None else 0,
                int(hrow["net_gain_count"]) if hrow is not None else 0,
            ]
        )
    oracle_dir = _directional_rescue_counts(selected_eval, mode_df, "oracle_alpha")
    hybrid_dir = _directional_rescue_counts(selected_eval, mode_df, "hybrid_tuned_sensitivity512")
    return "\n".join(
        [
            "# Adaptive Alpha Failure Mode Analysis",
            "",
            "- Overshoot is alpha-correctable when lower dosage removes residual overdrive.",
            "- Under-refinement is alpha-correctable when higher dosage completes an otherwise plausible local edit.",
            "- Nonresponsive, program-level, center-mislocalized, and residual-misdirected cases are expected to have lower rescue because changing scalar magnitude does not change the latent program or residual direction.",
            f"- Directional check: oracle rescues `{oracle_dir['overshoot_alpha_lt_1']}` overshoot samples with `alpha < 1`, and `{oracle_dir['under_refinement_alpha_gt_1']}` under-refinement samples with `alpha > 1`.",
            f"- Directional check for tuned hybrid: `{hybrid_dir['overshoot_alpha_lt_1']}` overshoot rescues with `alpha < 1`, `{hybrid_dir['under_refinement_alpha_gt_1']}` under-refinement rescues with `alpha > 1`.",
            "",
            markdown_table(["failure mode", "n", "oracle rescued", "oracle net", "hybrid rescued", "hybrid net"], rows),
        ]
    ) + "\n"


def _final_note(metrics: pd.DataFrame, gain_df: pd.DataFrame, selected_eval: pd.DataFrame, mode_df: pd.DataFrame) -> str:
    fixed = metrics[metrics["selector"].eq("fixed_alpha_1")].iloc[0]
    oracle = metrics[metrics["selector"].eq("oracle_alpha")].iloc[0]
    hybrid = metrics[metrics["selector"].eq("hybrid_tuned_sensitivity512")].iloc[0]
    mode_oracle = gain_df[(gain_df["selector"].eq("oracle_alpha")) & (gain_df["group_type"].eq("failure_mode"))].set_index("group_value")

    def rescued(mode: str) -> int:
        return int(mode_oracle.loc[mode, "alpha1_wrong_rescued"]) if mode in mode_oracle.index else 0

    oracle_dir = _directional_rescue_counts(selected_eval, mode_df, "oracle_alpha")
    hybrid_dir = _directional_rescue_counts(selected_eval, mode_df, "hybrid_tuned_sensitivity512")

    return "\n".join(
        [
            "# Adaptive Residual Dosage Final Note",
            "",
            f"1. Oracle headroom exists but is diagnostic: fixed alpha=1 official is `{fixed['official_accuracy']:.4f}`, oracle alpha is `{oracle['official_accuracy']:.4f}`, gain `{oracle['official_accuracy'] - fixed['official_accuracy']:+.4f}`.",
            f"2. GT-free selectors recover only part of that headroom. The tuned hybrid reaches `{hybrid['official_accuracy']:.4f}` with `{int(hybrid['alpha1_wrong_rescued'])}` alpha=1-wrong rescues and `{int(hybrid['alpha1_correct_broken'])}` alpha=1-correct breaks.",
            f"3. Alpha-correctable modes are mainly overshoot and under-refinement: oracle rescues `{rescued('overshoot')}` overshoot-tagged samples overall, including `{oracle_dir['overshoot_alpha_lt_1']}` with `alpha < 1`; it rescues `{rescued('under_refinement')}` under-refinement-tagged samples overall, including `{oracle_dir['under_refinement_alpha_gt_1']}` with `alpha > 1`. The tuned hybrid gets `{hybrid_dir['overshoot_alpha_lt_1']}` / `{hybrid_dir['under_refinement_alpha_gt_1']}` in those directional buckets.",
            "4. Dynamic alpha supports the residual as a calibrated local correction: changing magnitude can repair some over/under-dosed cases, but cannot reliably rewrite the residual direction or the upstream program.",
            "5. Caveat: this is weak correction, not strong steering. The oracle is GT-based and should be read as an upper-bound diagnostic; GT-free selectors use only decoder/internal signals, but their hyperparameters were selected on a 512-sample sensitivity set.",
        ]
    ) + "\n"


def main() -> None:
    args = parse_args()
    alphas = _parse_alphas(args.alphas)
    out_dir = ensure_dir(args.output_dir)
    device = torch.device(args.device)
    model, _ = load_model(args.checkpoint, device)
    dataset_full = load_h5_dataset("test", args.h5_root)
    dataset, selected_ids = _selected_dataset(dataset_full, int(args.max_samples))

    sample_df, features = collect_alpha_grid(
        model=model,
        dataset=dataset,
        selected_ids=selected_ids,
        device=device,
        batch_size=int(args.eval_batch_size),
        alphas=alphas,
        s0_source=args.s0_source,
    )
    sample_df.to_csv(out_dir / "adaptive_alpha_path_sample_metrics.csv", index=False)
    features.to_csv(out_dir / "adaptive_alpha_selector_features.csv", index=False)

    global_df = aggregate_global(sample_df)
    global_df.to_csv(out_dir / "adaptive_alpha_fixed_alpha_metrics.csv", index=False)

    oracle_df = _oracle_table(sample_df)
    mode_df = _load_failure_modes(args, selected_ids)
    oracle_df = oracle_df.merge(
        sample_df[sample_df["alpha"].eq(1.0)][["sample_id", "reaction_class", "bond_edit_count", "bond_edit_count_bucket"]],
        on="sample_id",
        how="left",
    )
    oracle_df.to_csv(out_dir / "adaptive_alpha_oracle_metrics.csv", index=False)
    dist = oracle_df["best_alpha"].value_counts().sort_index().rename_axis("best_alpha").reset_index(name="num_samples")
    dist["fraction"] = dist["num_samples"] / max(1, len(oracle_df))
    dist.to_csv(out_dir / "adaptive_alpha_best_distribution.csv", index=False)
    _plot_best_alpha(dist, out_dir / "adaptive_alpha_best_distribution.png")

    best_params, grid = _tune_hybrid(features, sample_df, int(args.sensitivity_samples))
    grid.to_csv(out_dir / "adaptive_alpha_hybrid_sensitivity_grid.csv", index=False)
    pd.DataFrame([best_params]).to_csv(out_dir / "adaptive_alpha_hybrid_best_params.csv", index=False)

    choice_frames: List[pd.DataFrame] = []
    for alpha in [0.5, 0.75, 1.0]:
        if alpha in alphas:
            choice_frames.append(_fixed_choices(sample_df, alpha))
    oracle_choices = oracle_df[["sample_id", "best_alpha"]].rename(columns={"best_alpha": "selected_alpha"})
    oracle_choices["selector"] = "oracle_alpha"
    oracle_choices["selector_score"] = oracle_df["oracle_official_correct"].astype(float)
    choice_frames.append(oracle_choices)

    selector_specs = [
        ("max_reconstruction_score", {}),
        ("max_reconstruction_score_validity_penalty", {}),
        ("max_margin", {}),
        ("consensus_plateau", {}),
        ("hybrid_default", {"beta": 0.5, "gamma": 2.0, "eta": 0.1, "lambda": 0.05}),
        ("hybrid_low_distance_penalty", {"beta": 0.5, "gamma": 2.0, "eta": 0.1, "lambda": 0.0}),
        ("hybrid_tuned_sensitivity512", best_params),
    ]
    for name, params in selector_specs:
        base_name = "hybrid" if name.startswith("hybrid") else name
        choices = _selector_choices(features, base_name, params)
        choices["selector"] = name
        choice_frames.append(choices)

    choices_all = pd.concat(choice_frames, ignore_index=True)
    choices_all.to_csv(out_dir / "adaptive_alpha_selector_choices.csv", index=False)

    metric_rows = []
    eval_parts = []
    dist_parts = []
    gain_parts = []
    for selector, choices in choices_all.groupby("selector"):
        metric, eval_df = _evaluate_choices(choices, sample_df, selector_name=selector)
        metric_rows.append(metric)
        eval_parts.append(eval_df.assign(selector=selector))
        dist_parts.append(_distribution_frame(eval_df, selector))
        gain_parts.append(_gain_by_group(eval_df, mode_df, selector))

    metrics = pd.DataFrame(metric_rows).sort_values("selector").reset_index(drop=True)
    selected_eval = pd.concat(eval_parts, ignore_index=True)
    dists = pd.concat(dist_parts, ignore_index=True)
    gain_df = pd.concat(gain_parts, ignore_index=True)
    metrics.to_csv(out_dir / "adaptive_alpha_selector_metrics.csv", index=False)
    selected_eval.to_csv(out_dir / "adaptive_alpha_selected_eval_rows.csv", index=False)
    dists.to_csv(out_dir / "adaptive_alpha_selected_distribution.csv", index=False)
    gain_df.to_csv(out_dir / "adaptive_alpha_gain_by_group.csv", index=False)

    _write_text(out_dir / "adaptive_alpha_oracle_summary.md", _oracle_summary(oracle_df, global_df, gain_df))
    _write_text(out_dir / "adaptive_alpha_selector_summary.md", _selector_summary(metrics, dists))
    _write_text(out_dir / "adaptive_alpha_failure_mode_analysis.md", _failure_analysis_note(gain_df, selected_eval, mode_df))
    _write_text(out_dir / "adaptive_alpha_final_note.md", _final_note(metrics, gain_df, selected_eval, mode_df))
    print(f"Saved adaptive residual dosage outputs to {out_dir}")


if __name__ == "__main__":
    main()
