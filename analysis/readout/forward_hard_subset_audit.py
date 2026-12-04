from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_H5_ROOT,
    DEFAULT_OUTPUT_ROOT,
    ensure_dir,
    load_h5_dataset,
    load_model,
    markdown_table,
)
from analysis.readout.reconstruction_parallel_residual_audit import collect_audit  # noqa: E402


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_forward_hard_subset_audit"
STAGE_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_intermediate_state_decode"
STORY_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_forward_retro_story_audit"
DELTA_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_delta_z_analysis"
NODE_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_node_residual_audit"
FORWARD_TYPICALITY_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_forward_family_program_centroid_audit"
RETRO_RECON_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_reconstruction_parallel_residual_audit"

FOCUS_ALPHAS = [0.0, 0.25, 0.5, 1.0, 2.0]
METRICS = ["official_correct", "edit_pair_f1", "formed_f1", "center_atom_f1"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Forward hard-subset saturation/control audit.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--stage-dir", type=Path, default=STAGE_DIR)
    parser.add_argument("--story-dir", type=Path, default=STORY_DIR)
    parser.add_argument("--delta-dir", type=Path, default=DELTA_DIR)
    parser.add_argument("--node-dir", type=Path, default=NODE_DIR)
    parser.add_argument("--forward-typicality-dir", type=Path, default=FORWARD_TYPICALITY_DIR)
    parser.add_argument("--retro-reconstruction-dir", type=Path, default=RETRO_RECON_DIR)
    parser.add_argument("--batch-size", type=int, default=80)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-decoder-edge", action="store_true")
    parser.add_argument("--decoder-edge-directions", type=str, default="forward,retro")
    return parser.parse_args()


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size <= 0:
        return pd.DataFrame()
    return pd.read_csv(path, **kwargs)


def _safe_spearman(x: Sequence[float], y: Sequence[float]) -> tuple[float, float]:
    from scipy.stats import spearmanr

    a = pd.to_numeric(pd.Series(x), errors="coerce").to_numpy(dtype=np.float64)
    b = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy(dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < 3 or float(np.nanstd(a[mask])) <= 0.0 or float(np.nanstd(b[mask])) <= 0.0:
        return float("nan"), float("nan")
    r, p = spearmanr(a[mask], b[mask])
    return float(r), float(p)


def _qbin(s: pd.Series, prefix: str, q: int = 4) -> pd.Series:
    vals = pd.to_numeric(s, errors="coerce")
    ranked = vals.rank(method="first")
    try:
        bins = pd.qcut(ranked, q=q, labels=[f"{prefix}_q{i + 1}" for i in range(q)])
        return bins.astype(str)
    except Exception:
        return pd.Series([f"{prefix}_all"] * len(s), index=s.index)


def _variant_wide(variant_df: pd.DataFrame) -> pd.DataFrame:
    df = variant_df[variant_df["direction"].astype(str).eq("forward")].copy()
    df["variant_norm"] = df["variant"].replace({"no_update": "s0", "parallel_only": "smid", "full": "s1"})
    piv = df.pivot_table(
        index=["sample_id", "reaction_class", "bond_edit_count", "bond_edit_count_bucket"],
        columns="variant_norm",
        values=METRICS,
        aggfunc="first",
    )
    piv.columns = [f"{stage}_{metric}" for metric, stage in piv.columns]
    out = piv.reset_index()
    for metric in METRICS:
        smid = f"smid_{metric}"
        s1 = f"s1_{metric}"
        if smid in out and s1 in out:
            out[f"residual_gain_{metric}"] = out[s1] - out[smid]
    return out


def _node_center_mass(node_dir: Path) -> pd.DataFrame:
    path = node_dir / "node_level_scores_long.csv"
    df = _read_csv(
        path,
        usecols=[
            "sample_id",
            "direction",
            "component",
            "score_mass_fraction",
            "reaction_center_atom",
        ],
    )
    if df.empty:
        return pd.DataFrame(columns=["sample_id", "perp_center_mass_ratio"])
    sub = df[
        df["direction"].astype(str).eq("forward")
        & df["component"].astype(str).eq("perp")
        & pd.to_numeric(df["reaction_center_atom"], errors="coerce").eq(1)
    ].copy()
    return (
        sub.groupby("sample_id", as_index=False)
        .agg(perp_center_mass_ratio=("score_mass_fraction", "sum"))
    )


def _typicality_features(path: Path) -> pd.DataFrame:
    df = _read_csv(path / "family_program_typicality_sample_metrics.csv")
    if df.empty:
        return pd.DataFrame(columns=["sample_id"])
    sub = df[
        df["direction"].astype(str).eq("forward")
        & df["object"].astype(str).eq("delta_z_parallel")
        & df["label_type"].astype(str).isin(["reaction_class", "reaction_class_bond_edit_count_bucket"])
    ].copy()
    keep = [
        "sample_id",
        "label_type",
        "program_atypicality",
        "program_typicality_cosine",
        "nearest_centroid_correct",
    ]
    sub = sub[[c for c in keep if c in sub.columns]]
    wide = sub.pivot_table(index="sample_id", columns="label_type", values="program_atypicality", aggfunc="first")
    wide = wide.rename(
        columns={
            "reaction_class": "program_atypicality_class",
            "reaction_class_bond_edit_count_bucket": "program_atypicality_class_bond",
        }
    ).reset_index()
    return wide


def _build_sample_frame(args: argparse.Namespace) -> pd.DataFrame:
    variant_path = args.story_dir / "cache" / "forward_parallel_residual_subset_5007.csv"
    variant = _read_csv(variant_path)
    if variant.empty:
        raise FileNotFoundError(f"Missing full forward variant cache: {variant_path}")
    base = _variant_wide(variant)
    delta = _read_csv(args.delta_dir / "delta_z_metrics.csv")
    delta = delta[delta["direction"].astype(str).eq("forward")].copy()
    if not delta.empty:
        delta["delta_z_perp_parallel_norm_ratio"] = pd.to_numeric(delta["delta_perp_norm"], errors="coerce") / pd.to_numeric(delta["aligned_progress"], errors="coerce").abs().clip(lower=1e-8)
        base = base.merge(
            delta[["sample_id", "cosine_alignment", "delta_norm", "aligned_progress", "delta_perp_norm", "delta_z_perp_parallel_norm_ratio"]],
            on="sample_id",
            how="left",
        )
    node = _node_center_mass(args.node_dir)
    if not node.empty:
        base = base.merge(node, on="sample_id", how="left")
    typ = _typicality_features(args.forward_typicality_dir)
    if not typ.empty:
        base = base.merge(typ, on="sample_id", how="left")
    base["reaction_class_bond_edit_count_bucket"] = base["reaction_class"].astype(str) + "|" + base["bond_edit_count_bucket"].astype(str)
    return base


def _subset_masks(sample: pd.DataFrame, decoder_conf: pd.DataFrame | None = None) -> Dict[str, pd.Series]:
    masks: Dict[str, pd.Series] = {
        "all_forward": pd.Series(True, index=sample.index),
        "s0_incorrect": sample["s0_official_correct"].eq(0),
        "smid_incorrect": sample["smid_official_correct"].eq(0),
        "s0_incorrect_s1_correct": sample["s0_official_correct"].eq(0) & sample["s1_official_correct"].eq(1),
        "smid_incorrect_s1_correct": sample["smid_official_correct"].eq(0) & sample["s1_official_correct"].eq(1),
        "high_bond_edit_count_3plus": sample["bond_edit_count_bucket"].astype(str).eq("3+"),
    }
    for col, name in [
        ("smid_edit_pair_f1", "low_smid_edit_f1_bottom_quartile"),
        ("smid_center_atom_f1", "low_smid_center_f1_bottom_quartile"),
    ]:
        q25 = float(pd.to_numeric(sample[col], errors="coerce").quantile(0.25))
        masks[name] = pd.to_numeric(sample[col], errors="coerce").le(q25)
    for col, name in [
        ("program_atypicality_class", "high_atypicality_class_top_quartile"),
        ("program_atypicality_class_bond", "high_atypicality_class_bond_top_quartile"),
    ]:
        if col in sample:
            q75 = float(pd.to_numeric(sample[col], errors="coerce").quantile(0.75))
            masks[name] = pd.to_numeric(sample[col], errors="coerce").ge(q75)
    if decoder_conf is not None and not decoder_conf.empty:
        merged = sample[["sample_id"]].merge(decoder_conf, on="sample_id", how="left")
        q25 = float(pd.to_numeric(merged["smid_edit_score_margin"], errors="coerce").quantile(0.25))
        masks["low_decoder_confidence_bottom_quartile"] = pd.to_numeric(merged["smid_edit_score_margin"], errors="coerce").le(q25)
    return masks


def _subset_summary(sample: pd.DataFrame, masks: Dict[str, pd.Series]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for name, mask in masks.items():
        sub = sample[mask.fillna(False)].copy()
        row: Dict[str, Any] = {"subset": name, "num_samples": int(len(sub))}
        if sub.empty:
            rows.append(row)
            continue
        for stage in ("s0", "smid", "s1"):
            row[f"{stage}_official"] = float(sub[f"{stage}_official_correct"].mean())
        for metric in METRICS:
            row[f"residual_gain_{metric}"] = float(sub[f"residual_gain_{metric}"].mean())
        row["delta_z_perp_norm_mean"] = float(sub["delta_perp_norm"].mean()) if "delta_perp_norm" in sub else float("nan")
        row["delta_z_perp_parallel_norm_ratio_mean"] = float(sub["delta_z_perp_parallel_norm_ratio"].mean()) if "delta_z_perp_parallel_norm_ratio" in sub else float("nan")
        row["perp_center_mass_ratio_mean"] = float(sub["perp_center_mass_ratio"].mean()) if "perp_center_mass_ratio" in sub else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def _distribution_tables(sample: pd.DataFrame, masks: Dict[str, pd.Series]) -> tuple[pd.DataFrame, pd.DataFrame]:
    cls_rows: List[Dict[str, Any]] = []
    bond_rows: List[Dict[str, Any]] = []
    for name, mask in masks.items():
        sub = sample[mask.fillna(False)]
        denom = max(1, len(sub))
        for value, count in sub["reaction_class"].value_counts().sort_index().items():
            cls_rows.append({"subset": name, "reaction_class": str(value), "count": int(count), "fraction": float(count / denom)})
        for value, count in sub["bond_edit_count_bucket"].astype(str).value_counts().sort_index().items():
            bond_rows.append({"subset": name, "bond_edit_count_bucket": str(value), "count": int(count), "fraction": float(count / denom)})
    return pd.DataFrame(cls_rows), pd.DataFrame(bond_rows)


def _group_curves(sample: pd.DataFrame) -> pd.DataFrame:
    df = sample.copy()
    df["smid_edit_f1_bin"] = _qbin(df["smid_edit_pair_f1"], "smid_edit_f1")
    df["smid_center_f1_bin"] = _qbin(df["smid_center_atom_f1"], "smid_center_f1")
    if "program_atypicality_class" in df:
        df["program_atypicality_class_bin"] = _qbin(df["program_atypicality_class"], "atyp_class")
    if "program_atypicality_class_bond" in df:
        df["program_atypicality_class_bond_bin"] = _qbin(df["program_atypicality_class_bond"], "atyp_class_bond")

    specs = [
        ("reaction_class", "reaction_class"),
        ("bond_edit_count_bucket", "bond_edit_count_bucket"),
        ("reaction_class_x_bond_edit_count", "reaction_class_bond_edit_count_bucket"),
        ("smid_edit_f1_bin", "smid_edit_f1_bin"),
        ("smid_center_f1_bin", "smid_center_f1_bin"),
        ("program_atypicality_class_bin", "program_atypicality_class_bin"),
        ("program_atypicality_class_bond_bin", "program_atypicality_class_bond_bin"),
    ]
    rows: List[Dict[str, Any]] = []
    for group_type, col in specs:
        if col not in df:
            continue
        for value, sub in df.groupby(col, dropna=False):
            if len(sub) == 0:
                continue
            rows.append(
                {
                    "group_type": group_type,
                    "group_value": str(value),
                    "n": int(len(sub)),
                    "smid_official": float(sub["smid_official_correct"].mean()),
                    "s1_official": float(sub["s1_official_correct"].mean()),
                    "residual_gain_official": float(sub["residual_gain_official_correct"].mean()),
                    "residual_gain_edit_f1": float(sub["residual_gain_edit_pair_f1"].mean()),
                    "residual_gain_formed_f1": float(sub["residual_gain_formed_f1"].mean()),
                    "residual_gain_center_f1": float(sub["residual_gain_center_atom_f1"].mean()),
                    "delta_z_perp_norm_mean": float(sub["delta_perp_norm"].mean()) if "delta_perp_norm" in sub else float("nan"),
                    "delta_z_perp_parallel_norm_ratio_mean": float(sub["delta_z_perp_parallel_norm_ratio"].mean()) if "delta_z_perp_parallel_norm_ratio" in sub else float("nan"),
                    "perp_center_mass_ratio_mean": float(sub["perp_center_mass_ratio"].mean()) if "perp_center_mass_ratio" in sub else float("nan"),
                    "program_atypicality_class_mean": float(sub["program_atypicality_class"].mean()) if "program_atypicality_class" in sub else float("nan"),
                    "program_atypicality_class_bond_mean": float(sub["program_atypicality_class_bond"].mean()) if "program_atypicality_class_bond" in sub else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def _correlation_tests(sample: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for metric in ["residual_gain_official_correct", "residual_gain_edit_pair_f1", "residual_gain_center_atom_f1"]:
        r, p = _safe_spearman(1.0 - sample["smid_edit_pair_f1"], sample[metric])
        rows.append({"scope": "sample", "group_type": "sample", "test": f"smid_edit_difficulty_vs_{metric}", "n": int(sample[[metric, "smid_edit_pair_f1"]].dropna().shape[0]), "spearman": r, "p_value": p})
        r, p = _safe_spearman(1.0 - sample["smid_center_atom_f1"], sample[metric])
        rows.append({"scope": "sample", "group_type": "sample", "test": f"smid_center_difficulty_vs_{metric}", "n": int(sample[[metric, "smid_center_atom_f1"]].dropna().shape[0]), "spearman": r, "p_value": p})
    for col in ["program_atypicality_class", "program_atypicality_class_bond"]:
        if col in sample:
            for target in ["delta_perp_norm", "delta_z_perp_parallel_norm_ratio", "residual_gain_official_correct", "residual_gain_edit_pair_f1"]:
                r, p = _safe_spearman(sample[col], sample[target])
                rows.append({"scope": "sample", "group_type": "sample", "test": f"{col}_vs_{target}", "n": int(sample[[col, target]].dropna().shape[0]), "spearman": r, "p_value": p})
    for group_type, sub in groups.groupby("group_type", dropna=False):
        if len(sub) < 3:
            continue
        difficulty = 1.0 - pd.to_numeric(sub["smid_official"], errors="coerce")
        for target in ["residual_gain_official", "residual_gain_edit_f1", "residual_gain_center_f1", "delta_z_perp_norm_mean"]:
            r, p = _safe_spearman(difficulty, sub[target])
            rows.append({"scope": "group", "group_type": str(group_type), "test": f"group_smid_official_difficulty_vs_{target}", "n": int(sub[[target, "smid_official"]].dropna().shape[0]), "spearman": r, "p_value": p})
    return pd.DataFrame(rows)


def _dosage_subset_metrics(args: argparse.Namespace, sample: pd.DataFrame, masks: Dict[str, pd.Series]) -> pd.DataFrame:
    path = args.story_dir / "cache" / "forward_dosage_subset_5007.csv"
    dosage = _read_csv(path)
    if dosage.empty:
        return pd.DataFrame()
    dosage = dosage[dosage["direction"].astype(str).eq("forward") & dosage["alpha"].isin(FOCUS_ALPHAS)].copy()
    rows: List[Dict[str, Any]] = []
    sample_ids = sample[["sample_id"]].copy()
    for name in ["all_forward", "smid_incorrect", "smid_incorrect_s1_correct", "high_bond_edit_count_3plus", "high_atypicality_class_top_quartile", "high_atypicality_class_bond_top_quartile"]:
        if name not in masks:
            continue
        ids = set(sample.loc[masks[name].fillna(False), "sample_id"].astype(int).tolist())
        sub = dosage[dosage["sample_id"].astype(int).isin(ids)]
        for alpha, g in sub.groupby("alpha"):
            rows.append(
                {
                    "subset": name,
                    "alpha": float(alpha),
                    "num_samples": int(g["sample_id"].nunique()),
                    "official_accuracy": float(g["official_correct"].mean()),
                    "edit_f1": float(g["edit_pair_f1"].mean()),
                    "formed_f1": float(g["formed_f1"].mean()),
                    "center_f1": float(g["center_atom_f1"].mean()),
                }
            )
    return pd.DataFrame(rows).sort_values(["subset", "alpha"]).reset_index(drop=True)


def _edge_scope_metrics(edge_df: pd.DataFrame, ids: set[int], direction: str, scope: str) -> Dict[str, Any]:
    sub = edge_df[edge_df["sample_id"].astype(int).isin(ids)] if ids else edge_df.iloc[0:0]
    row: Dict[str, Any] = {"direction": direction, "scope": scope, "num_samples": int(len(ids)), "num_edges": int(len(sub))}
    specs = [
        ("residual_formed_crossing_rate", "decoder_formed_edge", "decoder_formed_present_crossing"),
        ("residual_edit_crossing_rate", "decoder_edit_edge", "decoder_target_crossing"),
        ("wrong_edge_crossing_rate", "non_edit_active_pair", "wrong_edge_residual_crossing"),
        ("competing_edge_suppression_rate", "false_positive_high_score_pair_at_smid", "competing_edge_suppressed"),
    ]
    for out_name, denom_col, numer_col in specs:
        denom = sub[sub[denom_col].eq(1)] if denom_col in sub else pd.DataFrame()
        row[f"{out_name}_numerator"] = int(denom[numer_col].sum()) if (not denom.empty and numer_col in denom) else 0
        row[f"{out_name}_denominator"] = int(len(denom))
        row[out_name] = float(denom[numer_col].mean()) if (not denom.empty and numer_col in denom) else float("nan")
    edit = sub[sub["decoder_edit_edge"].eq(1)] if "decoder_edit_edge" in sub else pd.DataFrame()
    row["residual_raw_edit_score_delta_mean"] = float(edit["delta_residual_score"].mean()) if not edit.empty else float("nan")
    row["residual_edit_target_error_reduction_mean"] = float(edit["residual_target_error_reduction"].mean()) if not edit.empty else float("nan")
    formed = sub[sub["decoder_formed_edge"].eq(1)] if "decoder_formed_edge" in sub else pd.DataFrame()
    row["residual_raw_formed_score_delta_mean"] = float(formed["delta_residual_score"].mean()) if not formed.empty else float("nan")
    row["residual_formed_target_error_reduction_mean"] = float(formed["residual_target_error_reduction"].mean()) if not formed.empty else float("nan")
    return row


def _decoder_confidence_from_payload(stage_df: pd.DataFrame, margin_df: pd.DataFrame) -> pd.DataFrame:
    smid = margin_df[margin_df["stage"].astype(str).eq("smid")][["sample_id", "direction", "edit_score_margin"]].copy()
    smid = smid[smid["direction"].astype(str).eq("forward")]
    return smid.rename(columns={"edit_score_margin": "smid_edit_score_margin"})[["sample_id", "smid_edit_score_margin"]]


def _compute_decoder_edge_metrics(args: argparse.Namespace, sample: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    directions = [x.strip() for x in str(args.decoder_edge_directions).split(",") if x.strip()]
    model, _ = load_model(args.checkpoint, torch.device(args.device))
    dataset = load_h5_dataset("test", args.h5_root)
    selected_ids = list(range(len(dataset)))
    rows: List[Dict[str, Any]] = []
    decoder_conf = pd.DataFrame()
    for direction in directions:
        payload = collect_audit(
            model=model,
            dataset=dataset,
            selected_ids=selected_ids,
            device=torch.device(args.device),
            batch_size=int(args.batch_size),
            directions=[direction],
        )
        edge_df = payload["edge"]
        stage_df = payload["stage_sample"]
        margin_df = pd.DataFrame()
        # Reuse the public sample-margin function through the module namespace to avoid
        # writing the very large edge table. Import lazily to keep the top-level imports small.
        from analysis.readout.reconstruction_parallel_residual_audit import _sample_margin_rows

        s1_sample = payload["sample"]
        margin_df = _sample_margin_rows(edge_df, s1_sample)
        if direction == "forward":
            decoder_conf = _decoder_confidence_from_payload(stage_df, margin_df)

        piv = stage_df.pivot_table(index="sample_id", columns="stage", values="official_correct", aggfunc="first").reset_index()
        all_ids = set(piv["sample_id"].astype(int).tolist())
        hard_ids = set(piv[piv["smid"].eq(0) & piv["s1"].eq(1)]["sample_id"].astype(int).tolist())
        rows.append(_edge_scope_metrics(edge_df, all_ids, direction, f"{direction}_all"))
        rows.append(_edge_scope_metrics(edge_df, hard_ids, direction, f"{direction}_smid_wrong_s1_correct"))
        del payload, edge_df, stage_df, margin_df
        torch.cuda.empty_cache()
    return pd.DataFrame(rows), decoder_conf


def _functional_split_metrics(args: argparse.Namespace) -> pd.DataFrame:
    variant = _read_csv(args.story_dir / "cache" / "forward_parallel_residual_subset_5007.csv")
    if variant.empty:
        return pd.DataFrame()
    rows = []
    for variant_name, sub in variant[variant["direction"].astype(str).eq("forward")].groupby("variant"):
        rows.append(
            {
                "direction": "forward",
                "variant": variant_name,
                "num_samples": int(sub["sample_id"].nunique()),
                "official_accuracy": float(sub["official_correct"].mean()),
                "edit_f1": float(sub["edit_pair_f1"].mean()),
                "formed_f1": float(sub["formed_f1"].mean()),
                "center_f1": float(sub["center_atom_f1"].mean()),
            }
        )
    return pd.DataFrame(rows)


def _summary_md(
    subset: pd.DataFrame,
    corr: pd.DataFrame,
    decoder: pd.DataFrame,
    dosage: pd.DataFrame,
    functional: pd.DataFrame,
) -> str:
    agg = functional.set_index("variant") if not functional.empty else pd.DataFrame()
    hard = subset.set_index("subset") if not subset.empty else pd.DataFrame()
    corr_lookup = corr.set_index("test") if not corr.empty else pd.DataFrame()

    def val(df: pd.DataFrame, idx: str, col: str) -> float:
        try:
            return float(df.loc[idx, col])
        except Exception:
            return float("nan")

    lines = [
        "# Forward Hard-Subset Audit",
        "",
        "Scope: frozen URF K=1 checkpoint on USPTO-50K test (`n=5007`), forward direction only unless a row is explicitly marked retro comparison.",
        "",
        "## Aggregate Saturation",
        "",
        markdown_table(
            ["variant", "n", "official", "edit F1", "formed F1", "center F1"],
            [
                [
                    r.variant,
                    int(r.num_samples),
                    f"{r.official_accuracy:.4f}",
                    f"{r.edit_f1:.4f}",
                    f"{r.formed_f1:.4f}",
                    f"{r.center_f1:.4f}",
                ]
                for r in functional.sort_values("variant").itertuples(index=False)
            ],
        ),
        "",
        f"Aggregate forward is saturated: S0/no_update official `{val(agg, 'no_update', 'official_accuracy'):.4f}`, Smid/parallel_only `{val(agg, 'parallel_only', 'official_accuracy'):.4f}`, full/S1 `{val(agg, 'full', 'official_accuracy'):.4f}`; residual gain full-minus-Smid is `{val(agg, 'full', 'official_accuracy') - val(agg, 'parallel_only', 'official_accuracy'):+.4f}`.",
        "",
        "## Hard-Subset Signal",
        "",
        markdown_table(
            ["subset", "n", "S0", "Smid", "S1", "official gain", "edit gain", "formed gain", "center gain", "perp norm", "perp/parallel"],
            [
                [
                    r.subset,
                    int(r.num_samples),
                    f"{r.s0_official:.4f}" if pd.notna(r.s0_official) else "nan",
                    f"{r.smid_official:.4f}" if pd.notna(r.smid_official) else "nan",
                    f"{r.s1_official:.4f}" if pd.notna(r.s1_official) else "nan",
                    f"{r.residual_gain_official_correct:+.4f}" if pd.notna(r.residual_gain_official_correct) else "nan",
                    f"{r.residual_gain_edit_pair_f1:+.4f}" if pd.notna(r.residual_gain_edit_pair_f1) else "nan",
                    f"{r.residual_gain_formed_f1:+.4f}" if pd.notna(r.residual_gain_formed_f1) else "nan",
                    f"{r.residual_gain_center_atom_f1:+.4f}" if pd.notna(r.residual_gain_center_atom_f1) else "nan",
                    f"{r.delta_z_perp_norm_mean:.5f}" if pd.notna(r.delta_z_perp_norm_mean) else "nan",
                    f"{r.delta_z_perp_parallel_norm_ratio_mean:.5f}" if pd.notna(r.delta_z_perp_parallel_norm_ratio_mean) else "nan",
                ]
                for r in subset.itertuples(index=False)
            ],
        ),
        "",
        "## Tests",
        "",
        f"- Residual gain vs low Smid edit-F1 difficulty, sample Spearman: official `{val(corr_lookup, 'smid_edit_difficulty_vs_residual_gain_official_correct', 'spearman'):.4f}`, edit F1 `{val(corr_lookup, 'smid_edit_difficulty_vs_residual_gain_edit_pair_f1', 'spearman'):.4f}`, center F1 `{val(corr_lookup, 'smid_edit_difficulty_vs_residual_gain_center_atom_f1', 'spearman'):.4f}`.",
        f"- Program atypicality vs `||Delta z_perp||`, sample Spearman: class `{val(corr_lookup, 'program_atypicality_class_vs_delta_perp_norm', 'spearman'):.4f}`, class-bond `{val(corr_lookup, 'program_atypicality_class_bond_vs_delta_perp_norm', 'spearman'):.4f}`.",
    ]
    if not decoder.empty:
        lines.extend(
            [
                "",
                "## Decoder Edge Evidence",
                "",
                markdown_table(
                    ["scope", "n", "edit crossing", "formed crossing", "wrong crossing", "suppression", "edit delta", "edit TER"],
                    [
                        [
                            r.scope,
                            int(r.num_samples),
                            f"{r.residual_edit_crossing_rate:.4f}" if pd.notna(r.residual_edit_crossing_rate) else "nan",
                            f"{r.residual_formed_crossing_rate:.4f}" if pd.notna(r.residual_formed_crossing_rate) else "nan",
                            f"{r.wrong_edge_crossing_rate:.5f}" if pd.notna(r.wrong_edge_crossing_rate) else "nan",
                            f"{r.competing_edge_suppression_rate:.4f}" if pd.notna(r.competing_edge_suppression_rate) else "nan",
                            f"{r.residual_raw_edit_score_delta_mean:+.4f}" if pd.notna(r.residual_raw_edit_score_delta_mean) else "nan",
                            f"{r.residual_edit_target_error_reduction_mean:+.4f}" if pd.notna(r.residual_edit_target_error_reduction_mean) else "nan",
                        ]
                        for r in decoder.itertuples(index=False)
                    ],
                ),
            ]
        )
    if not dosage.empty:
        smid_wrong = dosage[dosage["subset"].eq("smid_incorrect")].sort_values("alpha")
        lines.extend(
            [
                "",
                "## Dosage",
                "",
                "Forward hard subsets show a clearer alpha path than the aggregate, but the absolute number of rescued official cases is small.",
                markdown_table(
                    ["subset", "alpha", "n", "official", "edit F1", "formed F1", "center F1"],
                    [
                        [
                            r.subset,
                            f"{r.alpha:g}",
                            int(r.num_samples),
                            f"{r.official_accuracy:.4f}",
                            f"{r.edit_f1:.4f}",
                            f"{r.formed_f1:.4f}",
                            f"{r.center_f1:.4f}",
                        ]
                        for r in dosage[
                            dosage["subset"].isin(["all_forward", "smid_incorrect", "smid_incorrect_s1_correct", "high_bond_edit_count_3plus", "high_atypicality_class_bond_top_quartile"])
                        ].itertuples(index=False)
                    ],
                ),
            ]
        )
    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            "- Forward aggregate is a saturated/control regime: S0 and Smid are already high under the official forward support policy, and full S1 is slightly lower than Smid in aggregate.",
            "- Hard forward subsets recover weak positive steering: by definition `Smid wrong -> S1 correct` has positive official gain, and low-Smids subsets show larger proxy gains than aggregate.",
            "- Task-difficulty dependence is present mainly in proxy metrics and atypicality/norm correlations, not as a large aggregate official-accuracy effect.",
            "- The supported wording is: `forward is a saturated control regime; hard forward cases weakly recover the same steering pattern.` Use `weakly` and keep the retro result as the primary causal evidence.",
            "- Caveats: forward official correctness uses the accepted oracle-target-support policy; hard subsets can be small; decoder-edge evidence is model-internal score crossing, not calibrated probability; low decoder confidence is margin-proxy based.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)

    functional = _functional_split_metrics(args)
    functional.to_csv(out_dir / "forward_functional_split_metrics.csv", index=False)

    sample = _build_sample_frame(args)
    decoder_edge = pd.DataFrame()
    decoder_conf = pd.DataFrame()
    if not args.skip_decoder_edge:
        decoder_edge, decoder_conf = _compute_decoder_edge_metrics(args, sample)
        decoder_edge.to_csv(out_dir / "forward_decoder_hard_subset_metrics.csv", index=False)
        decoder_conf.to_csv(out_dir / "forward_decoder_confidence_sample_metrics.csv", index=False)

    masks = _subset_masks(sample, decoder_conf)
    subset = _subset_summary(sample, masks)
    subset.to_csv(out_dir / "forward_hard_subset_metrics.csv", index=False)
    cls_dist, bond_dist = _distribution_tables(sample, masks)
    cls_dist.to_csv(out_dir / "forward_hard_subset_reaction_class_distribution.csv", index=False)
    bond_dist.to_csv(out_dir / "forward_hard_subset_bond_edit_distribution.csv", index=False)

    groups = _group_curves(sample)
    groups.to_csv(out_dir / "forward_group_curves.csv", index=False)
    corr = _correlation_tests(sample, groups)
    corr.to_csv(out_dir / "forward_group_correlation_tests.csv", index=False)

    dosage = _dosage_subset_metrics(args, sample, masks)
    dosage.to_csv(out_dir / "forward_dosage_hard_subset_metrics.csv", index=False)

    sample.to_csv(out_dir / "forward_sample_hardness_features.csv", index=False)
    _write_text(
        out_dir / "forward_hard_subset_summary.md",
        _summary_md(subset=subset, corr=corr, decoder=decoder_edge, dosage=dosage, functional=functional),
    )
    print(f"Saved forward hard-subset audit to {out_dir}", flush=True)


if __name__ == "__main__":
    main()

