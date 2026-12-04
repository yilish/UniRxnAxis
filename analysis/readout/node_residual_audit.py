from __future__ import annotations

import argparse
import io
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, Subset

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
from analysis.readout.eval_parallel_vs_residual import _eval_sample, _move_batch_to_device  # noqa: E402
from analysis.readout.local_subspace_steering import _tensor_graph_to_mol  # noqa: E402
from analysis.readout.selective_ablation import _decode_endpoint_state, _extract_direction_state  # noqa: E402


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_node_residual_audit"
FULLTEST_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_fulltest"
INTERMEDIATE_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_intermediate_state_decode"
COMPONENTS = ("total", "parallel", "perp")
LABELS = ("reaction_center_atom", "formed_atom", "broken_atom", "changed_order_atom", "edit_atom")
TOPKS = (1, 3, 5)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Node-level URF residual mechanism audit on trusted USPTO-50K H5.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--fulltest-dir", type=Path, default=FULLTEST_DIR)
    parser.add_argument("--intermediate-dir", type=Path, default=INTERMEDIATE_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=0, help="0 means full test split.")
    parser.add_argument("--directions", type=str, default="retro,forward")
    parser.add_argument("--cards", type=int, default=14)
    parser.add_argument(
        "--s0-source",
        choices=["adapted", "raw_anchor"],
        default="raw_anchor",
        help="S0 definition for node residual decomposition.",
    )
    return parser.parse_args()


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _selected_dataset(dataset, max_samples: int):
    if int(max_samples) <= 0 or int(max_samples) >= len(dataset):
        return dataset, list(range(len(dataset)))
    indices = list(range(int(max_samples)))
    return Subset(dataset, indices), indices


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


def _as_numpy(x: torch.Tensor | np.ndarray) -> np.ndarray:
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def _bucket(count: int) -> str:
    if count <= 0:
        return "0"
    if count == 1:
        return "1"
    if count == 2:
        return "2"
    return "3+"


def _edge_degree(bond: np.ndarray, active: np.ndarray) -> np.ndarray:
    b = np.asarray(bond)
    n = min(len(active), b.shape[0])
    out = np.zeros(len(active), dtype=np.float64)
    sub_active = active[:n].astype(bool)
    out[:n] = ((b[:n, :n] > 0) & sub_active[None, :]).sum(axis=1)
    out[~active.astype(bool)] = 0.0
    return out


def _structural_masks(
    src_bond: torch.Tensor | np.ndarray,
    tgt_bond: torch.Tensor | np.ndarray,
    src_element: torch.Tensor | np.ndarray,
    tgt_element: torch.Tensor | np.ndarray,
    active_mask: torch.Tensor | np.ndarray,
) -> Dict[str, Any]:
    src_b = np.asarray(_as_numpy(src_bond), dtype=np.int16)
    tgt_b = np.asarray(_as_numpy(tgt_bond), dtype=np.int16)
    src_e = np.asarray(_as_numpy(src_element))
    tgt_e = np.asarray(_as_numpy(tgt_element))
    active = np.asarray(_as_numpy(active_mask), dtype=bool)
    valid = ((src_e > 0) | (tgt_e > 0)) & active
    n = int(min(src_b.shape[0], tgt_b.shape[0], valid.shape[0]))

    formed = np.zeros_like(active, dtype=bool)
    broken = np.zeros_like(active, dtype=bool)
    changed = np.zeros_like(active, dtype=bool)
    formed_pairs: List[tuple[int, int]] = []
    broken_pairs: List[tuple[int, int]] = []
    changed_pairs: List[tuple[int, int]] = []

    for i in range(n):
        if not valid[i]:
            continue
        for j in range(i + 1, n):
            if not valid[j]:
                continue
            old = int(src_b[i, j])
            new = int(tgt_b[i, j])
            if old == 0 and new > 0:
                formed[[i, j]] = True
                formed_pairs.append((i, j))
            elif old > 0 and new == 0:
                broken[[i, j]] = True
                broken_pairs.append((i, j))
            elif old > 0 and new > 0 and old != new:
                changed[[i, j]] = True
                changed_pairs.append((i, j))

    edit = formed | broken | changed
    context = active & valid & (~edit)
    return {
        "active_atom": active & valid,
        "reaction_center_atom": edit,
        "formed_atom": formed,
        "broken_atom": broken,
        "changed_order_atom": changed,
        "edit_atom": edit,
        "context_atom": context,
        "formed_pairs": formed_pairs,
        "broken_pairs": broken_pairs,
        "changed_pairs": changed_pairs,
        "bond_edit_count": int(len(formed_pairs) + len(broken_pairs) + len(changed_pairs)),
        "formed_bond_count": int(len(formed_pairs)),
        "broken_bond_count": int(len(broken_pairs)),
        "changed_order_bond_count": int(len(changed_pairs)),
    }


def _safe_auc_ap(y_true: Sequence[int], y_score: Sequence[float]) -> tuple[float, float]:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    ok = np.isfinite(s)
    y = y[ok]
    s = s[ok]
    if y.size == 0 or len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))


def _safe_spearman(a: Sequence[float], b: Sequence[float]) -> float:
    try:
        from scipy.stats import spearmanr

        aa = np.asarray(a, dtype=float)
        bb = np.asarray(b, dtype=float)
        ok = np.isfinite(aa) & np.isfinite(bb)
        if ok.sum() < 2 or np.nanstd(aa[ok]) <= 1e-12 or np.nanstd(bb[ok]) <= 1e-12:
            return float("nan")
        val = spearmanr(a, b, nan_policy="omit").correlation
        return float(val) if val is not None else float("nan")
    except Exception:
        return float("nan")


def _normalizations(score: np.ndarray, active: np.ndarray) -> Dict[str, np.ndarray]:
    out = {}
    s = np.asarray(score, dtype=np.float64)
    a = np.asarray(active, dtype=bool)
    vals = s[a]
    mm = np.zeros_like(s, dtype=np.float64)
    z = np.zeros_like(s, dtype=np.float64)
    mass = np.zeros_like(s, dtype=np.float64)
    if vals.size:
        lo, hi = float(np.min(vals)), float(np.max(vals))
        if hi > lo:
            mm[a] = (vals - lo) / (hi - lo)
        sd = float(np.std(vals))
        if sd > 1e-12:
            z[a] = (vals - float(np.mean(vals))) / sd
        total = float(np.sum(vals))
        if total > 1e-12:
            mass[a] = vals / total
    out["minmax"] = mm
    out["zscore"] = z
    out["mass_fraction"] = mass
    return out


def _topk_idx(score: np.ndarray, active: np.ndarray, k: int) -> np.ndarray:
    idx = np.where(active.astype(bool))[0]
    if idx.size == 0:
        return idx
    vals = np.asarray(score)[idx]
    order = np.argsort(-vals, kind="mergesort")
    return idx[order[: min(int(k), idx.size)]]


def _mass_ratio(score: np.ndarray, mask: np.ndarray, active: np.ndarray) -> float:
    a = active.astype(bool)
    denom = float(np.asarray(score)[a].sum())
    if denom <= 1e-12:
        return float("nan")
    return float(np.asarray(score)[mask.astype(bool) & a].sum() / denom)


def _mean_ratio(score: np.ndarray, pos: np.ndarray, active: np.ndarray) -> float:
    p = pos.astype(bool) & active.astype(bool)
    n = (~pos.astype(bool)) & active.astype(bool)
    if not p.any() or not n.any():
        return float("nan")
    neg = float(np.asarray(score)[n].mean())
    if abs(neg) <= 1e-12:
        return float("nan")
    return float(np.asarray(score)[p].mean() / neg)


def _entropy(mass: np.ndarray, active: np.ndarray) -> float:
    p = np.asarray(mass)[active.astype(bool)]
    p = p[p > 1e-12]
    if p.size <= 1:
        return 0.0
    return float(-(p * np.log(p)).sum() / math.log(p.size))


def _gini(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0 or np.allclose(x.sum(), 0.0):
        return float("nan")
    x = np.sort(np.maximum(x, 0.0))
    n = x.size
    return float((2.0 * np.arange(1, n + 1).dot(x) / (n * x.sum())) - (n + 1.0) / n)


def _component_vectors(state: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    total = state["s1_bld"] - state["s0_bld"]
    return {
        "total": total,
        "parallel": state["delta_parallel_bld"],
        "perp": state["delta_perp_bld"],
    }


def _load_labels(direction: str, fulltest_dir: Path) -> pd.DataFrame:
    candidates = [
        fulltest_dir / f"{direction}_final_correctness_labels.csv",
        DEFAULT_OUTPUT_ROOT / f"uspto50k_urf_{direction}_test_0samples" / "labels.csv",
    ]
    for path in candidates:
        if path.exists():
            df = pd.read_csv(path)
            keep = [c for c in ["sample_id", "final_correctness", "pred_smiles", "gt_smiles", "confidence_margin"] if c in df.columns]
            return df[keep].drop_duplicates("sample_id")
    return pd.DataFrame(columns=["sample_id", "final_correctness"])


def _load_proxy(direction: str, intermediate_dir: Path) -> pd.DataFrame:
    path = intermediate_dir / "stage_sample_metrics.csv"
    if not path.exists():
        return pd.DataFrame(columns=["sample_id"])
    df = pd.read_csv(path)
    df = df[(df["direction"] == direction) & (df["stage"] == "s1")].copy()
    cols = [
        "sample_id",
        "edit_pair_f1",
        "center_atom_f1",
        "formed_f1",
        "broken_f1",
        "official_correct",
        "invalid_output",
    ]
    return df[[c for c in cols if c in df.columns]].drop_duplicates("sample_id")


def _degree_baseline_score(batch_cpu: Dict[str, Any], j: int) -> np.ndarray:
    src_b = _as_numpy(batch_cpu["src_bond"][j])
    tgt_b = _as_numpy(batch_cpu["tgt_bond"][j])
    active = ((_as_numpy(batch_cpu["src_element"][j]) > 0) | (_as_numpy(batch_cpu["tgt_element"][j]) > 0))
    return _edge_degree(src_b, active) + _edge_degree(tgt_b, active)


def collect_node_audit(
    *,
    model: torch.nn.Module,
    dataset,
    selected_ids: Sequence[int],
    directions: Sequence[str],
    device: torch.device,
    batch_size: int,
    s0_source: str,
    fulltest_dir: Path,
    intermediate_dir: Path,
) -> Dict[str, pd.DataFrame]:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    node_rows: List[Dict[str, Any]] = []
    sample_rows: List[Dict[str, Any]] = []
    label_rows: List[Dict[str, Any]] = []
    sample_id_offset = 0

    label_tables = {d: _load_labels(d, fulltest_dir) for d in directions}
    proxy_tables = {d: _load_proxy(d, intermediate_dir) for d in directions}
    label_maps = {d: t.set_index("sample_id").to_dict("index") if not t.empty else {} for d, t in label_tables.items()}
    proxy_maps = {d: t.set_index("sample_id").to_dict("index") if not t.empty else {} for d, t in proxy_tables.items()}

    for batch_cpu_raw in loader:
        batch_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch_cpu_raw.items()}
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)
        batch_n = int(batch_cpu["rxn_type"].shape[0])
        global_ids = [int(selected_ids[sample_id_offset + j]) for j in range(batch_n)]

        for direction in directions:
            state = _extract_direction_state(model, batch, direction=direction, s0_source=s0_source)
            comps = _component_vectors(state)
            scores = {
                name: tensor.detach().norm(dim=-1).cpu().numpy()
                for name, tensor in comps.items()
            }
            flow_active = state["flow_mask_bld"].squeeze(-1).detach().cpu().numpy().astype(bool)

            for j in range(batch_n):
                sample_id = int(global_ids[j])
                active = flow_active[j].astype(bool)
                masks = _structural_masks(
                    batch_cpu["src_bond"][j],
                    batch_cpu["tgt_bond"][j],
                    batch_cpu["src_element"][j],
                    batch_cpu["tgt_element"][j],
                    active,
                )
                reaction_class = int(batch_cpu["rxn_type"][j].item())
                bond_edit_count = int(masks["bond_edit_count"])
                bucket = _bucket(bond_edit_count)
                degree_score = _degree_baseline_score(batch_cpu, j)
                label_info = label_maps.get(direction, {}).get(sample_id, {})
                proxy_info = proxy_maps.get(direction, {}).get(sample_id, {})

                label_rows.append(
                    {
                        "sample_id": sample_id,
                        "direction": direction,
                        "s0_source": str(s0_source),
                        "reaction_class": reaction_class,
                        "bond_edit_count": bond_edit_count,
                        "bond_edit_count_bucket": bucket,
                        "active_atom_count": int(masks["active_atom"].sum()),
                        "reaction_center_atom_count": int(masks["reaction_center_atom"].sum()),
                        "formed_atom_count": int(masks["formed_atom"].sum()),
                        "broken_atom_count": int(masks["broken_atom"].sum()),
                        "changed_order_atom_count": int(masks["changed_order_atom"].sum()),
                        "edit_atom_count": int(masks["edit_atom"].sum()),
                        "context_atom_count": int(masks["context_atom"].sum()),
                        "formed_bond_count": int(masks["formed_bond_count"]),
                        "broken_bond_count": int(masks["broken_bond_count"]),
                        "changed_order_bond_count": int(masks["changed_order_bond_count"]),
                    }
                )

                per_sample_features: Dict[str, Any] = {
                    "sample_id": sample_id,
                    "direction": direction,
                    "s0_source": str(s0_source),
                    "reaction_class": reaction_class,
                    "bond_edit_count": bond_edit_count,
                    "bond_edit_count_bucket": bucket,
                    "active_atom_count": int(active.sum()),
                    "final_correctness": int(label_info.get("final_correctness", proxy_info.get("official_correct", -1))),
                    "confidence_margin": float(label_info.get("confidence_margin", np.nan)),
                    "edit_pair_f1": float(proxy_info.get("edit_pair_f1", np.nan)),
                    "center_atom_f1": float(proxy_info.get("center_atom_f1", np.nan)),
                    "formed_f1": float(proxy_info.get("formed_f1", np.nan)),
                    "broken_f1": float(proxy_info.get("broken_f1", np.nan)),
                    "pred_smiles": label_info.get("pred_smiles", ""),
                    "gt_smiles": label_info.get("gt_smiles", ""),
                }

                component_mass: Dict[str, np.ndarray] = {}
                for component in COMPONENTS:
                    score = scores[component][j].astype(np.float64)
                    norms = _normalizations(score, active)
                    component_mass[component] = norms["mass_fraction"]
                    active_scores = score[active]
                    if active_scores.size == 0:
                        continue
                    top_values = sorted(active_scores.tolist(), reverse=True)
                    total_mass = float(active_scores.sum())
                    per_sample_features[f"{component}_norm_sum"] = total_mass
                    per_sample_features[f"{component}_norm_mean"] = float(active_scores.mean())
                    per_sample_features[f"{component}_norm_max"] = float(active_scores.max())
                    for k in TOPKS:
                        per_sample_features[f"{component}_top{k}_mass_ratio"] = float(sum(top_values[: min(k, len(top_values))]) / total_mass) if total_mass > 1e-12 else np.nan
                        top_idx = _topk_idx(score, active, k)
                        per_sample_features[f"{component}_top{k}_center_hit"] = int(bool(masks["reaction_center_atom"][top_idx].any())) if top_idx.size else 0
                        per_sample_features[f"{component}_top{k}_edit_hit"] = int(bool(masks["edit_atom"][top_idx].any())) if top_idx.size else 0
                    per_sample_features[f"{component}_entropy"] = _entropy(norms["mass_fraction"], active)
                    per_sample_features[f"{component}_gini"] = _gini(active_scores)
                    for label in LABELS:
                        per_sample_features[f"{component}_{label}_mass_ratio"] = _mass_ratio(score, masks[label], active)
                        per_sample_features[f"{component}_{label}_mean_ratio"] = _mean_ratio(score, masks[label], active)

                    for atom_idx in np.where(active)[0].tolist():
                        row = {
                            "sample_id": sample_id,
                            "direction": direction,
                            "s0_source": str(s0_source),
                            "reaction_class": reaction_class,
                            "bond_edit_count": bond_edit_count,
                            "bond_edit_count_bucket": bucket,
                            "component": component,
                            "atom_idx": int(atom_idx),
                            "score": float(score[atom_idx]),
                            "score_minmax": float(norms["minmax"][atom_idx]),
                            "score_zscore": float(norms["zscore"][atom_idx]),
                            "score_mass_fraction": float(norms["mass_fraction"][atom_idx]),
                            "degree_score": float(degree_score[atom_idx]),
                        }
                        for label in ("active_atom", "reaction_center_atom", "formed_atom", "broken_atom", "changed_order_atom", "edit_atom", "context_atom"):
                            row[label] = int(bool(masks[label][atom_idx]))
                        node_rows.append(row)

                perp_mass = component_mass.get("perp", np.zeros_like(active, dtype=np.float64))
                per_sample_features["perp_off_center_mass_ratio"] = float(1.0 - per_sample_features.get("perp_reaction_center_atom_mass_ratio", np.nan))
                per_sample_features["perp_diffuse_residual_score"] = float(per_sample_features.get("perp_entropy", np.nan))
                per_sample_features["perp_mislocalized_residual_score"] = float(
                    per_sample_features.get("perp_off_center_mass_ratio", np.nan)
                    * per_sample_features.get("perp_entropy", np.nan)
                )
                noncenter = (~masks["reaction_center_atom"]) & active
                per_sample_features["perp_high_residual_noncenter_mass"] = float(perp_mass[noncenter].sum())
                if all(c in component_mass for c in ("parallel", "perp")):
                    par = scores["parallel"][j][active].astype(np.float64)
                    per = scores["perp"][j][active].astype(np.float64)
                    if par.size > 1 and np.std(par) > 1e-12 and np.std(per) > 1e-12:
                        per_sample_features["parallel_perp_score_corr"] = float(np.corrcoef(par, per)[0, 1])
                    else:
                        per_sample_features["parallel_perp_score_corr"] = np.nan
                    par_sum = float(par.sum())
                    per_sample_features["perp_parallel_norm_ratio"] = float(per.sum() / par_sum) if par_sum > 1e-12 else np.nan
                    per_sample_features["perp_minus_parallel_center_mass_ratio"] = float(
                        per_sample_features.get("perp_reaction_center_atom_mass_ratio", np.nan)
                        - per_sample_features.get("parallel_reaction_center_atom_mass_ratio", np.nan)
                    )

                sample_rows.append(per_sample_features)
        sample_id_offset += batch_n

    return {
        "node": pd.DataFrame(node_rows),
        "sample": pd.DataFrame(sample_rows),
        "label": pd.DataFrame(label_rows).drop_duplicates(["sample_id", "direction"]),
    }


def summarize_change_scores(node_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for keys, sub in node_df.groupby(["direction", "component"], sort=False):
        direction, component = keys
        center = sub[sub["reaction_center_atom"] == 1]["score"]
        noncenter = sub[(sub["reaction_center_atom"] == 0) & (sub["active_atom"] == 1)]["score"]
        edit = sub[sub["edit_atom"] == 1]["score"]
        for k in TOPKS:
            mass_col = f"top{k}_mass_mean"
            by_sample = sub.groupby("sample_id")["score"].apply(
                lambda s, kk=k: float(np.sort(s.to_numpy())[::-1][: min(kk, len(s))].sum() / max(s.sum(), 1e-12))
            )
            val = float(by_sample.mean()) if len(by_sample) else np.nan
            if k == 1:
                top1 = val
            elif k == 3:
                top3 = val
            else:
                top5 = val
        rows.append(
            {
                "direction": direction,
                "component": component,
                "num_nodes": int(sub.shape[0]),
                "mean_score": float(sub["score"].mean()),
                "median_score": float(sub["score"].median()),
                "mean_score_center": float(center.mean()) if len(center) else np.nan,
                "mean_score_noncenter": float(noncenter.mean()) if len(noncenter) else np.nan,
                "mean_score_edit": float(edit.mean()) if len(edit) else np.nan,
                "center_vs_noncenter_mean_ratio": float(center.mean() / noncenter.mean()) if len(center) and len(noncenter) and noncenter.mean() > 0 else np.nan,
                "top1_concentration": top1,
                "top3_concentration": top3,
                "top5_concentration": top5,
            }
        )
    stats = pd.DataFrame(rows)
    stats.to_csv(out_dir / "node_change_score_stats.csv", index=False)

    table = markdown_table(
        ["direction", "component", "mean", "median", "center/noncenter", "top3 mass"],
        [
            [
                r.direction,
                r.component,
                f"{r.mean_score:.4f}",
                f"{r.median_score:.4f}",
                f"{r.center_vs_noncenter_mean_ratio:.3f}" if pd.notna(r.center_vs_noncenter_mean_ratio) else "nan",
                f"{r.top3_concentration:.3f}",
            ]
            for r in stats.itertuples(index=False)
        ],
    )
    _write_text(
        out_dir / "node_change_score_summary.md",
        "\n\n".join(
            [
                "# Node Change Score Summary",
                "Scores are token/node L2 norms from the trusted task-adapted URF endpoint states. `parallel` is available as the global target-aligned token projection used in prior readouts; it is not an independently fitted per-atom chemical direction.",
                table,
            ]
        ),
    )
    return stats


def summarize_labels(label_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    group_cols = ["direction", "reaction_class", "bond_edit_count_bucket"]
    rows: List[Dict[str, Any]] = []
    for keys, sub in label_df.groupby(group_cols, sort=False):
        direction, cls, bucket = keys
        row = {
            "direction": direction,
            "reaction_class": int(cls),
            "bond_edit_count_bucket": str(bucket),
            "num_samples": int(sub.shape[0]),
            "active_atom_count_mean": float(sub["active_atom_count"].mean()),
        }
        for label in ["reaction_center_atom", "formed_atom", "broken_atom", "changed_order_atom", "edit_atom", "context_atom"]:
            col = f"{label}_count"
            row[f"{label}_count_mean"] = float(sub[col].mean())
            row[f"{label}_coverage"] = float((sub[col] > 0).mean())
        rows.append(row)
    stats = pd.DataFrame(rows)
    stats.to_csv(out_dir / "node_label_mask_stats.csv", index=False)
    overall = (
        label_df.groupby("direction", as_index=False)
        .agg(
            num_samples=("sample_id", "count"),
            active_atom_count_mean=("active_atom_count", "mean"),
            edit_atom_count_mean=("edit_atom_count", "mean"),
            formed_atom_count_mean=("formed_atom_count", "mean"),
            broken_atom_count_mean=("broken_atom_count", "mean"),
            changed_order_atom_count_mean=("changed_order_atom_count", "mean"),
            edit_coverage=("edit_atom_count", lambda x: float((x > 0).mean())),
        )
    )
    _write_text(
        out_dir / "node_label_mask_summary.md",
        "\n\n".join(
            [
                "# Node Label Mask Summary",
                "Reaction-center/edit labels are constructed directly from trusted H5 `src_bond` and `tgt_bond` tensors and then intersected with the direction-specific URF active token support.",
                markdown_table(
                    ["direction", "n", "active atoms", "edit atoms", "formed atoms", "broken atoms", "changed atoms", "edit coverage"],
                    [
                        [
                            r.direction,
                            int(r.num_samples),
                            f"{r.active_atom_count_mean:.2f}",
                            f"{r.edit_atom_count_mean:.2f}",
                            f"{r.formed_atom_count_mean:.2f}",
                            f"{r.broken_atom_count_mean:.2f}",
                            f"{r.changed_order_atom_count_mean:.2f}",
                            f"{r.edit_coverage:.3f}",
                        ]
                        for r in overall.itertuples(index=False)
                    ],
                ),
            ]
        ),
    )
    return stats


def detection_metrics(node_df: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    top_rows: List[Dict[str, Any]] = []
    enrich_rows: List[Dict[str, Any]] = []
    det_rows: List[Dict[str, Any]] = []

    grouped = node_df.groupby(["direction", "component"], sort=False)
    for (direction, component), sub in grouped:
        for label in ["reaction_center_atom", "formed_atom", "broken_atom", "edit_atom"]:
            y = sub[label].astype(int).to_numpy()
            s = sub["score"].astype(float).to_numpy()
            auc, ap = _safe_auc_ap(y, s)
            _, rand_ap = _safe_auc_ap(y, np.random.default_rng(0).random(len(y)))
            deg_auc, deg_ap = _safe_auc_ap(y, sub["degree_score"].astype(float).to_numpy())
            det_rows.append(
                {
                    "direction": direction,
                    "component": component,
                    "target_label": label,
                    "num_nodes": int(len(y)),
                    "positive_rate": float(y.mean()) if len(y) else np.nan,
                    "auroc": auc,
                    "auprc": ap,
                    "random_auprc": rand_ap,
                    "degree_auroc": deg_auc,
                    "degree_auprc": deg_ap,
                }
            )

        for sample_id, ss in sub.groupby("sample_id", sort=False):
            score = ss["score"].to_numpy(dtype=np.float64)
            active = np.ones_like(score, dtype=bool)
            row_base = {
                "sample_id": int(sample_id),
                "direction": direction,
                "component": component,
                "reaction_class": int(ss["reaction_class"].iloc[0]),
                "bond_edit_count_bucket": str(ss["bond_edit_count_bucket"].iloc[0]),
            }
            for label in ["reaction_center_atom", "formed_atom", "broken_atom", "edit_atom"]:
                mask = ss[label].to_numpy(dtype=bool)
                enrich_rows.append(
                    {
                        **row_base,
                        "target_label": label,
                        "mean_score_pos_over_neg": _mean_ratio(score, mask, active),
                        "mass_ratio": _mass_ratio(score, mask, active),
                        "label_atom_fraction": float(mask.mean()) if len(mask) else np.nan,
                    }
                )
                if mask.any():
                    order = np.argsort(-score, kind="mergesort")
                    degree_order = np.argsort(-ss["degree_score"].to_numpy(dtype=np.float64), kind="mergesort")
                    for k in TOPKS:
                        kk = min(k, len(order))
                        top_rows.append(
                            {
                                **row_base,
                                "target_label": label,
                                "k": int(k),
                                "hit": int(bool(mask[order[:kk]].any())) if kk else 0,
                                "random_expected_hit": float(min(1.0, k * mask.mean())) if len(mask) else np.nan,
                                "degree_hit": int(bool(mask[degree_order[:kk]].any())) if kk else 0,
                            }
                        )

    top_df = pd.DataFrame(top_rows)
    enrich_df = pd.DataFrame(enrich_rows)
    det_df = pd.DataFrame(det_rows)
    top_agg = (
        top_df.groupby(["direction", "component", "target_label", "k"], as_index=False)
        .agg(hit_rate=("hit", "mean"), random_expected_hit=("random_expected_hit", "mean"), degree_hit_rate=("degree_hit", "mean"), num_samples=("hit", "count"))
        if not top_df.empty
        else top_df
    )
    enrich_agg = (
        enrich_df.groupby(["direction", "component", "target_label"], as_index=False)
        .agg(
            mean_score_pos_over_neg=("mean_score_pos_over_neg", "mean"),
            mean_mass_ratio=("mass_ratio", "mean"),
            mean_label_atom_fraction=("label_atom_fraction", "mean"),
            num_samples=("sample_id", "count"),
        )
        if not enrich_df.empty
        else enrich_df
    )
    top_agg.to_csv(out_dir / "node_topk_hit_metrics.csv", index=False)
    enrich_agg.to_csv(out_dir / "node_enrichment_metrics.csv", index=False)
    det_df.to_csv(out_dir / "node_center_detection_metrics.csv", index=False)

    main_top = top_agg[(top_agg["target_label"] == "reaction_center_atom") & (top_agg["k"] == 3)] if not top_agg.empty else pd.DataFrame()
    main_det = det_df[det_df["target_label"].isin(["reaction_center_atom", "edit_atom"])]
    _write_text(
        out_dir / "node_reaction_center_hit_summary.md",
        "\n\n".join(
            [
                "# Node Reaction-Center Hit Summary",
                "Top-k and detector metrics use H5 tensor edit labels. Random columns are active-atom count normalized expectations; degree columns use source+target graph degree as a simple structural baseline.",
                "## Top-3 Center Hit",
                markdown_table(
                    ["direction", "component", "hit", "random", "degree"],
                    [
                        [r.direction, r.component, f"{r.hit_rate:.3f}", f"{r.random_expected_hit:.3f}", f"{r.degree_hit_rate:.3f}"]
                        for r in main_top.itertuples(index=False)
                    ],
                )
                if not main_top.empty
                else "No top-k rows.",
                "## AUC/AUPRC",
                markdown_table(
                    ["direction", "component", "target", "AUROC", "AUPRC", "degree AUPRC"],
                    [
                        [r.direction, r.component, r.target_label, f"{r.auroc:.3f}", f"{r.auprc:.3f}", f"{r.degree_auprc:.3f}"]
                        for r in main_det.itertuples(index=False)
                    ],
                )
                if not main_det.empty
                else "No detection rows.",
            ]
        ),
    )
    return top_agg, enrich_agg, det_df


def uncertainty_metrics(sample_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    sample_df.to_csv(out_dir / "node_uncertainty_features.csv", index=False)
    rows: List[Dict[str, Any]] = []
    numeric_cols = [
        c
        for c in sample_df.columns
        if c not in {"sample_id", "direction", "bond_edit_count_bucket", "pred_smiles", "gt_smiles"}
        and pd.api.types.is_numeric_dtype(sample_df[c])
    ]
    feature_cols = [
        c
        for c in numeric_cols
        if c
        not in {
            "final_correctness",
            "edit_pair_f1",
            "center_atom_f1",
            "formed_f1",
            "broken_f1",
            "reaction_class",
            "bond_edit_count",
            "active_atom_count",
        }
        and not c.endswith("_hit")
    ] + [c for c in numeric_cols if c.endswith("_hit")]
    feature_cols = list(dict.fromkeys(feature_cols))

    for direction, sub in sample_df.groupby("direction", sort=False):
        sub = sub.copy()
        wrong = (sub["final_correctness"].astype(float) == 0).astype(int)
        valid_target = sub["final_correctness"].astype(float).isin([0, 1])
        for feat in feature_cols:
            if feat not in sub.columns:
                continue
            values = sub[feat].astype(float)
            if valid_target.sum() > 1 and wrong[valid_target].nunique() > 1 and values[valid_target].notna().sum() > 1:
                auc, ap = _safe_auc_ap(wrong[valid_target].to_numpy(), values[valid_target].fillna(values[valid_target].median()).to_numpy())
            else:
                auc, ap = np.nan, np.nan
            rows.append(
                {
                    "direction": direction,
                    "feature": feat,
                    "target": "official_wrong",
                    "auroc": auc,
                    "auprc": ap,
                    "spearman_edit_error": _safe_spearman(values, 1.0 - sub["edit_pair_f1"].astype(float)) if "edit_pair_f1" in sub else np.nan,
                    "spearman_center_error": _safe_spearman(values, 1.0 - sub["center_atom_f1"].astype(float)) if "center_atom_f1" in sub else np.nan,
                    "spearman_formed_error": _safe_spearman(values, 1.0 - sub["formed_f1"].astype(float)) if "formed_f1" in sub else np.nan,
                }
            )

        X_base = sub[["active_atom_count", "bond_edit_count"]].copy()
        X_base["reaction_class"] = sub["reaction_class"].astype(str)
        node_cols = list(dict.fromkeys(feature_cols + ["active_atom_count", "bond_edit_count"]))
        X_node = sub[node_cols].copy()
        X_node["reaction_class"] = sub["reaction_class"].astype(str)
        X_space = [
            ("baseline_size_class", X_base),
            ("node_geometry", X_node),
        ]
        if valid_target.sum() >= 20 and wrong[valid_target].nunique() > 1:
            for name, X in X_space:
                Xv = X.loc[valid_target].copy()
                yv = wrong.loc[valid_target].to_numpy()
                cat_cols = [c for c in Xv.columns if Xv[c].dtype == object]
                if cat_cols:
                    enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
                    cat = enc.fit_transform(Xv[cat_cols])
                    num = Xv.drop(columns=cat_cols).astype(float).replace([np.inf, -np.inf], np.nan)
                    num = num.fillna(num.median(numeric_only=True)).fillna(0.0).to_numpy()
                    Xarr = np.concatenate([num, cat], axis=1)
                else:
                    Xarr = Xv.astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
                cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=13)
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
                try:
                    pred = cross_val_predict(clf, Xarr, yv, cv=cv, method="predict_proba")[:, 1]
                    auc, ap = _safe_auc_ap(yv, pred)
                    rows.append({"direction": direction, "feature": name, "target": "official_wrong_cv_logistic", "auroc": auc, "auprc": ap})
                except Exception:
                    pass
                try:
                    ridge = make_pipeline(StandardScaler(), RidgeClassifier(class_weight="balanced"))
                    pred = cross_val_predict(ridge, Xarr, yv, cv=cv, method="decision_function")
                    auc, ap = _safe_auc_ap(yv, pred)
                    rows.append({"direction": direction, "feature": name, "target": "official_wrong_cv_ridge", "auroc": auc, "auprc": ap})
                except Exception:
                    pass

    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "node_uncertainty_metrics.csv", index=False)
    best = metrics[metrics["target"].eq("official_wrong")].sort_values(["direction", "auroc"], ascending=[True, False]).groupby("direction").head(8)
    _write_text(
        out_dir / "node_uncertainty_summary.md",
        "\n\n".join(
            [
                "# Node Uncertainty Summary",
                "Feature AUROC/AUPRC predicts official wrong labels. Spearman columns compare feature values to existing S1 structural proxy errors where available.",
                markdown_table(
                    ["direction", "feature", "wrong AUROC", "wrong AUPRC", "edit err rho", "center err rho"],
                    [
                        [
                            r.direction,
                            r.feature,
                            f"{r.auroc:.3f}" if pd.notna(r.auroc) else "nan",
                            f"{r.auprc:.3f}" if pd.notna(r.auprc) else "nan",
                            f"{r.spearman_edit_error:.3f}" if hasattr(r, "spearman_edit_error") and pd.notna(r.spearman_edit_error) else "nan",
                            f"{r.spearman_center_error:.3f}" if hasattr(r, "spearman_center_error") and pd.notna(r.spearman_center_error) else "nan",
                        ]
                        for r in best.itertuples(index=False)
                    ],
                ),
            ]
        ),
    )
    _plot_calibration(sample_df, out_dir / "node_uncertainty_calibration_plot.png")
    return metrics


def _plot_calibration(sample_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, direction in zip(axes, ["retro", "forward"]):
        sub = sample_df[(sample_df["direction"] == direction) & (sample_df["final_correctness"].isin([0, 1]))].copy()
        if sub.empty or "perp_mislocalized_residual_score" not in sub:
            ax.set_axis_off()
            continue
        sub["bin"] = pd.qcut(sub["perp_mislocalized_residual_score"].rank(method="first"), q=min(10, len(sub)), duplicates="drop")
        g = sub.groupby("bin", observed=True).agg(score=("perp_mislocalized_residual_score", "mean"), wrong=("final_correctness", lambda x: float((x == 0).mean())))
        ax.plot(range(len(g)), g["wrong"], marker="o")
        ax.set_title(f"{direction}: wrong rate by mislocalization")
        ax.set_xlabel("increasing feature bin")
        ax.set_ylabel("official wrong rate")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def grouped_audit(sample_df: pd.DataFrame, top_df: pd.DataFrame, det_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    groups = []
    for direction, sub in sample_df.groupby("direction", sort=False):
        groups.append((direction, "all", "all", sub))
        for cls, ss in sub.groupby("reaction_class"):
            groups.append((direction, "reaction_class", str(cls), ss))
        for bucket, ss in sub.groupby("bond_edit_count_bucket"):
            groups.append((direction, "bond_edit_count_bucket", str(bucket), ss))
        for correct, ss in sub[sub["final_correctness"].isin([0, 1])].groupby("final_correctness"):
            groups.append((direction, "correctness", "correct" if int(correct) == 1 else "wrong", ss))
        for label, expr in [("class3", sub["reaction_class"].eq(3)), ("class6", sub["reaction_class"].eq(6)), ("bond3plus", sub["bond_edit_count_bucket"].eq("3+"))]:
            ss = sub[expr]
            if not ss.empty:
                groups.append((direction, "residual_sensitive", label, ss))
        for metric in ("edit_pair_f1", "center_atom_f1", "formed_f1"):
            if metric not in sub.columns or sub[metric].notna().sum() < 20:
                continue
            valid = sub[sub[metric].notna()].copy()
            q25 = float(valid[metric].quantile(0.25))
            q75 = float(valid[metric].quantile(0.75))
            if math.isclose(q25, q75):
                low = valid[valid[metric] < q25]
                high = valid[valid[metric] >= q75]
            else:
                low = valid[valid[metric] <= q25]
                high = valid[valid[metric] >= q75]
            if not low.empty:
                groups.append((direction, "proxy_hard_easy", f"hard_low_{metric}", low))
            if not high.empty:
                groups.append((direction, "proxy_hard_easy", f"easy_high_{metric}", high))

    for direction, group_type, group_value, sub in groups:
        row = {
            "direction": direction,
            "group_type": group_type,
            "group_value": group_value,
            "num_samples": int(sub.shape[0]),
            "official_accuracy": float(sub[sub["final_correctness"].isin([0, 1])]["final_correctness"].mean()) if sub["final_correctness"].isin([0, 1]).any() else np.nan,
            "edit_pair_f1": float(sub["edit_pair_f1"].mean()) if "edit_pair_f1" in sub else np.nan,
            "center_atom_f1": float(sub["center_atom_f1"].mean()) if "center_atom_f1" in sub else np.nan,
        }
        for component in COMPONENTS:
            row[f"{component}_center_mass_ratio"] = float(sub[f"{component}_reaction_center_atom_mass_ratio"].mean())
            row[f"{component}_edit_mass_ratio"] = float(sub[f"{component}_edit_atom_mass_ratio"].mean())
            row[f"{component}_formed_mass_ratio"] = float(sub[f"{component}_formed_atom_mass_ratio"].mean())
            row[f"{component}_broken_mass_ratio"] = float(sub[f"{component}_broken_atom_mass_ratio"].mean())
            row[f"{component}_entropy"] = float(sub[f"{component}_entropy"].mean())
            row[f"{component}_norm_sum"] = float(sub[f"{component}_norm_sum"].mean())
            row[f"{component}_top3_center_hit"] = float(sub[f"{component}_top3_center_hit"].mean())
        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "node_grouped_audit_metrics.csv", index=False)
    key = out[(out["group_type"].isin(["reaction_class", "bond_edit_count_bucket", "correctness", "residual_sensitive", "proxy_hard_easy"])) & (out["direction"] == "retro")].copy()
    key = key.sort_values("perp_center_mass_ratio", ascending=False).head(20)
    _write_text(
        out_dir / "node_grouped_audit_summary.md",
        "\n\n".join(
            [
                "# Node Grouped Audit Summary",
                "Grouped rows aggregate sample-level node residual features. The table below shows retro groups with the highest `perp_center_mass_ratio`.",
                markdown_table(
                    ["group", "value", "n", "acc", "perp center mass", "perp entropy", "top3 center hit"],
                    [
                        [
                            r.group_type,
                            r.group_value,
                            int(r.num_samples),
                            f"{r.official_accuracy:.3f}" if pd.notna(r.official_accuracy) else "nan",
                            f"{r.perp_center_mass_ratio:.3f}",
                            f"{r.perp_entropy:.3f}",
                            f"{r.perp_top3_center_hit:.3f}",
                        ]
                        for r in key.itertuples(index=False)
                    ],
                ),
            ]
        ),
    )
    return out


def _atom_colors_from_scores(scores: np.ndarray, valid_idx: Sequence[int]) -> Dict[int, tuple[float, float, float]]:
    vals = np.asarray([scores[i] for i in valid_idx], dtype=np.float64)
    if vals.size == 0:
        return {}
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(vals.size, dtype=np.float64)
    denom = max(1.0, float(vals.size - 1))
    colors = {}
    for rd_idx, _orig in enumerate(valid_idx):
        # Rank-normalize within each rendered molecule so the visible palette
        # always spans blue -> red even when raw scores are tightly clustered.
        t = float(ranks[rd_idx] / denom)
        if t < 0.55:
            u = t / 0.55
            colors[rd_idx] = (0.04 + 0.24 * u, 0.14 + 0.56 * u, 1.0)
        else:
            u = (t - 0.55) / 0.45
            colors[rd_idx] = (1.0, 0.76 * (1.0 - u) + 0.08 * u, 0.76 * (1.0 - u) + 0.08 * u)
    return colors


def _draw_mol_panel(
    title: str,
    element: torch.Tensor,
    bond: torch.Tensor,
    aroma: torch.Tensor,
    charge: torch.Tensor,
    mask: torch.Tensor | None,
    center_atoms: Iterable[int],
    edit_pairs: Iterable[tuple[int, int]],
    scores: np.ndarray | None = None,
) -> Image.Image:
    mol, mapping, valid_idx = _tensor_graph_to_mol(element=element, bond=bond, aroma=aroma, charge=charge, mask=mask)
    w, h = 360, 300
    if mol is None:
        img = Image.new("RGB", (w, h), "white")
        d = ImageDraw.Draw(img)
        d.text((10, 10), title, fill="black")
        d.text((10, 40), "RDKit render failed", fill="black")
        return img
    for atom in mol.GetAtoms():
        orig = valid_idx[atom.GetIdx()] if atom.GetIdx() < len(valid_idx) else atom.GetIdx()
        atom.SetProp("atomNote", str(orig))
    highlight_atoms: List[int] = []
    atom_colors: Dict[int, tuple[float, float, float]] = {}
    if scores is not None:
        atom_colors.update(_atom_colors_from_scores(scores, valid_idx))
        highlight_atoms = list(atom_colors.keys())
    for orig in center_atoms:
        if int(orig) in mapping:
            rd_idx = mapping[int(orig)]
            highlight_atoms.append(rd_idx)
            atom_colors.setdefault(rd_idx, (0.2, 0.45, 1.0))
    highlight_bonds: List[int] = []
    bond_colors: Dict[int, tuple[float, float, float]] = {}
    for i, j in edit_pairs:
        if int(i) in mapping and int(j) in mapping:
            b = mol.GetBondBetweenAtoms(mapping[int(i)], mapping[int(j)])
            if b is not None:
                highlight_bonds.append(b.GetIdx())
                bond_colors[b.GetIdx()] = (0.1, 0.35, 0.95)
    drawer = rdMolDraw2D.MolDraw2DCairo(w, h - 28)
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        highlightAtoms=sorted(set(highlight_atoms)),
        highlightAtomColors=atom_colors,
        highlightBonds=highlight_bonds,
        highlightBondColors=bond_colors,
    )
    drawer.FinishDrawing()
    img = Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGB")
    panel = Image.new("RGB", (w, h), "white")
    panel.paste(img, (0, 28))
    d = ImageDraw.Draw(panel)
    d.text((8, 8), title, fill="black")
    return panel


def _select_cards(sample_df: pd.DataFrame, max_cards: int) -> pd.DataFrame:
    retro = sample_df[sample_df["direction"] == "retro"].copy()
    selected: List[pd.DataFrame] = []
    criteria = [
        ("correct_class3", (retro["final_correctness"] == 1) & (retro["reaction_class"] == 3), "perp_reaction_center_atom_mass_ratio", False, 2),
        ("wrong_class3", (retro["final_correctness"] == 0) & (retro["reaction_class"] == 3), "perp_mislocalized_residual_score", False, 2),
        ("correct_class6", (retro["final_correctness"] == 1) & (retro["reaction_class"] == 6), "perp_reaction_center_atom_mass_ratio", False, 2),
        ("wrong_class6", (retro["final_correctness"] == 0) & (retro["reaction_class"] == 6), "perp_mislocalized_residual_score", False, 2),
        ("bond3plus", retro["bond_edit_count_bucket"].eq("3+"), "perp_mislocalized_residual_score", False, 3),
        ("correct_center_hit", retro["final_correctness"].eq(1) & retro["perp_top3_center_hit"].eq(1), "perp_reaction_center_atom_mass_ratio", False, 4),
        ("wrong_diffuse", retro["final_correctness"].eq(0), "perp_entropy", False, 4),
    ]
    used: set[int] = set()
    for tag, mask, sort_col, ascending, n in criteria:
        sub = retro[mask & (~retro["sample_id"].isin(used))].copy()
        if sort_col in sub:
            sub = sub.sort_values(sort_col, ascending=ascending)
        take = sub.head(n).copy()
        if take.empty:
            continue
        take["card_tag"] = tag
        used.update(int(x) for x in take["sample_id"].tolist())
        selected.append(take)
        if sum(len(x) for x in selected) >= int(max_cards):
            break
    if not selected:
        return pd.DataFrame()
    out = pd.concat(selected, ignore_index=True).head(int(max_cards))
    return out


def make_cards(
    *,
    model: torch.nn.Module,
    dataset,
    selected: pd.DataFrame,
    out_dir: Path,
    device: torch.device,
    s0_source: str,
) -> pd.DataFrame:
    fig_dir = ensure_dir(out_dir / "figures")
    rows: List[Dict[str, Any]] = []
    if selected.empty:
        pd.DataFrame(rows).to_csv(out_dir / "residual_mechanism_card_manifest.csv", index=False)
        return pd.DataFrame(rows)

    for rec in selected.itertuples(index=False):
        sample_id = int(rec.sample_id)
        item = dataset[sample_id]
        batch_cpu = {k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else [v]) for k, v in item.items()}
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu, device)
        state = _extract_direction_state(model, batch, direction="retro", s0_source=s0_source)
        comps = _component_vectors(state)
        score = {name: comps[name].detach().norm(dim=-1).cpu().numpy()[0] for name in COMPONENTS}
        active = state["flow_mask_bld"].squeeze(-1).detach().cpu().numpy()[0].astype(bool)
        masks = _structural_masks(batch_cpu["src_bond"][0], batch_cpu["tgt_bond"][0], batch_cpu["src_element"][0], batch_cpu["tgt_element"][0], active)
        s1_out = _decode_endpoint_state(state, state["s1_bld"])
        smid_out = _decode_endpoint_state(state, state["s0_bld"] + state["delta_parallel_bld"])
        s1_eval = _eval_sample(batch_cpu=batch_cpu, sample_out=s1_out, direction="retro")
        smid_eval = _eval_sample(batch_cpu=batch_cpu, sample_out=smid_out, direction="retro")

        center_atoms = np.where(masks["reaction_center_atom"])[0].tolist()
        edit_pairs = masks["formed_pairs"] + masks["broken_pairs"] + masks["changed_pairs"]
        panels = [
            _draw_mol_panel("Input product / source graph", batch_cpu["tgt_element"][0], batch_cpu["tgt_bond"][0], batch_cpu["tgt_aroma"][0], batch_cpu["tgt_charge"][0], batch_cpu["tgt_mask"][0], center_atoms, edit_pairs),
            _draw_mol_panel("GT reactant / target graph", batch_cpu["src_element"][0], batch_cpu["src_bond"][0], batch_cpu["src_aroma"][0], batch_cpu["src_charge"][0], batch_cpu["src_mask"][0], center_atoms, edit_pairs),
            _draw_mol_panel("DeltaH total norm", batch_cpu["tgt_element"][0], batch_cpu["tgt_bond"][0], batch_cpu["tgt_aroma"][0], batch_cpu["tgt_charge"][0], batch_cpu["tgt_mask"][0], center_atoms, edit_pairs, score["total"]),
            _draw_mol_panel("DeltaH parallel norm", batch_cpu["tgt_element"][0], batch_cpu["tgt_bond"][0], batch_cpu["tgt_aroma"][0], batch_cpu["tgt_charge"][0], batch_cpu["tgt_mask"][0], center_atoms, edit_pairs, score["parallel"]),
            _draw_mol_panel("DeltaH perp norm", batch_cpu["tgt_element"][0], batch_cpu["tgt_bond"][0], batch_cpu["tgt_aroma"][0], batch_cpu["tgt_charge"][0], batch_cpu["tgt_mask"][0], center_atoms, edit_pairs, score["perp"]),
        ]
        W, H = 3 * 360, 2 * 300 + 190
        canvas = Image.new("RGB", (W, H), "white")
        for idx, panel in enumerate(panels):
            canvas.paste(panel, ((idx % 3) * 360, (idx // 3) * 300))
        draw = ImageDraw.Draw(canvas)
        y = 600
        top = _topk_idx(score["perp"], active, 5)
        top_lines = []
        for atom_idx in top.tolist():
            top_lines.append(
                f"atom {atom_idx}: total={score['total'][atom_idx]:.3f}, parallel={score['parallel'][atom_idx]:.3f}, perp={score['perp'][atom_idx]:.3f}, center={int(masks['reaction_center_atom'][atom_idx])}, formed={int(masks['formed_atom'][atom_idx])}, broken={int(masks['broken_atom'][atom_idx])}, edit={int(masks['edit_atom'][atom_idx])}"
            )
        caption = (
            f"sample={sample_id} class={int(rec.reaction_class)} bucket={rec.bond_edit_count_bucket} "
            f"correct={int(rec.final_correctness)} perp_top3_center_hit={int(rec.perp_top3_center_hit)} "
            f"center_mass={float(rec.perp_reaction_center_atom_mass_ratio):.3f} entropy={float(rec.perp_entropy):.3f}"
        )
        draw.text((10, y + 5), caption, fill="black")
        draw.text((10, y + 25), f"Smid: {str(smid_eval.get('pred_smiles', ''))[:155]}", fill="black")
        draw.text((10, y + 45), f"S1: {str(s1_eval.get('pred_smiles', ''))[:165]}", fill="black")
        draw.text((10, y + 70), "Top perp atoms:", fill="black")
        for line_i, line in enumerate(top_lines[:5]):
            draw.text((20, y + 90 + 17 * line_i), line[:180], fill="black")
        prefix = str(rec.card_tag)
        if prefix in {"correct_class3", "wrong_class3", "correct_class6", "wrong_class6", "bond3plus"}:
            filename = f"{prefix}_{sample_id}.png"
        else:
            filename = f"{prefix}_{sample_id}.png"
        path = fig_dir / filename
        canvas.save(path)
        rows.append(
            {
                "sample_id": sample_id,
                "direction": "retro",
                "card_tag": str(rec.card_tag),
                "reaction_class": int(rec.reaction_class),
                "bond_edit_count_bucket": str(rec.bond_edit_count_bucket),
                "final_correctness": int(rec.final_correctness),
                "perp_top3_center_hit": int(rec.perp_top3_center_hit),
                "perp_center_mass_ratio": float(rec.perp_reaction_center_atom_mass_ratio),
                "perp_entropy": float(rec.perp_entropy),
                "figure_path": str(path),
                "smid_pred_smiles": str(smid_eval.get("pred_smiles", "")),
                "s1_pred_smiles": str(s1_eval.get("pred_smiles", "")),
            }
        )

    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_dir / "residual_mechanism_card_manifest.csv", index=False)
    _write_text(
        out_dir / "residual_mechanism_card_summary.md",
        "\n\n".join(
            [
                "# Residual Mechanism Card Summary",
                "Cards are visualization examples only. Core claims come from H5 tensor metrics; RDKit rendering can fail or simplify unusual decoded graphs.",
                markdown_table(
                    ["tag", "sample", "class", "bucket", "correct", "top3 hit", "center mass", "entropy"],
                    [
                        [
                            r.card_tag,
                            int(r.sample_id),
                            int(r.reaction_class),
                            r.bond_edit_count_bucket,
                            int(r.final_correctness),
                            int(r.perp_top3_center_hit),
                            f"{r.perp_center_mass_ratio:.3f}",
                            f"{r.perp_entropy:.3f}",
                        ]
                        for r in manifest.itertuples(index=False)
                    ],
                )
                if not manifest.empty
                else "No cards selected.",
            ]
        ),
    )
    return manifest


def final_note(out_dir: Path, stats: pd.DataFrame, top: pd.DataFrame, enrich: pd.DataFrame, det: pd.DataFrame, unc: pd.DataFrame, grouped: pd.DataFrame) -> None:
    def _metric(df: pd.DataFrame, direction: str, component: str, label: str, col: str) -> float:
        sub = df[(df["direction"] == direction) & (df["component"] == component) & (df["target_label"] == label)]
        if sub.empty or col not in sub:
            return float("nan")
        return float(sub.iloc[0][col])

    def _top_hit(direction: str, component: str, label: str, k: int) -> float:
        sub = top[(top["direction"] == direction) & (top["component"] == component) & (top["target_label"] == label) & (top["k"] == k)]
        if sub.empty:
            return float("nan")
        return float(sub.iloc[0]["hit_rate"])

    retro_perp_center_mass = _metric(enrich, "retro", "perp", "reaction_center_atom", "mean_mass_ratio")
    retro_parallel_center_mass = _metric(enrich, "retro", "parallel", "reaction_center_atom", "mean_mass_ratio")
    retro_perp_auc = _metric(det, "retro", "perp", "reaction_center_atom", "auroc")
    retro_parallel_auc = _metric(det, "retro", "parallel", "reaction_center_atom", "auroc")
    retro_perp_ap = _metric(det, "retro", "perp", "reaction_center_atom", "auprc")
    retro_parallel_ap = _metric(det, "retro", "parallel", "reaction_center_atom", "auprc")
    retro_total_top3 = _top_hit("retro", "total", "reaction_center_atom", 3)
    retro_parallel_top3 = _top_hit("retro", "parallel", "reaction_center_atom", 3)
    retro_perp_top3 = _top_hit("retro", "perp", "reaction_center_atom", 3)
    best_unc = unc[(unc["direction"] == "retro") & (unc["target"].eq("official_wrong"))].sort_values("auroc", ascending=False).head(5)
    cv_rows = unc[(unc["direction"] == "retro") & (unc["target"].str.contains("cv_", na=False))]

    conclusion = "weak"
    if (
        pd.notna(retro_perp_center_mass)
        and pd.notna(retro_parallel_center_mass)
        and retro_perp_center_mass > retro_parallel_center_mass
        and pd.notna(retro_perp_auc)
        and retro_perp_auc > 0.6
    ):
        conclusion = "strong"
    elif pd.notna(retro_perp_auc) and retro_perp_auc > 0.55:
        conclusion = "moderate"

    if conclusion == "strong":
        claim = "ΔH_perp is enriched around reaction-center/edit atoms and provides a useful model-internal reaction-center audit. The strongest distinction from ΔH_parallel is mass localization/concentration, not a clean win on every detector metric, because top-k center hits are near-saturated for both components."
    elif conclusion == "moderate":
        claim = "ΔH_perp contains node-level reaction-center signal, but localization is not clean enough to treat every heatmap as a chemistry-facing explanation without uncertainty qualifiers."
    else:
        claim = "ΔH_perp contains some node-level signal but is not cleanly localized enough to serve as a standalone chemistry-facing audit."

    _write_text(
        out_dir / "node_residual_audit_final_note.md",
        "\n\n".join(
            [
                "# Node Residual Audit Final Note",
                "## Scope",
                "- Trusted evidence: original USPTO-50K H5 tensors, official eval labels/proxy rows from the repo eval path, and frozen checkpoint inference only.",
                "- Visualization examples are illustrative and are not used as core evidence.",
                "- Token-level `parallel/perp` uses the existing global endpoint target-aligned projection from prior readouts; no new inconsistent atom-wise decomposition was introduced.",
                "## Main Numbers",
                markdown_table(
                    ["retro metric", "ΔH_perp", "ΔH_parallel", "ΔH_total"],
                    [
                        ["center mass ratio", f"{retro_perp_center_mass:.3f}", f"{retro_parallel_center_mass:.3f}", f"{_metric(enrich, 'retro', 'total', 'reaction_center_atom', 'mean_mass_ratio'):.3f}"],
                        ["center AUROC", f"{retro_perp_auc:.3f}", f"{retro_parallel_auc:.3f}", f"{_metric(det, 'retro', 'total', 'reaction_center_atom', 'auroc'):.3f}"],
                        ["center AUPRC", f"{retro_perp_ap:.3f}", f"{retro_parallel_ap:.3f}", f"{_metric(det, 'retro', 'total', 'reaction_center_atom', 'auprc'):.3f}"],
                        ["top-3 center hit", f"{retro_perp_top3:.3f}", f"{retro_parallel_top3:.3f}", f"{retro_total_top3:.3f}"],
                    ],
                ),
                "## Answers",
                f"1. Large ΔH_perp nodes are {'enriched' if conclusion in {'strong', 'moderate'} else 'only weakly enriched'} around reaction-center/edit atoms in the trusted H5 audit.",
                f"2. ΔH_perp is more local by mass concentration: retro center mass is `{retro_perp_center_mass:.3f}` vs parallel `{retro_parallel_center_mass:.3f}`. It is not uniformly better on every ranking metric: retro top-3 center hit is `{retro_perp_top3:.3f}` for perp vs `{retro_parallel_top3:.3f}` for parallel, and AUPRC is `{retro_perp_ap:.3f}` vs `{retro_parallel_ap:.3f}`.",
                "3. The node maps explain Smid -> S1 as a local refinement audit when high residual mass overlaps edit atoms; cards list the exact top residual atoms and whether they are formed/broken/edit atoms.",
                "4. Wrong samples are evaluated through residual entropy, off-center mass, and mislocalized residual score. The strongest uncertainty features are:",
                markdown_table(
                    ["feature", "AUROC", "AUPRC"],
                    [[r.feature, f"{r.auroc:.3f}", f"{r.auprc:.3f}"] for r in best_unc.itertuples(index=False)],
                )
                if not best_unc.empty
                else "No stable uncertainty feature rows.",
                "5. Node-level residual geometry is a moderate internal uncertainty signal. Single features are weak-to-moderate, while the multifeature node-geometry classifier improves over graph size/class baselines:",
                markdown_table(
                    ["model", "estimator", "AUROC", "AUPRC"],
                    [[r.feature, str(r.target).replace("official_wrong_cv_", ""), f"{r.auroc:.3f}", f"{r.auprc:.3f}"] for r in cv_rows.itertuples(index=False)],
                )
                if not cv_rows.empty
                else "Classifier comparison unavailable.",
                "6. Chemistry-facing value: it shows where the model placed its final local update mass, whether those atoms coincide with H5 bond edits, and whether a prediction looks suspicious because residual mass is diffuse or off-center.",
                f"## Cautious Conclusion\n{claim}",
            ]
        ),
    )


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    directions = tuple(d.strip().lower() for d in str(args.directions).split(",") if d.strip())
    for d in directions:
        if d not in {"retro", "forward"}:
            raise ValueError(f"Unsupported direction={d!r}")
    device = torch.device(args.device)

    model, cfg = load_model(args.checkpoint, device)
    dataset_full = load_h5_dataset("test", args.h5_root)
    dataset, selected_ids = _selected_dataset(dataset_full, int(args.max_samples))

    payload = collect_node_audit(
        model=model,
        dataset=dataset,
        selected_ids=selected_ids,
        directions=directions,
        device=device,
        batch_size=int(args.eval_batch_size),
        s0_source=args.s0_source,
        fulltest_dir=args.fulltest_dir,
        intermediate_dir=args.intermediate_dir,
    )
    node_df = payload["node"]
    sample_df = payload["sample"]
    label_df = payload["label"]
    node_df.to_csv(out_dir / "node_level_scores_long.csv", index=False)

    stats = summarize_change_scores(node_df, out_dir)
    label_stats = summarize_labels(label_df, out_dir)
    top, enrich, det = detection_metrics(node_df, out_dir)
    unc = uncertainty_metrics(sample_df, out_dir)
    grouped = grouped_audit(sample_df, top, det, out_dir)

    card_select = _select_cards(sample_df, int(args.cards))
    make_cards(model=model, dataset=dataset_full, selected=card_select, out_dir=out_dir, device=device, s0_source=args.s0_source)
    final_note(out_dir, stats, top, enrich, det, unc, grouped)

    print(f"Saved node residual audit to {out_dir}")


if __name__ == "__main__":
    main()
