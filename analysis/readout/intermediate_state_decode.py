from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_OUTPUT_ROOT,
    _direction_keys,
    _smiles_frag_set,
    _split_reaction_smiles,
    ensure_dir,
    load_h5_dataset,
    load_model,
    markdown_table,
)
from analysis.readout.eval_parallel_vs_residual import _eval_sample, _move_batch_to_device  # noqa: E402
from analysis.readout.selective_ablation import _decode_endpoint_state, _extract_direction_state  # noqa: E402


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_intermediate_state_decode"
STAGE_ORDER = ["s0", "smid", "s1"]
STAGE_LABELS = {
    "s0": "S0",
    "smid": "Smid",
    "s1": "S1",
}
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Intermediate-state decode study on trusted USPTO-50K H5.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument(
        "--s0-source",
        choices=["adapted", "raw_anchor"],
        default="raw_anchor",
        help="S0 definition for decomposition states.",
    )
    return parser.parse_args()


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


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


def _stage_endpoint(state: Dict[str, Any], stage_name: str) -> torch.Tensor:
    if stage_name == "s0":
        return state["s0_bld"]
    if stage_name == "smid":
        return state["s0_bld"] + state["delta_parallel_bld"]
    if stage_name == "s1":
        return state["s1_bld"]
    raise ValueError(f"Unsupported stage_name={stage_name!r}")


def _anchor_target_tensors(batch_cpu: Dict[str, Any], direction: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    keys = _direction_keys(direction)
    anchor_bond = batch_cpu[f"{keys['anchor_which']}_bond"]
    target_bond = batch_cpu[f"{keys['target_which']}_bond"]
    anchor_element = batch_cpu[f"{keys['anchor_which']}_element"]
    target_element = batch_cpu[f"{keys['target_which']}_element"]
    return anchor_bond, target_bond, anchor_element, target_element


def _pair_sets(
    anchor_bond: torch.Tensor | np.ndarray,
    target_bond: torch.Tensor | np.ndarray,
    *,
    anchor_element: torch.Tensor | np.ndarray | None = None,
    target_element: torch.Tensor | np.ndarray | None = None,
) -> Dict[str, Any]:
    anchor = anchor_bond.cpu().numpy() if isinstance(anchor_bond, torch.Tensor) else np.asarray(anchor_bond)
    target = target_bond.cpu().numpy() if isinstance(target_bond, torch.Tensor) else np.asarray(target_bond)
    anchor = np.asarray(anchor, dtype=np.int16)
    target = np.asarray(target, dtype=np.int16)

    if anchor_element is not None or target_element is not None:
        a_elem = anchor_element.cpu().numpy() if isinstance(anchor_element, torch.Tensor) else np.asarray(anchor_element)
        t_elem = target_element.cpu().numpy() if isinstance(target_element, torch.Tensor) else np.asarray(target_element)
        valid = (np.asarray(a_elem) > 0) | (np.asarray(t_elem) > 0)
        anchor = anchor.copy()
        target = target.copy()
        invalid = ~valid.astype(bool)
        anchor[invalid, :] = 0
        anchor[:, invalid] = 0
        target[invalid, :] = 0
        target[:, invalid] = 0

    delta = target - anchor
    upper = np.triu(delta, k=1)
    ii, jj = np.where(upper != 0)
    formed: set[tuple[int, int]] = set()
    broken: set[tuple[int, int]] = set()
    changed: set[tuple[int, int]] = set()
    center_atoms: set[int] = set()
    for i, j in zip(ii.tolist(), jj.tolist()):
        old = int(anchor[i, j])
        new = int(target[i, j])
        pair = (int(i), int(j))
        if old == 0 and new > 0:
            formed.add(pair)
        elif old > 0 and new == 0:
            broken.add(pair)
        else:
            changed.add(pair)
        center_atoms.add(int(i))
        center_atoms.add(int(j))
    all_pairs = formed | broken | changed
    return {
        "formed_pairs": formed,
        "broken_pairs": broken,
        "changed_pairs": changed,
        "all_edit_pairs": all_pairs,
        "center_atoms": center_atoms,
        "edit_count": int(len(all_pairs)),
    }


def _prf(pred_set: set[Any], gt_set: set[Any]) -> Dict[str, float]:
    pred_n = len(pred_set)
    gt_n = len(gt_set)
    tp = len(pred_set & gt_set)
    precision = float(tp / pred_n) if pred_n > 0 else (1.0 if gt_n == 0 else 0.0)
    recall = float(tp / gt_n) if gt_n > 0 else (1.0 if pred_n == 0 else 0.0)
    denom = precision + recall
    f1 = float((2.0 * precision * recall / denom) if denom > 0 else 0.0)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": float(tp),
        "pred_n": float(pred_n),
        "gt_n": float(gt_n),
    }


def _bond_bucket(count: int) -> str:
    if count <= 0:
        return "0"
    if count == 1:
        return "1"
    if count == 2:
        return "2"
    return "3+"


def _sample_proxy_row(
    *,
    batch_cpu: Dict[str, Any],
    sample_out: Dict[str, torch.Tensor],
    direction: str,
    eval_row: Dict[str, Any],
    stage_name: str,
    sample_id: int,
) -> Dict[str, Any]:
    keys = _direction_keys(direction)
    anchor_bond, target_bond, anchor_element, target_element = _anchor_target_tensors(batch_cpu, direction)
    anchor_bond_one = anchor_bond[0]
    target_bond_one = target_bond[0]
    anchor_element_one = anchor_element[0]
    target_element_one = target_element[0]
    pred_bond_one = sample_out["bond"][0]
    pred_element_one = sample_out["element"][0]

    gt_sets = _pair_sets(
        anchor_bond_one,
        target_bond_one,
        anchor_element=anchor_element_one,
        target_element=target_element_one,
    )
    pred_sets = _pair_sets(
        anchor_bond_one,
        pred_bond_one,
        anchor_element=anchor_element_one,
        target_element=pred_element_one,
    )

    formed = _prf(pred_sets["formed_pairs"], gt_sets["formed_pairs"])
    broken = _prf(pred_sets["broken_pairs"], gt_sets["broken_pairs"])
    edits = _prf(pred_sets["all_edit_pairs"], gt_sets["all_edit_pairs"])
    center = _prf(pred_sets["center_atoms"], gt_sets["center_atoms"])

    rxn_smiles = batch_cpu["rxn_smiles"][0]
    reactant_smiles, product_smiles = _split_reaction_smiles(rxn_smiles)
    src_smiles = reactant_smiles if keys["gt_side"] == "product" else product_smiles
    pred_smiles = str(eval_row["pred_smiles"])
    pred_frags, pred_canon = _smiles_frag_set(pred_smiles)
    src_frags, src_canon = _smiles_frag_set(src_smiles)
    invalid = int(not bool(pred_canon))
    source_equal = int(bool(pred_canon) and pred_frags == src_frags)

    gt_edit_count = int(gt_sets["edit_count"])
    pred_edit_count = int(pred_sets["edit_count"])

    return {
        "sample_id": int(sample_id),
        "direction": str(direction),
        "stage": str(stage_name),
        "reaction_class": int(batch_cpu["rxn_type"][0].item()),
        "bond_edit_count": int(gt_edit_count),
        "bond_edit_count_bucket": _bond_bucket(gt_edit_count),
        "official_correct": int(eval_row["official_correct"]),
        "invalid_output": int(invalid),
        "source_equal_output": int(source_equal),
        "zero_edit_output": int(pred_edit_count == 0),
        "gt_edit_count": int(gt_edit_count),
        "pred_edit_count": int(pred_edit_count),
        "edit_count_match": int(pred_edit_count == gt_edit_count),
        "edit_count_abs_error": int(abs(pred_edit_count - gt_edit_count)),
        "edit_pair_precision": edits["precision"],
        "edit_pair_recall": edits["recall"],
        "edit_pair_f1": edits["f1"],
        "formed_precision": formed["precision"],
        "formed_recall": formed["recall"],
        "formed_f1": formed["f1"],
        "broken_precision": broken["precision"],
        "broken_recall": broken["recall"],
        "broken_f1": broken["f1"],
        "center_atom_precision": center["precision"],
        "center_atom_recall": center["recall"],
        "center_atom_f1": center["f1"],
    }


@torch.no_grad()
def _collect_stage_sample_rows(
    *,
    model: torch.nn.Module,
    dataset,
    device: torch.device,
    batch_size: int,
    directions: Sequence[str],
    s0_source: str,
) -> pd.DataFrame:
    loader = torch.utils.data.DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    rows: List[Dict[str, Any]] = []
    offset = 0

    for batch_cpu_raw in loader:
        batch_cpu = {
            k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in batch_cpu_raw.items()
        }
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)
        batch_n = int(batch_cpu["rxn_type"].shape[0])

        for direction in directions:
            state = _extract_direction_state(model, batch, direction=direction, s0_source=s0_source)
            stage_outs = {
                stage_name: _decode_endpoint_state(state, _stage_endpoint(state, stage_name))
                for stage_name in STAGE_ORDER
            }
            for stage_name in STAGE_ORDER:
                sample_out = stage_outs[stage_name]
                for j in range(batch_n):
                    single_batch = _single_sample_batch(batch_cpu, j)
                    single_out = {k: v[j : j + 1] for k, v in sample_out.items()}
                    eval_row = _eval_sample(
                        batch_cpu=single_batch,
                        sample_out=single_out,
                        direction=direction,
                    )
                    row = _sample_proxy_row(
                        batch_cpu=single_batch,
                        sample_out=single_out,
                        direction=direction,
                        eval_row=eval_row,
                        stage_name=stage_name,
                        sample_id=offset + j,
                    )
                    row["s0_source"] = str(s0_source)
                    rows.append(row)
        offset += batch_n
    return pd.DataFrame(rows)


def _aggregate_stage_metrics(sample_df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        sample_df.groupby(["direction", "stage"], as_index=False)
        .agg(
            num_samples=("sample_id", "count"),
            official_accuracy=("official_correct", "mean"),
            invalid_rate=("invalid_output", "mean"),
            source_equal_rate=("source_equal_output", "mean"),
            zero_edit_rate=("zero_edit_output", "mean"),
        )
    )
    grouped["stage"] = pd.Categorical(grouped["stage"], categories=STAGE_ORDER, ordered=True)
    grouped = grouped.sort_values(["direction", "stage"]).reset_index(drop=True)
    grouped["stage"] = grouped["stage"].astype(str)
    return grouped


def _aggregate_proxy_metrics(sample_df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "edit_count_match",
        "edit_count_abs_error",
        "edit_pair_precision",
        "edit_pair_recall",
        "edit_pair_f1",
        "formed_precision",
        "formed_recall",
        "formed_f1",
        "broken_precision",
        "broken_recall",
        "broken_f1",
        "center_atom_precision",
        "center_atom_recall",
        "center_atom_f1",
    ]
    grouped = (
        sample_df.groupby(["direction", "stage"], as_index=False)[cols]
        .mean()
    )
    grouped["stage"] = pd.Categorical(grouped["stage"], categories=STAGE_ORDER, ordered=True)
    grouped = grouped.sort_values(["direction", "stage"]).reset_index(drop=True)
    grouped["stage"] = grouped["stage"].astype(str)
    return grouped


def _aggregate_grouped_metrics(sample_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[pd.DataFrame] = []
    for group_type in ("reaction_class", "bond_edit_count_bucket"):
        agg = (
            sample_df.groupby(["direction", group_type, "stage"], as_index=False)
            .agg(
                num_samples=("sample_id", "count"),
                official_accuracy=("official_correct", "mean"),
                edit_pair_f1=("edit_pair_f1", "mean"),
                formed_f1=("formed_f1", "mean"),
                broken_f1=("broken_f1", "mean"),
                center_atom_f1=("center_atom_f1", "mean"),
                edit_count_match_rate=("edit_count_match", "mean"),
            )
            .rename(columns={group_type: "group_value"})
        )
        agg["group_type"] = group_type
        rows.append(agg)
    grouped = pd.concat(rows, ignore_index=True)
    stage_rank = {name: idx for idx, name in enumerate(STAGE_ORDER)}
    grouped["stage_idx"] = grouped["stage"].map(stage_rank)
    grouped = grouped.sort_values(["group_type", "direction", "group_value", "stage_idx"]).reset_index(drop=True)
    for metric in ("official_accuracy", "edit_pair_f1", "center_atom_f1"):
        grouped[f"{metric}_delta_from_prev"] = (
            grouped.groupby(["group_type", "direction", "group_value"])[metric].diff()
        )
    return grouped.drop(columns=["stage_idx"])


@torch.no_grad()
def _collect_perp_path_rows(
    *,
    model: torch.nn.Module,
    dataset,
    device: torch.device,
    batch_size: int,
    direction: str,
    s0_source: str,
) -> pd.DataFrame:
    loader = torch.utils.data.DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    rows: List[Dict[str, Any]] = []
    offset = 0

    for batch_cpu_raw in loader:
        batch_cpu = {
            k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in batch_cpu_raw.items()
        }
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch, direction=direction, s0_source=s0_source)
        batch_n = int(batch_cpu["rxn_type"].shape[0])

        alpha_outs = {}
        for alpha in ALPHAS:
            endpoint = state["s0_bld"] + state["delta_parallel_bld"] + float(alpha) * state["delta_perp_bld"]
            alpha_outs[float(alpha)] = _decode_endpoint_state(state, endpoint)

        for alpha in ALPHAS:
            sample_out = alpha_outs[float(alpha)]
            for j in range(batch_n):
                single_batch = _single_sample_batch(batch_cpu, j)
                single_out = {k: v[j : j + 1] for k, v in sample_out.items()}
                eval_row = _eval_sample(batch_cpu=single_batch, sample_out=single_out, direction=direction)
                proxy = _sample_proxy_row(
                    batch_cpu=single_batch,
                    sample_out=single_out,
                    direction=direction,
                    eval_row=eval_row,
                    stage_name="smid" if float(alpha) == 0.0 else "path",
                    sample_id=offset + j,
                )
                proxy["alpha"] = float(alpha)
                proxy["s0_source"] = str(s0_source)
                rows.append(proxy)
        offset += batch_n
    return pd.DataFrame(rows)


def _aggregate_perp_path(path_df: pd.DataFrame) -> pd.DataFrame:
    focus_rows: List[pd.DataFrame] = []

    def _agg(df: pd.DataFrame, group_type: str, group_value: str) -> pd.DataFrame:
        out = (
            df.groupby("alpha", as_index=False)
            .agg(
                num_samples=("sample_id", "count"),
                official_accuracy=("official_correct", "mean"),
                edit_pair_f1=("edit_pair_f1", "mean"),
                center_atom_f1=("center_atom_f1", "mean"),
                edit_count_match_rate=("edit_count_match", "mean"),
            )
            .sort_values("alpha")
            .reset_index(drop=True)
        )
        out["group_type"] = group_type
        out["group_value"] = group_value
        return out

    focus_rows.append(_agg(path_df, "global", "all"))
    for cls in (3, 6):
        focus_rows.append(_agg(path_df[path_df["reaction_class"] == cls].copy(), "reaction_class", str(cls)))
    focus_rows.append(
        _agg(
            path_df[path_df["bond_edit_count_bucket"].astype(str) == "3+"].copy(),
            "bond_edit_count_bucket",
            "3+",
        )
    )
    return pd.concat(focus_rows, ignore_index=True)


def _plot_perp_path(df: pd.DataFrame, plot_path: Path) -> None:
    import matplotlib.pyplot as plt

    groups = [
        ("global", "all"),
        ("reaction_class", "3"),
        ("reaction_class", "6"),
        ("bond_edit_count_bucket", "3+"),
    ]
    colors = {
        ("global", "all"): "#1f77b4",
        ("reaction_class", "3"): "#d62728",
        ("reaction_class", "6"): "#2ca02c",
        ("bond_edit_count_bucket", "3+"): "#9467bd",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
    for ax, metric in zip(axes, ("official_accuracy", "edit_pair_f1")):
        for key in groups:
            sub = df[(df["group_type"] == key[0]) & (df["group_value"].astype(str) == key[1])].sort_values("alpha")
            ax.plot(sub["alpha"], sub[metric], marker="o", linewidth=2, color=colors[key], label=f"{key[0]}={key[1]}")
        ax.set_xlabel("alpha")
        ax.set_ylabel(metric)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_title("Perp-path official accuracy")
    axes[1].set_title("Perp-path edit-pair F1")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _build_stage_decode_summary(stage_df: pd.DataFrame) -> str:
    rows = [
        [
            row["direction"],
            STAGE_LABELS[row["stage"]],
            f"{row['official_accuracy']:.4f}",
            f"{row['invalid_rate']:.4f}",
            f"{row['source_equal_rate']:.4f}",
            f"{row['zero_edit_rate']:.4f}",
        ]
        for _, row in stage_df.iterrows()
    ]
    return "\n".join(
        [
            "# Stage Decode Summary",
            "",
            "- `Smid = S0 + Δz_parallel` 是 decomposition-based counterfactual intermediate，不是训练中自然访问的显式状态。",
            "",
            markdown_table(
                ["Direction", "Stage", "Official Acc", "Invalid Rate", "Source-Equal Rate", "Zero-Edit Rate"],
                rows,
            ),
        ]
    ) + "\n"


def _build_proxy_summary(proxy_df: pd.DataFrame) -> str:
    rows = [
        [
            row["direction"],
            STAGE_LABELS[row["stage"]],
            f"{row['edit_count_match']:.4f}",
            f"{row['edit_pair_f1']:.4f}",
            f"{row['formed_f1']:.4f}",
            f"{row['broken_f1']:.4f}",
            f"{row['center_atom_f1']:.4f}",
        ]
        for _, row in proxy_df.iterrows()
    ]
    lines = [
        "# Stage Structural Proxy Summary",
        "",
        markdown_table(
            ["Direction", "Stage", "Edit-Count Match", "Edit-Pair F1", "Formed F1", "Broken F1", "Center-Atom F1"],
            rows,
        ),
        "",
        "## Notes",
        "",
        "- 这些 proxy 直接在 trusted H5 的 decoder output tensor 和 anchor/target bond tensor 上计算，不依赖从 SMILES 反推 atom mapping。",
        "- `reaction_class` 的 output-level proxy 这轮跳过，因为要从生成分子再稳定反推 coarse class 并不干净。",
    ]
    return "\n".join(lines) + "\n"


def _best_group_gain(grouped_df: pd.DataFrame, metric: str, delta_col: str, stage_name: str, group_type: str) -> pd.DataFrame:
    sub = grouped_df[(grouped_df["stage"] == stage_name) & (grouped_df["group_type"] == group_type)].copy()
    sub = sub[np.isfinite(sub[delta_col].to_numpy())]
    if len(sub) == 0:
        return sub
    return sub.sort_values(delta_col, ascending=False).head(5)


def _build_grouped_summary(grouped_df: pd.DataFrame) -> str:
    lines = [
        "# Stage Grouped Summary",
        "",
        "## Strongest S0 -> Smid gains",
        "",
    ]
    for group_type in ("reaction_class", "bond_edit_count_bucket"):
        top = _best_group_gain(grouped_df, "official_accuracy", "official_accuracy_delta_from_prev", "smid", group_type)
        lines.append(f"### {group_type}")
        if len(top) == 0:
            lines.append("- no stable rows")
            continue
        for _, row in top.iterrows():
            lines.append(
                f"- `{row['direction']}` / `{row['group_value']}`: official `{row['official_accuracy_delta_from_prev']:+.4f}`, "
                f"edit-pair F1 `{row['edit_pair_f1_delta_from_prev']:+.4f}`, center F1 `{row['center_atom_f1_delta_from_prev']:+.4f}`."
            )
        lines.append("")

    lines.extend(
        [
            "## Strongest Smid -> S1 gains",
            "",
        ]
    )
    for group_type in ("reaction_class", "bond_edit_count_bucket"):
        top = _best_group_gain(grouped_df, "official_accuracy", "official_accuracy_delta_from_prev", "s1", group_type)
        lines.append(f"### {group_type}")
        if len(top) == 0:
            lines.append("- no stable rows")
            continue
        for _, row in top.iterrows():
            lines.append(
                f"- `{row['direction']}` / `{row['group_value']}`: official `{row['official_accuracy_delta_from_prev']:+.4f}`, "
                f"edit-pair F1 `{row['edit_pair_f1_delta_from_prev']:+.4f}`, center F1 `{row['center_atom_f1_delta_from_prev']:+.4f}`."
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _build_perp_path_summary(path_df: pd.DataFrame) -> str:
    lines = [
        "# Perp Path Summary",
        "",
        "- 这一步只在 trusted USPTO-50K retro test 上做，因为目标是检验 `Δz_perp` 是否更像 refinement path。",
        "",
    ]
    for group_type, group_value in [("global", "all"), ("reaction_class", "3"), ("reaction_class", "6"), ("bond_edit_count_bucket", "3+")]:
        sub = path_df[(path_df["group_type"] == group_type) & (path_df["group_value"].astype(str) == str(group_value))].sort_values("alpha")
        start = sub.iloc[0]
        end = sub.iloc[-1]
        lines.append(
            f"- `{group_type}={group_value}`: official `{start['official_accuracy']:.4f} -> {end['official_accuracy']:.4f}`, "
            f"edit-pair F1 `{start['edit_pair_f1']:.4f} -> {end['edit_pair_f1']:.4f}`, center F1 `{start['center_atom_f1']:.4f} -> {end['center_atom_f1']:.4f}`."
        )
    return "\n".join(lines) + "\n"


def _build_hierarchy_note(stage_df: pd.DataFrame, proxy_df: pd.DataFrame, path_df: pd.DataFrame) -> str:
    s0 = stage_df[(stage_df["direction"] == "retro") & (stage_df["stage"] == "s0")].iloc[0]
    smid = stage_df[(stage_df["direction"] == "retro") & (stage_df["stage"] == "smid")].iloc[0]
    s1 = stage_df[(stage_df["direction"] == "retro") & (stage_df["stage"] == "s1")].iloc[0]
    smid_proxy = proxy_df[(proxy_df["direction"] == "retro") & (proxy_df["stage"] == "smid")].iloc[0]
    s1_proxy = proxy_df[(proxy_df["direction"] == "retro") & (proxy_df["stage"] == "s1")].iloc[0]
    global_path = path_df[(path_df["group_type"] == "global") & (path_df["group_value"] == "all")].sort_values("alpha")
    start = global_path.iloc[0]
    end = global_path.iloc[-1]
    lines = [
        "# Stage Hierarchy Note",
        "",
        f"1. `S0` 已经包含一部分 coarse anchor structure，但单独 decode 的 official accuracy 还低（retro `{s0['official_accuracy']:.4f}`），而且更容易退回 source-equal / zero-edit 输出。",
        f"2. `Smid = S0 + Δz_parallel` 明显推进了 broad edit pattern：retro official 提升到 `{smid['official_accuracy']:.4f}`，同时 edit-pair F1 / center-atom F1 到 `{smid_proxy['edit_pair_f1']:.4f}` / `{smid_proxy['center_atom_f1']:.4f}`。",
        f"3. `Δz_perp` 从 `Smid -> S1` 继续补上 instance-specific completion：retro official 到 `{s1['official_accuracy']:.4f}`，edit-pair F1 / center-atom F1 到 `{s1_proxy['edit_pair_f1']:.4f}` / `{s1_proxy['center_atom_f1']:.4f}`；沿 `Δz_perp` 路径的全局指标也从 alpha=0 的 `{start['official_accuracy']:.4f}` / `{start['edit_pair_f1']:.4f}` 逐步到 alpha=1 的 `{end['official_accuracy']:.4f}` / `{end['edit_pair_f1']:.4f}`。",
        "4. 当前最干净的解释仍然是：`S0` 更像 coarse taxonomy / anchor state，`Smid` 更像 family/program-level update state，而 `S1` 则更接近加入 instance-specific refinement 后的 completed decision state；但 `Smid` 仍是 decomposition-based counterfactual intermediate，而不是训练中显式访问的真实 mechanistic state。",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    device = torch.device(args.device)
    model, _ = load_model(args.checkpoint, device)
    dataset = load_h5_dataset("test")

    sample_df = _collect_stage_sample_rows(
        model=model,
        dataset=dataset,
        device=device,
        batch_size=int(args.eval_batch_size),
        directions=("forward", "retro"),
        s0_source=args.s0_source,
    )
    sample_df.to_csv(out_dir / "stage_sample_metrics.csv", index=False)

    stage_df = _aggregate_stage_metrics(sample_df)
    stage_df.to_csv(out_dir / "stage_decode_metrics.csv", index=False)
    _write_text(out_dir / "stage_decode_summary.md", _build_stage_decode_summary(stage_df))

    proxy_df = _aggregate_proxy_metrics(sample_df)
    proxy_df.to_csv(out_dir / "stage_structural_proxy_metrics.csv", index=False)
    _write_text(out_dir / "stage_structural_proxy_summary.md", _build_proxy_summary(proxy_df))

    grouped_df = _aggregate_grouped_metrics(sample_df)
    grouped_df.to_csv(out_dir / "stage_grouped_metrics.csv", index=False)
    _write_text(out_dir / "stage_grouped_summary.md", _build_grouped_summary(grouped_df))

    path_sample_df = _collect_perp_path_rows(
        model=model,
        dataset=dataset,
        device=device,
        batch_size=int(args.eval_batch_size),
        direction="retro",
        s0_source=args.s0_source,
    )
    path_sample_df.to_csv(out_dir / "perp_path_sample_metrics.csv", index=False)
    path_df = _aggregate_perp_path(path_sample_df)
    path_df.to_csv(out_dir / "perp_path_metrics.csv", index=False)
    _plot_perp_path(path_df, out_dir / "perp_path_plot.png")
    _write_text(out_dir / "perp_path_summary.md", _build_perp_path_summary(path_df))

    _write_text(out_dir / "stage_hierarchy_note.md", _build_hierarchy_note(stage_df, proxy_df, path_df))
    print(f"Saved intermediate-state decode outputs to {out_dir}")


if __name__ == "__main__":
    main()
