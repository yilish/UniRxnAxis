from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import DEFAULT_H5_ROOT, _direction_keys, ensure_dir, load_h5_dataset  # noqa: E402
from analysis.readout.local_subspace_steering import _make_overview, _render_panel, _stack_images, _tensor_graph_to_mol  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize targeted parallel-mean steering examples.")
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    p.add_argument("--examples-per-alpha", type=int, default=4)
    return p.parse_args()


def _mol_from_smiles(smiles: str):
    smiles = str(smiles or "").strip()
    if not smiles:
        return None
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:
        return None


def _batch_from_item(item: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in item.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.unsqueeze(0)
        else:
            out[k] = [v]
    return out


def _pick_examples(df: pd.DataFrame, alpha: float, top_k: int) -> pd.DataFrame:
    base = (
        df[df["alpha"] == 0.0][["sample_id", "official_correct", "edit_pair_f1", "formed_f1", "center_atom_f1", "pred_smiles"]]
        .drop_duplicates(subset=["sample_id"])
        .rename(
            columns={
                "official_correct": "official_correct_base",
                "edit_pair_f1": "edit_pair_f1_base",
                "formed_f1": "formed_f1_base",
                "center_atom_f1": "center_atom_f1_base",
                "pred_smiles": "pred_smiles_base",
            }
        )
    )
    fams = {}
    for fam in ["same_mean", "donor_mean", "random_same_norm"]:
        fams[fam] = df[df["family"] == fam][["sample_id", "official_correct", "edit_pair_f1", "formed_f1", "center_atom_f1", "pred_smiles"]]
        fams[fam] = fams[fam][df[df["family"] == fam]["alpha"] == alpha]
    merged = base.merge(fams["same_mean"], on="sample_id", suffixes=("", "_same"))
    merged = merged.merge(fams["donor_mean"], on="sample_id", suffixes=("", "_donor"))
    merged = merged.merge(fams["random_same_norm"], on="sample_id", suffixes=("", "_rand"))
    merged = merged.rename(
        columns={
            "official_correct": "official_correct_same",
            "edit_pair_f1": "edit_pair_f1_same",
            "formed_f1": "formed_f1_same",
            "center_atom_f1": "center_atom_f1_same",
            "pred_smiles": "pred_smiles_same",
            "official_correct_donor": "official_correct_donor",
            "edit_pair_f1_donor": "edit_pair_f1_donor",
            "formed_f1_donor": "formed_f1_donor",
            "center_atom_f1_donor": "center_atom_f1_donor",
            "pred_smiles_donor": "pred_smiles_donor",
            "official_correct_rand": "official_correct_rand",
            "edit_pair_f1_rand": "edit_pair_f1_rand",
            "formed_f1_rand": "formed_f1_rand",
            "center_atom_f1_rand": "center_atom_f1_rand",
            "pred_smiles_rand": "pred_smiles_rand",
        }
    )
    merged["parse_ok"] = merged.apply(
        lambda r: all(
            _mol_from_smiles(r[c]) is not None
            for c in ["pred_smiles_base", "pred_smiles_same", "pred_smiles_donor", "pred_smiles_rand"]
        ),
        axis=1,
    )
    merged = merged[merged["parse_ok"]].copy()
    merged["score"] = (
        (merged["official_correct_same"] - merged["official_correct_donor"]).abs()
        + (merged["edit_pair_f1_same"] - merged["edit_pair_f1_donor"]).abs()
        + (merged["formed_f1_same"] - merged["formed_f1_donor"]).abs()
        + (merged["center_atom_f1_same"] - merged["center_atom_f1_donor"]).abs()
    )
    merged["donor_vs_random_gap"] = (
        (merged["official_correct_donor"] - merged["official_correct_rand"]).abs()
        + (merged["edit_pair_f1_donor"] - merged["edit_pair_f1_rand"]).abs()
        + (merged["formed_f1_donor"] - merged["formed_f1_rand"]).abs()
        + (merged["center_atom_f1_donor"] - merged["center_atom_f1_rand"]).abs()
    )
    merged = merged.sort_values(["score", "donor_vs_random_gap"], ascending=[False, False])
    merged["chosen_alpha"] = float(alpha)
    return merged.head(top_k).copy()


def _make_figure(batch: Dict[str, torch.Tensor], row: pd.Series, *, alpha: float, out_path: Path) -> str:
    keys = _direction_keys("retro")
    input_mol, _, _ = _tensor_graph_to_mol(
        element=batch[f"{keys['anchor_which']}_element"][0],
        bond=batch[f"{keys['anchor_which']}_bond"][0],
        aroma=batch[f"{keys['anchor_which']}_aroma"][0],
        charge=batch[f"{keys['anchor_which']}_charge"][0],
        mask=batch[f"{keys['anchor_which']}_element"][0].eq(0),
    )
    target_mol, _, _ = _tensor_graph_to_mol(
        element=batch[f"{keys['target_which']}_element"][0],
        bond=batch[f"{keys['target_which']}_bond"][0],
        aroma=batch[f"{keys['target_which']}_aroma"][0],
        charge=batch[f"{keys['target_which']}_charge"][0],
        mask=batch[f"{keys['target_which']}_element"][0].eq(0),
    )
    panels = [
        _render_panel("Input anchor (product)", input_mol),
        _render_panel("GT target (reactant)", target_mol),
        _render_panel("Baseline alpha=0", _mol_from_smiles(row["pred_smiles_base"]), legend=f"acc={int(row['official_correct_base'])} | edit={row['edit_pair_f1_base']:.2f}"),
        _render_panel(f"Same mean alpha={alpha:+.2f}", _mol_from_smiles(row["pred_smiles_same"]), legend=f"acc={int(row['official_correct_same'])} | edit={row['edit_pair_f1_same']:.2f}"),
        _render_panel(f"Donor mean alpha={alpha:+.2f}", _mol_from_smiles(row["pred_smiles_donor"]), legend=f"acc={int(row['official_correct_donor'])} | edit={row['edit_pair_f1_donor']:.2f}"),
        _render_panel(f"Random alpha={alpha:+.2f}", _mol_from_smiles(row["pred_smiles_rand"]), legend=f"acc={int(row['official_correct_rand'])} | edit={row['edit_pair_f1_rand']:.2f}"),
    ]
    from PIL import Image, ImageDraw, ImageFont
    summary = Image.new("RGB", (320, 260), "white")
    draw = ImageDraw.Draw(summary)
    font = ImageFont.load_default()
    lines = [
        f"Sample {int(row['sample_id'])} | alpha={alpha:+.2f}",
        f"same vs donor score={row['score']:.3f}",
        f"same acc/edit={int(row['official_correct_same'])}/{row['edit_pair_f1_same']:.2f}",
        f"donor acc/edit={int(row['official_correct_donor'])}/{row['edit_pair_f1_donor']:.2f}",
        f"rand acc/edit={int(row['official_correct_rand'])}/{row['edit_pair_f1_rand']:.2f}",
    ]
    yy = 8
    for line in lines:
        draw.text((8, yy), line, fill="black", font=font)
        yy += 18
    panels.append(summary)
    fig = _stack_images(panels, cols=4)
    ensure_dir(out_path.parent)
    fig.save(out_path)
    return " | ".join(lines[1:])


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    fig_dir = ensure_dir(input_dir / "figures")
    sample_rows = pd.read_csv(input_dir / "targeted_parallel_mean_sample_rows.csv")
    dataset = load_h5_dataset("test", args.h5_root)
    picks = []
    for alpha in [-0.5, 0.5]:
        sub = _pick_examples(sample_rows, alpha=float(alpha), top_k=int(args.examples_per_alpha))
        if not sub.empty:
            picks.append(sub)
    picked = pd.concat(picks, ignore_index=True) if picks else pd.DataFrame()
    manifest_rows: List[Dict[str, object]] = []
    neg_paths: List[Path] = []
    pos_paths: List[Path] = []
    for row in picked.itertuples(index=False):
        row_dict = row._asdict()
        sid = int(row_dict["sample_id"])
        alpha = float(row_dict["chosen_alpha"])
        batch = _batch_from_item(dataset[sid])
        suffix = "neg" if alpha < 0 else "pos"
        fig_path = fig_dir / f"parallel_mean_example_{suffix}_{sid}.png"
        caption = _make_figure(batch, pd.Series(row_dict), alpha=alpha, out_path=fig_path)
        (neg_paths if alpha < 0 else pos_paths).append(fig_path)
        manifest_rows.append(
            {
                "sample_id": sid,
                "alpha": alpha,
                "score": float(row_dict["score"]),
                "donor_vs_random_gap": float(row_dict["donor_vs_random_gap"]),
                "figure_path": str(fig_path),
                "caption": caption,
            }
        )
    pd.DataFrame(manifest_rows).to_csv(input_dir / "parallel_mean_example_manifest.csv", index=False)
    if neg_paths:
        _make_overview(neg_paths, fig_dir / "parallel_mean_overview_alpha_neg.png", title="Parallel mean steering examples (alpha=-0.5)")
    if pos_paths:
        _make_overview(pos_paths, fig_dir / "parallel_mean_overview_alpha_pos.png", title="Parallel mean steering examples (alpha=+0.5)")
    lines = [
        "# Parallel Mean Visualization Summary",
        "",
        "- 面板包括 baseline / same-mean / donor-mean / random。",
        "- 目标是看 `Δz_parallel` 均值 steer 更像共享 program 还是类特异 program。",
        "",
    ]
    for row in manifest_rows:
        lines.append(f"- sample `{row['sample_id']}` alpha `{row['alpha']:+.2f}`: {row['caption']}")
    (input_dir / "parallel_mean_visualization_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
