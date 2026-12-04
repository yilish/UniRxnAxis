from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch
from rdkit import Chem
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import DEFAULT_H5_ROOT, _direction_keys, ensure_dir, load_h5_dataset  # noqa: E402
from analysis.readout.local_subspace_steering import (  # noqa: E402
    _make_overview,
    _render_panel,
    _stack_images,
    _tensor_graph_to_mol,
)


OUT_DIR = ROOT / "analysis" / "readout" / "outputs" / "uspto50k_urf_k1_cross_class_subspace_swap"
FIG_DIR = OUT_DIR / "figures"
SAMPLE_ROWS = OUT_DIR / "cross_class_subspace_swap_sample_rows.csv"
MANIFEST = OUT_DIR / "swap_example_manifest.csv"
SUMMARY = OUT_DIR / "swap_visualization_summary.md"


def _mol_from_smiles(smiles: str):
    smiles = str(smiles or "").strip()
    if not smiles:
        return None
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:
        return None


def _pick_examples(df: pd.DataFrame, *, rc: int, alpha: float, top_k: int) -> pd.DataFrame:
    same = df[(df["recipient_class"] == rc) & (df["family"] == "same_class") & (df["alpha"] == alpha)].copy()
    swap = df[(df["recipient_class"] == rc) & (df["family"] == "swapped_class") & (df["alpha"] == alpha)].copy()
    rand = df[(df["recipient_class"] == rc) & (df["family"] == "random_same_rank") & (df["alpha"] == alpha)].copy()
    base = df[(df["recipient_class"] == rc) & (df["family"] == "same_class") & (df["alpha"] == 0.0)].copy()
    cols = ["sample_id", "official_correct", "edit_pair_f1", "formed_f1", "center_atom_f1", "pred_smiles"]
    merged = (
        same[["recipient_class"] + cols]
        .merge(swap[cols], on="sample_id", suffixes=("_same", "_swap"))
        .merge(rand[cols], on="sample_id", suffixes=("", "_rand"))
        .merge(base[cols], on="sample_id", suffixes=("", "_base"))
    )
    merged = merged.rename(
        columns={
            "official_correct": "official_correct_rand",
            "edit_pair_f1": "edit_pair_f1_rand",
            "formed_f1": "formed_f1_rand",
            "center_atom_f1": "center_atom_f1_rand",
            "pred_smiles": "pred_smiles_rand",
            "official_correct_base": "official_correct_base",
            "edit_pair_f1_base": "edit_pair_f1_base",
            "formed_f1_base": "formed_f1_base",
            "center_atom_f1_base": "center_atom_f1_base",
            "pred_smiles_base": "pred_smiles_base",
        }
    )
    merged["parse_ok"] = merged.apply(
        lambda r: all(
            _mol_from_smiles(r[c]) is not None
            for c in ["pred_smiles_same", "pred_smiles_swap", "pred_smiles_rand", "pred_smiles_base"]
        ),
        axis=1,
    )
    merged = merged[merged["parse_ok"]].copy()
    merged["score"] = (
        (merged["official_correct_same"] - merged["official_correct_swap"]).abs()
        + (merged["edit_pair_f1_same"] - merged["edit_pair_f1_swap"]).abs()
        + (merged["formed_f1_same"] - merged["formed_f1_swap"]).abs()
        + (merged["center_atom_f1_same"] - merged["center_atom_f1_swap"]).abs()
    )
    merged["same_vs_random_gap"] = (
        (merged["official_correct_same"] - merged["official_correct_rand"]).abs()
        + (merged["edit_pair_f1_same"] - merged["edit_pair_f1_rand"]).abs()
        + (merged["formed_f1_same"] - merged["formed_f1_rand"]).abs()
        + (merged["center_atom_f1_same"] - merged["center_atom_f1_rand"]).abs()
    )
    merged = merged.sort_values(["score", "same_vs_random_gap"], ascending=[False, False])
    return merged.head(top_k).copy()


def _batch_from_item(item: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in item.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.unsqueeze(0)
        else:
            out[k] = [v]
    return out


def _make_figure(batch: Dict[str, torch.Tensor], row: pd.Series, *, rc: int, alpha: float, out_path: Path) -> str:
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
        _render_panel("Baseline alpha=0", _mol_from_smiles(row["pred_smiles_base"]), legend="render=pred_smiles"),
        _render_panel(
            f"Same-class alpha={alpha:+.2f}",
            _mol_from_smiles(row["pred_smiles_same"]),
            legend=f"acc={int(row['official_correct_same'])} | edit={row['edit_pair_f1_same']:.2f}",
        ),
        _render_panel(
            f"Swapped-class alpha={alpha:+.2f}",
            _mol_from_smiles(row["pred_smiles_swap"]),
            legend=f"acc={int(row['official_correct_swap'])} | edit={row['edit_pair_f1_swap']:.2f}",
        ),
        _render_panel(
            f"Random alpha={alpha:+.2f}",
            _mol_from_smiles(row["pred_smiles_rand"]),
            legend=f"acc={int(row['official_correct_rand'])} | edit={row['edit_pair_f1_rand']:.2f}",
        ),
    ]
    summary_panel = Image.new("RGB", (320, 260), "white")
    draw = ImageDraw.Draw(summary_panel)
    font = ImageFont.load_default()
    lines = [
        f"Sample {int(row['sample_id'])} | class {rc}",
        f"same vs swap score={row['score']:.3f}",
        f"same acc/edit={int(row['official_correct_same'])}/{row['edit_pair_f1_same']:.2f}",
        f"swap acc/edit={int(row['official_correct_swap'])}/{row['edit_pair_f1_swap']:.2f}",
        f"rand acc/edit={int(row['official_correct_rand'])}/{row['edit_pair_f1_rand']:.2f}",
    ]
    yy = 8
    for line in lines:
        draw.text((8, yy), line, fill="black", font=font)
        yy += 18
    panels.append(summary_panel)
    fig = _stack_images(panels, cols=4)
    ensure_dir(out_path.parent)
    fig.save(out_path)
    return " | ".join(lines[1:])


def main() -> None:
    ensure_dir(FIG_DIR)
    df = pd.read_csv(SAMPLE_ROWS)
    dataset = load_h5_dataset("test", DEFAULT_H5_ROOT)

    picks = [
        _pick_examples(df, rc=3, alpha=-0.5, top_k=4),
        _pick_examples(df, rc=6, alpha=0.5, top_k=4),
    ]
    picked = pd.concat(picks, ignore_index=True)

    manifest_rows: List[Dict[str, object]] = []
    class_to_paths: Dict[int, List[Path]] = {3: [], 6: []}
    for row in picked.itertuples(index=False):
        sid = int(row.sample_id)
        row_dict = row._asdict()
        rc = int(row_dict["recipient_class"])
        alpha = -0.5 if rc == 3 else 0.5
        batch = _batch_from_item(dataset[sid])
        fig_path = FIG_DIR / f"class{rc}_swap_example_{sid}.png"
        caption = _make_figure(batch, pd.Series(row_dict), rc=rc, alpha=alpha, out_path=fig_path)
        class_to_paths[rc].append(fig_path)
        manifest_rows.append(
            {
                "recipient_class": rc,
                "sample_id": sid,
                "alpha": alpha,
                "score": float(row_dict["score"]),
                "same_vs_random_gap": float(row_dict["same_vs_random_gap"]),
                "figure_path": str(fig_path),
                "caption": caption,
            }
        )

    pd.DataFrame(manifest_rows).to_csv(MANIFEST, index=False)
    for rc in [3, 6]:
        _make_overview(class_to_paths[rc], FIG_DIR / f"class{rc}_swap_overview.png", title=f"class {rc} same-vs-swapped steering examples")

    lines = [
        "# Swap Visualization Summary",
        "",
        "- class 3 用 `alpha=-0.5`，class 6 用 `alpha=+0.5`。",
        "- 每个样例并排显示 baseline / same-class / swapped-class / random。",
        "- decoded outputs 统一用 `pred_smiles` 渲染，保证可读。",
        "",
    ]
    for row in manifest_rows:
        lines.append(f"- class `{row['recipient_class']}` sample `{row['sample_id']}`: {row['caption']}")
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
