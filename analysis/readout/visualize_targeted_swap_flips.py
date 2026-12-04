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
from analysis.readout.local_subspace_steering import _make_overview, _render_panel, _stack_images, _tensor_graph_to_mol  # noqa: E402


OUT_DIR = ROOT / "analysis" / "readout" / "outputs" / "uspto50k_urf_k1_targeted_subspace_swap_type1_to_type3"
FIG_DIR = OUT_DIR / "figures"
SAMPLE_ROWS = OUT_DIR / "targeted_subspace_swap_sample_rows.csv"
MANIFEST = OUT_DIR / "flip_example_manifest.csv"
SUMMARY = OUT_DIR / "flip_visualization_summary.md"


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


def _pick_flips(df: pd.DataFrame, *, family: str, alpha: float, top_k: int) -> pd.DataFrame:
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
    donor = df[(df["family"] == family) & (df["alpha"] == alpha)].copy()
    same = df[(df["family"] == "same_class") & (df["alpha"] == alpha)].copy()
    rand = df[(df["family"] == "random_same_rank") & (df["alpha"] == alpha)].copy()
    cols = ["sample_id", "official_correct", "edit_pair_f1", "formed_f1", "center_atom_f1", "pred_smiles"]
    m = (
        base.merge(donor[cols], on="sample_id", suffixes=("", "_donor"))
        .merge(same[cols], on="sample_id", suffixes=("", "_same"))
        .merge(rand[cols], on="sample_id", suffixes=("", "_rand"))
    )
    m = m.rename(
        columns={
            "official_correct": "official_correct_donor",
            "edit_pair_f1": "edit_pair_f1_donor",
            "formed_f1": "formed_f1_donor",
            "center_atom_f1": "center_atom_f1_donor",
            "pred_smiles": "pred_smiles_donor",
            "official_correct_same": "official_correct_same",
            "edit_pair_f1_same": "edit_pair_f1_same",
            "formed_f1_same": "formed_f1_same",
            "center_atom_f1_same": "center_atom_f1_same",
            "pred_smiles_same": "pred_smiles_same",
            "official_correct_rand": "official_correct_rand",
            "edit_pair_f1_rand": "edit_pair_f1_rand",
            "formed_f1_rand": "formed_f1_rand",
            "center_atom_f1_rand": "center_atom_f1_rand",
            "pred_smiles_rand": "pred_smiles_rand",
        }
    )
    m = m[(m["official_correct_base"] == 1) & (m["official_correct_donor"] == 0)].copy()
    m["parse_ok"] = m.apply(
        lambda r: all(
            _mol_from_smiles(r[c]) is not None
            for c in ["pred_smiles_base", "pred_smiles_donor", "pred_smiles_same", "pred_smiles_rand"]
        ),
        axis=1,
    )
    m = m[m["parse_ok"]].copy()
    m["flip_score"] = (
        (m["edit_pair_f1_base"] - m["edit_pair_f1_donor"]).clip(lower=0)
        + (m["formed_f1_base"] - m["formed_f1_donor"]).clip(lower=0)
        + (m["center_atom_f1_base"] - m["center_atom_f1_donor"]).clip(lower=0)
    )
    m = m.sort_values(["flip_score", "edit_pair_f1_donor"], ascending=[False, True])
    return m.head(top_k).copy()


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
        _render_panel(
            "Baseline alpha=0",
            _mol_from_smiles(row["pred_smiles_base"]),
            legend=f"acc=1 | edit={row['edit_pair_f1_base']:.2f}",
        ),
        _render_panel(
            f"Donor-class alpha={alpha:+.2f}",
            _mol_from_smiles(row["pred_smiles_donor"]),
            legend=f"acc=0 | edit={row['edit_pair_f1_donor']:.2f}",
        ),
        _render_panel(
            f"Same-class alpha={alpha:+.2f}",
            _mol_from_smiles(row["pred_smiles_same"]),
            legend=f"acc={int(row['official_correct_same'])} | edit={row['edit_pair_f1_same']:.2f}",
        ),
        _render_panel(
            f"Random alpha={alpha:+.2f}",
            _mol_from_smiles(row["pred_smiles_rand"]),
            legend=f"acc={int(row['official_correct_rand'])} | edit={row['edit_pair_f1_rand']:.2f}",
        ),
    ]
    summary = Image.new("RGB", (320, 260), "white")
    draw = ImageDraw.Draw(summary)
    font = ImageFont.load_default()
    lines = [
        f"Sample {int(row['sample_id'])} | base 1 -> donor 0",
        f"flip_score={row['flip_score']:.3f}",
        f"base edit/formed/center={row['edit_pair_f1_base']:.2f}/{row['formed_f1_base']:.2f}/{row['center_atom_f1_base']:.2f}",
        f"donor edit/formed/center={row['edit_pair_f1_donor']:.2f}/{row['formed_f1_donor']:.2f}/{row['center_atom_f1_donor']:.2f}",
        f"same acc/edit={int(row['official_correct_same'])}/{row['edit_pair_f1_same']:.2f}",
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
    ensure_dir(FIG_DIR)
    df = pd.read_csv(SAMPLE_ROWS)
    dataset = load_h5_dataset("test", DEFAULT_H5_ROOT)

    picks = []
    for alpha in [-0.5, 0.5]:
        sub = _pick_flips(df, family="donor_class", alpha=alpha, top_k=4)
        if not sub.empty:
            sub = sub.copy()
            sub["chosen_alpha"] = float(alpha)
            picks.append(sub)
    picked = pd.concat([p for p in picks if not p.empty], ignore_index=True)

    manifest_rows: List[Dict[str, object]] = []
    minus_paths: List[Path] = []
    plus_paths: List[Path] = []
    for row in picked.itertuples(index=False):
        sid = int(row.sample_id)
        row_dict = row._asdict()
        alpha = float(row_dict["chosen_alpha"])
        batch = _batch_from_item(dataset[sid])
        suffix = "neg" if alpha < 0 else "pos"
        fig_path = FIG_DIR / f"flip_example_{suffix}_{sid}.png"
        caption = _make_figure(batch, pd.Series(row_dict), alpha=alpha, out_path=fig_path)
        (minus_paths if alpha < 0 else plus_paths).append(fig_path)
        manifest_rows.append(
            {
                "sample_id": sid,
                "alpha": alpha,
                "flip_score": float(row_dict["flip_score"]),
                "figure_path": str(fig_path),
                "caption": caption,
            }
        )

    pd.DataFrame(manifest_rows).to_csv(MANIFEST, index=False)
    if minus_paths:
        _make_overview(minus_paths, FIG_DIR / "flip_overview_alpha_neg.png", title="Baseline acc=1 -> donor acc=0 (alpha=-0.5)")
    if plus_paths:
        _make_overview(plus_paths, FIG_DIR / "flip_overview_alpha_pos.png", title="Baseline acc=1 -> donor acc=0 (alpha=+0.5)")
    lines = [
        "# Flip Visualization Summary",
        "",
        "- 只展示 `alpha=0` 时 `acc=1`，但 donor-class steering 后 `acc=0` 的样本。",
        "- 面板包括 baseline / donor-class / same-class / random，便于比较这次翻转是否 donor-specific。",
        "",
    ]
    for row in manifest_rows:
        lines.append(f"- sample `{row['sample_id']}` alpha `{row['alpha']:+.2f}`: {row['caption']}")
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
