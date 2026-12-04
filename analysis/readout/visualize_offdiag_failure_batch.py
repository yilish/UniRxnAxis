#!/usr/bin/env python3
"""Visualize fresh raw-anchor off-diagonal taxonomy examples.

This script is intended to run inside the FlowNERF repository. It samples
off-diagonal rows from the 20260506 raw-anchor merged taxonomy, decodes retro
S0/Smid/residual-only/S1 states, and renders cards that explicitly include the
source product.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem
from rdkit.Chem import Draw


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_OUTPUT_ROOT,
    _direction_keys,
    _split_reaction_smiles,
    ensure_dir,
    item_to_batch,
    load_h5_dataset,
    load_model,
    markdown_table,
)
from analysis.readout.eval_parallel_vs_residual import _eval_sample  # noqa: E402
from analysis.readout.intermediate_state_decode import _sample_proxy_row, _single_sample_batch  # noqa: E402
from analysis.readout.selective_ablation import _decode_endpoint_state, _extract_direction_state  # noqa: E402


# Same hardcoded-run-tag trap as tune_residual_dosage_rescue.py had: the tag
# of the original rerun exists on no other machine. This script is not on the
# reproduction path (reproduce/run_audits.sh never calls it), so nothing broke,
# but the defaults were unusable rather than merely wrong.
DEFAULT_RUN_ROOT = DEFAULT_OUTPUT_ROOT / os.environ.get(
    "UNIRXNAXIS_RUN_TAG", "20260506_062832_paper_rerun"
)
DEFAULT_MERGED_DIR = DEFAULT_RUN_ROOT / "uspto50k_urf_k1_merged_failure_mode_taxonomy_raw_anchor"
DEFAULT_FEATURES = DEFAULT_MERGED_DIR / "merged_failure_sample_features.csv"
DEFAULT_ASSIGNMENTS = DEFAULT_MERGED_DIR / "merged_failure_mode_assignments.csv"
DEFAULT_OUT_DIR = DEFAULT_RUN_ROOT / "offdiag_failure_candidates_20260506_source_labeled"

KEY_CELLS = [
    (
        "refinement_to_program",
        "Endpoint Refinement / Edge-Selection Error",
        "Latent Program / Parallel Failure",
    ),
    (
        "nonresponsive_to_residual",
        "Endpoint Nonresponsive / Collapse",
        "Latent Refinement / Residual Failure",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--assignments", type=Path, default=DEFAULT_ASSIGNMENTS)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--samples-per-cell", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20260506)
    parser.add_argument("--s0-source", choices=["raw_anchor", "adapted"], default="raw_anchor")
    parser.add_argument(
        "--patterns",
        type=str,
        default=",".join(cell[0] for cell in KEY_CELLS),
        help="Comma-separated pattern names to sample. Available: refinement_to_program, nonresponsive_to_residual.",
    )
    parser.add_argument(
        "--exclude-sample-ids",
        type=str,
        default="",
        help="Comma-separated sample ids to exclude from sampling.",
    )
    return parser.parse_args()


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


FONT_TITLE = _font(24, bold=True)
FONT_HEAD = _font(18, bold=True)
FONT_BODY = _font(15)
FONT_SMALL = _font(12)


def _shorten(text: Any, max_len: int = 92) -> str:
    value = "" if text is None or (isinstance(text, float) and math.isnan(text)) else str(text)
    if len(value) <= max_len:
        return value
    return value[: max_len - 3] + "..."


def _mol_image(smiles: str, size: tuple[int, int]) -> Image.Image:
    canvas = Image.new("RGB", size, "white")
    if not smiles or str(smiles).lower() == "nan":
        draw = ImageDraw.Draw(canvas)
        draw.text((size[0] // 2, size[1] // 2), "invalid / empty", anchor="mm", font=FONT_BODY, fill="#a33")
        return canvas
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        draw = ImageDraw.Draw(canvas)
        draw.text((size[0] // 2, size[1] // 2), "invalid SMILES", anchor="mm", font=FONT_BODY, fill="#a33")
        draw.text((12, size[1] - 28), _shorten(smiles, 55), font=FONT_SMALL, fill="#555")
        return canvas
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    try:
        img = Draw.MolToImage(mol, size=size)
        return img.convert("RGB")
    except Exception:
        draw = ImageDraw.Draw(canvas)
        draw.text((size[0] // 2, size[1] // 2), "draw failed", anchor="mm", font=FONT_BODY, fill="#a33")
        return canvas


def _display_smiles(smiles: str) -> str:
    if not smiles or str(smiles).lower() == "nan":
        return ""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return str(smiles)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    try:
        return Chem.MolToSmiles(mol)
    except Exception:
        return str(smiles)


def _panel(title: str, smiles: str, metric: str, *, source: bool = False, gt: bool = False) -> Image.Image:
    w, h = 330, 300
    top = 54
    panel = Image.new("RGB", (w, h), "#ffffff")
    draw = ImageDraw.Draw(panel)
    border = "#2f6f9f" if source else ("#538d4e" if gt else "#c8d0da")
    draw.rounded_rectangle((0, 0, w - 1, h - 1), radius=10, outline=border, width=4 if source else 2)
    label = title.upper() if source else title
    draw.text((14, 12), label, font=FONT_HEAD, fill="#17324d" if source else "#20242c")
    if metric:
        draw.text((14, 36), metric, font=FONT_SMALL, fill="#576171")
    mol = _mol_image(smiles, (w - 22, h - top - 34))
    panel.paste(mol, (11, top))
    draw.text((14, h - 27), _shorten(_display_smiles(smiles), 64), font=FONT_SMALL, fill="#5d6675")
    return panel


def _contact_sheet(paths: List[Path], out_path: Path, cols: int = 3) -> None:
    if not paths:
        return
    imgs = [Image.open(p).convert("RGB") for p in paths]
    w, h = imgs[0].size
    rows = int(math.ceil(len(imgs) / cols))
    sheet = Image.new("RGB", (cols * w, rows * h), "white")
    for idx, img in enumerate(imgs):
        sheet.paste(img, ((idx % cols) * w, (idx // cols) * h))
    sheet.save(out_path)


def _parse_int_set(text: str) -> set[int]:
    out: set[int] = set()
    for part in str(text or "").split(","):
        part = part.strip()
        if not part:
            continue
        out.add(int(part))
    return out


def _select_rows(
    assignments: pd.DataFrame,
    features: pd.DataFrame,
    *,
    samples_per_cell: int,
    seed: int,
    patterns: set[str],
    exclude_sample_ids: set[int],
) -> pd.DataFrame:
    merged = assignments.merge(
        features,
        on=["sample_id", "official_correct", "reaction_class", "bond_edit_count", "bond_edit_count_bucket"],
        how="left",
        suffixes=("", "_feat"),
    )
    rows = []
    for pattern, endpoint, latent in KEY_CELLS:
        if pattern not in patterns:
            continue
        sub = merged[
            (merged["official_correct"] == 0)
            & (merged["merged_endpoint_mode"] == endpoint)
            & (merged["merged_latent_mode"] == latent)
        ].copy()
        if exclude_sample_ids:
            sub = sub[~sub["sample_id"].astype(int).isin(exclude_sample_ids)].copy()
        if len(sub) == 0:
            continue
        take = min(int(samples_per_cell), len(sub))
        sample = sub.sample(n=take, random_state=int(seed)).sort_values("sample_id").copy()
        sample["pattern"] = pattern
        sample["pattern_endpoint"] = endpoint
        sample["pattern_latent"] = latent
        sample["cell_n"] = len(sub)
        rows.append(sample)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def _stage_endpoint(state: Dict[str, Any], name: str) -> torch.Tensor:
    if name == "s0":
        return state["s0_bld"]
    if name == "smid":
        return state["s0_bld"] + state["delta_parallel_bld"]
    if name == "residual_only":
        return state["s0_bld"] + state["delta_perp_bld"]
    if name == "s1":
        return state["s1_bld"]
    raise ValueError(name)


@torch.no_grad()
def _decode_sample(model: torch.nn.Module, dataset, sample_id: int, device: torch.device, s0_source: str) -> Dict[str, Any]:
    item = dataset[int(sample_id)]
    batch = item_to_batch(item, device)
    batch_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    if "src_mask" not in batch_cpu:
        batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
    if "tgt_mask" not in batch_cpu:
        batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
    rxn_smiles = batch_cpu["rxn_smiles"][0]
    reactant_smiles, product_smiles = _split_reaction_smiles(rxn_smiles)
    keys = _direction_keys("retro")
    src_smiles = product_smiles if keys["gt_side"] == "reactant" else reactant_smiles
    gt_smiles = reactant_smiles if keys["gt_side"] == "reactant" else product_smiles

    state = _extract_direction_state(model, batch, direction="retro", s0_source=s0_source)
    out: Dict[str, Any] = {
        "sample_id": int(sample_id),
        "source_smiles": src_smiles,
        "gt_smiles": gt_smiles,
    }
    for stage in ("s0", "smid", "residual_only", "s1"):
        sample_out = _decode_endpoint_state(state, _stage_endpoint(state, stage))
        single_batch = _single_sample_batch(batch_cpu, 0)
        single_out = {k: v[0:1] for k, v in sample_out.items()}
        eval_row = _eval_sample(
            batch_cpu=single_batch,
            sample_out=single_out,
            direction="retro",
        )
        proxy_row = _sample_proxy_row(
            batch_cpu=single_batch,
            sample_out=single_out,
            direction="retro",
            eval_row=eval_row,
            stage_name=stage,
            sample_id=int(sample_id),
        )
        out[f"{stage}_smiles"] = eval_row["pred_smiles"]
        out[f"{stage}_official_correct"] = int(eval_row["official_correct"])
        out[f"{stage}_edit_pair_f1"] = float(proxy_row["edit_pair_f1"])
        out[f"{stage}_center_atom_f1"] = float(proxy_row["center_atom_f1"])
    return out


def _render_card(row: pd.Series, decoded: Dict[str, Any], out_path: Path) -> None:
    panel_w = 330
    panel_count = 6
    margin = 26
    gap = 12
    card_w = margin * 2 + panel_count * panel_w + (panel_count - 1) * gap
    card_h = 790
    y_panels = 174
    card = Image.new("RGB", (card_w, card_h), "#f5f7fb")
    draw = ImageDraw.Draw(card)
    title = f"{row['pattern']} | sample {int(row['sample_id'])} | class {int(row['reaction_class'])} | bucket {row['bond_edit_count_bucket']}"
    draw.text((margin, 22), title, font=FONT_TITLE, fill="#172033")
    draw.text((margin, 58), f"Endpoint: {row['merged_endpoint_mode']}", font=FONT_BODY, fill="#334155")
    draw.text((margin, 82), f"Latent: {row['merged_latent_mode']} ({row['primary_latent_original']})", font=FONT_BODY, fill="#334155")
    metric_line = (
        f"edit F1 S0/Smid/res/S1 = {row['s0_edit_pair_f1']:.3f}/"
        f"{row['smid_edit_pair_f1']:.3f}/{float(row.get('residual_only_edit_pair_f1', float('nan'))):.3f}/"
        f"{row['s1_edit_pair_f1']:.3f}; center={row['s1_center_atom_f1']:.3f}; "
        f"program_atyp={row['program_atypicality']:.3f}; alpha={row['best_alpha']:.3f}; response={row['response_type']}"
    )
    draw.text((margin, 112), metric_line, font=FONT_BODY, fill="#4b5563")
    draw.text((margin, 140), f"cell n={int(row['cell_n'])}; raw-anchor fresh taxonomy; source panel is the retro input product", font=FONT_SMALL, fill="#64748b")

    panels = [
        _panel("SOURCE product", decoded["source_smiles"], "retro input", source=True),
        _panel("S0 decode", decoded["s0_smiles"], f"official={decoded['s0_official_correct']}"),
        _panel("Smid decode", decoded["smid_smiles"], f"official={decoded['smid_official_correct']}"),
        _panel("Residual-only", decoded["residual_only_smiles"], f"official={decoded['residual_only_official_correct']}"),
        _panel("S1 / full", decoded["s1_smiles"], f"official={decoded['s1_official_correct']}"),
        _panel("GT reactants", decoded["gt_smiles"], "target", gt=True),
    ]
    for idx, panel in enumerate(panels):
        x = margin + idx * (panel.width + gap)
        card.paste(panel, (x, y_panels))
    ensure_dir(out_path.parent)
    card.save(out_path)


def _write_gallery(out_dir: Path, manifest: pd.DataFrame, image_paths: List[Path]) -> None:
    rows = []
    for _, row in manifest.iterrows():
        rel = Path("figures") / Path(str(row["figure"])).name
        rows.append(
            [
                str(row["pattern"]),
                str(int(row["sample_id"])),
                str(int(row["cell_n"])),
                str(row["merged_endpoint_mode"]),
                str(row["merged_latent_mode"]),
                f"{row['s0_edit_pair_f1']:.3f}/{row['smid_edit_pair_f1']:.3f}/{float(row.get('residual_only_edit_pair_f1', float('nan'))):.3f}/{row['s1_edit_pair_f1']:.3f}",
                f"{row['program_atypicality']:.3f}",
                f"{row['best_alpha']:.3f}",
                str(row["response_type"]),
                str(rel),
            ]
        )
    lines = [
        "# Source-Labeled Off-Diagonal Failure Batch",
        "",
        "Generated from the 20260506 raw-anchor merged taxonomy. Each card includes the retro source product, S0, Smid, residual-only, S1, and GT reactants.",
        "",
        "Contact sheet: `offdiag_source_labeled_contact_sheet.png`",
        "",
        markdown_table(
            ["pattern", "sample", "cell n", "endpoint", "latent", "edit S0/Smid/res/S1", "prog atyp", "alpha", "response", "figure"],
            rows,
        ),
        "",
    ]
    (out_dir / "offdiag_source_labeled_gallery.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    fig_dir = ensure_dir(out_dir / "figures")
    assignments = pd.read_csv(args.assignments)
    features = pd.read_csv(args.features)
    patterns = {part.strip() for part in str(args.patterns).split(",") if part.strip()}
    exclude_sample_ids = _parse_int_set(args.exclude_sample_ids)
    selected = _select_rows(
        assignments,
        features,
        samples_per_cell=args.samples_per_cell,
        seed=args.seed,
        patterns=patterns,
        exclude_sample_ids=exclude_sample_ids,
    )
    if len(selected) == 0:
        raise SystemExit("No selected rows.")

    device = torch.device(args.device)
    model, _cfg = load_model(args.checkpoint, device)
    dataset = load_h5_dataset("test")

    manifest_rows: List[Dict[str, Any]] = []
    image_paths: List[Path] = []
    for _, row in selected.iterrows():
        decoded = _decode_sample(model, dataset, int(row["sample_id"]), device, args.s0_source)
        image_path = fig_dir / f"{row['pattern']}_{int(row['sample_id'])}_source_labeled.png"
        row_payload = row.to_dict()
        row_payload.update(decoded)
        row_payload["residual_only_edit_pair_f1"] = float(decoded["residual_only_edit_pair_f1"])
        row_payload["figure"] = str(image_path)
        _render_card(pd.Series(row_payload), decoded, image_path)
        image_paths.append(image_path)
        manifest_rows.append(row_payload)

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(out_dir / "offdiag_source_labeled_manifest.csv", index=False)
    _contact_sheet(image_paths, out_dir / "offdiag_source_labeled_contact_sheet.png", cols=2)
    _write_gallery(out_dir, manifest, image_paths)
    print(f"Wrote {len(manifest)} source-labeled cards to {out_dir}")


if __name__ == "__main__":
    main()
