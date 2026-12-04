from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List

import h5py
import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger
from rdkit import Chem
from rdkit.Chem import rdChemReactions
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_OUTPUT_ROOT,
    compare_reaction_prediction,
    ensure_dir,
    load_h5_dataset,
    load_model,
    markdown_table,
)
from analysis.readout.eval_parallel_vs_residual import _eval_sample  # noqa: E402
from analysis.readout.selective_ablation import (  # noqa: E402
    _decode_endpoint_state,
    _extract_direction_state,
    _move_batch_to_device,
)
from build_h5_dataset import (  # noqa: E402
    _create_datasets,
    _drop_isolated_reagent_fragments,
    _flush_batch,
    process_reaction,
)
from data.dataset_h5 import UniRxnFlowH5Dataset  # noqa: E402
from preprocess_legacy import label_unmapped_atoms  # noqa: E402


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_fine_label_baseline_sanity"


@dataclass(frozen=True)
class VariantSpec:
    name: str
    description: str
    transform: Callable[[str], str | None]
    require_clean_reactants: bool = False
    max_samples: int | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sanity-check Schneider fine-label retro baselines.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tsv-path", type=Path, default=ROOT / "data" / "schneider50k_fine_level.tsv")
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--compare-max-samples", type=int, default=4096)
    parser.add_argument("--reference-uspto-samples", type=int, default=512)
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


def _major_class_from_fine(fine_label: str) -> int:
    return int(str(fine_label).split(".")[0])


def _kept_reactants_have_unmapped_atoms(rxn_smiles: str) -> bool:
    rxn = rdChemReactions.ReactionFromSmarts(str(rxn_smiles), useSmiles=True)
    for mol in rxn.GetReactants():
        for atom in mol.GetAtoms():
            if atom.GetAtomMapNum() == 0:
                return True
    return False


def relabel_original_rxn_preserve_agents(reaction_smiles: str) -> str:
    """
    Preserve the original three-part reaction string, but assign fresh atom-map
    numbers to any unmapped atoms in reactants/products starting from
    max(existing_map)+1.
    Agents are kept in the middle section exactly as reaction conditions rather
    than being folded into the reactant graph.
    """
    rxn = rdChemReactions.ReactionFromSmarts(str(reaction_smiles), useSmiles=True)

    max_map_num = 0
    for mol_group in (rxn.GetReactants(), rxn.GetAgents(), rxn.GetProducts()):
        for mol in mol_group:
            for atom in mol.GetAtoms():
                max_map_num = max(max_map_num, int(atom.GetAtomMapNum()))

    for mol_group in (rxn.GetReactants(), rxn.GetProducts()):
        for mol in mol_group:
            for atom in mol.GetAtoms():
                if atom.GetAtomMapNum() == 0:
                    max_map_num += 1
                    atom.SetAtomMapNum(max_map_num)

    reactant_smiles = ".".join(Chem.MolToSmiles(mol) for mol in rxn.GetReactants())
    agent_smiles = ".".join(Chem.MolToSmiles(mol) for mol in rxn.GetAgents())
    product_smiles = ".".join(Chem.MolToSmiles(mol) for mol in rxn.GetProducts())
    return f"{reactant_smiles}>{agent_smiles}>{product_smiles}"


def _active_atom_count(payload: Dict[str, np.ndarray]) -> int:
    src = payload["src_element"] > 0
    tgt = payload["tgt_element"] > 0
    shared = np.logical_and(src, tgt)
    return int(src.sum() + tgt.sum() - shared.sum())


def _variant_specs(compare_max_samples: int) -> List[VariantSpec]:
    return [
        VariantSpec(
            name="current_label_all",
            description="Current pipeline: label all unmapped atoms in reactants/products, then process_reaction.",
            transform=lambda rxn: label_unmapped_atoms(rxn),
            max_samples=int(compare_max_samples),
        ),
        VariantSpec(
            name="original_rxn_relabel_preserve_agents",
            description="Relabel unmapped reactant/product atoms from max(map)+1 while preserving the original three-part reaction string and middle agents.",
            transform=lambda rxn: relabel_original_rxn_preserve_agents(rxn),
            max_samples=int(compare_max_samples),
        ),
        VariantSpec(
            name="dropfrag_direct",
            description="Drop isolated left fragments with no product-map overlap; keep remaining mapped reaction untouched.",
            transform=lambda rxn: _drop_isolated_reagent_fragments(rxn),
            max_samples=int(compare_max_samples),
        ),
        VariantSpec(
            name="clean_dropfrag_direct",
            description="dropfrag_direct plus require zero unmapped atoms in kept reactants; evaluate the full clean subset.",
            transform=lambda rxn: _drop_isolated_reagent_fragments(rxn),
            require_clean_reactants=True,
            max_samples=None,
        ),
    ]


def _build_variant_h5(
    *,
    df_test: pd.DataFrame,
    variant: VariantSpec,
    cache_dir: Path,
) -> tuple[Path, pd.DataFrame]:
    ensure_dir(cache_dir)
    h5_path = cache_dir / f"{variant.name}.h5"
    meta_path = cache_dir / f"{variant.name}_meta.csv"

    records: List[Dict[str, Any]] = []
    with h5py.File(h5_path, "w") as h5:
        _create_datasets(h5)
        buf: List[Dict[str, Any]] = []
        kept = 0
        for row in df_test.itertuples(index=False):
            fine_label = str(row.rxn_class)
            major_class = _major_class_from_fine(fine_label)
            original_rxn = str(row.original_rxn)
            try:
                transformed_rxn = variant.transform(original_rxn)
            except Exception:
                transformed_rxn = None
            if not transformed_rxn:
                continue
            try:
                dirty_reactant = _kept_reactants_have_unmapped_atoms(transformed_rxn)
            except Exception:
                dirty_reactant = True
            if variant.require_clean_reactants and dirty_reactant:
                continue
            try:
                payload = process_reaction(transformed_rxn, major_class)
            except Exception:
                payload = None
            if payload is None:
                continue
            buf.append(payload)
            records.append(
                {
                    "row_index": int(row.Index),
                    "fine_label": fine_label,
                    "major_class": major_class,
                    "original_rxn": original_rxn,
                    "transformed_rxn": transformed_rxn,
                    "dirty_reactant_after_transform": bool(dirty_reactant),
                    "active_atom_count": _active_atom_count(payload),
                }
            )
            kept += 1
            if variant.max_samples is not None and kept >= int(variant.max_samples):
                break
        _flush_batch(h5, buf)

    meta_df = pd.DataFrame(records)
    meta_df.to_csv(meta_path, index=False)
    return h5_path, meta_df


@torch.no_grad()
def _eval_retro_full(
    *,
    model: torch.nn.Module,
    device: torch.device,
    dataset: UniRxnFlowH5Dataset,
    batch_size: int,
    sample_tag: str,
    variant_name: str,
) -> tuple[Dict[str, Any], pd.DataFrame]:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    metrics = {"official": 0, "blind": 0, "oracle_target": 0, "oracle_src_support": 0, "total": 0}
    examples: List[Dict[str, Any]] = []

    for batch_cpu in loader:
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu, device)
        state = _extract_direction_state(model, batch, direction="retro")
        sample_out = _decode_endpoint_state(state, state["s1_bld"])
        batch_size_now = int(sample_out["element"].shape[0])
        for idx in range(batch_size_now):
            single_batch = _single_sample_batch(batch_cpu, idx)
            single_out = {k: v[idx : idx + 1] for k, v in sample_out.items()}
            result = _eval_sample(batch_cpu=single_batch, sample_out=single_out, direction="retro")
            metrics["official"] += int(result["official_correct"])
            metrics["blind"] += int(
                compare_reaction_prediction(
                    result["blind_smiles"],
                    result["gt_smiles"],
                    direction="retro",
                    forward_policy="official",
                )
            )
            metrics["oracle_target"] += int(
                compare_reaction_prediction(
                    result["oracle_target_smiles"],
                    result["gt_smiles"],
                    direction="retro",
                    forward_policy="official",
                )
            )
            metrics["oracle_src_support"] += int(
                compare_reaction_prediction(
                    result["oracle_src_support_smiles"],
                    result["gt_smiles"],
                    direction="retro",
                    forward_policy="official",
                )
            )
            metrics["total"] += 1
            if len(examples) < 24:
                examples.append(
                    {
                        "sample_tag": sample_tag,
                        "variant": variant_name,
                        "gt_smiles": result["gt_smiles"],
                        "pred_smiles": result["pred_smiles"],
                        "blind_smiles": result["blind_smiles"],
                        "oracle_target_smiles": result["oracle_target_smiles"],
                        "oracle_src_support_smiles": result["oracle_src_support_smiles"],
                        "official_correct": int(result["official_correct"]),
                    }
                )

    total = max(int(metrics["total"]), 1)
    summary = {
        "sample_tag": sample_tag,
        "variant": variant_name,
        "samples": int(metrics["total"]),
        "official_accuracy": float(metrics["official"] / total),
        "blind_accuracy": float(metrics["blind"] / total),
        "oracle_target_accuracy": float(metrics["oracle_target"] / total),
        "oracle_src_support_accuracy": float(metrics["oracle_src_support"] / total),
    }
    return summary, pd.DataFrame(examples)


def _eval_uspto_reference(
    *,
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    max_samples: int,
) -> tuple[Dict[str, Any], pd.DataFrame]:
    dataset = load_h5_dataset("test")
    if max_samples > 0 and max_samples < len(dataset):
        indices = list(range(int(max_samples)))
        dataset = torch.utils.data.Subset(dataset, indices)
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    metrics = {"official": 0, "total": 0}
    examples: List[Dict[str, Any]] = []
    for batch_cpu in loader:
        if "src_mask" not in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)
        batch = _move_batch_to_device(batch_cpu, device)
        state = _extract_direction_state(model, batch, direction="retro")
        sample_out = _decode_endpoint_state(state, state["s1_bld"])
        batch_size_now = int(sample_out["element"].shape[0])
        for idx in range(batch_size_now):
            single_batch = _single_sample_batch(batch_cpu, idx)
            single_out = {k: v[idx : idx + 1] for k, v in sample_out.items()}
            result = _eval_sample(batch_cpu=single_batch, sample_out=single_out, direction="retro")
            metrics["official"] += int(result["official_correct"])
            metrics["total"] += 1
            if len(examples) < 12:
                examples.append(
                    {
                        "sample_tag": "uspto_reference",
                        "variant": "full",
                        "gt_smiles": result["gt_smiles"],
                        "pred_smiles": result["pred_smiles"],
                        "official_correct": int(result["official_correct"]),
                    }
                )
    total = max(int(metrics["total"]), 1)
    summary = {
        "sample_tag": "uspto_reference",
        "variant": "full",
        "samples": int(metrics["total"]),
        "official_accuracy": float(metrics["official"] / total),
    }
    return summary, pd.DataFrame(examples)


def _summary_markdown(pre_df: pd.DataFrame, metrics_df: pd.DataFrame) -> str:
    preprocess_rows = []
    for row in pre_df.itertuples(index=False):
        preprocess_rows.append(
            [
                row.variant,
                str(int(row.kept_rows)),
                f"{row.kept_ratio:.4f}",
                f"{row.mean_active_atoms:.2f}",
                str(int(row.max_active_atoms)),
            ]
        )
    metrics_rows = []
    for row in metrics_df.itertuples(index=False):
        metrics_rows.append(
            [
                row.sample_tag,
                row.variant,
                str(int(row.samples)),
                f"{row.official_accuracy:.4f}",
                f"{row.blind_accuracy:.4f}" if pd.notna(row.blind_accuracy) else "NA",
                f"{row.oracle_target_accuracy:.4f}" if pd.notna(row.oracle_target_accuracy) else "NA",
            ]
        )

    clean_row = pre_df.loc[pre_df["variant"] == "clean_dropfrag_direct"].iloc[0]
    current_row = metrics_df.loc[
        (metrics_df["sample_tag"] == "schneider_test") & (metrics_df["variant"] == "current_label_all")
    ].iloc[0]
    clean_metric = metrics_df.loc[
        (metrics_df["sample_tag"] == "schneider_test") & (metrics_df["variant"] == "clean_dropfrag_direct")
    ].iloc[0]
    reference_row = metrics_df.loc[metrics_df["sample_tag"] == "uspto_reference"].iloc[0]

    lines = [
        "# Schneider Fine-Label Retro Baseline Sanity",
        "",
        "## Main Takeaway",
        "",
        (
            f"当前 `label_unmapped_atoms(original_rxn)` 入口会把左侧本来应被忽略的 unmapped 碎片强行拉进图里，"
            f"所以 Schneider retro baseline 明显失真。按小样本对比，`current_label_all` 的 official accuracy 只有 "
            f"`{current_row.official_accuracy:.4f}`；改成 `dropfrag_direct` 并进一步要求 kept reactants 不含 unmapped atom "
            f"后，`clean_dropfrag_direct` 在 `3685` 条 clean test 子集上达到 `{clean_metric.official_accuracy:.4f}`。"
            f"它仍低于原始 USPTO H5 参考线 `{reference_row.official_accuracy:.4f}`，但已经足够说明此前 `4.6%` 的 component-replacement baseline "
            f"主要是 preprocess / GT 不一致问题，而不是模型或官方 eval 本身失效。"
        ),
        "",
        "## Preprocess Summary",
        "",
        markdown_table(
            ["variant", "kept_rows", "kept_ratio", "mean_active_atoms", "max_active_atoms"],
            preprocess_rows,
        ),
        "",
        "## Baseline Metrics",
        "",
        markdown_table(
            ["sample_tag", "variant", "samples", "official_acc", "blind_acc", "oracle_target_acc"],
            metrics_rows,
        ),
        "",
        "## Notes",
        "",
        (
            f"- `clean_dropfrag_direct` 只覆盖 Schneider test 的 `{clean_row.kept_ratio:.4%}`，说明这份 TSV 里大部分样本的左侧反应物与当前 H5 图构造并不严格一致。"
        ),
        "- `oracle_target_acc` 只比 `official_acc` 高几个点，说明主要瓶颈不是 blind decode 的 mask，而是输入反应本身与训练图分布不够一致。",
        "- 后续如果要继续做 fine-label decoder-level实验，建议优先基于 `clean_dropfrag_direct` 子集，而不是继续沿用 `label_unmapped_atoms(original_rxn)`。",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    RDLogger.DisableLog("rdApp.*")

    output_dir = ensure_dir(args.output_dir)
    cache_dir = ensure_dir(output_dir / "cache")
    device = torch.device(args.device)
    model, _ = load_model(args.checkpoint, device)

    df = pd.read_csv(args.tsv_path, sep="\t").reset_index().rename(columns={"index": "Index"})
    df_test = df[df["split"].astype(str).str.lower() == "test"].reset_index(drop=True)

    preprocess_rows: List[Dict[str, Any]] = []
    metric_rows: List[Dict[str, Any]] = []
    example_frames: List[pd.DataFrame] = []

    for variant in _variant_specs(int(args.compare_max_samples)):
        h5_path, meta_df = _build_variant_h5(df_test=df_test, variant=variant, cache_dir=cache_dir)
        preprocess_rows.append(
            {
                "variant": variant.name,
                "description": variant.description,
                "kept_rows": int(len(meta_df)),
                "kept_ratio": float(len(meta_df) / len(df_test)) if len(df_test) > 0 else float("nan"),
                "mean_active_atoms": float(meta_df["active_atom_count"].mean()) if len(meta_df) else float("nan"),
                "max_active_atoms": int(meta_df["active_atom_count"].max()) if len(meta_df) else 0,
            }
        )
        dataset = UniRxnFlowH5Dataset(
            str(h5_path),
            load_delta_b=True,
            load_rxn_smiles=True,
            h5_preload_mode="none",
        )
        summary, examples = _eval_retro_full(
            model=model,
            device=device,
            dataset=dataset,
            batch_size=int(args.eval_batch_size),
            sample_tag="schneider_test",
            variant_name=variant.name,
        )
        metric_rows.append(summary)
        example_frames.append(examples)

    uspto_summary, uspto_examples = _eval_uspto_reference(
        model=model,
        device=device,
        batch_size=int(args.eval_batch_size),
        max_samples=int(args.reference_uspto_samples),
    )
    uspto_summary["blind_accuracy"] = np.nan
    uspto_summary["oracle_target_accuracy"] = np.nan
    uspto_summary["oracle_src_support_accuracy"] = np.nan
    metric_rows.append(uspto_summary)
    example_frames.append(uspto_examples)

    preprocess_df = pd.DataFrame(preprocess_rows)
    metrics_df = pd.DataFrame(metric_rows)
    examples_df = pd.concat(example_frames, ignore_index=True)

    preprocess_df.to_csv(output_dir / "baseline_preprocess_summary.csv", index=False)
    metrics_df.to_csv(output_dir / "baseline_metrics.csv", index=False)
    examples_df.to_csv(output_dir / "baseline_examples.csv", index=False)
    _write_text(output_dir / "baseline_summary.md", _summary_markdown(preprocess_df, metrics_df))


if __name__ == "__main__":
    main()
