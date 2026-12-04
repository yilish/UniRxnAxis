from __future__ import annotations

import argparse
import csv
import gzip
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List

import h5py
import pandas as pd
import torch
from rdkit import RDLogger
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import DEFAULT_CHECKPOINT, DEFAULT_OUTPUT_ROOT, ensure_dir, load_h5_dataset, load_model  # noqa: E402
from analysis.readout.eval_parallel_vs_residual import _eval_sample  # noqa: E402
from analysis.readout.schneider_reconstruction_sweep import _evaluate_variants  # noqa: E402
from build_h5_dataset import _create_datasets, _drop_isolated_reagent_fragments, _flush_batch, process_reaction  # noqa: E402
from data.dataset_h5 import UniRxnFlowH5Dataset  # noqa: E402


OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto_tpl_baseline_sanity"
ZIP_PATH = ROOT / "data" / "data_set.zip"
ZIP_MEMBER = "data_set/uspto_1k_TPL_test.tsv.gzip"


@dataclass(frozen=True)
class BuildSummary:
    variant_name: str
    requested_rows: int
    usable_rows: int
    process_fail_rows: int
    parse_fail_rows: int


@dataclass(frozen=True)
class TplVariant:
    name: str
    rxn_field: str
    transform: Callable[[str], str | None]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Small-batch baseline sanity on USPTO-1k-TPL mapped_rxn.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--zip-path", type=Path, default=ZIP_PATH)
    parser.add_argument("--zip-member", type=str, default=ZIP_MEMBER)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--max-test-samples", type=int, default=512)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rebuild-cache", action="store_true")
    return parser.parse_args()


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _iter_tpl_rows(zip_path: Path, member_name: str) -> Iterable[Dict[str, str]]:
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(member_name, "r") as raw_member:
            with gzip.open(raw_member, "rt", encoding="utf-8", newline="") as gz_text:
                reader = csv.DictReader(gz_text, delimiter="\t")
                for row in reader:
                    yield row


def _tpl_variants() -> List[TplVariant]:
    return [
        TplVariant(
            name="mapped_rxn_direct",
            rxn_field="mapped_rxn",
            transform=lambda rxn: rxn,
        ),
        TplVariant(
            name="mapped_rxn_dropfrag",
            rxn_field="mapped_rxn",
            transform=lambda rxn: _drop_isolated_reagent_fragments(rxn),
        ),
    ]


def _build_tpl_h5(
    *,
    zip_path: Path,
    member_name: str,
    variant: TplVariant,
    max_rows: int,
    cache_dir: Path,
    rebuild_cache: bool,
) -> tuple[Path, pd.DataFrame, BuildSummary]:
    h5_path = cache_dir / f"{variant.name}_tpl_test_{max_rows}.h5"
    meta_path = cache_dir / f"{variant.name}_tpl_test_{max_rows}_meta.csv"

    if (not rebuild_cache) and h5_path.exists() and meta_path.exists():
        meta_df = pd.read_csv(meta_path)
        summary = BuildSummary(
            variant_name=variant.name,
            requested_rows=int(max_rows),
            usable_rows=int((meta_df["status"] == "usable").sum()) if "status" in meta_df.columns else int(len(meta_df)),
            process_fail_rows=int((meta_df["status"] == "process_failed").sum()) if "status" in meta_df.columns else 0,
            parse_fail_rows=int((meta_df["status"] == "missing_mapped_rxn").sum()) if "status" in meta_df.columns else 0,
        )
        return h5_path, meta_df, summary

    ensure_dir(cache_dir)
    records: List[Dict[str, Any]] = []
    kept_payloads: List[Dict[str, Any]] = []
    process_fail_rows = 0
    parse_fail_rows = 0

    with h5py.File(h5_path, "w") as h5f:
        _create_datasets(h5f)
        for idx, row in enumerate(_iter_tpl_rows(zip_path, member_name)):
            if idx >= int(max_rows):
                break
            raw_rxn = str(row.get(variant.rxn_field, "") or "").strip()
            if not raw_rxn:
                parse_fail_rows += 1
                records.append(
                    {
                        "row_index": idx,
                        "status": "missing_mapped_rxn",
                        "variant_name": variant.name,
                        "source": str(row.get("source", "")),
                        "retro_template": str(row.get("retro_template", "")),
                        "template_hash": str(row.get("template_hash", "")),
                    }
                )
                continue
            try:
                mapped_rxn = variant.transform(raw_rxn)
            except Exception:
                mapped_rxn = None
            if not mapped_rxn:
                process_fail_rows += 1
                records.append(
                    {
                        "row_index": idx,
                        "status": "transform_failed",
                        "variant_name": variant.name,
                        "source": str(row.get("source", "")),
                        "retro_template": str(row.get("retro_template", "")),
                        "template_hash": str(row.get("template_hash", "")),
                    }
                )
                continue
            try:
                payload = process_reaction(mapped_rxn, 0)
            except Exception:
                payload = None
            if payload is None:
                process_fail_rows += 1
                records.append(
                    {
                        "row_index": idx,
                        "status": "process_failed",
                        "variant_name": variant.name,
                        "source": str(row.get("source", "")),
                        "retro_template": str(row.get("retro_template", "")),
                        "template_hash": str(row.get("template_hash", "")),
                        "mapped_rxn": mapped_rxn,
                    }
                )
                continue
            kept_payloads.append(payload)
            records.append(
                {
                    "row_index": idx,
                    "status": "usable",
                    "variant_name": variant.name,
                    "source": str(row.get("source", "")),
                    "retro_template": str(row.get("retro_template", "")),
                    "template_hash": str(row.get("template_hash", "")),
                    "mapped_rxn": mapped_rxn,
                }
            )
        _flush_batch(h5f, kept_payloads)

    meta_df = pd.DataFrame(records)
    meta_df.to_csv(meta_path, index=False)
    summary = BuildSummary(
        variant_name=variant.name,
        requested_rows=int(max_rows),
        usable_rows=int((meta_df["status"] == "usable").sum()),
        process_fail_rows=int(process_fail_rows),
        parse_fail_rows=int(parse_fail_rows),
    )
    return h5_path, meta_df, summary


def _baseline_rows_for_dataset(
    *,
    model: torch.nn.Module,
    device: torch.device,
    dataset: Any,
    source_view: str,
    include_no_update: bool = True,
    eval_batch_size: int,
) -> List[Dict[str, Any]]:
    variant_names = ["full", "residual_only", "parallel_only"]
    if include_no_update:
        variant_names.append("no_update")
    rows: List[Dict[str, Any]] = []
    for direction in ("forward", "retro"):
        eval_rows = _evaluate_variants(
            model=model,
            device=device,
            dataset=dataset,
            direction=direction,
            batch_size=int(eval_batch_size),
            variant_names=variant_names,
        )
        for row in eval_rows:
            row["source_view"] = source_view
            rows.append(row)
    return rows


def _summary_markdown(build_summaries: List[BuildSummary], metrics_df: pd.DataFrame) -> str:
    def _m(source_view: str, direction: str, variant_name: str) -> float:
        sub = metrics_df[
            (metrics_df["source_view"] == source_view)
            & (metrics_df["direction"] == direction)
            & (metrics_df["variant_name"] == variant_name)
        ]
        return float(sub["official_accuracy"].iloc[0])

    ref_fwd = _m("uspto_reference", "forward", "full")
    ref_retro = _m("uspto_reference", "retro", "full")

    rows = []
    for row in metrics_df.itertuples(index=False):
        rows.append(
            [
                row.source_view,
                row.direction,
                row.variant_name,
                str(int(row.samples)),
                f"{row.official_accuracy:.4f}",
            ]
        )

    build_lines = []
    for summary in build_summaries:
        build_lines.extend(
            [
                f"### {summary.variant_name}",
                f"- requested rows: `{summary.requested_rows}`",
                f"- usable rows: `{summary.usable_rows}`",
                f"- process_failed rows: `{summary.process_fail_rows}`",
                f"- missing_mapped_rxn rows: `{summary.parse_fail_rows}`",
                "",
            ]
        )

    takeaway_lines = [
        "## Main Takeaway",
        "",
        "这次直接使用 `USPTO_1k_TPL` 的模板数据入口，对小 batch 做官方 decode sanity。",
    ]
    for source_view in sorted(x for x in metrics_df["source_view"].unique() if x != "uspto_reference"):
        tpl_fwd = _m(source_view, "forward", "full")
        tpl_retro = _m(source_view, "retro", "full")
        takeaway_lines.append(
            f"- `{source_view}`: forward/full `{tpl_fwd:.4f}`，retro/full `{tpl_retro:.4f}`。"
        )
    takeaway_lines.append(
        f"- 同样样本量下的原始 USPTO H5 参考是：forward `{ref_fwd:.4f}`，retro `{ref_retro:.4f}`。"
    )

    lines = [
        "# USPTO-1k-TPL Small-Batch Baseline Sanity",
        "",
        *takeaway_lines,
        "",
        "## Build Summary",
        "",
        *build_lines,
        "",
        "## Metrics",
        "",
    ]
    lines.append("| source_view | direction | variant | samples | official_acc |")
    lines.append("| --- | --- | --- | --- | --- |")
    for row in rows:
        lines.append(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} |")
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- 这里的 `TPL` 只做官方 decode sanity，还没有接 template readout 或 template prototype。",
            "- 这个 checkpoint 当前 `rxn_class_enabled=False`，所以缺少 USPTO-50K coarse class 不是这轮 baseline 的主障碍。",
            "- 如果 `TPL mapped_rxn` 的 full baseline 仍远低于原始 H5 参考，就说明问题主要来自数据分布/构造差异，而不是 Schneider 式的 source-view 重建失败。",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    RDLogger.DisableLog("rdApp.*")

    output_dir = ensure_dir(args.output_dir)
    cache_dir = ensure_dir(output_dir / "cache")
    device = torch.device(args.device)
    model, _ = load_model(args.checkpoint, device)

    build_summaries: List[BuildSummary] = []
    meta_frames: List[pd.DataFrame] = []
    tpl_rows: List[Dict[str, Any]] = []
    for tpl_variant in _tpl_variants():
        h5_path, meta_df, build_summary = _build_tpl_h5(
            zip_path=args.zip_path,
            member_name=args.zip_member,
            variant=tpl_variant,
            max_rows=int(args.max_test_samples),
            cache_dir=cache_dir,
            rebuild_cache=bool(args.rebuild_cache),
        )
        dataset = UniRxnFlowH5Dataset(
            str(h5_path),
            load_delta_b=True,
            load_rxn_smiles=True,
            h5_preload_mode="none",
        )
        tpl_rows.extend(
            _baseline_rows_for_dataset(
                model=model,
                device=device,
                dataset=dataset,
                source_view=tpl_variant.name,
                eval_batch_size=int(args.eval_batch_size),
            )
        )
        build_summaries.append(build_summary)
        meta_frames.append(meta_df)

    uspto_reference = load_h5_dataset("test")
    if len(uspto_reference) > int(args.max_test_samples):
        uspto_reference = Subset(uspto_reference, list(range(int(args.max_test_samples))))
    ref_rows = _baseline_rows_for_dataset(
        model=model,
        device=device,
        dataset=uspto_reference,
        source_view="uspto_reference",
        eval_batch_size=int(args.eval_batch_size),
    )

    metrics_df = pd.DataFrame(tpl_rows + ref_rows)
    metrics_df.to_csv(output_dir / "tpl_baseline_metrics.csv", index=False)
    pd.concat(meta_frames, ignore_index=True).to_csv(output_dir / "tpl_test_metadata.csv", index=False)
    _write_text(output_dir / "tpl_baseline_summary.md", _summary_markdown(build_summaries, metrics_df))


if __name__ == "__main__":
    main()
