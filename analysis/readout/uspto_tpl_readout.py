from __future__ import annotations

import argparse
import csv
import gzip
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_OUTPUT_ROOT,
    compute_direction_delta_z_batch,
    ensure_dir,
    markdown_table,
)
from build_h5_dataset import _create_datasets, _drop_isolated_reagent_fragments, _flush_batch, process_reaction  # noqa: E402
from data.dataset_h5 import UniRxnFlowH5Dataset  # noqa: E402
from analysis.readout.fine_label_readout import _move_batch_to_device  # noqa: E402
from analysis.readout.common import load_model  # noqa: E402


ZIP_PATH = ROOT / "data" / "data_set.zip"
TRAIN_MEMBER = "data_set/uspto_1k_TPL_train_valid.tsv.gzip"
TEST_MEMBER = "data_set/uspto_1k_TPL_test.tsv.gzip"
OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto_tpl_template_readout"

OBJECT_ORDER = ["s0", "s1", "delta_z", "delta_z_parallel", "delta_z_perp"]
OBJECT_LABELS = {
    "s0": "S0",
    "s1": "S1",
    "delta_z": "Δz",
    "delta_z_parallel": "Δz_parallel",
    "delta_z_perp": "Δz_perp",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Frozen template readout on USPTO-1k-TPL.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--zip-path", type=Path, default=ZIP_PATH)
    parser.add_argument("--train-member", type=str, default=TRAIN_MEMBER)
    parser.add_argument("--test-member", type=str, default=TEST_MEMBER)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--cutoff", type=int, default=500)
    parser.add_argument("--max-train-per-template", type=int, default=300)
    parser.add_argument("--max-test-per-template", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument(
        "--s0-source",
        choices=["adapted", "raw_anchor"],
        default="adapted",
        help="S0 definition passed to compute_direction_delta_z_batch.",
    )
    return parser.parse_args()


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _iter_rows(zip_path: Path, member_name: str) -> Iterable[Dict[str, str]]:
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(member_name, "r") as raw_member:
            with gzip.open(raw_member, "rt", encoding="utf-8", newline="") as gz_text:
                reader = csv.DictReader(gz_text, delimiter="\t")
                for row in reader:
                    yield row


def _count_templates(zip_path: Path, member_name: str) -> Counter[str]:
    counter: Counter[str] = Counter()
    for row in _iter_rows(zip_path, member_name):
        counter[str(row["template_hash"])] += 1
    return counter


def _build_filter_outputs(
    out_dir: Path,
    train_counts: Counter[str],
    test_counts: Counter[str],
    *,
    cutoff: int,
) -> List[str]:
    labels = sorted(set(train_counts) | set(test_counts))
    rows = []
    kept_labels: List[str] = []
    for label in labels:
        train_count = int(train_counts.get(label, 0))
        test_count = int(test_counts.get(label, 0))
        keep = train_count >= int(cutoff)
        if keep:
            kept_labels.append(label)
        rows.append(
            {
                "template_hash": label,
                "train_count": train_count,
                "test_count": test_count,
                "kept": bool(keep),
            }
        )
    counts_df = pd.DataFrame(rows).sort_values(["kept", "train_count", "test_count", "template_hash"], ascending=[False, False, False, True]).reset_index(drop=True)
    counts_df.to_csv(out_dir / "template_counts.csv", index=False)
    top_df = counts_df.head(25)
    summary_md = "\n".join(
        [
            "# USPTO-1k-TPL Template Filter Summary",
            "",
            f"- cutoff: `train_count >= {int(cutoff)}`",
            f"- kept templates: `{int(counts_df['kept'].sum())}` / `{int(len(counts_df))}`",
            f"- kept train rows: `{int(counts_df.loc[counts_df['kept'], 'train_count'].sum())}`",
            f"- kept test rows: `{int(counts_df.loc[counts_df['kept'], 'test_count'].sum())}`",
            "",
            "## Top template counts",
            "",
            markdown_table(
                ["Template Hash", "Train", "Test", "Kept"],
                [
                    [
                        str(row["template_hash"]),
                        int(row["train_count"]),
                        int(row["test_count"]),
                        str(bool(row["kept"])),
                    ]
                    for _, row in top_df.iterrows()
                ],
            ),
        ]
    )
    _write_text(out_dir / "template_filter_summary.md", summary_md)
    return kept_labels


def _build_split_h5(
    *,
    zip_path: Path,
    member_name: str,
    split_name: str,
    kept_labels: set[str],
    max_per_template: int | None,
    cache_dir: Path,
    rebuild_cache: bool,
) -> tuple[Path, pd.DataFrame]:
    cap_tag = "all" if max_per_template is None or int(max_per_template) <= 0 else f"cap{int(max_per_template)}"
    h5_path = cache_dir / f"{split_name}_tpl_dropfrag_{cap_tag}.h5"
    meta_path = cache_dir / f"{split_name}_tpl_dropfrag_{cap_tag}_meta.csv"
    if (not rebuild_cache) and h5_path.exists() and meta_path.exists():
        return h5_path, pd.read_csv(meta_path)

    ensure_dir(cache_dir)
    rows: List[Dict[str, Any]] = []
    label_counts: Counter[str] = Counter()
    with h5py.File(h5_path, "w") as h5f:
        _create_datasets(h5f)
        buf: List[Dict[str, Any]] = []
        row_index = 0
        for row in _iter_rows(zip_path, member_name):
            template_hash = str(row["template_hash"])
            if template_hash not in kept_labels:
                continue
            if max_per_template is not None and int(max_per_template) > 0 and label_counts[template_hash] >= int(max_per_template):
                continue
            mapped_rxn = str(row.get("mapped_rxn", "") or "").strip()
            if not mapped_rxn:
                continue
            try:
                transformed = _drop_isolated_reagent_fragments(mapped_rxn)
            except Exception:
                transformed = None
            if not transformed:
                continue
            try:
                payload = process_reaction(transformed, 0)
            except Exception:
                payload = None
            if payload is None:
                continue
            buf.append(payload)
            rows.append(
                {
                    "row_index": row_index,
                    "template_hash": template_hash,
                    "retro_template": str(row.get("retro_template", "")),
                    "source": str(row.get("source", "")),
                    "mapped_rxn": mapped_rxn,
                    "transformed_rxn": transformed,
                }
            )
            label_counts[template_hash] += 1
            row_index += 1
            if len(buf) >= 512:
                _flush_batch(h5f, buf)
                buf.clear()
        _flush_batch(h5f, buf)

    meta_df = pd.DataFrame(rows)
    meta_df.to_csv(meta_path, index=False)
    return h5_path, meta_df


def _extract_direction_objects(
    *,
    model: torch.nn.Module,
    device: torch.device,
    h5_path: Path,
    direction: str,
    batch_size: int,
    cache_dir: Path,
    split_name: str,
    rebuild_cache: bool,
    s0_source: str = "adapted",
) -> Dict[str, Path]:
    suffix = "" if str(s0_source) == "adapted" else f"_{s0_source}"
    object_paths = {name: cache_dir / f"{split_name}_{direction}{suffix}_{name}.pt" for name in OBJECT_ORDER}
    if (not rebuild_cache) and all(path.exists() for path in object_paths.values()):
        return object_paths

    dataset = UniRxnFlowH5Dataset(
        str(h5_path),
        load_delta_b=True,
        load_rxn_smiles=True,
        h5_preload_mode="none",
    )
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    chunks = {name: [] for name in OBJECT_ORDER}

    for batch_cpu in loader:
        batch = _move_batch_to_device(batch_cpu, device)
        out = compute_direction_delta_z_batch(model, batch, direction=direction, s0_source=s0_source)
        delta_parallel = out["delta_z"] - out["delta_z_perp"]
        chunks["s0"].append(out["s0"].cpu().to(torch.float16))
        chunks["s1"].append(out["s1"].cpu().to(torch.float16))
        chunks["delta_z"].append(out["delta_z"].cpu().to(torch.float16))
        chunks["delta_z_parallel"].append(delta_parallel.cpu().to(torch.float16))
        chunks["delta_z_perp"].append(out["delta_z_perp"].cpu().to(torch.float16))

    for object_name, path in object_paths.items():
        torch.save(torch.cat(chunks[object_name], dim=0), path)
    return object_paths


def _make_classifier() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", RidgeClassifier(alpha=1.0)),
        ]
    )


def _evaluate_readout(
    train_x: np.ndarray,
    train_labels: List[str],
    test_x: np.ndarray,
    test_labels: List[str],
) -> Dict[str, float]:
    labels = sorted(set(train_labels))
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    y_train = np.asarray([label_to_idx[x] for x in train_labels], dtype=np.int64)
    y_test = np.asarray([label_to_idx[x] for x in test_labels], dtype=np.int64)
    clf = _make_classifier()
    clf.fit(train_x, y_train)
    pred = clf.predict(test_x)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
    }


def _run_readouts(
    *,
    model: torch.nn.Module,
    device: torch.device,
    train_h5: Path,
    test_h5: Path,
    train_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    out_dir: Path,
    batch_size: int,
    rebuild_cache: bool,
    s0_source: str = "adapted",
) -> pd.DataFrame:
    cache_dir = ensure_dir(out_dir / "cache")
    rows: List[Dict[str, Any]] = []

    train_labels = train_meta["template_hash"].astype(str).tolist()
    test_labels = test_meta["template_hash"].astype(str).tolist()

    for direction in ("forward", "retro"):
        train_paths = _extract_direction_objects(
            model=model,
            device=device,
            h5_path=train_h5,
            direction=direction,
            batch_size=batch_size,
            cache_dir=cache_dir,
            split_name="train",
            rebuild_cache=rebuild_cache,
            s0_source=s0_source,
        )
        test_paths = _extract_direction_objects(
            model=model,
            device=device,
            h5_path=test_h5,
            direction=direction,
            batch_size=batch_size,
            cache_dir=cache_dir,
            split_name="test",
            rebuild_cache=rebuild_cache,
            s0_source=s0_source,
        )
        for object_name in OBJECT_ORDER:
            train_x = torch.load(train_paths[object_name], map_location="cpu").float().numpy()
            test_x = torch.load(test_paths[object_name], map_location="cpu").float().numpy()
            metrics = _evaluate_readout(train_x, train_labels, test_x, test_labels)
            rows.append(
                {
                    "direction": direction,
                    "s0_source": str(s0_source),
                    "object": object_name,
                    "accuracy": metrics["accuracy"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "train_samples": int(train_x.shape[0]),
                    "test_samples": int(test_x.shape[0]),
                    "num_templates": int(len(set(train_labels))),
                }
            )
    metrics_df = pd.DataFrame(rows).sort_values(["direction", "object"]).reset_index(drop=True)
    metrics_df.to_csv(out_dir / "template_readout_metrics.csv", index=False)
    return metrics_df


def _plot_metrics(metrics_df: pd.DataFrame, plot_path: Path) -> None:
    colors = {
        "s0": "#355070",
        "s1": "#6d597a",
        "delta_z": "#b56576",
        "delta_z_parallel": "#e56b6f",
        "delta_z_perp": "#eaac8b",
    }
    fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
    for ax, direction in zip(axes, ("forward", "retro")):
        sub = metrics_df[metrics_df["direction"] == direction].copy()
        ax.bar(
            [OBJECT_LABELS[x] for x in sub["object"]],
            sub["macro_f1"],
            color=[colors[x] for x in sub["object"]],
            alpha=0.9,
        )
        ax.set_title(f"{direction} template macro-F1")
        ax.grid(True, axis="y", alpha=0.3)
        ax.tick_params(axis="x", rotation=25)
    fig.suptitle("USPTO-1k-TPL Frozen Template Readout")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _build_summary(
    out_dir: Path,
    metrics_df: pd.DataFrame,
    train_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    cutoff: int,
    max_train_per_template: int,
    max_test_per_template: int,
) -> None:
    best_forward = metrics_df[metrics_df["direction"] == "forward"].sort_values(
        ["macro_f1", "balanced_accuracy", "accuracy"], ascending=False
    ).iloc[0]
    best_retro = metrics_df[metrics_df["direction"] == "retro"].sort_values(
        ["macro_f1", "balanced_accuracy", "accuracy"], ascending=False
    ).iloc[0]
    mean_rank = metrics_df.groupby("object")["macro_f1"].mean().sort_values(ascending=False)
    best_overall = str(mean_rank.index[0])

    summary_md = "\n\n".join(
        [
            "# USPTO-1k-TPL Template Readout Summary",
            "\n".join(
                [
                    f"- source view: `mapped_rxn_dropfrag`",
                    f"- cutoff: `train_count >= {int(cutoff)}`",
                    f"- max_train_per_template: `{int(max_train_per_template)}`",
                    f"- max_test_per_template: `{int(max_test_per_template)}`",
                    f"- train rows: `{int(len(train_meta))}`",
                    f"- test rows: `{int(len(test_meta))}`",
                    f"- kept templates: `{int(train_meta['template_hash'].nunique())}`",
                ]
            ),
            "## Main table",
            markdown_table(
                ["Direction", "Object", "Accuracy", "Balanced Acc", "Macro-F1"],
                [
                    [
                        row["direction"],
                        OBJECT_LABELS[row["object"]],
                        f"{row['accuracy']:.4f}",
                        f"{row['balanced_accuracy']:.4f}",
                        f"{row['macro_f1']:.4f}",
                    ]
                    for _, row in metrics_df.iterrows()
                ],
            ),
            "## Main answers",
            "\n".join(
                [
                    f"1. forward 最强对象是 `{OBJECT_LABELS[str(best_forward['object'])]}`，macro-F1 `{best_forward['macro_f1']:.4f}`。",
                    f"2. retro 最强对象是 `{OBJECT_LABELS[str(best_retro['object'])]}`，macro-F1 `{best_retro['macro_f1']:.4f}`。",
                    f"3. forward/retro 平均最强对象是 `{OBJECT_LABELS[best_overall]}`，这说明模板级 signal 最容易暴露在 `{OBJECT_LABELS[best_overall]}` 上。",
                    "4. 这是 representation-level template readout，不是 decoder-level template replacement；这里只回答哪里最可读，不回答 template 是否可直接替代真实 steering。",
                ]
            ),
        ]
    )
    _write_text(out_dir / "template_readout_summary.md", summary_md)


def main() -> None:
    RDLogger.DisableLog("rdApp.*")
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    cache_dir = ensure_dir(out_dir / "cache")

    train_counts = _count_templates(args.zip_path, args.train_member)
    test_counts = _count_templates(args.zip_path, args.test_member)
    kept_labels = _build_filter_outputs(out_dir, train_counts, test_counts, cutoff=int(args.cutoff))

    train_h5, train_meta = _build_split_h5(
        zip_path=args.zip_path,
        member_name=args.train_member,
        split_name="train",
        kept_labels=set(kept_labels),
        max_per_template=int(args.max_train_per_template),
        cache_dir=cache_dir,
        rebuild_cache=bool(args.rebuild_cache),
    )
    test_h5, test_meta = _build_split_h5(
        zip_path=args.zip_path,
        member_name=args.test_member,
        split_name="test",
        kept_labels=set(kept_labels),
        max_per_template=int(args.max_test_per_template),
        cache_dir=cache_dir,
        rebuild_cache=bool(args.rebuild_cache),
    )

    template_map = (
        pd.concat([train_meta[["template_hash", "retro_template"]], test_meta[["template_hash", "retro_template"]]], ignore_index=True)
        .drop_duplicates(subset=["template_hash"])
        .sort_values("template_hash")
        .reset_index(drop=True)
    )
    template_map.to_csv(out_dir / "template_hash_mapping.csv", index=False)

    device = torch.device(args.device)
    model, _ = load_model(args.checkpoint, device)
    metrics_df = _run_readouts(
        model=model,
        device=device,
        train_h5=train_h5,
        test_h5=test_h5,
        train_meta=train_meta,
        test_meta=test_meta,
        out_dir=out_dir,
        batch_size=int(args.batch_size),
        rebuild_cache=bool(args.rebuild_cache),
        s0_source=args.s0_source,
    )
    _plot_metrics(metrics_df, out_dir / "template_readout_plot.png")
    _build_summary(
        out_dir,
        metrics_df,
        train_meta,
        test_meta,
        cutoff=int(args.cutoff),
        max_train_per_template=int(args.max_train_per_template),
        max_test_per_template=int(args.max_test_per_template),
    )
    print(f"Saved USPTO-1k-TPL template readout outputs to {out_dir}")


if __name__ == "__main__":
    main()
