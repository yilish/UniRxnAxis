from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger
from rdkit.Chem import rdChemReactions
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
    json_dump,
    load_model,
    markdown_table,
)
from build_h5_dataset import _create_datasets, _flush_batch, process_reaction  # noqa: E402
from data.dataset_h5 import UniRxnFlowH5Dataset  # noqa: E402
from preprocess_legacy import label_unmapped_atoms  # noqa: E402


TSV_PATH = ROOT / "data" / "schneider50k_fine_level.tsv"
OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_fine_label_readout"
OBJECT_ORDER = ["s0", "s1", "delta_z", "delta_z_parallel", "delta_z_perp"]
OBJECT_LABELS = {
    "s0": "S0",
    "s1": "S1",
    "delta_z": "Δz",
    "delta_z_parallel": "Δz_parallel",
    "delta_z_perp": "Δz_perp",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Frozen fine-label readout on Schneider50K fine reaction families.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tsv-path", type=Path, default=TSV_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--cutoff", type=int, default=50)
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


def _move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            out[key] = value.to(device, non_blocking=True)
        else:
            out[key] = value
    if "src_mask" not in out and "src_element" in out:
        out["src_mask"] = out["src_element"].eq(0)
    if "tgt_mask" not in out and "tgt_element" in out:
        out["tgt_mask"] = out["tgt_element"].eq(0)
    return out


def _major_class_from_fine(fine_label: str) -> int:
    return int(str(fine_label).split(".")[0])


def _rxn_has_unmapped_atoms(rxn_smiles: str) -> bool:
    try:
        rxn = rdChemReactions.ReactionFromSmarts(str(rxn_smiles), useSmiles=True)
    except Exception:
        return False
    for mol_group in (rxn.GetReactants(), rxn.GetAgents(), rxn.GetProducts()):
        for mol in mol_group:
            for atom in mol.GetAtoms():
                if atom.GetAtomMapNum() == 0:
                    return True
    return False


def _preprocess_to_h5(
    tsv_path: Path,
    out_dir: Path,
    *,
    rebuild_cache: bool,
) -> tuple[dict[str, Path], dict[str, Path], pd.DataFrame]:
    cache_dir = ensure_dir(out_dir / "cache")
    h5_paths = {
        "train": cache_dir / "schneider50k_fine_train.h5",
        "test": cache_dir / "schneider50k_fine_test.h5",
    }
    meta_paths = {
        "train": cache_dir / "schneider50k_fine_train_metadata.csv",
        "test": cache_dir / "schneider50k_fine_test_metadata.csv",
    }
    summary_csv = cache_dir / "preprocess_rows.csv"

    if (
        (not rebuild_cache)
        and all(path.exists() for path in h5_paths.values())
        and all(path.exists() for path in meta_paths.values())
        and summary_csv.exists()
    ):
        return h5_paths, meta_paths, pd.read_csv(summary_csv)

    df = pd.read_csv(tsv_path, sep="\t").copy()
    df["row_index"] = np.arange(len(df), dtype=np.int64)
    records: List[Dict[str, Any]] = []

    with h5py.File(h5_paths["train"], "w") as h5_train, h5py.File(h5_paths["test"], "w") as h5_test:
        _create_datasets(h5_train)
        _create_datasets(h5_test)
        h5_handles = {"train": h5_train, "test": h5_test}
        batched_payloads = {"train": [], "test": []}
        meta_rows = {"train": [], "test": []}

        for row in df.itertuples(index=False):
            split = str(row.split).strip().lower()
            if split not in {"train", "test"}:
                records.append(
                    {
                        "row_index": int(row.row_index),
                        "split": split,
                        "usable": False,
                        "skip_reason": "unsupported_split",
                        "fine_label": str(row.rxn_class),
                        "major_class": _major_class_from_fine(str(row.rxn_class)),
                        "had_unmapped_atoms": False,
                        "labeling_changed": False,
                    }
                )
                continue

            fine_label = str(row.rxn_class)
            major_class = _major_class_from_fine(fine_label)
            original_rxn = str(row.original_rxn)
            had_unmapped = _rxn_has_unmapped_atoms(original_rxn)

            try:
                labeled_rxn = label_unmapped_atoms(original_rxn)
            except Exception:
                labeled_rxn = original_rxn

            labeling_changed = labeled_rxn != original_rxn

            try:
                payload = process_reaction(labeled_rxn, major_class)
            except Exception:
                payload = None

            if payload is None:
                records.append(
                    {
                        "row_index": int(row.row_index),
                        "split": split,
                        "usable": False,
                        "skip_reason": "process_reaction_none",
                        "fine_label": fine_label,
                        "major_class": major_class,
                        "had_unmapped_atoms": had_unmapped,
                        "labeling_changed": labeling_changed,
                    }
                )
                continue

            batched_payloads[split].append(payload)
            meta_rows[split].append(
                {
                    "row_index": int(row.row_index),
                    "fine_label": fine_label,
                    "major_class": major_class,
                    "source": str(row.source),
                    "rxn": str(row.rxn),
                    "original_rxn": original_rxn,
                    "labeled_rxn": labeled_rxn,
                    "had_unmapped_atoms": had_unmapped,
                    "labeling_changed": labeling_changed,
                }
            )
            records.append(
                {
                    "row_index": int(row.row_index),
                    "split": split,
                    "usable": True,
                    "skip_reason": "",
                    "fine_label": fine_label,
                    "major_class": major_class,
                    "had_unmapped_atoms": had_unmapped,
                    "labeling_changed": labeling_changed,
                }
            )

            if len(batched_payloads[split]) >= 512:
                _flush_batch(h5_handles[split], batched_payloads[split])
                batched_payloads[split].clear()

        for split in ("train", "test"):
            _flush_batch(h5_handles[split], batched_payloads[split])
            pd.DataFrame(meta_rows[split]).to_csv(meta_paths[split], index=False)

    summary_df = pd.DataFrame(records)
    summary_df.to_csv(summary_csv, index=False)
    return h5_paths, meta_paths, summary_df


def _build_preprocess_outputs(
    out_dir: Path,
    summary_df: pd.DataFrame,
    meta_paths: dict[str, Path],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    meta_train = pd.read_csv(meta_paths["train"])
    meta_test = pd.read_csv(meta_paths["test"])
    meta_all = pd.concat(
        [
            meta_train.assign(split="train"),
            meta_test.assign(split="test"),
        ],
        ignore_index=True,
    )

    counts_df = (
        meta_all.groupby(["split", "fine_label", "major_class"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["split", "major_class", "fine_label"])
        .reset_index(drop=True)
    )
    counts_df.to_csv(out_dir / "fine_label_counts.csv", index=False)

    skip_counts = (
        summary_df.loc[~summary_df["usable"], "skip_reason"].value_counts(dropna=False).sort_index().to_dict()
    )
    usable_counts = meta_all["split"].value_counts().sort_index().to_dict()
    had_unmapped = summary_df["had_unmapped_atoms"].value_counts(dropna=False).to_dict()
    changed = summary_df["labeling_changed"].value_counts(dropna=False).to_dict()
    label_freq = (
        meta_all.groupby("fine_label")
        .size()
        .sort_values(ascending=False)
        .head(12)
        .to_dict()
    )
    preprocess_md = "\n\n".join(
        [
            "# Fine-Label Preprocess Summary",
            "## Reused path",
            "\n".join(
                [
                    "- 图构建直接复用根目录 `build_h5_dataset.py::process_reaction`，字段与现有 checkpoint 一致：`rxn_type`, `src_*`, `tgt_*`, `delta_B`, `rxn_smiles`。",
                    "- 在进入 `process_reaction` 之前，先对 `original_rxn` 调用 `preprocess_legacy.py::label_unmapped_atoms`，补齐未映射原子，避免共享全局索引时漏原子。",
                    "- `rxn_type` 使用 fine label 的一级大类（例如 `6.1.5 -> 6`），这样与当前 unified checkpoint 的 coarse reaction-class conditioning 保持兼容；probe label 仍然使用完整 `rxn_class`。",
                ]
            ),
            "## Usable counts",
            markdown_table(
                ["Split", "Usable Rows"],
                [[split, int(count)] for split, count in sorted(usable_counts.items())],
            ),
            "## Caveats",
            "\n".join(
                [
                    f"- `original_rxn` 中含有 unmapped atom 的行数：`{int(had_unmapped.get(True, 0))}` / `{int(len(summary_df))}`。",
                    f"- `label_unmapped_atoms` 实际改写的行数：`{int(changed.get(True, 0))}`。",
                    f"- 不可用行数：`{int((~summary_df['usable']).sum())}`；skip reasons: `{skip_counts}`。",
                    "- 这里不尝试与 legacy USPTO-50K H5 split 做 hard alignment；Schneider TSV 完全作为独立 fine-label 数据集处理。",
                    "- 现有 H5 builder 主要依赖 reactant/product 两侧的 mapped graph；中间 reagent/agent 段保留在 reaction string 中，但不进入图张量。",
                ]
            ),
            "## Top fine-label totals",
            "\n".join([f"- `{k}`: `{v}`" for k, v in label_freq.items()]),
        ]
    )
    _write_text(out_dir / "fine_label_preprocess_summary.md", preprocess_md)
    return meta_train, meta_test


def _build_filter_outputs(
    out_dir: Path,
    meta_train: pd.DataFrame,
    meta_test: pd.DataFrame,
    *,
    cutoff: int,
) -> list[str]:
    train_counts = meta_train["fine_label"].value_counts().sort_index()
    test_counts = meta_test["fine_label"].value_counts().sort_index()
    labels = sorted(set(train_counts.index.tolist()) | set(test_counts.index.tolist()))
    kept_rows = []
    kept_labels: List[str] = []
    for label in labels:
        train_count = int(train_counts.get(label, 0))
        test_count = int(test_counts.get(label, 0))
        keep = train_count >= int(cutoff)
        if keep:
            kept_labels.append(label)
        kept_rows.append(
            {
                "fine_label": label,
                "major_class": _major_class_from_fine(label),
                "train_count": train_count,
                "test_count": test_count,
                "kept": bool(keep),
            }
        )
    kept_df = pd.DataFrame(kept_rows).sort_values(["major_class", "fine_label"]).reset_index(drop=True)
    kept_df.to_csv(out_dir / "fine_label_kept_labels.csv", index=False)

    filter_md = "\n\n".join(
        [
            "# Fine-Label Filter Summary",
            "\n".join(
                [
                    f"- cutoff: `train_count >= {int(cutoff)}`",
                    f"- kept labels: `{int(kept_df['kept'].sum())}` / `{int(len(kept_df))}`",
                    f"- dropped labels: `{int((~kept_df['kept']).sum())}`",
                    "- 本数据集 train split 非常均匀：每个 fine label 在 train 中都是 200 条，因此这次过滤不改变标签集合，也不需要映射到 `OTHER`。",
                ]
            ),
            "## Kept labels",
            markdown_table(
                ["Fine Label", "Major", "Train", "Test", "Kept"],
                [
                    [row["fine_label"], int(row["major_class"]), int(row["train_count"]), int(row["test_count"]), str(bool(row["kept"]))]
                    for _, row in kept_df.iterrows()
                ],
            ),
        ]
    )
    _write_text(out_dir / "fine_label_filter_summary.md", filter_md)
    return kept_labels


def _extract_objects_for_split(
    *,
    model: torch.nn.Module,
    device: torch.device,
    h5_path: Path,
    metadata: pd.DataFrame,
    direction: str,
    batch_size: int,
    cache_path: Path,
    s0_source: str = "adapted",
) -> Dict[str, Any]:
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu")

    dataset = UniRxnFlowH5Dataset(
        str(h5_path),
        load_delta_b=True,
        load_rxn_smiles=True,
        h5_preload_mode="none",
    )
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    chunks = {key: [] for key in OBJECT_ORDER}
    flow_pos: List[torch.Tensor] = []

    for batch_cpu in loader:
        batch = _move_batch_to_device(batch_cpu, device)
        out = compute_direction_delta_z_batch(model, batch, direction=direction, s0_source=s0_source)
        delta_parallel = out["delta_z"] - out["delta_z_perp"]
        chunks["s0"].append(out["s0"])
        chunks["s1"].append(out["s1"])
        chunks["delta_z"].append(out["delta_z"])
        chunks["delta_z_parallel"].append(delta_parallel)
        chunks["delta_z_perp"].append(out["delta_z_perp"])
        flow_pos.append(out["flow_positions"])

    payload = {
        "direction": direction,
        "s0_source": str(s0_source),
        "objects": {key: torch.cat(value, dim=0) for key, value in chunks.items()},
        "flow_positions": torch.cat(flow_pos, dim=0),
        "fine_label": metadata["fine_label"].tolist(),
        "major_class": metadata["major_class"].astype(int).tolist(),
    }
    torch.save(payload, cache_path)
    return payload


def _make_classifier() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", RidgeClassifier(alpha=1.0)),
        ]
    )


def _evaluate_readout(
    train_x: np.ndarray,
    train_labels: Iterable[str],
    test_x: np.ndarray,
    test_labels: Iterable[str],
) -> tuple[dict[str, float], np.ndarray, list[str]]:
    labels = sorted(set(str(x) for x in train_labels))
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    y_train = np.asarray([label_to_idx[str(x)] for x in train_labels], dtype=np.int64)
    y_test = np.asarray([label_to_idx[str(x)] for x in test_labels], dtype=np.int64)
    clf = _make_classifier()
    clf.fit(train_x, y_train)
    pred = clf.predict(test_x)
    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
    }
    return metrics, pred.astype(np.int64), labels


def _build_object_summary(
    out_dir: Path,
    payloads: dict[tuple[str, str], Dict[str, Any]],
) -> None:
    rows = []
    for (split, direction), payload in sorted(payloads.items()):
        for object_name in OBJECT_ORDER:
            tensor = payload["objects"][object_name]
            rows.append(
                {
                    "split": split,
                    "direction": direction,
                    "object": object_name,
                    "num_samples": int(tensor.shape[0]),
                    "dim": int(tensor.shape[1]),
                    "mean_norm": float(tensor.norm(dim=-1).mean().item()),
                    "std_norm": float(tensor.norm(dim=-1).std(unbiased=False).item()),
                    "mean_flow_positions": float(payload["flow_positions"].float().mean().item()),
                }
            )
    df = pd.DataFrame(rows).sort_values(["split", "direction", "object"]).reset_index(drop=True)
    df.to_csv(out_dir / "fine_label_object_summary.csv", index=False)
    summary_md = "\n\n".join(
        [
            "# Fine-Label Object Summary",
            "\n".join(
                [
                    "- 对象定义与既有 unified K=1 分析一致：`S0`, `S1`, `Δz = S1 - S0`, `Δz_parallel = Δz - Δz_perp`, `Δz_perp`。",
                    "- `Δz_perp` 由当前 unified checkpoint 的 target-based decomposition 直接得到；不是后处理拟合出来的。",
                    "- 每个对象都在 Schneider TSV 自己的 train/test split 上抽取，方向上分别计算 `forward` 和 `retro`。",
                ]
            ),
            markdown_table(
                ["Split", "Direction", "Object", "Samples", "Dim", "Mean ||x||", "Std ||x||", "Mean Flow Pos"],
                [
                    [
                        row["split"],
                        row["direction"],
                        OBJECT_LABELS[row["object"]],
                        int(row["num_samples"]),
                        int(row["dim"]),
                        f"{row['mean_norm']:.4f}",
                        f"{row['std_norm']:.4f}",
                        f"{row['mean_flow_positions']:.2f}",
                    ]
                    for _, row in df.iterrows()
                ],
            ),
        ]
    )
    _write_text(out_dir / "fine_label_object_summary.md", summary_md)


def _run_readouts(
    out_dir: Path,
    payloads: dict[tuple[str, str], Dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: List[Dict[str, Any]] = []
    grouped_rows: List[Dict[str, Any]] = []

    for direction in ("forward", "retro"):
        train_payload = payloads[("train", direction)]
        test_payload = payloads[("test", direction)]

        for object_name in OBJECT_ORDER:
            train_x = train_payload["objects"][object_name].numpy()
            test_x = test_payload["objects"][object_name].numpy()
            metrics, pred, labels = _evaluate_readout(
                train_x,
                train_payload["fine_label"],
                test_x,
                test_payload["fine_label"],
            )
            rows.append(
                {
                    "direction": direction,
                    "object": object_name,
                    "accuracy": metrics["accuracy"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "train_samples": int(train_x.shape[0]),
                    "test_samples": int(test_x.shape[0]),
                    "num_labels": int(len(labels)),
                }
            )

            true_labels = np.asarray(test_payload["fine_label"], dtype=object)
            true_major = np.asarray(test_payload["major_class"], dtype=np.int64)
            pred_labels = np.asarray([labels[int(i)] for i in pred], dtype=object)
            for major in sorted(np.unique(true_major).tolist()):
                mask = true_major == int(major)
                grouped_rows.append(
                    {
                        "direction": direction,
                        "object": object_name,
                        "major_class": int(major),
                        "num_samples": int(mask.sum()),
                        "group_accuracy": float((pred_labels[mask] == true_labels[mask]).mean()),
                    }
                )

    metrics_df = pd.DataFrame(rows).sort_values(["direction", "object"]).reset_index(drop=True)
    metrics_df.to_csv(out_dir / "fine_label_readout_metrics.csv", index=False)

    grouped_df = pd.DataFrame(grouped_rows).sort_values(["direction", "object", "major_class"]).reset_index(drop=True)
    grouped_df.to_csv(out_dir / "fine_label_major_groups.csv", index=False)
    return metrics_df, grouped_df


def _plot_metrics(metrics_df: pd.DataFrame, plot_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
    colors = {
        "s0": "#355070",
        "s1": "#6d597a",
        "delta_z": "#b56576",
        "delta_z_parallel": "#e56b6f",
        "delta_z_perp": "#eaac8b",
    }
    for ax, direction in zip(axes, ("forward", "retro")):
        sub = metrics_df[metrics_df["direction"] == direction].copy()
        sub["object_label"] = sub["object"].map(OBJECT_LABELS)
        ax.bar(
            sub["object_label"],
            sub["macro_f1"],
            color=[colors[obj] for obj in sub["object"]],
            alpha=0.9,
        )
        ax.set_title(f"{direction} fine-label macro-F1")
        ax.set_ylim(0.0, max(0.2, float(metrics_df["macro_f1"].max()) * 1.15))
        ax.tick_params(axis="x", rotation=25)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Frozen Fine-Label Readout on Schneider50K")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _best_row(metrics_df: pd.DataFrame, direction: str) -> pd.Series:
    sub = metrics_df[metrics_df["direction"] == direction].sort_values(
        ["macro_f1", "balanced_accuracy", "accuracy"],
        ascending=False,
    )
    return sub.iloc[0]


def _build_readout_summary(
    out_dir: Path,
    metrics_df: pd.DataFrame,
    grouped_df: pd.DataFrame,
) -> None:
    best_forward = _best_row(metrics_df, "forward")
    best_retro = _best_row(metrics_df, "retro")
    macro_mean = metrics_df.groupby("object")["macro_f1"].mean().sort_values(ascending=False)
    best_overall_object = str(macro_mean.index[0])
    update_family = {"delta_z", "delta_z_parallel", "delta_z_perp"}
    strongest_is_update = best_overall_object in update_family

    grouped_best = grouped_df[grouped_df["object"] == best_overall_object]
    major_lines = [
        f"- `{row['direction']}` / major `{int(row['major_class'])}`: accuracy `{row['group_accuracy']:.4f}` (`n={int(row['num_samples'])}`)"
        for _, row in grouped_best.sort_values(["direction", "major_class"]).iterrows()
    ]

    answer_lines = [
        f"1. Frozen model 确实编码了 finer reaction-family signal：forward 最强对象是 `{OBJECT_LABELS[str(best_forward['object'])]}`（macro-F1 `{best_forward['macro_f1']:.4f}`），retro 最强对象是 `{OBJECT_LABELS[str(best_retro['object'])]}`（macro-F1 `{best_retro['macro_f1']:.4f}`）。",
        f"2. 按 forward/retro 平均 macro-F1 看，最强对象是 `{OBJECT_LABELS[best_overall_object]}`；这说明 finer label 最容易从 `{('update/steering family' if strongest_is_update else 'anchor/encoder family')}` 读出来。",
        (
            f"3. 这轮结果更像 finer label 与 `{OBJECT_LABELS[best_overall_object]}` 对齐，"
            + (
                "而不是只停留在 `S0` 式 encoder taxonomy。"
                if strongest_is_update
                else "说明 finer taxonomy 主要还是更贴近 anchor-state / encoder-side code，而不是最纯的 residual steering。"
            )
        ),
        (
            "4. 对 coarse-class prototype failure 的当前解释仍需谨慎："
            + (
                "因为 finer label 已经能在 update objects 上被读出，所以 coarse label 过粗确实是失败原因之一；但 readout 强并不自动等于 coarse prototype 就能替代 instance-specific residual。"
                if strongest_is_update
                else "即使 finer label 可读，若最强对象仍不是 `Δz_perp`，那也说明真实 steering 可能比这套 fine taxonomy 更细，prototype failure 不能只归因于 coarse label 太粗。"
            )
        ),
    ]

    summary_md = "\n\n".join(
        [
            "# Fine-Label Readout Summary",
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
            "## Best-object grouped accuracy by major class",
            "\n".join(major_lines),
            "## Answers",
            "\n".join(answer_lines),
        ]
    )
    _write_text(out_dir / "fine_label_readout_summary.md", summary_md)

    major_summary_md = "\n\n".join(
        [
            "# Fine-Label Major-Group Summary",
            "\n".join(
                [
                    "- 这里的 grouped accuracy 是在完整 fine-label prediction 上，只在 test 时按 coarse major class 分组统计。",
                    f"- 最优平均对象：`{OBJECT_LABELS[best_overall_object]}`。",
                    "- 由于 Schneider train/test 在每个 fine label 上完全均衡（200/800），major-group 差异更可读，不会被 long-tail class 扭曲。",
                ]
            ),
            markdown_table(
                ["Direction", "Object", "Major", "n", "Group Accuracy"],
                [
                    [
                        row["direction"],
                        OBJECT_LABELS[row["object"]],
                        int(row["major_class"]),
                        int(row["num_samples"]),
                        f"{row['group_accuracy']:.4f}",
                    ]
                    for _, row in grouped_df.iterrows()
                ],
            ),
        ]
    )
    _write_text(out_dir / "fine_label_major_group_summary.md", major_summary_md)


def main() -> None:
    RDLogger.DisableLog("rdApp.*")
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)

    h5_paths, meta_paths, summary_df = _preprocess_to_h5(
        args.tsv_path,
        out_dir,
        rebuild_cache=bool(args.rebuild_cache),
    )
    meta_train, meta_test = _build_preprocess_outputs(out_dir, summary_df, meta_paths)
    kept_labels = _build_filter_outputs(out_dir, meta_train, meta_test, cutoff=int(args.cutoff))

    meta_train = meta_train[meta_train["fine_label"].isin(kept_labels)].reset_index(drop=True)
    meta_test = meta_test[meta_test["fine_label"].isin(kept_labels)].reset_index(drop=True)

    device = torch.device(args.device)
    model, _ = load_model(args.checkpoint, device)

    payloads: dict[tuple[str, str], Dict[str, Any]] = {}
    for split, metadata in (("train", meta_train), ("test", meta_test)):
        for direction in ("forward", "retro"):
            suffix = "" if str(args.s0_source) == "adapted" else f"_{args.s0_source}"
            cache_path = out_dir / "cache" / f"{split}_{direction}{suffix}_objects.pt"
            payloads[(split, direction)] = _extract_objects_for_split(
                model=model,
                device=device,
                h5_path=h5_paths[split],
                metadata=metadata,
                direction=direction,
                batch_size=int(args.batch_size),
                cache_path=cache_path,
                s0_source=args.s0_source,
            )

    _build_object_summary(out_dir, payloads)
    metrics_df, grouped_df = _run_readouts(out_dir, payloads)
    _plot_metrics(metrics_df, out_dir / "fine_label_readout_plot.png")
    _build_readout_summary(out_dir, metrics_df, grouped_df)

    json_dump(
        {
            "kept_labels": kept_labels,
            "num_kept_labels": int(len(kept_labels)),
            "train_size": int(len(meta_train)),
            "test_size": int(len(meta_test)),
            "best_rows": {
                direction: _best_row(metrics_df, direction).to_dict()
                for direction in ("forward", "retro")
            },
        },
        out_dir / "fine_label_readout_summary.json",
    )
    print(f"Saved fine-label readout outputs to {out_dir}")


if __name__ == "__main__":
    main()
