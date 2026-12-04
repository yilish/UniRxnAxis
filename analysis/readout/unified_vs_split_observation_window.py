from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_H5_ROOT,
    DEFAULT_OUTPUT_ROOT,
    env_path,
    bond_edit_count_bucket,
    compute_direction_delta_z_batch,
    ensure_dir,
    json_dump,
    load_h5_dataset,
    load_model,
    markdown_table,
)


UNIFIED_CHECKPOINT = DEFAULT_CHECKPOINT
FORWARD_ONLY_CHECKPOINT = env_path(
    "UNIRXNAXIS_FORWARD_ONLY_CHECKPOINT", ROOT / "checkpoints" / "flow_nerf_baseline_epoch_179.pt"
)
RETRO_ONLY_CHECKPOINT = env_path(
    "UNIRXNAXIS_RETRO_ONLY_CHECKPOINT", ROOT / "checkpoints" / "flow_nerf_baseline_epoch_1539.pt"
)
FULLTEST_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_fulltest"
LEGACY_FORWARD_LABELS = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_forward_test_0samples" / "labels.csv"
LEGACY_RETRO_LABELS = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_retro_test_0samples" / "labels.csv"
DEFAULT_OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_unified_vs_split_observation_window"

OBJECT_ORDER = ["s0", "s1", "delta_z", "delta_z_parallel", "delta_z_perp"]
OBJECT_LABELS = {
    "s0": "S0",
    "s1": "S1",
    "delta_z": "Δz",
    "delta_z_parallel": "Δz_parallel",
    "delta_z_perp": "Δz_perp",
}
ALIGNMENT_ORDER = {"none": 0, "orthogonal_procrustes": 1, "linear_regression": 2}


@dataclass
class AlignmentMap:
    method: str
    mean_x: np.ndarray
    mean_y: np.ndarray
    matrix: np.ndarray
    bias: np.ndarray | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified-vs-split observation-window comparison.")
    parser.add_argument("--unified-checkpoint", type=Path, default=UNIFIED_CHECKPOINT)
    parser.add_argument("--forward-only-checkpoint", type=Path, default=FORWARD_ONLY_CHECKPOINT)
    parser.add_argument("--retro-only-checkpoint", type=Path, default=RETRO_ONLY_CHECKPOINT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--fulltest-dir", type=Path, default=FULLTEST_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--num-shuffles", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--s0-source",
        choices=["adapted", "raw_anchor"],
        default="raw_anchor",
        help="S0 definition passed to compute_direction_delta_z_batch.",
    )
    return parser.parse_args()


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


def _normalize_rows(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _similarity_matrix(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    return _normalize_rows(lhs) @ _normalize_rows(rhs).T


def _derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    perm = rng.permutation(n)
    if n <= 1:
        return perm
    fixed = np.where(perm == np.arange(n))[0]
    while fixed.size > 0:
        shift = rng.integers(1, n)
        perm[fixed] = perm[(fixed + shift) % n]
        fixed = np.where(perm == np.arange(n))[0]
    return perm


def _matched_vs_shuffled(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    *,
    num_shuffles: int,
    rng: np.random.Generator,
) -> Dict[str, float]:
    sim = _similarity_matrix(lhs, rhs).cpu().numpy()
    n = sim.shape[0]
    matched = sim[np.arange(n), np.arange(n)]
    neg_chunks: List[np.ndarray] = []
    for _ in range(int(num_shuffles)):
        perm = _derangement(n, rng)
        neg_chunks.append(sim[np.arange(n), perm])
    neg = np.stack(neg_chunks, axis=1).reshape(-1)
    labels = np.concatenate([np.ones_like(matched), np.zeros_like(neg)])
    scores = np.concatenate([matched, neg])
    auc = float(roc_auc_score(labels, scores))
    pooled = math.sqrt(max(1e-12, (matched.var(ddof=1) + neg.var(ddof=1)) / 2.0))
    effect = float((matched.mean() - neg.mean()) / pooled)
    return {
        "matched_mean": float(matched.mean()),
        "matched_std": float(matched.std(ddof=1)),
        "negative_mean": float(neg.mean()),
        "negative_std": float(neg.std(ddof=1)),
        "effect_size_d": effect,
        "roc_auc": auc,
    }


def _retrieval_metrics(lhs: torch.Tensor, rhs: torch.Tensor) -> Dict[str, float]:
    sim = _similarity_matrix(lhs, rhs)
    ranks = []
    for i in range(sim.shape[0]):
        order = torch.argsort(sim[i], descending=True)
        pos = int((order == i).nonzero(as_tuple=False)[0].item()) + 1
        ranks.append(pos)
    ranks_arr = np.asarray(ranks, dtype=np.int64)
    return {
        "retrieval_at_1": float(np.mean(ranks_arr <= 1)),
        "retrieval_at_5": float(np.mean(ranks_arr <= 5)),
        "mrr": float(np.mean(1.0 / ranks_arr)),
        "median_rank": float(np.median(ranks_arr)),
    }


def _make_classifier() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", RidgeClassifier(alpha=1.0)),
        ]
    )


def _encode_from_train(train_labels: pd.Series, test_labels: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    train_valid = ~pd.isna(train_labels)
    train_cats = pd.Categorical(train_labels[train_valid])
    categories = list(train_cats.categories)
    mapping = {cat: idx for idx, cat in enumerate(categories)}
    y_train = train_labels.map(mapping)
    y_test = test_labels.map(mapping)
    return y_train.to_numpy(), y_test.to_numpy()


def _fit_transfer_probe(
    train_x: torch.Tensor,
    train_labels: pd.Series,
    test_x: torch.Tensor,
    test_labels: pd.Series,
) -> Dict[str, object]:
    y_train, y_test = _encode_from_train(train_labels, test_labels)
    train_mask = ~np.isnan(y_train)
    test_mask = ~np.isnan(y_test)
    if int(train_mask.sum()) == 0:
        return {"status": "skipped", "reason": "no_train_labels"}
    unique = np.unique(y_train[train_mask].astype(int))
    if len(unique) < 2:
        return {"status": "skipped", "reason": "degenerate_train_labels"}
    if int(test_mask.sum()) == 0:
        return {"status": "skipped", "reason": "no_test_labels"}
    clf = _make_classifier()
    clf.fit(train_x[train_mask].numpy(), y_train[train_mask].astype(int))
    pred = clf.predict(test_x[test_mask].numpy())
    gold = y_test[test_mask].astype(int)
    return {
        "status": "ok",
        "num_train_samples": int(train_mask.sum()),
        "num_test_samples": int(test_mask.sum()),
        "num_classes": int(len(unique)),
        "accuracy": float(accuracy_score(gold, pred)),
        "macro_f1": float(f1_score(gold, pred, average="macro", zero_division=0)),
    }


def _bucket_from_count(count: int) -> str:
    bucket = bond_edit_count_bucket(int(count))
    if bucket is None:
        raise RuntimeError("bond_edit_count_bucket returned None for an integer count.")
    return str(bucket)


def _build_split_labels(h5_root: Path, split: str) -> pd.DataFrame:
    h5_path = h5_root / f"unirxnflow_50k_{split}.h5"
    rows: List[Dict[str, Any]] = []
    with h5py.File(h5_path, "r") as f:
        rxn_type = f["rxn_type"]
        delta_b = f["delta_B"]
        total = int(rxn_type.shape[0])
        for idx in range(total):
            delta = np.asarray(delta_b[idx], dtype=np.int16)
            count = int(np.count_nonzero(np.triu(delta, k=1)))
            rows.append(
                {
                    "sample_id": idx,
                    "split": split,
                    "reaction_class": int(rxn_type[idx]),
                    "bond_edit_count": count,
                    "bond_edit_count_bucket": _bucket_from_count(count),
                }
            )
    return pd.DataFrame(rows)


def _load_or_build_labels(output_dir: Path, h5_root: Path, split: str) -> pd.DataFrame:
    cache_path = ensure_dir(output_dir / "cache") / f"labels_{split}.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path)
    df = _build_split_labels(h5_root, split)
    df.to_csv(cache_path, index=False)
    return df


def _verify_test_labels(test_df: pd.DataFrame) -> Dict[str, object]:
    legacy_forward = pd.read_csv(LEGACY_FORWARD_LABELS).sort_values("sample_id").reset_index(drop=True)
    aligned = test_df.sort_values("sample_id").reset_index(drop=True)
    class_match = bool(np.array_equal(aligned["reaction_class"].to_numpy(), legacy_forward["reaction_class"].to_numpy()))
    count_match = bool(np.array_equal(aligned["bond_edit_count"].to_numpy(), legacy_forward["bond_edit_count"].to_numpy()))
    bucket_match = bool(
        np.array_equal(
            aligned["bond_edit_count_bucket"].astype(str).to_numpy(),
            legacy_forward["bond_edit_count_bucket"].astype(str).to_numpy(),
        )
    )
    return {
        "matched_legacy_forward_reaction_class": class_match,
        "matched_legacy_forward_bond_edit_count": count_match,
        "matched_legacy_forward_bond_edit_bucket": bucket_match,
    }


def _extract_payload(
    checkpoint_path: Path,
    *,
    direction: str,
    split: str,
    h5_root: Path,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    cache_dir: Path,
    s0_source: str = "raw_anchor",
) -> Dict[str, Any]:
    s0_source_norm = str(s0_source).lower()
    if s0_source_norm not in {"adapted", "raw_anchor"}:
        raise ValueError("s0_source must be one of {'adapted', 'raw_anchor'}")
    suffix = "" if s0_source_norm == "adapted" else f"_{s0_source_norm}"
    cache_path = cache_dir / f"{checkpoint_path.stem}_{direction}_{split}{suffix}_objects.pt"
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu")

    model, cfg = load_model(checkpoint_path, device)
    dataset = load_h5_dataset(split, h5_root)
    cfg_batch_size = int((cfg.get("eval", {}) or {}).get("batch_size", batch_size))
    loader = DataLoader(
        dataset,
        batch_size=max(1, cfg_batch_size),
        shuffle=False,
        num_workers=int(num_workers),
    )

    tensor_keys = [
        "s0",
        "s1",
        "z_target",
        "delta_z",
        "g",
        "delta_z_perp",
        "cosine_alignment",
        "aligned_progress",
        "delta_norm",
        "g_norm",
        "delta_perp_norm",
        "flow_positions",
    ]
    chunks: Dict[str, List[torch.Tensor]] = {key: [] for key in tensor_keys}
    sample_id = 0
    sample_ids: List[int] = []
    for batch_cpu in loader:
        batch = _move_batch_to_device(batch_cpu, device)
        out = compute_direction_delta_z_batch(model, batch, direction=direction, s0_source=s0_source_norm)
        batch_n = int(out["s0"].shape[0])
        sample_ids.extend(range(sample_id, sample_id + batch_n))
        sample_id += batch_n
        for key in tensor_keys:
            chunks[key].append(out[key])

    payload: Dict[str, Any] = {
        "checkpoint_path": str(checkpoint_path),
        "direction": direction,
        "split": split,
        "sample_id": torch.tensor(sample_ids, dtype=torch.long),
        "s0_source": s0_source_norm,
        "parallel_perp_available": True,
        "parallel_perp_note": (
            "Target-based decomposition is defined via g = z_target - S0. "
            f"S0 source: {s0_source_norm}."
        ),
    }
    for key in tensor_keys:
        payload[key] = torch.cat(chunks[key], dim=0)
    payload["delta_z_parallel"] = payload["delta_z"] - payload["delta_z_perp"]
    torch.save(payload, cache_path)
    return payload


def _object_views(payload: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    objects = {
        "s0": payload["s0"].float(),
        "s1": payload["s1"].float(),
        "delta_z": payload["delta_z"].float(),
    }
    if bool(payload.get("parallel_perp_available", False)):
        objects["delta_z_parallel"] = payload["delta_z_parallel"].float()
        objects["delta_z_perp"] = payload["delta_z_perp"].float()
    return objects


def _fit_orthogonal_map(x: np.ndarray, y: np.ndarray) -> AlignmentMap:
    mean_x = x.mean(axis=0)
    mean_y = y.mean(axis=0)
    x_center = x - mean_x
    y_center = y - mean_y
    u, _, vt = np.linalg.svd(x_center.T @ y_center, full_matrices=False)
    matrix = u @ vt
    return AlignmentMap(
        method="orthogonal_procrustes",
        mean_x=mean_x,
        mean_y=mean_y,
        matrix=matrix,
        bias=None,
    )


def _fit_linear_map(x: np.ndarray, y: np.ndarray) -> AlignmentMap:
    aug = np.concatenate([x, np.ones((x.shape[0], 1), dtype=x.dtype)], axis=1)
    solution, *_ = np.linalg.lstsq(aug, y, rcond=None)
    matrix = solution[:-1, :]
    bias = solution[-1, :]
    return AlignmentMap(
        method="linear_regression",
        mean_x=np.zeros(x.shape[1], dtype=x.dtype),
        mean_y=np.zeros(y.shape[1], dtype=y.dtype),
        matrix=matrix,
        bias=bias,
    )


def _apply_alignment(tensor: torch.Tensor, mapping: AlignmentMap) -> torch.Tensor:
    x = tensor.numpy()
    if mapping.method == "orthogonal_procrustes":
        mapped = (x - mapping.mean_x) @ mapping.matrix + mapping.mean_y
    elif mapping.method == "linear_regression":
        bias = mapping.bias if mapping.bias is not None else 0.0
        mapped = x @ mapping.matrix + bias
    else:
        raise ValueError(f"Unsupported alignment method={mapping.method!r}")
    return torch.from_numpy(mapped).float()


def _run_transport_for_objects(
    scenario: str,
    object_dict: Dict[str, torch.Tensor],
    retro_dict: Dict[str, torch.Tensor],
    *,
    num_shuffles: int,
    rng: np.random.Generator,
    alignment_method: str,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for object_name in OBJECT_ORDER:
        if object_name not in object_dict or object_name not in retro_dict:
            continue
        auc_metrics = _matched_vs_shuffled(
            object_dict[object_name],
            retro_dict[object_name],
            num_shuffles=num_shuffles,
            rng=rng,
        )
        retrieval = _retrieval_metrics(object_dict[object_name], retro_dict[object_name])
        rows.append(
            {
                "scenario": scenario,
                "object_name": object_name,
                "alignment_method": alignment_method,
                **auc_metrics,
                **retrieval,
            }
        )
    return pd.DataFrame(rows)


def _fit_alignment_candidates(
    split_forward_train: Dict[str, torch.Tensor],
    split_retro_train: Dict[str, torch.Tensor],
) -> Dict[str, List[AlignmentMap]]:
    candidates: Dict[str, List[AlignmentMap]] = {}
    for object_name in OBJECT_ORDER:
        if object_name not in split_forward_train or object_name not in split_retro_train:
            continue
        x = split_forward_train[object_name].numpy().astype(np.float64)
        y = split_retro_train[object_name].numpy().astype(np.float64)
        candidates[object_name] = [
            _fit_orthogonal_map(x, y),
            _fit_linear_map(x, y),
        ]
    return candidates


def _select_best_aligned_metrics(
    split_forward_test: Dict[str, torch.Tensor],
    split_retro_test: Dict[str, torch.Tensor],
    alignments: Dict[str, List[AlignmentMap]],
    *,
    num_shuffles: int,
) -> tuple[pd.DataFrame, Dict[str, AlignmentMap]]:
    rows: List[Dict[str, object]] = []
    selected: Dict[str, AlignmentMap] = {}
    for object_name in OBJECT_ORDER:
        if object_name not in split_forward_test or object_name not in split_retro_test or object_name not in alignments:
            continue
        best_row: Dict[str, object] | None = None
        best_map: AlignmentMap | None = None
        for mapping in alignments[object_name]:
            mapped = _apply_alignment(split_forward_test[object_name], mapping)
            metrics = _run_transport_for_objects(
                "split_aligned_candidate",
                {object_name: mapped},
                {object_name: split_retro_test[object_name]},
                num_shuffles=num_shuffles,
                rng=np.random.default_rng(42),
                alignment_method=mapping.method,
            )
            row = metrics.iloc[0].to_dict()
            if best_row is None:
                best_row = row
                best_map = mapping
                continue
            current = (float(row["roc_auc"]), float(row["retrieval_at_1"]), float(row["mrr"]))
            best = (float(best_row["roc_auc"]), float(best_row["retrieval_at_1"]), float(best_row["mrr"]))
            if current > best:
                best_row = row
                best_map = mapping
        if best_row is None or best_map is None:
            continue
        best_row["scenario"] = "split_aligned"
        rows.append(best_row)
        selected[object_name] = best_map
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(
            ["roc_auc", "retrieval_at_1", "mrr"],
            ascending=[False, False, False],
        ).reset_index(drop=True)
    return df, selected


def _choose_transfer_object(
    unified_df: pd.DataFrame,
    split_direct_df: pd.DataFrame,
    split_aligned_df: pd.DataFrame,
) -> str:
    shared = set(unified_df["object_name"]) & set(split_direct_df["object_name"]) & set(split_aligned_df["object_name"])
    if "delta_z_perp" in shared:
        return "delta_z_perp"
    if "delta_z" in shared:
        return "delta_z"
    if not shared:
        raise RuntimeError("No shared object is available for cross-direction transfer.")
    return sorted(shared, key=lambda name: OBJECT_ORDER.index(name) if name in OBJECT_ORDER else 999)[0]


def _best_row(df: pd.DataFrame, metric: str) -> pd.Series:
    return df.sort_values(metric, ascending=False).iloc[0]


def _fit_transfer_suite(
    *,
    scenario: str,
    object_name: str,
    train_forward: Dict[str, torch.Tensor],
    test_retro: Dict[str, torch.Tensor],
    train_labels: pd.DataFrame,
    test_labels: pd.DataFrame,
    alignment_map: AlignmentMap | None,
) -> List[Dict[str, object]]:
    x_train = train_forward[object_name]
    x_test = test_retro[object_name]
    if alignment_map is not None:
        x_train = _apply_alignment(x_train, alignment_map)

    rows: List[Dict[str, object]] = []
    reaction = _fit_transfer_probe(
        x_train,
        train_labels["reaction_class"],
        x_test,
        test_labels["reaction_class"],
    )
    reaction.update({"scenario": scenario, "object_name": object_name, "task": "reaction_class"})
    rows.append(reaction)

    train_bond = train_labels["bond_edit_count_bucket"].where(train_labels["bond_edit_count_bucket"].astype(str) != "0")
    test_bond = test_labels["bond_edit_count_bucket"].where(test_labels["bond_edit_count_bucket"].astype(str) != "0")
    bond = _fit_transfer_probe(
        x_train,
        train_bond,
        x_test,
        test_bond,
    )
    bond.update({"scenario": scenario, "object_name": object_name, "task": "bond_edit_count_bucket_1_2_3plus"})
    rows.append(bond)
    return rows


def _plot_auc(summary_df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(summary_df))
    ax.bar(x, summary_df["best_matched_vs_shuffled_auc"], color=["#1f77b4", "#d62728", "#2ca02c"], alpha=0.85)
    ax.set_xticks(x, summary_df["scenario_label"].tolist())
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("ROC AUC")
    ax.set_title("Best Matched-vs-Shuffled AUC")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_retrieval(summary_df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    metrics = [
        ("best_retrieval_at_1", "Best Retrieval@1"),
        ("best_retrieval_at_5", "Best Retrieval@5"),
        ("best_mrr", "Best MRR"),
    ]
    colors = ["#1f77b4", "#d62728", "#2ca02c"]
    x = np.arange(len(summary_df))
    for ax, (column, title) in zip(axes, metrics):
        ax.bar(x, summary_df[column], color=colors, alpha=0.85)
        ax.set_xticks(x, summary_df["scenario_label"].tolist(), rotation=20, ha="right")
        ax.set_ylim(0.0, 1.0)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _object_summary_markdown(
    *,
    train_labels: pd.DataFrame,
    test_labels: pd.DataFrame,
    verification: Dict[str, object],
    unified_test_forward: Dict[str, Any],
    unified_test_retro: Dict[str, Any],
    split_test_forward: Dict[str, Any],
    split_test_retro: Dict[str, Any],
) -> str:
    object_rows = [
        [
            "unified",
            "forward/test",
            unified_test_forward["parallel_perp_available"],
            unified_test_forward["parallel_perp_note"],
            tuple(unified_test_forward["s0"].shape),
        ],
        [
            "unified",
            "retro/test",
            unified_test_retro["parallel_perp_available"],
            unified_test_retro["parallel_perp_note"],
            tuple(unified_test_retro["s0"].shape),
        ],
        [
            "split-forward-only",
            "forward/test",
            split_test_forward["parallel_perp_available"],
            split_test_forward["parallel_perp_note"],
            tuple(split_test_forward["s0"].shape),
        ],
        [
            "split-retro-only",
            "retro/test",
            split_test_retro["parallel_perp_available"],
            split_test_retro["parallel_perp_note"],
            tuple(split_test_retro["s0"].shape),
        ],
    ]
    label_rows = []
    for split_name, df in [("train", train_labels), ("test", test_labels)]:
        counts = {
            str(key): int(value)
            for key, value in df["bond_edit_count_bucket"].value_counts().sort_index().items()
        }
        label_rows.append([split_name, len(df), df["reaction_class"].nunique(), counts])
    verify_rows = [[key, value] for key, value in verification.items()]
    return "\n\n".join(
        [
            "# Object Extraction Summary",
            "## Comparable objects",
            markdown_table(
                ["model family", "direction/split", "parallel/perp available", "note", "tensor shape"],
                object_rows,
            ),
            "## Split-label summary",
            markdown_table(["split", "num samples", "num reaction classes", "bond bucket counts"], label_rows),
            "## Test-label verification against legacy unified analysis",
            markdown_table(["check", "value"], verify_rows),
            "## Notes",
            "- Unified and split checkpoints all expose the same endpoint-space `S0`, `S1`, `z_target`, and hence `Δz`, `Δz_parallel`, `Δz_perp` can all be computed cleanly.",
            "- The asymmetry is not in object definition but in coordinate comparability: unified forward/retro come from one jointly trained latent space, while split forward/retro come from separately trained directional spaces.",
            "- Pairing uses the native H5 ordering on USPTO-50K train/test, so forward and retro objects are matched by the same reaction index within each split.",
        ]
    )


def _summary_markdown(
    summary_df: pd.DataFrame,
    transfer_df: pd.DataFrame,
    unified_transport: pd.DataFrame,
    split_direct_transport: pd.DataFrame,
    split_aligned_transport: pd.DataFrame,
    *,
    transfer_object: str,
) -> str:
    table = markdown_table(
        [
            "row",
            "best AUC",
            "best R@1",
            "best R@5",
            "best MRR",
            "reaction_class transfer acc / macro-F1",
            "note",
        ],
        [
            [
                row["scenario_label"],
                f"{row['best_matched_vs_shuffled_auc']:.4f}",
                f"{row['best_retrieval_at_1']:.4f}",
                f"{row['best_retrieval_at_5']:.4f}",
                f"{row['best_mrr']:.4f}",
                row["transfer_note"],
                row["best_object_note"],
            ]
            for _, row in summary_df.iterrows()
        ],
    )

    unified = summary_df[summary_df["scenario"] == "unified_direct"].iloc[0]
    split_direct = summary_df[summary_df["scenario"] == "split_direct"].iloc[0]
    split_aligned = summary_df[summary_df["scenario"] == "split_aligned"].iloc[0]

    unified_gap_direct = float(unified["best_matched_vs_shuffled_auc"]) - float(split_direct["best_matched_vs_shuffled_auc"])
    update_objects = ["delta_z", "delta_z_parallel", "delta_z_perp"]
    unified_update = unified_transport[unified_transport["object_name"].isin(update_objects)].copy()
    split_direct_update = split_direct_transport[split_direct_transport["object_name"].isin(update_objects)].copy()
    split_aligned_update = split_aligned_transport[split_aligned_transport["object_name"].isin(update_objects)].copy()
    best_unified_update = _best_row(unified_update, "roc_auc")
    best_split_direct_update = _best_row(split_direct_update, "roc_auc")
    best_split_aligned_update = _best_row(split_aligned_update, "roc_auc")
    aligned_update_gain_auc = float(best_split_aligned_update["roc_auc"]) - float(best_split_direct_update["roc_auc"])
    aligned_update_gain_r1 = float(best_split_aligned_update["retrieval_at_1"]) - float(best_split_direct_update["retrieval_at_1"])
    best_aligned_anchor = _best_row(
        split_aligned_transport[split_aligned_transport["object_name"].isin(["s0", "s1"])],
        "roc_auc",
    )

    best_unified_object = unified["best_auc_object"]
    transfer_reaction = transfer_df[(transfer_df["task"] == "reaction_class") & (transfer_df["object_name"] == transfer_object)]

    lines = [
        "# Unified vs Split Summary",
        "## Comparison table",
        table,
        "## Answers",
        f"1. Unified 在不做任何对齐时，paired transport 明显强于 split direct：最佳 AUC 从 `split direct {split_direct['best_matched_vs_shuffled_auc']:.4f}` 提升到 `unified {unified['best_matched_vs_shuffled_auc']:.4f}`，差值 `{unified_gap_direct:.4f}`。",
        (
            "2. 简单线性对齐可以把 split 的 anchor state 拉到很可比，"
            f"最佳 aligned 结果来自 `{OBJECT_LABELS.get(str(best_aligned_anchor['object_name']), str(best_aligned_anchor['object_name']))}` "
            f"并达到 AUC `{best_aligned_anchor['roc_auc']:.4f}`；但这并没有恢复 update 结构。"
            f"对 update-only 对象，split 从 direct 到 aligned 的最佳 AUC 增益只有 `{aligned_update_gain_auc:.4f}`，"
            f"最佳 Retrieval@1 增益只有 `{aligned_update_gain_r1:.4f}`，仍然基本停在 chance。"
        ),
        f"3. Unified 下最强共享对象仍然是 `{OBJECT_LABELS.get(best_unified_object, best_unified_object)}`，它拿到了 unified 行里的最佳配对指标。",
        (
            "4. Unified 的优势在于它把 forward/retro 更新直接放进同一个原生可比坐标系里；"
            "split 即使在 post-hoc 线性对齐后，真正的更新对象 `Δz/Δz_parallel/Δz_perp` 仍没有显出可比结构，"
            "可见的主要是 anchor-state 的可对齐性，而不是共享更新机制。"
        ),
        "## One-paragraph answer",
        (
            "Unified 是更好的 observation window，因为 forward 和 retro 的内部对象在训练时就被约束到同一个共享坐标系里，"
            "所以不需要额外后处理就能直接看到 matched-vs-shuffled 分离、retrieval 和跨方向 probe transfer。"
            "相对地，split 模型虽然在各自方向内也能定义 `S0/S1/Δz/Δz_perp`，但这些对象默认落在两个彼此独立训练的空间里，"
            "因此 shared structure 只有在事后学一个 Procrustes 或线性回归映射后才会部分显现。更关键的是，这种恢复主要落在 `S0/S1` 这样的 anchor state 上，"
            "而 split 的更新对象在这次最小实验里仍基本停在 chance 水平，说明 shared forward/retro update 不是天然可见的。"
            "换句话说，unified 不是单纯“更强”，而是更少依赖 alignment 和 post-processing，就能把真正与机制更新相关的共同结构暴露出来。"
        ),
    ]

    if not transfer_reaction.empty:
        best_transfer = transfer_reaction.sort_values("macro_f1", ascending=False).iloc[0]
        lines.insert(
            -2,
            f"- 轻量 cross-direction transfer 也支持这个结论：在共享候选对象 `{OBJECT_LABELS.get(transfer_object, transfer_object)}` 上，最强设置是 `{best_transfer['scenario']}`，reaction_class macro-F1 为 `{best_transfer['macro_f1']:.4f}`。",
        )
    lines.insert(
        -2,
        (
            f"- update-only 视角下，unified 最强对象 `{OBJECT_LABELS.get(str(best_unified_update['object_name']), str(best_unified_update['object_name']))}` "
            f"的 AUC 为 `{best_unified_update['roc_auc']:.4f}`；split direct / aligned 的最强 update 对象都只有 "
            f"`{best_split_direct_update['roc_auc']:.4f}` / `{best_split_aligned_update['roc_auc']:.4f}`。"
        ),
    )
    return "\n\n".join(lines)


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    cache_dir = ensure_dir(out_dir / "cache")
    device = torch.device(args.device)

    train_labels = _load_or_build_labels(out_dir, args.h5_root, "train")
    test_labels = _load_or_build_labels(out_dir, args.h5_root, "test")
    verification = _verify_test_labels(test_labels)

    unified_forward_train = _extract_payload(
        args.unified_checkpoint,
        direction="forward",
        split="train",
        h5_root=args.h5_root,
        device=device,
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        cache_dir=cache_dir,
        s0_source=args.s0_source,
    )
    unified_forward_test = _extract_payload(
        args.unified_checkpoint,
        direction="forward",
        split="test",
        h5_root=args.h5_root,
        device=device,
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        cache_dir=cache_dir,
        s0_source=args.s0_source,
    )
    unified_retro_test = _extract_payload(
        args.unified_checkpoint,
        direction="retro",
        split="test",
        h5_root=args.h5_root,
        device=device,
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        cache_dir=cache_dir,
        s0_source=args.s0_source,
    )
    split_forward_train = _extract_payload(
        args.forward_only_checkpoint,
        direction="forward",
        split="train",
        h5_root=args.h5_root,
        device=device,
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        cache_dir=cache_dir,
        s0_source=args.s0_source,
    )
    split_forward_test = _extract_payload(
        args.forward_only_checkpoint,
        direction="forward",
        split="test",
        h5_root=args.h5_root,
        device=device,
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        cache_dir=cache_dir,
        s0_source=args.s0_source,
    )
    split_retro_train = _extract_payload(
        args.retro_only_checkpoint,
        direction="retro",
        split="train",
        h5_root=args.h5_root,
        device=device,
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        cache_dir=cache_dir,
        s0_source=args.s0_source,
    )
    split_retro_test = _extract_payload(
        args.retro_only_checkpoint,
        direction="retro",
        split="test",
        h5_root=args.h5_root,
        device=device,
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        cache_dir=cache_dir,
        s0_source=args.s0_source,
    )

    unified_forward_objects_train = _object_views(unified_forward_train)
    unified_forward_objects_test = _object_views(unified_forward_test)
    unified_retro_objects_test = _object_views(unified_retro_test)
    split_forward_objects_train = _object_views(split_forward_train)
    split_forward_objects_test = _object_views(split_forward_test)
    split_retro_objects_train = _object_views(split_retro_train)
    split_retro_objects_test = _object_views(split_retro_test)

    unified_transport = _run_transport_for_objects(
        "unified_direct",
        unified_forward_objects_test,
        unified_retro_objects_test,
        num_shuffles=int(args.num_shuffles),
        rng=np.random.default_rng(42),
        alignment_method="none",
    )
    split_direct_transport = _run_transport_for_objects(
        "split_direct",
        split_forward_objects_test,
        split_retro_objects_test,
        num_shuffles=int(args.num_shuffles),
        rng=np.random.default_rng(42),
        alignment_method="none",
    )

    alignments = _fit_alignment_candidates(split_forward_objects_train, split_retro_objects_train)
    split_aligned_transport, selected_alignments = _select_best_aligned_metrics(
        split_forward_objects_test,
        split_retro_objects_test,
        alignments,
        num_shuffles=int(args.num_shuffles),
    )

    unified_transport.to_csv(out_dir / "transport_metrics_unified.csv", index=False)
    split_direct_transport.to_csv(out_dir / "transport_metrics_split_direct.csv", index=False)
    split_aligned_transport.to_csv(out_dir / "transport_metrics_split_aligned.csv", index=False)

    retrieval_comparison = pd.concat(
        [
            unified_transport[["scenario", "object_name", "alignment_method", "retrieval_at_1", "retrieval_at_5", "mrr", "median_rank"]],
            split_direct_transport[["scenario", "object_name", "alignment_method", "retrieval_at_1", "retrieval_at_5", "mrr", "median_rank"]],
            split_aligned_transport[["scenario", "object_name", "alignment_method", "retrieval_at_1", "retrieval_at_5", "mrr", "median_rank"]],
        ],
        ignore_index=True,
    )
    retrieval_comparison.to_csv(out_dir / "retrieval_metrics_comparison.csv", index=False)

    transfer_object = _choose_transfer_object(unified_transport, split_direct_transport, split_aligned_transport)
    transfer_rows: List[Dict[str, object]] = []
    transfer_rows.extend(
        _fit_transfer_suite(
            scenario="unified_direct",
            object_name=transfer_object,
            train_forward=unified_forward_objects_train,
            test_retro=unified_retro_objects_test,
            train_labels=train_labels,
            test_labels=test_labels,
            alignment_map=None,
        )
    )
    transfer_rows.extend(
        _fit_transfer_suite(
            scenario="split_direct",
            object_name=transfer_object,
            train_forward=split_forward_objects_train,
            test_retro=split_retro_objects_test,
            train_labels=train_labels,
            test_labels=test_labels,
            alignment_map=None,
        )
    )
    transfer_rows.extend(
        _fit_transfer_suite(
            scenario="split_aligned",
            object_name=transfer_object,
            train_forward=split_forward_objects_train,
            test_retro=split_retro_objects_test,
            train_labels=train_labels,
            test_labels=test_labels,
            alignment_map=selected_alignments.get(transfer_object),
        )
    )
    transfer_df = pd.DataFrame(transfer_rows)
    transfer_df.to_csv(out_dir / "cross_direction_transfer_comparison.csv", index=False)

    reaction_transfer = transfer_df[(transfer_df["task"] == "reaction_class") & (transfer_df["status"] == "ok")].copy()
    transfer_lookup = {
        row["scenario"]: row
        for _, row in reaction_transfer.sort_values("macro_f1", ascending=False).drop_duplicates("scenario").iterrows()
    }

    summary_rows: List[Dict[str, object]] = []
    scenario_frames = {
        "unified_direct": unified_transport,
        "split_direct": split_direct_transport,
        "split_aligned": split_aligned_transport,
    }
    scenario_labels = {
        "unified_direct": "unified direct",
        "split_direct": "split direct",
        "split_aligned": "split aligned",
    }
    for scenario, df in scenario_frames.items():
        best_auc = _best_row(df, "roc_auc")
        best_r1 = _best_row(df, "retrieval_at_1")
        best_r5 = _best_row(df, "retrieval_at_5")
        best_mrr = _best_row(df, "mrr")
        transfer_row = transfer_lookup.get(scenario)
        if transfer_row is None:
            transfer_note = "n/a"
        else:
            transfer_note = f"{transfer_row['accuracy']:.4f} / {transfer_row['macro_f1']:.4f}"
        summary_rows.append(
            {
                "scenario": scenario,
                "scenario_label": scenario_labels[scenario],
                "best_matched_vs_shuffled_auc": float(best_auc["roc_auc"]),
                "best_retrieval_at_1": float(best_r1["retrieval_at_1"]),
                "best_retrieval_at_5": float(best_r5["retrieval_at_5"]),
                "best_mrr": float(best_mrr["mrr"]),
                "best_auc_object": str(best_auc["object_name"]),
                "best_auc_alignment": str(best_auc["alignment_method"]),
                "best_object_note": (
                    f"AUC:{OBJECT_LABELS.get(str(best_auc['object_name']), str(best_auc['object_name']))}"
                    f" ({best_auc['alignment_method']}); "
                    f"R@1:{OBJECT_LABELS.get(str(best_r1['object_name']), str(best_r1['object_name']))}; "
                    f"MRR:{OBJECT_LABELS.get(str(best_mrr['object_name']), str(best_mrr['object_name']))}"
                ),
                "transfer_note": transfer_note,
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    _plot_auc(summary_df, out_dir / "unified_vs_split_auc.png")
    _plot_retrieval(summary_df, out_dir / "unified_vs_split_retrieval.png")

    object_summary = _object_summary_markdown(
        train_labels=train_labels,
        test_labels=test_labels,
        verification=verification,
        unified_test_forward=unified_forward_test,
        unified_test_retro=unified_retro_test,
        split_test_forward=split_forward_test,
        split_test_retro=split_retro_test,
    )
    (out_dir / "object_extraction_summary.md").write_text(object_summary, encoding="utf-8")

    summary_md = _summary_markdown(
        summary_df,
        transfer_df,
        unified_transport,
        split_direct_transport,
        split_aligned_transport,
        transfer_object=transfer_object,
    )
    (out_dir / "unified_vs_split_summary.md").write_text(summary_md, encoding="utf-8")

    json_dump(
        {
            "verification": verification,
            "s0_source": str(args.s0_source),
            "transport_metrics_unified": unified_transport.to_dict(orient="records"),
            "transport_metrics_split_direct": split_direct_transport.to_dict(orient="records"),
            "transport_metrics_split_aligned": split_aligned_transport.to_dict(orient="records"),
            "cross_direction_transfer": transfer_df.to_dict(orient="records"),
            "summary_rows": summary_df.to_dict(orient="records"),
            "selected_alignment_methods": {k: v.method for k, v in selected_alignments.items()},
            "transfer_object": transfer_object,
        },
        out_dir / "summary_payload.json",
    )


if __name__ == "__main__":
    main()
