from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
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
    _direction_keys,
    ensure_dir,
    extract_encoder_layerwise_states,
    json_dump,
    load_model,
    markdown_table,
)
from analysis.readout.fine_label_readout import (  # noqa: E402
    _build_filter_outputs,
    _build_preprocess_outputs,
    _preprocess_to_h5,
)
from analysis.readout.lowrank_and_amplitude import (  # noqa: E402
    _fit_target_pca_subspace,
    _subspace_projection,
)
from analysis.readout.selective_ablation import (  # noqa: E402
    _build_loader,
    _decode_endpoint_state,
    _evaluate_correctness_batch,
    _extract_direction_state,
    _masked_pool,
    _move_batch_to_device,
)
from data.dataset_h5 import UniRxnFlowH5Dataset  # noqa: E402


BASE_FINE_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_fine_label_readout"
OUT_DIR = DEFAULT_OUTPUT_ROOT / "uspto50k_urf_k1_fine_label_hierarchy"
BLEND_ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]


@dataclass
class ComponentVariantSpec:
    variant_name: str
    family: str
    component: str | None
    prototype_kind: str | None
    note: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-label hierarchy experiments on Schneider50K.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tsv-path", type=Path, default=ROOT / "data" / "schneider50k_fine_level.tsv")
    parser.add_argument("--base-fine-dir", type=Path, default=BASE_FINE_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--cutoff", type=int, default=50)
    parser.add_argument("--readout-batch-size", type=int, default=128)
    parser.add_argument("--proto-train-batch-size", type=int, default=128)
    parser.add_argument("--proto-eval-batch-size", type=int, default=96)
    parser.add_argument("--subspace-rank", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rebuild-preprocess", action="store_true")
    parser.add_argument("--rebuild-readout-cache", action="store_true")
    parser.add_argument("--rebuild-proto-cache", action="store_true")
    return parser.parse_args()


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _make_classifier() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", RidgeClassifier(alpha=1.0)),
        ]
    )


def _normalize_rows(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _acc(num: int, den: int) -> float:
    return float(num / den) if int(den) > 0 else float("nan")


def _stage_short_name(name: str) -> str:
    if name.startswith("encoder_layer_"):
        return "E" + name.split("_")[-1]
    if name == "encoder_final":
        return "EncFinal"
    return name


def _component_variant_specs() -> List[ComponentVariantSpec]:
    return [
        ComponentVariantSpec("full", "baseline", None, None, "S1 = S0 + Δz_parallel + Δz_perp"),
        ComponentVariantSpec("residual_only", "baseline", None, None, "S0 + Δz_perp"),
        ComponentVariantSpec("parallel_only", "baseline", None, None, "S0 + Δz_parallel"),
        ComponentVariantSpec("no_update", "baseline", None, None, "S0 only"),
        ComponentVariantSpec(
            "replace_parallel_with_fine_mean",
            "replace_parallel",
            "parallel",
            "mean",
            "Replace only Δz_parallel with fine-label mean prototype.",
        ),
        ComponentVariantSpec(
            "replace_parallel_with_fine_nn",
            "replace_parallel",
            "parallel",
            "nn",
            "Replace only Δz_parallel with fine-label nearest-neighbor prototype chosen by pooled S0 cosine.",
        ),
        ComponentVariantSpec(
            "replace_parallel_with_fine_subspace_projection",
            "replace_parallel",
            "parallel",
            "subspace",
            "Replace only Δz_parallel with its projection onto the fine-label subspace.",
        ),
        ComponentVariantSpec(
            "replace_perp_with_fine_mean",
            "replace_perp",
            "perp",
            "mean",
            "Replace only Δz_perp with fine-label mean prototype.",
        ),
        ComponentVariantSpec(
            "replace_perp_with_fine_nn",
            "replace_perp",
            "perp",
            "nn",
            "Replace only Δz_perp with fine-label nearest-neighbor prototype chosen by pooled S0 cosine.",
        ),
        ComponentVariantSpec(
            "replace_perp_with_fine_subspace_projection",
            "replace_perp",
            "perp",
            "subspace",
            "Replace only Δz_perp with its projection onto the fine-label subspace.",
        ),
    ]


def _resolve_preprocessed_data(
    *,
    base_dir: Path,
    tsv_path: Path,
    cutoff: int,
    rebuild_preprocess: bool,
) -> tuple[dict[str, Path], pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    cache_dir = base_dir / "cache"
    h5_paths = {
        "train": cache_dir / "schneider50k_fine_train.h5",
        "test": cache_dir / "schneider50k_fine_test.h5",
    }
    meta_paths = {
        "train": cache_dir / "schneider50k_fine_train_metadata.csv",
        "test": cache_dir / "schneider50k_fine_test_metadata.csv",
    }
    summary_path = cache_dir / "preprocess_rows.csv"
    if rebuild_preprocess or not all(path.exists() for path in list(h5_paths.values()) + list(meta_paths.values()) + [summary_path]):
        ensure_dir(base_dir)
        h5_paths, meta_paths, summary_df = _preprocess_to_h5(tsv_path, base_dir, rebuild_cache=bool(rebuild_preprocess))
        meta_train, meta_test = _build_preprocess_outputs(base_dir, summary_df, meta_paths)
        kept_labels = _build_filter_outputs(base_dir, meta_train, meta_test, cutoff=int(cutoff))
    else:
        summary_df = pd.read_csv(summary_path)
        meta_train = pd.read_csv(meta_paths["train"])
        meta_test = pd.read_csv(meta_paths["test"])
        kept_labels_path = base_dir / "fine_label_kept_labels.csv"
        if kept_labels_path.exists():
            kept_df = pd.read_csv(kept_labels_path)
            kept_labels = kept_df.loc[kept_df["kept"].astype(bool), "fine_label"].astype(str).tolist()
        else:
            kept_labels = _build_filter_outputs(base_dir, meta_train, meta_test, cutoff=int(cutoff))
    meta_train = meta_train[meta_train["fine_label"].astype(str).isin(kept_labels)].reset_index(drop=True)
    meta_test = meta_test[meta_test["fine_label"].astype(str).isin(kept_labels)].reset_index(drop=True)
    return h5_paths, meta_train, meta_test, summary_df, kept_labels


def _extract_readout_payload(
    *,
    model: torch.nn.Module,
    device: torch.device,
    h5_path: Path,
    metadata: pd.DataFrame,
    direction: str,
    batch_size: int,
    cache_path: Path,
    rebuild_cache: bool,
) -> Dict[str, Any]:
    if cache_path.exists() and not rebuild_cache:
        return torch.load(cache_path, map_location="cpu")

    dataset = UniRxnFlowH5Dataset(
        str(h5_path),
        load_delta_b=True,
        load_rxn_smiles=True,
        h5_preload_mode="none",
    )
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    keys = _direction_keys(direction)
    encoder_stage_names: List[str] | None = None
    encoder_chunks: List[List[torch.Tensor]] = []
    object_chunks: Dict[str, List[torch.Tensor]] = {name: [] for name in ["s0", "s1", "delta_z", "delta_z_parallel", "delta_z_perp"]}

    for batch_cpu_raw in loader:
        batch = _move_batch_to_device(batch_cpu_raw, device)
        enc = extract_encoder_layerwise_states(model, batch, which=keys["anchor_which"])
        if encoder_stage_names is None:
            encoder_stage_names = list(enc["stage_names"]) + ["encoder_final"]
            encoder_chunks = [[] for _ in encoder_stage_names]
        for idx, pooled in enumerate(enc["stage_pooled"]):
            encoder_chunks[idx].append(pooled.detach().cpu().float())
        encoder_chunks[-1].append(enc["final_pooled"].detach().cpu().float())

        state = _extract_direction_state(model, batch, direction=direction)
        s0 = _masked_pool(state["s0_bld"], state["flow_mask_bld"]).detach().cpu().float()
        s1 = _masked_pool(state["s1_bld"], state["flow_mask_bld"]).detach().cpu().float()
        delta_parallel = _masked_pool(state["delta_parallel_bld"], state["flow_mask_bld"]).detach().cpu().float()
        delta_perp = _masked_pool(state["delta_perp_bld"], state["flow_mask_bld"]).detach().cpu().float()
        object_chunks["s0"].append(s0)
        object_chunks["s1"].append(s1)
        object_chunks["delta_z"].append(s1 - s0)
        object_chunks["delta_z_parallel"].append(delta_parallel)
        object_chunks["delta_z_perp"].append(delta_perp)

    if encoder_stage_names is None:
        raise RuntimeError(f"No batches for direction={direction} cache extraction.")

    objects = {name: torch.cat(chunks, dim=0).to(torch.float16) for name, chunks in object_chunks.items()}
    for name, chunks in zip(encoder_stage_names, encoder_chunks):
        objects[name] = torch.cat(chunks, dim=0).to(torch.float16)

    payload = {
        "direction": direction,
        "objects": objects,
        "fine_label": metadata["fine_label"].astype(str).tolist(),
        "major_class": metadata["major_class"].astype(int).tolist(),
        "stage_names": encoder_stage_names,
    }
    torch.save(payload, cache_path)
    return payload


def _evaluate_single_probe(
    train_x: np.ndarray,
    train_labels: Sequence[str],
    test_x: np.ndarray,
    test_labels: Sequence[str],
) -> Dict[str, float]:
    classes = sorted(set(str(x) for x in train_labels))
    label_to_idx = {label: idx for idx, label in enumerate(classes)}
    y_train = np.asarray([label_to_idx[str(x)] for x in train_labels], dtype=np.int64)
    y_test = np.asarray([label_to_idx[str(x)] for x in test_labels], dtype=np.int64)
    clf = _make_classifier()
    clf.fit(train_x, y_train)
    pred = clf.predict(test_x)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        "num_classes": int(len(classes)),
        "num_train": int(train_x.shape[0]),
        "num_test": int(test_x.shape[0]),
    }


def _run_within_major_readout(
    *,
    train_payloads: Dict[str, Dict[str, Any]],
    test_payloads: Dict[str, Dict[str, Any]],
    output_dir: Path,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {}

    for direction in ("forward", "retro"):
        train_payload = train_payloads[direction]
        test_payload = test_payloads[direction]
        train_major = np.asarray(train_payload["major_class"], dtype=np.int64)
        test_major = np.asarray(test_payload["major_class"], dtype=np.int64)
        train_fine = np.asarray(train_payload["fine_label"], dtype=object)
        test_fine = np.asarray(test_payload["fine_label"], dtype=object)

        eligible_majors: List[int] = []
        for major in sorted(np.unique(train_major).tolist()):
            train_labels = sorted(set(train_fine[train_major == major].tolist()))
            test_labels = sorted(set(test_fine[test_major == major].tolist()))
            if len(train_labels) >= 2 and len(set(train_labels) & set(test_labels)) >= 2:
                eligible_majors.append(int(major))
        summary[direction] = {"eligible_majors": eligible_majors}

        for major in eligible_majors:
            train_idx = np.where(train_major == major)[0]
            test_idx = np.where(test_major == major)[0]
            train_labels = train_fine[train_idx].tolist()
            test_labels = test_fine[test_idx].tolist()
            object_order = list(train_payload["stage_names"]) + ["s0", "s1", "delta_z", "delta_z_parallel", "delta_z_perp"]
            for object_name in object_order:
                train_x = train_payload["objects"][object_name][train_idx].float().numpy()
                test_x = test_payload["objects"][object_name][test_idx].float().numpy()
                metrics = _evaluate_single_probe(train_x, train_labels, test_x, test_labels)
                rows.append(
                    {
                        "direction": direction,
                        "major_class": int(major),
                        "object": object_name,
                        "object_short": _stage_short_name(object_name),
                        **metrics,
                    }
                )

    df = pd.DataFrame(rows).sort_values(["direction", "major_class", "object_short"]).reset_index(drop=True)
    df.to_csv(output_dir / "within_major_fine_readout_metrics.csv", index=False)
    return df, summary


def _plot_within_major(df: pd.DataFrame, output_path: Path) -> None:
    mean_df = (
        df.groupby(["direction", "object", "object_short"], as_index=False)[["macro_f1", "accuracy", "balanced_accuracy"]]
        .mean()
        .sort_values(["direction"])
        .reset_index(drop=True)
    )
    order = []
    for obj in mean_df["object"].tolist():
        if obj not in order:
            order.append(obj)
    short_map = {row["object"]: row["object_short"] for _, row in mean_df.iterrows()}
    x = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(15, 4), sharey=True)
    colors = {"forward": "#355070", "retro": "#b56576"}
    for ax, direction in zip(axes, ("forward", "retro")):
        sub = mean_df[mean_df["direction"] == direction].set_index("object").reindex(order).reset_index()
        ax.plot(x, sub["macro_f1"], marker="o", linewidth=2, color=colors[direction])
        ax.set_xticks(x, [short_map[obj] for obj in order], rotation=40, ha="right")
        ax.set_title(f"{direction} within-major fine readout")
        ax.set_ylabel("Macro-F1")
        ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _progressive_encoder_text(sub: pd.DataFrame) -> str:
    enc = sub[sub["object"].str.startswith("encoder_layer_")].sort_values("object_short")
    vals = enc["macro_f1"].tolist()
    if len(vals) < 2:
        return "insufficient encoder depth for progression"
    num_up = sum(1 for a, b in zip(vals[:-1], vals[1:]) if b >= a)
    if num_up >= len(vals) - 2:
        return "mostly increases through encoder depth"
    if num_up <= 2:
        return "does not show a progressive increase through encoder depth"
    return "changes non-monotonically across encoder depth"


def _write_within_major_summary(df: pd.DataFrame, summary_meta: Dict[str, Any], output_path: Path, cutoff: int) -> None:
    mean_df = (
        df.groupby(["direction", "object", "object_short"], as_index=False)[["macro_f1", "accuracy", "balanced_accuracy"]]
        .mean()
        .sort_values(["direction", "macro_f1"], ascending=[True, False])
        .reset_index(drop=True)
    )
    delta_compare = df[df["object"].isin(["delta_z_parallel", "delta_z_perp"])].pivot_table(
        index=["direction", "major_class"],
        columns="object",
        values="macro_f1",
    ).reset_index()
    parallel_wins = int((delta_compare["delta_z_parallel"] > delta_compare["delta_z_perp"]).sum())
    perp_wins = int((delta_compare["delta_z_parallel"] < delta_compare["delta_z_perp"]).sum())
    ties = int((delta_compare["delta_z_parallel"] == delta_compare["delta_z_perp"]).sum())

    answer_lines = []
    for direction in ("forward", "retro"):
        sub = mean_df[mean_df["direction"] == direction]
        best = sub.iloc[0]
        s0 = float(sub[sub["object"] == "s0"]["macro_f1"].iloc[0])
        s1 = float(sub[sub["object"] == "s1"]["macro_f1"].iloc[0])
        dzpar = float(sub[sub["object"] == "delta_z_parallel"]["macro_f1"].iloc[0])
        dzperp = float(sub[sub["object"] == "delta_z_perp"]["macro_f1"].iloc[0])
        answer_lines.extend(
            [
                f"- `{direction}` strongest object: `{best['object_short']}` with mean macro-F1 `{best['macro_f1']:.4f}` across eligible majors `{summary_meta[direction]['eligible_majors']}`.",
                f"- `{direction}` encoder progression: {_progressive_encoder_text(df[df['direction'] == direction])}.",
                f"- `{direction}` S0 vs S1: `{s0:.4f}` vs `{s1:.4f}`.",
                f"- `{direction}` Δz_parallel vs Δz_perp: `{dzpar:.4f}` vs `{dzperp:.4f}`.",
            ]
        )

    summary_md = "\n\n".join(
        [
            "# Within-Major Fine Readout Summary",
            "## Setup",
            "\n".join(
                [
                    f"- frequency cutoff: `train_count >= {int(cutoff)}` for fine labels.",
                    "- train/test are Schneider TSV's native split; no hard alignment to legacy USPTO-50K H5.",
                    "- majors with fewer than 2 kept fine labels are excluded from the within-major task.",
                    "- compared objects: `E1..E8`, `encoder_final`, `S0`, `S1`, `Δz`, `Δz_parallel`, `Δz_perp`.",
                ]
            ),
            "## Mean metrics across eligible majors",
            markdown_table(
                ["Direction", "Object", "Accuracy", "Balanced Acc", "Macro-F1"],
                [
                    [
                        row["direction"],
                        row["object_short"],
                        f"{row['accuracy']:.4f}",
                        f"{row['balanced_accuracy']:.4f}",
                        f"{row['macro_f1']:.4f}",
                    ]
                    for _, row in mean_df.iterrows()
                ],
            ),
            "## Answers",
            "\n".join(answer_lines),
            "## Δz_parallel vs Δz_perp by major",
            (
                f"`Δz_parallel` wins on `{parallel_wins}` major-direction pairs, "
                f"`Δz_perp` wins on `{perp_wins}`, ties `{ties}`."
            ),
        ]
    )
    _write_text(output_path, summary_md)


def _build_group_index(values: Sequence[Any]) -> Dict[Any, np.ndarray]:
    grouped: Dict[Any, List[int]] = {}
    for idx, value in enumerate(values):
        grouped.setdefault(value, []).append(int(idx))
    return {key: np.asarray(val, dtype=np.int64) for key, val in grouped.items()}


def _fit_group_mean_prototypes(
    seq: torch.Tensor,
    flow_mask: torch.Tensor,
    group_index: Dict[Any, np.ndarray],
) -> Dict[Any, torch.Tensor]:
    out: Dict[Any, torch.Tensor] = {}
    seq_f = seq.float()
    mask_f = flow_mask.float()
    for key, idx in group_index.items():
        idx_t = torch.as_tensor(idx, dtype=torch.long)
        seq_sub = seq_f[idx_t]
        mask_sub = mask_f[idx_t]
        denom = mask_sub.sum(dim=0).clamp_min(1.0)
        out[key] = (seq_sub * mask_sub).sum(dim=0) / denom
    return out


def _fit_group_subspace_bases(features: np.ndarray, labels: Sequence[Any], rank: int) -> Dict[Any, np.ndarray]:
    bases: Dict[Any, np.ndarray] = {}
    for label in sorted(pd.unique(pd.Series(labels)).tolist(), key=str):
        bases[label] = _fit_target_pca_subspace(features, labels, target_value=label, rank=int(rank))
    return bases


def _gather_mean_prototype(
    labels: Sequence[Any],
    prototypes: Dict[Any, torch.Tensor],
    flow_mask_bld: torch.Tensor,
    fallback_component: torch.Tensor,
) -> torch.Tensor:
    out = []
    for idx, label in enumerate(labels):
        if label in prototypes:
            out.append(prototypes[label].detach().cpu())
        else:
            out.append(fallback_component[idx].detach().cpu())
    proto = torch.stack(out, dim=0).to(device=flow_mask_bld.device, dtype=flow_mask_bld.dtype)
    return proto * flow_mask_bld


def _gather_nn_prototype(
    *,
    labels: Sequence[Any],
    query_pooled_s0: torch.Tensor,
    bank_s0_norm: torch.Tensor,
    bank_seq: torch.Tensor,
    group_index: Dict[Any, np.ndarray],
    flow_mask_bld: torch.Tensor,
    fallback_component: torch.Tensor,
) -> torch.Tensor:
    outputs = fallback_component.detach().cpu().float().clone()
    query_norm = _normalize_rows(query_pooled_s0.detach().cpu().float())
    for label in sorted(set(labels), key=str):
        sample_idx = [i for i, x in enumerate(labels) if x == label]
        if not sample_idx:
            continue
        if label not in group_index:
            continue
        candidate_idx = group_index[label]
        candidates = bank_s0_norm[candidate_idx]
        query = query_norm[sample_idx]
        sim = query @ candidates.T
        best_local = sim.argmax(dim=1)
        best_idx = torch.as_tensor(candidate_idx, dtype=torch.long)[best_local]
        outputs[sample_idx] = bank_seq[best_idx].float()
    return outputs.to(device=flow_mask_bld.device, dtype=flow_mask_bld.dtype) * flow_mask_bld


def _gather_subspace_projection(
    *,
    labels: Sequence[Any],
    bases: Dict[Any, np.ndarray],
    component_bld: torch.Tensor,
    flow_mask_bld: torch.Tensor,
) -> torch.Tensor:
    out = component_bld.clone()
    for label in sorted(set(labels), key=str):
        sample_idx = [i for i, x in enumerate(labels) if x == label]
        if not sample_idx or label not in bases:
            continue
        basis = torch.as_tensor(bases[label], device=component_bld.device, dtype=component_bld.dtype)
        out[sample_idx] = _subspace_projection(
            component_bld[sample_idx],
            flow_mask_bld[sample_idx],
            basis,
        )
    return out


def _collect_retro_train_bank(
    *,
    model: torch.nn.Module,
    dataset,
    metadata: pd.DataFrame,
    device: torch.device,
    batch_size: int,
    cache_path: Path,
    rebuild_cache: bool,
) -> Dict[str, Any]:
    if cache_path.exists() and not rebuild_cache:
        return torch.load(cache_path, map_location="cpu")

    fine_labels: List[str] = []
    major_class: List[int] = []
    s0_pooled_parts: List[torch.Tensor] = []
    delta_parallel_pooled_parts: List[torch.Tensor] = []
    delta_perp_pooled_parts: List[torch.Tensor] = []
    delta_parallel_seq_parts: List[torch.Tensor] = []
    delta_perp_seq_parts: List[torch.Tensor] = []
    flow_mask_parts: List[torch.Tensor] = []

    offset = 0
    for batch_cpu_raw in _build_loader(dataset, batch_size=batch_size, shuffle=False):
        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch, direction="retro")
        batch_n = int(state["s0_bld"].shape[0])
        meta_batch = metadata.iloc[offset : offset + batch_n]
        fine_labels.extend(meta_batch["fine_label"].astype(str).tolist())
        major_class.extend(meta_batch["major_class"].astype(int).tolist())

        s0_pooled_parts.append(_masked_pool(state["s0_bld"], state["flow_mask_bld"]).detach().cpu().float())
        delta_parallel_pooled_parts.append(_masked_pool(state["delta_parallel_bld"], state["flow_mask_bld"]).detach().cpu().float())
        delta_perp_pooled_parts.append(_masked_pool(state["delta_perp_bld"], state["flow_mask_bld"]).detach().cpu().float())
        delta_parallel_seq_parts.append(state["delta_parallel_bld"].detach().cpu().to(torch.float16))
        delta_perp_seq_parts.append(state["delta_perp_bld"].detach().cpu().to(torch.float16))
        flow_mask_parts.append(state["flow_mask_bld"].detach().cpu().to(torch.float16))
        offset += batch_n

    payload = {
        "fine_label": fine_labels,
        "major_class": major_class,
        "s0_pooled": torch.cat(s0_pooled_parts, dim=0),
        "delta_parallel_pooled": torch.cat(delta_parallel_pooled_parts, dim=0),
        "delta_perp_pooled": torch.cat(delta_perp_pooled_parts, dim=0),
        "delta_parallel_seq": torch.cat(delta_parallel_seq_parts, dim=0),
        "delta_perp_seq": torch.cat(delta_perp_seq_parts, dim=0),
        "flow_mask": torch.cat(flow_mask_parts, dim=0),
    }
    torch.save(payload, cache_path)
    return payload


def _build_component_from_spec(
    *,
    component: str,
    prototype_kind: str,
    labels: Sequence[str],
    query_pooled_s0: torch.Tensor,
    state: Dict[str, Any],
    mean_prototypes: Dict[str, Dict[str, torch.Tensor]],
    bases: Dict[str, Dict[str, np.ndarray]],
    group_index: Dict[str, np.ndarray],
    bank_s0_norm: torch.Tensor,
    train_bank: Dict[str, Any],
) -> torch.Tensor:
    component_key = "delta_parallel_bld" if component == "parallel" else "delta_perp_bld"
    seq_key = "delta_parallel_seq" if component == "parallel" else "delta_perp_seq"
    component_bld = state[component_key]
    flow_mask_bld = state["flow_mask_bld"]
    if prototype_kind == "mean":
        return _gather_mean_prototype(labels, mean_prototypes[component], flow_mask_bld, component_bld)
    if prototype_kind == "nn":
        return _gather_nn_prototype(
            labels=labels,
            query_pooled_s0=query_pooled_s0,
            bank_s0_norm=bank_s0_norm,
            bank_seq=train_bank[seq_key],
            group_index=group_index,
            flow_mask_bld=flow_mask_bld,
            fallback_component=component_bld,
        )
    if prototype_kind == "subspace":
        return _gather_subspace_projection(
            labels=labels,
            bases=bases[component],
            component_bld=component_bld,
            flow_mask_bld=flow_mask_bld,
        )
    raise ValueError(f"Unsupported prototype_kind={prototype_kind!r}")


def _evaluate_component_replacements(
    *,
    model: torch.nn.Module,
    dataset,
    metadata: pd.DataFrame,
    device: torch.device,
    batch_size: int,
    variant_specs: Sequence[ComponentVariantSpec],
    mean_prototypes: Dict[str, Dict[str, torch.Tensor]],
    bases: Dict[str, Dict[str, np.ndarray]],
    group_index: Dict[str, np.ndarray],
    bank_s0_norm: torch.Tensor,
    train_bank: Dict[str, Any],
) -> pd.DataFrame:
    counters = {
        spec.variant_name: {"num_total": 0, "correct_total": 0}
        for spec in variant_specs
    }
    offset = 0
    for batch_cpu_raw in _build_loader(dataset, batch_size=batch_size, shuffle=False):
        batch_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch_cpu_raw.items()}
        if "src_mask" not in batch_cpu and "src_element" in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu and "tgt_element" in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)

        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch, direction="retro")
        batch_n = int(state["s0_bld"].shape[0])
        fine_labels = metadata.iloc[offset : offset + batch_n]["fine_label"].astype(str).tolist()
        offset += batch_n
        query_pooled_s0 = _masked_pool(state["s0_bld"], state["flow_mask_bld"]).detach().cpu().float()

        component_cache: Dict[tuple[str, str], torch.Tensor] = {}
        for spec in variant_specs:
            if spec.variant_name == "full":
                endpoint = state["s1_bld"]
            elif spec.variant_name == "residual_only":
                endpoint = state["s0_bld"] + state["delta_perp_bld"]
            elif spec.variant_name == "parallel_only":
                endpoint = state["s0_bld"] + state["delta_parallel_bld"]
            elif spec.variant_name == "no_update":
                endpoint = state["s0_bld"]
            else:
                cache_key = (str(spec.component), str(spec.prototype_kind))
                if cache_key not in component_cache:
                    component_cache[cache_key] = _build_component_from_spec(
                        component=str(spec.component),
                        prototype_kind=str(spec.prototype_kind),
                        labels=fine_labels,
                        query_pooled_s0=query_pooled_s0,
                        state=state,
                        mean_prototypes=mean_prototypes,
                        bases=bases,
                        group_index=group_index,
                        bank_s0_norm=bank_s0_norm,
                        train_bank=train_bank,
                    )
                variant_component = component_cache[cache_key]
                if spec.component == "parallel":
                    endpoint = state["s0_bld"] + variant_component + state["delta_perp_bld"]
                else:
                    endpoint = state["s0_bld"] + state["delta_parallel_bld"] + variant_component

            sample_out = _decode_endpoint_state(state, endpoint)
            correct = np.asarray(_evaluate_correctness_batch(batch_cpu, sample_out, direction="retro"), dtype=np.int64)
            counters[spec.variant_name]["num_total"] += int(correct.shape[0])
            counters[spec.variant_name]["correct_total"] += int(correct.sum())

    rows = []
    full_acc = _acc(counters["full"]["correct_total"], counters["full"]["num_total"])
    residual_only_acc = _acc(counters["residual_only"]["correct_total"], counters["residual_only"]["num_total"])
    parallel_only_acc = _acc(counters["parallel_only"]["correct_total"], counters["parallel_only"]["num_total"])
    for spec in variant_specs:
        overall = _acc(counters[spec.variant_name]["correct_total"], counters[spec.variant_name]["num_total"])
        rows.append(
            {
                "variant": spec.variant_name,
                "family": spec.family,
                "component": spec.component,
                "prototype_kind": spec.prototype_kind,
                "overall_accuracy": overall,
                "drop_vs_full": full_acc - overall,
                "drop_vs_residual_only": residual_only_acc - overall,
                "drop_vs_parallel_only": parallel_only_acc - overall,
                "note": spec.note,
            }
        )
    return pd.DataFrame(rows).sort_values("overall_accuracy", ascending=False).reset_index(drop=True)


def _plot_component_replacements(df: pd.DataFrame, output_path: Path) -> None:
    order = [
        "full",
        "parallel_only",
        "residual_only",
        "no_update",
        "replace_parallel_with_fine_mean",
        "replace_parallel_with_fine_nn",
        "replace_parallel_with_fine_subspace_projection",
        "replace_perp_with_fine_mean",
        "replace_perp_with_fine_nn",
        "replace_perp_with_fine_subspace_projection",
    ]
    colors = {
        "baseline": "#355070",
        "replace_parallel": "#6d597a",
        "replace_perp": "#b56576",
    }
    sub = df.set_index("variant").reindex(order).dropna().reset_index()
    fig, ax = plt.subplots(figsize=(12, 4))
    for idx, row in sub.iterrows():
        ax.bar(idx, row["overall_accuracy"], color=colors.get(row["family"], "#888888"), alpha=0.9)
    ax.set_xticks(range(len(sub)), sub["variant"].tolist(), rotation=30, ha="right")
    ax.set_ylabel("Retro official accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Fine-label Component Replacement on Retro Test")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _best_variant_for_component(df: pd.DataFrame, component: str) -> str:
    sub = df[df["component"] == component].sort_values(
        ["overall_accuracy", "drop_vs_full"],
        ascending=[False, True],
    )
    return str(sub.iloc[0]["variant"])


def _evaluate_component_blends(
    *,
    model: torch.nn.Module,
    dataset,
    metadata: pd.DataFrame,
    device: torch.device,
    batch_size: int,
    best_parallel_kind: str,
    best_perp_kind: str,
    mean_prototypes: Dict[str, Dict[str, torch.Tensor]],
    bases: Dict[str, Dict[str, np.ndarray]],
    group_index: Dict[str, np.ndarray],
    bank_s0_norm: torch.Tensor,
    train_bank: Dict[str, Any],
) -> pd.DataFrame:
    counters = {
        ("parallel", alpha): {"num_total": 0, "correct_total": 0}
        for alpha in BLEND_ALPHAS
    }
    counters.update(
        {
            ("perp", alpha): {"num_total": 0, "correct_total": 0}
            for alpha in BLEND_ALPHAS
        }
    )
    offset = 0
    for batch_cpu_raw in _build_loader(dataset, batch_size=batch_size, shuffle=False):
        batch_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in batch_cpu_raw.items()}
        if "src_mask" not in batch_cpu and "src_element" in batch_cpu:
            batch_cpu["src_mask"] = batch_cpu["src_element"].eq(0)
        if "tgt_mask" not in batch_cpu and "tgt_element" in batch_cpu:
            batch_cpu["tgt_mask"] = batch_cpu["tgt_element"].eq(0)

        batch = _move_batch_to_device(batch_cpu_raw, device)
        state = _extract_direction_state(model, batch, direction="retro")
        batch_n = int(state["s0_bld"].shape[0])
        fine_labels = metadata.iloc[offset : offset + batch_n]["fine_label"].astype(str).tolist()
        offset += batch_n
        query_pooled_s0 = _masked_pool(state["s0_bld"], state["flow_mask_bld"]).detach().cpu().float()

        parallel_proto = _build_component_from_spec(
            component="parallel",
            prototype_kind=best_parallel_kind,
            labels=fine_labels,
            query_pooled_s0=query_pooled_s0,
            state=state,
            mean_prototypes=mean_prototypes,
            bases=bases,
            group_index=group_index,
            bank_s0_norm=bank_s0_norm,
            train_bank=train_bank,
        )
        perp_proto = _build_component_from_spec(
            component="perp",
            prototype_kind=best_perp_kind,
            labels=fine_labels,
            query_pooled_s0=query_pooled_s0,
            state=state,
            mean_prototypes=mean_prototypes,
            bases=bases,
            group_index=group_index,
            bank_s0_norm=bank_s0_norm,
            train_bank=train_bank,
        )

        for alpha in BLEND_ALPHAS:
            alpha_f = float(alpha)
            endpoint_parallel = (
                state["s0_bld"]
                + (1.0 - alpha_f) * state["delta_parallel_bld"]
                + alpha_f * parallel_proto
                + state["delta_perp_bld"]
            )
            out_parallel = _decode_endpoint_state(state, endpoint_parallel)
            correct_parallel = np.asarray(_evaluate_correctness_batch(batch_cpu, out_parallel, direction="retro"), dtype=np.int64)
            counters[("parallel", alpha_f)]["num_total"] += int(correct_parallel.shape[0])
            counters[("parallel", alpha_f)]["correct_total"] += int(correct_parallel.sum())

            endpoint_perp = (
                state["s0_bld"]
                + state["delta_parallel_bld"]
                + (1.0 - alpha_f) * state["delta_perp_bld"]
                + alpha_f * perp_proto
            )
            out_perp = _decode_endpoint_state(state, endpoint_perp)
            correct_perp = np.asarray(_evaluate_correctness_batch(batch_cpu, out_perp, direction="retro"), dtype=np.int64)
            counters[("perp", alpha_f)]["num_total"] += int(correct_perp.shape[0])
            counters[("perp", alpha_f)]["correct_total"] += int(correct_perp.sum())

    rows = []
    for component in ("parallel", "perp"):
        for alpha in BLEND_ALPHAS:
            ctr = counters[(component, float(alpha))]
            rows.append(
                {
                    "component": component,
                    "prototype_kind": best_parallel_kind if component == "parallel" else best_perp_kind,
                    "alpha": float(alpha),
                    "overall_accuracy": _acc(ctr["correct_total"], ctr["num_total"]),
                }
            )
    return pd.DataFrame(rows).sort_values(["component", "alpha"]).reset_index(drop=True)


def _plot_component_blends(df: pd.DataFrame, output_path: Path) -> None:
    colors = {"parallel": "#6d597a", "perp": "#b56576"}
    fig, ax = plt.subplots(figsize=(7, 4))
    for component in ("parallel", "perp"):
        sub = df[df["component"] == component].sort_values("alpha")
        ax.plot(sub["alpha"], sub["overall_accuracy"], marker="o", linewidth=2, color=colors[component], label=component)
    ax.set_xlabel("alpha")
    ax.set_ylabel("Retro official accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Fine-label Component Blend Sweep")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _write_component_replacement_summary(
    df: pd.DataFrame,
    output_path: Path,
    *,
    subspace_rank: int,
) -> None:
    best_parallel = _best_variant_for_component(df, "parallel")
    best_perp = _best_variant_for_component(df, "perp")
    best_parallel_row = df[df["variant"] == best_parallel].iloc[0]
    best_perp_row = df[df["variant"] == best_perp].iloc[0]
    summary_md = "\n\n".join(
        [
            "# Fine Prototype Component Replacement Summary",
            "## Setup",
            "\n".join(
                [
                    "- direction: retro only.",
                    "- oracle fine labels from Schneider train/test metadata.",
                    "- NN retrieval uses pooled S0 cosine inside the same fine label.",
                    f"- subspace projection uses target-vs-rest residual PCA with fixed rank `{int(subspace_rank)}`.",
                ]
            ),
            markdown_table(
                ["Variant", "Family", "Component", "Kind", "Overall Acc", "Drop vs Full", "Drop vs Residual", "Drop vs Parallel"],
                [
                    [
                        row["variant"],
                        row["family"],
                        str(row["component"]),
                        str(row["prototype_kind"]),
                        f"{row['overall_accuracy']:.4f}",
                        f"{row['drop_vs_full']:.4f}",
                        f"{row['drop_vs_residual_only']:.4f}",
                        f"{row['drop_vs_parallel_only']:.4f}",
                    ]
                    for _, row in df.iterrows()
                ],
            ),
            "## Answers",
            "\n".join(
                [
                    f"1. Best parallel replacement is `{best_parallel}` with overall accuracy `{best_parallel_row['overall_accuracy']:.4f}`, while best perp replacement is `{best_perp}` with `{best_perp_row['overall_accuracy']:.4f}`.",
                    (
                        "2. Replacing `Δz_parallel` is less harmful than replacing `Δz_perp`."
                        if float(best_parallel_row["overall_accuracy"]) > float(best_perp_row["overall_accuracy"])
                        else "2. Replacing `Δz_parallel` is not less harmful than replacing `Δz_perp` on this metric."
                    ),
                    "3. If the parallel replacement stays closer to `full` than the perp replacement does, that supports the view that `Δz_parallel` carries more fine family-level update program structure.",
                    "4. If the perp replacement drops faster, that supports the view that `Δz_perp` remains the more instance-specific and less replaceable component.",
                ]
            ),
        ]
    )
    _write_text(output_path, summary_md)


def _write_component_blend_summary(df: pd.DataFrame, output_path: Path) -> None:
    parallel = df[df["component"] == "parallel"].sort_values("alpha")
    perp = df[df["component"] == "perp"].sort_values("alpha")
    summary_md = "\n\n".join(
        [
            "# Fine Component Blend Summary",
            markdown_table(
                ["Component", "Prototype Kind", "Alpha", "Overall Acc"],
                [
                    [
                        row["component"],
                        row["prototype_kind"],
                        f"{row['alpha']:.2f}",
                        f"{row['overall_accuracy']:.4f}",
                    ]
                    for _, row in df.iterrows()
                ],
            ),
            "## Answers",
            "\n".join(
                [
                    (
                        f"- parallel blend `{parallel.iloc[0]['overall_accuracy']:.4f} -> {parallel.iloc[-1]['overall_accuracy']:.4f}` as alpha goes `0 -> 1`."
                        if not parallel.empty
                        else "- parallel blend unavailable."
                    ),
                    (
                        f"- perp blend `{perp.iloc[0]['overall_accuracy']:.4f} -> {perp.iloc[-1]['overall_accuracy']:.4f}` as alpha goes `0 -> 1`."
                        if not perp.empty
                        else "- perp blend unavailable."
                    ),
                    (
                        "- Slower degradation for parallel than perp is consistent with `Δz_parallel` being more family-level and `Δz_perp` being more instance-specific."
                    ),
                ]
            ),
        ]
    )
    _write_text(output_path, summary_md)


def _write_final_hierarchy_note(
    *,
    output_path: Path,
    within_df: pd.DataFrame,
    replace_df: pd.DataFrame,
    blend_df: pd.DataFrame,
) -> None:
    mean_within = (
        within_df.groupby("object", as_index=False)["macro_f1"]
        .mean()
        .sort_values("macro_f1", ascending=False)
        .reset_index(drop=True)
    )
    top_object = str(mean_within.iloc[0]["object"])
    best_parallel = _best_variant_for_component(replace_df, "parallel")
    best_perp = _best_variant_for_component(replace_df, "perp")
    parallel_alpha1 = float(blend_df[(blend_df["component"] == "parallel") & (blend_df["alpha"] == 1.0)]["overall_accuracy"].iloc[0])
    perp_alpha1 = float(blend_df[(blend_df["component"] == "perp") & (blend_df["alpha"] == 1.0)]["overall_accuracy"].iloc[0])
    note = "\n\n".join(
        [
            "# Fine-Label Hierarchy Note",
            "\n".join(
                [
                    f"1. Within-major-class finer family structure is readable in the frozen model: the strongest average within-major object is `{_stage_short_name(top_object)}`.",
                    "2. Comparing encoder layers, S0, S1, and update objects lets us separate coarse taxonomy exposure from update-space family structure.",
                    f"3. The best fine-label parallel replacement is `{best_parallel}`, and the best perp replacement is `{best_perp}`.",
                    (
                        f"4. Blend sensitivity at alpha=1 is `parallel={parallel_alpha1:.4f}` vs `perp={perp_alpha1:.4f}`; "
                        "if parallel stays higher, the cleanest hierarchy is coarse taxonomy in encoder/S0, finer family program in Δz_parallel, and instance-specific steering in Δz_perp."
                    ),
                ]
            ),
        ]
    )
    _write_text(output_path, note)


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    cache_dir = ensure_dir(out_dir / "cache")
    device = torch.device(args.device)

    h5_paths, meta_train, meta_test, preprocess_rows, kept_labels = _resolve_preprocessed_data(
        base_dir=args.base_fine_dir,
        tsv_path=args.tsv_path,
        cutoff=int(args.cutoff),
        rebuild_preprocess=bool(args.rebuild_preprocess),
    )

    model, _ = load_model(args.checkpoint, device)

    train_payloads: Dict[str, Dict[str, Any]] = {}
    test_payloads: Dict[str, Dict[str, Any]] = {}
    for direction in ("forward", "retro"):
        train_payloads[direction] = _extract_readout_payload(
            model=model,
            device=device,
            h5_path=h5_paths["train"],
            metadata=meta_train,
            direction=direction,
            batch_size=int(args.readout_batch_size),
            cache_path=cache_dir / f"within_major_train_{direction}.pt",
            rebuild_cache=bool(args.rebuild_readout_cache),
        )
        test_payloads[direction] = _extract_readout_payload(
            model=model,
            device=device,
            h5_path=h5_paths["test"],
            metadata=meta_test,
            direction=direction,
            batch_size=int(args.readout_batch_size),
            cache_path=cache_dir / f"within_major_test_{direction}.pt",
            rebuild_cache=bool(args.rebuild_readout_cache),
        )

    within_df, within_summary_meta = _run_within_major_readout(
        train_payloads=train_payloads,
        test_payloads=test_payloads,
        output_dir=out_dir,
    )
    _plot_within_major(within_df, out_dir / "within_major_fine_readout_plot.png")
    _write_within_major_summary(
        within_df,
        within_summary_meta,
        out_dir / "within_major_fine_readout_summary.md",
        cutoff=int(args.cutoff),
    )

    train_dataset = UniRxnFlowH5Dataset(str(h5_paths["train"]), load_delta_b=True, load_rxn_smiles=True, h5_preload_mode="none")
    test_dataset = UniRxnFlowH5Dataset(str(h5_paths["test"]), load_delta_b=True, load_rxn_smiles=True, h5_preload_mode="none")
    train_bank = _collect_retro_train_bank(
        model=model,
        dataset=train_dataset,
        metadata=meta_train,
        device=device,
        batch_size=int(args.proto_train_batch_size),
        cache_path=cache_dir / "retro_train_component_bank.pt",
        rebuild_cache=bool(args.rebuild_proto_cache),
    )
    fine_group_index = _build_group_index(train_bank["fine_label"])
    bank_s0_norm = _normalize_rows(train_bank["s0_pooled"].float())
    mean_prototypes = {
        "parallel": _fit_group_mean_prototypes(train_bank["delta_parallel_seq"], train_bank["flow_mask"], fine_group_index),
        "perp": _fit_group_mean_prototypes(train_bank["delta_perp_seq"], train_bank["flow_mask"], fine_group_index),
    }
    bases = {
        "parallel": _fit_group_subspace_bases(train_bank["delta_parallel_pooled"].numpy(), train_bank["fine_label"], rank=int(args.subspace_rank)),
        "perp": _fit_group_subspace_bases(train_bank["delta_perp_pooled"].numpy(), train_bank["fine_label"], rank=int(args.subspace_rank)),
    }

    replacement_df = _evaluate_component_replacements(
        model=model,
        dataset=test_dataset,
        metadata=meta_test,
        device=device,
        batch_size=int(args.proto_eval_batch_size),
        variant_specs=_component_variant_specs(),
        mean_prototypes=mean_prototypes,
        bases=bases,
        group_index=fine_group_index,
        bank_s0_norm=bank_s0_norm,
        train_bank=train_bank,
    )
    replacement_df.to_csv(out_dir / "fine_prototype_component_replacement_metrics.csv", index=False)
    _plot_component_replacements(replacement_df, out_dir / "fine_prototype_component_replacement_plot.png")
    _write_component_replacement_summary(
        replacement_df,
        out_dir / "fine_prototype_component_replacement_summary.md",
        subspace_rank=int(args.subspace_rank),
    )

    best_parallel_variant = _best_variant_for_component(replacement_df, "parallel")
    best_perp_variant = _best_variant_for_component(replacement_df, "perp")
    parallel_kind = str(replacement_df[replacement_df["variant"] == best_parallel_variant]["prototype_kind"].iloc[0])
    perp_kind = str(replacement_df[replacement_df["variant"] == best_perp_variant]["prototype_kind"].iloc[0])
    blend_df = _evaluate_component_blends(
        model=model,
        dataset=test_dataset,
        metadata=meta_test,
        device=device,
        batch_size=int(args.proto_eval_batch_size),
        best_parallel_kind=parallel_kind,
        best_perp_kind=perp_kind,
        mean_prototypes=mean_prototypes,
        bases=bases,
        group_index=fine_group_index,
        bank_s0_norm=bank_s0_norm,
        train_bank=train_bank,
    )
    blend_df.to_csv(out_dir / "fine_component_blend_metrics.csv", index=False)
    _plot_component_blends(blend_df, out_dir / "fine_component_blend_plot.png")
    _write_component_blend_summary(blend_df, out_dir / "fine_component_blend_summary.md")

    _write_final_hierarchy_note(
        output_path=out_dir / "fine_label_hierarchy_note.md",
        within_df=within_df,
        replace_df=replacement_df,
        blend_df=blend_df,
    )

    json_dump(
        {
            "cutoff": int(args.cutoff),
            "num_kept_labels": int(len(kept_labels)),
            "usable_rows": {
                "train": int(len(meta_train)),
                "test": int(len(meta_test)),
            },
            "dropped_rows": int((~preprocess_rows["usable"]).sum()),
            "best_parallel_variant": best_parallel_variant,
            "best_perp_variant": best_perp_variant,
            "best_parallel_kind": parallel_kind,
            "best_perp_kind": perp_kind,
        },
        out_dir / "fine_label_hierarchy_summary.json",
    )
    print(f"Saved fine-label hierarchy outputs to {out_dir}")


if __name__ == "__main__":
    main()
