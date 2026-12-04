from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.readout.common import artifacts_for_run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train simple linear probes over pooled URF hidden states.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument(
        "--tasks",
        type=str,
        default="all",
        help="Comma-separated task names to run. Use 'all' for the default task set.",
    )
    return parser.parse_args()


def _probe_metrics(y_true: np.ndarray, y_pred: np.ndarray, average: str) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
    }


def _run_probe(x: np.ndarray, y: np.ndarray, cv_folds: int, average: str) -> Dict[str, Any]:
    unique, counts = np.unique(y, return_counts=True)
    if unique.shape[0] < 2:
        return {"status": "skipped", "reason": "label has <2 classes", "metrics": None}

    min_count = int(counts.min())
    if min_count < 2:
        return {"status": "skipped", "reason": "least-populated class has <2 samples", "metrics": None}
    n_splits = max(2, min(int(cv_folds), min_count))
    clf = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "logreg",
                LogisticRegression(
                    max_iter=500,
                    solver="saga",
                    tol=1e-3,
                    random_state=42,
                ),
            ),
        ]
    )
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_pred = cross_val_predict(clf, x, y, cv=cv, method="predict")
    return {
        "status": "ok",
        "cv_folds": int(n_splits),
        "metrics": _probe_metrics(y, y_pred, average=average),
    }


def main() -> None:
    args = parse_args()
    artifacts = artifacts_for_run(args.run_dir)
    payload = torch.load(artifacts.dump_path, map_location="cpu")
    labels_df = pd.read_csv(artifacts.labels_path)

    hidden = payload["pooled_hidden"].numpy()
    num_steps = hidden.shape[1]

    default_tasks = [
        ("reaction_class", "macro"),
        ("final_correctness", "binary"),
    ]
    if "has_bond_edit" in labels_df.columns and labels_df["has_bond_edit"].notna().any():
        default_tasks.append(("has_bond_edit", "binary"))

    requested = [x.strip() for x in str(args.tasks).split(",") if x.strip()]
    if not requested or requested == ["all"]:
        tasks = default_tasks
    else:
        task_lookup = {name: avg for name, avg in default_tasks}
        unknown = [name for name in requested if name not in task_lookup]
        if unknown:
            raise ValueError(f"Unknown tasks requested: {unknown}. Available: {sorted(task_lookup)}")
        tasks = [(name, task_lookup[name]) for name in requested]

    metrics_rows: List[Dict[str, Any]] = []
    metrics_json: Dict[str, Any] = {"num_steps": int(num_steps), "tasks": {}}

    for task_name, average in tasks:
        y_series = labels_df[task_name]
        task_payload: Dict[str, Any] = {}
        for step in range(num_steps):
            x = hidden[:, step, :]
            y = y_series.to_numpy()
            valid = ~pd.isna(y)
            x_valid = x[valid]
            y_valid = y[valid].astype(int)
            probe_out = _run_probe(x_valid, y_valid, cv_folds=int(args.cv_folds), average=average)
            task_payload[f"step_{step}"] = probe_out
            row = {
                "task": task_name,
                "step": int(step),
                "status": probe_out["status"],
                "cv_folds": probe_out.get("cv_folds"),
            }
            metrics = probe_out.get("metrics") or {}
            row.update(metrics)
            if probe_out["status"] != "ok":
                row["reason"] = probe_out.get("reason")
            metrics_rows.append(row)
        metrics_json["tasks"][task_name] = task_payload

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(artifacts.metrics_csv, index=False)
    with open(artifacts.metrics_json, "w", encoding="utf-8") as f:
        json.dump(metrics_json, f, indent=2, ensure_ascii=False)
    print(f"Saved probe metrics to {artifacts.metrics_csv}")


if __name__ == "__main__":
    main()
