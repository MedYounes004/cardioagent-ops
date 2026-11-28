"""Benchmark models with recording-level cross-validation and log everything to MLflow.

Run from the audio-engine/ directory:

    python -m training.train_benchmark --data-dir /path/to/ourdataset/train

For each model: train on the training folds, evaluate on the held-out test fold
(per recording), log per-fold and mean/std metrics to MLflow, then pick the model with
the highest pathological recall (see training.evaluation.select_best). The winner is
refitted on ALL data and saved to <output-dir>/best_model.joblib (+ best_model.json),
ready for ONNX export.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import joblib
import mlflow
import mlflow.sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from app import features
from training.datasets import (
    LABEL_NAMES,
    Fold,
    build_feature_table,
    check_folds,
    list_samples,
    load_folds,
    to_window_arrays,
    unique_samples,
)
from training.evaluation import (
    SELECTION_METRIC,
    aggregate_by_file,
    compute_metrics,
    select_best,
    summarize_folds,
)

LOGGER = logging.getLogger("training.train_benchmark")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    build: Callable[[int], object]
    params: dict


MODEL_SPECS: dict[str, ModelSpec] = {
    "decision_tree": ModelSpec(
        "decision_tree",
        lambda seed: DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=seed
        ),
        {"max_depth": 8, "min_samples_leaf": 5, "class_weight": "balanced"},
    ),
    "svm_rbf": ModelSpec(
        "svm_rbf",
        lambda seed: Pipeline(
            [
                ("scale", StandardScaler()),
                ("svm", CalibratedClassifierCV(
                    SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=seed),
                    method="sigmoid", cv=3, ensemble=False)),
            ]
        ),
        {"kernel": "rbf", "C": 1.0, "gamma": "scale", "class_weight": "balanced", "scaler": "standard",
         "probabilities": "sigmoid-calibrated (3-fold)"},
    ),
    "random_forest": ModelSpec(
        "random_forest",
        lambda seed: RandomForestClassifier(
            max_depth=10, min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=-1
        ),
        {"max_depth": 10, "min_samples_leaf": 2, "class_weight": "balanced"},
    ),
    "logistic_regression": ModelSpec(
        "logistic_regression",
        lambda seed: LogisticRegression(
            random_state=seed, class_weight="balanced", max_iter=1000, solver="lbfgs"
        ),
        {"C": 1.0, "solver": "lbfgs", "class_weight": "balanced"},
    ),
    "gaussian_nb": ModelSpec(
        "gaussian_nb",
        lambda seed: GaussianNB(var_smoothing=1e-9),
        {"var_smoothing": 1e-9},
    ),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="folder containing normal/, abnormal/ and (for --fold-source dirs) train_kfoldK/test_kfoldK/")
    parser.add_argument("--fold-source", choices=["dirs", "generate"], default="dirs",
                        help="dirs: use existing train_kfoldK/test_kfoldK folders; generate: seeded stratified split")
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-windows", type=int, default=6, help="max 5 s windows per recording")
    parser.add_argument("--models", nargs="+", choices=sorted(MODEL_SPECS), default=sorted(MODEL_SPECS))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--min-specificity", type=float, default=0.5)
    parser.add_argument("--experiment", default="cardio-benchmark")
    parser.add_argument("--tracking-uri", default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    parser.add_argument("--register-name", default=None, help="register the final model under this name")
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--cache-dir", type=Path, default=None, help="default: <data-dir>/_feature_cache")
    parser.add_argument("--n-jobs", type=int, default=-1)
    return parser.parse_args(argv)


def check_tracking_server(uri: str) -> None:
    """Fail fast with a clear message instead of hanging on MLflow retries."""
    if not uri.startswith("http"):
        return
    try:
        urllib.request.urlopen(uri.rstrip("/") + "/health", timeout=5)
    except (urllib.error.URLError, OSError) as exc:
        raise SystemExit(
            f"Cannot reach the MLflow server at {uri} ({exc}).\n"
            "Start it with 'docker compose up -d mlflow-server', or pass --tracking-uri / "
            "set MLFLOW_TRACKING_URI (a Colab notebook cannot reach your laptop's localhost)."
        )


def common_params(args: argparse.Namespace, n_files: int, n_windows: int) -> dict:
    return {
        "sample_rate": features.SAMPLE_RATE,
        "window_seconds": features.WINDOW_SECONDS,
        "max_windows": args.max_windows,
        "n_features": len(features.FEATURE_NAMES),
        "feature_version": features.FEATURE_VERSION,
        "fold_source": args.fold_source,
        "n_folds": args.folds,
        "threshold": args.threshold,
        "seed": args.seed,
        "n_files": n_files,
        "n_windows": n_windows,
    }


def cross_validate(spec: ModelSpec, folds: list[Fold], table: dict, args: argparse.Namespace) -> list[dict]:
    fold_metrics = []
    for fold in folds:
        x_train, y_train, _ = to_window_arrays(fold.train, table)
        x_test, y_test, test_ids = to_window_arrays(fold.test, table)
        estimator = spec.build(args.seed)
        estimator.fit(x_train, y_train)
        proba = estimator.predict_proba(x_test)[:, 1]
        labels, file_proba = aggregate_by_file(proba, y_test, test_ids)
        metrics = compute_metrics(labels, file_proba, args.threshold)
        metrics["n_test_files"] = len(labels)
        fold_metrics.append(metrics)
        LOGGER.info("%s fold %d: recall=%.3f specificity=%.3f", spec.name, fold.index,
                    metrics["recall_pathological"], metrics["specificity"])
    return fold_metrics


def log_cv_run(spec: ModelSpec, fold_metrics: list[dict], summary: dict, params: dict) -> None:
    with mlflow.start_run(run_name=spec.name):
        mlflow.set_tag("stage", "cross-validation")
        mlflow.log_params({"model": spec.name, **spec.params, **params})
        for step, metrics in enumerate(fold_metrics, start=1):
            for key, value in metrics.items():
                if key != "confusion":
                    mlflow.log_metric(f"fold_{key}", value, step=step)
        for key, value in summary.items():
            if key != "confusion":
                mlflow.log_metric(key, value)
        mlflow.log_dict(
            {"labels": [LABEL_NAMES[0], LABEL_NAMES[1]], "layout": "[[tn, fp], [fn, tp]], summed over folds",
             "matrix": summary["confusion"]},
            "confusion_matrix.json",
        )


def refit_and_export(spec: ModelSpec, folds: list[Fold], table: dict, summary: dict, reason: str,
                     args: argparse.Namespace, params: dict) -> Path:
    samples = unique_samples(folds)
    x_all, y_all, _ = to_window_arrays(samples, table)
    estimator = spec.build(args.seed)
    estimator.fit(x_all, y_all)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "best_model.joblib"
    metadata_path = args.output_dir / "best_model.json"
    joblib.dump(estimator, model_path)
    metadata = {
        "model": spec.name,
        "selected_because": reason,
        "selection_metric": SELECTION_METRIC,
        "threshold": args.threshold,
        "feature_names": features.FEATURE_NAMES,
        "sample_rate": features.SAMPLE_RATE,
        "window_seconds": features.WINDOW_SECONDS,
        "max_windows": args.max_windows,
        "feature_version": features.FEATURE_VERSION,
        "cv_summary": summary,
        "n_files": sum(sample.key in table for sample in samples),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))

    with mlflow.start_run(run_name=f"final-{spec.name}"):
        mlflow.set_tag("stage", "final-refit")
        mlflow.log_params({"model": spec.name, **spec.params, **params})
        for key, value in summary.items():
            if key != "confusion":
                mlflow.log_metric(f"cv_{key}", value)
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(metadata_path))
        mlflow.sklearn.log_model(estimator, artifact_path="model", registered_model_name=args.register_name)
    return model_path


def print_table(summaries: dict[str, dict], best: str) -> None:
    header = f"{'model':<16}{'recall (pathological)':<26}{'specificity':<14}{'balanced acc':<14}{'roc auc':<8}"
    print("\n" + header + "\n" + "-" * len(header))
    for name, s in summaries.items():
        recall = f"{s['recall_pathological_mean']:.3f} +/- {s['recall_pathological_std']:.3f}"
        auc = f"{s['roc_auc_mean']:.3f}" if "roc_auc_mean" in s else "n/a"
        marker = "  <- selected" if name == best else ""
        print(f"{name:<16}{recall:<26}{s['specificity_mean']:<14.3f}{s['balanced_accuracy_mean']:<14.3f}{auc:<8}{marker}")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "30")
    check_tracking_server(args.tracking_uri)

    folds = load_folds(args.data_dir, args.fold_source, args.folds, args.seed)
    check_folds(folds)
    master = {s.identity for s in list_samples(args.data_dir)}
    uncovered = master - {s.identity for fold in folds for s in fold.test}
    if master and uncovered:
        LOGGER.warning("%d file(s) in %s are never in a test fold", len(uncovered), args.data_dir)

    all_samples = unique_samples(folds)
    table = build_feature_table(all_samples, args.max_windows, args.cache_dir or args.data_dir / "_feature_cache", args.n_jobs)
    skipped = len(all_samples) - sum(1 for s in all_samples if s.key in table)
    if skipped:
        LOGGER.warning("%d file(s) could not be decoded and are excluded", skipped)
    n_windows = sum(len(w) for w in table.values())
    params = common_params(args, len(all_samples) - skipped, n_windows)

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)

    summaries: dict[str, dict] = {}
    for name in args.models:
        spec = MODEL_SPECS[name]
        fold_metrics = cross_validate(spec, folds, table, args)
        summaries[name] = summarize_folds(fold_metrics)
        log_cv_run(spec, fold_metrics, summaries[name], params)

    best, reason = select_best(summaries, args.min_specificity)
    print_table(summaries, best)
    print(f"\nSelected '{best}': {reason}.")
    model_path = refit_and_export(MODEL_SPECS[best], folds, table, summaries[best], reason, args, params)
    print(f"Saved {model_path} (next step: export to ONNX).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
