"""Tests for the training pipeline.

They need the training dependencies (requirements-train.txt) and are skipped when
those are not installed, so the lightweight CI job for the serving code is unaffected.
"""

import json

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("joblib")
pytest.importorskip("mlflow")

import joblib  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

from app import features  # noqa: E402
from synthetic import make_dataset  # noqa: E402
from training import datasets  # noqa: E402
from training.datasets import Fold, Sample, build_feature_table, check_folds, list_samples, load_folds, to_window_arrays  # noqa: E402
from training.evaluation import aggregate_by_file, compute_metrics, select_best, summarize_folds  # noqa: E402
from training.train_benchmark import check_tracking_server, main  # noqa: E402


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return make_dataset(tmp_path_factory.mktemp("ourdataset"), n_per_class=24)


# ---------- metrics and selection ----------

def test_compute_metrics_known_confusion():
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    proba = np.array([0.9, 0.8, 0.4, 0.6, 0.1, 0.2, 0.7, 0.3])
    metrics = compute_metrics(y_true, proba)
    assert metrics["confusion"] == [[3, 1], [1, 3]]
    assert metrics["recall_pathological"] == pytest.approx(0.75)
    assert metrics["specificity"] == pytest.approx(0.75)
    assert metrics["precision_pathological"] == pytest.approx(0.75)
    assert metrics["balanced_accuracy"] == pytest.approx(0.75)
    assert metrics["roc_auc"] == pytest.approx(14 / 16)


def test_compute_metrics_single_class_has_no_auc_and_no_crash():
    metrics = compute_metrics(np.array([1, 1, 1]), np.array([0.9, 0.2, 0.7]))
    assert "roc_auc" not in metrics
    assert metrics["recall_pathological"] == pytest.approx(2 / 3)
    assert metrics["specificity"] == 0.0


def test_threshold_changes_recall():
    y_true = np.array([1, 1, 0, 0])
    proba = np.array([0.45, 0.8, 0.1, 0.2])
    assert compute_metrics(y_true, proba, 0.5)["recall_pathological"] == pytest.approx(0.5)
    assert compute_metrics(y_true, proba, 0.4)["recall_pathological"] == pytest.approx(1.0)


def test_aggregate_by_file_averages_windows():
    labels, probs = aggregate_by_file(np.array([0.2, 0.4, 0.9]), np.array([0, 0, 1]), np.array([0, 0, 1]))
    assert labels.tolist() == [0, 1]
    assert probs.tolist() == pytest.approx([0.3, 0.9])


def test_summarize_folds_means_and_sums_confusion():
    folds = [
        {"recall_pathological": 0.8, "confusion": [[5, 1], [1, 4]]},
        {"recall_pathological": 0.6, "confusion": [[4, 2], [2, 3]]},
    ]
    summary = summarize_folds(folds)
    assert summary["recall_pathological_mean"] == pytest.approx(0.7)
    assert summary["recall_pathological_std"] == pytest.approx(0.1)
    assert summary["confusion"] == [[9, 3], [3, 7]]


def test_select_best_ignores_degenerate_all_pathological_model():
    summaries = {
        "flags_everything": {"recall_pathological_mean": 1.0, "specificity_mean": 0.0, "balanced_accuracy_mean": 0.5},
        "useful": {"recall_pathological_mean": 0.8, "specificity_mean": 0.8, "balanced_accuracy_mean": 0.8},
    }
    best, reason = select_best(summaries, min_specificity=0.5)
    assert best == "useful"
    assert "specificity" in reason


def test_select_best_breaks_recall_ties_by_specificity():
    summaries = {
        "a": {"recall_pathological_mean": 0.9, "specificity_mean": 0.6, "balanced_accuracy_mean": 0.75},
        "b": {"recall_pathological_mean": 0.9, "specificity_mean": 0.7, "balanced_accuracy_mean": 0.8},
    }
    assert select_best(summaries)[0] == "b"


def test_select_best_falls_back_when_nothing_meets_specificity():
    summaries = {
        "a": {"recall_pathological_mean": 0.9, "specificity_mean": 0.1, "balanced_accuracy_mean": 0.5},
        "b": {"recall_pathological_mean": 0.6, "specificity_mean": 0.3, "balanced_accuracy_mean": 0.45},
    }
    best, reason = select_best(summaries, min_specificity=0.5)
    assert best == "a"
    assert "balanced accuracy" in reason
    with pytest.raises(ValueError):
        select_best({})


# ---------- folds ----------

def test_dir_folds_cover_every_file_once_and_never_leak(dataset):
    folds = load_folds(dataset, "dirs", 3)
    check_folds(folds)
    master = {s.identity for s in list_samples(dataset)}
    tested = [s.identity for fold in folds for s in fold.test]
    assert len(tested) == len(set(tested)) == len(master) == 48
    assert {s.identity for s in folds[0].train} | {s.identity for s in folds[0].test} == master


def test_generated_folds_are_stratified_and_reproducible(dataset):
    first = load_folds(dataset, "generate", 3, seed=7)
    second = load_folds(dataset, "generate", 3, seed=7)
    assert [[s.path.name for s in f.test] for f in first] == [[s.path.name for s in f.test] for f in second]
    check_folds(first)
    for fold in first:
        assert {s.label for s in fold.test} == {0, 1}
        assert abs(sum(s.label for s in fold.test) - len(fold.test) / 2) <= 1


def test_missing_folds_and_bad_source_raise(dataset, tmp_path):
    with pytest.raises(FileNotFoundError):
        load_folds(tmp_path, "dirs", 3)
    with pytest.raises(FileNotFoundError):
        load_folds(tmp_path, "generate", 3)
    with pytest.raises(ValueError):
        load_folds(dataset, "nonsense", 3)


def test_manifest_labels_are_used_when_fold_directories_are_missing(tmp_path):
    labels = tmp_path / "labels"
    labels.mkdir()
    for group, records in {
        "a-normal": ["a0001", "a0002"],
        "a-abnormal": ["a0003", "a0004"],
    }.items():
        (labels / f"training-{group}.txt").write_text("\n".join(records))
        for recording in records:
            audio = tmp_path / f"training-{group.split('-')[0]}" / f"{recording}.wav"
            audio.parent.mkdir(exist_ok=True)
            audio.touch()

    folds = load_folds(tmp_path, "dirs", n_folds=2)
    check_folds(folds)
    assert len({sample.identity for fold in folds for sample in fold.test}) == 4
    assert all({sample.label for sample in fold.test} == {0, 1} for fold in folds)


def test_check_folds_detects_train_test_leakage(dataset):
    fold = load_folds(dataset, "dirs", 3)[0]
    leaky = Fold(1, fold.train + [fold.test[0]], fold.test)
    with pytest.raises(ValueError, match="both train and test"):
        check_folds([leaky])


def test_check_folds_detects_file_tested_twice(dataset):
    folds = load_folds(dataset, "dirs", 3)
    duplicate = folds[0].test[0]
    train_without_it = [s for s in folds[1].train if s.identity != duplicate.identity]
    twice = [folds[0], Fold(2, train_without_it, folds[1].test + [duplicate])]
    with pytest.raises(ValueError, match="test file in folds"):
        check_folds(twice)


# ---------- feature table ----------

def test_feature_table_is_cached_and_reused(dataset, tmp_path, monkeypatch):
    samples = list_samples(dataset)[:6]
    calls = []
    original = datasets._extract
    monkeypatch.setattr(datasets, "_extract", lambda path, mw: calls.append(path) or original(path, mw))

    table = build_feature_table(samples, max_windows=2, cache_dir=tmp_path, n_jobs=1)
    assert len(calls) == 6 and len(table) == 6
    assert (tmp_path / f"features_{features.config_fingerprint(2)}.joblib").exists()

    calls.clear()
    again = build_feature_table(samples, max_windows=2, cache_dir=tmp_path, n_jobs=1)
    assert calls == [] and set(again) == set(table)

    build_feature_table(samples, max_windows=3, cache_dir=tmp_path, n_jobs=1)
    assert len(calls) == 6  # a different setting must not reuse the old cache


def test_undecodable_file_is_skipped_not_fatal(dataset, tmp_path):
    good = list_samples(dataset)[0]
    bad_path = tmp_path / "normal" / "broken.wav"
    bad_path.parent.mkdir()
    bad_path.write_bytes(b"not audio at all")
    samples = [good, Sample(bad_path, 0)]

    table = build_feature_table(samples, max_windows=2, n_jobs=1)
    assert good.key in table and samples[1].key not in table
    x, y, ids = to_window_arrays(samples, table)
    assert set(ids) == {0}
    assert x.shape[1] == len(features.FEATURE_NAMES)
    with pytest.raises(ValueError):
        to_window_arrays([samples[1]], table)


def test_onnx_export_declares_the_shared_feature_count(tmp_path, monkeypatch):
    from training import export_onnx

    model_path = tmp_path / "model.joblib"
    model_path.touch()
    monkeypatch.setattr(joblib, "load", lambda _: object())

    class Converted:
        def SerializeToString(self):
            return b"onnx"

    def convert(model, initial_types):
        assert initial_types[0][1].shape == [None, len(features.FEATURE_NAMES)]
        return Converted()

    monkeypatch.setattr(export_onnx, "convert_sklearn", convert)
    output = export_onnx.export(model_path, tmp_path / "model.onnx")

    assert output.read_bytes() == b"onnx"


# ---------- command line ----------

def test_check_tracking_server_fast_failure_and_file_uri():
    check_tracking_server("file:///tmp/anything")  # no network check for file stores
    with pytest.raises(SystemExit, match="Cannot reach the MLflow server"):
        check_tracking_server("http://127.0.0.1:9")


def test_end_to_end_benchmark_logs_to_mlflow_and_exports_model(dataset, tmp_path, capsys):
    broken = dataset / "train_kfold1" / "normal" / "undecodable.wav"
    broken.write_bytes(b"not audio")
    tracking_uri = (tmp_path / "mlruns").as_uri()
    output_dir = tmp_path / "models"
    code = main([
        "--data-dir", str(dataset), "--fold-source", "dirs", "--tracking-uri", tracking_uri,
        "--output-dir", str(output_dir), "--cache-dir", str(tmp_path / "cache"),
        "--max-windows", "3", "--n-jobs", "1", "--register-name", "cardio-test-model",
    ])
    assert code == 0
    assert "<- selected" in capsys.readouterr().out

    client = MlflowClient(tracking_uri)
    experiment = client.get_experiment_by_name("cardio-benchmark")
    runs = client.search_runs([experiment.experiment_id])
    names = sorted(run.info.run_name for run in runs)
    assert len(runs) == 6
    assert "decision_tree" in names and "svm_rbf" in names
    assert any(name.startswith("final-") for name in names)

    cv_run = next(r for r in runs if r.info.run_name == "svm_rbf")
    assert 0.0 <= cv_run.data.metrics["recall_pathological_mean"] <= 1.0
    assert "recall_pathological_std" in cv_run.data.metrics
    assert cv_run.data.params["window_seconds"] == str(features.WINDOW_SECONDS)
    assert "confusion_matrix.json" in [a.path for a in client.list_artifacts(cv_run.info.run_id)]
    assert client.get_registered_model("cardio-test-model") is not None

    metadata = json.loads((output_dir / "best_model.json").read_text())
    assert metadata["feature_names"] == features.FEATURE_NAMES
    assert metadata["selection_metric"] == "recall_pathological"
    assert metadata["n_files"] == 48

    model = joblib.load(output_dir / "best_model.joblib")
    windows = features.features_from_source(next((dataset / "abnormal").glob("*.wav")), max_windows=2)
    assert model.predict_proba(windows).shape == (len(windows), 2)


def test_benchmark_can_run_a_single_model_with_generated_folds(dataset, tmp_path):
    code = main([
        "--data-dir", str(dataset), "--fold-source", "generate", "--models", "decision_tree",
        "--tracking-uri", (tmp_path / "mlruns").as_uri(), "--output-dir", str(tmp_path / "models"),
        "--max-windows", "2", "--n-jobs", "1",
    ])
    assert code == 0 and (tmp_path / "models" / "best_model.joblib").exists()
