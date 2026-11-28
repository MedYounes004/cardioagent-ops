"""Dataset discovery, cross-validation folds and cached feature extraction."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold

from app.features import AudioDecodeError, config_fingerprint, features_from_source

LOGGER = logging.getLogger("training.datasets")

LABELS = {"normal": 0, "abnormal": 1}
LABEL_NAMES = {value: key for key, value in LABELS.items()}


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int

    @property
    def key(self) -> str:
        """Stable cache key: shared by the master copy and its fold copies."""
        return f"{LABEL_NAMES[self.label]}/{self.path.name}:{self.path.stat().st_size}"

    @property
    def identity(self) -> tuple[int, str]:
        return (self.label, self.path.name)


@dataclass(frozen=True)
class Fold:
    index: int
    train: list[Sample]
    test: list[Sample]


def _manifest_samples(directory: Path) -> list[Sample]:
    samples: list[Sample] = []
    manifest_dir = directory / "labels"
    if not manifest_dir.is_dir():
        manifest_dir = Path(__file__).resolve().parents[2] / "data" / "labels"
    manifests = sorted(manifest_dir.glob("training-*-*.txt"))
    if not manifests:
        return []

    audio_by_name = {path.stem: path for path in directory.rglob("*.wav")}
    for manifest in manifests:
        class_name = manifest.stem.rsplit("-", 1)[-1]
        if class_name not in LABELS:
            continue
        label = LABELS[class_name]
        for recording in manifest.read_text().splitlines():
            recording = recording.strip()
            path = audio_by_name.get(recording)
            if recording and path is not None:
                samples.append(Sample(path, label))
    return sorted(samples, key=lambda sample: (sample.label, sample.path.name))


def list_samples(directory: Path) -> list[Sample]:
    """List class-folder samples, or resolve the checked-in label manifests."""
    samples: list[Sample] = []
    for class_name, label in LABELS.items():
        class_dir = directory / class_name
        if class_dir.is_dir():
            samples += [Sample(path, label) for path in sorted(class_dir.glob("*.wav"))]
    return samples or _manifest_samples(directory)


def load_folds(data_dir: Path, source: str = "dirs", n_folds: int = 3, seed: int = 42) -> list[Fold]:
    """Build the cross-validation folds.

    source="dirs":     read existing <data_dir>/train_kfoldK and test_kfoldK folders.
    source="generate": stratified, seeded split of <data_dir>/normal and /abnormal
                       (reproducible on any machine, no folder copies needed).
    """
    if source == "dirs":
        folds = []
        missing_folds = False
        for k in range(1, n_folds + 1):
            train = list_samples(data_dir / f"train_kfold{k}")
            test = list_samples(data_dir / f"test_kfold{k}")
            if not train or not test:
                missing_folds = True
                break
            folds.append(Fold(k, train, test))
        if not missing_folds:
            return folds

        manifest_samples = _manifest_samples(data_dir)
        if manifest_samples:
            labels = np.array([sample.label for sample in manifest_samples])
            splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
            return [
                Fold(k, [manifest_samples[i] for i in train_idx], [manifest_samples[i] for i in test_idx])
                for k, (train_idx, test_idx) in enumerate(
                    splitter.split(np.zeros(len(manifest_samples)), labels), start=1
                )
            ]
        raise FileNotFoundError(
            f"fold {len(folds) + 1} is empty or missing: expected .wav files in "
            f"{data_dir}/train_kfold{len(folds) + 1}/ and test_kfold{len(folds) + 1}/ "
            "(normal/ and abnormal/)"
        )

    if source == "generate":
        master = sorted(list_samples(data_dir), key=lambda s: (s.label, s.path.name))
        if not master:
            raise FileNotFoundError(f"no .wav files found in {data_dir}/normal and {data_dir}/abnormal")
        labels = np.array([sample.label for sample in master])
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        return [
            Fold(k, [master[i] for i in train_idx], [master[i] for i in test_idx])
            for k, (train_idx, test_idx) in enumerate(splitter.split(np.zeros(len(master)), labels), start=1)
        ]

    raise ValueError(f"unknown fold source: {source!r}")


def check_folds(folds: list[Fold]) -> None:
    """Fail loudly on leakage: a file in both train and test, or in two test folds."""
    seen_in_test: dict[tuple[int, str], int] = {}
    for fold in folds:
        overlap = {s.identity for s in fold.train} & {s.identity for s in fold.test}
        if overlap:
            raise ValueError(f"fold {fold.index}: {len(overlap)} file(s) appear in both train and test, e.g. {sorted(overlap)[:3]}")
        for sample in fold.test:
            if sample.identity in seen_in_test:
                raise ValueError(
                    f"{sample.path.name} is a test file in folds {seen_in_test[sample.identity]} and {fold.index}"
                )
            seen_in_test[sample.identity] = fold.index


def unique_samples(folds: list[Fold]) -> list[Sample]:
    unique: dict[tuple[int, str], Sample] = {}
    for fold in folds:
        for sample in fold.train + fold.test:
            unique.setdefault(sample.identity, sample)
    return list(unique.values())


def _extract(path: Path, max_windows: int | None) -> np.ndarray | None:
    try:
        return features_from_source(path, max_windows=max_windows)
    except (AudioDecodeError, ValueError) as exc:
        LOGGER.warning("skipping %s: %s", path.name, exc)
        return None


def build_feature_table(
    samples: list[Sample], max_windows: int | None, cache_dir: Path | None = None, n_jobs: int = -1
) -> dict[str, np.ndarray]:
    """Extract features once per file (in parallel) and cache them on disk.

    The cache file name contains a fingerprint of every feature setting, so changing
    the features automatically starts a fresh cache.
    """
    cache_path = cache_dir / f"features_{config_fingerprint(max_windows)}.joblib" if cache_dir else None
    table: dict[str, np.ndarray] = joblib.load(cache_path) if cache_path and cache_path.exists() else {}

    missing = [s for s in {s.key: s for s in samples}.values() if s.key not in table]
    if missing:
        LOGGER.info("extracting features for %d file(s) (%d cached)", len(missing), len(table))
        results = joblib.Parallel(n_jobs=n_jobs)(joblib.delayed(_extract)(s.path, max_windows) for s in missing)
        for sample, result in zip(missing, results):
            if result is not None:
                table[sample.key] = result
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(table, cache_path)
    return table


def to_window_arrays(samples: list[Sample], table: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stack window features: X (n_windows, n_features), y (n_windows,), file_ids (n_windows,)."""
    rows, labels, file_ids = [], [], []
    for index, sample in enumerate(samples):
        windows = table.get(sample.key)
        if windows is None:
            continue
        rows.append(windows)
        labels += [sample.label] * len(windows)
        file_ids += [index] * len(windows)
    if not rows:
        raise ValueError("no usable audio files (all failed to decode?)")
    return np.vstack(rows), np.asarray(labels), np.asarray(file_ids)
