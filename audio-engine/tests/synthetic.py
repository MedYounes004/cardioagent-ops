"""Synthetic heart-sound recordings used to test the training pipeline.

NOT real data: results on it say nothing about clinical performance, they only prove
that loading, folds, features, metrics and MLflow logging work end to end.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
from sklearn.model_selection import KFold


def synth_recording(rng: np.random.Generator, abnormal: bool, seconds: float, sample_rate: int) -> np.ndarray:
    n = int(seconds * sample_rate)
    t = np.arange(n) / sample_rate
    signal = 0.03 * rng.standard_normal(n)
    period = 60.0 / rng.uniform(60, 90)
    systole_mask = np.zeros(n)

    beat_start = 0.1
    while beat_start + 0.5 < seconds:
        for offset, freq, length in ((0.0, rng.uniform(45, 60), 0.09), (0.32, rng.uniform(70, 90), 0.07)):
            start = int((beat_start + offset) * sample_rate)
            size = int(length * sample_rate)
            burst_t = np.arange(size) / sample_rate
            signal[start : start + size] += np.hanning(size) * np.sin(2 * np.pi * freq * burst_t)[: n - start]
        mid_start, mid_end = int((beat_start + 0.09) * sample_rate), int((beat_start + 0.32) * sample_rate)
        systole_mask[mid_start:mid_end] = 1.0
        beat_start += period

    if abnormal:  # systolic murmur: band-limited noise between S1 and S2
        spectrum = np.fft.rfft(rng.standard_normal(n))
        freqs = np.fft.rfftfreq(n, d=1 / sample_rate)
        spectrum[(freqs < 100) | (freqs > 300)] = 0
        murmur = np.fft.irfft(spectrum, n)
        signal += 0.35 * murmur / (np.max(np.abs(murmur)) + 1e-9) * systole_mask
    return signal.astype(np.float32)


def make_dataset(root: Path, n_per_class: int = 24, seed: int = 0, n_folds: int = 3, fold_dirs: bool = True) -> Path:
    """Create root/normal, root/abnormal and (optionally) train_kfoldK/test_kfoldK copies."""
    rng = np.random.default_rng(seed)
    for class_name in ("normal", "abnormal"):
        (root / class_name).mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            seconds = 40.0 if i == 0 else float(rng.uniform(4, 14))
            sample_rate = int(rng.choice([2000, 4000]))
            audio = synth_recording(rng, class_name == "abnormal", seconds, sample_rate)
            sf.write(root / class_name / f"{class_name[0]}{i:03d}.wav", audio, sample_rate, subtype="PCM_16")

    if fold_dirs:
        splitter = KFold(n_splits=n_folds, shuffle=True, random_state=10)
        for class_name in ("normal", "abnormal"):
            files = sorted((root / class_name).glob("*.wav"))
            for k, (train_idx, test_idx) in enumerate(splitter.split(files), start=1):
                for prefix, indices in (("train", train_idx), ("test", test_idx)):
                    target = root / f"{prefix}_kfold{k}" / class_name
                    target.mkdir(parents=True, exist_ok=True)
                    for i in indices:
                        shutil.copy(files[i], target / files[i].name)
    return root
