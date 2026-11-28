"""Shared audio features: the single source of truth for training AND serving.

The training pipeline and the audio-engine both import this module, so a model is
always trained and served on identical preprocessing (no train/serve skew).

Pipeline for one recording:
    load (mono, 2000 Hz) -> remove DC + peak-normalize -> split into fixed 5 s windows
    -> one feature vector per window (MFCC / ZCR / RMS / spectral statistics).
A recording-level prediction is the mean of its window-level probabilities.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import BinaryIO

import librosa
import numpy as np

# Bump when the feature algorithm changes without any constant below changing,
# so cached feature files are invalidated.
FEATURE_VERSION = 1

SAMPLE_RATE = 2000
WINDOW_SECONDS = 5
WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_SECONDS
N_FFT = 256
HOP_LENGTH = 64
N_MELS = 64
N_MFCC = 13
FMIN = 20
FMAX = 1000

_STATS = ("mean", "std")
FEATURE_NAMES: list[str] = [f"mfcc{i + 1}_{stat}" for i in range(N_MFCC) for stat in _STATS] + [
    f"{name}_{stat}" for name in ("zcr", "rms", "centroid", "rolloff") for stat in _STATS
]


class AudioDecodeError(ValueError):
    """The input could not be decoded as audio."""


def config_fingerprint(max_windows: int | None = None) -> str:
    """Short hash of every setting that changes the features (used to name caches)."""
    payload = {
        "version": FEATURE_VERSION,
        "sample_rate": SAMPLE_RATE,
        "window_seconds": WINDOW_SECONDS,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
        "n_mels": N_MELS,
        "n_mfcc": N_MFCC,
        "fmin": FMIN,
        "fmax": FMAX,
        "names": FEATURE_NAMES,
        "max_windows": max_windows,
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:10]


def normalize_signal(signal: np.ndarray) -> np.ndarray:
    """Remove the DC offset and scale to a peak of 1 (silence stays silent)."""
    if signal.size == 0:
        return signal.astype(np.float32)
    centered = signal - signal.mean()
    peak = float(np.max(np.abs(centered)))
    if peak > 1e-8:
        centered = centered / peak
    return centered.astype(np.float32)


def load_audio(source: str | Path | bytes | bytearray | BinaryIO) -> np.ndarray:
    """Load a recording as mono float32 at SAMPLE_RATE, DC-free and peak-normalized."""
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    try:
        signal, _ = librosa.load(source, sr=SAMPLE_RATE, mono=True)
    except Exception as exc:  # librosa/soundfile raise several unrelated types
        raise AudioDecodeError(f"could not decode audio: {exc}") from exc
    return normalize_signal(signal)


def segment_signal(signal: np.ndarray, max_windows: int | None = None) -> list[np.ndarray]:
    """Split a signal into non-overlapping WINDOW_SAMPLES windows.

    - shorter than one window: zero-padded into a single window;
    - a trailing remainder of at least half a window is zero-padded and kept,
      a shorter remainder is dropped;
    - if max_windows is set and there are more windows, an evenly spaced subset is
      kept (deterministic) so very long recordings do not dominate training.
    """
    if max_windows is not None and max_windows < 1:
        raise ValueError("max_windows must be at least 1")
    length = len(signal)
    if length == 0:
        raise ValueError("empty audio")
    if length < WINDOW_SAMPLES:
        return [np.pad(signal, (0, WINDOW_SAMPLES - length))]

    full = length // WINDOW_SAMPLES
    windows = [signal[i * WINDOW_SAMPLES : (i + 1) * WINDOW_SAMPLES] for i in range(full)]
    remainder = length - full * WINDOW_SAMPLES
    if remainder >= WINDOW_SAMPLES // 2:
        windows.append(np.pad(signal[full * WINDOW_SAMPLES :], (0, WINDOW_SAMPLES - remainder)))

    if max_windows is not None and len(windows) > max_windows:
        picks = np.linspace(0, len(windows) - 1, max_windows).round().astype(int)
        windows = [windows[i] for i in picks]
    return windows


def _mean_std(matrix: np.ndarray) -> list[float]:
    return [float(matrix.mean()), float(matrix.std())]


def extract_vector(window: np.ndarray) -> np.ndarray:
    """Fixed-length feature vector (len(FEATURE_NAMES)) for one window."""
    mfcc = librosa.feature.mfcc(
        y=window, sr=SAMPLE_RATE, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH,
        n_mels=N_MELS, fmin=FMIN, fmax=FMAX,
    )
    zcr = librosa.feature.zero_crossing_rate(window, frame_length=N_FFT, hop_length=HOP_LENGTH)
    rms = librosa.feature.rms(y=window, frame_length=N_FFT, hop_length=HOP_LENGTH)
    centroid = librosa.feature.spectral_centroid(y=window, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH)
    rolloff = librosa.feature.spectral_rolloff(y=window, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH)

    values: list[float] = []
    for row in mfcc:
        values += _mean_std(row)
    for matrix in (zcr, rms, centroid, rolloff):
        values += _mean_std(matrix)
    return np.nan_to_num(np.asarray(values, dtype=np.float32))


def mel_spectrogram(window: np.ndarray) -> np.ndarray:
    """Log-Mel spectrogram (N_MELS, frames) in dB, the 2D input for the CNN models."""
    mel = librosa.feature.melspectrogram(
        y=window, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH,
        n_mels=N_MELS, fmin=FMIN, fmax=FMAX,
    )
    return np.nan_to_num(librosa.power_to_db(mel, ref=np.max)).astype(np.float32)


def features_from_source(
    source: str | Path | bytes | bytearray | BinaryIO, max_windows: int | None = None
) -> np.ndarray:
    """Recording -> (n_windows, len(FEATURE_NAMES)). The one entry point for train and serve."""
    windows = segment_signal(load_audio(source), max_windows=max_windows)
    return np.stack([extract_vector(window) for window in windows])
