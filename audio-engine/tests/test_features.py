import io
import wave

import numpy as np
import pytest

from app import features
from app.features import (
    FEATURE_NAMES,
    SAMPLE_RATE,
    WINDOW_SAMPLES,
    AudioDecodeError,
    config_fingerprint,
    extract_vector,
    features_from_source,
    load_audio,
    mel_spectrogram,
    normalize_signal,
    segment_signal,
)


def wav_bytes(seconds: float, sample_rate: int = 4000, freq: float = 50.0, amplitude: float = 0.5) -> bytes:
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    samples = (amplitude * 32767 * np.sin(2 * np.pi * freq * t)).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(samples.tobytes())
    return buffer.getvalue()


def test_feature_names_are_unique_and_match_vector_length():
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)
    window = np.random.default_rng(0).standard_normal(WINDOW_SAMPLES).astype(np.float32)
    assert extract_vector(window).shape == (len(FEATURE_NAMES),)


def test_load_audio_resamples_to_2000hz_and_normalizes():
    signal = load_audio(wav_bytes(seconds=3, sample_rate=4000))
    assert signal.dtype == np.float32
    assert abs(len(signal) - 3 * SAMPLE_RATE) <= 2
    assert abs(float(np.max(np.abs(signal))) - 1.0) < 1e-3
    assert abs(float(signal.mean())) < 1e-2


def test_load_audio_rejects_garbage():
    with pytest.raises(AudioDecodeError):
        load_audio(b"this is not audio")


def test_normalize_signal_handles_silence_and_empty():
    assert np.all(normalize_signal(np.zeros(100, dtype=np.float32)) == 0)
    assert normalize_signal(np.array([], dtype=np.float32)).size == 0


def test_short_signal_is_padded_into_one_window():
    windows = segment_signal(np.ones(SAMPLE_RATE, dtype=np.float32))
    assert len(windows) == 1
    assert len(windows[0]) == WINDOW_SAMPLES
    assert windows[0][-1] == 0


@pytest.mark.parametrize(
    "seconds, expected",
    [(5, 1), (12, 2), (12.4, 2), (12.5, 3), (13, 3), (60, 12)],
)
def test_segment_count_rules(seconds, expected):
    signal = np.ones(int(seconds * SAMPLE_RATE), dtype=np.float32)
    windows = segment_signal(signal)
    assert len(windows) == expected
    assert all(len(window) == WINDOW_SAMPLES for window in windows)


def test_max_windows_keeps_an_even_deterministic_spread():
    signal = np.concatenate([np.full(WINDOW_SAMPLES, i, dtype=np.float32) for i in range(10)])
    windows = segment_signal(signal, max_windows=4)
    assert [int(window[0]) for window in windows] == [0, 3, 6, 9]
    assert len(segment_signal(signal, max_windows=1)) == 1
    assert len(segment_signal(signal, max_windows=50)) == 10


def test_segment_validation_errors():
    with pytest.raises(ValueError):
        segment_signal(np.array([], dtype=np.float32))
    with pytest.raises(ValueError):
        segment_signal(np.ones(10, dtype=np.float32), max_windows=0)


def test_silent_window_gives_finite_features():
    vector = extract_vector(np.zeros(WINDOW_SAMPLES, dtype=np.float32))
    assert np.isfinite(vector).all()


def test_mel_spectrogram_shape():
    mel = mel_spectrogram(np.random.default_rng(1).standard_normal(WINDOW_SAMPLES).astype(np.float32))
    assert mel.shape[0] == features.N_MELS
    assert mel.shape[1] == 1 + WINDOW_SAMPLES // features.HOP_LENGTH
    assert np.isfinite(mel).all()


def test_features_from_source_end_to_end_from_bytes():
    matrix = features_from_source(wav_bytes(seconds=12, sample_rate=2000), max_windows=2)
    assert matrix.shape == (2, len(FEATURE_NAMES))
    assert np.isfinite(matrix).all()


def test_features_differ_between_low_and_high_frequency_tones():
    low = features_from_source(wav_bytes(seconds=5, sample_rate=2000, freq=40))[0]
    high = features_from_source(wav_bytes(seconds=5, sample_rate=2000, freq=400))[0]
    centroid = FEATURE_NAMES.index("centroid_mean")
    assert high[centroid] > low[centroid]


def test_fingerprint_changes_with_settings():
    assert config_fingerprint(6) == config_fingerprint(6)
    assert config_fingerprint(6) != config_fingerprint(None)
