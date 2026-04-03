"""Envelope and event-detection helpers for heart-sound style waveforms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal


@dataclass(frozen=True)
class PeakPairSummary:
    """Summary of paired transient peaks in an energy envelope."""

    s1_peaks: np.ndarray
    s2_peaks: np.ndarray
    quality_score: float


def downsample_signal(audio: np.ndarray, fs: int, target_fs: int = 4000) -> tuple[int, np.ndarray]:
    """Downsample a 1D signal to a target rate using integer decimation."""
    if fs <= target_fs:
        return fs, np.asarray(audio)

    step = max(1, int(fs / target_fs))
    return int(fs / step), np.asarray(audio)[::step]


def bandpass_filter(audio: np.ndarray, fs: int, low_hz: float = 10.0, high_hz: float = 800.0, order: int = 4) -> np.ndarray:
    """Apply a zero-phase Butterworth band-pass filter."""
    nyquist = 0.5 * fs
    low = low_hz / nyquist
    high = high_hz / nyquist
    b, a = signal.butter(order, [low, high], btype="band")
    return signal.filtfilt(b, a, audio)


def shannon_energy_envelope(
    audio: np.ndarray,
    fs: int,
    target_fs: int = 4000,
    low_hz: float = 10.0,
    high_hz: float = 800.0,
    smoothing_hz: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute a normalized Shannon-energy envelope for a waveform."""
    env_fs, decimated = downsample_signal(audio, fs, target_fs=target_fs)
    filtered = bandpass_filter(decimated, env_fs, low_hz=low_hz, high_hz=high_hz)

    peak = np.max(np.abs(filtered))
    if peak <= 1e-12:
        envelope = np.zeros_like(filtered)
    else:
        normalized = filtered / peak
        power = np.clip(normalized**2, 1e-12, None)
        envelope = -(power * np.log(power))

    cutoff = smoothing_hz / (0.5 * env_fs)
    b, a = signal.butter(2, cutoff, btype="low")
    smoothed = signal.filtfilt(b, a, envelope)

    lower, upper = np.percentile(smoothed, [1, 99])
    clipped = np.clip(smoothed, lower, upper)
    if np.isclose(upper, lower):
        normalized_envelope = np.zeros_like(clipped)
    else:
        normalized_envelope = (clipped - lower) / (upper - lower)

    time_axis = np.arange(len(normalized_envelope)) / env_fs
    return normalized_envelope, time_axis, env_fs


def detect_energy_peaks(envelope: np.ndarray, fs: int, min_distance_s: float = 0.25, threshold_ratio: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """Detect candidate peaks and minima in a normalized envelope."""
    maximum = float(np.max(envelope)) if envelope.size else 0.0
    height = threshold_ratio * maximum
    peaks, _ = signal.find_peaks(envelope, height=height, distance=max(1, int(min_distance_s * fs)))

    inverted = -envelope
    minima, _ = signal.find_peaks(inverted, height=-0.01)
    return peaks, minima


def pair_heart_sound_peaks(peaks: np.ndarray, fs: int, min_gap_s: float = 0.2, max_gap_s: float = 0.4) -> PeakPairSummary:
    """Pair consecutive peaks into short-gap transient events and score consistency."""
    s1: list[int] = []
    s2: list[int] = []
    gaps: list[int] = []

    min_gap = min_gap_s * fs
    max_gap = max_gap_s * fs

    for left, right in zip(peaks[:-1], peaks[1:]):
        interval = right - left
        if min_gap <= interval <= max_gap and left not in s2:
            s1.append(int(left))
            s2.append(int(right))
            gaps.append(int(interval))

    if not gaps:
        return PeakPairSummary(np.asarray([], dtype=int), np.asarray([], dtype=int), 0.0)

    median_gap = float(np.median(gaps))
    spread = float(np.std(np.abs(np.asarray(gaps) - median_gap)))
    if spread < 0.015 * median_gap:
        return PeakPairSummary(np.asarray(s1, dtype=int), np.asarray(s2, dtype=int), 1.0)

    keep_left: list[int] = []
    keep_right: list[int] = []
    rejected = 0
    for left, right, gap in zip(s1, s2, gaps):
        if abs(gap - median_gap) <= 3 * spread:
            keep_left.append(left)
            keep_right.append(right)
        else:
            rejected += 1

    quality = 1.0 - (rejected / len(gaps))
    return PeakPairSummary(np.asarray(keep_left, dtype=int), np.asarray(keep_right, dtype=int), quality)
