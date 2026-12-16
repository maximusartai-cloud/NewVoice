"""Vocal tract: Klatt-style cascade formant resonators + nasal antiresonance.

The glottal pulse is filtered by a cascade of 2-pole resonators, one per
formant. Because the tract shape moves continuously between phones, resonator
coefficients are recomputed every 5 ms frame and filter state is carried
across frames, which gives smooth coarticulated formant glides.

A parallel branch filters aspiration/frication noise through its own
resonator, and nasal phones get an antiresonance (zero pair) representing the
side branch of the nasal cavity.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter


def pole_coeffs(freq: float, bw: float, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """2-pole resonator (Klatt). Peak gain normalized at freq."""
    r = float(np.exp(-np.pi * bw / sr))
    theta = 2.0 * np.pi * freq / sr
    b = 2.0 * r * np.cos(theta)
    c = -r * r
    a = 1.0 - b - c
    return np.array([a]), np.array([1.0, -b, -c])


def zero_coeffs(freq: float, bw: float, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """2-zero antiresonator (nasal side branch)."""
    r = float(np.exp(-np.pi * bw / sr))
    theta = 2.0 * np.pi * freq / sr
    b = 2.0 * r * np.cos(theta)
    c = -r * r
    return np.array([1.0, -b, -c]), np.array([1.0])


class VocalTract:
    """Cascade of formant resonators with time-varying coefficients."""

    def __init__(self, sample_rate: int, n_formants: int = 5):
        self.sr = sample_rate
        self.n = n_formants
        self.zi = [np.zeros(2) for _ in range(n_formants)]

    def reset(self):
        self.zi = [np.zeros(2) for _ in range(self.n)]

    def process(self, chunk: np.ndarray, formants: np.ndarray, bandwidths: np.ndarray) -> np.ndarray:
        """formants/bandwidths: arrays of length n for this frame."""
        x = chunk.astype(np.float64)
        for i in range(self.n):
            b, a = pole_coeffs(float(formants[i]), float(bandwidths[i]), self.sr)
            x, self.zi[i] = lfilter(b, a, x, zi=self.zi[i])
        return x


class NasalZero:
    """Antiresonance applied when a nasal is active."""

    def __init__(self, sample_rate: int):
        self.sr = sample_rate
        self.zi = np.zeros(2)

    def reset(self):
        self.zi = np.zeros(2)

    def process(self, x: np.ndarray, freq: float, bw: float) -> np.ndarray:
        b, a = zero_coeffs(freq, bw, self.sr)
        y, self.zi = lfilter(b, a, x, zi=self.zi)
        return y


class NoisePath:
    """Parallel branch for aspiration/frication noise."""

    def __init__(self, sample_rate: int):
        self.sr = sample_rate
        self.zi = np.zeros(2)

    def reset(self):
        self.zi = np.zeros(2)

    def process(self, noise: np.ndarray, freq: float, bw: float) -> np.ndarray:
        b, a = pole_coeffs(freq, bw, self.sr)
        y, self.zi = lfilter(b, a, noise, zi=self.zi)
        return y


def spectral_tilt(x: np.ndarray, brightness: float, sr: int) -> np.ndarray:
    """One-pole lowpass on the source; brightness 0 = dark, 1 = bright.

    Corner frequency sweeps ~400 Hz .. 12 kHz.
    """
    fc = 400.0 * (30.0 ** np.clip(brightness, 0.0, 1.0))
    a = float(np.exp(-2.0 * np.pi * fc / sr))
    return lfilter([1.0 - a], [1.0, -a], x)
