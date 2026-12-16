"""Acoustic analysis helpers used by the test suite."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_toeplitz


def lpc_envelope(x: np.ndarray, sr: int, fmax: float = 5500.0) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed LPC spectral envelope, freqs > 150 Hz."""
    seg = x[len(x) // 4: 3 * len(x) // 4].copy()
    seg = seg * np.hanning(len(seg))
    seg = np.append(seg[0], seg[1:] - 0.97 * seg[:-1])
    order = 2 + int(sr / 1000)
    r = np.correlate(seg, seg, "full")[len(seg) - 1: len(seg) + order + 1]
    a = solve_toeplitz(r[:order], r[1: order + 1])
    A = np.concatenate([[1.0], -a])
    n = 8192
    H = 1.0 / np.abs(np.fft.rfft(A, 2 * n))
    freqs = np.fft.rfftfreq(2 * n, 1 / sr)
    m = (freqs > 150.0) & (freqs < fmax)
    Hs = np.convolve(H[m], np.ones(11) / 11, "same")
    return freqs[m], Hs


def lpc_poles(x: np.ndarray, sr: int, fmax: float = 5500.0) -> list[float]:
    """Formant estimation from LPC pole angles (amplitude-independent)."""
    seg = x[len(x) // 4: 3 * len(x) // 4].copy()
    if len(seg) < 256:
        return []
    seg = seg * np.hanning(len(seg))
    seg = np.append(seg[0], seg[1:] - 0.97 * seg[:-1])
    order = 2 + int(sr / 1000)
    r = np.correlate(seg, seg, "full")[len(seg) - 1: len(seg) + order + 1]
    try:
        a = solve_toeplitz(r[:order], r[1: order + 1])
    except np.linalg.LinAlgError:
        return []
    A = np.concatenate([[1.0], -a])
    freqs = []
    for z in np.roots(A):
        if np.isreal(z):
            continue
        mag = abs(z)
        if 0.55 < mag < 0.9995:
            f = abs(np.angle(z)) * sr / (2 * np.pi)
            if 150.0 < f < fmax:
                freqs.append(f)
    return sorted(freqs)


def lpc_formants(x: np.ndarray, sr: int, k: int = 4, fmax: float = 5500.0) -> list[float]:
    """All distinct resonance peaks of the LPC envelope (frequency sorted)."""
    freqs, Hs = lpc_envelope(x, sr, fmax)
    cand = [i for i in range(2, len(Hs) - 2) if Hs[i] > Hs[i - 1] and Hs[i] >= Hs[i + 1]]
    return sorted(freqs[i] for i in cand)


def resonance_near(x: np.ndarray, sr: int, target: float, tol_hz: float = 350.0) -> tuple[bool, float]:
    """True if a distinct local resonance exists within tol of target.

    Distinct = the peak is >= 2.5x the lowest valley between it and any
    stronger peak, i.e. a real separate resonance, not a ripple.
    Returns (found, measured_freq).
    """
    freqs, Hs = lpc_envelope(x, sr)
    lo = np.searchsorted(freqs, target - tol_hz)
    hi = np.searchsorted(freqs, target + tol_hz)
    if hi - lo < 8:
        return False, 0.0
    seg = Hs[lo:hi]
    j = int(np.argmax(seg))
    fpk = freqs[lo + j]
    hpk = seg[j]
    other = np.delete(Hs, slice(lo, hi))
    stronger = other[other > hpk]
    if len(stronger):
        ref_i = int(np.argmax(other))
        a1, a2 = sorted((lo + j, ref_i))
        valley = float(np.min(Hs[a1:a2 + 1]))
        if hpk < 2.5 * max(valley, 1e-9):
            return False, fpk
    return True, fpk


def median_f0(x: np.ndarray, sr: int, fmin: float = 70.0, fmax: float = 400.0) -> float:
    """Median f0 over autocorrelation of overlapping frames."""
    frame = int(0.04 * sr)
    hop = int(0.02 * sr)
    lag_min = int(sr / fmax)
    lag_max = int(sr / fmin)
    f0s = []
    for start in range(len(x) // 4, 3 * len(x) // 4 - frame, hop):
        seg = x[start: start + frame]
        if np.sqrt(np.mean(seg ** 2)) < 0.02:
            continue
        seg = seg - np.mean(seg)
        ac = np.correlate(seg, seg, "full")[frame - 1:]
        if ac[0] <= 0:
            continue
        ac /= ac[0]
        window = ac[lag_min:lag_max]
        lag = lag_min + int(np.argmax(window))
        if window.max() > 0.35:
            f0s.append(sr / lag)
    return float(np.median(f0s)) if f0s else 0.0


def spectral_centroid(x: np.ndarray, sr: int) -> float:
    seg = x[len(x) // 4: 3 * len(x) // 4]
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    freqs = np.fft.rfftfreq(len(seg))
    return float(np.sum(freqs * X) / (np.sum(X) + 1e-12) * sr)


def low_energy_gaps(x: np.ndarray, sr: int, win_s: float = 0.04) -> int:
    """Count distinct low-energy regions (pauses / stop closures)."""
    win = int(win_s * sr)
    n = len(x) // win
    rms = np.array([np.sqrt(np.mean(x[i * win:(i + 1) * win] ** 2)) for i in range(n)])
    silent = rms < 0.02
    gaps = 0
    prev = False
    for s in silent:
        if s and not prev:
            gaps += 1
        prev = s
    return gaps
