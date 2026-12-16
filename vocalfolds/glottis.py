"""Glottal source: LF (Liljencrants-Fant) vocal-fold model with organic irregularities.

The glottal flow derivative is what actually drives the vocal tract. The LF model
is the standard source model for natural-sounding synthesis. On top of the
deterministic pulse we add the four things that separate a human fold cycle
from a buzzer:

- jitter    : cycle-to-cycle random pitch perturbation
- shimmer   : cycle-to-cycle random amplitude perturbation
- vibrato   : slow (4-7 Hz) periodic pitch modulation
- drift     : very slow (< 0.5 Hz) wandering of pitch
- breath    : aspiration noise gated by glottal openness (pitch-synchronous)
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter


def smooth_noise(n: int, cutoff_hz: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Unit-variance one-pole lowpassed noise."""
    x = rng.standard_normal(n)
    a = float(np.exp(-2.0 * np.pi * cutoff_hz / sr))
    y = lfilter([1.0 - a], [1.0, -a], x)
    return y / (np.std(y) + 1e-12)


class GlottalSource:
    """Generates the glottal flow derivative (and breath noise) for a track."""

    def __init__(self, sample_rate: int):
        self.sr = sample_rate

    def generate(
        self,
        f0: np.ndarray,
        open_quotient: float,
        return_quotient: float,
        tp_ratio: float,
        jitter: float,
        shimmer: float,
        vibrato_hz: float,
        vibrato_depth: float,
        breath: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns (flow_derivative, breath_noise), both unit-scale.

        f0 is a per-sample pitch track in Hz. The LF parameters:
          tp_ratio     - Tp/Te, the ratio of the opening-peak instant to closure
          open_quotient- Te/T0, fraction of the period the folds are open
          return_quotient- (Tc-Te)/T0, the final-closure time constant
        """
        n = len(f0)
        t = np.arange(n, dtype=np.float64) / self.sr

        drift = smooth_noise(n, 0.3, self.sr, rng)
        jitter_n = smooth_noise(n, 30.0, self.sr, rng)
        shimmer_n = smooth_noise(n, 25.0, self.sr, rng)
        vib_slow = smooth_noise(n, 0.2, self.sr, rng)

        f0t = f0 * (
            1.0
            + 0.02 * drift
            + jitter * jitter_n
            + vibrato_depth * np.sin(2.0 * np.pi * vibrato_hz * t + 6.0 * vib_slow)
        )
        f0t = np.maximum(f0t, 20.0)

        phase = np.cumsum(f0t) / self.sr
        p = phase - np.floor(phase)

        te = float(np.clip(open_quotient, 0.2, 0.92))
        tc = float(np.clip(te + return_quotient, te + 0.02, 0.99))
        tp = float(np.clip(te * tp_ratio, 0.08, te - 0.02))

        # the LF first branch is valid only for Te/Tp in ~[1.2, 1.5] mod 1
        ratio = te / tp
        frac = ratio % 1.0
        if not (0.15 <= frac <= 0.45):
            tp = te / 2.38
        tp = min(tp, te - 0.02)

        wg = np.pi / tp
        tan_te = np.tan(wg * te)
        tan_te = np.sign(tan_te) * max(abs(tan_te), 0.05)
        alpha = -wg / tan_te
        e0 = -1.0 / (np.exp(alpha * te) * np.sin(wg * te))

        branch1 = e0 * np.exp(alpha * p) * np.sin(wg * p)

        d = max(tc - te, 1e-4)
        delta = 3.5 / d
        exp_te = np.exp(-delta * d)
        branch2 = -1.0 * (np.exp(-delta * (p - te)) - exp_te) / (1.0 - exp_te)

        pulse = np.where(p < te, branch1, np.where(p < tc, branch2, 0.0))
        pulse = pulse * (1.0 + shimmer * shimmer_n)

        noise = rng.standard_normal(n)
        openness = np.clip(np.abs(pulse) / 1.5, 0.0, 1.0)
        breath_noise = noise * (0.25 + 0.75 * openness) * breath

        return pulse, breath_noise
