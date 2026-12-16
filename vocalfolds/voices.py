"""Voice profiles and emotion presets.

A Voice profile is a physical persona: vocal-fold tension (base pitch), vocal
tract length (formant scale), fold dynamics (jitter/shimmer/breath/open
quotient), and articulation habits (rate, brightness).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class VoiceProfile:
    name: str
    base_f0: float          # Hz, median pitch
    pitch_range: float      # fraction; contour swing = range * base_f0
    tract_scale: float      # formant scale; >1 = shorter (smaller) tract
    open_quotient: float    # fold open time fraction
    return_quotient: float  # final closure fraction of period
    tp_ratio: float         # Tp/Te
    jitter: float
    shimmer: float
    vibrato_hz: float
    vibrato_depth: float
    breath: float
    brightness: float       # 0 dark .. 1 bright
    rate: float             # duration multiplier (0.8 fast .. 1.3 slow)
    description: str = ""


VOICES = {
    "nova": VoiceProfile(
        "nova", 196.0, 0.34, 1.16, 0.62, 0.10, 0.42,
        0.012, 0.035, 5.2, 0.012, 0.16, 0.62, 0.95,
        "warm bright female; the demo flagship",
    ),
    "atlas": VoiceProfile(
        "atlas", 108.0, 0.26, 1.00, 0.55, 0.08, 0.68,
        0.018, 0.050, 4.4, 0.008, 0.06, 0.45, 1.05,
        "steady male narrator; grounded and low",
    ),
    "ember": VoiceProfile(
        "ember", 158.0, 0.36, 1.08, 0.60, 0.11, 0.70,
        0.014, 0.042, 4.9, 0.010, 0.11, 0.55, 1.0,
        "androgynous ember; smoky and calm",
    ),
    "sable": VoiceProfile(
        "sable", 88.0, 0.20, 0.94, 0.50, 0.07, 0.66,
        0.022, 0.060, 3.8, 0.006, 0.05, 0.30, 1.18,
        "deep slow bass; cinematic and heavy",
    ),
    "pip": VoiceProfile(
        "pip", 244.0, 0.42, 1.22, 0.66, 0.12, 0.72,
        0.010, 0.030, 5.8, 0.018, 0.12, 0.75, 0.78,
        "quick playful sprite; high and bouncy",
    ),
}


@dataclass
class Emotion:
    name: str
    pitch_mult: float = 1.0
    range_mult: float = 1.0
    rate_mult: float = 1.0        # <1 speaks faster
    jitter_mult: float = 1.0
    breath_mult: float = 1.0
    brightness_add: float = 0.0
    accent_gain: float = 1.0      # how strongly syllables are accented
    final_rise: float = -0.12     # statement fall
    intensity: float = 1.0


EMOTIONS = {
    "neutral": Emotion("neutral"),
    "warm": Emotion("warm", 1.03, 1.05, 1.05, 0.9, 1.2, 0.05, 0.9, -0.14, 0.98),
    "excited": Emotion("excited", 1.12, 1.55, 0.85, 1.3, 0.9, 0.12, 1.35, 0.02, 1.1),
    "calm": Emotion("calm", 0.97, 0.7, 1.15, 0.7, 1.3, -0.05, 0.7, -0.10, 0.9),
    "sad": Emotion("sad", 0.94, 0.55, 1.25, 1.4, 1.6, -0.10, 0.5, -0.18, 0.8),
    "sassy": Emotion("sassy", 1.06, 1.35, 0.95, 1.1, 0.8, 0.10, 1.25, 0.08, 1.05),
    "angry": Emotion("angry", 1.08, 1.4, 0.8, 1.8, 0.6, 0.08, 1.4, -0.16, 1.15),
    "whisper": Emotion("whisper", 1.0, 0.5, 1.1, 1.2, 6.0, -0.15, 0.6, -0.08, 0.55),
}
