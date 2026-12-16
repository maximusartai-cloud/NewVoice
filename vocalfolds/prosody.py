"""Prosody: turns text + phonemes into a timed, pitch-shaped plan.

Handles:
- clause segmentation on punctuation, with pauses and phrase-final contours
- pitch accents on stressed vowels of content words
- declination (the slow downward drift of pitch across an utterance)
- final lengthening, stressed lengthening, diphthong glides
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d

from .g2p import word_to_phones
from .phonemes import make_phone

CLAUSE_SPLIT = re.compile(r"([.!?;:,]+)")


@dataclass
class Token:
    phone: Phone
    pause_after: float = 0.0
    clause_pos: float = 0.0
    final_kind: str = ""       # "", ".", "?", ",", ...
    accent: float = 0.0


def parse_text(text: str, tract_scale: float) -> list[Token]:
    tokens: list[Token] = []
    clauses = [c for c in CLAUSE_SPLIT.split(text) if c and c.strip()]

    i = 0
    while i < len(clauses):
        clause = clauses[i].strip()
        punct = ""
        if i + 1 < len(clauses) and CLAUSE_SPLIT.fullmatch(clauses[i + 1]):
            punct = clauses[i + 1].strip()
            i += 2
        else:
            i += 1

        words = [w for w in re.findall(r"[\w']+", clause) if w]
        clause_len = max(len(words), 1)
        for wi, word in enumerate(words):
            phones, stress_idx = word_to_phones(word)
            content = len(word) > 3
            for pi, pname in enumerate(phones):
                try:
                    ph = make_phone(pname, stress=(pi == stress_idx), tract_scale=tract_scale)
                except KeyError:
                    continue
                tok = Token(ph, clause_pos=(wi + 0.5) / clause_len)
                if pi == stress_idx and ph.kind == "V" and content:
                    tok.accent = 1.0
                if wi == clause_len - 1 and pi == len(phones) - 1:
                    if punct in (".", "!", "?"):
                        tok.pause_after = 0.30
                        tok.final_kind = punct
                    elif punct in (",", ";", ":"):
                        tok.pause_after = 0.16
                        tok.final_kind = punct
                tokens.append(tok)
        if not punct and i < len(clauses) and tokens:
            tokens[-1].pause_after = max(tokens[-1].pause_after, 0.12)
    return tokens


def assign_f0(tokens: list[Token], base_f0: float, pitch_range: float, emotion) -> None:
    """Per-phone f0 targets in Hz."""
    for t in tokens:
        declination = 1.0 - 0.16 * t.clause_pos
        accent = 1.0 + 0.13 * t.accent * emotion.accent_gain
        f0 = base_f0 * declination * accent
        if t.final_kind == "?":
            f0 *= 1.0 + 0.20 * (1.0 - 0.5 * t.clause_pos)
        elif t.final_kind in (".", "!"):
            f0 *= 0.92
        elif t.final_kind in (",", ";", ":"):
            f0 *= 1.03
        t.phone.f0 = f0


def f0_contour(tokens: list[Token], base_f0: float, pitch_range: float, emotion,
               frame_s: float) -> np.ndarray:
    """Frame-level f0 contour with glides between phone targets."""
    targets: list[float] = []
    for t in tokens:
        reps = max(1, int(round((t.phone.dur + t.pause_after) / frame_s)))
        targets.extend([t.phone.f0] * reps)
    if not targets:
        return np.zeros(0)
    f0 = np.asarray(targets, dtype=np.float64)
    span = pitch_range * emotion.range_mult * base_f0 * 0.5
    k = np.arange(len(f0))
    f0 = f0 + span * 0.10 * np.sin(2.0 * np.pi * 0.9 * (k * frame_s) + 1.0)
    win = max(3, int(round(0.05 / frame_s)) | 1)
    return uniform_filter1d(f0, size=win)
