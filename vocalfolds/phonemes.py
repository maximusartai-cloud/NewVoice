"""Phoneme inventory with formant targets (adult-male reference; scaled per voice).

Types:
  V  vowel / diphthong (diphthongs carry a second formant target)
  N  nasal
  L  liquid / glide
  F  fricative (noise band: center Hz, bandwidth Hz, amplitude)
  S  stop (closure, burst band, aspiration)
"""

from __future__ import annotations

from dataclasses import dataclass, field

# reference formants (F1, F2, F3, F4) in Hz, adult male; durations in seconds
VOWELS = {
    "IY": ((280, 2250, 2890, 3600), 0.130),
    "IH": ((400, 1920, 2560, 3500), 0.110),
    "EY": ((420, 2100, 2650, 3550), 0.150),
    "EH": ((550, 1770, 2490, 3400), 0.120),
    "AE": ((690, 1660, 2490, 3300), 0.140),
    "AA": ((710, 1100, 2540, 3300), 0.145),
    "AO": ((590, 880, 2540, 3200), 0.130),
    "OW": ((480, 800, 2400, 3150), 0.150),
    "UH": ((440, 1020, 2240, 3100), 0.100),
    "UW": ((310, 870, 2250, 3050), 0.130),
    "AH": ((620, 1220, 2550, 3300), 0.100),
    "ER": ((490, 1350, 1690, 3100), 0.140),
    "AX": ((500, 1500, 2500, 3300), 0.070),
    "AY": ((730, 1100, 2500, 3300), 0.190),
    "AW": ((740, 1100, 2500, 3300), 0.200),
    "OY": ((590, 880, 2500, 3200), 0.200),
}
# diphthong second targets
DIPHTHONG_END = {
    "AY": ((400, 1920, 2560, 3500),),
    "AW": ((330, 900, 2250, 3050),),
    "OY": ((310, 870, 2250, 3050),),
    "EY": ((300, 2200, 2800, 3600),),
}

NASALS = {
    "M": ((250, 1100, 2200, 3200),),
    "N": ((250, 1700, 2600, 3400),),
    "NG": ((250, 2100, 2800, 3500),),
}

LIQUIDS = {
    "L": ((360, 1300, 2700, 3400),),
    "R": ((320, 1100, 1600, 3100),),
    "W": ((300, 610, 2200, 3000),),
    "Y": ((280, 2200, 3000, 3700),),
}

# name: (band center, bandwidth, amplitude)
FRICATIVES = {
    "S": (6200, 1500, 0.55),
    "Z": (6200, 1500, 0.35),
    "SH": (3000, 1800, 0.55),
    "ZH": (3000, 1800, 0.32),
    "F": (5000, 4000, 0.10),
    "V": (5000, 4000, 0.06),
    "TH": (5500, 4000, 0.08),
    "DH": (5500, 4000, 0.05),
    "HH": (1600, 2400, 0.22),
    "CH": (3000, 1800, 0.50),
}

# name: (burst center, burst bw, aspiration ms)
STOPS = {
    "P": (900, 1200, 45),
    "B": (600, 1000, 0),
    "T": (3800, 2200, 40),
    "D": (3000, 2000, 0),
    "K": (2200, 2000, 45),
    "G": (2000, 1800, 0),
}

VOICED = {"B", "D", "G", "V", "Z", "ZH", "DH", "M", "N", "NG", "L", "R", "W", "Y", "JH"}

BASE_DUR = {
    "V": 0.115,
    "N": 0.070,
    "L": 0.065,
    "F": 0.095,
    "S": 0.0,
    "closure": 0.055,
    "burst": 0.010,
    "asp": 0.0,
}


@dataclass
class Phone:
    name: str
    kind: str                      # V N L F S
    dur: float = 0.1
    stress: bool = False
    formants: tuple = ()           # start target (F1..F4)
    end_formants: tuple = ()       # diphthong end target
    nasal: float = 0.0
    voiced: bool = True
    noise: tuple = ()              # (center, bw, amp)
    closure: float = 0.0
    burst: tuple = ()
    aspiration: float = 0.0
    f0_scale: float = 1.0
    extra: dict = field(default_factory=dict)


def make_phone(name: str, stress: bool = False, tract_scale: float = 1.0) -> Phone:
    name = name.upper()

    def sc(fr):
        return tuple(f * tract_scale for f in fr)

    if name in VOWELS:
        fr, dur = VOWELS[name]
        p = Phone(name, "V", dur, stress, sc(fr))
        if name in DIPHTHONG_END:
            p.end_formants = sc(DIPHTHONG_END[name][0])
            p.dur = 0.17
        return p
    if name in NASALS:
        return Phone(name, "N", BASE_DUR["N"], stress, sc(NASALS[name][0]), nasal=1.0, voiced=True)
    if name in LIQUIDS:
        return Phone(name, "L", BASE_DUR["L"], stress, sc(LIQUIDS[name][0]), voiced=True)
    if name in FRICATIVES:
        fc, bw, amp = FRICATIVES[name]
        p = Phone(name, "F", BASE_DUR["F"], stress, voiced=name in VOICED)
        p.noise = (fc * tract_scale, bw, amp)
        return p
    if name in STOPS:
        bc, bbw, asp = STOPS[name]
        p = Phone(name, "S", BASE_DUR["closure"], voiced=name in VOICED)
        p.burst = (bc * tract_scale, bbw)
        p.aspiration = asp / 1000.0
        return p
    if name == "JH":
        p = Phone("JH", "S", 0.05, voiced=True)
        p.burst = (2800 * tract_scale, 1800)
        p.aspiration = 0.0
        p.noise = (3000 * tract_scale, 1800, 0.35)
        p.extra["fric_tail"] = 0.06
        return p
    raise KeyError(f"unknown phoneme: {name}")
