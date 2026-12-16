"""VocalFolds test suite. Run: python3 tests/test_engine.py (or pytest)."""

from __future__ import annotations

import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from acoustics import lpc_poles, low_energy_gaps, median_f0, spectral_centroid  # noqa: E402

from vocalfolds import EMOTIONS, VOICES, Voice  # noqa: E402
from vocalfolds.g2p import word_to_phones  # noqa: E402
from vocalfolds.phonemes import VOWELS  # noqa: E402
from vocalfolds.wav import read_wav, write_wav  # noqa: E402

SR = 24000
SENTENCE = "Hello world, I am a real voice."

RESULTS = []


def check(name: str, cond: bool, detail: str = ""):
    RESULTS.append((name, bool(cond), detail))
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}" + (f"  ({detail})" if detail else ""))


# ---------------------------------------------------------------- output sanity

def test_output_sanity():
    print("output sanity")
    for voice in VOICES:
        v = Voice(voice, "neutral", seed=7)
        x = v.speak(SENTENCE)
        dur = len(x) / SR
        peak = float(np.max(np.abs(x)))
        rms = float(np.sqrt(np.mean(x ** 2)))
        check(f"{voice}: finite", np.all(np.isfinite(x)))
        check(f"{voice}: duration 1.5-4.5s", 1.5 <= dur <= 4.5, f"{dur:.2f}s")
        check(f"{voice}: peak ~0.82 no clipping", 0.7 <= peak <= 0.83, f"{peak:.3f}")
        check(f"{voice}: speech-like crest 2.5-9", 2.5 <= peak / rms <= 9.0, f"{peak/rms:.2f}")
        check(f"{voice}: has energy", rms > 0.05, f"rms={rms:.3f}")


def test_determinism():
    print("determinism")
    a = Voice("nova", "warm", seed=7).speak(SENTENCE)
    b = Voice("nova", "warm", seed=7).speak(SENTENCE)
    c = Voice("nova", "warm", seed=8).speak(SENTENCE)
    check("same seed identical", np.array_equal(a, b))
    check("different seed differs", not np.array_equal(a, c))


# ---------------------------------------------------------------- acoustics

def test_formants():
    print("formant accuracy (LPC envelope vs targets)")
    scale = VOICES["nova"].tract_scale
    for phone in ["IY", "AA", "UW", "EH", "AE", "OW", "AH", "ER"]:
        v = Voice("nova", "neutral", seed=3)
        x = v.speak(f"[{phone} {phone} {phone}]")
        fr, _ = VOWELS[phone]
        t1, t2 = fr[0] * scale, fr[1] * scale
        F = lpc_poles(x, SR)
        f1 = min(F, key=lambda f: abs(f - t1))
        f2 = min(F, key=lambda f: abs(f - t2))
        e1, e2 = abs(f1 - t1) / t1, abs(f2 - t2) / t2
        check(f"{phone}: F1/F2 on target", e1 < 0.18 and e2 < 0.22,
              f"F1 {100*e1:.1f}% F2 {100*e2:.1f}%")


def test_pitch():
    print("pitch accuracy")
    for voice, expected in [("nova", 196.0), ("atlas", 108.0), ("sable", 88.0), ("pip", 244.0)]:
        v = Voice(voice, "neutral", seed=5)
        x = v.speak("[AA AA AA AA]")
        f0 = median_f0(x, SR)
        err = abs(f0 - expected) / expected
        check(f"{voice}: f0 near {expected:.0f}Hz", f0 > 0 and err < 0.12, f"f0={f0:.1f}Hz err={100*err:.1f}%")

    v = Voice("nova", "neutral", seed=5, pitch=1.3)
    x = v.speak("[AA AA AA AA]")
    f0 = median_f0(x, SR)
    check("pitch multiplier 1.3 raises f0", abs(f0 - 196 * 1.3) / (196 * 1.3) < 0.12, f"f0={f0:.1f}Hz")


def test_pitch_tracking():
    print("pitch contour follows prosody")
    v = Voice("nova", "neutral", seed=5)
    xq = v.speak("Can you hear the difference when I ask?")
    xs = v.speak("I can hear the difference when I ask.")
    f0q = median_f0(xq, SR)
    f0s = median_f0(xs, SR)
    check("question ends higher than statement", f0q > f0s * 1.02, f"q={f0q:.1f} s={f0s:.1f}")


def test_emotions_differ():
    print("emotions are acoustically distinct")
    x_calm = Voice("nova", "calm", seed=7).speak("This is my voice speaking now.")
    x_exc = Voice("nova", "excited", seed=7).speak("This is my voice speaking now.")
    d_calm = len(x_calm) / SR
    d_exc = len(x_exc) / SR
    check("excited faster than calm", d_exc < d_calm * 0.95, f"{d_exc:.2f}s vs {d_calm:.2f}s")
    f0_calm = median_f0(x_calm, SR)
    f0_exc = median_f0(x_exc, SR)
    check("excited pitch higher than calm", f0_exc > f0_calm * 1.05, f"{f0_exc:.1f} vs {f0_calm:.1f}")


def test_voices_differ():
    print("voices are acoustically distinct")
    cents = {}
    for voice in ["nova", "atlas", "sable", "pip"]:
        x = Voice(voice, "neutral", seed=7).speak("Hello world, I am a real voice.")
        cents[voice] = spectral_centroid(x, SR)
    check("sable darker than nova", cents["sable"] < cents["nova"],
          f"{cents['sable']:.0f} vs {cents['nova']:.0f} Hz")
    check("pip brighter than atlas", cents["pip"] > cents["atlas"],
          f"{cents['pip']:.0f} vs {cents['atlas']:.0f} Hz")


def test_plosives_and_pauses():
    print("stops and pauses produce silences")
    v = Voice("atlas", "neutral", seed=7)
    x = v.speak("A quiet pause. Papa took a cup.")
    gaps = low_energy_gaps(x, SR)
    check("silence gaps present (closures+pauses)", gaps >= 3, f"{gaps} gaps")

    v2 = Voice("atlas", "neutral", seed=7)
    x2 = v2.speak("[AA AA AA AA]")
    check("sustained vowel has no closure gaps", low_energy_gaps(x2, SR) == 0,
          f"{low_energy_gaps(x2, SR)} gaps")


# ---------------------------------------------------------------- g2p

def test_g2p():
    print("grapheme-to-phoneme")
    cases = {
        "the": ["DH", "AX"],
        "hello": ["HH", "AX", "L", "OW"],
        "voice": ["V", "OY", "S"],
        "cat": ["K", "AE", "T"],
        "ship": ["SH", "IH", "P"],
        "think": ["TH", "IH", "NG", "K"],
        "king": ["K", "IH", "NG"],
    }
    for word, expected in cases.items():
        phones, _ = word_to_phones(word)
        check(f"'{word}' -> {expected}", phones == expected, f"got {phones}")

    for word in ["extraordinary", "syllable", "rhythm", "xylophone", "don't"]:
        phones, _ = word_to_phones(word)
        check(f"'{word}' produces phonemes", len(phones) > 0, f"{len(phones)} phones")


# ---------------------------------------------------------------- api / io

def test_wav_roundtrip():
    print("wav round-trip")
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.wav")
        v = Voice("ember", "neutral", seed=7)
        v.speak_to_wav("Round trip test.", p)
        y, sr = read_wav(p)
        check("roundtrip sample rate", sr == SR)
        check("roundtrip finite + audible", np.all(np.isfinite(y)) and np.sqrt(np.mean(y ** 2)) > 0.05)
        check("roundtrip duration matches", abs(len(y) / SR - 1.7) < 0.6, f"{len(y)/SR:.2f}s")


def test_direct_phoneme_input():
    print("direct phoneme input")
    x = Voice("nova", "neutral", seed=7).speak("[HH AX L OW]")
    check("phoneme string synthesizes", len(x) > 0.35 * SR and np.all(np.isfinite(x)),
          f"{len(x)/SR:.2f}s")
    try:
        Voice("nova", "neutral").speak("[BOGUS]")
        check("unknown phoneme ignored gracefully", True)
    except Exception as e:
        check("unknown phoneme ignored gracefully", False, str(e))


def test_robustness():
    print("robustness fuzz")
    rng = np.random.default_rng(42)
    words = ["hello", "world", "amazing", "voice", "the", "quick", "brown", "fox",
             "jumps", "lazy", "dog", "why", "rhythm", "strengths", "aeiou"]
    weird = [
        "", " ", "...", "?!", "a", "A" * 300, "123 456", "!!!hello???",
        "Mixed CASE text WITH punctuation; and, commas.",
        "  leading and trailing spaces  ",
        "tab\tseparated\nnewlines",
        "e-mail: someone@example.com http://x.y/z",
    ]
    ok = True
    for i in range(12):
        n = int(rng.integers(1, 8))
        text = " ".join(rng.choice(words, n))
        voice = list(VOICES)[int(rng.integers(0, len(VOICES)))]
        emo = list(EMOTIONS)[int(rng.integers(0, len(EMOTIONS)))]
        try:
            x = Voice(voice, emo, seed=int(rng.integers(0, 10 ** 6))).speak(text)
            ok &= np.all(np.isfinite(x))
        except Exception as e:
            ok = False
            print(f"    crash on '{text[:40]}': {e}")
    check("12 random voice/emotion/text combos finite", ok)
    ok2 = True
    for text in weird:
        try:
            x = Voice("nova", "neutral").speak(text)
            ok2 &= np.all(np.isfinite(x))
        except Exception as e:
            ok2 = False
            print(f"    crash on {text[:30]!r}: {e}")
    check("12 weird inputs handled", ok2)


def test_performance():
    print("performance")
    v = Voice("nova", "warm", seed=7)
    text = "The quick brown fox jumps over the lazy dog. " * 3
    t0 = time.perf_counter()
    x = v.speak(text)
    dt = time.perf_counter() - t0
    audio = len(x) / SR
    check("faster than realtime", dt < audio, f"{dt:.2f}s compute for {audio:.2f}s audio ({audio/dt:.1f}x)")


def main():
    tests = [
        test_output_sanity, test_determinism, test_formants, test_pitch,
        test_pitch_tracking, test_emotions_differ, test_voices_differ,
        test_plosives_and_pauses, test_g2p, test_wav_roundtrip,
        test_direct_phoneme_input, test_robustness, test_performance,
    ]
    t0 = time.perf_counter()
    for t in tests:
        t()
    dt = time.perf_counter() - t0
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    failed = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\n{'=' * 60}")
    print(f"{passed} passed, {failed} failed  ({dt:.1f}s)")
    if failed:
        for name, ok, detail in RESULTS:
            if not ok:
                print(f"  FAIL: {name} {detail}")
        sys.exit(1)


if __name__ == "__main__":
    main()
