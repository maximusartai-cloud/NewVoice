"""Stress harness: hundreds of randomized end-to-end synthesis runs.

Run: python3 tests/stress.py [iterations]
"""

from __future__ import annotations

import sys
import time

import numpy as np

sys.path.insert(0, sys.path[0] + "/..")

from vocalfolds import EMOTIONS, VOICES, Voice  # noqa: E402

SR = 24000
WORDS = ("hello world voice the quick brown fox jumps over lazy dog amazing "
         "creative realistic vocal folds agent speaking rhythm strengths "
         "extraordinary xylophone onomatopoeia serendipity whisper thunder "
         "why when where how now brown cow e-mail 42 don't it's").split()

SEED_TEXTS = [
    "Hello, I am a voice built from vocal folds.",
    "Can you hear the difference?",
    "Wait... what?! No way.",
    "The quick brown fox jumps over the lazy dog.",
    "",
    "...",
    "[HH AX L OW] [W ER L D]",
]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    rng = np.random.default_rng(2024)
    voices = list(VOICES)
    emotions = list(EMOTIONS)
    failures = 0
    t0 = time.perf_counter()
    total_audio = 0.0

    for i in range(n):
        voice = voices[int(rng.integers(0, len(voices)))]
        emo = emotions[int(rng.integers(0, len(emotions)))]
        seed = int(rng.integers(0, 2**31))
        pitch = float(rng.uniform(0.6, 1.6))
        rate = float(rng.uniform(0.6, 1.6))
        if i % 5 == 0:
            text = SEED_TEXTS[int(rng.integers(0, len(SEED_TEXTS)))]
        else:
            nw = int(rng.integers(1, 15))
            text = " ".join(rng.choice(WORDS, nw))
            if rng.random() < 0.3:
                text += rng.choice([".", "!", "?", ",", "..."])
        try:
            x = Voice(voice, emo, seed=seed, pitch=pitch, rate=rate).speak(text)
            total_audio += len(x) / 24000
            if not np.all(np.isfinite(x)):
                raise AssertionError(f"non-finite samples (voice={voice}, emo={emo}, text={text[:30]!r})")
            peak = np.max(np.abs(x)) if len(x) else 0.0
            if peak > 0.84:
                raise AssertionError(f"clipping peak={peak:.3f} (voice={voice}, emo={emo})")
            n_words = max(1, len(text.split()))
            if (len(text.strip()) > 3 and not text.strip().startswith("[")
                    and not any(c.isdigit() for c in text)
                    and text.strip() != "..." and len(x) < 0.18 * SR * n_words):
                raise AssertionError(f"suspiciously short output {len(x)/24000:.2f}s for {text[:30]!r}")
        except AssertionError:
            raise
        except Exception as e:
            failures += 1
            print(f"CRASH #{i}: voice={voice} emo={emo} text={text[:40]!r}: {type(e).__name__}: {e}")

    dt = time.perf_counter() - t0
    print(f"\n{n} runs: {failures} crashes, {total_audio:.0f}s audio synthesized "
          f"in {dt:.1f}s ({total_audio/max(dt,1e-9):.0f}x realtime)")
    if failures:
        sys.exit(1)
    print("STRESS PASS")


if __name__ == "__main__":
    main()
