"""Generate demo samples for every voice and a set of emotions."""

from __future__ import annotations

import os

from .synth import Voice

LINES = [
    ("hello", "Hello, I am a voice built from vocal folds.", "neutral"),
    ("warm", "It is genuinely good to hear you today.", "warm"),
    ("excited", "This is my voice, and I just learned how to sing with it!", "excited"),
    ("calm", "Breathe in slowly, and let everything settle.", "calm"),
    ("question", "Can you hear the difference when I ask?", "neutral"),
]


def main():
    os.makedirs("samples", exist_ok=True)
    for voice in ("nova", "atlas", "ember", "sable", "pip"):
        v = Voice(voice, "neutral")
        v.speak_to_wav(LINES[0][1], f"samples/{voice}_hello.wav")
    for key, text, emo in LINES[1:]:
        v = Voice("nova", emo)
        v.speak_to_wav(text, f"samples/nova_{key}.wav")
    print("wrote demo samples to samples/")


if __name__ == "__main__":
    main()
