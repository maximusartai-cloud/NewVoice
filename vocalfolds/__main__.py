"""Command line: python -m vocalfolds "text" -v nova -e warm -o out.wav"""

from __future__ import annotations

import argparse

from .synth import Voice
from .voices import EMOTIONS, VOICES


def main():
    ap = argparse.ArgumentParser(prog="vocalfolds", description=__doc__)
    ap.add_argument("text", help="text to speak, or [ARPA BET] phonemes in brackets")
    ap.add_argument("-v", "--voice", default="nova", choices=sorted(VOICES))
    ap.add_argument("-e", "--emotion", default="neutral", choices=sorted(EMOTIONS))
    ap.add_argument("-o", "--out", default="voice.wav")
    ap.add_argument("-s", "--seed", type=int, default=7)
    ap.add_argument("--pitch", type=float, default=1.0, help="f0 multiplier")
    ap.add_argument("--rate", type=float, default=1.0, help="duration multiplier")
    ap.add_argument("--sr", type=int, default=24000)
    args = ap.parse_args()

    v = Voice(args.voice, args.emotion, seed=args.seed, sample_rate=args.sr,
              pitch=args.pitch, rate=args.rate)
    v.speak_to_wav(args.text, args.out)
    print(f"wrote {args.out} ({VOICES[args.voice].name}, {args.emotion})")


if __name__ == "__main__":
    main()
