"""The Voice: full synthesis pipeline from text to audio samples.

Pipeline:
  text -> tokens (phones + pauses) -> frame tracks (formants, amplitudes, f0)
       -> glottal LF source + noise -> formant cascade -> output shaping
"""

from __future__ import annotations

import numpy as np

from .glottis import GlottalSource
from .g2p import VOWELS_SET
from .phonemes import Phone, make_phone
from .prosody import Token, assign_f0, f0_contour, parse_text
from .tract import NasalZero, NoisePath, VocalTract, spectral_tilt
from .voices import EMOTIONS, VOICES, Emotion, VoiceProfile

FRAME_S = 0.005


class Voice:
    def __init__(self, voice: str = "nova", emotion: str = "neutral", seed: int = 7,
                 sample_rate: int = 24000, pitch: float = 1.0, rate: float = 1.0):
        if voice not in VOICES:
            raise ValueError(f"unknown voice '{voice}'. choose from: {', '.join(VOICES)}")
        if emotion not in EMOTIONS:
            raise ValueError(f"unknown emotion '{emotion}'. choose from: {', '.join(EMOTIONS)}")
        self.profile: VoiceProfile = VOICES[voice]
        self.emotion: Emotion = EMOTIONS[emotion]
        self.sr = sample_rate
        self.rng = np.random.default_rng(seed)
        self.pitch_mult = pitch
        self.rate_mult = rate

    # ------------------------------------------------------------------ plan

    def _plan(self, text: str) -> tuple[list[Token], np.ndarray]:
        prof, emo = self.profile, self.emotion
        tokens = parse_text(text, prof.tract_scale)
        if not tokens:
            return tokens, np.zeros(0)

        rate = prof.rate * self.rate_mult
        for t in tokens:
            p = t.phone
            if p.kind == "V":
                p.dur *= (1.25 if p.stress else 1.0)
                if t.final_kind:
                    p.dur *= 1.35
            p.dur *= rate * emo.rate_mult
            if p.kind == "S":
                p.extra["asp_dur"] = p.aspiration / rate if p.aspiration else 0.0

        base_f0 = prof.base_f0 * self.pitch_mult * emo.pitch_mult
        assign_f0(tokens, base_f0, prof.pitch_range, emo)
        f0 = f0_contour(tokens, base_f0, prof.pitch_range, emo, FRAME_S)
        return tokens, f0

    def _frame_tracks(self, tokens: list[Token]) -> dict:
        """Per-frame target tracks at FRAME_S resolution."""
        prof, emo = self.profile, self.emotion
        rows = []
        for t in tokens:
            p = t.phone
            reps = max(1, int(round((p.dur + t.pause_after) / FRAME_S)))
            extra = 0
            if p.kind == "S":
                extra += max(1, int(round(0.012 / FRAME_S)))
                asp_s = p.extra.get("asp_dur", 0.0)
                if asp_s > 0:
                    extra += max(1, int(round(asp_s / FRAME_S)))
            rows.append((t, p, reps, extra))
        n_frames = sum(r + e for _, _, r, e in rows)

        f1 = np.full(n_frames, 500.0)
        f2 = np.full(n_frames, 1500.0)
        f3 = np.full(n_frames, 2500.0)
        f4 = np.full(n_frames, 3400.0)
        av = np.zeros(n_frames)       # voiced amplitude
        af = np.zeros(n_frames)       # noise amplitude
        nfc = np.full(n_frames, 4000.0)
        nbw = np.full(n_frames, 2000.0)
        nasal = np.zeros(n_frames)
        closure = np.zeros(n_frames, dtype=bool)

        k = 0
        for t, p, reps, extra in rows:
            fr = p.formants
            if p.end_formants:
                e = p.end_formants
                for j in range(reps):
                    g = j / max(reps - 1, 1)
                    f1[k + j] = fr[0] + (e[0] - fr[0]) * g
                    f2[k + j] = fr[1] + (e[1] - fr[1]) * g
                    f3[k + j] = fr[2] + (e[2] - fr[2]) * g
                    f4[k + j] = fr[3] + (e[3] - fr[3]) * g
            elif fr:
                f1[k:k + reps] = fr[0]
                f2[k:k + reps] = fr[1]
                f3[k:k + reps] = fr[2]
                f4[k:k + reps] = fr[3]
            if p.kind == "V":
                av[k:k + reps] = 1.0
            elif p.kind == "N":
                av[k:k + reps] = 0.65
                nasal[k:k + reps] = 1.0
            elif p.kind == "L":
                av[k:k + reps] = 0.7
            elif p.kind == "F":
                fc, bw, amp = p.noise
                af[k:k + reps] = amp * emo.intensity
                nfc[k:k + reps] = fc
                nbw[k:k + reps] = bw
                if p.voiced:
                    av[k:k + reps] = 0.12
            elif p.kind == "S":
                closure[k:k + reps] = True
                if p.voiced:
                    av[k:k + reps] = 0.05
                    f1[k:k + reps] = 150.0
                fc, bw = p.burst
                n_burst = max(1, int(round(0.012 / FRAME_S)))
                b1 = min(k + reps + n_burst, n_frames)
                af[k + reps:b1] = 0.9 * emo.intensity
                nfc[k + reps:b1] = fc
                nbw[k + reps:b1] = bw
                asp_s = p.extra.get("asp_dur", 0.0)
                if asp_s > 0:
                    a0 = b1
                    a1 = min(a0 + max(1, int(round(asp_s / FRAME_S))), n_frames)
                    af[a0:a1] = 0.30 * emo.intensity
                    nfc[a0:a1] = 1600.0
                    nbw[a0:a1] = 2400.0
            pause_frames = max(0, reps - max(1, int(round(p.dur / FRAME_S))))
            if pause_frames:
                p0 = k + reps - pause_frames
                av[p0:k + reps] = 0.0
                af[p0:k + reps] = 0.0
            k += reps + extra

        tracks = {
            "f1": f1, "f2": f2, "f3": f3, "f4": f4,
            "av": av, "af": af, "nfc": nfc, "nbw": nbw,
            "nasal": nasal, "closure": closure,
        }
        _coarticulate(tracks, ["f1", "f2", "f3", "f4"])
        return tracks

    # ----------------------------------------------------------------- synth

    def speak(self, text: str) -> np.ndarray:
        """Synthesize text (or [ARPA BET] phoneme string) to float samples in [-1, 1]."""
        prof, emo = self.profile, self.emotion
        direct = _parse_direct_phonemes(text)
        if direct is not None:
            tokens = []
            for name in direct:
                try:
                    ph = make_phone(name, tract_scale=prof.tract_scale)
                except KeyError:
                    continue
                if name in VOWELS_SET:
                    ph.dur = 0.16
                    ph.stress = True
                tokens.append(Token(ph))
            for t in tokens:
                t.phone.f0 = prof.base_f0 * self.pitch_mult * emo.pitch_mult
            f0 = f0_contour(tokens, prof.base_f0, prof.pitch_range, emo, FRAME_S)
        else:
            tokens, f0 = self._plan(text)
        if not tokens:
            return np.zeros(0)

        tracks = self._frame_tracks(tokens)
        n_frames = len(tracks["f1"])
        frame_n = int(round(FRAME_S * self.sr))
        n_samples = n_frames * frame_n

        f0 = f0[:n_frames]
        f0_up = np.repeat(f0, frame_n)
        if len(f0_up) < n_samples:
            f0_up = np.pad(f0_up, (0, n_samples - len(f0_up)))

        source = GlottalSource(self.sr)
        rng = np.random.default_rng(self.rng.integers(0, 2**31 - 1))
        pulse, breath = source.generate(
            f0_up, prof.open_quotient, prof.return_quotient, prof.tp_ratio,
            prof.jitter * emo.jitter_mult, prof.shimmer, prof.vibrato_hz,
            prof.vibrato_depth, prof.breath * emo.breath_mult, rng,
        )
        pulse = spectral_tilt(pulse, np.clip(prof.brightness + emo.brightness_add, 0, 1), self.sr)

        voicing = np.repeat(tracks["av"], frame_n)[:n_samples]
        noise_amp = np.repeat(tracks["af"], frame_n)[:n_samples]
        if len(voicing) < n_samples:
            voicing = np.pad(voicing, (0, n_samples - len(voicing)))
            noise_amp = np.pad(noise_amp, (0, n_samples - len(noise_amp)))
        excitation_v = pulse * voicing + breath * voicing * 0.8
        white = rng.standard_normal(n_samples)
        excitation_n = white * noise_amp

        tract = VocalTract(self.sr, n_formants=4)
        nz = NasalZero(self.sr)
        npath = NoisePath(self.sr)
        tract.reset(); nz.reset(); npath.reset()

        out = np.zeros(n_samples)
        f1t, f2t = tracks["f1"], tracks["f2"]
        f3t, f4t = tracks["f3"], tracks["f4"]
        nas = tracks["nasal"]
        nasal_gain = np.zeros(1)

        for i in range(n_frames):
            s, e = i * frame_n, (i + 1) * frame_n
            formants = np.array([f1t[i], f2t[i], f3t[i], f4t[i]])
            bws = np.array([_bw(1, formants[0]), _bw(2, formants[1]),
                            _bw(3, formants[2]), _bw(4, formants[3])])
            voiced = tract.process(excitation_v[s:e], formants, bws)
            if nas[i] > 0.5:
                voiced = nz.process(voiced, 500.0 * prof.tract_scale, 300.0)
            hiss = npath.process(excitation_n[s:e], tracks["nfc"][i], tracks["nbw"][i])
            out[s:e] = voiced + hiss

        out = _dc_block(out, self.sr)
        pre_peak = float(np.max(np.abs(out)))
        if pre_peak > 1e-9:
            out = out / pre_peak * 0.55
        out = np.tanh(1.25 * out)
        peak = np.max(np.abs(out))
        if peak > 1e-9:
            out = out / peak * 0.82
        return out

    def speak_to_wav(self, text: str, path: str):
        from .wav import write_wav
        write_wav(path, self.speak(text), self.sr)


def _bw(i: int, f: float) -> float:
    """Formant bandwidth model (Hz)."""
    base = {1: 65.0, 2: 95.0, 3: 140.0, 4: 220.0}[i]
    return base * (1.0 + f / 4000.0)


def _coarticulate(tracks: dict, keys: list[str]):
    """Two-sided EMA across phone boundaries so formants glide."""
    for key in keys:
        x = tracks[key]
        a = float(np.exp(-FRAME_S / 0.018))
        y = x.copy()
        acc = x[0]
        for i in range(1, len(x)):
            acc = a * acc + (1 - a) * x[i]
            y[i] = acc
        acc = y[-1]
        for i in range(len(x) - 2, -1, -1):
            acc = a * acc + (1 - a) * y[i]
            y[i] = acc
        tracks[key] = y


def _dc_block(x: np.ndarray, sr: int) -> np.ndarray:
    a = float(np.exp(-2.0 * np.pi * 60.0 / sr))
    from scipy.signal import lfilter
    return lfilter([1.0, -1.0], [1.0, -a], x)


def _parse_direct_phonemes(text: str) -> list[str] | None:
    t = text.strip()
    if t.startswith("[") and t.endswith("]"):
        return [p for p in t[1:-1].replace(",", " ").split() if p]
    return None
