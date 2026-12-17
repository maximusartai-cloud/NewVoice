"""Generate cpp/generated_tables.hpp from the Python engine's tables."""

import re
import sys

sys.path.insert(0, ".")
from vocalfolds.g2p import EXCEPTIONS  # noqa: E402
from vocalfolds.phonemes import (  # noqa: E402
    BASE_DUR, DIPHTHONG_END, FRICATIVES, LIQUIDS, NASALS, STOPS, VOWELS, VOICED,
)
from vocalfolds.voices import EMOTIONS, VOICES  # noqa: E402


def fmt_list(xs):
    return "{" + ", ".join(f"{x:g}" for x in xs) + "}"


lines = []
w = lines.append
w("// AUTO-GENERATED from the Python engine tables. Do not edit by hand.")
w("#pragma once")
w("")
w("#include <string>")
w("#include <unordered_map>")
w("#include <vector>")
w("")
w("namespace vf {")
w("")

w("struct VowelDef { const char* name; double f[4]; double dur; };")
w("inline const VowelDef kVowels[] = {")
for name, (fr, dur) in VOWELS.items():
    w(f'    {{"{name}", {fmt_list(fr)}, {dur:g}}},')
w("};")
w("")

w("inline const std::unordered_map<std::string, std::array<double, 4>> kDiphthongEnd = {")
for name, (fr,) in DIPHTHONG_END.items():
    w(f'    {{"{name}", {fmt_list(fr)}}},')
w("};")
w("")

w("inline const std::unordered_map<std::string, std::array<double, 4>> kNasals = {")
for name, (fr,) in NASALS.items():
    w(f'    {{"{name}", {fmt_list(fr)}}},')
w("};")
w("")

w("inline const std::unordered_map<std::string, std::array<double, 4>> kLiquids = {")
for name, (fr,) in LIQUIDS.items():
    w(f'    {{"{name}", {fmt_list(fr)}}},')
w("};")
w("")

w("struct NoiseDef { const char* name; double center; double bw; double amp; };")
w("inline const NoiseDef kFricatives[] = {")
for name, (fc, bw, amp) in FRICATIVES.items():
    w(f'    {{"{name}", {fc:g}, {bw:g}, {amp:g}}},')
w("};")
w("")

w("struct StopDef { const char* name; double burst_center; double burst_bw; double asp; };")
w("inline const StopDef kStops[] = {")
for name, (bc, bbw, asp) in STOPS.items():
    w(f'    {{"{name}", {bc:g}, {bbw:g}, {asp:g}}},')
w("};")
w("")

w("inline const std::unordered_map<std::string, double> kBaseDur = {")
for k, v in BASE_DUR.items():
    w(f'    {{"{k}", {v:g}}},')
w("};")
w("")

w("inline const std::vector<std::string> kVoiced = {")
w("    " + ", ".join(f'"{p}"' for p in sorted(VOICED)))
w("};")
w("")

w("struct VoiceDef { const char* name; double base_f0, pitch_range, tract_scale, oq, rq, tp_ratio, jitter, shimmer, vib_hz, vib_depth, breath, brightness, rate; const char* description; };")
w("inline const VoiceDef kVoices[] = {")
for p in VOICES.values():
    w(f'    {{"{p.name}", {p.base_f0:g}, {p.pitch_range:g}, {p.tract_scale:g}, {p.open_quotient:g}, '
      f'{p.return_quotient:g}, {p.tp_ratio:g}, {p.jitter:g}, {p.shimmer:g}, {p.vibrato_hz:g}, '
      f'{p.vibrato_depth:g}, {p.breath:g}, {p.brightness:g}, {p.rate:g}, "{p.description}"}},')
w("};")
w("")

w("struct EmotionDef { const char* name; double pitch_mult, range_mult, rate_mult, jitter_mult, breath_mult, brightness_add, accent_gain, final_rise, intensity; };")
w("inline const EmotionDef kEmotions[] = {")
for e in EMOTIONS.values():
    w(f'    {{"{e.name}", {e.pitch_mult:g}, {e.range_mult:g}, {e.rate_mult:g}, {e.jitter_mult:g}, '
      f'{e.breath_mult:g}, {e.brightness_add:g}, {e.accent_gain:g}, {e.final_rise:g}, {e.intensity:g}}},')
w("};")
w("")

w("inline const std::unordered_map<std::string, std::vector<std::string>> kExceptions = {")
for word in sorted(EXCEPTIONS):
    phones = EXCEPTIONS[word]
    if not phones:
        continue
    plist = ", ".join(f'"{p}"' for p in phones)
    w(f'    {{"{word}", {{{plist}}}}},')
w("};")
w("")

w("}  // namespace vf")
w("")

out = "\n".join(lines)
with open("cpp/generated_tables.hpp", "w") as f:
    f.write(out)
print(f"wrote cpp/generated_tables.hpp ({len(out.splitlines())} lines)")
