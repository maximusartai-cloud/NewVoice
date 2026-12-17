// VocalFolds C++17: physical vocal-fold + formant voice engine.
// Single-header port of the Python engine (same DSP, same parameters).
//
//   vf::Voice v("nova", "warm");
//   std::vector<float> audio = v.speak("Hello, I am a real voice.");
//   vf::write_wav("out.wav", audio, v.sample_rate());

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <tuple>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "generated_tables.hpp"

namespace vf {

constexpr double kFrameS = 0.005;

// ------------------------------------------------------------------- utils

inline double clampd(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

// Unit-variance one-pole lowpassed noise.
inline std::vector<double> smooth_noise(size_t n, double cutoff_hz, int sr,
                                        std::mt19937_64& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> y(n);
    double a = std::exp(-2.0 * M_PI * cutoff_hz / sr);
    double acc = 0.0;
    double sum = 0.0, sum2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        acc = a * acc + (1.0 - a) * nd(rng);
        y[i] = acc;
        sum += acc;
        sum2 += acc * acc;
    }
    double mean = n ? sum / n : 0.0;
    double var = n ? sum2 / n - mean * mean : 0.0;
    double std = std::sqrt(std::max(var, 1e-12));
    for (auto& v : y) v = (v - mean) / std;
    return y;
}

// -------------------------------------------------------------- glottis

struct GlottalParams {
    double open_quotient, return_quotient, tp_ratio;
    double jitter, shimmer, vibrato_hz, vibrato_depth, breath;
};

// LF-model glottal flow derivative + pitch-synchronous breath noise.
inline void glottal_source(const std::vector<double>& f0, const GlottalParams& p,
                           int sr, std::mt19937_64& rng,
                           std::vector<double>& pulse, std::vector<double>& breath) {
    const size_t n = f0.size();
    std::vector<double> drift = smooth_noise(n, 0.3, sr, rng);
    std::vector<double> jit = smooth_noise(n, 30.0, sr, rng);
    std::vector<double> shim = smooth_noise(n, 25.0, sr, rng);
    std::vector<double> vib_slow = smooth_noise(n, 0.2, sr, rng);

    std::normal_distribution<double> nd(0.0, 1.0);
    pulse.assign(n, 0.0);
    breath.assign(n, 0.0);

    double te = clampd(p.open_quotient, 0.2, 0.92);
    double tc = clampd(te + p.return_quotient, te + 0.02, 0.99);
    double tp = clampd(te * p.tp_ratio, 0.08, te - 0.02);
    double ratio = te / tp;
    double frac = ratio - std::floor(ratio);
    if (frac < 0.15 || frac > 0.45) tp = te / 2.38;
    tp = std::min(tp, te - 0.02);

    double wg = M_PI / tp;
    double tan_te = std::tan(wg * te);
    if (std::fabs(tan_te) < 0.05) tan_te = (tan_te < 0 ? -0.05 : 0.05);
    double alpha = -wg / tan_te;
    double e0 = -1.0 / (std::exp(alpha * te) * std::sin(wg * te));
    double d = std::max(tc - te, 1e-4);
    double delta = 3.5 / d;
    double exp_te = std::exp(-delta * d);

    double phase = 0.0;
    for (size_t i = 0; i < n; i++) {
        double t = double(i) / sr;
        double f0i = f0[i] * (1.0 + 0.02 * drift[i] + p.jitter * jit[i] +
                              p.vibrato_depth *
                                  std::sin(2.0 * M_PI * p.vibrato_hz * t + 6.0 * vib_slow[i]));
        f0i = std::max(f0i, 20.0);
        phase += f0i / sr;
        phase -= std::floor(phase);
        double pr = phase;

        double v;
        if (pr < te) {
            v = e0 * std::exp(alpha * pr) * std::sin(wg * pr);
        } else if (pr < tc) {
            v = -1.0 * (std::exp(-delta * (pr - te)) - exp_te) / (1.0 - exp_te);
        } else {
            v = 0.0;
        }
        pulse[i] = v * (1.0 + p.shimmer * shim[i]);
        double openness = clampd(std::fabs(v) / 1.5, 0.0, 1.0);
        breath[i] = nd(rng) * (0.25 + 0.75 * openness) * p.breath;
    }
}

// ------------------------------------------------------------------ tract

struct Biquad {
    // y = b0*x + b1*x1 + b2*x2 - a1*y1 - a2*y2
    double b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0;
    double x1 = 0, x2 = 0, y1 = 0, y2 = 0;

    double process(double x) {
        double y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1; x1 = x; y2 = y1; y1 = y;
        return y;
    }
    void reset() { x1 = x2 = y1 = y2 = 0.0; }
};

// 2-pole resonator with unity peak gain (Klatt).
inline void set_pole(Biquad& q, double freq, double bw, int sr) {
    double r = std::exp(-M_PI * bw / sr);
    double th = 2.0 * M_PI * freq / sr;
    double b = 2.0 * r * std::cos(th);
    double c = -r * r;
    q.b0 = 1.0 - b - c;
    q.b1 = q.b2 = 0.0;
    q.a1 = -b;
    q.a2 = -c;  // denominator 1 - b z^-1 + r^2 z^-2 (stable)
}

// 2-zero antiresonator (nasal side branch).
inline void set_zero(Biquad& q, double freq, double bw, int sr) {
    double r = std::exp(-M_PI * bw / sr);
    double th = 2.0 * M_PI * freq / sr;
    double b = 2.0 * r * std::cos(th);
    double c = -r * r;
    q.b0 = 1.0; q.b1 = -b; q.b2 = c;
    q.a1 = q.a2 = 0.0;
}

// --------------------------------------------------------------- phonemes

enum class Kind { V, N, L, F, S };

struct Phone {
    std::string name;
    Kind kind;
    double dur = 0.1;
    bool stress = false;
    std::array<double, 4> formants{};   // start target
    bool has_end = false;
    std::array<double, 4> end_formants{};
    double nasal = 0.0;
    bool voiced = true;
    std::array<double, 3> noise{};      // center, bw, amp
    std::array<double, 2> burst{};      // center, bw
    double aspiration = 0.0;
    double f0 = 0.0;                    // assigned by prosody
    double asp_dur = 0.0;
    double fric_tail = 0.0;
};

inline const std::unordered_set<std::string>& voiced_set() {
    static const std::unordered_set<std::string> s(kVoiced.begin(), kVoiced.end());
    return s;
}

inline const std::unordered_set<std::string>& vowel_set() {
    static const std::unordered_set<std::string> s = [] {
        std::unordered_set<std::string> t;
        for (const auto& v : kVowels) t.insert(v.name);
        return t;
    }();
    return s;
}

inline Phone make_phone(const std::string& name_in, bool stress, double tract_scale) {
    std::string name = name_in;
    std::transform(name.begin(), name.end(), name.begin(), ::toupper);
    auto scale = [&](const std::array<double, 4>& f) {
        return std::array<double, 4>{f[0] * tract_scale, f[1] * tract_scale,
                                     f[2] * tract_scale, f[3] * tract_scale};
    };

    for (const auto& v : kVowels) {
        if (v.name == name) {
            Phone p;
            p.name = name; p.kind = Kind::V; p.dur = v.dur; p.stress = stress;
            p.formants = scale({v.f[0], v.f[1], v.f[2], v.f[3]});
            auto it = kDiphthongEnd.find(name);
            if (it != kDiphthongEnd.end()) {
                p.has_end = true;
                p.end_formants = scale(it->second);
                p.dur = 0.17;
            }
            return p;
        }
    }
    if (kNasals.count(name)) {
        Phone p;
        p.name = name; p.kind = Kind::N; p.dur = kBaseDur.at("N"); p.stress = stress;
        p.formants = scale(kNasals.at(name));
        p.nasal = 1.0; p.voiced = true;
        return p;
    }
    if (kLiquids.count(name)) {
        Phone p;
        p.name = name; p.kind = Kind::L; p.dur = kBaseDur.at("L"); p.stress = stress;
        p.formants = scale(kLiquids.at(name));
        p.voiced = true;
        return p;
    }
    for (const auto& f : kFricatives) {
        if (f.name == name) {
            Phone p;
            p.name = name; p.kind = Kind::F; p.dur = kBaseDur.at("F"); p.stress = stress;
            p.voiced = voiced_set().count(name) > 0;
            p.noise = {f.center * tract_scale, f.bw, f.amp};
            return p;
        }
    }
    for (const auto& s : kStops) {
        if (s.name == name) {
            Phone p;
            p.name = name; p.kind = Kind::S; p.dur = kBaseDur.at("closure");
            p.voiced = voiced_set().count(name) > 0;
            p.burst = {s.burst_center * tract_scale, s.burst_bw};
            p.aspiration = s.asp / 1000.0;
            return p;
        }
    }
    if (name == "JH") {
        Phone p;
        p.name = name; p.kind = Kind::S; p.dur = 0.05; p.voiced = true;
        p.burst = {2800 * tract_scale, 1800};
        p.noise = {3000 * tract_scale, 1800, 0.35};
        p.fric_tail = 0.06;
        return p;
    }
    throw std::invalid_argument("unknown phoneme: " + name);
}

// -------------------------------------------------------------------- g2p

inline const std::string kVowelLetters = "aeiouy";
inline const std::vector<std::string> kUnstressedPrefixes = {
    "dis", "con", "pro", "pre", "sub", "un", "re", "be", "de", "en", "ex", "in", "a"};

inline bool ends_voiced(const std::vector<std::string>& phones) {
    static const std::unordered_set<std::string> v = {
        "B", "D", "G", "V", "Z", "ZH", "DH", "M", "N", "NG", "L", "R", "W", "Y",
        "AA", "AO", "OW", "UW", "ER", "AH", "AY", "AW", "OY", "EY", "AE", "EH", "IH", "IY"};
    return !phones.empty() && v.count(phones.back()) > 0;
}

inline std::vector<std::string> apply_rules(const std::string& w) {
    std::vector<std::string> phones;
    size_t i = 0, n = w.size();
    auto c2 = [&](size_t p) { return w.substr(p, 2); };
    auto c3 = [&](size_t p) { return w.substr(p, 3); };

    while (i < n) {
        char c = w[i];
        std::string cc2 = c2(i), cc3 = c3(i);
        char nxt = i + 1 < n ? w[i + 1] : '\0';
        char prev = i > 0 ? w[i - 1] : '\0';

        if (cc3 == "igh") { phones.push_back("AY"); i += 3; continue; }
        if (cc3 == "tch") { phones.push_back("CH"); i += 3; continue; }
        if (cc3 == "sch") { phones.push_back("S"); phones.push_back("K"); i += 2; continue; }
        if (cc3 == "ough" && i + 4 == n) { phones.push_back("OW"); i += 4; continue; }
        if (cc2 == "tion") { phones.push_back("SH"); phones.push_back("AX"); phones.push_back("N"); i += 4; continue; }
        if (cc2 == "sion") {
            bool z = (prev == 's');
            phones.push_back(z ? "ZH" : "SH"); phones.push_back("AX"); phones.push_back("N");
            i += 4; continue;
        }
        if (cc2 == "ing" && i + 3 == n) { phones.push_back("IH"); phones.push_back("NG"); i += 3; continue; }
        if (cc2 == "sh") { phones.push_back("SH"); i += 2; continue; }
        if (cc2 == "ch") { phones.push_back("CH"); i += 2; continue; }
        if (cc2 == "ph") { phones.push_back("F"); i += 2; continue; }
        if (cc2 == "th") {
            bool voiced_th = (i == 0 && (nxt == 'e' || nxt == 'i' || nxt == 'y') &&
                              w != "thin" && w != "think" && w != "thing" && w != "thick" && w != "thief");
            phones.push_back(voiced_th ? "DH" : "TH");
            i += 2; continue;
        }
        if (cc2 == "ck") { phones.push_back("K"); i += 2; continue; }
        if (cc2 == "ng" && i + 2 == n) { phones.push_back("NG"); i += 2; continue; }
        if (cc2 == "nk") { phones.push_back("NG"); phones.push_back("K"); i += 2; continue; }
        if (cc2 == "qu") { phones.push_back("K"); phones.push_back("W"); i += 2; continue; }
        if (cc2 == "wh") { phones.push_back("W"); i += 2; continue; }
        if (cc2 == "gh") { if (i == 0) phones.push_back("G"); i += 2; continue; }
        if (cc2 == "kn" && i == 0) { phones.push_back("N"); i += 2; continue; }
        if (cc2 == "wr" && i == 0) { phones.push_back("R"); i += 2; continue; }
        if (cc2 == "ps" && i == 0) { phones.push_back("S"); i += 2; continue; }
        if (cc2 == "gn" && i == 0) { phones.push_back("N"); i += 2; continue; }
        if (cc2 == "mb" && i + 2 == n) { phones.push_back("M"); i += 2; continue; }
        if ((c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u') && nxt == 'r') {
            char after = i + 2 < n ? w[i + 2] : '\0';
            bool after_vowel = after && kVowelLetters.find(after) != std::string::npos;
            if (after && !after_vowel) {
                const char* rc = c == 'a' ? "AA" : (c == 'o' ? "AO" : "ER");
                phones.push_back(rc); phones.push_back("R");
                i += 2; continue;
            }
        }
        if (cc2 == "ee" || cc2 == "ea") { phones.push_back("IY"); i += 2; continue; }
        if (cc2 == "oo") { phones.push_back("UW"); i += 2; continue; }
        if (cc2 == "ou" || cc2 == "ow") {
            bool final_ow = cc2 == "ow" && i + 2 == n;
            phones.push_back(final_ow ? "OW" : "AW"); i += 2; continue;
        }
        if (cc2 == "oi" || cc2 == "oy") { phones.push_back("OY"); i += 2; continue; }
        if (cc2 == "ai" || cc2 == "ay" || cc2 == "ei" || cc2 == "ey") { phones.push_back("EY"); i += 2; continue; }
        if (cc2 == "oa") { phones.push_back("OW"); i += 2; continue; }
        if (cc2 == "au" || cc2 == "aw") { phones.push_back("AO"); i += 2; continue; }
        if (cc2 == "ie") { phones.push_back("IY"); i += 2; continue; }
        if (cc2 == "eu" || cc2 == "ew" || cc2 == "ue" || cc2 == "ui") {
            phones.push_back("Y"); phones.push_back("UW"); i += 2; continue;
        }
        if (c == 'y') {
            bool final = (i + 1 == n);
            bool initial_cons = (i == 0) && nxt && kVowelLetters.find(nxt) == std::string::npos;
            phones.push_back(final || initial_cons ? "IY" : "IH");
            i += 1; continue;
        }
        if (c == 'e') {
            if (i + 1 == n && w.size() > 2) { i += 1; continue; }
            phones.push_back("EH"); i += 1; continue;
        }
        if (c == 'a') {
            bool final = (i + 1 == n && w.size() > 2);
            phones.push_back(final ? "EY" : "AE"); i += 1; continue;
        }
        if (c == 'i') {
            if (nxt == 'n' && i + 2 == n && w.size() > 3) {
                phones.push_back("AX"); phones.push_back("N"); i += 1; continue;
            }
            bool final = (i + 1 == n && w.size() > 2);
            phones.push_back(final ? "IY" : "IH"); i += 1; continue;
        }
        if (c == 'o') {
            bool final = (i + 1 == n && w.size() > 2);
            phones.push_back(final ? "OW" : "AA"); i += 1; continue;
        }
        if (c == 'u') { phones.push_back("AH"); i += 1; continue; }
        if (c == 'c') {
            bool soft = nxt && (nxt == 'e' || nxt == 'i' || nxt == 'y');
            phones.push_back(soft ? "S" : "K"); i += 1; continue;
        }
        if (c == 'g') {
            bool soft = nxt && (nxt == 'e' || nxt == 'i' || nxt == 'y');
            bool hard = (w == "get" || w == "give" || w == "girl" || w == "together");
            phones.push_back(soft && !hard ? "JH" : "G"); i += 1; continue;
        }
        if (c == 'x') { phones.push_back("K"); phones.push_back("S"); i += 1; continue; }
        if (c == 'j') { phones.push_back("JH"); i += 1; continue; }
        if (c == 's') {
            bool z = (i + 1 == n && ends_voiced(phones));
            phones.push_back(z ? "Z" : "S"); i += 1; continue;
        }
        if (c == 'z') { phones.push_back("Z"); i += 1; continue; }
        if (c == 'h') { phones.push_back("HH"); i += 1; continue; }
        if (c == 'w') { phones.push_back("W"); i += 1; continue; }
        if (c == 'l') {
            if (i + 2 == n && nxt == 'e' && prev &&
                kVowelLetters.find(prev) == std::string::npos) {
                phones.push_back("AX"); phones.push_back("L"); i += 2; continue;
            }
            phones.push_back("L"); i += 1; continue;
        }
        if (c == 'm') { phones.push_back("M"); i += 1; continue; }
        if (c == 'n') { phones.push_back("N"); i += 1; continue; }
        if (c == 'p') { phones.push_back("P"); i += 1; continue; }
        if (c == 'b') { phones.push_back("B"); i += 1; continue; }
        if (c == 't') { phones.push_back("T"); i += 1; continue; }
        if (c == 'd') { phones.push_back("D"); i += 1; continue; }
        if (c == 'k') { phones.push_back("K"); i += 1; continue; }
        if (c == 'f') { phones.push_back("F"); i += 1; continue; }
        if (c == 'v') { phones.push_back("V"); i += 1; continue; }
        if (c == 'r') { phones.push_back("R"); i += 1; continue; }
        i += 1;
    }
    return phones;
}

inline std::pair<std::vector<std::string>, int> word_to_phones(const std::string& word) {
    std::string w = word;
    std::transform(w.begin(), w.end(), w.begin(), ::tolower);
    // strip punctuation
    std::string clean;
    for (char c : w) {
        if (std::isalnum(static_cast<unsigned char>(c))) clean += c;
    }
    if (clean.empty()) return {{}, -1};

    std::vector<std::string> phones;
    auto it = kExceptions.find(w);
    if (it != kExceptions.end()) {
        phones = it->second;
    } else {
        phones = apply_rules(clean);
    }
    std::vector<int> vowels;
    for (size_t k = 0; k < phones.size(); k++) {
        if (vowel_set().count(phones[k])) vowels.push_back(int(k));
    }
    if (vowels.empty()) return {phones, -1};
    if (vowels.size() == 1) return {phones, vowels[0]};
    int idx = 0;
    for (const auto& pref : kUnstressedPrefixes) {
        if (w.rfind(pref, 0) == 0 && w.size() > pref.size() + 2) {
            size_t offset = pref.size();
            for (int k : vowels) {
                if (k >= 1 && size_t(k) >= offset / 2) { idx = k; break; }
            }
            break;
        }
    }
    return {phones, idx};
}

// ---------------------------------------------------------------- prosody

struct Token {
    Phone phone;
    double pause_after = 0.0;
    double clause_pos = 0.0;
    std::string final_kind;   // "", ".", "?", ",", ...
    double accent = 0.0;
};

inline bool is_clause_punct(const std::string& s) {
    return !s.empty() && s.find_first_of(".!?;:,") != std::string::npos &&
           s.find_first_not_of(".!?;:,") == std::string::npos;
}

inline std::vector<Token> parse_text(const std::string& text, double tract_scale) {
    std::vector<Token> tokens;

    // split into clauses alternating text / punctuation runs
    std::vector<std::pair<std::string, bool>> parts;  // (content, is_punct)
    std::string cur;
    bool cur_punct = false;
    auto flush = [&]() {
        if (!cur.empty()) { parts.push_back({cur, cur_punct}); cur.clear(); }
    };
    for (char c : text) {
        bool p = (std::string(".!?;:,").find(c) != std::string::npos);
        if (!cur.empty() && p != cur_punct) flush();
        cur_punct = p;
        cur += c;
    }
    flush();

    size_t i = 0;
    while (i < parts.size()) {
        if (parts[i].second) { i++; continue; }
        std::string clause = parts[i].first;
        std::string punct;
        if (i + 1 < parts.size() && parts[i + 1].second) {
            punct = parts[i + 1].first;
            i += 2;
        } else {
            i += 1;
        }

        // words
        std::vector<std::string> words;
        std::string word;
        for (char c : clause) {
            if (std::isalnum(static_cast<unsigned char>(c)) || c == '\'') {
                word += c;
            } else if (!word.empty()) {
                words.push_back(word); word.clear();
            }
        }
        if (!word.empty()) words.push_back(word);
        if (words.empty()) continue;
        size_t clause_len = words.size();

        for (size_t wi = 0; wi < words.size(); wi++) {
            auto [phones, stress_idx] = word_to_phones(words[wi]);
            bool content = words[wi].size() > 3;
            for (size_t pi = 0; pi < phones.size(); pi++) {
                Phone ph;
                try {
                    ph = make_phone(phones[pi], int(pi) == stress_idx, tract_scale);
                } catch (const std::invalid_argument&) {
                    continue;
                }
                Token tok;
                tok.phone = ph;
                tok.clause_pos = (double(wi) + 0.5) / clause_len;
                if (int(pi) == stress_idx && ph.kind == Kind::V && content) tok.accent = 1.0;
                if (wi == clause_len - 1 && pi == phones.size() - 1) {
                    if (punct == "." || punct == "!" || punct == "?") {
                        tok.pause_after = 0.30;
                        tok.final_kind = punct;
                    } else if (punct == "," || punct == ";" || punct == ":") {
                        tok.pause_after = 0.16;
                        tok.final_kind = punct;
                    }
                }
                tokens.push_back(tok);
            }
        }
        if (punct.empty() && i < parts.size() && !tokens.empty()) {
            tokens.back().pause_after = std::max(tokens.back().pause_after, 0.12);
        }
    }
    return tokens;
}

inline void assign_f0(std::vector<Token>& tokens, double base_f0, double pitch_range,
                      const struct EmotionDef& emo) {
    (void)pitch_range;
    for (auto& t : tokens) {
        double declination = 1.0 - 0.16 * t.clause_pos;
        double accent = 1.0 + 0.13 * t.accent * emo.accent_gain;
        double f0 = base_f0 * declination * accent;
        if (t.final_kind == "?") {
            f0 *= 1.0 + 0.20 * (1.0 - 0.5 * t.clause_pos);
        } else if (t.final_kind == "." || t.final_kind == "!") {
            f0 *= 0.92;
        } else if (t.final_kind == "," || t.final_kind == ";" || t.final_kind == ":") {
            f0 *= 1.03;
        }
        t.phone.f0 = f0;
    }
}

// centered moving average with reflected edges (scipy uniform_filter1d)
inline std::vector<double> moving_average(const std::vector<double>& x, int win) {
    if (win <= 1 || x.empty()) return x;
    int half = win / 2;
    long n = long(x.size());
    std::vector<double> y(x.size());
    for (long i = 0; i < n; i++) {
        double acc = 0.0;
        for (int k = -half; k <= half; k++) {
            long j = i + k;
            if (j < 0 || j >= n) j = std::labs(j) % (2 * n);  // reflect at edges
            if (j >= n) j = 2 * n - 1 - j;
            if (j < 0) j = 0;
            acc += x[size_t(j)];
        }
        y[size_t(i)] = acc / (2 * half + 1);
    }
    return y;
}

inline std::vector<double> f0_contour(const std::vector<Token>& tokens, double base_f0,
                                      double pitch_range, const struct EmotionDef& emo,
                                      double frame_s) {
    std::vector<double> targets;
    for (const auto& t : tokens) {
        int reps = std::max(1, int(std::lround((t.phone.dur + t.pause_after) / frame_s)));
        targets.insert(targets.end(), reps, t.phone.f0);
    }
    if (targets.empty()) return {};
    double span = pitch_range * emo.range_mult * base_f0 * 0.5;
    for (size_t k = 0; k < targets.size(); k++) {
        double wobble = span * 0.10 * std::sin(2.0 * M_PI * 0.9 * (k * frame_s) + 1.0);
        targets[k] += wobble;
    }
    int win = std::max(3, int(std::lround(0.05 / frame_s)) | 1);
    return moving_average(targets, win);
}

// -------------------------------------------------------------------- wav

bool write_wav(const std::string& path, const std::vector<float>& samples, int sr);

// ------------------------------------------------------------------ voice

struct VoiceConfig {
    std::string voice = "nova";
    std::string emotion = "neutral";
    uint64_t seed = 7;
    int sample_rate = 24000;
    double pitch = 1.0;
    double rate = 1.0;
};

class Voice {
public:
    explicit Voice(VoiceConfig cfg = {}) : cfg_(cfg) {
        bool found_v = false, found_e = false;
        for (const auto& v : kVoices) {
            if (cfg.voice == v.name) { profile_ = v; found_v = true; break; }
        }
        for (const auto& e : kEmotions) {
            if (cfg.emotion == e.name) { emo_ = e; found_e = true; break; }
        }
        if (!found_v) throw std::invalid_argument("unknown voice: " + cfg.voice);
        if (!found_e) throw std::invalid_argument("unknown emotion: " + cfg.emotion);
        rng_.seed(cfg.seed);
    }

    int sample_rate() const { return cfg_.sample_rate; }

    std::vector<float> speak(const std::string& text) {
        std::vector<Token> tokens;
        std::vector<double> f0;
        std::string t = text;
        // direct phoneme input: [HH AX L OW]
        if (!t.empty() && t.front() == '[' && t.back() == ']') {
            std::istringstream iss(t.substr(1, t.size() - 2));
            std::string name;
            while (iss >> name) {
                try {
                    Phone ph = make_phone(name, false, profile_.tract_scale);
                    if (vowel_set().count(ph.name)) { ph.dur = 0.16; ph.stress = true; }
                    Token tok; tok.phone = ph;
                    tok.phone.f0 = profile_.base_f0 * cfg_.pitch * emo_.pitch_mult;
                    tokens.push_back(tok);
                } catch (const std::invalid_argument&) { /* skip */ }
            }
            f0 = f0_contour(tokens, profile_.base_f0, profile_.pitch_range, emo_, kFrameS);
        } else {
            std::tie(tokens, f0) = plan(t);
        }
        if (tokens.empty()) return {};

        auto tracks = frame_tracks(tokens);
        size_t n_frames = tracks.f1.size();
        int frame_n = int(std::lround(kFrameS * cfg_.sample_rate));
        size_t n_samples = n_frames * size_t(frame_n);

        std::vector<double> f0u(n_samples, 0.0);
        for (size_t i = 0; i < n_samples; i++) {
            size_t fi = std::min(i / size_t(frame_n), f0.size() - 1);
            f0u[i] = f0[fi];
        }

        GlottalParams gp{profile_.oq, profile_.rq,
                         profile_.tp_ratio,
                         profile_.jitter * emo_.jitter_mult, profile_.shimmer,
                         profile_.vib_hz, profile_.vib_depth,
                         profile_.breath * emo_.breath_mult};
        std::vector<double> pulse, breath;
        glottal_source(f0u, gp, cfg_.sample_rate, rng_, pulse, breath);

        // spectral tilt: one-pole lowpass, corner 400 * 30^brightness
        double fc = 400.0 * std::pow(30.0, clampd(profile_.brightness + emo_.brightness_add, 0.0, 1.0));
        double ta = std::exp(-2.0 * M_PI * fc / cfg_.sample_rate);
        {
            double z = 0.0;
            for (auto& v : pulse) {
                z = ta * z + (1.0 - ta) * v;
                v = z;
            }
        }

        std::vector<double> exc_v(n_samples), exc_n(n_samples);
        for (size_t i = 0; i < n_samples; i++) {
            size_t fi = std::min(i / size_t(frame_n), n_frames - 1);
            exc_v[i] = pulse[i] * tracks.av[fi] + breath[i] * tracks.av[fi] * 0.8;
            exc_n[i] = white(rng_) * tracks.af[fi];
        }

        Biquad r[4], nasal_q, noise_q;
        std::vector<float> out(n_samples, 0.0f);
        double ts = profile_.tract_scale;
        for (size_t fi = 0; fi < n_frames; fi++) {
            double F[4] = {tracks.f1[fi], tracks.f2[fi], tracks.f3[fi], tracks.f4[fi]};
            double BW[4];
            const double base[4] = {65.0, 95.0, 140.0, 220.0};
            for (int k = 0; k < 4; k++) BW[k] = base[k] * (1.0 + F[k] / 4000.0);
            for (int k = 0; k < 4; k++) set_pole(r[k], F[k], BW[k], cfg_.sample_rate);
            size_t s = fi * size_t(frame_n);
            for (int j = 0; j < frame_n; j++) {
                double x = exc_v[s + size_t(j)];
                double v = x;
                for (auto& q : r) v = q.process(v);
                if (tracks.nasal[fi] > 0.5) {
                    set_zero(nasal_q, 500.0 * ts, 300.0, cfg_.sample_rate);
                    v = nasal_q.process(v);
                }
                set_pole(noise_q, tracks.nfc[fi], tracks.nbw[fi], cfg_.sample_rate);
                double h = noise_q.process(exc_n[s + size_t(j)]);
                out[s + size_t(j)] = float(v + h);
            }
        }

        // DC block (one-pole highpass 60 Hz)
        {
            double a = std::exp(-2.0 * M_PI * 60.0 / cfg_.sample_rate);
            double xm1 = 0.0, ym1 = 0.0;
            for (auto& v : out) {
                double x = double(v);
                double y = x - xm1 + a * ym1;
                xm1 = x; ym1 = y;
                v = float(y);
            }
        }

        // normalize to 0.55, soft clip, normalize to 0.82
        double pre_peak = 0.0;
        for (float v : out) pre_peak = std::max(pre_peak, std::fabs(double(v)));
        if (pre_peak > 1e-9) {
            for (auto& v : out) v = float(double(v) / pre_peak * 0.55);
        }
        for (auto& v : out) v = float(std::tanh(1.25 * double(v)));
        double peak = 0.0;
        for (float v : out) peak = std::max(peak, std::fabs(double(v)));
        if (peak > 1e-9) {
            for (auto& v : out) v = float(double(v) / peak * 0.82);
        }
        return out;
    }

    bool speak_to_wav(const std::string& text, const std::string& path) const {
        auto copy = *this;
        return write_wav(path, copy.speak(text), cfg_.sample_rate);
    }

private:
    std::normal_distribution<double> white{0.0, 1.0};

    struct Tracks {
        std::vector<double> f1, f2, f3, f4, av, af, nfc, nbw, nasal;
    };

    std::pair<std::vector<Token>, std::vector<double>> plan(const std::string& text) {
        std::vector<Token> tokens = parse_text(text, profile_.tract_scale);
        if (tokens.empty()) return {tokens, {}};
        double rate = profile_.rate * cfg_.rate;
        for (auto& t : tokens) {
            Phone& p = t.phone;
            if (p.kind == Kind::V) {
                p.dur *= (p.stress ? 1.25 : 1.0);
                if (!t.final_kind.empty()) p.dur *= 1.35;
            }
            p.dur *= rate * emo_.rate_mult;
            p.asp_dur = p.aspiration > 0 ? p.aspiration / rate : 0.0;
        }
        double base_f0 = profile_.base_f0 * cfg_.pitch * emo_.pitch_mult;
        assign_f0(tokens, base_f0, profile_.pitch_range, emo_);
        std::vector<double> f0 = f0_contour(tokens, base_f0, profile_.pitch_range, emo_, kFrameS);
        return {tokens, f0};
    }

    Tracks frame_tracks(const std::vector<Token>& tokens) {
        struct Row { const Token* t; int reps; int extra; };
        std::vector<Row> rows;
        size_t n_frames = 0;
        for (const auto& t : tokens) {
            int reps = std::max(1, int(std::lround((t.phone.dur + t.pause_after) / kFrameS)));
            int extra = 0;
            if (t.phone.kind == Kind::S) {
                extra += std::max(1, int(std::lround(0.012 / kFrameS)));
                if (t.phone.asp_dur > 0) {
                    extra += std::max(1, int(std::lround(t.phone.asp_dur / kFrameS)));
                }
            }
            rows.push_back({&t, reps, extra});
            n_frames += size_t(reps + extra);
        }

        Tracks T;
        T.f1.assign(n_frames, 500.0); T.f2.assign(n_frames, 1500.0);
        T.f3.assign(n_frames, 2500.0); T.f4.assign(n_frames, 3400.0);
        T.av.assign(n_frames, 0.0); T.af.assign(n_frames, 0.0);
        T.nfc.assign(n_frames, 4000.0); T.nbw.assign(n_frames, 2000.0);
        T.nasal.assign(n_frames, 0.0);

        size_t k = 0;
        for (const auto& row : rows) {
            const Phone& p = row.t->phone;
            int reps = row.reps;
            if (p.has_end) {
                for (int j = 0; j < reps; j++) {
                    double g = reps > 1 ? double(j) / (reps - 1) : 0.0;
                    T.f1[k + j] = p.formants[0] + (p.end_formants[0] - p.formants[0]) * g;
                    T.f2[k + j] = p.formants[1] + (p.end_formants[1] - p.formants[1]) * g;
                    T.f3[k + j] = p.formants[2] + (p.end_formants[2] - p.formants[2]) * g;
                    T.f4[k + j] = p.formants[3] + (p.end_formants[3] - p.formants[3]) * g;
                }
            } else {
                for (int j = 0; j < reps; j++) {
                    T.f1[k + j] = p.formants[0]; T.f2[k + j] = p.formants[1];
                    T.f3[k + j] = p.formants[2]; T.f4[k + j] = p.formants[3];
                }
            }
            auto fill = [&](std::vector<double>& v, double val) {
                for (int j = 0; j < reps; j++) v[k + j] = val;
            };
            switch (p.kind) {
                case Kind::V: fill(T.av, 1.0); break;
                case Kind::N: fill(T.av, 0.65); fill(T.nasal, 1.0); break;
                case Kind::L: fill(T.av, 0.7); break;
                case Kind::F:
                    fill(T.af, p.noise[2] * emo_.intensity);
                    fill(T.nfc, p.noise[0]); fill(T.nbw, p.noise[1]);
                    if (p.voiced) fill(T.av, 0.12);
                    break;
                case Kind::S: {
                    if (p.voiced) {
                        fill(T.av, 0.05);
                        for (int j = 0; j < reps; j++) T.f1[k + j] = 150.0;
                    }
                    int n_burst = std::max(1, int(std::lround(0.012 / kFrameS)));
                    size_t b1 = std::min(k + size_t(reps) + size_t(n_burst), n_frames);
                    for (size_t j = k + size_t(reps); j < b1; j++) {
                        T.af[j] = 0.9 * emo_.intensity;
                        T.nfc[j] = p.burst[0]; T.nbw[j] = p.burst[1];
                    }
                    if (p.asp_dur > 0) {
                        size_t a0 = b1;
                        size_t a1 = std::min(a0 + size_t(std::max(1, int(std::lround(p.asp_dur / kFrameS)))), n_frames);
                        for (size_t j = a0; j < a1; j++) {
                            T.af[j] = 0.30 * emo_.intensity;
                            T.nfc[j] = 1600.0; T.nbw[j] = 2400.0;
                        }
                    }
                    break;
                }
            }
            int pause_frames = std::max(0, reps - std::max(1, int(std::lround(p.dur / kFrameS))));
            if (pause_frames) {
                size_t p0 = k + reps - size_t(pause_frames);
                for (size_t j = p0; j < k + size_t(reps); j++) {
                    T.av[j] = 0.0; T.af[j] = 0.0;
                }
            }
            k += size_t(reps + row.extra);
        }
        coarticulate(T);
        return T;
    }

    void coarticulate(Tracks& T) {
        double a = std::exp(-kFrameS / 0.018);
        auto smooth = [&](std::vector<double>& x) {
            std::vector<double> y(x.size());
            double acc = x[0];
            for (size_t i = 1; i < x.size(); i++) {
                acc = a * acc + (1 - a) * x[i];
                y[i] = acc;
            }
            acc = y.back();
            for (long i = long(x.size()) - 2; i >= 0; i--) {
                acc = a * acc + (1 - a) * y[size_t(i)];
                y[size_t(i)] = acc;
            }
            x = y;
        };
        smooth(T.f1); smooth(T.f2); smooth(T.f3); smooth(T.f4);
    }

    VoiceConfig cfg_;
    VoiceDef profile_{};
    EmotionDef emo_{};
    std::mt19937_64 rng_;
};

// -------------------------------------------------------------------- wav

inline bool write_wav(const std::string& path, const std::vector<float>& samples, int sr) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t data_len = uint32_t(samples.size() * 2);
    uint32_t chunk = 36 + data_len;
    auto w16 = [&](uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };
    auto w32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    f.write("RIFF", 4); w32(chunk); f.write("WAVE", 4);
    f.write("fmt ", 4); w32(16); w16(1); w16(1); w32(uint32_t(sr));
    w32(uint32_t(sr * 2)); w16(2); w16(16);
    f.write("data", 4); w32(data_len);
    for (float v : samples) {
        double x = clampd(double(v), -1.0, 1.0);
        int16_t pcm = int16_t(std::lround(x * 32767.0));
        w16(uint16_t(pcm));
    }
    return bool(f);
}

}  // namespace vf
