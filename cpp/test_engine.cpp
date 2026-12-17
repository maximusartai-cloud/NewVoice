// VocalFolds C++ test suite: no external deps.
// Build & run:  g++ -std=c++17 -O2 -Wall -o test_engine test_engine.cpp && ./test_engine
#include <chrono>
#include <complex>
#include <limits>
#include <tuple>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "vocalfolds.hpp"

using namespace vf;

static int passed = 0, failed = 0;

static void check(bool ok, const std::string& name, const std::string& detail = "") {
    if (ok) { passed++; std::printf("  [PASS] %s %s\n", name.c_str(), detail.c_str()); }
    else { failed++; std::printf("  [FAIL] %s %s\n", name.c_str(), detail.c_str()); }
}

static double rms(const std::vector<float>& x) {
    if (x.empty()) return 0.0;
    double s = 0;
    for (float v : x) s += double(v) * double(v);
    return std::sqrt(s / x.size());
}

static double peak(const std::vector<float>& x) {
    double p = 0;
    for (float v : x) p = std::max(p, std::fabs(double(v)));
    return p;
}

// LPC pole estimation: Levinson-Durbin + Durand-Kerner root finding.
// Returns pole frequencies (Hz) for poles inside the unit circle.
static std::vector<double> lpc_poles(const std::vector<float>& x, int sr, double fmax = 5500.0) {
    size_t seg_n = x.size() / 2;
    size_t off = x.size() / 4;
    int order = 2 + sr / 1000;
    if (seg_n < size_t(4 * order)) return {};
    std::vector<double> seg(seg_n);
    for (size_t i = 0; i < seg_n; i++) seg[i] = x[off + i];
    for (size_t i = 0; i < seg_n; i++) {
        double w = 0.5 - 0.5 * std::cos(2 * M_PI * double(i) / (seg_n - 1));
        seg[i] *= w;
    }
    for (size_t i = seg_n; i > 1; i--) seg[i - 1] -= 0.97 * seg[i - 2];  // pre-emphasis
    std::vector<double> r(order + 1, 0.0);
    for (int k = 0; k <= order; k++) {
        double s = 0;
        for (size_t i = 0; i + k < seg_n; i++) s += seg[i] * seg[i + k];
        r[k] = s;
    }
    // Levinson-Durbin -> prediction coefficients a[1..p]
    std::vector<double> a(order + 1, 0.0);
    double E = r[0];
    for (int i = 1; i <= order; i++) {
        double acc = r[i];
        for (int j = 1; j < i; j++) acc -= a[j] * r[i - j];
        double kpar = acc / E;
        std::vector<double> anew = a;
        anew[i] = kpar;
        for (int j = 1; j < i; j++) anew[j] = a[j] - kpar * a[i - j];
        a = anew;
        E *= (1.0 - kpar * kpar);
        if (E <= 0) return {};
    }
    // polynomial A(z) = 1 - a1 z - ... - ap z^p, complex coeffs
    using cd = std::complex<double>;
    std::vector<cd> poly(order + 1);
    poly[0] = cd(1.0, 0.0);
    for (int k = 1; k <= order; k++) poly[k] = cd(-a[k], 0.0);

    // Aberth-Ehrlich simultaneous root finding (robust for large-coefficient
    // LPC polynomials where plain Durand-Kerner diverges; verified vs np.roots)
    std::vector<cd> roots(order);
    for (int i = 0; i < order; i++) {
        double ang = 2.0 * M_PI * (double(i) / order + 0.25 / order);
        roots[size_t(i)] = cd(std::cos(ang), std::sin(ang));
    }
    auto eval = [&](const cd& z) {
        cd v(0.0, 0.0);
        for (int k = order; k >= 0; k--) v = v * z + poly[size_t(k)];
        return v;
    };
    auto eval_deriv = [&](const cd& z) {
        cd v(0.0, 0.0);
        for (int k = order; k >= 1; k--) v = v * z + cd(double(k), 0.0) * poly[size_t(k)];
        return v;
    };
    for (int it = 0; it < 500; it++) {
        double maxdiff = 0.0;
        std::vector<cd> updated = roots;
        for (int i = 0; i < order; i++) {
            cd P = eval(roots[size_t(i)]);
            cd Pp = eval_deriv(roots[size_t(i)]);
            cd sum(0.0, 0.0);
            for (int j = 0; j < order; j++) {
                if (j == i) continue;
                sum += cd(1.0, 0.0) / (roots[size_t(i)] - roots[size_t(j)]);
            }
            cd den = Pp - P * sum;
            if (std::abs(den) < 1e-30) continue;
            cd delta = P / den;
            if (!std::isfinite(delta.real()) || !std::isfinite(delta.imag())) continue;
            updated[size_t(i)] = roots[size_t(i)] - delta;
            maxdiff = std::max(maxdiff, std::abs(delta));
        }
        roots = updated;
        if (maxdiff < 1e-12) break;
    }
    std::vector<double> freqs;
    for (const auto& z : roots) {
        // [1, -a] convention stores reciprocal roots; only the angle matters
        double mag = std::abs(z);
        if (mag > 0.5 && mag < 1.2) {
            double f = std::abs(std::arg(z)) * sr / (2 * M_PI);
            if (f > 150.0 && f < fmax) freqs.push_back(f);
        }
    }
    std::sort(freqs.begin(), freqs.end());
    return freqs;
}

// median f0 via autocorrelation over frames
static double median_f0(const std::vector<float>& x, int sr, double fmin = 70, double fmax = 400) {
    int frame = int(0.04 * sr), hop = int(0.02 * sr);
    int lag_min = int(sr / fmax), lag_max = int(sr / fmin);
    std::vector<double> f0s;
    for (int start = int(x.size()) / 4; start + frame < 3 * int(x.size()) / 4; start += hop) {
        std::vector<double> seg(frame);
        double e = 0;
        for (int i = 0; i < frame; i++) { seg[i] = x[start + i]; e += seg[i] * seg[i]; }
        if (std::sqrt(e / frame) < 0.02) continue;
        double mean = 0;
        for (double v : seg) mean += v;
        mean /= frame;
        for (double& v : seg) v -= mean;
        std::vector<double> ac(lag_max, 0.0);
        double e0 = 0;
        for (int i = 0; i < frame; i++) e0 += seg[i] * seg[i];
        if (e0 <= 0) continue;
        for (int lag = 0; lag < lag_max; lag++) {
            double s = 0;
            for (int i = 0; i + lag < frame; i++) s += seg[i] * seg[i + lag];
            ac[lag] = s / e0;
        }
        int best = lag_min;
        for (int lag = lag_min; lag < lag_max; lag++) {
            if (ac[lag] > ac[best]) best = lag;
        }
        if (ac[best] > 0.35) f0s.push_back(double(sr) / best);
    }
    if (f0s.empty()) return 0.0;
    std::sort(f0s.begin(), f0s.end());
    return f0s[f0s.size() / 2];
}

// count distinct low-energy regions
static int low_energy_gaps(const std::vector<float>& x, int sr, double win_s = 0.04) {
    int win = int(win_s * sr);
    int gaps = 0;
    bool prev = false;
    for (size_t i = 0; i + win <= x.size(); i += win) {
        double e = 0;
        for (int j = 0; j < win; j++) e += double(x[i + j]) * x[i + j];
        bool silent = std::sqrt(e / win) < 0.02;
        if (silent && !prev) gaps++;
        prev = silent;
    }
    return gaps;
}

// LPC envelope distinct resonance near a target (Durbin recursion on autocorr)
static bool resonance_near(const std::vector<float>& x, int sr, double target,
                           double tol_hz, double* found) {
    size_t seg_n = x.size() / 2;
    size_t off = x.size() / 4;
    int order = 2 + sr / 1000;
    std::vector<double> seg(seg_n);
    for (size_t i = 0; i < seg_n; i++) seg[i] = x[off + i];
    for (size_t i = 0; i < seg_n; i++) {
        double w = 0.5 - 0.5 * std::cos(2 * M_PI * double(i) / (seg_n - 1));
        seg[i] *= w;
    }
    for (size_t i = seg_n; i > 1; i--) seg[i - 1] -= 0.97 * seg[i - 2];  // pre-emphasis
    std::vector<double> r(order + 1, 0.0);
    for (int k = 0; k <= order; k++) {
        double s = 0;
        for (size_t i = 0; i + k < seg_n; i++) s += seg[i] * seg[i + k];
        r[k] = s;
    }
    // Levinson-Durbin
    std::vector<double> a(order + 1, 0.0);
    a[0] = 1.0;
    double E = r[0];
    for (int i = 1; i <= order; i++) {
        double acc = r[i];
        for (int j = 1; j < i; j++) acc -= a[j] * r[i - j];
        double kpar = acc / E;
        std::vector<double> anew = a;
        anew[i] = kpar;
        for (int j = 1; j < i; j++) anew[j] = a[j] - kpar * a[i - j];
        a = anew;
        E *= (1.0 - kpar * kpar);
        if (E <= 0) return false;
    }
    // envelope 1/|A(e^jw)|, local maxima
    const int N = 8192;
    int lo_bin = int(150.0 / sr * 2 * N), hi_bin = int(5500.0 / sr * 2 * N);
    std::vector<double> H(hi_bin);
    for (int b = 0; b < hi_bin; b++) {
        double w = M_PI * double(b) / N;
        double re = 0, im = 0;
        // A(z) = 1 - a1 z^-1 - ... - ap z^-p  (Levinson gives predictor coeffs)
        for (int k = 0; k <= order; k++) {
            double c = (k == 0) ? 1.0 : -a[k];
            re += c * std::cos(k * w);
            im -= c * std::sin(k * w);
        }
        H[b] = 1.0 / std::max(std::sqrt(re * re + im * im), 1e-12);
    }
    const int SMOOTH = 11;
    std::vector<double> Hs(hi_bin, 0.0);
    for (int b = 0; b < hi_bin; b++) {
        double s = 0; int cnt = 0;
        for (int k = -SMOOTH / 2; k <= SMOOTH / 2; k++) {
            int j = b + k;
            if (j < 0 || j >= hi_bin) continue;
            s += H[j]; cnt++;
        }
        Hs[b] = s / cnt;
    }
    int target_bin = int(target / sr * 2 * N);
    int tol_bin = int(tol_hz / sr * 2 * N);
    int blo = std::max(lo_bin + 2, target_bin - tol_bin);
    int bhi = std::min(hi_bin - 2, target_bin + tol_bin);
    int best = -1;
    for (int b = blo; b <= bhi; b++) {
        if (Hs[b] > Hs[b - 1] && Hs[b] >= Hs[b + 1]) {
            if (best < 0 || Hs[b] > Hs[best]) best = b;
        }
    }
    if (best < 0) return false;
    // distinct: peak >= 2.0x the valley between it and the strongest other peak
    int other = 0;
    for (int b = lo_bin + 2; b < hi_bin - 2; b++) {
        if (b >= blo && b <= bhi) continue;
        if (Hs[b] > Hs[b - 1] && Hs[b] >= Hs[b + 1]) {
            if (!other || Hs[b] > Hs[other]) other = b;
        }
    }
    double valley = Hs[best];
    if (other) {
        int a1 = std::min(best, other), a2 = std::max(best, other);
        valley = Hs[a1];
        for (int b = a1; b <= a2; b++) valley = std::min(valley, Hs[b]);
    }
    *found = double(best) * sr / (2.0 * N);
    return Hs[best] >= 2.0 * std::max(valley, 1e-9);
}

int main() {
    const int SR = 24000;
    const std::string sentence = "Hello world, I am a real voice.";

    std::printf("output sanity\n");
    for (const auto& vdef : kVoices) {
        VoiceConfig cfg; cfg.voice = vdef.name; cfg.seed = 7;
        Voice v(cfg);
        auto x = v.speak(sentence);
        double dur = x.size() / double(SR);
        double pk = peak(x), rm = rms(x);
        bool finite = true;
        for (float f : x) if (!std::isfinite(f)) finite = false;
        check(finite, std::string(vdef.name) + ": finite");
        check(dur >= 1.5 && dur <= 4.5, std::string(vdef.name) + ": duration 1.5-4.5s", "(" + std::to_string(dur).substr(0, 5) + "s)");
        check(pk >= 0.7 && pk <= 0.83, std::string(vdef.name) + ": peak ~0.82 no clipping");
        check(rm > 0.05, std::string(vdef.name) + ": has energy");
        check(pk / rm >= 2.5 && pk / rm <= 9.0, std::string(vdef.name) + ": crest 2.5-9");
    }

    std::printf("determinism\n");
    {
        VoiceConfig c; c.seed = 7;
        auto a = Voice(c).speak(sentence);
        auto b = Voice(c).speak(sentence);
        c.seed = 8;
        auto d = Voice(c).speak(sentence);
        bool same = a == b, diff = a != d;
        check(same, "same seed identical");
        check(diff, "different seed differs");
    }

    std::printf("formant accuracy (LPC poles vs targets)\n");
    {
        double scale = 1.16;
        const char* phones[] = {"IY", "AA", "UW", "EH", "AE", "OW", "AH", "ER"};
        for (const char* ph : phones) {
            const VowelDef* def = nullptr;
            for (const auto& v : kVowels) if (v.name == ph) def = &v;
            double t1 = def->f[0] * scale, t2 = def->f[1] * scale;
            VoiceConfig c; c.seed = 3;
            std::string s = std::string("[") + ph + " " + ph + " " + ph + "]";
            auto x = Voice(c).speak(s);
            auto F = lpc_poles(x, SR);
            bool ok = F.size() >= 2;
            double f1 = 0, f2 = 0;
            if (ok) {
                f1 = *std::min_element(F.begin(), F.end(),
                     [&](double a, double b) { return std::fabs(a - t1) < std::fabs(b - t1); });
                f2 = *std::min_element(F.begin(), F.end(),
                     [&](double a, double b) { return std::fabs(a - t2) < std::fabs(b - t2); });
                ok = std::fabs(f1 - t1) / t1 < 0.20 && std::fabs(f2 - t2) / t2 < 0.22;
            }
            char buf[128];
            std::snprintf(buf, sizeof(buf), "(F1 %.0f vs %.0f, F2 %.0f vs %.0f)", f1, t1, f2, t2);
            check(ok, std::string(ph) + ": F1/F2 on target", buf);
        }
    }

    std::printf("pitch accuracy\n");
    {
        struct { const char* voice; double expected; } cases[] = {
            {"nova", 196.0}, {"atlas", 108.0}, {"sable", 88.0}, {"pip", 244.0}};
        for (auto& c : cases) {
            VoiceConfig cfg; cfg.voice = c.voice; cfg.seed = 5;
            auto x = Voice(cfg).speak("[AA AA AA AA]");
            double f0 = median_f0(x, SR);
            double err = std::fabs(f0 - c.expected) / c.expected;
            check(f0 > 0 && err < 0.12, std::string(c.voice) + ": f0 near " +
                  std::to_string(int(c.expected)) + "Hz",
                  "(f0=" + std::to_string(f0).substr(0, 6) + ")");
        }
        VoiceConfig cfg; cfg.pitch = 1.3; cfg.seed = 5;
        auto x = Voice(cfg).speak("[AA AA AA AA]");
        double f0 = median_f0(x, SR);
        check(std::fabs(f0 - 196 * 1.3) / (196 * 1.3) < 0.12, "pitch multiplier 1.3 raises f0",
              "(f0=" + std::to_string(f0).substr(0, 6) + ")");
    }

    std::printf("emotions differ\n");
    {
        VoiceConfig calm; calm.voice = "nova"; calm.emotion = "calm"; calm.seed = 7;
        VoiceConfig exc; exc.voice = "nova"; exc.emotion = "excited"; exc.seed = 7;
        auto xc = Voice(calm).speak("This is my voice speaking now.");
        auto xe = Voice(exc).speak("This is my voice speaking now.");
        check(xe.size() < xc.size() * 0.95, "excited faster than calm");
        check(median_f0(xe, SR) > median_f0(xc, SR) * 1.05, "excited pitch higher than calm");
    }

    std::printf("stops and pauses\n");
    {
        VoiceConfig c; c.voice = "atlas"; c.seed = 7;
        auto x = Voice(c).speak("A quiet pause. Papa took a cup.");
        check(low_energy_gaps(x, SR) >= 3, "silence gaps present",
              "(" + std::to_string(low_energy_gaps(x, SR)) + ")");
        auto y = Voice(c).speak("[AA AA AA AA]");
        check(low_energy_gaps(y, SR) == 0, "sustained vowel has no gaps");
    }

    std::printf("g2p\n");
    {
        struct { const char* word; std::vector<std::string> want; } cases[] = {
            {"the", {"DH", "AX"}},
            {"hello", {"HH", "AX", "L", "OW"}},
            {"voice", {"V", "OY", "S"}},
            {"cat", {"K", "AE", "T"}},
            {"ship", {"SH", "IH", "P"}},
            {"think", {"TH", "IH", "NG", "K"}},
            {"king", {"K", "IH", "NG"}},
        };
        for (auto& c : cases) {
            auto got = word_to_phones(c.word).first;
            check(got == c.want, std::string("'") + c.word + "' g2p");
        }
    }

    std::printf("wav round-trip\n");
    {
        VoiceConfig c; c.voice = "ember"; c.seed = 7;
        Voice v(c);
        auto x = v.speak("Round trip test.");
        check(write_wav("/tmp/vf_test.wav", x, SR), "write_wav");
        FILE* f = std::fopen("/tmp/vf_test.wav", "rb");
        check(f != nullptr, "wav file exists");
        if (f) {
            char hdr[12];
            bool ok = std::fread(hdr, 1, 12, f) == 12 && std::memcmp(hdr, "RIFF", 4) == 0;
            std::fclose(f);
            check(ok, "RIFF header");
        }
    }

    std::printf("robustness fuzz\n");
    {
        std::mt19937_64 rng(42);
        std::vector<std::string> words = {
            "hello", "world", "amazing", "voice", "the", "quick", "rhythm",
            "strengths", "why", "e-mail", "42", "don't", "xylophone"};
        std::vector<std::string> weird = {"", " ", "...", "?!", "a", "123", "!!!hello???"};
        bool ok = true;
        for (int i = 0; i < 30; i++) {
            VoiceConfig cfg;
            cfg.voice = kVoices[rng() % (sizeof(kVoices) / sizeof(kVoices[0]))].name;
            cfg.emotion = kEmotions[rng() % (sizeof(kEmotions) / sizeof(kEmotions[0]))].name;
            cfg.seed = rng();
            cfg.pitch = 0.6 + double(rng() % 100) / 100.0;
            cfg.rate = 0.6 + double(rng() % 100) / 100.0;
            int nw = 1 + rng() % 8;
            std::string text;
            if (i % 6 == 0) text = weird[rng() % weird.size()];
            for (int k = 0; k < nw; k++) text += (k ? " " : "") + words[rng() % words.size()];
            try {
                auto x = Voice(cfg).speak(text);
                for (float f : x) if (!std::isfinite(f)) { ok = false; break; }
            } catch (...) { ok = false; }
        }
        check(ok, "30 randomized runs finite, no throws");
    }

    std::printf("performance\n");
    {
        VoiceConfig c; c.voice = "nova"; c.emotion = "warm"; c.seed = 7;
        Voice v(c);
        std::string text;
        for (int i = 0; i < 3; i++) text += "The quick brown fox jumps over the lazy dog. ";
        auto t0 = std::chrono::steady_clock::now();
        auto x = v.speak(text);
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double audio = x.size() / double(SR);
        check(dt < audio, "faster than realtime",
              "(" + std::to_string(audio / dt).substr(0, 5) + "x)");
    }

    std::printf("\n%d passed, %d failed\n", passed, failed);
    return failed ? 1 : 0;
}
