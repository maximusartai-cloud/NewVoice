// VocalFolds CLI: ./vfcli "text" -v nova -e warm -o out.wav
#include <cstring>
#include <iostream>

#include "vocalfolds.hpp"

int main(int argc, char** argv) {
    std::string text, voice = "nova", emotion = "neutral", out = "voice.wav";
    uint64_t seed = 7;
    double pitch = 1.0, rate = 1.0;
    int sr = 24000;
    bool have_text = false;

    std::vector<std::string> args(argv + 1, argv + argc);
    for (size_t i = 0; i < args.size(); i++) {
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= args.size()) {
                std::cerr << "missing value for " << flag << "\n";
                std::exit(2);
            }
            return args[++i];
        };
        if (args[i] == "-v" || args[i] == "--voice") voice = need("-v");
        else if (args[i] == "-e" || args[i] == "--emotion") emotion = need("-e");
        else if (args[i] == "-o" || args[i] == "--out") out = need("-o");
        else if (args[i] == "-s" || args[i] == "--seed") seed = std::stoull(need("-s"));
        else if (args[i] == "--pitch") pitch = std::stod(need("--pitch"));
        else if (args[i] == "--rate") rate = std::stod(need("--rate"));
        else if (args[i] == "--sr") sr = std::stoi(need("--sr"));
        else if (args[i] == "-h" || args[i] == "--help") {
            std::cout << "usage: vfcli \"text\" [-v voice] [-e emotion] [-o out.wav] "
                         "[-s seed] [--pitch 1.0] [--rate 1.0] [--sr 24000]\n";
            return 0;
        } else if (!have_text) {
            text = args[i];
            have_text = true;
        } else {
            std::cerr << "unexpected argument: " << args[i] << "\n";
            return 2;
        }
    }
    if (!have_text) {
        std::cerr << "no text given. try: vfcli \"hello world\" -v nova\n";
        return 2;
    }
    try {
        vf::VoiceConfig cfg;
        cfg.voice = voice; cfg.emotion = emotion; cfg.seed = seed;
        cfg.sample_rate = sr; cfg.pitch = pitch; cfg.rate = rate;
        vf::Voice v(cfg);
        auto audio = v.speak(text);
        if (!vf::write_wav(out, audio, v.sample_rate())) {
            std::cerr << "failed to write " << out << "\n";
            return 1;
        }
        std::cout << "wrote " << out << " (" << voice << ", " << emotion << ", "
                  << audio.size() / double(v.sample_rate()) << "s)\n";
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
