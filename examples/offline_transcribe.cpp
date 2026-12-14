#include "audio_wav.h"
#include <qwen3_asr/qwen3_asr.h>

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) {
        std::cerr << "Usage: qwen3_asr_offline_transcribe <asr-model> <audio.wav> [language]\n";
        return 2;
    }

    try {
        qwen3_asr::RuntimeConfig config;
        config.threads = 4;
        qwen3_asr::Recognizer recognizer(std::filesystem::path(argv[1]), config);
        const auto audio = qwen3_asr::detail::read_mono_16khz_wav(
            std::filesystem::path(argv[2]));
        const auto result = recognizer.transcribe(
            audio, argc == 4 ? std::string(argv[3]) : std::string{});
        std::cout << result.text << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "qwen3_asr_offline_transcribe: " << error.what() << '\n';
        return 1;
    }
}
