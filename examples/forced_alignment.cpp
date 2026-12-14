#include "audio_wav.h"
#include <qwen3_asr/qwen3_asr.h>

#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "Usage: qwen3_asr_forced_alignment <aligner-model> <audio.wav> <language> <text>\n";
        return 2;
    }

    try {
        qwen3_asr::RuntimeConfig config;
        config.threads = 4;
        qwen3_asr::ForcedAligner aligner(std::filesystem::path(argv[1]), config);
        const auto audio = qwen3_asr::detail::read_mono_16khz_wav(
            std::filesystem::path(argv[2]));
        const auto words = aligner.align(audio, argv[4], argv[3]);
        for (const auto& word : words) {
            std::cout << word.text << '\t'
                      << std::fixed << std::setprecision(3)
                      << static_cast<double>(word.start_sample) / 16000.0 << '\t'
                      << static_cast<double>(word.end_sample) / 16000.0 << '\t';
            if (word.confidence) {
                std::cout << *word.confidence;
            } else {
                std::cout << "unavailable";
            }
            std::cout << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "qwen3_asr_forced_alignment: " << error.what() << '\n';
        return 1;
    }
}
