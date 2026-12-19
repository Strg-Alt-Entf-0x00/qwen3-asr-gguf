#include "benchmark_audio_wav.h"
#include "qwen3_asr/qwen3_asr.h"

#include <cctype>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace {

std::string read_reference(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open reference transcript");
    }

    std::string text{
        std::istreambuf_iterator<char>{input},
        std::istreambuf_iterator<char>{}};
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back())) != 0) {
        text.pop_back();
    }
    if (!text.empty() && text.back() == '.') {
        text.pop_back();
    }
    if (text.empty()) {
        throw std::runtime_error("reference transcript is empty");
    }
    return text;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4) {
            throw std::runtime_error("expected model, WAV audio, and UTF-8 reference transcript paths");
        }

        const auto audio = qwen3_asr::benchmark::read_mono_16khz_wav(argv[2]);
        const auto reference = read_reference(argv[3]);
        qwen3_asr::Recognizer recognizer(argv[1]);
        const auto transcript = recognizer.transcribe(audio, "Japanese");
        if (transcript.language != "Japanese") {
            throw std::runtime_error("ASR did not return the forced Japanese language");
        }
        if (transcript.text != reference) {
            throw std::runtime_error("Japanese transcript differs from the fixed reference");
        }

        std::cout << "Japanese model integration test passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "qwen3_asr_japanese_reference_test: " << error.what() << '\n';
        return 1;
    }
}
