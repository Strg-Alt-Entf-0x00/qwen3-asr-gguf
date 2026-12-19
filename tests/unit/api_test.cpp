#include "qwen3_asr/qwen3_asr.h"

#include <iostream>
#include <stdexcept>

int main() {
    try {
        qwen3_asr::Recognizer recognizer(
            "unused-model-path",
            qwen3_asr::RuntimeConfig{"cpu", 0, 0});
    } catch (const std::invalid_argument&) {
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "unexpected API error: " << error.what() << '\n';
        return 1;
    }
    std::cerr << "invalid runtime configuration was accepted\n";
    return 1;
}
