#include <qwen3_asr/converter.h>
#include <qwen3_asr/qwen3_asr.h>

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

int main() {
    if (std::string(qwen3_asr::converter_output_type_name(qwen3_asr::ConverterOutputType::F16)) != "f16") {
        return 2;
    }

    bool rejected_invalid_config = false;
    try {
        qwen3_asr::Recognizer recognizer("unused-model-path", qwen3_asr::RuntimeConfig{"cpu", 0, 0});
    } catch (const std::invalid_argument &) {
        rejected_invalid_config = true;
    }
    if (!rejected_invalid_config) {
        return 1;
    }

    if (const char *model_path = std::getenv("QWEN3_ASR_TEST_MODEL"); model_path != nullptr && *model_path != '\0') {
        qwen3_asr::Recognizer recognizer(model_path);
        const std::vector<float> silence(16000, 0.0f);
        (void)recognizer.transcribe(silence, "English");
    }

    if (const char *model_path = std::getenv("QWEN3_ASR_TEST_ALIGNER_MODEL");
        model_path != nullptr && *model_path != '\0') {
        qwen3_asr::ForcedAligner aligner(model_path);
        const std::vector<float> silence(16000, 0.0f);
        (void)aligner.align(silence, "Hello", "English");
    }

    return 0;
}
