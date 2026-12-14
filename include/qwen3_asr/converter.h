#pragma once

#include "qwen3asr_win_export.h"

#include <cstdint>
#include <filesystem>

namespace qwen3_asr {

enum class ConverterOutputType : std::uint8_t { F32, F16, Q8_0, Q4_1 };

struct ConverterOptions {
    ConverterOutputType output_type = ConverterOutputType::F16;
    bool strict_missing_tensors = true;
    bool overwrite = false;
};

struct ConversionResult {
    std::uint64_t converted_tensor_count = 0;
};

QWEN3ASR_API ConversionResult convert_safetensors_to_gguf(const std::filesystem::path &input_model_directory,
                                                          const std::filesystem::path &output_gguf_path,
                                                          const ConverterOptions &options = {});

QWEN3ASR_API const char *converter_output_type_name(ConverterOutputType type);

} // namespace qwen3_asr
