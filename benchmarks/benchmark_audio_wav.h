#pragma once

#include <filesystem>
#include <vector>

namespace qwen3_asr::benchmark {

std::vector<float> read_mono_16khz_wav(const std::filesystem::path& path);

}  // namespace qwen3_asr::benchmark
