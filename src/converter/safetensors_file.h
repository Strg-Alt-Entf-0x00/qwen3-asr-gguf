#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace qwen3_asr::converter {

struct SafetensorsTensorInfo {
    std::string name;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::uint64_t data_begin = 0;
    std::uint64_t data_end = 0;
};

struct SafetensorsHeader {
    std::filesystem::path source_path;
    std::uint64_t file_size = 0;
    std::uint64_t data_offset = 0;
    std::map<std::string, std::string> metadata;
    std::vector<SafetensorsTensorInfo> tensors;
};

SafetensorsHeader read_safetensors_header(
    const std::filesystem::path& path,
    std::uint64_t max_header_bytes = 64ull * 1024ull * 1024ull);

SafetensorsHeader parse_safetensors_header(
    std::string_view header_json,
    std::uint64_t file_size,
    const std::filesystem::path& source_path,
    std::uint64_t max_header_bytes = 64ull * 1024ull * 1024ull);

}  // namespace qwen3_asr::converter
