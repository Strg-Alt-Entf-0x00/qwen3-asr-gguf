#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace qwen3_asr::converter {

struct IndexedSafetensorsCheckpoint {
    std::filesystem::path model_root;
    std::vector<std::filesystem::path> shard_paths;
    std::map<std::string, std::filesystem::path> tensor_shards;
    std::uint64_t tensor_data_bytes = 0;
};

IndexedSafetensorsCheckpoint read_indexed_safetensors(
    const std::filesystem::path& model_root,
    const std::filesystem::path& index_path = "model.safetensors.index.json",
    std::uint64_t max_index_bytes = 64ull * 1024ull * 1024ull);

}  // namespace qwen3_asr::converter
