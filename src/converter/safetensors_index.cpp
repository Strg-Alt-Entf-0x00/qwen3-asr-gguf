#include "converter/safetensors_index.h"

#include "converter/json_utils.h"
#include "converter/safetensors_file.h"

#include <fstream>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace qwen3_asr::converter {
namespace {

using detail::Json;

constexpr std::uint64_t kMaxTensorEntries = 1'000'000;

bool is_within(const std::filesystem::path& root, const std::filesystem::path& candidate) {
    const auto relative = candidate.lexically_relative(root);
    if (relative.empty() || relative.is_absolute()) {
        return false;
    }
    for (const auto& component : relative) {
        if (component == "..") {
            return false;
        }
    }
    return true;
}

std::filesystem::path resolve_inside_root(
    const std::filesystem::path& model_root,
    const std::filesystem::path& relative,
    const std::filesystem::path& source_path) {
    if (relative.empty() || relative.is_absolute() || relative.has_root_name() || relative.has_root_directory()) {
        detail::fail(source_path, "shard path must be relative to the model directory");
    }
    for (const auto& component : relative) {
        if (component == "..") {
            detail::fail(source_path, "shard path must not escape the model directory");
        }
    }
    std::error_code error;
    const auto canonical_root = std::filesystem::canonical(model_root, error);
    if (error) {
        throw std::runtime_error(
            "Cannot resolve model directory '" + detail::path_to_utf8(model_root) + "': " + error.message());
    }
    const auto candidate = std::filesystem::canonical(model_root / relative, error);
    if (error) {
        throw std::runtime_error(
            "Cannot resolve Safetensors shard '" + detail::path_to_utf8(model_root / relative) + "': " +
            error.message());
    }
    if (!is_within(canonical_root, candidate)) {
        detail::fail(source_path, "shard path resolves outside the model directory");
    }
    if (!std::filesystem::is_regular_file(candidate, error) || error) {
        detail::fail(source_path, "shard is not a regular file");
    }
    return candidate;
}

Json read_index_json(
    const std::filesystem::path& path,
    std::uint64_t max_index_bytes) {
    std::error_code error;
    const auto size = std::filesystem::file_size(path, error);
    if (error) {
        throw std::runtime_error(
            "Cannot determine Safetensors index size '" + detail::path_to_utf8(path) + "': " + error.message());
    }
    if (size == 0 || size > max_index_bytes ||
        size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) ||
        size > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max())) {
        detail::fail(path, "index size is empty or exceeds the configured limit");
    }
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Cannot open Safetensors index '" + detail::path_to_utf8(path) + "'");
    }
    std::string text(static_cast<std::size_t>(size), '\0');
    if (!input.read(text.data(), static_cast<std::streamsize>(size))) {
        detail::fail(path, "truncated index JSON");
    }
    return detail::parse_json_no_duplicate_keys(text, path);
}

}  // namespace

IndexedSafetensorsCheckpoint read_indexed_safetensors(
    const std::filesystem::path& model_root,
    const std::filesystem::path& index_path,
    std::uint64_t max_index_bytes) {
    const auto index_file = resolve_inside_root(model_root, index_path, index_path);
    const auto root = read_index_json(index_file, max_index_bytes);
    if (!root.is_object()) {
        detail::fail(index_file, "index JSON root must be an object");
    }

    const auto weight_map_it = root.find("weight_map");
    if (weight_map_it == root.end() || !weight_map_it->is_object() || weight_map_it->empty()) {
        detail::fail(index_file, "'weight_map' must be a non-empty object");
    }
    if (weight_map_it->size() > kMaxTensorEntries) {
        detail::fail(index_file, "'weight_map' exceeds the tensor-count limit");
    }

    std::optional<std::uint64_t> expected_tensor_data_bytes;
    const auto metadata_it = root.find("metadata");
    if (metadata_it != root.end()) {
        if (!metadata_it->is_object()) {
            detail::fail(index_file, "'metadata' must be an object");
        }
        const auto total_size_it = metadata_it->find("total_size");
        if (total_size_it != metadata_it->end()) {
            expected_tensor_data_bytes = detail::json_u64(*total_size_it, index_file, "metadata.total_size");
        }
    }

    std::map<std::string, std::string> tensor_shard_names;
    std::set<std::string> shard_names;
    for (auto item = weight_map_it->begin(); item != weight_map_it->end(); ++item) {
        if (item.key().empty() || !item->is_string()) {
            detail::fail(index_file, "weight_map entries must have non-empty tensor names and string shard paths");
        }
        const auto shard_name = item->get<std::string>();
        if (shard_name.empty() || shard_name.find('\0') != std::string::npos) {
            detail::fail(index_file, "weight_map shard paths must not be empty or contain NUL characters");
        }
        tensor_shard_names.emplace(item.key(), shard_name);
        shard_names.insert(shard_name);
    }

    std::map<std::string, std::filesystem::path> resolved_shards;
    std::set<std::filesystem::path> shard_paths;
    for (const auto& shard_name : shard_names) {
        const auto shard = resolve_inside_root(model_root, detail::path_from_utf8(shard_name), index_file);
        resolved_shards.emplace(shard_name, shard);
        shard_paths.insert(shard);
    }

    std::map<std::string, std::filesystem::path> expected_shards;
    for (const auto& [tensor_name, shard_name] : tensor_shard_names) {
        expected_shards.emplace(tensor_name, resolved_shards.at(shard_name));
    }

    IndexedSafetensorsCheckpoint result;
    result.model_root = std::filesystem::canonical(model_root);
    result.shard_paths.assign(shard_paths.begin(), shard_paths.end());

    for (const auto& shard : result.shard_paths) {
        const auto header = read_safetensors_header(shard);
        for (const auto& tensor : header.tensors) {
            const auto mapped = expected_shards.find(tensor.name);
            if (mapped == expected_shards.end()) {
                detail::fail(index_file, "shard contains unindexed tensor '" + tensor.name + "'");
            }
            if (mapped->second != shard) {
                detail::fail(index_file, "tensor '" + tensor.name + "' is in a different shard than weight_map");
            }
            if (result.tensor_data_bytes > std::numeric_limits<std::uint64_t>::max() -
                    (tensor.data_end - tensor.data_begin)) {
                detail::fail(index_file, "total tensor byte size overflows");
            }
            result.tensor_data_bytes += tensor.data_end - tensor.data_begin;
            result.tensor_shards.emplace(tensor.name, shard);
        }
    }

    if (result.tensor_shards.size() != expected_shards.size()) {
        for (const auto& [name, shard] : expected_shards) {
            (void)shard;
            if (result.tensor_shards.find(name) == result.tensor_shards.end()) {
                detail::fail(index_file, "weight_map references missing tensor '" + name + "'");
            }
        }
        detail::fail(index_file, "index and shard tensor counts do not match");
    }
    if (expected_tensor_data_bytes.has_value() &&
        *expected_tensor_data_bytes != result.tensor_data_bytes) {
        detail::fail(index_file, "metadata.total_size does not match shard tensor byte sizes");
    }
    return result;
}

}  // namespace qwen3_asr::converter
