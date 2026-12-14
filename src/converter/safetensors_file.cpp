#include "converter/safetensors_file.h"
#include "converter/json_utils.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace qwen3_asr::converter {
namespace {

using detail::Json;

[[noreturn]] void fail(const std::filesystem::path& path, const std::string& reason) {
    detail::fail(path, "Safetensors: " + reason);
}

std::uint64_t read_u64_le(const std::array<unsigned char, 8>& bytes) {
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        value |= static_cast<std::uint64_t>(bytes[i]) << (i * 8);
    }
    return value;
}

const Json& require_member(
    const Json& object,
    const char* name,
    const std::filesystem::path& path,
    std::string_view tensor_name) {
    const auto it = object.find(name);
    if (it == object.end()) {
        fail(path, "tensor '" + std::string(tensor_name) + "' is missing '" + name + "'");
    }
    return *it;
}

std::uint64_t dtype_size(const std::string& dtype, const std::filesystem::path& path) {
    if (dtype == "F64" || dtype == "I64" || dtype == "U64") {
        return 8;
    }
    if (dtype == "F32" || dtype == "I32" || dtype == "U32") {
        return 4;
    }
    if (dtype == "F16" || dtype == "BF16" || dtype == "I16" || dtype == "U16") {
        return 2;
    }
    if (dtype == "I8" || dtype == "U8" || dtype == "BOOL" ||
        dtype == "F8_E4M3" || dtype == "F8_E4M3FN" ||
        dtype == "F8_E5M2" || dtype == "F8_E8M0") {
        return 1;
    }
    fail(path, "unsupported tensor dtype '" + dtype + "'");
}

std::uint64_t tensor_byte_size(
    const std::vector<std::uint64_t>& shape,
    std::uint64_t element_size,
    const std::filesystem::path& path,
    std::string_view name) {
    std::uint64_t elements = 1;
    for (const auto dimension : shape) {
        if (dimension != 0 && elements > std::numeric_limits<std::uint64_t>::max() / dimension) {
            fail(path, "tensor '" + std::string(name) + "' shape overflows");
        }
        elements *= dimension;
    }
    if (elements != 0 && elements > std::numeric_limits<std::uint64_t>::max() / element_size) {
        fail(path, "tensor '" + std::string(name) + "' byte size overflows");
    }
    return elements * element_size;
}

}  // namespace

SafetensorsHeader parse_safetensors_header(
    std::string_view header_json,
    std::uint64_t file_size,
    const std::filesystem::path& path,
    std::uint64_t max_header_bytes) {
    const auto header_length = static_cast<std::uint64_t>(header_json.size());
    if (header_length == 0) {
        fail(path, "header is empty");
    }
    if (header_length > max_header_bytes) {
        fail(path, "header exceeds configured size limit");
    }
    if (file_size < 8 || header_length > file_size - 8) {
        fail(path, "header extends beyond end of file");
    }

    const auto root = detail::parse_json_no_duplicate_keys(header_json, path);
    if (!root.is_object()) {
        fail(path, "JSON header root must be an object");
    }

    SafetensorsHeader result;
    result.source_path = path;
    result.file_size = file_size;
    result.data_offset = 8 + header_length;
    const auto payload_size = file_size - result.data_offset;

    for (auto item = root.begin(); item != root.end(); ++item) {
        if (item.key() == "__metadata__") {
            if (!item->is_object()) {
                fail(path, "'__metadata__' must be an object");
            }
            for (auto metadata = item->begin(); metadata != item->end(); ++metadata) {
                if (!metadata->is_string()) {
                    fail(path, "metadata values must be strings");
                }
                result.metadata.emplace(metadata.key(), metadata->get<std::string>());
            }
            continue;
        }
        if (item.key().empty() || !item->is_object()) {
            fail(path, "tensor entries must have non-empty names and object values");
        }

        const auto& dtype_value = require_member(*item, "dtype", path, item.key());
        const auto& shape_value = require_member(*item, "shape", path, item.key());
        const auto& offsets_value = require_member(*item, "data_offsets", path, item.key());
        if (!dtype_value.is_string()) {
            fail(path, "tensor '" + item.key() + "' dtype must be a string");
        }
        if (!shape_value.is_array()) {
            fail(path, "tensor '" + item.key() + "' shape must be an array");
        }
        if (!offsets_value.is_array() || offsets_value.size() != 2) {
            fail(path, "tensor '" + item.key() + "' data_offsets must contain two integers");
        }

        SafetensorsTensorInfo tensor;
        tensor.name = item.key();
        tensor.dtype = dtype_value.get<std::string>();
        tensor.shape.reserve(shape_value.size());
        for (const auto& dimension : shape_value) {
            tensor.shape.push_back(detail::json_u64(dimension, path, "shape dimension"));
        }
        tensor.data_begin = detail::json_u64(offsets_value[0], path, "data offset");
        tensor.data_end = detail::json_u64(offsets_value[1], path, "data offset");
        if (tensor.data_begin > tensor.data_end || tensor.data_end > payload_size) {
            fail(path, "tensor '" + tensor.name + "' data offsets are outside the payload");
        }

        const auto expected_bytes = tensor_byte_size(
            tensor.shape,
            dtype_size(tensor.dtype, path),
            path,
            tensor.name);
        if (tensor.data_end - tensor.data_begin != expected_bytes) {
            fail(path, "tensor '" + tensor.name + "' shape and dtype do not match its data range");
        }
        result.tensors.push_back(std::move(tensor));
    }

    if (result.tensors.empty()) {
        fail(path, "header contains no tensors");
    }

    auto ranges = result.tensors;
    std::sort(ranges.begin(), ranges.end(), [](const auto& left, const auto& right) {
        if (left.data_begin != right.data_begin) {
            return left.data_begin < right.data_begin;
        }
        return left.data_end < right.data_end;
    });
    std::uint64_t previous_end = 0;
    for (const auto& tensor : ranges) {
        if (tensor.data_begin < previous_end) {
            fail(path, "tensor data ranges overlap");
        }
        previous_end = tensor.data_end;
    }
    return result;
}

SafetensorsHeader read_safetensors_header(const std::filesystem::path& path, std::uint64_t max_header_bytes) {
    std::error_code error;
    const auto file_size_native = std::filesystem::file_size(path, error);
    if (error) {
        throw std::runtime_error(
            "Cannot determine Safetensors file size '" + detail::path_to_utf8(path) + "': " + error.message());
    }
    if (file_size_native < 8) {
        fail(path, "truncated 8-byte header length");
    }

    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Cannot open Safetensors file '" + detail::path_to_utf8(path) + "'");
    }

    std::array<unsigned char, 8> length_bytes{};
    if (!input.read(reinterpret_cast<char*>(length_bytes.data()), static_cast<std::streamsize>(length_bytes.size()))) {
        fail(path, "cannot read header length");
    }
    const auto header_length = read_u64_le(length_bytes);
    const auto file_size = static_cast<std::uint64_t>(file_size_native);
    if (header_length == 0) {
        fail(path, "header is empty");
    }
    if (header_length > max_header_bytes) {
        fail(path, "header exceeds configured size limit");
    }
    if (header_length > file_size - 8) {
        fail(path, "header extends beyond end of file");
    }
    if (header_length > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) ||
        header_length > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max())) {
        fail(path, "header length is not representable on this platform");
    }

    std::string header_text(static_cast<std::size_t>(header_length), '\0');
    if (!input.read(header_text.data(), static_cast<std::streamsize>(header_length))) {
        fail(path, "truncated JSON header");
    }

    return parse_safetensors_header(header_text, file_size, path, max_header_bytes);
}

}  // namespace qwen3_asr::converter
