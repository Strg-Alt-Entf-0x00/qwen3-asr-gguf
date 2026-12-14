#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace qwen3_asr::converter::detail {

using Json = nlohmann::json;

inline std::string path_to_utf8(const std::filesystem::path& path) {
    const auto value = path.u8string();
    return std::string(reinterpret_cast<const char*>(value.data()), value.size());
}

inline std::filesystem::path path_from_utf8(std::string_view value) {
    std::u8string encoded;
    encoded.reserve(value.size());
    for (const auto byte : value) {
        encoded.push_back(static_cast<char8_t>(static_cast<unsigned char>(byte)));
    }
    return std::filesystem::path(encoded);
}

[[noreturn]] inline void fail(const std::filesystem::path& path, const std::string& reason) {
    throw std::runtime_error("Invalid model file '" + path_to_utf8(path) + "': " + reason);
}

inline Json parse_json_no_duplicate_keys(
    std::string_view text,
    const std::filesystem::path& source_path) {
    std::vector<std::unordered_set<std::string>> object_keys;
    const auto callback = [&object_keys, &source_path](int depth, Json::parse_event_t event, Json& parsed) {
        if (depth > 64) {
            fail(source_path, "JSON nesting exceeds the supported depth");
        }
        if (event == Json::parse_event_t::object_start) {
            object_keys.emplace_back();
        } else if (event == Json::parse_event_t::key) {
            if (object_keys.empty()) {
                fail(source_path, "malformed JSON object nesting");
            }
            if (!object_keys.back().insert(parsed.get<std::string>()).second) {
                fail(source_path, "duplicate JSON object key");
            }
        } else if (event == Json::parse_event_t::object_end) {
            if (object_keys.empty()) {
                fail(source_path, "malformed JSON object nesting");
            }
            object_keys.pop_back();
        }
        return true;
    };

    try {
        return Json::parse(text.begin(), text.end(), callback, true, false);
    } catch (const Json::parse_error& error) {
        fail(source_path, std::string("invalid JSON: ") + error.what());
    }
}

inline std::uint64_t json_u64(
    const Json& value,
    const std::filesystem::path& path,
    std::string_view field) {
    if (!value.is_number_integer()) {
        fail(path, std::string(field) + " must be a non-negative integer");
    }
    if (value.is_number_unsigned()) {
        return value.get<std::uint64_t>();
    }
    const auto signed_value = value.get<std::int64_t>();
    if (signed_value < 0) {
        fail(path, std::string(field) + " must be non-negative");
    }
    return static_cast<std::uint64_t>(signed_value);
}

}  // namespace qwen3_asr::converter::detail
