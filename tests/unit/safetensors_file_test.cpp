#include "converter/safetensors_file.h"
#include "converter/safetensors_index.h"

#include <array>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

class TemporaryDirectory {
public:
    TemporaryDirectory() {
        const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
        path_ = std::filesystem::temp_directory_path() /
            ("qwen3_asr_safetensors_test_" + std::to_string(nonce));
        std::filesystem::create_directories(path_);
    }

    ~TemporaryDirectory() {
        std::error_code error;
        std::filesystem::remove_all(path_, error);
    }

    const std::filesystem::path& path() const noexcept {
        return path_;
    }

private:
    std::filesystem::path path_;
};

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void write_u64_le(std::ofstream& output, std::uint64_t value) {
    std::array<unsigned char, 8> bytes{};
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<unsigned char>((value >> (i * 8)) & 0xff);
    }
    output.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

std::filesystem::path write_tensor_file(
    const std::filesystem::path& directory,
    const std::filesystem::path& name,
    const std::string& json,
    std::size_t payload_bytes = 0) {
    const auto path = directory / name;
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("test fixture could not be created");
    }
    write_u64_le(output, json.size());
    output.write(json.data(), static_cast<std::streamsize>(json.size()));
    for (std::size_t i = 0; i < payload_bytes; ++i) {
        output.put('\0');
    }
    output.close();
    return path;
}

void write_text_file(const std::filesystem::path& path, const std::string& text) {
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("test index fixture could not be created");
    }
    output.write(text.data(), static_cast<std::streamsize>(text.size()));
}

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("test header snapshot could not be opened");
    }
    const auto size = std::filesystem::file_size(path);
    std::string text(static_cast<std::size_t>(size), '\0');
    if (!input.read(text.data(), static_cast<std::streamsize>(size))) {
        throw std::runtime_error("test header snapshot could not be read");
    }
    return text;
}

void require_invalid(const std::filesystem::path& path, const std::string& message) {
    bool rejected = false;
    try {
        (void)qwen3_asr::converter::read_safetensors_header(path);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, message);
}

void require_invalid_index(
    const std::filesystem::path& model_root,
    const std::string& index_text,
    const std::string& message) {
    const auto path = model_root / "model.safetensors.index.json";
    write_text_file(path, index_text);
    bool rejected = false;
    try {
        (void)qwen3_asr::converter::read_indexed_safetensors(model_root);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, message);
}

void test_valid_header_and_metadata(const std::filesystem::path& directory) {
    const auto path = write_tensor_file(
        directory,
        "valid.safetensors",
        R"({"__metadata__":{"format":"pt"},"encoder.weight":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]},"scalar":{"dtype":"F32","shape":[],"data_offsets":[12,16]}})",
        16);
    const auto header = qwen3_asr::converter::read_safetensors_header(path);
    require(header.tensors.size() == 2, "tensor count was not parsed");
    require(header.metadata.at("format") == "pt", "metadata was not parsed");
    require(header.tensors[0].name == "encoder.weight", "tensor name was not preserved");
    require(header.tensors[0].shape == std::vector<std::uint64_t>{2, 3}, "tensor shape was not parsed");
    require(header.tensors[0].data_end == 12, "tensor payload range was not parsed");
    require(header.tensors[1].shape.empty(), "scalar tensor shape must remain empty");
}

void test_truncated_and_oversized_headers(const std::filesystem::path& directory) {
    const auto short_path = directory / "short.safetensors";
    {
        std::ofstream output(short_path, std::ios::binary);
        output.write("1234567", 7);
    }
    require_invalid(short_path, "truncated length prefix must be rejected");

    const auto beyond_path = directory / "beyond.safetensors";
    {
        std::ofstream output(beyond_path, std::ios::binary);
        write_u64_le(output, 1024);
        output.write("{}", 2);
    }
    require_invalid(beyond_path, "header length beyond EOF must be rejected");

    const auto header_path = write_tensor_file(
        directory,
        "limit.safetensors",
        R"({"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})",
        1);
    bool rejected = false;
    try {
        (void)qwen3_asr::converter::read_safetensors_header(header_path, 8);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "configured header size limit must be enforced");
}

void test_invalid_json_and_duplicate_keys(const std::filesystem::path& directory) {
    require_invalid(
        write_tensor_file(directory, "bad-json.safetensors", R"({"broken":)"),
        "malformed JSON must be rejected");
    require_invalid(
        write_tensor_file(
            directory,
            "duplicate.safetensors",
            R"({"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"x":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})",
            2),
        "duplicate tensor names must be rejected");
}

void test_invalid_tensor_shapes_and_offsets(const std::filesystem::path& directory) {
    require_invalid(
        write_tensor_file(
            directory,
            "shape-mismatch.safetensors",
            R"({"x":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}})",
            4),
        "shape and data byte count mismatch must be rejected");
    require_invalid(
        write_tensor_file(
            directory,
            "out-of-range.safetensors",
            R"({"x":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}})",
            1),
        "tensor data past EOF must be rejected");
    require_invalid(
        write_tensor_file(
            directory,
            "overlap.safetensors",
            R"({"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[2],"data_offsets":[1,3]}})",
            3),
        "overlapping tensor ranges must be rejected");
    require_invalid(
        write_tensor_file(
            directory,
            "overflow.safetensors",
            R"({"x":{"dtype":"F32","shape":[18446744073709551615,2],"data_offsets":[0,0]}})"),
        "shape multiplication overflow must be rejected");
}

void test_invalid_metadata_and_dtype(const std::filesystem::path& directory) {
    require_invalid(
        write_tensor_file(
            directory,
            "bad-metadata.safetensors",
            R"({"__metadata__":{"format":4},"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})",
            1),
        "non-string metadata must be rejected");
    require_invalid(
        write_tensor_file(
            directory,
            "unknown-dtype.safetensors",
            R"({"x":{"dtype":"PICKLE","shape":[1],"data_offsets":[0,1]}})",
            1),
        "unknown tensor dtype must be rejected");
}

void test_indexed_shards(const std::filesystem::path& directory) {
    const auto root = directory / "indexed";
    std::filesystem::create_directories(root);
    write_tensor_file(
        root,
        "model-00001-of-00002.safetensors",
        R"({"encoder.weight":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}})",
        4);
    write_tensor_file(
        root,
        "model-00002-of-00002.safetensors",
        R"({"decoder.weight":{"dtype":"BF16","shape":[3],"data_offsets":[0,6]}})",
        6);
    write_text_file(
        root / "model.safetensors.index.json",
        R"({"metadata":{"total_size":10},"weight_map":{"encoder.weight":"model-00001-of-00002.safetensors","decoder.weight":"model-00002-of-00002.safetensors"}})");

    const auto checkpoint = qwen3_asr::converter::read_indexed_safetensors(root);
    require(checkpoint.shard_paths.size() == 2, "index shard list was not deduplicated and loaded");
    require(checkpoint.tensor_shards.size() == 2, "indexed tensor coverage was not recorded");
    require(checkpoint.tensor_data_bytes == 10, "indexed tensor byte total was not computed");
}

void test_unicode_shard_path(const std::filesystem::path& directory) {
    const auto root = directory / "unicode-shard";
    std::filesystem::create_directories(root);
    const auto filename = std::filesystem::path(u8"weights-\u00e4.safetensors");
    write_tensor_file(
        root,
        filename,
        R"({"present":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})",
        1);
    write_text_file(
        root / "model.safetensors.index.json",
        R"({"weight_map":{"present":"weights-\u00e4.safetensors"}})");
    const auto checkpoint = qwen3_asr::converter::read_indexed_safetensors(root);
    require(checkpoint.tensor_shards.size() == 1, "UTF-8 shard path was not resolved");
}

void test_invalid_index_mapping(const std::filesystem::path& directory) {
    const auto root = directory / "invalid-index";
    std::filesystem::create_directories(root);
    write_tensor_file(
        root,
        "model.safetensors",
        R"({"present":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})",
        1);
    require_invalid_index(
        root,
        R"({"weight_map":{"missing":"model.safetensors"}})",
        "index references to missing tensors must be rejected");
    require_invalid_index(
        root,
        R"({"weight_map":{"present":"missing.safetensors"}})",
        "missing shard files must be rejected");
    require_invalid_index(
        root,
        R"({"weight_map":{"present":"../outside.safetensors"}})",
        "shard path traversal must be rejected");
    require_invalid_index(
        root,
        R"({"metadata":{"total_size":2},"weight_map":{"present":"model.safetensors"}})",
        "incorrect total tensor byte metadata must be rejected");
    require_invalid_index(
        root,
        R"({"weight_map":{"present":"model.safetensors","present":"model.safetensors"}})",
        "duplicate index tensor names must be rejected");

    const auto extra_root = directory / "unindexed-tensor";
    std::filesystem::create_directories(extra_root);
    write_tensor_file(
        extra_root,
        "model.safetensors",
        R"({"present":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"extra":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})",
        2);
    require_invalid_index(
        extra_root,
        R"({"weight_map":{"present":"model.safetensors"}})",
        "unindexed shard tensors must be rejected");

    const auto wrong_shard_root = directory / "wrong-shard";
    std::filesystem::create_directories(wrong_shard_root);
    write_tensor_file(
        wrong_shard_root,
        "first.safetensors",
        R"({"present":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})",
        1);
    write_tensor_file(
        wrong_shard_root,
        "second.safetensors",
        R"({"other":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})",
        1);
    require_invalid_index(
        wrong_shard_root,
        R"({"weight_map":{"present":"second.safetensors","other":"first.safetensors"}})",
        "tensor-to-shard assignment mismatches must be rejected");
}

void test_reference_header_snapshots(const std::filesystem::path& directory) {
    struct Snapshot {
        const char* filename;
        std::uint64_t file_size;
        std::size_t tensor_count;
    };
    const Snapshot snapshots[] = {
        {"Qwen3-ASR-0.6B.header.json", 1876091704, 612},
        {"Qwen3-ASR-1.7B-shard1.header.json", 4220320824, 654},
        {"Qwen3-ASR-1.7B-shard2.header.json", 478200688, 54},
        {"Qwen3-ForcedAligner-0.6B.header.json", 1835544544, 708},
    };

    for (const auto& snapshot : snapshots) {
        const auto path = directory / snapshot.filename;
        const auto text = read_text_file(path);
        const auto header = qwen3_asr::converter::parse_safetensors_header(
            text,
            snapshot.file_size,
            path);
        require(header.tensors.size() == snapshot.tensor_count, "model header tensor count changed");

        std::uint64_t tensor_bytes = 0;
        for (const auto& tensor : header.tensors) {
            require(tensor.dtype == "BF16", "model header contains an unexpected dtype");
            tensor_bytes += tensor.data_end - tensor.data_begin;
        }
        require(
            tensor_bytes == header.file_size - header.data_offset,
            "model header ranges do not cover the original file payload");
    }
}

}  // namespace

int main() {
    try {
        TemporaryDirectory directory;
        test_valid_header_and_metadata(directory.path());
        test_truncated_and_oversized_headers(directory.path());
        test_invalid_json_and_duplicate_keys(directory.path());
        test_invalid_tensor_shapes_and_offsets(directory.path());
        test_invalid_metadata_and_dtype(directory.path());
        test_indexed_shards(directory.path());
        test_unicode_shard_path(directory.path());
        test_invalid_index_mapping(directory.path());
        if (const auto* header_directory = std::getenv("QWEN3_ASR_REFERENCE_HEADER_DIR")) {
            test_reference_header_snapshots(header_directory);
        }
        std::cout << "Safetensors header tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Safetensors header tests failed: " << error.what() << '\n';
        return 1;
    }
}
