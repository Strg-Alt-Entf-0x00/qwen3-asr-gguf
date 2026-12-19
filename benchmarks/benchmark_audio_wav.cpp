#include "benchmark_audio_wav.h"

#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace qwen3_asr::benchmark {
namespace {

constexpr std::uint64_t max_wav_bytes = 1024ull * 1024ull * 1024ull;

std::uint16_t read_u16(const std::vector<unsigned char>& bytes, std::size_t offset) {
    if (offset > bytes.size() || bytes.size() - offset < 2) {
        throw std::runtime_error("truncated WAV integer");
    }
    return static_cast<std::uint16_t>(bytes[offset]) |
        static_cast<std::uint16_t>(static_cast<std::uint16_t>(bytes[offset + 1]) << 8);
}

std::uint32_t read_u32(const std::vector<unsigned char>& bytes, std::size_t offset) {
    if (offset > bytes.size() || bytes.size() - offset < 4) {
        throw std::runtime_error("truncated WAV integer");
    }
    return static_cast<std::uint32_t>(bytes[offset]) |
        (static_cast<std::uint32_t>(bytes[offset + 1]) << 8) |
        (static_cast<std::uint32_t>(bytes[offset + 2]) << 16) |
        (static_cast<std::uint32_t>(bytes[offset + 3]) << 24);
}

}  // namespace

std::vector<float> read_mono_16khz_wav(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        throw std::runtime_error("could not open WAV file: " + path.string());
    }
    const std::streamoff length = input.tellg();
    if (length < 12 ||
        static_cast<std::uint64_t>(length) > max_wav_bytes ||
        static_cast<std::uint64_t>(length) > std::numeric_limits<std::size_t>::max()) {
        throw std::runtime_error("WAV file has an invalid or excessive size");
    }

    std::vector<unsigned char> bytes(static_cast<std::size_t>(length));
    input.seekg(0);
    if (!input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
        throw std::runtime_error("could not read complete WAV file");
    }
    if (std::string(reinterpret_cast<const char*>(bytes.data()), 4) != "RIFF" ||
        std::string(reinterpret_cast<const char*>(bytes.data() + 8), 4) != "WAVE") {
        throw std::runtime_error("WAV file is not a RIFF/WAVE file");
    }

    const auto riff_size = static_cast<std::size_t>(read_u32(bytes, 4));
    if (riff_size < 4 || riff_size > bytes.size() - 8) {
        throw std::runtime_error("WAV RIFF size exceeds file bounds");
    }
    const std::size_t riff_end = 8 + riff_size;

    std::uint16_t format = 0;
    std::uint16_t channels = 0;
    std::uint16_t block_align = 0;
    std::uint16_t bits_per_sample = 0;
    std::uint32_t sample_rate = 0;
    std::uint32_t byte_rate = 0;
    std::size_t data_offset = 0;
    std::size_t data_size = 0;
    bool have_format = false;
    bool have_data = false;

    std::size_t offset = 12;
    while (offset < riff_end) {
        if (riff_end - offset < 8) {
            throw std::runtime_error("truncated WAV chunk header");
        }
        const std::string chunk_id(reinterpret_cast<const char*>(bytes.data() + offset), 4);
        const auto chunk_size = static_cast<std::size_t>(read_u32(bytes, offset + 4));
        offset += 8;
        if (chunk_size > riff_end - offset) {
            throw std::runtime_error("WAV chunk exceeds file bounds");
        }
        const std::size_t padded_size = chunk_size + (chunk_size & 1u);
        if (padded_size > riff_end - offset) {
            throw std::runtime_error("WAV chunk padding exceeds file bounds");
        }

        if (chunk_id == "fmt ") {
            if (have_format || chunk_size < 16) {
                throw std::runtime_error("WAV format chunk is duplicated or truncated");
            }
            format = read_u16(bytes, offset);
            channels = read_u16(bytes, offset + 2);
            sample_rate = read_u32(bytes, offset + 4);
            byte_rate = read_u32(bytes, offset + 8);
            block_align = read_u16(bytes, offset + 12);
            bits_per_sample = read_u16(bytes, offset + 14);
            have_format = true;
        } else if (chunk_id == "data") {
            if (have_data) {
                throw std::runtime_error("WAV data chunk is duplicated");
            }
            data_offset = offset;
            data_size = chunk_size;
            have_data = true;
        }
        offset += padded_size;
    }

    if (!have_format || !have_data || format != 1 || channels != 1 ||
        sample_rate != 16000 || byte_rate != 32000 || block_align != 2 ||
        bits_per_sample != 16 || data_size == 0 || data_size % 2 != 0) {
        throw std::runtime_error("WAV must contain mono 16 kHz, 16-bit PCM audio");
    }
    const auto decoded_bytes = static_cast<std::uint64_t>(data_size / 2) * sizeof(float);
    if (decoded_bytes > max_wav_bytes - bytes.size()) {
        throw std::runtime_error("WAV exceeds the audio decoding memory limit");
    }

    std::vector<float> samples;
    samples.reserve(data_size / 2);
    for (std::size_t position = data_offset; position < data_offset + data_size; position += 2) {
        const auto encoded = read_u16(bytes, position);
        const std::int32_t value = encoded < 0x8000u
            ? static_cast<std::int32_t>(encoded)
            : static_cast<std::int32_t>(encoded) - 0x10000;
        samples.push_back(static_cast<float>(value) / 32768.0f);
    }
    return samples;
}

}  // namespace qwen3_asr::benchmark
