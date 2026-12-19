#include "qwen3_asr/qwen3_asr.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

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

std::vector<float> read_mono_16khz_wav(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        throw std::runtime_error("could not open WAV file: " + path.string());
    }

    const std::streamoff length = input.tellg();
    constexpr std::uint64_t max_wav_bytes = 1024ull * 1024ull * 1024ull;
    if (length < 12 ||
        static_cast<std::uint64_t>(length) > max_wav_bytes ||
        static_cast<std::uint64_t>(length) > std::numeric_limits<std::size_t>::max()) {
        throw std::runtime_error("WAV file has an invalid or excessive size");
    }

    std::vector<unsigned char> bytes(static_cast<std::size_t>(length));
    input.seekg(0);
    if (!input.read(
            reinterpret_cast<char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()))) {
        throw std::runtime_error("could not read complete WAV file");
    }
    if (std::string(reinterpret_cast<const char*>(bytes.data()), 4) != "RIFF" ||
        std::string(reinterpret_cast<const char*>(bytes.data() + 8), 4) != "WAVE") {
        throw std::runtime_error("WAV file is not a RIFF/WAVE file");
    }

    const std::size_t riff_size = read_u32(bytes, 4);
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

    for (std::size_t offset = 12; offset < riff_end;) {
        if (riff_end - offset < 8) {
            throw std::runtime_error("truncated WAV chunk header");
        }
        const std::string chunk_id(
            reinterpret_cast<const char*>(bytes.data() + offset), 4);
        const std::size_t chunk_size = read_u32(bytes, offset + 4);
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
        throw std::runtime_error("WAV must contain non-empty mono 16 kHz PCM16 audio");
    }

    std::vector<float> audio;
    audio.reserve(data_size / 2);
    for (std::size_t offset = data_offset; offset < data_offset + data_size; offset += 2) {
        const std::uint16_t sample = read_u16(bytes, offset);
        const std::int32_t signed_sample =
            sample < 0x8000u ? sample : static_cast<std::int32_t>(sample) - 0x10000;
        audio.push_back(static_cast<float>(signed_sample) / 32768.0f);
    }
    return audio;
}

std::vector<std::string> words(const std::string& text) {
    std::vector<std::string> result;
    std::string current;
    for (const unsigned char character : text) {
        if (std::isalnum(character) != 0) {
            current.push_back(static_cast<char>(std::toupper(character)));
        } else if (!current.empty()) {
            result.push_back(std::move(current));
            current.clear();
        }
    }
    if (!current.empty()) {
        result.push_back(std::move(current));
    }
    return result;
}

std::size_t word_edits(const std::vector<std::string>& reference, const std::vector<std::string>& hypothesis) {
    std::vector<std::size_t> previous(reference.size() + 1);
    std::vector<std::size_t> current(reference.size() + 1);
    for (std::size_t i = 0; i <= reference.size(); ++i) {
        previous[i] = i;
    }
    for (std::size_t row = 1; row <= hypothesis.size(); ++row) {
        current[0] = row;
        for (std::size_t column = 1; column <= reference.size(); ++column) {
            const auto substitution = previous[column - 1] +
                static_cast<std::size_t>(hypothesis[row - 1] != reference[column - 1]);
            current[column] = std::min({
                previous[column] + 1,
                current[column - 1] + 1,
                substitution
            });
        }
        previous.swap(current);
    }
    return previous.back();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 5 && argc != 6) {
            throw std::runtime_error("expected ASR model, optional aligner model, WAV, reference, and WER limit");
        }
        const bool align = argc == 6;
        const int audio_argument = align ? 3 : 2;
        const int reference_argument = audio_argument + 1;
        const int wer_argument = reference_argument + 1;
        const auto audio = read_mono_16khz_wav(argv[audio_argument]);
        const auto reference_words = words(argv[reference_argument]);
        if (reference_words.empty()) {
            throw std::runtime_error("reference transcript contains no words");
        }
        const auto maximum_wer = std::stod(argv[wer_argument]);
        if (!std::isfinite(maximum_wer) || maximum_wer < 0.0 || maximum_wer > 1.0) {
            throw std::runtime_error("maximum WER must be between zero and one");
        }

        qwen3_asr::Recognizer recognizer(argv[1]);
        const auto transcript = recognizer.transcribe(audio, "English");
        const auto hypothesis_words = words(transcript.text);
        const auto edits = word_edits(reference_words, hypothesis_words);
        const auto wer = static_cast<double>(edits) / reference_words.size();
        std::cout << "Transcript: " << transcript.text << "\nWER: " << wer << '\n';
        if (wer > maximum_wer) {
            throw std::runtime_error("ASR WER exceeds the configured model-test limit");
        }
        if (!align) {
            return 0;
        }

        qwen3_asr::ForcedAligner aligner(argv[2]);
        const auto aligned = aligner.align(audio, transcript.text, "English");
        if (aligned.empty()) {
            throw std::runtime_error("forced aligner returned no words");
        }
        std::vector<std::string> aligned_text;
        std::int64_t previous_start = -1;
        for (const auto& word : aligned) {
            if (word.text.empty() || word.start_sample < 0 ||
                word.end_sample < word.start_sample ||
                word.end_sample > static_cast<std::int64_t>(audio.size()) ||
                word.start_sample < previous_start) {
                throw std::runtime_error("forced aligner returned invalid or unordered timestamps");
            }
            const auto aligned_word_tokens = words(word.text);
            aligned_text.insert(
                aligned_text.end(),
                aligned_word_tokens.begin(),
                aligned_word_tokens.end());
            std::cout << "Word: " << word.text << " [" << word.start_sample
                      << ", " << word.end_sample << "]\n";
            previous_start = word.start_sample;
        }
        if (aligned_text != hypothesis_words) {
            throw std::runtime_error("forced aligner output does not match the ASR transcript");
        }
        std::cout << "Aligned words: " << aligned.size() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "qwen3_asr_model_integration_test: " << error.what() << '\n';
        return 1;
    }
}
