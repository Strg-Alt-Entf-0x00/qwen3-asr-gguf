#include "qwen3_asr/qwen3_asr.h"

#include "runtime_api.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace qwen3_asr {
namespace {

std::string path_to_utf8(const std::filesystem::path& path) {
    const auto value = path.u8string();
    return std::string(reinterpret_cast<const char*>(value.data()), value.size());
}

std::string trim_language(std::string language) {
    const auto first = language.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    const auto last = language.find_last_not_of(" \t\r\n");
    return language.substr(first, last - first + 1);
}

void validate_config(const RuntimeConfig& config) {
    if (config.backend != "cpu" || config.device != 0 || config.threads < 1) {
        throw std::invalid_argument(
            "runtime currently supports only the CPU backend, device 0, and a positive thread count");
    }
}

void validate_audio(std::span<const float> audio) {
    if (audio.empty()) {
        throw std::invalid_argument("audio input must contain at least one sample");
    }
    if (audio.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("audio input exceeds the runtime sample limit");
    }
    for (const float sample : audio) {
        if (!std::isfinite(sample)) {
            throw std::invalid_argument("audio input contains a non-finite sample");
        }
    }
}

std::int64_t seconds_to_samples(float seconds) {
    if (!std::isfinite(seconds) || seconds < 0.0f) {
        throw std::runtime_error("forced aligner returned an invalid timestamp");
    }
    const long double samples = static_cast<long double>(seconds) * 16000.0L;
    if (samples > static_cast<long double>(std::numeric_limits<std::int64_t>::max())) {
        throw std::runtime_error("forced aligner timestamp exceeds the supported range");
    }
    return static_cast<std::int64_t>(std::llround(samples));
}

}  // namespace

struct Recognizer::Impl {
    Impl(const std::filesystem::path& model_path, const RuntimeConfig& config)
        : threads(config.threads), recognizer(std::make_unique<qwen3_asr_core::Qwen3ASR>()) {
        validate_config(config);
        const auto model_path_utf8 = path_to_utf8(model_path);
        if (!recognizer->load_model(model_path_utf8)) {
            throw std::runtime_error("could not load ASR GGUF: " + recognizer->get_error());
        }
    }

    int threads;
    std::unique_ptr<qwen3_asr_core::Qwen3ASR> recognizer;
    std::mutex mutex;
};

Recognizer::Recognizer(const std::filesystem::path& model_path, RuntimeConfig config)
    : impl_(std::make_unique<Impl>(model_path, config)) {}

Recognizer::~Recognizer() = default;
Recognizer::Recognizer(Recognizer&&) noexcept = default;
Recognizer& Recognizer::operator=(Recognizer&&) noexcept = default;

Transcription Recognizer::transcribe(
    std::span<const float> mono_16khz,
    const std::string& language) {
    if (!impl_) {
        throw std::logic_error("recognizer has been moved from");
    }
    validate_audio(mono_16khz);
    std::lock_guard<std::mutex> lock(impl_->mutex);

    qwen3_asr_core::transcribe_params params;
    params.language = language;
    params.n_threads = impl_->threads;
    params.print_progress = false;
    params.print_timing = false;
    auto result = impl_->recognizer->transcribe(
        mono_16khz.data(), static_cast<int>(mono_16khz.size()), params);
    if (!result.success) {
        throw std::runtime_error("ASR inference failed: " + result.error_msg);
    }
    return {std::move(result.text), trim_language(std::move(result.language))};
}

struct ForcedAligner::Impl {
    Impl(const std::filesystem::path& model_path, const RuntimeConfig& config)
        : aligner(std::make_unique<qwen3_asr_core::ForcedAligner>()) {
        validate_config(config);
        const auto model_path_utf8 = path_to_utf8(model_path);
        if (!aligner->load_model(model_path_utf8)) {
            throw std::runtime_error("could not load aligner GGUF: " + aligner->get_error());
        }
        aligner->set_n_threads(config.threads);
    }

    std::unique_ptr<qwen3_asr_core::ForcedAligner> aligner;
    std::mutex mutex;
};

ForcedAligner::ForcedAligner(const std::filesystem::path& model_path, RuntimeConfig config)
    : impl_(std::make_unique<Impl>(model_path, config)) {}

ForcedAligner::~ForcedAligner() = default;
ForcedAligner::ForcedAligner(ForcedAligner&&) noexcept = default;
ForcedAligner& ForcedAligner::operator=(ForcedAligner&&) noexcept = default;

std::vector<AlignedWord> ForcedAligner::align(
    std::span<const float> mono_16khz,
    const std::string& text,
    const std::string& language) {
    if (!impl_) {
        throw std::logic_error("forced aligner has been moved from");
    }
    validate_audio(mono_16khz);
    if (text.empty() || language.empty()) {
        throw std::invalid_argument("forced alignment requires non-empty text and language");
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);

    auto result = impl_->aligner->align(
        mono_16khz.data(), static_cast<int>(mono_16khz.size()), text, language);
    if (!result.success) {
        throw std::runtime_error("forced alignment failed: " + result.error_msg);
    }

    std::vector<AlignedWord> words;
    words.reserve(result.words.size());
    const auto max_samples = static_cast<std::int64_t>(mono_16khz.size());
    std::int64_t previous_end = 0;
    for (const auto& word : result.words) {
        auto start = seconds_to_samples(word.start);
        auto end = seconds_to_samples(word.end);
        if (start == max_samples + 1) {
            start = max_samples;
        }
        if (end == max_samples + 1) {
            end = max_samples;
        }
        if (start > end || start < previous_end || end > max_samples) {
            throw std::runtime_error("forced aligner returned timestamps outside the audio range");
        }
        words.push_back({word.word, start, end, std::nullopt});
        previous_end = end;
    }
    return words;
}

}  // namespace qwen3_asr
