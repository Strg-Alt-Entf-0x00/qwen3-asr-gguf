#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace qwen3_asr {

struct RuntimeConfig {
    // Must be "cpu"; compiled GPU backends are selected automatically.
    std::string backend = "cpu";
    // The runtime currently supports device index 0 only.
    int device = 0;
    int threads = 1;
};

struct Transcription {
    std::string text;
    std::string language;
};

struct AlignedWord {
    std::string text;
    std::int64_t start_sample = 0;
    std::int64_t end_sample = 0;
    // The runtime may not provide per-word confidence.
    std::optional<float> confidence;
};

class Recognizer {
public:
    explicit Recognizer(
        const std::filesystem::path& model_path,
        RuntimeConfig config = {});
    ~Recognizer();

    Recognizer(Recognizer&&) noexcept;
    Recognizer& operator=(Recognizer&&) noexcept;
    Recognizer(const Recognizer&) = delete;
    Recognizer& operator=(const Recognizer&) = delete;

    Transcription transcribe(
        std::span<const float> mono_16khz,
        const std::string& language = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class ForcedAligner {
public:
    explicit ForcedAligner(
        const std::filesystem::path& model_path,
        RuntimeConfig config = {});
    ~ForcedAligner();

    ForcedAligner(ForcedAligner&&) noexcept;
    ForcedAligner& operator=(ForcedAligner&&) noexcept;
    ForcedAligner(const ForcedAligner&) = delete;
    ForcedAligner& operator=(const ForcedAligner&) = delete;

    std::vector<AlignedWord> align(
        std::span<const float> mono_16khz,
        const std::string& text,
        const std::string& language);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace qwen3_asr
