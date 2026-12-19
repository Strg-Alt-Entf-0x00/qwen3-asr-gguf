#pragma once

#include "qwen3asr_win_export.h"

#include "mel_spectrogram.h"
#include "audio_encoder.h"
#include "text_decoder.h"

#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace qwen3_asr {

// Transcription parameters
struct transcribe_params {
    // Maximum number of tokens to generate
    int32_t max_tokens = 1024;

    // Language name or ISO code (optional, for forced-language prompting)
    std::string language = "";

    // Number of threads for mel computation and inference
    int32_t n_threads = 4;

    // Print progress during transcription
    bool print_progress = false;

    // Print timing information
    bool print_timing = true;
};

// Transcription result
struct transcribe_result {
    std::string text;
    std::string language;
    std::vector<int32_t> tokens;
    bool success = false;
    std::string error_msg;

    // Timing info (in milliseconds)
    int64_t t_load_ms = 0;
    int64_t t_mel_ms = 0;
    int64_t t_encode_ms = 0;
    int64_t t_decode_ms = 0;
    int64_t t_total_ms = 0;
};

// Progress callback type
using progress_callback_t = std::function<void(int tokens_generated, int max_tokens)>;

// Pure helper functions matching official Qwen3-ASR output parsing & post-processing
std::string normalize_language_name(const std::string & language);
std::string detect_and_fix_repetitions(const std::string & text, int threshold = 20, int max_period = 20);
std::pair<std::string, std::string> parse_asr_output_text(const std::string & raw_output,
                                                          const std::string & forced_language = "");

// Main ASR class that orchestrates the full pipeline
class Qwen3ASR {
public:
    Qwen3ASR();
    ~Qwen3ASR();

    // Load model from GGUF file
    bool load_model(const std::string & model_path);

    // Transcribe audio file (WAV format, 16kHz mono)
    transcribe_result transcribe(const std::string & audio_path,
                                 const transcribe_params & params = transcribe_params());

    // Transcribe raw audio samples (normalized to [-1, 1])
    transcribe_result transcribe(const float * samples, int n_samples,
                                 const transcribe_params & params = transcribe_params());

    void set_progress_callback(progress_callback_t callback);

    const std::string & get_error() const { return error_msg_; }
    bool is_loaded() const { return model_loaded_; }
    const text_decoder_config & get_config() const { return decoder_.get_config(); }

private:
    transcribe_result transcribe_internal(const float * samples, int n_samples,
                                          const transcribe_params & params);

    std::vector<int32_t> build_input_tokens(int32_t n_audio_frames,
                                            const std::string & language);

    bool decode_greedy(const std::vector<int32_t> & input_tokens,
                       const std::vector<float> & audio_features,
                       int32_t n_audio_frames,
                       const transcribe_params & params,
                       std::vector<int32_t> & output_tokens);

    int32_t sample_greedy(const float * logits, int32_t vocab_size);

    AudioEncoder encoder_;
    TextDecoder decoder_;
    MelFilters mel_filters_;

    bool model_loaded_ = false;
    std::string error_msg_;
    progress_callback_t progress_callback_;
};

bool load_audio_file(const std::string & path, std::vector<float> & samples, int & sample_rate);

} // namespace qwen3_asr
