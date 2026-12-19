#include "qwen3_asr.h"
#include "timing.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <ggml-impl.h>
#include <unordered_map>

namespace qwen3_asr {

namespace {

int64_t get_time_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string trim_whitespace(const std::string & s) {
    const size_t first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    const size_t last = s.find_last_not_of(" \t\r\n");
    return s.substr(first, last - first + 1);
}

std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::vector<std::string> split_utf8_codepoints(const std::string & s) {
    std::vector<std::string> cps;
    size_t i = 0;
    while (i < s.size()) {
        const auto c = static_cast<unsigned char>(s[i]);
        size_t len = 1;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        if (i + len > s.size()) len = 1;
        cps.push_back(s.substr(i, len));
        i += len;
    }
    return cps;
}

std::string fix_char_repeats(const std::string & text, int threshold) {
    if (threshold <= 1 || text.empty()) {
        return text;
    }
    const auto chars = split_utf8_codepoints(text);
    std::string out;
    out.reserve(text.size());

    size_t i = 0;
    while (i < chars.size()) {
        size_t j = i + 1;
        while (j < chars.size() && chars[j] == chars[i]) {
            ++j;
        }
        const size_t run_len = j - i;
        if (static_cast<int>(run_len) >= threshold) {
            out += chars[i];
        } else {
            for (size_t k = i; k < j; ++k) {
                out += chars[k];
            }
        }
        i = j;
    }
    return out;
}

std::string fix_pattern_repeats(const std::string & text, int threshold, int max_period) {
    if (threshold <= 1 || max_period <= 0 || text.empty()) {
        return text;
    }
    auto chars = split_utf8_codepoints(text);
    const int min_len = threshold * 2;
    if (static_cast<int>(chars.size()) < min_len) {
        return text;
    }

    int i = 0;
    std::vector<std::string> out;
    out.reserve(chars.size());
    const int n = static_cast<int>(chars.size());

    while (i < n) {
        bool collapsed = false;
        const int upper_p = std::min(max_period, (n - i) / threshold);
        for (int p = 1; p <= upper_p; ++p) {
            int reps = 1;
            while (i + (reps + 1) * p <= n) {
                bool match = true;
                for (int k = 0; k < p; ++k) {
                    if (chars[static_cast<size_t>(i + k)] != chars[static_cast<size_t>(i + reps * p + k)]) {
                        match = false;
                        break;
                    }
                }
                if (!match) {
                    break;
                }
                ++reps;
            }
            if (reps >= threshold) {
                for (int k = 0; k < p; ++k) {
                    out.push_back(chars[static_cast<size_t>(i + k)]);
                }
                i += reps * p;
                collapsed = true;
                break;
            }
        }
        if (!collapsed) {
            out.push_back(chars[static_cast<size_t>(i)]);
            ++i;
        }
    }

    std::string res;
    res.reserve(text.size());
    for (const auto & ch : out) {
        res += ch;
    }
    return res;
}

} // namespace

std::string normalize_language_name(const std::string & language) {
    const std::string trimmed = trim_whitespace(language);
    if (trimmed.empty()) {
        return {};
    }

    const std::string lower = to_lower_ascii(trimmed);
    static const std::unordered_map<std::string, std::string> aliases = {
        {"en", "English"}, {"en-us", "English"}, {"en-gb", "English"},
        {"zh", "Chinese"}, {"zh-cn", "Chinese"}, {"zh-tw", "Chinese"},
        {"zh-hans", "Chinese"}, {"zh-hant", "Chinese"}, {"cmn", "Chinese"}, {"mandarin", "Chinese"},
        {"yue", "Cantonese"}, {"cantonese", "Cantonese"},
        {"de", "German"}, {"de-de", "German"},
        {"fr", "French"}, {"fr-fr", "French"},
        {"es", "Spanish"}, {"es-es", "Spanish"},
        {"it", "Italian"},
        {"pt", "Portuguese"}, {"pt-br", "Portuguese"},
        {"ru", "Russian"},
        {"ja", "Japanese"}, {"jp", "Japanese"},
        {"ko", "Korean"}, {"kr", "Korean"},
        {"ar", "Arabic"},
        {"nl", "Dutch"},
        {"pl", "Polish"},
        {"tr", "Turkish"},
        {"sv", "Swedish"},
        {"id", "Indonesian"},
        {"th", "Thai"},
        {"vi", "Vietnamese"},
        {"hi", "Hindi"},
        {"ms", "Malay"},
        {"cs", "Czech"},
        {"da", "Danish"},
        {"fi", "Finnish"},
        {"el", "Greek"},
        {"hu", "Hungarian"},
        {"fa", "Persian"},
        {"ro", "Romanian"},
        {"mk", "Macedonian"},
        {"fil", "Filipino"}, {"tl", "Filipino"},
    };
    auto it = aliases.find(lower);
    if (it != aliases.end()) {
        return it->second;
    }

    std::string canonical = lower;
    canonical[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(canonical[0])));
    return canonical;
}

std::string detect_and_fix_repetitions(const std::string & text, int threshold, int max_period) {
    std::string fixed = fix_char_repeats(text, threshold);
    fixed = fix_pattern_repeats(fixed, threshold, max_period);
    return fixed;
}

std::pair<std::string, std::string> parse_asr_output_text(const std::string & raw_output,
                                                          const std::string & forced_language) {
    constexpr const char * kAsrTextTag = "<asr_text>";
    const std::string trimmed = trim_whitespace(raw_output);

    if (!trim_whitespace(forced_language).empty()) {
        std::string text = trimmed;
        const size_t tag_pos = text.find(kAsrTextTag);
        if (tag_pos != std::string::npos) {
            text = trim_whitespace(text.substr(tag_pos + std::strlen(kAsrTextTag)));
        }
        return {normalize_language_name(forced_language), detect_and_fix_repetitions(text)};
    }

    if (trimmed.empty()) {
        return {"", ""};
    }

    const size_t tag_pos = trimmed.find(kAsrTextTag);
    if (tag_pos != std::string::npos) {
        const std::string meta_part = trim_whitespace(trimmed.substr(0, tag_pos));
        const std::string text_part = trim_whitespace(trimmed.substr(tag_pos + std::strlen(kAsrTextTag)));

        std::string lang;
        const std::string meta_lower = to_lower_ascii(meta_part);
        if (meta_lower == "language none") {
            return {"", ""};
        }
        if (meta_lower.rfind("language ", 0) == 0) {
            lang = trim_whitespace(meta_part.substr(9));
            if (to_lower_ascii(lang) == "none") {
                return {"", ""};
            }
            lang = normalize_language_name(lang);
        }
        return {lang, detect_and_fix_repetitions(text_part)};
    }

    // Fallback when <asr_text> marker is absent
    const std::string lower = to_lower_ascii(trimmed);
    if (lower == "language none") {
        return {"", ""};
    }
    return {"", detect_and_fix_repetitions(trimmed)};
}

Qwen3ASR::Qwen3ASR() = default;
Qwen3ASR::~Qwen3ASR() = default;

bool Qwen3ASR::load_model(const std::string & model_path) {
    model_loaded_ = false;
    const int64_t t_start = get_time_ms();

    if (!encoder_.load_model(model_path)) {
        error_msg_ = "Failed to load audio encoder: " + encoder_.get_error();
        return false;
    }

    if (!decoder_.load_model(model_path)) {
        error_msg_ = "Failed to load text decoder: " + decoder_.get_error();
        return false;
    }

    generate_mel_filters(mel_filters_, QWEN_N_MELS, QWEN_N_FFT, QWEN_SAMPLE_RATE);

    model_loaded_ = true;
    const int64_t t_end = get_time_ms();

    GGML_LOG_INFO("%s: Qwen3ASR loaded in %lld ms\n", __func__, static_cast<long long>(t_end - t_start));
    return true;
}

transcribe_result Qwen3ASR::transcribe(const std::string & audio_path,
                                       const transcribe_params & params) {
    transcribe_result result;

    if (!model_loaded_) {
        result.error_msg = "Model not loaded";
        return result;
    }

    std::vector<float> samples;
    int sample_rate = 0;

    if (!load_wav(audio_path, samples, sample_rate)) {
        result.error_msg = "Failed to load audio file: " + audio_path;
        return result;
    }

    if (sample_rate != QWEN_SAMPLE_RATE) {
        result.error_msg = "Audio must be 16kHz, got " + std::to_string(sample_rate) + " Hz";
        return result;
    }

    return transcribe_internal(samples.data(), static_cast<int>(samples.size()), params);
}

transcribe_result Qwen3ASR::transcribe(const float * samples, int n_samples,
                                       const transcribe_params & params) {
    transcribe_result result;

    if (!model_loaded_) {
        result.error_msg = "Model not loaded";
        return result;
    }

    return transcribe_internal(samples, n_samples, params);
}

transcribe_result Qwen3ASR::transcribe_internal(const float * samples, int n_samples,
                                                const transcribe_params & params) {
    transcribe_result result;
    const int64_t t_total_start = get_time_ms();

    encoder_.set_n_threads(params.n_threads);
    decoder_.set_n_threads(params.n_threads);

    const int64_t t_mel_start = get_time_ms();
    MelSpectrogram mel;
    {
        QWEN3_TIMER("mel_spectrogram");
        if (!log_mel_spectrogram(samples, n_samples, mel_filters_, mel, params.n_threads)) {
            result.error_msg = "Failed to compute mel spectrogram";
            return result;
        }
    }
    result.t_mel_ms = get_time_ms() - t_mel_start;

    if (params.print_progress) {
        GGML_LOG_INFO("%s: Mel spectrogram: [%d, %d]\n", __func__, mel.n_mel, mel.n_len);
    }

    const int64_t t_encode_start = get_time_ms();
    std::vector<float> audio_features;
    {
        QWEN3_TIMER("audio_encoding");
        if (!encoder_.encode(mel.data.data(), mel.n_mel, mel.n_len, audio_features)) {
            result.error_msg = "Failed to encode audio: " + encoder_.get_error();
            return result;
        }
    }
    result.t_encode_ms = get_time_ms() - t_encode_start;

    const auto & text_hparams = encoder_.get_text_hparams();
    const int32_t n_audio_frames =
        static_cast<int32_t>(audio_features.size() / static_cast<size_t>(text_hparams.hidden_size));

    if (params.print_progress) {
        GGML_LOG_INFO("%s: Audio features: [%d, %d]\n", __func__, n_audio_frames, text_hparams.hidden_size);
    }

    std::vector<int32_t> input_tokens = build_input_tokens(n_audio_frames, params.language);

    if (params.print_progress) {
        GGML_LOG_INFO("%s: Input tokens: %zu\n", __func__, input_tokens.size());
    }

    const int64_t t_decode_start = get_time_ms();
    std::vector<int32_t> output_tokens;
    if (!decode_greedy(input_tokens, audio_features, n_audio_frames, params, output_tokens)) {
        result.error_msg = "Decoding failed: " + error_msg_;
        return result;
    }
    result.t_decode_ms = get_time_ms() - t_decode_start;

    result.tokens = output_tokens;

    // Reconstruct raw text preserving <asr_text> marker so parse_asr_output_text handles
    // single-token, multi-token, forced-language, and "language None" silence accurately
    const int32_t asr_text_id = decoder_.find_token_id("<asr_text>").value_or(151704);
    std::string raw_output;
    for (int32_t tok : output_tokens) {
        if (tok == asr_text_id) {
            raw_output += "<asr_text>";
        } else {
            raw_output += decoder_.decode_token(tok);
        }
    }

    auto [parsed_lang, parsed_text] = parse_asr_output_text(raw_output, params.language);
    result.language = std::move(parsed_lang);
    result.text = std::move(parsed_text);
    result.success = true;

    result.t_total_ms = get_time_ms() - t_total_start;

    if (params.print_timing) {
        GGML_LOG_INFO("%s: [Timing]\n", __func__);
        GGML_LOG_INFO("    Mel spectrogram: %lld ms\n", static_cast<long long>(result.t_mel_ms));
        GGML_LOG_INFO("    Audio encoding:  %lld ms\n", static_cast<long long>(result.t_encode_ms));
        GGML_LOG_INFO("    Text decoding:   %lld ms\n", static_cast<long long>(result.t_decode_ms));
        GGML_LOG_INFO("    Total:           %lld ms\n", static_cast<long long>(result.t_total_ms));
        GGML_LOG_INFO("    Tokens generated: %zu\n", output_tokens.size());
    }

    return result;
}

std::vector<int32_t> Qwen3ASR::build_input_tokens(int32_t n_audio_frames,
                                                  const std::string & language) {
    const auto & cfg = decoder_.get_config();

    std::vector<int32_t> tokens;
    tokens.reserve(static_cast<size_t>(n_audio_frames) + 32);

    // Chat template:
    // <|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|>...<|audio_end|><|im_end|>\n<|im_start|>assistant\n
    // Optional forced-language prefix: language <CanonicalName><asr_text>
    const int32_t im_start = decoder_.find_token_id("<|im_start|>").value_or(151644);
    const int32_t im_end = decoder_.find_token_id("<|im_end|>").value_or(151645);
    const int32_t system_token = 8948;
    const int32_t user_token = 872;
    const int32_t assistant_token = 77091;
    const int32_t newline = 198;

    tokens.push_back(im_start);
    tokens.push_back(system_token);
    tokens.push_back(newline);
    tokens.push_back(im_end);
    tokens.push_back(newline);

    tokens.push_back(im_start);
    tokens.push_back(user_token);
    tokens.push_back(newline);

    tokens.push_back(cfg.audio_start_token_id);
    for (int32_t i = 0; i < n_audio_frames; ++i) {
        tokens.push_back(cfg.audio_pad_token_id);
    }
    tokens.push_back(cfg.audio_end_token_id);

    tokens.push_back(im_end);
    tokens.push_back(newline);
    tokens.push_back(im_start);
    tokens.push_back(assistant_token);
    tokens.push_back(newline);

    const std::string canonical_lang = normalize_language_name(language);
    if (!canonical_lang.empty()) {
        const std::vector<int32_t> lang_tokens = decoder_.encode_text("language " + canonical_lang);
        tokens.insert(tokens.end(), lang_tokens.begin(), lang_tokens.end());
        const int32_t asr_text_id = decoder_.find_token_id("<asr_text>").value_or(151704);
        tokens.push_back(asr_text_id);
    }

    return tokens;
}

bool Qwen3ASR::decode_greedy(const std::vector<int32_t> & input_tokens,
                             const std::vector<float> & audio_features,
                             int32_t n_audio_frames,
                             const transcribe_params & params,
                             std::vector<int32_t> & output_tokens) {
    const auto & cfg = decoder_.get_config();
    output_tokens.clear();

    if (params.max_tokens <= 0) {
        return true;
    }

    const int32_t n_ctx_needed = static_cast<int32_t>(input_tokens.size()) + params.max_tokens;
    if (!decoder_.init_kv_cache(n_ctx_needed)) {
        error_msg_ = "Failed to initialize KV cache: " + decoder_.get_error();
        return false;
    }

    int32_t audio_start_pos = -1;
    for (size_t i = 0; i < input_tokens.size(); ++i) {
        if (input_tokens[i] == cfg.audio_start_token_id) {
            audio_start_pos = static_cast<int32_t>(i + 1);
            break;
        }
    }
    if (audio_start_pos < 0 || audio_start_pos + n_audio_frames > static_cast<int32_t>(input_tokens.size())) {
        error_msg_ = "Invalid audio placeholder span in input tokens";
        return false;
    }

    auto is_stop_token = [&](int32_t tok) {
        return tok == cfg.eos_token_id || tok == cfg.pad_token_id || tok == 151645 || tok == 151643;
    };

    int32_t next_token = 0;
    {
        QWEN3_TIMER("decode.initial_forward");
        if (!decoder_.forward_with_audio_greedy(
                input_tokens.data(), static_cast<int32_t>(input_tokens.size()),
                audio_features.data(), n_audio_frames,
                audio_start_pos, 0, next_token)) {
            error_msg_ = "Initial forward pass failed: " + decoder_.get_error();
            return false;
        }
    }

    if (is_stop_token(next_token)) {
        return true;
    }

    output_tokens.push_back(next_token);
    if (progress_callback_) {
        progress_callback_(1, params.max_tokens);
    }

    int32_t n_past = static_cast<int32_t>(input_tokens.size());

    while (static_cast<int32_t>(output_tokens.size()) < params.max_tokens) {
        const int32_t single_token = next_token;
        {
            QWEN3_TIMER("decode.token");
            if (!decoder_.forward_greedy(&single_token, 1, n_past, next_token)) {
                error_msg_ = "Forward pass failed at token " +
                             std::to_string(output_tokens.size()) + ": " + decoder_.get_error();
                return false;
            }
        }

        n_past += 1;
        if (is_stop_token(next_token)) {
            break;
        }

        output_tokens.push_back(next_token);

        if (progress_callback_) {
            progress_callback_(static_cast<int>(output_tokens.size()), params.max_tokens);
        }

        if (params.print_progress && output_tokens.size() % 10 == 0) {
            GGML_LOG_INFO("Generated %zu tokens...\n", output_tokens.size());
        }
    }

    return true;
}

int32_t Qwen3ASR::sample_greedy(const float * logits, int32_t vocab_size) {
    int32_t max_idx = 0;
    float max_val = logits[0];

    for (int32_t i = 1; i < vocab_size; ++i) {
        if (logits[i] > max_val) {
            max_val = logits[i];
            max_idx = i;
        }
    }

    return max_idx;
}

void Qwen3ASR::set_progress_callback(progress_callback_t callback) {
    progress_callback_ = std::move(callback);
}

bool load_audio_file(const std::string & path, std::vector<float> & samples, int & sample_rate) {
    return load_wav(path, samples, sample_rate);
}

} // namespace qwen3_asr
