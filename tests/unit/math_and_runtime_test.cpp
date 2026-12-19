#include <qwen3_asr/converter.h>
#include <qwen3_asr/qwen3_asr.h>

#include "runtime_api.h"
#include "mel_spectrogram.h"

#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

class TemporaryDirectory {
  public:
    TemporaryDirectory() {
        const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
        path_ = std::filesystem::temp_directory_path() / ("qwen3_asr_math_test_" + std::to_string(nonce));
        std::filesystem::create_directories(path_);
    }

    ~TemporaryDirectory() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }

    const std::filesystem::path & path() const noexcept { return path_; }

  private:
    std::filesystem::path path_;
};

void write_text(const std::filesystem::path & path, const std::string & text) {
    std::ofstream out(path, std::ios::binary);
    require(static_cast<bool>(out) && static_cast<bool>(out.write(text.data(), static_cast<std::streamsize>(text.size()))),
            "Failed to write text fixture: " + path.string());
}

void write_u64(std::ofstream & out, std::uint64_t value) {
    std::array<unsigned char, 8> bytes{};
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<unsigned char>((value >> (i * 8)) & 0xffU);
    }
    out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

void test_slaney_mel_and_fft() {
    MelFilters filters;
    generate_mel_filters(filters, QWEN_N_MELS, QWEN_N_FFT, QWEN_SAMPLE_RATE);
    require(filters.n_mel == QWEN_N_MELS && filters.n_fft == QWEN_N_FFT_BINS,
            "Unexpected mel filterbank dimensions");
    require(filters.data.size() == static_cast<std::size_t>(QWEN_N_MELS * QWEN_N_FFT_BINS),
            "Unexpected mel filterbank buffer size");

    auto row_sum = [&](int m) {
        double s = 0.0;
        for (int k = 0; k < filters.n_fft; ++k) {
            s += static_cast<double>(filters.data[static_cast<std::size_t>(m * filters.n_fft + k)]);
        }
        return s;
    };
    auto row_max = [&](int m) {
        float mx = 0.0f;
        for (int k = 0; k < filters.n_fft; ++k) {
            mx = std::max(mx, filters.data[static_cast<std::size_t>(m * filters.n_fft + k)]);
        }
        return mx;
    };

    // Exact HuggingFace WhisperFeatureExtractor Slaney values
    require(std::fabs(row_sum(0) - 0.012373986) < 1e-6, "Slaney filter[0] sum mismatch");
    require(std::fabs(row_sum(63) - 0.024866428) < 1e-6, "Slaney filter[63] sum mismatch");
    require(std::fabs(row_sum(127) - 0.024936044) < 1e-6, "Slaney filter[127] sum mismatch");
    require(std::fabs(row_max(10) - 0.011289184f) < 1e-6f, "Slaney filter[10] peak mismatch");
    require(std::fabs(row_max(64) - 0.018091518f) < 1e-6f, "Slaney filter[64] peak mismatch");
    require(std::fabs(row_max(120) - 0.006146714f) < 1e-6f, "Slaney filter[120] peak mismatch");

    // Deterministic 0.5s signal: 440 Hz + 1000 Hz
    constexpr int n_samples = 8000;
    std::vector<float> sig(n_samples);
    for (int i = 0; i < n_samples; ++i) {
        sig[static_cast<std::size_t>(i)] = static_cast<float>(
            0.6 * std::sin(2.0 * kPi * 440.0 * i / QWEN_SAMPLE_RATE) +
            0.3 * std::sin(2.0 * kPi * 1000.0 * i / QWEN_SAMPLE_RATE));
    }

    MelSpectrogram mel_1t;
    MelSpectrogram mel_4t;
    require(log_mel_spectrogram(sig.data(), n_samples, filters, mel_1t, 1), "log_mel_spectrogram (1 thread) failed");
    require(log_mel_spectrogram(sig.data(), n_samples, filters, mel_4t, 4), "log_mel_spectrogram (4 threads) failed");
    require(mel_1t.n_mel == 128 && mel_1t.n_len == 50, "Unexpected mel frame count for 0.5s audio");

    // Exact bitwise determinism across thread counts
    const float diff_threads = compare_mel(mel_1t, mel_4t);
    require(diff_threads == 0.0f, "Multi-threaded log_mel_spectrogram is not bitwise deterministic");

    // Numerical parity against independent Python DFT reference
    auto at = [&](int m, int t) {
        return mel_1t.data[static_cast<std::size_t>(m * mel_1t.n_len + t)];
    };
    require(std::fabs(at(0, 0) - 0.98935146f) < 2e-4f, "mel[0,0] deviates from DFT reference");
    require(std::fabs(at(15, 10) - (-0.47505526f)) < 2e-4f, "mel[15,10] deviates from DFT reference");
    require(std::fabs(at(35, 25) - (-0.47505526f)) < 2e-4f, "mel[35,25] deviates from DFT reference");
    require(std::fabs(at(127, 49) - (-0.38683722f)) < 2e-4f, "mel[127,49] deviates from DFT reference");

    // Peak bins for 440 Hz (~bin 18) and 1000 Hz (~bin 42) must clearly stand above the clamped floor
    int peak_440_bin = -1;
    float peak_440_val = -10.0f;
    for (int m = 15; m <= 22; ++m) {
        if (at(m, 25) > peak_440_val) {
            peak_440_val = at(m, 25);
            peak_440_bin = m;
        }
    }
    require(peak_440_bin >= 17 && peak_440_bin <= 20 && peak_440_val > 0.5f,
            "440 Hz spectral peak missing from mel spectrogram");

    // Edge cases: empty / null / ultra-short audio must not crash
    MelSpectrogram mel_edge;
    require(!log_mel_spectrogram(nullptr, 100, filters, mel_edge, 1), "Null samples must be rejected");
    require(!log_mel_spectrogram(sig.data(), 0, filters, mel_edge, 1), "Zero samples must be rejected");
    for (int short_len : {1, 10, 160, 200, 399}) {
        MelSpectrogram mel_short;
        const bool ok = log_mel_spectrogram(sig.data(), short_len, filters, mel_short, 2);
        if (ok) {
            for (float v : mel_short.data) {
                require(std::isfinite(v), "Short-audio mel produced non-finite value");
            }
        }
    }
}

void test_feat_extract_output_length() {
    // Exact PyTorch Qwen3ASR _get_feat_extract_output_lengths(input_lengths)
    auto py_ref = [](int32_t len) -> int32_t {
        if (len <= 0) return 0;
        const int32_t leave = len % 100;
        const int32_t feat = (leave - 1) / 2 + 1;
        const int32_t out = ((feat - 1) / 2 + 1 - 1) / 2 + 1 + (len / 100) * 13;
        return out;
    };
    // Note: in Python integer floor division, (-1) // 2 == -1, so for leave == 0:
    // feat = (-1)//2 + 1 = 0, ((0-1)//2 + 1 - 1)//2 + 1 = ((-1)+1-1)//2 + 1 = (-1)//2 + 1 = 0 -> (len/100)*13!
    auto py_ref_exact = [](int32_t len) -> int32_t {
        if (len <= 0) return 0;
        auto floor_div2 = [](int32_t x) -> int32_t {
            return (x >= 0) ? (x / 2) : ((x - 1) / 2);
        };
        const int32_t leave = len % 100;
        const int32_t feat = floor_div2(leave - 1) + 1;
        const int32_t step2 = floor_div2(feat - 1) + 1;
        const int32_t step3 = floor_div2(step2 - 1) + 1;
        return step3 + (len / 100) * 13;
    };
    (void)py_ref;

    for (int32_t len : {0, 1, 2, 7, 8, 9, 50, 99, 100, 101, 199, 200, 201, 300, 800, 3000}) {
        const int32_t got = qwen3_asr_core::feat_extract_output_length(len, 50);
        const int32_t expected = py_ref_exact(len);
        require(got == expected,
                "feat_extract_output_length(" + std::to_string(len) + ") = " + std::to_string(got) +
                ", expected " + std::to_string(expected));
    }
    require(qwen3_asr_core::feat_extract_output_length(100, 50) == 13, "100 frames must produce 13 tokens");
    require(qwen3_asr_core::feat_extract_output_length(200, 50) == 26, "200 frames must produce 26 tokens");
    require(qwen3_asr_core::feat_extract_output_length(800, 50) == 104, "800 frames must produce 104 tokens");
}

void test_asr_text_helpers() {
    using qwen3_asr_core::detect_and_fix_repetitions;
    using qwen3_asr_core::normalize_language_name;
    using qwen3_asr_core::parse_asr_output_text;

    require(normalize_language_name("en") == "English", "ISO 'en' normalization failed");
    require(normalize_language_name("DE") == "German", "ISO 'DE' normalization failed");
    require(normalize_language_name("zh") == "Chinese", "ISO 'zh' normalization failed");
    require(normalize_language_name("  fr  ") == "French", "Trimmed ISO 'fr' normalization failed");
    require(normalize_language_name("GERMAN") == "German", "Uppercase language normalization failed");
    require(normalize_language_name("yue") == "Cantonese", "ISO 'yue' normalization failed");
    require(normalize_language_name("   ").empty(), "Whitespace language must normalize to empty");

    {
        const auto [lang, text] = parse_asr_output_text("language English<asr_text>Hello, world!");
        require(lang == "English" && text == "Hello, world!", "Auto-detect parse failed");
    }
    {
        const auto [lang, text] = parse_asr_output_text("language None<asr_text>");
        require(lang.empty() && text.empty(), "Silence ('language None') parse failed");
    }
    {
        const auto [lang, text] = parse_asr_output_text("  Hallo Welt. ", "de");
        require(lang == "German" && text == "Hallo Welt.", "Forced language parse failed");
    }
    {
        const auto [lang, text] = parse_asr_output_text("plain text without tag");
        require(lang.empty() && text == "plain text without tag", "Fallback parse failed");
    }

    // Repetition detection
    const std::string normal = "The quick brown fox jumps over the lazy dog.";
    require(detect_and_fix_repetitions(normal) == normal, "Normal text was modified by repetition filter");

    const std::string char_rep = "prefix " + std::string(50, 'a') + " suffix";
    const std::string char_fixed = detect_and_fix_repetitions(char_rep, 20, 20);
    require(char_fixed.size() < char_rep.size(), "Character repetition was not collapsed");

    std::string phrase_rep = "Start: ";
    for (int i = 0; i < 30; ++i) {
        phrase_rep += "abc ";
    }
    const std::string phrase_fixed = detect_and_fix_repetitions(phrase_rep, 20, 20);
    require(phrase_fixed.size() < phrase_rep.size(), "Periodic phrase repetition was not collapsed");
}

void test_aligner_word_splitting_and_lis() {
    using qwen3_asr_core::fix_timestamp_classes_lis;
    using qwen3_asr_core::split_alignment_words;

    {
        const auto words = split_alignment_words("Don't stop, it's 2026!", "English");
        const std::vector<std::string> expected = {"Don't", "stop", "it's", "2026"};
        require(words == expected, "English punctuation/apostrophe splitting failed");
    }
    {
        const auto words = split_alignment_words("你好，世界！", "Chinese");
        const std::vector<std::string> expected = {"你", "好", "世", "界"};
        require(words == expected, "Chinese CJK punctuation splitting failed");
    }
    {
        const auto words = split_alignment_words("Hello世界123!", "English");
        const std::vector<std::string> expected = {"Hello", "世", "界", "123"};
        require(words == expected, "Mixed Latin+CJK splitting failed");
    }
    {
        const auto words = split_alignment_words("...?!，。", "English");
        require(words.empty(), "Punctuation-only input must yield empty word list");
    }

    // LIS monotonicity on noisy timestamps
    const std::vector<std::vector<int32_t>> cases = {
        {},
        {5},
        {1, 2, 3, 4, 5},
        {50, 2, 3, 4, 1},
        {10, 20, 5, 25, 30, 12, 40},
        {9, 9, 9, 9},
        {100, 90, 80, 70},
    };
    for (const auto & seq : cases) {
        const auto fixed = fix_timestamp_classes_lis(seq);
        require(fixed.size() == seq.size(), "LIS output size mismatch");
        for (std::size_t i = 1; i < fixed.size(); ++i) {
            require(fixed[i] >= fixed[i - 1], "LIS output is not non-decreasing");
        }
    }
}

void write_safetensors_file(const std::filesystem::path & path,
                            const std::vector<std::pair<std::string, std::pair<std::vector<std::uint64_t>, std::vector<float>>>> & tensors) {
    std::ostringstream header_json;
    header_json << '{';
    std::uint64_t offset = 0;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto & [name, payload] = tensors[i];
        const auto & shape = payload.first;
        const auto & data = payload.second;
        header_json << (i == 0 ? "" : ",") << '"' << name << R"(":{"dtype":"F32","shape":[)";
        for (std::size_t d = 0; d < shape.size(); ++d) {
            header_json << (d == 0 ? "" : ",") << shape[d];
        }
        const std::uint64_t bytes = data.size() * sizeof(float);
        header_json << R"(],"data_offsets":[)" << offset << ',' << (offset + bytes) << "]}";
        offset += bytes;
    }
    header_json << '}';
    const std::string header = header_json.str();

    std::ofstream out(path, std::ios::binary);
    require(static_cast<bool>(out), "Failed to open safetensors file for writing");
    write_u64(out, header.size());
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto & [name, payload] : tensors) {
        (void)name;
        out.write(reinterpret_cast<const char *>(payload.second.data()),
                  static_cast<std::streamsize>(payload.second.size() * sizeof(float)));
    }
    require(static_cast<bool>(out), "Failed writing safetensors payload");
}

void test_streaming_converter_accuracy_multishard_and_cancel(const std::filesystem::path & root) {
    const auto model_dir = root / "multishard_1_7b_like";
    std::filesystem::create_directories(model_dir);

    // 1.7B-style audio metadata + multi-shard Safetensors index
    write_text(model_dir / "config.json",
               R"({"thinker_config":{"model_type":"qwen3_asr","audio_config":{"encoder_layers":24,"d_model":1024,"encoder_attention_heads":16,"encoder_ffn_dim":4096,"num_mel_bins":128,"downsample_hidden_size":480,"n_window":50,"n_window_infer":800,"layer_norm_eps":0.00001},"text_config":{"num_hidden_layers":28,"hidden_size":2048,"num_attention_heads":16,"num_key_value_heads":8,"intermediate_size":6144,"head_dim":128,"rope_theta":1000000,"rms_norm_eps":0.000001,"vocab_size":4}}})");
    write_text(model_dir / "vocab.json", R"({"[PAD0]":0,"hello":1,"world":2,"!":3})");
    write_text(model_dir / "tokenizer_config.json", R"({"eos_token":"<eos>"})");
    write_text(model_dir / "model.safetensors.index.json",
               R"({"weight_map":{"thinker.model.embed_tokens.weight":"shard-1.safetensors","thinker.model.layers.0.self_attn.q_proj.weight":"shard-1.safetensors","thinker.audio_tower.layers.0.self_attn.k_proj.bias":"shard-2.safetensors","thinker.audio_tower.conv2d1.weight":"shard-2.safetensors"}})");

    std::vector<float> q_proj(64 * 32);
    for (std::size_t i = 0; i < q_proj.size(); ++i) {
        q_proj[i] = static_cast<float>(std::sin(static_cast<double>(i) * 0.13) * 0.75);
    }
    std::vector<float> embd(4 * 32, 0.25f);
    std::vector<float> bias(32);
    for (std::size_t i = 0; i < bias.size(); ++i) {
        bias[i] = static_cast<float>(i) * 0.05f - 0.8f;
    }
    std::vector<float> conv(2 * 3 * 2 * 32);
    for (std::size_t i = 0; i < conv.size(); ++i) {
        conv[i] = static_cast<float>(std::cos(static_cast<double>(i) * 0.07) * 0.5);
    }

    write_safetensors_file(model_dir / "shard-1.safetensors", {
        {"thinker.model.embed_tokens.weight", {{4, 32}, embd}},
        {"thinker.model.layers.0.self_attn.q_proj.weight", {{64, 32}, q_proj}},
    });
    write_safetensors_file(model_dir / "shard-2.safetensors", {
        {"thinker.audio_tower.layers.0.self_attn.k_proj.bias", {{32}, bias}},
        {"thinker.audio_tower.conv2d1.weight", {{2, 3, 2, 32}, conv}},
    });

    struct QuantCheck {
        qwen3_asr::ConverterOutputType out_type;
        ggml_type expected_type;
        float max_abs_err;
        const char * name;
    };
    const QuantCheck checks[] = {
        {qwen3_asr::ConverterOutputType::F32, GGML_TYPE_F32, 0.0f, "f32"},
        {qwen3_asr::ConverterOutputType::F16, GGML_TYPE_F16, 2e-3f, "f16"},
        {qwen3_asr::ConverterOutputType::Q8_0, GGML_TYPE_Q8_0, 2e-2f, "q8_0"},
        {qwen3_asr::ConverterOutputType::Q4_1, GGML_TYPE_Q4_1, 0.15f, "q4_1"},
    };

    for (const auto & chk : checks) {
        const auto out_path = root / (std::string("stream_") + chk.name + ".gguf");
        std::vector<std::size_t> progress_counts;
        qwen3_asr::ConverterOptions opts;
        opts.output_type = chk.out_type;
        opts.strict_missing_tensors = false;
        opts.progress_callback = [&](const qwen3_asr::ConverterProgress & p) {
            progress_counts.push_back(static_cast<std::size_t>(p.completed_tensors));
            require(p.completed_tensors <= p.total_tensors, "Progress completed > total");
        };

        const auto res = qwen3_asr::convert_safetensors_to_gguf(model_dir, out_path, opts);
        require(res.converted_tensor_count == 4, "Multi-shard conversion missed tensors");
        require(!progress_counts.empty() && progress_counts.back() == 4, "Progress callback did not reach completion");
        for (std::size_t i = 1; i < progress_counts.size(); ++i) {
            require(progress_counts[i] >= progress_counts[i - 1], "Progress callback was not monotonic");
        }

        // Read back via GGUF and verify metadata + exact tensor payload dequantization
        gguf_init_params params{};
        params.no_alloc = true;
        ggml_context * meta_ctx = nullptr;
        params.ctx = &meta_ctx;
        gguf_context * ctx = gguf_init_from_file(out_path.string().c_str(), params);
        require(ctx != nullptr, "Failed to reopen streamed GGUF");

        const int eps_key = gguf_find_key(ctx, "qwen3-asr.audio.encoder.layer_norm_eps");
        const int nwin_key = gguf_find_key(ctx, "qwen3-asr.audio.n_window");
        const int nwin_inf_key = gguf_find_key(ctx, "qwen3-asr.audio.n_window_infer");
        require(eps_key >= 0 && std::fabs(gguf_get_val_f32(ctx, eps_key) - 1e-5f) < 1e-9f,
                "Missing or wrong audio.encoder.layer_norm_eps metadata");
        require(nwin_key >= 0 && gguf_get_val_u32(ctx, nwin_key) == 50,
                "Missing or wrong audio.n_window metadata");
        require(nwin_inf_key >= 0 && gguf_get_val_u32(ctx, nwin_inf_key) == 800,
                "Missing or wrong audio.n_window_infer metadata");

        const int q_id = gguf_find_tensor(ctx, "blk.0.attn_q.weight");
        require(q_id >= 0, "Missing blk.0.attn_q.weight");
        require(gguf_get_tensor_type(ctx, q_id) == chk.expected_type, "Unexpected tensor type");
        const std::size_t data_offset = gguf_get_data_offset(ctx);
        const std::size_t tensor_offset = gguf_get_tensor_offset(ctx, q_id);
        const std::size_t tensor_size = gguf_get_tensor_size(ctx, q_id);

        std::ifstream fin(out_path, std::ios::binary);
        fin.seekg(static_cast<std::streamoff>(data_offset + tensor_offset), std::ios::beg);
        std::vector<std::uint8_t> raw(tensor_size);
        fin.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(tensor_size));
        require(static_cast<bool>(fin), "Failed to read tensor bytes from streamed GGUF");

        std::vector<float> decoded(q_proj.size(), 0.0f);
        if (chk.expected_type == GGML_TYPE_F32) {
            std::copy_n(reinterpret_cast<const float *>(raw.data()), q_proj.size(), decoded.data());
        } else {
            const auto * traits = ggml_get_type_traits(chk.expected_type);
            require(traits != nullptr && traits->to_float != nullptr, "Missing GGML dequantizer");
            traits->to_float(raw.data(), decoded.data(), static_cast<int64_t>(q_proj.size()));
        }

        float max_err = 0.0f;
        for (std::size_t i = 0; i < q_proj.size(); ++i) {
            max_err = std::max(max_err, std::fabs(decoded[i] - q_proj[i]));
        }
        require(max_err <= chk.max_abs_err,
                std::string("Quantization error too high for ") + chk.name + ": " + std::to_string(max_err));

        // Verify 1D bias stayed bit-exact F32
        const int b_id = gguf_find_tensor(ctx, "audio.encoder.blk.0.attn_k.bias");
        require(b_id >= 0 && gguf_get_tensor_type(ctx, b_id) == GGML_TYPE_F32, "1D bias did not stay F32");
        fin.seekg(static_cast<std::streamoff>(data_offset + gguf_get_tensor_offset(ctx, b_id)), std::ios::beg);
        std::vector<float> decoded_bias(bias.size(), 0.0f);
        fin.read(reinterpret_cast<char *>(decoded_bias.data()),
                 static_cast<std::streamsize>(bias.size() * sizeof(float)));
        require(decoded_bias == bias, "1D F32 bias payload was not bit-exact");

        gguf_free(ctx);
        if (meta_ctx) ggml_free(meta_ctx);
    }

    // Cancellation test: cancel on 2nd tensor and confirm no final or .part file remains
    const auto canceled_path = root / "canceled.gguf";
    qwen3_asr::ConverterOptions cancel_opts;
    cancel_opts.strict_missing_tensors = false;
    int cancel_checks = 0;
    cancel_opts.should_cancel = [&]() {
        return (++cancel_checks >= 2);
    };
    bool threw = false;
    try {
        (void)qwen3_asr::convert_safetensors_to_gguf(model_dir, canceled_path, cancel_opts);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    require(threw, "Canceled conversion did not throw");
    require(!std::filesystem::exists(canceled_path), "Canceled conversion published output file");
    require(!std::filesystem::exists(canceled_path.string() + ".part"),
            "Canceled conversion leaked temporary .part file");
}

void test_malformed_gguf_rejection(const std::filesystem::path & root) {
    const auto missing = root / "does_not_exist.gguf";
    const auto empty = root / "empty.gguf";
    const auto garbage = root / "garbage.gguf";
    const auto truncated = root / "truncated.gguf";

    write_text(empty, "");
    write_text(garbage, "NOT_A_VALID_GGUF_FILE_PAYLOAD_1234567890");
    write_text(truncated, "GGUF\x03\x00\x00\x00\x01\x00\x00\x00");

    for (const auto & bad_path : {missing, empty, garbage, truncated}) {
        qwen3_asr_core::Qwen3ASR asr;
        require(!asr.load_model(bad_path.string()),
                "Qwen3ASR unexpectedly loaded malformed GGUF: " + bad_path.string());

        qwen3_asr_core::ForcedAligner aligner;
        require(!aligner.load_model(bad_path.string()),
                "ForcedAligner unexpectedly loaded malformed GGUF: " + bad_path.string());
    }
}

} // namespace

int main() {
    try {
        TemporaryDirectory tmp;
        test_slaney_mel_and_fft();
        test_feat_extract_output_length();
        test_asr_text_helpers();
        test_aligner_word_splitting_and_lis();
        test_streaming_converter_accuracy_multishard_and_cancel(tmp.path());
        test_malformed_gguf_rejection(tmp.path());
    } catch (const std::exception & err) {
        std::cerr << "Math & runtime test failed: " << err.what() << '\n';
        return 1;
    }
    std::cout << "Math & runtime tests passed\n";
    return 0;
}
