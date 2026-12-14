#include "qwen3_asr/converter.h"

#include "converter/json_utils.h"
#include "converter/safetensors_file.h"
#include "converter/safetensors_index.h"

#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace qwen3_asr {
namespace {

using Json = qwen3_asr::converter::detail::Json;
constexpr std::uint64_t kMaxJsonFileBytes = 64ull * 1024ull * 1024ull;
constexpr std::size_t kMaxVocabularySize = 1'000'000;

struct Params {
    bool forced = false;
    std::string name;
    int32_t audio_layers = 18, audio_d = 896, audio_heads = 14, audio_ffn = 3584;
    int32_t mel_bins = 128, conv_channels = 480;
    int32_t text_layers = 28, text_hidden = 1024, text_heads = 16, text_kv = 8;
    int32_t text_intermediate = 3072, text_head_dim = 128, vocab = 151936;
    float rope_theta = 1000000.0f, rms_eps = 1e-6f;
    int32_t audio_start = 151669, audio_end = 151670, audio_pad = 151676;
    int32_t classify_num = 5000, timestamp_token = 151705;
};

std::string utf8(const std::filesystem::path &p) {
    auto s = p.u8string();
    return std::string(reinterpret_cast<const char *>(s.data()), s.size());
}

std::string read_text(const std::filesystem::path &p) {
    std::error_code ec;
    const auto file_size = std::filesystem::file_size(p, ec);
    if (ec)
        throw std::runtime_error("Cannot determine size of '" + utf8(p) + "': " + ec.message());
    if (file_size > kMaxJsonFileBytes || file_size > std::numeric_limits<std::size_t>::max() ||
        file_size > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()))
        throw std::runtime_error("JSON file exceeds the supported size limit: '" + utf8(p) + "'");
    std::ifstream f(p, std::ios::binary);
    if (!f)
        throw std::runtime_error("Cannot open model file '" + utf8(p) + "'");
    std::string s(static_cast<std::size_t>(file_size), '\0');
    if (!s.empty() && !f.read(s.data(), static_cast<std::streamsize>(s.size())))
        throw std::runtime_error("Truncated model file '" + utf8(p) + "'");
    return s;
}

Json read_json(const std::filesystem::path &p) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(p, ec) || ec)
        throw std::runtime_error("Missing required model file '" + utf8(p) + "'");
    return converter::detail::parse_json_no_duplicate_keys(read_text(p), p);
}

int32_t i32(const Json &o, const char *k, int32_t d) {
    auto it = o.find(k);
    if (it == o.end())
        return d;
    if (!it->is_number_integer())
        throw std::runtime_error(std::string("Config field '") + k + "' must be an integer");
    int64_t v = it->get<int64_t>();
    if (v < INT32_MIN || v > INT32_MAX)
        throw std::runtime_error(std::string("Config field '") + k + "' is out of range");
    return static_cast<int32_t>(v);
}

float f32(const Json &o, const char *k, float d) {
    auto it = o.find(k);
    if (it == o.end())
        return d;
    if (!it->is_number())
        throw std::runtime_error(std::string("Config field '") + k + "' must be a number");
    double v = it->get<double>();
    if (!std::isfinite(v) || v <= 0.0 || v > std::numeric_limits<float>::max())
        throw std::runtime_error(std::string("Config field '") + k + "' is outside the supported range");
    return static_cast<float>(v);
}

Params load_params(const std::filesystem::path &root) {
    Json c = read_json(root / "config.json");
    auto ti = c.find("thinker_config");
    if (ti == c.end() || !ti->is_object())
        throw std::runtime_error("Config 'thinker_config' is missing or invalid");
    const Json &t = *ti;
    const auto model_type = t.value("model_type", std::string{});
    if (model_type != "qwen3_asr" && model_type != "qwen3_forced_aligner")
        throw std::runtime_error("Unsupported thinker model_type '" + model_type + "'");
    Json a = t.value("audio_config", Json::object());
    Json x = t.value("text_config", Json::object());
    Params p;
    p.forced = model_type == "qwen3_forced_aligner";
    p.name = p.forced ? "Qwen3-ForcedAligner-0.6B"
                      : (std::filesystem::exists(root / "model.safetensors.index.json") ? "Qwen3-ASR-1.7B"
                                                                                        : "Qwen3-ASR-0.6B");
    p.audio_layers = i32(a, "encoder_layers", i32(a, "num_hidden_layers", 18));
    p.audio_d = i32(a, "d_model", 896);
    p.audio_heads = i32(a, "encoder_attention_heads", 14);
    p.audio_ffn = i32(a, "encoder_ffn_dim", 3584);
    p.mel_bins = i32(a, "num_mel_bins", 128);
    p.conv_channels = i32(a, "downsample_hidden_size", 480);
    p.text_layers = i32(x, "num_hidden_layers", 28);
    p.text_hidden = i32(x, "hidden_size", 1024);
    p.text_heads = i32(x, "num_attention_heads", 16);
    p.text_kv = i32(x, "num_key_value_heads", 8);
    p.text_intermediate = i32(x, "intermediate_size", 3072);
    p.text_head_dim = i32(x, "head_dim", 128);
    p.rope_theta = f32(x, "rope_theta", 1000000.0f);
    p.rms_eps = f32(x, "rms_norm_eps", 1e-6f);
    p.vocab = i32(x, "vocab_size", 151936);
    p.audio_start = i32(t, "audio_start_token_id", 151669);
    p.audio_end = i32(t, "audio_end_token_id", 151670);
    p.audio_pad = i32(t, "audio_token_id", 151676);
    if (p.forced) {
        p.classify_num = i32(t, "classify_num", 5000);
        p.timestamp_token = i32(c, "timestamp_token_id", 151705);
    }
    if (p.audio_layers <= 0 || p.audio_d <= 0 || p.audio_heads <= 0 || p.audio_ffn <= 0 || p.mel_bins <= 0 ||
        p.conv_channels <= 0 || p.text_layers <= 0 || p.text_hidden <= 0 || p.text_heads <= 0 || p.text_kv <= 0 ||
        p.text_intermediate <= 0 || p.text_head_dim <= 0 || p.vocab <= 0 || (p.forced && p.classify_num <= 0))
        throw std::runtime_error("Model configuration contains non-positive dimensions");
    return p;
}

std::optional<std::string> map_name(const std::string &n) {
    static const std::map<std::string, std::string> direct = {
        {"thinker.audio_tower.conv2d1.weight", "audio.encoder.conv1.weight"},
        {"thinker.audio_tower.conv2d1.bias", "audio.encoder.conv1.bias"},
        {"thinker.audio_tower.conv2d2.weight", "audio.encoder.conv2.weight"},
        {"thinker.audio_tower.conv2d2.bias", "audio.encoder.conv2.bias"},
        {"thinker.audio_tower.conv2d3.weight", "audio.encoder.conv3.weight"},
        {"thinker.audio_tower.conv2d3.bias", "audio.encoder.conv3.bias"},
        {"thinker.audio_tower.conv_out.weight", "audio.encoder.conv_out.weight"},
        {"thinker.audio_tower.conv_out.bias", "audio.encoder.conv_out.bias"},
        {"thinker.audio_tower.layer_norm.weight", "audio.encoder.ln.weight"},
        {"thinker.audio_tower.layer_norm.bias", "audio.encoder.ln.bias"},
        {"thinker.audio_tower.ln_post.weight", "audio.encoder.ln_post.weight"},
        {"thinker.audio_tower.ln_post.bias", "audio.encoder.ln_post.bias"},
        {"thinker.audio_tower.embed_positions.weight", "audio.encoder.pos_embd.weight"},
        {"thinker.audio_tower.proj1.weight", "audio.encoder.proj1.weight"},
        {"thinker.audio_tower.proj1.bias", "audio.encoder.proj1.bias"},
        {"thinker.audio_tower.proj2.weight", "audio.encoder.proj2.weight"},
        {"thinker.audio_tower.proj2.bias", "audio.encoder.proj2.bias"},
        {"thinker.model.embed_tokens.weight", "token_embd.weight"},
        {"thinker.model.norm.weight", "output_norm.weight"},
        {"thinker.lm_head.weight", "output.weight"},
        {"thinker.classify_head.weight", "classify_head.weight"},
        {"thinker.classify_head.bias", "classify_head.bias"},
    };
    auto d = direct.find(n);
    if (d != direct.end())
        return d->second;
    std::smatch m;
    static const std::vector<std::pair<std::regex, std::string>> patterns = {
        {std::regex(R"(thinker\.audio_tower\.layers\.(\d+)\.self_attn\.q_proj\.weight)"),
         "audio.encoder.blk.{}.attn_q.weight"},
        {std::regex(R"(thinker\.audio_tower\.layers\.(\d+)\.self_attn\.k_proj\.weight)"),
         "audio.encoder.blk.{}.attn_k.weight"},
        {std::regex(R"(thinker\.audio_tower\.layers\.(\d+)\.self_attn\.v_proj\.weight)"),
         "audio.encoder.blk.{}.attn_v.weight"},
        {std::regex(R"(thinker\.audio_tower\.layers\.(\d+)\.self_attn\.out_proj\.weight)"),
         "audio.encoder.blk.{}.attn_out.weight"},
        {std::regex(R"(thinker\.audio_tower\.layers\.(\d+)\.self_attn\.q_proj\.bias)"),
         "audio.encoder.blk.{}.attn_q.bias"},
        {std::regex(R"(thinker\.audio_tower\.layers\.(\d+)\.self_attn\.k_proj\.bias)"),
         "audio.encoder.blk.{}.attn_k.bias"},
        {std::regex(R"(thinker\.audio_tower\.layers\.(\d+)\.self_attn\.v_proj\.bias)"),
         "audio.encoder.blk.{}.attn_v.bias"},
        {std::regex(R"(thinker\.audio_tower\.layers\.(\d+)\.self_attn\.out_proj\.bias)"),
         "audio.encoder.blk.{}.attn_out.bias"},
        {std::regex(R"(thinker\.audio_tower\.layers\.(\d+)\.self_attn_layer_norm\.weight)"),
         "audio.encoder.blk.{}.attn_norm.weight"},
        {std::regex(R"(thinker\.audio_tower\.layers\.(\d+)\.self_attn_layer_norm\.bias)"),
         "audio.encoder.blk.{}.attn_norm.bias"},
        {std::regex(R"(thinker\.audio_tower\.layers\.(\d+)\.final_layer_norm\.weight)"),
         "audio.encoder.blk.{}.ffn_norm.weight"},
        {std::regex(R"(thinker\.audio_tower\.layers\.(\d+)\.final_layer_norm\.bias)"),
         "audio.encoder.blk.{}.ffn_norm.bias"},
        {std::regex(R"(thinker\.audio_tower\.layers\.(\d+)\.fc1\.weight)"), "audio.encoder.blk.{}.ffn_up.weight"},
        {std::regex(R"(thinker\.audio_tower\.layers\.(\d+)\.fc1\.bias)"), "audio.encoder.blk.{}.ffn_up.bias"},
        {std::regex(R"(thinker\.audio_tower\.layers\.(\d+)\.fc2\.weight)"), "audio.encoder.blk.{}.ffn_down.weight"},
        {std::regex(R"(thinker\.audio_tower\.layers\.(\d+)\.fc2\.bias)"), "audio.encoder.blk.{}.ffn_down.bias"},
        {std::regex(R"(thinker\.model\.layers\.(\d+)\.input_layernorm\.weight)"), "blk.{}.attn_norm.weight"},
        {std::regex(R"(thinker\.model\.layers\.(\d+)\.self_attn\.q_proj\.weight)"), "blk.{}.attn_q.weight"},
        {std::regex(R"(thinker\.model\.layers\.(\d+)\.self_attn\.k_proj\.weight)"), "blk.{}.attn_k.weight"},
        {std::regex(R"(thinker\.model\.layers\.(\d+)\.self_attn\.v_proj\.weight)"), "blk.{}.attn_v.weight"},
        {std::regex(R"(thinker\.model\.layers\.(\d+)\.self_attn\.o_proj\.weight)"), "blk.{}.attn_output.weight"},
        {std::regex(R"(thinker\.model\.layers\.(\d+)\.self_attn\.q_norm\.weight)"), "blk.{}.attn_q_norm.weight"},
        {std::regex(R"(thinker\.model\.layers\.(\d+)\.self_attn\.k_norm\.weight)"), "blk.{}.attn_k_norm.weight"},
        {std::regex(R"(thinker\.model\.layers\.(\d+)\.post_attention_layernorm\.weight)"), "blk.{}.ffn_norm.weight"},
        {std::regex(R"(thinker\.model\.layers\.(\d+)\.mlp\.gate_proj\.weight)"), "blk.{}.ffn_gate.weight"},
        {std::regex(R"(thinker\.model\.layers\.(\d+)\.mlp\.up_proj\.weight)"), "blk.{}.ffn_up.weight"},
        {std::regex(R"(thinker\.model\.layers\.(\d+)\.mlp\.down_proj\.weight)"), "blk.{}.ffn_down.weight"},
    };
    for (const auto &[re, fmt] : patterns) {
        if (std::regex_match(n, m, re)) {
            auto pos = fmt.find("{}");
            return fmt.substr(0, pos) + m[1].str() + fmt.substr(pos + 2);
        }
    }
    return std::nullopt;
}

bool quantized_name(const std::string &n) {
    if (n.find("token_embd") != std::string::npos || n.find("output.weight") != std::string::npos ||
        n.find("pos_embd") != std::string::npos || n.find("_norm") != std::string::npos ||
        n.find(".ln") != std::string::npos || n.find("ln_post") != std::string::npos ||
        n.find(".bias") != std::string::npos)
        return false;
    return true;
}

uint64_t elements(const std::vector<uint64_t> &s) {
    uint64_t n = 1;
    for (uint64_t d : s) {
        if (d && n > UINT64_MAX / d)
            throw std::runtime_error("Tensor shape overflows");
        n *= d;
    }
    return n;
}

std::vector<float> read_float_tensor(const converter::SafetensorsTensorInfo &t, const std::filesystem::path &p) {
    std::ifstream f(p, std::ios::binary);
    if (!f)
        throw std::runtime_error("Cannot open Safetensors shard '" + utf8(p) + "'");
    auto header = converter::read_safetensors_header(p);
    f.seekg(static_cast<std::streamoff>(header.data_offset + t.data_begin));
    uint64_t bytes = t.data_end - t.data_begin;
    if (bytes > std::numeric_limits<size_t>::max() ||
        bytes > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max()))
        throw std::runtime_error("Tensor '" + t.name + "' is too large for this platform");
    std::vector<uint8_t> raw(static_cast<size_t>(bytes));
    if (!f.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(raw.size())))
        throw std::runtime_error("Truncated tensor '" + t.name + "'");
    uint64_t n = elements(t.shape);
    if (n > std::numeric_limits<size_t>::max())
        throw std::runtime_error("Tensor '" + t.name + "' is too large for this platform");
    std::vector<float> out(static_cast<size_t>(n));
    if (t.dtype == "F32") {
        if (n > UINT64_MAX / sizeof(float))
            throw std::runtime_error("F32 tensor size overflows");
        if (bytes != n * 4)
            throw std::runtime_error("Invalid F32 tensor byte count for '" + t.name + "'");
        std::memcpy(out.data(), raw.data(), raw.size());
    } else if (t.dtype == "F16") {
        if (n > UINT64_MAX / sizeof(uint16_t))
            throw std::runtime_error("F16 tensor size overflows");
        if (bytes != n * 2)
            throw std::runtime_error("Invalid F16 tensor byte count for '" + t.name + "'");
        for (uint64_t i = 0; i < n; ++i) {
            const uint16_t h = static_cast<uint16_t>(raw[2 * i]) | (static_cast<uint16_t>(raw[2 * i + 1]) << 8);
            out[i] = ggml_fp16_to_fp32(static_cast<ggml_fp16_t>(h));
        }
    } else if (t.dtype == "BF16") {
        if (n > UINT64_MAX / sizeof(uint16_t))
            throw std::runtime_error("BF16 tensor size overflows");
        if (bytes != n * 2)
            throw std::runtime_error("Invalid BF16 tensor byte count for '" + t.name + "'");
        for (uint64_t i = 0; i < n; ++i) {
            uint16_t u = static_cast<uint16_t>(raw[2 * i]) | (static_cast<uint16_t>(raw[2 * i + 1]) << 8);
            uint32_t x = static_cast<uint32_t>(u) << 16;
            std::memcpy(&out[i], &x, 4);
        }
    } else {
        throw std::runtime_error("Unsupported tensor dtype '" + t.dtype + "' for '" + t.name +
                                 "' (supported source dtypes: F32, F16, BF16)");
    }
    return out;
}

void set_metadata(gguf_context *g, const Params &p, ConverterOutputType out) {
    gguf_set_val_str(g, "general.architecture", "qwen3-asr");
    gguf_set_val_str(g, "general.name", p.name.c_str());
    gguf_set_val_str(g, "general.basename", p.name.c_str());
    gguf_set_val_u32(g, "general.type", 0);
    gguf_set_val_u32(g, "general.quantization_version", 2);
    uint32_t ft = out == ConverterOutputType::F32    ? 0
                  : out == ConverterOutputType::F16  ? 1
                  : out == ConverterOutputType::Q8_0 ? 7
                                                     : 3;
    gguf_set_val_u32(g, "general.file_type", ft);
    gguf_set_val_u32(g, "qwen3-asr.block_count", static_cast<uint32_t>(p.text_layers));
    gguf_set_val_u32(g, "qwen3-asr.embedding_length", static_cast<uint32_t>(p.text_hidden));
    gguf_set_val_u32(g, "qwen3-asr.feed_forward_length", static_cast<uint32_t>(p.text_intermediate));
    gguf_set_val_u32(g, "qwen3-asr.attention.head_count", static_cast<uint32_t>(p.text_heads));
    gguf_set_val_u32(g, "qwen3-asr.attention.head_count_kv", static_cast<uint32_t>(p.text_kv));
    gguf_set_val_u32(g, "qwen3-asr.attention.key_length", static_cast<uint32_t>(p.text_head_dim));
    gguf_set_val_u32(g, "qwen3-asr.attention.value_length", static_cast<uint32_t>(p.text_head_dim));
    gguf_set_val_f32(g, "qwen3-asr.rope.freq_base", p.rope_theta);
    gguf_set_val_f32(g, "qwen3-asr.attention.layer_norm_rms_epsilon", p.rms_eps);
    gguf_set_val_u32(g, "qwen3-asr.vocab_size", static_cast<uint32_t>(p.vocab));
    gguf_set_val_u32(g, "qwen3-asr.audio.encoder.layer_count", static_cast<uint32_t>(p.audio_layers));
    gguf_set_val_u32(g, "qwen3-asr.audio.encoder.embedding_length", static_cast<uint32_t>(p.audio_d));
    gguf_set_val_u32(g, "qwen3-asr.audio.encoder.attention.head_count", static_cast<uint32_t>(p.audio_heads));
    gguf_set_val_u32(g, "qwen3-asr.audio.encoder.feed_forward_length", static_cast<uint32_t>(p.audio_ffn));
    gguf_set_val_u32(g, "qwen3-asr.audio.num_mel_bins", static_cast<uint32_t>(p.mel_bins));
    gguf_set_val_u32(g, "qwen3-asr.audio.conv_channels", static_cast<uint32_t>(p.conv_channels));
    gguf_set_val_u32(g, "qwen3-asr.audio.start_token_id", static_cast<uint32_t>(p.audio_start));
    gguf_set_val_u32(g, "qwen3-asr.audio.end_token_id", static_cast<uint32_t>(p.audio_end));
    gguf_set_val_u32(g, "qwen3-asr.audio.pad_token_id", static_cast<uint32_t>(p.audio_pad));
    if (p.forced) {
        gguf_set_val_u32(g, "qwen3-asr.classify_num", static_cast<uint32_t>(p.classify_num));
        gguf_set_val_u32(g, "qwen3-asr.timestamp_token_id", static_cast<uint32_t>(p.timestamp_token));
        gguf_set_val_u32(g, "qwen3-asr.timestamp_segment_time", 80);
    }

    gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(g, "tokenizer.ggml.pre", "qwen2");
}

void add_tokenizer(gguf_context *g, const std::filesystem::path &root, const Params &p) {
    Json vocab = read_json(root / "vocab.json");
    Json tok_config = Json::object();
    const auto tcpath = root / "tokenizer_config.json";
    std::error_code ec;
    if (std::filesystem::is_regular_file(tcpath, ec) && !ec)
        tok_config = read_json(tcpath);

    std::map<std::string, uint32_t> reverse_vocab;
    int32_t max_id = -1;
    // Iterate JSON as a string->integer map without relying on object iteration
    // internals.
    for (auto it = vocab.begin(); it != vocab.end(); ++it) {
        if (!it.value().is_number_integer())
            throw std::runtime_error("vocab.json token IDs must be integers");
        int64_t vid = it.value().get<int64_t>();
        if (vid < 0 || vid > INT32_MAX)
            throw std::runtime_error("vocab.json contains an invalid token ID");
        max_id = std::max(max_id, static_cast<int32_t>(vid));
        reverse_vocab.emplace(it.key(), static_cast<uint32_t>(vid));
    }

    if (tok_config.contains("added_tokens_decoder") && tok_config["added_tokens_decoder"].is_object()) {
        for (auto it = tok_config["added_tokens_decoder"].begin(); it != tok_config["added_tokens_decoder"].end();
             ++it) {
            if (!it.value().is_object())
                continue;
            auto ci = it.value().find("content");
            if (ci == it.value().end() || !ci->is_string())
                continue;
            int64_t vid;
            try {
                vid = std::stoll(it.key());
            } catch (...) {
                throw std::runtime_error("Invalid added token ID");
            }
            if (vid < 0 || vid > INT32_MAX)
                throw std::runtime_error("Added token ID is out of range");
            max_id = std::max(max_id, static_cast<int32_t>(vid));
            reverse_vocab[ci->get<std::string>()] = static_cast<uint32_t>(vid);
        }
    }
    const auto requested_count = std::max<std::int64_t>(p.vocab, static_cast<std::int64_t>(max_id) + 1);
    if (requested_count > kMaxVocabularySize)
        throw std::runtime_error("Tokenizer vocabulary exceeds the supported size limit");
    size_t count = static_cast<size_t>(requested_count);
    std::vector<std::string> tokens(count);
    std::vector<uint32_t> types(count, 2); // unused
    for (size_t i = 0; i < count; ++i)
        tokens[i] = "[PAD" + std::to_string(i) + "]";
    for (auto it = vocab.begin(); it != vocab.end(); ++it) {
        int64_t vid = it.value().get<int64_t>();
        tokens[static_cast<size_t>(vid)] = it.key();
        types[static_cast<size_t>(vid)] = 1;
    }
    if (tok_config.contains("added_tokens_decoder") && tok_config["added_tokens_decoder"].is_object()) {
        for (auto it = tok_config["added_tokens_decoder"].begin(); it != tok_config["added_tokens_decoder"].end();
             ++it) {
            if (!it.value().is_object())
                continue;
            auto ci = it.value().find("content");
            if (ci == it.value().end() || !ci->is_string())
                continue;
            uint32_t vid = static_cast<uint32_t>(std::stoul(it.key()));
            tokens[vid] = ci->get<std::string>();
            bool special = it.value().value("special", false);
            types[vid] = special ? 3u : 1u;
        }
    }

    std::vector<const char *> token_ptrs(count);
    for (size_t i = 0; i < count; ++i)
        token_ptrs[i] = tokens[i].c_str();
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", token_ptrs.data(), count);
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_UINT32, types.data(), count);

    std::vector<std::string> merges;
    const auto mp = root / "merges.txt";
    if (std::filesystem::is_regular_file(mp, ec) && !ec) {
        std::ifstream mf(mp);
        std::string line;
        while (std::getline(mf, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n'))
                line.pop_back();
            if (!line.empty() && line.compare(0, 1, "#") != 0)
                merges.push_back(line);
        }
    }
    if (!merges.empty()) {
        std::vector<const char *> mptrs(merges.size());
        for (size_t i = 0; i < merges.size(); ++i)
            mptrs[i] = merges[i].c_str();
        gguf_set_arr_str(g, "tokenizer.ggml.merges", mptrs.data(), mptrs.size());
    }

    auto eos = tok_config.find("eos_token");
    auto special_id = [&](const Json &info) -> std::optional<uint32_t> {
        if (info.is_string()) {
            auto fi = reverse_vocab.find(info.get<std::string>());
            if (fi != reverse_vocab.end())
                return fi->second;
        } else if (info.is_object()) {
            auto ci = info.find("content");
            if (ci != info.end() && ci->is_string()) {
                auto fi = reverse_vocab.find(ci->get<std::string>());
                if (fi != reverse_vocab.end())
                    return fi->second;
            }
        }
        return std::nullopt;
    };
    if (eos != tok_config.end()) {
        if (auto id = special_id(*eos))
            gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", *id);
    }
    auto pad = tok_config.find("pad_token");
    if (pad != tok_config.end()) {
        if (auto id = special_id(*pad))
            gguf_set_val_u32(g, "tokenizer.ggml.pad_token_id", *id);
    }
    auto chat = tok_config.find("chat_template");
    if (chat != tok_config.end() && chat->is_string())
        gguf_set_val_str(g, "tokenizer.chat_template", chat->get<std::string>().c_str());
}

bool write_gguf_file(const gguf_context *context, const std::filesystem::path &path) {
#ifdef _WIN32
    FILE *file = nullptr;
    if (_wfopen_s(&file, path.c_str(), L"wb") != 0)
        return false;
#else
    FILE *file = std::fopen(path.c_str(), "wb");
#endif
    if (!file)
        return false;
    const bool write_ok = gguf_write_to_file_ptr(context, file, false);
    const bool flush_ok = std::fflush(file) == 0;
    const bool close_ok = std::fclose(file) == 0;
    return write_ok && flush_ok && close_ok;
}

ConversionResult convert_impl(const std::filesystem::path &input, const std::filesystem::path &output,
                              const ConverterOptions &opt) {
    if (!std::filesystem::is_directory(input))
        throw std::runtime_error("Input model directory does not exist: " + utf8(input));
    if (output.empty())
        throw std::runtime_error("Output GGUF path must not be empty");
    if (std::string(converter_output_type_name(opt.output_type)) == "unknown")
        throw std::runtime_error("Unsupported converter output type");
    const auto output_path = std::filesystem::absolute(output).lexically_normal();
    std::error_code output_error;
    if (std::filesystem::exists(output_path, output_error) && !opt.overwrite)
        throw std::runtime_error("Output already exists; set overwrite to replace it: " + utf8(output_path));
    if (output_error)
        throw std::runtime_error("Cannot inspect output path '" + utf8(output_path) + "': " + output_error.message());
    Params p = load_params(input);

    converter::IndexedSafetensorsCheckpoint checkpoint;
    bool indexed = std::filesystem::is_regular_file(input / "model.safetensors.index.json");
    if (indexed)
        checkpoint = converter::read_indexed_safetensors(input);
    else {
        auto sf = input / "model.safetensors";
        if (!std::filesystem::is_regular_file(sf))
            throw std::runtime_error("Missing model.safetensors or model.safetensors.index.json");
        checkpoint.model_root = input;
        checkpoint.shard_paths = {sf};
        auto h = converter::read_safetensors_header(sf);
        for (auto &t : h.tensors) {
            checkpoint.tensor_shards.emplace(t.name, sf);
            checkpoint.tensor_data_bytes += t.data_end - t.data_begin;
        }
    }

    gguf_context *g = gguf_init_empty();
    if (!g)
        throw std::runtime_error("Failed to initialize GGUF writer");
    ggml_context *ctx = nullptr;
    std::vector<std::shared_ptr<std::vector<uint8_t>>> data_buffers;
    ConversionResult result;
    try {
        set_metadata(g, p, opt.output_type);
        add_tokenizer(g, input, p);

        ggml_init_params ip = {0, nullptr, true};
        ip.mem_size = checkpoint.tensor_shards.size() * ggml_tensor_overhead() * 2;
        ctx = ggml_init(ip);
        if (!ctx)
            throw std::runtime_error("Failed to initialize GGML tensor context");

        for (const auto &[hf, shard] : checkpoint.tensor_shards) {
            auto mapped = map_name(hf);
            if (!mapped)
                throw std::runtime_error("Unsupported tensor (no GGML mapping): '" + hf + "'");
            const auto header = converter::read_safetensors_header(shard);
            const converter::SafetensorsTensorInfo *ti = nullptr;
            for (const auto &t : header.tensors)
                if (t.name == hf) {
                    ti = &t;
                    break;
                }
            if (!ti)
                throw std::runtime_error("Missing tensor '" + hf + "' in Safetensors shard");
            if (ti->shape.size() > GGML_MAX_DIMS)
                throw std::runtime_error("Tensor '" + hf + "' exceeds GGML_MAX_DIMS");
            for (const auto dimension : ti->shape) {
                if (dimension == 0 || dimension > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
                    throw std::runtime_error("Tensor '" + hf + "' has an unsupported dimension");
            }
            std::vector<float> src = read_float_tensor(*ti, shard);

            bool one_dim = ti->shape.size() <= 1;
            ggml_type type = GGML_TYPE_F32;
            std::vector<uint8_t> bytes;
            if (one_dim) {
                type = GGML_TYPE_F32;
                bytes.resize(src.size() * sizeof(float));
                memcpy(bytes.data(), src.data(), bytes.size());
            } else if (opt.output_type == ConverterOutputType::F32) {
                type = GGML_TYPE_F32;
                bytes.resize(src.size() * sizeof(float));
                memcpy(bytes.data(), src.data(), bytes.size());
            } else if (opt.output_type == ConverterOutputType::F16 || !quantized_name(*mapped)) {
                type = GGML_TYPE_F16;
                bytes.resize(src.size() * sizeof(ggml_fp16_t));
                ggml_fp32_to_fp16_row(src.data(), reinterpret_cast<ggml_fp16_t *>(bytes.data()),
                                      static_cast<int64_t>(src.size()));
            } else {
                type = opt.output_type == ConverterOutputType::Q8_0 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q4_1;
                const auto row_width = ti->shape.back();
                const std::vector<uint64_t> leading_shape(ti->shape.begin(), ti->shape.end() - 1);
                const auto row_count = elements(leading_shape);
                const auto block_size = ggml_blck_size(type);
                bool quantized = false;
                if (block_size > 0 && row_width % static_cast<uint64_t>(block_size) == 0 &&
                    row_width <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) &&
                    row_count <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                    const size_t row_size = ggml_row_size(type, static_cast<int64_t>(row_width));
                    if (row_count == 0 || row_size <= std::numeric_limits<size_t>::max() / row_count) {
                        bytes.resize(row_size * static_cast<size_t>(row_count));
                        const size_t used =
                            ggml_quantize_chunk(type, src.data(), bytes.data(), 0, static_cast<int64_t>(row_count),
                                                static_cast<int64_t>(row_width), nullptr);
                        quantized = used == bytes.size();
                    }
                }
                if (!quantized) {
                    type = GGML_TYPE_F16;
                    bytes.resize(src.size() * sizeof(ggml_fp16_t));
                    ggml_fp32_to_fp16_row(src.data(), reinterpret_cast<ggml_fp16_t *>(bytes.data()),
                                          static_cast<int64_t>(src.size()));
                }
            }

            int64_t ne[GGML_MAX_DIMS] = {1, 1, 1, 1};
            int ndims = static_cast<int>(std::max<size_t>(1, ti->shape.size()));
            for (int i = 0; i < ndims; ++i)
                ne[i] = static_cast<int64_t>(ti->shape[ti->shape.size() - 1 - static_cast<size_t>(i)]);
            ggml_tensor *tensor = ggml_new_tensor(ctx, type, ndims, ne);
            if (!tensor)
                throw std::runtime_error("Failed to create tensor '" + *mapped + "'");
            ggml_set_name(tensor, mapped->c_str());
            gguf_add_tensor(g, tensor);
            gguf_set_tensor_data(g, mapped->c_str(), bytes.data());
            data_buffers.emplace_back(std::make_shared<std::vector<uint8_t>>(std::move(bytes)));
            ++result.converted_tensor_count;
        }

        if (opt.strict_missing_tensors) {
            std::vector<std::string> required = {"token_embd.weight", "output_norm.weight"};
            required.push_back("output.weight");
            for (const auto &n :
                 {"audio.encoder.conv1.weight", "audio.encoder.conv2.weight", "audio.encoder.conv3.weight",
                  "audio.encoder.conv_out.weight", "audio.encoder.ln_post.weight", "audio.encoder.proj1.weight",
                  "audio.encoder.proj2.weight"})
                required.push_back(n);
            for (int i = 0; i < p.audio_layers; ++i) {
                std::string b = "audio.encoder.blk." + std::to_string(i) + ".";
                for (const char *s : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_out.weight",
                                      "attn_norm.weight", "ffn_up.weight", "ffn_down.weight", "ffn_norm.weight"})
                    required.push_back(b + s);
            }
            for (int i = 0; i < p.text_layers; ++i) {
                std::string b = "blk." + std::to_string(i) + ".";
                for (const char *s : {"attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
                                      "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight",
                                      "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"})
                    required.push_back(b + s);
            }
            for (const auto &n : required)
                if (gguf_find_tensor(g, n.c_str()) < 0)
                    throw std::runtime_error("Missing required tensor '" + n + "' for model configuration");
        }

        std::filesystem::create_directories(output_path.parent_path());
        static std::atomic<uint64_t> temporary_sequence{0};
        const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
        auto temp = output_path;
        temp += ".tmp-" + std::to_string(nonce) + "-" +
                std::to_string(temporary_sequence.fetch_add(1, std::memory_order_relaxed));
        std::error_code ec;
        try {
            if (!write_gguf_file(g, temp))
                throw std::runtime_error("Failed to write GGUF output '" + utf8(temp) + "'");
            std::filesystem::rename(temp, output_path, ec);
#ifdef _WIN32
            if (ec && opt.overwrite) {
                const auto temp_native = temp.wstring();
                const auto output_native = output_path.wstring();
                if (!MoveFileExW(temp_native.c_str(), output_native.c_str(),
                                 MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
                    ec = std::error_code(static_cast<int>(GetLastError()), std::system_category());
                } else {
                    ec.clear();
                }
            }
#endif
            if (ec) {
                throw std::runtime_error("Cannot atomically install GGUF output '" + utf8(output_path) +
                                         "': " + ec.message());
            }
        } catch (...) {
            std::error_code cleanup_error;
            std::filesystem::remove(temp, cleanup_error);
            throw;
        }
    } catch (...) {
        if (ctx)
            ggml_free(ctx);
        gguf_free(g);
        throw;
    }
    if (ctx)
        ggml_free(ctx);
    gguf_free(g);
    return result;
}

} // namespace

ConversionResult convert_safetensors_to_gguf(const std::filesystem::path &input, const std::filesystem::path &output,
                                             const ConverterOptions &options) {
    return convert_impl(input, output, options);
}

const char *converter_output_type_name(ConverterOutputType type) {
    switch (type) {
    case ConverterOutputType::F32:
        return "f32";
    case ConverterOutputType::F16:
        return "f16";
    case ConverterOutputType::Q8_0:
        return "q8_0";
    case ConverterOutputType::Q4_1:
        return "q4_1";
    }
    return "unknown";
}

} // namespace qwen3_asr
