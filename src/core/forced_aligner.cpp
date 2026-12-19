#include "forced_aligner.h"
#include "mel_spectrogram.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <ggml-cpu.h>
#include <ggml-impl.h>
#include <sstream>

#define QWEN3_FA_MAX_NODES 16384

namespace qwen3_asr {

static int64_t get_time_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void compute_sinusoidal_pe(float * pe, int n_ctx, int d_model) {
    const int half_dim = d_model / 2;
    if (half_dim <= 1) {
        std::memset(pe, 0, static_cast<size_t>(n_ctx) * static_cast<size_t>(d_model) * sizeof(float));
        return;
    }
    const double log_timescale_increment = std::log(10000.0) / static_cast<double>(half_dim - 1);
    for (int pos = 0; pos < n_ctx; ++pos) {
        for (int i = 0; i < half_dim; ++i) {
            const double inv_timescale = std::exp(-log_timescale_increment * static_cast<double>(i));
            const double angle = static_cast<double>(pos) * inv_timescale;
            pe[pos * d_model + i] = static_cast<float>(std::sin(angle));
            pe[pos * d_model + half_dim + i] = static_cast<float>(std::cos(angle));
        }
    }
}

// Conv2d output size: floor((input + 2*pad - kernel) / stride) + 1
// With pad=1, kernel=3, stride=2: (input - 1) / 2 + 1 for input >= 1
static int32_t chunk_output_len(int32_t chunk_frames) {
    if (chunk_frames <= 0) {
        return 0;
    }
    int32_t len = chunk_frames;
    for (int i = 0; i < 3; ++i) {
        len = (len - 1) / 2 + 1;
    }
    return len;
}

int32_t feat_extract_output_length(int32_t input_lengths, int32_t n_window) {
    if (input_lengths <= 0 || n_window <= 0) {
        return 0;
    }
    const int32_t chunk_size = n_window * 2;
    const int32_t full_chunks = input_lengths / chunk_size;
    const int32_t remainder = input_lengths % chunk_size;
    const int32_t full_chunk_out = chunk_output_len(chunk_size);
    return full_chunks * full_chunk_out + (remainder > 0 ? chunk_output_len(remainder) : 0);
}

ForcedAligner::ForcedAligner() = default;

ForcedAligner::~ForcedAligner() {
    free_kv_cache();
    if (state_.sched) {
        ggml_backend_sched_free(state_.sched);
        state_.sched = nullptr;
    }
    if (state_.backend_gpu) {
        ggml_backend_free(state_.backend_gpu);
        state_.backend_gpu = nullptr;
    }
    if (state_.backend_cpu) {
        ggml_backend_free(state_.backend_cpu);
        state_.backend_cpu = nullptr;
    }
    free_forced_aligner_model(model_);
}

void ForcedAligner::set_n_threads(int n_threads) {
    n_threads_ = std::max(1, n_threads);
    if (state_.backend_cpu) {
        ggml_backend_cpu_set_n_threads(state_.backend_cpu, n_threads_);
    }
}

bool ForcedAligner::load_model(const std::string & model_path) {
    model_loaded_ = false;
    free_kv_cache();
    if (state_.sched) {
        ggml_backend_sched_free(state_.sched);
        state_.sched = nullptr;
    }
    if (state_.backend_gpu) {
        ggml_backend_free(state_.backend_gpu);
        state_.backend_gpu = nullptr;
    }
    if (state_.backend_cpu) {
        ggml_backend_free(state_.backend_cpu);
        state_.backend_cpu = nullptr;
    }
    free_forced_aligner_model(model_);

    ggml_context * meta_ctx = nullptr;
    gguf_init_params params = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ &meta_ctx,
    };

    gguf_context * ctx = gguf_init_from_file(model_path.c_str(), params);
    if (!ctx) {
        error_msg_ = "Failed to open GGUF file: " + model_path;
        return false;
    }
    if (!meta_ctx) {
        error_msg_ = "Failed to initialize GGUF tensor metadata context: " + model_path;
        gguf_free(ctx);
        return false;
    }

    if (!parse_hparams(ctx) || !create_tensors(ctx, meta_ctx) ||
        !load_tensor_data(model_path, ctx) || !load_vocab(ctx)) {
        free_forced_aligner_model(model_);
        gguf_free(ctx);
        ggml_free(meta_ctx);
        return false;
    }

    gguf_free(ctx);
    ggml_free(meta_ctx);

    state_.backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!state_.backend_cpu) {
        error_msg_ = "Failed to initialize CPU backend";
        return false;
    }

    state_.backend_gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);

    std::vector<ggml_backend_t> backends;
    std::vector<ggml_backend_buffer_type_t> backend_bufts;

    if (state_.backend_gpu) {
        backends.push_back(state_.backend_gpu);
        backend_bufts.push_back(ggml_backend_get_default_buffer_type(state_.backend_gpu));
    }

    backends.push_back(state_.backend_cpu);
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_get_default_buffer_type(state_.backend_cpu);
    if (state_.backend_gpu) {
        ggml_backend_dev_t gpu_dev = ggml_backend_get_device(state_.backend_gpu);
        ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(gpu_dev);
        if (host_buft) cpu_buft = host_buft;
    }
    backend_bufts.push_back(cpu_buft);

    state_.sched = ggml_backend_sched_new(backends.data(), backend_bufts.data(), backends.size(),
                                          QWEN3_FA_MAX_NODES, false, true);
    if (!state_.sched) {
        error_msg_ = "Failed to create backend scheduler";
        return false;
    }

    state_.compute_meta.resize(ggml_tensor_overhead() * QWEN3_FA_MAX_NODES + ggml_graph_overhead());
    generate_mel_filters(mel_filters_, QWEN_N_MELS, QWEN_N_FFT, QWEN_SAMPLE_RATE);
    set_n_threads(n_threads_);

    model_loaded_ = true;
    return true;
}

bool ForcedAligner::parse_hparams(gguf_context * ctx) {
    auto get_u32 = [&](const char * key, int32_t default_val, bool warn_missing = true) -> int32_t {
        const int64_t idx = gguf_find_key(ctx, key);
        if (idx < 0) {
            if (warn_missing) {
                GGML_LOG_WARN("ForcedAligner::parse_hparams(): Failed to find key '%s', using default value %d\n",
                              key, default_val);
            }
            return default_val;
        }
        return static_cast<int32_t>(gguf_get_val_u32(ctx, idx));
    };

    auto get_f32 = [&](const char * key, float default_val, bool warn_missing = true) -> float {
        const int64_t idx = gguf_find_key(ctx, key);
        if (idx < 0) {
            if (warn_missing) {
                GGML_LOG_WARN("ForcedAligner::parse_hparams(): Failed to find key '%s', using default value %g\n",
                              key, static_cast<double>(default_val));
            }
            return default_val;
        }
        return gguf_get_val_f32(ctx, idx);
    };

    auto & hp = model_.hparams;

    hp.audio_encoder_layers = get_u32("qwen3-asr.audio.encoder.layer_count", 24);
    hp.audio_d_model = get_u32("qwen3-asr.audio.encoder.embedding_length", 1024);
    hp.audio_attention_heads = get_u32("qwen3-asr.audio.encoder.attention.head_count", 16);
    hp.audio_ffn_dim = get_u32("qwen3-asr.audio.encoder.feed_forward_length", 4096);
    hp.audio_num_mel_bins = get_u32("qwen3-asr.audio.num_mel_bins", 128);
    hp.audio_conv_channels = get_u32("qwen3-asr.audio.conv_channels", 480);
    hp.audio_n_window = get_u32("qwen3-asr.audio.n_window", 50, /*warn_missing=*/false);
    hp.audio_n_window_infer = get_u32("qwen3-asr.audio.n_window_infer", 800, /*warn_missing=*/false);
    hp.audio_layer_norm_eps = get_f32("qwen3-asr.audio.encoder.layer_norm_eps", 1e-5f, /*warn_missing=*/false);

    hp.text_decoder_layers = get_u32("qwen3-asr.block_count", 28);
    hp.text_hidden_size = get_u32("qwen3-asr.embedding_length", 1024);
    hp.text_attention_heads = get_u32("qwen3-asr.attention.head_count", 16);
    hp.text_kv_heads = get_u32("qwen3-asr.attention.head_count_kv", 8);
    hp.text_intermediate_size = get_u32("qwen3-asr.feed_forward_length", 3072);
    hp.text_head_dim = get_u32("qwen3-asr.attention.key_length", 128);
    hp.text_rms_norm_eps = get_f32("qwen3-asr.attention.layer_norm_rms_epsilon", 1e-6f);
    hp.text_rope_theta = get_f32("qwen3-asr.rope.freq_base", 1000000.0f);
    hp.vocab_size = get_u32("qwen3-asr.vocab_size", 152064);

    hp.classify_num = get_u32("qwen3-asr.classify_num", 5000);
    hp.timestamp_token_id = get_u32("qwen3-asr.timestamp_token_id", 151705);
    hp.timestamp_segment_time_ms = get_u32("qwen3-asr.timestamp_segment_time", 80, /*warn_missing=*/false);
    hp.audio_start_token_id = get_u32("qwen3-asr.audio.start_token_id", 151669);
    hp.audio_end_token_id = get_u32("qwen3-asr.audio.end_token_id", 151670);
    hp.audio_pad_token_id = get_u32("qwen3-asr.audio.pad_token_id", 151676);

    if (hp.audio_encoder_layers <= 0 || hp.audio_d_model <= 0 || hp.audio_attention_heads <= 0 ||
        (hp.audio_d_model % hp.audio_attention_heads) != 0 || hp.audio_ffn_dim <= 0 ||
        hp.audio_num_mel_bins <= 0 || hp.audio_conv_channels <= 0 ||
        hp.audio_n_window <= 0 || hp.audio_n_window_infer <= 0 ||
        hp.text_decoder_layers <= 0 || hp.text_hidden_size <= 0 || hp.text_attention_heads <= 0 ||
        hp.text_kv_heads <= 0 || (hp.text_attention_heads % hp.text_kv_heads) != 0 ||
        hp.text_intermediate_size <= 0 || hp.text_head_dim <= 0 || hp.vocab_size <= 0 ||
        hp.classify_num <= 0 || hp.timestamp_segment_time_ms <= 0) {
        error_msg_ = "Invalid ForcedAligner hyperparameters in GGUF metadata";
        return false;
    }

    return true;
}

bool ForcedAligner::create_tensors(gguf_context * ctx, ggml_context * meta_ctx) {
    const int64_t n_tensors = gguf_get_n_tensors(ctx);
    const auto & hp = model_.hparams;

    if (n_tensors <= 0) {
        error_msg_ = "GGUF model does not contain any tensors";
        return false;
    }

    const size_t ctx_size = static_cast<size_t>(n_tensors) * ggml_tensor_overhead() + 1024;
    ggml_init_params params = {
        /*.mem_size   =*/ ctx_size,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };

    model_.ctx = ggml_init(params);
    if (!model_.ctx) {
        error_msg_ = "Failed to create GGML context for ForcedAligner";
        return false;
    }

    model_.encoder_layers.assign(static_cast<size_t>(hp.audio_encoder_layers), fa_encoder_layer{});
    model_.decoder_layers.assign(static_cast<size_t>(hp.text_decoder_layers), fa_decoder_layer{});

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx, i);
        if (!name) continue;

        ggml_tensor * meta_tensor = ggml_get_tensor(meta_ctx, name);
        if (!meta_tensor) {
            error_msg_ = "Failed to inspect metadata tensor: " + std::string(name);
            return false;
        }

        const int n_dims = ggml_n_dims(meta_tensor);
        ggml_tensor * tensor = ggml_new_tensor(model_.ctx, meta_tensor->type, n_dims, meta_tensor->ne);
        if (!tensor) {
            error_msg_ = "Failed to create tensor: " + std::string(name);
            return false;
        }
        ggml_set_name(tensor, name);
        model_.tensors[name] = tensor;

        if (strcmp(name, "audio.encoder.conv1.weight") == 0) model_.conv2d1_w = tensor;
        else if (strcmp(name, "audio.encoder.conv1.bias") == 0) model_.conv2d1_b = tensor;
        else if (strcmp(name, "audio.encoder.conv2.weight") == 0) model_.conv2d2_w = tensor;
        else if (strcmp(name, "audio.encoder.conv2.bias") == 0) model_.conv2d2_b = tensor;
        else if (strcmp(name, "audio.encoder.conv3.weight") == 0) model_.conv2d3_w = tensor;
        else if (strcmp(name, "audio.encoder.conv3.bias") == 0) model_.conv2d3_b = tensor;
        else if (strcmp(name, "audio.encoder.conv_out.weight") == 0) model_.conv_out_w = tensor;
        else if (strcmp(name, "audio.encoder.ln_post.weight") == 0) model_.ln_post_w = tensor;
        else if (strcmp(name, "audio.encoder.ln_post.bias") == 0) model_.ln_post_b = tensor;
        else if (strcmp(name, "audio.encoder.proj1.weight") == 0) model_.proj1_w = tensor;
        else if (strcmp(name, "audio.encoder.proj1.bias") == 0) model_.proj1_b = tensor;
        else if (strcmp(name, "audio.encoder.proj2.weight") == 0) model_.proj2_w = tensor;
        else if (strcmp(name, "audio.encoder.proj2.bias") == 0) model_.proj2_b = tensor;
        else if (strncmp(name, "audio.encoder.blk.", 18) == 0) {
            int layer_idx = -1;
            if (sscanf(name, "audio.encoder.blk.%d.", &layer_idx) == 1 &&
                layer_idx >= 0 && layer_idx < hp.audio_encoder_layers) {
                auto & layer = model_.encoder_layers[static_cast<size_t>(layer_idx)];
                if (strstr(name, ".attn_q.weight")) layer.attn_q_w = tensor;
                else if (strstr(name, ".attn_q.bias")) layer.attn_q_b = tensor;
                else if (strstr(name, ".attn_k.weight")) layer.attn_k_w = tensor;
                else if (strstr(name, ".attn_k.bias")) layer.attn_k_b = tensor;
                else if (strstr(name, ".attn_v.weight")) layer.attn_v_w = tensor;
                else if (strstr(name, ".attn_v.bias")) layer.attn_v_b = tensor;
                else if (strstr(name, ".attn_out.weight")) layer.attn_out_w = tensor;
                else if (strstr(name, ".attn_out.bias")) layer.attn_out_b = tensor;
                else if (strstr(name, ".attn_norm.weight")) layer.attn_norm_w = tensor;
                else if (strstr(name, ".attn_norm.bias")) layer.attn_norm_b = tensor;
                else if (strstr(name, ".ffn_up.weight")) layer.ffn_up_w = tensor;
                else if (strstr(name, ".ffn_up.bias")) layer.ffn_up_b = tensor;
                else if (strstr(name, ".ffn_down.weight")) layer.ffn_down_w = tensor;
                else if (strstr(name, ".ffn_down.bias")) layer.ffn_down_b = tensor;
                else if (strstr(name, ".ffn_norm.weight")) layer.ffn_norm_w = tensor;
                else if (strstr(name, ".ffn_norm.bias")) layer.ffn_norm_b = tensor;
            }
        } else if (strcmp(name, "token_embd.weight") == 0) {
            model_.token_embd = tensor;
        } else if (strcmp(name, "output_norm.weight") == 0) {
            model_.output_norm = tensor;
        } else if (strcmp(name, "output.weight") == 0 || strcmp(name, "classify_head.weight") == 0) {
            model_.classify_head_w = tensor;
        } else if (strcmp(name, "classify_head.bias") == 0) {
            model_.classify_head_b = tensor;
        } else if (strncmp(name, "blk.", 4) == 0) {
            int layer_idx = -1;
            if (sscanf(name, "blk.%d.", &layer_idx) == 1 &&
                layer_idx >= 0 && layer_idx < hp.text_decoder_layers) {
                auto & layer = model_.decoder_layers[static_cast<size_t>(layer_idx)];
                if (strstr(name, ".attn_norm.weight")) layer.attn_norm = tensor;
                else if (strstr(name, ".attn_q_norm.weight")) layer.attn_q_norm = tensor;
                else if (strstr(name, ".attn_k_norm.weight")) layer.attn_k_norm = tensor;
                else if (strstr(name, ".attn_q.weight")) layer.attn_q = tensor;
                else if (strstr(name, ".attn_k.weight")) layer.attn_k = tensor;
                else if (strstr(name, ".attn_v.weight")) layer.attn_v = tensor;
                else if (strstr(name, ".attn_output.weight")) layer.attn_output = tensor;
                else if (strstr(name, ".ffn_norm.weight")) layer.ffn_norm = tensor;
                else if (strstr(name, ".ffn_gate.weight")) layer.ffn_gate = tensor;
                else if (strstr(name, ".ffn_up.weight")) layer.ffn_up = tensor;
                else if (strstr(name, ".ffn_down.weight")) layer.ffn_down = tensor;
            }
        }
    }

    if (!model_.conv2d1_w || !model_.conv2d2_w || !model_.conv2d3_w || !model_.conv_out_w ||
        !model_.ln_post_w || !model_.proj1_w || !model_.proj2_w ||
        !model_.token_embd || !model_.output_norm || !model_.classify_head_w) {
        error_msg_ = "Missing required ForcedAligner tensors in GGUF";
        return false;
    }

    if (model_.classify_head_w->ne[0] != hp.text_hidden_size ||
        model_.classify_head_w->ne[1] != hp.classify_num) {
        error_msg_ = "ForcedAligner classify_head dimensions do not match GGUF hyperparameters";
        return false;
    }

    for (int il = 0; il < hp.audio_encoder_layers; ++il) {
        const auto & layer = model_.encoder_layers[static_cast<size_t>(il)];
        if (!layer.attn_q_w || !layer.attn_k_w || !layer.attn_v_w || !layer.attn_out_w ||
            !layer.attn_norm_w || !layer.ffn_up_w || !layer.ffn_down_w || !layer.ffn_norm_w) {
            error_msg_ = "Missing required ForcedAligner audio encoder weights in layer " + std::to_string(il);
            return false;
        }
    }

    for (int il = 0; il < hp.text_decoder_layers; ++il) {
        const auto & layer = model_.decoder_layers[static_cast<size_t>(il)];
        if (!layer.attn_norm || !layer.attn_q || !layer.attn_k || !layer.attn_v ||
            !layer.attn_output || !layer.ffn_norm || !layer.ffn_gate ||
            !layer.ffn_up || !layer.ffn_down) {
            error_msg_ = "Missing required ForcedAligner decoder weights in layer " + std::to_string(il);
            return false;
        }
    }

    return true;
}

bool ForcedAligner::load_tensor_data(const std::string & path, gguf_context * ctx) {
    if (!map_file_readonly(path, model_.mmap, error_msg_)) {
        return false;
    }

    const size_t data_offset = gguf_get_data_offset(ctx);
    if (data_offset > model_.mmap.size) {
        error_msg_ = "Invalid GGUF data offset in file: " + path;
        unmap_file(model_.mmap);
        return false;
    }

    const size_t total_size = model_.mmap.size - data_offset;
    uint8_t * data_base = static_cast<uint8_t *>(model_.mmap.addr) + data_offset;

    const int64_t n_tensors = gguf_get_n_tensors(ctx);
    size_t max_tensor_size = 0;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx, i);
        auto it = model_.tensors.find(name);
        if (it == model_.tensors.end()) continue;

        const size_t offset = gguf_get_tensor_offset(ctx, i);
        const size_t nbytes = ggml_nbytes(it->second);
        if (offset > total_size || nbytes > total_size - offset) {
            error_msg_ = "Truncated GGUF tensor payload for: " + std::string(name);
            unmap_file(model_.mmap);
            return false;
        }
        if (nbytes > max_tensor_size) {
            max_tensor_size = nbytes;
        }
    }

    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    bool use_vram = gpu_dev && std::getenv("QWEN_USE_VRAM") != nullptr;
    if (!use_vram && gpu_dev) {
        const char * dev_name = ggml_backend_dev_name(gpu_dev);
        if (dev_name && (strstr(dev_name, "CUDA") != nullptr || strstr(dev_name, "cuda") != nullptr ||
                         strstr(dev_name, "Vulkan") != nullptr || strstr(dev_name, "vulkan") != nullptr)) {
            use_vram = true;
        }
    }

    if (use_vram) {
        ggml_backend_t backend = ggml_backend_dev_init(gpu_dev, nullptr);
        if (backend) {
            model_.buffer = ggml_backend_alloc_ctx_tensors(model_.ctx, backend);
            if (model_.buffer) {
                ggml_backend_buffer_set_usage(model_.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                for (int64_t i = 0; i < n_tensors; ++i) {
                    const char * name = gguf_get_tensor_name(ctx, i);
                    auto it = model_.tensors.find(name);
                    if (it == model_.tensors.end()) continue;
                    const size_t offset = gguf_get_tensor_offset(ctx, i);
                    ggml_backend_tensor_set(it->second, data_base + offset, 0, ggml_nbytes(it->second));
                }
                ggml_backend_free(backend);
                unmap_file(model_.mmap);
                return true;
            }
            ggml_backend_free(backend);
        }
    }

    if (gpu_dev) {
        model_.buffer = ggml_backend_dev_buffer_from_host_ptr(gpu_dev, data_base, total_size, max_tensor_size);
    }
    if (!model_.buffer) {
        model_.buffer = ggml_backend_cpu_buffer_from_ptr(data_base, total_size);
    }
    if (!model_.buffer) {
        error_msg_ = "Failed to create buffer from mmap";
        unmap_file(model_.mmap);
        return false;
    }

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx, i);
        auto it = model_.tensors.find(name);
        if (it == model_.tensors.end()) continue;

        const size_t offset = gguf_get_tensor_offset(ctx, i);
        ggml_tensor * tensor = it->second;
        tensor->buffer = model_.buffer;
        tensor->data = data_base + offset;
    }

    return true;
}

bool ForcedAligner::load_vocab(gguf_context * ctx) {
    const int64_t tokens_idx = gguf_find_key(ctx, "tokenizer.ggml.tokens");
    if (tokens_idx < 0) {
        error_msg_ = "Vocabulary not found in GGUF file";
        return false;
    }

    const int64_t n_vocab = gguf_get_arr_n(ctx, tokens_idx);
    if (n_vocab <= 0) {
        error_msg_ = "Empty vocabulary in GGUF file";
        return false;
    }

    model_.vocab.resize(static_cast<size_t>(n_vocab));
    model_.token_to_id.clear();
    model_.token_to_id.reserve(static_cast<size_t>(n_vocab));
    for (int64_t i = 0; i < n_vocab; ++i) {
        model_.vocab[static_cast<size_t>(i)] = gguf_get_arr_str(ctx, tokens_idx, i);
        model_.token_to_id[model_.vocab[static_cast<size_t>(i)]] = static_cast<int32_t>(i);
    }

    model_.bpe_ranks.clear();
    const int64_t merges_idx = gguf_find_key(ctx, "tokenizer.ggml.merges");
    if (merges_idx >= 0) {
        const int64_t n_merges = gguf_get_arr_n(ctx, merges_idx);
        model_.bpe_ranks.reserve(static_cast<size_t>(n_merges));
        for (int64_t i = 0; i < n_merges; ++i) {
            model_.bpe_ranks[gguf_get_arr_str(ctx, merges_idx, i)] = static_cast<int>(i);
        }
    }

    return true;
}

bool ForcedAligner::init_kv_cache(int32_t n_ctx) {
    const auto & hp = model_.hparams;

    free_kv_cache();

    state_.cache.n_ctx = n_ctx;
    state_.cache.n_used = 0;
    state_.cache.head_dim = hp.text_head_dim;
    state_.cache.n_kv_heads = hp.text_kv_heads;
    state_.cache.n_layers = hp.text_decoder_layers;

    const size_t n_tensors = static_cast<size_t>(hp.text_decoder_layers) * 2;
    const size_t ctx_size = n_tensors * ggml_tensor_overhead() + 1024;

    ggml_init_params params = {
        /*.mem_size   =*/ ctx_size,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };

    state_.cache.ctx = ggml_init(params);
    if (!state_.cache.ctx) {
        error_msg_ = "Failed to create KV cache context";
        return false;
    }

    state_.cache.k_cache.resize(static_cast<size_t>(hp.text_decoder_layers));
    state_.cache.v_cache.resize(static_cast<size_t>(hp.text_decoder_layers));

    for (int il = 0; il < hp.text_decoder_layers; ++il) {
        state_.cache.k_cache[static_cast<size_t>(il)] = ggml_new_tensor_3d(
            state_.cache.ctx, GGML_TYPE_F16,
            hp.text_head_dim, hp.text_kv_heads, n_ctx);
        ggml_format_name(state_.cache.k_cache[static_cast<size_t>(il)], "k_cache_%d", il);

        state_.cache.v_cache[static_cast<size_t>(il)] = ggml_new_tensor_3d(
            state_.cache.ctx, GGML_TYPE_F16,
            hp.text_head_dim, hp.text_kv_heads, n_ctx);
        ggml_format_name(state_.cache.v_cache[static_cast<size_t>(il)], "v_cache_%d", il);
    }

    ggml_backend_t kv_backend = state_.backend_gpu ? state_.backend_gpu : state_.backend_cpu;
    state_.cache.buffer = ggml_backend_alloc_ctx_tensors(state_.cache.ctx, kv_backend);
    if (!state_.cache.buffer) {
        free_kv_cache();
        error_msg_ = "Failed to allocate KV cache buffer";
        return false;
    }

    return true;
}

void ForcedAligner::clear_kv_cache() {
    state_.cache.n_used = 0;
}

void ForcedAligner::free_kv_cache() {
    if (state_.cache.buffer) {
        ggml_backend_buffer_free(state_.cache.buffer);
        state_.cache.buffer = nullptr;
    }
    if (state_.cache.ctx) {
        ggml_free(state_.cache.ctx);
        state_.cache.ctx = nullptr;
    }
    state_.cache.k_cache.clear();
    state_.cache.v_cache.clear();
    state_.cache.n_ctx = 0;
    state_.cache.n_used = 0;
}

bool ForcedAligner::run_encoder_window(const float * window_input, int64_t n_ctx, float * window_output) {
    const auto & hp = model_.hparams;
    const int n_state = hp.audio_d_model;
    const int n_head = hp.audio_attention_heads;
    const int n_layer = hp.audio_encoder_layers;
    const int n_state_head = n_state / n_head;
    const float eps = hp.audio_layer_norm_eps;
    const float KQscale = 1.0f / std::sqrt(static_cast<float>(n_state_head));

    ggml_init_params params = {
        /*.mem_size   =*/ state_.compute_meta.size(),
        /*.mem_buffer =*/ state_.compute_meta.data(),
        /*.no_alloc   =*/ true,
    };

    ggml_context * ctx0 = ggml_init(params);
    if (!ctx0) {
        error_msg_ = "Failed to initialize encoder graph context";
        return false;
    }
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, QWEN3_FA_MAX_NODES, false);

    ggml_tensor * inp_hidden = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_state, n_ctx);
    ggml_set_name(inp_hidden, "inp_hidden");
    ggml_set_input(inp_hidden);

    ggml_tensor * inpL = inp_hidden;
    ggml_tensor * cur = inp_hidden;

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model_.encoder_layers[static_cast<size_t>(il)];

        cur = ggml_norm(ctx0, inpL, eps);
        if (layer.attn_norm_w) cur = ggml_mul(ctx0, cur, layer.attn_norm_w);
        if (layer.attn_norm_b) cur = ggml_add(ctx0, cur, layer.attn_norm_b);

        ggml_tensor * Qcur = ggml_mul_mat(ctx0, layer.attn_q_w, cur);
        if (layer.attn_q_b) Qcur = ggml_add(ctx0, Qcur, layer.attn_q_b);

        ggml_tensor * Kcur = ggml_mul_mat(ctx0, layer.attn_k_w, cur);
        if (layer.attn_k_b) Kcur = ggml_add(ctx0, Kcur, layer.attn_k_b);

        ggml_tensor * Vcur = ggml_mul_mat(ctx0, layer.attn_v_w, cur);
        if (layer.attn_v_b) Vcur = ggml_add(ctx0, Vcur, layer.attn_v_b);

        ggml_tensor * Q = ggml_permute(ctx0,
            ggml_reshape_3d(ctx0, Qcur, n_state_head, n_head, n_ctx),
            0, 2, 1, 3);

        ggml_tensor * K = ggml_permute(ctx0,
            ggml_reshape_3d(ctx0, Kcur, n_state_head, n_head, n_ctx),
            0, 2, 1, 3);

        ggml_tensor * KQ = ggml_mul_mat(ctx0, K, Q);
        ggml_tensor * KQ_soft_max = ggml_soft_max_ext(ctx0, KQ, nullptr, KQscale, 0.0f);

        ggml_tensor * V = ggml_cont(ctx0, ggml_permute(ctx0,
            ggml_reshape_3d(ctx0, Vcur, n_state_head, n_head, n_ctx),
            1, 2, 0, 3));

        ggml_tensor * KQV = ggml_mul_mat(ctx0, V, KQ_soft_max);
        ggml_tensor * KQV_merged = ggml_permute(ctx0, KQV, 0, 2, 1, 3);
        cur = ggml_cont_2d(ctx0, KQV_merged, n_state, n_ctx);

        cur = ggml_mul_mat(ctx0, layer.attn_out_w, cur);
        if (layer.attn_out_b) cur = ggml_add(ctx0, cur, layer.attn_out_b);

        cur = ggml_add(ctx0, cur, inpL);
        ggml_tensor * inpFF = cur;

        cur = ggml_norm(ctx0, inpFF, eps);
        if (layer.ffn_norm_w) cur = ggml_mul(ctx0, cur, layer.ffn_norm_w);
        if (layer.ffn_norm_b) cur = ggml_add(ctx0, cur, layer.ffn_norm_b);

        cur = ggml_mul_mat(ctx0, layer.ffn_up_w, cur);
        if (layer.ffn_up_b) cur = ggml_add(ctx0, cur, layer.ffn_up_b);

        cur = ggml_gelu_erf(ctx0, cur);

        cur = ggml_mul_mat(ctx0, layer.ffn_down_w, cur);
        if (layer.ffn_down_b) cur = ggml_add(ctx0, cur, layer.ffn_down_b);

        inpL = ggml_add(ctx0, cur, inpFF);
    }

    cur = inpL;

    if (model_.ln_post_w) {
        cur = ggml_norm(ctx0, cur, eps);
        cur = ggml_mul(ctx0, cur, model_.ln_post_w);
        if (model_.ln_post_b) cur = ggml_add(ctx0, cur, model_.ln_post_b);
    }

    if (model_.proj1_w) {
        cur = ggml_mul_mat(ctx0, model_.proj1_w, cur);
        if (model_.proj1_b) cur = ggml_add(ctx0, cur, model_.proj1_b);
        cur = ggml_gelu_erf(ctx0, cur);
    }

    if (model_.proj2_w) {
        cur = ggml_mul_mat(ctx0, model_.proj2_w, cur);
        if (model_.proj2_b) cur = ggml_add(ctx0, cur, model_.proj2_b);
    }

    ggml_set_name(cur, "audio_enc_out");
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);

    if (!ggml_backend_sched_alloc_graph(state_.sched, gf)) {
        error_msg_ = "Failed to allocate transformer graph";
        ggml_free(ctx0);
        return false;
    }

    ggml_tensor * hidden_t = ggml_graph_get_tensor(gf, "inp_hidden");
    ggml_backend_tensor_set(hidden_t, window_input, 0,
                            static_cast<size_t>(n_ctx) * static_cast<size_t>(n_state) * sizeof(float));

    if (ggml_backend_sched_graph_compute(state_.sched, gf) != GGML_STATUS_SUCCESS) {
        error_msg_ = "Failed to compute transformer graph";
        ggml_backend_sched_reset(state_.sched);
        ggml_free(ctx0);
        return false;
    }

    ggml_tensor * audio_out = ggml_graph_get_tensor(gf, "audio_enc_out");
    if (!audio_out) {
        error_msg_ = "Failed to find audio encoder output tensor";
        ggml_backend_sched_reset(state_.sched);
        ggml_free(ctx0);
        return false;
    }

    const int64_t out_n_ctx = audio_out->ne[1];
    const int64_t out_n_state = audio_out->ne[0];
    ggml_backend_tensor_get(audio_out, window_output, 0,
                            static_cast<size_t>(out_n_ctx) * static_cast<size_t>(out_n_state) * sizeof(float));

    ggml_backend_sched_reset(state_.sched);
    ggml_free(ctx0);
    return true;
}

bool ForcedAligner::encode_audio(const float * mel_data, int n_mel, int n_frames,
                                 std::vector<float> & output) {
    if (!mel_data || n_frames <= 0) {
        error_msg_ = "Empty mel spectrogram input";
        return false;
    }

    const auto & hp = model_.hparams;
    if (n_mel != hp.audio_num_mel_bins) {
        error_msg_ = "Mel bins mismatch";
        return false;
    }

    const int n_state = hp.audio_d_model;
    const int32_t chunk_mel_size = hp.audio_n_window * 2;
    const int32_t n_chunks = (n_frames + chunk_mel_size - 1) / chunk_mel_size;

    std::vector<int32_t> chunk_lengths(static_cast<size_t>(n_chunks));
    std::vector<int32_t> chunk_out_lens(static_cast<size_t>(n_chunks));
    int32_t max_chunk_len = 0;
    int32_t total_out_frames = 0;

    for (int32_t c = 0; c < n_chunks; ++c) {
        const int32_t start = c * chunk_mel_size;
        const int32_t len = std::min(chunk_mel_size, n_frames - start);
        chunk_lengths[static_cast<size_t>(c)] = len;
        chunk_out_lens[static_cast<size_t>(c)] = chunk_output_len(len);
        total_out_frames += chunk_out_lens[static_cast<size_t>(c)];
        if (len > max_chunk_len) {
            max_chunk_len = len;
        }
    }

    const int32_t max_out_w = chunk_output_len(max_chunk_len);

    ggml_init_params params = {
        /*.mem_size   =*/ state_.compute_meta.size(),
        /*.mem_buffer =*/ state_.compute_meta.data(),
        /*.no_alloc   =*/ true,
    };

    ggml_context * ctx0 = ggml_init(params);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, QWEN3_FA_MAX_NODES, false);

    ggml_tensor * mel_batch = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32,
        max_chunk_len, n_mel, 1, n_chunks);
    ggml_set_name(mel_batch, "mel_batch");
    ggml_set_input(mel_batch);

    ggml_tensor * cur = ggml_conv_2d(ctx0, model_.conv2d1_w, mel_batch, 2, 2, 1, 1, 1, 1);
    if (model_.conv2d1_b) {
        ggml_tensor * bias = ggml_reshape_4d(ctx0, model_.conv2d1_b, 1, 1, hp.audio_conv_channels, 1);
        cur = ggml_add(ctx0, cur, bias);
    }
    cur = ggml_gelu_erf(ctx0, cur);

    cur = ggml_conv_2d(ctx0, model_.conv2d2_w, cur, 2, 2, 1, 1, 1, 1);
    if (model_.conv2d2_b) {
        ggml_tensor * bias = ggml_reshape_4d(ctx0, model_.conv2d2_b, 1, 1, hp.audio_conv_channels, 1);
        cur = ggml_add(ctx0, cur, bias);
    }
    cur = ggml_gelu_erf(ctx0, cur);

    cur = ggml_conv_2d(ctx0, model_.conv2d3_w, cur, 2, 2, 1, 1, 1, 1);
    if (model_.conv2d3_b) {
        ggml_tensor * bias = ggml_reshape_4d(ctx0, model_.conv2d3_b, 1, 1, hp.audio_conv_channels, 1);
        cur = ggml_add(ctx0, cur, bias);
    }
    cur = ggml_gelu_erf(ctx0, cur);

    const int64_t conv_out_w = cur->ne[0];
    const int64_t conv_out_h = cur->ne[1];
    const int64_t conv_out_c = cur->ne[2];
    const int64_t feat_dim = conv_out_c * conv_out_h;

    cur = ggml_reshape_3d(ctx0, cur, conv_out_w, feat_dim, n_chunks);
    cur = ggml_cont(ctx0, ggml_permute(ctx0, cur, 1, 0, 2, 3));
    cur = ggml_reshape_2d(ctx0, cur, feat_dim, conv_out_w * n_chunks);
    if (model_.conv_out_w) {
        cur = ggml_mul_mat(ctx0, model_.conv_out_w, cur);
    }
    cur = ggml_reshape_3d(ctx0, cur, n_state, conv_out_w, n_chunks);

    ggml_set_name(cur, "conv_out");
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);

    if (!ggml_backend_sched_alloc_graph(state_.sched, gf)) {
        error_msg_ = "Failed to allocate conv graph";
        ggml_free(ctx0);
        return false;
    }

    {
        const size_t batch_size =
            static_cast<size_t>(max_chunk_len) * static_cast<size_t>(n_mel) * static_cast<size_t>(n_chunks);
        std::vector<float> mel_batch_data(batch_size, 0.0f);

        for (int32_t c = 0; c < n_chunks; ++c) {
            const int32_t clen = chunk_lengths[static_cast<size_t>(c)];
            const int32_t start_frame = c * chunk_mel_size;
            float * dst_chunk = mel_batch_data.data() +
                                static_cast<size_t>(c) * static_cast<size_t>(max_chunk_len) * static_cast<size_t>(n_mel);
            for (int m = 0; m < n_mel; ++m) {
                std::memcpy(dst_chunk + static_cast<size_t>(m) * static_cast<size_t>(max_chunk_len),
                            mel_data + static_cast<size_t>(m) * static_cast<size_t>(n_frames) + start_frame,
                            static_cast<size_t>(clen) * sizeof(float));
            }
        }

        ggml_tensor * mel_t = ggml_graph_get_tensor(gf, "mel_batch");
        ggml_backend_tensor_set(mel_t, mel_batch_data.data(), 0, batch_size * sizeof(float));
    }

    if (ggml_backend_sched_graph_compute(state_.sched, gf) != GGML_STATUS_SUCCESS) {
        error_msg_ = "Failed to compute conv graph";
        ggml_backend_sched_reset(state_.sched);
        ggml_free(ctx0);
        return false;
    }

    ggml_tensor * conv_out_t = ggml_graph_get_tensor(gf, "conv_out");
    std::vector<float> conv_all(
        static_cast<size_t>(n_state) * static_cast<size_t>(conv_out_w) * static_cast<size_t>(n_chunks));
    ggml_backend_tensor_get(conv_out_t, conv_all.data(), 0, conv_all.size() * sizeof(float));

    ggml_backend_sched_reset(state_.sched);
    ggml_free(ctx0);

    std::vector<float> pos_emb_data(static_cast<size_t>(max_out_w) * static_cast<size_t>(n_state));
    compute_sinusoidal_pe(pos_emb_data.data(), max_out_w, n_state);

    std::vector<float> hidden_flat(static_cast<size_t>(total_out_frames) * static_cast<size_t>(n_state));
    {
        int32_t dst_offset = 0;
        for (int32_t c = 0; c < n_chunks; ++c) {
            const int32_t valid = chunk_out_lens[static_cast<size_t>(c)];
            const float * src_chunk =
                conv_all.data() + static_cast<size_t>(c) * static_cast<size_t>(conv_out_w) * static_cast<size_t>(n_state);
            float * dst_ptr = hidden_flat.data() + static_cast<size_t>(dst_offset) * static_cast<size_t>(n_state);
            const size_t n_floats = static_cast<size_t>(valid) * static_cast<size_t>(n_state);
            for (size_t i = 0; i < n_floats; ++i) {
                dst_ptr[i] = src_chunk[i] + pos_emb_data[i];
            }
            dst_offset += valid;
        }
    }

    // Windowed self-attention (linear time/memory across windows of size window_aftercnn = 104)
    const int32_t chunks_per_window = std::max(1, hp.audio_n_window_infer / chunk_mel_size);
    const int32_t window_aftercnn = chunk_output_len(chunk_mel_size) * chunks_per_window;
    const int32_t out_dim = hp.text_hidden_size;

    output.resize(static_cast<size_t>(total_out_frames) * static_cast<size_t>(out_dim));

    for (int32_t win_start = 0; win_start < total_out_frames; win_start += window_aftercnn) {
        const int32_t win_len = std::min(window_aftercnn, total_out_frames - win_start);
        const float * win_in = hidden_flat.data() + static_cast<size_t>(win_start) * static_cast<size_t>(n_state);
        float * win_out = output.data() + static_cast<size_t>(win_start) * static_cast<size_t>(out_dim);
        if (!run_encoder_window(win_in, win_len, win_out)) {
            return false;
        }
    }

    return true;
}

ggml_cgraph * ForcedAligner::build_decoder_timestamp_graph(
    int32_t n_tokens,
    int32_t n_audio,
    int32_t audio_start_pos,
    int32_t n_timestamps) {

    const auto & hp = model_.hparams;
    const int n_head = hp.text_attention_heads;
    const int n_kv_head = hp.text_kv_heads;
    const int head_dim = hp.text_head_dim;
    const int hidden_size = hp.text_hidden_size;
    const float eps = hp.text_rms_norm_eps;
    const float rope_theta = hp.text_rope_theta;
    const int n_layer = hp.text_decoder_layers;

    ggml_init_params params = {
        /*.mem_size   =*/ state_.compute_meta.size(),
        /*.mem_buffer =*/ state_.compute_meta.data(),
        /*.no_alloc   =*/ true,
    };

    ggml_context * ctx0 = ggml_init(params);
    if (!ctx0) {
        return nullptr;
    }
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, QWEN3_FA_MAX_NODES, false);

    ggml_tensor * inp_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_name(inp_tokens, "inp_tokens");
    ggml_set_input(inp_tokens);

    ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_name(inp_pos, "inp_pos");
    ggml_set_input(inp_pos);

    ggml_tensor * inp_ts_indices = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_timestamps);
    ggml_set_name(inp_ts_indices, "inp_ts_indices");
    ggml_set_input(inp_ts_indices);

    ggml_tensor * inp_audio = nullptr;
    if (n_audio > 0) {
        inp_audio = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hidden_size, n_audio);
        ggml_set_name(inp_audio, "inp_audio");
        ggml_set_input(inp_audio);
    }

    ggml_tensor * cur = ggml_get_rows(ctx0, model_.token_embd, inp_tokens);

    if (inp_audio && n_audio > 0 && audio_start_pos >= 0 && audio_start_pos + n_audio <= n_tokens) {
        ggml_tensor * embd_before = nullptr;
        ggml_tensor * embd_after = nullptr;

        if (audio_start_pos > 0) {
            embd_before = ggml_view_2d(ctx0, cur, hidden_size, audio_start_pos, cur->nb[1], 0);
        }

        if (audio_start_pos + n_audio < n_tokens) {
            const int after_start = audio_start_pos + n_audio;
            const int after_len = n_tokens - after_start;
            embd_after = ggml_view_2d(ctx0, cur, hidden_size, after_len,
                                      cur->nb[1], static_cast<size_t>(after_start) * cur->nb[1]);
        }

        if (embd_before && embd_after) {
            ggml_tensor * tmp = ggml_concat(ctx0, embd_before, inp_audio, 1);
            cur = ggml_concat(ctx0, tmp, embd_after, 1);
        } else if (embd_before) {
            cur = ggml_concat(ctx0, embd_before, inp_audio, 1);
        } else if (embd_after) {
            cur = ggml_concat(ctx0, inp_audio, embd_after, 1);
        } else {
            cur = inp_audio;
        }
    }

    ggml_tensor * inpL = cur;
    const float KQscale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    ggml_tensor * causal_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_tokens, n_tokens);
    ggml_set_name(causal_mask, "causal_mask");
    ggml_set_input(causal_mask);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model_.decoder_layers[static_cast<size_t>(il)];

        cur = ggml_rms_norm(ctx0, inpL, eps);
        cur = ggml_mul(ctx0, cur, layer.attn_norm);

        ggml_tensor * Qcur = ggml_mul_mat(ctx0, layer.attn_q, cur);
        ggml_tensor * Kcur = ggml_mul_mat(ctx0, layer.attn_k, cur);
        ggml_tensor * Vcur = ggml_mul_mat(ctx0, layer.attn_v, cur);

        Qcur = ggml_reshape_3d(ctx0, Qcur, head_dim, n_head, n_tokens);
        Kcur = ggml_reshape_3d(ctx0, Kcur, head_dim, n_kv_head, n_tokens);
        Vcur = ggml_reshape_3d(ctx0, Vcur, head_dim, n_kv_head, n_tokens);

        if (layer.attn_q_norm) {
            Qcur = ggml_rms_norm(ctx0, Qcur, eps);
            Qcur = ggml_mul(ctx0, Qcur, layer.attn_q_norm);
        }

        if (layer.attn_k_norm) {
            Kcur = ggml_rms_norm(ctx0, Kcur, eps);
            Kcur = ggml_mul(ctx0, Kcur, layer.attn_k_norm);
        }

        Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, nullptr,
                             head_dim, GGML_ROPE_TYPE_NEOX, 0,
                             rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, nullptr,
                             head_dim, GGML_ROPE_TYPE_NEOX, 0,
                             rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        // Cast both K and V consistently to F16 for flash_attn_ext
        ggml_tensor * Qfa = ggml_permute(ctx0, Qcur, 0, 2, 1, 3);
        ggml_tensor * Kfa = ggml_cast(ctx0, ggml_permute(ctx0, Kcur, 0, 2, 1, 3), GGML_TYPE_F16);
        ggml_tensor * Vfa = ggml_cast(ctx0, ggml_permute(ctx0, Vcur, 0, 2, 1, 3), GGML_TYPE_F16);

        cur = ggml_flash_attn_ext(ctx0, Qfa, Kfa, Vfa, causal_mask, KQscale, 0.0f, 0.0f);
        ggml_prec_set_acc(cur, GGML_PREC_F32);
        cur = ggml_reshape_2d(ctx0, cur, n_head * head_dim, n_tokens);

        cur = ggml_mul_mat(ctx0, layer.attn_output, cur);
        cur = ggml_add(ctx0, cur, inpL);
        ggml_tensor * inpFF = cur;

        cur = ggml_rms_norm(ctx0, inpFF, eps);
        cur = ggml_mul(ctx0, cur, layer.ffn_norm);

        ggml_tensor * gate = ggml_mul_mat(ctx0, layer.ffn_gate, cur);
        ggml_tensor * up = ggml_mul_mat(ctx0, layer.ffn_up, cur);

        gate = ggml_silu(ctx0, gate);
        cur = ggml_mul(ctx0, gate, up);
        cur = ggml_mul_mat(ctx0, layer.ffn_down, cur);

        inpL = ggml_add(ctx0, cur, inpFF);
    }

    // Gather ONLY the <timestamp> rows before output_norm + classify_head + argmax!
    cur = ggml_get_rows(ctx0, inpL, inp_ts_indices);
    cur = ggml_rms_norm(ctx0, cur, eps);
    cur = ggml_mul(ctx0, cur, model_.output_norm);

    cur = ggml_mul_mat(ctx0, model_.classify_head_w, cur);
    if (model_.classify_head_b) {
        cur = ggml_add(ctx0, cur, model_.classify_head_b);
    }

    cur = ggml_argmax(ctx0, cur);
    ggml_set_name(cur, "ts_classes");
    ggml_set_output(cur);

    ggml_build_forward_expand(gf, cur);
    ggml_free(ctx0);

    return gf;
}

bool ForcedAligner::forward_decoder_timestamps(
    const int32_t * tokens, int32_t n_tokens,
    const float * audio_embd, int32_t n_audio,
    int32_t audio_start_pos,
    const std::vector<int32_t> & ts_indices,
    std::vector<int32_t> & timestamp_classes) {

    if (!model_.ctx) {
        error_msg_ = "Model not loaded";
        return false;
    }

    timestamp_classes.clear();
    if (ts_indices.empty()) {
        return true;
    }

    ggml_cgraph * gf = build_decoder_timestamp_graph(
        n_tokens, n_audio, audio_start_pos, static_cast<int32_t>(ts_indices.size()));
    if (!gf) {
        error_msg_ = "Failed to build decoder graph";
        return false;
    }

    if (!ggml_backend_sched_alloc_graph(state_.sched, gf)) {
        error_msg_ = "Failed to allocate decoder graph";
        return false;
    }

    ggml_tensor * inp_tokens = ggml_graph_get_tensor(gf, "inp_tokens");
    if (!inp_tokens) {
        error_msg_ = "Failed to find inp_tokens tensor";
        ggml_backend_sched_reset(state_.sched);
        return false;
    }
    ggml_backend_tensor_set(inp_tokens, tokens, 0, static_cast<size_t>(n_tokens) * sizeof(int32_t));

    ggml_tensor * inp_pos = ggml_graph_get_tensor(gf, "inp_pos");
    if (inp_pos) {
        std::vector<int32_t> positions(static_cast<size_t>(n_tokens));
        for (int i = 0; i < n_tokens; ++i) {
            positions[static_cast<size_t>(i)] = i;
        }
        ggml_backend_tensor_set(inp_pos, positions.data(), 0,
                                static_cast<size_t>(n_tokens) * sizeof(int32_t));
    }

    ggml_tensor * inp_ts = ggml_graph_get_tensor(gf, "inp_ts_indices");
    if (!inp_ts) {
        error_msg_ = "Failed to find inp_ts_indices tensor";
        ggml_backend_sched_reset(state_.sched);
        return false;
    }
    ggml_backend_tensor_set(inp_ts, ts_indices.data(), 0, ts_indices.size() * sizeof(int32_t));

    ggml_tensor * mask_t = ggml_graph_get_tensor(gf, "causal_mask");
    if (mask_t) {
        std::vector<ggml_fp16_t> mask_data(static_cast<size_t>(n_tokens) * static_cast<size_t>(n_tokens));
        const ggml_fp16_t zero_f16 = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t neginf_f16 = ggml_fp32_to_fp16(-INFINITY);
        for (int q = 0; q < n_tokens; ++q) {
            for (int k = 0; k < n_tokens; ++k) {
                mask_data[static_cast<size_t>(k) + static_cast<size_t>(q) * static_cast<size_t>(n_tokens)] =
                    (k <= q) ? zero_f16 : neginf_f16;
            }
        }
        ggml_backend_tensor_set(mask_t, mask_data.data(), 0, mask_data.size() * sizeof(ggml_fp16_t));
    }

    if (audio_embd && n_audio > 0) {
        ggml_tensor * inp_audio = ggml_graph_get_tensor(gf, "inp_audio");
        if (inp_audio) {
            ggml_backend_tensor_set(inp_audio, audio_embd, 0,
                                    static_cast<size_t>(n_audio) * static_cast<size_t>(model_.hparams.text_hidden_size) *
                                        sizeof(float));
        }
    }

    if (ggml_backend_sched_graph_compute(state_.sched, gf) != GGML_STATUS_SUCCESS) {
        error_msg_ = "Failed to compute decoder graph";
        ggml_backend_sched_reset(state_.sched);
        return false;
    }

    ggml_tensor * ts_classes_t = ggml_graph_get_tensor(gf, "ts_classes");
    if (!ts_classes_t) {
        error_msg_ = "Failed to find ts_classes tensor";
        ggml_backend_sched_reset(state_.sched);
        return false;
    }

    timestamp_classes.resize(ts_indices.size());
    ggml_backend_tensor_get(ts_classes_t, timestamp_classes.data(), 0,
                            timestamp_classes.size() * sizeof(int32_t));

    ggml_backend_sched_reset(state_.sched);
    return true;
}

// LIS-based timestamp correction: finds longest non-decreasing subsequence,
// then interpolates anomalous values between nearest valid neighbors.
// Ported from HF Qwen3ForcedAligner.fix_timestamp()
std::vector<int32_t> fix_timestamp_classes_lis(const std::vector<int32_t> & data) {
    const int n = static_cast<int>(data.size());
    if (n == 0) return {};

    std::vector<int> dp(static_cast<size_t>(n), 1);
    std::vector<int> parent(static_cast<size_t>(n), -1);

    for (int i = 1; i < n; ++i) {
        for (int j = 0; j < i; ++j) {
            if (data[static_cast<size_t>(j)] <= data[static_cast<size_t>(i)] &&
                dp[static_cast<size_t>(j)] + 1 > dp[static_cast<size_t>(i)]) {
                dp[static_cast<size_t>(i)] = dp[static_cast<size_t>(j)] + 1;
                parent[static_cast<size_t>(i)] = j;
            }
        }
    }

    int max_len = 0, max_idx = 0;
    for (int i = 0; i < n; ++i) {
        if (dp[static_cast<size_t>(i)] > max_len) {
            max_len = dp[static_cast<size_t>(i)];
            max_idx = i;
        }
    }

    std::vector<bool> is_normal(static_cast<size_t>(n), false);
    for (int idx = max_idx; idx != -1; idx = parent[static_cast<size_t>(idx)]) {
        is_normal[static_cast<size_t>(idx)] = true;
    }

    std::vector<int32_t> result(data.begin(), data.end());
    int i = 0;

    while (i < n) {
        if (!is_normal[static_cast<size_t>(i)]) {
            int j = i;
            while (j < n && !is_normal[static_cast<size_t>(j)]) ++j;
            const int anomaly_count = j - i;

            int32_t left_val = -1;
            for (int k = i - 1; k >= 0; --k) {
                if (is_normal[static_cast<size_t>(k)]) {
                    left_val = result[static_cast<size_t>(k)];
                    break;
                }
            }

            int32_t right_val = -1;
            for (int k = j; k < n; ++k) {
                if (is_normal[static_cast<size_t>(k)]) {
                    right_val = result[static_cast<size_t>(k)];
                    break;
                }
            }

            if (anomaly_count <= 2) {
                for (int k = i; k < j; ++k) {
                    if (left_val < 0) {
                        result[static_cast<size_t>(k)] = right_val;
                    } else if (right_val < 0) {
                        result[static_cast<size_t>(k)] = left_val;
                    } else {
                        result[static_cast<size_t>(k)] = ((k - (i - 1)) <= (j - k)) ? left_val : right_val;
                    }
                }
            } else {
                if (left_val >= 0 && right_val >= 0) {
                    const float step = static_cast<float>(right_val - left_val) / static_cast<float>(anomaly_count + 1);
                    for (int k = i; k < j; ++k) {
                        result[static_cast<size_t>(k)] =
                            static_cast<int32_t>(left_val + step * static_cast<float>(k - i + 1));
                    }
                } else if (left_val >= 0) {
                    for (int k = i; k < j; ++k) result[static_cast<size_t>(k)] = left_val;
                } else if (right_val >= 0) {
                    for (int k = i; k < j; ++k) result[static_cast<size_t>(k)] = right_val;
                }
            }

            i = j;
        } else {
            ++i;
        }
    }

    // Final non-decreasing pass guarantees strict monotonicity under any edge case
    for (int k = 1; k < n; ++k) {
        if (result[static_cast<size_t>(k)] < result[static_cast<size_t>(k - 1)]) {
            result[static_cast<size_t>(k)] = result[static_cast<size_t>(k - 1)];
        }
    }

    return result;
}

std::vector<int32_t> ForcedAligner::fix_timestamp_classes(const std::vector<int32_t> & data) {
    return fix_timestamp_classes_lis(data);
}

std::vector<float> ForcedAligner::classes_to_timestamps(const std::vector<int32_t> & classes) {
    std::vector<float> timestamps;
    timestamps.reserve(classes.size());

    const float segment_time_sec = static_cast<float>(model_.hparams.timestamp_segment_time_ms) / 1000.0f;
    for (int32_t cls : classes) {
        timestamps.push_back(std::max(0, cls) * segment_time_sec);
    }
    return timestamps;
}

std::vector<int32_t> ForcedAligner::build_input_tokens(
    const std::vector<int32_t> & text_tokens,
    int32_t n_audio_frames) {

    const auto & hp = model_.hparams;

    std::vector<int32_t> tokens;
    tokens.reserve(static_cast<size_t>(n_audio_frames) + text_tokens.size() + 3);

    tokens.push_back(hp.audio_start_token_id);
    for (int32_t i = 0; i < n_audio_frames; ++i) {
        tokens.push_back(hp.audio_pad_token_id);
    }
    tokens.push_back(hp.audio_end_token_id);
    tokens.insert(tokens.end(), text_tokens.begin(), text_tokens.end());

    return tokens;
}

int32_t ForcedAligner::find_audio_start_pos(const std::vector<int32_t> & tokens) {
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] == model_.hparams.audio_start_token_id) {
            return static_cast<int32_t>(i + 1);
        }
    }
    return -1;
}

// GPT-2 byte-to-unicode table
static const std::vector<std::string> & get_byte_to_unicode_table() {
    static const std::vector<std::string> table = [] {
        std::vector<int> byte_to_cp(256, 0);
        std::vector<bool> assigned(256, false);

        auto mark = [&](int lo, int hi) {
            for (int b = lo; b <= hi; ++b) {
                byte_to_cp[static_cast<size_t>(b)] = b;
                assigned[static_cast<size_t>(b)] = true;
            }
        };
        mark(0x21, 0x7E);
        mark(0xA1, 0xAC);
        mark(0xAE, 0xFF);

        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (!assigned[static_cast<size_t>(b)]) {
                byte_to_cp[static_cast<size_t>(b)] = 256 + n;
                ++n;
            }
        }

        auto cp_to_utf8 = [](int cp) -> std::string {
            std::string s;
            if (cp < 0x80) {
                s += static_cast<char>(cp);
            } else if (cp < 0x800) {
                s += static_cast<char>(0xC0 | (cp >> 6));
                s += static_cast<char>(0x80 | (cp & 0x3F));
            } else {
                s += static_cast<char>(0xE0 | (cp >> 12));
                s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                s += static_cast<char>(0x80 | (cp & 0x3F));
            }
            return s;
        };

        std::vector<std::string> out(256);
        for (int b = 0; b < 256; ++b) {
            out[static_cast<size_t>(b)] = cp_to_utf8(byte_to_cp[static_cast<size_t>(b)]);
        }
        return out;
    }();
    return table;
}

static std::string bytes_to_bpe_string(const std::string & text) {
    const auto & table = get_byte_to_unicode_table();
    std::string result;
    result.reserve(text.size() * 2);
    for (unsigned char c : text) {
        result += table[c];
    }
    return result;
}

static std::vector<std::string> split_utf8_chars(const std::string & s) {
    std::vector<std::string> chars;
    size_t i = 0;
    while (i < s.size()) {
        const auto c = static_cast<unsigned char>(s[i]);
        size_t len = 1;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        if (i + len > s.size()) len = 1;
        chars.push_back(s.substr(i, len));
        i += len;
    }
    return chars;
}

static uint32_t utf8_to_codepoint(const std::string & ch) {
    if (ch.empty()) return 0;
    const auto * s = reinterpret_cast<const unsigned char *>(ch.data());
    if (ch.size() == 1) return s[0];
    if (ch.size() == 2) return ((s[0] & 0x1Fu) << 6) | (s[1] & 0x3Fu);
    if (ch.size() == 3) return ((s[0] & 0x0Fu) << 12) | ((s[1] & 0x3Fu) << 6) | (s[2] & 0x3Fu);
    if (ch.size() == 4) {
        return ((s[0] & 0x07u) << 18) | ((s[1] & 0x3Fu) << 12) | ((s[2] & 0x3Fu) << 6) | (s[3] & 0x3Fu);
    }
    return 0;
}

// Official Qwen3ForceAlignProcessor.is_cjk_char (ideographs + kana, excluding CJK punctuation 0x3000..0x303F)
static bool codepoint_is_cjk_split_unit(uint32_t cp) {
    return (cp >= 0x3400 && cp <= 0x4DBF) ||
           (cp >= 0x4E00 && cp <= 0x9FFF) ||
           (cp >= 0xF900 && cp <= 0xFAFF) ||
           (cp >= 0x20000 && cp <= 0x2A6DF) ||
           (cp >= 0x2A700 && cp <= 0x2B73F) ||
           (cp >= 0x2B740 && cp <= 0x2B81F) ||
           (cp >= 0x2B820 && cp <= 0x2CEAF) ||
           (cp >= 0x2CEB0 && cp <= 0x2EBEF) ||
           (cp >= 0x3040 && cp <= 0x309F) ||
           (cp >= 0x30A0 && cp <= 0x30FA) ||
           (cp >= 0x30FC && cp <= 0x30FF) ||
           (cp >= 0x31F0 && cp <= 0x31FF);
}

// Official Qwen3ForceAlignProcessor.is_kept_char: apostrophe + letters + numbers
static bool codepoint_is_kept(uint32_t cp) {
    if (cp == '\'') return true;
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') || (cp >= '0' && cp <= '9')) {
        return true;
    }
    if (cp < 0x80) {
        return false;
    }
    // Exclude whitespace, general punctuation, CJK punctuation, and fullwidth punctuation
    if (cp == 0x00A0 || cp == 0x00D7 || cp == 0x00F7 || cp == 0x3000 || cp == 0x30FB ||
        (cp >= 0x0080 && cp <= 0x00BF) ||
        (cp >= 0x2000 && cp <= 0x206F) ||
        (cp >= 0x2E00 && cp <= 0x2E7F) ||
        (cp >= 0x3000 && cp <= 0x303F) ||
        (cp >= 0xFE10 && cp <= 0xFE6F) ||
        (cp >= 0xFF00 && cp <= 0xFF0F) ||
        (cp >= 0xFF1A && cp <= 0xFF20) ||
        (cp >= 0xFF3B && cp <= 0xFF40) ||
        (cp >= 0xFF5B && cp <= 0xFF65)) {
        return false;
    }
    // Keep Unicode letters/numbers (Latin-1/Ext, Greek, Cyrillic, Arabic/Indic/Thai, Hangul, CJK, Fullwidth alnum)
    return (cp >= 0x00C0 && cp <= 0x1FFF) ||
           codepoint_is_cjk_split_unit(cp) ||
           (cp >= 0x1100 && cp <= 0x11FF) ||
           (cp >= 0x3130 && cp <= 0x318F) ||
           (cp >= 0xAC00 && cp <= 0xD7AF) ||
           (cp >= 0xFF10 && cp <= 0xFF19) ||
           (cp >= 0xFF21 && cp <= 0xFF3A) ||
           (cp >= 0xFF41 && cp <= 0xFF5A);
}

static std::vector<std::string> bpe_encode_word(
    const std::string & word_bpe,
    const std::unordered_map<std::string, int> & bpe_ranks) {

    std::vector<std::string> symbols = split_utf8_chars(word_bpe);
    if (symbols.size() <= 1) return symbols;

    while (true) {
        int best_rank = INT_MAX;
        size_t best_pos = 0;

        for (size_t i = 0; i + 1 < symbols.size(); ++i) {
            std::string key = symbols[i] + " " + symbols[i + 1];
            auto it = bpe_ranks.find(key);
            if (it != bpe_ranks.end() && it->second < best_rank) {
                best_rank = it->second;
                best_pos = i;
            }
        }

        if (best_rank == INT_MAX) break;

        symbols[best_pos] += symbols[best_pos + 1];
        symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best_pos + 1));
        if (symbols.size() == 1) break;
    }

    return symbols;
}

static size_t utf8_char_len(unsigned char c) {
    if ((c & 0x80) == 0) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

static size_t utf8_strlen(const std::string & s) {
    size_t count = 0;
    size_t i = 0;
    while (i < s.size()) {
        i += utf8_char_len(static_cast<unsigned char>(s[i]));
        ++count;
    }
    return count;
}

static std::string utf8_substr(const std::string & s, size_t char_start, size_t char_count) {
    size_t byte_start = 0;
    for (size_t c = 0; c < char_start && byte_start < s.size(); ++c) {
        byte_start += utf8_char_len(static_cast<unsigned char>(s[byte_start]));
    }
    size_t byte_end = byte_start;
    for (size_t c = 0; c < char_count && byte_end < s.size(); ++c) {
        byte_end += utf8_char_len(static_cast<unsigned char>(s[byte_end]));
    }
    return s.substr(byte_start, byte_end - byte_start);
}

static std::string normalize_alignment_language(std::string language) {
    std::transform(language.begin(), language.end(), language.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    if (language == "zh" || language == "zh-cn" || language == "zh-tw" ||
        language == "zh-hans" || language == "zh-hant" || language == "cmn" ||
        language == "mandarin" || language == "cantonese" || language == "yue") {
        return "chinese";
    }
    if (language == "ko" || language == "kr") {
        return "korean";
    }
    if (language == "ja" || language == "jp") {
        return "japanese";
    }
    return language;
}

// Clean a token by keeping only apostrophe, letters, and numbers; strip leading/trailing apostrophes
static std::string clean_alignment_token(const std::string & raw) {
    std::string cleaned;
    cleaned.reserve(raw.size());
    for (const auto & ch : split_utf8_chars(raw)) {
        if (codepoint_is_kept(utf8_to_codepoint(ch))) {
            cleaned += ch;
        }
    }
    while (!cleaned.empty() && cleaned.front() == '\'') {
        cleaned.erase(cleaned.begin());
    }
    while (!cleaned.empty() && cleaned.back() == '\'') {
        cleaned.pop_back();
    }
    return cleaned;
}

// Matches official Qwen3ForceAlignProcessor.tokenize_space_lang:
// strips punctuation, splits CJK characters individually, keeps Latin/numeric runs intact.
static std::vector<std::string> tokenize_space_lang_clean(const std::string & text) {
    std::vector<std::string> words;
    std::string current;

    auto flush = [&]() {
        if (!current.empty()) {
            std::string cleaned = clean_alignment_token(current);
            if (!cleaned.empty()) {
                words.push_back(std::move(cleaned));
            }
            current.clear();
        }
    };

    for (const auto & unit : split_utf8_chars(text)) {
        const uint32_t cp = utf8_to_codepoint(unit);
        if (!codepoint_is_kept(cp)) {
            flush();
        } else if (codepoint_is_cjk_split_unit(cp)) {
            flush();
            words.push_back(unit);
        } else {
            current += unit;
        }
    }
    flush();
    return words;
}

std::vector<std::string> tokenize_korean(const std::string & text,
                                         const std::unordered_set<std::string> & ko_dict) {
    const float default_score = 0.0f;
    const std::vector<std::string> cleaned_words = tokenize_space_lang_clean(text);

    std::vector<std::string> result;
    for (const auto & word : cleaned_words) {
        const size_t length = utf8_strlen(word);
        if (length <= 2) {
            result.push_back(word);
            continue;
        }

        float best_score = -1e9f;
        size_t best_left_len = 0;
        std::string best_left;
        std::string best_right;

        for (size_t e = 2; e <= length; ++e) {
            std::string left = utf8_substr(word, 0, e);
            std::string right = utf8_substr(word, e, length - e);

            float score = default_score;
            if (ko_dict.count(left)) {
                score = 1.0f;
            }

            if (score > best_score || (score == best_score && e > best_left_len)) {
                best_score = score;
                best_left_len = e;
                best_left = std::move(left);
                best_right = std::move(right);
            }
        }

        result.push_back(std::move(best_left));
        if (!best_right.empty()) {
            result.push_back(std::move(best_right));
        }
    }

    return result;
}

std::vector<std::string> split_alignment_words(const std::string & text,
                                               const std::string & language,
                                               const std::unordered_set<std::string> & ko_dict) {
    const std::string normalized_language = normalize_alignment_language(language);
    if (normalized_language == "korean" && !ko_dict.empty()) {
        return tokenize_korean(text, ko_dict);
    }
    return tokenize_space_lang_clean(text);
}

bool ForcedAligner::load_korean_dict(const std::string & dict_path) {
    std::ifstream f(dict_path);
    if (!f.is_open()) {
        return false;
    }

    model_.ko_dict.clear();
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        const size_t pos = line.find(' ');
        std::string word = (pos != std::string::npos) ? line.substr(0, pos) : line;
        if (!word.empty()) {
            model_.ko_dict.insert(std::move(word));
        }
    }

    GGML_LOG_INFO("%s: Korean dictionary loaded: %zu words\n", __func__, model_.ko_dict.size());
    return true;
}

std::vector<int32_t> ForcedAligner::tokenize_with_timestamps(
    const std::string & text,
    std::vector<std::string> & words,
    const std::string & language) {

    words = split_alignment_words(text, language, model_.ko_dict);
    std::vector<int32_t> tokens;

    for (const auto & word : words) {
        const std::string bpe_str = bytes_to_bpe_string(word);
        const std::vector<std::string> subwords = bpe_encode_word(bpe_str, model_.bpe_ranks);

        for (const auto & sw : subwords) {
            auto it = model_.token_to_id.find(sw);
            if (it != model_.token_to_id.end()) {
                tokens.push_back(it->second);
            } else {
                GGML_LOG_WARN("%s: BPE tokenizer: unknown subword token '%s'\n", __func__, sw.c_str());
            }
        }

        tokens.push_back(model_.hparams.timestamp_token_id);
        tokens.push_back(model_.hparams.timestamp_token_id);
    }

    return tokens;
}

alignment_result ForcedAligner::align(const std::string & audio_path, const std::string & text,
                                      const std::string & language) {
    alignment_result result;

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

    return align(samples.data(), static_cast<int>(samples.size()), text, language);
}

alignment_result ForcedAligner::align(const float * samples, int n_samples, const std::string & text,
                                      const std::string & language) {
    alignment_result result;
    const int64_t t_total_start = get_time_ms();

    if (!model_loaded_) {
        result.error_msg = "Model not loaded";
        return result;
    }

    if (!samples || n_samples <= 0) {
        result.error_msg = "Audio input must contain at least one sample";
        return result;
    }

    std::vector<std::string> words;
    std::vector<int32_t> text_tokens = tokenize_with_timestamps(text, words, language);
    if (words.empty()) {
        result.success = true;
        result.t_total_ms = get_time_ms() - t_total_start;
        return result;
    }

    const float audio_duration = static_cast<float>(n_samples) / static_cast<float>(QWEN_SAMPLE_RATE);

    const int64_t t_mel_start = get_time_ms();
    MelSpectrogram mel;
    if (!log_mel_spectrogram(samples, n_samples, mel_filters_, mel, n_threads_)) {
        result.error_msg = "Failed to compute mel spectrogram";
        return result;
    }
    result.t_mel_ms = get_time_ms() - t_mel_start;

    const int64_t t_encode_start = get_time_ms();
    std::vector<float> audio_features;
    if (!encode_audio(mel.data.data(), mel.n_mel, mel.n_len, audio_features)) {
        result.error_msg = "Failed to encode audio: " + error_msg_;
        return result;
    }
    result.t_encode_ms = get_time_ms() - t_encode_start;

    const int32_t n_audio_frames =
        static_cast<int32_t>(audio_features.size() / static_cast<size_t>(model_.hparams.text_hidden_size));

    std::vector<int32_t> input_tokens = build_input_tokens(text_tokens, n_audio_frames);
    const int32_t audio_start_pos = find_audio_start_pos(input_tokens);

    std::vector<int32_t> ts_indices;
    ts_indices.reserve(words.size() * 2);
    for (size_t i = 0; i < input_tokens.size(); ++i) {
        if (input_tokens[i] == model_.hparams.timestamp_token_id) {
            ts_indices.push_back(static_cast<int32_t>(i));
        }
    }

    const int64_t t_decode_start = get_time_ms();
    std::vector<int32_t> timestamp_classes;
    if (!forward_decoder_timestamps(input_tokens.data(), static_cast<int32_t>(input_tokens.size()),
                                    audio_features.data(), n_audio_frames,
                                    audio_start_pos, ts_indices, timestamp_classes)) {
        result.error_msg = "Decoder forward pass failed: " + error_msg_;
        return result;
    }
    result.t_decode_ms = get_time_ms() - t_decode_start;

    std::vector<int32_t> fixed_classes = fix_timestamp_classes(timestamp_classes);
    std::vector<float> timestamps = classes_to_timestamps(fixed_classes);

    // Clamp to [0, audio_duration] while strictly preserving non-decreasing monotonicity
    float prev_ts = 0.0f;
    for (size_t i = 0; i < timestamps.size(); ++i) {
        float ts = std::clamp(timestamps[i], prev_ts, audio_duration);
        timestamps[i] = ts;
        prev_ts = ts;
    }

    result.words.reserve(words.size());
    for (size_t i = 0; i < words.size(); ++i) {
        aligned_word aw;
        aw.word = words[i];
        const size_t start_idx = i * 2;
        const size_t end_idx = i * 2 + 1;
        aw.start = (start_idx < timestamps.size()) ? timestamps[start_idx] : prev_ts;
        aw.end = (end_idx < timestamps.size()) ? timestamps[end_idx] : audio_duration;
        if (aw.end < aw.start) {
            aw.end = aw.start;
        }
        result.words.push_back(std::move(aw));
    }

    result.success = true;
    result.t_total_ms = get_time_ms() - t_total_start;
    return result;
}

void free_forced_aligner_model(forced_aligner_model & model) {
    if (model.buffer) {
        ggml_backend_buffer_free(model.buffer);
        model.buffer = nullptr;
    }
    if (model.ctx) {
        ggml_free(model.ctx);
        model.ctx = nullptr;
    }
    if (model.mmap.addr) {
        unmap_file(model.mmap);
    }
    model.conv2d1_w = nullptr;
    model.conv2d1_b = nullptr;
    model.conv2d2_w = nullptr;
    model.conv2d2_b = nullptr;
    model.conv2d3_w = nullptr;
    model.conv2d3_b = nullptr;
    model.conv_out_w = nullptr;
    model.ln_post_w = nullptr;
    model.ln_post_b = nullptr;
    model.proj1_w = nullptr;
    model.proj1_b = nullptr;
    model.proj2_w = nullptr;
    model.proj2_b = nullptr;
    model.token_embd = nullptr;
    model.output_norm = nullptr;
    model.classify_head_w = nullptr;
    model.classify_head_b = nullptr;
    model.tensors.clear();
    model.encoder_layers.clear();
    model.decoder_layers.clear();
    model.vocab.clear();
    model.bpe_ranks.clear();
    model.token_to_id.clear();
    model.ko_dict.clear();
}

std::vector<int32_t> simple_tokenize(const std::string & text,
                                     const std::vector<std::string> & vocab,
                                     std::vector<std::string> & words) {
    words.clear();
    std::vector<int32_t> tokens;

    std::unordered_map<std::string, int32_t> tok_map;
    for (size_t i = 0; i < vocab.size(); ++i) {
        tok_map[vocab[i]] = static_cast<int32_t>(i);
    }

    std::istringstream iss(text);
    std::string word;
    bool first = true;

    while (iss >> word) {
        words.push_back(word);
        const std::string to_encode = first ? word : (" " + word);
        first = false;
        const std::string bpe_str = bytes_to_bpe_string(to_encode);
        const std::vector<std::string> subwords = bpe_encode_word(bpe_str, {});
        for (const auto & sw : subwords) {
            auto it = tok_map.find(sw);
            if (it != tok_map.end()) {
                tokens.push_back(it->second);
            }
        }
    }

    return tokens;
}

} // namespace qwen3_asr
