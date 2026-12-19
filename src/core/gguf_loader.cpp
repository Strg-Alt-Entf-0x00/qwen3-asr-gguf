#include "gguf_loader.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ggml-impl.h>

namespace qwen3_asr {

GGUFLoader::GGUFLoader() = default;

GGUFLoader::~GGUFLoader() = default;

bool GGUFLoader::load(const std::string & path, audio_encoder_model & model) {
    free_model(model);

    ggml_context * meta_ctx = nullptr;
    gguf_init_params params = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ &meta_ctx,
    };

    gguf_context * ctx = gguf_init_from_file(path.c_str(), params);
    if (!ctx) {
        error_msg_ = "Failed to open GGUF file: " + path;
        return false;
    }
    if (!meta_ctx) {
        error_msg_ = "Failed to initialize GGUF tensor metadata context: " + path;
        gguf_free(ctx);
        return false;
    }
    if (!parse_hparams(ctx, model) || !create_tensors(ctx, meta_ctx, model) || !load_tensor_data(path, ctx, model)) {
        free_model(model);
        gguf_free(ctx);
        ggml_free(meta_ctx);
        return false;
    }
    gguf_free(ctx);
    ggml_free(meta_ctx);
    return true;
}

bool GGUFLoader::parse_hparams(gguf_context * ctx, audio_encoder_model & model) {
    auto get_u32 = [&](const char * key, int32_t default_val, bool warn_missing = true) -> int32_t {
        const int64_t idx = gguf_find_key(ctx, key);
        if (idx < 0) {
            if (warn_missing) {
                GGML_LOG_WARN("GGUFLoader::parse_hparams(): Failed to find key '%s', using default value %d\n",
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
                GGML_LOG_WARN("GGUFLoader::parse_hparams(): Failed to find key '%s', using default value %g\n",
                              key, static_cast<double>(default_val));
            }
            return default_val;
        }
        return gguf_get_val_f32(ctx, idx);
    };

    auto & hp = model.hparams;
    hp.n_encoder_layers  = get_u32("qwen3-asr.audio.encoder.layer_count", 18);
    hp.d_model           = get_u32("qwen3-asr.audio.encoder.embedding_length", 896);
    hp.n_attention_heads = get_u32("qwen3-asr.audio.encoder.attention.head_count", 14);
    hp.ffn_dim           = get_u32("qwen3-asr.audio.encoder.feed_forward_length", 3584);
    hp.conv_channels     = get_u32("qwen3-asr.audio.conv_channels", 480);
    hp.conv_out_dim      = hp.d_model;
    hp.n_mel_bins        = get_u32("qwen3-asr.audio.num_mel_bins", 128);
    hp.n_window          = get_u32("qwen3-asr.audio.n_window", 50, /*warn_missing=*/false);
    hp.n_window_infer    = get_u32("qwen3-asr.audio.n_window_infer", 800, /*warn_missing=*/false);
    // PyTorch nn.LayerNorm default eps is 1e-5 (distinct from LLM RMSNorm eps = 1e-6)
    hp.layer_norm_eps    = get_f32("qwen3-asr.audio.encoder.layer_norm_eps", 1e-5f, /*warn_missing=*/false);

    auto & thp = model.text_hparams;
    thp.hidden_size       = get_u32("qwen3-asr.embedding_length", 1024);
    thp.n_decoder_layers  = get_u32("qwen3-asr.block_count", 28);
    thp.n_attention_heads = get_u32("qwen3-asr.attention.head_count", 16);
    thp.n_key_value_heads = get_u32("qwen3-asr.attention.head_count_kv", 8);
    thp.intermediate_size = get_u32("qwen3-asr.feed_forward_length", 3072);
    thp.rms_norm_eps      = get_f32("qwen3-asr.attention.layer_norm_rms_epsilon", 1e-6f);

    if (hp.n_encoder_layers <= 0 || hp.d_model <= 0 || hp.n_attention_heads <= 0 ||
        (hp.d_model % hp.n_attention_heads) != 0 || hp.ffn_dim <= 0 || hp.conv_channels <= 0 ||
        hp.n_mel_bins <= 0 || hp.n_window <= 0 || hp.n_window_infer <= 0 || thp.hidden_size <= 0) {
        error_msg_ = "Invalid audio encoder hyperparameters in GGUF metadata";
        return false;
    }

    return true;
}

bool GGUFLoader::create_tensors(gguf_context * ctx, ggml_context * meta_ctx, audio_encoder_model & model) {
    const int64_t n_tensors = gguf_get_n_tensors(ctx);

    // Count ONLY audio.encoder.* tensors so we never duplicate decoder weights in RAM/VRAM
    int64_t n_audio_tensors = 0;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx, i);
        if (name && strncmp(name, "audio.encoder.", 14) == 0) {
            ++n_audio_tensors;
        }
    }

    if (n_audio_tensors == 0) {
        error_msg_ = "GGUF model does not contain any audio.encoder.* tensors";
        return false;
    }

    const size_t ctx_size = static_cast<size_t>(n_audio_tensors) * ggml_tensor_overhead() + 1024;
    ggml_init_params params = {
        /*.mem_size   =*/ ctx_size,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };

    model.ctx = ggml_init(params);
    if (!model.ctx) {
        error_msg_ = "Failed to create GGML context for audio encoder";
        return false;
    }

    model.layers.assign(static_cast<size_t>(model.hparams.n_encoder_layers), encoder_layer{});

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx, i);
        if (!name || strncmp(name, "audio.encoder.", 14) != 0) {
            continue;
        }

        ggml_tensor * meta_tensor = ggml_get_tensor(meta_ctx, name);
        if (!meta_tensor) {
            error_msg_ = "Failed to inspect metadata tensor: " + std::string(name);
            return false;
        }

        const int n_dims = ggml_n_dims(meta_tensor);
        ggml_tensor * tensor = ggml_new_tensor(model.ctx, meta_tensor->type, n_dims, meta_tensor->ne);
        if (!tensor) {
            error_msg_ = "Failed to create tensor: " + std::string(name);
            return false;
        }
        ggml_set_name(tensor, name);
        model.tensors[name] = tensor;

        if (strcmp(name, "audio.encoder.conv1.weight") == 0) model.conv2d1_w = tensor;
        else if (strcmp(name, "audio.encoder.conv1.bias") == 0) model.conv2d1_b = tensor;
        else if (strcmp(name, "audio.encoder.conv2.weight") == 0) model.conv2d2_w = tensor;
        else if (strcmp(name, "audio.encoder.conv2.bias") == 0) model.conv2d2_b = tensor;
        else if (strcmp(name, "audio.encoder.conv3.weight") == 0) model.conv2d3_w = tensor;
        else if (strcmp(name, "audio.encoder.conv3.bias") == 0) model.conv2d3_b = tensor;
        else if (strcmp(name, "audio.encoder.conv_out.weight") == 0) model.conv_out_w = tensor;
        else if (strcmp(name, "audio.encoder.ln_post.weight") == 0) model.ln_post_w = tensor;
        else if (strcmp(name, "audio.encoder.ln_post.bias") == 0) model.ln_post_b = tensor;
        else if (strcmp(name, "audio.encoder.proj1.weight") == 0) model.proj1_w = tensor;
        else if (strcmp(name, "audio.encoder.proj1.bias") == 0) model.proj1_b = tensor;
        else if (strcmp(name, "audio.encoder.proj2.weight") == 0) model.proj2_w = tensor;
        else if (strcmp(name, "audio.encoder.proj2.bias") == 0) model.proj2_b = tensor;
        else if (strncmp(name, "audio.encoder.blk.", 18) == 0) {
            int layer_idx = -1;
            if (sscanf(name, "audio.encoder.blk.%d.", &layer_idx) == 1 &&
                layer_idx >= 0 && layer_idx < model.hparams.n_encoder_layers) {
                auto & layer = model.layers[static_cast<size_t>(layer_idx)];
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
        }
    }

    // Validate all required audio encoder weights
    if (!model.conv2d1_w || !model.conv2d2_w || !model.conv2d3_w || !model.conv_out_w ||
        !model.ln_post_w || !model.proj1_w || !model.proj2_w) {
        error_msg_ = "Missing required audio encoder frontend or projection tensors in GGUF";
        return false;
    }

    for (int il = 0; il < model.hparams.n_encoder_layers; ++il) {
        const auto & layer = model.layers[static_cast<size_t>(il)];
        if (!layer.attn_q_w || !layer.attn_k_w || !layer.attn_v_w || !layer.attn_out_w ||
            !layer.attn_norm_w || !layer.ffn_up_w || !layer.ffn_down_w || !layer.ffn_norm_w) {
            error_msg_ = "Missing required audio encoder weights in layer " + std::to_string(il);
            return false;
        }
    }

    if (model.proj2_w->ne[0] != model.hparams.d_model ||
        model.proj2_w->ne[1] != model.text_hparams.hidden_size) {
        error_msg_ = "Audio encoder proj2 weight dimensions do not match GGUF hyperparameters";
        return false;
    }

    return true;
}

bool GGUFLoader::load_tensor_data(const std::string & path, gguf_context * ctx,
                                   audio_encoder_model & model) {
    if (!map_file_readonly(path, model.mmap, error_msg_)) {
        return false;
    }

    const size_t data_offset = gguf_get_data_offset(ctx);
    if (data_offset > model.mmap.size) {
        error_msg_ = "Invalid GGUF data offset in file: " + path;
        unmap_file(model.mmap);
        return false;
    }

    const size_t total_size = model.mmap.size - data_offset;
    uint8_t * data_base = static_cast<uint8_t *>(model.mmap.addr) + data_offset;

    const int64_t n_tensors = gguf_get_n_tensors(ctx);
    size_t max_tensor_size = 0;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx, i);
        auto it = model.tensors.find(name);
        if (it == model.tensors.end()) continue;

        const size_t offset = gguf_get_tensor_offset(ctx, i);
        const size_t nbytes = ggml_nbytes(it->second);
        if (offset > total_size || nbytes > total_size - offset) {
            error_msg_ = "Truncated GGUF tensor payload for: " + std::string(name);
            unmap_file(model.mmap);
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
            model.buffer = ggml_backend_alloc_ctx_tensors(model.ctx, backend);
            if (model.buffer) {
                ggml_backend_buffer_set_usage(model.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                for (int64_t i = 0; i < n_tensors; ++i) {
                    const char * name = gguf_get_tensor_name(ctx, i);
                    auto it = model.tensors.find(name);
                    if (it == model.tensors.end()) continue;
                    const size_t offset = gguf_get_tensor_offset(ctx, i);
                    ggml_backend_tensor_set(it->second, data_base + offset, 0, ggml_nbytes(it->second));
                }
                ggml_backend_free(backend);
                unmap_file(model.mmap);
                return true;
            }
            ggml_backend_free(backend);
        }
    }

    if (gpu_dev) {
        model.buffer = ggml_backend_dev_buffer_from_host_ptr(gpu_dev, data_base, total_size, max_tensor_size);
    }
    if (!model.buffer) {
        model.buffer = ggml_backend_cpu_buffer_from_ptr(data_base, total_size);
    }
    if (!model.buffer) {
        error_msg_ = "Failed to create buffer from mmap";
        unmap_file(model.mmap);
        return false;
    }

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx, i);
        auto it = model.tensors.find(name);
        if (it == model.tensors.end()) continue;

        const size_t offset = gguf_get_tensor_offset(ctx, i);
        ggml_tensor * tensor = it->second;
        tensor->buffer = model.buffer;
        tensor->data = data_base + offset;
    }

    return true;
}

void free_model(audio_encoder_model & model) {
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
    model.tensors.clear();
    model.layers.clear();
}

} // namespace qwen3_asr
