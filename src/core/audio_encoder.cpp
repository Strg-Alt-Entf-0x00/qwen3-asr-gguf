#include "audio_encoder.h"
#include "timing.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <ggml-cpu.h>
#include <ggml-impl.h>

#define QWEN3_ASR_MAX_NODES 16384

namespace qwen3_asr {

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

static int compute_chunk_output_length(int chunk_len) {
    if (chunk_len <= 0) {
        return 0;
    }
    int len = chunk_len;
    len = (len - 1) / 2 + 1;
    len = (len - 1) / 2 + 1;
    len = (len - 1) / 2 + 1;
    return len;
}

AudioEncoder::AudioEncoder() = default;

AudioEncoder::~AudioEncoder() {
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
    free_model(model_);
}

void AudioEncoder::set_n_threads(int n_threads) {
    n_threads_ = std::max(1, n_threads);
    if (state_.backend_cpu) {
        ggml_backend_cpu_set_n_threads(state_.backend_cpu, n_threads_);
    }
}

bool AudioEncoder::load_model(const std::string & model_path) {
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

    GGUFLoader loader;
    if (!loader.load(model_path, model_)) {
        error_msg_ = loader.get_error();
        return false;
    }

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
                                          QWEN3_ASR_MAX_NODES, false, true);
    if (!state_.sched) {
        error_msg_ = "Failed to create backend scheduler";
        return false;
    }

    state_.compute_meta.resize(ggml_tensor_overhead() * QWEN3_ASR_MAX_NODES + ggml_graph_overhead());
    set_n_threads(n_threads_);

    return true;
}

ggml_cgraph * AudioEncoder::build_graph_conv(int chunk_frames, int n_chunks) {
    const auto & hp = model_.hparams;
    const int n_mel = hp.n_mel_bins;
    const int conv_ch = hp.conv_channels;

    ggml_init_params params = {
        /*.mem_size   =*/ state_.compute_meta.size(),
        /*.mem_buffer =*/ state_.compute_meta.data(),
        /*.no_alloc   =*/ true,
    };

    ggml_context * ctx0 = ggml_init(params);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, QWEN3_ASR_MAX_NODES, false);

    // Input shape: [W=chunk_frames, H=n_mel, IC=1, N=n_chunks]
    ggml_tensor * mel = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, chunk_frames, n_mel, 1, n_chunks);
    ggml_set_name(mel, "mel");
    ggml_set_input(mel);

    // 3x stride-2 Conv2D + exact GELU (erf) matching PyTorch F.gelu
    ggml_tensor * cur = ggml_conv_2d(ctx0, model_.conv2d1_w, mel, 2, 2, 1, 1, 1, 1);
    if (model_.conv2d1_b) {
        ggml_tensor * bias = ggml_reshape_4d(ctx0, model_.conv2d1_b, 1, 1, conv_ch, 1);
        cur = ggml_add(ctx0, cur, bias);
    }
    cur = ggml_gelu_erf(ctx0, cur);

    cur = ggml_conv_2d(ctx0, model_.conv2d2_w, cur, 2, 2, 1, 1, 1, 1);
    if (model_.conv2d2_b) {
        ggml_tensor * bias = ggml_reshape_4d(ctx0, model_.conv2d2_b, 1, 1, conv_ch, 1);
        cur = ggml_add(ctx0, cur, bias);
    }
    cur = ggml_gelu_erf(ctx0, cur);

    cur = ggml_conv_2d(ctx0, model_.conv2d3_w, cur, 2, 2, 1, 1, 1, 1);
    if (model_.conv2d3_b) {
        ggml_tensor * bias = ggml_reshape_4d(ctx0, model_.conv2d3_b, 1, 1, conv_ch, 1);
        cur = ggml_add(ctx0, cur, bias);
    }
    cur = ggml_gelu_erf(ctx0, cur);

    // cur: [out_w, out_h, out_c, n_chunks] -> [out_h * out_c, out_w * n_chunks]
    const int64_t out_w = cur->ne[0];
    const int64_t out_h = cur->ne[1];
    const int64_t out_c = cur->ne[2];
    const int64_t feat_dim = out_c * out_h;

    cur = ggml_reshape_3d(ctx0, cur, out_w, feat_dim, n_chunks);
    cur = ggml_permute(ctx0, cur, 1, 0, 2, 3);
    cur = ggml_cont(ctx0, cur);
    cur = ggml_reshape_2d(ctx0, cur, feat_dim, out_w * n_chunks);

    if (model_.conv_out_w) {
        cur = ggml_mul_mat(ctx0, model_.conv_out_w, cur);
    }

    ggml_set_name(cur, "embd_conv");
    ggml_set_output(cur);
    state_.embd_conv = cur;

    ggml_build_forward_expand(gf, cur);
    ggml_free(ctx0);

    return gf;
}

bool AudioEncoder::compute_graph(struct ggml_cgraph * graph) {
    if (!ggml_backend_sched_alloc_graph(state_.sched, graph)) {
        error_msg_ = "Failed to allocate graph";
        return false;
    }

    if (ggml_backend_sched_graph_compute(state_.sched, graph) != GGML_STATUS_SUCCESS) {
        error_msg_ = "Failed to compute graph";
        ggml_backend_sched_reset(state_.sched);
        return false;
    }

    ggml_backend_sched_reset(state_.sched);
    return true;
}

bool AudioEncoder::run_transformer_window(const float * window_input, int64_t n_ctx, float * window_output) {
    const auto & hp = model_.hparams;
    const int n_state = hp.d_model;
    const int n_head = hp.n_attention_heads;
    const int n_layer = hp.n_encoder_layers;
    const int n_state_head = n_state / n_head;
    const float eps = hp.layer_norm_eps;
    const float KQscale = 1.0f / std::sqrt(static_cast<float>(n_state_head));

    ggml_init_params enc_params = {
        /*.mem_size   =*/ state_.compute_meta.size(),
        /*.mem_buffer =*/ state_.compute_meta.data(),
        /*.no_alloc   =*/ true,
    };

    ggml_context * enc_ctx = ggml_init(enc_params);
    if (!enc_ctx) {
        error_msg_ = "Failed to initialize encoder graph context";
        return false;
    }

    ggml_cgraph * gf_enc = ggml_new_graph_custom(enc_ctx, QWEN3_ASR_MAX_NODES, false);

    ggml_tensor * inpL = ggml_new_tensor_2d(enc_ctx, GGML_TYPE_F32, n_state, n_ctx);
    ggml_set_name(inpL, "enc_input");
    ggml_set_input(inpL);

    ggml_tensor * cur = inpL;

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model_.layers[static_cast<size_t>(il)];

        {
            cur = ggml_norm(enc_ctx, inpL, eps);
            if (layer.attn_norm_w) {
                cur = ggml_mul(enc_ctx, cur, layer.attn_norm_w);
            }
            if (layer.attn_norm_b) {
                cur = ggml_add(enc_ctx, cur, layer.attn_norm_b);
            }
        }

        {
            ggml_tensor * Qcur = ggml_mul_mat(enc_ctx, layer.attn_q_w, cur);
            if (layer.attn_q_b) {
                Qcur = ggml_add(enc_ctx, Qcur, layer.attn_q_b);
            }

            ggml_tensor * Kcur = ggml_mul_mat(enc_ctx, layer.attn_k_w, cur);
            if (layer.attn_k_b) {
                Kcur = ggml_add(enc_ctx, Kcur, layer.attn_k_b);
            }

            ggml_tensor * Vcur = ggml_mul_mat(enc_ctx, layer.attn_v_w, cur);
            if (layer.attn_v_b) {
                Vcur = ggml_add(enc_ctx, Vcur, layer.attn_v_b);
            }

            ggml_tensor * Q = ggml_permute(enc_ctx,
                ggml_reshape_3d(enc_ctx, Qcur, n_state_head, n_head, n_ctx),
                0, 2, 1, 3);

            ggml_tensor * K = ggml_permute(enc_ctx,
                ggml_reshape_3d(enc_ctx, Kcur, n_state_head, n_head, n_ctx),
                0, 2, 1, 3);

            ggml_tensor * KQ = ggml_mul_mat(enc_ctx, K, Q);
            ggml_tensor * KQ_soft_max = ggml_soft_max_ext(enc_ctx, KQ, nullptr, KQscale, 0.0f);

            ggml_tensor * V = ggml_cont(enc_ctx, ggml_permute(enc_ctx,
                ggml_reshape_3d(enc_ctx, Vcur, n_state_head, n_head, n_ctx),
                1, 2, 0, 3));

            ggml_tensor * KQV = ggml_mul_mat(enc_ctx, V, KQ_soft_max);
            ggml_tensor * KQV_merged = ggml_permute(enc_ctx, KQV, 0, 2, 1, 3);
            cur = ggml_cont_2d(enc_ctx, KQV_merged, n_state, n_ctx);
        }

        {
            cur = ggml_mul_mat(enc_ctx, layer.attn_out_w, cur);
            if (layer.attn_out_b) {
                cur = ggml_add(enc_ctx, cur, layer.attn_out_b);
            }
        }

        cur = ggml_add(enc_ctx, cur, inpL);
        ggml_tensor * inpFF = cur;

        {
            cur = ggml_norm(enc_ctx, inpFF, eps);
            if (layer.ffn_norm_w) {
                cur = ggml_mul(enc_ctx, cur, layer.ffn_norm_w);
            }
            if (layer.ffn_norm_b) {
                cur = ggml_add(enc_ctx, cur, layer.ffn_norm_b);
            }

            cur = ggml_mul_mat(enc_ctx, layer.ffn_up_w, cur);
            if (layer.ffn_up_b) {
                cur = ggml_add(enc_ctx, cur, layer.ffn_up_b);
            }

            cur = ggml_gelu_erf(enc_ctx, cur);

            cur = ggml_mul_mat(enc_ctx, layer.ffn_down_w, cur);
            if (layer.ffn_down_b) {
                cur = ggml_add(enc_ctx, cur, layer.ffn_down_b);
            }
        }

        inpL = ggml_add(enc_ctx, cur, inpFF);
    }

    cur = inpL;

    if (model_.ln_post_w) {
        cur = ggml_norm(enc_ctx, cur, eps);
        cur = ggml_mul(enc_ctx, cur, model_.ln_post_w);
        if (model_.ln_post_b) {
            cur = ggml_add(enc_ctx, cur, model_.ln_post_b);
        }
    }

    if (model_.proj1_w) {
        cur = ggml_mul_mat(enc_ctx, model_.proj1_w, cur);
        if (model_.proj1_b) {
            cur = ggml_add(enc_ctx, cur, model_.proj1_b);
        }
        cur = ggml_gelu_erf(enc_ctx, cur);
    }

    if (model_.proj2_w) {
        cur = ggml_mul_mat(enc_ctx, model_.proj2_w, cur);
        if (model_.proj2_b) {
            cur = ggml_add(enc_ctx, cur, model_.proj2_b);
        }
    }

    ggml_set_name(cur, "embd_enc");
    ggml_set_output(cur);
    ggml_build_forward_expand(gf_enc, cur);

    if (!ggml_backend_sched_alloc_graph(state_.sched, gf_enc)) {
        error_msg_ = "Failed to allocate encoder graph";
        ggml_free(enc_ctx);
        return false;
    }

    ggml_tensor * enc_input = ggml_graph_get_tensor(gf_enc, "enc_input");
    if (!enc_input) {
        error_msg_ = "Failed to find enc_input tensor";
        ggml_backend_sched_reset(state_.sched);
        ggml_free(enc_ctx);
        return false;
    }

    ggml_backend_tensor_set(enc_input, window_input, 0,
                            static_cast<size_t>(n_ctx) * static_cast<size_t>(n_state) * sizeof(float));

    {
        QWEN3_TIMER("audio_encoding.transformer");
        if (ggml_backend_sched_graph_compute(state_.sched, gf_enc) != GGML_STATUS_SUCCESS) {
            error_msg_ = "Failed to compute encoder graph";
            ggml_backend_sched_reset(state_.sched);
            ggml_free(enc_ctx);
            return false;
        }
    }

    ggml_tensor * embd_enc = ggml_graph_get_tensor(gf_enc, "embd_enc");
    if (!embd_enc) {
        error_msg_ = "Failed to find embd_enc tensor";
        ggml_backend_sched_reset(state_.sched);
        ggml_free(enc_ctx);
        return false;
    }

    const int64_t out_n_ctx = embd_enc->ne[1];
    const int64_t out_n_state = embd_enc->ne[0];
    ggml_backend_tensor_get(embd_enc, window_output, 0,
                            static_cast<size_t>(out_n_ctx) * static_cast<size_t>(out_n_state) * sizeof(float));

    ggml_backend_sched_reset(state_.sched);
    ggml_free(enc_ctx);
    return true;
}

bool AudioEncoder::encode(const float * mel_data, int n_mel, int n_frames,
                          std::vector<float> & output) {
    QWEN3_TIMER("audio_encoding.total");

    if (!model_.ctx) {
        error_msg_ = "Model not loaded";
        return false;
    }
    if (!mel_data || n_frames <= 0) {
        error_msg_ = "Empty mel spectrogram input";
        return false;
    }
    if (n_mel != model_.hparams.n_mel_bins) {
        error_msg_ = "Mel bins mismatch: expected " + std::to_string(model_.hparams.n_mel_bins) +
                     ", got " + std::to_string(n_mel);
        return false;
    }

    const auto & hp = model_.hparams;
    const int chunk_size = hp.n_window * 2;  // 100 mel frames per conv chunk
    const int n_state = hp.d_model;
    const int n_chunks = (n_frames + chunk_size - 1) / chunk_size;

    std::vector<int> chunk_lengths(static_cast<size_t>(n_chunks));
    std::vector<int> chunk_output_lengths(static_cast<size_t>(n_chunks));
    int total_output_frames = 0;
    int max_chunk_len = 0;

    for (int i = 0; i < n_chunks; ++i) {
        const int start = i * chunk_size;
        const int end = std::min(start + chunk_size, n_frames);
        chunk_lengths[static_cast<size_t>(i)] = end - start;
        chunk_output_lengths[static_cast<size_t>(i)] = compute_chunk_output_length(chunk_lengths[static_cast<size_t>(i)]);
        total_output_frames += chunk_output_lengths[static_cast<size_t>(i)];
        if (chunk_lengths[static_cast<size_t>(i)] > max_chunk_len) {
            max_chunk_len = chunk_lengths[static_cast<size_t>(i)];
        }
    }

    // Batched Conv2D matching PyTorch nn.utils.rnn.pad_sequence + single conv pass
    std::vector<float> batched_mel(
        static_cast<size_t>(n_chunks) * static_cast<size_t>(n_mel) * static_cast<size_t>(max_chunk_len), 0.0f);
    for (int c = 0; c < n_chunks; ++c) {
        const int chunk_start = c * chunk_size;
        const int chunk_len = chunk_lengths[static_cast<size_t>(c)];
        float * dst_chunk = batched_mel.data() +
                            static_cast<size_t>(c) * static_cast<size_t>(n_mel) * static_cast<size_t>(max_chunk_len);
        for (int m = 0; m < n_mel; ++m) {
            std::memcpy(dst_chunk + static_cast<size_t>(m) * static_cast<size_t>(max_chunk_len),
                        mel_data + static_cast<size_t>(m) * static_cast<size_t>(n_frames) + chunk_start,
                        static_cast<size_t>(chunk_len) * sizeof(float));
        }
    }

    std::vector<float> all_conv_outputs(
        static_cast<size_t>(total_output_frames) * static_cast<size_t>(n_state));

    {
        QWEN3_TIMER("audio_encoding.conv_batched");
        ggml_cgraph * gf_conv = build_graph_conv(max_chunk_len, n_chunks);
        if (!ggml_backend_sched_alloc_graph(state_.sched, gf_conv)) {
            error_msg_ = "Failed to allocate batched conv graph";
            return false;
        }

        ggml_tensor * mel_tensor = ggml_graph_get_tensor(gf_conv, "mel");
        if (!mel_tensor) {
            error_msg_ = "Failed to find mel tensor";
            ggml_backend_sched_reset(state_.sched);
            return false;
        }

        ggml_backend_tensor_set(mel_tensor, batched_mel.data(), 0, batched_mel.size() * sizeof(float));

        if (ggml_backend_sched_graph_compute(state_.sched, gf_conv) != GGML_STATUS_SUCCESS) {
            error_msg_ = "Failed to compute batched conv graph";
            ggml_backend_sched_reset(state_.sched);
            return false;
        }

        ggml_tensor * embd_conv = ggml_graph_get_tensor(gf_conv, "embd_conv");
        if (!embd_conv) {
            error_msg_ = "Failed to find embd_conv tensor";
            ggml_backend_sched_reset(state_.sched);
            return false;
        }

        const int64_t out_state = embd_conv->ne[0];
        const int64_t out_total_padded = embd_conv->ne[1];
        const int64_t out_w_padded = out_total_padded / n_chunks;

        std::vector<float> padded_conv_out(
            static_cast<size_t>(out_total_padded) * static_cast<size_t>(out_state));
        ggml_backend_tensor_get(embd_conv, padded_conv_out.data(), 0,
                                padded_conv_out.size() * sizeof(float));
        ggml_backend_sched_reset(state_.sched);

        // Compute sinusoidal PE once for max chunk output length and unpack valid positions
        std::vector<float> pe(static_cast<size_t>(out_w_padded) * static_cast<size_t>(n_state));
        compute_sinusoidal_pe(pe.data(), static_cast<int>(out_w_padded), n_state);

        int64_t dst_frame = 0;
        for (int c = 0; c < n_chunks; ++c) {
            const int valid_frames = chunk_output_lengths[static_cast<size_t>(c)];
            const float * src_chunk =
                padded_conv_out.data() + static_cast<size_t>(c) * static_cast<size_t>(out_w_padded) * static_cast<size_t>(n_state);
            float * dst_ptr = all_conv_outputs.data() + static_cast<size_t>(dst_frame) * static_cast<size_t>(n_state);
            const size_t n_floats = static_cast<size_t>(valid_frames) * static_cast<size_t>(n_state);
            for (size_t i = 0; i < n_floats; ++i) {
                dst_ptr[i] = src_chunk[i] + pe[i];
            }
            dst_frame += valid_frames;
        }
    }

    // Windowed self-attention matching Qwen3-ASR n_window_infer (block-diagonal cu_seqlens)
    const int chunks_per_window = std::max(1, hp.n_window_infer / chunk_size);
    const int window_aftercnn = compute_chunk_output_length(chunk_size) * chunks_per_window;
    const int out_dim = model_.text_hparams.hidden_size;

    output.resize(static_cast<size_t>(total_output_frames) * static_cast<size_t>(out_dim));

    for (int win_start = 0; win_start < total_output_frames; win_start += window_aftercnn) {
        const int win_len = std::min(window_aftercnn, total_output_frames - win_start);
        const float * win_in = all_conv_outputs.data() + static_cast<size_t>(win_start) * static_cast<size_t>(n_state);
        float * win_out = output.data() + static_cast<size_t>(win_start) * static_cast<size_t>(out_dim);
        if (!run_transformer_window(win_in, win_len, win_out)) {
            return false;
        }
    }

    return true;
}

bool AudioEncoder::encode_no_chunk(const float * mel_data, int n_mel, int n_frames,
                                    std::vector<float> & output) {
    if (!model_.ctx) {
        error_msg_ = "Model not loaded";
        return false;
    }
    if (!mel_data || n_frames <= 0) {
        error_msg_ = "Empty mel spectrogram input";
        return false;
    }
    if (n_mel != model_.hparams.n_mel_bins) {
        error_msg_ = "Mel bins mismatch";
        return false;
    }

    const int n_state = model_.hparams.d_model;
    const int out_dim = model_.text_hparams.hidden_size;

    ggml_cgraph * gf_conv = build_graph_conv(n_frames, 1);
    if (!ggml_backend_sched_alloc_graph(state_.sched, gf_conv)) {
        error_msg_ = "Failed to allocate conv graph";
        return false;
    }

    ggml_tensor * mel_tensor = ggml_graph_get_tensor(gf_conv, "mel");
    if (!mel_tensor) {
        error_msg_ = "Failed to find mel tensor";
        ggml_backend_sched_reset(state_.sched);
        return false;
    }

    ggml_backend_tensor_set(mel_tensor, mel_data, 0,
                            static_cast<size_t>(n_mel) * static_cast<size_t>(n_frames) * sizeof(float));

    if (ggml_backend_sched_graph_compute(state_.sched, gf_conv) != GGML_STATUS_SUCCESS) {
        error_msg_ = "Failed to compute conv graph";
        ggml_backend_sched_reset(state_.sched);
        return false;
    }

    ggml_tensor * embd_conv = ggml_graph_get_tensor(gf_conv, "embd_conv");
    if (!embd_conv) {
        error_msg_ = "Failed to find embd_conv tensor";
        ggml_backend_sched_reset(state_.sched);
        return false;
    }

    const int64_t out_ctx = embd_conv->ne[1];
    const int64_t out_state = embd_conv->ne[0];

    std::vector<float> conv_output(static_cast<size_t>(out_ctx) * static_cast<size_t>(out_state));
    ggml_backend_tensor_get(embd_conv, conv_output.data(), 0, conv_output.size() * sizeof(float));
    ggml_backend_sched_reset(state_.sched);

    std::vector<float> pos_emb(static_cast<size_t>(out_ctx) * static_cast<size_t>(n_state));
    compute_sinusoidal_pe(pos_emb.data(), static_cast<int>(out_ctx), n_state);
    for (size_t i = 0; i < conv_output.size(); ++i) {
        conv_output[i] += pos_emb[i];
    }

    output.resize(static_cast<size_t>(out_ctx) * static_cast<size_t>(out_dim));
    return run_transformer_window(conv_output.data(), out_ctx, output.data());
}

bool AudioEncoder::encode_conv_only(const float * mel_data, int n_mel, int n_frames,
                                     std::vector<float> & output) {
    if (!model_.ctx) {
        error_msg_ = "Model not loaded";
        return false;
    }
    if (!mel_data || n_frames <= 0) {
        error_msg_ = "Empty mel spectrogram input";
        return false;
    }
    if (n_mel != model_.hparams.n_mel_bins) {
        error_msg_ = "Mel bins mismatch";
        return false;
    }

    ggml_cgraph * gf_conv = build_graph_conv(n_frames, 1);
    if (!ggml_backend_sched_alloc_graph(state_.sched, gf_conv)) {
        error_msg_ = "Failed to allocate conv graph";
        return false;
    }

    ggml_tensor * mel_tensor = ggml_graph_get_tensor(gf_conv, "mel");
    if (!mel_tensor) {
        error_msg_ = "Failed to find mel tensor";
        ggml_backend_sched_reset(state_.sched);
        return false;
    }

    ggml_backend_tensor_set(mel_tensor, mel_data, 0,
                            static_cast<size_t>(n_mel) * static_cast<size_t>(n_frames) * sizeof(float));

    if (ggml_backend_sched_graph_compute(state_.sched, gf_conv) != GGML_STATUS_SUCCESS) {
        error_msg_ = "Failed to compute conv graph";
        ggml_backend_sched_reset(state_.sched);
        return false;
    }

    ggml_tensor * embd_conv = ggml_graph_get_tensor(gf_conv, "embd_conv");
    if (!embd_conv) {
        error_msg_ = "Failed to find embd_conv tensor";
        ggml_backend_sched_reset(state_.sched);
        return false;
    }

    const int64_t out_ctx = embd_conv->ne[1];
    const int64_t out_state = embd_conv->ne[0];

    output.resize(static_cast<size_t>(out_ctx) * static_cast<size_t>(out_state));
    ggml_backend_tensor_get(embd_conv, output.data(), 0, output.size() * sizeof(float));

    ggml_backend_sched_reset(state_.sched);
    return true;
}

} // namespace qwen3_asr
