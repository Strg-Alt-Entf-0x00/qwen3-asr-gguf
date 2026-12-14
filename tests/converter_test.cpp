#include <qwen3_asr/converter.h>

#include <ggml.h>
#include <gguf.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

class TemporaryDirectory {
  public:
    TemporaryDirectory() {
        const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
        path_ = std::filesystem::temp_directory_path() / ("qwen3_asr_converter_test_" + std::to_string(nonce));
        std::filesystem::create_directories(path_);
    }

    ~TemporaryDirectory() {
        std::error_code error;
        std::filesystem::remove_all(path_, error);
    }

    const std::filesystem::path &path() const noexcept { return path_; }

  private:
    std::filesystem::path path_;
};

void require(bool condition, const std::string &message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void write_text(const std::filesystem::path &path, const std::string &text) {
    std::ofstream output(path, std::ios::binary);
    if (!output || !output.write(text.data(), static_cast<std::streamsize>(text.size()))) {
        throw std::runtime_error("Could not write converter fixture");
    }
}

void write_u64(std::ofstream &output, std::uint64_t value) {
    std::array<unsigned char, 8> bytes{};
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<unsigned char>((value >> (i * 8)) & 0xff);
    }
    output.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

std::filesystem::path make_model(const std::filesystem::path &root, bool forced_aligner = false,
                                 bool include_classifier = true, bool complete_forced_aligner = false) {
    std::filesystem::create_directories(root);
    const std::string config =
        forced_aligner
            ? R"({"timestamp_token_id":9,"thinker_config":{"model_type":"qwen3_forced_aligner","classify_num":5,"audio_config":{"encoder_layers":1,"d_model":2,"encoder_attention_heads":1,"encoder_ffn_dim":4,"num_mel_bins":128,"downsample_hidden_size":4},"text_config":{"num_hidden_layers":1,"hidden_size":2,"num_attention_heads":1,"num_key_value_heads":1,"intermediate_size":4,"head_dim":2,"rope_theta":1000,"rms_norm_eps":0.000001,"vocab_size":3}}})"
            : R"({"thinker_config":{"model_type":"qwen3_asr","audio_config":{"encoder_layers":1,"d_model":2,"encoder_attention_heads":1,"encoder_ffn_dim":4,"num_mel_bins":128,"downsample_hidden_size":4},"text_config":{"num_hidden_layers":1,"hidden_size":2,"num_attention_heads":1,"num_key_value_heads":1,"intermediate_size":4,"head_dim":2,"rope_theta":1000,"rms_norm_eps":0.000001,"vocab_size":3}}})";
    write_text(root / "config.json", config);
    write_text(root / "vocab.json", R"({"[PAD0]":0,"hello":1,"world":2})");
    write_text(
        root / "tokenizer_config.json",
        R"({"added_tokens_decoder":{"0":{"content":"<s>","special":true}},"eos_token":"<eos>","chat_template":"{{ text }}"})");

    struct TensorFixture {
        std::string name;
        std::vector<std::uint64_t> shape;
    };
    std::vector<TensorFixture> tensors = {
        {"thinker.model.embed_tokens.weight", {3, 2}},
        {"thinker.model.layers.0.self_attn.q_proj.weight", {32, 32}},
        {"thinker.audio_tower.conv2d1.weight", {2, 3, 2, 32}},
        {"thinker.audio_tower.layers.0.self_attn.k_proj.bias", {32}},
    };
    if (forced_aligner) {
        tensors.push_back({"thinker.lm_head.weight", {5, 2}});
        if (include_classifier) {
            tensors.push_back({"thinker.classify_head.weight", {5, 2}});
            tensors.push_back({"thinker.classify_head.bias", {5}});
        }
    }
    if (complete_forced_aligner) {
        const auto add_tensor = [&tensors](const std::string &name) {
            for (const auto &tensor : tensors) {
                if (tensor.name == name) {
                    return;
                }
            }
            tensors.push_back({name, {2, 2}});
        };
        for (const char *name : {"thinker.model.norm.weight",
                                 "thinker.audio_tower.conv2d2.weight",
                                 "thinker.audio_tower.conv2d3.weight",
                                 "thinker.audio_tower.conv_out.weight",
                                 "thinker.audio_tower.ln_post.weight",
                                 "thinker.audio_tower.proj1.weight",
                                 "thinker.audio_tower.proj2.weight",
                                 "thinker.audio_tower.layers.0.self_attn.q_proj.weight",
                                 "thinker.audio_tower.layers.0.self_attn.k_proj.weight",
                                 "thinker.audio_tower.layers.0.self_attn.v_proj.weight",
                                 "thinker.audio_tower.layers.0.self_attn.out_proj.weight",
                                 "thinker.audio_tower.layers.0.self_attn_layer_norm.weight",
                                 "thinker.audio_tower.layers.0.fc1.weight",
                                 "thinker.audio_tower.layers.0.fc2.weight",
                                 "thinker.audio_tower.layers.0.final_layer_norm.weight",
                                 "thinker.model.layers.0.input_layernorm.weight",
                                 "thinker.model.layers.0.self_attn.k_proj.weight",
                                 "thinker.model.layers.0.self_attn.v_proj.weight",
                                 "thinker.model.layers.0.self_attn.o_proj.weight",
                                 "thinker.model.layers.0.self_attn.q_norm.weight",
                                 "thinker.model.layers.0.self_attn.k_norm.weight",
                                 "thinker.model.layers.0.post_attention_layernorm.weight",
                                 "thinker.model.layers.0.mlp.gate_proj.weight",
                                 "thinker.model.layers.0.mlp.up_proj.weight",
                                 "thinker.model.layers.0.mlp.down_proj.weight"}) {
            add_tensor(name);
        }
    }

    std::ostringstream header_json;
    header_json << '{';
    std::uint64_t offset = 0;
    std::uint64_t value_count = 0;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto &tensor = tensors[i];
        std::uint64_t elements = 1;
        header_json << (i == 0 ? "" : ",") << '"' << tensor.name << R"(":{"dtype":"F32","shape":[)";
        for (std::size_t dim = 0; dim < tensor.shape.size(); ++dim) {
            elements *= tensor.shape[dim];
            header_json << (dim == 0 ? "" : ",") << tensor.shape[dim];
        }
        header_json << R"(],"data_offsets":[)" << offset << ',' << offset + elements * sizeof(float) << "]}";
        offset += elements * sizeof(float);
        value_count += elements;
    }
    header_json << '}';
    const auto header = header_json.str();
    std::ofstream output(root / "model.safetensors", std::ios::binary);
    if (!output) {
        throw std::runtime_error("Could not create Safetensors fixture");
    }
    write_u64(output, header.size());
    output.write(header.data(), static_cast<std::streamsize>(header.size()));
    std::vector<float> values(static_cast<std::size_t>(value_count));
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(static_cast<int>(i % 31) - 15) / 31.0f;
    }
    output.write(reinterpret_cast<const char *>(values.data()),
                 static_cast<std::streamsize>(values.size() * sizeof(float)));
    if (!output) {
        throw std::runtime_error("Could not write Safetensors fixture data");
    }
    return root;
}

void verify_gguf(const std::filesystem::path &path, std::uint32_t expected_file_type, ggml_type expected_matrix_type,
                 ggml_type expected_conv_type) {
    gguf_init_params params{};
    params.no_alloc = true;
    ggml_context *tensors = nullptr;
    params.ctx = &tensors;
    gguf_context *context = gguf_init_from_file(path.string().c_str(), params);
    require(context != nullptr, "converter output is not a readable GGUF");

    const auto file_type_key = gguf_find_key(context, "general.file_type");
    require(file_type_key >= 0, "GGUF output is missing general.file_type");
    require(gguf_get_val_u32(context, file_type_key) == expected_file_type,
            "GGUF file type metadata does not match the requested output");

    const auto matrix_id = gguf_find_tensor(context, "blk.0.attn_q.weight");
    require(matrix_id >= 0, "GGUF output is missing the mapped text tensor");
    require(gguf_get_tensor_type(context, matrix_id) == expected_matrix_type, "mapped text tensor type is incorrect");

    const auto conv_id = gguf_find_tensor(context, "audio.encoder.conv1.weight");
    require(conv_id >= 0, "GGUF output is missing the mapped convolution tensor");
    require(gguf_get_tensor_type(context, conv_id) == expected_conv_type,
            "mapped convolution tensor type is incorrect");
    const auto *shape = gguf_get_tensor_ne(context, conv_id);
    require(shape[0] == 32 && shape[1] == 2 && shape[2] == 3 && shape[3] == 2,
            "convolution tensor shape was not reversed correctly for GGML");
    const auto bias_id = gguf_find_tensor(context, "audio.encoder.blk.0.attn_k.bias");
    require(bias_id >= 0 && gguf_get_tensor_type(context, bias_id) == GGML_TYPE_F32,
            "one-dimensional tensors must remain F32");

    gguf_free(context);
    if (tensors) {
        ggml_free(tensors);
    }
}

void test_forced_aligner_mapping(const std::filesystem::path &model, const std::filesystem::path &root) {
    const auto output = root / "forced-aligner.gguf";
    qwen3_asr::ConverterOptions options;
    options.strict_missing_tensors = false;
    const auto result = qwen3_asr::convert_safetensors_to_gguf(model, output, options);
    require(result.converted_tensor_count == 7, "forced-aligner tensors were not all converted");

    gguf_init_params params{};
    params.no_alloc = true;
    ggml_context *tensors = nullptr;
    params.ctx = &tensors;
    gguf_context *context = gguf_init_from_file(output.string().c_str(), params);
    require(context != nullptr, "forced-aligner output is not a readable GGUF");

    const auto weight_id = gguf_find_tensor(context, "classify_head.weight");
    const auto bias_id = gguf_find_tensor(context, "classify_head.bias");
    require(weight_id >= 0 && bias_id >= 0, "classifier tensors were not mapped");
    const auto *weight_shape = gguf_get_tensor_ne(context, weight_id);
    const auto *bias_shape = gguf_get_tensor_ne(context, bias_id);
    require(weight_shape[0] == 2 && weight_shape[1] == 5, "classifier weight dimensions are incorrect");
    require(bias_shape[0] == 5, "classifier bias dimension is incorrect");
    const auto classify_key = gguf_find_key(context, "qwen3-asr.classify_num");
    const auto timestamp_key = gguf_find_key(context, "qwen3-asr.timestamp_token_id");
    require(classify_key >= 0 && gguf_get_val_u32(context, classify_key) == 5,
            "classifier count metadata is incorrect");
    require(timestamp_key >= 0 && gguf_get_val_u32(context, timestamp_key) == 9,
            "timestamp token metadata is incorrect");

    gguf_free(context);
    if (tensors) {
        ggml_free(tensors);
    }
}

void test_forced_aligner_lm_head(const std::filesystem::path &model, const std::filesystem::path &root) {
    const auto output = root / "forced-aligner-lm-head.gguf";
    const auto result = qwen3_asr::convert_safetensors_to_gguf(model, output);
    require(result.converted_tensor_count > 0, "strict forced-aligner conversion produced no tensors");

    gguf_init_params params{};
    params.no_alloc = true;
    ggml_context *tensors = nullptr;
    params.ctx = &tensors;
    gguf_context *context = gguf_init_from_file(output.string().c_str(), params);
    require(context != nullptr, "strict forced-aligner output is not a readable GGUF");
    const auto output_id = gguf_find_tensor(context, "output.weight");
    require(output_id >= 0, "forced-aligner lm_head was not mapped to output.weight");
    require(gguf_find_tensor(context, "classify_head.weight") < 0,
            "converter should not require an optional classify_head tensor");

    gguf_free(context);
    if (tensors) {
        ggml_free(tensors);
    }
}

void test_output_profiles(const std::filesystem::path &model, const std::filesystem::path &root) {
    struct Profile {
        qwen3_asr::ConverterOutputType output_type;
        const char *suffix;
        std::uint32_t file_type;
        ggml_type matrix_type;
        ggml_type conv_type;
    };
    const Profile profiles[] = {
        {qwen3_asr::ConverterOutputType::F32, "f32", 0, GGML_TYPE_F32, GGML_TYPE_F32},
        {qwen3_asr::ConverterOutputType::F16, "f16", 1, GGML_TYPE_F16, GGML_TYPE_F16},
        {qwen3_asr::ConverterOutputType::Q8_0, "q8_0", 7, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0},
        {qwen3_asr::ConverterOutputType::Q4_1, "q4_1", 3, GGML_TYPE_Q4_1, GGML_TYPE_Q4_1},
    };

    for (const auto &profile : profiles) {
        const auto output = root / (std::string(profile.suffix) + ".gguf");
        qwen3_asr::ConverterOptions options;
        options.output_type = profile.output_type;
        options.strict_missing_tensors = false;
        const auto result = qwen3_asr::convert_safetensors_to_gguf(model, output, options);
        require(result.converted_tensor_count == 4, "not all synthetic tensors were converted");
        verify_gguf(output, profile.file_type, profile.matrix_type, profile.conv_type);
    }
}

void test_required_tensor_validation(const std::filesystem::path &model, const std::filesystem::path &root) {
    const auto output = root / "incomplete.gguf";
    bool rejected = false;
    try {
        (void)qwen3_asr::convert_safetensors_to_gguf(model, output);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    require(rejected, "strict conversion must reject an incomplete model");
    require(!std::filesystem::exists(output), "strict failure must not publish a partial GGUF");
}

void test_output_protection(const std::filesystem::path &model, const std::filesystem::path &root) {
    const auto output = root / "existing.gguf";
    constexpr char sentinel[] = "preserve existing file";
    write_text(output, sentinel);

    qwen3_asr::ConverterOptions options;
    options.strict_missing_tensors = false;
    bool rejected = false;
    try {
        (void)qwen3_asr::convert_safetensors_to_gguf(model, output, options);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    require(rejected, "existing output must be protected unless overwrite is explicit");
    std::ifstream input(output, std::ios::binary);
    std::string contents((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    require(contents == sentinel, "rejected conversion modified the existing output");
    input.close();

    options.output_type = qwen3_asr::ConverterOutputType::Q8_0;
    options.overwrite = true;
    const auto result = qwen3_asr::convert_safetensors_to_gguf(model, output, options);
    require(result.converted_tensor_count == 4, "overwrite conversion did not convert all tensors");
    verify_gguf(output, 7, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
}

} // namespace

int main() {
    try {
        TemporaryDirectory directory;
        const auto model = make_model(directory.path() / "model");
        test_output_profiles(model, directory.path());
        test_required_tensor_validation(model, directory.path());
        test_output_protection(model, directory.path());
        const auto forced_model = make_model(directory.path() / "forced-model", true);
        test_forced_aligner_mapping(forced_model, directory.path());
        const auto forced_lm_model = make_model(directory.path() / "forced-lm-model", true, false, true);
        test_forced_aligner_lm_head(forced_lm_model, directory.path());
    } catch (const std::exception &error) {
        std::cerr << "Converter test failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "Converter tests passed\n";
    return 0;
}
