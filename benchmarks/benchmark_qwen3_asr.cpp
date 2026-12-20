#include "benchmark_audio_wav.h"
#include "benchmark_json.h"
#include "qwen3_asr.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using qwen3_asr::benchmark::json_escape;

struct Arguments {
    std::filesystem::path model;
    std::filesystem::path corpus;
    std::filesystem::path output;
    std::string language;
    std::string language_config;
    bool language_from_manifest = false;
    bool include_output_token_ids = false;
    int threads = 1;
    std::size_t limit = 0;
    std::size_t warmups = 1;
};

struct Sample {
    std::string language_config;
    std::string language;
    std::string sentence_id;
    std::filesystem::path audio;
    std::string reference;
};

std::vector<std::string> parse_tsv_record(const std::string& line) {
    std::vector<std::string> fields;
    std::string field;
    bool quoted = false;
    for (std::size_t index = 0; index < line.size(); ++index) {
        const char character = line[index];
        if (quoted) {
            if (character == '"' && index + 1 < line.size() && line[index + 1] == '"') {
                field += '"';
                ++index;
            } else if (character == '"') {
                quoted = false;
            } else {
                field += character;
            }
        } else if (character == '\t') {
            fields.push_back(std::move(field));
            field.clear();
        } else if (character == '"' && field.empty()) {
            quoted = true;
        } else {
            field += character;
        }
    }
    if (quoted) {
        throw std::runtime_error("unterminated quoted field in corpus manifest");
    }
    fields.push_back(std::move(field));
    return fields;
}

Arguments parse_arguments(int argc, char** argv) {
    Arguments arguments;
    for (int index = 1; index < argc; ++index) {
        const std::string option = argv[index];
        if (option == "--language-from-manifest") {
            arguments.language_from_manifest = true;
            continue;
        }
        if (option == "--include-output-token-ids") {
            arguments.include_output_token_ids = true;
            continue;
        }
        if (index + 1 >= argc) {
            throw std::invalid_argument("missing value for " + option);
        }
        const std::string value = argv[++index];
        if (option == "--model") {
            arguments.model = value;
        } else if (option == "--corpus") {
            arguments.corpus = value;
        } else if (option == "--output") {
            arguments.output = value;
        } else if (option == "--language") {
            arguments.language = value;
        } else if (option == "--language-config") {
            arguments.language_config = value;
        } else if (option == "--threads") {
            std::size_t parsed = 0;
            const int threads = std::stoi(value, &parsed);
            if (parsed != value.size() || threads < 1) {
                throw std::invalid_argument("--threads must be a positive integer");
            }
            arguments.threads = threads;
        } else if (option == "--limit") {
            if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
                throw std::invalid_argument("--limit must be a positive integer");
            }
            std::size_t parsed = 0;
            const auto limit = std::stoull(value, &parsed);
            if (parsed != value.size() || limit == 0 ||
                limit > std::numeric_limits<std::size_t>::max()) {
                throw std::invalid_argument("--limit must be a positive integer");
            }
            arguments.limit = static_cast<std::size_t>(limit);
        } else if (option == "--warmups") {
            if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
                throw std::invalid_argument("--warmups must be a non-negative integer");
            }
            std::size_t parsed = 0;
            const auto warmups = std::stoull(value, &parsed);
            if (parsed != value.size() ||
                warmups > std::numeric_limits<std::size_t>::max()) {
                throw std::invalid_argument("--warmups is out of range");
            }
            arguments.warmups = static_cast<std::size_t>(warmups);
        } else {
            throw std::invalid_argument("unknown option: " + option);
        }
    }
    if (arguments.model.empty() || arguments.corpus.empty() || arguments.output.empty()) {
        throw std::invalid_argument("--model, --corpus, and --output are required");
    }
    if (!arguments.language_from_manifest &&
        (arguments.language.empty() || arguments.language_config.empty())) {
        throw std::invalid_argument(
            "--language and --language-config are required unless "
            "--language-from-manifest is set");
    }
    return arguments;
}

std::filesystem::path path_from_utf8(const std::string& value);

std::vector<Sample> read_manifest(
    const std::filesystem::path& corpus,
    const std::string& selected_language) {
    std::ifstream input(corpus / "manifest.tsv", std::ios::binary);
    if (!input) {
        throw std::runtime_error("could not open corpus manifest");
    }
    std::string line;
    if (!std::getline(input, line)) {
        throw std::runtime_error("corpus manifest is empty");
    }
    if (!line.empty() && line.back() == '\r') {
        line.pop_back();
    }
    const auto header = parse_tsv_record(line);
    std::map<std::string, std::size_t> columns;
    for (std::size_t index = 0; index < header.size(); ++index) {
        columns.emplace(header[index], index);
    }
    for (const auto* required : {"language_config", "language", "sentence_id", "audio", "text"}) {
        if (columns.find(required) == columns.end()) {
            throw std::runtime_error(std::string("manifest is missing column: ") + required);
        }
    }

    const auto root = std::filesystem::weakly_canonical(corpus);
    std::vector<Sample> samples;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        const auto fields = parse_tsv_record(line);
        for (const auto& entry : columns) {
            if (entry.second >= fields.size()) {
                throw std::runtime_error("manifest row has fewer fields than its header");
            }
        }
        const auto get = [&fields, &columns](const std::string& name) -> const std::string& {
            return fields.at(columns.at(name));
        };
        if (!selected_language.empty() && get("language_config") != selected_language) {
            continue;
        }
        const std::filesystem::path relative_audio = path_from_utf8(get("audio"));
        if (relative_audio.is_absolute()) {
            throw std::runtime_error("manifest audio path must be relative to the corpus");
        }
        const auto audio = std::filesystem::weakly_canonical(corpus / relative_audio);
        const auto relative_to_root = audio.lexically_relative(root);
        if (relative_to_root.empty() || *relative_to_root.begin() == "..") {
            throw std::runtime_error("manifest audio path escapes the corpus directory");
        }
        samples.push_back({
            get("language_config"),
            get("language"),
            get("sentence_id"),
            audio,
            get("text"),
        });
    }
    if (input.bad()) {
        throw std::runtime_error("could not read complete corpus manifest");
    }
    if (samples.empty()) {
        throw std::runtime_error("corpus manifest contains no samples for the selected language");
    }
    return samples;
}

std::string path_to_utf8(const std::filesystem::path& path) {
    const auto value = path.u8string();
    return std::string(reinterpret_cast<const char*>(value.data()), value.size());
}

std::filesystem::path path_from_utf8(const std::string& value) {
    std::u8string encoded;
    encoded.reserve(value.size());
    for (const unsigned char character : value) {
        encoded.push_back(static_cast<char8_t>(character));
    }
    return std::filesystem::path(encoded);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--version") {
#if defined(_MSC_VER)
            constexpr int compiler_version = _MSC_VER;
            constexpr const char* compiler = "MSVC";
#elif defined(__clang__)
            constexpr int compiler_version = __clang_major__;
            constexpr const char* compiler = "Clang";
#elif defined(__GNUC__)
            constexpr int compiler_version = __GNUC__;
            constexpr const char* compiler = "GCC";
#else
            constexpr int compiler_version = 0;
            constexpr const char* compiler = "unknown";
#endif
            std::cout << "benchmark_qwen3_asr "
                << QWEN3_ASR_BENCHMARK_VERSION
                << "; backend=" << QWEN3_ASR_BENCHMARK_BACKEND
                << "; compiler=" << compiler << " " << compiler_version
                << "; cxx=20\n";
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--help") {
            std::cout << "Usage: benchmark_qwen3_asr --model PATH --corpus DIR "
                "--output JSONL "
                "[--language-config CODE --language NAME | --language-from-manifest] "
                "[--threads N] [--limit N] [--warmups N] "
                "[--include-output-token-ids]\n";
            return 0;
        }
        const Arguments arguments = parse_arguments(argc, argv);
        if (std::filesystem::exists(arguments.output)) {
            throw std::runtime_error("output already exists: " + arguments.output.string());
        }
        auto samples = read_manifest(arguments.corpus, arguments.language_config);
        if (arguments.limit != 0 && samples.size() > arguments.limit) {
            samples.resize(arguments.limit);
        }
        const auto model_load_start = std::chrono::steady_clock::now();
        qwen3_asr::Qwen3ASR recognizer;
        if (!recognizer.load_model(path_to_utf8(arguments.model))) {
            throw std::runtime_error("could not load ASR model: " + recognizer.get_error());
        }
        const auto model_load_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - model_load_start).count();

        qwen3_asr::transcribe_params parameters;
        parameters.language = arguments.language;
        parameters.n_threads = arguments.threads;
        parameters.print_progress = false;
        parameters.print_timing = false;

        double warmup_ms = 0.0;
        for (std::size_t index = 0; index < arguments.warmups; ++index) {
            if (arguments.language_from_manifest) {
                parameters.language = samples.front().language;
            }
            const auto warmup_start = std::chrono::steady_clock::now();
            const auto audio = qwen3_asr::benchmark::read_mono_16khz_wav(samples.front().audio);
            if (audio.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                throw std::runtime_error("warm-up audio exceeds the runtime sample limit");
            }
            const auto result = recognizer.transcribe(
                audio.data(), static_cast<int>(audio.size()), parameters);
            if (!result.success) {
                throw std::runtime_error("ASR warm-up failed: " + result.error_msg);
            }
            warmup_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - warmup_start).count();
        }

        std::ofstream output(arguments.output, std::ios::binary | std::ios::out);
        if (!output) {
            throw std::runtime_error("could not create output: " + arguments.output.string());
        }
        output.imbue(std::locale::classic());
        output << std::setprecision(17);
        std::size_t failures = 0;
        for (const auto& sample : samples) {
            const auto start = std::chrono::steady_clock::now();
            try {
                if (arguments.language_from_manifest) {
                    parameters.language = sample.language;
                }
                const auto audio_load_start = std::chrono::steady_clock::now();
                const auto audio = qwen3_asr::benchmark::read_mono_16khz_wav(sample.audio);
                const auto audio_load_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - audio_load_start).count();
                if (audio.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                    throw std::runtime_error("audio exceeds the runtime sample limit");
                }
                const auto transcription = recognizer.transcribe(
                    audio.data(), static_cast<int>(audio.size()), parameters);
                const auto elapsed = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start).count();
                if (!transcription.success) {
                    throw std::runtime_error(transcription.error_msg);
                }
                const double duration_seconds = static_cast<double>(audio.size()) / 16000.0;
                const auto stage_total_ms = transcription.t_mel_ms +
                    transcription.t_encode_ms + transcription.t_decode_ms;
                const auto other_inference_ms = std::max<std::int64_t>(
                    0, transcription.t_total_ms - stage_total_ms);
                bool hypothesis_utf8_valid = true;
                const auto hypothesis = json_escape(
                    transcription.text, &hypothesis_utf8_valid);
                output << "{\"status\":\"ok\",\"engine\":\"qwen3-asr-native\""
                    << ",\"benchmark_version\":\"" << QWEN3_ASR_BENCHMARK_VERSION
                    << "\",\"language_config\":\""
                    << json_escape(sample.language_config)
                    << "\",\"language\":\"" << json_escape(sample.language)
                    << "\",\"prompt_language\":\"" << json_escape(parameters.language)
                    << "\",\"sentence_id\":\"" << json_escape(sample.sentence_id)
                    << "\",\"reference\":\"" << json_escape(sample.reference)
                    << "\",\"hypothesis\":\"" << hypothesis
                    << "\",\"hypothesis_utf8_valid\":"
                    << (hypothesis_utf8_valid ? "true" : "false")
                    << ",\"detected_language\":\"" << json_escape(transcription.language)
                    << "\",\"elapsed_ms\":" << elapsed
                    << ",\"audio_seconds\":" << duration_seconds
                    << ",\"rtf\":" << elapsed / (duration_seconds * 1000.0)
                    << ",\"audio_load_ms\":" << audio_load_ms
                    << ",\"mel_ms\":" << transcription.t_mel_ms
                    << ",\"audio_encode_ms\":" << transcription.t_encode_ms
                    << ",\"text_decode_ms\":" << transcription.t_decode_ms
                    << ",\"other_inference_ms\":" << other_inference_ms
                    << ",\"inference_ms\":" << transcription.t_total_ms
                    << ",\"tokens_generated\":" << transcription.tokens.size();
                if (arguments.include_output_token_ids) {
                    output << ",\"output_token_ids\":[";
                    for (std::size_t index = 0; index < transcription.tokens.size(); ++index) {
                        if (index != 0) {
                            output << ',';
                        }
                        output << transcription.tokens[index];
                    }
                    output << ']';
                }
                output << ",\"model_load_ms\":" << model_load_ms
                    << ",\"warmup_ms\":" << warmup_ms
                    << ",\"warmups\":" << arguments.warmups
                    << ",\"threads\":" << arguments.threads
                    << ",\"backend\":\"" << QWEN3_ASR_BENCHMARK_BACKEND << "\""
                    << "}\n";
                if (!output) {
                    throw std::runtime_error("failed while writing benchmark output");
                }
            } catch (const std::exception& error) {
                ++failures;
                output << "{\"status\":\"error\",\"language_config\":\""
                    << json_escape(sample.language_config)
                    << "\",\"sentence_id\":\"" << json_escape(sample.sentence_id)
                    << "\",\"reference\":\"" << json_escape(sample.reference)
                    << "\",\"hypothesis\":\"\""
                    << ",\"error\":\"" << json_escape(error.what()) << "\"}\n";
                std::cerr << sample.sentence_id << ": " << error.what() << '\n';
            }
        }
        output.close();
        if (!output) {
            throw std::runtime_error("failed to finalize benchmark output");
        }
        std::cout << "Processed " << samples.size() << " samples; failures: "
            << failures << "; output: " << path_to_utf8(arguments.output) << '\n';
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "benchmark_qwen3_asr: " << error.what() << '\n';
        return 2;
    }
}
