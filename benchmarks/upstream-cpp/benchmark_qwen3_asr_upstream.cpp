#include "qwen3_asr.h"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdlib>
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

struct Arguments {
    std::filesystem::path model;
    std::filesystem::path corpus;
    std::filesystem::path output;
    std::string language;
    std::string language_config;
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

std::string json_escape(const std::string& value) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string escaped;
    for (const unsigned char character : value) {
        switch (character) {
            case '"': escaped += "\\\""; break;
            case '\\': escaped += "\\\\"; break;
            case '\b': escaped += "\\b"; break;
            case '\f': escaped += "\\f"; break;
            case '\n': escaped += "\\n"; break;
            case '\r': escaped += "\\r"; break;
            case '\t': escaped += "\\t"; break;
            default:
                if (character < 0x20) {
                    escaped += "\\u00";
                    escaped += hex[(character >> 4) & 0x0f];
                    escaped += hex[character & 0x0f];
                } else {
                    escaped += static_cast<char>(character);
                }
        }
    }
    return escaped;
}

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

std::filesystem::path path_from_utf8(const std::string& value) {
    std::u8string encoded;
    encoded.reserve(value.size());
    for (const unsigned char character : value) {
        encoded.push_back(static_cast<char8_t>(character));
    }
    return std::filesystem::path(encoded);
}

std::string path_to_utf8(const std::filesystem::path& path) {
    const auto value = path.u8string();
    return std::string(reinterpret_cast<const char*>(value.data()), value.size());
}

Arguments parse_arguments(int argc, char** argv) {
    Arguments arguments;
    for (int index = 1; index < argc; ++index) {
        const std::string option = argv[index];
        if (option == "--help") {
            std::cout << "Usage: benchmark_qwen3_asr_upstream --model PATH --corpus DIR "
                "--output JSONL --language-config CODE --language NAME "
                "[--threads N] [--limit N] [--warmups N]\n";
            std::exit(0);
        }
        if (index + 1 >= argc) {
            throw std::invalid_argument("missing value for " + option);
        }
        const std::string value = argv[++index];
        if (option == "--model") {
            arguments.model = path_from_utf8(value);
        } else if (option == "--corpus") {
            arguments.corpus = path_from_utf8(value);
        } else if (option == "--output") {
            arguments.output = path_from_utf8(value);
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
        } else if (option == "--limit" || option == "--warmups") {
            if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
                throw std::invalid_argument(option + " must be a non-negative integer");
            }
            std::size_t parsed = 0;
            const auto number = std::stoull(value, &parsed);
            if (parsed != value.size() ||
                number > std::numeric_limits<std::size_t>::max() ||
                (option == "--limit" && number == 0)) {
                throw std::invalid_argument("invalid value for " + option);
            }
            if (option == "--limit") {
                arguments.limit = static_cast<std::size_t>(number);
            } else {
                arguments.warmups = static_cast<std::size_t>(number);
            }
        } else {
            throw std::invalid_argument("unknown option: " + option);
        }
    }
    if (arguments.model.empty() || arguments.corpus.empty() || arguments.output.empty()) {
        throw std::invalid_argument("--model, --corpus, and --output are required");
    }
    if (arguments.language.empty() || arguments.language_config.empty()) {
        throw std::invalid_argument("--language and --language-config must be non-empty");
    }
    return arguments;
}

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
    std::map<std::string, bool> seen_ids;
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
        if (get("sentence_id").empty() || !seen_ids.emplace(get("sentence_id"), true).second) {
            throw std::runtime_error("manifest contains a missing or duplicate sentence ID");
        }
        const auto relative_audio = path_from_utf8(get("audio"));
        if (relative_audio.is_absolute()) {
            throw std::runtime_error("manifest audio path must be relative to the corpus");
        }
        const auto audio = std::filesystem::weakly_canonical(corpus / relative_audio);
        const auto relative_to_root = audio.lexically_relative(root);
        if (relative_to_root.empty() || *relative_to_root.begin() == "..") {
            throw std::runtime_error("manifest audio path escapes the corpus directory");
        }
        if (!std::filesystem::is_regular_file(audio)) {
            throw std::runtime_error("manifest audio file does not exist: " + path_to_utf8(audio));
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

std::string extract_transcript(const std::string& text) {
    constexpr const char* prefix = "language ";
    constexpr std::size_t prefix_size = 9;
    if (text.compare(0, prefix_size, prefix) != 0 || text.size() <= prefix_size) {
        return text;
    }
    std::size_t position = prefix_size;
    const auto is_upper_ascii = [](unsigned char character) {
        return character >= 'A' && character <= 'Z';
    };
    const auto is_lower_ascii = [](unsigned char character) {
        return character >= 'a' && character <= 'z';
    };
    if (!is_upper_ascii(static_cast<unsigned char>(text[position]))) {
        return text;
    }
    ++position;
    while (position < text.size() && is_lower_ascii(static_cast<unsigned char>(text[position]))) {
        ++position;
    }
    while (position < text.size() &&
        static_cast<unsigned char>(text[position]) < 0x80 &&
        std::isspace(static_cast<unsigned char>(text[position]))) {
        ++position;
    }
    std::string transcript = text.substr(position);
    constexpr const char* asr_text = "<asr_text>";
    if (transcript.compare(0, sizeof("<asr_text>") - 1, asr_text) == 0) {
        transcript.erase(0, sizeof("<asr_text>") - 1);
    }
    return transcript;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Arguments arguments = parse_arguments(argc, argv);
        if (!std::filesystem::is_regular_file(arguments.model)) {
            throw std::runtime_error("model file does not exist: " + path_to_utf8(arguments.model));
        }
        if (std::filesystem::exists(arguments.output)) {
            throw std::runtime_error("output already exists: " + path_to_utf8(arguments.output));
        }
        if (!std::filesystem::is_directory(arguments.output.parent_path())) {
            throw std::runtime_error("output directory does not exist");
        }

        auto samples = read_manifest(arguments.corpus, arguments.language_config);
        if (arguments.limit != 0 && samples.size() > arguments.limit) {
            samples.resize(arguments.limit);
        }

        qwen3_asr::Qwen3ASR recognizer;
        const auto model_load_start = std::chrono::steady_clock::now();
        if (!recognizer.load_model(path_to_utf8(arguments.model))) {
            throw std::runtime_error("could not load upstream model: " + recognizer.get_error());
        }
        const double model_load_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - model_load_start).count();

        qwen3_asr::transcribe_params parameters;
        parameters.language = arguments.language;
        parameters.n_threads = arguments.threads;
        parameters.print_progress = false;
        parameters.print_timing = false;

        double warmup_ms = 0.0;
        for (std::size_t index = 0; index < arguments.warmups; ++index) {
            std::vector<float> audio;
            int sample_rate = 0;
            const auto start = std::chrono::steady_clock::now();
            if (!qwen3_asr::load_audio_file(path_to_utf8(samples.front().audio), audio, sample_rate)) {
                throw std::runtime_error("could not load warm-up audio");
            }
            if (sample_rate != 16000 || audio.empty()) {
                throw std::runtime_error("warm-up audio must be non-empty mono 16 kHz WAV");
            }
            if (audio.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                throw std::runtime_error("warm-up audio exceeds upstream API limits");
            }
            const auto result = recognizer.transcribe(
                audio.data(), static_cast<int>(audio.size()), parameters);
            if (!result.success) {
                throw std::runtime_error("upstream warm-up inference failed: " + result.error_msg);
            }
            warmup_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
        }

        std::ofstream output(arguments.output, std::ios::binary | std::ios::out);
        if (!output) {
            throw std::runtime_error("could not create output: " + path_to_utf8(arguments.output));
        }
        output.imbue(std::locale::classic());
        output << std::setprecision(17);
        std::size_t failures = 0;
        for (const auto& sample : samples) {
            try {
                std::vector<float> audio;
                int sample_rate = 0;
                const auto start = std::chrono::steady_clock::now();
                const auto audio_load_start = std::chrono::steady_clock::now();
                if (!qwen3_asr::load_audio_file(path_to_utf8(sample.audio), audio, sample_rate)) {
                    throw std::runtime_error("could not load WAV audio");
                }
                const double audio_load_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - audio_load_start).count();
                if (sample_rate != 16000 || audio.empty()) {
                    throw std::runtime_error("audio must be non-empty mono 16 kHz WAV");
                }
                if (audio.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                    throw std::runtime_error("audio sample count exceeds upstream API limits");
                }
                const auto result = recognizer.transcribe(
                    audio.data(), static_cast<int>(audio.size()), parameters);
                const double elapsed_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start).count();
                if (!result.success) {
                    throw std::runtime_error(result.error_msg);
                }
                const double audio_seconds = static_cast<double>(audio.size()) / 16000.0;
                const auto stage_total_ms = result.t_mel_ms + result.t_encode_ms +
                    result.t_decode_ms;
                const auto other_inference_ms = std::max<std::int64_t>(
                    0, result.t_total_ms - stage_total_ms);
                output << "{\"status\":\"ok\",\"engine\":\"qwen3-asr-cpp-upstream\""
                    << ",\"reference_revision\":\"" << QWEN3_ASR_CPP_COMMIT
                    << "\",\"ggml_revision\":\"" << QWEN3_ASR_CPP_GGML_COMMIT
                    << "\",\"backend\":\"" << QWEN3_ASR_CPP_BACKEND
                    << "\",\"model\":\"" << json_escape(path_to_utf8(arguments.model.filename()))
                    << "\",\"language_config\":\"" << json_escape(sample.language_config)
                    << "\",\"language\":\"" << json_escape(sample.language)
                    << "\",\"prompt_language\":\"" << json_escape(arguments.language)
                    << "\",\"sentence_id\":\"" << json_escape(sample.sentence_id)
                    << "\",\"reference\":\"" << json_escape(sample.reference)
                    << "\",\"hypothesis\":\"" << json_escape(extract_transcript(result.text))
                    << "\",\"elapsed_ms\":" << elapsed_ms
                    << ",\"audio_seconds\":" << audio_seconds
                    << ",\"rtf\":" << elapsed_ms / (audio_seconds * 1000.0)
                    << ",\"audio_load_ms\":" << audio_load_ms
                    << ",\"mel_ms\":" << result.t_mel_ms
                    << ",\"audio_encode_ms\":" << result.t_encode_ms
                    << ",\"text_decode_ms\":" << result.t_decode_ms
                    << ",\"other_inference_ms\":" << other_inference_ms
                    << ",\"inference_ms\":" << result.t_total_ms
                    << ",\"tokens_generated\":" << result.tokens.size()
                    << ",\"model_load_ms\":" << model_load_ms
                    << ",\"warmup_ms\":" << warmup_ms
                    << ",\"warmups\":" << arguments.warmups
                    << ",\"threads\":" << arguments.threads
                    << "}\n";
                if (!output) {
                    throw std::runtime_error("failed while writing benchmark output");
                }
            } catch (const std::exception& error) {
                ++failures;
                output << "{\"status\":\"error\",\"engine\":\"qwen3-asr-cpp-upstream\""
                    << ",\"reference_revision\":\"" << QWEN3_ASR_CPP_COMMIT
                    << "\",\"ggml_revision\":\"" << QWEN3_ASR_CPP_GGML_COMMIT
                    << "\",\"sentence_id\":\"" << json_escape(sample.sentence_id)
                    << "\",\"reference\":\"" << json_escape(sample.reference)
                    << "\",\"hypothesis\":\"\",\"error\":\""
                    << json_escape(error.what()) << "\"}\n";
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
        std::cerr << "benchmark_qwen3_asr_upstream: " << error.what() << '\n';
        return 2;
    }
}
