#include <qwen3_asr/converter.h>

#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char **argv) {
    if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        std::cout << "Usage: qwen3_asr_convert --input <model-dir> --output <file.gguf> "
                     "[--type f32|f16|q8_0|q4_1] [--overwrite] [--allow-missing]\n";
        return 0;
    }
    if (argc < 3) {
        std::cerr << "Usage: qwen3_asr_convert --input <model-dir> --output <file.gguf> "
                     "[--type f32|f16|q8_0|q4_1] [--overwrite]\n";
        return 2;
    }
    std::filesystem::path input, output;
    qwen3_asr::ConverterOptions options;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--input" || a == "-i") && i + 1 < argc)
            input = argv[++i];
        else if ((a == "--output" || a == "-o") && i + 1 < argc)
            output = argv[++i];
        else if ((a == "--type" || a == "-t") && i + 1 < argc) {
            std::string t = argv[++i];
            if (t == "f32")
                options.output_type = qwen3_asr::ConverterOutputType::F32;
            else if (t == "f16")
                options.output_type = qwen3_asr::ConverterOutputType::F16;
            else if (t == "q8_0")
                options.output_type = qwen3_asr::ConverterOutputType::Q8_0;
            else if (t == "q4_1")
                options.output_type = qwen3_asr::ConverterOutputType::Q4_1;
            else {
                std::cerr << "Unsupported output type: " << t << "\n";
                return 2;
            }
        } else if (a == "--allow-missing")
            options.strict_missing_tensors = false;
        else if (a == "--overwrite")
            options.overwrite = true;
        else {
            std::cerr << "Unknown argument: " << a << "\n";
            return 2;
        }
    }
    if (input.empty() || output.empty()) {
        std::cerr << "Both --input and --output are required\n";
        return 2;
    }
    try {
        auto r = qwen3_asr::convert_safetensors_to_gguf(input, output, options);
        std::cout << "Converted " << r.converted_tensor_count << " tensors to " << output << "\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "Conversion failed: " << e.what() << "\n";
        return 1;
    }
}
