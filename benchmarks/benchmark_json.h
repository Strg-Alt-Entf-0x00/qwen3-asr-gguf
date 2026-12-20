#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace qwen3_asr::benchmark {

inline std::string json_escape(std::string_view value, bool* utf8_valid = nullptr) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string escaped;
    bool valid = true;

    for (std::size_t index = 0; index < value.size();) {
        const auto first = static_cast<unsigned char>(value[index]);
        if (first < 0x80) {
            switch (first) {
                case '"': escaped += "\\\""; break;
                case '\\': escaped += "\\\\"; break;
                case '\b': escaped += "\\b"; break;
                case '\f': escaped += "\\f"; break;
                case '\n': escaped += "\\n"; break;
                case '\r': escaped += "\\r"; break;
                case '\t': escaped += "\\t"; break;
                default:
                    if (first < 0x20) {
                        escaped += "\\u00";
                        escaped += hex[(first >> 4) & 0x0f];
                        escaped += hex[first & 0x0f];
                    } else {
                        escaped += static_cast<char>(first);
                    }
            }
            ++index;
            continue;
        }

        std::size_t sequence_length = 0;
        unsigned char second_min = 0x80;
        unsigned char second_max = 0xbf;
        if (first >= 0xc2 && first <= 0xdf) {
            sequence_length = 2;
        } else if (first >= 0xe0 && first <= 0xef) {
            sequence_length = 3;
            if (first == 0xe0) {
                second_min = 0xa0;
            } else if (first == 0xed) {
                second_max = 0x9f;
            }
        } else if (first >= 0xf0 && first <= 0xf4) {
            sequence_length = 4;
            if (first == 0xf0) {
                second_min = 0x90;
            } else if (first == 0xf4) {
                second_max = 0x8f;
            }
        }

        std::size_t valid_prefix_length = 1;
        bool sequence_valid = sequence_length != 0;
        for (std::size_t offset = 1; sequence_valid && offset < sequence_length; ++offset) {
            if (index + offset >= value.size()) {
                sequence_valid = false;
                break;
            }
            const auto continuation = static_cast<unsigned char>(value[index + offset]);
            const auto minimum = offset == 1 ? second_min : static_cast<unsigned char>(0x80);
            const auto maximum = offset == 1 ? second_max : static_cast<unsigned char>(0xbf);
            if (continuation < minimum || continuation > maximum) {
                sequence_valid = false;
                break;
            }
            ++valid_prefix_length;
        }

        if (sequence_valid) {
            escaped.append(value.data() + index, sequence_length);
            index += sequence_length;
        } else {
            escaped += "\\ufffd";
            valid = false;
            index += valid_prefix_length;
        }
    }

    if (utf8_valid != nullptr) {
        *utf8_valid = valid;
    }
    return escaped;
}

}
