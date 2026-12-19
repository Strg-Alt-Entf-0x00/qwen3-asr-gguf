#include "mel_spectrogram.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <thread>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace {

// ============================================================================
// High-Precision Fast Mixed-Radix FFT for N = 400 (16 x 5 x 5)
// Zero heap allocations per frame, double-precision twiddles matching PyTorch STFT
// ============================================================================

struct FastFft400Tables {
    double hann_window[QWEN_N_FFT];
    // Twiddles for 5x5 -> 25
    double w25_re[5][5];
    double w25_im[5][5];
    // Twiddles for 16x25 -> 400
    double w400_re[16][25];
    double w400_im[16][25];
    // Radix-5 constants
    double c5_1;
    double c5_2;
    double s5_1;
    double s5_2;
    // Radix-16 stage twiddles (W_16^k for k=0..7)
    double w16_re[8];
    double w16_im[8];

    FastFft400Tables() {
        for (int i = 0; i < QWEN_N_FFT; ++i) {
            hann_window[i] = 0.5 * (1.0 - std::cos((2.0 * M_PI * i) / QWEN_N_FFT));
        }

        const double two_pi_5 = 2.0 * M_PI / 5.0;
        c5_1 = std::cos(two_pi_5);
        s5_1 = std::sin(two_pi_5);
        c5_2 = std::cos(2.0 * two_pi_5);
        s5_2 = std::sin(2.0 * two_pi_5);

        for (int a = 0; a < 5; ++a) {
            for (int b = 0; b < 5; ++b) {
                const double angle = -2.0 * M_PI * (a * b) / 25.0;
                w25_re[a][b] = std::cos(angle);
                w25_im[a][b] = std::sin(angle);
            }
        }

        for (int r = 0; r < 16; ++r) {
            for (int k = 0; k < 25; ++k) {
                const double angle = -2.0 * M_PI * (r * k) / 400.0;
                w400_re[r][k] = std::cos(angle);
                w400_im[r][k] = std::sin(angle);
            }
        }

        for (int k = 0; k < 8; ++k) {
            const double angle = -2.0 * M_PI * k / 16.0;
            w16_re[k] = std::cos(angle);
            w16_im[k] = std::sin(angle);
        }
    }
};

const FastFft400Tables & get_fft400_tables() {
    static const FastFft400Tables tables;
    return tables;
}

inline void fft5(const double in_re[5], const double in_im[5],
                 double out_re[5], double out_im[5],
                 const FastFft400Tables & tbl) {
    const double t1_re = in_re[1] + in_re[4];
    const double t1_im = in_im[1] + in_im[4];
    const double t2_re = in_re[2] + in_re[3];
    const double t2_im = in_im[2] + in_im[3];
    const double t3_re = in_re[1] - in_re[4];
    const double t3_im = in_im[1] - in_im[4];
    const double t4_re = in_re[2] - in_re[3];
    const double t4_im = in_im[2] - in_im[3];

    out_re[0] = in_re[0] + t1_re + t2_re;
    out_im[0] = in_im[0] + t1_im + t2_im;

    const double m1_re = in_re[0] + tbl.c5_1 * t1_re + tbl.c5_2 * t2_re;
    const double m1_im = in_im[0] + tbl.c5_1 * t1_im + tbl.c5_2 * t2_im;
    const double m2_re = in_re[0] + tbl.c5_2 * t1_re + tbl.c5_1 * t2_re;
    const double m2_im = in_im[0] + tbl.c5_2 * t1_im + tbl.c5_1 * t2_im;

    const double s1_re = tbl.s5_1 * t3_re + tbl.s5_2 * t4_re;
    const double s1_im = tbl.s5_1 * t3_im + tbl.s5_2 * t4_im;
    const double s2_re = tbl.s5_2 * t3_re - tbl.s5_1 * t4_re;
    const double s2_im = tbl.s5_2 * t3_im - tbl.s5_1 * t4_im;

    // For forward DFT e^{-i 2pi k n / 5}: (m - i*s) = (m_re + s_im, m_im - s_re)
    out_re[1] = m1_re + s1_im;
    out_im[1] = m1_im - s1_re;
    out_re[4] = m1_re - s1_im;
    out_im[4] = m1_im + s1_re;

    out_re[2] = m2_re + s2_im;
    out_im[2] = m2_im - s2_re;
    out_re[3] = m2_re - s2_im;
    out_im[3] = m2_im + s2_re;
}

inline void fft25_real_strided16(const double * x, int r,
                                 double out_re[25], double out_im[25],
                                 const FastFft400Tables & tbl) {
    // 25-point DFT of y[m] = x[16 * m + r], decomposed as m = 5 * m1 + m0 (m0,m1 in 0..4)
    double mid_re[5][5];
    double mid_im[5][5];

    for (int m0 = 0; m0 < 5; ++m0) {
        double in_re[5];
        double in_im[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        for (int m1 = 0; m1 < 5; ++m1) {
            in_re[m1] = x[16 * (5 * m1 + m0) + r];
        }
        double y_re[5], y_im[5];
        fft5(in_re, in_im, y_re, y_im, tbl);
        for (int k0 = 0; k0 < 5; ++k0) {
            const double wr = tbl.w25_re[m0][k0];
            const double wi = tbl.w25_im[m0][k0];
            mid_re[k0][m0] = y_re[k0] * wr - y_im[k0] * wi;
            mid_im[k0][m0] = y_re[k0] * wi + y_im[k0] * wr;
        }
    }

    for (int k0 = 0; k0 < 5; ++k0) {
        double y_re[5], y_im[5];
        fft5(mid_re[k0], mid_im[k0], y_re, y_im, tbl);
        for (int k1 = 0; k1 < 5; ++k1) {
            const int idx = k0 + 5 * k1;
            out_re[idx] = y_re[k1];
            out_im[idx] = y_im[k1];
        }
    }
}

inline void fft16_inplace(double re[16], double im[16], const FastFft400Tables & tbl) {
    // Bit-reversal permutation for N = 16
    static constexpr int bitrev[16] = {0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};
    double tr[16], ti[16];
    for (int i = 0; i < 16; ++i) {
        tr[i] = re[bitrev[i]];
        ti[i] = im[bitrev[i]];
    }

    // Stage 1: len = 2
    for (int i = 0; i < 16; i += 2) {
        const double ar = tr[i], ai = ti[i];
        const double br = tr[i + 1], bi = ti[i + 1];
        tr[i] = ar + br;
        ti[i] = ai + bi;
        tr[i + 1] = ar - br;
        ti[i + 1] = ai - bi;
    }

    // Stage 2: len = 4 (twiddles: 1, -i)
    for (int i = 0; i < 16; i += 4) {
        {
            const double ar = tr[i], ai = ti[i];
            const double br = tr[i + 2], bi = ti[i + 2];
            tr[i] = ar + br;
            ti[i] = ai + bi;
            tr[i + 2] = ar - br;
            ti[i + 2] = ai - bi;
        }
        {
            const double ar = tr[i + 1], ai = ti[i + 1];
            const double br = ti[i + 3];
            const double bi = -tr[i + 3];
            tr[i + 1] = ar + br;
            ti[i + 1] = ai + bi;
            tr[i + 3] = ar - br;
            ti[i + 3] = ai - bi;
        }
    }

    // Stage 3: len = 8 (twiddles: w16[0, 2, 4, 6])
    for (int i = 0; i < 16; i += 8) {
        for (int j = 0; j < 4; ++j) {
            const double wr = tbl.w16_re[j * 2];
            const double wi = tbl.w16_im[j * 2];
            const double ar = tr[i + j], ai = ti[i + j];
            const double br = tr[i + j + 4] * wr - ti[i + j + 4] * wi;
            const double bi = tr[i + j + 4] * wi + ti[i + j + 4] * wr;
            tr[i + j] = ar + br;
            ti[i + j] = ai + bi;
            tr[i + j + 4] = ar - br;
            ti[i + j + 4] = ai - bi;
        }
    }

    // Stage 4: len = 16 (twiddles: w16[0..7])
    for (int j = 0; j < 8; ++j) {
        const double wr = tbl.w16_re[j];
        const double wi = tbl.w16_im[j];
        const double ar = tr[j], ai = ti[j];
        const double br = tr[j + 8] * wr - ti[j + 8] * wi;
        const double bi = tr[j + 8] * wi + ti[j + 8] * wr;
        re[j] = ar + br;
        im[j] = ai + bi;
        re[j + 8] = ar - br;
        im[j + 8] = ai - bi;
    }
}

void rfft400_power_spectrum(const double x[QWEN_N_FFT], double power[QWEN_N_FFT_BINS],
                            const FastFft400Tables & tbl) {
    // Cooley-Tukey N = 16 * 25:
    // n = 16 * m + r (r in 0..15, m in 0..24)
    // k = k2 + 25 * k1 (k2 in 0..24, k1 in 0..15)
    double stage1_re[25][16];
    double stage1_im[25][16];

    for (int r = 0; r < 16; ++r) {
        double y_re[25], y_im[25];
        fft25_real_strided16(x, r, y_re, y_im, tbl);
        for (int k2 = 0; k2 < 25; ++k2) {
            const double wr = tbl.w400_re[r][k2];
            const double wi = tbl.w400_im[r][k2];
            stage1_re[k2][r] = y_re[k2] * wr - y_im[k2] * wi;
            stage1_im[k2][r] = y_re[k2] * wi + y_im[k2] * wr;
        }
    }

    for (int k2 = 0; k2 < 25; ++k2) {
        double col_re[16], col_im[16];
        for (int r = 0; r < 16; ++r) {
            col_re[r] = stage1_re[k2][r];
            col_im[r] = stage1_im[k2][r];
        }
        fft16_inplace(col_re, col_im, tbl);
        for (int k1 = 0; k1 < 16; ++k1) {
            const int k = k2 + 25 * k1;
            if (k < QWEN_N_FFT_BINS) {
                power[k] = col_re[k1] * col_re[k1] + col_im[k1] * col_im[k1];
            }
        }
    }
}

// Exact Slaney mel conversions matching HuggingFace transformers/audio_utils.py
inline double slaney_hz_to_mel(double hz) {
    constexpr double min_log_hertz = 1000.0;
    constexpr double min_log_mel = 15.0;
    const double logstep = 27.0 / std::log(6.4);
    if (hz >= min_log_hertz) {
        return min_log_mel + std::log(hz / min_log_hertz) * logstep;
    }
    return 3.0 * hz / 200.0;
}

inline double slaney_mel_to_hz(double mel) {
    constexpr double min_log_hertz = 1000.0;
    constexpr double min_log_mel = 15.0;
    const double logstep = std::log(6.4) / 27.0;
    if (mel >= min_log_mel) {
        return min_log_hertz * std::exp(logstep * (mel - min_log_mel));
    }
    return 200.0 * mel / 3.0;
}

struct SparseFilterRow {
    int k_begin = 0;
    int k_end = 0;
};

} // namespace

// ============================================================================
// WAV Loading (16-bit PCM, mono or multi-channel averaged to mono)
// ============================================================================

bool load_wav(const std::string& path, std::vector<float>& samples, int& sample_rate) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        fprintf(stderr, "Error: Cannot open WAV file: %s\n", path.c_str());
        return false;
    }

    char riff[4] = {};
    uint32_t file_size = 0;
    char wave[4] = {};
    if (!file.read(riff, 4) || !file.read(reinterpret_cast<char*>(&file_size), 4) || !file.read(wave, 4)) {
        fprintf(stderr, "Error: Truncated WAV header: %s\n", path.c_str());
        return false;
    }
    if (strncmp(riff, "RIFF", 4) != 0 || strncmp(wave, "WAVE", 4) != 0) {
        fprintf(stderr, "Error: Not a valid WAV file (missing RIFF/WAVE header)\n");
        return false;
    }

    uint16_t audio_format = 0;
    uint16_t num_channels = 0;
    uint32_t sr = 0;
    uint16_t bits_per_sample = 0;
    bool has_fmt = false;

    while (file.good()) {
        char chunk_id[4] = {};
        uint32_t chunk_size = 0;
        if (!file.read(chunk_id, 4) || !file.read(reinterpret_cast<char*>(&chunk_size), 4)) {
            break;
        }

        if (strncmp(chunk_id, "fmt ", 4) == 0) {
            if (chunk_size < 16) {
                fprintf(stderr, "Error: Invalid fmt chunk size in WAV file\n");
                return false;
            }
            uint32_t byte_rate = 0;
            uint16_t block_align = 0;
            if (!file.read(reinterpret_cast<char*>(&audio_format), 2) ||
                !file.read(reinterpret_cast<char*>(&num_channels), 2) ||
                !file.read(reinterpret_cast<char*>(&sr), 4) ||
                !file.read(reinterpret_cast<char*>(&byte_rate), 4) ||
                !file.read(reinterpret_cast<char*>(&block_align), 2) ||
                !file.read(reinterpret_cast<char*>(&bits_per_sample), 2)) {
                fprintf(stderr, "Error: Truncated fmt chunk in WAV file\n");
                return false;
            }
            has_fmt = true;
            if (chunk_size > 16) {
                file.seekg(static_cast<std::streamoff>(chunk_size - 16), std::ios::cur);
            }
        } else if (strncmp(chunk_id, "data", 4) == 0) {
            if (!has_fmt) {
                fprintf(stderr, "Error: WAV data chunk before fmt chunk\n");
                return false;
            }
            if (audio_format != 1) {
                fprintf(stderr, "Error: Only PCM format supported (got format %d)\n", audio_format);
                return false;
            }
            if (bits_per_sample != 16) {
                fprintf(stderr, "Error: Only 16-bit samples supported (got %d bits)\n", bits_per_sample);
                return false;
            }
            if (num_channels == 0) {
                fprintf(stderr, "Error: WAV file has 0 audio channels\n");
                return false;
            }

            sample_rate = static_cast<int>(sr);
            const size_t bytes_per_frame = static_cast<size_t>(bits_per_sample / 8) * num_channels;
            const size_t num_samples = static_cast<size_t>(chunk_size) / bytes_per_frame;
            samples.resize(num_samples);

            std::vector<int16_t> raw_samples(num_samples * num_channels);
            const size_t bytes_to_read = num_samples * bytes_per_frame;
            if (bytes_to_read > 0 &&
                !file.read(reinterpret_cast<char*>(raw_samples.data()), static_cast<std::streamsize>(bytes_to_read))) {
                fprintf(stderr, "Error: Truncated WAV data chunk\n");
                return false;
            }

            for (size_t i = 0; i < num_samples; ++i) {
                if (num_channels == 1) {
                    samples[i] = static_cast<float>(raw_samples[i]) / 32768.0f;
                } else {
                    float sum = 0.0f;
                    for (uint16_t c = 0; c < num_channels; ++c) {
                        sum += static_cast<float>(raw_samples[i * num_channels + c]);
                    }
                    samples[i] = (sum / static_cast<float>(num_channels)) / 32768.0f;
                }
            }
            return true;
        } else {
            // Skip unknown chunk (pad to even byte boundary per RIFF spec)
            const uint64_t skip = static_cast<uint64_t>(chunk_size) + (chunk_size & 1u);
            file.seekg(static_cast<std::streamoff>(skip), std::ios::cur);
        }
    }

    fprintf(stderr, "Error: No data chunk found in WAV file\n");
    return false;
}

// ============================================================================
// NPY File I/O
// ============================================================================

static bool parse_npy_header(std::ifstream& file, std::vector<size_t>& shape,
                             std::string& dtype, bool& fortran_order) {
    char magic[6] = {};
    if (!file.read(magic, 6)) {
        return false;
    }
    if (magic[0] != '\x93' || strncmp(magic + 1, "NUMPY", 5) != 0) {
        return false;
    }

    uint8_t major = 0, minor = 0;
    if (!file.read(reinterpret_cast<char*>(&major), 1) || !file.read(reinterpret_cast<char*>(&minor), 1)) {
        return false;
    }

    uint32_t header_len = 0;
    if (major == 1) {
        uint16_t len16 = 0;
        if (!file.read(reinterpret_cast<char*>(&len16), 2)) {
            return false;
        }
        header_len = len16;
    } else {
        if (!file.read(reinterpret_cast<char*>(&header_len), 4)) {
            return false;
        }
    }

    std::string header(header_len, '\0');
    if (!file.read(&header[0], static_cast<std::streamsize>(header_len))) {
        return false;
    }

    size_t descr_pos = header.find("'descr':");
    if (descr_pos != std::string::npos) {
        size_t start = header.find("'", descr_pos + 8);
        size_t end = (start != std::string::npos) ? header.find("'", start + 1) : std::string::npos;
        if (start != std::string::npos && end != std::string::npos) {
            dtype = header.substr(start + 1, end - start - 1);
        }
    }

    fortran_order = header.find("'fortran_order': True") != std::string::npos;

    size_t shape_pos = header.find("'shape':");
    if (shape_pos != std::string::npos) {
        size_t start = header.find("(", shape_pos);
        size_t end = (start != std::string::npos) ? header.find(")", start) : std::string::npos;
        if (start != std::string::npos && end != std::string::npos) {
            std::string shape_str = header.substr(start + 1, end - start - 1);
            shape.clear();
            size_t pos = 0;
            while (pos < shape_str.size()) {
                size_t comma = shape_str.find(",", pos);
                if (comma == std::string::npos) comma = shape_str.size();
                std::string num_str = shape_str.substr(pos, comma - pos);
                size_t first = num_str.find_first_not_of(" \t");
                if (first != std::string::npos) {
                    size_t last = num_str.find_last_not_of(" \t,");
                    num_str = num_str.substr(first, last - first + 1);
                    if (!num_str.empty()) {
                        shape.push_back(std::stoull(num_str));
                    }
                }
                pos = comma + 1;
            }
        }
    }

    return true;
}

bool load_mel_filters_npy(const std::string& path, MelFilters& filters) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        fprintf(stderr, "Error: Cannot open mel filters file: %s\n", path.c_str());
        return false;
    }

    std::vector<size_t> shape;
    std::string dtype;
    bool fortran_order = false;

    if (!parse_npy_header(file, shape, dtype, fortran_order)) {
        fprintf(stderr, "Error: Invalid NPY header in %s\n", path.c_str());
        return false;
    }

    if (shape.size() != 2) {
        fprintf(stderr, "Error: Expected 2D array for mel filters, got %zu dimensions\n", shape.size());
        return false;
    }

    const size_t n_fft = shape[0];
    const size_t n_mel = shape[1];

    filters.n_mel = static_cast<int32_t>(n_mel);
    filters.n_fft = static_cast<int32_t>(n_fft);
    filters.data.resize(n_mel * n_fft);

    if (dtype == "<f8" || dtype == "float64") {
        std::vector<double> raw_data(n_fft * n_mel);
        if (!file.read(reinterpret_cast<char*>(raw_data.data()),
                       static_cast<std::streamsize>(raw_data.size() * sizeof(double)))) {
            return false;
        }
        for (size_t i = 0; i < n_fft; ++i) {
            for (size_t j = 0; j < n_mel; ++j) {
                filters.data[j * n_fft + i] = static_cast<float>(raw_data[i * n_mel + j]);
            }
        }
    } else if (dtype == "<f4" || dtype == "float32") {
        std::vector<float> raw_float(n_fft * n_mel);
        if (!file.read(reinterpret_cast<char*>(raw_float.data()),
                       static_cast<std::streamsize>(raw_float.size() * sizeof(float)))) {
            return false;
        }
        for (size_t i = 0; i < n_fft; ++i) {
            for (size_t j = 0; j < n_mel; ++j) {
                filters.data[j * n_fft + i] = raw_float[i * n_mel + j];
            }
        }
    } else {
        fprintf(stderr, "Error: Unsupported dtype: %s\n", dtype.c_str());
        return false;
    }

    return true;
}

// ============================================================================
// Mel Filterbank Generation (Exact Slaney Mel Scale + Slaney Normalization)
// Matches HuggingFace transformers.audio_utils.mel_filter_bank / WhisperFeatureExtractor
// ============================================================================

void generate_mel_filters(MelFilters& filters, int n_mels, int n_fft, int sample_rate) {
    if (n_mels <= 0 || n_fft <= 0 || sample_rate <= 0) {
        filters.n_mel = 0;
        filters.n_fft = 0;
        filters.data.clear();
        return;
    }

    const int n_fft_bins = 1 + n_fft / 2;
    const double f_min = 0.0;
    const double f_max = static_cast<double>(sample_rate) / 2.0;

    filters.n_mel = n_mels;
    filters.n_fft = n_fft_bins;
    filters.data.assign(static_cast<size_t>(n_mels) * static_cast<size_t>(n_fft_bins), 0.0f);

    const double mel_min = slaney_hz_to_mel(f_min);
    const double mel_max = slaney_hz_to_mel(f_max);

    std::vector<double> filter_freqs(static_cast<size_t>(n_mels + 2));
    for (int i = 0; i < n_mels + 2; ++i) {
        const double mel_pt = mel_min + (mel_max - mel_min) * static_cast<double>(i) / static_cast<double>(n_mels + 1);
        filter_freqs[static_cast<size_t>(i)] = slaney_mel_to_hz(mel_pt);
    }

    std::vector<double> fft_freqs(static_cast<size_t>(n_fft_bins));
    const double freq_step = f_max / static_cast<double>(n_fft_bins - 1);
    for (int k = 0; k < n_fft_bins; ++k) {
        fft_freqs[static_cast<size_t>(k)] = static_cast<double>(k) * freq_step;
    }

    for (int m = 0; m < n_mels; ++m) {
        const double f_left = filter_freqs[static_cast<size_t>(m)];
        const double f_center = filter_freqs[static_cast<size_t>(m + 1)];
        const double f_right = filter_freqs[static_cast<size_t>(m + 2)];
        const double denom_left = f_center - f_left;
        const double denom_right = f_right - f_center;
        const double denom_norm = f_right - f_left;
        if (denom_left <= 0.0 || denom_right <= 0.0 || denom_norm <= 0.0) {
            continue;
        }
        const double enorm = 2.0 / denom_norm;

        for (int k = 0; k < n_fft_bins; ++k) {
            const double freq = fft_freqs[static_cast<size_t>(k)];
            const double down_slope = (freq - f_left) / denom_left;
            const double up_slope = (f_right - freq) / denom_right;
            const double weight = std::max(0.0, std::min(down_slope, up_slope)) * enorm;
            filters.data[static_cast<size_t>(m) * static_cast<size_t>(n_fft_bins) + static_cast<size_t>(k)] =
                static_cast<float>(weight);
        }
    }
}

// ============================================================================
// Log Mel Spectrogram Computation (Multi-Threaded + Sparse Filter Dot)
// ============================================================================

bool log_mel_spectrogram(const float* samples, int n_samples,
                         const MelFilters& filters, MelSpectrogram& mel,
                         int n_threads) {
    constexpr int frame_size = QWEN_N_FFT;
    constexpr int frame_step = QWEN_HOP_LENGTH;
    constexpr int pad_amount = frame_size / 2;

    if (!samples || n_samples <= 0 || filters.n_mel <= 0 || filters.n_fft != QWEN_N_FFT_BINS ||
        filters.data.size() < static_cast<size_t>(filters.n_mel) * static_cast<size_t>(filters.n_fft)) {
        mel.n_mel = 0;
        mel.n_len = 0;
        mel.n_len_org = 0;
        mel.data.clear();
        return false;
    }

    const int padded_len = n_samples + 2 * pad_amount;
    const int total_frames = (padded_len - frame_size) / frame_step + 1;
    const int n_frames = total_frames - 1;  // Matches WhisperFeatureExtractor [..., :-1]
    if (n_frames <= 0) {
        mel.n_mel = filters.n_mel;
        mel.n_len = 0;
        mel.n_len_org = 0;
        mel.data.clear();
        return false;
    }

    std::vector<float> samples_padded(static_cast<size_t>(padded_len), 0.0f);
    std::copy(samples, samples + n_samples, samples_padded.begin() + pad_amount);

    // Reflective padding matching PyTorch torch.stft(..., center=True, pad_mode="reflect")
    for (int i = 0; i < pad_amount; ++i) {
        const int src_idx = pad_amount - i;
        samples_padded[static_cast<size_t>(i)] = (src_idx < n_samples) ? samples[src_idx] : 0.0f;
    }
    for (int i = 0; i < pad_amount; ++i) {
        const int src_idx = n_samples - 2 - i;
        samples_padded[static_cast<size_t>(n_samples + pad_amount + i)] =
            (src_idx >= 0) ? samples[src_idx] : 0.0f;
    }

    mel.n_mel = filters.n_mel;
    mel.n_len = n_frames;
    mel.n_len_org = n_frames;
    mel.data.resize(static_cast<size_t>(mel.n_mel) * static_cast<size_t>(n_frames));

    const int n_fft = filters.n_fft;
    const int n_mel = filters.n_mel;
    const FastFft400Tables & tbl = get_fft400_tables();

    // Precompute non-zero frequency support per mel filter row for exact, fast dot product
    std::vector<SparseFilterRow> sparse_rows(static_cast<size_t>(n_mel));
    for (int m = 0; m < n_mel; ++m) {
        const float * row = &filters.data[static_cast<size_t>(m) * static_cast<size_t>(n_fft)];
        int k_begin = n_fft;
        int k_end = 0;
        for (int k = 0; k < n_fft; ++k) {
            if (row[k] != 0.0f) {
                if (k < k_begin) k_begin = k;
                k_end = k + 1;
            }
        }
        sparse_rows[static_cast<size_t>(m)] = {k_begin, k_end};
    }

    std::vector<double> log_mel_tmp(static_cast<size_t>(n_mel) * static_cast<size_t>(n_frames));

    const int hw_threads = std::max(1, n_threads);
    const int worker_count = (n_frames >= 64) ? std::min(hw_threads, n_frames / 32) : 1;
    std::vector<double> thread_max(static_cast<size_t>(worker_count), -std::numeric_limits<double>::infinity());

    auto compute_range = [&](int tid, int frame_begin, int frame_end) {
        double windowed[QWEN_N_FFT];
        double power[QWEN_N_FFT_BINS];
        double local_max = -std::numeric_limits<double>::infinity();

        for (int f = frame_begin; f < frame_end; ++f) {
            const int offset = f * frame_step;
            const float * src = &samples_padded[static_cast<size_t>(offset)];
            for (int j = 0; j < frame_size; ++j) {
                windowed[j] = tbl.hann_window[j] * static_cast<double>(src[j]);
            }

            rfft400_power_spectrum(windowed, power, tbl);

            for (int m = 0; m < n_mel; ++m) {
                const auto & sp = sparse_rows[static_cast<size_t>(m)];
                const float * filt_row = &filters.data[static_cast<size_t>(m) * static_cast<size_t>(n_fft)];
                double sum = 0.0;
                for (int k = sp.k_begin; k < sp.k_end; ++k) {
                    sum += power[k] * static_cast<double>(filt_row[k]);
                }
                const double val = std::log10(std::max(sum, 1e-10));
                log_mel_tmp[static_cast<size_t>(m) * static_cast<size_t>(n_frames) + static_cast<size_t>(f)] = val;
                if (val > local_max) {
                    local_max = val;
                }
            }
        }
        thread_max[static_cast<size_t>(tid)] = local_max;
    };

    if (worker_count <= 1) {
        compute_range(0, 0, n_frames);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(worker_count - 1));
        for (int t = 1; t < worker_count; ++t) {
            const int begin = (n_frames * t) / worker_count;
            const int end = (n_frames * (t + 1)) / worker_count;
            workers.emplace_back(compute_range, t, begin, end);
        }
        compute_range(0, 0, n_frames / worker_count);
        for (auto & w : workers) {
            w.join();
        }
    }

    double mmax = -std::numeric_limits<double>::infinity();
    for (double v : thread_max) {
        if (v > mmax) mmax = v;
    }
    const double floor_val = mmax - 8.0;

    const size_t total_elems = static_cast<size_t>(n_mel) * static_cast<size_t>(n_frames);
    for (size_t idx = 0; idx < total_elems; ++idx) {
        double val = log_mel_tmp[idx];
        if (val < floor_val) {
            val = floor_val;
        }
        mel.data[idx] = static_cast<float>((val + 4.0) / 4.0);
    }

    return true;
}

// ============================================================================
// NPY Save/Load for Mel Spectrogram
// ============================================================================

bool save_mel_npy(const std::string& path, const MelSpectrogram& mel) {
    std::ofstream file(path, std::ios::binary);
    if (!file.is_open()) {
        fprintf(stderr, "Error: Cannot create file: %s\n", path.c_str());
        return false;
    }

    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (";
    header += std::to_string(mel.n_mel) + ", " + std::to_string(mel.n_len) + "), }";

    const int header_len = static_cast<int>(header.size());
    int padding = 64 - ((10 + header_len) % 64);
    if (padding < 1) padding += 64;
    header.resize(static_cast<size_t>(header_len + padding - 1), ' ');
    header += '\n';

    file.write("\x93NUMPY", 6);
    uint8_t version[2] = {1, 0};
    file.write(reinterpret_cast<char*>(version), 2);

    uint16_t hlen = static_cast<uint16_t>(header.size());
    file.write(reinterpret_cast<char*>(&hlen), 2);
    file.write(header.c_str(), static_cast<std::streamsize>(header.size()));
    file.write(reinterpret_cast<const char*>(mel.data.data()),
               static_cast<std::streamsize>(mel.data.size() * sizeof(float)));

    return file.good();
}

bool load_mel_npy(const std::string& path, MelSpectrogram& mel) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        fprintf(stderr, "Error: Cannot open file: %s\n", path.c_str());
        return false;
    }

    std::vector<size_t> shape;
    std::string dtype;
    bool fortran_order = false;

    if (!parse_npy_header(file, shape, dtype, fortran_order)) {
        fprintf(stderr, "Error: Invalid NPY header in %s\n", path.c_str());
        return false;
    }

    if (shape.size() != 2) {
        fprintf(stderr, "Error: Expected 2D array, got %zu dimensions\n", shape.size());
        return false;
    }

    mel.n_mel = static_cast<int32_t>(shape[0]);
    mel.n_len = static_cast<int32_t>(shape[1]);
    mel.n_len_org = mel.n_len;
    mel.data.resize(static_cast<size_t>(mel.n_mel) * static_cast<size_t>(mel.n_len));

    if (dtype == "<f4" || dtype == "float32") {
        if (!file.read(reinterpret_cast<char*>(mel.data.data()),
                       static_cast<std::streamsize>(mel.data.size() * sizeof(float)))) {
            return false;
        }
    } else if (dtype == "<f8" || dtype == "float64") {
        std::vector<double> raw_data(static_cast<size_t>(mel.n_mel) * static_cast<size_t>(mel.n_len));
        if (!file.read(reinterpret_cast<char*>(raw_data.data()),
                       static_cast<std::streamsize>(raw_data.size() * sizeof(double)))) {
            return false;
        }
        for (size_t i = 0; i < raw_data.size(); ++i) {
            mel.data[i] = static_cast<float>(raw_data[i]);
        }
    } else {
        fprintf(stderr, "Error: Unsupported dtype: %s\n", dtype.c_str());
        return false;
    }

    return true;
}

float compare_mel(const MelSpectrogram& a, const MelSpectrogram& b) {
    if (a.n_mel != b.n_mel || a.n_len != b.n_len) {
        fprintf(stderr, "Error: Mel spectrogram dimensions don't match: (%d, %d) vs (%d, %d)\n",
                a.n_mel, a.n_len, b.n_mel, b.n_len);
        return -1.0f;
    }

    float max_diff = 0.0f;
    for (size_t i = 0; i < a.data.size(); ++i) {
        const float diff = std::abs(a.data[i] - b.data[i]);
        if (diff > max_diff) {
            max_diff = diff;
        }
    }

    return max_diff;
}
