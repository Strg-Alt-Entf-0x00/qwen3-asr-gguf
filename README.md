# Qwen3-ASR GGUF

[![Version](https://img.shields.io/badge/version-0.1.0-blue.svg)](CMakeLists.txt)
[![License](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-blue.svg)](LICENSE)
[![CI](https://github.com/Strg-Alt-Entf-0x00/qwen3-asr-gguf/actions/workflows/ci.yml/badge.svg)](https://github.com/Strg-Alt-Entf-0x00/qwen3-asr-gguf/actions/workflows/ci.yml)
[![C++ standard](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](CMakeLists.txt)

Standalone C++20 component for offline Qwen3-ASR transcription and Qwen3
ForcedAligner word timestamps. The native runtime builds against GGML commit
`1b7fc2e968acd728a254926a97e673ce375e0942` (v1.3.0).

## Contents

- [Supported models](#supported-models)
- [Build and test](#build-and-test)
- [Download models](#download-models)
- [Benchmark](#benchmark)
- [C++ API](#c-api)
- [Licensing](#licensing)

## Supported models

- Qwen3-ASR 0.6B and 1.7B
- Qwen3-ForcedAligner 0.6B
- GGUF models converted locally from the original Qwen Hugging Face checkpoints
- Windows/MSVC x64 CPU inference (the default GGML build targets AVX2 rather
  than the build host's native ISA)
- CUDA and Vulkan Windows builds, locally smoke-tested on an NVIDIA GeForce
  RTX 3060; CUDA was built for sm_86, while Vulkan enumerated NVIDIA and AMD
  adapters

This component does not run an HTTP server or decode audio files in its
library API. Applications provide normalized mono `float` PCM at 16 kHz.
Audio decoding, channel conversion, and resampling belong in the host
application.

## Build and test

Requirements: CMake 3.21 or newer and Visual Studio C++ tools on Windows.

```powershell
.\build.ps1 -Configuration Release
```

The standard CTest suite contains offline unit tests. A Japanese golden
transcript regression is available separately and requires a model, a
mono 16 kHz PCM16 WAV file, and a UTF-8 transcript file supplied by the user:

```powershell
.\build.ps1 -BuildReferenceTests `
  -ReferenceModelPath "<path-to-model.gguf>" `
  -ReferenceAudioPath "<path-to-japanese-audio.wav>" `
  -ReferenceTranscriptPath "<path-to-reference-transcript.txt>"
```

This optional test is not part of the default build or hosted CI, downloads no
data, and requires an exact Japanese transcript match.

The default is a portable CPU build with AVX2 enabled. Build profiles are
explicit and isolated:

```powershell
.\build.ps1 -Backend CPU
.\build.ps1 -Backend CPU -NativeCpu
.\build.ps1 -Backend CUDA -CudaArchitectures 86
.\build.ps1 -Backend VULKAN
.\build.ps1 -Configuration Debug -Backend CPU
```

`-NativeCpu` asks GGML to optimize for the build host's CPU. It may or may not
improve inference speed for a given workload, and the resulting build may not
run on other processors; do not use it for portable releases. Its artifacts
use a separate `CPU-native` build/package profile. Benchmark it against the
default AVX2 profile on the intended machine before choosing it; no general
performance gain is claimed.

CUDA requires a compatible CUDA Toolkit/compiler; Vulkan requires the Vulkan
SDK at build time. These profiles build one selected backend, not every backend
at once. CUDA packages include the matching cuBLAS runtime DLLs and toolkit
EULA; users still need a compatible NVIDIA driver and the Microsoft Visual C++
Redistributable. Vulkan packages require a Vulkan-capable GPU driver and the
Vulkan loader supplied by that driver, plus the Visual C++ Redistributable.
When a GPU backend is compiled in, GGML prefers its first GPU device and can
fall back to CPU. `RuntimeConfig.backend` currently accepts `cpu` only and
does not select a GPU; runtime device selection is not exposed by the public
API yet.

Use `-Install` for a local development install or `-Package` to install the
component, build and run an external CMake consumer smoke test, and create a
ZIP package. Package names include the GGML version, and install prefixes are
isolated per backend and version. The package includes the GGML runtime
libraries needed by the selected build. Build and test logs are recorded
locally. Package builds refuse to overwrite an existing install prefix or
release archive.

```powershell
.\build.ps1 -Package
```

For an RTX 30-series CUDA build, select the architecture explicitly. The
architecture is included in the build directory and package name; omit this
option to use GGML's broader default architecture set.

```powershell
.\build.ps1 -Backend CUDA -CudaArchitectures 86 -Package
.\build.ps1 -Backend VULKAN -Package
```

For a model-backed smoke test, pass converted GGUF paths. The package consumer
will load each model and run a short synthetic-audio inference. This can be
combined with either GPU profile to exercise its runtime:

```powershell
.\build.ps1 -Backend CUDA -CudaArchitectures 86 -Package `
  -ModelPath "<path-to-asr-model.gguf>" `
  -AlignerModelPath "<path-to-aligner-model.gguf>"
.\build.ps1 -Backend VULKAN -Package `
  -ModelPath "<path-to-asr-model.gguf>" `
  -AlignerModelPath "<path-to-aligner-model.gguf>"
```

For a stronger English integration test, provide a real 16 kHz mono WAV and
its reference transcript. The test checks WER and, when an aligner model is
provided, verifies aligned words and timestamps against the audio:

```powershell
.\build.ps1 -Backend CUDA -CudaArchitectures 86 -Package `
  -ModelPath "<path-to-asr-model.gguf>" `
  -AlignerModelPath "<path-to-aligner-model.gguf>" `
  -ModelTestAudioPath ".\path\to\english-16khz-mono.wav" `
  -ModelTestTranscript "spoken words from the audio" `
  -ModelTestMaxWer 0.20
```

These are execution smoke tests, not speech-quality benchmarks. Local GPU
validation used CUDA 13.3 with an RTX 3060 (compute capability 8.6), and Vulkan
enumerated both the NVIDIA and AMD adapters present on that machine; the
default Vulkan device was used for inference. Other drivers, architectures,
and systems are not certified by that local test; the hosted CI currently runs
the CPU profile.

CMake fetches pinned GGML v1.3.0. Its newer scheduler, CPU-kernel, and GPU
backend improvements are used through the existing GGML graph and backend
APIs. Features unrelated to this model's current operations (for example
PTQ1_0 ternary quantization and BF16 compute outputs) are not enabled
speculatively; the converter and runtime currently support their documented
tensor types only.
Python is not required to build or use the native component; the optional
model download helper uses Python, while native GGUF conversion requires no
Python interpreter.

## Download models

Download the original PyTorch/safetensors checkpoints and convert them locally:

```powershell
tools-py\qwen3_asr_download_models_py.bat --model all
tools-py\qwen3_asr_convert_models_gguf.bat --model all
```

The downloader fetches the official Qwen3-ASR 0.6B, Qwen3-ASR 1.7B, and
Qwen3-ForcedAligner 0.6B source checkpoints to its local output directory.
Use `--output-root` to select a different location. The existing Python
converter wrapper remains available for compatibility; it creates a separate
virtual environment and installs the dependencies listed in
`tools-py/qwen3_asr_models_converter/requirements.txt`.

For the Python converter, Q8_0 is the default output type. Select `f16`, `f32`,
`q8_0`, or `q4_1` with `--outtype`, or pass `--outtype all` to generate all
supported types. Tensors
that cannot be quantized in Q8_0 fall back to F16; one-dimensional tensors are
stored as F32. The 1.7B checkpoint is sharded; the converter processes its
Safetensors shards sequentially. Generating every type requires substantially
more time and disk space. Existing checkpoints are reused, and existing GGUF
files are protected unless `--overwrite` is specified. The official source
repositories identify their model weights as Apache-2.0; check available disk
space before downloading and converting.

### Native C++ converter

The library API and `qwen3_asr_convert` executable convert Safetensors
directories, including indexed shards, without invoking Python. Supported
outputs are `f32`, `f16`, `q8_0`, and `q4_1`. Synthetic converter tests cover
tensor mapping, tensor shapes/types, output protection, and GGUF file creation.
The native converter accepts Safetensors only; it does not deserialize
PyTorch `.bin`, `.pt`, or `.pth` files.
Real Q8_0 conversions of Qwen3-ASR 0.6B, the indexed 1.7B checkpoint, and
ForcedAligner 0.6B have been smoke-tested. For ForcedAligner, the source
`thinker.lm_head.weight` is the runtime's classifier and is mapped to
`output.weight`; a separate `classify_head` tensor is optional. Runtime
inference was validated on an official LibriSpeech dummy clip using the
installed CUDA package on an RTX 3060. Qwen3-ASR 0.6B and 1.7B both produced
the expected transcript with WER 1/17 (5.9%) using Q8_0 and Q4_1. The
Q8_0 ForcedAligner returned 17 ordered, in-range word spans for both models.
This is a focused smoke test, not a broad multilingual or quantization-quality
benchmark; F16/F32 inference and other audio conditions still need coverage.

```powershell
.\build.ps1 -Target qwen3_asr_convert -RunTarget -TargetArguments @(
  "--input", "<path-to-safetensors-directory>",
  "--output", "<path-to-output.gguf>",
  "--type", "f16"
)
```

Native conversion defaults to F16 and protects existing output files; pass
`--overwrite` to replace one explicitly.

The reusable API is declared in `<qwen3_asr/converter.h>`:

```cpp
qwen3_asr::ConverterOptions options;
options.output_type = qwen3_asr::ConverterOutputType::Q8_0;
const auto result = qwen3_asr::convert_safetensors_to_gguf(
    "<path-to-safetensors-directory>",
    "<path-to-output.gguf>",
    options);
```

## Benchmark

The optional native benchmark is kept separate from normal builds and release
packages. It accepts a model file, a corpus directory, and a new JSONL output
path as explicit arguments; it does not download models or datasets.

### Reference sources and corpus

Pinned reference implementations are fetched only when explicitly requested:

```powershell
.\benchmarks\fetch_reference_sources.ps1
```

The script checks out the exact revisions listed in
[`benchmarks/reference-sources.json`](benchmarks/reference-sources.json) under
an ignored local cache. Normal configure, build, and package commands do not
access the network. The official Qwen Python implementation is
the independent reference. The pinned C++ source is retained for provenance,
but is not an independent baseline because this runtime derives from it.
Qwen's official repository currently documents Python inference; the pinned
[`qwen3-asr.cpp`](https://github.com/predict-woo/qwen3-asr.cpp) project is a
third-party C++ implementation, not an official Qwen release.

Prepare the optional official Python environment and LibriSpeech test-clean
corpus explicitly:

```powershell
.\benchmarks\setup_reference_python.ps1
$benchmarkData = Join-Path $env:TEMP "qwen3-asr-benchmark-data"
python .\benchmarks\prepare_librispeech_test_clean.py --data-root $benchmarkData
```

The corpus is downloaded from OpenSLR, checked against its published MD5, and
converted to mono 16 kHz PCM16 WAV under the supplied local data root.
LibriSpeech is licensed under CC BY 4.0; downloaded data stays in ignored local
data and is not included in source or release packages.

### Multilingual FLEURS test set

The FLEURS test split provides held-out speech in multiple languages. Prepare
the selected German, Spanish, Mandarin, Japanese, Arabic, French, Hindi,
Russian, and Korean configurations with:

```powershell
$referencePython = "<path-to-python-created-by-setup-script>"
$fleursData = Join-Path $env:TEMP "qwen3-asr-fleurs-data"
& $referencePython .\benchmarks\prepare_fleurs.py --data-root $fleursData
```

The script downloads only those nine test configurations, records each
Parquet source and SHA-256 in `dataset-info.json`, and writes a shared
mono 16 kHz PCM16 corpus under the supplied local data root.
The manifest is deterministically mixed by sample ID so limited pilot runs
cover multiple languages rather than only the first language in the list.
Source audio is decoded as float32 before PCM16 conversion; silent source
samples are rejected instead of being silently truncated to zero.
FLEURS is licensed under CC BY 4.0; data and generated WAV files stay in the
ignored local data directory. The preparation step requires `pyarrow` and
`soundfile` in the benchmark Python environment.

### Build and run the native benchmark

Build the benchmark and run the offline tests:

```powershell
.\build.ps1 -Backend CPU -Benchmarks
```

The corpus directory must contain `manifest.tsv` with the columns
`language_config`, `language`, `sentence_id`, `audio`, and `text`. Each `audio`
value is a relative path to a mono, 16 kHz, PCM16 WAV file inside that corpus
directory. Absolute paths and paths escaping the corpus directory are rejected.

Run one language subset, choosing paths and thread count for your environment:

```powershell
.\build.ps1 -Backend CPU -Benchmarks `
  -Target benchmark_qwen3_asr -RunTarget `
  -TargetArguments @(
    "--model", "<path-to-model.gguf>",
    "--corpus", "<path-to-corpus-directory>",
    "--output", "<path-to-new-results.jsonl>",
    "--language-config", "en_us",
    "--language", "English",
    "--threads", "4",
    "--warmups", "1"
  )
```

The native JSONL output records each reference and transcript, status, elapsed
time, audio-load time, and per-stage inference timings. Failed samples are
recorded and cause a non-zero exit status. Model-load and warm-up times are
reported separately. The benchmark target is not installed or included in
release packages.

For C++ runs, each successful JSONL record includes:

| Field | Meaning |
|---|---|
| `audio_load_ms` | WAV reading and decoding |
| `mel_ms` | Log-mel spectrogram generation |
| `audio_encode_ms` | Audio encoder |
| `text_decode_ms` | Autoregressive text decoding |
| `other_inference_ms` | Remaining runtime work, including output parsing |
| `inference_ms` | Runtime-reported end-to-end inference time |
| `tokens_generated` | Number of output tokens |

`elapsed_ms` covers audio loading plus inference; model loading and warmups are
separate. The C++ runtime reports stage durations in whole milliseconds, so
per-sample values can round to zero for short operations; corpus averages and
percentiles are more useful. The Python runner separates audio loading from
inference but does not currently expose internal model-stage timings.

### Compare against the official Python implementation

To compare the native engine with the pinned official Python implementation,
use the same 0.6B checkpoint and corpus for both. First run a small pilot with
fresh output paths; remove `--limit 20` for the full corpus. The Python model
path must point to the official Safetensors checkpoint, and the native model
path to a GGUF converted from that same checkpoint.

```powershell
$results = Join-Path $env:TEMP "qwen3-asr-benchmark-results"
$corpus = "<path-to-prepared-corpus>"
$nativeModel = "<path-to-converted-model.gguf>"
$officialModel = "<path-to-official-safetensors-checkpoint>"
$referenceSource = "<path-to-fetched-official-reference>"
$referencePython = "<path-to-reference-python>"
New-Item -ItemType Directory -Force $results | Out-Null
$nativeOutput = "$results\native-cuda-pilot.jsonl"
$officialOutput = "$results\official-python-pilot.jsonl"

.\build.ps1 -Backend CUDA -CudaArchitectures 86 -Benchmarks `
  -Target benchmark_qwen3_asr -RunTarget `
  -TargetArguments @(
    "--model", $nativeModel,
    "--corpus", $corpus,
    "--output", $nativeOutput,
    "--language-config", "en_us",
    "--language", "English",
    "--threads", "4",
    "--warmups", "2",
    "--limit", "20"
  )

& $referencePython `
  .\benchmarks\benchmark_qwen3_asr_official.py `
  --reference-source $referenceSource `
  --model $officialModel `
  --corpus $corpus `
  --output $officialOutput `
  --language-config en_us --language English `
  --threads 4 --warmups 2 --limit 20

python .\benchmarks\summarize_benchmark.py `
  --run "native-cuda=$nativeOutput" `
  --run "official-python=$officialOutput" `
  --output "$results\pilot-summary.json"
```

The summary checks that all runs contain the same sample IDs and references,
then reports WER, CER, latency percentiles, aggregate real-time factor, stage
averages where available, and failures. For Chinese and Japanese, it uses CER
as the primary accuracy measure because whitespace-delimited WER is not
meaningful for those writing systems. Multi-language reports include separate
scores and latency statistics per language. The summarizer uses only the
Python standard library. Run each engine again with a new output filename and
without `--limit` for a full-corpus comparison; benchmark outputs and
downloaded data remain in ignored local directories.

### Process startup and resource profile

For a fresh-process first-inference and memory profile, run one sample without
warmups. Use a new results and profile filename for each model:

```powershell
$results = Join-Path $env:TEMP "qwen3-asr-resource-profile"
New-Item -ItemType Directory -Force $results | Out-Null
.\benchmarks\profile_benchmark_process.ps1 `
  -Executable "<path-to-built-benchmark-executable>" `
  -WorkingDirectory (Get-Location).Path `
  -ResultsPath "$results\native-first-run.jsonl" `
  -ProfilePath "$results\native-first-run-profile.json" `
  -Arguments @(
    "--model", "<path-to-model.gguf>",
    "--corpus", "<path-to-prepared-corpus>",
    "--output", "$results\native-first-run.jsonl",
    "--language-config", "de_de",
    "--language", "German",
    "--threads", "4",
    "--warmups", "0",
    "--limit", "1"
  )
```

The profile records process-tree wall/CPU time and sampled aggregate
working-set/private memory, plus model-load/first-sample timings and sampled
GPU utilization, temperature, power, and device-wide VRAM. On this Windows setup,
`nvidia-smi` cannot attribute VRAM to the benchmark process, so GPU memory is
the whole-device baseline and peak (other desktop processes may affect it).
This is a fresh-process start with the operating-system file cache as-is, not
a guaranteed cold-disk measurement. Use unprofiled full runs for the cleanest
latency comparison.

One-sample LibriSpeech fresh-process profiles on this RTX 3060 (four CPU
threads):

| Engine / model | Model load | First sample | Peak working set | Peak private bytes | Device-wide VRAM delta |
|---|---:|---:|---:|---:|---:|
| Native CUDA, 0.6B F16 | 802 ms | 383 ms | 1.72 GiB | 3.65 GiB | 2.25 GiB |
| Native CUDA, 0.6B Q8_0 | 3,315 ms | 404 ms | 1.39 GiB | 3.20 GiB | 1.38 GiB |
| Native CUDA, 0.6B Q4_1 | 2,736 ms | 368 ms | 1.23 GiB | 2.97 GiB | 1.58 GiB |
| Official Python CUDA, 0.6B F16 | 1,306 ms | 1,235 ms | 2.04 GiB | 5.49 GiB | 1.95 GiB |
| Native CUDA, 1.7B F16 | 11,129 ms | 841 ms | 4.10 GiB | 6.35 GiB | 4.97 GiB |
| Native CUDA, 1.7B Q8_0 | 7,466 ms | 729 ms | 2.98 GiB | 4.93 GiB | 3.27 GiB |
| Native CUDA, 1.7B Q4_1 | 5,884 ms | 430 ms | 2.45 GiB | 4.27 GiB | 2.43 GiB |
| Official Python CUDA, 1.7B F16 | 11,728 ms | 1,927 ms | 4.91 GiB | 9.92 GiB | 4.58 GiB |

These are individual first-sample observations, not steady-state latency.
VRAM deltas are whole-device samples and can include other GPU users.

### Third-party C++ upstream baseline

The pinned C++ project can also be measured without starting a new process or
reloading its model for every sample. This runner links to its public C++ API,
loads the model once, and records the exact C++ and GGML commits. It is an
upstream baseline, not an independent implementation; its source is part of
this runtime's provenance. The example uses CUDA architecture 86 for an RTX
3060; choose the architecture appropriate for the machine running the build.
The pinned upstream implementation currently ignores its `language` parameter
when building the recognition prompt, so its runs use automatic language
detection. Its results are useful as a separate baseline, but are not a
prompt-matched comparison with this runtime or the official Python runner.

```powershell
$results = Join-Path $env:TEMP "qwen3-asr-benchmark-results"
$model = "<path-to-converted-model.gguf>"
$corpus = "<path-to-prepared-corpus>"
New-Item -ItemType Directory -Force $results | Out-Null

.\benchmarks\run_upstream_cpp_benchmark.ps1 `
  -ModelPath $model `
  -CorpusPath $corpus `
  -OutputPath "$results\upstream-cpp-0.6b-f16-cuda-full.jsonl" `
  -LanguageConfig en_us `
  -Backend CUDA -CudaArchitectures 86 -Threads 4 -Warmups 2

python .\benchmarks\summarize_benchmark.py `
  --run "native-cuda=$results\native-cuda-0.6b-f16-full.jsonl" `
  --run "official-python=$results\official-python-0.6b-f16-cuda-full.jsonl" `
  --run "upstream-cpp-cuda=$results\upstream-cpp-0.6b-f16-cuda-full.jsonl" `
  --output "$results\three-engine-comparison.json"
```

For an initial check, use a fresh output filename and add `-Limit 20` to the
runner command. The source checkout is verified against the pinned commit and
must remain clean; fetch it with `fetch_reference_sources.ps1` if needed.

### Run the multilingual comparison

The native and official Python runners use each sample's manifest language as
an explicit recognition prompt, so the nine FLEURS configurations run in one
model process per implementation:

```powershell
$results = Join-Path $env:TEMP "qwen3-asr-fleurs-results"
$nativeExecutable = "<path-to-built-benchmark-executable>"
$referencePython = "<path-to-reference-python>"
$referenceSource = "<path-to-fetched-official-reference>"
$officialModel = "<path-to-official-safetensors-checkpoint>"
$model = "<path-to-converted-model.gguf>"
$corpus = "<path-to-prepared-corpus>"
New-Item -ItemType Directory -Force $results | Out-Null
$nativeOutput = "$results\native-0.6b-f16-cuda.jsonl"
$pythonOutput = "$results\official-python-0.6b-f16-cuda.jsonl"

& $nativeExecutable `
  --model $model --corpus $corpus --output $nativeOutput `
  --language-from-manifest --threads 4 --warmups 2

& $referencePython `
  .\benchmarks\benchmark_qwen3_asr_official.py `
  --reference-source $referenceSource `
  --model $officialModel `
  --corpus $corpus --output $pythonOutput `
  --language-from-manifest --threads 4 --warmups 2

python .\benchmarks\summarize_benchmark.py `
  --run "native=$nativeOutput" `
  --run "official-python=$pythonOutput" `
  --output "$results\native-vs-official-python-summary.json"
```

For a separate upstream diagnostic, use `-AllLanguageConfigs` to process the
same manifest; its pinned API automatically detects the language and cannot
use the per-sample prompt:

```powershell
.\benchmarks\run_upstream_cpp_benchmark.ps1 `
  -ModelPath $model -CorpusPath $corpus `
  -OutputPath "$results\upstream-cpp-auto-language.jsonl" `
  -AllLanguageConfigs -Backend CUDA -CudaArchitectures 86 `
  -Threads 4 -Warmups 2
```

The native and Python results use the same sample IDs, references, and
language prompts. The upstream diagnostic uses the same samples and
references, but automatic language detection; do not treat it as a
prompt-matched accuracy comparison.
Native benchmark JSONL replaces malformed hypothesis UTF-8 with U+FFFD and
records `hypothesis_utf8_valid`; summaries report how many hypotheses required
that repair. The optional `--include-output-token-ids` benchmark flag records
generated token IDs for diagnosis; leave it off for timing runs.

### Multilingual results on the available RTX 3060

The full native 0.6B F16 CUDA run processed all 6,044 FLEURS samples with no
runtime failures. A separate balanced 900-sample pilot (100 samples per
language, identical IDs and references) compared native 0.6B, official Python
0.6B, and native 1.7B. Macro WER averages the seven whitespace-delimited
languages; macro CER averages the nine language CERs. These are single local
runs, not claims about other hardware. The F16 and Q8_0 configurations below
also have three-run repeatability results in the following table.

| Engine / model | Samples | Macro WER | Macro CER | Mean latency | p95 latency |
|---|---:|---:|---:|---:|---:|
| Native CUDA, 0.6B F16 (full FLEURS) | 6,044 | 12.12% | 5.68% | 354.5 ms | 722.3 ms |
| Native CUDA, 0.6B F16 (balanced pilot) | 900 | 11.53% | 5.56% | 373.6 ms | 833.3 ms |
| Native CUDA, 0.6B Q8_0 | 900 | 11.60% | 5.64% | 341.5 ms | 778.8 ms |
| Native CUDA, 0.6B Q4_1 | 900 | 15.78% | 7.54% | 301.3 ms | 658.7 ms |
| Official Python CUDA, 0.6B F16 (same pilot) | 900 | 11.59% | 5.57% | 1,226.2 ms | 2,753.7 ms |
| Native CUDA, 1.7B F16 (same pilot) | 900 | 7.80% | 3.85% | 675.2 ms | 1,524.9 ms |
| Native CUDA, 1.7B Q8_0 | 900 | 7.88% | 3.87% | 509.9 ms | 1,113.2 ms |
| Native CUDA, 1.7B Q4_1 | 900 | 10.09% | 4.75% | 424.2 ms | 921.4 ms |
| Official Python CUDA, 1.7B F16 (same pilot) | 900 | 7.84% | 3.98% | 1,408.3 ms | 3,295.8 ms |
| Third-party C++ CUDA, 0.6B F16 (automatic language) | 900 | 13.11% | 6.50% | 410.6 ms | 869.2 ms |

The 0.6B native and Python pilot quality scores are very close on these
samples; the native run was faster in this measurement. The larger native
models improved pilot error rates at higher latency, with native and Python
1.7B scores also close. The upstream C++ baseline also ran all 900 samples,
but its API automatically detects language; its scores are not prompt-matched.
Q8_0 retained F16-like pilot quality at lower latency; Q4_1 was faster but
had noticeably higher error, especially at 0.6B. The 0.6B Q4_1 pilot also
contained two hypotheses with malformed UTF-8, which the JSONL records flag.
On those same two samples, F16 and Q8_0 generated identical, valid token
sequences, while Q4_1 generated different sequences that also decode to
replacement characters with the official Transformers tokenizer. This points
to quantized-model output quality rather than a JSON serialization issue;
Q4_1 remains a lower-quality tradeoff, not a recommended default.

#### Repeated native CUDA runs

The native F16 and Q8_0 configurations were each run three times sequentially
on the same balanced 900-sample corpus. Every run completed all 900 samples with
no runtime failures or invalid UTF-8 hypotheses, and the per-configuration
WER/CER scores were identical across runs. Mean latency is the mean of the
three run-level means; `±` is the sample standard deviation across those means.
The range and p95 columns are also based on run-level measurements. Decode is
the mean `text_decode_ms` stage time across all three runs.

| Model | Macro WER | Macro CER | Mean latency ± SD | Run mean range | Mean p95 | Mean text decode |
|---|---:|---:|---:|---:|---:|---:|
| Native CUDA, 0.6B F16 | 11.53% | 5.56% | 370.9 ± 2.4 ms | 369.0–373.6 ms | 838.4 ms | 349.8 ms |
| Native CUDA, 0.6B Q8_0 | 11.60% | 5.64% | 319.9 ± 18.7 ms | 309.0–341.5 ms | 716.8 ms | 294.3 ms |
| Native CUDA, 1.7B F16 | 7.80% | 3.85% | 678.7 ± 17.0 ms | 663.8–697.2 ms | 1,530.7 ms | 654.1 ms |
| Native CUDA, 1.7B Q8_0 | 7.88% | 3.87% | 505.6 ± 6.9 ms | 497.7–509.9 ms | 1,112.9 ms | 478.5 ms |

On this fixed pilot, Q8_0 reduced mean latency by about 14% for 0.6B and 25%
for 1.7B, with small changes to the aggregate quality scores. The 0.6B Q8_0
latency varied more than the other configurations; its first run was slower
than the two repeats, so the spread is shown rather than hidden by selecting
the faster runs. These are repeated benchmark observations, not a controlled
cold-start protocol or confidence intervals; runs use separate processes, and
host-cache state was not controlled. Model-load and first-sample observations
are reported separately above. Per-run records and generated summaries remain
local and are not included in the repository.

### CPU fallback thread scaling

The native 0.6B F16 CPU build and CUDA build were also run against the same
90 samples (10 per language) on this Ryzen 7 9800X3D system. All runs completed
without failures; CPU runs produced the same word-level WER at 1, 4, and 8
threads. This small pilot is useful for fallback sizing, not a stable
throughput benchmark.

| Backend | Threads | Mean latency | p95 latency |
|---|---:|---:|---:|
| CUDA | 4 | 372.4 ms | 931.6 ms |
| CPU | 1 | 5,247.8 ms | 9,312.7 ms |
| CPU | 4 | 2,150.6 ms | 4,204.2 ms |
| CPU | 8 | 1,596.2 ms | 3,597.0 ms |

Eight CPU threads were about 4.3x slower per sample than CUDA in this run.
Going from 4 to 8 CPU threads helped, but did not make CPU inference
competitive with the available GPU.

### Local benchmark snapshot

One full-corpus run on an NVIDIA GeForce RTX 3060, using the same original
Qwen3-ASR-0.6B checkpoint (F16; GGUF-converted for the C++ runtimes), 2,620
LibriSpeech test-clean samples, 4 threads, and 2 warmups, produced the
following results. Per-sample latency includes WAV loading and inference;
model loading is excluded.

| Implementation | WER | Mean latency | p95 latency | Aggregate RTF | Failures |
|---|---:|---:|---:|---:|---:|
| This native runtime (CUDA) | 2.79% | 201 ms | 461 ms | 0.0271 | 0 |
| Official Qwen Python (CUDA) | 2.82% | 643 ms | 1,441 ms | 0.0867 | 0 |
| Third-party C++ upstream (CUDA) | 3.03% | 236 ms | 511 ms | 0.0318 | 0 |

Mean per-sample stage timings from the same full-corpus run:

| Stage | Native runtime | Official Python | C++ upstream |
|---|---:|---:|---:|
| WAV load and decode | 0.3 ms | 0.4 ms | 0.3 ms |
| Log-mel spectrogram | 1.1 ms | Not exposed | 13.3 ms |
| Audio encoder | 12.1 ms | Not exposed | 12.4 ms |
| Text decoder | 187.5 ms | Not exposed | 210.3 ms |
| Total inference, excluding WAV load | 200.8 ms | 643.0 ms | 236.0 ms |

The native run generated 64,539 tokens (131.4 decode tokens/s); the upstream
C++ run generated 72,245 (131.1 tokens/s). Different output token counts are
one reason to interpret decode-time comparisons alongside WER and transcripts.
The official Python runner currently exposes audio-loading and total-inference
timings only; it does not report internal model stages.
The pinned upstream runner uses automatic language detection because its API
ignores the supplied language parameter; its results are therefore not
prompt-matched with the native and official Python runs.
In this native run, text decoding accounted for about 93% of internal
inference time, making it the clearest optimization target; mel generation
accounted for about 0.6%.

This is a single local run, not a general performance claim or a repeated-run
statistical comparison. The native runtime uses GGML v1.3.0
(`1b7fc2e968acd728a254926a97e673ce375e0942`); the upstream C++ checkout uses
GGML v0.17.0 (`9be313313c8ecb9488911bd64550190e3ed80f38`). The Python reference
uses PyTorch 2.11.0+cu128, while both C++ CUDA builds use CUDA Toolkit 13.3.
These differences mean the results compare complete configured stacks rather
than isolating only the ASR implementation. Full machine-readable results are
generated locally and are intentionally not included in the repository.

## C++ API

Link the `qwen3::asr` target when using this project with `add_subdirectory`.
For an installed build, use `find_package(qwen3_asr CONFIG REQUIRED)` and link
the same target:

```cmake
find_package(qwen3_asr CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE qwen3::asr)
```

```cpp
#include <qwen3_asr/qwen3_asr.h>

qwen3_asr::Recognizer recognizer(
    "<path-to-asr-model.gguf>");
const auto transcript = recognizer.transcribe(audio_16khz_mono, "English");

qwen3_asr::ForcedAligner aligner(
    "<path-to-aligner-model.gguf>");
const auto words = aligner.align(audio_16khz_mono, transcript.text, "English");
```

The input span must contain finite, normalized mono samples at 16 kHz. The
runtime always includes CPU support and uses device 0. A compiled GPU backend
is automatically preferred by GGML; the public API does not currently provide
explicit GPU selection. It does not accept WAV bytes, resample, or downmix.
Calls on one recognizer or aligner instance are serialized; separate instances
may be used independently. Errors are reported as exceptions with runtime
details.

## Licensing

Original project-specific contributions are licensed under the
[PolyForm Noncommercial License 1.0.0](LICENSE). Third-party dependencies and
model weights retain their own licenses; see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Commercial use of the
original project-specific contributions requires separate written permission.
To discuss permission, contact the project owner through
[GitHub](https://github.com/Strg-Alt-Entf-0x00); terms are handled individually
rather than published as a price list. Model weights are not included; follow
the upstream model terms when downloading or redistributing them.
