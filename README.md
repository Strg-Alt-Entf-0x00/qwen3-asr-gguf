# Qwen3-ASR GGUF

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
`.builds/benchmark-deps/references/`. Normal configure, build, and package
commands do not access the network. The official Qwen Python implementation is
the independent reference. The pinned C++ source is retained for provenance,
but is not an independent baseline because this runtime derives from it.
Qwen's official repository currently documents Python inference; the pinned
[`qwen3-asr.cpp`](https://github.com/predict-woo/qwen3-asr.cpp) project is a
third-party C++ implementation, not an official Qwen release.

Prepare the optional official Python environment and LibriSpeech test-clean
corpus explicitly:

```powershell
.\benchmarks\setup_reference_python.ps1
python .\benchmarks\prepare_librispeech_test_clean.py
```

The corpus is downloaded from OpenSLR, checked against its published MD5, and
converted to mono 16 kHz PCM16 WAV under
`.builds/benchmark-data/librispeech/test-clean-wav/`. Pass `--data-root` to the
preparation script to use a different local data directory. LibriSpeech is
licensed under CC BY 4.0; downloaded data stays in ignored build data and is
not included in source or release packages.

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
$results = ".builds\benchmark-results\librispeech-test-clean"
New-Item -ItemType Directory -Force $results | Out-Null
$nativeOutput = "$results\native-cuda-pilot.jsonl"
$officialOutput = "$results\official-python-pilot.jsonl"

.\build.ps1 -Backend CUDA -CudaArchitectures 86 -Benchmarks `
  -Target benchmark_qwen3_asr -RunTarget `
  -TargetArguments @(
    "--model", ".models\gguf\qwen3-asr-0.6b-f16.gguf",
    "--corpus", ".builds\benchmark-data\librispeech\test-clean-wav",
    "--output", $nativeOutput,
    "--language-config", "en_us",
    "--language", "English",
    "--threads", "4",
    "--warmups", "2",
    "--limit", "20"
  )

& .\.builds\benchmark-deps\official-python\Scripts\python.exe `
  .\benchmarks\benchmark_qwen3_asr_official.py `
  --reference-source .\.builds\benchmark-deps\references\qwen3-asr-official `
  --model .models\py\Qwen3-ASR-0.6B `
  --corpus .builds\benchmark-data\librispeech\test-clean-wav `
  --output $officialOutput `
  --language-config en_us --language English `
  --threads 4 --warmups 2 --limit 20

python .\benchmarks\summarize_benchmark.py `
  --run "native-cuda=$nativeOutput" `
  --run "official-python=$officialOutput" `
  --output "$results\pilot-summary.json"
```

The summary checks that all runs contain the same sample IDs and references,
then reports WER, latency percentiles, aggregate real-time factor, stage
averages where available, and failures. It uses only the Python standard
library. Run each engine again with a new output filename and without
`--limit` for a full-corpus comparison; benchmark outputs and downloaded data
remain under ignored `.builds/`.

### Third-party C++ upstream baseline

The pinned C++ project can also be measured without starting a new process or
reloading its model for every sample. This runner links to its public C++ API,
loads the model once, and records the exact C++ and GGML commits. It is an
upstream baseline, not an independent implementation; its source is part of
this runtime's provenance. The example uses CUDA architecture 86 for an RTX
3060; choose the architecture appropriate for the machine running the build.

```powershell
$results = ".builds\benchmark-results\librispeech-test-clean"
New-Item -ItemType Directory -Force $results | Out-Null

.\benchmarks\run_upstream_cpp_benchmark.ps1 `
  -ModelPath ".models\gguf\qwen3-asr-0.6b-f16.gguf" `
  -CorpusPath ".builds\benchmark-data\librispeech\test-clean-wav" `
  -OutputPath "$results\upstream-cpp-0.6b-f16-cuda-full.jsonl" `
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
In this native run, text decoding accounted for about 93% of internal
inference time, making it the clearest optimization target; mel generation
accounted for about 0.6%.

This is a single local run, not a general performance claim or a repeated-run
statistical comparison. The native runtime uses GGML v1.3.0
(`1b7fc2e968acd728a254926a97e673ce375e0942`); the upstream C++ checkout uses
GGML v0.17.0 (`9be313313c8ecb9488911bd64550190e3ed80f38`). The Python reference
uses PyTorch 2.11.0+cu128, while both C++ CUDA builds use CUDA Toolkit 13.3.
These differences mean the results compare complete configured stacks rather
than isolating only the ASR implementation. The full machine-readable results
are generated locally at
`.builds/benchmark-results/librispeech-test-clean/three-engine-detailed-full-summary.json`;
the build-results directory is intentionally ignored by Git.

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
