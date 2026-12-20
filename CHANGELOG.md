# Changelog

## 0.1.0 - Unreleased

- Added an opt-in FLEURS test-corpus preparer for nine multilingual test
  configurations, with source hashes, float32-to-PCM16 conversion, and
  local-only generated audio.
- Added language-aware WER/CER summaries and per-language latency metrics;
  Chinese and Japanese use CER as their primary accuracy measure. Malformed
  hypothesis UTF-8 is repaired and counted in benchmark summaries.
- Added opt-in generated-token-ID output for diagnosing benchmark transcripts.
- Added fresh-process RAM/GPU profiling for the pinned C++ upstream benchmark
  runner and documented its automatic-language-detection limitation.
- Added an optional native benchmark under `benchmarks/`, with explicit model,
  corpus, and output paths; benchmark targets remain outside release packages.
- Organized offline C++ tests under `tests/unit/`, separated the installed
  package consumer, and made the model-backed Japanese golden test opt-in.
- Fixed Windows package installation to resolve GGML runtime dependencies
  from the build output directories.
- Added an opt-in fetcher for pinned official Python and native C++ benchmark
  references; normal builds remain offline.
- Added an official Python reference runner, verified LibriSpeech test-clean
  preparation, and a standard-library summary tool for comparable WER and
  performance metrics.
- Suppressed repetitive Transformers warnings inside the official benchmark
  runner so per-sample timings are not dominated by console logging.
- Added an opt-in runner for measuring the pinned third-party C++ upstream
  implementation through its API, keeping model loading outside sample timing.
- Added audio-load, mel, encoder, decoder, and generated-token timing details
  to native benchmark results and summaries.
- Repeated the native F16 and Q8_0 FLEURS pilots three times per configuration
  and documented run-to-run latency spread and quality consistency.
- Fixed Windows drive-letter case differences from triggering unnecessary
  CMake build-directory recreation.
- Added the native Qwen3-ASR and ForcedAligner GGUF runtime on pinned GGML
  v1.3.0 (`1b7fc2e968acd728a254926a97e673ce375e0942`), including its upstream
  CPU, scheduler, and backend improvements.
- Added an opt-in, separately isolated native CPU build for host-specific
  performance testing; the portable AVX2 build remains the default.
- Prevented package builds from deleting existing install prefixes or release
  archives; existing artifacts now cause an explicit error.
- Added an installable C++20 API for offline transcription and word-level
  forced alignment over mono 16 kHz float PCM.
- Added Python utilities to download source checkpoints and convert them to
  GGUF without an external native executable.
- Added offline API validation and an installed-package consumer smoke test.
- Pinned the x64 CPU build to AVX2 instead of build-host-specific native ISA
  flags, and isolated package installation from optional model-tool
  dependencies.
- Per-word confidence is explicitly unavailable with the selected reference
  runtime and is represented as an empty optional / JSON `null`.
- Validated Windows/MSVC CPU, CUDA (RTX 3060, sm_86), and Vulkan builds and
  tests against GGML v1.3.0. GPU model smoke tests exercised CUDA and Vulkan
  inference; hosted CI currently validates CPU only. Other GPU architectures,
  platforms, multilingual parity, and long-form quality remain unqualified.
- Added a timestamped Windows build, test, and install runner with local logs.
- Added isolated CPU, CUDA, and Vulkan build profiles, with CPU remaining the
  default backend.
- Added a package stage that installs required GGML runtime libraries,
  bundles the permitted CUDA cuBLAS runtime dependencies with their EULA,
  smoke-tests an installed CMake consumer, and writes backend-specific ZIP
  packages.
- Grouped generated builds and model data outside the public source layout.
- Added the PolyForm Noncommercial license for original project-specific
  contributions while preserving upstream and dependency notices.
