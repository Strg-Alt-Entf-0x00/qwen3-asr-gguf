# Changelog

## 0.1.0 - Unreleased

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
- Smoke-tested locally on Windows/MSVC with GGML v1.2.0 for CPU, CUDA
  (RTX 3060, sm_86), and Vulkan (inference on the default device; NVIDIA and
  AMD adapters enumerated). Other GPU architectures, platforms, multilingual
  parity, and long-form quality remain unqualified; hosted CI currently
  validates CPU only.
- Added a timestamped Windows build, test, and install runner with local logs.
- Added isolated CPU, CUDA, and Vulkan build profiles, with CPU remaining the
  default backend.
- Added a package stage that installs required GGML runtime libraries,
  bundles the permitted CUDA cuBLAS runtime dependencies with their EULA,
  smoke-tests an installed CMake consumer, and writes backend-specific zips
  under `.dist`.
- Grouped generated builds and model data outside the public source layout.
- Added the PolyForm Noncommercial license for original project-specific
  contributions while preserving upstream and dependency notices.
