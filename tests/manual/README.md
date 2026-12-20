# Manual validation

The default C++ test suite is deterministic and offline. Manual validation is
used for hardware and operating-system behavior that CTest cannot assess.

## CPU smoke test

Prerequisites:

- A converted ASR GGUF model.
- A mono, 16 kHz, PCM float-compatible WAV or another host-decoded 16 kHz
  mono sample.
- A short transcript or known reference text.

Steps:

1. Build and install the CPU package.
2. Run the package consumer with `QWEN3_ASR_TEST_MODEL` set to the ASR model.
3. Confirm that the consumer loads the library, completes synthetic inference,
   and exits successfully.
4. If reference audio is available, run the model integration test and record
   the observed WER against the configured limit.

Observe for load failures, runtime crashes, abnormal latency, or host
process instability.

## GPU smoke test

Prerequisites:

- A CUDA or Vulkan build for the target GPU.
- Matching graphics drivers.
- An ASR model and, for word timestamps, a ForcedAligner model.

Steps:

1. Build and install the selected GPU backend.
2. Run the package consumer with explicit ASR and, optionally, aligner model
   paths.
3. Repeat a short transcription on the intended machine.
4. Confirm that the generated text and aligned words are readable and
   timestamps stay within the audio duration.

Observe for backend initialization failures, device fallback to CPU, driver
errors, memory exhaustion, and output stability across repeated runs.
