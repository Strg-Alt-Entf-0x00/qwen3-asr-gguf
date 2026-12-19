# Qwen3-ASR native implementation design

This is private working documentation. The root ignore rules keep it and
reference checkouts out of public releases.

## Scope and evidence

Implement a standalone C++20 library for offline Qwen3-ASR-0.6B,
Qwen3-ASR-1.7B, and Qwen3-ForcedAligner-0.6B inference. The current native
runtime is based on `predict-woo/qwen3-asr.cpp` commit
`6dcc586e5073fd6e85ee5728e75f0903d6c70c6c` (MIT), with compatibility edits
for upstream GGML commit `4b326040f9303c302abf1ab9703261be2286b167`
(v1.2.0). Runtime source and attribution are vendored under `src/native/`.

The component downloads verified F16 GGUFs from the pinned
`Jaffe2718/Qwen3-ASR-GGUF` revision `96fa8ec808ce00bca68fa835209fc8c74424ccb9`.
It does not load or convert original Safetensors checkpoints and does not
include a model converter. The pinned `audio.cpp` source is used only by the
downloader's package-manager/network layer; inference does not link to its
runtime. The component exposes no HTTP server.

The public API accepts normalized mono 16 kHz float PCM. Audio decoding,
channel conversion, and resampling belong to the embedding application. The
runtime currently supports CPU, device 0, and a positive thread count. The
default x64 build uses GGML's AVX2 target rather than host-native CPU
instructions. Its reference backend does not return per-word confidence,
represented as an empty optional in C++ and `null` in JSON.

Windows/MSVC CPU validation currently covers all default offline tests, four
English LibriSpeech clips, one Japanese Common Voice ASR fixture, CLI
transcription, and English forced alignment with timestamps inside the audio.
The exact pinned 1.7B GGUF also passes all four English LibriSpeech fixtures
with WER at or below 0.125 (maximum observed 0.111). Other platforms, GPU
backends, noisy/long-form quality, and general multilingual parity are not yet
qualified. Japanese word-level alignment parity is not established.

A local FLEURS smoke subset is stored under `.data/fleurs-smoke`: 16 unique
test utterances in each of Arabic (Egypt), German, Latin American Spanish,
Mandarin Chinese, Hindi, Japanese, and French. The seven full test archives
(2.967 GB) are pinned to dataset revision
`70bb2e84b976b7e960aa89f1c648e09c59f894dd` and verified by SHA-256; 112
selected source float32 WAV clips are converted to mono 16 kHz PCM16. Both
pinned F16 ASR models completed all 112 clips on Windows/MSVC AVX2 CPU.
Punctuation is normalized, Arabic combining marks are ignored,
whitespace-delimited scripts use WER, and Chinese/Japanese use CER:

| Language | Metric | ASR 0.6B | ASR 1.7B |
|---|---:|---:|---:|
| Arabic (Egypt) | WER | 23.6% | 15.0% |
| German | WER | 7.7% | 4.3% |
| Latin American Spanish | WER | 4.2% | 2.0% |
| Mandarin Chinese | CER | 7.4% | 8.2% |
| Hindi | WER | 19.0% | 13.8% |
| Japanese | CER | 10.2% | 7.2% |
| French | WER | 6.8% | 4.0% |

Scores are micro-averaged over only 16 deterministic clips per language; the
1.7B improves six language subsets but is slightly worse on this Chinese
subset. These are smoke-test baselines, not representative benchmarks or
release accuracy thresholds. Dataset licensing and attribution are in the
corpus README and `dataset.json`.

A second local smoke subset covers spontaneous, single-distant-microphone
English meeting speech. It contains 16 unique 3–12 second utterances sampled
across the AMI test split (`sdm`, CC BY 4.0, revision
`46f28f2503e2ec48f8867a84eef356c70476beab`). Both pinned ASR models were run
against the clips with the native Windows/MSVC AVX2 CLI. Results follow:

| Model | Clips | WER | Word errors / reference words | Language mismatches |
|---|---:|---:|---:|---:|
| ASR 0.6B | 16 | 29.4% | 82 / 279 | 1 |
| ASR 1.7B | 16 | 26.5% | 74 / 279 | 0 |

This small exploratory sample adds far-field spontaneous speech but does not
qualify general meeting, overlap, noise, dialect, or long-form accuracy.
Both scores are micro-averaged; the subset is small and the WER is sensitive
to meeting disfluencies and reference conventions. The 1.7B result is better
on this sample, not a statistically supported general quality claim. Per-clip
outputs and hashes are retained under `.data/ami-smoke/`.

A third local subset contains 32 evenly spaced clips from LibriSpeech
`test-other` (CC BY 4.0, dataset revision
`71cacbfb7e2354c4226d01e70d77d5fca3d04ba1`). The split groups speakers that
were harder for a historical acoustic model; it remains read audiobook speech,
not spontaneous or noise-controlled speech.

| Model | Clips | WER | Word errors / reference words | Language mismatches |
|---|---:|---:|---:|---:|
| ASR 0.6B | 32 | 4.5% | 33 / 734 | 0 |
| ASR 1.7B | 32 | 3.8% | 28 / 734 | 0 |

This fixed subset broadens the accented/read-speech smoke coverage but is still
small and not a representative benchmark or release accuracy threshold.
Per-clip transcripts and hashes are retained under
`.data/librispeech-other-smoke/`.

## Checkpoint architecture snapshot

Upstream model cards expose `model_type: qwen3_asr` and BF16 original
checkpoints. The 1.7B checkpoint is indexed and sharded; the other two are
single Safetensors files.

| Model | Audio encoder | Text stack | Model-specific output |
|---|---|---|---|
| ASR 0.6B | 128 mel bins; width 896; 18 layers; 14 heads; FFN 3584; output width 1024 | width 1024; FFN 3072; 28 layers; 16 query heads / 8 KV heads; head dim 128; vocab 151936; RoPE theta 1,000,000; M-RoPE sections [24,20,20] | tied token embeddings; autoregressive text |
| ASR 1.7B | 128 mel bins; width 1024; 24 layers; 16 heads; FFN 4096; output width 2048 | width 2048; FFN 6144; 28 layers; 16 query heads / 8 KV heads; head dim 128; vocab 151936; RoPE theta 1,000,000; M-RoPE sections [24,20,20] | tied token embeddings; autoregressive text |
| ForcedAligner 0.6B | 128 mel bins; width 1024; 24 layers; 16 heads; FFN 4096; output width 1024 | width 1024; FFN 3072; 28 layers; 16 query heads / 8 KV heads; head dim 128; vocab 152064; RoPE theta 1,000,000 | 5000-way classification; timestamp class ID 151705; 80 ms time unit |

The fields above were read from pinned upstream `config.json` files and are
included as architecture context only. This project consumes pre-converted
GGUF packages and does not validate original Safetensors headers, shard maps,
or tensor conversion.

## Conversion and runtime boundaries

1. The native downloader accepts only the three pinned GGUF catalog entries,
   verifies expected file size, SHA-256, GGUF v3 header and tensor count, and
   publishes a staged model directory only after validation.
2. No converter is included. Only the pinned F16 GGUF artifacts are cataloged;
   other precisions and quantized formats are unqualified.
3. The public API accepts normalized mono 16 kHz float PCM for offline
   transcription and alignment. File decoding, channel conversion, and
   resampling belong to the embedding application; CPU is the only validated
   backend in this project.
4. `qwen3_asr_cli` supports local transcription, direct alignment, and
   transcription followed by alignment. Its internal WAV adapter lives under
   `tools/` and accepts mono 16 kHz, 16-bit PCM WAV; it is not installed with
   the runtime library.
5. Download manifests record the pinned model repository revision, filenames,
   sizes, and hashes.
6. Install the `qwen3_asr` CMake component to install the shared library,
   CMake package, CLI, downloader, model specs, and license notices without
   installing build-only downloader dependencies. An external
   `find_package(qwen3_asr CONFIG REQUIRED)` consumer builds and loads the
   installed model.

## Open verification gates

- Compare FLEURS mismatches with the official Python implementation; expand
  quality validation beyond these small AMI and LibriSpeech subsets with
  dialect, noise-controlled, overlapping-speaker, and long-form datasets.
- Qualify Japanese and Korean alignment segmentation and timestamps before
  claiming parity.
- Confirm upstream alignment duration limits and boundary behavior before
  defining a long-audio policy.
- Decide whether model provenance requires signed metadata beyond the pinned
  repository revision, file sizes, and hashes; automate the supported
  platform build matrix.
- The current verified release gates use Visual Studio 18 / MSVC, CPU, and
  four short English LibriSpeech utterances; streaming, GPU, and general quality
  parity are not claimed.
