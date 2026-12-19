# Qwen3-ASR quality and benchmark charter

Status: private project direction; reviewed 2026-12-13.

## Owner's objective

Build an elite, dependable Qwen3-ASR and ForcedAligner product by first
establishing an evidence-based baseline, then finding and fixing measured
bottlenecks. Do not optimize before the baseline is reproducible. Do not claim
world-leading quality, speed, or accuracy without controlled comparative data.

Keep the reference implementation, internal plans, tools, datasets, raw
measurements, and local paths private. Never expose private directory names or
references in public-facing Markdown. Publish only verified results and
limitations. If a public comparison cannot disclose enough methodology to be
reproducible and fair, do not publish a comparative superiority claim.

## Required model matrix

The converter supports these GGUF tensor types: F16, F32, Q8_0, and Q4_1.
Retain the existing Q8_0 files and generate every other supported type for:

- Qwen3-ASR 0.6B
- Qwen3-ASR 1.7B
- Qwen3-ForcedAligner 0.6B

Record source revision and hashes, converter revision/options, output size and
SHA-256 for each artifact. Never overwrite a valid artifact without an
explicitly requested replacement. Keep model variants separate and label all
results with the exact model hash and precision.

## Comparators and fairness

Benchmark three implementations where their supported modes permit:

1. The official Qwen3-ASR Python implementation at its pinned reference
   revision, using the original Hugging Face checkpoints.
2. The pinned independent C++/GGML implementation kept for internal
   comparison.
3. This project's implementation.

For implementation parity, use the same corpus clips, transcript references,
language/decode settings, machine, and comparable precision. Compare F16
against the original full-precision checkpoints first. Evaluate Q8_0 and Q4_1
against the F16 baseline to measure quantization trade-offs; do not compare
different precisions as if they were equivalent. Record failures and
unsupported configurations rather than silently dropping them.

## Dataset and forced-alignment policy

Use fixed, licensed, pinned corpus revisions with reproducible subset
selection, source checksums, and attribution. Keep downloaded audio and
generated per-clip outputs private. The audit found the previous corpus
directories absent even though older private notes contain FLEURS, AMI, and
LibriSpeech result tables. Treat those historical tables as unverified until
their exact inputs and run artifacts are reacquired and independently
reproduced.

Forced alignment requires a supplied, correct transcript and returns word
timestamps; it is not lyric or speech recognition. Test recognition and
alignment as separate stages. Any sung-audio experiment must use audio and
lyrics that are public-domain or explicitly licensed for the intended use.
Do not fetch copyrighted commercial songs or lyrics.

## Measurements

Every run must have a unique sortable local timestamp (`YYYY-MM-DD_HH-mm-ss`)
and explicit timezone. Store raw machine-readable per-clip results, logs,
summary, and a manifest containing at least:

- implementation/source commits, compiler, build flags, backend, and runtime
  dependencies;
- OS, CPU, RAM, GPU, VRAM, driver, SDK, thread/device selection, and relevant
  background load;
- model source revision, exact converted-model hash/precision, and conversion
  settings;
- dataset revision, license, selected samples, transcript normalization, and
  input hashes;
- command, warm-ups, repetitions, failures, timestamps, and measurement unit.

For ASR, report WER and CER with normalization rules, language correctness,
end-to-end latency, real-time factor, throughput, cold/warm behavior, and peak
RAM/VRAM. For alignment, report token/word coverage, missing/extra words,
timestamp MAE/median/p95 against trusted references, monotonicity, and
out-of-audio boundaries. Include repeated-run variance and sample counts.

First measure model load, full transcription, and full alignment. Then add
phase instrumentation (audio preprocessing, encoder, decoder, alignment,
backend scheduling, and transfers) only where the current API can measure it
reliably. Preserve the uninstrumented baseline and document instrumentation
overhead.

## Data visibility and publication

Keep raw data, model variants, logs, internal tools, and result manifests in
ignored private working areas. Give each run and generated report a timestamp
and timezone; stable pinned input snapshots may use versioned names with hashes.
Public documentation must not mention private directories or point to local
files. Never commit model weights, raw corpora, private reference checkouts, or
benchmark outputs.

Root documentation may receive concise, verified results with date/time and
timezone, methodology, relevant hardware/software/model details, sample count,
summary statistics, licensing/attribution, and limitations. Do not publish
claims that imply broader hardware, language, or corpus coverage than was
actually tested.

## Maintenance and sequencing

1. Audit repository rules, current implementation, model inventory, reference
   revisions, old tests/tools, and dataset provenance.
2. Record this project direction and reproduce the model matrix.
3. Build a private, timestamped acquisition and benchmark workflow with pinned
   sources and checksums.
4. Establish CPU and available GPU baselines against the Python and C++
   references.
5. Audit old tests and tools. Move only confirmed-retired files into the local
   archive after preserving any still-useful fixtures or benchmark behavior.
6. Publish only substantiated findings; optimize in a separately measured
   phase.

No commit, push, public release, or destructive cleanup without the owner's
explicit approval.
