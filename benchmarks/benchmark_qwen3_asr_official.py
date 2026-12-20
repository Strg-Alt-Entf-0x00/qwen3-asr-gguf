#!/usr/bin/env python3
"""Benchmark the pinned official Qwen3-ASR Transformers implementation."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


REQUIRED_COLUMNS = {
    "language_config",
    "language",
    "sentence_id",
    "audio",
    "text",
}

class _RepeatedGenerationWarningFilter(logging.Filter):
    def __init__(self) -> None:
        super().__init__()
        self._seen: set[tuple[str, str]] = set()

    def filter(self, record: logging.LogRecord) -> bool:
        prefixes = {
            "transformers.generation.configuration_utils": (
                "The following generation flags are not valid and may be ignored:"
            ),
            "transformers.generation.utils": (
                "Setting `pad_token_id` to `eos_token_id`:"
            ),
        }
        prefix = prefixes.get(record.name)
        if prefix is None or record.levelno < logging.WARNING:
            return True
        message = record.getMessage()
        if not message.startswith(prefix):
            return True
        key = (record.name, message)
        if key in self._seen:
            return False
        self._seen.add(key)
        return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--language-config", default="")
    parser.add_argument("--language", default="")
    parser.add_argument("--language-from-manifest", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype",
        choices=("float16", "bfloat16", "float32"),
        default="float16",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    if args.threads < 1:
        parser.error("--threads must be a positive integer")
    if not args.language_from_manifest and (
        not args.language_config or not args.language
    ):
        parser.error(
            "--language-config and --language are required unless "
            "--language-from-manifest is set"
        )
    if args.limit < 0:
        parser.error("--limit must be zero or a positive integer")
    if args.warmups < 0:
        parser.error("--warmups must be non-negative")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    return args


def read_samples(corpus: Path, language_config: str) -> list[dict[str, str]]:
    manifest_path = corpus / "manifest.tsv"
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as manifest:
        reader = csv.DictReader(manifest, delimiter="\t")
        if reader.fieldnames is None or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
            raise ValueError(f"Corpus manifest is missing required columns: {manifest_path}")

        samples: list[dict[str, str]] = []
        seen_ids: set[str] = set()
        corpus_root = corpus.resolve()
        for row in reader:
            if language_config and row["language_config"] != language_config:
                continue
            sentence_id = row["sentence_id"]
            if not sentence_id or sentence_id in seen_ids:
                raise ValueError(f"Missing or duplicate sentence ID: {sentence_id!r}")
            seen_ids.add(sentence_id)

            relative_audio = Path(row["audio"])
            if relative_audio.is_absolute():
                raise ValueError("Manifest audio paths must be relative to the corpus")
            audio_path = (corpus / relative_audio).resolve()
            try:
                audio_path.relative_to(corpus_root)
            except ValueError as error:
                raise ValueError(
                    f"Manifest audio path escapes the corpus: {row['audio']}"
                ) from error
            if not audio_path.is_file():
                raise FileNotFoundError(f"Audio file does not exist: {audio_path}")
            if not row["text"]:
                raise ValueError(f"Reference transcript is empty: {sentence_id}")

            samples.append(
                {
                    "language_config": row["language_config"],
                    "language": row["language"],
                    "sentence_id": sentence_id,
                    "audio": str(audio_path),
                    "reference": row["text"],
                }
            )

    if not samples:
        raise ValueError(f"No samples found for language config {language_config!r}")
    return samples


def synchronize(torch: Any, device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(torch.device(device))


def verify_reference_source(reference_source: Path) -> str:
    manifest_path = Path(__file__).with_name("reference-sources.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_commit = next(
        source["commit"]
        for source in manifest["sources"]
        if source["name"] == "qwen3-asr-official"
    )
    try:
        actual_commit = subprocess.run(
            ["git", "-C", str(reference_source), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout.strip()
        working_tree = subprocess.run(
            [
                "git",
                "-C",
                str(reference_source),
                "status",
                "--porcelain",
                "--untracked-files=all",
            ],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout
    except subprocess.CalledProcessError as error:
        raise RuntimeError("Could not verify the official reference checkout") from error
    if actual_commit != expected_commit:
        raise ValueError(
            f"Official reference is not at pinned commit {expected_commit}: "
            f"{actual_commit}"
        )
    if working_tree.strip():
        raise ValueError("Official reference source has local changes")
    return expected_commit


def load_audio(path: str, soundfile: Any, numpy: Any) -> tuple[Any, float]:
    waveform, sample_rate = soundfile.read(
        path,
        dtype="float32",
        always_2d=False,
    )
    if sample_rate != 16000:
        raise ValueError(f"Expected 16 kHz audio, got {sample_rate} Hz: {path}")
    if waveform.ndim == 2:
        if waveform.shape[1] != 1:
            raise ValueError(f"Expected mono audio: {path}")
        waveform = waveform[:, 0]
    if waveform.ndim != 1 or waveform.size == 0:
        raise ValueError(f"Expected non-empty mono audio: {path}")
    if not numpy.isfinite(waveform).all():
        raise ValueError(f"Audio contains non-finite samples: {path}")
    return waveform, len(waveform) / sample_rate


def main() -> int:
    args = parse_args()
    reference_source = args.reference_source.resolve()
    model_path = args.model.resolve()
    corpus_path = args.corpus.resolve()
    output_path = args.output.resolve()

    if not reference_source.is_dir():
        raise FileNotFoundError(f"Reference source directory does not exist: {reference_source}")
    reference_revision = verify_reference_source(reference_source)
    if not model_path.exists():
        raise FileNotFoundError(f"Model path does not exist: {model_path}")
    if output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}")
    if not output_path.parent.is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {output_path.parent}")

    sys.path.insert(0, str(reference_source))
    try:
        import numpy
        import soundfile
        import torch
        import transformers
        from qwen_asr import Qwen3ASRModel
    except ImportError as error:
        raise RuntimeError(
            "The reference Python environment is incomplete. Run "
            "benchmarks/setup_reference_python.ps1 first."
        ) from error

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch reports no CUDA device")
    device_name = (
        torch.cuda.get_device_name(torch.device(args.device))
        if args.device.startswith("cuda")
        else platform.processor() or "CPU"
    )
    if args.device.startswith("cuda"):
        try:
            torch.device(args.device)
        except RuntimeError as error:
            raise ValueError(f"Invalid CUDA device: {args.device}") from error

    warning_filter = _RepeatedGenerationWarningFilter()
    for logger_name in (
        "transformers.generation.configuration_utils",
        "transformers.generation.utils",
    ):
        logging.getLogger(logger_name).addFilter(warning_filter)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    samples = read_samples(corpus_path, args.language_config)
    if args.limit:
        samples = samples[: args.limit]

    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.dtype]

    synchronize(torch, args.device)
    load_start = time.perf_counter()
    recognizer = Qwen3ASRModel.from_pretrained(
        str(model_path),
        dtype=dtype,
        device_map=args.device,
        max_inference_batch_size=1,
        max_new_tokens=args.max_new_tokens,
    )
    synchronize(torch, args.device)
    model_load_ms = (time.perf_counter() - load_start) * 1000.0

    warmup_ms = 0.0
    warmup_language = (
        samples[0]["language"] if args.language_from_manifest else args.language
    )
    for _ in range(args.warmups):
        synchronize(torch, args.device)
        warmup_start = time.perf_counter()
        waveform, _ = load_audio(samples[0]["audio"], soundfile, numpy)
        recognizer.transcribe(
            audio=(waveform, 16000),
            language=warmup_language,
            return_time_stamps=False,
        )
        synchronize(torch, args.device)
        warmup_ms += (time.perf_counter() - warmup_start) * 1000.0

    failures = 0
    with output_path.open("x", encoding="utf-8", newline="\n") as output:
        for sample in samples:
            synchronize(torch, args.device)
            sample_start = time.perf_counter()
            try:
                audio_load_start = time.perf_counter()
                waveform, audio_seconds = load_audio(
                    sample["audio"],
                    soundfile,
                    numpy,
                )
                audio_load_ms = (time.perf_counter() - audio_load_start) * 1000.0
                inference_start = time.perf_counter()
                results = recognizer.transcribe(
                    audio=(waveform, 16000),
                    language=(
                        sample["language"]
                        if args.language_from_manifest
                        else args.language
                    ),
                    return_time_stamps=False,
                )
                synchronize(torch, args.device)
                if len(results) != 1:
                    raise RuntimeError(
                        f"Expected one transcription result, got {len(results)}"
                    )
                result = results[0]
                inference_ms = (time.perf_counter() - inference_start) * 1000.0
                elapsed_ms = (time.perf_counter() - sample_start) * 1000.0
                record = {
                    "status": "ok",
                    "engine": "qwen3-asr-official-transformers",
                    "reference_revision": reference_revision,
                    "model": model_path.name,
                    "language_config": sample["language_config"],
                    "language": sample["language"],
                    "prompt_language": (
                        sample["language"]
                        if args.language_from_manifest
                        else args.language
                    ),
                    "sentence_id": sample["sentence_id"],
                    "reference": sample["reference"],
                    "hypothesis": result.text,
                    "detected_language": result.language,
                    "elapsed_ms": elapsed_ms,
                    "audio_load_ms": audio_load_ms,
                    "inference_ms": inference_ms,
                    "audio_seconds": audio_seconds,
                    "rtf": elapsed_ms / (audio_seconds * 1000.0),
                    "model_load_ms": model_load_ms,
                    "warmup_ms": warmup_ms,
                    "warmups": args.warmups,
                    "threads": args.threads,
                    "device": args.device,
                    "device_name": device_name,
                    "dtype": args.dtype,
                    "python_version": platform.python_version(),
                    "torch_version": torch.__version__,
                    "transformers_version": transformers.__version__,
                    "cuda_version": torch.version.cuda,
                    "max_new_tokens": args.max_new_tokens,
                }
            except Exception as error:
                failures += 1
                record = {
                    "status": "error",
                    "engine": "qwen3-asr-official-transformers",
                    "reference_revision": reference_revision,
                    "model": model_path.name,
                    "language_config": sample["language_config"],
                    "sentence_id": sample["sentence_id"],
                    "reference": sample["reference"],
                    "hypothesis": "",
                    "error": f"{type(error).__name__}: {error}",
                }
                print(
                    f"{sample['sentence_id']}: {record['error']}",
                    file=sys.stderr,
                )

            output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()

    print(
        f"Processed {len(samples)} samples; failures: {failures}; "
        f"model load: {model_load_ms:.1f} ms; output: {output_path}"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, FileExistsError, ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"benchmark_qwen3_asr_official: {error}", file=sys.stderr)
        raise SystemExit(2)
