#!/usr/bin/env python3
"""Compare benchmark JSONL runs using shared samples, WER, and latency metrics."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import unicodedata
from pathlib import Path
from typing import Any


NO_SPACE_LANGUAGE_CONFIGS = {"cmn_hans_cn", "ja_jp", "yue_hant_hk"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        metavar="LABEL=JSONL",
        help="benchmark run; may be supplied more than once",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    labels: set[str] = set()
    parsed_runs: list[tuple[str, Path]] = []
    for value in args.run:
        label, separator, path = value.partition("=")
        if not separator or not label or not path or label in labels:
            parser.error(f"invalid or duplicate --run value: {value!r}")
        labels.add(label)
        parsed_runs.append((label, Path(path)))
    args.runs = parsed_runs
    return args


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(
        character
        for character in normalized
        if not unicodedata.category(character).startswith("P")
    )


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for reference_index, reference_unit in enumerate(reference, start=1):
        current = [reference_index]
        for hypothesis_index, hypothesis_unit in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[hypothesis_index] + 1,
                    previous[hypothesis_index - 1]
                    + (reference_unit != hypothesis_unit),
                )
            )
        previous = current
    return previous[-1]


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    reference_words = normalize_text(reference).split()
    hypothesis_words = normalize_text(hypothesis).split()
    return edit_distance(reference_words, hypothesis_words), len(reference_words)


def character_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    reference_characters = [
        character
        for character in normalize_text(reference)
        if not character.isspace()
    ]
    hypothesis_characters = [
        character
        for character in normalize_text(hypothesis)
        if not character.isspace()
    ]
    return (
        edit_distance(reference_characters, hypothesis_characters),
        len(reference_characters),
    )


def read_run(path: Path) -> dict[str, dict[str, Any]]:
    entries: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: JSON record must be an object")
            sentence_id = record.get("sentence_id")
            if not isinstance(sentence_id, str) or not sentence_id or sentence_id in entries:
                raise ValueError(
                    f"{path}:{line_number}: missing or duplicate sentence_id"
                )
            if record.get("status") not in {"ok", "error"}:
                raise ValueError(f"{path}:{line_number}: invalid result status")
            for field in ("reference", "hypothesis"):
                if not isinstance(record.get(field), str):
                    raise ValueError(
                        f"{path}:{line_number}: missing or invalid {field}"
                    )
            if record["status"] == "ok" and any(
                field not in record
                for field in ("elapsed_ms", "audio_seconds", "model_load_ms")
            ):
                raise ValueError(f"{path}:{line_number}: successful result lacks timing data")
            entries[sentence_id] = record
    if not entries:
        raise ValueError(f"Benchmark run is empty: {path}")
    return entries


def percentile(values: list[float], percentile_value: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(percentile_value * len(ordered)) - 1)
    return ordered[index]


def summarize_run(
    label: str,
    entries: dict[str, dict[str, Any]],
    expected_ids: set[str],
) -> dict[str, Any]:
    if set(entries) != expected_ids:
        missing = sorted(expected_ids - set(entries))
        extra = sorted(set(entries) - expected_ids)
        raise ValueError(
            f"Run {label!r} has different sample IDs "
            f"(missing={missing[:5]}, extra={extra[:5]})"
        )

    failures = [record for record in entries.values() if record["status"] != "ok"]
    successful = [record for record in entries.values() if record["status"] == "ok"]
    invalid_utf8_hypotheses = sum(
        record.get("hypothesis_utf8_valid") is False for record in successful
    )
    edits = 0
    reference_words = 0
    character_edits = 0
    reference_characters = 0
    latencies: list[float] = []
    total_audio_seconds = 0.0
    total_elapsed_ms = 0.0
    sample_rtfs: list[float] = []
    stage_fields = (
        "audio_load_ms",
        "mel_ms",
        "audio_encode_ms",
        "text_decode_ms",
        "other_inference_ms",
        "inference_ms",
    )
    stage_samples: dict[str, list[float]] = {}
    tokens_generated = 0
    has_token_counts = bool(successful) and "tokens_generated" in successful[0]
    language_entries: dict[str, list[dict[str, Any]]] = {}
    for record in entries.values():
        language_config = record.get("language_config") or "unknown"
        language_entries.setdefault(language_config, []).append(record)

    for record in successful:
        for field in stage_fields:
            if field in record:
                stage_value = float(record[field])
                if not math.isfinite(stage_value) or stage_value < 0:
                    raise ValueError(f"Run {label!r} contains invalid {field}")
                stage_samples.setdefault(field, []).append(stage_value)
        edit_count, word_count = word_errors(
            record["reference"],
            record["hypothesis"],
        )
        edits += edit_count
        reference_words += word_count
        character_edit_count, character_count = character_errors(
            record["reference"],
            record["hypothesis"],
        )
        character_edits += character_edit_count
        reference_characters += character_count
        elapsed_ms = float(record["elapsed_ms"])
        audio_seconds = float(record["audio_seconds"])
        if (
            not math.isfinite(elapsed_ms)
            or not math.isfinite(audio_seconds)
            or elapsed_ms < 0
            or audio_seconds <= 0
        ):
            raise ValueError(f"Run {label!r} contains invalid timing values")
        latencies.append(elapsed_ms)
        sample_rtfs.append(elapsed_ms / (audio_seconds * 1000.0))
        total_audio_seconds += audio_seconds
        total_elapsed_ms += elapsed_ms
        if has_token_counts:
            token_count = record.get("tokens_generated")
            if not isinstance(token_count, int) or token_count < 0:
                raise ValueError(f"Run {label!r} contains an invalid token count")
            tokens_generated += token_count

    for field, values in stage_samples.items():
        if len(values) != len(successful):
            raise ValueError(f"Run {label!r} has incomplete {field} measurements")

    per_language = []
    for language_config, records in sorted(language_entries.items()):
        language_successes = [
            record for record in records if record["status"] == "ok"
        ]
        language_failures = len(records) - len(language_successes)
        language_invalid_utf8_hypotheses = sum(
            record.get("hypothesis_utf8_valid") is False
            for record in language_successes
        )
        language_word_edits = 0
        language_reference_words = 0
        language_character_edits = 0
        language_reference_characters = 0
        language_latencies = []
        language_elapsed_ms = 0.0
        language_audio_seconds = 0.0
        language_stages: dict[str, list[float]] = {}
        language_name = next(
            (
                record.get("language")
                for record in records
                if record.get("language")
            ),
            None,
        )
        for record in language_successes:
            word_edit_count, word_count = word_errors(
                record["reference"],
                record["hypothesis"],
            )
            language_word_edits += word_edit_count
            language_reference_words += word_count
            character_edit_count, character_count = character_errors(
                record["reference"],
                record["hypothesis"],
            )
            language_character_edits += character_edit_count
            language_reference_characters += character_count
            elapsed_ms = float(record["elapsed_ms"])
            audio_seconds = float(record["audio_seconds"])
            language_latencies.append(elapsed_ms)
            language_elapsed_ms += elapsed_ms
            language_audio_seconds += audio_seconds
            for field in stage_fields:
                if field in record:
                    language_stages.setdefault(field, []).append(float(record[field]))

        is_no_space_language = language_config in NO_SPACE_LANGUAGE_CONFIGS
        language_wer = (
            language_word_edits / language_reference_words
            if language_reference_words and not is_no_space_language
            else None
        )
        language_cer = (
            language_character_edits / language_reference_characters
            if language_reference_characters
            else None
        )
        per_language.append(
            {
                "language_config": language_config,
                "language": language_name,
                "primary_metric": "cer" if is_no_space_language else "wer",
                "primary_score": language_cer if is_no_space_language else language_wer,
                "samples": len(records),
                "successful_samples": len(language_successes),
                "failed_samples": language_failures,
                "hypotheses_with_invalid_utf8": language_invalid_utf8_hypotheses,
                "word_errors": (
                    None if is_no_space_language else language_word_edits
                ),
                "reference_words": (
                    None if is_no_space_language else language_reference_words
                ),
                "wer": language_wer,
                "character_errors": language_character_edits,
                "reference_characters": language_reference_characters,
                "cer": language_cer,
                "mean_latency_ms": (
                    statistics.mean(language_latencies)
                    if language_latencies
                    else None
                ),
                "median_latency_ms": (
                    statistics.median(language_latencies)
                    if language_latencies
                    else None
                ),
                "p95_latency_ms": (
                    percentile(language_latencies, 0.95)
                    if language_latencies
                    else None
                ),
                "aggregate_rtf": (
                    language_elapsed_ms / (language_audio_seconds * 1000.0)
                    if language_audio_seconds
                    else None
                ),
                "stage_timings_ms": {
                    field: {
                        "mean": statistics.mean(values),
                        "median": statistics.median(values),
                        "p95": percentile(values, 0.95),
                    }
                    for field, values in language_stages.items()
                },
            }
        )

    contains_no_space_language = any(
        language_config in NO_SPACE_LANGUAGE_CONFIGS
        for language_config in language_entries
    )
    meaningful_language_wers = [
        metric["wer"]
        for metric in per_language
        if metric["wer"] is not None
    ]
    language_cers = [
        metric["cer"]
        for metric in per_language
        if metric["cer"] is not None
    ]
    primary_metric = (
        per_language[0]["primary_metric"]
        if len(per_language) == 1
        else "per_language"
    )
    primary_score = (
        per_language[0]["primary_score"]
        if len(per_language) == 1
        else None
    )

    return {
        "label": label,
        "primary_metric": primary_metric,
        "primary_score": primary_score,
        "engine": successful[0].get("engine") if successful else None,
        "benchmark_version": (
            successful[0].get("benchmark_version") if successful else None
        ),
        "samples": len(entries),
        "successful_samples": len(successful),
        "failed_samples": len(failures),
        "hypotheses_with_invalid_utf8": invalid_utf8_hypotheses,
        "word_errors": None if contains_no_space_language else edits,
        "reference_words": None if contains_no_space_language else reference_words,
        "wer": (
            edits / reference_words
            if reference_words and not contains_no_space_language
            else None
        ),
        "macro_wer_space_delimited_languages": (
            statistics.mean(meaningful_language_wers)
            if meaningful_language_wers
            else None
        ),
        "character_errors": character_edits,
        "reference_characters": reference_characters,
        "cer": (
            character_edits / reference_characters
            if reference_characters
            else None
        ),
        "macro_cer": statistics.mean(language_cers) if language_cers else None,
        "language_metrics": per_language,
        "mean_latency_ms": statistics.mean(latencies) if latencies else None,
        "median_latency_ms": statistics.median(latencies) if latencies else None,
        "p95_latency_ms": percentile(latencies, 0.95) if latencies else None,
        "mean_sample_rtf": statistics.mean(sample_rtfs) if sample_rtfs else None,
        "aggregate_rtf": (
            total_elapsed_ms / (total_audio_seconds * 1000.0)
            if total_audio_seconds
            else None
        ),
        "stage_timings_ms": {
            field: {
                "mean": statistics.mean(values),
                "median": statistics.median(values),
                "p95": percentile(values, 0.95),
            }
            for field, values in stage_samples.items()
        },
        "tokens_generated_total": tokens_generated if has_token_counts else None,
        "decode_tokens_per_second": (
            tokens_generated * 1000.0 / sum(stage_samples["text_decode_ms"])
            if has_token_counts
            and stage_samples.get("text_decode_ms")
            and sum(stage_samples["text_decode_ms"]) > 0
            else None
        ),
        "model_load_ms": (
            float(successful[0]["model_load_ms"]) if successful else None
        ),
        "backend": successful[0].get("backend") if successful else None,
        "device": successful[0].get("device") if successful else None,
        "device_name": successful[0].get("device_name") if successful else None,
        "dtype": successful[0].get("dtype") if successful else None,
        "model": successful[0].get("model") if successful else None,
        "reference_revision": (
            successful[0].get("reference_revision") if successful else None
        ),
        "ggml_revision": successful[0].get("ggml_revision") if successful else None,
        "python_version": successful[0].get("python_version") if successful else None,
        "torch_version": successful[0].get("torch_version") if successful else None,
        "transformers_version": (
            successful[0].get("transformers_version") if successful else None
        ),
        "cuda_version": successful[0].get("cuda_version") if successful else None,
    }


def main() -> int:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"Summary output already exists: {args.output}")
    if not args.output.parent.is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {args.output.parent}")

    loaded_runs = [(label, path, read_run(path)) for label, path in args.runs]
    reference_run = loaded_runs[0][2]
    expected_ids = set(reference_run)
    expected_references: dict[str, str] = {}
    for label, _, entries in loaded_runs:
        for sentence_id, record in entries.items():
            reference = record.get("reference")
            if reference is None:
                continue
            previous_reference = expected_references.setdefault(sentence_id, reference)
            if previous_reference != reference:
                raise ValueError(
                    f"Run {label!r} has a different reference for {sentence_id}"
                )

    summaries = [
        summarize_run(label, entries, expected_ids)
        for label, _, entries in loaded_runs
    ]
    report = {
        "metric": (
            "WER for whitespace-delimited languages and CER for Chinese and "
            "Japanese; both normalized with NFKC and case-folding"
        ),
        "normalization": (
            "NFKC and case-folding; punctuation removed for WER; punctuation and "
            "whitespace removed for CER"
        ),
        "runs": [
            {"label": label, "results": str(path.resolve()), **summary}
            for (label, path, _), summary in zip(loaded_runs, summaries)
        ],
    }
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(
        "label | backend/device | primary metric | WER | CER | mean ms | "
        "p95 ms | aggregate RTF | failures | invalid UTF-8"
    )
    for summary in summaries:
        device = summary["backend"] or summary["device"] or "unknown"
        wer = "n/a" if summary["wer"] is None else f"{summary['wer']:.4f}"
        mean = (
            "n/a"
            if summary["mean_latency_ms"] is None
            else f"{summary['mean_latency_ms']:.1f}"
        )
        p95 = (
            "n/a"
            if summary["p95_latency_ms"] is None
            else f"{summary['p95_latency_ms']:.1f}"
        )
        rtf = (
            "n/a"
            if summary["aggregate_rtf"] is None
            else f"{summary['aggregate_rtf']:.4f}"
        )
        cer = "n/a" if summary["cer"] is None else f"{summary['cer']:.4f}"
        print(
            f"{summary['label']} | {device} | {summary['primary_metric']} | "
            f"{wer} | {cer} | {mean} | {p95} | {rtf} | "
            f"{summary['failed_samples']} | "
            f"{summary['hypotheses_with_invalid_utf8']}"
        )
        for language_metric in summary["language_metrics"]:
            language_score = language_metric["primary_score"]
            formatted_score = (
                "n/a" if language_score is None else f"{language_score:.4f}"
            )
            print(
                f"  {language_metric['language_config']}: "
                f"{language_metric['primary_metric']}={formatted_score}; "
                f"mean={language_metric['mean_latency_ms']:.1f} ms; "
                f"p95={language_metric['p95_latency_ms']:.1f} ms; "
                f"failures={language_metric['failed_samples']}; "
                f"invalid_utf8={language_metric['hypotheses_with_invalid_utf8']}"
                if language_metric["mean_latency_ms"] is not None
                else f"  {language_metric['language_config']}: "
                f"{language_metric['primary_metric']}={formatted_score}; "
                f"failures={language_metric['failed_samples']}; "
                f"invalid_utf8={language_metric['hypotheses_with_invalid_utf8']}"
            )
        if summary["stage_timings_ms"]:
            stage_means = " | ".join(
                f"{name}={values['mean']:.1f}"
                for name, values in summary["stage_timings_ms"].items()
            )
            print(f"  mean stage ms/sample: {stage_means}")
            if summary["decode_tokens_per_second"] is not None:
                print(
                    f"  generated tokens: {summary['tokens_generated_total']}; "
                    f"decode throughput: {summary['decode_tokens_per_second']:.1f} tokens/s"
                )
    print(f"Summary: {args.output}")
    return 1 if any(summary["failed_samples"] for summary in summaries) else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, FileNotFoundError, OSError, ValueError) as error:
        print(f"summarize_benchmark: {error}", file=sys.stderr)
        raise SystemExit(2)
