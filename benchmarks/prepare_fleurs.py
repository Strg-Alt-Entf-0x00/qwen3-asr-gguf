#!/usr/bin/env python3
"""Prepare selected FLEURS test languages as a shared mono 16 kHz WAV corpus."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path, PurePosixPath
from typing import Any


LANGUAGES = {
    "de_de": "German",
    "es_419": "Spanish",
    "cmn_hans_cn": "Chinese",
    "ja_jp": "Japanese",
    "ar_eg": "Arabic",
    "fr_fr": "French",
    "hi_in": "Hindi",
    "ru_ru": "Russian",
    "ko_kr": "Korean",
}
DATASET_LANGUAGE_NAMES = {
    "de_de": "German",
    "es_419": "Spanish",
    "cmn_hans_cn": "Mandarin Chinese",
    "ja_jp": "Japanese",
    "ar_eg": "Arabic",
    "fr_fr": "French",
    "hi_in": "Hindi",
    "ru_ru": "Russian",
    "ko_kr": "Korean",
}
DEFAULT_LANGUAGE_CONFIGS = tuple(LANGUAGES)
DATASET_API = "https://huggingface.co/api/datasets/google/fleurs/parquet"
DATASET_NAME = "google/fleurs"
SAMPLE_RATE = 16000
DEFAULT_DATA_ROOT = (
    Path(__file__).resolve().parents[1]
    / ".builds"
    / "benchmark-data"
    / "fleurs"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_parquet(url: str, destination: Path) -> None:
    temporary_path = destination.with_name(
        f".{destination.name}.{uuid.uuid4().hex}.tmp"
    )
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "qwen3-asr-benchmark/1"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            with temporary_path.open("xb") as output:
                shutil.copyfileobj(response, output)
        os.replace(temporary_path, destination)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def fetch_test_parquets(
    language_config: str,
    cache_root: Path,
) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as parquet
    except ImportError as error:
        raise RuntimeError(
            "pyarrow is required to prepare FLEURS. Install it in the benchmark "
            "Python environment with `python -m pip install pyarrow`."
        ) from error

    cache_root.mkdir(parents=True, exist_ok=True)
    api_url = f"{DATASET_API}/{language_config}"
    request = urllib.request.Request(
        api_url,
        headers={"User-Agent": "qwen3-asr-benchmark/1"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        split_files = json.load(response).get("test")
    if not isinstance(split_files, list) or not split_files:
        raise RuntimeError(
            f"FLEURS did not return test Parquet files for {language_config}"
        )

    sources = []
    for index, url in enumerate(split_files):
        if not isinstance(url, str) or not url.startswith("https://huggingface.co/"):
            raise RuntimeError(f"Unexpected FLEURS Parquet URL: {url!r}")
        parquet_path = cache_root / f"{language_config}-test-{index:03d}.parquet"
        if not parquet_path.exists():
            print(f"Downloading FLEURS {language_config} test split: {url}")
            download_parquet(url, parquet_path)
        metadata = parquet.read_metadata(parquet_path)
        if metadata.num_rows < 1:
            raise RuntimeError(f"FLEURS Parquet file is empty: {parquet_path}")
        sources.append(
            {
                "url": url,
                "file": parquet_path.name,
                "sha256": sha256_file(parquet_path),
                "rows": metadata.num_rows,
            }
        )
    return sources


def read_language_samples(
    language_config: str,
    sources: list[dict[str, Any]],
    cache_root: Path,
    output_root: Path,
) -> list[list[str]]:
    try:
        import pyarrow.parquet as parquet
        import soundfile as sf
    except ImportError as error:
        raise RuntimeError(
            "pyarrow and soundfile are required to prepare the FLEURS corpus."
        ) from error

    seen_ids: set[str] = set()
    records = []
    for source in sources:
        parquet_path = cache_root / source["file"]
        parquet_file = parquet.ParquetFile(parquet_path)
        for batch in parquet_file.iter_batches(
            columns=[
                "id",
                "audio",
                "raw_transcription",
                "transcription",
                "language",
            ],
            batch_size=32,
        ):
            for row in batch.to_pylist():
                raw_id = row.get("id")
                if raw_id is None:
                    raise RuntimeError(
                        f"FLEURS sample has no ID in {parquet_path.name}"
                    )
                audio = row.get("audio")
                audio_bytes = audio.get("bytes") if isinstance(audio, dict) else None
                if not isinstance(audio_bytes, bytes) or not audio_bytes:
                    raise RuntimeError(
                        f"FLEURS sample {language_config}-{raw_id} has no embedded audio"
                    )
                audio_source_path = audio.get("path") if isinstance(audio, dict) else None
                audio_file_name = (
                    PurePosixPath(audio_source_path).name
                    if isinstance(audio_source_path, str)
                    else ""
                )
                if not audio_file_name.endswith(".wav"):
                    raise RuntimeError(
                        f"FLEURS sample {language_config}-{raw_id} has an invalid audio path"
                    )
                audio_id = Path(audio_file_name).stem
                sentence_id = f"{language_config}-{audio_id}"
                if sentence_id in seen_ids:
                    raise RuntimeError(
                        f"Duplicate FLEURS audio sample ID: {sentence_id}"
                    )
                seen_ids.add(sentence_id)

                reference = row.get("raw_transcription") or row.get("transcription")
                if not isinstance(reference, str) or not reference.strip():
                    raise RuntimeError(
                        f"FLEURS sample has no transcript: {sentence_id}"
                    )
                if any(character in reference for character in "\t\r\n"):
                    raise RuntimeError(
                        f"FLEURS transcript contains a manifest delimiter: {sentence_id}"
                    )
                if row.get("language") != DATASET_LANGUAGE_NAMES[language_config]:
                    raise RuntimeError(
                        f"Unexpected FLEURS language for {sentence_id}: "
                        f"{row.get('language')!r}"
                    )

                audio_data, sample_rate = sf.read(
                    io.BytesIO(audio_bytes),
                    dtype="float32",
                    always_2d=True,
                )
                if (
                    sample_rate != SAMPLE_RATE
                    or audio_data.ndim != 2
                    or audio_data.shape[1] != 1
                    or audio_data.shape[0] == 0
                    or not audio_data.any()
                ):
                    raise RuntimeError(
                        f"Expected non-silent mono 16 kHz audio: {sentence_id}"
                    )

                relative_audio = Path("audio") / language_config / audio_file_name
                output_audio = output_root / relative_audio
                output_audio.parent.mkdir(parents=True, exist_ok=True)
                sf.write(
                    output_audio,
                    audio_data[:, 0],
                    SAMPLE_RATE,
                    format="WAV",
                    subtype="PCM_16",
                )
                records.append(
                    [
                        language_config,
                        LANGUAGES[language_config],
                        sentence_id,
                        relative_audio.as_posix(),
                        reference.strip(),
                    ]
                )
    if not records:
        raise RuntimeError(f"No FLEURS test samples found for {language_config}")
    return records


def corpus_is_complete(corpus_root: Path, language_configs: tuple[str, ...]) -> bool:
    info_path = corpus_root / "dataset-info.json"
    manifest_path = corpus_root / "manifest.tsv"
    if not info_path.is_file() or not manifest_path.is_file():
        return False
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if (
        tuple(info.get("language_configs", [])) != language_configs
        or info.get("audio_conversion") != "float32 source to PCM16 WAV"
        or info.get("manifest_ordering")
        != "round-robin by language; ascending SHA-256(sentence_id) within each language"
    ):
        return False
    with manifest_path.open("r", encoding="utf-8", newline="") as manifest:
        rows = list(csv.DictReader(manifest, delimiter="\t"))
    if not rows or any(row["language_config"] not in language_configs for row in rows):
        return False
    counts = {}
    for row in rows:
        counts[row["language_config"]] = counts.get(row["language_config"], 0) + 1
    if counts != info.get("language_counts"):
        return False
    return all(
        bool(row.get("audio")) and (corpus_root / row["audio"]).is_file()
        for row in rows
    )


def prepare_corpus(data_root: Path, language_configs: tuple[str, ...]) -> None:
    try:
        import pyarrow.parquet  # noqa: F401
        import soundfile  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            "FLEURS preparation requires pyarrow and soundfile. Install them in "
            "the benchmark Python environment."
        ) from error

    cache_root = data_root / "parquet-cache"
    corpus_root = data_root / "test-wav"
    if corpus_root.exists():
        if corpus_is_complete(corpus_root, language_configs):
            print(f"Using prepared FLEURS corpus: {corpus_root}")
            return
        raise RuntimeError(
            f"Existing FLEURS corpus is incomplete or has different languages: "
            f"{corpus_root}"
        )

    sources_by_language = {
        language_config: fetch_test_parquets(language_config, cache_root)
        for language_config in language_configs
    }

    corpus_root.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = corpus_root.with_name(
        f".{corpus_root.name}.{uuid.uuid4().hex}.tmp"
    )
    temporary_root.mkdir()
    try:
        counts = {}
        rows_by_language = {}
        for language_config in language_configs:
            language_rows = read_language_samples(
                language_config,
                sources_by_language[language_config],
                cache_root,
                temporary_root,
            )
            counts[language_config] = len(language_rows)
            language_rows.sort(
                key=lambda row: hashlib.sha256(row[2].encode("utf-8")).digest()
            )
            rows_by_language[language_config] = language_rows
        manifest_rows = []
        for sample_index in range(max(counts.values())):
            for language_config in language_configs:
                language_rows = rows_by_language[language_config]
                if sample_index < len(language_rows):
                    manifest_rows.append(language_rows[sample_index])
        with (temporary_root / "manifest.tsv").open(
            "x",
            encoding="utf-8",
            newline="",
        ) as manifest:
            writer = csv.writer(manifest, delimiter="\t", lineterminator="\n")
            writer.writerow(
                ["language_config", "language", "sentence_id", "audio", "text"]
            )
            writer.writerows(manifest_rows)

        dataset_info = {
            "dataset": DATASET_NAME,
            "split": "test",
            "license": "CC BY 4.0",
            "attribution": "Google FLEURS / XTREME-S",
            "source": DATASET_API,
            "language_configs": list(language_configs),
            "dataset_language_names": DATASET_LANGUAGE_NAMES,
            "prompt_languages": LANGUAGES,
            "manifest_ordering": (
                "round-robin by language; ascending SHA-256(sentence_id) "
                "within each language"
            ),
            "language_counts": counts,
            "sample_rate_hz": SAMPLE_RATE,
            "audio_format": "mono PCM16 WAV",
            "audio_conversion": "float32 source to PCM16 WAV",
            "sample_id_source": "unique FLEURS audio filename",
            "parquet_sources": sources_by_language,
        }
        (temporary_root / "dataset-info.json").write_text(
            json.dumps(dataset_info, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_root, corpus_root)
    finally:
        if temporary_root.exists():
            shutil.rmtree(temporary_root)
    print(f"Prepared FLEURS corpus: {corpus_root}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="directory for cached Parquet files and the prepared WAV corpus",
    )
    parser.add_argument(
        "--language-config",
        action="append",
        choices=tuple(LANGUAGES),
        dest="language_configs",
        help="FLEURS language configuration; may be supplied multiple times",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    language_configs = tuple(args.language_configs or DEFAULT_LANGUAGE_CONFIGS)
    if len(set(language_configs)) != len(language_configs):
        print("prepare_fleurs: duplicate language configuration", file=sys.stderr)
        return 2
    try:
        prepare_corpus(args.data_root.resolve(), language_configs)
    except (
        OSError,
        RuntimeError,
        urllib.error.URLError,
        ValueError,
    ) as error:
        print(f"prepare_fleurs: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
