#!/usr/bin/env python3
"""Download LibriSpeech test-clean and prepare a deterministic 16 kHz WAV corpus."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
import uuid
from pathlib import Path, PurePosixPath


ARCHIVE_NAME = "test-clean.tar.gz"
ARCHIVE_URL = "https://openslr.trmal.net/resources/12/test-clean.tar.gz"
ARCHIVE_MD5 = "32fa31d27d2e1cad72775fee3f4849a9"
EXPECTED_UTTERANCES = 2620
SAMPLE_RATE = 16000
DEFAULT_DATA_ROOT = (
    Path(__file__).resolve().parents[1]
    / ".builds"
    / "benchmark-data"
    / "librispeech"
)


def md5_file(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_archive(path: Path) -> None:
    if path.exists():
        actual_md5 = md5_file(path)
        if actual_md5 != ARCHIVE_MD5:
            raise RuntimeError(
                f"Existing corpus archive failed its published MD5 check: {path}"
            )
        print(f"Using verified archive: {path}")
        return

    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        print(f"Downloading LibriSpeech test-clean from {ARCHIVE_URL}")
        request = urllib.request.Request(
            ARCHIVE_URL,
            headers={"User-Agent": "qwen3-asr-benchmark/1"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            with temporary_path.open("xb") as destination:
                shutil.copyfileobj(response, destination)

        actual_md5 = md5_file(temporary_path)
        if actual_md5 != ARCHIVE_MD5:
            raise RuntimeError(
                "Downloaded LibriSpeech archive failed the OpenSLR MD5 check: "
                f"expected {ARCHIVE_MD5}, got {actual_md5}"
            )
        os.replace(temporary_path, path)
        print(f"Verified archive: {path}")
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def safe_extract_archive(archive_path: Path, destination: Path) -> None:
    destination_root = destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)

    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive:
            member_name = member.name
            if "\\" in member_name:
                raise RuntimeError(f"Unsafe archive path: {member_name}")

            relative_path = PurePosixPath(member_name)
            if (
                relative_path.is_absolute()
                or not relative_path.parts
                or ".." in relative_path.parts
                or ":" in relative_path.parts[0]
                or relative_path.parts[0] != "LibriSpeech"
            ):
                raise RuntimeError(f"Unsafe archive path: {member_name}")

            target = destination_root.joinpath(*relative_path.parts).resolve()
            try:
                target.relative_to(destination_root)
            except ValueError as error:
                raise RuntimeError(f"Archive path escapes extraction directory: {member_name}") from error

            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    raise RuntimeError(f"Could not read archive member: {member_name}")
                with source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
            else:
                raise RuntimeError(f"Unsupported archive member type: {member_name}")


def read_transcripts(source_root: Path) -> list[tuple[str, str, Path]]:
    split_root = source_root / "LibriSpeech" / "test-clean"
    if not split_root.is_dir():
        raise RuntimeError(f"LibriSpeech test-clean data is missing from {source_root}")

    samples: list[tuple[str, str, Path]] = []
    seen_ids: set[str] = set()
    transcript_files = sorted(split_root.rglob("*.trans.txt"))
    for transcript_path in transcript_files:
        for line_number, raw_line in enumerate(
            transcript_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            utterance_id, separator, text = raw_line.partition(" ")
            if not separator or not utterance_id or not text:
                raise RuntimeError(
                    f"Malformed transcript at {transcript_path}:{line_number}"
                )
            if utterance_id in seen_ids:
                raise RuntimeError(f"Duplicate LibriSpeech utterance ID: {utterance_id}")
            seen_ids.add(utterance_id)

            audio_path = transcript_path.parent / f"{utterance_id}.flac"
            if not audio_path.is_file():
                raise RuntimeError(f"Missing audio for utterance {utterance_id}")
            samples.append((utterance_id, text, audio_path))

    if len(samples) != EXPECTED_UTTERANCES:
        raise RuntimeError(
            f"Expected {EXPECTED_UTTERANCES} test-clean utterances, found {len(samples)}"
        )
    return sorted(samples, key=lambda sample: sample[0])


def is_prepared_corpus_complete(corpus_root: Path) -> bool:
    manifest_path = corpus_root / "manifest.tsv"
    if not manifest_path.is_file():
        return False

    with manifest_path.open("r", encoding="utf-8", newline="") as manifest:
        rows = list(csv.DictReader(manifest, delimiter="\t"))
    if len(rows) != EXPECTED_UTTERANCES:
        return False
    return all(
        bool(row.get("audio")) and (corpus_root / row["audio"]).is_file()
        for row in rows
    )


def prepare_corpus(source_root: Path, corpus_root: Path) -> None:
    if corpus_root.exists():
        if is_prepared_corpus_complete(corpus_root):
            print(f"Using prepared corpus: {corpus_root}")
            return
        raise RuntimeError(
            f"Incomplete output already exists: {corpus_root}. "
            "Remove that generated directory before retrying."
        )

    try:
        import soundfile as sf
    except ImportError as error:
        raise RuntimeError(
            "The soundfile package is required to convert LibriSpeech FLAC to WAV."
        ) from error

    samples = read_transcripts(source_root)
    corpus_root.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = corpus_root.with_name(
        f".{corpus_root.name}.{uuid.uuid4().hex}.tmp"
    )
    temporary_root.mkdir()
    try:
        manifest_path = temporary_root / "manifest.tsv"
        with manifest_path.open("x", encoding="utf-8", newline="") as manifest:
            writer = csv.writer(manifest, delimiter="\t", lineterminator="\n")
            writer.writerow(
                ["language_config", "language", "sentence_id", "audio", "text"]
            )
            for index, (utterance_id, text, source_audio) in enumerate(samples, start=1):
                info = sf.info(source_audio)
                if info.samplerate != SAMPLE_RATE or info.channels != 1:
                    raise RuntimeError(
                        f"Expected mono {SAMPLE_RATE} Hz audio: {source_audio}"
                    )

                audio, sample_rate = sf.read(
                    source_audio,
                    dtype="int16",
                    always_2d=True,
                )
                if sample_rate != SAMPLE_RATE or audio.shape[1] != 1:
                    raise RuntimeError(
                        f"Unexpected decoded audio format: {source_audio}"
                    )

                relative_audio = Path("audio") / source_audio.relative_to(
                    source_root / "LibriSpeech" / "test-clean"
                ).with_suffix(".wav")
                output_audio = temporary_root / relative_audio
                output_audio.parent.mkdir(parents=True, exist_ok=True)
                sf.write(
                    output_audio,
                    audio[:, 0],
                    SAMPLE_RATE,
                    format="WAV",
                    subtype="PCM_16",
                )
                writer.writerow(
                    [
                        "en_us",
                        "English",
                        utterance_id,
                        relative_audio.as_posix(),
                        text,
                    ]
                )
                if index % 250 == 0 or index == len(samples):
                    print(f"Converted {index}/{len(samples)} utterances")

        metadata = {
            "dataset": "LibriSpeech",
            "split": "test-clean",
            "source": ARCHIVE_URL,
            "archive_md5": ARCHIVE_MD5,
            "license": "CC BY 4.0",
            "sample_rate_hz": SAMPLE_RATE,
            "audio_format": "mono PCM16 WAV",
            "utterances": len(samples),
        }
        (temporary_root / "dataset-info.json").write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_root, corpus_root)
    finally:
        if temporary_root.exists():
            shutil.rmtree(temporary_root)

    print(f"Prepared corpus: {corpus_root}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="directory for the downloaded archive, extracted source, and WAV corpus",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_root = args.data_root.resolve()
    data_root.mkdir(parents=True, exist_ok=True)
    archive_path = data_root / ARCHIVE_NAME
    source_root = data_root / "source"
    corpus_root = data_root / "test-clean-wav"

    try:
        download_archive(archive_path)
        if source_root.exists():
            read_transcripts(source_root)
            print(f"Using extracted source: {source_root}")
        else:
            temporary_source = data_root / f".source.{uuid.uuid4().hex}.tmp"
            try:
                safe_extract_archive(archive_path, temporary_source)
                os.replace(temporary_source, source_root)
            finally:
                if temporary_source.exists():
                    shutil.rmtree(temporary_source)
        prepare_corpus(source_root, corpus_root)
    except (OSError, RuntimeError, tarfile.TarError, urllib.error.URLError) as error:
        print(f"prepare_librispeech_test_clean: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
