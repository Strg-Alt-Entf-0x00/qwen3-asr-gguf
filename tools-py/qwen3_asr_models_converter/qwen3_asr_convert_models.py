#!/usr/bin/env python3
"""Convert downloaded original Qwen checkpoints to GGUF using the bundled Python converter."""

from __future__ import annotations

import argparse
import subprocess
import sys
import uuid
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONVERTER_SCRIPT = Path(__file__).with_name("qwen3_asr_convert_hf_to_gguf.py")
MODELS = {
    "asr-0.6b": (
        "Qwen3-ASR-0.6B",
        "model.safetensors",
        "qwen3-asr-0.6b",
    ),
    "asr-1.7b": (
        "Qwen3-ASR-1.7B",
        "model.safetensors.index.json",
        "qwen3-asr-1.7b",
    ),
    "aligner-0.6b": (
        "Qwen3-ForcedAligner-0.6B",
        "model.safetensors",
        "qwen3-forced-aligner-0.6b",
    ),
}
OUTPUT_TYPES = ("f16", "f32", "q8_0", "q4_1")
SOURCE_FALLBACKS = {
    "asr-1.7b": (("Qwen3-ASR-1.7B-hf", "model.safetensors"),),
}


def convert_model(
    model_id: str,
    source_root: Path,
    output_root: Path,
    output_type: str,
    overwrite: bool,
) -> Path:
    source_directory_name, input_filename, filename_stem = MODELS[model_id]
    source_candidates = (
        (source_directory_name, input_filename),
        *SOURCE_FALLBACKS.get(model_id, ()),
    )
    source_directory = source_root / source_directory_name
    weights = source_directory / input_filename
    for candidate_directory, candidate_filename in source_candidates:
        candidate_root = source_root / candidate_directory
        candidate_weights = candidate_root / candidate_filename
        if candidate_weights.is_file():
            source_directory = candidate_root
            weights = candidate_weights
            break
    else:
        expected_sources = ", ".join(
            str(source_root / directory / filename)
            for directory, filename in source_candidates
        )
        raise FileNotFoundError(
            f"Original checkpoint not found; checked: {expected_sources}. "
            "Download it first with qwen3_asr_download_models_py.bat."
        )

    output_root.mkdir(parents=True, exist_ok=True)
    output = output_root / f"{filename_stem}-{output_type}.gguf"
    if output.exists() and not overwrite:
        raise FileExistsError(f"Output already exists; pass --overwrite to replace it: {output}")

    temporary_output = output.with_name(
        f".{output.stem}.tmp-{uuid.uuid4().hex}{output.suffix}"
    )
    command = [
        sys.executable,
        str(CONVERTER_SCRIPT),
        "--input",
        str(source_directory.resolve()),
        "--output",
        str(temporary_output),
        "--type",
        output_type,
    ]
    try:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)
        if not temporary_output.is_file() or temporary_output.stat().st_size < 4:
            raise RuntimeError(f"Converter did not create a valid output file: {temporary_output}")
        with temporary_output.open("rb") as converted:
            if converted.read(4) != b"GGUF":
                raise RuntimeError(f"Converter output has no GGUF header: {temporary_output}")
        temporary_output.replace(output)
    finally:
        if temporary_output.exists():
            temporary_output.unlink()

    print(f"GGUF ready: {output}")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=(*MODELS, "all"),
        default="all",
        help="original checkpoint to convert (default: all)",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=PROJECT_ROOT / ".models" / "py",
        help="root directory containing downloaded original checkpoints",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / ".models" / "gguf",
        help="directory for converted GGUF files",
    )
    parser.add_argument(
        "--outtype",
        choices=(*OUTPUT_TYPES, "all"),
        default="q8_0",
        help="GGUF tensor type, or all supported types (default: q8_0)",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace existing GGUF files")
    parser.add_argument("--list", action="store_true", help="list model IDs without converting")
    args = parser.parse_args(argv)

    model_ids = tuple(MODELS) if args.model == "all" else (args.model,)
    output_types = OUTPUT_TYPES if args.outtype == "all" else (args.outtype,)
    if args.list:
        for model_id in model_ids:
            directory, _, filename_stem = MODELS[model_id]
            for output_type in output_types:
                print(
                    f"{model_id}: source={args.source_root / directory}, "
                    f"output={args.output_root / (filename_stem + '-' + output_type + '.gguf')}"
                )
        return 0

    if not CONVERTER_SCRIPT.is_file():
        raise FileNotFoundError(f"Python converter script is missing: {CONVERTER_SCRIPT}")

    source_root = args.source_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    for model_id in model_ids:
        for output_type in output_types:
            convert_model(
                model_id,
                source_root,
                output_root,
                output_type,
                args.overwrite,
            )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"qwen3_asr_convert_models.py: error: {error}", file=sys.stderr)
        raise SystemExit(1)
