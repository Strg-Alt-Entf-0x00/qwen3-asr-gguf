#!/usr/bin/env python3
"""Download original Qwen3-ASR and ForcedAligner checkpoints from Hugging Face."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import HfHubHTTPError


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "asr-0.6b": (
        "Qwen/Qwen3-ASR-0.6B",
        "Qwen3-ASR-0.6B",
        "5eb144179a02acc5e5ba31e748d22b0cf3e303b0",
    ),
    "asr-1.7b": (
        "Qwen/Qwen3-ASR-1.7B",
        "Qwen3-ASR-1.7B",
        "7278e1e70fe206f11671096ffdd38061171dd6e5",
    ),
    "aligner-0.6b": (
        "Qwen/Qwen3-ForcedAligner-0.6B",
        "Qwen3-ForcedAligner-0.6B",
        "c7cbfc2048c462b0d63a45797104fc9db3ad62b7",
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_large_file(
    curl: str,
    repo_id: str,
    revision: str,
    relative_path: str,
    destination: Path,
    size: int,
    expected_sha256: str | None,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size == size:
        if expected_sha256 is None or sha256_file(destination) == expected_sha256:
            print(f"Already present: {destination}")
            return

    partial = destination.with_name(f".{destination.name}.incomplete")
    if expected_sha256:
        cache_dir = destination.parent / ".cache" / "huggingface" / "download"
        cached_partials = list(cache_dir.glob(f"*.{expected_sha256}*.incomplete"))
        reusable = [path for path in cached_partials if 0 < path.stat().st_size < size]
        if reusable:
            partial = max(reusable, key=lambda path: path.stat().st_size)
        elif partial.is_file() and partial.stat().st_size >= size:
            partial.unlink()

    if partial.is_file() and partial.stat().st_size == size:
        if expected_sha256 is None or sha256_file(partial) == expected_sha256:
            partial.replace(destination)
            print(f"Downloaded {destination}")
            return

    url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{quote(relative_path, safe='/')}"
    command = [
        curl,
        "--fail",
        "--location",
        "--retry",
        "5",
        "--retry-delay",
        "2",
        "--retry-connrefused",
        "--connect-timeout",
        "30",
        "--speed-time",
        "90",
        "--speed-limit",
        "1024",
    ]
    if partial.is_file() and partial.stat().st_size > 0:
        command.extend(["--continue-at", str(partial.stat().st_size)])
    command.extend(["--output", str(partial), url])
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)

    if not partial.is_file() or partial.stat().st_size != size:
        actual_size = partial.stat().st_size if partial.is_file() else 0
        raise RuntimeError(
            f"Incomplete download for {relative_path}: expected {size} bytes, got {actual_size}"
        )
    if expected_sha256 and sha256_file(partial) != expected_sha256:
        raise RuntimeError(f"SHA-256 mismatch for downloaded file: {relative_path}")

    partial.replace(destination)
    print(f"Downloaded {destination}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=(*MODELS, "all"),
        default="all",
        help="official source checkpoint to download (default: all)",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / ".models" / "py",
        help="directory for original Hugging Face checkpoints",
    )
    parser.add_argument(
        "--revision",
        help="override the pinned Hugging Face revision for every selected model",
    )
    parser.add_argument("--list", action="store_true", help="list model IDs without downloading")
    args = parser.parse_args(argv)

    model_ids = tuple(MODELS) if args.model == "all" else (args.model,)
    if args.list:
        for model_id in model_ids:
            repo_id, directory, revision = MODELS[model_id]
            print(
                f"{model_id}: {repo_id}@{args.revision or revision} "
                f"-> {args.output_root / directory}"
            )
        return 0

    output_root = args.output_root.expanduser().resolve()
    api = HfApi()
    curl = shutil.which("curl.exe") or shutil.which("curl")
    for model_id in model_ids:
        repo_id, directory, pinned_revision = MODELS[model_id]
        model_info = api.model_info(
            repo_id,
            revision=args.revision or pinned_revision,
            files_metadata=True,
        )
        destination = output_root / directory
        siblings = model_info.siblings or []
        large_files = [
            sibling for sibling in siblings
            if sibling.size is not None and sibling.size >= 64 * 1024 * 1024
        ]
        large_names = {sibling.rfilename for sibling in large_files}
        small_files = [
            sibling.rfilename for sibling in siblings
            if sibling.rfilename not in large_names
        ]
        if small_files:
            snapshot_download(
                repo_id=repo_id,
                revision=model_info.sha,
                local_dir=str(destination),
                allow_patterns=small_files,
            )
        for sibling in large_files:
            lfs = getattr(sibling, "lfs", None)
            expected_sha256 = getattr(lfs, "sha256", None)
            if curl is None:
                raise RuntimeError("curl is required to download large model weight files")
            download_large_file(
                curl,
                repo_id,
                model_info.sha,
                sibling.rfilename,
                destination / sibling.rfilename,
                sibling.size,
                expected_sha256,
            )
        print(f"Downloaded {repo_id}@{model_info.sha} -> {destination}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        HfHubHTTPError,
        OSError,
        RuntimeError,
        ValueError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"qwen3_asr_download_models.py: error: {error}", file=sys.stderr)
        raise SystemExit(1)
