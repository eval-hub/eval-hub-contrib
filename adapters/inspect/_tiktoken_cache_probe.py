"""Check staged tiktoken encodings in a fresh process with local reads only."""

import sys
from pathlib import Path
from unittest.mock import patch

import tiktoken
from tiktoken import load


def main(test_data_dir: Path, encodings: list[str]) -> None:
    def open_cache_file(path: str, mode: str, **kwargs):
        cache_file = Path(path).resolve(strict=True)
        if mode != "rb" or not cache_file.is_relative_to(test_data_dir) or not cache_file.is_file():
            raise ValueError(f"cache entry must be a regular file under {test_data_dir}")
        return cache_file.open(mode, **kwargs)

    # Tiktoken handles cache naming and checksum verification. Block its
    # fallback read and the attempted deletion of a corrupt cache entry.
    with (
        patch.object(load, "open", open_cache_file, create=True),
        patch.object(load.os, "remove", side_effect=PermissionError),
        patch.object(load, "read_file", side_effect=ValueError("missing or corrupt cache entry")),
    ):
        for encoding in encodings:
            try:
                tiktoken.get_encoding(encoding)
            except (OSError, RuntimeError, ValueError) as exc:
                sys.exit(f"{encoding}: {exc}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
