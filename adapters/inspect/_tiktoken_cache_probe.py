"""Check staged tiktoken encodings in a fresh process with local reads only."""

import sys
from collections.abc import Iterable
from pathlib import Path
from unittest.mock import patch

import tiktoken
from inspect_ai.model._model_info import _get_model_info_direct
from tiktoken import load, model


def required_encodings(models: Iterable[str]) -> dict[str, str | None]:
    """Map each required encoding to the routed model that needs it, if any."""
    encodings: dict[str, str | None] = {"o200k_base": None, "cl100k_base": None}
    for spec in models:
        provider, _, name = spec.partition("/")
        # Inspect's OpenAI provider selects tiktoken encodings by model family.
        # Its generic token counter already uses the baseline o200k_base.
        if provider != "openai":
            continue
        service, separator, service_model = name.partition("/")
        wire_name = service_model if separator and service in {"azure", "bedrock"} else name
        family = wire_name
        # Match Inspect's model-family lookup without constructing an API client.
        for identifier in (name, f"openai/{wire_name}"):
            info = _get_model_info_direct(identifier)
            if info and info.family:
                family = info.family
                break
        try:
            encoding = model.encoding_name_for_model(family)
        except KeyError:
            # Inspect falls back to o200k_base for a name tiktoken doesn't know.
            continue
        encodings.setdefault(encoding, spec)
    return encodings


def validate_cache(test_data_dir: Path, encodings: dict[str, str | None]) -> None:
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
        for encoding, spec in encodings.items():
            try:
                tiktoken.get_encoding(encoding)
            except (OSError, RuntimeError, ValueError) as exc:
                label = f"{encoding} (required by {spec})" if spec else encoding
                sys.exit(f"{label}: {exc}")


if __name__ == "__main__":
    validate_cache(Path(sys.argv[1]), required_encodings(sys.argv[2:]))
