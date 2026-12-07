"""Exercise cache validation with the container's pinned tiktoken library."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("entry", ["valid", "missing", "corrupt", "outside_mount"])
def test_tiktoken_cache_probe_uses_read_only_staged_data(tmp_path, entry):
    # Register a tiny encoding whose fallback is a local file. A regression
    # that allows the fallback can be detected without allowing HTTP in tests.
    fallback = tmp_path / "source.tiktoken"
    vocabulary = b"YQ== 0\n"
    fallback.write_bytes(vocabulary)
    test_data = tmp_path / "test_data"
    cache_dir = test_data / "tiktoken"
    cache_dir.mkdir(parents=True)
    key = hashlib.sha1(str(fallback).encode()).hexdigest()
    cached_file = cache_dir / key
    if entry == "valid":
        cached_file.write_bytes(vocabulary)
    elif entry == "corrupt":
        cached_file.write_bytes(b"corrupt")
    elif entry == "outside_mount":
        cached_file.symlink_to(fallback)

    extension = tmp_path / "tiktoken_ext"
    extension.mkdir()
    (extension / "cache_probe_fixture.py").write_text(f"""
from tiktoken.load import load_tiktoken_bpe

def encoding():
    return dict(
        name="cache_probe_fixture",
        pat_str=".",
        mergeable_ranks=load_tiktoken_bpe({str(fallback)!r}, {hashlib.sha256(vocabulary).hexdigest()!r}),
        special_tokens={{}},
    )

ENCODING_CONSTRUCTORS = {{"cache_probe_fixture": encoding}}
""")
    probe = Path(__file__).resolve().parents[1] / "_tiktoken_cache_probe.py"
    result = subprocess.run(
        [sys.executable, str(probe), str(test_data.resolve()), "cache_probe_fixture"],
        env=dict(os.environ, PYTHONPATH=str(tmp_path), TIKTOKEN_CACHE_DIR=str(cache_dir)),
        capture_output=True,
        text=True,
        timeout=15,
    )
    if entry == "valid":
        assert result.returncode == 0, result.stderr
    elif entry == "outside_mount":
        assert result.returncode != 0
        assert "cache entry must be a regular file under" in result.stderr
    else:
        assert result.returncode != 0
        assert "cache_probe_fixture: missing or corrupt cache entry" in result.stderr
        if entry == "corrupt":
            assert cached_file.read_bytes() == b"corrupt"
        else:
            assert not cached_file.exists()
