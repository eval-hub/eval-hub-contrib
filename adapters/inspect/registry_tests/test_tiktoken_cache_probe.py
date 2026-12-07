"""Exercise cache validation with the container's pinned tiktoken library."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("entry", ["valid", "missing", "corrupt", "outside_mount"])
def test_tiktoken_cache_probe_uses_read_only_staged_data(tmp_path, entry):
    # Use tiny vocabularies whose fallback is a local file. The real tiktoken
    # model mapping and cache loader still run, and a fallback needs no HTTP.
    baseline_names = ("o200k_base", "cl100k_base")
    model_encoding = "p50k_base"
    model = "openai/azure/text-davinci-003"
    vocabulary = b"YQ== 0\n"
    test_data = tmp_path / "test_data"
    cache_dir = test_data / "tiktoken"
    cache_dir.mkdir(parents=True)
    sources = {}
    for name in (*baseline_names, model_encoding):
        fallback = tmp_path / f"{name}.tiktoken"
        fallback.write_bytes(vocabulary)
        sources[name] = str(fallback)
        key = hashlib.sha1(str(fallback).encode()).hexdigest()
        if name in baseline_names:
            (cache_dir / key).write_bytes(vocabulary)
    cached_file = cache_dir / hashlib.sha1(sources[model_encoding].encode()).hexdigest()
    if entry == "valid":
        cached_file.write_bytes(vocabulary)
    elif entry == "corrupt":
        cached_file.write_bytes(b"corrupt")
    elif entry == "outside_mount":
        cached_file.symlink_to(sources[model_encoding])

    probe = Path(__file__).resolve().parents[1] / "_tiktoken_cache_probe.py"
    script = f"""
import runpy
import sys
from functools import partial
from tiktoken import registry
from tiktoken.load import load_tiktoken_bpe

def encoding(name, source):
    return dict(
        name=name,
        pat_str=".",
        mergeable_ranks=load_tiktoken_bpe(source, {hashlib.sha256(vocabulary).hexdigest()!r}),
        special_tokens={{}},
    )

registry.ENCODING_CONSTRUCTORS = {{name: partial(encoding, name, source) for name, source in {sources!r}.items()}}
runpy.run_path(sys.argv.pop(1), run_name="__main__")
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(probe), str(test_data.resolve()), model],
        env=dict(os.environ, TIKTOKEN_CACHE_DIR=str(cache_dir)),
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
        assert f"{model_encoding} (required by {model}): missing or corrupt cache entry" in result.stderr
        if entry == "corrupt":
            assert cached_file.read_bytes() == b"corrupt"
        else:
            assert not cached_file.exists()
