"""Offline tests for scripts/check_clean_models.py and its two list files."""

from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
_spec = importlib.util.spec_from_file_location("check_clean_models", SCRIPTS / "check_clean_models.py")
ccm = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ccm
_spec.loader.exec_module(ccm)

SHA = "a" * 64
COMMIT = "b" * 40


def _write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "files.txt"
    p.write_text(text, encoding="utf-8")
    return p


def test_parse_file_list_reads_columns_and_skips_comments(tmp_path):
    p = _write(tmp_path, f"# comment\n\n{SHA} 123 owner/name {COMMIT} dir/model.Q4_0.gguf\n")
    (item,) = ccm.parse_file_list(p)
    assert item.sha256 == SHA
    assert item.size == 123
    assert item.url == f"https://huggingface.co/owner/name/resolve/{COMMIT}/dir/model.Q4_0.gguf"


@pytest.mark.parametrize(
    "line",
    [
        f"{SHA} 123 owner/name {COMMIT}",
        f"{SHA[:-1]} 123 owner/name {COMMIT} m.gguf",
        f"{SHA.upper()} 123 owner/name {COMMIT} m.gguf",
        f"{SHA} big owner/name {COMMIT} m.gguf",
        f"{SHA} 123 owner/name main m.gguf",
        f"{SHA} 123 name {COMMIT} m.gguf",
    ],
)
def test_parse_file_list_rejects_bad_lines(tmp_path, line):
    with pytest.raises(ValueError):
        ccm.parse_file_list(_write(tmp_path, line + "\n"))


def test_fetch_reuses_a_cached_file_with_the_right_hash(tmp_path):
    data = b"GGUF-test-bytes"
    item = ccm.ModelFile(hashlib.sha256(data).hexdigest(), len(data), "owner/name", COMMIT, "m.gguf")
    dest = tmp_path / item.sha256 / "m.gguf"
    dest.parent.mkdir()
    dest.write_bytes(data)
    path, downloaded = ccm.fetch(item, tmp_path)
    assert path == dest
    assert downloaded == 0


def test_download_rejects_a_wrong_hash_and_leaves_no_file(tmp_path, monkeypatch):
    class FakeResponse:
        def __init__(self):
            self._data = [b"wrong bytes", b""]

        def read(self, _n):
            return self._data.pop(0)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(ccm.urllib.request, "urlopen", lambda *a, **k: FakeResponse())
    item = ccm.ModelFile(SHA, 11, "owner/name", COMMIT, "m.gguf")
    dest = tmp_path / "m.gguf"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ccm._download(item, dest)
    assert not dest.exists()
    assert not (tmp_path / "m.gguf.part").exists()


def test_shipped_file_list_is_pinned_and_covers_all_block_types():
    items = ccm.parse_file_list(ccm.DEFAULT_FILE_LIST)
    assert items
    assert sum(i.size for i in items) <= 4_000_000_000
    assert all(i.size <= 700_000_000 for i in items)
    assert len({i.sha256 for i in items}) == len(items)
    text = ccm.DEFAULT_FILE_LIST.read_text(encoding="utf-8")
    block_types = ("Q8_0", "Q4_0", "Q5_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K")
    block_types += ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS")
    for block_type in block_types:
        assert block_type in text, block_type


def test_shipped_remote_list_is_pinned_to_commits():
    lines = [
        ln.strip()
        for ln in ccm.DEFAULT_REMOTE_LIST.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    assert 15 <= len(lines) <= 20
    assert len(set(lines)) == len(lines)
    for ln in lines:
        assert re.fullmatch(r"https://huggingface\.co/[^/]+/[^/]+/tree/[0-9a-f]{40}", ln), ln
