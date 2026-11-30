"""Scan-time tests. The bounds are about ten times the time measured on a development machine,
so that slow CI runners do not make them fail, but a change that makes a scan much slower does."""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import numpy as np
import pytest

from gguf_radar import hf_scanner
from gguf_radar.cdr import _pack_kv, _pack_tensor_info, build_test_gguf
from gguf_radar.hf_scanner import MAX_NAMED_TEMPLATES, MAX_TEMPLATE_CHARS, scan_local_gguf
from gguf_radar.parser import (
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
    GGMLQuantType,
    GGUFValueType,
    align_offset,
)

STR = int(GGUFValueType.STRING)
SAFE = "{% for m in messages %}{{ m.role }}: {{ m.content }}{% endfor %}"


def _timed(path: Path):
    start = time.perf_counter()
    res = scan_local_gguf(path)
    return res, time.perf_counter() - start


def _unlimited(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hf_scanner, "MAX_NAMED_TEMPLATES", 10**9)
    monkeypatch.setattr(hf_scanner, "MAX_TEMPLATE_CHARS_TOTAL", 10**9)


def test_many_metadata_entries_and_many_named_templates_are_cut_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extra = [(f"tokenizer.chat_template.n{i:05d}", STR, SAFE) for i in range(40000)]
    extra += [(f"custom.entry.{i}", STR, "value") for i in range(20000)]
    path = build_test_gguf(tmp_path / "many.gguf", extra_kvs=extra)
    res, limited = _timed(path)
    assert res.verdict == "SUSPICIOUS"
    assert [f.category for f in res.template_findings] == ["too_many_chat_templates"]
    _unlimited(monkeypatch)
    _, unlimited = _timed(path)
    assert limited * 2 < unlimited
    assert limited < 30.0


def _write_large_q8_0_file(path: Path, megabytes: int) -> None:
    """A GGUF file with one `Q8_0` tensor of the given size, written block by block."""
    n_blocks = megabytes * 1024 * 1024 // 34
    rng = np.random.default_rng(1)
    kvs = [
        ("general.architecture", STR, "llama"),
        ("general.name", STR, "large-fixture"),
        ("tokenizer.chat_template", STR, SAFE),
    ]
    header = bytearray(GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", 3, 1, len(kvs)))
    for k, vt, v in kvs:
        header.extend(_pack_kv(k, vt, v))
    header.extend(_pack_tensor_info("blk.0.ffn_down.weight", (32, n_blocks), int(GGMLQuantType.Q8_0), 0))
    header.extend(b"\x00" * (align_offset(len(header), GGUF_DEFAULT_ALIGNMENT) - len(header)))
    with path.open("wb") as f:
        f.write(header)
        step = 100_000
        for first in range(0, n_blocks, step):
            count = min(step, n_blocks - first)
            blocks = np.zeros((count, 34), dtype=np.uint8)
            scales = rng.uniform(0.01, 0.25, size=count).astype(np.float16)
            blocks[:, 0:2] = scales.view(np.uint8).reshape(-1, 2)
            blocks[:, 2:] = rng.integers(-120, 121, size=(count, 32), dtype=np.int8).view(np.uint8)
            f.write(blocks.tobytes())


def test_a_file_with_a_large_tensor_section_scans_quickly(tmp_path: Path) -> None:
    path = tmp_path / "large.gguf"
    _write_large_q8_0_file(path, 48)
    assert path.stat().st_size > 48 * 1024 * 1024
    res, elapsed = _timed(path)
    assert res.verdict == "CLEAN"
    assert elapsed < 10.0


def test_one_template_at_the_character_limit_scans_quickly(tmp_path: Path) -> None:
    piece = "{% if messages %}{{ messages[0].content }}{% endif %} plain text of a template. "
    template = piece * (MAX_TEMPLATE_CHARS // len(piece) - 1)
    assert len(template) < MAX_TEMPLATE_CHARS
    path = build_test_gguf(tmp_path / "big_template.gguf", chat_template=template)
    res, elapsed = _timed(path)
    assert elapsed < 20.0
    assert res.verdict == "CLEAN"


def test_a_template_beyond_the_character_limit_is_cut_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    piece = "{% if messages %}{{ messages[0].content }}{% endif %} plain text of a template. "
    template = piece * (3 * MAX_TEMPLATE_CHARS // len(piece))
    path = build_test_gguf(tmp_path / "huge_template.gguf", chat_template=template)
    res, elapsed = _timed(path)
    assert res.verdict == "SUSPICIOUS"
    assert "chat_template_too_large" in {f.category for f in res.template_findings}
    monkeypatch.setattr(hf_scanner, "MAX_TEMPLATE_CHARS", 10**9)
    _, unlimited = _timed(path)
    assert elapsed * 1.5 < unlimited
    assert elapsed < 20.0


def test_many_large_named_templates_are_cut_off_by_the_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    piece = "{{ messages[0].content }} plain text. "
    big = piece * (128 * 1024 // len(piece))
    extra = [(f"tokenizer.chat_template.n{i:02d}", STR, big) for i in range(MAX_NAMED_TEMPLATES)]
    path = build_test_gguf(tmp_path / "capped.gguf", chat_template=big, extra_kvs=extra)
    monkeypatch.setattr(hf_scanner, "MAX_TEMPLATE_CHARS_TOTAL", 2 * len(big))
    res, limited = _timed(path)
    assert [f.category for f in res.template_findings] == ["too_many_chat_templates"]
    _unlimited(monkeypatch)
    _, unlimited = _timed(path)
    assert limited * 2 < unlimited


def _scan_config(tmp_path: Path, cfg: object):
    path = tmp_path / "tokenizer_config.json"
    path.write_text(json.dumps({"chat_template": cfg}), encoding="utf-8")
    start = time.perf_counter()
    res = hf_scanner.scan_local_template_file(path)
    return res, time.perf_counter() - start


def _linear(tmp_path: Path, make, n: int) -> None:
    """The scan of 2n entries takes less than three times the scan of n entries, and both are fast."""
    small, t_small = _scan_config(tmp_path, make(n))
    large, t_large = _scan_config(tmp_path, make(2 * n))
    for res in (small, large):
        assert res.verdict == "SUSPICIOUS"
        assert [f.category for f in res.template_findings].count("too_many_chat_templates") == 1
    assert t_large < 3 * max(t_small, 0.1)
    assert t_large < 5.0


def test_many_entries_with_the_same_name_in_a_template_file_scan_in_linear_time(tmp_path: Path) -> None:
    _linear(tmp_path, lambda n: [{"name": "default", "template": SAFE}] * n, 20000)


def test_many_distinct_names_in_a_template_file_scan_in_linear_time(tmp_path: Path) -> None:
    _linear(tmp_path, lambda n: {f"n{i}": SAFE for i in range(n)}, 100000)


def test_a_template_file_of_the_size_limit_with_small_objects_is_read(tmp_path: Path) -> None:
    """This is the worst case for memory. Measured with 16 MiB of `{}` entries, one scan peaks at about
    500 MB, so the limit stays at 16 MiB."""
    body = ",".join(["{}"] * ((hf_scanner.MAX_TEMPLATE_JSON_BYTES - 100) // 3))
    path = tmp_path / "tokenizer_config.json"
    path.write_text('{"chat_template": "x", "a": [' + body + "]}", encoding="utf-8")
    assert path.stat().st_size <= hf_scanner.MAX_TEMPLATE_JSON_BYTES
    start = time.perf_counter()
    assert hf_scanner.scan_local_template_file(path).verdict == "CLEAN"
    assert time.perf_counter() - start < 10.0


def test_a_large_vocabulary_with_unused_tokens_scans_quickly(tmp_path: Path) -> None:
    # 300,000 tokens and merges with 1,000 tokens of type UNUSED. The check of the tokenizer reads each
    # merge once. The scan took 1.0 s on a development machine, 0.07 s more than without the check.
    n = 300_000
    tokens = [f"t{i}" for i in range(n - 1000)] + [f"<placeholder_{i}>" for i in range(n - 1000, n)]
    types = [1] * (n - 1000) + [5] * 1000
    merges = [f"t{i} t{i + 1}" for i in range(n)]
    arr, i32 = int(GGUFValueType.ARRAY), int(GGUFValueType.INT32)
    kvs = [
        ("tokenizer.ggml.model", STR, "gpt2"),
        ("tokenizer.ggml.tokens", arr, tokens, STR),
        ("tokenizer.ggml.token_type", arr, types, i32),
        ("tokenizer.ggml.merges", arr, merges, STR),
    ]
    buf = bytearray(GGUF_MAGIC)
    buf.extend(struct.pack("<IQQ", 3, 1, len(kvs)))
    for kv in kvs:
        buf.extend(_pack_kv(*kv))
    buf.extend(_pack_tensor_info("token_embd.weight", (8, n), int(GGMLQuantType.F32), 0))
    buf.extend(b"\x00" * (align_offset(len(buf), GGUF_DEFAULT_ALIGNMENT) - len(buf)))
    buf.extend(np.zeros((n, 8), dtype=np.float32).tobytes())
    path = tmp_path / "vocab.gguf"
    path.write_bytes(bytes(buf))
    res, elapsed = _timed(path)
    assert res.verdict == "CLEAN", res.anomalies
    assert elapsed < 10.0, elapsed
