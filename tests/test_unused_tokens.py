"""Tokens of type UNUSED: conflicts with the merges, and extraction of their embedding rows."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from gguf_radar.cdr import _pack_kv, _pack_tensor_info
from gguf_radar.hf_scanner import scan_local_gguf
from gguf_radar.parser import (
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
    GGMLQuantType,
    GGUFValueType,
    align_offset,
    parse_gguf_partial_bytes,
)
from gguf_radar.unused_tokens import (
    UNUSED_TOKEN_TYPE,
    extract_unused_rows,
    tokenizer_conflict,
    unused_token_conflicts,
)

STR = int(GGUFValueType.STRING)
ARR = int(GGUFValueType.ARRAY)
I32 = int(GGUFValueType.INT32)
N_EMBD = 8  # F32, so a row has 32 bytes
NORMAL, CONTROL, UNUSED = 1, 3, UNUSED_TOKEN_TYPE


def _vocab(n_unused: int = 3) -> tuple[list[str], list[int], list[str]]:
    """Single characters, merged pieces, one control token and placeholder tokens of type UNUSED."""
    tokens = list("ehlo") + ["he", "hel", "lo", "hello", "<|end|>"]
    types = [NORMAL] * (len(tokens) - 1) + [CONTROL]
    merges = ["h e", "he l", "l o", "hel lo"]
    first = len(tokens)
    tokens += [f"<placeholder_{first + i}>" for i in range(n_unused)]
    types += [UNUSED] * n_unused
    return tokens, types, merges


def _build(path: Path, tokens: list[str], types: list[int], merges: list[str], model: str = "gpt2") -> Path:
    n_vocab = len(tokens)
    rows = np.arange(n_vocab * N_EMBD, dtype=np.float32).reshape(n_vocab, N_EMBD)
    kvs = [
        ("general.architecture", STR, "llama"),
        ("tokenizer.ggml.model", STR, model),
        ("tokenizer.ggml.tokens", ARR, tokens, STR),
        ("tokenizer.ggml.token_type", ARR, types, I32),
        ("tokenizer.ggml.merges", ARR, merges, STR),
    ]
    buf = bytearray(GGUF_MAGIC)
    buf.extend(struct.pack("<IQQ", 3, 1, len(kvs)))
    for kv in kvs:
        buf.extend(_pack_kv(*kv))
    buf.extend(_pack_tensor_info("token_embd.weight", (N_EMBD, n_vocab), int(GGMLQuantType.F32), 0))
    buf.extend(b"\x00" * (align_offset(len(buf), GGUF_DEFAULT_ALIGNMENT) - len(buf)))
    buf.extend(rows.tobytes())
    path.write_bytes(bytes(buf))
    return path


def test_consistent_tokenizer_is_clean(tmp_path: Path) -> None:
    tokens, types, merges = _vocab()
    res = scan_local_gguf(_build(tmp_path / "m.gguf", tokens, types, merges))
    assert res.verdict == "CLEAN", res.anomalies


def test_merge_that_produces_an_unused_token_is_a_conflict(tmp_path: Path) -> None:
    tokens, types, merges = _vocab()
    tokens[types.index(UNUSED)] = "helo"
    res = scan_local_gguf(_build(tmp_path / "m.gguf", tokens, types, merges + ["hel o"]))
    assert res.verdict == "SUSPICIOUS"
    conflicts = [a for a in res.anomalies if a.startswith("Tokenizer conflict")]
    assert len(conflicts) == 1
    assert "'hel o'" in conflicts[0]


def test_conflict_is_reported_once_for_many_tokens(tmp_path: Path) -> None:
    tokens, types, merges = _vocab()
    for i, text in zip([i for i, t in enumerate(types) if t == UNUSED], ["helo", "x", "y"], strict=True):
        tokens[i] = text
    res = scan_local_gguf(_build(tmp_path / "m.gguf", tokens, types, merges + ["hel o"]))
    conflicts = [a for a in res.anomalies if a.startswith("Tokenizer conflict")]
    assert len(conflicts) == 1
    assert "3 token(s)" in conflicts[0]


def test_single_character_and_merge_piece_are_conflicts() -> None:
    tokens = ["a", "b", "x", "ab", "<p4>", "<p5>"]
    types = [NORMAL, NORMAL, UNUSED, NORMAL, UNUSED, UNUSED]
    found = dict(unused_token_conflicts(tokens, types, ["a b", "<p4> a"]))
    assert set(found) == {2, 4}
    assert "single character" in found[2]
    assert "piece of the merge" in found[4]


def test_merges_split_at_the_first_space_after_the_first_character() -> None:
    # llama.cpp looks for the space from the second character on, so "  x" splits into " " and "x" and produces " x".
    tokens = [" ", "x", "  x", "<p3>"]
    types = [NORMAL, NORMAL, NORMAL, UNUSED]
    assert unused_token_conflicts(tokens, types, ["  x"]) == []
    tokens[3] = " x"
    assert [i for i, _ in unused_token_conflicts(tokens, types, ["  x"])] == [3]


def test_other_tokenizer_models_are_not_checked(tmp_path: Path) -> None:
    tokens, types, merges = _vocab()
    tokens[types.index(UNUSED)] = "helo"
    res = scan_local_gguf(_build(tmp_path / "m.gguf", tokens, types, merges + ["hel o"], model="llama"))
    assert res.verdict == "CLEAN", res.anomalies


def test_conflict_is_found_in_a_remote_header(tmp_path: Path) -> None:
    tokens, types, merges = _vocab()
    tokens[types.index(UNUSED)] = "helo"
    raw = _build(tmp_path / "m.gguf", tokens, types, merges + ["hel o"]).read_bytes()
    rep = parse_gguf_partial_bytes(raw[:1024], total_file_size=len(raw))
    assert tokenizer_conflict(rep) is not None


def test_metadata_keeps_the_short_form_of_the_tokenizer_arrays(tmp_path: Path) -> None:
    tokens, types, merges = _vocab(n_unused=100)
    rep = parse_gguf_partial_bytes(_build(tmp_path / "m.gguf", tokens, types, merges).read_bytes())
    kv = rep.get_kv_dict_last_wins()
    assert kv["tokenizer.ggml.tokens"].startswith(f"<string_array len={len(tokens)} ")
    assert kv["tokenizer.ggml.token_type"].startswith(f"<scalar_array len={len(tokens)} ")
    assert rep.tokenizer_arrays["tokenizer.ggml.tokens"] == tokens


def test_extract_returns_the_rows_of_the_unused_tokens(tmp_path: Path) -> None:
    tokens, types, merges = _vocab()
    rows = extract_unused_rows(_build(tmp_path / "m.gguf", tokens, types, merges))
    unused = [i for i, t in enumerate(types) if t == UNUSED]
    assert list(rows) == unused
    for i in unused:
        assert rows[i] == np.arange(i * N_EMBD, (i + 1) * N_EMBD, dtype=np.float32).tobytes()


def test_extract_is_empty_without_unused_tokens(tmp_path: Path) -> None:
    tokens, types, merges = _vocab(n_unused=0)
    assert extract_unused_rows(_build(tmp_path / "m.gguf", tokens, types, merges)) == {}
