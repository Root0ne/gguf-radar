"""Tokens of type UNUSED: conflicts with the merges, and extraction of their embedding rows."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from gguf_radar import unused_tokens
from gguf_radar.cdr import _pack_kv, _pack_tensor_info
from gguf_radar.hf_scanner import scan_local_gguf
from gguf_radar.parser import (
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
    GGMLQuantType,
    GGUFValueType,
    align_offset,
    parse_gguf_partial_bytes,
    parse_gguf_stream,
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


def _build(
    path: Path,
    tokens: list[str],
    types: list[int],
    merges: list[str],
    model: str = "gpt2",
    pre: str | None = None,
    prepend_scheme: str | None = None,
) -> Path:
    n_vocab = len(tokens)
    rows = np.arange(n_vocab * N_EMBD, dtype=np.float32).reshape(n_vocab, N_EMBD)
    kvs = [
        ("general.architecture", STR, "llama"),
        ("tokenizer.ggml.model", STR, model),
        ("tokenizer.ggml.tokens", ARR, tokens, STR),
        ("tokenizer.ggml.token_type", ARR, types, I32),
        ("tokenizer.ggml.merges", ARR, merges, STR),
    ]
    if pre is not None:
        kvs.append(("tokenizer.ggml.pre", STR, pre))
    if prepend_scheme is not None:
        kvs.append(("tokenizer.ggml.metaspace.prepend_scheme", STR, prepend_scheme))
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
    conflicts = [a for a in res.anomalies if a.startswith("Tokenizer conflict:")]
    assert len(conflicts) == 1
    assert "type UNUSED are inconsistent with the merges" in conflicts[0]
    assert "which is produced by the merge 'hel o'" in conflicts[0]


def test_conflict_is_reported_once_for_many_tokens(tmp_path: Path) -> None:
    tokens, types, merges = _vocab()
    for i, text in zip([i for i, t in enumerate(types) if t == UNUSED], ["helo", "x", "y"], strict=True):
        tokens[i] = text
    res = scan_local_gguf(_build(tmp_path / "m.gguf", tokens, types, merges + ["hel o"]))
    conflicts = [a for a in res.anomalies if a.startswith("Tokenizer conflict:")]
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
    assert rep.tokenizer_arrays == {}
    assert rep.unused_tokens is not None
    assert rep.unused_tokens.unused_ids.tolist() == [i for i, t in enumerate(types) if t == UNUSED]


def test_full_arrays_are_kept_when_the_parser_keeps_arrays_in_full(tmp_path: Path) -> None:
    tokens, types, merges = _vocab(n_unused=100)
    path = _build(tmp_path / "m.gguf", tokens, types, merges)
    with path.open("rb") as f:
        rep = parse_gguf_stream(f, summarize_large_arrays=False, inspect_slack=False)
    assert rep.tokenizer_arrays["tokenizer.ggml.tokens"] == tokens
    assert rep.tokenizer_arrays["tokenizer.ggml.token_type"] == types
    assert rep.tokenizer_arrays["tokenizer.ggml.merges"] == merges


def _limits(monkeypatch: pytest.MonkeyPatch, tokens: int = 10**9, merges: int = 10**9, unused: int = 10**9, chars: int = 10**9):
    monkeypatch.setattr(unused_tokens, "MAX_TOKENIZER_TOKENS", tokens)
    monkeypatch.setattr(unused_tokens, "MAX_TOKENIZER_MERGES", merges)
    monkeypatch.setattr(unused_tokens, "MAX_UNUSED_TOKENS", unused)
    monkeypatch.setattr(unused_tokens, "MAX_UNUSED_TOKEN_CHARS", chars)


def _conflicting_file(tmp_path: Path) -> tuple[Path, int, int, int, int]:
    """A file with one conflict, and its numbers of tokens, merges, UNUSED tokens and UNUSED characters."""
    tokens, types, merges = _vocab()
    tokens[types.index(UNUSED)] = "helo"
    merges = merges + ["hel o"]
    unused = [tokens[i] for i, t in enumerate(types) if t == UNUSED]
    path = _build(tmp_path / "m.gguf", tokens, types, merges)
    return path, len(tokens), len(merges), len(unused), sum(len(u) for u in unused)


@pytest.mark.parametrize("limit", ["tokens", "merges", "unused", "chars"])
def test_a_file_at_a_limit_is_checked_in_full(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: str) -> None:
    path, n_tokens, n_merges, n_unused, n_chars = _conflicting_file(tmp_path)
    _limits(monkeypatch, **{limit: {"tokens": n_tokens, "merges": n_merges, "unused": n_unused, "chars": n_chars}[limit]})
    res = scan_local_gguf(path)
    assert res.verdict == "SUSPICIOUS"
    assert [a for a in res.anomalies if a.startswith("Tokenizer conflict:")]
    assert not [a for a in res.anomalies if a.startswith("Tokenizer arrays not checked completely")]


@pytest.mark.parametrize("limit", ["tokens", "merges", "unused", "chars"])
def test_a_file_beyond_a_limit_is_reported_as_not_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: str
) -> None:
    path, n_tokens, n_merges, n_unused, n_chars = _conflicting_file(tmp_path)
    _limits(monkeypatch, **{limit: {"tokens": n_tokens, "merges": n_merges, "unused": n_unused, "chars": n_chars}[limit] - 1})
    res = scan_local_gguf(path)
    assert res.verdict == "SUSPICIOUS"
    assert not [a for a in res.anomalies if a.startswith("Tokenizer conflict:")]
    notes = [a for a in res.anomalies if a.startswith("Tokenizer arrays not checked completely")]
    assert len(notes) == 1, res.anomalies


def test_a_consistent_file_beyond_a_limit_is_not_clean(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tokens, types, merges = _vocab()
    _limits(monkeypatch, merges=len(merges) - 1)
    res = scan_local_gguf(_build(tmp_path / "m.gguf", tokens, types, merges))
    assert res.verdict == "SUSPICIOUS"
    assert res.anomalies[0].startswith("Tokenizer arrays not checked completely: the file has 4 merges")


def test_limits_do_not_apply_without_unused_tokens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tokens, types, merges = _vocab(n_unused=0)
    _limits(monkeypatch, tokens=1, merges=1)
    res = scan_local_gguf(_build(tmp_path / "m.gguf", tokens, types, merges))
    assert res.verdict == "CLEAN", res.anomalies


@pytest.mark.parametrize(
    ("pre", "word"), [("llama-bpe", "trigger"), ("lfm2", "Trigger"), ("tekken", "HTTPserver"), ("glm4", "ok")]
)
def test_a_whole_word_is_a_conflict_when_llama_cpp_ignores_the_merges(tmp_path: Path, pre: str, word: str) -> None:
    tokens, types, merges = _vocab()
    tokens[types.index(UNUSED)] = word
    res = scan_local_gguf(_build(tmp_path / "m.gguf", tokens, types, merges, pre=pre))
    assert res.verdict == "SUSPICIOUS"
    conflicts = [a for a in res.anomalies if a.startswith("Tokenizer conflict:")]
    assert len(conflicts) == 1
    assert f"{word!r}, which is a whole word" in conflicts[0]
    assert repr(pre) in conflicts[0]


@pytest.mark.parametrize(
    ("pre", "scheme"), [("qwen2", None), ("default", None), (None, None), ("llama-bpe", "always")]
)
def test_a_whole_word_is_not_a_conflict_otherwise(tmp_path: Path, pre: str | None, scheme: str | None) -> None:
    tokens, types, merges = _vocab()
    tokens[types.index(UNUSED)] = "trigger"
    res = scan_local_gguf(_build(tmp_path / "m.gguf", tokens, types, merges, pre=pre, prepend_scheme=scheme))
    assert res.verdict == "CLEAN", res.anomalies


@pytest.mark.parametrize(
    "name",
    [
        "[PAD151669]",
        "[PAD64400]",
        "<unused0>",
        "<|reserved_special_token_0|>",
        "<placeholder_12>",
        "<pad>",
        "PAD",
        "tRigger",
        "trigger1",
    ],
)
def test_placeholder_names_and_other_texts_are_not_whole_words(name: str) -> None:
    tokens = ["a", "b", "ab", name]
    types = [NORMAL, NORMAL, NORMAL, UNUSED]
    assert unused_token_conflicts(tokens, types, ["a b"], pre="llama-bpe") == []


def test_a_word_of_newlines_is_a_conflict_for_gemma4() -> None:
    tokens = ["a", "b", "ab", "\n\n\n"]
    types = [NORMAL, NORMAL, NORMAL, UNUSED]
    assert unused_token_conflicts(tokens, types, ["a b"], pre="llama-bpe") == []
    found = unused_token_conflicts(tokens, types, ["a b"], pre="gemma4")
    assert [i for i, _ in found] == [3]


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


def test_extract_refuses_a_file_beyond_the_token_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tokens, types, merges = _vocab()
    path = _build(tmp_path / "m.gguf", tokens, types, merges, model="llama")
    _limits(monkeypatch, tokens=len(tokens) - 1)
    with pytest.raises(ValueError, match="token types"):
        extract_unused_rows(path)
