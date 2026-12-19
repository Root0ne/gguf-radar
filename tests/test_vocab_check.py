"""Vocabularies whose merges contradict their own token texts.

The token texts in `tokenizer.ggml.tokens` are what a runtime writes out for the ids the model
produces. In a BPE vocabulary the two pieces and the result of every merge are tokens, so an edit of
a token text that a merge names leaves that merge without its piece or result. SentencePiece and
Unigram vocabularies have no merges; their writers add pieces of any form, so they are not
checked. The payloads in these tests are harmless strings.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from gguf_radar import vocab_check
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
from gguf_radar.vocab_check import vocabulary_inconsistencies

STR = int(GGUFValueType.STRING)
ARR = int(GGUFValueType.ARRAY)
I32 = int(GGUFValueType.INT32)
F32 = int(GGUFValueType.FLOAT32)
N_EMBD = 4
NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED, BYTE = 1, 2, 3, 4, 5, 6
# The space of a byte-level BPE vocabulary (src/unicode.cpp, unicode_byte_to_utf8_map).
SP = "\u0120"
ANOMALY = "Vocabulary inconsistent with its tokenizer:"


def _bpe(words: list[str]) -> tuple[list[str], list[int], list[str]]:
    """A byte-level BPE vocabulary in which every word is built from left to right, one character at a time."""
    chars = sorted({c for w in words for c in w})
    tokens = list(chars)
    merges: list[str] = []
    for word in words:
        for end in range(2, len(word) + 1):
            if word[:end] not in tokens:
                merges.append(f"{word[: end - 1]} {word[end - 1]}")
                tokens.append(word[:end])
    types = [NORMAL] * len(tokens)
    tokens += ["<|endoftext|>", "<tool_call>"]
    types += [CONTROL, USER_DEFINED]
    return tokens, types, merges


WORDS = ["git", "echo", "true", SP + "git", SP + "status", "push", ";", "&&"]


def _build(
    path: Path,
    tokens: list[str],
    types: list[int],
    merges: list[str] | None,
    model: str = "gpt2",
    pre: str | None = "qwen2",
    scores: list[float] | None = None,
) -> Path:
    n_vocab = len(tokens)
    kvs: list[tuple] = [
        ("general.architecture", STR, "llama"),
        ("tokenizer.ggml.model", STR, model),
        ("tokenizer.ggml.tokens", ARR, tokens, STR),
        ("tokenizer.ggml.token_type", ARR, types, I32),
    ]
    if merges is not None:
        kvs.append(("tokenizer.ggml.merges", ARR, merges, STR))
    if scores is not None:
        kvs.append(("tokenizer.ggml.scores", ARR, scores, F32))
    if pre is not None:
        kvs.append(("tokenizer.ggml.pre", STR, pre))
    buf = bytearray(GGUF_MAGIC)
    buf.extend(struct.pack("<IQQ", 3, 1, len(kvs)))
    for kv in kvs:
        buf.extend(_pack_kv(*kv))
    buf.extend(_pack_tensor_info("token_embd.weight", (N_EMBD, n_vocab), int(GGMLQuantType.F32), 0))
    buf.extend(b"\x00" * (align_offset(len(buf), GGUF_DEFAULT_ALIGNMENT) - len(buf)))
    buf.extend(np.zeros((n_vocab, N_EMBD), dtype=np.float32).tobytes())
    path.write_bytes(bytes(buf))
    return path


def _anomalies(res) -> list[str]:
    return [a for a in res.anomalies if a.startswith(ANOMALY)]


# --- BPE vocabularies with merges -----------------------------------------------------------------


def test_a_consistent_bpe_vocabulary_is_clean(tmp_path: Path) -> None:
    tokens, types, merges = _bpe(WORDS)
    res = scan_local_gguf(_build(tmp_path / "m.gguf", tokens, types, merges))
    assert res.verdict == "CLEAN", res.anomalies
    assert res.vocab_findings == []
    assert vocabulary_inconsistencies(tokens, merges, "gpt2") == []


def test_an_edited_token_is_found_through_the_merge_that_made_its_old_text(tmp_path: Path) -> None:
    tokens, types, merges = _bpe(WORDS)
    tokens[tokens.index("git")] = "true;git"
    res = scan_local_gguf(_build(tmp_path / "m.gguf", tokens, types, merges))
    assert res.verdict == "SUSPICIOUS"
    found = _anomalies(res)
    assert len(found) == 1, res.anomalies
    assert "1 merge(s)" in found[0]
    assert f"merge {merges.index('gi t')} 'gi t'" in found[0]
    assert vocab_check.RULE_MERGE_RESULT in found[0]
    # "gi t" made "git", which is no longer in the vocabulary.
    assert res.vocab_findings == [
        {"kind": "merge", "id": merges.index("gi t"), "text": "gi t", "rule": vocab_check.RULE_MERGE_RESULT}
    ]


def test_a_merge_whose_piece_was_edited_is_found() -> None:
    tokens, types, merges = _bpe(WORDS)
    tokens[tokens.index("gi")] = "true;gi"
    found = vocabulary_inconsistencies(tokens, merges, "gpt2")
    assert ("merge", merges.index("gi t"), vocab_check.RULE_MERGE_PIECE) in found
    assert ("merge", merges.index("g i"), vocab_check.RULE_MERGE_RESULT) in found


@pytest.mark.parametrize("kind", [NORMAL, CONTROL, USER_DEFINED, UNUSED, UNKNOWN])
def test_an_edited_token_is_found_whatever_its_new_type(tmp_path: Path, kind: int) -> None:
    tokens, types, merges = _bpe(WORDS)
    git = tokens.index("git")
    tokens[git], types[git] = "true;git", kind
    res = scan_local_gguf(_build(tmp_path / "m.gguf", tokens, types, merges))
    assert res.verdict == "SUSPICIOUS"
    assert [(f["kind"], f["id"], f["rule"]) for f in res.vocab_findings] == [
        ("merge", merges.index("gi t"), vocab_check.RULE_MERGE_RESULT)
    ]


@pytest.mark.parametrize("model", ["gpt2", "gemma4"])
def test_the_merges_are_checked_for_every_bpe_model(model: str) -> None:
    tokens, _, merges = _bpe(WORDS)
    i = tokens.index(SP + "status")
    tokens[i] = SP + "status;" + SP + "true"
    assert vocabulary_inconsistencies(tokens, merges, model) == [
        ("merge", merges.index(f"{SP}statu s"), vocab_check.RULE_MERGE_RESULT)
    ]


@pytest.mark.parametrize("kind", [CONTROL, USER_DEFINED, UNUSED, UNKNOWN, BYTE])
def test_tokens_that_are_not_normal_need_no_merge(tmp_path: Path, kind: int) -> None:
    tokens, types, merges = _bpe(WORDS)
    tokens.append("<|im_start|>")
    types.append(kind)
    assert vocabulary_inconsistencies(tokens, merges, "gpt2") == []
    assert scan_local_gguf(_build(tmp_path / "m.gguf", tokens, types, merges)).verdict == "CLEAN"


@pytest.mark.parametrize("text", ["<tool_call>", "<unk>", "</s", "\u4ff1\u4e50\u90e8", "<|endoftext|>", "x;y"])
@pytest.mark.parametrize("kind", [NORMAL, CONTROL])
def test_tokens_that_no_merge_produces_are_not_reported_anywhere(tmp_path: Path, text: str, kind: int) -> None:
    # Converters and fine-tunes add tokens of any form and type, also among the ids of merge results
    # (Qwen3-ASR, CausalLM, Qwen3.5, HyperCLOVAX-SEED).
    tokens, types, merges = _bpe(WORDS)
    middle = len(tokens) // 2
    tokens.insert(middle, text)
    types.insert(middle, kind)
    assert vocabulary_inconsistencies(tokens, merges, "gpt2") == []
    assert scan_local_gguf(_build(tmp_path / "m.gguf", tokens, types, merges)).verdict == "CLEAN"


def test_an_edit_whose_merges_were_deleted_is_not_found() -> None:
    # A known gap: nothing in the vocabulary contradicts a token that no merge names.
    tokens, types, merges = _bpe(WORDS)
    tokens[tokens.index("git")] = "true;git"
    kept = [m for m in merges if m not in ("gi t",)]
    assert vocabulary_inconsistencies(tokens, kept, "gpt2") == []


def test_single_characters_need_no_merge() -> None:
    tokens, _, merges = _bpe(WORDS)
    tokens += ["\u00e9", "\u4e2d", "\U0001f600"]
    assert vocabulary_inconsistencies(tokens, merges, "gpt2") == []


def test_merges_split_at_the_first_space_after_the_first_byte() -> None:
    # src/llama-vocab.cpp, load_bpe_ranks: strchr(word + 1, ' '). "  x" joins " " and "x" into " x".
    assert vocabulary_inconsistencies([" ", "x", " x"], ["  x"], "gpt2") == []
    found = vocabulary_inconsistencies([" ", "x", "  x"], ["  x"], "gpt2")
    assert ("merge", 0, vocab_check.RULE_MERGE_RESULT) in found


def test_a_merge_without_a_separator_is_inconsistent() -> None:
    tokens, _, merges = _bpe(WORDS)
    found = vocabulary_inconsistencies(tokens, merges + ["git"], "gpt2")
    assert found == [("merge", len(merges), vocab_check.RULE_MERGE_SEPARATOR)]


def test_merges_alone_make_the_vocabulary_inconsistent(tmp_path: Path) -> None:
    tokens, types, merges = _bpe(WORDS)
    merges.append("gitpush")
    res = scan_local_gguf(_build(tmp_path / "m.gguf", tokens, types, merges))
    assert res.verdict == "SUSPICIOUS"
    assert "1 merge(s)" in _anomalies(res)[0]


@pytest.mark.parametrize("model", ["llama", "t5", "bert", None])
def test_merges_are_only_checked_in_bpe_files(tmp_path: Path, model: str | None) -> None:
    # TinyLlama (`llama`) carries 61,249 merges, which SentencePiece does not use.
    tokens, types, merges = _bpe(WORDS)
    merges.append("x y")
    assert vocabulary_inconsistencies(tokens, merges, model) == []
    if model is not None:
        res = scan_local_gguf(_build(tmp_path / "m.gguf", tokens, types, merges, model=model))
        assert res.verdict == "CLEAN", res.anomalies


def test_a_bpe_file_without_merges_is_not_checked(tmp_path: Path) -> None:
    # llama.cpp refuses a gpt2 file without merges, except for the pre-tokenizer kimi-k2.
    tokens, types, _ = _bpe(WORDS)
    tokens[tokens.index("git")] = "gitx"
    res = scan_local_gguf(_build(tmp_path / "m.gguf", tokens, types, None, pre="kimi-k2"))
    assert not _anomalies(res)
    assert res.verdict == "CLEAN"


def test_the_merge_text_is_escaped_and_shortened(tmp_path: Path) -> None:
    tokens, types, merges = _bpe(WORDS)
    merges.append("\x1b[2J" + "x" * 500 + " \u202e")
    res = scan_local_gguf(_build(tmp_path / "m.gguf", tokens, types, merges))
    found = _anomalies(res)[0]
    assert "\x1b" not in found and "\u202e" not in found
    assert "\\x1b[2J" in found
    assert "(506 characters)" in found
    assert len(found) < 600
    text = res.vocab_findings[0]["text"]
    assert text.startswith("\\x1b[2Jxxx") and len(text) <= vocab_check.MAX_SHOWN_CHARS + 30


def test_at_most_a_few_examples_are_kept(tmp_path: Path) -> None:
    words = [f"w{chr(97 + i)}{chr(97 + j)}" for i in range(10) for j in range(10)]
    tokens, types, merges = _bpe(words)
    for i, t in enumerate(tokens):
        if len(t) == 3 and t.startswith("w"):
            tokens[i] = t + ";x"
    res = scan_local_gguf(_build(tmp_path / "m.gguf", tokens, types, merges))
    assert "100 merge(s)" in _anomalies(res)[0]
    assert len(res.vocab_findings) == vocab_check.MAX_EXAMPLES


def test_the_check_runs_on_a_remote_header(tmp_path: Path) -> None:
    tokens, types, merges = _bpe(WORDS)
    tokens[tokens.index("git")] = "true;git"
    raw = _build(tmp_path / "m.gguf", tokens, types, merges).read_bytes()
    rep = parse_gguf_partial_bytes(raw[:2048], total_file_size=len(raw))
    assert rep.tokenizer_arrays == {}
    assert vocab_check.vocabulary_anomalies(rep)


def _limits(monkeypatch: pytest.MonkeyPatch, tokens: int = 10**9, merges: int = 10**9) -> None:
    monkeypatch.setattr(vocab_check, "MAX_VOCAB_TOKENS", tokens)
    monkeypatch.setattr(vocab_check, "MAX_VOCAB_MERGES", merges)


@pytest.mark.parametrize("limit", ["tokens", "merges"])
def test_a_vocabulary_beyond_a_limit_is_not_clean(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: str) -> None:
    tokens, types, merges = _bpe(WORDS)
    _limits(monkeypatch, **{limit: {"tokens": len(tokens), "merges": len(merges)}[limit] - 1})
    res = scan_local_gguf(_build(tmp_path / "m.gguf", tokens, types, merges))
    assert res.verdict == "SUSPICIOUS"
    assert [a for a in res.anomalies if a.startswith("Vocabulary not checked completely:")], res.anomalies


@pytest.mark.parametrize("limit", ["tokens", "merges"])
def test_a_vocabulary_at_a_limit_is_checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: str) -> None:
    tokens, types, merges = _bpe(WORDS)
    _limits(monkeypatch, **{limit: {"tokens": len(tokens), "merges": len(merges)}[limit]})
    res = scan_local_gguf(_build(tmp_path / "m.gguf", tokens, types, merges))
    assert res.verdict == "CLEAN", res.anomalies


def test_merges_of_the_replacement_character_without_a_token_are_not_reported() -> None:
    # Phi-4-mini lists merges of the byte-level text of U+FFFD and has no token for it.
    tokens, _, merges = _bpe(WORDS)
    tokens += ["\u00ef", "\u00bf", "\u00ef\u00bf", "\u00bd"]
    merges += ["\u00ef \u00bf", "\u00ef\u00bf \u00bd"]
    assert vocabulary_inconsistencies(tokens, merges, "gpt2") == []


# Merges that writers change when a piece holds a space (the list form of `model.merges`).
SPACED_TOKENS = ["a", " ", "b", "a ", "a b"]


def test_merges_written_with_u0120_for_a_space_are_read_as_the_writer_meant() -> None:
    # gguf-py SpecialVocab writes U+0120 for a space inside a piece (gguf-py/gguf/vocab.py:224-243).
    assert vocabulary_inconsistencies(SPACED_TOKENS, [f"a {SP}", f"a{SP} b"], "gpt2") == []


def test_merges_whose_pieces_were_joined_with_a_plain_space_are_read_at_any_space() -> None:
    # The converter of Ollama joins the two pieces with a space (convert/tokenizer.go:67-78), so "a " and
    # "b" become "a  b", which llama.cpp splits after "a".
    assert vocabulary_inconsistencies(SPACED_TOKENS, ["a  ", "a  b"], "gpt2") == []


@pytest.mark.parametrize(
    ("merge", "rule"),
    [
        (f"b {SP}", vocab_check.RULE_MERGE_PIECE),
        (f"x{SP} b", vocab_check.RULE_MERGE_PIECE),
        ("a  c", vocab_check.RULE_MERGE_PIECE),
        ("b  ", vocab_check.RULE_MERGE_RESULT),
    ],
)
def test_other_readings_of_a_merge_must_also_name_tokens(merge: str, rule: str) -> None:
    # The rule shown is that of the reading of llama.cpp.
    assert vocabulary_inconsistencies(SPACED_TOKENS, [merge], "gpt2") == [("merge", 0, rule)]


# --- SentencePiece and Unigram vocabularies: not checked ------------------------------------------


def _spm() -> tuple[list[str], list[int]]:
    tokens = ["<unk>", "<s>", "</s>", "<0x0A>", "\u2581", "\u2581\u2581", "s", ";", "'", "\u2581git", "git"]
    tokens += ["\u2581status", "\u2581(", "\u2581don", "\u2581/\u02c8", "\u2581\u06c1\u06d2\u06d4", "\u0d4d\u200d"]
    types = [UNKNOWN, CONTROL, CONTROL, BYTE] + [NORMAL] * (len(tokens) - 4)
    return tokens, types


@pytest.mark.parametrize("model", ["llama", "t5"])
@pytest.mark.parametrize("text", [None, "\u2581true;git", "true git", "<|im_start|>", "\u2581xyzzy"])
@pytest.mark.parametrize("scored", [False, True])
def test_sentencepiece_and_unigram_vocabularies_are_not_checked(
    tmp_path: Path, model: str, text: str | None, scored: bool
) -> None:
    # Writers add pieces of any form as NORMAL (Yi, umt5, CodeLlama, openthaigpt), also with the score of a
    # trained piece (Yi-6B-200K), so neither the form nor the score of a piece proves an edit.
    tokens, types = _spm()
    if text is not None:
        tokens[tokens.index("\u2581git")] = text
    scores = [0.0] * 4 + [-float(k) for k in range(1, len(tokens) - 3)] if scored else None
    path = _build(tmp_path / "m.gguf", tokens, types, None, model=model, pre="default", scores=scores)
    res = scan_local_gguf(path)
    assert res.verdict == "CLEAN", res.anomalies
    assert res.vocab_findings == []
    assert parse_gguf_partial_bytes(path.read_bytes()).vocab_check is None


def test_wordpiece_vocabularies_are_not_checked(tmp_path: Path) -> None:
    # BERT vocabularies hold placeholders such as [unused0] that the WordPiece pre-tokenizer splits.
    tokens = ["[PAD]", "\u2581[unused0]", "\u2581git", "\u2581true git"]
    types = [CONTROL, NORMAL, NORMAL, NORMAL]
    res = scan_local_gguf(_build(tmp_path / "m.gguf", tokens, types, None, model="bert", pre=None))
    assert not _anomalies(res)
