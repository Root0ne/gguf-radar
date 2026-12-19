"""Merges that contradict the token texts of their own file.

A runtime turns the token ids that a model produces into text with `tokenizer.ggml.tokens`. The
weights hold no text, so an edit of a token text changes what the model writes without a change to
the weights.

BPE (`tokenizer.ggml.model` `gpt2` and `gemma4`). The tokenizer joins two pieces only when
`tokenizer.ggml.merges` lists them, and the pieces and the result of every merge are tokens: the
Hugging Face tokenizers library refuses to load a BPE model in which they are not, and the
converters that build merges from tiktoken ranks take both pieces from the vocabulary. The check
reports a merge whose pieces or result are not in the vocabulary. An edit of a token text that a
merge names leaves that merge without its piece or result, whatever the new type of the token. The
form of a token says nothing on its own, because converters and fine-tunes add tokens of any form,
also as NORMAL tokens.

SentencePiece (`llama`), Unigram (`t5`) and other tokenizers are not checked: they have no merges, and
their writers add pieces of any form, also with the score of a trained piece.

The measurements behind these rules are described in docs/results.md.
"""

from __future__ import annotations

from array import array
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from .safe_text import escape_control
from .unused_tokens import (
    _GGUF_STRING,
    MERGES_KEY,
    TOKENS_KEY,
    _read_raw_strings,
)

if TYPE_CHECKING:
    from .parser import GGUFForensicReport, _SafeReader

# Values of `tokenizer.ggml.model` that llama.cpp loads as a BPE tokenizer with merges (src/llama-vocab.cpp,
# llama_vocab::impl::load, commit 9c003a97).
BPE_MODELS = frozenset({"gpt2", "gemma4"})

RULE_MERGE_SEPARATOR = "the merge has no space between two pieces"
RULE_MERGE_PIECE = "a piece of the merge is not a token"
RULE_MERGE_RESULT = "the result of the merge is not a token"

# The check keeps one 8-byte hash per token and three per merge. The real model files that were tested
# have up to 262,144 tokens and 514,906 merges.
MAX_VOCAB_TOKENS = 1024 * 1024
MAX_VOCAB_MERGES = 1024 * 1024
# Findings shown in the output, and the characters shown of each text.
MAX_EXAMPLES = 5
MAX_SHOWN_CHARS = 80
# The merges whose other readings are tested together, so that the memory of this test does not grow with the vocabulary.
_READING_BATCH = 1 << 16

# The byte-level text of U+FFFD (bytes EF BF BD, which the byte-level alphabet of src/unicode.cpp,
# unicode_byte_to_utf8_map, keeps as U+00EF U+00BF U+00BD). A converter writes it for bytes that are not
# valid UTF-8. Merges of a real vocabulary that name it without a token are not counted.
_REPLACEMENT_BYTES = "\u00ef\u00bf\u00bd".encode()
# The space of the byte-level alphabet, U+0120, which gguf-py writes for a space inside a merge piece.
_LEVEL_SPACE = "\u0120".encode()


@dataclass
class VocabCheck:
    """What the check found in the vocabulary of a file."""

    tokenizer_model: str
    # The number of merges that break a rule.
    n_merges: int = 0
    # The first of them: (merge id, raw text, rule).
    examples: list[tuple[int, str, str]] = field(default_factory=list)
    # Why the check was not done completely, or "" when it was done or did not apply.
    incomplete: str = ""


def shown(text: str) -> str:
    """A token text made safe to print and cut to MAX_SHOWN_CHARS characters."""
    if len(text) > MAX_SHOWN_CHARS:
        return escape_control(text[:MAX_SHOWN_CHARS]) + f"... ({len(text)} characters)"
    return escape_control(text)


def _split_merge(raw: bytes) -> tuple[bytes, bytes] | None:
    # llama.cpp looks for the space from the second byte on: strchr(word + 1, ' ').
    pos = raw.find(b" ", 1)
    if pos < 0:
        return None
    return raw[:pos], raw[pos + 1 :]


def _other_readings(raw: bytes) -> Iterable[tuple[bytes, bytes]]:
    """The pieces that a writer may have meant by a merge entry, besides the reading of llama.cpp.

    gguf-py writes U+0120 for a space inside a piece (gguf-py/gguf/vocab.py:224-243, llama.cpp 9c003a97),
    and Ollama joins two pieces that hold spaces with one more space (convert/tokenizer.go:67-78), so the
    separator can be any space after the first byte.
    """
    pos = raw.find(b" ", 1)
    while pos >= 0:
        left, right = raw[:pos], raw[pos + 1 :]
        yield left, right
        if _LEVEL_SPACE in raw:
            yield left.replace(_LEVEL_SPACE, b" "), right.replace(_LEVEL_SPACE, b" ")
        pos = raw.find(b" ", pos + 1)


def _member(values: np.ndarray, sorted_set: np.ndarray) -> np.ndarray:
    """Which of `values` are in the sorted array `sorted_set`. Unlike `np.isin`, it allocates no more than
    one index per value, which keeps the scan of a vocabulary at the limits within its memory bound."""
    if not sorted_set.size:
        return np.zeros(values.size, dtype=bool)
    at = np.searchsorted(sorted_set, values)
    at[at == sorted_set.size] = 0
    return sorted_set[at] == values


def _column(values: array) -> np.ndarray:
    return np.frombuffer(values, dtype=np.int64) if values else np.zeros(0, dtype=np.int64)


def _merge_findings(
    tokens: Iterable[bytes], merges: Iterable[bytes], again: Callable[[np.ndarray], Iterable[tuple[int, bytes]]]
) -> tuple[np.ndarray, np.ndarray]:
    """The merges whose pieces or result are not tokens, and the index of the rule in `_MERGE_RULES` for each.

    Only 8-byte hashes of the texts are kept, and the tests are done on whole arrays. A merge whose
    missing piece or result holds the byte-level text of U+FFFD is not counted: a real vocabulary
    (Phi-4-mini) lists such merges without a token for the text. A merge that misses a token in the
    reading of llama.cpp is not counted either when another reading that a writer produces names
    tokens (see `_other_readings`); `again` gives the raw texts of the merges marked in a mask, read
    once more.

    The Hugging Face tokenizers library refuses a BPE model in which a piece or the result of a merge is
    not in the vocabulary (tokenizers v0.21.1, src/models/bpe/model.rs:168-186,
    `MergeTokenOutOfVocabulary`), and the converter of llama.cpp builds the merges of tiktoken vocabularies
    from pieces of the vocabulary (conversion_base.py:2605-2614, gguf-py/gguf/vocab.py:937-966).
    """
    hashes = array("q")
    for raw in tokens:
        hashes.append(hash(raw))
    known = np.sort(_column(hashes))
    del hashes

    lefts, rights, results = array("q"), array("q"), array("q")
    no_separator = bytearray()
    replacement = bytearray()
    for raw in merges:
        parts = _split_merge(raw)
        if parts is None:
            no_separator.append(1)
            replacement.append(0)
            lefts.append(0)
            rights.append(0)
            results.append(0)
            continue
        left, right = parts
        no_separator.append(0)
        replacement.append(_REPLACEMENT_BYTES in left + right)
        lefts.append(hash(left))
        rights.append(hash(right))
        results.append(hash(left + right))

    def flags(values: bytearray) -> np.ndarray:
        return np.frombuffer(bytes(values), dtype=np.uint8).astype(bool)

    piece_missing = ~(_member(_column(lefts), known) & _member(_column(rights), known))
    result_missing = ~_member(_column(results), known)
    del lefts, rights, results
    rule = np.full(piece_missing.size, -1, dtype=np.int8)
    rule[result_missing] = 2
    rule[piece_missing] = 1
    rule[flags(replacement)] = -1
    rule[flags(no_separator)] = 0
    rule[_read_otherwise(rule > 0, known, again)] = -1
    bad = np.flatnonzero(rule >= 0)
    return bad, rule[bad]


def _read_otherwise(
    candidates: np.ndarray, known: np.ndarray, again: Callable[[np.ndarray], Iterable[tuple[int, bytes]]]
) -> np.ndarray:
    """The ids of the merges among `candidates` that another reading makes consistent."""
    if not candidates.any():
        return np.zeros(0, dtype=np.int64)
    named_owners: list[np.ndarray] = []
    owners, readings = array("q"), array("q")

    def settle() -> None:
        if owners:
            named = _member(_column(readings), known).reshape(-1, 3).all(axis=1)
            named_owners.append(np.unique(_column(owners)[named]))
            del owners[:], readings[:]

    for i, raw in again(candidates):
        for left, right in _other_readings(raw):
            owners.append(i)
            readings.extend((hash(left), hash(right), hash(left + right)))
        if len(owners) >= _READING_BATCH:
            settle()
    settle()
    return np.unique(np.concatenate(named_owners)) if named_owners else np.zeros(0, dtype=np.int64)


_MERGE_RULES = (RULE_MERGE_SEPARATOR, RULE_MERGE_PIECE, RULE_MERGE_RESULT)


def vocabulary_inconsistencies(
    tokens: Sequence[str], merges: Sequence[str] | None, model: str | None
) -> list[tuple[str, int, str]]:
    """The merges that break the rules of the tokenizer, as ("merge", id, rule)."""
    if model not in BPE_MODELS or not merges:
        return []
    raw_merges = [m.encode() for m in merges]

    def again(wanted: np.ndarray) -> Iterable[tuple[int, bytes]]:
        return ((int(i), raw_merges[int(i)]) for i in np.flatnonzero(wanted))

    bad, rules = _merge_findings((t.encode() for t in tokens), iter(raw_merges), again)
    return [("merge", int(i), _MERGE_RULES[int(r)]) for i, r in zip(bad, rules, strict=True)]


def _raw_of(reader: _SafeReader, offset: int, n: int, wanted: np.ndarray) -> Iterable[tuple[int, bytes]]:
    """The raw texts of the entries marked in `wanted` of a string array, read in one pass."""
    for i, raw in enumerate(_read_raw_strings(reader, offset, min(n, wanted.size))):
        if wanted[i]:
            yield i, raw


def _texts_at(reader: _SafeReader, offset: int, n: int, ids: Sequence[int]) -> dict[int, str]:
    if not ids:
        return {}
    wanted = np.zeros(max(ids) + 1, dtype=bool)
    wanted[list(ids)] = True
    return {i: raw.decode("utf-8", errors="replace") for i, raw in _raw_of(reader, offset, n, wanted)}


def check_vocabulary(reader: _SafeReader, arrays: dict[str, tuple[int, int, int]], model: Any) -> VocabCheck | None:
    """Checks the vocabulary of a header that the parser has read.

    `arrays` gives, for the tokenizer arrays, the offset of the first entry, the element type and the
    number of entries. The arrays are read again from `reader`, one entry at a time. None means that
    the check does not apply to the file.
    """
    tokens = arrays.get(TOKENS_KEY)
    if not isinstance(model, str) or tokens is None or tokens[1] != _GGUF_STRING:
        return None
    merges = arrays.get(MERGES_KEY)
    if model not in BPE_MODELS or merges is None or merges[1] != _GGUF_STRING or merges[2] == 0:
        return None
    return _check_merges(reader, model, tokens[0], tokens[2], merges[0], merges[2])


def _over(check: VocabCheck, sizes: Iterable[tuple[str, int]], limit: int) -> bool:
    for what, have in sizes:
        if have > limit:
            check.incomplete = (
                f"Vocabulary not checked completely: the file has {have:,} {what}, and the limit is {limit:,}. "
                "Its token texts were not checked against the tokenizer"
            )
            return True
    return False


def _check_merges(reader: _SafeReader, model: str, tokens_at: int, n_tokens: int, merges_at: int, n_merges: int) -> VocabCheck:
    check = VocabCheck(tokenizer_model=model)
    if _over(check, (("tokens", n_tokens),), MAX_VOCAB_TOKENS) or _over(check, (("merges", n_merges),), MAX_VOCAB_MERGES):
        return check
    bad, rules = _merge_findings(
        _read_raw_strings(reader, tokens_at, n_tokens),
        _read_raw_strings(reader, merges_at, n_merges),
        lambda wanted: _raw_of(reader, merges_at, n_merges, wanted),
    )
    check.n_merges = int(bad.size)
    shown_ids = [(int(i), _MERGE_RULES[int(r)]) for i, r in zip(bad[:MAX_EXAMPLES], rules[:MAX_EXAMPLES], strict=True)]
    texts = _texts_at(reader, merges_at, n_merges, [i for i, _ in shown_ids])
    check.examples = [(i, texts.get(i, ""), rule) for i, rule in shown_ids]
    return check


def vocabulary_findings(rep: GGUFForensicReport) -> list[dict[str, Any]]:
    """The first merges that break a rule, with texts made safe to print, for the result of a scan."""
    check = rep.vocab_check
    if check is None:
        return []
    return [{"kind": "merge", "id": i, "text": shown(text), "rule": rule} for i, text, rule in check.examples]


def vocabulary_anomalies(rep: GGUFForensicReport) -> list[str]:
    """One anomaly when merges break a rule of the tokenizer, or a note that the vocabulary was not checked."""
    check = rep.vocab_check
    if check is None:
        return []
    if check.incomplete:
        return [check.incomplete]
    if not check.n_merges:
        return []
    parts = [f"merge {i} '{shown(text)}' ({rule})" for i, text, rule in check.examples]
    return [
        f"Vocabulary inconsistent with its tokenizer: {check.n_merges} merge(s) of the tokenizer "
        f"{check.tokenizer_model!r} name a piece or result that is not a token, for example " + "; ".join(parts)
    ]
