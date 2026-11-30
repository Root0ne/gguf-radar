"""Tokens of type UNUSED and the tokenizer.

Converters give the type UNUSED (5) in `tokenizer.ggml.token_type` to placeholder tokens that only
fill the embedding table. A BPE tokenizer produces a token only from a single character or from a
pair listed in `tokenizer.ggml.merges`, and runtimes such as llama.cpp match only control,
user-defined and unknown tokens as exact strings. An UNUSED token is therefore never produced from
text, and its row in `token_embd.weight` is loaded but not read.

Data hidden in these rows does not change what the model does. This module lets a user extract
the rows for inspection. It also finds files whose merges can produce an UNUSED token, which
contradicts the token's type and makes its row reachable from ordinary input.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .parser import (
    MERGES_KEY,
    TOKEN_TYPES_KEY,
    TOKENS_KEY,
    GGUFForensicReport,
    open_regular_file,
    parse_gguf_stream,
)

TOKENIZER_MODEL_KEY = "tokenizer.ggml.model"
# llama.cpp names the byte-level BPE tokenizer "gpt2". The conflict check applies only to it.
BPE_TOKENIZER_MODEL = "gpt2"
# LLAMA_TOKEN_TYPE_UNUSED in llama.h.
UNUSED_TOKEN_TYPE = 5
EMBEDDING_TENSOR = "token_embd.weight"


def unused_token_ids(token_types: Sequence[int]) -> list[int]:
    """The ids of the tokens of type UNUSED."""
    return [i for i, t in enumerate(token_types) if t == UNUSED_TOKEN_TYPE]


def unused_token_conflicts(
    tokens: Sequence[str], token_types: Sequence[int], merges: Sequence[str]
) -> list[tuple[int, str]]:
    """UNUSED tokens that the BPE tokenizer can produce, each with the reason.

    BPE starts from single characters and joins two pieces when a merge `a b` lists them, which
    produces the piece `ab`. An UNUSED token conflicts with the merges when its text is a single
    character, when a merge produces it or when a merge takes it as one of its two pieces. llama.cpp
    splits a merge at the first space after its first character, and so does this function.
    """
    unused: dict[str, int] = {}
    for i in unused_token_ids(token_types):
        if i < len(tokens):
            unused.setdefault(tokens[i], i)
    if not unused:
        return []
    found: dict[int, str] = {}
    for text, i in unused.items():
        if len(text) == 1:
            found[i] = "is a single character"
    for merge in merges:
        pos = merge.find(" ", 1)
        if pos < 0:
            continue
        left, right = merge[:pos], merge[pos + 1 :]
        produced = unused.get(left + right)
        if produced is not None:
            found.setdefault(produced, f"is produced by the merge {merge!r}")
        for piece in (left, right):
            used = unused.get(piece)
            if used is not None:
                found.setdefault(used, f"is a piece of the merge {merge!r}")
    return sorted(found.items())


def tokenizer_conflict(rep: GGUFForensicReport) -> str | None:
    """A one-line anomaly when the merges of a BPE file can produce one of its UNUSED tokens, else None."""
    arrays = rep.tokenizer_arrays
    tokens, types, merges = arrays.get(TOKENS_KEY), arrays.get(TOKEN_TYPES_KEY), arrays.get(MERGES_KEY, [])
    if rep.get_kv_dict_last_wins().get(TOKENIZER_MODEL_KEY) != BPE_TOKENIZER_MODEL:
        return None
    if not isinstance(tokens, list) or not isinstance(types, list) or not isinstance(merges, list):
        return None
    if UNUSED_TOKEN_TYPE not in types:
        return None
    conflicts = unused_token_conflicts(tokens, types, merges)
    if not conflicts:
        return None
    token_id, reason = conflicts[0]
    return (
        f"Tokenizer conflict: {len(conflicts)} token(s) of type UNUSED can be produced by the tokenizer, "
        f"for example token {token_id} {tokens[token_id]!r}, which {reason}"
    )


def extract_unused_rows(path: str | Path) -> dict[int, bytes]:
    """The raw bytes of the `token_embd.weight` rows of the UNUSED tokens of a local GGUF file, by token id.

    The bytes are returned as they are stored, in the tensor's own format, so that they can be
    inspected or compared with other rows. Nothing is decoded or run. The result is empty when the
    file has no UNUSED tokens or no embedding table with one row per token.
    """
    f, size = open_regular_file(Path(path))
    with f:
        rep = parse_gguf_stream(f, source_name=str(path), total_file_size=size, inspect_slack=False)
        types: Any = rep.tokenizer_arrays.get(TOKEN_TYPES_KEY)
        embd = next((t for t in rep.tensors if t.name == EMBEDDING_TENSOR), None)
        if (
            not isinstance(types, list)
            or embd is None
            or len(embd.dims) != 2
            or embd.dims[1] != len(types)
            or embd.byte_size <= 0
        ):
            return {}
        row_bytes = embd.byte_size // embd.dims[1]
        rows: dict[int, bytes] = {}
        for token_id in unused_token_ids(types):
            f.seek(embd.abs_offset + token_id * row_bytes)
            row = f.read(row_bytes)
            if len(row) != row_bytes:
                raise ValueError(f"The row of token {token_id} lies outside the file")
            rows[token_id] = row
        return rows
