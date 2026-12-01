"""Tests for the zero-scale checks of the IQ types.

The bytes of real IQ blocks are indexes into lookup tables. Here they are imitated by bytes whose 4-bit
values follow a different, fixed distribution at every position of the block, which is how real indexes
behave: each position on its own is far from uniform, but all positions together are nearly flat.
"""

from __future__ import annotations

import io
import struct
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from gguf_radar import parser
from gguf_radar.cdr import _pack_tensor_info, canonicalize_tensor_bytes
from gguf_radar.cli import _print_file_result
from gguf_radar.hf_scanner import scan_local_gguf
from gguf_radar.parser import (
    _IQ_DIRECT_BLOCKS,
    GGML_BLOCK_INFO,
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
    ZERO_SCALE_FLAT_WINDOW_BYTES,
    ZERO_SCALE_IQ_REF_MIN,
    ZERO_SCALE_IQ_TINY_BITS,
    ZERO_SCALE_LAYOUTS,
    DeadBlockStegoReport,
    GGMLQuantType,
    TensorEntry,
    _IqReference,
    _SafeReader,
    layout_scale_u16,
    scan_dead_blocks,
)
from reference_dequant import dequantize

_IQ = {
    "IQ2_XXS": GGMLQuantType.IQ2_XXS,
    "IQ2_XS": GGMLQuantType.IQ2_XS,
    "IQ2_S": GGMLQuantType.IQ2_S,
    "IQ3_XXS": GGMLQuantType.IQ3_XXS,
    "IQ3_S": GGMLQuantType.IQ3_S,
    "IQ1_S": GGMLQuantType.IQ1_S,
    "IQ1_M": GGMLQuantType.IQ1_M,
    "IQ4_NL": GGMLQuantType.IQ4_NL,
    "IQ4_XS": GGMLQuantType.IQ4_XS,
}
# The size of every block, added up from the fields of the block structs in ggml-common.h. A 16-bit
# float takes 2 bytes, QK_K is 256 and QK4_NL is 32.
_QK_K = 256
_BLOCK_BYTES = {
    "IQ2_XXS": 2 + 2 * (_QK_K // 8),
    "IQ2_XS": 2 + 2 * (_QK_K // 8) + _QK_K // 32,
    "IQ2_S": 2 + _QK_K // 4 + _QK_K // 32 + _QK_K // 32,
    "IQ3_XXS": 2 + 3 * (_QK_K // 8),
    "IQ3_S": 2 + _QK_K // 4 + _QK_K // 32 + _QK_K // 8 + _QK_K // 64,
    "IQ1_S": 2 + _QK_K // 8 + 2 * (_QK_K // 32),
    "IQ1_M": _QK_K // 8 + _QK_K // 16 + _QK_K // 32,
    "IQ4_NL": 2 + 32 // 2,
    "IQ4_XS": 2 + 2 + _QK_K // 64 + _QK_K // 2,
}
# What the quantizers of llama.cpp write through ggml_quantize_chunk for a block whose weights are all zero.
_ZERO_WEIGHT_BLOCK = {
    "IQ4_NL": bytes.fromhex("0000") + b"\x88" * 16,
    "IQ4_XS": bytes.fromhex("0080aaaa00000000") + b"\x88" * 128,
}
# The table kvalues_iq4nl of ggml-common.h, which IQ4_NL and IQ4_XS index into.
_IQ4_VALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
_NORMAL_SCALE = int(np.float16(0.01).view(np.uint16))
_TINY_SCALE = 0x0003  # A subnormal 16-bit float.
_ROW_BLOCKS = 512
_ELF_HEADER = b"\x7fELF\x02\x01\x01"
_OTHER_KINDS = [kind for kind in _IQ if not kind.startswith("IQ4")]


def _unused(kind: str) -> tuple[int, int]:
    """The bytes that a zero scale leaves unused: everything after d, or in IQ1_M the qs and qh fields."""
    if kind == "IQ1_M":
        return 0, _QK_K // 8 + _QK_K // 16
    return 2, _BLOCK_BYTES[kind]


def _width(kind: str) -> int:
    start, stop = _unused(kind)
    return stop - start


def _profile(kind: str, rng: np.random.Generator) -> np.ndarray:
    """A distribution of the 4-bit values for every position: low halves of all bytes, then high halves."""
    return rng.dirichlet(np.full(16, 1.5), size=2 * _width(kind))


def _index_bytes(profile: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    cum = profile.cumsum(axis=1)
    values = (rng.random((n, profile.shape[0]))[..., None] > cum[None]).sum(axis=2).astype(np.uint8)
    values = np.minimum(values, 15)
    width = profile.shape[0] // 2
    return values[:, :width] | (values[:, width:] << 4)


def _iq4_bytes(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """The unused bytes of `n` IQ4_NL or IQ4_XS blocks, quantized from normally distributed weights.

    Every group of 32 weights gets its own scale, as in llama.cpp, and every weight the index of the
    nearest table value. IQ4_XS also gets its 6-bit sub-scales, which then follow the sizes of the groups.
    """
    groups = 1 if kind == "IQ4_NL" else _QK_K // 32
    weights = rng.normal(size=(n, groups, 32)) * rng.uniform(0.3, 1.0, size=(n, groups, 1))
    peak = np.take_along_axis(weights, np.abs(weights).argmax(axis=2)[..., None], axis=2)
    index = np.abs(weights[..., None] * (_IQ4_VALUES[0] / peak)[..., None] - _IQ4_VALUES).argmin(axis=3)
    qs = (index[..., :16] | (index[..., 16:] << 4)).astype(np.uint8).reshape(n, -1)
    if kind == "IQ4_NL":
        return qs
    group_scale = np.abs(peak[..., 0])
    ls = np.clip(np.rint(32 - 32 * group_scale / group_scale.max(axis=1, keepdims=True)), 0, 63).astype(np.uint16)
    scales_h = np.zeros(n, dtype=np.uint16)
    scales_l = np.zeros((n, 4), dtype=np.uint8)
    for ib in range(groups):
        scales_h |= (ls[:, ib] >> 4) << (2 * ib)
        scales_l[:, ib // 2] |= ((ls[:, ib] & 0xF) << (4 * (ib % 2))).astype(np.uint8)
    return np.concatenate([scales_h.astype("<u2").view(np.uint8).reshape(n, 2), scales_l, qs], axis=1)


def _quantizer_bytes(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """Unused bytes that look like the output of the quantizer of `kind`."""
    if kind.startswith("IQ4"):
        return _iq4_bytes(kind, n, rng)
    return _index_bytes(_profile(kind, rng), n, rng)


def _many_quantizer_bytes(kind: str, n: int, rng: np.random.Generator, profile: np.ndarray | None = None) -> np.ndarray:
    """Like `_quantizer_bytes`, for large `n`. The rows are drawn from 4096 generated rows, to save memory."""
    if kind.startswith("IQ4"):
        pool = _iq4_bytes(kind, 4096, rng)
    else:
        pool = _index_bytes(_profile(kind, rng) if profile is None else profile, 4096, rng)
    return pool[rng.integers(0, pool.shape[0], size=n)]


def _put_scale(blocks: np.ndarray, kind: str, scale: int | np.ndarray) -> None:
    scale = np.broadcast_to(np.asarray(scale, dtype=np.uint16), (blocks.shape[0],))
    if kind == "IQ1_M":
        words = blocks[:, 48:56].copy().view("<u2")
        for i in range(4):
            words[:, i] = (words[:, i] & 0x0FFF) | (((scale >> (4 * i)) & 0xF) << 12)
        blocks[:, 48:56] = words.view(np.uint8)
    else:
        blocks[:, 0:2] = scale.astype("<u2").view(np.uint8).reshape(-1, 2)


def _blocks(kind: str, n: int, scale: int, payload: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    start, stop = _unused(kind)
    blocks = rng.integers(0, 256, size=(n, _BLOCK_BYTES[kind]), dtype=np.uint8)
    blocks[:, start:stop] = payload
    _put_scale(blocks, kind, scale)
    return blocks


def _model_rows(kind: str, profile: np.ndarray, rng: np.random.Generator, rows: int = 16) -> np.ndarray:
    n = rows * _ROW_BLOCKS
    return _blocks(kind, n, _NORMAL_SCALE, _index_bytes(profile, n, rng), rng)


def _tiny_row(kind: str, profile: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return _blocks(kind, _ROW_BLOCKS, _TINY_SCALE, _index_bytes(profile, _ROW_BLOCKS, rng), rng)


def _tensor(kind: str, blocks: np.ndarray) -> TensorEntry:
    ggml_type = int(_IQ[kind])
    elems = GGML_BLOCK_INFO[ggml_type][0]
    return TensorEntry(
        index=0,
        name="blk.0.ffn_up.weight",
        dims=(elems * _ROW_BLOCKS, blocks.shape[0] // _ROW_BLOCKS),
        ggml_type=ggml_type,
        rel_offset=0,
        abs_offset=0,
        byte_size=blocks.nbytes,
    )


def _scan(kind: str, blocks: np.ndarray, **options) -> DeadBlockStegoReport:
    reader = _SafeReader(io.BytesIO(blocks.tobytes()))
    return scan_dead_blocks(reader, [_tensor(kind, blocks)], **options)


def _with_zero_run(kind: str, payload: np.ndarray, rng: np.random.Generator, start: int = 50) -> tuple[np.ndarray, int]:
    """Normal rows, then rows of tiny weights in which a stretch of blocks has a zero scale and holds `payload`."""
    profile = _profile(kind, rng)
    n_rows = (start + payload.shape[0]) // _ROW_BLOCKS + 1
    tiny = np.concatenate([_tiny_row(kind, profile, rng) for _ in range(n_rows)])
    a, b = _unused(kind)
    n = payload.shape[0]
    tiny[start : start + n, a:b] = payload
    _put_scale(tiny[start : start + n], kind, 0)
    return np.concatenate([_model_rows(kind, profile, rng), tiny, _model_rows(kind, profile, rng, rows=2)]), n


def _window_blocks(kind: str) -> int:
    return ZERO_SCALE_FLAT_WINDOW_BYTES // _width(kind)


def test_iq_layouts_follow_the_block_structs() -> None:
    iq_types = {t for t, layout in ZERO_SCALE_LAYOUTS.items() if layout.iq}
    assert iq_types == {int(t) for t in _IQ.values()}
    for kind, ggml_type in _IQ.items():
        layout = ZERO_SCALE_LAYOUTS[ggml_type]
        start, stop = _unused(kind)
        assert GGML_BLOCK_INFO[int(ggml_type)][1] == _BLOCK_BYTES[kind], kind
        assert layout.block_bytes == _BLOCK_BYTES[kind], kind
        assert layout.dmin is None and layout.flat is None, kind
        assert not layout.negative_zero_is_finding, kind
        assert (layout.unused_all.start, layout.unused_all.stop) == (start, stop), kind
        assert layout.unused_values == layout.unused_all, kind
        assert layout.iq1m_scale == (kind == "IQ1_M"), kind
        if kind != "IQ1_M":
            assert layout.d == 0, kind
        fill = _ZERO_WEIGHT_BLOCK.get(kind)
        assert layout.quantizer_fill == (fill[start:stop] if fill else None), kind
        assert layout.flat_without_reference == kind.startswith("IQ4"), kind


def test_iq1m_scale_is_put_together_from_four_words() -> None:
    rng = np.random.default_rng(5)
    blocks = rng.integers(0, 256, size=(64, 56), dtype=np.uint8)
    values = rng.integers(0, 1 << 16, size=64).astype(np.uint16)
    _put_scale(blocks, "IQ1_M", values)
    assert np.array_equal(layout_scale_u16(blocks, ZERO_SCALE_LAYOUTS[GGMLQuantType.IQ1_M]), values)


@pytest.mark.parametrize("kind", list(_IQ))
def test_blocks_of_zero_weights_hold_no_data(kind: str) -> None:
    rng = np.random.default_rng(11)
    empty = np.frombuffer(_ZERO_WEIGHT_BLOCK.get(kind, bytes(_BLOCK_BYTES[kind])), dtype=np.uint8)
    blocks = np.concatenate([_model_rows(kind, _profile(kind, rng), rng, rows=4), np.tile(empty, (_ROW_BLOCKS, 1))])
    rep = _scan(kind, blocks)
    assert rep.zero_scale_blocks == _ROW_BLOCKS
    assert rep.zero_scale_data_blocks == 0
    assert rep.neg_zero_scale_blocks == 0
    assert rep.nonzero_payload_in_dead_blocks == 0


@pytest.mark.parametrize("kind", list(_IQ))
def test_leftovers_in_rows_of_tiny_weights_are_not_findings(kind: str) -> None:
    rng = np.random.default_rng(12)
    profile = _profile(kind, rng)
    tiny = _tiny_row(kind, profile, rng)
    n = 3 * _window_blocks(kind) + 7
    blocks = np.concatenate([_model_rows(kind, profile, rng), tiny, _model_rows(kind, profile, rng, rows=2)])
    first = 16 * _ROW_BLOCKS + 20
    _put_scale(blocks[first : first + n], kind, 0)
    rep = _scan(kind, blocks)
    assert rep.zero_scale_data_blocks == n
    assert rep.nonzero_payload_in_dead_blocks == 0
    assert rep.content_evidence == []
    entry = rep.suspicious_tensors[0]
    assert entry["isolated_blocks"] == 0 and entry["unlike_blocks"] == 0


@pytest.mark.parametrize("kind", list(_IQ))
def test_zero_scale_blocks_among_ordinary_scales_are_flagged(kind: str) -> None:
    rng = np.random.default_rng(13)
    profile = _profile(kind, rng)
    blocks = _model_rows(kind, profile, rng)
    _put_scale(blocks[100:110], kind, 0)
    rep = _scan(kind, blocks)
    assert rep.suspicious_tensors[0]["isolated_blocks"] == 10
    assert rep.nonzero_payload_in_dead_blocks == 10


@pytest.mark.parametrize("kind", list(_IQ))
def test_single_zero_scale_blocks_among_ordinary_scales_are_not_counted(kind: str) -> None:
    # A real abliterated model has two such blocks, so a single block is not a finding.
    rng = np.random.default_rng(20)
    blocks = _model_rows(kind, _profile(kind, rng), rng)
    for at in (100, 700, 1500):
        _put_scale(blocks[at : at + 1], kind, 0)
    rep = _scan(kind, blocks)
    assert rep.zero_scale_data_blocks == 3
    assert rep.suspicious_tensors[0]["isolated_blocks"] == 0
    assert rep.nonzero_payload_in_dead_blocks == 0


@pytest.mark.parametrize("kind", list(_IQ))
def test_a_stretch_of_two_blocks_is_isolated_and_a_single_block_is_not(kind: str) -> None:
    rng = np.random.default_rng(22)
    blocks = _model_rows(kind, _profile(kind, rng), rng)
    _put_scale(blocks[100:102], kind, 0)
    _put_scale(blocks[700:701], kind, 0)
    rep = _scan(kind, blocks)
    assert rep.zero_scale_data_blocks == 3
    assert rep.suspicious_tensors[0]["isolated_blocks"] == 2
    assert rep.nonzero_payload_in_dead_blocks == 2


@pytest.mark.parametrize("kind", ["IQ2_XXS", "IQ1_M", "IQ4_XS"])
@pytest.mark.parametrize("piece_blocks", [1, 2, 3])
@pytest.mark.parametrize("neighbour", ["tiny", "normal"])
def test_stretches_that_start_or_end_on_a_piece_edge(kind: str, piece_blocks: int, neighbour: str) -> None:
    # The first stretch starts on a piece edge for all three piece sizes and the second ends on one.
    # In the "tiny" case, the only tiny neighbour of each stretch lies in the next or previous piece.
    rng = np.random.default_rng(23)
    blocks = _model_rows(kind, _profile(kind, rng), rng, rows=4)
    starts_on_edge, ends_on_edge = (600, 605), (901, 906)
    for a, b in (starts_on_edge, ends_on_edge):
        _put_scale(blocks[a:b], kind, 0)
    if neighbour == "tiny":
        _put_scale(blocks[starts_on_edge[0] - 1 : starts_on_edge[0]], kind, _TINY_SCALE)
        _put_scale(blocks[ends_on_edge[1] : ends_on_edge[1] + 1], kind, _TINY_SCALE)
    rep = _scan(kind, blocks, chunk_bytes=piece_blocks * _BLOCK_BYTES[kind])
    isolated = 0 if neighbour == "tiny" else 10
    assert rep.zero_scale_data_blocks == 10
    assert rep.suspicious_tensors[0]["isolated_blocks"] == isolated
    assert rep.nonzero_payload_in_dead_blocks == isolated
    assert _scan(kind, blocks).suspicious_tensors == rep.suspicious_tensors


@pytest.mark.parametrize("kind", ["IQ4_XS", "IQ3_S"])
def test_tiny_is_measured_against_the_scales_of_the_tensor(kind: str) -> None:
    # IQ4_XS stores scales below the smallest normal 16-bit float even for ordinary weights.
    rng = np.random.default_rng(21)
    blocks = _model_rows(kind, _profile(kind, rng), rng)
    _put_scale(blocks, kind, 0x0100)
    _put_scale(blocks[100:105], kind, 0)
    rep = _scan(kind, blocks)
    assert rep.suspicious_tensors[0]["isolated_blocks"] == 5
    _put_scale(blocks[99:100], kind, 0x0001)
    assert _scan(kind, blocks).suspicious_tensors[0]["isolated_blocks"] == 0


@pytest.mark.parametrize("kind", list(_IQ))
def test_whole_rows_of_zero_scale_are_not_isolated(kind: str) -> None:
    rng = np.random.default_rng(14)
    blocks = _model_rows(kind, _profile(kind, rng), rng)
    _put_scale(blocks[3 * _ROW_BLOCKS : 5 * _ROW_BLOCKS], kind, 0)
    rep = _scan(kind, blocks)
    assert rep.zero_scale_data_blocks == 2 * _ROW_BLOCKS
    assert rep.suspicious_tensors[0]["isolated_blocks"] == 0
    assert rep.nonzero_payload_in_dead_blocks == 0


@pytest.mark.parametrize("kind", ["IQ4_NL", "IQ4_XS"])
def test_flat_bytes_in_a_whole_zero_scaled_tensor_are_flagged(kind: str) -> None:
    # Without normal blocks there is nothing to compare with, and every stretch fills whole rows.
    rng = np.random.default_rng(24)
    n = 4 * _ROW_BLOCKS
    blocks = _blocks(kind, n, 0, rng.integers(0, 256, size=(n, _width(kind)), dtype=np.uint8), rng)
    rep = _scan(kind, blocks)
    assert rep.zero_scale_data_blocks == n
    assert rep.suspicious_tensors[0]["isolated_blocks"] == 0
    assert rep.suspicious_tensors[0]["unlike_blocks"] == n
    assert rep.nonzero_payload_in_dead_blocks == n


@pytest.mark.parametrize("kind", ["IQ4_NL", "IQ4_XS"])
def test_flat_bytes_in_a_tensor_with_too_few_normal_blocks_are_flagged(kind: str) -> None:
    rng = np.random.default_rng(25)
    n = 4 * _ROW_BLOCKS
    blocks = _blocks(kind, n, 0, rng.integers(0, 256, size=(n, _width(kind)), dtype=np.uint8), rng)
    _put_scale(blocks[:_ROW_BLOCKS], kind, _NORMAL_SCALE)
    rep = _scan(kind, blocks)
    flagged = n - _ROW_BLOCKS
    assert rep.suspicious_tensors[0]["isolated_blocks"] == 0
    assert rep.zero_scale_data_blocks == flagged
    assert rep.nonzero_payload_in_dead_blocks == flagged


@pytest.mark.parametrize("kind", list(_IQ))
def test_quantizer_output_in_a_whole_zero_scaled_tensor_is_not_flagged(kind: str) -> None:
    # The flatness test without a reference runs only for IQ4_NL and IQ4_XS. The indexes of the other
    # types are as flat as random bytes and would be flagged, as `_quantizer_bytes` imitates.
    rng = np.random.default_rng(26)
    n = 4 * _ROW_BLOCKS
    blocks = _blocks(kind, n, 0, _quantizer_bytes(kind, n, rng), rng)
    fill = _ZERO_WEIGHT_BLOCK.get(kind)
    if fill is not None:
        blocks[::7] = np.frombuffer(fill, dtype=np.uint8)
    rep = _scan(kind, blocks)
    assert rep.zero_scale_blocks == n
    assert rep.zero_scale_data_blocks == n - len(range(0, n, 7)) * (fill is not None)
    assert rep.nonzero_payload_in_dead_blocks == 0
    assert rep.content_evidence == []


@pytest.mark.parametrize("kind", list(_IQ))
def test_random_bytes_in_rows_of_tiny_weights_are_flagged(kind: str) -> None:
    rng = np.random.default_rng(15)
    n = 2 * _window_blocks(kind) + 3
    payload = rng.integers(0, 256, size=(n, _width(kind)), dtype=np.uint8)
    blocks, n = _with_zero_run(kind, payload, rng)
    rep = _scan(kind, blocks)
    entry = rep.suspicious_tensors[0]
    assert entry["isolated_blocks"] == 0
    assert entry["unlike_blocks"] == n
    assert rep.nonzero_payload_in_dead_blocks == n


@pytest.mark.parametrize("kind", list(_IQ))
def test_unusual_bytes_that_are_not_flat_are_not_flagged(kind: str) -> None:
    rng = np.random.default_rng(16)
    n = 2 * _window_blocks(kind)
    payload = np.full((n, _width(kind)), 0x1F, dtype=np.uint8)
    payload[:, ::3] = 0xF1
    blocks, _ = _with_zero_run(kind, payload, rng)
    rep = _scan(kind, blocks)
    assert rep.suspicious_tensors[0]["unlike_blocks"] == 0
    assert rep.nonzero_payload_in_dead_blocks == 0
    assert rep.content_evidence == []


@pytest.mark.parametrize("kind", list(_IQ))
def test_signatures_and_text_in_iq_blocks_are_recognised(kind: str) -> None:
    rng = np.random.default_rng(17)
    width = _width(kind)
    sentence = b"The quick brown fox jumps over the lazy dog, then runs home again.\n"
    n_text = -(-512 // width)
    text = (sentence * (n_text * width // len(sentence) + 1))[: n_text * width]
    payload = np.frombuffer(text, dtype=np.uint8).reshape(n_text, width).copy()
    elf = rng.integers(0, 256, size=(1, width), dtype=np.uint8)
    elf[0, : len(_ELF_HEADER)] = np.frombuffer(_ELF_HEADER, dtype=np.uint8)
    blocks, _ = _with_zero_run(kind, np.concatenate([elf, payload]), rng)
    rep = _scan(kind, blocks)
    assert any("ELF" in label for label in rep.content_evidence), rep.content_evidence
    assert "readable text" in rep.content_evidence


@pytest.mark.parametrize("kind", ["IQ2_XXS", "IQ1_M", "IQ4_XS"])
def test_the_iq_report_does_not_depend_on_the_chunk_size(kind: str) -> None:
    rng = np.random.default_rng(18)
    n = 2 * _window_blocks(kind) + 5
    payload = rng.integers(0, 256, size=(n, _width(kind)), dtype=np.uint8)
    blocks, _ = _with_zero_run(kind, payload, rng)
    _put_scale(blocks[300:304], kind, 0)
    whole = _scan(kind, blocks)
    for chunk in (1, 2, 3, 7, 37, _ROW_BLOCKS, 50 + n):
        pieces = _scan(kind, blocks, chunk_bytes=chunk * _BLOCK_BYTES[kind])
        assert pieces.nonzero_payload_in_dead_blocks == whole.nonzero_payload_in_dead_blocks, chunk
        assert pieces.suspicious_tensors == whole.suspicious_tensors, chunk
    assert whole.suspicious_tensors[0]["isolated_blocks"] == 4


@pytest.mark.parametrize("kind", ["IQ2_XXS", "IQ4_NL"])
def test_an_isolated_stretch_of_unlike_blocks_over_many_pieces_is_counted_once(kind: str) -> None:
    # The stretch lies among ordinary blocks and holds random bytes, so it is both isolated and unlike.
    # With the smaller pieces it spans many of them, and its blocks must not be counted twice.
    rng = np.random.default_rng(37)
    blocks = _model_rows(kind, _profile(kind, rng), rng)
    n = 2 * _window_blocks(kind) + 5
    a, b = _unused(kind)
    blocks[1000 : 1000 + n, a:b] = rng.integers(0, 256, size=(n, b - a), dtype=np.uint8)
    _put_scale(blocks[1000 : 1000 + n], kind, 0)
    whole = _scan(kind, blocks)
    entry = whole.suspicious_tensors[0]
    assert entry["isolated_blocks"] == n and entry["unlike_blocks"] == n
    assert whole.nonzero_payload_in_dead_blocks == n
    for chunk in (1, 3, 7, n // 3):
        pieces = _scan(kind, blocks, chunk_bytes=chunk * _BLOCK_BYTES[kind])
        assert pieces.nonzero_payload_in_dead_blocks == n, chunk
        assert pieces.suspicious_tensors == whole.suspicious_tensors, chunk


@pytest.mark.parametrize("kind", ["IQ4_NL", "IQ2_XXS"])
@pytest.mark.parametrize("before", ["like", "unlike"])
def test_the_reference_holds_every_ordinary_block(kind: str, before: str) -> None:
    # The ordinary blocks before the zero-scale rows hold values of one kind and those after them values of
    # another. The zero-scale bytes are like one of the two halves and flat as a whole. They are unlike the
    # other half alone, so they would be flagged if the reference missed the half they are like.
    rng = np.random.default_rng(27)
    positions = 2 * _width(kind)
    peaked = np.full(16, 0.05 / 12)
    peaked[:4] = 0.95 / 4
    like = np.stack([np.roll(peaked, j) for j in range(positions)])
    unlike = np.roll(like, 8, axis=1)
    first, second = (like, unlike) if before == "like" else (unlike, like)
    n = 64 * _ROW_BLOCKS
    zero_rows = slice(30 * _ROW_BLOCKS, 32 * _ROW_BLOCKS)
    blocks = _blocks(kind, n, _NORMAL_SCALE, _index_bytes(second, n, rng), rng)
    a, b = _unused(kind)
    blocks[: zero_rows.start, a:b] = _index_bytes(first, zero_rows.start, rng)
    blocks[zero_rows, a:b] = _index_bytes(like, 2 * _ROW_BLOCKS, rng)
    _put_scale(blocks[zero_rows], kind, 0)
    for chunk in (None, 37, 1001, 30 * _ROW_BLOCKS + 1):
        options = {} if chunk is None else {"chunk_bytes": chunk * _BLOCK_BYTES[kind]}
        rep = _scan(kind, blocks, **options)
        assert rep.zero_scale_data_blocks == 2 * _ROW_BLOCKS, chunk
        assert rep.suspicious_tensors[0]["isolated_blocks"] == 0, chunk
        assert rep.suspicious_tensors[0]["unlike_blocks"] == 0, chunk
        assert rep.nonzero_payload_in_dead_blocks == 0, chunk


@pytest.mark.parametrize("kind", list(_IQ))
def test_zero_scales_in_every_nth_block_do_not_turn_the_tests_off(kind: str) -> None:
    # Every fourth block has a zero scale and holds random bytes, and so do stretches of 30 blocks among
    # ordinary blocks. A reference taken from every fourth block would hold no ordinary block at all.
    rng = np.random.default_rng(31)
    n = 128 * _ROW_BLOCKS
    a, b = _unused(kind)
    blocks = _blocks(kind, n, _NORMAL_SCALE, _many_quantizer_bytes(kind, n, rng), rng)
    zero = np.zeros(n, dtype=bool)
    zero[::4] = True
    for start in range(1001, n - 100, n // 40):
        zero[start : start + 30] = True
    blocks[zero, a:b] = rng.integers(0, 256, size=(int(zero.sum()), b - a), dtype=np.uint8)
    _put_scale(blocks, kind, np.where(zero, 0, _NORMAL_SCALE))
    edges = np.diff(np.r_[0, zero.astype(np.int8), 0])
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    rep = _scan(kind, blocks)
    entry = rep.suspicious_tensors[0]
    assert rep.zero_scale_data_blocks == int(zero.sum())
    assert entry["isolated_blocks"] == int(lengths[lengths >= 2].sum()) > 40 * 30
    assert entry["unlike_blocks"] == int(zero.sum())
    assert rep.nonzero_payload_in_dead_blocks == int(zero.sum())


@pytest.mark.parametrize("kind", ["IQ4_NL", "IQ2_XXS"])
def test_every_zero_scale_block_of_a_large_tensor_is_tested(kind: str) -> None:
    # An earlier version compared only the first 262,144 zero-scale blocks with data of a tensor. Here more
    # blocks than that, with quantizer bytes in whole rows, come first. After them come five isolated pairs
    # of blocks with quantizer bytes and then four rows of random bytes.
    rng = np.random.default_rng(32)
    rows = [("ordinary", 4), ("like", 520), ("pairs", 2), ("random", 4), ("ordinary", 2)]
    n = sum(count for _, count in rows) * _ROW_BLOCKS
    a, b = _unused(kind)
    blocks = _blocks(kind, n, _NORMAL_SCALE, _many_quantizer_bytes(kind, n, rng), rng)
    at = 0
    for what, count in rows:
        here = slice(at, at + count * _ROW_BLOCKS)
        if what in ("like", "random"):
            _put_scale(blocks[here], kind, 0)
        if what == "random":
            blocks[here, a:b] = rng.integers(0, 256, size=(count * _ROW_BLOCKS, b - a), dtype=np.uint8)
        if what == "pairs":
            for start in range(here.start + 100, here.start + 600, 100):
                _put_scale(blocks[start : start + 2], kind, 0)
        at = here.stop
    rep = _scan(kind, blocks, chunk_bytes=1 << 20)
    entry = rep.suspicious_tensors[0]
    assert rep.zero_scale_data_blocks == (520 + 4) * _ROW_BLOCKS + 10
    assert entry["isolated_blocks"] == 10
    assert entry["unlike_blocks"] >= 4 * _ROW_BLOCKS
    assert rep.nonzero_payload_in_dead_blocks == 4 * _ROW_BLOCKS + 10


@pytest.mark.parametrize("kind", list(_IQ))
def test_a_tensor_of_tiny_weights_with_a_few_scales_of_one_step_is_not_flagged(kind: str) -> None:
    # Weights near 1e-8 in a whole tensor. Nearly every scale rounds to zero, and the few that do not are the
    # smallest 16-bit float or twice that. They are the only scales that are not zero, so the median is no
    # guide. llama.cpp wrote such a tensor into IQ1_S, where 8189 of 8192 blocks had a zero scale.
    rng = np.random.default_rng(41)
    n = 16 * _ROW_BLOCKS
    blocks = _blocks(kind, n, 0, _many_quantizer_bytes(kind, n, rng), rng)
    for at, steps in ((700, 1), (2900, 2), (5333, 1)):
        _put_scale(blocks[at : at + 1], kind, steps)
    rep = _scan(kind, blocks)
    entry = rep.suspicious_tensors[0]
    assert rep.zero_scale_data_blocks == n - 3
    assert entry["isolated_blocks"] == 0
    assert rep.nonzero_payload_in_dead_blocks == 0
    # Neighbours of 9 steps are not tiny. The stretches before block 700 and between the blocks 700 and 2900
    # have no other neighbour.
    _put_scale(blocks[700:701], kind, 9)
    _put_scale(blocks[2900:2901], kind, 9)
    assert _scan(kind, blocks).suspicious_tensors[0]["isolated_blocks"] == 700 + (2900 - 701)


@pytest.mark.parametrize("kind", ["IQ1_S", "IQ3_S", "IQ4_NL", "IQ4_XS"])
def test_a_neighbour_of_at_most_eight_steps_is_tiny_whatever_the_median(kind: str) -> None:
    rng = np.random.default_rng(42)
    blocks = _model_rows(kind, _profile(kind, rng), rng)
    # The median is 64 steps, so a sixteenth of it is 4 steps.
    _put_scale(blocks, kind, 0x0040)
    _put_scale(blocks[100:105], kind, 0)
    for steps, isolated in ((8, 0), (0x8008, 0), (9, 5)):
        _put_scale(blocks[99:100], kind, steps)
        assert _scan(kind, blocks).suspicious_tensors[0]["isolated_blocks"] == isolated, steps


@pytest.mark.parametrize("kind", list(_IQ))
def test_a_tensor_whose_normal_blocks_are_nearly_all_tiny_is_not_compared(kind: str) -> None:
    # Weights near 1e-8 in a whole tensor, where most scales keep one or two steps and the others round to
    # zero. llama.cpp wrote such tensors into IQ1_S and IQ1_M. The tiny blocks are no guide to what the
    # leftovers should look like, so here they follow another distribution than the leftovers.
    rng = np.random.default_rng(44)
    n = 16 * _ROW_BLOCKS
    blocks = _blocks(kind, n, 0, _many_quantizer_bytes(kind, n, rng), rng)
    a, b = _unused(kind)
    tiny = rng.random(n) < 0.7
    blocks[tiny, a:b] = _many_quantizer_bytes(kind, int(tiny.sum()), rng)
    _put_scale(blocks, kind, np.where(tiny, rng.integers(1, 3, size=n), 0))
    # A few blocks of ordinary size, far fewer than the comparison needs.
    _put_scale(blocks[::512], kind, _NORMAL_SCALE)
    tiny[::512] = False
    zero = ~tiny
    zero[::512] = False
    rep = _scan(kind, blocks)
    entry = rep.suspicious_tensors[0]
    assert rep.zero_scale_data_blocks == int(zero.sum())
    assert entry["isolated_blocks"] == 0
    assert entry["unlike_blocks"] == 0
    assert rep.nonzero_payload_in_dead_blocks == 0
    uncompared = 0 if kind.startswith("IQ4") else int(zero.sum())
    assert entry["uncompared_blocks"] == uncompared
    assert rep.uncompared_zero_scale_blocks == uncompared


@pytest.mark.parametrize("kind", list(_IQ))
def test_tiny_blocks_do_not_stop_the_comparison_in_a_tensor_of_ordinary_blocks(kind: str) -> None:
    # A fifth of the normal blocks have a scale of one step. The others are enough to compare with.
    rng = np.random.default_rng(45)
    blocks = _model_rows(kind, _profile(kind, rng), rng)
    _put_scale(blocks[rng.random(blocks.shape[0]) < 0.2], kind, 1)
    n = 2 * _window_blocks(kind)
    a, b = _unused(kind)
    blocks[1000 : 1000 + n, a:b] = rng.integers(0, 256, size=(n, b - a), dtype=np.uint8)
    _put_scale(blocks[1000 : 1000 + n], kind, 0)
    rep = _scan(kind, blocks)
    entry = rep.suspicious_tensors[0]
    assert entry["uncompared_blocks"] == 0
    assert entry["unlike_blocks"] == n
    assert rep.nonzero_payload_in_dead_blocks == n


@pytest.mark.parametrize("kind", list(_IQ))
def test_random_bytes_next_to_a_scale_of_one_step_are_still_flagged(kind: str) -> None:
    # A neighbour of one step lets a stretch pass the neighbour test, as an empty block with a zero scale
    # always did. Random bytes that fill a window are still unlike the ordinary blocks of the tensor.
    rng = np.random.default_rng(43)
    blocks = _model_rows(kind, _profile(kind, rng), rng)
    n = 2 * _window_blocks(kind)
    a, b = _unused(kind)
    blocks[1000 : 1000 + n, a:b] = rng.integers(0, 256, size=(n, b - a), dtype=np.uint8)
    _put_scale(blocks[1000 : 1000 + n], kind, 0)
    _put_scale(blocks[999:1000], kind, 1)
    rep = _scan(kind, blocks)
    entry = rep.suspicious_tensors[0]
    assert entry["isolated_blocks"] == 0
    assert entry["unlike_blocks"] == n
    assert rep.nonzero_payload_in_dead_blocks == n


@pytest.mark.parametrize("kind", ["IQ3_S", "IQ4_XS"])
def test_a_neighbour_exactly_at_the_limit_is_tiny(kind: str) -> None:
    # The median scale is 1.0, so the limit is 1/16, which a 16-bit float holds exactly.
    rng = np.random.default_rng(33)
    blocks = _model_rows(kind, _profile(kind, rng), rng)
    _put_scale(blocks, kind, 0x3C00)
    _put_scale(blocks[100:105], kind, 0)
    _put_scale(blocks[99:100], kind, 0x2C00)
    assert _scan(kind, blocks).suspicious_tensors[0]["isolated_blocks"] == 0
    _put_scale(blocks[99:100], kind, 0x2C01)
    assert _scan(kind, blocks).suspicious_tensors[0]["isolated_blocks"] == 5


@pytest.mark.parametrize("count", [1, 2, 7, 8, 101, 1000])
@pytest.mark.parametrize("signs", ["positive", "negative", "mixed"])
def test_the_limit_is_a_sixteenth_of_the_median_scale(count: int, signs: str) -> None:
    # The median is taken here by sorting the sizes of the scales that are not zero. For an even count it
    # is the mean of the two middle values. Zero scales of both signs are mixed in and must be left out.
    kind = "IQ4_NL"
    rng = np.random.default_rng(38 + count)
    sizes = np.abs(rng.normal(size=count) * 0.01).astype(np.float16)
    sizes[sizes == 0] = np.float16(0.01)
    scale = sizes.view(np.uint16)
    if signs == "negative":
        scale = scale | 0x8000
    elif signs == "mixed":
        scale = scale | (rng.integers(0, 2, size=count) << 15).astype(np.uint16)
    scale = rng.permutation(np.concatenate([scale, np.array([0, 0x8000] * (count // 2 + 1), dtype=np.uint16)]))
    blocks = np.zeros((scale.size, _BLOCK_BYTES[kind]), dtype=np.uint8)
    _put_scale(blocks, kind, scale)
    reference = _IqReference(ZERO_SCALE_LAYOUTS[_IQ[kind]])
    reference.add(blocks, scale)
    ordered = np.sort(sizes.astype(np.float64))
    median = (ordered[(count - 1) // 2] + ordered[count // 2]) / 2
    assert reference.limit() == pytest.approx(median / 16, rel=1e-6)


@pytest.mark.parametrize("kind", ["IQ2_XXS", "IQ1_M"])
@pytest.mark.parametrize("ordinary", [0, 1, ZERO_SCALE_IQ_REF_MIN - 1])
def test_zero_scale_blocks_without_enough_ordinary_blocks_are_reported_as_not_compared(kind: str, ordinary: int) -> None:
    # The indexes of these types are as flat as random bytes, so the flatness test alone cannot be used.
    # Only the neighbour test runs. The stretch of zero scales fills whole rows only when no block is normal.
    rng = np.random.default_rng(34)
    n = 4 * _ROW_BLOCKS
    blocks = _blocks(kind, n, 0, rng.integers(0, 256, size=(n, _width(kind)), dtype=np.uint8), rng)
    if ordinary:
        _put_scale(blocks[n - ordinary :], kind, _NORMAL_SCALE)
    rep = _scan(kind, blocks)
    data = n - ordinary
    entry = rep.suspicious_tensors[0]
    assert rep.zero_scale_data_blocks == data
    assert entry["uncompared_blocks"] == data
    assert rep.uncompared_zero_scale_blocks == data
    assert entry["unlike_blocks"] == 0
    assert entry["isolated_blocks"] == (data if ordinary else 0)
    assert rep.nonzero_payload_in_dead_blocks == entry["isolated_blocks"]


@pytest.mark.parametrize("kind", ["IQ2_XXS", "IQ4_NL"])
def test_zero_scale_blocks_with_enough_ordinary_blocks_are_compared(kind: str) -> None:
    rng = np.random.default_rng(35)
    n = 4 * _ROW_BLOCKS
    blocks = _blocks(kind, n, 0, _quantizer_bytes(kind, n, rng), rng)
    _put_scale(blocks[n - ZERO_SCALE_IQ_REF_MIN :], kind, _NORMAL_SCALE)
    rep = _scan(kind, blocks)
    assert rep.suspicious_tensors[0]["uncompared_blocks"] == 0
    assert rep.uncompared_zero_scale_blocks == 0


def _gguf_with_one_tensor(path: Path, kind: str, blocks: np.ndarray) -> Path:
    """Writes a GGUF file that holds `blocks` as its only tensor, with the data section at offset 32."""
    tensor = _tensor(kind, blocks)
    header = GGUF_MAGIC + struct.pack("<IQQ", 3, 1, 0) + _pack_tensor_info(tensor.name, tensor.dims, tensor.ggml_type, 0)
    data_start = -(-len(header) // GGUF_DEFAULT_ALIGNMENT) * GGUF_DEFAULT_ALIGNMENT
    path.write_bytes(header.ljust(data_start, b"\x00") + blocks.tobytes())
    return path


def test_blocks_that_were_not_compared_are_reported_without_changing_the_verdict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    kind = "IQ2_XXS"
    rng = np.random.default_rng(36)
    n = 4 * _ROW_BLOCKS
    blocks = _blocks(kind, n, 0, rng.integers(0, 256, size=(n, _width(kind)), dtype=np.uint8), rng)
    res = scan_local_gguf(_gguf_with_one_tensor(tmp_path / "zero_scaled.gguf", kind, blocks))
    assert res.error is None
    assert res.zero_scale_data_blocks == n
    assert res.zero_scale_uncompared_blocks == n
    assert res.dead_block_payloads == 0
    assert res.verdict == "CLEAN"
    _print_file_result(res, color=False)
    out = capsys.readouterr().out
    assert f"{n:,} zero-scale block(s) in IQ tensors could not be compared" in out


def test_memory_does_not_grow_with_the_size_of_the_tensor() -> None:
    # Random IQ4_NL blocks in which two of every four have a zero scale, read in pieces of 1 MiB. Every pair
    # is isolated, so the tensor has as many stretches as it can have. Tensors of 13 MB and 26 MB are scanned.
    kind = "IQ4_NL"
    peaks = []
    for rows in (1500, 3000):
        rng = np.random.default_rng(28)
        n = rows * _ROW_BLOCKS
        blocks = rng.integers(0, 256, size=(n, _BLOCK_BYTES[kind]), dtype=np.uint8)
        _put_scale(blocks, kind, np.where(np.arange(n) % 4 < 2, 0, _NORMAL_SCALE))
        tensor = _tensor(kind, blocks)
        reader = _SafeReader(io.BytesIO(blocks.tobytes()))
        del blocks
        started = time.monotonic()
        tracemalloc.start()
        try:
            rep = scan_dead_blocks(reader, [tensor], chunk_bytes=1 << 20)
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
        assert rep.zero_scale_data_blocks == n // 2
        assert rep.suspicious_tensors[0]["isolated_blocks"] == n // 2
        assert rep.nonzero_payload_in_dead_blocks == n // 2
        assert time.monotonic() - started < 30
    # The peaks were 8.4 MB and 7.5 MB when this test was written.
    assert peaks[1] < 24_000_000, peaks
    assert abs(peaks[1] - peaks[0]) < 2_000_000, peaks


@pytest.mark.parametrize("kind", ["IQ4_NL", "IQ2_XXS"])
@pytest.mark.parametrize("count", [1, 2, ZERO_SCALE_IQ_REF_MIN, _IQ_DIRECT_BLOCKS, _IQ_DIRECT_BLOCKS + 1, 9001])
def test_the_reference_gives_the_same_results_with_and_without_tables(
    kind: str, count: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A small tensor keeps its normal blocks as they are, a large one counts them in tables. The blocks are
    # added in pieces of different sizes, with zero scales of both signs mixed in.
    rng = np.random.default_rng(39 + count)
    layout = ZERO_SCALE_LAYOUTS[_IQ[kind]]
    n = count + count // 3
    blocks = rng.integers(0, 256, size=(n, _BLOCK_BYTES[kind]), dtype=np.uint8)
    size = np.where(rng.random(n) < 0.1, rng.integers(1, ZERO_SCALE_IQ_TINY_BITS + 1, size=n), rng.integers(1, 0x7C00, size=n))
    scale = size.astype(np.uint16) | (rng.integers(0, 2, size=n) << 15).astype(np.uint16)
    scale[rng.permutation(n)[: n - count]] = rng.choice(np.array([0, 0x8000], dtype=np.uint16), size=n - count)
    _put_scale(blocks, kind, scale)
    results = []
    for direct in (_IQ_DIRECT_BLOCKS, 0):
        monkeypatch.setattr(parser, "_IQ_DIRECT_BLOCKS", direct)
        reference = _IqReference(layout)
        for begin, end in ((0, n // 5), (n // 5, n // 5 + 1), (n // 5 + 1, n)):
            reference.add(blocks[begin:end], layout_scale_u16(blocks[begin:end], layout))
        assert reference.normal_blocks == count
        assert (reference.scale_counts is None) == (direct > 0 and count <= direct)
        results.append((reference.limit(), reference.log_p()))
    (limit_kept, log_p_kept), (limit_counted, log_p_counted) = results
    assert limit_kept == limit_counted
    compared = int(np.count_nonzero((scale & 0x7FFF) > ZERO_SCALE_IQ_TINY_BITS))
    assert reference.reference_blocks == compared
    assert (log_p_kept is None) == (log_p_counted is None) == (compared < ZERO_SCALE_IQ_REF_MIN)
    if log_p_kept is not None:
        assert np.array_equal(log_p_kept, log_p_counted)


def test_many_small_iq_tensors_cost_in_proportion_to_their_size(monkeypatch: pytest.MonkeyPatch) -> None:
    # A file of many one-block tensors, each a zero-scale block with random bytes. An earlier version built
    # tables of 32,768 entries for every tensor and looked at every unfinished tensor after each one, so a
    # file of 200,000 such tensors took about a minute.
    kind = "IQ4_NL"
    n = 5000
    rng = np.random.default_rng(40)
    blocks = _blocks(kind, n, 0, rng.integers(0, 256, size=(n, _width(kind)), dtype=np.uint8), rng)
    tensors = [
        TensorEntry(i, f"t{i}", (32, 1), int(_IQ[kind]), i * _BLOCK_BYTES[kind], i * _BLOCK_BYTES[kind], _BLOCK_BYTES[kind])
        for i in range(n)
    ]
    calls = {"tables": 0, "unusual": 0}
    count, unusual = _IqReference._count, parser._IqVerdicts.unusual

    def counted_count(self, *args):
        calls["tables"] += 1
        return count(self, *args)

    def counted_unusual(self):
        calls["unusual"] += 1
        return unusual(self)

    monkeypatch.setattr(_IqReference, "_count", counted_count)
    monkeypatch.setattr(parser._IqVerdicts, "unusual", counted_unusual)
    started = time.monotonic()
    rep = scan_dead_blocks(_SafeReader(io.BytesIO(blocks.tobytes())), tensors)
    assert time.monotonic() - started < 60
    assert rep.zero_scale_data_blocks == n
    assert rep.nonzero_payload_in_dead_blocks == n
    assert calls["tables"] == 0
    # Each tensor is looked at once when it is added and once when its window is tested.
    assert calls["unusual"] <= 2 * n, calls


@pytest.mark.parametrize("kind", list(_IQ))
def test_sanitize_clears_the_unused_bytes_of_iq_zero_scale_blocks(kind: str) -> None:
    rng = np.random.default_rng(19)
    profile = _profile(kind, rng)
    blocks = _model_rows(kind, profile, rng, rows=1)
    _put_scale(blocks[40:60], kind, 0)
    if kind == "IQ4_XS":
        # No sub-scale of the other blocks stands for zero.
        blocks[:, 2:4] = 0
    out, n_dead, n_neg = canonicalize_tensor_bytes(blocks.tobytes(), int(_IQ[kind]))
    after = np.frombuffer(out, dtype=np.uint8).reshape(blocks.shape)
    a, b = _unused(kind)
    assert n_dead == 20 and n_neg == 0
    assert not after[40:60, a:b].any()
    keep = np.ones(blocks.shape, dtype=bool)
    keep[40:60, a:b] = False
    if kind == "IQ1_M":
        # The 3-bit sub-scales in the low 12 bits of the words that hold the scale are cleared as well.
        assert not (after[40:60, 48:56].view("<u2") & 0x0FFF).any()
        keep[40:60, 48:56] = False
        assert np.array_equal(after[40:60, 48:56].view("<u2") >> 12, blocks[40:60, 48:56].copy().view("<u2") >> 12)
    assert np.array_equal(after[keep], blocks[keep])


@pytest.mark.parametrize("kind", list(_IQ))
def test_sanitize_output_does_not_depend_on_the_piece_size(kind: str) -> None:
    # Blocks that hold only what the quantizer writes for zero weights stay as they are, whether or not
    # their piece also holds a block with data.
    rng = np.random.default_rng(29)
    size = _BLOCK_BYTES[kind]
    blocks = _blocks(kind, _ROW_BLOCKS, _NORMAL_SCALE, _quantizer_bytes(kind, _ROW_BLOCKS, rng), rng)
    empty = np.frombuffer(_ZERO_WEIGHT_BLOCK.get(kind, bytes(size)), dtype=np.uint8)
    blocks[10:20] = empty
    blocks[300:310] = empty
    _put_scale(blocks[15:16], kind, 0x8000)
    _put_scale(blocks[12:13], kind, 0)
    blocks[12, slice(*_unused(kind))] = rng.integers(0, 256, size=_width(kind), dtype=np.uint8)
    raw = blocks.tobytes()
    whole, n_dead, n_neg = canonicalize_tensor_bytes(raw, int(_IQ[kind]))
    assert (n_dead, n_neg) == (1, 0)
    for piece in (1, 7, 64):
        step = piece * size
        parts = [canonicalize_tensor_bytes(raw[i : i + step], int(_IQ[kind])) for i in range(0, len(raw), step)]
        assert b"".join(p[0] for p in parts) == whole, piece
        assert sum(p[1] for p in parts) == n_dead, piece
    after = np.frombuffer(whole, dtype=np.uint8).reshape(blocks.shape)
    expected = blocks.copy()
    expected[12, slice(*_unused(kind))] = 0
    assert np.array_equal(after, expected)


@pytest.mark.parametrize("kind", ["IQ4_NL", "IQ4_XS"])
def test_sanitize_keeps_the_weights_of_iq4_blocks(kind: str) -> None:
    rng = np.random.default_rng(30)
    blocks = _blocks(kind, _ROW_BLOCKS, _NORMAL_SCALE, _quantizer_bytes(kind, _ROW_BLOCKS, rng), rng)
    scales = rng.uniform(-1.0, 1.0, size=(40, 1)).astype(np.float16)
    blocks[100:140, 0:2] = scales.view(np.uint8)
    _put_scale(blocks[200:260], kind, 0)
    _put_scale(blocks[260:270], kind, 0x8000)
    blocks[270:280] = np.frombuffer(_ZERO_WEIGHT_BLOCK[kind], dtype=np.uint8)
    out, n_dead, _ = canonicalize_tensor_bytes(blocks.tobytes(), int(_IQ[kind]))
    after = np.frombuffer(out, dtype=np.uint8).reshape(blocks.shape)
    assert n_dead == 70
    assert not np.array_equal(after, blocks)
    assert np.array_equal(dequantize(blocks, kind), dequantize(after, kind))
