"""Tests for the layout table of every block type and for tensors whose data lies outside the file.

The central test flips the bits of assorted blocks one at a time and dequantizes them with the small
dequantizers of `reference_dequant`. The bits that the layout calls unused must never change a weight, and every
other bit must change a weight of its block. This shows that the scan counts and `sanitize` clears exactly the
bits that no weight depends on.
"""

from __future__ import annotations

import io
import struct
from pathlib import Path

import numpy as np
import pytest

from gguf_radar import parser
from gguf_radar.cdr import _pack_kv, _pack_tensor_info, canonicalize_tensor_bytes
from gguf_radar.hf_scanner import scan_local_gguf
from gguf_radar.parser import (
    GGML_BLOCK_INFO,
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
    ZERO_SCALE_LAYOUTS,
    DeadBlockStegoReport,
    GGMLQuantType,
    GGUFValueType,
    TensorEntry,
    _SafeReader,
    align_offset,
    parse_gguf_partial_bytes,
    scan_dead_blocks,
)
from reference_dequant import dequantize

_QK_K = 256
# The size of every block type of ggml at commit 9c003a97, added up from the fields of its struct in
# ggml-common.h. A 16-bit float takes 2 bytes.
_BLOCKS = {
    "Q4_0": (32, 2 + 16),
    "Q4_1": (32, 2 * 2 + 16),
    "Q5_0": (32, 2 + 4 + 16),
    "Q5_1": (32, 2 * 2 + 4 + 16),
    "Q8_0": (32, 2 + 32),
    "Q8_1": (32, 2 * 2 + 32),
    "Q2_K": (_QK_K, 2 * 2 + _QK_K // 16 + _QK_K // 4),
    "Q3_K": (_QK_K, 2 + _QK_K // 4 + _QK_K // 8 + 12),
    "Q4_K": (_QK_K, 2 * 2 + 12 + _QK_K // 2),
    "Q5_K": (_QK_K, 2 * 2 + 12 + _QK_K // 2 + _QK_K // 8),
    "Q6_K": (_QK_K, 2 + _QK_K // 16 + 3 * _QK_K // 4),
    "Q8_K": (_QK_K, 4 + _QK_K + 2 * (_QK_K // 16)),
    "IQ2_XXS": (_QK_K, 2 + 2 * (_QK_K // 8)),
    "IQ2_XS": (_QK_K, 2 + 2 * (_QK_K // 8) + _QK_K // 32),
    "IQ3_XXS": (_QK_K, 2 + 3 * (_QK_K // 8)),
    "IQ1_S": (_QK_K, 2 + _QK_K // 8 + 2 * (_QK_K // 32)),
    "IQ4_NL": (32, 2 + 16),
    "IQ3_S": (_QK_K, 2 + _QK_K // 4 + _QK_K // 32 + _QK_K // 8 + _QK_K // 64),
    "IQ2_S": (_QK_K, 2 + _QK_K // 4 + _QK_K // 32 + _QK_K // 32),
    "IQ4_XS": (_QK_K, 2 + 2 + _QK_K // 64 + _QK_K // 2),
    "IQ1_M": (_QK_K, _QK_K // 8 + _QK_K // 16 + _QK_K // 32),
    "TQ1_0": (_QK_K, (_QK_K - 4 * _QK_K // 64) // 5 + _QK_K // 64 + 2),
    "TQ2_0": (_QK_K, _QK_K // 4 + 2),
    "MXFP4": (32, 1 + 16),
    "NVFP4": (64, 4 + 32),
    "Q1_0": (128, 2 + 16),
    "Q2_0": (64, 2 + 16),
}
# The types that have a dequantizer in reference_dequant. The other IQ types index lookup tables, and their
# zero-scale blocks are tested in test_iq_zero_scale.py.
_KINDS = [k for k in _BLOCKS if not k.startswith(("IQ2", "IQ3", "IQ1_S"))]
# Where each type stores the scales that every weight of a part of the block is multiplied by: the offset and
# the size of each 16-bit or 32-bit float. In Q4_1 and Q5_1, the second float is the min m.
_FLOATS = {
    "Q4_0": [(0, 2)],
    "Q4_1": [(0, 2), (2, 2)],
    "Q5_0": [(0, 2)],
    "Q5_1": [(0, 2), (2, 2)],
    "Q8_0": [(0, 2)],
    "Q8_1": [(0, 2), (2, 2)],
    "Q2_K": [(80, 2), (82, 2)],
    "Q3_K": [(108, 2)],
    "Q4_K": [(0, 2), (2, 2)],
    "Q5_K": [(0, 2), (2, 2)],
    "Q6_K": [(208, 2)],
    "Q8_K": [(0, 4)],
    "IQ4_NL": [(0, 2)],
    "IQ4_XS": [(0, 2)],
    "TQ1_0": [(52, 2)],
    "TQ2_0": [(64, 2)],
    "Q1_0": [(0, 2)],
    "Q2_0": [(0, 2)],
    "MXFP4": [],
    "NVFP4": [],
    "IQ1_M": [],
}
_ELF_HEADER = b"\x7fELF\x02\x01\x01"


def _type(kind: str) -> int:
    return int(GGMLQuantType[kind])


def _put_floats(blocks: np.ndarray, kind: str, rng: np.random.Generator) -> None:
    """Writes finite floats into the scales, and zero or negative zero into some of them."""
    n = blocks.shape[0]
    for offset, size in _FLOATS[kind]:
        dtype, bits = (np.float16, np.uint16) if size == 2 else (np.float32, np.uint32)
        values = rng.uniform(-0.2, 0.2, size=n).astype(dtype).view(bits)
        pick = rng.random(n)
        values[pick < 0.25] = 0
        values[(pick >= 0.25) & (pick < 0.35)] = 1 << (8 * size - 1)
        blocks[:, offset : offset + size] = values.view(np.uint8).reshape(n, size)


def _assorted_blocks(kind: str, rng: np.random.Generator, n: int = 96) -> np.ndarray:
    """Random blocks with finite scales, some of them zero, and some sub-scales that stand for zero."""
    blocks = rng.integers(0, 256, size=(n, _BLOCKS[kind][1]), dtype=np.uint8)
    _put_floats(blocks, kind, rng)
    some = rng.random(n) < 0.3
    if kind == "Q2_K":
        blocks[some, 0:8] &= 0xF0
    elif kind == "Q3_K":
        blocks[some, 96:100] &= 0xF0
        blocks[some, 104:108] = 0xAA
    elif kind in ("Q4_K", "Q5_K"):
        blocks[some, 4:6] &= 0xC0
        blocks[some, 12:14] &= 0xF0
    elif kind == "Q6_K":
        blocks[some, 192:198] = 0
    elif kind == "IQ4_XS":
        # Sub-scales 0 to 3 are 32, which stands for zero.
        blocks[some, 2] = 0xAA
        blocks[some, 4:6] = 0
    elif kind == "NVFP4":
        blocks[some, 0] = 0x00
        blocks[some, 1] = 0x80
        blocks[some, 2] = 0x7F
        blocks[rng.random(n) < 0.2, 3] = 0xFF
    elif kind == "IQ1_M":
        # The scale is put together from the top 4 bits of the four words at offset 48.
        scale = rng.uniform(-0.2, 0.2, size=n).astype(np.float16).view(np.uint16)
        scale[some] = 0
        words = blocks[:, 48:56].copy().view("<u2")
        for w in range(4):
            words[:, w] = (words[:, w] & 0x0FFF) | (((scale >> (4 * w)) & 0xF) << 12)
        blocks[:, 48:56] = words.view(np.uint8)
    return blocks


def _zero_float_sign_bits(blocks: np.ndarray, kind: str) -> np.ndarray:
    """The sign bits of the scales that are zero. A scale of negative zero counts as zero, and whether it is a
    finding depends on the type, so these bits are not part of the unused bits."""
    out = np.zeros_like(blocks)
    for offset, size in _FLOATS[kind]:
        raw = np.ascontiguousarray(blocks[:, offset : offset + size]).view("<u2" if size == 2 else "<u4")[:, 0]
        top = offset + size - 1
        out[:, top] = np.where((raw & ((1 << (8 * size - 1)) - 1)) == 0, 0x80, 0)
    if kind == "IQ1_M":
        words = np.ascontiguousarray(blocks[:, 48:56]).view("<u2")
        scale = (words[:, 0] >> 12) | ((words[:, 1] >> 8) & 0xF0) | ((words[:, 2] >> 4) & 0xF00) | (words[:, 3] & 0xF000)
        out[:, 55] = np.where((scale & 0x7FFF) == 0, 0x80, 0)
    return out


@pytest.mark.parametrize("kind", _KINDS)
def test_the_unused_bits_are_exactly_the_bits_no_weight_depends_on(kind: str) -> None:
    rng = np.random.default_rng(211)
    layout = ZERO_SCALE_LAYOUTS[_type(kind)]
    blocks = _assorted_blocks(kind, rng)
    mask = parser.unused_bits(blocks, layout)
    weights = dequantize(blocks, kind)
    assert mask.any(), kind

    # Any change to the unused bits leaves every weight as it is.
    for _ in range(4):
        changed = blocks ^ (rng.integers(0, 256, size=blocks.shape, dtype=np.uint8) & mask)
        assert np.array_equal(dequantize(changed, kind), weights), kind

    if kind == "TQ1_0":
        # TQ1_0 stores 5 or 4 values in base 3 in one byte, and several bytes decode to the same values, so a
        # single bit does not always change a weight. Its unused bits are those of a zero d, as for the others.
        return
    skip = _zero_float_sign_bits(blocks, kind)
    if kind == "Q8_1":
        # s is d times the sum of the values. The dot products read it, but no dequantizer does.
        skip[:, 2:4] = 0xFF
    bit_view = weights.view(np.uint32)
    for byte in range(blocks.shape[1]):
        for bit in range(8):
            flipped = blocks.copy()
            flipped[:, byte] ^= 1 << bit
            # A flipped bit of a scale can make it infinite or not a number, which changes the weights too.
            with np.errstate(over="ignore", invalid="ignore"):
                same = (dequantize(flipped, kind).view(np.uint32) == bit_view).all(axis=1)
            used = ((mask[:, byte] | skip[:, byte]) & (1 << bit)) == 0
            assert not np.any(same & used), (kind, byte, bit, np.flatnonzero(same & used)[:5])


def test_every_block_type_of_ggml_has_a_layout() -> None:
    # Types with a block of one element are plain numbers, and every bit of them is used.
    assert {t for t, (elements, _) in GGML_BLOCK_INFO.items() if elements > 1} == set(ZERO_SCALE_LAYOUTS)
    assert set(ZERO_SCALE_LAYOUTS) == {_type(k) for k in _BLOCKS}
    for kind, (elements, size) in _BLOCKS.items():
        assert GGML_BLOCK_INFO[_type(kind)] == (elements, size), kind
        layout = ZERO_SCALE_LAYOUTS[_type(kind)]
        assert layout.block_bytes == size, kind
        for bits in (layout.bits_d, layout.bits_dmin, layout.bits_always, *layout.sub_scale_bits):
            assert len(bits) in (0, size), kind


@pytest.mark.parametrize(
    ("kind", "d", "unused"),
    [
        ("Q4_1", 0, (4, 20)),
        ("Q5_1", 0, (4, 24)),
        ("Q8_1", 0, (4, 36)),
        ("Q8_K", 0, (4, 260)),
        ("Q1_0", 0, (2, 18)),
        ("Q2_0", 0, (2, 18)),
        ("TQ1_0", 52, (0, 52)),
        ("TQ2_0", 64, (0, 64)),
    ],
)
def test_the_new_layouts_follow_the_block_structs(kind: str, d: int, unused: tuple[int, int]) -> None:
    layout = ZERO_SCALE_LAYOUTS[_type(kind)]
    assert (layout.d, layout.dmin) == (d, None)
    assert layout.d_bytes == (4 if kind == "Q8_K" else 2)
    assert (layout.unused_all.start, layout.unused_all.stop) == unused
    assert layout.unused_values == layout.unused_all
    # Every bit of the unused range is unused when d is zero, and only these.
    expected = np.zeros(layout.block_bytes, dtype=np.uint8)
    expected[unused[0] : unused[1]] = 0xFF
    assert np.array_equal(np.frombuffer(layout.bits_d, dtype=np.uint8), expected)


def _scan(kind: str, blocks: np.ndarray) -> DeadBlockStegoReport:
    tensor = TensorEntry(
        index=0,
        name="blk.0.ffn_up.weight",
        dims=(_BLOCKS[kind][0], blocks.shape[0]),
        ggml_type=_type(kind),
        rel_offset=0,
        abs_offset=0,
        byte_size=blocks.nbytes,
    )
    return scan_dead_blocks(_SafeReader(io.BytesIO(blocks.tobytes())), [tensor])


def _sanitize(kind: str, blocks: np.ndarray) -> tuple[np.ndarray, int]:
    out, n_dead, _ = canonicalize_tensor_bytes(blocks.tobytes(), _type(kind))
    return np.frombuffer(out, dtype=np.uint8).reshape(blocks.shape), n_dead


def _half(value: float) -> list[int]:
    return list(np.array([value], dtype=np.float16).view(np.uint8))


def _ordinary(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """Blocks without unused bits: finite scales that are not zero and no sub-scale that stands for zero."""
    blocks = rng.integers(0, 256, size=(n, _BLOCKS[kind][1]), dtype=np.uint8)
    for offset, size in _FLOATS[kind]:
        dtype, bits = (np.float16, np.uint16) if size == 2 else (np.float32, np.uint32)
        values = rng.uniform(0.01, 0.2, size=n).astype(dtype).view(bits)
        blocks[:, offset : offset + size] = values.view(np.uint8).reshape(n, size)
    if kind in ("Q4_K", "Q5_K"):
        blocks[:, 4:16] |= 0x01
    elif kind == "Q2_K":
        blocks[:, 0:16] |= 0x11
    elif kind == "Q3_K":
        blocks[:, 96:108] = 0x11
    elif kind == "Q6_K":
        blocks[:, 192:208] |= 0x01
    elif kind == "IQ4_XS":
        blocks[:, 2:4] = 0
    elif kind == "NVFP4":
        blocks[:, 0:4] = 0x38
    if kind in ("MXFP4", "NVFP4"):
        # No code 8, the second code for zero.
        start = 1 if kind == "MXFP4" else 4
        qs = blocks[:, start : start + 16 if kind == "MXFP4" else start + 32]
        qs[(qs & 0x0F) == 0x08] ^= 0x01
        qs[(qs & 0xF0) == 0x80] ^= 0x10
    if kind == "Q8_K":
        sums = blocks[:, 4:260].view(np.int8).reshape(n, 16, 16).astype(np.int16).sum(axis=2, dtype=np.int16)
        blocks[:, 260:292] = sums.astype("<i2").view(np.uint8).reshape(n, 32)
    return blocks


def _check_cleared(kind: str, blocks: np.ndarray, changed: np.ndarray, bits: np.ndarray) -> np.ndarray:
    """Sanitizes `blocks` and checks that exactly `bits` of the rows `changed` were cleared."""
    out, n_dead = _sanitize(kind, blocks)
    expected = blocks.copy()
    expected[changed] &= ~bits
    assert np.array_equal(out, expected), kind
    assert n_dead == int(changed.sum()), kind
    assert np.array_equal(dequantize(out, kind), dequantize(blocks, kind)), kind
    return out


_SCALE_BITS = {
    "Q2_K": [(0, 16, 0x0F)],
    "Q4_K": [(4, 8, 0xFF), (12, 16, 0x0F)],
    "Q5_K": [(4, 8, 0xFF), (12, 16, 0x0F)],
}
_MIN_BITS = {
    "Q2_K": [(0, 16, 0xF0)],
    "Q4_K": [(8, 12, 0xFF), (12, 16, 0xF0)],
    "Q5_K": [(8, 12, 0xFF), (12, 16, 0xF0)],
}
_DMIN = {"Q2_K": 82, "Q4_K": 2, "Q5_K": 2}
_D = {"Q2_K": 80, "Q4_K": 0, "Q5_K": 0}


def _bits_of(kind: str, parts: list[tuple[int, int, int]]) -> np.ndarray:
    bits = np.zeros(_BLOCKS[kind][1], dtype=np.uint8)
    for start, stop, value in parts:
        bits[start:stop] |= value
    return bits


@pytest.mark.parametrize("kind", ["Q2_K", "Q4_K", "Q5_K"])
def test_the_scale_bits_under_a_zero_d_are_counted_and_cleared(kind: str) -> None:
    # With d zero and dmin not zero, the sub-scales are unused as well as the values. Here only they hold data.
    rng = np.random.default_rng(223)
    blocks = _ordinary(kind, 40, rng)
    values = slice(16, _BLOCKS[kind][1]) if kind != "Q2_K" else slice(16, 80)
    blocks[10:14, _D[kind] : _D[kind] + 2] = 0
    blocks[10:14, values] = 0
    bits = _bits_of(kind, _SCALE_BITS[kind])
    rep = _scan(kind, blocks)
    assert rep.zero_scale_data_blocks == 4
    assert rep.nonzero_payload_in_dead_blocks == 0
    changed = np.zeros(40, dtype=bool)
    changed[10:14] = True
    out = _check_cleared(kind, blocks, changed, bits)
    assert _scan(kind, out).zero_scale_data_blocks == 0


@pytest.mark.parametrize("kind", ["Q2_K", "Q4_K", "Q5_K"])
def test_the_min_bits_under_a_zero_dmin_are_counted_and_cleared(kind: str) -> None:
    rng = np.random.default_rng(227)
    blocks = _ordinary(kind, 40, rng)
    blocks[20:25, _DMIN[kind] : _DMIN[kind] + 2] = 0
    bits = _bits_of(kind, _MIN_BITS[kind])
    rep = _scan(kind, blocks)
    assert rep.zero_scale_data_blocks == 0
    assert rep.partly_unused_data_blocks == 5
    assert [t["partly_unused_data_blocks"] for t in rep.suspicious_tensors] == [5]
    changed = np.zeros(40, dtype=bool)
    changed[20:25] = True
    out = _check_cleared(kind, blocks, changed, bits)
    assert _scan(kind, out).partly_unused_data_blocks == 0
    # The blocks keep their zero dmin, and the cleared mins are zero, so nothing is counted any more.
    assert not (out[20:25] & bits).any()


# For each type, the bits of the weights that sub-scale 0 multiplies.
_SUB_SCALE_PARTS = {
    "Q2_K": [(16, 32, 0x03)],
    "Q3_K": [(32, 48, 0x03), (0, 16, 0x01)],
    "Q4_K": [(16, 48, 0x0F)],
    "Q5_K": [(48, 80, 0x0F), (16, 48, 0x01)],
    "Q6_K": [(0, 16, 0x0F), (128, 144, 0x03)],
    "IQ4_XS": [(8, 24, 0xFF)],
    # The top bit of a scale byte of 0x80 is unused as well.
    "NVFP4": [(4, 12, 0xFF), (0, 1, 0x80)],
}


def _zero_sub_scale_0(kind: str, blocks: np.ndarray) -> None:
    if kind == "Q2_K":
        blocks[:, 0] &= 0xF0
    elif kind == "Q3_K":
        # The low 4 bits are 0 and the high 2 bits are 2: 32, which is decoded as zero.
        blocks[:, 96] &= 0xF0
        blocks[:, 104] = (blocks[:, 104] & 0xFC) | 2
    elif kind in ("Q4_K", "Q5_K"):
        blocks[:, 4] &= 0xC0
    elif kind == "Q6_K":
        blocks[:, 192] = 0
    elif kind == "IQ4_XS":
        blocks[:, 2] = (blocks[:, 2] & 0xFC) | 2
        blocks[:, 4] &= 0xF0
    elif kind == "NVFP4":
        blocks[:, 0] = 0x80


@pytest.mark.parametrize("kind", list(_SUB_SCALE_PARTS))
def test_the_part_under_a_zero_sub_scale_is_counted_and_cleared(kind: str) -> None:
    rng = np.random.default_rng(229)
    blocks = _ordinary(kind, 40, rng)
    _zero_sub_scale_0(kind, blocks[5:9])
    bits = _bits_of(kind, _SUB_SCALE_PARTS[kind])
    assert (blocks[5:9] & bits).any(axis=1).all()
    rep = _scan(kind, blocks)
    assert (rep.zero_scale_data_blocks, rep.partly_unused_data_blocks) == (0, 4)
    changed = np.zeros(40, dtype=bool)
    changed[5:9] = True
    _check_cleared(kind, blocks, changed, bits)


def test_an_iq4_xs_part_that_holds_what_the_quantizer_writes_is_empty() -> None:
    # The quantizer writes the index 8 into every byte of a part whose sub-scale rounds to zero.
    rng = np.random.default_rng(233)
    blocks = _ordinary("IQ4_XS", 20, rng)
    blocks[3:6, 2] = (blocks[3:6, 2] & 0xFC) | 2
    blocks[3:6, 4] &= 0xF0
    blocks[3:6, 8:24] = 0x88
    assert _scan("IQ4_XS", blocks).partly_unused_data_blocks == 0
    out, n_dead = _sanitize("IQ4_XS", blocks)
    assert n_dead == 0 and np.array_equal(out, blocks)
    blocks[4, 9] = 0x89
    assert _scan("IQ4_XS", blocks).partly_unused_data_blocks == 1
    out, n_dead = _sanitize("IQ4_XS", blocks)
    assert n_dead == 1 and not out[4, 8:24].any()
    assert np.array_equal(np.delete(out, 4, axis=0), np.delete(blocks, 4, axis=0))


def test_the_sub_scales_of_iq1_m_under_a_zero_scale_are_counted_and_cleared() -> None:
    # The indexes are all zero and only the 3-bit sub-scales in the low 12 bits of the scale words hold data.
    rng = np.random.default_rng(239)
    blocks = np.zeros((600, 56), dtype=np.uint8)
    words = rng.integers(0, 1 << 12, size=(600, 4)).astype("<u2")
    blocks[:, 48:56] = words.view(np.uint8)
    rep = _scan("IQ1_M", blocks)
    assert rep.zero_scale_data_blocks == 600
    out, n_dead = _sanitize("IQ1_M", blocks)
    assert n_dead == 600 and not out.any()
    assert np.array_equal(dequantize(out, "IQ1_M"), dequantize(blocks, "IQ1_M"))


@pytest.mark.parametrize("kind", ["MXFP4", "NVFP4"])
def test_the_second_code_for_zero_is_counted_and_cleared(kind: str) -> None:
    rng = np.random.default_rng(241)
    blocks = _ordinary(kind, 30, rng)
    start = 1 if kind == "MXFP4" else 4
    blocks[7, start + 3] = 0x48
    blocks[8, start + 5] = 0x8C
    blocks[9, start] = 0x88
    rep = _scan(kind, blocks)
    assert rep.partly_unused_data_blocks == 3
    out, n_dead = _sanitize(kind, blocks)
    assert n_dead == 3
    assert (out[7, start + 3], out[8, start + 5], out[9, start]) == (0x40, 0x0C, 0x00)
    assert np.array_equal(np.delete(out, [7, 8, 9], axis=0), np.delete(blocks, [7, 8, 9], axis=0))
    assert np.array_equal(dequantize(out, kind), dequantize(blocks, kind))


def test_the_top_bit_of_an_nvfp4_scale_is_unused_unless_the_other_bits_are_all_ones() -> None:
    rng = np.random.default_rng(251)
    blocks = _ordinary("NVFP4", 10, rng)
    blocks[2, 1] = 0xB8  # 0x38 with the top bit set: the same scale.
    blocks[3, 1] = 0xFF  # 0x7F decodes as zero, 0xFF does not.
    assert _scan("NVFP4", blocks).partly_unused_data_blocks == 1
    out, n_dead = _sanitize("NVFP4", blocks)
    assert n_dead == 1 and out[2, 1] == 0x38 and out[3, 1] == 0xFF
    assert np.array_equal(dequantize(out, "NVFP4"), dequantize(blocks, "NVFP4"))


def test_the_sums_of_q8_k_must_match_its_values_and_are_written_again() -> None:
    rng = np.random.default_rng(257)
    blocks = _ordinary("Q8_K", 12, rng)
    assert _scan("Q8_K", blocks).partly_unused_data_blocks == 0
    good = blocks.copy()
    blocks[4, 270] ^= 0x40
    blocks[6, 0:4] = 0  # A zero d leaves the values unused, and the sums of a clean block are then zero.
    rep = _scan("Q8_K", blocks)
    assert (rep.partly_unused_data_blocks, rep.zero_scale_data_blocks) == (1, 1)
    out, n_dead = _sanitize("Q8_K", blocks)
    assert n_dead == 2
    assert np.array_equal(out[4], good[4])
    assert not out[6, 4:].any()
    assert np.array_equal(np.delete(out, [4, 6], axis=0), np.delete(good, [4, 6], axis=0))
    assert np.array_equal(dequantize(out, "Q8_K"), dequantize(blocks, "Q8_K"))


_NEW_ZERO_SCALE_KINDS = ["Q4_1", "Q5_1", "Q8_1", "Q8_K", "Q1_0", "Q2_0", "TQ1_0", "TQ2_0"]


@pytest.mark.parametrize("kind", _NEW_ZERO_SCALE_KINDS)
def test_zero_scale_blocks_of_the_new_types_are_inspected_and_cleared(kind: str) -> None:
    rng = np.random.default_rng(263)
    layout = ZERO_SCALE_LAYOUTS[_type(kind)]
    start, stop = layout.unused_all.start, layout.unused_all.stop
    blocks = _ordinary(kind, 30, rng)
    d = layout.d
    assert d is not None
    blocks[10:16, d : d + layout.d_bytes] = 0
    blocks[12, start + 5 : start + 5 + len(_ELF_HEADER)] = np.frombuffer(_ELF_HEADER, dtype=np.uint8)
    rep = _scan(kind, blocks)
    assert rep.zero_scale_data_blocks == 6
    assert rep.content_evidence == ["Linux ELF Executable"]
    out, n_dead = _sanitize(kind, blocks)
    assert n_dead == 6
    assert not out[10:16, start:stop].any()
    assert np.array_equal(dequantize(out, kind), dequantize(blocks, kind))


# Python ports of the quantizers of llama.cpp at commit 9c003a97, for blocks of 32-bit floats. They follow
# quantize_row_*_ref in ggml-quants.c, which ggml_quantize_chunk calls for these types.
def _roundf(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.floor(np.abs(x) + np.float32(0.5))


def _inverse(d: np.ndarray) -> np.ndarray:
    return np.divide(np.float32(1), d, out=np.zeros_like(d), where=d != 0)


def _f16(values: np.ndarray) -> np.ndarray:
    return values.astype(np.float16).view(np.uint8).reshape(-1, 2)


def _quantize(kind: str, weights: np.ndarray) -> np.ndarray:
    elements = _BLOCKS[kind][0]
    x = weights.astype(np.float32).reshape(-1, elements)
    n = x.shape[0]
    if kind in ("Q4_1", "Q5_1"):
        top = 15 if kind == "Q4_1" else 31
        low, high = x.min(axis=1), x.max(axis=1)
        d = ((high - low) / np.float32(top)).astype(np.float32)
        q = np.minimum(top, np.trunc((x - low[:, None]) * _inverse(d)[:, None] + np.float32(0.5))).astype(np.uint32)
        head = np.concatenate([_f16(d), _f16(low)], axis=1)
        if kind == "Q4_1":
            return np.concatenate([head, ((q[:, :16] & 0xF) | ((q[:, 16:] & 0xF) << 4)).astype(np.uint8)], axis=1)
        qh = (((q >> 4) & 1) << np.arange(32, dtype=np.uint32)).sum(axis=1, dtype=np.uint32)
        qs = ((q[:, :16] & 0xF) | ((q[:, 16:] & 0xF) << 4)).astype(np.uint8)
        return np.concatenate([head, qh.astype("<u4").view(np.uint8).reshape(n, 4), qs], axis=1)
    if kind == "Q8_1":
        d = (np.abs(x).max(axis=1) / np.float32(127)).astype(np.float32)
        q = _roundf(x * _inverse(d)[:, None]).astype(np.int8)
        s = (q.astype(np.int32).sum(axis=1) * d).astype(np.float32)
        return np.concatenate([_f16(d), _f16(s), q.view(np.uint8)], axis=1)
    if kind == "Q1_0":
        d = (np.abs(x).sum(axis=1) / np.float32(elements)).astype(np.float32)
        return np.concatenate([_f16(d), np.packbits(x >= 0, axis=1, bitorder="little")], axis=1)
    if kind in ("Q2_0", "TQ2_0"):
        d = np.abs(x).max(axis=1)
        q = np.clip(_roundf(x * _inverse(d)[:, None]) + 1, 0, 3).astype(np.uint8)
        if kind == "Q2_0":
            qs = q[:, 0::4] | (q[:, 1::4] << 2) | (q[:, 2::4] << 4) | (q[:, 3::4] << 6)
            return np.concatenate([_f16(d), qs], axis=1)
        q = q.reshape(n, 2, 4, 32)
        qs = (q[:, :, 0] | (q[:, :, 1] << 2) | (q[:, :, 2] << 4) | (q[:, :, 3] << 6)).reshape(n, 64)
        return np.concatenate([qs, _f16(d)], axis=1)
    if kind == "TQ1_0":
        d = np.abs(x).max(axis=1)
        q = (_roundf(x * _inverse(d)[:, None]) + 1).astype(np.uint16)

        def pack(trits: np.ndarray) -> np.ndarray:
            value = np.zeros(trits.shape[:-1], dtype=np.uint16)
            for k in range(trits.shape[-1]):
                value = value * 3 + trits[..., k]
            return value

        first = pack(q[:, :160].reshape(n, 5, 32).transpose(0, 2, 1))
        second = pack(q[:, 160:240].reshape(n, 5, 16).transpose(0, 2, 1))
        third = pack(q[:, 240:].reshape(n, 4, 4).transpose(0, 2, 1)) * 3
        packed = np.concatenate([first, second, third], axis=1)
        return np.concatenate([((packed * 256 + 242) // 243).astype(np.uint8), _f16(d)], axis=1)
    raise ValueError(kind)


_FILLS = {"Q1_0": 0xFF, "Q2_0": 0x55, "TQ2_0": 0x55}


@pytest.mark.parametrize("kind", ["Q4_1", "Q5_1", "Q8_1", "Q1_0", "Q2_0", "TQ1_0", "TQ2_0"])
def test_the_quantizer_output_of_the_new_types_holds_no_data_or_ordinary_leftovers(kind: str) -> None:
    rng = np.random.default_rng(269)
    elements = _BLOCKS[kind][0]
    blocks = _quantize(kind, rng.standard_normal(elements * 400) * 0.05)
    # Weights of zero: the quantizer writes its fill, which holds no data.
    empty = _quantize(kind, np.zeros(elements * 50))
    rep = _scan(kind, np.concatenate([blocks, empty]))
    assert rep.zero_scale_blocks == 50 and rep.zero_scale_data_blocks == 0
    if kind in _FILLS:
        assert (empty[:, ZERO_SCALE_LAYOUTS[_type(kind)].unused_all] == _FILLS[kind]).all()
    if kind == "TQ1_0":
        assert (empty[:, :48] == 0x80).all() and (empty[:, 48:52] == 0x7F).all()
    # Tiny weights: the scale rounds to zero in 16 bits, but the values are already written.
    tiny = _quantize(kind, rng.standard_normal(elements * 2000) * 1e-9)
    rep = _scan(kind, tiny)
    assert rep.zero_scale_blocks == 2000
    assert rep.zero_scale_data_blocks > 1900
    assert rep.nonzero_payload_in_dead_blocks == 0 and rep.content_evidence == []
    out, n_dead = _sanitize(kind, tiny)
    assert n_dead == rep.zero_scale_data_blocks
    assert np.array_equal(dequantize(out, kind), dequantize(tiny, kind))


def _quantize_5_bits(kind: str, weights: np.ndarray) -> np.ndarray:
    """Q5_0 blocks as quantize_row_q5_0_ref writes them."""
    assert kind == "Q5_0"
    x = weights.astype(np.float32).reshape(-1, 32)
    peak = x[np.arange(x.shape[0]), np.argmax(np.abs(x), axis=1)]
    d = (peak / np.float32(-16)).astype(np.float32)
    q = np.minimum(31, np.trunc(x * _inverse(d)[:, None] + np.float32(16.5))).astype(np.uint32)
    qh = (((q >> 4) & 1) << np.arange(32, dtype=np.uint32)).sum(axis=1, dtype=np.uint32)
    qs = ((q[:, :16] & 0xF) | ((q[:, 16:] & 0xF) << 4)).astype(np.uint8)
    return np.concatenate([_f16(d), qh.astype("<u4").view(np.uint8).reshape(-1, 4), qs], axis=1)


def test_q5_0_leftovers_are_not_flat_and_random_values_are() -> None:
    rng = np.random.default_rng(271)
    tiny = _quantize_5_bits("Q5_0", rng.standard_normal(32 * 3000) * 1e-9)
    rep = _scan("Q5_0", tiny)
    assert rep.zero_scale_data_blocks > 2900 and rep.nonzero_payload_in_dead_blocks == 0
    tiny[:, 2:22] = rng.integers(0, 256, size=(3000, 20), dtype=np.uint8)
    assert _scan("Q5_0", tiny).nonzero_payload_in_dead_blocks == 3000


@pytest.mark.parametrize(("kind", "low_bits"), [("Q3_K", slice(32, 96)), ("Q5_0", slice(6, 22)), ("Q5_K", slice(48, 176))])
def test_random_low_bits_under_a_zero_scale_are_flat(kind: str, low_bits: slice) -> None:
    # The high bits stay as a quantizer writes them. The values that the dequantizer reads are then spread
    # nearly evenly, although the bytes of the high bits are not.
    rng = np.random.default_rng(277)
    size = _BLOCKS[kind][1]
    n = 2000
    blocks = np.zeros((n, size), dtype=np.uint8)
    high = {"Q3_K": slice(0, 32), "Q5_0": slice(2, 6), "Q5_K": slice(16, 48)}[kind]
    # Each byte of high bits is all ones or all zeros, so these bytes are far from flat.
    blocks[:, high] = np.where(rng.random((n, high.stop - high.start)) < 0.5, 0xFF, 0x00)
    blocks[:, low_bits] = rng.integers(0, 256, size=(n, low_bits.stop - low_bits.start), dtype=np.uint8)
    if kind == "Q5_K":
        blocks[:, 2:4] = _half(0.01)
    rep = _scan(kind, blocks)
    assert rep.zero_scale_data_blocks == n
    assert rep.nonzero_payload_in_dead_blocks >= n - ZERO_SCALE_LAYOUTS[_type(kind)].flat_window


# Tensors whose data lies outside the file.
def _gguf(path: Path, ggml_type: int, dims: tuple[int, ...], data: bytes, rel_offset: int = 0) -> Path:
    kvs = [("general.architecture", int(GGUFValueType.STRING), "llama")]
    buf = bytearray(GGUF_MAGIC)
    buf += struct.pack("<IQQ", 3, 1, len(kvs))
    for kv in kvs:
        buf += _pack_kv(*kv)
    buf += _pack_tensor_info("blk.0.ffn_up.weight", dims, ggml_type, rel_offset)
    buf += b"\x00" * (align_offset(len(buf), GGUF_DEFAULT_ALIGNMENT) - len(buf))
    buf += data
    path.write_bytes(bytes(buf))
    return path


@pytest.mark.parametrize("kind", ["F32", "Q4_1", "Q8_0", "IQ4_XS", "TQ2_0", "UNKNOWN"])
@pytest.mark.parametrize("where", ["past the end", "across the end"])
def test_a_tensor_whose_data_lies_outside_the_file_is_reported(tmp_path: Path, kind: str, where: str) -> None:
    ggml_type = 99 if kind == "UNKNOWN" else _type(kind)
    elements, size = GGML_BLOCK_INFO.get(ggml_type, (32, 18))
    dims = (elements * 8,)
    data = bytes(8 * size)
    inside = _gguf(tmp_path / "inside.gguf", ggml_type, dims, data)
    if kind != "UNKNOWN":
        assert scan_local_gguf(inside).verdict == "CLEAN"
    if where == "past the end":
        path = _gguf(tmp_path / "outside.gguf", ggml_type, dims, data, rel_offset=1 << 40)
    else:
        if kind == "UNKNOWN":
            pytest.skip("The size of a tensor of an unknown type is not known.")
        path = _gguf(tmp_path / "outside.gguf", ggml_type, dims, data[: len(data) - 1])
    res = scan_local_gguf(path)
    assert res.error is None
    assert res.verdict == "SUSPICIOUS"
    assert [a for a in res.anomalies if a.startswith("Tensor data outside the file: 1 tensor(s)")], res.anomalies
    # Only the tensor table is needed, so the check runs on a header read over the network too.
    raw = path.read_bytes()
    rep = parse_gguf_partial_bytes(raw[: len(raw) - len(data) + 1], total_file_size=len(raw))
    assert [a for a in rep.parser_anomalies if a.startswith("Tensor data outside the file")]


def test_the_scan_reports_partly_unused_blocks_without_changing_the_verdict(tmp_path: Path) -> None:
    rng = np.random.default_rng(281)
    blocks = _ordinary("Q4_K", 16, rng)
    blocks[3:8, 2:4] = 0
    path = _gguf(tmp_path / "mins.gguf", _type("Q4_K"), (_QK_K * 16,), blocks.tobytes())
    res = scan_local_gguf(path)
    assert res.verdict == "CLEAN"
    assert (res.partly_unused_data_blocks, res.zero_scale_data_blocks) == (5, 0)
    assert [t["partly_unused_data_blocks"] for t in res.zero_scale_tensors] == [5]
