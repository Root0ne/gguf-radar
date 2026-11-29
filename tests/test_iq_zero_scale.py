"""Tests for the zero-scale checks of the IQ types.

The bytes of real IQ blocks are indexes into lookup tables. Here they are imitated by bytes whose 4-bit
values follow a different, fixed distribution at every position of the block, which is how real indexes
behave: each position on its own is far from uniform, but all positions together are nearly flat.
"""

from __future__ import annotations

import io

import numpy as np

from gguf_radar.cdr import canonicalize_tensor_bytes
from gguf_radar.parser import (
    GGML_BLOCK_INFO,
    ZERO_SCALE_FLAT_WINDOW_BYTES,
    ZERO_SCALE_LAYOUTS,
    DeadBlockStegoReport,
    GGMLQuantType,
    TensorEntry,
    _SafeReader,
    layout_scale_u16,
    scan_dead_blocks,
)

try:
    import pytest
except ImportError:  # The file also runs without pytest, see the end.

    class _Mark:
        def __init__(self, name: str, args: tuple) -> None:
            self.name, self.args = name, args

    class _Marks:
        @staticmethod
        def parametrize(*args):
            def mark(func):
                func.pytestmark = [*getattr(func, "pytestmark", []), _Mark("parametrize", args)]
                return func

            return mark

    class pytest:  # noqa: N801
        mark = _Marks()

# Block size, offset of d (None for IQ1_M, whose scale is split up) and the unused bytes, from ggml-common.h.
_IQ = {
    "IQ2_XXS": (GGMLQuantType.IQ2_XXS, 66, 0, (2, 66)),
    "IQ2_XS": (GGMLQuantType.IQ2_XS, 74, 0, (2, 74)),
    "IQ2_S": (GGMLQuantType.IQ2_S, 82, 0, (2, 82)),
    "IQ3_XXS": (GGMLQuantType.IQ3_XXS, 98, 0, (2, 98)),
    "IQ3_S": (GGMLQuantType.IQ3_S, 110, 0, (2, 110)),
    "IQ1_S": (GGMLQuantType.IQ1_S, 50, 0, (2, 50)),
    "IQ1_M": (GGMLQuantType.IQ1_M, 56, None, (0, 48)),
    "IQ4_NL": (GGMLQuantType.IQ4_NL, 18, 0, (2, 18)),
    "IQ4_XS": (GGMLQuantType.IQ4_XS, 136, 0, (2, 136)),
}
# What llama.cpp's quantizers (ggml_quantize_chunk) write for a block whose weights are all zero.
_ZERO_WEIGHT_BLOCK = {
    "IQ4_NL": bytes.fromhex("0000") + b"\x88" * 16,
    "IQ4_XS": bytes.fromhex("0080aaaa00000000") + b"\x88" * 128,
}
_NORMAL_SCALE = int(np.float16(0.01).view(np.uint16))
_TINY_SCALE = 0x0003  # a subnormal 16-bit float
_ROW_BLOCKS = 512
_ELF_HEADER = b"\x7fELF\x02\x01\x01"


def _width(kind: str) -> int:
    start, stop = _IQ[kind][3]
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


def _put_scale(blocks: np.ndarray, kind: str, scale: int | np.ndarray) -> None:
    scale = np.broadcast_to(np.asarray(scale, dtype=np.uint16), (blocks.shape[0],))
    if _IQ[kind][2] is None:
        words = blocks[:, 48:56].copy().view("<u2")
        for i in range(4):
            words[:, i] = (words[:, i] & 0x0FFF) | (((scale >> (4 * i)) & 0xF) << 12)
        blocks[:, 48:56] = words.view(np.uint8)
    else:
        blocks[:, 0:2] = scale.astype("<u2").view(np.uint8).reshape(-1, 2)


def _blocks(kind: str, n: int, scale: int, payload: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    _, size, _, (start, stop) = _IQ[kind]
    blocks = rng.integers(0, 256, size=(n, size), dtype=np.uint8)
    blocks[:, start:stop] = payload
    _put_scale(blocks, kind, scale)
    return blocks


def _model_rows(kind: str, profile: np.ndarray, rng: np.random.Generator, rows: int = 16) -> np.ndarray:
    n = rows * _ROW_BLOCKS
    return _blocks(kind, n, _NORMAL_SCALE, _index_bytes(profile, n, rng), rng)


def _tiny_row(kind: str, profile: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return _blocks(kind, _ROW_BLOCKS, _TINY_SCALE, _index_bytes(profile, _ROW_BLOCKS, rng), rng)


def _scan(kind: str, blocks: np.ndarray, **options) -> DeadBlockStegoReport:
    ggml_type = int(_IQ[kind][0])
    elems = GGML_BLOCK_INFO[ggml_type][0]
    tensor = TensorEntry(
        index=0,
        name="blk.0.ffn_up.weight",
        dims=(elems * _ROW_BLOCKS, blocks.shape[0] // _ROW_BLOCKS),
        ggml_type=ggml_type,
        rel_offset=0,
        abs_offset=0,
        byte_size=blocks.nbytes,
    )
    return scan_dead_blocks(_SafeReader(io.BytesIO(blocks.tobytes())), [tensor], **options)


def _with_zero_run(kind: str, payload: np.ndarray, rng: np.random.Generator, start: int = 50) -> tuple[np.ndarray, int]:
    """Normal rows, then rows of tiny weights in which a stretch of blocks has a zero scale and holds `payload`."""
    profile = _profile(kind, rng)
    n_rows = (start + payload.shape[0]) // _ROW_BLOCKS + 1
    tiny = np.concatenate([_tiny_row(kind, profile, rng) for _ in range(n_rows)])
    _, _, _, (a, b) = _IQ[kind]
    n = payload.shape[0]
    tiny[start : start + n, a:b] = payload
    _put_scale(tiny[start : start + n], kind, 0)
    return np.concatenate([_model_rows(kind, profile, rng), tiny, _model_rows(kind, profile, rng, rows=2)]), n


def _window_blocks(kind: str) -> int:
    return ZERO_SCALE_FLAT_WINDOW_BYTES // _width(kind)


def test_iq_layouts_follow_the_block_structs() -> None:
    iq_types = {t for t, layout in ZERO_SCALE_LAYOUTS.items() if layout.iq}
    assert iq_types == {int(t) for t, *_ in _IQ.values()}
    for kind, (ggml_type, size, d_at, (start, stop)) in _IQ.items():
        layout = ZERO_SCALE_LAYOUTS[ggml_type]
        assert GGML_BLOCK_INFO[int(ggml_type)][1] == layout.block_bytes == size, kind
        assert layout.dmin is None and layout.flat is None, kind
        assert not layout.negative_zero_is_finding, kind
        assert (layout.unused_all.start, layout.unused_all.stop) == (start, stop), kind
        assert layout.unused_values == layout.unused_all, kind
        assert layout.iq1m_scale == (d_at is None), kind
        if d_at is not None:
            assert layout.d == d_at, kind
        fill = _ZERO_WEIGHT_BLOCK.get(kind)
        assert layout.quantizer_fill == (fill[start:stop] if fill else None), kind


def test_iq1m_scale_is_put_together_from_four_words() -> None:
    rng = np.random.default_rng(5)
    blocks = rng.integers(0, 256, size=(64, 56), dtype=np.uint8)
    values = rng.integers(0, 1 << 16, size=64).astype(np.uint16)
    _put_scale(blocks, "IQ1_M", values)
    assert np.array_equal(layout_scale_u16(blocks, ZERO_SCALE_LAYOUTS[GGMLQuantType.IQ1_M]), values)


@pytest.mark.parametrize("kind", list(_IQ))
def test_blocks_of_zero_weights_hold_no_data(kind: str) -> None:
    rng = np.random.default_rng(11)
    _, size, _, _ = _IQ[kind]
    empty = np.frombuffer(_ZERO_WEIGHT_BLOCK.get(kind, bytes(size)), dtype=np.uint8)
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
    for chunk in (37, _ROW_BLOCKS, 50 + n):
        pieces = _scan(kind, blocks, chunk_bytes=chunk * _IQ[kind][1])
        assert pieces.nonzero_payload_in_dead_blocks == whole.nonzero_payload_in_dead_blocks, chunk
        assert pieces.suspicious_tensors == whole.suspicious_tensors, chunk
    assert whole.suspicious_tensors[0]["isolated_blocks"] == 4


@pytest.mark.parametrize("kind", list(_IQ))
def test_sanitize_clears_the_unused_bytes_of_iq_zero_scale_blocks(kind: str) -> None:
    rng = np.random.default_rng(19)
    profile = _profile(kind, rng)
    blocks = _model_rows(kind, profile, rng, rows=1)
    _put_scale(blocks[40:60], kind, 0)
    out, n_dead, n_neg = canonicalize_tensor_bytes(blocks.tobytes(), int(_IQ[kind][0]))
    after = np.frombuffer(out, dtype=np.uint8).reshape(blocks.shape)
    a, b = _IQ[kind][3]
    assert n_dead == 20 and n_neg == 0
    assert not after[40:60, a:b].any()
    keep = np.ones(blocks.shape, dtype=bool)
    keep[40:60, a:b] = False
    assert np.array_equal(after[keep], blocks[keep])


if __name__ == "__main__":
    # Runs without pytest: every test, with every parameter.
    import sys

    failed = 0
    for name, func in sorted(globals().items()):
        if not name.startswith("test_") or not callable(func):
            continue
        marks = getattr(func, "pytestmark", [])
        params = [m.args[1] for m in marks if m.name == "parametrize"]
        cases = [(p,) for p in params[0]] if params else [()]
        for case in cases:
            try:
                func(*case)
                print(f"ok   {name}{list(case) if case else ''}")
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print(f"FAIL {name}{list(case) if case else ''}: {type(exc).__name__}: {exc}")
    print("failed:", failed)
    sys.exit(1 if failed else 0)
