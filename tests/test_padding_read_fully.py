"""A local scan reads all padding and all bytes after the last tensor, in pieces of bounded size.

Every marker is harmless: the skeleton of an MZ and PE header without code, followed by filler.
"""

from __future__ import annotations

import io
import struct
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from gguf_radar.cdr import _pack_kv, _pack_tensor_info
from gguf_radar.hf_scanner import scan_local_gguf
from gguf_radar.parser import (
    GGUF_MAGIC,
    REGION_CHUNK_BYTES,
    GGMLQuantType,
    GGUFValueType,
    align_offset,
    inspect_slack_bytes,
    inspect_slack_region,
    parse_gguf_file,
)

MIB = 1024 * 1024
PE_LABEL = "Windows PE/MZ Executable"


def _marker() -> bytes:
    """An MZ header whose e_lfanew points to a PE signature, then filler. It holds no code."""
    head = bytearray(0x80)
    head[0:4] = b"MZ\x90\x00"
    struct.pack_into("<I", head, 0x3C, 0x80)
    return bytes(head) + b"PE\x00\x00" + b"\x4c\x01" + b"F" * 250


MARKER = _marker()
TENSOR = struct.pack("<32f", *[0.5] * 32)


def _two_tensor_gguf(path: Path, alignment: int) -> dict[str, tuple[int, int]]:
    """Writes a GGUF v3 file with two F32 tensors one alignment apart, padded to the alignment at the end.

    The padding is left as holes in the file, so a file of 96 MiB takes little space where the file system
    supports it. Returns the start and end of the header padding, the gap and the bytes after the last tensor.
    """
    kvs = [
        ("general.architecture", int(GGUFValueType.STRING), "llama"),
        ("general.alignment", int(GGUFValueType.UINT32), alignment),
    ]
    head = bytearray(GGUF_MAGIC + struct.pack("<IQQ", 3, 2, len(kvs)))
    for kv in kvs:
        head += _pack_kv(*kv)
    for name, rel in (("a", 0), ("b", alignment)):
        head += _pack_tensor_info(name, (32,), int(GGMLQuantType.F32), rel)
    data = align_offset(len(head), alignment)
    with path.open("wb") as f:
        f.write(head)
        f.seek(data)
        f.write(TENSOR)
        f.seek(data + alignment)
        f.write(TENSOR)
        f.truncate(data + 2 * alignment)
    return {
        "header": (len(head), data),
        "gap": (data + len(TENSOR), data + alignment),
        "end": (data + alignment + len(TENSOR), data + 2 * alignment),
    }


def _put(path: Path, offset: int, data: bytes) -> None:
    with path.open("r+b") as f:
        f.seek(offset)
        f.write(data)


def _place(start: int, end: int, straddle: bool) -> int:
    """An offset in the region past the old limits where they allow it: the first 16 MiB of the header padding,
    gaps up to 4 MiB, and the first 4 MiB and last 64 KiB after the last tensor. With straddle, the marker
    signature crosses the border of two pieces."""
    rel = min(20 * MIB, end - start - 2 * MIB)
    if straddle:
        rel = rel // REGION_CHUNK_BYTES * REGION_CHUNK_BYTES - 2
    return start + rel


@pytest.mark.parametrize("alignment", [8 * MIB, 32 * MIB], ids=["8MiB", "32MiB"])
def test_the_padding_of_a_large_alignment_is_clean(tmp_path: Path, alignment: int) -> None:
    path = tmp_path / "clean.gguf"
    _two_tensor_gguf(path, alignment)
    rep = parse_gguf_file(path)
    assert rep.padding_bytes_not_read == 0 and rep.eof_bytes_not_read == 0
    res = scan_local_gguf(path)
    assert res.verdict == "CLEAN" and res.not_checked == []


@pytest.mark.parametrize("straddle", [False, True], ids=["far", "across-pieces"])
@pytest.mark.parametrize("region", ["header", "gap", "end"])
@pytest.mark.parametrize("alignment", [8 * MIB, 32 * MIB], ids=["8MiB", "32MiB"])
def test_a_marker_anywhere_in_the_padding_is_found(
    tmp_path: Path, alignment: int, region: str, straddle: bool
) -> None:
    path = tmp_path / "marked.gguf"
    regions = _two_tensor_gguf(path, alignment)
    start, end = regions[region]
    at = _place(start, end, straddle)
    _put(path, at, MARKER)

    rep = parse_gguf_file(path)
    assert rep.padding_bytes_not_read == 0 and rep.eof_bytes_not_read == 0
    covering = [sf for sf in rep.slack_findings if sf.start_offset <= at < sf.start_offset + sf.byte_length]
    assert len(covering) == 1
    assert covering[0].nonzero_bytes == len(MARKER) - MARKER.count(0)
    assert f"{PE_LABEL} @ +{at - start}" in covering[0].magic_hits

    res = scan_local_gguf(path)
    assert res.verdict == "MALICIOUS"
    assert res.not_checked == []


def test_bytes_before_the_first_tensor_are_read_past_4_mib(tmp_path: Path) -> None:
    # The first tensor starts 8 MiB into the data section.
    path = tmp_path / "lead.gguf"
    kvs = [("general.architecture", int(GGUFValueType.STRING), "llama")]
    head = bytearray(GGUF_MAGIC + struct.pack("<IQQ", 3, 1, len(kvs)))
    head += _pack_kv(*kvs[0])
    head += _pack_tensor_info("a", (32,), int(GGMLQuantType.F32), 8 * MIB)
    data = align_offset(len(head), 32)
    with path.open("wb") as f:
        f.write(head)
        f.seek(data + 8 * MIB)
        f.write(TENSOR)
    assert scan_local_gguf(path).verdict == "CLEAN"
    _put(path, data + 6 * MIB, MARKER)
    rep = parse_gguf_file(path)
    assert [sf.region for sf in rep.slack_findings] == ["before_first_tensor"]
    assert f"{PE_LABEL} @ +{6 * MIB}" in rep.slack_findings[0].magic_hits
    assert scan_local_gguf(path).verdict == "MALICIOUS"


def _mixed_region() -> bytes:
    """Zeros with signatures, text, system call stubs and random bytes at many places."""
    rng = np.random.default_rng(7)
    raw = bytearray(40000)
    raw[100:104] = b"PK\x03\x04"
    raw[997:1011] = b"#!/usr/bin/env"
    raw[2000:2005] = b"short"
    raw[2047:2053] = b"exact6"
    raw[3000:3300] = b"T" * 300
    stubs = bytes.fromhex("6a27580f05") + b"\x00" * 7 + bytes.fromhex("31ff6a3c580f05")
    raw[5000 : 5000 + len(stubs)] = stubs
    a64 = bytes.fromhex("881580d2010000d4a80b80d2000080d2010000d4")
    raw[9000 : 9000 + len(a64)] = a64
    raw[12000:16000] = rng.integers(0, 256, 4000, dtype=np.uint8).tobytes()
    raw[20000 : 20000 + len(MARKER)] = MARKER
    raw[30000:30010] = b"tail text "
    raw[39990:40000] = b"0123456789"
    return bytes(raw)


@pytest.mark.parametrize("chunk", [1, 2, 5, 10, 13, 64, 999, 4096, 32 * 1024 + 7, 1 << 20])
def test_the_result_does_not_depend_on_the_size_of_the_pieces(chunk: int) -> None:
    raw = _mixed_region()
    whole = inspect_slack_bytes("r", 10, raw)
    assert any(PE_LABEL in h for h in whole.magic_hits)
    assert any("syscall stubs" in h for h in whole.magic_hits)
    assert len(whole.ascii_snippets) == 6
    assert inspect_slack_region(io.BytesIO(b"\xff" * 10 + raw + b"\xff"), "r", 10, len(raw), chunk) == whole
    # The sixth run of text ends in a piece in which a seventh starts.
    runs = b"\x00".join([b"aaaaaaa"] * 5) + b"\x00" + b"x" * 10 + b"\x00bbbbbbbb\x00cccccccc\x00"
    assert inspect_slack_region(io.BytesIO(runs), "r", 0, len(runs), chunk) == inspect_slack_bytes("r", 0, runs)


def test_random_regions_give_the_same_result_in_pieces() -> None:
    rng = np.random.default_rng(11)
    parts = [b"PK\x03\x04", b"MZ\x90\x00", b"#!/bin/", bytes.fromhex("6a27580f05"), b"\x7fELF"]
    for _ in range(300):
        raw = bytearray()
        while len(raw) < 200:
            kind = rng.integers(0, 4)
            if kind == 0:
                raw += bytes(int(rng.integers(1, 12)))
            elif kind == 1:
                raw += bytes(rng.integers(0x20, 0x7F, int(rng.integers(1, 12)), dtype=np.uint8))
            elif kind == 2:
                raw += parts[int(rng.integers(0, len(parts)))]
            else:
                raw += bytes(rng.integers(0, 256, int(rng.integers(1, 8)), dtype=np.uint8))
        raw = bytes(raw)
        chunk = int(rng.integers(1, 65))
        assert inspect_slack_region(io.BytesIO(raw), "r", 0, len(raw), chunk) == inspect_slack_bytes("r", 0, raw)


@pytest.mark.parametrize("chunk", [3, 7, 64])
def test_a_signature_is_found_at_every_place_around_a_border(chunk: int) -> None:
    for sig in (b"#!/usr/bin/env", b"MZ\x90\x00", bytes.fromhex("6a27580f0531ff6a3c580f05")):
        for at in range(2 * chunk - len(sig), 2 * chunk + 1):
            raw = bytearray(4 * chunk + len(sig))
            raw[at : at + len(sig)] = sig
            whole = inspect_slack_bytes("r", 0, bytes(raw))
            assert whole.magic_hits
            assert inspect_slack_region(io.BytesIO(bytes(raw)), "r", 0, len(raw), chunk) == whole


@pytest.mark.parametrize("size", [8 * MIB, 16 * MIB])
def test_the_memory_of_the_region_check_does_not_grow_with_the_region(tmp_path: Path, size: int) -> None:
    # Bytes that are not zero, so that every check runs on every piece.
    path = tmp_path / "region.bin"
    unit = np.random.default_rng(1).integers(1, 256, MIB, dtype=np.uint8).tobytes()
    with path.open("wb") as f:
        for _ in range(size // MIB):
            f.write(unit)
    with path.open("rb") as f:
        tracemalloc.start()
        sf = inspect_slack_region(f, "r", 0, size)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    assert sf.nonzero_bytes == size
    assert peak < REGION_CHUNK_BYTES + 1 * MIB


def test_the_gap_after_a_tensor_of_an_unknown_type_stays_unchecked(tmp_path: Path) -> None:
    # The size of the first tensor is not known, so where its data ends and the padding starts is not known.
    path = tmp_path / "unknown.gguf"
    head = bytearray(GGUF_MAGIC + struct.pack("<IQQ", 3, 2, 0))
    head += _pack_tensor_info("a", (32,), 999, 0)
    head += _pack_tensor_info("b", (32,), int(GGMLQuantType.F32), 4096)
    data = align_offset(len(head), 32)
    path.write_bytes(bytes(head) + b"\x00" * (data - len(head)) + TENSOR + b"\x00" * (4096 - len(TENSOR)) + TENSOR)
    res = scan_local_gguf(path)
    assert res.verdict == "INCOMPLETE"
    assert ("padding", "partly_checked") in [(e["part"], e["status"]) for e in res.not_checked]


def _tensors_gguf(path: Path, tensors: list[tuple[str, tuple[int, ...], int]], marker_at: int | None = None) -> None:
    """F32 tensors (name, shape, offset) of 0.5 each, with zero padding and an optional marker in the data section."""
    head = bytearray(GGUF_MAGIC + struct.pack("<IQQ", 3, len(tensors), 0))
    for name, shape, rel in tensors:
        head += _pack_tensor_info(name, shape, int(GGMLQuantType.F32), rel)
    data = align_offset(len(head), 32)
    body = bytearray(max(rel + 4 * int(np.prod(shape)) for _, shape, rel in tensors))
    for _, shape, rel in tensors:
        n = int(np.prod(shape))
        body[rel : rel + 4 * n] = struct.pack(f"<{n}f", *[0.5] * n)
    if marker_at is not None:
        body[marker_at : marker_at + len(MARKER)] = MARKER
    path.write_bytes(bytes(head) + bytes(data - len(head)) + bytes(body))


def test_the_gap_after_a_tensor_without_elements_is_read(tmp_path: Path) -> None:
    layout = [("empty", (0,), 0), ("b", (32,), 4096)]
    _tensors_gguf(tmp_path / "clean.gguf", layout)
    clean = scan_local_gguf(tmp_path / "clean.gguf")
    assert clean.verdict == "CLEAN" and clean.not_checked == []
    _tensors_gguf(tmp_path / "marked.gguf", layout, marker_at=1000)
    res = scan_local_gguf(tmp_path / "marked.gguf")
    assert res.verdict == "MALICIOUS" and res.not_checked == []


def test_a_tensor_without_elements_inside_another_tensor_is_not_a_gap(tmp_path: Path) -> None:
    # The empty tensor sorts after the real one at the same offset. The data of the real tensor is not padding.
    # The overlap check reports the two tensors, which is a separate finding.
    _tensors_gguf(tmp_path / "same.gguf", [("a", (256,), 0), ("empty", (0,), 0), ("b", (32,), 1024)])
    rep = parse_gguf_file(tmp_path / "same.gguf")
    assert rep.slack_findings == [] and rep.padding_bytes_not_read == 0
    res = scan_local_gguf(tmp_path / "same.gguf")
    assert res.slack_nonzero_bytes == 0 and res.not_checked == []
    assert res.anomalies == ["Overlapping tensor ranges: a and empty"]
