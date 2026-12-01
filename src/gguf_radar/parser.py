"""Zero-execution GGUF v1/v2/v3 binary parser and container anomaly detector.

Supports full local `.gguf` files as well as partial header buffers fetched via
HTTP Range requests for zero-download remote inspection.
"""

from __future__ import annotations

import hashlib
import io
import math
import os
import re
import stat
import struct
from collections import Counter, deque
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from .unused_tokens import (
    MERGES_KEY,
    PRE_TOKENIZER_KEY,
    PREPEND_SCHEME_KEY,
    TOKEN_TYPES_KEY,
    TOKENIZER_MODEL_KEY,
    TOKENS_KEY,
    UnusedTokenCheck,
    check_unused_tokens,
)

GGUF_MAGIC = b"GGUF"
GGUF_DEFAULT_ALIGNMENT = 32

# The arrays that the check of UNUSED tokens reads. See `gguf_radar.unused_tokens`.
TOKENIZER_ARRAY_KEYS = frozenset({TOKENS_KEY, TOKEN_TYPES_KEY, MERGES_KEY})
# Keys whose last value the check of UNUSED tokens needs.
_TOKENIZER_SETTING_KEYS = frozenset({TOKENIZER_MODEL_KEY, PRE_TOKENIZER_KEY, PREPEND_SCHEME_KEY})


class GGUFValueType(IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


class GGMLQuantType(IntEnum):
    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q4_1 = 3
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8
    Q8_1 = 9
    Q2_K = 10
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    Q8_K = 15
    IQ2_XXS = 16
    IQ2_XS = 17
    IQ3_XXS = 18
    IQ1_S = 19
    IQ4_NL = 20
    IQ3_S = 21
    IQ2_S = 22
    IQ4_XS = 23
    I8 = 24
    I16 = 25
    I32 = 26
    I64 = 27
    F64 = 28
    IQ1_M = 29
    BF16 = 30
    TQ1_0 = 34
    TQ2_0 = 35
    MXFP4 = 39
    NVFP4 = 40
    Q1_0 = 41
    Q2_0 = 42
    F8_E4M3 = 43


# (block_elements, block_byte_size) matching upstream llama.cpp / ggml
GGML_BLOCK_INFO: dict[int, tuple[int, int]] = {
    0: (1, 4),       # F32
    1: (1, 2),       # F16
    2: (32, 18),     # Q4_0
    3: (32, 20),     # Q4_1
    6: (32, 22),     # Q5_0
    7: (32, 24),     # Q5_1
    8: (32, 34),     # Q8_0
    9: (32, 36),     # Q8_1
    10: (256, 84),   # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    16: (256, 66),   # IQ2_XXS
    17: (256, 74),   # IQ2_XS
    18: (256, 98),   # IQ3_XXS
    19: (256, 50),   # IQ1_S
    20: (32, 18),    # IQ4_NL
    21: (256, 110),  # IQ3_S
    22: (256, 82),   # IQ2_S
    23: (256, 136),  # IQ4_XS
    24: (1, 1),      # I8
    25: (1, 2),      # I16
    26: (1, 4),      # I32
    27: (1, 8),      # I64
    28: (1, 8),      # F64
    29: (256, 56),   # IQ1_M
    30: (1, 2),      # BF16
    34: (256, 54),   # TQ1_0
    35: (256, 66),   # TQ2_0
    39: (32, 17),    # MXFP4
    40: (64, 36),    # NVFP4
    41: (128, 18),   # Q1_0
    42: (64, 18),    # Q2_0
    43: (1, 1),      # F8_E4M3
}

SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    GGUFValueType.UINT8: ("<B", 1),
    GGUFValueType.INT8: ("<b", 1),
    GGUFValueType.UINT16: ("<H", 2),
    GGUFValueType.INT16: ("<h", 2),
    GGUFValueType.UINT32: ("<I", 4),
    GGUFValueType.INT32: ("<i", 4),
    GGUFValueType.FLOAT32: ("<f", 4),
    GGUFValueType.BOOL: ("<B", 1),
    GGUFValueType.UINT64: ("<Q", 8),
    GGUFValueType.INT64: ("<q", 8),
    GGUFValueType.FLOAT64: ("<d", 8),
}

EMBEDDED_MAGIC_SIGNATURES: list[tuple[bytes, str]] = [
    (b"PK\x03\x04", "ZIP/Wheel/JAR Local File Header"),
    (b"PK\x05\x06", "ZIP End of Central Directory (Polyglot Archive)"),
    (b"\x7fELF", "Linux ELF Executable"),
    (b"MZ\x90\x00", "Windows PE/MZ Executable"),
    (b"MZ\x78\x00", "Windows PE/MZ Executable"),
    (b"\xca\xfe\xba\xbe", "Mach-O Fat Binary / Java Class"),
    (b"\x80\x04\x95", "Python Pickle Protocol 4 Frame"),
    (b"\x80\x05\x95", "Python Pickle Protocol 5 Frame"),
    (b"#!/bin/", "Unix Shell Script Shebang"),
    (b"#!/usr/bin/env", "Unix Env Script Shebang"),
]


def align_offset(offset: int, alignment: int) -> int:
    if alignment <= 1:
        return offset
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = Counter(data)
    n = len(data)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


@dataclass
class RawKVEntry:
    index: int
    start_offset: int
    end_offset: int
    key: str
    value_type: int
    value: Any
    array_elem_type: int | None = None
    array_len: int | None = None


@dataclass
class TensorEntry:
    index: int
    name: str
    dims: tuple[int, ...]
    ggml_type: int
    rel_offset: int
    abs_offset: int = 0
    byte_size: int = 0

    @property
    def n_elements(self) -> int:
        prod = 1
        for d in self.dims:
            prod *= d
        return prod

    @property
    def type_name(self) -> str:
        try:
            return GGMLQuantType(self.ggml_type).name
        except ValueError:
            return f"UNKNOWN_{self.ggml_type}"


@dataclass
class SlackFinding:
    region: str
    start_offset: int
    byte_length: int
    nonzero_bytes: int
    entropy: float
    ascii_snippets: list[str] = field(default_factory=list)
    magic_hits: list[str] = field(default_factory=list)
    sha256: str = ""


@dataclass
class DeadBlockStegoReport:
    tensors_scanned: int = 0
    total_blocks_scanned: int = 0
    zero_scale_blocks: int = 0
    neg_zero_scale_blocks: int = 0
    # Zero-scale blocks that hold non-zero bytes. The quantizer leaves such bytes behind
    # when a small scale rounds to zero, so this count alone does not affect the verdict.
    zero_scale_data_blocks: int = 0
    # Of those, the blocks whose bytes do not look like quantizer output: Q8_0 blocks that break
    # the quantizer's rule, blocks in a stretch that is as flat as encrypted data and, in the IQ types,
    # blocks that sit among blocks of ordinary scales or that are flat and unlike their tensor's blocks.
    nonzero_payload_in_dead_blocks: int = 0
    # Zero-scale blocks with data in IQ tensors that have too few normal blocks to compare them with, in the
    # types where the flatness test alone would flag clean models. Only their neighbours are checked.
    uncompared_zero_scale_blocks: int = 0
    # Recognisable content found in zero-scale bytes, such as a file signature or readable text.
    content_evidence: list[str] = field(default_factory=list)
    suspicious_tensors: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class GGUFForensicReport:
    source_name: str
    file_size: int | None
    version: int
    n_tensors: int
    n_kv: int
    alignment: int
    header_end_offset: int
    tensor_dir_end_offset: int
    data_section_offset: int
    expected_eof_offset: int
    kv_entries: list[RawKVEntry]
    tensors: list[TensorEntry]
    duplicate_keys: dict[str, list[int]] = field(default_factory=dict)
    unknown_quant_types: list[int] = field(default_factory=list)
    parser_anomalies: list[str] = field(default_factory=list)
    slack_findings: list[SlackFinding] = field(default_factory=list)
    dead_block_report: DeadBlockStegoReport | None = None
    tensor_dir_complete: bool = True
    is_partial_buffer: bool = False
    # The full values of the keys in TOKENIZER_ARRAY_KEYS, last value wins. Filled only when the parser
    # keeps large arrays in full, so that a scan does not hold them in memory.
    tokenizer_arrays: dict[str, list[Any]] = field(default_factory=dict)
    # The ids of the UNUSED tokens and the result of the check against the tokenizer.
    unused_tokens: UnusedTokenCheck | None = None

    def get_kv_dict_last_wins(self) -> dict[str, Any]:
        """Returns metadata mapping using last-write-wins key semantics."""
        return {kv.key: kv.value for kv in self.kv_entries}

    def get_kv_dict_first_wins(self) -> dict[str, Any]:
        """Returns metadata mapping using first-match key semantics."""
        out: dict[str, Any] = {}
        for kv in self.kv_entries:
            if kv.key not in out:
                out[kv.key] = kv.value
        return out


class IncompleteBufferError(EOFError):
    """Raised when a partial buffer ends before the header or tensor table completes."""

    def __init__(self, needed_bytes: int, message: str = "Buffer truncated") -> None:
        super().__init__(message)
        self.needed_bytes = needed_bytes


class _SafeReader:
    def __init__(self, stream: BinaryIO, limit_size: int | None = None) -> None:
        self.stream = stream
        self.limit_size = limit_size

    def tell(self) -> int:
        return self.stream.tell()

    def seek(self, offset: int) -> None:
        self.stream.seek(offset)

    def read_exact(self, n: int) -> bytes:
        pos = self.stream.tell()
        if n < 0:
            raise ValueError(f"Negative read length {n} at offset {pos}")
        data = self.stream.read(n)
        if len(data) < n:
            raise IncompleteBufferError(pos + n, f"Need {n} bytes at {pos}, got {len(data)}")
        return data

    def read_u32(self) -> int:
        return struct.unpack("<I", self.read_exact(4))[0]

    def read_u64(self) -> int:
        return struct.unpack("<Q", self.read_exact(8))[0]

    def read_string(self, max_len: int = 64 * 1024 * 1024) -> str:
        length = self.read_u64()
        if length > max_len:
            raise ValueError(f"String length {length} exceeds safety threshold {max_len}")
        raw = self.read_exact(length)
        return raw.decode("utf-8", errors="replace")


def inspect_slack_bytes(region: str, start_offset: int, raw: bytes) -> SlackFinding:
    """Inspects an unreferenced binary region for non-zero bytes, entropy, and file signatures."""
    nonzero = len(raw) - raw.count(0)
    ent = shannon_entropy(raw) if nonzero > 0 else 0.0
    snippets: list[str] = []
    magic_hits: list[str] = []
    if nonzero > 0:
        for sig, label in EMBEDDED_MAGIC_SIGNATURES:
            idx = raw.find(sig)
            if idx != -1:
                magic_hits.append(f"{label} @ +{idx}")
        # Also detect generic Windows MZ + PE header within the inspected window
        if not any("PE/MZ" in h for h in magic_hits):
            mz_idx = raw.find(b"MZ")
            if mz_idx != -1 and mz_idx + 64 <= len(raw):
                pe_rel = struct.unpack_from("<I", raw, mz_idx + 60)[0]
                if 0 < pe_rel < len(raw) - mz_idx - 4 and raw[mz_idx + pe_rel : mz_idx + pe_rel + 4] == b"PE\x00\x00":
                    magic_hits.append(f"Windows PE/MZ Executable @ +{mz_idx}")
        for m in re.finditer(rb"[\x20-\x7e]{6,}", raw):
            snippets.append(m.group(0).decode("ascii", errors="ignore")[:120])
            if len(snippets) >= 6:
                break
    digest = hashlib.sha256(raw).hexdigest() if nonzero > 0 else ""
    return SlackFinding(
        region=region,
        start_offset=start_offset,
        byte_length=len(raw),
        nonzero_bytes=nonzero,
        entropy=round(ent, 3),
        ascii_snippets=snippets,
        magic_hits=magic_hits,
        sha256=digest,
    )


def _read_gguf_value(
    reader: _SafeReader, vtype: int, summarize_large_arrays: bool = True
) -> tuple[Any, int | None, int | None]:
    if vtype in SCALAR_FORMATS:
        fmt, sz = SCALAR_FORMATS[vtype]
        val = struct.unpack(fmt, reader.read_exact(sz))[0]
        if vtype == GGUFValueType.BOOL:
            val = bool(val)
        return val, None, None
    if vtype == GGUFValueType.STRING:
        return reader.read_string(), None, None
    if vtype == GGUFValueType.ARRAY:
        elem_type = reader.read_u32()
        arr_len = reader.read_u64()
        if arr_len > 10_000_000:
            raise ValueError(f"Suspicious GGUF array length: {arr_len}")
        if elem_type in SCALAR_FORMATS:
            fmt, sz = SCALAR_FORMATS[elem_type]
            raw = reader.read_exact(sz * arr_len)
            if summarize_large_arrays and arr_len > 64:
                head = [struct.unpack_from(fmt, raw, i * sz)[0] for i in range(min(8, arr_len))]
                return f"<scalar_array len={arr_len} head={head}>", elem_type, arr_len
            vals = [struct.unpack_from(fmt, raw, i * sz)[0] for i in range(arr_len)]
            return vals, elem_type, arr_len
        if elem_type == GGUFValueType.STRING:
            items: list[str] = []
            for idx in range(arr_len):
                s = reader.read_string()
                if not summarize_large_arrays or idx < 32:
                    items.append(s)
            if summarize_large_arrays and arr_len > 32:
                return f"<string_array len={arr_len} sample={items[:8]}>", elem_type, arr_len
            return items, elem_type, arr_len
        nested = []
        for _ in range(arr_len):
            v, _, _ = _read_gguf_value(reader, elem_type, summarize_large_arrays)
            nested.append(v)
        return nested, elem_type, arr_len
    raise ValueError(f"Unknown GGUF value type: {vtype}")


def parse_gguf_stream(
    stream: BinaryIO,
    source_name: str = "<stream>",
    total_file_size: int | None = None,
    is_partial_buffer: bool = False,
    summarize_large_arrays: bool = True,
    inspect_slack: bool = True,
    inspect_dead_blocks: bool = False,
    max_dead_block_tensors: int | None = None,
) -> GGUFForensicReport:
    """Performs zero-execution binary inspection of a GGUF v1/v2/v3 stream."""
    reader = _SafeReader(stream, total_file_size)
    anomalies: list[str] = []

    magic = reader.read_exact(4)
    if magic != GGUF_MAGIC:
        if magic == GGUF_MAGIC[::-1]:
            anomalies.append("Big-endian / byte-swapped GGUF magic ('FUGG')")
        else:
            raise ValueError(f"Invalid GGUF magic: {magic!r}")

    version = reader.read_u32()
    if version not in (1, 2, 3):
        anomalies.append(f"Non-standard GGUF version: {version}")

    if version == 1:
        n_tensors = reader.read_u32()
        n_kv = reader.read_u32()
    else:
        n_tensors = reader.read_u64()
        n_kv = reader.read_u64()

    if n_kv > 100_000:
        anomalies.append(f"Extreme n_kv={n_kv} (excessive metadata allocation risk)")
    if n_tensors > 500_000:
        anomalies.append(f"Extreme n_tensors={n_tensors} (excessive tensor allocation risk)")

    kv_entries: list[RawKVEntry] = []
    key_positions: dict[str, list[int]] = {}
    alignment = GGUF_DEFAULT_ALIGNMENT

    tokenizer_arrays: dict[str, list[Any]] = {}
    # For each tokenizer array: the offset of its first entry, its element type and its length.
    tokenizer_layout: dict[str, tuple[int, int, int]] = {}
    tokenizer_settings: dict[str, Any] = {}
    for idx in range(n_kv):
        start_off = reader.tell()
        key = reader.read_string(max_len=65536)
        vtype = reader.read_u32()
        # An array value starts with its element type (4 bytes) and its length (8 bytes).
        first_entry = reader.tell() + 12
        val, arr_elem_t, arr_len = _read_gguf_value(
            reader, vtype, summarize_large_arrays=summarize_large_arrays
        )
        if key in TOKENIZER_ARRAY_KEYS:
            tokenizer_layout.pop(key, None)
            tokenizer_arrays.pop(key, None)
            if vtype == GGUFValueType.ARRAY and arr_elem_t is not None and arr_len is not None:
                tokenizer_layout[key] = (first_entry, arr_elem_t, arr_len)
                if not summarize_large_arrays and isinstance(val, list):
                    tokenizer_arrays[key] = val
        elif key in _TOKENIZER_SETTING_KEYS:
            tokenizer_settings[key] = val
        end_off = reader.tell()
        entry = RawKVEntry(
            index=idx,
            start_offset=start_off,
            end_offset=end_off,
            key=key,
            value_type=vtype,
            value=val,
            array_elem_type=arr_elem_t,
            array_len=arr_len,
        )
        kv_entries.append(entry)
        key_positions.setdefault(key, []).append(idx)

        if key == "general.alignment" and isinstance(val, int):
            alignment = val
            if alignment == 0 or (alignment & (alignment - 1)) != 0:
                anomalies.append(f"Non-power-of-two general.alignment={alignment}")

    header_end_offset = reader.tell()
    unused_tokens = check_unused_tokens(
        reader,
        tokenizer_layout,
        tokenizer_settings.get(TOKENIZER_MODEL_KEY),
        tokenizer_settings.get(PRE_TOKENIZER_KEY),
        tokenizer_settings.get(PREPEND_SCHEME_KEY),
    )
    reader.seek(header_end_offset)
    duplicate_keys = {k: idxs for k, idxs in key_positions.items() if len(idxs) > 1}
    for dk, idxs in duplicate_keys.items():
        anomalies.append(f"Duplicate metadata key {dk!r} at indices {idxs}")

    tensors: list[TensorEntry] = []
    unknown_qtypes: set[int] = set()
    tensor_dir_complete = True
    try:
        for tidx in range(n_tensors):
            tname = reader.read_string(max_len=4096)
            n_dims = reader.read_u32()
            if n_dims > 8:
                anomalies.append(f"Anomalous tensor[{tidx}] n_dims={n_dims}")
            dims = tuple(reader.read_u64() for _ in range(n_dims))
            ggml_type = reader.read_u32()
            rel_offset = reader.read_u64()
            te = TensorEntry(
                index=tidx,
                name=tname,
                dims=dims,
                ggml_type=ggml_type,
                rel_offset=rel_offset,
            )
            if ggml_type in GGML_BLOCK_INFO:
                blk_elems, blk_bytes = GGML_BLOCK_INFO[ggml_type]
                if te.n_elements % blk_elems != 0:
                    anomalies.append(
                        f"Tensor {tname} elements ({te.n_elements}) not divisible by block size {blk_elems}"
                    )
                te.byte_size = (te.n_elements // blk_elems) * blk_bytes
            else:
                unknown_qtypes.add(ggml_type)
            tensors.append(te)
    except IncompleteBufferError:
        if is_partial_buffer:
            tensor_dir_complete = False
        else:
            raise

    tensor_dir_end_offset = reader.tell() if tensor_dir_complete else header_end_offset
    data_section_offset = (
        align_offset(tensor_dir_end_offset, alignment) if tensor_dir_complete else 0
    )

    expected_eof = data_section_offset
    if tensor_dir_complete and tensors:
        for te in tensors:
            te.abs_offset = data_section_offset + te.rel_offset
        sorted_tensors = sorted(tensors, key=lambda t: t.abs_offset)
        for i in range(len(sorted_tensors) - 1):
            cur = sorted_tensors[i]
            nxt = sorted_tensors[i + 1]
            if cur.byte_size > 0 and cur.abs_offset + cur.byte_size > nxt.abs_offset:
                anomalies.append(f"Overlapping tensor ranges: {cur.name} and {nxt.name}")
        if not unknown_qtypes:
            last_t = max(tensors, key=lambda t: t.abs_offset + t.byte_size)
            expected_eof = last_t.abs_offset + last_t.byte_size
        else:
            expected_eof = 0

    slack_findings: list[SlackFinding] = []
    if inspect_slack and tensor_dir_complete:
        # 1. Header-to-data alignment slack
        gap_len = data_section_offset - tensor_dir_end_offset
        if gap_len > 0:
            try:
                reader.seek(tensor_dir_end_offset)
                read_len = min(gap_len, 16 * 1024 * 1024)
                gap_bytes = reader.read_exact(read_len)
                sf = inspect_slack_bytes("header_alignment_slack", tensor_dir_end_offset, gap_bytes)
                if sf.nonzero_bytes > 0:
                    slack_findings.append(sf)
                    anomalies.append(
                        f"Non-zero hidden bytes ({sf.nonzero_bytes}/{gap_len} B) in header alignment slack "
                        f"(alignment={alignment}, entropy={sf.entropy:.2f}, magic={sf.magic_hits})"
                    )
            except IncompleteBufferError:
                pass

        # 2. Inter-tensor padding gaps and trailing EOF overlay (full local streams)
        if not is_partial_buffer and total_file_size is not None:
            sorted_tensors = sorted(tensors, key=lambda t: t.abs_offset)
            inter_nonzero_total = 0
            for i in range(len(sorted_tensors) - 1):
                cur_end = sorted_tensors[i].abs_offset + sorted_tensors[i].byte_size
                nxt_start = sorted_tensors[i + 1].abs_offset
                igap = nxt_start - cur_end
                if 0 < igap <= 4 * 1024 * 1024 and sorted_tensors[i].byte_size > 0:
                    reader.seek(cur_end)
                    ibytes = reader.read_exact(igap)
                    nz = len(ibytes) - ibytes.count(0)
                    if nz > 0:
                        inter_nonzero_total += nz
                        if len(slack_findings) < 20:
                            slack_findings.append(
                                inspect_slack_bytes(
                                    f"inter_tensor_slack:{sorted_tensors[i].name}",
                                    cur_end,
                                    ibytes,
                                )
                            )
            if inter_nonzero_total > 0:
                anomalies.append(
                    f"Non-zero hidden bytes ({inter_nonzero_total} B) inside inter-tensor padding gaps"
                )

            if expected_eof > 0 and total_file_size > expected_eof:
                eof_extra = total_file_size - expected_eof
                reader.seek(expected_eof)
                head_len = min(eof_extra, 4 * 1024 * 1024)
                sample_extra = reader.read_exact(head_len)
                if eof_extra > head_len:
                    tail_len = min(65536, eof_extra - head_len)
                    reader.seek(total_file_size - tail_len)
                    sample_extra += reader.read_exact(tail_len)
                sf_eof = inspect_slack_bytes("eof_overlay", expected_eof, sample_extra)
                sf_eof.byte_length = eof_extra
                if sf_eof.nonzero_bytes > 0 or eof_extra >= max(alignment, 4096):
                    slack_findings.append(sf_eof)
                if sf_eof.nonzero_bytes > 0:
                    anomalies.append(
                        f"Trailing EOF overlay detected: {eof_extra} extra bytes past final tensor "
                        f"({sf_eof.nonzero_bytes} non-zero sampled, entropy={sf_eof.entropy:.2f}, magic={sf_eof.magic_hits})"
                    )

    dead_report: DeadBlockStegoReport | None = None
    if inspect_dead_blocks and not is_partial_buffer and tensor_dir_complete:
        dead_report = scan_dead_blocks(reader, tensors, max_tensors=max_dead_block_tensors)
        if dead_report.content_evidence:
            anomalies.append(
                "Zero-scale blocks hold recognisable content: " + ", ".join(dead_report.content_evidence)
            )
        if dead_report.nonzero_payload_in_dead_blocks > 0:
            anomalies.append(
                f"Zero-scale blocks hold bytes that do not look like quantizer output: "
                f"{dead_report.nonzero_payload_in_dead_blocks} block(s)"
            )
        if dead_report.neg_zero_scale_blocks > 0:
            anomalies.append(
                f"IEEE-754 negative-zero (0x8000) scale anomaly in "
                f"{dead_report.neg_zero_scale_blocks} quantization block(s)"
            )

    return GGUFForensicReport(
        source_name=source_name,
        file_size=total_file_size,
        version=version,
        n_tensors=n_tensors,
        n_kv=n_kv,
        alignment=alignment,
        header_end_offset=header_end_offset,
        tensor_dir_end_offset=tensor_dir_end_offset,
        data_section_offset=data_section_offset,
        expected_eof_offset=expected_eof,
        kv_entries=kv_entries,
        tensors=tensors,
        duplicate_keys=duplicate_keys,
        unknown_quant_types=sorted(unknown_qtypes),
        parser_anomalies=anomalies,
        slack_findings=slack_findings,
        dead_block_report=dead_report,
        tensor_dir_complete=tensor_dir_complete,
        is_partial_buffer=is_partial_buffer,
        tokenizer_arrays=tokenizer_arrays,
        unused_tokens=unused_tokens,
    )


# A stretch of zero-scale bytes is tested for flatness in windows of this many bytes.
ZERO_SCALE_FLAT_WINDOW_BYTES = 4096
# Non-uniformity of the 4-bit values in a window, 16 * sum(p^2) - 1. Random bytes stay below 0.005
# at this window size, and in 20000 windows of every width used here the maximum was 0.0073.
# Quantizer output measured on real models stays above 0.02 for Q4_K and above 0.045 for Q8_0, with
# a typical value of 0.19 and 0.10. The other types were measured in the bytes that are tested for
# them, in files quantized with and without an importance matrix. The lowest windows were 0.055 for
# Q2_K, 0.051 for Q3_K, 0.066 for Q6_K and 0.100 for Q4_0. For Q5_K and Q5_0 the lowest windows
# were 0.0068 and 0.0035, so these types are not tested.
ZERO_SCALE_FLAT_MAX = 0.01
# A block is text-like when this share of its unused bytes is printable, and when no more than the
# second share of them repeat the byte before them.
ZERO_SCALE_TEXT_MIN_RATIO = 0.9
ZERO_SCALE_TEXT_MAX_REPEATS = 0.25
# Text in blocks that the Q8_0 quantizer cannot have written must use this many different byte values.
ZERO_SCALE_TEXT_MIN_DISTINCT = 8
# Text in all other blocks must pass the conditions below. `_ZeroScaleContent` explains them.
# It must fill consecutive blocks that hold this many unused bytes together.
ZERO_SCALE_TEXT_MIN_RUN_BYTES = 128
# It must use this many different characters.
ZERO_SCALE_TEXT_MIN_CHARACTERS = 16
# This share of it must be spaces, tabs or line breaks.
ZERO_SCALE_TEXT_MIN_WHITESPACE = 0.08
# These must be this many times more common than the byte values next to them.
ZERO_SCALE_TEXT_WHITESPACE_FACTOR = 3
# And it must be this many times larger than the text found when the two halves of every byte are swapped.
ZERO_SCALE_TEXT_SWAP_FACTOR = 4
_IS_TEXT_BYTE = np.zeros(256, dtype=bool)
_IS_TEXT_BYTE[0x20:0x7F] = True
_IS_TEXT_BYTE[[0x09, 0x0A, 0x0D]] = True
_IS_WHITESPACE_BYTE = np.zeros(256, dtype=bool)
_IS_WHITESPACE_BYTE[[0x09, 0x0A, 0x0D, 0x20]] = True
# The byte values directly below and above a tab, a line break and a space.
_IS_WHITESPACE_NEIGHBOUR = np.zeros(256, dtype=bool)
_IS_WHITESPACE_NEIGHBOUR[[0x08, 0x0B, 0x0C, 0x0E, 0x1F, 0x21]] = True


def _windows_are_flat(windows: np.ndarray) -> np.ndarray:
    """Says for each row of bytes whether it is as flat as encrypted or compressed data.

    Values written by the quantizer follow the bell shape of the weights, so some 4-bit values are
    much more common than others. Encrypted and compressed data uses all of them equally often.
    """
    low, high = windows & 0x0F, windows >> 4
    hist = np.stack([(low == v).sum(axis=1) + (high == v).sum(axis=1) for v in range(16)], axis=1)
    prob = hist / hist.sum(axis=1, keepdims=True)
    return (16.0 * (prob * prob).sum(axis=1) - 1.0) < ZERO_SCALE_FLAT_MAX


class _FlatnessStream:
    """Tests the zero-scale blocks of all tensors of one type as one sequence of windows.

    Data split into small pieces across many tensors is still seen this way. Only the blocks of an
    unfinished window are kept between tensors, so memory use does not grow with the file.
    """

    def __init__(self, width: int) -> None:
        self.window = max(1, ZERO_SCALE_FLAT_WINDOW_BYTES // width)
        self.rows = np.zeros((0, width), dtype=np.uint8)
        # The tensors that the kept blocks belong to: report entry and rule result per block.
        self.owners: list[tuple[dict[str, Any], np.ndarray]] = []
        self.last_window: np.ndarray | None = None
        self.unusual_blocks = 0

    def _settle(self, flat: np.ndarray, n_rows: int) -> None:
        """Books the first `n_rows` kept blocks with their flatness result and forgets them."""
        pos = 0
        remaining: list[tuple[dict[str, Any], np.ndarray]] = []
        for entry, rule_breaker in self.owners:
            take = min(rule_breaker.shape[0], max(0, n_rows - pos))
            if take:
                flat_here = flat[pos : pos + take]
                entry["flat_blocks"] += int(np.sum(flat_here))
                self.unusual_blocks += int(np.sum(rule_breaker[:take] | flat_here))
                pos += take
            if take < rule_breaker.shape[0]:
                remaining.append((entry, rule_breaker[take:]))
        self.owners = remaining
        self.rows = self.rows[n_rows:]

    def feed(self, entry: dict[str, Any], rows: np.ndarray, rule_breaker: np.ndarray) -> None:
        self.rows = np.concatenate([self.rows, rows])
        self.owners.append((entry, rule_breaker))
        n_windows = self.rows.shape[0] // self.window
        if n_windows == 0:
            return
        n_full = n_windows * self.window
        flat = np.zeros(n_full, dtype=bool)
        for begin in range(0, n_windows, 1024):
            end = min(begin + 1024, n_windows)
            body = self.rows[begin * self.window : end * self.window].reshape(end - begin, -1)
            flat[begin * self.window : end * self.window] = np.repeat(_windows_are_flat(body), self.window)
        self.last_window = self.rows[n_full - self.window : n_full].copy()
        self._settle(flat, n_full)

    def finish(self) -> None:
        n_left = self.rows.shape[0]
        if n_left == 0:
            return
        flat = np.zeros(n_left, dtype=bool)
        if self.last_window is not None:
            # Test the last blocks together with the end of the window before them.
            tail = np.concatenate([self.last_window[n_left:], self.rows]).reshape(1, -1)
            flat[:] = bool(_windows_are_flat(tail)[0])
        self._settle(flat, n_left)


@dataclass(frozen=True)
class ZeroScaleLayout:
    """Where a block type stores its scales and which of its bytes a zero scale leaves unused.

    The offsets follow the block structs in llama.cpp.
    """

    block_bytes: int
    # Offset of the 16-bit scale d, and of the second 16-bit scale dmin for types that have one.
    d: int
    dmin: int | None
    # Bytes that no weight depends on when every stored scale is zero.
    unused_all: slice
    # Bytes that no weight depends on when d is zero but dmin is not. The weights then still depend on
    # dmin and on the stored mins, so the scale bytes stay, but the values do not matter.
    unused_values: slice
    # Bytes whose 4-bit values are tested for flatness. None for a type whose quantizer output is not
    # clearly apart from random bytes, so that the test would flag clean models.
    flat: slice | None = None
    # Whether a scale of negative zero is a finding. The quantizers of the other types write it themselves,
    # because they derive the scale from a signed value.
    negative_zero_is_finding: bool = False
    # Whether the quantizer always writes 127 or -127 and never -128 (Q8_0).
    peak_rule: bool = False
    # Whether one byte holds bits of several weights. This is so in every type except Q8_0.
    byte_holds_several_weights: bool = True
    # What the quantizer writes into `unused_all` for a block whose weights are all zero, when that is not
    # all zero bytes. Such blocks hold no data. In IQ4_NL and IQ4_XS every value is 8, the index of the
    # table entry nearest to zero, and IQ4_XS writes its 6-bit sub-scales as 32, which means zero.
    quantizer_fill: bytes | None = None
    # Whether the bytes are indexes into lookup tables, as in the IQ types. Real indexes are spread almost
    # as evenly as random bytes, so the flatness test alone would flag clean models. These types get the
    # tests of `_IqTensorCheck` and `_IqLikenessStream` instead.
    iq: bool = False
    # Whether the 16-bit scale is split into the top 4 bits of four 16-bit sub-scale words. Only IQ1_M
    # stores it this way.
    iq1m_scale: bool = False
    # Whether an IQ tensor without enough normal blocks to compare with gets the plain flatness test. This
    # holds for IQ4_NL and IQ4_XS, whose indexes follow the bell shape of the weights. In real files, their
    # windows stayed above 0.035 on the flatness scale. The indexes of the other IQ types fell to 0.0009,
    # below the limit of 0.01, so the test would flag clean models there.
    flat_without_reference: bool = False

    @property
    def text_min_run(self) -> int:
        """How many consecutive blocks a text must fill to reach `ZERO_SCALE_TEXT_MIN_RUN_BYTES`."""
        row_bytes = self.unused_values.stop - self.unused_values.start
        return -(-ZERO_SCALE_TEXT_MIN_RUN_BYTES // row_bytes)


ZERO_SCALE_LAYOUTS: dict[int, ZeroScaleLayout] = {
    GGMLQuantType.Q8_0: ZeroScaleLayout(
        34,
        0,
        None,
        slice(2, 34),
        slice(2, 34),
        flat=slice(2, 34),
        negative_zero_is_finding=True,
        peak_rule=True,
        byte_holds_several_weights=False,
    ),
    GGMLQuantType.Q4_K: ZeroScaleLayout(
        144, 0, 2, slice(4, 144), slice(16, 144), flat=slice(16, 144), negative_zero_is_finding=True
    ),
    GGMLQuantType.Q5_K: ZeroScaleLayout(176, 0, 2, slice(4, 176), slice(16, 176)),
    GGMLQuantType.Q6_K: ZeroScaleLayout(210, 208, None, slice(0, 208), slice(0, 208), flat=slice(128, 192)),
    GGMLQuantType.Q3_K: ZeroScaleLayout(110, 108, None, slice(0, 108), slice(0, 108), flat=slice(0, 32)),
    GGMLQuantType.Q2_K: ZeroScaleLayout(84, 80, 82, slice(0, 80), slice(16, 80), flat=slice(16, 80)),
    GGMLQuantType.Q4_0: ZeroScaleLayout(18, 0, None, slice(2, 18), slice(2, 18), flat=slice(2, 18)),
    GGMLQuantType.Q5_0: ZeroScaleLayout(22, 0, None, slice(2, 22), slice(2, 22)),
    # The IQ types. Each has one 16-bit scale d that every weight of the block is multiplied by, so a
    # zero d leaves every other byte unused. Their sub-scales are stored as raw 3-bit or 4-bit values and
    # are decoded as 2s+1 or 0.5+s, so they never make a weight zero on their own. IQ4_XS is different: its
    # 6-bit sub-scales are decoded as s-32, and a sub-scale of 32 stands for zero. They are not looked at
    # here. The quantizers of IQ4_NL and IQ4_XS write negative zero themselves.
    GGMLQuantType.IQ2_XXS: ZeroScaleLayout(66, 0, None, slice(2, 66), slice(2, 66), iq=True),
    GGMLQuantType.IQ2_XS: ZeroScaleLayout(74, 0, None, slice(2, 74), slice(2, 74), iq=True),
    GGMLQuantType.IQ2_S: ZeroScaleLayout(82, 0, None, slice(2, 82), slice(2, 82), iq=True),
    GGMLQuantType.IQ3_XXS: ZeroScaleLayout(98, 0, None, slice(2, 98), slice(2, 98), iq=True),
    GGMLQuantType.IQ3_S: ZeroScaleLayout(110, 0, None, slice(2, 110), slice(2, 110), iq=True),
    GGMLQuantType.IQ1_S: ZeroScaleLayout(50, 0, None, slice(2, 50), slice(2, 50), iq=True),
    # IQ1_M has no d field. Its scale is put together from the top 4 bits of the four 16-bit words at
    # offset 48, so only the indexes before them count as unused. The 3-bit sub-scales in the low bits of
    # these words are unused too, but are not looked at.
    GGMLQuantType.IQ1_M: ZeroScaleLayout(56, 48, None, slice(0, 48), slice(0, 48), iq=True, iq1m_scale=True),
    GGMLQuantType.IQ4_NL: ZeroScaleLayout(
        18, 0, None, slice(2, 18), slice(2, 18), iq=True, quantizer_fill=b"\x88" * 16, flat_without_reference=True
    ),
    GGMLQuantType.IQ4_XS: ZeroScaleLayout(
        136,
        0,
        None,
        slice(2, 136),
        slice(2, 136),
        iq=True,
        quantizer_fill=b"\xaa\xaa\x00\x00\x00\x00" + b"\x88" * 128,
        flat_without_reference=True,
    ),
}

# Tensors are read in pieces of about this many bytes, always a whole number of blocks.
ZERO_SCALE_CHUNK_BYTES = 64 * 1024 * 1024


def _scale_u16(blocks: np.ndarray, offset: int) -> np.ndarray:
    return blocks[:, offset].astype(np.uint16) | (blocks[:, offset + 1].astype(np.uint16) << 8)


def _iq1m_scale_u16(blocks: np.ndarray) -> np.ndarray:
    """Puts together the 16-bit scale of IQ1_M blocks from the top 4 bits of the words at offset 48."""
    words = blocks[:, 48:56].copy().view("<u2").astype(np.uint16)
    return (
        (words[:, 0] >> 12) | ((words[:, 1] >> 8) & 0x00F0) | ((words[:, 2] >> 4) & 0x0F00) | (words[:, 3] & 0xF000)
    ).astype(np.uint16)


def layout_scale_u16(blocks: np.ndarray, layout: ZeroScaleLayout) -> np.ndarray:
    """Returns the 16-bit scale d of every block as stored."""
    if layout.iq1m_scale:
        return _iq1m_scale_u16(blocks)
    return _scale_u16(blocks, layout.d)


def classify_blocks(
    blocks: np.ndarray, layout: ZeroScaleLayout, d: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Says for each block whether a scale is stored as negative zero, whether every stored scale is
    zero and whether only d is zero. Negative zero counts as zero for the last two. A caller that has
    already read the scales with `layout_scale_u16` can pass them as `d`."""
    if d is None:
        d = layout_scale_u16(blocks, layout)
    d_zero = (d & 0x7FFF) == 0
    neg_zero = d == 0x8000
    if layout.dmin is None:
        all_zero, only_d = d_zero, np.zeros_like(d_zero)
    else:
        dmin = _scale_u16(blocks, layout.dmin)
        min_zero = (dmin & 0x7FFF) == 0
        neg_zero = neg_zero | (dmin == 0x8000)
        all_zero, only_d = d_zero & min_zero, d_zero & ~min_zero
    if not layout.negative_zero_is_finding:
        neg_zero = np.zeros_like(neg_zero)
    return neg_zero, all_zero, only_d


def unused_data_blocks(
    blocks: np.ndarray, layout: ZeroScaleLayout, all_zero: np.ndarray, only_d: np.ndarray
) -> np.ndarray:
    """Returns the indexes of the zero-scale blocks that hold non-zero bytes in their unused range.

    Bytes equal to the layout's `quantizer_fill` count as empty, because the quantizer writes them for
    weights that are all zero.
    """
    candidates = np.flatnonzero(all_zero | only_d)
    if candidates.size == 0:
        return candidates
    held = blocks[candidates]
    in_all = held[:, layout.unused_all].any(axis=1)
    if layout.quantizer_fill is not None:
        fill = np.frombuffer(layout.quantizer_fill, dtype=np.uint8)
        in_all &= ~np.all(held[:, layout.unused_all] == fill, axis=1)
    in_values = held[:, layout.unused_values].any(axis=1)
    return candidates[np.where(only_d[candidates], in_values, in_all)]


# The IQ types store indexes into lookup tables. The quantizer writes the indexes first and rounds the
# scale to 16 bits last, so a block of tiny weights keeps real indexes under a zero scale. In models
# quantized by llama.cpp, this was seen in about one million blocks. Such blocks lie in rows of tiny
# weights, and their indexes follow the same pattern as the other blocks of the tensor. The two IQ tests
# check exactly this.
#
# A neighbour scale counts as tiny when it is at most this share of the median scale of the tensor. A
# fixed limit does not work, because the scales of IQ4_XS are below the smallest normal 16-bit float
# even for ordinary weights. In two models with about 37,000 stretches of zero-scale blocks with data
# that do not fill whole rows, the neighbours were at most 0.0038 of the median.
ZERO_SCALE_IQ_TINY_SHARE = 1 / 16
# A neighbour scale whose stored bits, without the sign, are at most this value counts as tiny as well. That
# is 8 times the smallest step of a 16-bit float, about 4.8e-7. A scale rounds to zero below half a step, so
# in a tensor whose weights are nearly all tiny, the few scales that do not round to zero are only a step or
# two. They are then the only scales that are not zero, so the median says nothing about ordinary weights,
# and the share above would call no neighbour tiny. With weights of a real model multiplied by 3e-7 to 1e-3
# and quantized by llama.cpp into all nine IQ types, every stretch that was flagged for this reason had a
# neighbour of 1 or 2 steps. In real IQ files, the smallest scale of an ordinary block was 24 steps in IQ4_XS
# and at least 45 steps in the other types, apart from 8 scales of 1 step in rows of tiny embedding weights.
ZERO_SCALE_IQ_TINY_BITS = 8
# A stretch of zero-scale blocks with data between ordinary scales counts only from this many blocks.
# Single such blocks were seen in a real abliterated model, which had two of them, so they are not counted.
ZERO_SCALE_IQ_MIN_ISOLATED = 2
# Stands for a neighbour that does not exist. It is a 16-bit infinity, which is never tiny.
_NO_NEIGHBOUR = 0x7C00
# The 4-bit values of the zero-scale blocks are compared with those of the normal blocks of the same
# tensor, which are all its blocks with a scale that is not zero. Blocks whose scale is tiny by
# `ZERO_SCALE_IQ_TINY_BITS` are left out of this comparison, because they hold tiny weights like the
# zero-scale blocks themselves. A tensor with fewer than ZERO_SCALE_IQ_REF_MIN of the other normal blocks
# is not compared. With weights of a real model multiplied by 1.5e-6 in whole tensors and quantized by
# llama.cpp into IQ1_S and IQ1_M, thousands of blocks kept a scale of one or two steps. In those tensors,
# at most 0.4 percent of the normal blocks had a scale above 8 steps, and in every other tensor at least
# 87 percent did. Compared with the tiny blocks, the leftovers of one tensor were flagged as unlike.
ZERO_SCALE_IQ_REF_MIN = 1024
# Each value is scored by how much more likely it is under random bytes than under the tensor's own
# blocks: log(1/16) - log p(value at this position). A window of zero-scale bytes counts as unlike the
# quantizer's output when its mean score is above this value and it is flat, as `_windows_are_flat`
# defines it. Measured means per value: real zero-scale blocks -0.046 in IQ2_XXS and -0.075 in IQ4_XS,
# the same as normal blocks, and random bytes +0.07 to +0.16 in every IQ type. One embedding row of tiny
# weights scored +0.69 because its values are unusual. They are not flat, which is why both conditions
# are needed.
ZERO_SCALE_IQ_LLR_MAX = 0.0
# The normal blocks are counted in batches of this many blocks.
_IQ_COUNT_BLOCKS = 8192
# Up to this many normal blocks of a tensor are kept as they are instead of being counted in tables.
_IQ_DIRECT_BLOCKS = 4096


def _nibbles(rows: np.ndarray) -> np.ndarray:
    """Returns the low 4 bits of every byte, then the high 4 bits, as one row per block."""
    return np.concatenate([rows & 0x0F, rows >> 4], axis=1)


def _magnitude(scale_u16: np.ndarray) -> np.ndarray:
    """Returns the size of 16-bit float scales as 32-bit floats."""
    return (np.asarray(scale_u16, dtype=np.uint16) & 0x7FFF).view(np.float16).astype(np.float32)


class _IqReference:
    """Counts what the normal blocks of one tensor hold, for the two IQ tests.

    For every position of the unused bytes, it counts how often each byte value occurs there. For the
    scales, it counts how often each 16-bit value occurs once the sign is dropped, which is enough for
    the exact median. Both take the same memory for a tensor of any size, and their sums do not depend on
    the order in which blocks are added or on how they are split into pieces.

    Only the bytes of normal blocks whose scale is above `ZERO_SCALE_IQ_TINY_BITS` steps are counted, and
    `reference_blocks` says how many there are. The scales of all normal blocks are counted.

    Until a tensor has more than `_IQ_DIRECT_BLOCKS` normal blocks, their scales and bytes are kept as they
    are, and the median and the counts are taken from them when they are needed. The tables have a fixed
    size, so they would cost as much for a tensor of one block as for a large one, and a file of many small
    tensors would take very long to scan. Both ways give the same results.
    """

    def __init__(self, layout: ZeroScaleLayout) -> None:
        self.layout = layout
        self.width = layout.unused_all.stop - layout.unused_all.start
        self.offsets = np.arange(self.width, dtype=np.int32) * 256
        self.normal_blocks = 0
        self.reference_blocks = 0
        # The sizes of the scales that are not zero and the unused bytes of the blocks whose scale is not tiny,
        # while they are few.
        self.kept_sizes: list[np.ndarray] = []
        self.kept_rows: list[np.ndarray] = []
        # The tables, made once there are more normal blocks than `_IQ_DIRECT_BLOCKS`. The first entry of
        # `scale_counts` stands for the zero scales and stays unused.
        self.scale_counts: np.ndarray | None = None
        self.byte_counts: np.ndarray | None = None

    def add(self, blocks: np.ndarray, scale: np.ndarray) -> None:
        size = scale & 0x7FFF
        normal = size != 0
        compared = size > ZERO_SCALE_IQ_TINY_BITS
        n_normal = int(np.count_nonzero(normal))
        self.normal_blocks += n_normal
        self.reference_blocks += int(np.count_nonzero(compared))
        if self.scale_counts is None:
            if self.normal_blocks <= _IQ_DIRECT_BLOCKS:
                if n_normal:
                    self.kept_sizes.append(size[normal])
                    self.kept_rows.append(blocks[compared][:, self.layout.unused_all])
                return
            self.scale_counts = np.zeros(1 << 15, dtype=np.int64)
            self.byte_counts = np.zeros(self.width * 256, dtype=np.int64)
            for sizes, rows in zip(self.kept_sizes, self.kept_rows, strict=True):
                self._count(sizes, rows)
            self.kept_sizes, self.kept_rows = [], []
        for begin in range(0, blocks.shape[0], _IQ_COUNT_BLOCKS):
            end = begin + _IQ_COUNT_BLOCKS
            part = blocks[begin:end][compared[begin:end]][:, self.layout.unused_all]
            self._count(size[begin:end][normal[begin:end]], part)

    def _count(self, sizes: np.ndarray, rows: np.ndarray) -> None:
        assert self.scale_counts is not None and self.byte_counts is not None
        self.scale_counts += np.bincount(sizes, minlength=1 << 15)
        self.byte_counts += self._byte_counts(rows)

    def _byte_counts(self, rows: np.ndarray) -> np.ndarray:
        where = rows.astype(np.int32) + self.offsets
        return np.bincount(where.reshape(-1), minlength=self.width * 256)

    def limit(self) -> float:
        """Returns the largest scale that counts as tiny. Scales are ordered by their stored bits, which puts
        the values that are not numbers above infinity."""
        n = self.normal_blocks
        if n == 0:
            # Every neighbour then has a zero scale, so the limit is never used.
            return np.inf
        if self.scale_counts is None:
            middle = np.sort(np.concatenate(self.kept_sizes))[[(n - 1) // 2, n // 2]]
        else:
            below = np.cumsum(self.scale_counts[1:])
            middle = np.searchsorted(below, [(n - 1) // 2 + 1, n // 2 + 1]) + 1
        return float(np.median(_magnitude(middle))) * ZERO_SCALE_IQ_TINY_SHARE

    def log_p(self) -> np.ndarray | None:
        """Returns the log of the share of every 4-bit value at every position, or None for a tensor with
        too few normal blocks whose scale is not tiny."""
        if self.reference_blocks < ZERO_SCALE_IQ_REF_MIN:
            return None
        byte_counts = self.byte_counts
        if byte_counts is None:
            byte_counts = self._byte_counts(np.concatenate(self.kept_rows))
        counts = byte_counts.reshape(self.width, 16, 16)
        # A byte is 16 times its high half plus its low half.
        values = np.concatenate([counts.sum(axis=1), counts.sum(axis=2)])
        return np.log((values + 0.5) / (values.sum(axis=1, keepdims=True) + 8.0))


class _IqVerdicts:
    """Collects the results of the two IQ tests for the zero-scale blocks with data of one tensor.

    A block is unusual when it is isolated or when it lies in a window that is unlike the quantizer's
    output. The neighbour test judges whole stretches, and a stretch is judged once its end is known. The
    likeness test judges the blocks in order, one window at a time. The two results are combined per
    stretch: an isolated stretch adds its whole length, and any other stretch adds its unlike blocks.

    The unlike blocks of an unjudged or isolated stretch must be counted until all its blocks are tested.
    Only the open stretch and the isolated stretches that still have untested blocks are kept. The likeness
    test leaves less than one window of blocks untested, so memory does not grow with the tensor.
    """

    def __init__(self, entry: dict[str, Any]) -> None:
        self.entry = entry
        # How many blocks were passed to the likeness test, and how many of them it has decided.
        self.fed = 0
        self.tested = 0
        self.unusual_blocks = 0
        # Isolated stretches with untested blocks: number of data blocks before their start and before their
        # end, and their unlike blocks so far.
        self.start = np.zeros(0, dtype=np.int64)
        self.stop = np.zeros(0, dtype=np.int64)
        self.unlike = np.zeros(0, dtype=np.int64)
        # The stretch that is still open, given by the number of data blocks before it, and its unlike blocks.
        self.open_start: int | None = None
        self.open_unlike = 0
        # Whether every stretch of the tensor has been judged.
        self.closed = False

    def open(self, ordinal: int) -> None:
        """Notes a stretch that starts at data block `ordinal` and is not judged yet."""
        self.open_start, self.open_unlike = ordinal, 0

    def judge(self, ordinals: np.ndarray, lengths: np.ndarray, isolated: np.ndarray, first_was_open: bool) -> None:
        """Takes the verdict of finished stretches. The first of them is the open stretch if `first_was_open`."""
        self.entry["isolated_blocks"] += int(lengths[isolated].sum())
        unlike = np.zeros(ordinals.size, dtype=np.int64)
        if first_was_open:
            unlike[0] = self.open_unlike
            self.open_start, self.open_unlike = None, 0
        self.start = np.concatenate([self.start, ordinals[isolated]])
        self.stop = np.concatenate([self.stop, (ordinals + lengths)[isolated]])
        self.unlike = np.concatenate([self.unlike, unlike[isolated]])
        self._settle()

    def add_unlike(self, flags: np.ndarray) -> None:
        """Takes the likeness result of the next tested blocks."""
        n = flags.shape[0]
        n_unlike = int(np.sum(flags))
        self.entry["unlike_blocks"] += n_unlike
        self.unusual_blocks += n_unlike
        before = np.r_[0, np.cumsum(flags, dtype=np.int64)]
        if self.start.size:
            first = np.clip(self.start - self.tested, 0, n)
            last = np.clip(self.stop - self.tested, 0, n)
            self.unlike += before[last] - before[first]
        if self.open_start is not None:
            self.open_unlike += n_unlike - int(before[min(max(self.open_start - self.tested, 0), n)])
        self.tested += n
        self._settle()

    def _settle(self) -> None:
        """Adds the isolated stretches whose blocks are all tested. Their unlike blocks are counted already."""
        done = self.stop <= self.tested
        if done.any():
            self.unusual_blocks += int((self.stop - self.start - self.unlike)[done].sum())
            self.start, self.stop, self.unlike = self.start[~done], self.stop[~done], self.unlike[~done]

    def unusual(self) -> int | None:
        """Returns the number of unusual blocks, or None while a result is still missing."""
        if not self.closed or self.tested < self.fed:
            return None
        return self.unusual_blocks


class _IqTensorCheck:
    """Runs the two IQ tests on one tensor, a chunk at a time.

    - Neighbours. A stretch of consecutive zero-scale blocks with data must have a neighbour block with
      a zero or tiny scale, or fill whole rows of the tensor. A scale is tiny when it is at most
      `ZERO_SCALE_IQ_TINY_SHARE` of the median scale of the tensor or at most `ZERO_SCALE_IQ_TINY_BITS`
      steps of a 16-bit float. Otherwise its blocks count as isolated,
      if the stretch is at least `ZERO_SCALE_IQ_MIN_ISOLATED` blocks long. Only the stretch that is still
      open at the end of a chunk is kept, as its start, its length and the scale before it.
    - Likeness. Every zero-scale block with data gets a score that says how much more its 4-bit values
      look like random bytes than like the normal blocks of the same tensor, position by position. The
      blocks and their scores go to `_IqLikenessStream`, which tests them in windows.

    Both tests need what `_IqReference` has counted over all normal blocks of the tensor, so the tensor
    is read a second time for them, as `scan_dead_blocks` describes. A tensor with too few normal blocks
    gets the plain flatness test instead in the types where the quantizer's output is never flat, which
    `ZeroScaleLayout.flat_without_reference` marks. In the other types, its blocks are reported as not
    compared.
    """

    def __init__(self, layout: ZeroScaleLayout, row_blocks: int, verdicts: _IqVerdicts) -> None:
        self.layout = layout
        self.row_blocks = max(1, row_blocks)
        self.verdicts = verdicts
        self.has_reference = False
        self.limit = np.inf
        self.log_p: np.ndarray | None = None
        self.data_blocks = 0
        self.last_scale = _NO_NEIGHBOUR
        # The stretch that reaches the end of the last chunk: its first block, the number of data blocks
        # before it, its length and the scale of the block before it.
        self.open_start = 0
        self.open_ordinal = 0
        self.open_length = 0
        self.open_before = _NO_NEIGHBOUR

    def use_reference(self, reference: _IqReference) -> None:
        """Takes the counts of all normal blocks. This must happen before the first zero-scale block with data."""
        self.has_reference = True
        self.limit = reference.limit()
        self.log_p = reference.log_p()

    def _judge(
        self,
        start: np.ndarray,
        ordinal: np.ndarray,
        length: np.ndarray,
        before: np.ndarray,
        after: np.ndarray,
        first_was_open: bool,
    ) -> None:
        """Decides for finished stretches whether they are isolated."""

        def tiny(scales: np.ndarray) -> np.ndarray:
            small = (_magnitude(scales) <= self.limit) | ((scales & 0x7FFF) <= ZERO_SCALE_IQ_TINY_BITS)
            return (scales != _NO_NEIGHBOUR) & small

        rb = self.row_blocks
        whole_rows = (start % rb == 0) & ((start + length) % rb == 0)
        explained = tiny(before) | tiny(after) | whole_rows | (length < ZERO_SCALE_IQ_MIN_ISOLATED)
        self.verdicts.judge(ordinal, length, ~explained, first_was_open)

    def _judge_open(self, after: int) -> None:
        if self.open_length:
            self._judge(
                np.array([self.open_start]),
                np.array([self.open_ordinal]),
                np.array([self.open_length]),
                np.array([self.open_before], dtype=np.uint16),
                np.array([after], dtype=np.uint16),
                True,
            )
            self.open_length = 0

    def _scores(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns the summed score of every row and the number of values scored."""
        if self.log_p is None:
            return np.zeros(rows.shape[0]), np.zeros(rows.shape[0], dtype=np.int64)
        positions = self.log_p.shape[0]
        at = np.arange(positions)[None, :]
        score = np.empty(rows.shape[0])
        for begin in range(0, rows.shape[0], 4096):
            values = _nibbles(rows[begin : begin + 4096])
            score[begin : begin + values.shape[0]] = (-np.log(16.0) - self.log_p[at, values]).sum(axis=1)
        return score, np.full(rows.shape[0], positions, dtype=np.int64)

    def feed(
        self, blocks: np.ndarray, first: int, scale: np.ndarray, data_idx: np.ndarray, stream: _IqLikenessStream | None
    ) -> None:
        """Takes the next chunk. `stream` may be None only when the chunk holds no zero-scale data."""
        count = blocks.shape[0]
        before_chunk = self.last_scale if first > 0 else _NO_NEIGHBOUR
        self.last_scale = int(scale[-1])
        continues = data_idx.size > 0 and data_idx[0] == 0
        if not continues:
            self._judge_open(int(scale[0]))
        if data_idx.size == 0:
            return
        breaks = np.flatnonzero(np.diff(data_idx) != 1) + 1
        run_first = np.r_[0, breaks]
        lengths = np.diff(np.r_[run_first, data_idx.size])
        first_idx = data_idx[run_first]
        last_idx = first_idx + lengths - 1
        start = first + first_idx
        ordinal = self.data_blocks + run_first
        before = np.where(first_idx > 0, scale[np.maximum(first_idx - 1, 0)], before_chunk).astype(np.uint16)
        after = np.where(last_idx < count - 1, scale[np.minimum(last_idx + 1, count - 1)], _NO_NEIGHBOUR).astype(np.uint16)
        merged = bool(continues and self.open_length)
        if merged:
            start[0], ordinal[0], before[0] = self.open_start, self.open_ordinal, self.open_before
            lengths[0] += self.open_length
            self.open_length = 0
        done = lengths.size
        if last_idx[-1] == count - 1:
            # The last stretch may go on in the next chunk.
            done -= 1
            self.open_start, self.open_ordinal = int(start[-1]), int(ordinal[-1])
            self.open_length, self.open_before = int(lengths[-1]), int(before[-1])
        self._judge(start[:done], ordinal[:done], lengths[:done], before[:done], after[:done], merged and done > 0)
        if done < lengths.size and not (merged and done == 0):
            self.verdicts.open(self.open_ordinal)
        self.data_blocks += int(data_idx.size)

        if stream is not None:
            rows = blocks[data_idx][:, self.layout.unused_all]
            score, n_values = self._scores(rows)
            fallback = self.log_p is None and self.layout.flat_without_reference
            stream.feed(self.verdicts, rows, score, n_values, np.full(rows.shape[0], fallback))

    def finish(self) -> None:
        self._judge_open(_NO_NEIGHBOUR)
        self.verdicts.closed = True


class _IqLikenessStream:
    """Tests the zero-scale blocks with data of all tensors of one IQ type as one sequence of windows.

    A window counts as unlike the quantizer's output when it is flat and when the mean score from
    `_IqTensorCheck` of its blocks is above `ZERO_SCALE_IQ_LLR_MAX`. Blocks of a tensor that has too few
    normal blocks to compare with have no score and do not count toward the mean. A window made only of
    such blocks counts as unlike when it is flat and all its blocks come from tensors of a type that
    `ZeroScaleLayout.flat_without_reference` marks. As in `_FlatnessStream`, only the blocks of an
    unfinished window are kept between chunks and tensors.
    """

    def __init__(self, width: int) -> None:
        self.window = max(1, ZERO_SCALE_FLAT_WINDOW_BYTES // width)
        self.rows = np.zeros((0, width), dtype=np.uint8)
        self.score = np.zeros(0)
        self.n_values = np.zeros(0, dtype=np.int64)
        self.fallback = np.zeros(0, dtype=bool)
        # The tensors that the kept blocks belong to, with the number of blocks of each.
        self.owners: list[tuple[_IqVerdicts, int]] = []
        self.last: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    def _unlike(self, rows: np.ndarray, score: np.ndarray, n_values: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        """Tests windows given as 2-D arrays, one window per row."""
        counted = n_values.sum(axis=1)
        mean = score.sum(axis=1) / np.maximum(counted, 1)
        unlike = np.where(counted > 0, mean > ZERO_SCALE_IQ_LLR_MAX, fallback.all(axis=1))
        return unlike & _windows_are_flat(rows)

    def _settle(self, unlike: np.ndarray, n_rows: int) -> None:
        """Passes the result of the first `n_rows` kept blocks to their tensors and forgets them."""
        pos = 0
        remaining: list[tuple[_IqVerdicts, int]] = []
        for verdicts, count in self.owners:
            take = min(count, max(0, n_rows - pos))
            if take:
                verdicts.add_unlike(unlike[pos : pos + take])
                pos += take
            if take < count:
                remaining.append((verdicts, count - take))
        self.owners = remaining
        self.rows = self.rows[n_rows:]
        self.score = self.score[n_rows:]
        self.n_values = self.n_values[n_rows:]
        self.fallback = self.fallback[n_rows:]

    def feed(
        self, verdicts: _IqVerdicts, rows: np.ndarray, score: np.ndarray, n_values: np.ndarray, fallback: np.ndarray
    ) -> None:
        verdicts.fed += rows.shape[0]
        self.rows = np.concatenate([self.rows, rows])
        self.score = np.concatenate([self.score, score])
        self.n_values = np.concatenate([self.n_values, n_values])
        self.fallback = np.concatenate([self.fallback, fallback])
        self.owners.append((verdicts, rows.shape[0]))
        n_windows = self.rows.shape[0] // self.window
        if n_windows == 0:
            return
        n_full = n_windows * self.window
        unlike = np.zeros(n_full, dtype=bool)
        for begin in range(0, n_windows, 1024):
            end = min(begin + 1024, n_windows)
            a, b = begin * self.window, end * self.window
            verdict = self._unlike(
                self.rows[a:b].reshape(end - begin, -1),
                self.score[a:b].reshape(end - begin, -1),
                self.n_values[a:b].reshape(end - begin, -1),
                self.fallback[a:b].reshape(end - begin, -1),
            )
            unlike[a:b] = np.repeat(verdict, self.window)
        start = n_full - self.window
        self.last = (
            self.rows[start:n_full].copy(),
            self.score[start:n_full].copy(),
            self.n_values[start:n_full].copy(),
            self.fallback[start:n_full].copy(),
        )
        self._settle(unlike, n_full)

    def finish(self) -> None:
        n_left = self.rows.shape[0]
        if n_left == 0:
            return
        unlike = np.zeros(n_left, dtype=bool)
        if self.last is not None:
            # Test the last blocks together with the end of the window before them.
            new = (self.rows, self.score, self.n_values, self.fallback)
            tail = [np.concatenate([kept[n_left:], part]) for kept, part in zip(self.last, new, strict=True)]
            rows, score, n_values, fallback = (part.reshape(1, -1) for part in tail)
            unlike[:] = bool(self._unlike(rows, score, n_values, fallback)[0])
        self._settle(unlike, n_left)


def _settle_iq_verdicts(pending: deque[_IqVerdicts], rep: DeadBlockStegoReport) -> None:
    """Adds the unusual blocks of the tensors at the front of `pending` whose results are complete.

    `pending` holds the tensors of one IQ type in the order in which they were read. Their likeness stream
    tests the blocks in the same order, so their results are complete in this order too, and only the front
    has to be looked at. Looking at every tensor each time would cost a window of tensors per tensor.
    """
    while pending:
        unusual = pending[0].unusual()
        if unusual is None:
            return
        rep.nonzero_payload_in_dead_blocks += unusual
        pending.popleft()


class _WindowsProgramFinder:
    """Looks for a Windows program header in bytes that arrive in pieces.

    A Windows program starts with "MZ" and stores, 60 bytes further on, the distance to a "PE"
    header. Every "MZ" is checked, so a row of decoys cannot hide a real header, and the check
    works on all candidates at once, so a file full of decoys cannot slow the scan down.

    A header can be found no matter where the pieces end. The last 64 bytes are kept, and so are the
    positions where a "PE" header is still expected. At most a few million such positions are kept,
    so that the memory use stays bounded. Leftover bytes hold about one "MZ" in 65536 bytes, so a
    clean tensor stays far below this number. A tensor that goes above it was built to hide a header
    behind decoys, and `flooded` reports it.
    """

    MAX_PENDING = 1 << 22

    def __init__(self) -> None:
        self.total = 0
        self.hit = False
        self.flooded = False
        self.tail = np.zeros(0, dtype=np.uint8)
        self.pending = np.zeros(0, dtype=np.int64)

    @property
    def found(self) -> bool:
        # A header needs 68 bytes at least.
        return self.hit and self.total >= 68

    def feed(self, data: np.ndarray) -> None:
        start = self.total
        self.total += data.size
        if self.hit or data.size == 0:
            return
        ext = np.concatenate([self.tail, data])
        base = start - self.tail.size
        end = self.total
        n = ext.size
        if self.pending.size:
            ready = self.pending + 4 <= end
            if np.any(ready) and self._header_at(ext, self.pending[ready] - base):
                self.hit = True
                return
            self.pending = self.pending[~ready]
        mz = np.flatnonzero((ext[: n - 64] == 0x4D) & (ext[1 : n - 63] == 0x5A)) if n >= 65 else np.zeros(0, dtype=np.int64)
        if mz.size:
            distance = (
                ext[mz + 60].astype(np.int64)
                | (ext[mz + 61].astype(np.int64) << 8)
                | (ext[mz + 62].astype(np.int64) << 16)
                | (ext[mz + 63].astype(np.int64) << 24)
            )
            target = (mz + base + distance)[distance > 0]
            ready = target + 4 <= end
            if np.any(ready) and self._header_at(ext, target[ready] - base):
                self.hit = True
                return
            waiting = np.unique(np.concatenate([self.pending, target[~ready]]))
            if waiting.size > self.MAX_PENDING:
                self.flooded = True
            self.pending = waiting[: self.MAX_PENDING]
        self.tail = ext[-64:].copy()

    @staticmethod
    def _header_at(ext: np.ndarray, at: np.ndarray) -> bool:
        found = (ext[at] == 0x50) & (ext[at + 1] == 0x45) & (ext[at + 2] == 0) & (ext[at + 3] == 0)
        return bool(np.any(found))


# Signatures that are looked for at every offset of the zero-scale bytes. Each one is checked
# against more than its first four bytes, so that it does not match leftover bytes by chance.
_ANY_OFFSET_SIGNATURES: list[tuple[re.Pattern[bytes], str]] = [
    (re.compile(rb"\x7fELF[\x01\x02][\x01\x02]\x01"), "Linux ELF Executable"),
    (re.compile(rb"PK\x03\x04[\x00-\x3f]\x00"), "ZIP/Wheel/JAR Local File Header"),
    (re.compile(rb"#!/bin/"), "Unix Shell Script Shebang"),
    (re.compile(rb"#!/usr/bin/env"), "Unix Env Script Shebang"),
]
# The longest signature above has 14 bytes. A match can start in one piece and end in the next.
_SIGNATURE_OVERLAP = 16


class _TextRuns:
    """Adds up the text-like blocks of one tensor that form stretches of consecutive blocks.

    A stretch counts when it has at least `min_run` blocks. The blocks arrive in chunks, and a
    stretch can go on from one chunk into the next.
    """

    def __init__(self, min_run: int) -> None:
        self.min_run = min_run
        self.last = -2
        self.length = 0
        # The numbers of the open stretch while it is too short to count.
        self.held: tuple[np.ndarray, int, int, int] | None = None
        # The numbers of all stretches that count: the byte values seen, the spaces, tabs and line
        # breaks, the byte values next to those, and all bytes.
        self.seen = np.zeros(256, dtype=bool)
        self.whitespace = 0
        self.neighbours = 0
        self.total = 0

    def feed(self, text_rows: np.ndarray, idx: np.ndarray) -> None:
        """Takes the text-like blocks of one chunk and their block numbers."""
        if idx.size == 0:
            return
        # Give every stretch of consecutive blocks its own number. The first one may continue the
        # stretch that was open at the end of the previous chunk.
        starts = np.diff(idx, prepend=self.last) != 1
        stretch = np.cumsum(starts) - int(starts[0])
        continues = not starts[0]
        length = np.bincount(stretch)
        if continues:
            length[0] += self.length
        long_enough = (length >= self.min_run)[stretch]
        if np.any(long_enough):
            self._count(*self._stats(text_rows[long_enough]))
        if continues and length[0] >= self.min_run and self.held is not None:
            self._count(*self.held)
        # Keep the last stretch, because the next chunk may continue it.
        run = int(length[-1])
        held = None
        if run < self.min_run:
            held = self._stats(text_rows[stretch == stretch[-1]])
            if continues and stretch[-1] == 0 and self.held is not None:
                before = self.held
                held = (held[0] | before[0], held[1] + before[1], held[2] + before[2], held[3] + before[3])
        self.last, self.length, self.held = int(idx[-1]), run, held

    @staticmethod
    def _stats(rows: np.ndarray) -> tuple[np.ndarray, int, int, int]:
        seen = np.zeros(256, dtype=bool)
        seen[np.unique(rows)] = True
        return (
            seen,
            int(_IS_WHITESPACE_BYTE[rows].sum()),
            int(_IS_WHITESPACE_NEIGHBOUR[rows].sum()),
            int(rows.size),
        )

    def _count(self, seen: np.ndarray, whitespace: int, neighbours: int, total: int) -> None:
        self.seen |= seen
        self.whitespace += whitespace
        self.neighbours += neighbours
        self.total += total


class _ZeroScaleContent:
    """Looks for recognisable content in the unused bytes of one tensor, a chunk of blocks at a time.

    Known file signatures are looked for in two ways. Every signature is looked for at the start of
    the unused bytes of a block. Signatures shorter than four bytes match by chance too easily, so
    they are looked for only where a stretch of zero-scale blocks begins. Programs, ZIP archives
    and scripts are also looked for at every offset, with a stricter check. Readable text is looked
    for as well. The state that crosses the border between two chunks is kept, so the result does
    not depend on the chunk size.

    Readable text needs care, because leftover bytes are often printable. Small weights of one sign
    leave bytes such as "wgvf" behind in Q4_0, and in one test model 72 percent of the blocks of a
    tensor were filled with them. A tight group of small weights with a few larger ones does the
    same in Q4_K. Text is therefore reported only when all of these hold:

    - It fills consecutive blocks that hold at least 128 unused bytes together.
    - No more than a quarter of the bytes of a block repeat the byte before them. Weights that are
      mostly zero leave rows of one byte behind.
    - It uses at least 16 different characters. Weights that take only a few different values
      leave only a few different bytes.
    - At least 8 percent of it are spaces, tabs or line breaks, and these are at least 3 times as
      common as the byte values next to them. Leftover values are spread smoothly, so a leftover
      value of 32, which is a space, comes with about as many values of 31 and 33. In stretches of
      128 leftover bytes, the share of such bytes went up to 5 percent by chance.
    - In every type except Q8_0, one byte holds bits of two or more weights, and the quantizer
      treats these weights alike. Leftover bytes are therefore as often printable with their two
      halves swapped as they are without. Text is not. The text must be at least 4 times larger
      than the text that is found after the swap.

    A Q8_0 block that the quantizer cannot have written is not a leftover, so none of this applies
    to it. It counts as text when it is filled with printable bytes.
    """

    def __init__(self, layout: ZeroScaleLayout) -> None:
        self.layout = layout
        self.last_block = -2
        self.start_hits: set[str] = set()
        self.stream_hits: set[str] = set()
        self.overlap = b""
        self.program = _WindowsProgramFinder()
        self.text_bytes = np.zeros(256, dtype=bool)
        self.text_rows = 0
        self.runs = _TextRuns(layout.text_min_run)
        self.swapped_runs = _TextRuns(layout.text_min_run) if layout.byte_holds_several_weights else None

    def feed(self, sub: np.ndarray, only_d: np.ndarray, block_index: np.ndarray, rule_breaker: np.ndarray) -> None:
        """Takes the zero-scale blocks with data of one chunk, the global block numbers and the Q8_0 rule result."""
        layout = self.layout
        run_start = np.diff(block_index, prepend=self.last_block) != 1
        self.last_block = int(block_index[-1])
        for partial, unused in ((False, layout.unused_all), (True, layout.unused_values)):
            sel = only_d == partial
            if not np.any(sel):
                continue
            rows = sub[sel][:, unused]
            self._start_signatures(rows, run_start[sel])
            if layout.peak_rule:
                self._pool_text(rows[rule_breaker[sel]])
        # The values are unused in every zero-scale block, so text is looked for in them.
        keep = ~rule_breaker
        self._feed_run_text(sub[keep][:, layout.unused_values], block_index[keep])
        if np.any(only_d):
            where = np.zeros(sub.shape, dtype=bool)
            where[~only_d, layout.unused_all] = True
            where[only_d, layout.unused_values] = True
            stream = sub[where]
        else:
            stream = sub[:, layout.unused_all].reshape(-1)
        self._stream_signatures(stream)
        self.program.feed(stream)

    def _start_signatures(self, rows: np.ndarray, run_start: np.ndarray) -> None:
        for sig, label in EMBEDDED_MAGIC_SIGNATURES:
            if label in self.start_hits:
                continue
            where = rows if len(sig) >= 4 else rows[run_start]
            if where.shape[0] and bool(np.any(np.all(where[:, : len(sig)] == np.frombuffer(sig, dtype=np.uint8), axis=1))):
                self.start_hits.add(label)

    def _stream_signatures(self, stream: np.ndarray) -> None:
        pending = [(p, label) for p, label in _ANY_OFFSET_SIGNATURES if label not in self.stream_hits]
        if not pending:
            return
        data = self.overlap + stream.tobytes()
        for pattern, label in pending:
            if pattern.search(data):
                self.stream_hits.add(label)
        self.overlap = data[-_SIGNATURE_OVERLAP:]

    def _pool_text(self, rows: np.ndarray) -> None:
        """Takes the rows that are filled with printable bytes and notes which different bytes they use."""
        if rows.shape[0] == 0:
            return
        text_rows = rows[_IS_TEXT_BYTE[rows].mean(axis=1) >= ZERO_SCALE_TEXT_MIN_RATIO]
        if text_rows.shape[0]:
            self.text_rows += text_rows.shape[0]
            self.text_bytes[np.unique(text_rows)] = True

    def _feed_run_text(self, rows: np.ndarray, block_index: np.ndarray) -> None:
        """Looks for text-like blocks, as they are and with the two halves of every byte swapped."""
        if rows.shape[0] == 0:
            return
        self.runs.feed(*self._text_like(rows, block_index))
        if self.swapped_runs is not None:
            self.swapped_runs.feed(*self._text_like((rows << 4) | (rows >> 4), block_index))

    def _text_like(self, rows: np.ndarray, block_index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns the blocks that are filled with printable bytes, and their block numbers.

        A Q8_0 block that follows the quantizer's rule holds at least one 127 or -127. Text with one
        of these bytes added to every block follows the rule too, so these bytes are left out of the
        count.
        """
        counted = rows.shape[1]
        if self.layout.peak_rule:
            counted = counted - np.sum((rows == 0x7F) | (rows == 0x81), axis=1)
        text_like = _IS_TEXT_BYTE[rows].sum(axis=1) >= ZERO_SCALE_TEXT_MIN_RATIO * np.maximum(counted, 1)
        # Weights that are mostly zero leave long rows of one byte behind, such as "PPPPPPPP". Text does not.
        repeats = (rows[:, 1:] == rows[:, :-1]).sum(axis=1)
        text_like &= repeats <= ZERO_SCALE_TEXT_MAX_REPEATS * (rows.shape[1] - 1)
        return rows[text_like], block_index[text_like]

    def labels(self) -> list[str]:
        """Names what was found, in a fixed order."""
        hits: list[str] = []
        for _, label in EMBEDDED_MAGIC_SIGNATURES:
            if label in self.start_hits and label not in hits:
                hits.append(label)
        for _, label in _ANY_OFFSET_SIGNATURES:
            if label in self.stream_hits and label not in hits:
                hits.append(label)
        if not any("PE/MZ" in h for h in hits) and self.program.found:
            hits.append("Windows PE/MZ Executable")
        if self.program.flooded:
            hits.append("an excessive number of Windows program markers")
        # One repeated printable byte is what a block of equal values looks like. It is not text.
        plain_text = self.text_rows > 0 and int(self.text_bytes.sum()) >= ZERO_SCALE_TEXT_MIN_DISTINCT
        runs, swapped = self.runs, self.swapped_runs
        run_text = (
            runs.total > 0
            and int((runs.seen & _IS_TEXT_BYTE).sum()) >= ZERO_SCALE_TEXT_MIN_CHARACTERS
            and runs.whitespace >= ZERO_SCALE_TEXT_MIN_WHITESPACE * runs.total
            and runs.whitespace >= ZERO_SCALE_TEXT_WHITESPACE_FACTOR * runs.neighbours
            and (swapped is None or runs.total >= ZERO_SCALE_TEXT_SWAP_FACTOR * swapped.total)
        )
        if plain_text or run_text:
            hits.append("readable text")
        return hits


def _check_iq_tensor(
    reader: _SafeReader,
    te: TensorEntry,
    layout: ZeroScaleLayout,
    reference: _IqReference,
    counted_from: int,
    per_chunk: int,
    stream: _IqLikenessStream,
    verdicts: _IqVerdicts,
) -> None:
    """Reads an IQ tensor a second time and runs the two IQ tests on it.

    The chunks before `counted_from` hold no zero-scale data. Their normal blocks are added to `reference`
    first, so that it holds every normal block of the tensor before the first block is tested.
    """
    block_elems = GGML_BLOCK_INFO[te.ggml_type][0]
    row_blocks = (te.dims[0] // block_elems) if te.dims else 1
    check = _IqTensorCheck(layout, row_blocks, verdicts)
    n_blocks = te.byte_size // layout.block_bytes
    no_data = np.zeros(0, dtype=np.int64)
    reader.seek(te.abs_offset)
    for first in range(0, n_blocks, per_chunk):
        count = min(per_chunk, n_blocks - first)
        blocks = np.frombuffer(reader.read_exact(count * layout.block_bytes), dtype=np.uint8).reshape(count, -1)
        scale = layout_scale_u16(blocks, layout)
        if first < counted_from:
            reference.add(blocks, scale)
            check.feed(blocks, first, scale, no_data, None)
            continue
        if not check.has_reference:
            check.use_reference(reference)
        _, all_zero, only_d = classify_blocks(blocks, layout, scale)
        check.feed(blocks, first, scale, unused_data_blocks(blocks, layout, all_zero, only_d), stream)
    check.finish()


def scan_dead_blocks(
    reader: _SafeReader,
    tensors: list[TensorEntry],
    max_tensors: int | None = None,
    chunk_bytes: int = ZERO_SCALE_CHUNK_BYTES,
) -> DeadBlockStegoReport:
    """Inspects the bytes stored under zero scales in quantized tensors.

    A zero scale with non-zero bytes behind it is a normal result of quantization. The quantizer
    computes the scale in 32-bit floats and stores it in 16 bits, so a block of very small weights
    can end up with a stored scale of zero while its values are already written. Such bytes are
    counted but are not treated as a finding. These things are treated as findings:

    - A Q8_0 block that the quantizer cannot have written. The quantizer maps the largest value
      of every block to 127 or -127 and never writes -128.
    - A stretch of zero-scale bytes that is as flat as encrypted or compressed data. The zero-scale
      blocks of all tensors of one type are tested as one sequence, so that data split into small
      pieces across many tensors is still seen. In the IQ types, whose real indexes are nearly flat
      too, the stretch must also look more like random bytes than like the other blocks of its tensor.
    - In the IQ types, zero-scale blocks with data that sit among blocks of ordinary scales. The
      quantizer leaves data under a zero scale only in rows of tiny weights.
    - A zero-scale block that starts with a known file signature or that is readable text.
    - A scale stored as negative zero in a type whose quantizer never writes it.

    The types and the bytes that are inspected are listed in `ZERO_SCALE_LAYOUTS`. Every tensor of these
    types is read, unless `max_tensors` limits the number. Each tensor is read in chunks of about
    `chunk_bytes`, and the result does not depend on the chunk size. An IQ tensor that holds zero-scale
    blocks with data is read twice. The first time, its normal blocks are counted, starting with the chunk
    of the first such block. The second time, the blocks before that chunk are counted too, and then the
    two IQ tests run with the counts of all normal blocks.
    """
    rep = DeadBlockStegoReport()
    flatness: dict[int, _FlatnessStream] = {}
    likeness: dict[int, _IqLikenessStream] = {}
    iq_pending: dict[int, deque[_IqVerdicts]] = {}
    candidates = [t for t in tensors if t.ggml_type in ZERO_SCALE_LAYOUTS]
    if max_tensors is not None:
        candidates = candidates[:max_tensors]
    for te in candidates:
        if te.byte_size == 0:
            continue
        layout = ZERO_SCALE_LAYOUTS[te.ggml_type]
        rep.tensors_scanned += 1
        entry: dict[str, Any] = {
            "tensor": te.name,
            "type": te.type_name,
            "blocks": 0,
            "zero_scale_blocks": 0,
            "neg_zero_scale_blocks": 0,
            "zero_scale_data_blocks": 0,
            "not_quantizer_output_blocks": 0,
            "flat_blocks": 0,
            "content": [],
        }
        content = _ZeroScaleContent(layout)
        per_chunk = max(1, chunk_bytes // layout.block_bytes)
        n_blocks = te.byte_size // layout.block_bytes
        reference: _IqReference | None = None
        # The first block of the chunk that held the first zero-scale block with data of an IQ tensor.
        counted_from: int | None = None
        if layout.iq:
            entry["isolated_blocks"] = 0
            entry["unlike_blocks"] = 0
            entry["uncompared_blocks"] = 0
            reference = _IqReference(layout)
        reader.seek(te.abs_offset)
        for first in range(0, n_blocks, per_chunk):
            count = min(per_chunk, n_blocks - first)
            blocks = np.frombuffer(reader.read_exact(count * layout.block_bytes), dtype=np.uint8).reshape(count, -1)
            scale = layout_scale_u16(blocks, layout)
            neg_zero, all_zero, only_d = classify_blocks(blocks, layout, scale)
            data_idx = unused_data_blocks(blocks, layout, all_zero, only_d)
            entry["blocks"] += count
            entry["zero_scale_blocks"] += int(np.sum(all_zero | only_d))
            entry["neg_zero_scale_blocks"] += int(np.sum(neg_zero))
            entry["zero_scale_data_blocks"] += int(data_idx.size)
            if reference is not None:
                # The normal blocks are counted only in tensors with zero-scale data. The blocks before the
                # first such chunk are counted when the tensor is read again.
                if counted_from is None and data_idx.size:
                    counted_from = first
                if counted_from is not None:
                    reference.add(blocks, scale)
            if data_idx.size == 0:
                continue
            sub = blocks[data_idx]
            rule_breaker = np.zeros(data_idx.size, dtype=bool)
            if layout.peak_rule:
                rows = sub[:, layout.unused_all]
                has_peak = np.any((rows == 0x7F) | (rows == 0x81), axis=1)
                rule_breaker = ~has_peak | np.any(rows == 0x80, axis=1)
            entry["not_quantizer_output_blocks"] += int(np.sum(rule_breaker))
            content.feed(sub, only_d[data_idx], first + data_idx, rule_breaker)
            if layout.flat is not None:
                values = sub[:, layout.flat]
                if te.ggml_type not in flatness:
                    flatness[te.ggml_type] = _FlatnessStream(values.shape[1])
                flatness[te.ggml_type].feed(entry, values, rule_breaker)

        if reference is not None and counted_from is not None:
            # Let go of the last chunk before the tensor is read again.
            del blocks
            if te.ggml_type not in likeness:
                likeness[te.ggml_type] = _IqLikenessStream(layout.unused_all.stop - layout.unused_all.start)
            verdicts = _IqVerdicts(entry)
            _check_iq_tensor(reader, te, layout, reference, counted_from, per_chunk, likeness[te.ggml_type], verdicts)
            if reference.reference_blocks < ZERO_SCALE_IQ_REF_MIN and not layout.flat_without_reference:
                entry["uncompared_blocks"] = entry["zero_scale_data_blocks"]
                rep.uncompared_zero_scale_blocks += entry["zero_scale_data_blocks"]
            pending = iq_pending.setdefault(te.ggml_type, deque())
            pending.append(verdicts)
            _settle_iq_verdicts(pending, rep)
        entry["content"] = content.labels()
        for label in entry["content"]:
            if label not in rep.content_evidence:
                rep.content_evidence.append(label)
        rep.total_blocks_scanned += entry["blocks"]
        rep.zero_scale_blocks += entry["zero_scale_blocks"]
        rep.neg_zero_scale_blocks += entry["neg_zero_scale_blocks"]
        rep.zero_scale_data_blocks += entry["zero_scale_data_blocks"]
        if entry["zero_scale_data_blocks"] > 0 or entry["neg_zero_scale_blocks"] > 0:
            rep.suspicious_tensors.append(entry)

    for stream in flatness.values():
        stream.finish()
        rep.nonzero_payload_in_dead_blocks += stream.unusual_blocks
    for iq_stream in likeness.values():
        iq_stream.finish()
    for pending in iq_pending.values():
        _settle_iq_verdicts(pending, rep)
    return rep


def open_regular_file(path: str | Path) -> tuple[io.BufferedReader, int]:
    """Opens a regular file for reading and returns it with its size.

    A device, a pipe or a socket is refused with `ValueError`, also when a symbolic link points to it.
    Reading `/dev/zero` never ends, and opening a pipe can wait forever. The file is opened without
    waiting, and the type is checked on the open file, so the file cannot change between the two.
    """
    # O_BINARY exists on Windows only. Without it, Windows translates line ends and stops at 0x1a.
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{path} is not a regular file")
        return os.fdopen(fd, "rb"), st.st_size
    except BaseException:
        os.close(fd)
        raise


def read_regular_file(path: str | Path, max_bytes: int) -> bytes:
    """Reads a whole regular file of at most `max_bytes`. A longer file, a device or a pipe is
    refused with `ValueError`."""
    f, _ = open_regular_file(path)
    with f:
        data = f.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"{path} is longer than {max_bytes:,} bytes")
    return data


def parse_gguf_file(
    path: str | Path,
    inspect_slack: bool = True,
    inspect_dead_blocks: bool = True,
    max_dead_block_tensors: int | None = None,
) -> GGUFForensicReport:
    p = Path(path)
    f, size = open_regular_file(p)
    with f:
        return parse_gguf_stream(
            f,
            source_name=str(p),
            total_file_size=size,
            is_partial_buffer=False,
            summarize_large_arrays=True,
            inspect_slack=inspect_slack,
            inspect_dead_blocks=inspect_dead_blocks,
            max_dead_block_tensors=max_dead_block_tensors,
        )


def parse_gguf_partial_bytes(
    buf: bytes,
    source_name: str = "<http-range>",
    total_file_size: int | None = None,
) -> GGUFForensicReport:
    return parse_gguf_stream(
        io.BytesIO(buf),
        source_name=source_name,
        total_file_size=total_file_size,
        is_partial_buffer=True,
        summarize_large_arrays=True,
        inspect_slack=True,
        inspect_dead_blocks=False,
    )
