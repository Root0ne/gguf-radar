"""Zero-execution GGUF v1/v2/v3 binary parser and container anomaly detector.

Supports full local `.gguf` files as well as partial header buffers fetched via
HTTP Range requests for zero-download remote inspection.
"""

from __future__ import annotations

import hashlib
import io
import math
import re
import struct
from collections import Counter
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_DEFAULT_ALIGNMENT = 32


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
    # the quantizer's rule, and blocks in a stretch that is as flat as encrypted data.
    nonzero_payload_in_dead_blocks: int = 0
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
    max_dead_block_tensors: int = 64,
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

    for idx in range(n_kv):
        start_off = reader.tell()
        key = reader.read_string(max_len=65536)
        vtype = reader.read_u32()
        val, arr_elem_t, arr_len = _read_gguf_value(
            reader, vtype, summarize_large_arrays=summarize_large_arrays
        )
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
    )


# A stretch of zero-scale bytes is tested for flatness in windows of this many bytes.
ZERO_SCALE_FLAT_WINDOW_BYTES = 4096
# Non-uniformity of the 4-bit values in a window, 16 * sum(p^2) - 1. Random bytes stay below 0.005
# at this window size. Quantizer output measured on real models stays above 0.02 for Q4_K and
# above 0.045 for Q8_0, with a typical value of 0.19 and 0.10.
ZERO_SCALE_FLAT_MAX = 0.01
ZERO_SCALE_TEXT_MIN_RATIO = 0.9
ZERO_SCALE_TEXT_MIN_DISTINCT = 8
ZERO_SCALE_TEXT_MIN_WHITESPACE = 0.03
ZERO_SCALE_TEXT_MIN_RUN = 4
_IS_TEXT_BYTE = np.zeros(256, dtype=bool)
_IS_TEXT_BYTE[0x20:0x7F] = True
_IS_TEXT_BYTE[[0x09, 0x0A, 0x0D]] = True
_IS_WHITESPACE_BYTE = np.zeros(256, dtype=bool)
_IS_WHITESPACE_BYTE[[0x09, 0x0A, 0x0D, 0x20]] = True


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


# Signatures that are looked for at every offset of the zero-scale bytes. Each one is checked
# against more than its first four bytes, so that it does not match leftover bytes by chance.
_ANY_OFFSET_SIGNATURES: list[tuple[re.Pattern[bytes], str]] = [
    (re.compile(rb"\x7fELF[\x01\x02][\x01\x02]\x01"), "Linux ELF Executable"),
    (re.compile(rb"PK\x03\x04[\x00-\x3f]\x00"), "ZIP/Wheel/JAR Local File Header"),
    (re.compile(rb"#!/bin/"), "Unix Shell Script Shebang"),
    (re.compile(rb"#!/usr/bin/env"), "Unix Env Script Shebang"),
]


def _holds_windows_program(data: np.ndarray) -> bool:
    """Reports whether the bytes hold a Windows program header at any offset.

    A Windows program starts with "MZ" and stores, 60 bytes further on, the distance to a "PE"
    header. Every "MZ" is checked, so a row of decoys cannot hide a real header, and the check
    works on all candidates at once, so a file full of decoys cannot slow the scan down.
    """
    n = data.shape[0]
    if n < 68:
        return False
    mz = np.flatnonzero((data[: n - 64] == 0x4D) & (data[1 : n - 63] == 0x5A))
    if mz.size == 0:
        return False
    distance = (
        data[mz + 60].astype(np.int64)
        | (data[mz + 61].astype(np.int64) << 8)
        | (data[mz + 62].astype(np.int64) << 16)
        | (data[mz + 63].astype(np.int64) << 24)
    )
    pe = mz + distance
    pe = pe[(distance > 0) & (pe <= n - 4)]
    if pe.size == 0:
        return False
    found = (data[pe] == 0x50) & (data[pe + 1] == 0x45) & (data[pe + 2] == 0) & (data[pe + 3] == 0)
    return bool(np.any(found))


def _signature_hits(rows: np.ndarray, run_start: np.ndarray) -> list[str]:
    """Names known file signatures in the bytes of zero-scale blocks.

    Every signature is looked for at the start of a block. Signatures shorter than four bytes match
    by chance too easily, so they are looked for only where a stretch of zero-scale blocks begins.
    Programs, ZIP archives and scripts are also looked for at every offset, with a stricter check.
    """
    hits: list[str] = []
    for sig, label in EMBEDDED_MAGIC_SIGNATURES:
        where = rows if len(sig) >= 4 else rows[run_start]
        if where.shape[0] and bool(np.any(np.all(where[:, : len(sig)] == np.frombuffer(sig, dtype=np.uint8), axis=1))):
            if label not in hits:
                hits.append(label)
    stream = rows.tobytes()
    for pattern, label in _ANY_OFFSET_SIGNATURES:
        if label not in hits and pattern.search(stream):
            hits.append(label)
    if not any("PE/MZ" in h for h in hits) and _holds_windows_program(rows.reshape(-1)):
        hits.append("Windows PE/MZ Executable")
    return hits


def _has_readable_text(rows: np.ndarray) -> bool:
    """Reports whether any of the given blocks is filled with readable text."""
    if rows.shape[0] == 0:
        return False
    text_rows = rows[_IS_TEXT_BYTE[rows].mean(axis=1) >= ZERO_SCALE_TEXT_MIN_RATIO]
    # One repeated printable byte is what a block of equal values looks like. It is not text.
    return text_rows.shape[0] > 0 and int(np.unique(text_rows).size) >= ZERO_SCALE_TEXT_MIN_DISTINCT


def _has_readable_text_with_peaks(rows: np.ndarray, block_index: np.ndarray) -> bool:
    """Looks for readable text in Q8_0 blocks that follow the quantizer's rule.

    Such a block holds at least one 127 or -127. Text with one of these bytes added to every block
    follows the rule too, so these bytes are left out of the count. Small weights of one sign are
    printable bytes as well, and now and then a single block of them passes as text. Three more
    conditions keep them apart from real text: the text must fill several blocks in a row, it must
    contain spaces or line breaks, and it must use several different characters.
    """
    if rows.shape[0] == 0:
        return False
    counted = rows.shape[1] - np.sum((rows == 0x7F) | (rows == 0x81), axis=1)
    text_like = _IS_TEXT_BYTE[rows].sum(axis=1) >= ZERO_SCALE_TEXT_MIN_RATIO * np.maximum(counted, 1)
    idx = block_index[text_like]
    if idx.size < ZERO_SCALE_TEXT_MIN_RUN:
        return False
    # Give every stretch of consecutive blocks its own number, then keep the long stretches.
    stretch = np.cumsum(np.diff(idx, prepend=idx[0] - 2) != 1)
    long_enough = np.bincount(stretch)[stretch] >= ZERO_SCALE_TEXT_MIN_RUN
    text_rows = rows[text_like][long_enough]
    if text_rows.shape[0] == 0 or int(np.unique(text_rows).size) < ZERO_SCALE_TEXT_MIN_DISTINCT:
        return False
    return float(_IS_WHITESPACE_BYTE[text_rows].mean()) >= ZERO_SCALE_TEXT_MIN_WHITESPACE


def scan_dead_blocks(
    reader: _SafeReader, tensors: list[TensorEntry], max_tensors: int = 64
) -> DeadBlockStegoReport:
    """Inspects the bytes stored under zero scales in Q8_0 and Q4_K tensors.

    A zero scale with non-zero bytes behind it is a normal result of quantization. The quantizer
    computes the scale in 32-bit floats and stores it in 16 bits, so a block of very small weights
    can end up with a stored scale of zero while its values are already written. Such bytes are
    counted but are not treated as a finding. These things are treated as findings:

    - A Q8_0 block that the quantizer cannot have written. The quantizer maps the largest value
      of every block to 127 or -127 and never writes -128.
    - A stretch of zero-scale bytes that is as flat as encrypted or compressed data. The zero-scale
      blocks of all tensors of one type are tested as one sequence, so that data split into small
      pieces across many tensors is still seen.
    - A zero-scale block that starts with a known file signature or that is readable text.
    - A scale stored as negative zero, which the quantizer never writes.
    """
    rep = DeadBlockStegoReport()
    flatness: dict[int, _FlatnessStream] = {}
    candidates = [t for t in tensors if t.ggml_type in (GGMLQuantType.Q8_0, GGMLQuantType.Q4_K)]
    for te in candidates[:max_tensors]:
        if te.byte_size == 0:
            continue
        rep.tensors_scanned += 1
        reader.seek(te.abs_offset)
        raw = reader.read_exact(te.byte_size)
        is_q8_0 = te.ggml_type == GGMLQuantType.Q8_0
        if is_q8_0:
            blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
            scales_u16 = blocks[:, 0].astype(np.uint16) | (blocks[:, 1].astype(np.uint16) << 8)
            is_neg_zero = scales_u16 == 0x8000
            is_zero = (scales_u16 & 0x7FFF) == 0
            payload = blocks[:, 2:]
            values = payload
        else:
            blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 144)
            d_u16 = blocks[:, 0].astype(np.uint16) | (blocks[:, 1].astype(np.uint16) << 8)
            dmin_u16 = blocks[:, 2].astype(np.uint16) | (blocks[:, 3].astype(np.uint16) << 8)
            is_neg_zero = (d_u16 == 0x8000) | (dmin_u16 == 0x8000)
            is_zero = ((d_u16 & 0x7FFF) == 0) & ((dmin_u16 & 0x7FFF) == 0)
            payload = blocks[:, 4:]
            values = blocks[:, 16:]

        n_blks = int(blocks.shape[0])
        n_zero = int(np.sum(is_zero))
        n_neg_zero = int(np.sum(is_neg_zero))
        data_idx = np.flatnonzero(is_zero & np.any(payload != 0, axis=1))
        n_data = int(data_idx.size)

        n_rule_breakers = 0
        evidence: list[str] = []
        rule_breaker = np.zeros(0, dtype=bool)
        if n_data > 0:
            rows = payload[data_idx]
            if is_q8_0:
                has_peak = np.any((rows == 0x7F) | (rows == 0x81), axis=1)
                rule_breaker = ~has_peak | np.any(rows == 0x80, axis=1)
            else:
                # Q4_K has no rule of this kind that holds for every quantizer setting.
                rule_breaker = np.zeros(n_data, dtype=bool)
            n_rule_breakers = int(np.sum(rule_breaker))

            run_start = np.diff(data_idx, prepend=-2) != 1
            evidence = _signature_hits(rows, run_start)
            if is_q8_0:
                has_text = _has_readable_text(rows[rule_breaker]) or _has_readable_text_with_peaks(
                    rows[~rule_breaker], data_idx[~rule_breaker]
                )
            else:
                has_text = _has_readable_text(rows)
            if has_text:
                evidence.append("readable text")
            for label in evidence:
                if label not in rep.content_evidence:
                    rep.content_evidence.append(label)

        rep.total_blocks_scanned += n_blks
        rep.zero_scale_blocks += n_zero
        rep.neg_zero_scale_blocks += n_neg_zero
        rep.zero_scale_data_blocks += n_data
        if n_data > 0 or n_neg_zero > 0:
            entry = {
                "tensor": te.name,
                "type": te.type_name,
                "blocks": n_blks,
                "zero_scale_blocks": n_zero,
                "neg_zero_scale_blocks": n_neg_zero,
                "zero_scale_data_blocks": n_data,
                "not_quantizer_output_blocks": n_rule_breakers,
                "flat_blocks": 0,
                "content": evidence,
            }
            rep.suspicious_tensors.append(entry)
            if n_data > 0:
                if te.ggml_type not in flatness:
                    flatness[te.ggml_type] = _FlatnessStream(values.shape[1])
                flatness[te.ggml_type].feed(entry, values[data_idx], rule_breaker)

    for stream in flatness.values():
        stream.finish()
        rep.nonzero_payload_in_dead_blocks += stream.unusual_blocks
    return rep


def parse_gguf_file(
    path: str | Path,
    inspect_slack: bool = True,
    inspect_dead_blocks: bool = True,
    max_dead_block_tensors: int = 128,
) -> GGUFForensicReport:
    p = Path(path)
    size = p.stat().st_size
    with p.open("rb") as f:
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
