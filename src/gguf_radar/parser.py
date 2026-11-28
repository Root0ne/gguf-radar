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
    # Raw count of zero-scale blocks that still carry non-zero quant bytes. This
    # is an *upper bound* on concealed data, not a verdict: a regular quantizer
    # can legitimately emit non-zero quant bytes next to a scale that underflowed
    # to zero. Use ``stego_suspect_tensors`` for the classified judgement.
    nonzero_payload_in_dead_blocks: int = 0
    dead_payload_bytes: int = 0
    # Number of tensors whose dead-block byte distribution materially diverges
    # from the same tensor's healthy (non-dead) blocks, and/or looks like text or
    # packed data. Only these are treated as near-certain steganography.
    stego_suspect_tensors: int = 0
    # Names of stego-suspect tensors, for callers that only need the set.
    stego_suspect_names: list[str] = field(default_factory=list)
    suspect_tvd: dict[str, float] = field(default_factory=dict)
    # Highest TVD (dead vs healthy byte histogram) measured across all tensors
    # that had enough data to classify, suspect or not. This is the evidence
    # value that justifies (or rules out) a stego verdict.
    max_observed_tvd: float = 0.0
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
        if dead_report.stego_suspect_tensors > 0:
            anomalies.append(
                f"Dead-block steganography detected: {dead_report.stego_suspect_tensors} tensor(s) "
                f"carry zero-scale blocks whose byte distribution diverges from their weights "
                f"({dead_report.nonzero_payload_in_dead_blocks} raw dead block(s), "
                f"{dead_report.dead_payload_bytes} hidden byte(s))"
            )
        elif dead_report.nonzero_payload_in_dead_blocks > 0:
            anomalies.append(
                f"Dead-block bytes present but not stego-classified: "
                f"{dead_report.nonzero_payload_in_dead_blocks} zero-scale block(s) carry non-zero "
                f"quant bytes whose distribution matches this tensor's healthy weights "
                f"(typical quantizer zero-scale underflow; mathematically inert)"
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


def scan_dead_blocks(
    reader: _SafeReader, tensors: list[TensorEntry], max_tensors: int = 64
) -> DeadBlockStegoReport:
    """Scans Q8_0 and Q4_K tensors for zero-scale dead-block steganography and 0x8000 scales.

    A zero scale with non-zero quant bytes is *not* by itself evidence of
    concealment. Quantizers routinely write non-zero quant bytes next to a scale
    that underflowed to zero (e.g. requantized tiles), and those bytes are
    mathematically inert because the dequantizer multiplies by the zero scale.
    To avoid branding verbatim upstream weights as malicious we compare the
    dead-block byte distribution against the same tensor's healthy blocks and
    only raise a stego-suspect flag when the two materially diverge (or the dead
    bytes look like text / packed data). See `_classify_dead_payload`.
    """
    rep = DeadBlockStegoReport()
    candidates = [t for t in tensors if t.ggml_type in (GGMLQuantType.Q8_0, GGMLQuantType.Q4_K)]
    for te in candidates[:max_tensors]:
        if te.byte_size == 0:
            continue
        rep.tensors_scanned += 1
        reader.seek(te.abs_offset)
        raw = reader.read_exact(te.byte_size)
        if te.ggml_type == GGMLQuantType.Q8_0:
            if len(raw) % 34 != 0:
                continue
            blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
            scales_u16 = blocks[:, 0].astype(np.uint16) | (blocks[:, 1].astype(np.uint16) << 8)
            quant_i8 = blocks[:, 2:].view(np.int8)
            qs_nonzero = np.any(quant_i8 != 0, axis=1)
            is_pos_zero = scales_u16 == 0x0000
            is_neg_zero = scales_u16 == 0x8000
            is_zero = is_pos_zero | is_neg_zero
        else:
            if len(raw) % 144 != 0:
                continue
            blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 144)
            d_u16 = blocks[:, 0].astype(np.uint16) | (blocks[:, 1].astype(np.uint16) << 8)
            dmin_u16 = blocks[:, 2].astype(np.uint16) | (blocks[:, 3].astype(np.uint16) << 8)
            # Q4_K packs nibbles; treat raw bytes as the payload sample.
            quant_i8 = blocks[:, 4:].view(np.int8)
            qs_nonzero = np.any(blocks[:, 4:] != 0, axis=1)
            is_neg_zero = (d_u16 == 0x8000) | (dmin_u16 == 0x8000)
            is_zero = ((d_u16 & 0x7FFF) == 0) & ((dmin_u16 & 0x7FFF) == 0)
        dead_payload = is_zero & qs_nonzero

        n_blks = int(blocks.shape[0])
        n_zero = int(np.sum(is_zero))
        n_neg_zero = int(np.sum(is_neg_zero))
        n_dead_payload = int(np.sum(dead_payload))

        rep.total_blocks_scanned += n_blks
        rep.zero_scale_blocks += n_zero
        rep.neg_zero_scale_blocks += n_neg_zero
        rep.nonzero_payload_in_dead_blocks += n_dead_payload

        tvd = 0.0
        ascii_pct = 0.0
        suspect = False
        payload_bytes = 0
        if n_dead_payload > 0:
            dead_vals = quant_i8[dead_payload].ravel()
            healthy_mask = (~is_zero) & qs_nonzero
            healthy_vals = quant_i8[healthy_mask].ravel()
            payload_bytes = int(dead_vals.size)
            rep.dead_payload_bytes += payload_bytes
            verdict = _classify_dead_payload(dead_vals, healthy_vals)
            tvd = verdict["tvd"]
            ascii_pct = verdict["ascii_pct"]
            suspect = verdict["suspect"]
            rep.max_observed_tvd = max(rep.max_observed_tvd, tvd)
            if suspect:
                rep.stego_suspect_tensors += 1
                rep.stego_suspect_names.append(te.name)
                rep.suspect_tvd[te.name] = round(tvd, 4)

        if n_dead_payload > 0 or n_neg_zero > 0:
            rep.suspicious_tensors.append(
                {
                    "tensor": te.name,
                    "type": te.type_name,
                    "blocks": n_blks,
                    "zero_scale_blocks": n_zero,
                    "neg_zero_scale_blocks": n_neg_zero,
                    "dead_payload_blocks": n_dead_payload,
                    "dead_payload_bytes": payload_bytes,
                    "tvd_vs_healthy": round(tvd, 4),
                    "ascii_pct": round(ascii_pct, 4),
                    "stego_suspect": suspect,
                }
            )
    return rep


# A dead-block sample must carry at least this many non-zero bytes before we
# bother classifying it; tiny underflows are treated as quantizer noise.
_DEAD_PAYLOAD_MIN_BYTES = 256
# Both the dead and healthy samples must exceed this before the total-variation
# distance is considered meaningful. Below it, sampling noise alone can push TVD
# well above threshold for two draws from the *same* distribution.
_MIN_HIST_BYTES = 2048
# Total-variation distance above which the dead-block byte histogram is
# considered materially different from the tensor's healthy weights.
_DEAD_BLOCK_TVD_THRESHOLD = 0.30
# Fraction of dead-block bytes in printable-ASCII range that indicates text.
_DEAD_BLOCK_ASCII_THRESHOLD = 0.50


def _byte_histogram(vals: np.ndarray) -> np.ndarray:
    hist = np.bincount(vals.astype(np.int64) + 128, minlength=256).astype(np.float64)
    total = hist.sum()
    return hist / total if total else hist


def _classify_dead_payload(dead_vals: np.ndarray, healthy_vals: np.ndarray) -> dict[str, Any]:
    """Classify non-zero bytes carried inside zero-scale blocks.

    Returns ``suspect`` True only when there is *material* evidence of hidden
    data beyond a benign zero-scale underflow: enough bytes, and either a byte
    distribution that clearly diverges from the tensor's own healthy weights, a
    strongly text-like byte mix, or a saturated/constant fill (packed payload).
    """
    n = int(dead_vals.size)
    if n == 0:
        return {"suspect": False, "tvd": 0.0, "ascii_pct": 0.0}
    ascii_pct = float(np.mean((dead_vals >= 32) & (dead_vals < 127)))
    if n < _DEAD_PAYLOAD_MIN_BYTES:
        return {"suspect": False, "tvd": 0.0, "ascii_pct": ascii_pct}

    # Only trust the histogram divergence once both samples are large enough that
    # sampling noise cannot masquerade as a distribution difference.
    tvd = 0.0
    if healthy_vals.size >= _MIN_HIST_BYTES and n >= _MIN_HIST_BYTES:
        tvd = float(0.5 * np.abs(_byte_histogram(dead_vals) - _byte_histogram(healthy_vals)).sum())

    saturated = float(np.mean(np.abs(dead_vals.astype(np.int16)) >= 127))
    # Near-perfectly text-like: a classic marker/script payload.
    text_like = ascii_pct >= _DEAD_BLOCK_ASCII_THRESHOLD
    # Distribution clearly unlike real weights.
    diverged = tvd >= _DEAD_BLOCK_TVD_THRESHOLD
    # Packed/constant fill: almost every byte pinned at the extremes.
    packed = saturated >= 0.90 and ascii_pct < 0.10

    suspect = bool(text_like or diverged or packed)
    return {"suspect": suspect, "tvd": tvd, "ascii_pct": ascii_pct}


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
