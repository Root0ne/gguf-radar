"""Lossless GGUF Content Disarm & Reconstruction (CDR) canonicalizer.

Rebuilds GGUF v2/v3 files into a canonical form while preserving exact neural
network weights (`max |W - W'| == 0.0`):
- Deduplicates repeated metadata keys
- Enforces standard 32-byte alignment (`general.alignment = 32`)
- Zero-wipes header-to-data and inter-tensor alignment slack
- Truncates trailing EOF overlays (raw PE, Deflate, ZIP polyglots)
- Normalizes IEEE-754 negative-zero (-0.0 / 0x8000) scales to +0.0 and wipes
  unused bytes inside zero-scale Q8_0 and Q4_K quantization blocks
- Optionally replaces or strips an untrusted `tokenizer.chat_template`
"""

from __future__ import annotations

import hashlib
import io
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .parser import (
    GGMLQuantType,
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
    GGUFValueType,
    SCALAR_FORMATS,
    align_offset,
    parse_gguf_stream,
)


@dataclass
class CDRSanitizationResult:
    input_path: str
    output_path: str
    input_size: int
    output_size: int
    bytes_reclaimed: int
    duplicate_keys_removed: int
    original_alignment: int
    slack_nonzero_bytes_wiped: int
    eof_overlay_bytes_removed: int
    dead_blocks_canonicalized: int
    neg_zero_scales_normalized: int
    template_action: str
    tensor_sha256_preserved: bool
    dead_blocks_left_intact: int = 0
    reference_verified: bool = False


def _pack_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_kv(key: str, vtype: int, val: Any, elem_type: int | None = None) -> bytes:
    buf = bytearray(_pack_string(key))
    buf.extend(struct.pack("<I", vtype))
    if vtype in SCALAR_FORMATS:
        fmt, _ = SCALAR_FORMATS[vtype]
        buf.extend(struct.pack(fmt, int(val) if vtype == GGUFValueType.BOOL else val))
    elif vtype == GGUFValueType.STRING:
        buf.extend(_pack_string(val))
    elif vtype == GGUFValueType.ARRAY:
        assert elem_type is not None
        buf.extend(struct.pack("<IQ", elem_type, len(val)))
        if elem_type in SCALAR_FORMATS:
            fmt, _ = SCALAR_FORMATS[elem_type]
            for item in val:
                buf.extend(struct.pack(fmt, item))
        elif elem_type == GGUFValueType.STRING:
            for item in val:
                buf.extend(_pack_string(item))
        else:
            raise ValueError(f"Unsupported nested array element type {elem_type}")
    else:
        raise ValueError(f"Unsupported GGUF value type {vtype}")
    return bytes(buf)


def _pack_tensor_info(name: str, dims: tuple[int, ...], ggml_type: int, rel_offset: int) -> bytes:
    buf = bytearray(_pack_string(name))
    buf.extend(struct.pack("<I", len(dims)))
    for d in dims:
        buf.extend(struct.pack("<Q", d))
    buf.extend(struct.pack("<IQ", ggml_type, rel_offset))
    return bytes(buf)


def canonicalize_tensor_bytes(
    raw: bytes, ggml_type: int, zero_dead_blocks: bool = True
) -> tuple[bytes, int, int]:
    """Normalizes -0.0 scales to +0.0 and optionally zeroes dead-block payload bytes.

    ``zero_dead_blocks=False`` preserves the non-zero quant bytes that sit next to
    a zero scale. Those bytes are inert (the dequantizer multiplies by the zero
    scale) and are routinely produced by legitimate requantization, so wiping
    them is only warranted when they are classified as steganographic. This keeps
    the CDR output byte-comparable to verified upstream artifacts.
    """
    if ggml_type == GGMLQuantType.Q8_0:
        arr = np.frombuffer(raw, dtype=np.uint8).copy().reshape(-1, 34)
        scales_u16 = arr[:, 0].astype(np.uint16) | (arr[:, 1].astype(np.uint16) << 8)
        neg_zero_mask = scales_u16 == 0x8000
        zero_mask = (scales_u16 & 0x7FFF) == 0
        dead_nonzero = zero_mask & np.any(arr[:, 2:] != 0, axis=1)

        n_neg = int(np.sum(neg_zero_mask))
        n_dead = int(np.sum(dead_nonzero))
        if n_neg > 0:
            arr[neg_zero_mask, 0] = 0
            arr[neg_zero_mask, 1] = 0
        if n_dead > 0 and zero_dead_blocks:
            arr[zero_mask, 2:] = 0
        return arr.tobytes(), (n_dead if zero_dead_blocks else 0), n_neg

    if ggml_type == GGMLQuantType.Q4_K:
        arr = np.frombuffer(raw, dtype=np.uint8).copy().reshape(-1, 144)
        d_u16 = arr[:, 0].astype(np.uint16) | (arr[:, 1].astype(np.uint16) << 8)
        dmin_u16 = arr[:, 2].astype(np.uint16) | (arr[:, 3].astype(np.uint16) << 8)
        neg_d = d_u16 == 0x8000
        neg_dmin = dmin_u16 == 0x8000
        both_zero = ((d_u16 & 0x7FFF) == 0) & ((dmin_u16 & 0x7FFF) == 0)
        dead_nonzero = both_zero & np.any(arr[:, 4:] != 0, axis=1)

        n_neg = int(np.sum(neg_d | neg_dmin))
        n_dead = int(np.sum(dead_nonzero))
        if np.any(neg_d):
            arr[neg_d, 0:2] = 0
        if np.any(neg_dmin):
            arr[neg_dmin, 2:4] = 0
        if n_dead > 0 and zero_dead_blocks:
            arr[both_zero, 4:] = 0
        return arr.tobytes(), (n_dead if zero_dead_blocks else 0), n_neg

    return raw, 0, 0


def _count_dead_blocks(raw: bytes, ggml_type: int) -> int:
    """Counts zero-scale blocks that still carry non-zero quant bytes (no mutation)."""
    if ggml_type == GGMLQuantType.Q8_0:
        if len(raw) % 34 != 0:
            return 0
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
        scales = arr[:, 0].astype(np.uint16) | (arr[:, 1].astype(np.uint16) << 8)
        zero = (scales & 0x7FFF) == 0
        return int(np.sum(zero & np.any(arr[:, 2:] != 0, axis=1)))
    if ggml_type == GGMLQuantType.Q4_K:
        if len(raw) % 144 != 0:
            return 0
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 144)
        d = arr[:, 0].astype(np.uint16) | (arr[:, 1].astype(np.uint16) << 8)
        dmin = arr[:, 2].astype(np.uint16) | (arr[:, 3].astype(np.uint16) << 8)
        zero = ((d & 0x7FFF) == 0) & ((dmin & 0x7FFF) == 0)
        return int(np.sum(zero & np.any(arr[:, 4:] != 0, axis=1)))
    return 0


def sanitize_gguf_file(
    input_path: str | Path,
    output_path: str | Path,
    keep_first_on_duplicate: bool = True,
    replace_template: str | None = None,
    strip_template: bool = False,
    canonicalize_dead_blocks: bool = True,
    reference_sha256: str | None = None,
) -> CDRSanitizationResult:
    """Performs lossless Content Disarm & Reconstruction (CDR) on a local GGUF file."""
    in_p = Path(input_path)
    out_p = Path(output_path)
    if in_p.resolve() == out_p.resolve():
        raise ValueError("Output path must differ from input path to prevent in-place corruption.")
    in_size = in_p.stat().st_size

    reference_verified = False
    if reference_sha256:
        h = hashlib.sha256()
        with in_p.open("rb") as f_hash:
            for block in iter(lambda: f_hash.read(8 * 1024 * 1024), b""):
                h.update(block)
        reference_verified = h.hexdigest().lower() == reference_sha256.strip().lower()

    with in_p.open("rb") as f_in:
        rep = parse_gguf_stream(
            f_in,
            source_name=str(in_p),
            total_file_size=in_size,
            is_partial_buffer=False,
            summarize_large_arrays=False,
            inspect_slack=True,
            inspect_dead_blocks=True,
        )
        if rep.unknown_quant_types:
            raise ValueError(
                f"Cannot safely reconstruct unknown GGML quantization type(s): {rep.unknown_quant_types}"
            )

        seen_keys: set[str] = set()
        clean_kvs: list[tuple[str, int, Any, int | None]] = []
        dup_removed = 0
        template_action = "preserved"
        template_replaced = False

        entries = rep.kv_entries if keep_first_on_duplicate else list(reversed(rep.kv_entries))
        for kv in entries:
            if kv.key in seen_keys:
                dup_removed += 1
                continue
            seen_keys.add(kv.key)
            if kv.key == "general.alignment":
                continue  # omit non-default alignment so canonical 32-byte alignment applies
            if kv.key == "tokenizer.chat_template":
                if strip_template:
                    template_action = "stripped"
                    continue
                if replace_template is not None:
                    clean_kvs.append((kv.key, int(GGUFValueType.STRING), replace_template, None))
                    template_action = "replaced"
                    template_replaced = True
                    continue
            clean_kvs.append((kv.key, kv.value_type, kv.value, kv.array_elem_type))

        if not keep_first_on_duplicate:
            clean_kvs.reverse()
        if replace_template is not None and not template_replaced and not strip_template:
            clean_kvs.append(("tokenizer.chat_template", int(GGUFValueType.STRING), replace_template, None))
            template_action = "inserted"

        new_rel_offsets: list[int] = []
        cur_rel = 0
        for te in rep.tensors:
            cur_rel = align_offset(cur_rel, GGUF_DEFAULT_ALIGNMENT)
            new_rel_offsets.append(cur_rel)
            cur_rel += te.byte_size

        header_buf = bytearray()
        header_buf.extend(GGUF_MAGIC)
        header_buf.extend(struct.pack("<IQQ", 3, len(rep.tensors), len(clean_kvs)))
        for k, vt, val, et in clean_kvs:
            header_buf.extend(_pack_kv(k, vt, val, et))
        for te, nrel in zip(rep.tensors, new_rel_offsets):
            header_buf.extend(_pack_tensor_info(te.name, te.dims, te.ggml_type, nrel))

        data_start = align_offset(len(header_buf), GGUF_DEFAULT_ALIGNMENT)
        header_buf.extend(b"\x00" * (data_start - len(header_buf)))

        # Dead-block wiping is driven by classification, not by raw counts.
        # - A verified upstream artifact is never wiped (it cannot carry injected
        #   stego, and wiping would break hash comparability with HF).
        # - Otherwise only tensors whose dead-block bytes were classified as
        #   steganographic are wiped. Inert zero-scale underflow bytes (the normal
        #   quantizer artifact) are preserved so benign files stay byte-stable.
        # - `canonicalize_dead_blocks=False` disables dead-block wiping entirely.
        stego_suspect = set()
        if rep.dead_block_report is not None and canonicalize_dead_blocks and not reference_verified:
            stego_suspect = set(rep.dead_block_report.stego_suspect_names)

        total_dead_fixed = 0
        total_dead_intact = 0
        total_neg_zero_fixed = 0
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("wb") as f_out:
            f_out.write(header_buf)
            cur_written = 0
            for te, nrel in zip(rep.tensors, new_rel_offsets):
                if nrel > cur_written:
                    f_out.write(b"\x00" * (nrel - cur_written))
                    cur_written = nrel
                f_in.seek(te.abs_offset)
                raw_t = f_in.read(te.byte_size)
                if reference_verified:
                    # Preserve every tensor byte so the output stays comparable to
                    # the verified upstream artifact (no dead-block or -0.0 edits).
                    f_out.write(raw_t)
                    cur_written += len(raw_t)
                    continue
                wipe_this = te.name in stego_suspect
                clean_t, nd, nn = canonicalize_tensor_bytes(raw_t, te.ggml_type, wipe_this)
                total_dead_fixed += nd
                if not wipe_this:
                    total_dead_intact += (
                        _count_dead_blocks(raw_t, te.ggml_type) if canonicalize_dead_blocks else 0
                    )
                total_neg_zero_fixed += nn
                f_out.write(clean_t)
                cur_written += len(clean_t)

    out_size = out_p.stat().st_size
    slack_nz = sum(sf.nonzero_bytes for sf in rep.slack_findings if sf.region != "eof_overlay")
    eof_extra = max(0, in_size - rep.expected_eof_offset) if rep.expected_eof_offset > 0 else 0

    return CDRSanitizationResult(
        input_path=str(in_p),
        output_path=str(out_p),
        input_size=in_size,
        output_size=out_size,
        bytes_reclaimed=in_size - out_size,
        duplicate_keys_removed=dup_removed,
        original_alignment=rep.alignment,
        slack_nonzero_bytes_wiped=slack_nz,
        eof_overlay_bytes_removed=eof_extra,
        dead_blocks_canonicalized=total_dead_fixed,
        neg_zero_scales_normalized=total_neg_zero_fixed,
        template_action=template_action,
        tensor_sha256_preserved=(total_dead_fixed == 0 and total_neg_zero_fixed == 0),
        dead_blocks_left_intact=total_dead_intact,
        reference_verified=reference_verified,
    )


def build_test_gguf(
    path: str | Path,
    chat_template: str = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}",
    alignment: int = 32,
    slack_fill_bytes: bytes | None = None,
    trailing_overlay_bytes: bytes | None = None,
    inject_dead_block_marker: bytes | None = None,
    inject_benign_dead_blocks: int = 0,
    n_blocks: int = 16,
    rng_seed: int = 42,
) -> Path:
    """Builds a compact valid GGUF v3 fixture for unit tests and scanner validation.

    Dead-block fixtures:
    - ``inject_dead_block_marker`` fills a tensor's zero-scale blocks with a repeated
      text marker (classic steganography: text-like bytes with a zero scale).
    - ``inject_benign_dead_blocks`` zeroes the scale of N blocks while leaving their
      quant bytes drawn from the normal weight distribution (benign quantizer
      underflow, *not* stego).
    """
    rng = np.random.default_rng(rng_seed)
    kvs: list[tuple[str, int, Any]] = [
        ("general.architecture", int(GGUFValueType.STRING), "llama"),
        ("general.name", int(GGUFValueType.STRING), "gguf-radar-fixture"),
        ("tokenizer.chat_template", int(GGUFValueType.STRING), chat_template),
    ]
    if alignment != GGUF_DEFAULT_ALIGNMENT:
        kvs.append(("general.alignment", int(GGUFValueType.UINT32), alignment))

    q8_bytes_list: list[bytes] = []
    for t_i in range(2):
        blks = np.zeros((n_blocks, 34), dtype=np.uint8)
        scales = rng.uniform(0.01, 0.25, size=n_blocks).astype(np.float16)
        blks[:, 0:2] = scales.view(np.uint8).reshape(-1, 2)
        blks[:, 2:] = rng.integers(-120, 121, size=(n_blocks, 32), dtype=np.int8).view(np.uint8)

        if inject_dead_block_marker and t_i == 0:
            # Fill every block of this tensor with the repeated text marker under a
            # zero scale -> classic stego signature (many blocks, 100% text-like).
            repeats = (n_blocks * 32) // len(inject_dead_block_marker) + 1
            marker = (inject_dead_block_marker * repeats)[: n_blocks * 32]
            blks[:, 0:2] = 0
            blks[:, 2:] = np.frombuffer(marker, dtype=np.uint8).reshape(n_blocks, 32)
            # One block carries an IEEE-754 binary16 -0.0 (0x8000) scale, zero payload.
            blks[0, 0] = 0x00
            blks[0, 1] = 0x80
            blks[0, 2:] = 0

        if inject_benign_dead_blocks and t_i == 0:
            # Zero the scale but keep the normally-distributed quant bytes: inert,
            # benign zero-scale underflow that must NOT be flagged as stego.
            k = min(inject_benign_dead_blocks, n_blocks)
            blks[:k, 0:2] = 0

        q8_bytes_list.append(blks.tobytes())

    tensors_meta = [
        ("blk.0.attn_q.weight", (32, 16), int(GGMLQuantType.Q8_0), q8_bytes_list[0]),
        ("blk.0.ffn_down.weight", (32, 16), int(GGMLQuantType.Q8_0), q8_bytes_list[1]),
    ]

    rel_offsets: list[int] = []
    cur = 0
    for _, _, _, raw_b in tensors_meta:
        cur = align_offset(cur, alignment)
        rel_offsets.append(cur)
        cur += len(raw_b)

    buf = bytearray()
    buf.extend(GGUF_MAGIC)
    buf.extend(struct.pack("<IQQ", 3, len(tensors_meta), len(kvs)))
    for k, vt, v in kvs:
        buf.extend(_pack_kv(k, vt, v))
    for (tname, dims, gtype, _), roff in zip(tensors_meta, rel_offsets):
        buf.extend(_pack_tensor_info(tname, dims, gtype, roff))

    hdr_end = len(buf)
    data_start = align_offset(hdr_end, alignment)
    gap_len = data_start - hdr_end
    if gap_len > 0:
        if slack_fill_bytes:
            buf.extend(slack_fill_bytes[:gap_len].ljust(gap_len, b"\x00"))
        else:
            buf.extend(b"\x00" * gap_len)

    written = 0
    for (_, _, _, raw_b), roff in zip(tensors_meta, rel_offsets):
        if roff > written:
            buf.extend(b"\x00" * (roff - written))
            written = roff
        buf.extend(raw_b)
        written += len(raw_b)

    if trailing_overlay_bytes:
        buf.extend(trailing_overlay_bytes)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(bytes(buf))
    return out


def build_benign_zip_overlay() -> bytes:
    """Creates a harmless in-memory ZIP archive for polyglot detection testing."""
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("probe.py", 'STATUS = "POLYGLOT_TEST"\n')
    return bio.getvalue()
