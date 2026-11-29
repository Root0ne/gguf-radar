"""Small numpy dequantizers written from the block layouts and `dequantize_row_*` functions of llama.cpp.

The tests use them to show that clearing unused bytes changes no weight. The weights of a block come
out in a fixed order that is not the order of the model, which is all the tests need.
"""

from __future__ import annotations

import numpy as np


def _half(blocks: np.ndarray, offset: int) -> np.ndarray:
    return np.ascontiguousarray(blocks[:, offset : offset + 2]).view(np.float16)[:, 0].astype(np.float32)


def _scale_and_min(scales: np.ndarray, j: int) -> tuple[np.ndarray, np.ndarray]:
    """Unpacks the 6-bit scale and min of sub-block `j` of Q4_K and Q5_K blocks, 12 bytes per block."""
    if j < 4:
        return scales[:, j] & 63, scales[:, j + 4] & 63
    return (scales[:, j + 4] & 0xF) | ((scales[:, j - 4] >> 6) << 4), (scales[:, j + 4] >> 4) | ((scales[:, j] >> 6) << 4)


def dequantize(blocks: np.ndarray, kind: str) -> np.ndarray:
    """Dequantizes whole blocks of the given type, for example "Q4_K". Every row of the result is one block."""
    n = blocks.shape[0]
    out: list[np.ndarray] = []
    if kind == "Q8_0":
        out.append(_half(blocks, 0)[:, None] * blocks[:, 2:].view(np.int8))
    elif kind == "Q4_0":
        d = _half(blocks, 0)[:, None]
        qs = blocks[:, 2:18]
        out += [d * ((qs & 0xF).astype(np.int32) - 8), d * ((qs >> 4).astype(np.int32) - 8)]
    elif kind == "Q5_0":
        d = _half(blocks, 0)[:, None]
        qh = np.ascontiguousarray(blocks[:, 2:6]).view("<u4")[:, 0]
        qs = blocks[:, 6:22]
        j = np.arange(16, dtype=np.uint32)[None, :]
        high0 = (((qh[:, None] >> j) & 1) << 4).astype(np.int32)
        high1 = (((qh[:, None] >> (j + 16)) & 1) << 4).astype(np.int32)
        out += [d * (((qs & 0xF).astype(np.int32) | high0) - 16), d * (((qs >> 4).astype(np.int32) | high1) - 16)]
    elif kind in ("Q4_K", "Q5_K"):
        d, dmin = _half(blocks, 0)[:, None], _half(blocks, 2)[:, None]
        scales = blocks[:, 4:16]
        qh = blocks[:, 16:48] if kind == "Q5_K" else None
        qs = blocks[:, 48:176] if kind == "Q5_K" else blocks[:, 16:144]
        for pair in range(4):
            q = qs[:, 32 * pair : 32 * pair + 32]
            low, high = (q & 0xF).astype(np.int32), (q >> 4).astype(np.int32)
            if qh is not None:
                low = low + np.where(qh & (1 << (2 * pair)), 16, 0)
                high = high + np.where(qh & (2 << (2 * pair)), 16, 0)
            for half, vals in ((0, low), (1, high)):
                scale, minimum = _scale_and_min(scales, 2 * pair + half)
                out.append(d * scale[:, None] * vals - dmin * minimum[:, None])
    elif kind == "Q2_K":
        d, dmin = _half(blocks, 80)[:, None], _half(blocks, 82)[:, None]
        scales, qs = blocks[:, 0:16], blocks[:, 16:80]
        index = 0
        for half in range(2):
            q = qs[:, 32 * half : 32 * half + 32]
            for shift in (0, 2, 4, 6):
                for part in range(2):
                    sc = scales[:, index]
                    index += 1
                    vals = ((q[:, 16 * part : 16 * part + 16] >> shift) & 3).astype(np.int32)
                    out.append(d * (sc & 0xF)[:, None] * vals - dmin * (sc >> 4)[:, None])
    elif kind == "Q3_K":
        d = _half(blocks, 108)[:, None]
        hmask, qs, packed = blocks[:, 0:32], blocks[:, 32:96], blocks[:, 96:108]
        sc = np.zeros((n, 16), dtype=np.int32)
        for j in range(16):
            low = (packed[:, j] & 0xF) if j < 8 else (packed[:, j - 8] >> 4)
            high = (packed[:, 8 + j % 4] >> (2 * (j // 4))) & 3
            sc[:, j] = (low | (high << 4)).astype(np.int32) - 32
        index, bit = 0, 1
        for half in range(2):
            q = qs[:, 32 * half : 32 * half + 32]
            for shift in (0, 2, 4, 6):
                for part in range(2):
                    low2 = ((q[:, 16 * part : 16 * part + 16] >> shift) & 3).astype(np.int32)
                    missing = np.where(hmask[:, 16 * part : 16 * part + 16] & bit, 0, 4)
                    out.append(d * sc[:, index][:, None] * (low2 - missing))
                    index += 1
                bit <<= 1
    elif kind == "Q6_K":
        d = _half(blocks, 208)[:, None]
        ql, qh = blocks[:, 0:128], blocks[:, 128:192]
        sc = blocks[:, 192:208].view(np.int8).astype(np.int32)
        for half in range(2):
            low, high = ql[:, 64 * half : 64 * half + 64], qh[:, 32 * half : 32 * half + 32]
            s = sc[:, 8 * half : 8 * half + 8]
            for k in range(4):
                nibble = (low[:, 32 * (k % 2) : 32 * (k % 2) + 32] >> (4 * (k // 2))) & 0xF
                q = (nibble | (((high >> (2 * k)) & 3) << 4)).astype(np.int32) - 32
                for part in range(2):
                    out.append(d * s[:, 2 * k + part][:, None] * q[:, 16 * part : 16 * part + 16])
    elif kind == "IQ4_NL":
        d = _half(blocks, 0)[:, None]
        qs = blocks[:, 2:18]
        out += [d * _IQ4_VALUES[qs & 0xF], d * _IQ4_VALUES[qs >> 4]]
    elif kind == "IQ4_XS":
        d = _half(blocks, 0)[:, None]
        scales_h = np.ascontiguousarray(blocks[:, 2:4]).view("<u2")[:, 0].astype(np.int32)
        scales_l, qs = blocks[:, 4:8].astype(np.int32), blocks[:, 8:136]
        for ib in range(8):
            ls = ((scales_l[:, ib // 2] >> (4 * (ib % 2))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4)
            dl = d * (ls - 32)[:, None]
            q = qs[:, 16 * ib : 16 * ib + 16]
            out += [dl * _IQ4_VALUES[q & 0xF], dl * _IQ4_VALUES[q >> 4]]
    else:
        raise ValueError(kind)
    return np.concatenate(out, axis=1)


# The table kvalues_iq4nl of ggml-common.h.
_IQ4_VALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
