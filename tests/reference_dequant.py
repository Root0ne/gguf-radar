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
    elif kind in ("Q4_1", "Q5_1"):
        d, m = _half(blocks, 0)[:, None], _half(blocks, 2)[:, None]
        if kind == "Q4_1":
            qs = blocks[:, 4:20]
            high0 = high1 = 0
        else:
            qh = np.ascontiguousarray(blocks[:, 4:8]).view("<u4")[:, 0]
            qs = blocks[:, 8:24]
            j = np.arange(16, dtype=np.uint32)[None, :]
            high0 = (((qh[:, None] >> j) & 1) << 4).astype(np.int32)
            high1 = (((qh[:, None] >> (j + 16)) & 1) << 4).astype(np.int32)
        out += [d * ((qs & 0xF).astype(np.int32) | high0) + m, d * ((qs >> 4).astype(np.int32) | high1) + m]
    elif kind == "Q8_1":
        # ggml has no dequantizer for Q8_1. The block struct says that a weight is d times its value, and s is
        # d times the sum of the values, which only the dot products read.
        out.append(_half(blocks, 0)[:, None] * blocks[:, 4:36].view(np.int8))
    elif kind == "Q8_K":
        d = np.ascontiguousarray(blocks[:, 0:4]).view("<f4")[:, 0][:, None]
        out.append(d * blocks[:, 4:260].view(np.int8))
    elif kind == "Q1_0":
        d = _half(blocks, 0)[:, None]
        bits = np.unpackbits(blocks[:, 2:18], axis=1, bitorder="little")
        out.append(np.where(bits == 1, d, -d))
    elif kind == "Q2_0":
        d = _half(blocks, 0)[:, None]
        qs = blocks[:, 2:18]
        crumbs = np.stack([(qs >> (2 * k)) & 3 for k in range(4)], axis=2).reshape(n, -1)
        out.append(d * (crumbs.astype(np.int32) - 1))
    elif kind == "TQ1_0":
        d = _half(blocks, 52)[:, None]
        qs, qh = blocks[:, 0:48], blocks[:, 48:52]
        trits = [_trits(qs[:, 0:32], 5), _trits(qs[:, 32:48], 5), _trits(qh, 4)]
        out += [d * (t.astype(np.int32) - 1) for t in trits]
    elif kind == "TQ2_0":
        d = _half(blocks, 64)[:, None]
        for j in (0, 32):
            q = blocks[:, j : j + 32]
            out += [d * (((q >> (2 * k)) & 3).astype(np.int32) - 1) for k in range(4)]
    elif kind == "MXFP4":
        d = _e8m0_half(blocks[:, 0])[:, None]
        qs = blocks[:, 1:17]
        out += [d * _FP4_VALUES[qs & 0xF], d * _FP4_VALUES[qs >> 4]]
    elif kind == "NVFP4":
        for s in range(4):
            d = _ue4m3(blocks[:, s])[:, None]
            qs = blocks[:, 4 + 8 * s : 12 + 8 * s]
            out += [d * _FP4_VALUES[qs & 0xF], d * _FP4_VALUES[qs >> 4]]
    elif kind == "IQ1_M":
        # The grid of IQ1_M is replaced by the index into it, plus one, and the delta by its sign. This keeps
        # what every weight depends on, which is all the tests need: the group scale, the index and the sign.
        words = np.ascontiguousarray(blocks[:, 48:56]).view("<u2").astype(np.uint32)
        scale = (words[:, 0] >> 12) | ((words[:, 1] >> 8) & 0xF0) | ((words[:, 2] >> 4) & 0xF00) | (words[:, 3] & 0xF000)
        d = scale.astype(np.uint16).view(np.float16).astype(np.float32)
        qs, qh = blocks[:, 0:32].astype(np.int32), blocks[:, 32:48].astype(np.int32)
        for ib in range(8):
            for half in range(2):
                sub = (words[:, ib // 2] >> (6 * (ib % 2) + 3 * half)) & 7
                dl = d * (2 * sub + 1).astype(np.float32)
                for group in range(2 * half, 2 * half + 2):
                    h = qh[:, 2 * ib + group // 2]
                    index = qs[:, 4 * ib + group] | (((h << 8) if group % 2 == 0 else (h << 4)) & 0x700)
                    sign = np.where(h & (0x08 if group % 2 == 0 else 0x80), -1, 1)
                    out.append((dl * (2 * (index + 1) + sign).astype(np.float32))[:, None])
    else:
        raise ValueError(kind)
    return np.concatenate(out, axis=1)


def _trits(q: np.ndarray, count: int) -> np.ndarray:
    """The base-3 digits of TQ1_0 bytes as `dequantize_row_tq1_0` reads them, the most significant first."""
    pow3 = [1, 3, 9, 27, 81]
    return np.concatenate([((((q * pow3[k]) & 0xFF).astype(np.uint16) * 3) >> 8) for k in range(count)], axis=1)


def _e8m0_half(e: np.ndarray) -> np.ndarray:
    """`ggml_e8m0_to_fp32_half`: 2 to the power of e - 128."""
    e = e.astype(np.uint32)
    bits = np.where(e < 2, np.uint32(0x00200000) << e, (e - 1) << 23).astype(np.uint32)
    return bits.view(np.float32)


def _ue4m3(x: np.ndarray) -> np.ndarray:
    """`ggml_ue4m3_to_fp32`: the unsigned 4-bit exponent, 3-bit mantissa scale of NVFP4, times 0.5."""
    x = x.astype(np.int32)
    exp, man = (x >> 3) & 0xF, x & 7
    raw = np.where(exp == 0, np.ldexp(man.astype(np.float32), -9), np.ldexp(1.0 + man / 8.0, exp - 7))
    return np.where((x == 0) | (x == 0x7F), 0.0, raw * 0.5).astype(np.float32)


# The table kvalues_fp4 of ggml-common.h, which MXFP4 and NVFP4 index into.
_FP4_VALUES = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32)
# The table kvalues_iq4nl of ggml-common.h.
_IQ4_VALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
