"""A numpy port of the Q4_K quantizer of llama.cpp, for tests that need its real output.

It follows `quantize_row_q4_K_ref` and `make_qkx2_quants` in ggml/src/ggml-quants.c at commit 9c003a97, which
`quantize_q4_K` uses for a tensor that is quantized without an importance matrix. Every step is done in 32-bit
floats in the order of the C code, and sums are added one weight after another as the loops there do. Built
without fused multiply-add, the C code gives the same bytes.
"""

from __future__ import annotations

import numpy as np

F32 = np.float32


def nearest_int(v: np.ndarray) -> np.ndarray:
    """`nearest_int` of ggml-quants.c: adds 12582912 in 32-bit floats and reads the low 23 bits of the result.

    This rounds to the nearest integer, ties to even, for values up to 4194303. For other values, infinities
    and NaN it gives what the C function gives."""
    with np.errstate(invalid="ignore", over="ignore"):
        bits = (np.asarray(v, dtype=F32) + F32(12582912.0)).astype(F32).view(np.int32)
    return (bits & 0x007FFFFF) - 0x00400000


def make_qkx2_quants(
    x: np.ndarray, weights: np.ndarray, nmax: int, rmin: float, rdelta: float, nstep: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`make_qkx2_quants` with use_mad false, for many groups at once: one group of n weights per row.

    Returns the codes L, the scale and the min, which the C function returns as `-min` in `the_min`."""
    x = x.astype(F32)
    w = weights.astype(F32)
    rows, n = x.shape
    lo = x[:, 0].copy()
    hi = x[:, 0].copy()
    sum_w = w[:, 0].copy()
    sum_x = (sum_w * x[:, 0]).astype(F32)
    for i in range(1, n):
        lo = np.minimum(lo, x[:, i])
        hi = np.maximum(hi, x[:, i])
        sum_w = (sum_w + w[:, i]).astype(F32)
        sum_x = (sum_x + (w[:, i] * x[:, i]).astype(F32)).astype(F32)
    lo = np.where(lo > 0, F32(0), lo).astype(F32)
    flat = hi == lo
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        iscale = (F32(nmax) / (hi - lo).astype(F32)).astype(F32)
        scale = (F32(1) / iscale).astype(F32)
        codes = np.clip(nearest_int((iscale[:, None] * (x - lo[:, None]).astype(F32)).astype(F32)), 0, nmax)
        best = np.zeros(rows, dtype=F32)
        for i in range(n):
            diff = ((scale * codes[:, i].astype(F32)).astype(F32) + lo).astype(F32) - x[:, i]
            best = (best + (w[:, i] * (diff * diff).astype(F32)).astype(F32)).astype(F32)
        cur_min = lo.copy()
        for step in range(nstep + 1):
            factor = F32(F32(F32(rmin) + F32(F32(rdelta) * F32(step))) + F32(nmax))
            iscale = (factor / (hi - cur_min).astype(F32)).astype(F32)
            aux = np.clip(nearest_int((iscale[:, None] * (x - cur_min[:, None]).astype(F32)).astype(F32)), 0, nmax)
            sum_l = np.zeros(rows, dtype=F32)
            sum_l2 = np.zeros(rows, dtype=F32)
            sum_xl = np.zeros(rows, dtype=F32)
            for i in range(n):
                wl = (w[:, i] * aux[:, i].astype(F32)).astype(F32)
                sum_l = (sum_l + wl).astype(F32)
                sum_l2 = (sum_l2 + (wl * aux[:, i].astype(F32)).astype(F32)).astype(F32)
                sum_xl = (sum_xl + (wl * x[:, i]).astype(F32)).astype(F32)
            big_d = ((sum_w * sum_l2).astype(F32) - (sum_l * sum_l).astype(F32)).astype(F32)
            this_scale = (((sum_w * sum_xl).astype(F32) - (sum_x * sum_l).astype(F32)).astype(F32) / big_d).astype(F32)
            this_min = (((sum_l2 * sum_x).astype(F32) - (sum_l * sum_xl).astype(F32)).astype(F32) / big_d).astype(F32)
            positive = this_min > 0
            this_min = np.where(positive, F32(0), this_min).astype(F32)
            this_scale = np.where(positive, (sum_xl / sum_l2).astype(F32), this_scale).astype(F32)
            cur = np.zeros(rows, dtype=F32)
            for i in range(n):
                diff = ((this_scale * aux[:, i].astype(F32)).astype(F32) + this_min).astype(F32) - x[:, i]
                cur = (cur + (w[:, i] * (diff * diff).astype(F32)).astype(F32)).astype(F32)
            better = (big_d > 0) & (cur < best) & ~flat
            codes = np.where(better[:, None], aux, codes)
            best = np.where(better, cur, best).astype(F32)
            scale = np.where(better, this_scale, scale).astype(F32)
            cur_min = np.where(better, this_min, cur_min).astype(F32)
    codes = np.where(flat[:, None], 0, codes)
    scale = np.where(flat, F32(0), scale).astype(F32)
    return codes.astype(np.uint8), scale, (-cur_min).astype(F32)


def quantize_q4_k(weights: np.ndarray) -> np.ndarray:
    """Q4_K blocks of 144 bytes as `quantize_row_q4_K_ref` writes them, one block per 256 weights."""
    x = np.asarray(weights, dtype=F32).reshape(-1, 256)
    nb = x.shape[0]
    sub = x.reshape(nb * 8, 32)
    sum_x2 = np.zeros(sub.shape[0], dtype=F32)
    for i in range(32):
        sum_x2 = (sum_x2 + (sub[:, i] * sub[:, i]).astype(F32)).astype(F32)
    av_x = np.sqrt((sum_x2 / F32(32)).astype(F32)).astype(F32)
    w = (av_x[:, None] + np.abs(sub)).astype(F32)
    codes, scales, mins = make_qkx2_quants(sub, w, 15, -1.0, 0.1, 20)
    codes = codes.reshape(nb, 8, 32)
    scales = scales.reshape(nb, 8)
    mins = mins.reshape(nb, 8)
    max_scale = np.zeros(nb, dtype=F32)
    max_min = np.zeros(nb, dtype=F32)
    for j in range(8):
        max_scale = np.where(scales[:, j] > max_scale, scales[:, j], max_scale)
        max_min = np.where(mins[:, j] > max_min, mins[:, j], max_min)
    with np.errstate(divide="ignore"):
        inv_scale = np.where(max_scale > 0, (F32(63) / max_scale).astype(F32), F32(0)).astype(F32)
        inv_min = np.where(max_min > 0, (F32(63) / max_min).astype(F32), F32(0)).astype(F32)
    # The C code stores the int in a uint8_t before it takes the minimum with 63.
    ls = np.minimum(63, nearest_int((inv_scale[:, None] * scales).astype(F32)) & 0xFF)
    lm = np.minimum(63, nearest_int((inv_min[:, None] * mins).astype(F32)) & 0xFF)
    packed = np.zeros((nb, 12), dtype=np.int64)
    for j in range(8):
        if j < 4:
            packed[:, j] = ls[:, j]
            packed[:, j + 4] = lm[:, j]
        else:
            packed[:, j + 4] = (ls[:, j] & 0xF) | ((lm[:, j] & 0xF) << 4)
            packed[:, j - 4] |= (ls[:, j] >> 4) << 6
            packed[:, j] |= (lm[:, j] >> 4) << 6
    d16 = (max_scale / F32(63)).astype(F32).astype(np.float16)
    dmin16 = (max_min / F32(63)).astype(F32).astype(np.float16)
    # Second pass: the codes of a part are computed again from d and dmin as stored, unless d times the
    # part's 6-bit scale is zero. Then the codes of make_qkx2_quants stay.
    d32, dmin32 = d16.astype(F32), dmin16.astype(F32)
    for j in range(8):
        # get_scale_min_k4
        if j < 4:
            sc, m = packed[:, j] & 63, packed[:, j + 4] & 63
        else:
            sc = (packed[:, j + 4] & 0xF) | ((packed[:, j - 4] >> 6) << 4)
            m = (packed[:, j + 4] >> 4) | ((packed[:, j] >> 6) << 4)
        d = (d32 * sc.astype(F32)).astype(F32)
        dm = (dmin32 * m.astype(F32)).astype(F32)
        live = d != 0
        if live.any():
            with np.errstate(divide="ignore", invalid="ignore"):
                again = nearest_int(((sub.reshape(nb, 8, 32)[:, j] + dm[:, None]).astype(F32) / d[:, None]).astype(F32))
            codes[:, j] = np.where(live[:, None], np.clip(again, 0, 15), codes[:, j])
    qs = np.zeros((nb, 128), dtype=np.uint8)
    for g in range(4):
        qs[:, 32 * g : 32 * g + 32] = codes[:, 2 * g] | (codes[:, 2 * g + 1] << 4)
    head = np.concatenate([d16.view(np.uint8).reshape(nb, 2), dmin16.view(np.uint8).reshape(nb, 2)], axis=1)
    return np.concatenate([head, packed.astype(np.uint8), qs], axis=1)
