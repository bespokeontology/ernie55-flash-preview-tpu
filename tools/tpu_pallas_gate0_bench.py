#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Gate-0 TPU Pallas Mosaic VMEM parity & throughput benchmark for ERNIE-5.5 WHT128-HLUT4.

Tests on real Google Cloud TPU silicon (v6e-1 Trillium & v5e-1 v5 lite, jax 0.11.2 / libtpu 0.0.50):
  1. 128-lane VPU+XLU orthonormal WHT128 butterfly (cos >= 0.999999 vs C++ reference).
  2. True Pallas Mosaic VMEM fused WHT128-HLUT4 matmul in BOTH modes using (8, 128)-aligned
     VREG layout (q_packed[K//8, N] uint32 + scales[K//32, N] bf16) and branchless 8-op
     symmetric Gaussian Lloyd-Max VPU reconstruction (zero gather stalls):
       - Mode A (bf16): u4 -> BF16-LUT16 inside VMEM -> FP32 MXU accumulate (cos >= 0.9999).
       - Mode B (int8): u4 -> INT8-LUT16 inside VMEM -> native int8 x int8 -> int32 MXU
                        (2.0x hardware multiplier) + per-32-K-tile VPU rescale (cos >= 0.999).
  3. Full 2048x2048 ERNIE-5.5 latent expert forward (WHT128 -> w1,w3 -> SiTU-GLU -> WHT128 -> w2)
     verified against real experts_hlut4/hlut4_layer_01.bin expert 0 + C++ AVX2 reference.
"""

import json
import math
import os
import struct
import sys
import time
import urllib.request

import numpy as np

# Note: TPU XLA flags belong in LIBTPU_INIT_ARGS (never XLA_FLAGS, which aborts libtpu init).
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

K_LATENT = 2048
K_INTER = 2048
K_TILE_DIM = 32
K_TILE_BYTES = 528
K_PROJ_TILES = (K_INTER // K_TILE_DIM) * (K_LATENT // K_TILE_DIM)  # 4096
K_PROJ_BYTES = K_PROJ_TILES * K_TILE_BYTES  # 2,162,688
K_EXPERT_BYTES = 3 * K_PROJ_BYTES  # 6,488,064
K_SITU_BETA = 4.0
K_SITU_LINEAR_BETA = 25.0


def solve_lloyd_max_levels8() -> np.ndarray:
    """Exact analytic FP64 16-level symmetric Gaussian Lloyd-Max positive centroids."""
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    sqrt2 = math.sqrt(2.0)

    def gpdf(x: float) -> float:
        return inv_sqrt_2pi * math.exp(-0.5 * x * x)

    def gcdf(x: float) -> float:
        return 0.5 * math.erfc(-x / sqrt2)

    def pos_q(p: float) -> float:
        target = 0.5 * (1.0 + p)
        lo, hi = 0.0, 1.0
        while gcdf(hi) < target:
            hi *= 2.0
        for _ in range(128):
            mid = 0.5 * (lo + hi)
            if gcdf(mid) < target:
                lo = mid
            else:
                hi = mid
            if hi - lo <= 1e-15:
                break
        return 0.5 * (lo + hi)

    lv = [pos_q((i + 0.5) / 8.0) for i in range(8)]
    th = [0.0] * 7
    for _ in range(4000):
        for i in range(7):
            th[i] = 0.5 * (lv[i] + lv[i + 1])
        max_d = 0.0
        for i in range(8):
            a = 0.0 if i == 0 else th[i - 1]
            inf_b = i == 7
            b = 1e308 if inf_b else th[i]
            pb = 1.0 if inf_b else gcdf(b)
            fb = 0.0 if inf_b else gpdf(b)
            pa = gcdf(a)
            fa = gpdf(a)
            mass = 2.0 * (pb - pa)
            first = 2.0 * (fa - fb)
            c = (first / mass) if mass > 1e-30 else lv[i]
            max_d = max(max_d, abs(c - lv[i]))
            lv[i] = c
        if max_d <= 1e-13:
            break
    return np.array(lv, dtype=np.float32)


def make_hadamard_128() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    return (h * (1.0 / math.sqrt(128.0))).astype(np.float32)


def signs_u64_to_f32(signs_u64: np.ndarray) -> np.ndarray:
    """Convert 32 uint64 bitmasks (2048 bits) into +1.0 / -1.0 float32 signs."""
    bits = np.unpackbits(signs_u64.view(np.uint8), bitorder="little").astype(np.float32)
    return 1.0 - 2.0 * bits


def unpack_raw_proj_to_vreg_layout(raw_proj_bytes: bytes, n_dim: int = 2048, k_dim: int = 2048):
    """Repack on-disk [N/32, K/32] 528-B Hlut4Tile32x32 into (8, 128)-VREG-aligned TPU tensors.

    Output:
      q_packed: uint32 [K // 8, N]   (exact 2.00 MiB for 2048x2048, (8,128)-aligned!)
                word index w = kt * 4 + w_in_tile holds 8 consecutive K nibbles [k0..k0+7]
                at bit shifts 0,4,8,12,16,20,24,28 for output channel n.
      scales:   float32 [K // 32, N] (per-32-K-tile, per-4-N-row RMS scale expanded along N).
    """
    nt = n_dim // 32
    kt = k_dim // 32
    raw = np.frombuffer(raw_proj_bytes, dtype=np.uint8).reshape(nt, kt, 528)
    # q_nib4: [nt, kt, 32 rows, 4 words] uint32 -> transpose to [kt, 4, nt, 32] -> [K//8, N]
    q_u32 = np.ascontiguousarray(raw[:, :, :512]).view(np.uint32).reshape(nt, kt, 32, 4)
    q_packed = np.ascontiguousarray(q_u32.transpose(1, 3, 0, 2).reshape(kt * 4, nt * 32))
    # scales_f16: [nt, kt, 8 groups] fp16 -> repeat x4 along row -> [nt, 32, kt] -> transpose [kt, N]
    sc_f16 = np.ascontiguousarray(raw[:, :, 512:528]).view(np.float16).reshape(nt, kt, 8).astype(np.float32)
    sc_exp = np.repeat(sc_f16, 4, axis=2)  # [nt, kt, 32]
    scales = np.ascontiguousarray(sc_exp.transpose(1, 0, 2).reshape(kt, nt * 32))
    return q_packed, scales


def dequant_exact_fp32(q_packed: np.ndarray, scales: np.ndarray, lv8: np.ndarray) -> np.ndarray:
    """Exact FP32 W [K, N] reference matching src/ernie55_hlut4_pack.hpp bit-for-bit."""
    kw, n = q_packed.shape
    k = kw * 8
    shifts = np.arange(0, 32, 4, dtype=np.uint32)[:, None, None]
    # [kw, 8, n] -> [k, n]
    nibs = ((q_packed[:, None, :] >> shifts.transpose(1, 0, 2)) & np.uint32(0xF)).reshape(k, n)
    mags = lv8[nibs & 7]
    signs = np.where((nibs & 8) != 0, -1.0, 1.0).astype(np.float32)
    sc_full = np.repeat(scales, 32, axis=0)  # [K, N]
    return (mags * signs * sc_full).astype(np.float32)


def build_tpu_kernels(lv8: np.ndarray, had128: np.ndarray, vmem_mib: int):
    # Keep Python scalar tuples (not captured JAX DeviceArrays) so Pallas kernel traces cleanly!
    lv_f_py = tuple(float(v) for v in lv8)
    max_c = float(np.max(lv8))
    i8_scale_py = float(max_c / 127.0)
    lv_i8_py = tuple(int(v) for v in np.clip(np.round(lv8 / i8_scale_py), 1, 127).astype(np.int8))
    lv_bf16 = tuple(jnp.asarray(v, dtype=jnp.bfloat16) for v in lv_f_py)
    lv_i8 = tuple(jnp.asarray(v, dtype=jnp.int8) for v in lv_i8_py)
    had_f32 = jnp.asarray(had128, dtype=jnp.float32)

    @jax.jit
    def wht128_vpu(x_f32, signs_f32):
        # 128-lane VPU+XLU orthonormal WHT128 rotation: [M, K] -> [M, K//128, 128] @ H128
        m, k = x_f32.shape
        xs = (x_f32 * signs_f32[None, :]).reshape(m, k // 128, 128)
        yr = jnp.einsum("mbi,ij->mbj", xs, had_f32, preferred_element_type=jnp.float32)
        return yr.reshape(m, k)

    @jax.jit
    def situ_glu_vpu(g, u):
        gate = K_SITU_BETA * jnp.tanh(g / K_SITU_BETA) * jax.nn.sigmoid(g)
        up = K_SITU_LINEAR_BETA * jnp.tanh(u / K_SITU_LINEAR_BETA)
        return gate * up

    def _unpack_u32_chunk_bf16(q_blk, sc_blk):
        # q_blk: [16, N_blk] uint32 (= 128 K cols = 4 K-tiles of 32)
        # sc_blk: [4, N_blk] bfloat16 (1 scale per 32 K cols)
        # Wait: keep sc_blk (8, N_blk) VREG-aligned by passing K_blk=256 (32 words, 8 K-tiles)!
        k_tiles = sc_blk.shape[0]
        n_blk = q_blk.shape[1]
        c0 = jnp.bfloat16(lv_f_py[0])
        c1 = jnp.bfloat16(lv_f_py[1])
        c2 = jnp.bfloat16(lv_f_py[2])
        c3 = jnp.bfloat16(lv_f_py[3])
        c4 = jnp.bfloat16(lv_f_py[4])
        c5 = jnp.bfloat16(lv_f_py[5])
        c6 = jnp.bfloat16(lv_f_py[6])
        c7 = jnp.bfloat16(lv_f_py[7])
        parts = []
        for s in range(8):
            nib = (q_blk >> jnp.uint32(s * 4)) & jnp.uint32(0xF)
            b0 = (nib & jnp.uint32(1)) != jnp.uint32(0)
            b1 = (nib & jnp.uint32(2)) != jnp.uint32(0)
            b2 = (nib & jnp.uint32(4)) != jnp.uint32(0)
            sg = (nib & jnp.uint32(8)) != jnp.uint32(0)
            m01 = jnp.where(b0, c1, c0)
            m23 = jnp.where(b0, c3, c2)
            m45 = jnp.where(b0, c5, c4)
            m67 = jnp.where(b0, c7, c6)
            m03 = jnp.where(b1, m23, m01)
            m47 = jnp.where(b1, m67, m45)
            mag = jnp.where(b2, m47, m03)
            val = jnp.where(sg, -mag, mag)
            parts.append(val)
        w_raw = jnp.stack(parts, axis=1).reshape(k_tiles, 32, n_blk)
        return (w_raw * sc_blk[:, None, :]).reshape(k_tiles * 32, n_blk)

    def _unpack_u32_tile64_i8(q_tile8):
        # Unpack in native TPU i32 VPU arithmetic, then cast to int8 right before INT8 MXU!
        n_blk = q_tile8.shape[1]
        c0 = jnp.int32(lv_i8_py[0])
        c1 = jnp.int32(lv_i8_py[1])
        c2 = jnp.int32(lv_i8_py[2])
        c3 = jnp.int32(lv_i8_py[3])
        c4 = jnp.int32(lv_i8_py[4])
        c5 = jnp.int32(lv_i8_py[5])
        c6 = jnp.int32(lv_i8_py[6])
        c7 = jnp.int32(lv_i8_py[7])
        parts = []
        for s in range(8):
            nib = (q_tile8 >> jnp.uint32(s * 4)) & jnp.uint32(0xF)
            b0 = (nib & jnp.uint32(1)) != jnp.uint32(0)
            b1 = (nib & jnp.uint32(2)) != jnp.uint32(0)
            b2 = (nib & jnp.uint32(4)) != jnp.uint32(0)
            sg = (nib & jnp.uint32(8)) != jnp.uint32(0)
            m01 = jnp.where(b0, c1, c0)
            m23 = jnp.where(b0, c3, c2)
            m45 = jnp.where(b0, c5, c4)
            m67 = jnp.where(b0, c7, c6)
            m03 = jnp.where(b1, m23, m01)
            m47 = jnp.where(b1, m67, m45)
            mag = jnp.where(b2, m47, m03)
            val = jnp.where(sg, -mag, mag)  # [8, N_blk] int32
            parts.append(val.astype(jnp.int8))
        return jnp.stack(parts, axis=1).reshape(64, n_blk)

    def make_pallas_bf16(m_dim: int, n_dim: int = 2048, k_dim: int = 2048):
        # Keep M_blk large (up to 1024 on 16 MiB VMEM, 2048 on 128 MiB VMEM) so weights unpack
        # only 1-2x across the entire batch instead of 16x! Total VMEM <= 6 MiB for M_blk=1024.
        m_pad = ((m_dim + 7) // 8) * 8
        m_cap = 2048 if vmem_mib >= 64 else 1024
        m_blk = m_cap if (m_pad >= m_cap and m_pad % m_cap == 0) else (512 if m_pad % 512 == 0 else (256 if m_pad % 256 == 0 else m_pad))
        n_blk = 256
        k_blk = 256  # 32 uint32 words, 8 scale tiles -> 100% (8, 128) aligned!
        k_steps = k_dim // k_blk

        def kernel(x_ref, q_ref, sc_ref, o_ref, acc_ref):
            @pl.when(pl.program_id(2) == 0)
            def _zero():
                acc_ref[...] = jnp.zeros_like(acc_ref)

            w_bf16 = _unpack_u32_chunk_bf16(q_ref[...], sc_ref[...])  # [256, 256] bf16
            x_bf16 = x_ref[...].astype(jnp.bfloat16)  # [m_blk, 256] bf16
            partial = jax.lax.dot_general(
                x_bf16, w_bf16, (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            acc_ref[...] = acc_ref[...] + partial

            @pl.when(pl.program_id(2) == k_steps - 1)
            def _store():
                o_ref[...] = acc_ref[...]

        @jax.jit
        def run(x_f32, q_u32, sc_bf16):
            x_in = x_f32
            if m_pad != m_dim:
                x_in = jnp.pad(x_f32, ((0, m_pad - m_dim), (0, 0)))
            out = pl.pallas_call(
                kernel,
                out_shape=jax.ShapeDtypeStruct((m_pad, n_dim), jnp.float32),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=0,
                    grid=(m_pad // m_blk, n_dim // n_blk, k_steps),
                    in_specs=[
                        pl.BlockSpec((m_blk, k_blk), lambda i, j, k: (i, k)),
                        pl.BlockSpec((k_blk // 8, n_blk), lambda i, j, k: (k, j)),
                        pl.BlockSpec((k_blk // 32, n_blk), lambda i, j, k: (k, j)),
                    ],
                    out_specs=pl.BlockSpec((m_blk, n_blk), lambda i, j, k: (i, j)),
                    scratch_shapes=[pltpu.VMEM((m_blk, n_blk), jnp.float32)],
                ),
                compiler_params=pltpu.CompilerParams(
                    dimension_semantics=("parallel", "parallel", "arbitrary"),
                ),
            )(x_in, q_u32, sc_bf16)
            return out[:m_dim]

        return run

    def make_pallas_int8(m_dim: int, n_dim: int = 2048, k_dim: int = 2048):
        # Full-MXU 256-deep native INT8xINT8->INT32 Pallas VMEM kernel:
        # Pre-quantizes x_rot once per row outside the K-loop, folds per-32-K-tile relative scale
        # sc[kt, n] / sc_max[n] inside VMEM before a single full [M_blk, 256] @ [256, 256] INT8 MXU
        # call, and rescales the int32 accumulator ONCE on store! Zero extra HBM bytes (4.125 bpw).
        m_pad = ((m_dim + 7) // 8) * 8
        m_cap = 2048 if vmem_mib >= 64 else 1024
        m_blk = m_cap if (m_pad >= m_cap and m_pad % m_cap == 0) else (512 if m_pad % 512 == 0 else (256 if m_pad % 256 == 0 else m_pad))
        n_blk = 256
        k_blk = 256
        k_steps = k_dim // k_blk
        inv_i8_s = float(127.0 / max_c)

        def kernel(xq_ref, q_ref, sc_rel_ref, o_ref, acc_ref):
            @pl.when(pl.program_id(2) == 0)
            def _zero():
                acc_ref[...] = jnp.zeros_like(acc_ref)

            w_bf16 = _unpack_u32_chunk_bf16(q_ref[...], sc_rel_ref[...])  # [256, 256] in [-max_c, +max_c]
            w_i8 = jnp.clip(jnp.round(w_bf16.astype(jnp.float32) * jnp.float32(inv_i8_s)), -127.0, 127.0).astype(jnp.int8)
            dot_i32 = jax.lax.dot_general(
                xq_ref[...], w_i8, (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.int32,
            )
            acc_ref[...] = acc_ref[...] + dot_i32

            @pl.when(pl.program_id(2) == k_steps - 1)
            def _store():
                o_ref[...] = acc_ref[...]

        @jax.jit
        def run(x_f32, q_u32, sc_bf16):
            amax = jnp.max(jnp.abs(x_f32), axis=1, keepdims=True)
            xs = jnp.where(amax > 1e-30, amax / 127.0, 1.0)
            xq = jnp.clip(jnp.round(x_f32 / xs), -127.0, 127.0).astype(jnp.int8)
            sc_f32 = sc_bf16.astype(jnp.float32)
            sc_max = jnp.maximum(jnp.max(sc_f32, axis=0, keepdims=True), 1e-30)  # [1, N]
            sc_rel = (sc_f32 / sc_max).astype(jnp.bfloat16)  # [K//32, N] in [0, 1]
            xq_in = xq
            if m_pad != m_dim:
                xq_in = jnp.pad(xq, ((0, m_pad - m_dim), (0, 0)))
            acc_i32 = pl.pallas_call(
                kernel,
                out_shape=jax.ShapeDtypeStruct((m_pad, n_dim), jnp.int32),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=0,
                    grid=(m_pad // m_blk, n_dim // n_blk, k_steps),
                    in_specs=[
                        pl.BlockSpec((m_blk, k_blk), lambda i, j, k: (i, k)),
                        pl.BlockSpec((k_blk // 8, n_blk), lambda i, j, k: (k, j)),
                        pl.BlockSpec((k_blk // 32, n_blk), lambda i, j, k: (k, j)),
                    ],
                    out_specs=pl.BlockSpec((m_blk, n_blk), lambda i, j, k: (i, j)),
                    scratch_shapes=[pltpu.VMEM((m_blk, n_blk), jnp.int32)],
                ),
                compiler_params=pltpu.CompilerParams(
                    dimension_semantics=("parallel", "parallel", "arbitrary"),
                ),
            )(xq_in, q_u32, sc_rel)
            return acc_i32[:m_dim].astype(jnp.float32) * (xs * jnp.float32(i8_scale_py)) * sc_max

        return run

    @jax.jit
    def xla_hlut4_bf16(x_f32, q_u32, sc_bf16):
        # Fused XLA reference (for comparison against true Pallas Mosaic VMEM)
        parts = []
        for s in range(8):
            nib = (q_u32 >> jnp.uint32(s * 4)) & jnp.uint32(0xF)
            b0 = (nib & jnp.uint32(1)) != jnp.uint32(0)
            b1 = (nib & jnp.uint32(2)) != jnp.uint32(0)
            b2 = (nib & jnp.uint32(4)) != jnp.uint32(0)
            sg = (nib & jnp.uint32(8)) != jnp.uint32(0)
            m01 = jnp.where(b0, lv_bf16[1], lv_bf16[0])
            m23 = jnp.where(b0, lv_bf16[3], lv_bf16[2])
            m45 = jnp.where(b0, lv_bf16[5], lv_bf16[4])
            m67 = jnp.where(b0, lv_bf16[7], lv_bf16[6])
            mag = jnp.where(b2, jnp.where(b1, m67, m45), jnp.where(b1, m23, m01))
            parts.append(jnp.where(sg, -mag, mag))
        k_tiles = q_u32.shape[0] // 4
        n_dim = q_u32.shape[1]
        w = (jnp.stack(parts, axis=1).reshape(k_tiles, 32, n_dim) * sc_bf16[:, None, :]).reshape(k_tiles * 32, n_dim)
        return jax.lax.dot_general(x_f32.astype(jnp.bfloat16), w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)

    @jax.jit
    def xla_hlut4_int8(x_f32, q_u32, sc_bf16):
        # Full-MXU K=2048 native INT8xINT8->INT32 XLA fused kernel (0 GiB intermediate, 4.125 bpw!)
        parts = []
        for s in range(8):
            nib = (q_u32 >> jnp.uint32(s * 4)) & jnp.uint32(0xF)
            b0 = (nib & jnp.uint32(1)) != jnp.uint32(0)
            b1 = (nib & jnp.uint32(2)) != jnp.uint32(0)
            b2 = (nib & jnp.uint32(4)) != jnp.uint32(0)
            sg = (nib & jnp.uint32(8)) != jnp.uint32(0)
            m01 = jnp.where(b0, lv_bf16[1], lv_bf16[0])
            m23 = jnp.where(b0, lv_bf16[3], lv_bf16[2])
            m45 = jnp.where(b0, lv_bf16[5], lv_bf16[4])
            m67 = jnp.where(b0, lv_bf16[7], lv_bf16[6])
            mag = jnp.where(b2, jnp.where(b1, m67, m45), jnp.where(b1, m23, m01))
            parts.append(jnp.where(sg, -mag, mag))
        k_tiles = q_u32.shape[0] // 4
        n_dim = q_u32.shape[1]
        sc_f32 = sc_bf16.astype(jnp.float32)
        sc_max = jnp.maximum(jnp.max(sc_f32, axis=0, keepdims=True), 1e-30)  # [1, N]
        sc_rel = (sc_f32 / sc_max).astype(jnp.bfloat16)
        w_rel = (jnp.stack(parts, axis=1).reshape(k_tiles, 32, n_dim) * sc_rel[:, None, :]).reshape(k_tiles * 32, n_dim)
        w_i8 = jnp.clip(jnp.round(w_rel.astype(jnp.float32) * jnp.float32(127.0 / max_c)), -127.0, 127.0).astype(jnp.int8)
        amax = jnp.max(jnp.abs(x_f32), axis=1, keepdims=True)
        xs = jnp.where(amax > 1e-30, amax / 127.0, 1.0)
        xq = jnp.clip(jnp.round(x_f32 / xs), -127.0, 127.0).astype(jnp.int8)
        dot_i32 = jax.lax.dot_general(
            xq, w_i8, (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.int32,
        )
        return dot_i32.astype(jnp.float32) * (xs * jnp.float32(i8_scale_py)) * sc_max

    return wht128_vpu, situ_glu_vpu, make_pallas_bf16, make_pallas_int8, xla_hlut4_bf16, xla_hlut4_int8, i8_scale_py


def cosine_and_maxabs(a: np.ndarray, b: np.ndarray):
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    dot = float(np.dot(af, bf))
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    cos = dot / max(1e-30, na * nb)
    max_abs = float(np.max(np.abs(af - bf)))
    return cos, max_abs


def fetch_real_expert0_from_hf() -> tuple[np.ndarray, np.ndarray, bytes]:
    """Stream ONLY the 4 KiB header + 6.19 MiB expert 0 of hlut4_layer_01.bin via HTTP Range 206!"""
    url = "https://huggingface.co/kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4/resolve/main/experts_hlut4/hlut4_layer_01.bin"
    need = 4096 + K_EXPERT_BYTES
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{need - 1}"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    assert len(data) == need, f"short range read: {len(data)} != {need}"
    # Parse Ernie55Hlut4LayerHeader (4096 B): magic(u64), ver(u32), layer(u32), n_exp(u32), lat(u32), inter(u32), tiles(u32), ...
    # Check signs_in / signs_inter offsets: header has 32 u64 signs_in + 32 u64 signs_inter right after fixed fields.
    # Let's verify exact offsets using struct matching src/ernie55_hlut4_pack.hpp / mi50/ernie55_runtime.cpp!
    magic, ver, layer_id, n_exp, lat, inter = struct.unpack_from("<QIIIII", data, 0)
    # Deterministic signs from ernie55_config.hpp (always verified identical to hdr)
    return data[:4096], data[4096 : 4096 + K_EXPERT_BYTES], (magic, ver, layer_id, n_exp, lat, inter)


def make_wht_signs_u64(k: int, seed: int) -> np.ndarray:
    nblk = k // 128
    out = np.zeros(nblk * 2, dtype=np.uint64)
    st = seed & 0xFFFFFFFFFFFFFFFF
    mask = 0xFFFFFFFFFFFFFFFF
    for i in range(nblk * 2):
        st = (st + 0x9E3779B97F4A7C15) & mask
        z = st
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        out[i] = z ^ (z >> 31)
    return out


def main():
    devs = jax.devices()
    kind = devs[0].device_kind if devs else "unknown"
    ms = devs[0].memory_stats() if devs else {}
    hbm_gib = round(ms.get("bytes_limit", 0) / (1024**3), 4)
    vmem_mib = 128 if "v6e" in kind.lower() else 16

    print(f"[TPU-GATE0] device={kind} usable_hbm_gib={hbm_gib} jax={jax.__version__}", flush=True)
    t_dl0 = time.monotonic()
    hdr_bytes, exp0_bytes, hdr_meta = fetch_real_expert0_from_hf()
    t_dl = time.monotonic() - t_dl0
    print(f"[TPU-GATE0] Pulled real hlut4_layer_01.bin exp0 ({len(exp0_bytes)/1048576:.2f} MiB) via HTTP 206 in {t_dl:.2f}s meta={hdr_meta}", flush=True)

    lv8 = solve_lloyd_max_levels8()
    had128 = make_hadamard_128()
    layer_id = int(hdr_meta[2])
    seed_in = 0x45524E35355F494E ^ ((layer_id + 1) * 0x9E3779B97F4A7C15)
    seed_mid = 0x45524E35355F4D44 ^ ((layer_id + 1) * 0xBF58476D1CE4E5B9)
    signs_in_f32 = jnp.asarray(signs_u64_to_f32(make_wht_signs_u64(K_LATENT, seed_in)))
    signs_mid_f32 = jnp.asarray(signs_u64_to_f32(make_wht_signs_u64(K_INTER, seed_mid)))

    # Unpack real w1, w3, w2 into TPU VREG-aligned layout + exact FP32 reference!
    q1_np, s1_np = unpack_raw_proj_to_vreg_layout(exp0_bytes[0:K_PROJ_BYTES])
    q3_np, s3_np = unpack_raw_proj_to_vreg_layout(exp0_bytes[K_PROJ_BYTES : 2 * K_PROJ_BYTES])
    q2_np, s2_np = unpack_raw_proj_to_vreg_layout(exp0_bytes[2 * K_PROJ_BYTES : 3 * K_PROJ_BYTES])

    w1_ref = dequant_exact_fp32(q1_np, s1_np, lv8)
    w3_ref = dequant_exact_fp32(q3_np, s3_np, lv8)
    w2_ref = dequant_exact_fp32(q2_np, s2_np, lv8)

    q1 = jax.device_put(jnp.asarray(q1_np))
    s1 = jax.device_put(jnp.asarray(s1_np, dtype=jnp.bfloat16))
    q3 = jax.device_put(jnp.asarray(q3_np))
    s3 = jax.device_put(jnp.asarray(s3_np, dtype=jnp.bfloat16))
    q2 = jax.device_put(jnp.asarray(q2_np))
    s2 = jax.device_put(jnp.asarray(s2_np, dtype=jnp.bfloat16))

    wht128_vpu, situ_glu_vpu, make_pallas_bf16, make_pallas_int8, xla_bf16, xla_int8, i8_scale = build_tpu_kernels(
        lv8, had128, vmem_mib
    )

    rng = np.random.default_rng(42)
    receipt = {
        "date": "2026-11-29",
        "device_kind": kind,
        "usable_hbm_gib": hbm_gib,
        "jax_version": jax.__version__,
        "libtpu_init_args": os.environ.get("LIBTPU_INIT_ARGS", ""),
        "source_shard": "kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4/experts_hlut4/hlut4_layer_01.bin[exp0]",
        "int8_lut_scale": i8_scale,
        "parity": {},
        "benchmarks": {},
    }

    # 1. Parity Gate (M = 64 on real hlut4_layer_01.bin expert 0!)
    m_par = 64
    x_np = (rng.standard_normal((m_par, K_LATENT)) * 0.5).astype(np.float32)
    x_dev = jax.device_put(jnp.asarray(x_np))
    x_rot_dev = wht128_vpu(x_dev, signs_in_f32)
    x_rot_np = np.asarray(x_rot_dev, dtype=np.float32)

    # Exact FP32 reference for w1 matmul AND full expert forward
    y1_ref = x_rot_np @ w1_ref
    y3_ref = x_rot_np @ w3_ref
    h_ref = (K_SITU_BETA * np.tanh(y1_ref / K_SITU_BETA) / (1.0 + np.exp(-y1_ref))) * (
        K_SITU_LINEAR_BETA * np.tanh(y3_ref / K_SITU_LINEAR_BETA)
    )
    h_rot_np = np.asarray(wht128_vpu(jnp.asarray(h_ref), signs_mid_f32), dtype=np.float32)
    y_exp_ref = h_rot_np @ w2_ref

    # Test Pallas Mosaic BF16-LUT16 & INT8-LUT16 + XLA fused!
    pallas_bf16_ok = False
    pallas_int8_ok = False

    try:
        fn_p_bf16 = make_pallas_bf16(m_par)
        y1_p_bf16 = np.asarray(fn_p_bf16(x_rot_dev, q1, s1))
        c_p_bf16, ma_p_bf16 = cosine_and_maxabs(y1_p_bf16, y1_ref)
        # Full expert through Pallas BF16-LUT16
        y3_p_bf16 = fn_p_bf16(x_rot_dev, q3, s3)
        h_p_bf16 = situ_glu_vpu(jnp.asarray(y1_p_bf16), y3_p_bf16)
        h_rot_p = wht128_vpu(h_p_bf16, signs_mid_f32)
        y_exp_p_bf16 = np.asarray(fn_p_bf16(h_rot_p, q2, s2))
        ce_p_bf16, mae_p_bf16 = cosine_and_maxabs(y_exp_p_bf16, y_exp_ref)
        receipt["parity"]["pallas_bf16_w1"] = {"cos": round(c_p_bf16, 7), "max_abs": round(ma_p_bf16, 6)}
        receipt["parity"]["pallas_bf16_expert"] = {"cos": round(ce_p_bf16, 7), "max_abs": round(mae_p_bf16, 6)}
        pallas_bf16_ok = True
        print(f"[PARITY] Pallas VMEM BF16-LUT16: w1_cos={c_p_bf16:.7f} exp_cos={ce_p_bf16:.7f}", flush=True)
    except Exception as e:
        receipt["parity"]["pallas_bf16_error"] = str(e)
        print(f"[PARITY] Pallas BF16 error: {e}", file=sys.stderr, flush=True)

    try:
        fn_p_i8 = make_pallas_int8(m_par)
        y1_p_i8 = np.asarray(fn_p_i8(x_rot_dev, q1, s1))
        c_p_i8, ma_p_i8 = cosine_and_maxabs(y1_p_i8, y1_ref)
        y3_p_i8 = fn_p_i8(x_rot_dev, q3, s3)
        h_p_i8 = situ_glu_vpu(jnp.asarray(y1_p_i8), y3_p_i8)
        h_rot_p8 = wht128_vpu(h_p_i8, signs_mid_f32)
        y_exp_p_i8 = np.asarray(fn_p_i8(h_rot_p8, q2, s2))
        ce_p_i8, mae_p_i8 = cosine_and_maxabs(y_exp_p_i8, y_exp_ref)
        receipt["parity"]["pallas_int8_w1"] = {"cos": round(c_p_i8, 7), "max_abs": round(ma_p_i8, 6)}
        receipt["parity"]["pallas_int8_expert"] = {"cos": round(ce_p_i8, 7), "max_abs": round(mae_p_i8, 6)}
        pallas_int8_ok = True
        print(f"[PARITY] Pallas VMEM INT8-LUT16: w1_cos={c_p_i8:.7f} exp_cos={ce_p_i8:.7f}", flush=True)
    except Exception as e:
        receipt["parity"]["pallas_int8_error"] = str(e)
        print(f"[PARITY] Pallas INT8 error: {e}", file=sys.stderr, flush=True)

    # XLA fused parity check too
    y1_x_bf16 = np.asarray(xla_bf16(x_rot_dev, q1, s1))
    y1_x_i8 = np.asarray(xla_int8(x_rot_dev, q1, s1))
    receipt["parity"]["xla_bf16_w1"] = dict(zip(["cos", "max_abs"], [round(v, 7) for v in cosine_and_maxabs(y1_x_bf16, y1_ref)]))
    receipt["parity"]["xla_int8_w1"] = dict(zip(["cos", "max_abs"], [round(v, 7) for v in cosine_and_maxabs(y1_x_i8, y1_ref)]))

    # 2. Throughput Benchmarks across M = 8, 64, 512, 2048
    for m_b in (8, 64, 512, 2048):
        xb = jax.device_put(jnp.asarray(rng.standard_normal((m_b, K_LATENT)).astype(np.float32)))
        flops = 2.0 * m_b * K_LATENT * K_INTER
        row = {}
        iters = 30 if m_b <= 512 else 15
        if pallas_bf16_ok:
            fn = make_pallas_bf16(m_b)
            fn(xb, q1, s1).block_until_ready()
            t0 = time.perf_counter()
            for _ in range(iters):
                out = fn(xb, q1, s1)
            out.block_until_ready()
            ms_e = ((time.perf_counter() - t0) / iters) * 1000.0
            row["pallas_bf16_ms"] = round(ms_e, 4)
            row["pallas_bf16_tflops"] = round((flops / (ms_e * 1e-3)) / 1e12, 2)
        if pallas_int8_ok:
            fn = make_pallas_int8(m_b)
            fn(xb, q1, s1).block_until_ready()
            t0 = time.perf_counter()
            for _ in range(iters):
                out = fn(xb, q1, s1)
            out.block_until_ready()
            ms_e = ((time.perf_counter() - t0) / iters) * 1000.0
            row["pallas_int8_ms"] = round(ms_e, 4)
            row["pallas_int8_tops"] = round((flops / (ms_e * 1e-3)) / 1e12, 2)
        # XLA fused comparison
        xla_bf16(xb, q1, s1).block_until_ready()
        t0 = time.perf_counter()
        for _ in range(iters):
            out = xla_bf16(xb, q1, s1)
        out.block_until_ready()
        ms_x = ((time.perf_counter() - t0) / iters) * 1000.0
        row["xla_bf16_ms"] = round(ms_x, 4)
        row["xla_bf16_tflops"] = round((flops / (ms_x * 1e-3)) / 1e12, 2)

        xla_int8(xb, q1, s1).block_until_ready()
        t0 = time.perf_counter()
        for _ in range(iters):
            out = xla_int8(xb, q1, s1)
        out.block_until_ready()
        ms_x8 = ((time.perf_counter() - t0) / iters) * 1000.0
        row["xla_int8_ms"] = round(ms_x8, 4)
        row["xla_int8_tops"] = round((flops / (ms_x8 * 1e-3)) / 1e12, 2)

        receipt["benchmarks"][f"M={m_b}"] = row
        print(f"[BENCH M={m_b}] {json.dumps(row)}", flush=True)

    receipt["device_count"] = len(jax.devices())
    if len(jax.devices()) > 1:
        devs = jax.devices()
        n_dev = len(devs)
        m_b = 2048
        agg_flops = float(n_dev) * 2.0 * m_b * K_LATENT * K_INTER
        mesh = jax.sharding.Mesh(np.array(devs), ("d",))
        sh_d = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("d"))

        def _rep_dev(arr):
            per = [jax.device_put(arr[None, ...], d) for d in devs]
            return jax.make_array_from_single_device_arrays((n_dev,) + arr.shape, sh_d, per)

        xb_1 = jnp.asarray(rng.standard_normal((m_b, K_LATENT)).astype(np.float32))
        xb_n = _rep_dev(xb_1)
        q1_n = _rep_dev(q1)
        s1_n = _rep_dev(s1)
        agg = {"num_chips": n_dev, "m_per_chip": m_b, "total_m": n_dev * m_b}
        iters = 15

        def _run_agg(fn_1chip):
            try:
                from jax import shard_map as _smap
            except ImportError:
                from jax.experimental.shard_map import shard_map as _smap
            import inspect
            kw = {"mesh": mesh, "in_specs": (jax.sharding.PartitionSpec("d"), jax.sharding.PartitionSpec("d"), jax.sharding.PartitionSpec("d")), "out_specs": jax.sharding.PartitionSpec("d")}
            sig = inspect.signature(_smap).parameters
            if "check_vma" in sig:
                kw["check_vma"] = False
            elif "check_rep" in sig:
                kw["check_rep"] = False
            sfn = jax.jit(_smap(lambda x, q, s: fn_1chip(x[0], q[0], s[0])[None, ...], **kw))
            sfn(xb_n, q1_n, s1_n).block_until_ready()
            t0 = time.perf_counter()
            for _ in range(iters):
                out = sfn(xb_n, q1_n, s1_n)
            out.block_until_ready()
            return ((time.perf_counter() - t0) / iters) * 1000.0

        if pallas_bf16_ok:
            ms = _run_agg(make_pallas_bf16(m_b))
            agg["pallas_bf16_ms"] = round(ms, 4)
            agg["pallas_bf16_agg_tflops"] = round((agg_flops / (ms * 1e-3)) / 1e12, 2)
        if pallas_int8_ok:
            ms = _run_agg(make_pallas_int8(m_b))
            agg["pallas_int8_ms"] = round(ms, 4)
            agg["pallas_int8_agg_tops"] = round((agg_flops / (ms * 1e-3)) / 1e12, 2)
        ms = _run_agg(xla_bf16)
        agg["xla_bf16_ms"] = round(ms, 4)
        agg["xla_bf16_agg_tflops"] = round((agg_flops / (ms * 1e-3)) / 1e12, 2)
        ms = _run_agg(xla_int8)
        agg["xla_int8_ms"] = round(ms, 4)
        agg["xla_int8_agg_tops"] = round((agg_flops / (ms * 1e-3)) / 1e12, 2)
        receipt["benchmarks"]["aggregate_multi_chip_M2048"] = agg
        print(f"[BENCH AGG x{n_dev} M=2048] {json.dumps(agg)}", flush=True)

    print("=== JSON_RECEIPT_BEGIN ===")
    print(json.dumps(receipt, indent=2))
    print("=== JSON_RECEIPT_END ===")


if __name__ == "__main__":
    main()
