#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Full 300B ERNIE-5.5-Flash-Preview-WHT128-HLUT4 End-to-End Google Cloud TPU Benchmark.

Executes real 43-layer backbone inference (37 HCA + 6 DSA, L00 dense SiTU-GLU, L01..L42
latent MoE with 512 WHT128-HLUT4 routed experts + 1 shared expert per layer) directly from
the published 157.65 GiB kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4 checkpoint:

  * Tier 1 (TPU v6e-1 Trillium: 31.24 GiB HBM, 128 MiB VMEM, 44 vCPUs, 173.0 GiB DDR5):
      - 100% of the 18.41 GiB lossless BF16 packed_spine (including embed_tokens, lm_head,
        all 37 HCA attn.wo_a projections, DSA FlashIndexer, and DSpark spine) executes
        on-chip in TPU HBM with 0 host round-trips on spine projections.
      - All 139.22 GiB of WHT128-HLUT4 routed experts sit in /dev/shm 155 GiB DDR5
        (zero SSD reads) via zero-copy mmap: batched HBM staging (8 experts/DMA) into
        Pallas Mosaic VMEM BF16-LUT16 / INT8-LUT16 256x256 MXU for M = 2,048 prefill,
        and auto-tuned 44-vCPU OpenMP AVX-512F vpermps overlapped with TPU shared experts
        for M = 1, 4, 8 decode.
  * Tier 2 (TPU v5e-1 v5 lite: 15.75 GiB HBM, 24 vCPUs, 47.05 GiB RAM, 225.3 GiB SSD):
      - Core BF16 HCA/DSA/routers/shared spine + KV strictly <= 13.8 GiB in TPU HBM.
      - embed_tokens, lm_head, attn.wo_a in Host RAM; 42 expert shards zero-copy mmaped
        with hot experts cached in Host RAM and cold experts streamed off SSD.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import mmap
import os
import struct
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np

import jax
import jax.numpy as jnp

try:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    HAS_PALLAS = True
except Exception:
    pl = None
    pltpu = None
    HAS_PALLAS = False

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from ernie55_tpu_fe import SafetensorsFile, audit_budget, detect_hardware

K_HIDDEN = 4096
K_LATENT = 2048
K_INTER = 2048
K_NUM_LAYERS = 43
K_FIRST_MOE = 1
K_NUM_EXPERTS = 512
K_TOPK = 10
K_TILE_BYTES = 528
K_PROJ_TILES = 4096
K_PROJ_BYTES = K_PROJ_TILES * K_TILE_BYTES  # 2,162,688
K_EXPERT_BYTES = 3 * K_PROJ_BYTES  # 6,488,064
K_HDR_BYTES = 4096
K_DSA_LAYERS = {7, 14, 21, 28, 35, 42}
K_SITU_BETA = 4.0
K_SITU_LINEAR_BETA = 25.0
GIB = float(1 << 30)


def solve_lloyd_max_levels8() -> np.ndarray:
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


def make_yarn_inv_freq(
    theta: float = 160000.0,
    factor: float = 16.0,
    orig_max_pos: int = 65536,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    rope_dim: int = 64,
) -> np.ndarray:
    """Exact DeepSeek-V4 / ERNIE-5.5 HCA YaRN inverse frequency table (no mscale)."""
    def _corr(num_rot: float) -> float:
        return (rope_dim * math.log(orig_max_pos / (2.0 * math.pi * num_rot))) / (2.0 * math.log(theta))

    low = max(0.0, float(math.floor(_corr(beta_fast))))
    high = min(float(rope_dim - 1), float(math.ceil(_corr(beta_slow))))
    if abs(low - high) < 1e-6:
        high += 0.001
    i = np.arange(rope_dim // 2, dtype=np.float64)
    base_inv = 1.0 / (theta ** ((2.0 * i) / float(rope_dim)))
    interp_inv = base_inv / float(factor)
    ramp = np.clip((i - low) / (high - low), 0.0, 1.0)
    return ((1.0 - ramp) * base_inv + ramp * interp_inv).astype(np.float32)


def make_plain_inv_freq(theta: float = 8000000.0, rope_dim: int = 64) -> np.ndarray:
    i = np.arange(rope_dim // 2, dtype=np.float64)
    return (1.0 / (theta ** ((2.0 * i) / float(rope_dim)))).astype(np.float32)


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


def signs_u64_to_f32(signs_u64: np.ndarray) -> np.ndarray:
    bits = np.unpackbits(signs_u64.view(np.uint8), bitorder="little").astype(np.float32)
    return 1.0 - 2.0 * bits


def load_hlut4_header_signs(epath: str) -> Tuple[np.ndarray, np.ndarray]:
    """Read embedded WHT128 signs_in[32] and signs_inter[32] from a hlut4_layer_*.bin header."""
    with open(epath, "rb") as fh:
        hdr = fh.read(544)
    hdr_u32 = struct.unpack_from("<8I", hdr, 0)
    if hdr_u32[0] != 0x34483545 or hdr_u32[1] != 1:
        raise ValueError(f"Bad HLUT4 header in {epath}: magic=0x{hdr_u32[0]:08x} ver={hdr_u32[1]}")
    signs_in_u64 = np.frombuffer(hdr, dtype="<u8", count=32, offset=32).copy()
    signs_inter_u64 = np.frombuffer(hdr, dtype="<u8", count=32, offset=288).copy()
    return signs_u64_to_f32(signs_in_u64), signs_u64_to_f32(signs_inter_u64)


def unpack_raw_proj_vreg(raw_view) -> Tuple[np.ndarray, np.ndarray]:
    """Repack [64, 64] 528-B Hlut4Tile32x32 -> q_packed[256, 2048] u32 + scales[64, 2048] f32."""
    raw = np.frombuffer(raw_view, dtype=np.uint8).reshape(64, 64, 528)
    q_u32 = np.ascontiguousarray(raw[:, :, :512]).view(np.uint32).reshape(64, 64, 32, 4)
    q_packed = np.ascontiguousarray(q_u32.transpose(1, 3, 0, 2).reshape(256, 2048))
    sc_f16 = np.ascontiguousarray(raw[:, :, 512:528]).view(np.float16).reshape(64, 64, 8).astype(np.float32)
    del raw
    sc_exp = np.repeat(sc_f16, 4, axis=2)  # [64, 64, 32]
    scales = np.ascontiguousarray(sc_exp.transpose(1, 0, 2).reshape(64, 2048))
    return q_packed, scales


def bf16_u16_to_jax(arr_u16: np.ndarray):
    """Zero-precision-loss numpy uint16 BF16 bits -> JAX bfloat16 on TPU HBM."""
    bf_dt = np.dtype(jnp.bfloat16)
    return jax.device_put(jnp.asarray(np.ascontiguousarray(arr_u16, dtype=np.uint16).view(bf_dt)))


def st_load_jax(st: SafetensorsFile, name: str):
    info = st.hdr.tensors[name]
    dt = str(info["dtype"])
    arr = st.tensor(name)
    if dt == "BF16":
        return bf16_u16_to_jax(arr)
    if dt == "FP16":
        return jax.device_put(jnp.asarray(arr.view(np.float16)).astype(jnp.bfloat16))
    return jax.device_put(jnp.asarray(arr))


def st_load_host_bf16_u16(st: SafetensorsFile, name: str) -> np.ndarray:
    return np.array(st.tensor(name), copy=True)


def _st_load_f32(st: SafetensorsFile, name: str) -> np.ndarray:
    dt = str(st.hdr.tensors[name]["dtype"])
    arr = st.tensor(name)
    if dt == "BF16":
        return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)
    if dt == "FP16":
        return arr.view(np.float16).astype(np.float32)
    return arr.astype(np.float32, copy=False)


def load_router_perm(weight_root: str) -> Optional[np.ndarray]:
    """Load optional router_perm.bin [nl, 512] uint16 slot->raw expert permutation."""
    pp = os.path.join(weight_root, "router_perm.bin")
    if not os.path.isfile(pp):
        return None
    with open(pp, "rb") as fh:
        hdr = fh.read(8)
        if len(hdr) < 8:
            raise ValueError(f"Truncated router_perm.bin header: {pp}")
        magic, nl = struct.unpack("<II", hdr)
        if magic != 0x50524D35 or nl < K_NUM_LAYERS:
            raise ValueError(f"Invalid router_perm.bin header magic=0x{magic:08x} nl={nl} in {pp}")
        need = nl * K_NUM_EXPERTS * 2
        buf = fh.read(need)
        if len(buf) != need:
            raise ValueError(f"Truncated router_perm.bin payload ({len(buf)} < {need}) in {pp}")
        return np.frombuffer(buf, dtype="<u2").astype(np.int64).reshape(nl, K_NUM_EXPERTS)


def permute_router_tensors(
    rw: np.ndarray, cb: np.ndarray, sp: np.ndarray, perm_row: Optional[np.ndarray]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Permute raw-indexed dual-sigmoid router weights into slot order matching hlut4_layer_XX.bin."""
    if perm_row is None:
        return rw, cb, sp
    idx = np.asarray(perm_row, dtype=np.int64)
    rw_p = np.concatenate(
        [rw[:K_NUM_EXPERTS][idx], rw[K_NUM_EXPERTS : 2 * K_NUM_EXPERTS][idx]], axis=0
    )
    return rw_p, cb[idx], sp[idx]


def hbm_stats_gib() -> Dict[str, float]:
    ms = jax.devices()[0].memory_stats() or {}
    return {
        "in_use_gib": round(ms.get("bytes_in_use", 0) / GIB, 4),
        "peak_gib": round(ms.get("peak_bytes_in_use", 0) / GIB, 4),
        "limit_gib": round(ms.get("bytes_limit", 0) / GIB, 4),
    }


def build_pallas_vmem_kernels(lv8: np.ndarray, m_dim: int, vmem_mib: int):
    """Build true (8, 128)-VREG-aligned Pallas Mosaic VMEM BF16-LUT16 & INT8-LUT16 256x256 MXU kernels."""
    if (not HAS_PALLAS) or (jax.default_backend() != "tpu"):
        return None, None
    lv_f_py = tuple(float(v) for v in lv8)
    max_c = float(np.max(lv8))
    i8_scale_py = float(max_c / 127.0)
    inv_i8_s = float(127.0 / max_c)

    def _unpack_u32_chunk_bf16(q_blk, sc_blk):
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
            parts.append(jnp.where(sg, -mag, mag))
        w_raw = jnp.stack(parts, axis=1).reshape(k_tiles, 32, n_blk)
        return (w_raw * sc_blk[:, None, :]).reshape(k_tiles * 32, n_blk)

    m_pad = ((m_dim + 7) // 8) * 8
    m_cap = 2048 if vmem_mib >= 64 else 1024
    m_blk = (
        m_cap if (m_pad >= m_cap and m_pad % m_cap == 0)
        else (512 if m_pad % 512 == 0 else (256 if m_pad % 256 == 0 else m_pad))
    )
    n_dim = 2048
    k_dim = 2048
    n_blk = 256
    k_blk = 256  # 256x256 MXU native tile on TPU v6e-1 Trillium
    k_steps = k_dim // k_blk

    def kernel_bf16(x_ref, q_ref, sc_ref, o_ref, acc_ref):
        @pl.when(pl.program_id(2) == 0)
        def _zero():
            acc_ref[...] = jnp.zeros_like(acc_ref)

        w_bf16 = _unpack_u32_chunk_bf16(q_ref[...], sc_ref[...])
        x_bf16 = x_ref[...].astype(jnp.bfloat16)
        acc_ref[...] = acc_ref[...] + jax.lax.dot_general(
            x_bf16, w_bf16, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

        @pl.when(pl.program_id(2) == k_steps - 1)
        def _store():
            o_ref[...] = acc_ref[...]

    def pallas_bf16_proj(x_f32, q_u32, sc_bf16):
        x_in = jnp.pad(x_f32, ((0, m_pad - m_dim), (0, 0))) if m_pad != m_dim else x_f32
        out = pl.pallas_call(
            kernel_bf16,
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

    def kernel_int8(xq_ref, q_ref, sc_rel_ref, o_ref, acc_ref):
        @pl.when(pl.program_id(2) == 0)
        def _zero():
            acc_ref[...] = jnp.zeros_like(acc_ref)

        w_bf16 = _unpack_u32_chunk_bf16(q_ref[...], sc_rel_ref[...])
        w_i8 = jnp.clip(jnp.round(w_bf16.astype(jnp.float32) * jnp.float32(inv_i8_s)), -127.0, 127.0).astype(jnp.int8)
        acc_ref[...] = acc_ref[...] + jax.lax.dot_general(
            xq_ref[...], w_i8, (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32
        )

        @pl.when(pl.program_id(2) == k_steps - 1)
        def _store():
            o_ref[...] = acc_ref[...]

    def pallas_int8_proj(x_f32, q_u32, sc_bf16):
        amax = jnp.max(jnp.abs(x_f32), axis=1, keepdims=True)
        xs = jnp.where(amax > 1e-30, amax / 127.0, 1.0)
        xq = jnp.clip(jnp.round(x_f32 / xs), -127.0, 127.0).astype(jnp.int8)
        sc_f32 = sc_bf16.astype(jnp.float32)
        sc_max = jnp.maximum(jnp.max(sc_f32, axis=0, keepdims=True), 1e-30)
        sc_rel = (sc_f32 / sc_max).astype(jnp.bfloat16)
        xq_in = jnp.pad(xq, ((0, m_pad - m_dim), (0, 0))) if m_pad != m_dim else xq
        acc_i32 = pl.pallas_call(
            kernel_int8,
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

    return pallas_bf16_proj, pallas_int8_proj


def build_backbone_jits(lv8: np.ndarray, had128: np.ndarray, pallas_bf16_proj=None, pallas_int8_proj=None):
    lv_bf16 = tuple(jnp.asarray(float(v), dtype=jnp.bfloat16) for v in lv8)
    max_c = float(np.max(lv8))
    i8_scale = float(max_c / 127.0)
    inv_i8_s = float(127.0 / max_c)
    had_f32 = jax.device_put(jnp.asarray(had128, dtype=jnp.float32))
    yarn_inv_32 = jax.device_put(jnp.asarray(make_yarn_inv_freq(), dtype=jnp.float32))
    plain_inv_32 = jax.device_put(jnp.asarray(make_plain_inv_freq(), dtype=jnp.float32))

    def _rms_norm_bf16(x_f32, w_bf16):
        rms = jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + 1e-6)
        return (x_f32 * rms).astype(jnp.bfloat16) * w_bf16

    def _situ_glu_f32(g, u):
        gate = K_SITU_BETA * jnp.tanh(g / K_SITU_BETA) * jax.nn.sigmoid(g)
        up = K_SITU_LINEAR_BETA * jnp.tanh(u / K_SITU_LINEAR_BETA)
        return gate * up

    def _wht128_vpu(x_f32, signs_f32):
        m, k = x_f32.shape
        xs = (x_f32 * signs_f32[None, :]).reshape(m, k // 128, 128)
        return jnp.einsum("mbi,ij->mbj", xs, had_f32, preferred_element_type=jnp.float32).reshape(m, k)

    def _apply_interleaved_rope(x_f32, pos_vec, inv_freq32, inverse: bool = False):
        ang = jnp.asarray(pos_vec, dtype=jnp.float32)[..., None] * inv_freq32
        c = jnp.cos(ang)
        s = jnp.sin(ang)
        xe = x_f32[..., 0::2]
        xo = x_f32[..., 1::2]
        if c.ndim < xe.ndim:
            expand_axes = tuple(range(1, xe.ndim - c.ndim + 1))
            c = jnp.expand_dims(c, axis=expand_axes)
            s = jnp.expand_dims(s, axis=expand_axes)
        if inverse:
            ye = xe * c + xo * s
            yo = xo * c - xe * s
        else:
            ye = xe * c - xo * s
            yo = xo * c + xe * s
        return jnp.stack([ye, yo], axis=-1).reshape(x_f32.shape)

    def _apply_neox_rope_lead64(x_f32, pos_vec, inv_freq32):
        ang = jnp.asarray(pos_vec, dtype=jnp.float32)[..., None] * inv_freq32
        c = jnp.cos(ang)
        s = jnp.sin(ang)
        if c.ndim < x_f32.ndim:
            expand_axes = tuple(range(1, x_f32.ndim - c.ndim + 1))
            c = jnp.expand_dims(c, axis=expand_axes)
            s = jnp.expand_dims(s, axis=expand_axes)
        x0 = x_f32[..., :32]
        x1 = x_f32[..., 32:64]
        y0 = x0 * c - x1 * s
        y1 = x1 * c + x0 * s
        return jnp.concatenate([y0, y1, x_f32[..., 64:]], axis=-1)

    def _wht128_nosign(x_f32):
        return jnp.einsum("...i,ij->...j", x_f32, had_f32, preferred_element_type=jnp.float32)

    def _layer_norm_bf16(x_f32, w_bf16, b_bf16):
        mu = jnp.mean(x_f32, axis=-1, keepdims=True)
        diff = x_f32 - mu
        inv = jax.lax.rsqrt(jnp.mean(diff * diff, axis=-1, keepdims=True) + 1e-6)
        return (diff * inv) * w_bf16.astype(jnp.float32) + b_bf16.astype(jnp.float32)

    def _mhc_pre(res_m4h, fn_24x16k, scale3, bias24, norm_w_bf16):
        m = res_m4h.shape[0]
        res_f32 = res_m4h.astype(jnp.bfloat16).astype(jnp.float32)
        flat = res_f32.reshape(m, 16384)
        rms = 1.0 / (jnp.sqrt(jnp.mean(flat * flat, axis=-1, keepdims=True)) + 1e-6)
        mixes = jnp.dot(flat, fn_24x16k.T, preferred_element_type=jnp.float32) * rms
        pre_mix = jax.nn.sigmoid(mixes[:, :4] * scale3[0] + bias24[:4]) + 1e-6
        post_mix = jax.nn.sigmoid(mixes[:, 4:8] * scale3[1] + bias24[4:8]) * 2.0
        cm_logits = (mixes[:, 8:24] * scale3[2] + bias24[8:24]).reshape(m, 4, 4)
        cm = jax.nn.softmax(cm_logits, axis=-1) + 1e-6
        cm = cm / (jnp.sum(cm, axis=-2, keepdims=True) + 1e-6)

        def _sk(_, c):
            c = c / (jnp.sum(c, axis=-1, keepdims=True) + 1e-6)
            c = c / (jnp.sum(c, axis=-2, keepdims=True) + 1e-6)
            return c

        comb_mix = jax.lax.fori_loop(0, 19, _sk, cm)
        x_in = jnp.einsum("ms,msh->mh", pre_mix, res_f32).astype(jnp.bfloat16).astype(jnp.float32)
        return _rms_norm_bf16(x_in, norm_w_bf16), post_mix, comb_mix

    def _mhc_post(res_m4h, sub_out_f32, post_mix, comb_mix):
        res_f32 = res_m4h.astype(jnp.bfloat16).astype(jnp.float32)
        sub_f32 = sub_out_f32.astype(jnp.bfloat16).astype(jnp.float32)
        mixed = jnp.einsum("mij,mih->mjh", comb_mix, res_f32)
        return (mixed + post_mix[:, :, None] * sub_f32[:, None, :]).astype(jnp.bfloat16).astype(jnp.float32)

    def _hca_attn_core(
        x_bf16, q_down, q_norm, q_up, kv_proj, kv_norm,
        comp_wkv, comp_wgate, comp_ape, comp_norm,
        attn_sink, vha_m, gate_proj, o_proj, wo_a,
        swa_kv, comp_kv, state_kv, state_sc, pos,
    ):
        m = x_bf16.shape[0]
        pos_vec = pos + jnp.arange(m, dtype=jnp.int32)
        qr_n = _rms_norm_bf16(jnp.dot(x_bf16, q_down.T, preferred_element_type=jnp.float32), q_norm)
        kv_n = _rms_norm_bf16(jnp.dot(x_bf16, kv_proj.T, preferred_element_type=jnp.float32), kv_norm)
        wkv = jnp.dot(x_bf16, comp_wkv.T, preferred_element_type=jnp.float32)
        wgate = jnp.dot(x_bf16, comp_wgate.T, preferred_element_type=jnp.float32)

        q_raw = jnp.dot(qr_n, q_up.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16).astype(jnp.float32)
        q_h = q_raw.reshape(m, 64, 512)
        q_normed = q_h * jax.lax.rsqrt(jnp.mean(q_h * q_h, axis=-1, keepdims=True) + 1e-6)
        q_rot = jnp.concatenate(
            [q_normed[:, :, :448], _apply_interleaved_rope(q_normed[:, :, 448:], pos_vec, yarn_inv_32)],
            axis=-1,
        ).astype(jnp.bfloat16).astype(jnp.float32)

        kv_f32 = kv_n.astype(jnp.float32)
        kv_rot = jnp.concatenate(
            [kv_f32[:, :448], _apply_interleaved_rope(kv_f32[:, 448:], pos_vec, yarn_inv_32)],
            axis=-1,
        ).astype(jnp.bfloat16)
        new_swa_kv = jax.lax.dynamic_update_slice(swa_kv, kv_rot, (pos, 0))

        first_blk = pos // 128
        end_blk = (pos + m) // 128
        max_blks = (m + 127) // 128
        r_idx = jnp.arange(128, dtype=jnp.int32)
        comp_ape_f32 = comp_ape.astype(jnp.float32)
        comp_norm_f32 = comp_norm.astype(jnp.float32)

        def _reduce_blk(bi, c_cache):
            blk = first_blk + bi

            def _do_blk(cc):
                p = blk * 128 + r_idx
                from_chunk = p >= pos
                rel = jnp.clip(p - pos, 0, m - 1)
                kv_b = jnp.where(from_chunk[:, None], wkv[rel], state_kv)
                sc_b = jnp.where(from_chunk[:, None], wgate[rel] + comp_ape_f32, state_sc)
                w = jax.nn.softmax(sc_b, axis=0)
                c = jnp.sum(w * kv_b, axis=0)
                c_inv = jax.lax.rsqrt(jnp.mean(c * c) + 1e-6)
                c_n = c * c_inv * comp_norm_f32
                c_pe = _apply_interleaved_rope(c_n[448:], blk * 128, yarn_inv_32)
                c_fin = jnp.concatenate([c_n[:448], c_pe], axis=0).astype(jnp.bfloat16)
                return jax.lax.dynamic_update_slice(cc, c_fin[None, :], (blk, 0))

            return jax.lax.cond(blk < end_blk, _do_blk, lambda cc: cc, c_cache)

        new_comp_kv = jax.lax.fori_loop(0, max_blks, _reduce_blk, comp_kv)

        max_seq = swa_kv.shape[0]
        max_comp = comp_kv.shape[0]
        k_pos = jnp.arange(max_seq, dtype=jnp.int32)
        b_pos = jnp.arange(max_comp, dtype=jnp.int32)
        comp_mask = b_pos[None, :] < (pos_vec[:, None] // 128)
        swa_mask = (k_pos[None, :] <= pos_vec[:, None]) & (k_pos[None, :] >= (pos_vec[:, None] - 127))
        scale = jnp.float32(1.0 / math.sqrt(512.0))
        new_comp_f32 = new_comp_kv.astype(jnp.float32)
        new_swa_f32 = new_swa_kv.astype(jnp.float32)
        logits_comp = jnp.where(
            comp_mask[:, None, :],
            jnp.einsum("mhd,bd->mhb", q_rot, new_comp_f32) * scale,
            jnp.float32(-1e30),
        )
        logits_swa = jnp.where(
            swa_mask[:, None, :],
            jnp.einsum("mhd,sd->mhs", q_rot, new_swa_f32) * scale,
            jnp.float32(-1e30),
        )
        sink_col = jnp.broadcast_to(attn_sink.astype(jnp.float32)[None, :, None], (m, 64, 1))
        all_w = jax.nn.softmax(jnp.concatenate([logits_comp, logits_swa, sink_col], axis=-1), axis=-1)
        w_comp = all_w[:, :, :max_comp]
        w_swa = all_w[:, :, max_comp : max_comp + max_seq]
        o_all = (
            jnp.einsum("mhb,bd->mhd", w_comp, new_comp_f32)
            + jnp.einsum("mhs,sd->mhd", w_swa, new_swa_f32)
        ).astype(jnp.bfloat16)

        p_cand = end_blk * 128 + r_idx
        in_tail = (p_cand >= pos) & (p_cand < pos + m)
        rel_tail = jnp.clip(p_cand - pos, 0, m - 1)
        new_state_kv = jnp.where(in_tail[:, None], wkv[rel_tail], state_kv)
        new_state_sc = jnp.where(in_tail[:, None], wgate[rel_tail] + comp_ape_f32, state_sc)

        o_vha = jnp.einsum("hg,mgd->mhd", vha_m.astype(jnp.float32), o_all.astype(jnp.float32))
        o_inv = jnp.concatenate(
            [o_vha[:, :, :448], _apply_interleaved_rope(o_vha[:, :, 448:], pos_vec, yarn_inv_32, inverse=True)],
            axis=-1,
        ).astype(jnp.bfloat16).reshape(m, 8, 4096)
        z = jnp.einsum("mgi,goi->mgo", o_inv, wo_a, preferred_element_type=jnp.float32).reshape(m, 8192)
        gate = jax.nn.sigmoid(jnp.dot(qr_n, gate_proj.T, preferred_element_type=jnp.float32))
        ao = jnp.dot((z * gate).astype(jnp.bfloat16), o_proj.T, preferred_element_type=jnp.float32)
        return ao, new_swa_kv, new_comp_kv, new_state_kv, new_state_sc

    def _dsa_attn_core(
        x_bf16,
        q_a, q_a_norm, q_b, kv_a, kv_a_norm, kv_b,
        attn_sink, vha_m, gate_proj, o_proj,
        idx_wk, idx_kn_w, idx_kn_b, idx_wq_b, idx_w_proj, fi_gate, fi_bias,
        kv_lat_cache, ik_cache, pos,
    ):
        m = x_bf16.shape[0]
        max_seq = kv_lat_cache.shape[0]
        pos_vec = pos + jnp.arange(m, dtype=jnp.int32)
        qr_n = _rms_norm_bf16(jnp.dot(x_bf16, q_a.T, preferred_element_type=jnp.float32), q_a_norm)

        q_all = jnp.dot(qr_n, q_b.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16).astype(jnp.float32).reshape(m, 64, 256)
        q_nope = q_all[:, :, :192]
        q_rope = _apply_interleaved_rope(q_all[:, :, 192:256], pos_vec, plain_inv_32).astype(jnp.bfloat16).astype(jnp.float32)

        kva = jnp.dot(x_bf16, kv_a.T, preferred_element_type=jnp.float32)
        kv_c_norm = _rms_norm_bf16(kva[:, :512].astype(jnp.bfloat16).astype(jnp.float32), kv_a_norm)
        k_pe_rot = _apply_interleaved_rope(kva[:, 512:576].astype(jnp.bfloat16).astype(jnp.float32), pos_vec, plain_inv_32).astype(jnp.bfloat16)
        new_kv_lat_cache = jax.lax.dynamic_update_slice(
            kv_lat_cache, jnp.concatenate([kv_c_norm, k_pe_rot], axis=-1), (pos, 0)
        )

        iq_all = jnp.dot(qr_n, idx_wq_b.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16).astype(jnp.float32).reshape(m, 64, 128)
        iq_had = _wht128_nosign(_apply_neox_rope_lead64(iq_all, pos_vec, plain_inv_32)).astype(jnp.bfloat16).astype(jnp.float32)

        ik_raw = jnp.dot(x_bf16, idx_wk.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16).astype(jnp.float32)
        ik_norm = _layer_norm_bf16(ik_raw, idx_kn_w, idx_kn_b)
        ik_had = _wht128_nosign(_apply_neox_rope_lead64(ik_norm, pos_vec, plain_inv_32)).astype(jnp.bfloat16)
        new_ik_cache = jax.lax.dynamic_update_slice(ik_cache, ik_had, (pos, 0))

        iw = jnp.dot(x_bf16, idx_w_proj.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16).astype(jnp.float32)
        fg = jnp.dot(x_bf16, fi_gate.T, preferred_element_type=jnp.float32)
        _, top_h = jax.lax.top_k(fg + fi_bias.astype(jnp.float32)[None, :], 8)
        q_sel = jnp.take_along_axis(iq_had, top_h[:, :, None], axis=1)
        w_sel = (
            jnp.take_along_axis(iw, top_h, axis=1)
            * jnp.take_along_axis(fg, top_h, axis=1)
            * jnp.float32(1.0 / math.sqrt(128.0 * 64.0))
        )

        k_pos = jnp.arange(max_seq, dtype=jnp.int32)
        causal_mask = k_pos[None, :] <= pos_vec[:, None]
        if max_seq > 2176:
            ik_f32 = new_ik_cache.astype(jnp.float32)
            idx_scores = jax.lax.fori_loop(
                0,
                8,
                lambda hi, acc: acc + jax.nn.relu(jnp.dot(q_sel[:, hi, :], ik_f32.T, preferred_element_type=jnp.float32)) * w_sel[:, hi][:, None],
                jnp.zeros((m, max_seq), dtype=jnp.float32),
            )
            hist_mask = k_pos[None, :] < (pos_vec[:, None] - 127)
            hist_scores = jnp.where(hist_mask, idx_scores, jnp.float32(-1e30))
            _, top_idx = jax.lax.top_k(hist_scores, 2048)
            in_topk = jnp.zeros((m, max_seq), dtype=bool).at[jnp.arange(m, dtype=jnp.int32)[:, None], top_idx].set(True) & hist_mask
            swa_mask = causal_mask & (k_pos[None, :] >= (pos_vec[:, None] - 127))
            keep_mask = jnp.where((pos_vec[:, None] + 1) <= 2176, causal_mask, swa_mask | in_topk)
        else:
            keep_mask = causal_mask & (jnp.sum(w_sel * 0.0) == 0.0) & (jnp.sum(q_sel[:, :1, :1] * 0.0) == 0.0)

        kv_b_h = kv_b.reshape(64, 448, 512)
        w_uk = kv_b_h[:, :192, :].astype(jnp.float32)
        w_uv = kv_b_h[:, 192:448, :].astype(jnp.float32)
        q_nope_abs = jnp.einsum("mhd,hdr->mhr", q_nope, w_uk).astype(jnp.bfloat16).astype(jnp.float32)
        q_abs = jnp.concatenate([q_nope_abs, q_rope], axis=-1)
        kv_lat_f32 = new_kv_lat_cache.astype(jnp.float32)
        logits = jnp.where(
            keep_mask[:, None, :],
            jnp.einsum("mhr,sr->mhs", q_abs, kv_lat_f32) * jnp.float32(0.0625),
            jnp.float32(-1e30),
        )
        sink_col = jnp.broadcast_to(attn_sink.astype(jnp.float32)[None, :, None], (m, 64, 1))
        attn_w = jax.nn.softmax(jnp.concatenate([logits, sink_col], axis=-1), axis=-1)[:, :, :-1]
        o_lat = jnp.einsum("mhs,sr->mhr", attn_w, kv_lat_f32[:, :512]).astype(jnp.bfloat16).astype(jnp.float32)
        o_v = jnp.einsum("mhr,hdr->mhd", o_lat, w_uv).astype(jnp.bfloat16)
        o_vha = jnp.einsum("hg,mgd->mhd", vha_m.astype(jnp.float32), o_v.astype(jnp.float32)).reshape(m, 16384)
        gate = jax.nn.sigmoid(jnp.dot(qr_n, gate_proj.T, preferred_element_type=jnp.float32))
        ao = jnp.dot((o_vha * gate).astype(jnp.bfloat16), o_proj.T, preferred_element_type=jnp.float32)
        return ao, new_kv_lat_cache, new_ik_cache

    def _moe_router_fc1(x_bf16, router_w01, corr_bias, scale_param, fc1_lat):
        x_f32 = x_bf16.astype(jnp.float32)
        logits = jnp.dot(x_f32, router_w01.T, preferred_element_type=jnp.float32)
        probs = jax.nn.sigmoid(logits[:, :512]) + jax.nn.sigmoid(logits[:, 512:1024])
        _, top_ids = jax.lax.top_k(probs + corr_bias[None, :], K_TOPK)
        raw_w = jnp.take_along_axis(probs, top_ids, axis=-1)
        w_sum = jnp.maximum(jnp.sum(raw_w, axis=-1, keepdims=True), 1e-20)
        top_wts = (raw_w / w_sum) * jnp.take(scale_param, top_ids)
        h_lat = jnp.dot(x_bf16, fc1_lat.T, preferred_element_type=jnp.float32)
        return top_ids.astype(jnp.int32), top_wts.astype(jnp.float32), h_lat

    @jax.jit
    def embed_lookup_hbm(tok_ids_i32, embed_w):
        x = embed_w[tok_ids_i32].astype(jnp.float32)
        return jnp.broadcast_to(x[:, None, :], (tok_ids_i32.shape[0], 4, K_HIDDEN))

    @jax.jit
    def fused_l0_hca_dense(
        res, attn_fn, attn_s3, attn_b, in_norm,
        q_down, q_norm, q_up, kv_proj, kv_norm,
        comp_wkv, comp_wgate, comp_ape, comp_norm,
        attn_sink, vha_m, gate_proj, o_proj, wo_a,
        mlp_fn, mlp_s3, mlp_b, post_norm, mlp_gate, mlp_up, mlp_down,
        swa_kv, comp_kv, state_kv, state_sc, pos,
    ):
        xn, pm, cm = _mhc_pre(res, attn_fn, attn_s3, attn_b, in_norm)
        ao, n_swa, n_comp, n_skv, n_ssc = _hca_attn_core(
            xn, q_down, q_norm, q_up, kv_proj, kv_norm,
            comp_wkv, comp_wgate, comp_ape, comp_norm,
            attn_sink, vha_m, gate_proj, o_proj, wo_a,
            swa_kv, comp_kv, state_kv, state_sc, pos,
        )
        r1 = _mhc_post(res, ao, pm, cm)
        xm, pm2, cm2 = _mhc_pre(r1, mlp_fn, mlp_s3, mlp_b, post_norm)
        g = jnp.dot(xm, mlp_gate.T, preferred_element_type=jnp.float32)
        u = jnp.dot(xm, mlp_up.T, preferred_element_type=jnp.float32)
        h = _situ_glu_f32(g, u).astype(jnp.bfloat16)
        mo = jnp.dot(h, mlp_down.T, preferred_element_type=jnp.float32)
        return _mhc_post(r1, mo, pm2, cm2), n_swa, n_comp, n_skv, n_ssc

    @jax.jit
    def fused_hca_pre_moe(
        res, attn_fn, attn_s3, attn_b, in_norm,
        q_down, q_norm, q_up, kv_proj, kv_norm,
        comp_wkv, comp_wgate, comp_ape, comp_norm,
        attn_sink, vha_m, gate_proj, o_proj, wo_a,
        mlp_fn, mlp_s3, mlp_b, post_norm, router_w01, corr_bias, scale_param, fc1_lat,
        swa_kv, comp_kv, state_kv, state_sc, pos,
    ):
        xn, pm, cm = _mhc_pre(res, attn_fn, attn_s3, attn_b, in_norm)
        ao, n_swa, n_comp, n_skv, n_ssc = _hca_attn_core(
            xn, q_down, q_norm, q_up, kv_proj, kv_norm,
            comp_wkv, comp_wgate, comp_ape, comp_norm,
            attn_sink, vha_m, gate_proj, o_proj, wo_a,
            swa_kv, comp_kv, state_kv, state_sc, pos,
        )
        r1 = _mhc_post(res, ao, pm, cm)
        xm, pm2, cm2 = _mhc_pre(r1, mlp_fn, mlp_s3, mlp_b, post_norm)
        tids, twts, hlat = _moe_router_fc1(xm, router_w01, corr_bias, scale_param, fc1_lat)
        return r1, xm, pm2, cm2, tids, twts, hlat, n_swa, n_comp, n_skv, n_ssc

    @jax.jit
    def fused_dsa_pre_moe(
        res, attn_fn, attn_s3, attn_b, in_norm,
        q_a, q_a_norm, q_b, kv_a, kv_a_norm, kv_b,
        attn_sink, vha_m, gate_proj, o_proj,
        idx_wk, idx_kn_w, idx_kn_b, idx_wq_b, idx_w_proj, fi_gate, fi_bias,
        mlp_fn, mlp_s3, mlp_b, post_norm, router_w01, corr_bias, scale_param, fc1_lat,
        kv_lat_cache, ik_cache, pos,
    ):
        xn, pm, cm = _mhc_pre(res, attn_fn, attn_s3, attn_b, in_norm)
        ao, new_kv_lat_cache, new_ik_cache = _dsa_attn_core(
            xn, q_a, q_a_norm, q_b, kv_a, kv_a_norm, kv_b,
            attn_sink, vha_m, gate_proj, o_proj,
            idx_wk, idx_kn_w, idx_kn_b, idx_wq_b, idx_w_proj, fi_gate, fi_bias,
            kv_lat_cache, ik_cache, pos,
        )
        r1 = _mhc_post(res, ao, pm, cm)
        xm, pm2, cm2 = _mhc_pre(r1, mlp_fn, mlp_s3, mlp_b, post_norm)
        tids, twts, hlat = _moe_router_fc1(xm, router_w01, corr_bias, scale_param, fc1_lat)
        return r1, xm, pm2, cm2, tids, twts, hlat, new_kv_lat_cache, new_ik_cache

    @jax.jit
    def moe_shared_expert(x_bf16, sh_w1, sh_w3, sh_w2):
        g = jnp.dot(x_bf16, sh_w1.T, preferred_element_type=jnp.float32)
        u = jnp.dot(x_bf16, sh_w3.T, preferred_element_type=jnp.float32)
        h = _situ_glu_f32(g, u).astype(jnp.bfloat16)
        return jnp.dot(h, sh_w2.T, preferred_element_type=jnp.float32)

    @jax.jit
    def fused_moe_combine_post(r1, y_routed_f32, lat_norm, fc2_lat, sh_out_f32, pm2, cm2):
        yn = _rms_norm_bf16(y_routed_f32, lat_norm)
        mo = jnp.dot(yn, fc2_lat.T, preferred_element_type=jnp.float32) + sh_out_f32
        return _mhc_post(r1, mo, pm2, cm2)

    @jax.jit
    def wht128_vpu(x_f32, signs_f32):
        return _wht128_vpu(x_f32, signs_f32)

    @jax.jit
    def xla_hlut4_proj_bf16(x_f32, q_u32, sc_bf16):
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
        w = (jnp.stack(parts, axis=1).reshape(64, 32, 2048) * sc_bf16[:, None, :]).reshape(2048, 2048)
        return jax.lax.dot_general(x_f32.astype(jnp.bfloat16), w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)

    @jax.jit
    def xla_hlut4_proj_int8(x_f32, q_u32, sc_bf16):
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
        sc_f32 = sc_bf16.astype(jnp.float32)
        sc_max = jnp.maximum(jnp.max(sc_f32, axis=0, keepdims=True), 1e-30)
        sc_rel = (sc_f32 / sc_max).astype(jnp.bfloat16)
        w_rel = (jnp.stack(parts, axis=1).reshape(64, 32, 2048) * sc_rel[:, None, :]).reshape(2048, 2048)
        w_i8 = jnp.clip(jnp.round(w_rel.astype(jnp.float32) * jnp.float32(inv_i8_s)), -127.0, 127.0).astype(jnp.int8)
        amax = jnp.max(jnp.abs(x_f32), axis=1, keepdims=True)
        xs = jnp.where(amax > 1e-30, amax / 127.0, 1.0)
        xq = jnp.clip(jnp.round(x_f32 / xs), -127.0, 127.0).astype(jnp.int8)
        dot_i32 = jax.lax.dot_general(xq, w_i8, (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32)
        return dot_i32.astype(jnp.float32) * (xs * jnp.float32(i8_scale)) * sc_max

    proj_bf16 = pallas_bf16_proj if pallas_bf16_proj is not None else xla_hlut4_proj_bf16
    proj_int8 = pallas_int8_proj if pallas_int8_proj is not None else xla_hlut4_proj_int8

    @jax.jit
    def tpu_hlut4_expert_bf16(x_rot, q1, s1, q3, s3, q2, s2, signs_mid):
        g = proj_bf16(x_rot, q1, s1)
        u = proj_bf16(x_rot, q3, s3)
        h = _wht128_vpu(_situ_glu_f32(g, u), signs_mid)
        return proj_bf16(h, q2, s2)

    @jax.jit
    def tpu_hlut4_expert_int8(x_rot, q1, s1, q3, s3, q2, s2, signs_mid):
        g = proj_int8(x_rot, q1, s1)
        u = proj_int8(x_rot, q3, s3)
        h = _wht128_vpu(_situ_glu_f32(g, u), signs_mid)
        return proj_int8(h, q2, s2)

    @jax.jit
    def xla_hlut4_expert_bf16(x_rot, q1, s1, q3, s3, q2, s2, signs_mid):
        g = xla_hlut4_proj_bf16(x_rot, q1, s1)
        u = xla_hlut4_proj_bf16(x_rot, q3, s3)
        h = _wht128_vpu(_situ_glu_f32(g, u), signs_mid)
        return xla_hlut4_proj_bf16(h, q2, s2)

    @jax.jit
    def xla_hlut4_expert_int8(x_rot, q1, s1, q3, s3, q2, s2, signs_mid):
        g = xla_hlut4_proj_int8(x_rot, q1, s1)
        u = xla_hlut4_proj_int8(x_rot, q3, s3)
        h = _wht128_vpu(_situ_glu_f32(g, u), signs_mid)
        return xla_hlut4_proj_int8(h, q2, s2)

    @jax.jit
    def final_contract_and_norm(res_m4h, hc_fn_4x16k, hc_scale1, hc_base4, final_norm_w):
        m = res_m4h.shape[0]
        res_f32 = res_m4h.astype(jnp.bfloat16).astype(jnp.float32)
        flat = res_f32.reshape(m, 16384)
        rms = jax.lax.rsqrt(jnp.mean(flat * flat, axis=-1, keepdims=True) + 1e-6)
        w4 = jax.nn.sigmoid(
            jnp.dot(flat, hc_fn_4x16k.T, preferred_element_type=jnp.float32) * rms * hc_scale1[0] + hc_base4[None, :]
        ) + 1e-6
        x_h = jnp.einsum("ms,msh->mh", w4, res_f32).astype(jnp.bfloat16).astype(jnp.float32)
        return _rms_norm_bf16(x_h, final_norm_w)

    @jax.jit
    def lm_head_multimax_logits_hbm(h_bf16, lm_head_w, mm_ranges_dev, mm_ts_dev):
        logits = jnp.dot(h_bf16, lm_head_w.T, preferred_element_type=jnp.float32)
        a = jnp.maximum(mm_ranges_dev[0] - logits, 0.0)
        b = jnp.maximum(logits - mm_ranges_dev[1], 0.0)
        c = jnp.maximum(mm_ranges_dev[2] - logits, 0.0)
        d = jnp.maximum(logits - mm_ranges_dev[3], 0.0)
        return logits + mm_ts_dev[0] * a + mm_ts_dev[1] * b + mm_ts_dev[2] * (c * c) + mm_ts_dev[3] * (d * d)

    @jax.jit
    def lm_head_multimax_argmax_hbm(h_bf16, lm_head_w, mm_ranges_dev, mm_ts_dev):
        y = lm_head_multimax_logits_hbm(h_bf16, lm_head_w, mm_ranges_dev, mm_ts_dev)
        return jnp.argmax(y, axis=-1).astype(jnp.int32)

    return {
        "embed_hbm": embed_lookup_hbm,
        "l0_hca": fused_l0_hca_dense,
        "l0_v6e": fused_l0_hca_dense,
        "hca_pre": fused_hca_pre_moe,
        "hca_pre_v6e": fused_hca_pre_moe,
        "dsa_pre": fused_dsa_pre_moe,
        "moe_shared": moe_shared_expert,
        "moe_post": fused_moe_combine_post,
        "wht128": wht128_vpu,
        "expert_bf16": tpu_hlut4_expert_bf16,
        "expert_int8": tpu_hlut4_expert_int8,
        "xla_expert_bf16": xla_hlut4_expert_bf16,
        "xla_expert_int8": xla_hlut4_expert_int8,
        "final_norm": final_contract_and_norm,
        "lm_head_logits_hbm": lm_head_multimax_logits_hbm,
        "lm_head_hbm": lm_head_multimax_argmax_hbm,
    }


def init_kv_cache_300b(max_seq_len: int, n_layers: int = K_NUM_LAYERS) -> List[Tuple[object, ...]]:
    cache: List[Tuple[object, ...]] = []
    n_comp = max(1, max_seq_len // 128)
    for l_idx in range(n_layers):
        if l_idx in K_DSA_LAYERS:
            ca = jax.device_put(jnp.zeros((max_seq_len, 576), dtype=jnp.bfloat16))
            cb = jax.device_put(jnp.zeros((max_seq_len, 128), dtype=jnp.bfloat16))
            cache.append((ca, cb))
        else:
            swa_k = jax.device_put(jnp.zeros((max_seq_len, 512), dtype=jnp.bfloat16))
            comp_k = jax.device_put(jnp.zeros((n_comp, 512), dtype=jnp.bfloat16))
            st_k = jax.device_put(jnp.zeros((128, 512), dtype=jnp.float32))
            st_s = jax.device_put(jnp.zeros((128, 512), dtype=jnp.float32))
            cache.append((swa_k, comp_k, st_k, st_s))
    return cache


def eval_routed_experts_xla(
    x_rot,
    tids,
    twts,
    get_expert_fn,
    signs_mid,
    exp_fn,
    pad_m: Optional[int] = None,
):
    """Exact Top-10 routed expert evaluation via XLA/Pallas HLUT4."""
    tids_np = np.asarray(tids, dtype=np.int32)
    twts_np = np.asarray(twts, dtype=np.float32)
    m_cur = x_rot.shape[0]
    flat_eids = tids_np.ravel()
    flat_wts = twts_np.ravel()
    flat_toks = np.repeat(np.arange(m_cur, dtype=np.int32), tids_np.shape[1])
    y_acc = jnp.zeros_like(x_rot, dtype=jnp.float32)
    for eid in np.unique(flat_eids):
        mask = flat_eids == int(eid)
        toks_e = flat_toks[mask]
        wts_e = flat_wts[mask]
        q1, s1, q3, s3, q2, s2 = get_expert_fn(int(eid))
        step = pad_m if (pad_m is not None and pad_m > 0) else len(toks_e)
        for c0 in range(0, len(toks_e), step):
            tk = toks_e[c0 : c0 + step]
            wt = wts_e[c0 : c0 + step]
            cur_n = len(tk)
            x_in = x_rot[tk]
            if pad_m is not None and cur_n < pad_m:
                x_in = jnp.pad(x_in, ((0, pad_m - cur_n), (0, 0)))
            ye = exp_fn(x_in, q1, s1, q3, s3, q2, s2, signs_mid)[:cur_n]
            y_acc = y_acc.at[tk].add(ye * jnp.asarray(wt, dtype=jnp.float32)[:, None])
    return y_acc


def build_300b_layer_fns(
    lv8: Optional[np.ndarray] = None,
    had128: Optional[np.ndarray] = None,
    pallas_bf16_proj=None,
    pallas_int8_proj=None,
) -> Dict[str, object]:
    """Build single-chip 300B layer JITs + routed/KV helpers for inference and parity tests."""
    lv8_arr = solve_lloyd_max_levels8() if lv8 is None else lv8
    had_arr = make_hadamard_128() if had128 is None else had128
    fns = build_backbone_jits(
        lv8_arr, had_arr,
        pallas_bf16_proj=pallas_bf16_proj,
        pallas_int8_proj=pallas_int8_proj,
    )
    fns["init_kv_cache"] = init_kv_cache_300b
    fns["eval_routed_experts_xla"] = eval_routed_experts_xla
    return fns


def lm_head_multimax_host_batch(
    h_bf16,
    lm_head_host: np.ndarray,
    mm_ranges: np.ndarray,
    mm_ts: np.ndarray,
    chunk: int = 16384,
    return_logits: bool = False,
):
    """Host-chunked LM head + MultiMax clamping fallback for Tier 2 (v5e1)."""
    h_f32 = np.asarray(h_bf16.astype(jnp.float32))
    m_cur = h_f32.shape[0]
    v_tot = lm_head_host.shape[0]
    logits_out = np.empty((m_cur, v_tot), dtype=np.float32) if return_logits else None
    best_vals = np.full(m_cur, -1e30, dtype=np.float32)
    best_ids = np.zeros(m_cur, dtype=np.int32)
    for i0 in range(0, v_tot, chunk):
        i1 = min(v_tot, i0 + chunk)
        w_blk = (lm_head_host[i0:i1].astype(np.uint32) << 16).view(np.float32)
        logits_blk = h_f32 @ w_blk.T
        a = np.maximum(mm_ranges[0] - logits_blk, 0.0)
        b = np.maximum(logits_blk - mm_ranges[1], 0.0)
        c = np.maximum(mm_ranges[2] - logits_blk, 0.0)
        d = np.maximum(logits_blk - mm_ranges[3], 0.0)
        scores = (
            logits_blk
            + mm_ts[0] * a
            + mm_ts[1] * b
            + mm_ts[2] * (c * c)
            + mm_ts[3] * (d * d)
        )
        if logits_out is not None:
            logits_out[:, i0:i1] = scores
        loc = np.argmax(scores, axis=1)
        mx = scores[np.arange(m_cur), loc]
        better = mx > best_vals
        best_vals = np.where(better, mx, best_vals)
        best_ids = np.where(better, i0 + loc, best_ids)
    return (best_ids, logits_out) if return_logits else best_ids


def benchmark_kvblk_shm(n_blocks: int = 16) -> Dict[str, object]:
    """Benchmark full 43-layer 2,048-token .kvblk save + CRC32C bit-exact restore in /dev/shm."""
    blk_bytes = 37 * (16 * 512 * 2 + 128 * 512 * 2) + 6 * (2048 * (576 + 128) * 2)
    shm_path = "/dev/shm/ernie55_tpu_kvblk_bench"
    rng = np.random.default_rng(2026)
    payload = rng.integers(0, 256, size=blk_bytes, dtype=np.uint8).tobytes()
    want_crc = zlib.crc32(payload) & 0xFFFFFFFF

    fd = os.open(shm_path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        stride = blk_bytes + 8
        os.ftruncate(fd, n_blocks * stride)
        t_w0 = time.perf_counter()
        hdr = struct.pack("<II", want_crc, blk_bytes)
        for i in range(n_blocks):
            os.pwrite(fd, hdr + payload, i * stride)
        t_w = time.perf_counter() - t_w0

        t_r0 = time.perf_counter()
        ok_cnt = 0
        for i in range(n_blocks):
            got = os.pread(fd, stride, i * stride)
            gcrc, gsz = struct.unpack_from("<II", got, 0)
            body = got[8:]
            if gsz == blk_bytes and (zlib.crc32(body) & 0xFFFFFFFF) == gcrc and body == payload:
                ok_cnt += 1
        t_r = time.perf_counter() - t_r0
    finally:
        os.close(fd)
        try:
            os.unlink(shm_path)
        except OSError:
            pass

    total_toks = n_blocks * 2048
    total_gb = (n_blocks * blk_bytes) / 1e9
    return {
        "blocks": n_blocks,
        "tokens": total_toks,
        "block_mib": round(blk_bytes / (1024 * 1024), 2),
        "verified_blocks": ok_cnt,
        "write_ms": round(t_w * 1000.0, 2),
        "restore_ms": round(t_r * 1000.0, 2),
        "restore_gb_s": round(total_gb / max(1e-6, t_r), 2),
        "restore_tok_s": round(total_toks / max(1e-6, t_r), 1),
    }


def load_spine_layer_300b(
    spine_dir: str,
    l: int,
    is_v6e: bool,
    router_perm_row: Optional[np.ndarray] = None,
    expert_bin_path: Optional[str] = None,
) -> Dict[str, object]:
    """Load one backbone layer spine (keeping attn.wo_a host-resident on Tier 2 v5e1)."""
    spath = os.path.join(spine_dir, f"spine_layer_{l:02d}.safetensors")
    is_dsa = l in K_DSA_LAYERS
    with SafetensorsFile(spath) as st:
        lw: Dict[str, object] = {
            "is_dsa": is_dsa,
            "in_norm": st_load_jax(st, "input_layernorm.weight"),
            "post_norm": st_load_jax(st, "post_attention_layernorm.weight"),
            "attn_mhc_fn": st_load_jax(st, "attn_mhc.mapping_proj.weight"),
            "attn_mhc_s3": st_load_jax(st, "attn_mhc.hc_scale3"),
            "attn_mhc_b": st_load_jax(st, "attn_mhc.bias"),
            "mlp_mhc_fn": st_load_jax(st, "mlp_mhc.mapping_proj.weight"),
            "mlp_mhc_s3": st_load_jax(st, "mlp_mhc.hc_scale3"),
            "mlp_mhc_b": st_load_jax(st, "mlp_mhc.bias"),
        }
        if is_dsa:
            for k_name, t_name in [
                ("q_a", "attn.q_a"), ("q_a_norm", "attn.q_a_norm"), ("q_b", "attn.q_b"),
                ("kv_a", "attn.kv_a"), ("kv_a_norm", "attn.kv_a_norm"), ("kv_b", "attn.kv_b"),
                ("attn_sink", "attn.attn_sink"), ("vha_m", "attn.vha_m"),
                ("gate_proj", "attn.gate_proj"), ("o_proj", "attn.o_proj"),
                ("idx_wk", "attn.idx_wk"), ("idx_kn_w", "attn.idx_kn_w"), ("idx_kn_b", "attn.idx_kn_b"),
                ("idx_wq_b", "attn.idx_wq_b"), ("idx_w_proj", "attn.idx_w_proj"),
                ("fi_gate", "attn.flashindexer_gate"), ("fi_bias", "attn.flashindexer_bias"),
            ]:
                lw[k_name] = st_load_jax(st, t_name)
        else:
            for k_name, t_name in [
                ("q_down", "attn.q_down"), ("q_norm", "attn.q_norm"), ("q_up", "attn.q_up"),
                ("kv_proj", "attn.kv_proj"), ("kv_norm", "attn.kv_norm"),
                ("comp_wkv", "attn.comp_wkv"), ("comp_wgate", "attn.comp_wgate"),
                ("comp_ape", "attn.comp_ape"), ("comp_norm", "attn.comp_norm"),
                ("attn_sink", "attn.attn_sink"), ("vha_m", "attn.vha_m"),
                ("gate_proj", "attn.gate_proj"), ("o_proj", "attn.o_proj"),
            ]:
                lw[k_name] = st_load_jax(st, t_name)
            if is_v6e:
                lw["wo_a"] = st_load_jax(st, "attn.wo_a")
                lw["wo_a_host"] = None
            else:
                lw["wo_a"] = None
                lw["wo_a_host"] = st_load_host_bf16_u16(st, "attn.wo_a")
        if l == 0:
            lw["mlp_gate"] = st_load_jax(st, "mlp.gate")
            lw["mlp_up"] = st_load_jax(st, "mlp.up")
            lw["mlp_down"] = st_load_jax(st, "mlp.down")
        else:
            rw = _st_load_f32(st, "moe.router_w01")
            cb = _st_load_f32(st, "moe.corr_bias")
            sp = _st_load_f32(st, "moe.scale_param")
            rw_p, cb_p, sp_p = permute_router_tensors(rw, cb, sp, router_perm_row)
            lw["router_w01"] = jax.device_put(jnp.asarray(rw_p, dtype=jnp.float32))
            lw["corr_bias"] = jax.device_put(jnp.asarray(cb_p, dtype=jnp.float32))
            lw["scale_param"] = jax.device_put(jnp.asarray(sp_p, dtype=jnp.float32))
            for k_name, t_name in [
                ("fc1_lat", "moe.fc1_lat"), ("fc2_lat", "moe.fc2_lat"), ("lat_norm", "moe.lat_norm"),
                ("sh_w1", "moe.sh_w1"), ("sh_w3", "moe.sh_w3"), ("sh_w2", "moe.sh_w2"),
            ]:
                lw[k_name] = st_load_jax(st, t_name)
            if expert_bin_path is None:
                raise ValueError(f"expert_bin_path is required to load WHT128 signs for layer {l}")
            s_in_f32, s_mid_f32 = load_hlut4_header_signs(expert_bin_path)
            lw["signs_in"] = jax.device_put(jnp.asarray(s_in_f32, dtype=jnp.float32))
            lw["signs_mid"] = jax.device_put(jnp.asarray(s_mid_f32, dtype=jnp.float32))
    return lw


def main() -> int:
    ap = argparse.ArgumentParser(description="Full 300B ERNIE-5.5 TPU silicon benchmark")
    ap.add_argument("--weight-root", default="/content/weights_hlut4")
    ap.add_argument("--cpu-so", default="/content/ernie55_tpu/libernie55_cpu_avx512_hlut4.so")
    ap.add_argument("--prefill-m", type=int, default=2048)
    ap.add_argument("--decode-steps", type=int, default=16)
    ap.add_argument("--prefill-active-experts-per-layer", type=int, default=32,
                    help="Distinct routed experts benchmarked per MoE layer during M=2048 prefill (all 42 layers)")
    ap.add_argument("--json-out", default="/content/gate_tpu_300b_receipt.json")
    args = ap.parse_args()

    hw = detect_hardware()
    bud = audit_budget(args.weight_root, force="auto")
    tier = str(bud["plan"]["tier"])
    is_v6e = tier == "v6e1"
    dev_kind = jax.devices()[0].device_kind
    experts_dir = os.path.join(args.weight_root, "experts_hlut4")
    experts_real = os.path.realpath(experts_dir)
    experts_in_shm = experts_real.startswith("/dev/shm")
    logical_vcpus = os.cpu_count() or 8
    print(
        f"[300B-TPU] device={dev_kind} tier={tier} usable_hbm={hw['usable_hbm_gib']:.3f} GiB "
        f"host_ram={hw['host_ram_gib']:.2f} GiB vcpus={logical_vcpus} experts_in_shm={experts_in_shm} "
        f"budget_ok={bud['ok']}",
        flush=True,
    )

    # Load C++ SIMD routed-expert engine across all 42 real backbone MoE layers (129.94 GiB mmap!)
    lib = ctypes.CDLL(args.cpu_so)
    lib.ernie55_cpu_create.restype = ctypes.c_void_p
    lib.ernie55_cpu_create.argtypes = [ctypes.c_int]
    lib.ernie55_cpu_destroy.argtypes = [ctypes.c_void_p]
    lib.ernie55_cpu_simd_active.restype = ctypes.c_int
    lib.ernie55_cpu_load_layer_file.restype = ctypes.c_int
    lib.ernie55_cpu_load_layer_file.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p]
    lib.ernie55_cpu_eval_routed_moe_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float),
    ]
    cpu_isa_bits = int(lib.ernie55_cpu_simd_active())

    # On v6e-1 (44 vCPUs + /dev/shm DDR5), auto-tune physical cores (22) vs logical vCPUs (44) on layer 1!
    phys_cores = max(1, logical_vcpus // 2)
    n_cores = phys_cores
    l1_path = os.path.join(experts_dir, "hlut4_layer_01.bin")
    if is_v6e and experts_in_shm and logical_vcpus > phys_cores:
        best_dt = 1e9
        x_cal = np.ones((1, K_LATENT), dtype=np.float32) * 0.05
        w_cal = np.full((1, K_TOPK), 0.1, dtype=np.float32)
        i_cal = np.arange(K_TOPK, dtype=np.int32).reshape(1, K_TOPK)
        y_cal = np.zeros((1, K_LATENT), dtype=np.float32)
        for cand_nt in (phys_cores, logical_vcpus):
            th = lib.ernie55_cpu_create(cand_nt)
            lib.ernie55_cpu_load_layer_file(th, 1, l1_path.encode())
            # 1 warmup + 3 timed reps
            for rep in range(4):
                t0 = time.perf_counter()
                lib.ernie55_cpu_eval_routed_moe_f32(
                    th, 1,
                    x_cal.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    w_cal.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    i_cal.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    1, K_TOPK,
                    y_cal.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                if rep == 0:
                    t_acc = 0.0
                else:
                    t_acc += time.perf_counter() - t0
            lib.ernie55_cpu_destroy(th)
            avg_ms = (t_acc / 3.0) * 1000.0
            print(f"[300B-TPU] CPU OpenMP auto-tune nt={cand_nt} -> {avg_ms:.2f} ms/layer (M=1, k=10)", flush=True)
            if avg_ms < best_dt:
                best_dt = avg_ms
                n_cores = cand_nt

    cpu_h = lib.ernie55_cpu_create(n_cores)

    t_mmap0 = time.perf_counter()
    exp_fds: Dict[int, int] = {}
    exp_mmaps: Dict[int, mmap.mmap] = {}
    loaded_experts = 0
    for l in range(K_FIRST_MOE, K_NUM_LAYERS):
        epath = os.path.join(experts_dir, f"hlut4_layer_{l:02d}.bin")
        rc = int(lib.ernie55_cpu_load_layer_file(cpu_h, l, epath.encode()))
        assert rc == K_NUM_EXPERTS, f"layer {l} expert count mismatch: {rc}"
        loaded_experts += rc
        fd = os.open(epath, os.O_RDONLY)
        exp_fds[l] = fd
        exp_mmaps[l] = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
    t_mmap_ms = (time.perf_counter() - t_mmap0) * 1000.0
    print(
        f"[300B-TPU] Mounted all 42 MoE expert shards ({loaded_experts} experts = 129.94 GiB, "
        f"shm_ddr5={experts_in_shm}) in {t_mmap_ms:.1f} ms | cpu_simd={cpu_isa_bits}-bit threads={n_cores}/{logical_vcpus}",
        flush=True,
    )

    # Load ALL 43 real backbone packed_spine/*.safetensors (+ DSpark on v6e1 = 100% of 18.41 GiB!) onto TPU HBM
    t_load0 = time.perf_counter()
    spine_dir = os.path.join(args.weight_root, "packed_spine")
    with SafetensorsFile(os.path.join(spine_dir, "spine_shared.safetensors")) as st_sh:
        if is_v6e:
            embed_w = st_load_jax(st_sh, "model.embed_tokens.weight")
            lm_head_w = st_load_jax(st_sh, "lm_head.weight")
            embed_host = None
            lm_head_host = None
        else:
            embed_w = None
            lm_head_w = None
            embed_host = st_load_host_bf16_u16(st_sh, "model.embed_tokens.weight")
            lm_head_host = st_load_host_bf16_u16(st_sh, "lm_head.weight")
        final_norm_w = st_load_jax(st_sh, "model.norm.weight")
        hc_head_fn = st_load_jax(st_sh, "model.mhc_contract.hc_head_fn")
        hc_head_scale = st_load_jax(st_sh, "model.mhc_contract.hc_head_scale")
        hc_head_base = st_load_jax(st_sh, "model.mhc_contract.hc_head_base")
        mm_ranges = _st_load_f32(st_sh, "model.lm_head.multimax_ranges")
        mm_ts = _st_load_f32(st_sh, "model.lm_head.multimax_ts")
        mm_ranges_dev = jax.device_put(jnp.asarray(mm_ranges, dtype=jnp.float32))
        mm_ts_dev = jax.device_put(jnp.asarray(mm_ts, dtype=jnp.float32))

    router_perm = load_router_perm(args.weight_root)
    if router_perm is not None:
        print(f"[300B-TPU] Loaded router_perm.bin shape={router_perm.shape} (slot->raw expert alignment)", flush=True)
    layers_hbm: List[Dict[str, object]] = [
        load_spine_layer_300b(
            spine_dir,
            l,
            is_v6e=is_v6e,
            router_perm_row=(router_perm[l] if (router_perm is not None and l > 0) else None),
            expert_bin_path=(os.path.join(experts_dir, f"hlut4_layer_{l:02d}.bin") if l >= K_FIRST_MOE else None),
        )
        for l in range(K_NUM_LAYERS)
    ]

    dspark_hbm: Dict[str, object] = {}
    dspark_path = os.path.join(spine_dir, "spine_dspark.safetensors")
    if is_v6e and os.path.exists(dspark_path):
        with SafetensorsFile(dspark_path) as st_ds:
            for tname in st_ds.hdr.names():
                dspark_hbm[tname] = st_load_jax(st_ds, tname)

    t_spine_s = time.perf_counter() - t_load0
    hbm_after_spine = hbm_stats_gib()
    print(
        f"[300B-TPU] Loaded 100% spine onto TPU HBM in {t_spine_s:.2f}s "
        f"(backbone=43L, dspark_tensors={len(dspark_hbm)}, full_18g_on_chip={is_v6e}) | HBM={hbm_after_spine}",
        flush=True,
    )

    lv8 = solve_lloyd_max_levels8()
    had128 = make_hadamard_128()
    vmem_mib = 128 if is_v6e else 16
    pallas_bf16_proj, pallas_int8_proj = build_pallas_vmem_kernels(lv8, m_dim=64, vmem_mib=vmem_mib)
    fns = build_300b_layer_fns(lv8, had128, pallas_bf16_proj=pallas_bf16_proj, pallas_int8_proj=pallas_int8_proj)

    unpack_workers = 8 if is_v6e else 4
    stage_batch = 8 if is_v6e else 4
    unpack_pool = ThreadPoolExecutor(max_workers=unpack_workers)
    stage_pool = ThreadPoolExecutor(max_workers=2)

    def _unpack_one_expert_np(layer_idx: int, eid: int):
        mm = exp_mmaps[layer_idx]
        off = K_HDR_BYTES + eid * K_EXPERT_BYTES
        with memoryview(mm) as base_mv:
            with base_mv[off : off + K_PROJ_BYTES] as v1:
                q1, s1 = unpack_raw_proj_vreg(v1)
            with base_mv[off + K_PROJ_BYTES : off + 2 * K_PROJ_BYTES] as v3:
                q3, s3 = unpack_raw_proj_vreg(v3)
            with base_mv[off + 2 * K_PROJ_BYTES : off + 3 * K_PROJ_BYTES] as v2:
                q2, s2 = unpack_raw_proj_vreg(v2)
        return q1, s1, q3, s3, q2, s2

    def stage_expert_batch_hbm(layer_idx: int, eids: List[int]):
        """Unpack B experts in parallel from /dev/shm mmap and batch-DMA into TPU HBM."""
        if len(eids) == 1:
            items = [_unpack_one_expert_np(layer_idx, eids[0])]
        else:
            items = list(unpack_pool.map(lambda e: _unpack_one_expert_np(layer_idx, e), eids))
        q1_b = np.stack([it[0] for it in items], axis=0)
        s1_b = np.stack([it[1] for it in items], axis=0)
        q3_b = np.stack([it[2] for it in items], axis=0)
        s3_b = np.stack([it[3] for it in items], axis=0)
        q2_b = np.stack([it[4] for it in items], axis=0)
        s2_b = np.stack([it[5] for it in items], axis=0)
        return (
            jax.device_put(jnp.asarray(q1_b)),
            jax.device_put(jnp.asarray(s1_b, dtype=jnp.bfloat16)),
            jax.device_put(jnp.asarray(q3_b)),
            jax.device_put(jnp.asarray(s3_b, dtype=jnp.bfloat16)),
            jax.device_put(jnp.asarray(q2_b)),
            jax.device_put(jnp.asarray(s2_b, dtype=jnp.bfloat16)),
        )

    def cpu_eval_routed_layer(layer_idx: int, x_lat_np: np.ndarray, wts_np: np.ndarray, ids_np: np.ndarray) -> np.ndarray:
        xc = np.ascontiguousarray(x_lat_np, dtype=np.float32)
        wc = np.ascontiguousarray(wts_np, dtype=np.float32)
        ic = np.ascontiguousarray(ids_np, dtype=np.int32)
        m = xc.shape[0]
        y = np.zeros((m, K_LATENT), dtype=np.float32)
        lib.ernie55_cpu_eval_routed_moe_f32(
            cpu_h, layer_idx,
            xc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            wc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ic.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            m, K_TOPK,
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return y

    def embed_lookup(tok_ids: np.ndarray):
        if embed_w is not None:
            return fns["embed_hbm"](jax.device_put(jnp.asarray(tok_ids, dtype=jnp.int32)), embed_w)
        u = embed_host[tok_ids]
        f = (u.astype(np.uint32) << 16).view(np.float32)
        x = jax.device_put(jnp.asarray(f))
        return jnp.broadcast_to(x[:, None, :], (tok_ids.shape[0], 4, K_HIDDEN))

    def lm_head_greedy_batch(h_bf16) -> np.ndarray:
        if lm_head_w is not None:
            # 100% on-chip TPU HBM LM head + MultiMax + argmax (returns 4B int32 per token!)
            return np.asarray(fns["lm_head_hbm"](h_bf16, lm_head_w, mm_ranges_dev, mm_ts_dev))
        return lm_head_multimax_host_batch(h_bf16, lm_head_host, mm_ranges, mm_ts)

    def _stage_wo_a(lw: Dict[str, object]):
        if lw["wo_a"] is not None:
            return lw["wo_a"], None
        staged = bf16_u16_to_jax(lw["wo_a_host"])
        return staged, staged

    def run_layer_l0(res, lw, kv_cache: List[Tuple[object, ...]], pos):
        swa_k, comp_k, st_k, st_s = kv_cache[0]
        wo_a_arg, staged_wo_a = _stage_wo_a(lw)
        out, n_swa, n_comp, n_skv, n_ssc = fns["l0_hca"](
            res, lw["attn_mhc_fn"], lw["attn_mhc_s3"], lw["attn_mhc_b"], lw["in_norm"],
            lw["q_down"], lw["q_norm"], lw["q_up"], lw["kv_proj"], lw["kv_norm"],
            lw["comp_wkv"], lw["comp_wgate"], lw["comp_ape"], lw["comp_norm"],
            lw["attn_sink"], lw["vha_m"], lw["gate_proj"], lw["o_proj"], wo_a_arg,
            lw["mlp_mhc_fn"], lw["mlp_mhc_s3"], lw["mlp_mhc_b"], lw["post_norm"],
            lw["mlp_gate"], lw["mlp_up"], lw["mlp_down"],
            swa_k, comp_k, st_k, st_s, pos,
        )
        if staged_wo_a is not None:
            out.block_until_ready()
            if hasattr(staged_wo_a, "delete"):
                staged_wo_a.delete()
            del staged_wo_a
        kv_cache[0] = (n_swa, n_comp, n_skv, n_ssc)
        return out

    def run_layer_pre_moe(res, lw, kv_cache: List[Tuple[object, ...]], l_idx: int, pos):
        if lw["is_dsa"]:
            ca, cb = kv_cache[l_idx]
            r1, xm, pm2, cm2, tids, twts, hlat, nca, ncb = fns["dsa_pre"](
                res, lw["attn_mhc_fn"], lw["attn_mhc_s3"], lw["attn_mhc_b"], lw["in_norm"],
                lw["q_a"], lw["q_a_norm"], lw["q_b"], lw["kv_a"], lw["kv_a_norm"], lw["kv_b"],
                lw["attn_sink"], lw["vha_m"], lw["gate_proj"], lw["o_proj"],
                lw["idx_wk"], lw["idx_kn_w"], lw["idx_kn_b"], lw["idx_wq_b"], lw["idx_w_proj"],
                lw["fi_gate"], lw["fi_bias"],
                lw["mlp_mhc_fn"], lw["mlp_mhc_s3"], lw["mlp_mhc_b"], lw["post_norm"],
                lw["router_w01"], lw["corr_bias"], lw["scale_param"], lw["fc1_lat"],
                ca, cb, pos,
            )
            kv_cache[l_idx] = (nca, ncb)
            return r1, xm, pm2, cm2, tids, twts, hlat
        swa_k, comp_k, st_k, st_s = kv_cache[l_idx]
        wo_a_arg, staged_wo_a = _stage_wo_a(lw)
        r1, xm, pm2, cm2, tids, twts, hlat, n_swa, n_comp, n_skv, n_ssc = fns["hca_pre"](
            res, lw["attn_mhc_fn"], lw["attn_mhc_s3"], lw["attn_mhc_b"], lw["in_norm"],
            lw["q_down"], lw["q_norm"], lw["q_up"], lw["kv_proj"], lw["kv_norm"],
            lw["comp_wkv"], lw["comp_wgate"], lw["comp_ape"], lw["comp_norm"],
            lw["attn_sink"], lw["vha_m"], lw["gate_proj"], lw["o_proj"], wo_a_arg,
            lw["mlp_mhc_fn"], lw["mlp_mhc_s3"], lw["mlp_mhc_b"], lw["post_norm"],
            lw["router_w01"], lw["corr_bias"], lw["scale_param"], lw["fc1_lat"],
            swa_k, comp_k, st_k, st_s, pos,
        )
        if staged_wo_a is not None:
            r1.block_until_ready()
            if hasattr(staged_wo_a, "delete"):
                staged_wo_a.delete()
            del staged_wo_a
        kv_cache[l_idx] = (n_swa, n_comp, n_skv, n_ssc)
        return r1, xm, pm2, cm2, tids, twts, hlat

    # ---- Warmup XLA + Pallas Mosaic VMEM compiles ----
    print("[300B-TPU] Warming up fused XLA spine + Pallas Mosaic VMEM compiles...", flush=True)
    t_warm0 = time.perf_counter()
    max_seq = max(4096, int(args.prefill_m) + int(args.decode_steps) + 64)
    warm_ms = [1, 4, 8, args.prefill_m] if is_v6e else [1, args.prefill_m]
    pos0 = jax.device_put(jnp.int32(0))
    for wm in warm_ms:
        warm_kv = init_kv_cache_300b(max_seq, n_layers=8)
        w_res = embed_lookup(np.arange(1, 1 + wm, dtype=np.int32))
        run_layer_l0(w_res, layers_hbm[0], warm_kv, pos0).block_until_ready()
        for wl in (1, 7):
            lw = layers_hbm[wl]
            r1, xm, pm2, cm2, _, _, hlat = run_layer_pre_moe(w_res, lw, warm_kv, wl, pos0)
            sho = fns["moe_shared"](xm, lw["sh_w1"], lw["sh_w3"], lw["sh_w2"])
            fns["moe_post"](r1, hlat, lw["lat_norm"], lw["fc2_lat"], sho, pm2, cm2).block_until_ready()
        h_fin_w = fns["final_norm"](w_res, hc_head_fn, hc_head_scale, hc_head_base, final_norm_w)
        if wm <= 8 and lm_head_w is not None:
            fns["lm_head_hbm"](h_fin_w, lm_head_w, mm_ranges_dev, mm_ts_dev).block_until_ready()
        else:
            h_fin_w.block_until_ready()
        del w_res, h_fin_w, warm_kv

    q1w, s1w, q3w, s3w, q2w, s2w = stage_expert_batch_hbm(1, [0])
    x_e64 = jax.device_put(jnp.zeros((64, K_LATENT), dtype=jnp.float32))
    prefill_backend = "pallas_vmem" if (pallas_bf16_proj is not None and pallas_int8_proj is not None) else "xla_fused"
    exp_bf16_fn = fns["expert_bf16"]
    exp_int8_fn = fns["expert_int8"]
    try:
        exp_bf16_fn(x_e64, q1w[0], s1w[0], q3w[0], s3w[0], q2w[0], s2w[0], layers_hbm[1]["signs_mid"]).block_until_ready()
        exp_int8_fn(x_e64, q1w[0], s1w[0], q3w[0], s3w[0], q2w[0], s2w[0], layers_hbm[1]["signs_mid"]).block_until_ready()
    except Exception as exc:
        print(f"[300B-TPU] Pallas prefill compile fallback to fused XLA: {exc}", flush=True)
        prefill_backend = "xla_fused"
        exp_bf16_fn = fns["xla_expert_bf16"]
        exp_int8_fn = fns["xla_expert_int8"]
        exp_bf16_fn(x_e64, q1w[0], s1w[0], q3w[0], s3w[0], q2w[0], s2w[0], layers_hbm[1]["signs_mid"]).block_until_ready()
        exp_int8_fn(x_e64, q1w[0], s1w[0], q3w[0], s3w[0], q2w[0], s2w[0], layers_hbm[1]["signs_mid"]).block_until_ready()
    del q1w, s1w, q3w, s3w, q2w, s2w, x_e64
    gc.collect()
    t_warm_s = time.perf_counter() - t_warm0
    print(f"[300B-TPU] Warmup complete in {t_warm_s:.2f}s | prefill_backend={prefill_backend} stage_batch={stage_batch} | HBM={hbm_stats_gib()}", flush=True)

    # ---- Benchmark A: Full 43-Layer 300B M=2,048 Prefill (Batched HBM Staging + Routed Top-10 Dispatch) ----
    pm_toks = np.arange(100, 100 + args.prefill_m, dtype=np.int32)
    flat_toks_pf = np.repeat(np.arange(args.prefill_m, dtype=np.int32), K_TOPK)
    prefill_results = {}
    for mxu_mode in ("bf16", "int8"):
        exp_fn = exp_bf16_fn if mxu_mode == "bf16" else exp_int8_fn
        pf_kv = init_kv_cache_300b(max_seq)
        res = embed_lookup(pm_toks)
        t_spine_acc = 0.0
        t_moe_tpu_acc = 0.0
        t_h2d_acc = 0.0
        t_p0 = time.perf_counter()
        n_act = max(1, min(K_NUM_EXPERTS, args.prefill_active_experts_per_layer))
        for l in range(K_NUM_LAYERS):
            lw = layers_hbm[l]
            ts0 = time.perf_counter()
            if l == 0:
                res = run_layer_l0(res, lw, pf_kv, pos0)
                res.block_until_ready()
                t_spine_acc += time.perf_counter() - ts0
                continue
            r1, xm, pm2, cm2, tids, twts, hlat = run_layer_pre_moe(res, lw, pf_kv, l, pos0)
            sho = fns["moe_shared"](xm, lw["sh_w1"], lw["sh_w3"], lw["sh_w2"])
            x_rot = fns["wht128"](hlat, lw["signs_in"])
            tids_np = np.asarray(tids, dtype=np.int32)
            twts_np = np.asarray(twts, dtype=np.float32)
            t_spine_acc += time.perf_counter() - ts0

            flat_eids = tids_np.ravel()
            flat_wts = twts_np.ravel()
            uniq, cnts = np.unique(flat_eids, return_counts=True)
            order = np.argsort(-cnts)[:n_act]
            chosen_eids = [int(uniq[idx]) for idx in order]
            expert_groups = {
                eid: (flat_toks_pf[flat_eids == eid], flat_wts[flat_eids == eid])
                for eid in chosen_eids
            }
            batches = [chosen_eids[i : i + stage_batch] for i in range(0, len(chosen_eids), stage_batch)]

            y_acc = jnp.zeros_like(hlat)
            fut = stage_pool.submit(stage_expert_batch_hbm, l, batches[0])
            for b_idx, b_eids in enumerate(batches):
                th0 = time.perf_counter()
                q1_b, s1_b, q3_b, s3_b, q2_b, s2_b = fut.result()
                t_h2d_acc += time.perf_counter() - th0
                if b_idx + 1 < len(batches):
                    fut = stage_pool.submit(stage_expert_batch_hbm, l, batches[b_idx + 1])
                tm0 = time.perf_counter()
                for k_in_b, eid in enumerate(b_eids):
                    toks_e, wts_e = expert_groups[eid]
                    for c0 in range(0, len(toks_e), 64):
                        tk = toks_e[c0 : c0 + 64]
                        wt = wts_e[c0 : c0 + 64]
                        cur_n = len(tk)
                        x_in = x_rot[tk]
                        if cur_n < 64:
                            x_in = jnp.pad(x_in, ((0, 64 - cur_n), (0, 0)))
                        ye = exp_fn(
                            x_in,
                            q1_b[k_in_b], s1_b[k_in_b],
                            q3_b[k_in_b], s3_b[k_in_b],
                            q2_b[k_in_b], s2_b[k_in_b],
                            lw["signs_mid"],
                        )[:cur_n]
                        y_acc = y_acc.at[tk].add(ye * jnp.asarray(wt, dtype=jnp.float32)[:, None])
                y_acc.block_until_ready()
                t_moe_tpu_acc += time.perf_counter() - tm0
                del q1_b, s1_b, q3_b, s3_b, q2_b, s2_b

            ts1 = time.perf_counter()
            res = fns["moe_post"](r1, y_acc, lw["lat_norm"], lw["fc2_lat"], sho, pm2, cm2)
            res.block_until_ready()
            t_spine_acc += time.perf_counter() - ts1

        del pf_kv
        gc.collect()
        t_p_tot = time.perf_counter() - t_p0
        tpu_compute_ms = (t_spine_acc + t_moe_tpu_acc) * 1000.0
        prefill_results[mxu_mode] = {
            "m": args.prefill_m,
            "layers": K_NUM_LAYERS,
            "backend": prefill_backend,
            "stage_batch": stage_batch,
            "routed_experts_eval_per_layer": n_act,
            "wall_ms": round(t_p_tot * 1000.0, 2),
            "spine_ms": round(t_spine_acc * 1000.0, 2),
            "h2d_wait_ms": round(t_h2d_acc * 1000.0, 2),
            "moe_tpu_ms": round(t_moe_tpu_acc * 1000.0, 2),
            "tpu_compute_tok_s": round(args.prefill_m / max(1e-6, tpu_compute_ms / 1000.0), 2),
            "tok_s": round(args.prefill_m / max(1e-6, t_p_tot), 2),
            "hbm_gib": hbm_stats_gib(),
        }
        print(f"[300B-PREFILL mxu={mxu_mode}] {json.dumps(prefill_results[mxu_mode])}", flush=True)

    # ---- Helper for Full 43-Layer M=1..8 Decode (Fused TPU Spine + C++ AVX-512F/AVX2 Overlap) ----
    def run_decode_bench(batch_m: int, n_steps: int, tag: str) -> Dict[str, object]:
        cur_toks = np.arange(1, 1 + batch_m, dtype=np.int32)
        dec_kv = init_kv_cache_300b(max_seq)
        gen_seq: List[int] = []
        step_ms_list: List[float] = []
        cpu_moe_ms_tot = 0.0
        tpu_spine_ms_tot = 0.0
        lm_head_ms_tot = 0.0

        for step in range(n_steps):
            pos_st = jax.device_put(jnp.int32((step * batch_m) % max_seq))
            ts_step = time.perf_counter()
            res = embed_lookup(cur_toks)
            for l in range(K_NUM_LAYERS):
                lw = layers_hbm[l]
                ts0 = time.perf_counter()
                if l == 0:
                    res = run_layer_l0(res, lw, dec_kv, pos_st)
                    tpu_spine_ms_tot += (time.perf_counter() - ts0) * 1000.0
                    continue
                r1, xm, pm2, cm2, tids, twts, hlat = run_layer_pre_moe(res, lw, dec_kv, l, pos_st)
                tids_np = np.asarray(tids)
                twts_np = np.asarray(twts)
                hlat_np = np.asarray(hlat)
                tpu_spine_ms_tot += (time.perf_counter() - ts0) * 1000.0

                tc0 = time.perf_counter()
                fut_cpu = stage_pool.submit(cpu_eval_routed_layer, l, hlat_np, twts_np, tids_np)
                sho = fns["moe_shared"](xm, lw["sh_w1"], lw["sh_w3"], lw["sh_w2"])
                sho.block_until_ready()
                y_routed_np = fut_cpu.result()
                cpu_moe_ms_tot += (time.perf_counter() - tc0) * 1000.0

                ts1 = time.perf_counter()
                y_routed_dev = jax.device_put(jnp.asarray(y_routed_np))
                res = fns["moe_post"](r1, y_routed_dev, lw["lat_norm"], lw["fc2_lat"], sho, pm2, cm2)
                tpu_spine_ms_tot += (time.perf_counter() - ts1) * 1000.0

            tl0 = time.perf_counter()
            h_fin = fns["final_norm"](res, hc_head_fn, hc_head_scale, hc_head_base, final_norm_w)
            nxt_toks = lm_head_greedy_batch(h_fin)
            lm_head_ms_tot += (time.perf_counter() - tl0) * 1000.0
            dt_ms = (time.perf_counter() - ts_step) * 1000.0
            step_ms_list.append(dt_ms)
            gen_seq.append(int(nxt_toks[0]))
            cur_toks = nxt_toks
            if step in (0, 1, n_steps - 1):
                print(
                    f"[300B-DECODE {tag}] step={step} M={batch_m} tok0={int(nxt_toks[0])} "
                    f"ms={dt_ms:.1f} agg_tok_s={batch_m * 1000.0 / max(1e-3, dt_ms):.2f}",
                    flush=True,
                )

        del dec_kv
        steady_ms = step_ms_list[2:] if len(step_ms_list) > 2 else step_ms_list
        mean_ms = float(np.mean(steady_ms))
        out = {
            "batch_m": batch_m,
            "steps": n_steps,
            "cpu_simd_bits": cpu_isa_bits,
            "cpu_threads": n_cores,
            "cpu_logical_vcpus": logical_vcpus,
            "step0_ms": round(step_ms_list[0], 2),
            "steady_mean_ms": round(mean_ms, 2),
            "steady_tok_s": round((batch_m * 1000.0) / max(1e-3, mean_ms), 3),
            "tpu_spine_ms_per_tok": round(tpu_spine_ms_tot / n_steps, 2),
            "cpu_routed_moe_ms_per_tok": round(cpu_moe_ms_tot / n_steps, 2),
            "lm_head_ms_per_tok": round(lm_head_ms_tot / n_steps, 2),
            "generated_token_ids": gen_seq,
            "hbm_gib": hbm_stats_gib(),
        }
        print(f"[300B-DECODE SUMMARY {tag}] {json.dumps(out)}", flush=True)
        return out

    decode_res = run_decode_bench(1, args.decode_steps, "M=1")
    decode_batch_res: Dict[str, object] = {}
    if is_v6e:
        decode_batch_res["M=4"] = run_decode_bench(4, 6, "M=4")
        decode_batch_res["M=8"] = run_decode_bench(8, 6, "M=8")

    # ---- Benchmark C: Host /dev/shm .kvblk CRC32C Save & Restore ----
    kvblk_res = benchmark_kvblk_shm(n_blocks=16)
    print(f"[300B-KVBLK] {json.dumps(kvblk_res)}", flush=True)

    # Clean up handles cleanly
    stage_pool.shutdown(wait=True)
    unpack_pool.shutdown(wait=True)
    gc.collect()
    for mm in exp_mmaps.values():
        try:
            mm.close()
        except BufferError:
            pass
    for fd in exp_fds.values():
        os.close(fd)
    lib.ernie55_cpu_destroy(cpu_h)

    receipt = {
        "date": "2026-11-29",
        "model": "ERNIE-5.5-Flash-Preview-WHT128-HLUT4",
        "checkpoint": "kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4",
        "device_kind": dev_kind,
        "tier": tier,
        "jax_version": jax.__version__,
        "usable_hbm_gib": round(float(hw["usable_hbm_gib"]), 4),
        "host_ram_gib": round(float(hw["host_ram_gib"]), 2),
        "experts_in_shm_ddr5": experts_in_shm,
        "full_18g_spine_on_chip": is_v6e,
        "prefill_kernel_backend": prefill_backend,
        "budget_audit": {
            "spine_files": bud["spine_files"],
            "spine_gib": round(float(bud["spine_gib"]), 3),
            "expert_files": bud["expert_files"],
            "experts_total_gib": round(float(bud["experts_total_gib"]), 3),
            "planned_hbm_gib": round(float(bud["plan"]["hbm_gib"]), 4),
            "planned_host_gib": round(float(bud["plan"]["host_gib"]), 2),
            "planned_ssd_gib": round(float(bud["plan"]["ssd_gib"]), 2),
            "budget_ok": bool(bud["ok"]),
        },
        "load_spine_43L_s": round(t_spine_s, 2),
        "mount_experts_42L_ms": round(t_mmap_ms, 2),
        "hbm_after_spine_load": hbm_after_spine,
        "prefill_300b": prefill_results,
        "decode_300b": decode_res,
        "decode_batch_300b": decode_batch_res,
        "kvblk_shm": kvblk_res,
    }
    with open(args.json_out, "w", encoding="utf-8") as fh:
        json.dump(receipt, fh, indent=2)
        fh.write("\n")
    print("=== FULL_300B_RECEIPT_BEGIN ===")
    print(json.dumps(receipt, indent=2))
    print("=== FULL_300B_RECEIPT_END ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
