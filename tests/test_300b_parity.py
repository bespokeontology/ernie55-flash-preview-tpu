#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Parity and contract tests for tpu/ernie55_tpu_300b_bench.py against ernie55_tpu_v6e8_all_hbm.py."""

from __future__ import annotations

import gc
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TPU_DIR = os.path.join(_REPO_ROOT, "tpu")
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
if _TPU_DIR not in sys.path:
    sys.path.insert(0, _TPU_DIR)

import jax
import jax.numpy as jnp

import ernie55_tpu_300b_bench as bench300


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    return ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def _write_safetensors(path: str, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        dt, arr = tensors[name]
        arr_c = np.ascontiguousarray(arr)
        raw = arr_c.tobytes()
        header[name] = {
            "dtype": dt,
            "shape": list(arr_c.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(blob) % 8)) % 8
    blob += b" " * pad
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(blob)))
        fh.write(blob)
        for ch in chunks:
            fh.write(ch)


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / denom) if denom > 0.0 else 0.0


def _rand_bf16_u16(rng: np.random.Generator, shape: tuple[int, ...], scale: float = 0.05) -> np.ndarray:
    return _f32_to_bf16_u16((rng.standard_normal(shape) * scale).astype(np.float32))


def _rand_f32(rng: np.random.Generator, shape: tuple[int, ...], scale: float = 0.05) -> np.ndarray:
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def _run_8chip_parity_worker() -> dict[str, object]:
    """Compare L00, L01, L07, and final MultiMax logits against ernie55_tpu_v6e8_all_hbm.py on cpu:8."""
    import ernie55_tpu_v6e8_all_hbm as v6e8
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    devices = jax.devices()
    assert len(devices) == 8, f"Expected 8 simulated devices, got {len(devices)}"
    mesh = Mesh(np.array(devices), ("tp",))
    sh_rep = NamedSharding(mesh, P())
    bf_dt = np.dtype(jnp.bfloat16)

    lv8 = bench300.solve_lloyd_max_levels8()
    had128 = bench300.make_hadamard_128()
    fns300 = bench300.build_300b_layer_fns(lv8=lv8, had128=had128)
    fns_v6 = v6e8.build_ep8_tp8_fns(mesh, lv8, had128, len(devices))

    rng = np.random.default_rng(20261208)
    h = bench300.K_HIDDEN
    m_seq = 16
    max_seq = 256
    res_np = _rand_f32(rng, (m_seq, 4, h), scale=0.25)

    def _to_bf16_jax(u16_arr: np.ndarray):
        return bench300.bf16_u16_to_jax(u16_arr)

    def _to_sharded_bf16(u16_arr: np.ndarray, axis: int | None):
        spec = P(None) if axis is None and u16_arr.ndim == 1 else (
            P(*([None] * u16_arr.ndim)) if axis is None else P(*[("tp" if i == axis else None) for i in range(u16_arr.ndim)])
        )
        return v6e8.make_sharded_from_np(u16_arr, devices, NamedSharding(mesh, spec), axis, is_bf16_u16=True)

    def _to_sharded_f32(f32_arr: np.ndarray, axis: int | None):
        spec = P(*([None] * f32_arr.ndim)) if axis is None else P(*[("tp" if i == axis else None) for i in range(f32_arr.ndim)])
        return v6e8.make_sharded_from_np(f32_arr, devices, NamedSharding(mesh, spec), axis, is_bf16_u16=False)

    def _make_common_weights():
        return {
            "in_norm": _rand_bf16_u16(rng, (h,), 1.0),
            "post_norm": _rand_bf16_u16(rng, (h,), 1.0),
            "attn_mhc_fn": _rand_f32(rng, (24, 16384), 0.02),
            "attn_mhc_s3": np.array([0.8, 0.7, 0.9], dtype=np.float32),
            "attn_mhc_b": _rand_f32(rng, (24,), 0.1),
            "mlp_mhc_fn": _rand_f32(rng, (24, 16384), 0.02),
            "mlp_mhc_s3": np.array([0.8, 0.7, 0.9], dtype=np.float32),
            "mlp_mhc_b": _rand_f32(rng, (24,), 0.1),
        }

    def _make_hca_weights():
        return {
            "q_down": _rand_bf16_u16(rng, (1024, h), 0.04),
            "q_norm": _rand_bf16_u16(rng, (1024,), 1.0),
            "q_up": _rand_bf16_u16(rng, (32768, 1024), 0.04),
            "kv_proj": _rand_bf16_u16(rng, (512, h), 0.04),
            "kv_norm": _rand_bf16_u16(rng, (512,), 1.0),
            "comp_wkv": _rand_bf16_u16(rng, (512, h), 0.04),
            "comp_wgate": _rand_bf16_u16(rng, (512, h), 0.04),
            "comp_ape": _rand_f32(rng, (128, 512), 0.1),
            "comp_norm": _rand_bf16_u16(rng, (512,), 1.0),
            "attn_sink": _rand_f32(rng, (64,), 0.5),
            "vha_m": _rand_f32(rng, (64, 64), 0.15),
            "gate_proj": _rand_bf16_u16(rng, (8192, 1024), 0.04),
            "o_proj": _rand_bf16_u16(rng, (h, 8192), 0.04),
            "wo_a": _rand_bf16_u16(rng, (8, 1024, h), 0.04),
        }

    def _make_moe_weights():
        # Margin-separated top-10 experts distributed across all 8 EP shards (gap >= 2.5 > max sigmoid sum 2.0)
        active_top10 = np.array([3, 70, 135, 200, 265, 330, 395, 460, 17, 290], dtype=np.int32)
        cb = np.full((bench300.K_NUM_EXPERTS,), -5.0, dtype=np.float32)
        for rank_i, eid in enumerate(active_top10):
            cb[eid] = 25.0 - rank_i * 2.5
        rw = _rand_f32(rng, (1024, h), 0.005)
        sp = rng.uniform(0.6, 1.4, size=(bench300.K_NUM_EXPERTS,)).astype(np.float32)
        return {
            "active_eids": active_top10,
            "router_w01": rw,
            "corr_bias": cb,
            "scale_param": sp,
            "fc1_lat": _rand_bf16_u16(rng, (2048, h), 0.04),
            "lat_norm": _rand_bf16_u16(rng, (2048,), 1.0),
            "fc2_lat": _rand_bf16_u16(rng, (h, 2048), 0.04),
            "sh_w1": _rand_bf16_u16(rng, (2048, h), 0.04),
            "sh_w3": _rand_bf16_u16(rng, (2048, h), 0.04),
            "sh_w2": _rand_bf16_u16(rng, (h, 2048), 0.04),
            "signs_in": rng.choice([-1.0, 1.0], size=(2048,)).astype(np.float32),
            "signs_mid": rng.choice([-1.0, 1.0], size=(2048,)).astype(np.float32),
        }

    def _make_synthetic_ep8_experts(active_eids: np.ndarray):
        per_chip = bench300.K_NUM_EXPERTS // 8
        active_set = {int(e) for e in active_eids}
        q_per_chip = []
        sc_per_chip = []
        active_map: dict[int, tuple] = {}
        for rank in range(8):
            q_sh = np.zeros((1, per_chip, 3, 256, 2048), dtype=np.uint32)
            sc_sh = np.zeros((1, per_chip, 3, 64, 2048), dtype=np.uint16)
            for loc in range(per_chip):
                eid = rank * per_chip + loc
                if eid in active_set:
                    q_e = rng.integers(0, 0xFFFFFFFF, size=(3, 256, 2048), dtype=np.uint32)
                    sc_e = _f32_to_bf16_u16(rng.uniform(0.01, 0.06, size=(3, 64, 2048)).astype(np.float32))
                    q_sh[0, loc] = q_e
                    sc_sh[0, loc] = sc_e
                    active_map[eid] = (
                        jax.device_put(jnp.asarray(q_e[0])),
                        jax.device_put(jnp.asarray(sc_e[0].view(bf_dt))),
                        jax.device_put(jnp.asarray(q_e[1])),
                        jax.device_put(jnp.asarray(sc_e[1].view(bf_dt))),
                        jax.device_put(jnp.asarray(q_e[2])),
                        jax.device_put(jnp.asarray(sc_e[2].view(bf_dt))),
                    )
            q_per_chip.append(jax.device_put(q_sh, devices[rank]))
            sc_per_chip.append(jax.device_put(sc_sh.view(bf_dt), devices[rank]))
        sh_exp = NamedSharding(mesh, P("tp", None, None, None, None))
        q_arr = jax.make_array_from_single_device_arrays((8, per_chip, 3, 256, 2048), sh_exp, q_per_chip)
        sc_arr = jax.make_array_from_single_device_arrays((8, per_chip, 3, 64, 2048), sh_exp, sc_per_chip)
        return q_arr, sc_arr, active_map

    def _zero_hca_kv_300(seq_len: int = max_seq):
        return (
            jax.device_put(jnp.zeros((seq_len, 512), dtype=jnp.bfloat16)),
            jax.device_put(jnp.zeros((max(1, seq_len // 128), 512), dtype=jnp.bfloat16)),
            jax.device_put(jnp.zeros((128, 512), dtype=jnp.float32)),
            jax.device_put(jnp.zeros((128, 512), dtype=jnp.float32)),
        )

    def _zero_hca_kv_v6(seq_len: int = max_seq):
        return (
            jax.device_put(jnp.zeros((seq_len, 512), dtype=jnp.bfloat16), sh_rep),
            jax.device_put(jnp.zeros((max(1, seq_len // 128), 512), dtype=jnp.bfloat16), sh_rep),
            jax.device_put(jnp.zeros((128, 512), dtype=jnp.float32), sh_rep),
            jax.device_put(jnp.zeros((128, 512), dtype=jnp.float32), sh_rep),
        )

    def _zero_dsa_kv_300(seq_len: int = max_seq):
        return (
            jax.device_put(jnp.zeros((seq_len, 576), dtype=jnp.bfloat16)),
            jax.device_put(jnp.zeros((seq_len, 128), dtype=jnp.bfloat16)),
        )

    def _zero_dsa_kv_v6(seq_len: int = max_seq):
        return (
            jax.device_put(jnp.zeros((seq_len, 576), dtype=jnp.bfloat16), sh_rep),
            jax.device_put(jnp.zeros((seq_len, 128), dtype=jnp.bfloat16), sh_rep),
        )

    results: dict[str, object] = {}

    # ---- L00: HCA + Dense MLP ----
    c0 = _make_common_weights()
    h0 = _make_hca_weights()
    d0 = {
        "mlp_gate": _rand_bf16_u16(rng, (14336, h), 0.04),
        "mlp_up": _rand_bf16_u16(rng, (14336, h), 0.04),
        "mlp_down": _rand_bf16_u16(rng, (h, 14336), 0.04),
    }
    l0_300 = (
        jax.device_put(jnp.asarray(c0["attn_mhc_fn"])), jax.device_put(jnp.asarray(c0["attn_mhc_s3"])),
        jax.device_put(jnp.asarray(c0["attn_mhc_b"])), _to_bf16_jax(c0["in_norm"]),
        _to_bf16_jax(h0["q_down"]), _to_bf16_jax(h0["q_norm"]), _to_bf16_jax(h0["q_up"]),
        _to_bf16_jax(h0["kv_proj"]), _to_bf16_jax(h0["kv_norm"]),
        _to_bf16_jax(h0["comp_wkv"]), _to_bf16_jax(h0["comp_wgate"]),
        jax.device_put(jnp.asarray(h0["comp_ape"])), _to_bf16_jax(h0["comp_norm"]),
        jax.device_put(jnp.asarray(h0["attn_sink"])), jax.device_put(jnp.asarray(h0["vha_m"])),
        _to_bf16_jax(h0["gate_proj"]), _to_bf16_jax(h0["o_proj"]), _to_bf16_jax(h0["wo_a"]),
        jax.device_put(jnp.asarray(c0["mlp_mhc_fn"])), jax.device_put(jnp.asarray(c0["mlp_mhc_s3"])),
        jax.device_put(jnp.asarray(c0["mlp_mhc_b"])), _to_bf16_jax(c0["post_norm"]),
        _to_bf16_jax(d0["mlp_gate"]), _to_bf16_jax(d0["mlp_up"]), _to_bf16_jax(d0["mlp_down"]),
    )
    l0_v6 = (
        _to_sharded_f32(c0["attn_mhc_fn"], None), _to_sharded_f32(c0["attn_mhc_s3"], None),
        _to_sharded_f32(c0["attn_mhc_b"], None), _to_sharded_bf16(c0["in_norm"], None),
        _to_sharded_bf16(h0["q_down"], None), _to_sharded_bf16(h0["q_norm"], None), _to_sharded_bf16(h0["q_up"], 0),
        _to_sharded_bf16(h0["kv_proj"], None), _to_sharded_bf16(h0["kv_norm"], None),
        _to_sharded_bf16(h0["comp_wkv"], None), _to_sharded_bf16(h0["comp_wgate"], None),
        _to_sharded_f32(h0["comp_ape"], None), _to_sharded_bf16(h0["comp_norm"], None),
        _to_sharded_f32(h0["attn_sink"], 0), _to_sharded_f32(h0["vha_m"], 0),
        _to_sharded_bf16(h0["gate_proj"], 0), _to_sharded_bf16(h0["o_proj"], 1), _to_sharded_bf16(h0["wo_a"], 0),
        _to_sharded_f32(c0["mlp_mhc_fn"], None), _to_sharded_f32(c0["mlp_mhc_s3"], None),
        _to_sharded_f32(c0["mlp_mhc_b"], None), _to_sharded_bf16(c0["post_norm"], None),
        _to_sharded_bf16(d0["mlp_gate"], 0), _to_sharded_bf16(d0["mlp_up"], 0), _to_sharded_bf16(d0["mlp_down"], 1),
    )

    kv300 = _zero_hca_kv_300()
    kvv6 = _zero_hca_kv_v6()
    o300_seq, ov6_seq = [], []
    for p in range(m_seq):
        r300 = jax.device_put(jnp.asarray(res_np[p : p + 1]))
        rv6 = v6e8.make_sharded_from_np(res_np[p : p + 1], devices, sh_rep, None)
        y300, *kv300 = fns300["l0_hca"](r300, *l0_300, *kv300, jax.device_put(jnp.int32(p)))
        yv6, *kvv6 = fns_v6["layer0_tp8"](rv6, *l0_v6, *kvv6, jax.device_put(jnp.int32(p), sh_rep))
        o300_seq.append(np.asarray(y300))
        ov6_seq.append(np.asarray(yv6))
    l00_seq_cos = _cos_sim(np.concatenate(o300_seq, axis=0), np.concatenate(ov6_seq, axis=0))

    r300_m16 = jax.device_put(jnp.asarray(res_np))
    rv6_m16 = v6e8.make_sharded_from_np(res_np, devices, sh_rep, None)
    y300_m16, swa300_m16, *_ = fns300["l0_hca"](r300_m16, *l0_300, *_zero_hca_kv_300(), jax.device_put(jnp.int32(0)))
    yv6_m16, swav6_m16, *_ = fns_v6["layer0_tp8"](rv6_m16, *l0_v6, *_zero_hca_kv_v6(), jax.device_put(jnp.int32(0), sh_rep))
    l00_m16_cos = _cos_sim(np.asarray(y300_m16), np.asarray(yv6_m16))
    l00_kv_cos = _cos_sim(np.asarray(swa300_m16)[:m_seq].astype(np.float32), np.asarray(swav6_m16)[:m_seq].astype(np.float32))

    # Also cross the 128:1 HCA block compressor boundary (pos=120..135)
    seed_swa = _rand_bf16_u16(rng, (max_seq, 512), 0.2)
    seed_ck = _rand_bf16_u16(rng, (max(1, max_seq // 128), 512), 0.2)
    seed_sk = _rand_f32(rng, (128, 512), 0.2)
    seed_ss = _rand_f32(rng, (128, 512), 0.2)
    kv300_b = (_to_bf16_jax(seed_swa), _to_bf16_jax(seed_ck), jax.device_put(jnp.asarray(seed_sk)), jax.device_put(jnp.asarray(seed_ss)))
    kvv6_b = (_to_sharded_bf16(seed_swa, None), _to_sharded_bf16(seed_ck, None), _to_sharded_f32(seed_sk, None), _to_sharded_f32(seed_ss, None))
    o300_bseq, ov6_bseq = [], []
    for dp in range(m_seq):
        p = 120 + dp
        r300 = jax.device_put(jnp.asarray(res_np[dp : dp + 1]))
        rv6 = v6e8.make_sharded_from_np(res_np[dp : dp + 1], devices, sh_rep, None)
        y300, *kv300_b = fns300["l0_hca"](r300, *l0_300, *kv300_b, jax.device_put(jnp.int32(p)))
        yv6, *kvv6_b = fns_v6["layer0_tp8"](rv6, *l0_v6, *kvv6_b, jax.device_put(jnp.int32(p), sh_rep))
        o300_bseq.append(np.asarray(y300))
        ov6_bseq.append(np.asarray(yv6))
    y300_bm16, _, comp300_bm16, *_ = fns300["l0_hca"](
        r300_m16, *l0_300,
        _to_bf16_jax(seed_swa), _to_bf16_jax(seed_ck), jax.device_put(jnp.asarray(seed_sk)), jax.device_put(jnp.asarray(seed_ss)),
        jax.device_put(jnp.int32(120)),
    )
    yv6_bm16, _, compv6_bm16, *_ = fns_v6["layer0_tp8"](
        rv6_m16, *l0_v6,
        _to_sharded_bf16(seed_swa, None), _to_sharded_bf16(seed_ck, None), _to_sharded_f32(seed_sk, None), _to_sharded_f32(seed_ss, None),
        jax.device_put(jnp.int32(120), sh_rep),
    )
    l00_comp_seq_cos = _cos_sim(np.concatenate(o300_bseq, axis=0), np.concatenate(ov6_bseq, axis=0))
    l00_comp_m16_cos = _cos_sim(np.asarray(y300_bm16), np.asarray(yv6_bm16))
    l00_comp_kv_cos = _cos_sim(np.asarray(comp300_bm16)[0].astype(np.float32), np.asarray(compv6_bm16)[0].astype(np.float32))
    results["L00"] = {
        "seq_cos": l00_seq_cos,
        "m16_cos": l00_m16_cos,
        "kv_cos": l00_kv_cos,
        "comp128_seq_cos": l00_comp_seq_cos,
        "comp128_m16_cos": l00_comp_m16_cos,
        "comp128_blk_cos": l00_comp_kv_cos,
    }
    del l0_300, l0_v6, kv300, kvv6, kv300_b, kvv6_b, y300_m16, yv6_m16, y300_bm16, yv6_bm16, swa300_m16, swav6_m16, comp300_bm16, compv6_bm16
    gc.collect()

    # ---- L01: HCA + Routed Top-10 MoE ----
    c1 = _make_common_weights()
    h1 = _make_hca_weights()
    m1 = _make_moe_weights()
    q_ep8, sc_ep8, act_map1 = _make_synthetic_ep8_experts(m1["active_eids"])

    h1_pre_300 = (
        jax.device_put(jnp.asarray(c1["attn_mhc_fn"])), jax.device_put(jnp.asarray(c1["attn_mhc_s3"])),
        jax.device_put(jnp.asarray(c1["attn_mhc_b"])), _to_bf16_jax(c1["in_norm"]),
        _to_bf16_jax(h1["q_down"]), _to_bf16_jax(h1["q_norm"]), _to_bf16_jax(h1["q_up"]),
        _to_bf16_jax(h1["kv_proj"]), _to_bf16_jax(h1["kv_norm"]),
        _to_bf16_jax(h1["comp_wkv"]), _to_bf16_jax(h1["comp_wgate"]),
        jax.device_put(jnp.asarray(h1["comp_ape"])), _to_bf16_jax(h1["comp_norm"]),
        jax.device_put(jnp.asarray(h1["attn_sink"])), jax.device_put(jnp.asarray(h1["vha_m"])),
        _to_bf16_jax(h1["gate_proj"]), _to_bf16_jax(h1["o_proj"]), _to_bf16_jax(h1["wo_a"]),
        jax.device_put(jnp.asarray(c1["mlp_mhc_fn"])), jax.device_put(jnp.asarray(c1["mlp_mhc_s3"])),
        jax.device_put(jnp.asarray(c1["mlp_mhc_b"])), _to_bf16_jax(c1["post_norm"]),
        jax.device_put(jnp.asarray(m1["router_w01"])), jax.device_put(jnp.asarray(m1["corr_bias"])),
        jax.device_put(jnp.asarray(m1["scale_param"])), _to_bf16_jax(m1["fc1_lat"]),
    )
    sh1_300 = (_to_bf16_jax(m1["sh_w1"]), _to_bf16_jax(m1["sh_w3"]), _to_bf16_jax(m1["sh_w2"]))
    ln1_300 = _to_bf16_jax(m1["lat_norm"])
    fc2_300 = _to_bf16_jax(m1["fc2_lat"])
    sin1_300 = jax.device_put(jnp.asarray(m1["signs_in"]))
    smid1_300 = jax.device_put(jnp.asarray(m1["signs_mid"]))

    l1_v6 = (
        _to_sharded_f32(c1["attn_mhc_fn"], None), _to_sharded_f32(c1["attn_mhc_s3"], None),
        _to_sharded_f32(c1["attn_mhc_b"], None), _to_sharded_bf16(c1["in_norm"], None),
        _to_sharded_bf16(h1["q_down"], None), _to_sharded_bf16(h1["q_norm"], None), _to_sharded_bf16(h1["q_up"], 0),
        _to_sharded_bf16(h1["kv_proj"], None), _to_sharded_bf16(h1["kv_norm"], None),
        _to_sharded_bf16(h1["comp_wkv"], None), _to_sharded_bf16(h1["comp_wgate"], None),
        _to_sharded_f32(h1["comp_ape"], None), _to_sharded_bf16(h1["comp_norm"], None),
        _to_sharded_f32(h1["attn_sink"], 0), _to_sharded_f32(h1["vha_m"], 0),
        _to_sharded_bf16(h1["gate_proj"], 0), _to_sharded_bf16(h1["o_proj"], 1), _to_sharded_bf16(h1["wo_a"], 0),
        _to_sharded_f32(c1["mlp_mhc_fn"], None), _to_sharded_f32(c1["mlp_mhc_s3"], None),
        _to_sharded_f32(c1["mlp_mhc_b"], None), _to_sharded_bf16(c1["post_norm"], None),
        _to_sharded_f32(m1["router_w01"], None), _to_sharded_f32(m1["corr_bias"], None),
        _to_sharded_f32(m1["scale_param"], None), _to_sharded_bf16(m1["fc1_lat"], None),
        _to_sharded_bf16(m1["lat_norm"], None), _to_sharded_bf16(m1["fc2_lat"], None),
        _to_sharded_bf16(m1["sh_w1"], 0), _to_sharded_bf16(m1["sh_w3"], 0), _to_sharded_bf16(m1["sh_w2"], 1),
        q_ep8, sc_ep8, _to_sharded_f32(m1["signs_in"], None), _to_sharded_f32(m1["signs_mid"], None),
    )

    def _run_l01_300(r_dev, kv_t, pos_v, pad_m=None):
        r1, xm, pm2, cm2, tids, twts, hlat, *n_kv = fns300["hca_pre"](r_dev, *h1_pre_300, *kv_t, pos_v)
        sho = fns300["moe_shared"](xm, *sh1_300)
        x_rot = fns300["wht128"](hlat, sin1_300)
        y_routed = fns300["eval_routed_experts_xla"](
            x_rot, tids, twts, lambda eid: act_map1[eid], smid1_300, fns300["xla_expert_bf16"], pad_m=pad_m
        )
        out = fns300["moe_post"](r1, y_routed, ln1_300, fc2_300, sho, pm2, cm2)
        return out, tids, tuple(n_kv)

    kv300 = _zero_hca_kv_300()
    kvv6 = _zero_hca_kv_v6()
    o300_seq, ov6_seq = [], []
    tid_matches_seq = 0
    for p in range(m_seq):
        r300 = jax.device_put(jnp.asarray(res_np[p : p + 1]))
        rv6 = v6e8.make_sharded_from_np(res_np[p : p + 1], devices, sh_rep, None)
        y300, tids300, kv300 = _run_l01_300(r300, kv300, jax.device_put(jnp.int32(p)), pad_m=1)
        yv6, *kvv6 = fns_v6["hca_dec_bf16"](rv6, *l1_v6, *kvv6, jax.device_put(jnp.int32(p), sh_rep))
        tids_np = np.asarray(tids300)[0]
        if np.array_equal(tids_np, m1["active_eids"]):
            tid_matches_seq += 1
        o300_seq.append(np.asarray(y300))
        ov6_seq.append(np.asarray(yv6))
    l01_seq_cos = _cos_sim(np.concatenate(o300_seq, axis=0), np.concatenate(ov6_seq, axis=0))

    hca_pf_v6, _ = fns_v6["make_prefill"](fns_v6["xla_proj_bf16"], use_int8=False, slice_m=16)
    y300_m16, tids300_m16, _ = _run_l01_300(r300_m16, _zero_hca_kv_300(), jax.device_put(jnp.int32(0)), pad_m=16)
    yv6_m16, *_ = hca_pf_v6(rv6_m16, *l1_v6, *_zero_hca_kv_v6(), jax.device_put(jnp.int32(0), sh_rep))
    tids_m16_np = np.asarray(tids300_m16)
    l01_m16_tids_exact = int(np.sum([np.array_equal(row, m1["active_eids"]) for row in tids_m16_np]))
    l01_m16_cos = _cos_sim(np.asarray(y300_m16), np.asarray(yv6_m16))
    results["L01"] = {
        "seq_cos": l01_seq_cos,
        "seq_tids_exact_tokens": tid_matches_seq,
        "m16_cos": l01_m16_cos,
        "m16_tids_exact_tokens": l01_m16_tids_exact,
    }
    del h1_pre_300, l1_v6, q_ep8, sc_ep8, act_map1, kv300, kvv6, y300_m16, yv6_m16
    gc.collect()

    # ---- L07: DSA + FlashIndexer + Routed Top-10 MoE ----
    c7 = _make_common_weights()
    d7 = {
        "q_a": _rand_bf16_u16(rng, (1024, h), 0.04),
        "q_a_norm": _rand_bf16_u16(rng, (1024,), 1.0),
        "q_b": _rand_bf16_u16(rng, (16384, 1024), 0.04),
        "kv_a": _rand_bf16_u16(rng, (576, h), 0.04),
        "kv_a_norm": _rand_bf16_u16(rng, (512,), 1.0),
        "kv_b": _rand_bf16_u16(rng, (28672, 512), 0.04),
        "attn_sink": _rand_f32(rng, (64,), 0.5),
        "vha_m": _rand_f32(rng, (64, 64), 0.15),
        "gate_proj": _rand_bf16_u16(rng, (16384, 1024), 0.04),
        "o_proj": _rand_bf16_u16(rng, (h, 16384), 0.04),
        "idx_wk": _rand_bf16_u16(rng, (128, h), 0.04),
        "idx_kn_w": _rand_bf16_u16(rng, (128,), 1.0),
        "idx_kn_b": _rand_bf16_u16(rng, (128,), 0.05),
        "idx_wq_b": _rand_bf16_u16(rng, (8192, 1024), 0.04),
        "idx_w_proj": _rand_bf16_u16(rng, (64, h), 0.04),
        "fi_gate": _rand_bf16_u16(rng, (64, h), 0.04),
        "fi_bias": _rand_f32(rng, (64,), 0.2),
    }
    m7 = _make_moe_weights()
    q_ep8, sc_ep8, act_map7 = _make_synthetic_ep8_experts(m7["active_eids"])

    d7_pre_300 = (
        jax.device_put(jnp.asarray(c7["attn_mhc_fn"])), jax.device_put(jnp.asarray(c7["attn_mhc_s3"])),
        jax.device_put(jnp.asarray(c7["attn_mhc_b"])), _to_bf16_jax(c7["in_norm"]),
        _to_bf16_jax(d7["q_a"]), _to_bf16_jax(d7["q_a_norm"]), _to_bf16_jax(d7["q_b"]),
        _to_bf16_jax(d7["kv_a"]), _to_bf16_jax(d7["kv_a_norm"]), _to_bf16_jax(d7["kv_b"]),
        jax.device_put(jnp.asarray(d7["attn_sink"])), jax.device_put(jnp.asarray(d7["vha_m"])),
        _to_bf16_jax(d7["gate_proj"]), _to_bf16_jax(d7["o_proj"]),
        _to_bf16_jax(d7["idx_wk"]), _to_bf16_jax(d7["idx_kn_w"]), _to_bf16_jax(d7["idx_kn_b"]),
        _to_bf16_jax(d7["idx_wq_b"]), _to_bf16_jax(d7["idx_w_proj"]),
        _to_bf16_jax(d7["fi_gate"]), jax.device_put(jnp.asarray(d7["fi_bias"])),
        jax.device_put(jnp.asarray(c7["mlp_mhc_fn"])), jax.device_put(jnp.asarray(c7["mlp_mhc_s3"])),
        jax.device_put(jnp.asarray(c7["mlp_mhc_b"])), _to_bf16_jax(c7["post_norm"]),
        jax.device_put(jnp.asarray(m7["router_w01"])), jax.device_put(jnp.asarray(m7["corr_bias"])),
        jax.device_put(jnp.asarray(m7["scale_param"])), _to_bf16_jax(m7["fc1_lat"]),
    )
    sh7_300 = (_to_bf16_jax(m7["sh_w1"]), _to_bf16_jax(m7["sh_w3"]), _to_bf16_jax(m7["sh_w2"]))
    ln7_300 = _to_bf16_jax(m7["lat_norm"])
    fc2_7_300 = _to_bf16_jax(m7["fc2_lat"])
    sin7_300 = jax.device_put(jnp.asarray(m7["signs_in"]))
    smid7_300 = jax.device_put(jnp.asarray(m7["signs_mid"]))

    l7_v6 = (
        _to_sharded_f32(c7["attn_mhc_fn"], None), _to_sharded_f32(c7["attn_mhc_s3"], None),
        _to_sharded_f32(c7["attn_mhc_b"], None), _to_sharded_bf16(c7["in_norm"], None),
        _to_sharded_bf16(d7["q_a"], None), _to_sharded_bf16(d7["q_a_norm"], None), _to_sharded_bf16(d7["q_b"], 0),
        _to_sharded_bf16(d7["kv_a"], None), _to_sharded_bf16(d7["kv_a_norm"], None), _to_sharded_bf16(d7["kv_b"], 0),
        _to_sharded_f32(d7["attn_sink"], 0), _to_sharded_f32(d7["vha_m"], 0),
        _to_sharded_bf16(d7["gate_proj"], 0), _to_sharded_bf16(d7["o_proj"], 1),
        _to_sharded_bf16(d7["idx_wk"], None), _to_sharded_bf16(d7["idx_kn_w"], None),
        _to_sharded_bf16(d7["idx_kn_b"], None), _to_sharded_bf16(d7["idx_wq_b"], 0),
        _to_sharded_bf16(d7["idx_w_proj"], None), _to_sharded_bf16(d7["fi_gate"], None),
        _to_sharded_f32(d7["fi_bias"], None),
        _to_sharded_f32(c7["mlp_mhc_fn"], None), _to_sharded_f32(c7["mlp_mhc_s3"], None),
        _to_sharded_f32(c7["mlp_mhc_b"], None), _to_sharded_bf16(c7["post_norm"], None),
        _to_sharded_f32(m7["router_w01"], None), _to_sharded_f32(m7["corr_bias"], None),
        _to_sharded_f32(m7["scale_param"], None), _to_sharded_bf16(m7["fc1_lat"], None),
        _to_sharded_bf16(m7["lat_norm"], None), _to_sharded_bf16(m7["fc2_lat"], None),
        _to_sharded_bf16(m7["sh_w1"], 0), _to_sharded_bf16(m7["sh_w3"], 0), _to_sharded_bf16(m7["sh_w2"], 1),
        q_ep8, sc_ep8, _to_sharded_f32(m7["signs_in"], None), _to_sharded_f32(m7["signs_mid"], None),
    )

    def _run_l07_300(r_dev, kv_t, pos_v, pad_m=None):
        r1, xm, pm2, cm2, tids, twts, hlat, nca, ncb = fns300["dsa_pre"](r_dev, *d7_pre_300, *kv_t, pos_v)
        sho = fns300["moe_shared"](xm, *sh7_300)
        x_rot = fns300["wht128"](hlat, sin7_300)
        y_routed = fns300["eval_routed_experts_xla"](
            x_rot, tids, twts, lambda eid: act_map7[eid], smid7_300, fns300["xla_expert_bf16"], pad_m=pad_m
        )
        out = fns300["moe_post"](r1, y_routed, ln7_300, fc2_7_300, sho, pm2, cm2)
        return out, tids, (nca, ncb)

    kv300 = _zero_dsa_kv_300()
    kvv6 = _zero_dsa_kv_v6()
    o300_seq, ov6_seq = [], []
    tid_matches_seq = 0
    for p in range(m_seq):
        r300 = jax.device_put(jnp.asarray(res_np[p : p + 1]))
        rv6 = v6e8.make_sharded_from_np(res_np[p : p + 1], devices, sh_rep, None)
        y300, tids300, kv300 = _run_l07_300(r300, kv300, jax.device_put(jnp.int32(p)), pad_m=1)
        yv6, *kvv6 = fns_v6["dsa_dec_bf16"](rv6, *l7_v6, *kvv6, jax.device_put(jnp.int32(p), sh_rep))
        tids_np = np.asarray(tids300)[0]
        if np.array_equal(tids_np, m7["active_eids"]):
            tid_matches_seq += 1
        o300_seq.append(np.asarray(y300))
        ov6_seq.append(np.asarray(yv6))
    l07_seq_cos = _cos_sim(np.concatenate(o300_seq, axis=0), np.concatenate(ov6_seq, axis=0))

    _, dsa_pf_v6 = fns_v6["make_prefill"](fns_v6["xla_proj_bf16"], use_int8=False, slice_m=16)
    y300_m16, tids300_m16, _ = _run_l07_300(r300_m16, _zero_dsa_kv_300(), jax.device_put(jnp.int32(0)), pad_m=16)
    yv6_m16, *_ = dsa_pf_v6(rv6_m16, *l7_v6, *_zero_dsa_kv_v6(), jax.device_put(jnp.int32(0), sh_rep))
    tids_m16_np = np.asarray(tids300_m16)
    l07_m16_tids_exact = int(np.sum([np.array_equal(row, m7["active_eids"]) for row in tids_m16_np]))
    l07_m16_cos = _cos_sim(np.asarray(y300_m16), np.asarray(yv6_m16))
    results["L07"] = {
        "seq_cos": l07_seq_cos,
        "seq_tids_exact_tokens": tid_matches_seq,
        "m16_cos": l07_m16_cos,
        "m16_tids_exact_tokens": l07_m16_tids_exact,
    }
    del d7_pre_300, l7_v6, q_ep8, sc_ep8, act_map7, kv300, kvv6, y300_m16, yv6_m16
    gc.collect()

    # ---- Final Contract + MultiMax Logits ----
    vocab = 256
    hc_fn = _rand_f32(rng, (4, 16384), 0.02)
    hc_sc = np.array([0.85], dtype=np.float32)
    hc_base = np.array([0.1, -0.2, 0.05, 0.3], dtype=np.float32)
    norm_w = _rand_bf16_u16(rng, (h,), 1.0)
    lm_w = _rand_bf16_u16(rng, (vocab, h), 0.05)
    mm_ranges = np.array([-2.0, 2.0, -5.0, 5.0], dtype=np.float32)
    mm_ts = np.array([-0.5, 0.25, -0.1, 0.1], dtype=np.float32)

    h_fin = fns300["final_norm"](
        r300_m16,
        jax.device_put(jnp.asarray(hc_fn)),
        jax.device_put(jnp.asarray(hc_sc)),
        jax.device_put(jnp.asarray(hc_base)),
        _to_bf16_jax(norm_w),
    )
    logits_300 = np.asarray(
        fns300["lm_head_logits_hbm"](
            h_fin,
            _to_bf16_jax(lm_w),
            jax.device_put(jnp.asarray(mm_ranges)),
            jax.device_put(jnp.asarray(mm_ts)),
        )
    )
    argmax_300 = np.asarray(
        fns300["lm_head_hbm"](
            h_fin,
            _to_bf16_jax(lm_w),
            jax.device_put(jnp.asarray(mm_ranges)),
            jax.device_put(jnp.asarray(mm_ts)),
        )
    )
    logits_v6 = np.asarray(
        fns_v6["final_lm_head_logits_tp8"](
            rv6_m16,
            _to_sharded_f32(hc_fn, None),
            _to_sharded_f32(hc_sc, None),
            _to_sharded_f32(hc_base, None),
            _to_sharded_bf16(norm_w, None),
            _to_sharded_bf16(lm_w, 0),
            _to_sharded_f32(mm_ranges, None),
            _to_sharded_f32(mm_ts, None),
        )
    )
    argmax_v6 = np.asarray(
        fns_v6["final_lm_head_tp8"](
            rv6_m16,
            _to_sharded_f32(hc_fn, None),
            _to_sharded_f32(hc_sc, None),
            _to_sharded_f32(hc_base, None),
            _to_sharded_bf16(norm_w, None),
            _to_sharded_bf16(lm_w, 0),
            _to_sharded_f32(mm_ranges, None),
            _to_sharded_f32(mm_ts, None),
        )
    )
    results["final"] = {
        "logits_cos": _cos_sim(logits_300, logits_v6),
        "argmax_exact": bool(np.array_equal(argmax_300, argmax_v6)),
    }
    return results


class Test300bBenchParity(unittest.TestCase):
    def test_cpu_portability_guards(self) -> None:
        stats = bench300.hbm_stats_gib()
        self.assertEqual(set(stats.keys()), {"in_use_gib", "peak_gib", "limit_gib"})
        lv8 = bench300.solve_lloyd_max_levels8()
        p_bf16, p_int8 = bench300.build_pallas_vmem_kernels(lv8, m_dim=64, vmem_mib=128)
        self.assertIsNone(p_bf16)
        self.assertIsNone(p_int8)

    def test_regression_guards_on_300b_script(self) -> None:
        path = os.path.join(_TPU_DIR, "ernie55_tpu_300b_bench.py")
        with open(path, "r", encoding="utf-8") as fh:
            src = fh.read()
        self.assertNotIn("router_w01[:512]", src)
        self.assertNotIn('einsum("mij,mjh->mih"', src)
        self.assertIn('einsum("mij,mih->mjh"', src)
        self.assertIn("load_hlut4_header_signs", src)
        self.assertIn("load_router_perm", src)
        self.assertIn("build_300b_layer_fns", src)
        self.assertIn('jax.default_backend() != "tpu"', src)
        self.assertIn("memory_stats() or {}", src)

    def test_header_wht128_signs_router_perm_and_v5e1_loader(self) -> None:
        rng = np.random.default_rng(42)
        h = bench300.K_HIDDEN
        with tempfile.TemporaryDirectory() as tmp:
            spine_dir = os.path.join(tmp, "packed_spine")
            exp_dir = os.path.join(tmp, "experts_hlut4")
            os.makedirs(spine_dir, exist_ok=True)
            os.makedirs(exp_dir, exist_ok=True)

            # router_perm.bin [43, 512]
            perm_tbl = np.broadcast_to(np.arange(512, dtype=np.uint16), (43, 512)).copy()
            perm_l1 = rng.permutation(512).astype(np.uint16)
            perm_tbl[1] = perm_l1
            with open(os.path.join(tmp, "router_perm.bin"), "wb") as fh:
                fh.write(struct.pack("<II", 0x50524D35, 43))
                fh.write(perm_tbl.astype("<u2").tobytes())

            # hlut4_layer_01.bin header with distinct signs_in & signs_inter
            s_in_u64 = rng.integers(0, 0xFFFFFFFFFFFFFFFF, size=(32,), dtype=np.uint64)
            s_mid_u64 = rng.integers(0, 0xFFFFFFFFFFFFFFFF, size=(32,), dtype=np.uint64)
            hdr = bytearray(4096)
            struct.pack_into("<8I", hdr, 0, 0x34483545, 1, 1, 512, 2048, 2048, 4096, 1)
            hdr[32:288] = s_in_u64.astype("<u8").tobytes()
            hdr[288:544] = s_mid_u64.astype("<u8").tobytes()
            bin1 = os.path.join(exp_dir, "hlut4_layer_01.bin")
            bin7 = os.path.join(exp_dir, "hlut4_layer_07.bin")
            with open(bin1, "wb") as fh:
                fh.write(hdr)
            with open(bin7, "wb") as fh:
                fh.write(hdr)

            # Minimal synthetic L01 (HCA) & L07 (DSA) safetensors
            rw_raw = _rand_f32(rng, (1024, 16), 0.1)
            rw_bf16 = _f32_to_bf16_u16(rw_raw)
            cb_raw = _rand_f32(rng, (512,), 0.2)
            sp_raw = rng.uniform(0.5, 1.5, size=(512,)).astype(np.float32)

            common_t = {
                "input_layernorm.weight": ("BF16", _rand_bf16_u16(rng, (8,), 1.0)),
                "post_attention_layernorm.weight": ("BF16", _rand_bf16_u16(rng, (8,), 1.0)),
                "attn_mhc.mapping_proj.weight": ("F32", _rand_f32(rng, (24, 16), 0.05)),
                "attn_mhc.hc_scale3": ("F32", np.array([0.8, 0.7, 0.9], dtype=np.float32)),
                "attn_mhc.bias": ("F32", _rand_f32(rng, (24,), 0.1)),
                "mlp_mhc.mapping_proj.weight": ("F32", _rand_f32(rng, (24, 16), 0.05)),
                "mlp_mhc.hc_scale3": ("F32", np.array([0.8, 0.7, 0.9], dtype=np.float32)),
                "mlp_mhc.bias": ("F32", _rand_f32(rng, (24,), 0.1)),
                "moe.router_w01": ("BF16", rw_bf16),
                "moe.corr_bias": ("F32", cb_raw),
                "moe.scale_param": ("F32", sp_raw),
                "moe.fc1_lat": ("BF16", _rand_bf16_u16(rng, (8, 8), 0.05)),
                "moe.fc2_lat": ("BF16", _rand_bf16_u16(rng, (8, 8), 0.05)),
                "moe.lat_norm": ("BF16", _rand_bf16_u16(rng, (8,), 1.0)),
                "moe.sh_w1": ("BF16", _rand_bf16_u16(rng, (8, 8), 0.05)),
                "moe.sh_w3": ("BF16", _rand_bf16_u16(rng, (8, 8), 0.05)),
                "moe.sh_w2": ("BF16", _rand_bf16_u16(rng, (8, 8), 0.05)),
            }
            l01_t = dict(common_t)
            l01_t.update({
                "attn.q_down": ("BF16", _rand_bf16_u16(rng, (8, 8), 0.05)),
                "attn.q_norm": ("BF16", _rand_bf16_u16(rng, (8,), 1.0)),
                "attn.q_up": ("BF16", _rand_bf16_u16(rng, (8, 8), 0.05)),
                "attn.kv_proj": ("BF16", _rand_bf16_u16(rng, (8, 8), 0.05)),
                "attn.kv_norm": ("BF16", _rand_bf16_u16(rng, (8,), 1.0)),
                "attn.comp_wkv": ("BF16", _rand_bf16_u16(rng, (8, 8), 0.05)),
                "attn.comp_wgate": ("BF16", _rand_bf16_u16(rng, (8, 8), 0.05)),
                "attn.comp_ape": ("F32", _rand_f32(rng, (16, 8), 0.1)),
                "attn.comp_norm": ("BF16", _rand_bf16_u16(rng, (8,), 1.0)),
                "attn.attn_sink": ("F32", _rand_f32(rng, (64,), 0.2)),
                "attn.vha_m": ("F32", _rand_f32(rng, (64, 64), 0.1)),
                "attn.gate_proj": ("BF16", _rand_bf16_u16(rng, (8, 8), 0.05)),
                "attn.o_proj": ("BF16", _rand_bf16_u16(rng, (8, 8), 0.05)),
                "attn.wo_a": ("BF16", _rand_bf16_u16(rng, (8, 1024, h), 0.02)),
            })
            _write_safetensors(os.path.join(spine_dir, "spine_layer_01.safetensors"), l01_t)

            l07_t = dict(common_t)
            l07_t.update({
                "attn.q_a": ("BF16", _rand_bf16_u16(rng, (8, 8), 0.05)),
                "attn.q_a_norm": ("BF16", _rand_bf16_u16(rng, (8,), 1.0)),
                "attn.q_b": ("BF16", _rand_bf16_u16(rng, (8, 8), 0.05)),
                "attn.kv_a": ("BF16", _rand_bf16_u16(rng, (8, 8), 0.05)),
                "attn.kv_a_norm": ("BF16", _rand_bf16_u16(rng, (8,), 1.0)),
                "attn.kv_b": ("BF16", _rand_bf16_u16(rng, (8, 8), 0.05)),
                "attn.attn_sink": ("F32", _rand_f32(rng, (64,), 0.2)),
                "attn.vha_m": ("F32", _rand_f32(rng, (64, 64), 0.1)),
                "attn.gate_proj": ("BF16", _rand_bf16_u16(rng, (8, 8), 0.05)),
                "attn.o_proj": ("BF16", _rand_bf16_u16(rng, (8, 8), 0.05)),
                "attn.idx_wk": ("BF16", _rand_bf16_u16(rng, (8, 8), 0.05)),
                "attn.idx_kn_w": ("BF16", _rand_bf16_u16(rng, (8,), 1.0)),
                "attn.idx_kn_b": ("BF16", _rand_bf16_u16(rng, (8,), 0.05)),
                "attn.idx_wq_b": ("BF16", _rand_bf16_u16(rng, (8, 8), 0.05)),
                "attn.idx_w_proj": ("BF16", _rand_bf16_u16(rng, (64, 8), 0.05)),
                "attn.flashindexer_gate": ("BF16", _rand_bf16_u16(rng, (64, 8), 0.05)),
                "attn.flashindexer_bias": ("F32", _rand_f32(rng, (64,), 0.2)),
            })
            _write_safetensors(os.path.join(spine_dir, "spine_layer_07.safetensors"), l07_t)

            rp = bench300.load_router_perm(tmp)
            assert rp is not None
            lw_v5_1 = bench300.load_spine_layer_300b(spine_dir, 1, is_v6e=False, router_perm_row=rp[1], expert_bin_path=bin1)
            lw_v5_7 = bench300.load_spine_layer_300b(spine_dir, 7, is_v6e=False, router_perm_row=rp[7], expert_bin_path=bin7)
            lw_v6_1 = bench300.load_spine_layer_300b(spine_dir, 1, is_v6e=True, router_perm_row=rp[1], expert_bin_path=bin1)

            # Tier 2 v5e1 keeps attn.wo_a on host while loading comp_ape/comp_norm/attn_sink/vha_m/idx_*/fi_bias
            self.assertIsNone(lw_v5_1["wo_a"])
            self.assertIsNotNone(lw_v5_1["wo_a_host"])
            self.assertEqual(lw_v5_1["wo_a_host"].shape, (8, 1024, h))
            self.assertEqual(lw_v5_1["wo_a_host"].dtype, np.uint16)
            for req in ("attn_sink", "vha_m", "comp_ape", "comp_norm"):
                self.assertIn(req, lw_v5_1)
            for req in ("attn_sink", "vha_m", "idx_w_proj", "idx_kn_w", "idx_kn_b", "fi_bias"):
                self.assertIn(req, lw_v5_7)

            self.assertIsNotNone(lw_v6_1["wo_a"])
            self.assertIsNone(lw_v6_1["wo_a_host"])

            # WHT128 signs match .bin header rather than synthetic SplitMix64
            np.testing.assert_array_equal(np.asarray(lw_v5_1["signs_in"]), bench300.signs_u64_to_f32(s_in_u64))
            np.testing.assert_array_equal(np.asarray(lw_v5_1["signs_mid"]), bench300.signs_u64_to_f32(s_mid_u64))

            # Router tensors converted to float32 and permuted by router_perm[1]
            self.assertEqual(lw_v5_1["router_w01"].dtype, jnp.float32)
            rw_f32 = (rw_bf16.astype(np.uint32) << np.uint32(16)).view(np.float32)
            idx = perm_l1.astype(np.int64)
            want_rw = np.concatenate([rw_f32[:512][idx], rw_f32[512:][idx]], axis=0)
            np.testing.assert_allclose(np.asarray(lw_v5_1["router_w01"]), want_rw, atol=1e-6)
            np.testing.assert_allclose(np.asarray(lw_v5_1["corr_bias"]), cb_raw[idx], atol=1e-6)
            np.testing.assert_allclose(np.asarray(lw_v5_1["scale_param"]), sp_raw[idx], atol=1e-6)

    def test_v5e1_host_lm_head_multimax_matches_hbm(self) -> None:
        rng = np.random.default_rng(77)
        fns = bench300.build_300b_layer_fns()
        h_u16 = _rand_bf16_u16(rng, (4, bench300.K_HIDDEN), 1.5)
        lm_u16 = _rand_bf16_u16(rng, (128, bench300.K_HIDDEN), 0.25)
        mm_ranges = np.array([-0.8, 0.8, -2.5, 2.5], dtype=np.float32)
        mm_ts = np.array([-0.5, 0.3, -0.2, 0.15], dtype=np.float32)

        h_dev = bench300.bf16_u16_to_jax(h_u16)
        lm_dev = bench300.bf16_u16_to_jax(lm_u16)
        want_logits = np.asarray(
            fns["lm_head_logits_hbm"](h_dev, lm_dev, jax.device_put(mm_ranges), jax.device_put(mm_ts))
        )
        want_ids = np.asarray(
            fns["lm_head_hbm"](h_dev, lm_dev, jax.device_put(mm_ranges), jax.device_put(mm_ts))
        )
        got_ids, got_logits = bench300.lm_head_multimax_host_batch(
            h_dev, lm_u16, mm_ranges, mm_ts, chunk=32, return_logits=True
        )
        self.assertGreaterEqual(_cos_sim(got_logits, want_logits), 0.999999)
        np.testing.assert_allclose(got_logits, want_logits, rtol=1e-3, atol=1e-3)
        np.testing.assert_array_equal(got_ids, want_ids)

    def test_l00_l01_l07_and_final_parity_vs_v6e8_cpu8(self) -> None:
        env = os.environ.copy()
        xla_flags = env.get("XLA_FLAGS", "")
        if "--xla_force_host_platform_device_count=" not in xla_flags:
            env["XLA_FLAGS"] = (xla_flags + " --xla_force_host_platform_device_count=8").strip()
        env["JAX_PLATFORMS"] = "cpu"
        env["PYTHONPATH"] = f"{_REPO_ROOT}{os.pathsep}{_TPU_DIR}"
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--worker"],
            env=env,
            text=True,
            capture_output=True,
            timeout=300,
        )
        self.assertEqual(proc.returncode, 0, msg=f"8-chip parity worker failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        marker = "PARITY_JSON:"
        payload_line = [ln for ln in proc.stdout.splitlines() if ln.startswith(marker)]
        self.assertTrue(payload_line, msg=f"Missing {marker} in worker output:\n{proc.stdout}")
        res = json.loads(payload_line[-1][len(marker):])

        self.assertGreaterEqual(res["L00"]["seq_cos"], 0.9999)
        self.assertGreaterEqual(res["L00"]["m16_cos"], 0.9999)
        self.assertGreaterEqual(res["L00"]["kv_cos"], 0.9999)
        self.assertGreaterEqual(res["L00"]["comp128_seq_cos"], 0.9999)
        self.assertGreaterEqual(res["L00"]["comp128_m16_cos"], 0.9999)
        self.assertGreaterEqual(res["L00"]["comp128_blk_cos"], 0.9999)

        self.assertEqual(res["L01"]["seq_tids_exact_tokens"], 16)
        self.assertEqual(res["L01"]["m16_tids_exact_tokens"], 16)
        self.assertGreaterEqual(res["L01"]["seq_cos"], 0.9999)
        self.assertGreaterEqual(res["L01"]["m16_cos"], 0.9999)

        self.assertEqual(res["L07"]["seq_tids_exact_tokens"], 16)
        self.assertEqual(res["L07"]["m16_tids_exact_tokens"], 16)
        self.assertGreaterEqual(res["L07"]["seq_cos"], 0.9999)
        self.assertGreaterEqual(res["L07"]["m16_cos"], 0.9999)

        self.assertGreaterEqual(res["final"]["logits_cos"], 0.99999)
        self.assertTrue(res["final"]["argmax_exact"])


if __name__ == "__main__":
    if "--worker" in sys.argv:
        out = _run_8chip_parity_worker()
        print("PARITY_JSON:" + json.dumps(out), flush=True)
        sys.exit(0)
    unittest.main()
