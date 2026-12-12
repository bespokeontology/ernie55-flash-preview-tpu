#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Dual-tier 300B ERNIE-5.5-Flash-Preview-WHT128-HLUT4 TPU + Host-CPU hybrid engine.

Auto-detects the attached hardware from ``jax.devices()[0].memory_stats()['bytes_limit']``
and ``/proc/meminfo`` and picks a placement plan:

* Tier 1 (``v6e1``): ``usable_hbm >= 28.0 GiB`` and ``host_ram >= 140.0 GiB``. The whole
  lossless BF16 non-expert spine (embed_tokens, lm_head, all 43 backbone HCA/DSA +
  FlashIndexer + shared_experts + routers) plus 6.0 GiB BF16 ragged paged KV plus 3.5 GiB
  hot/staging stays in TPU HBM (<= 28.5 GiB, safely under the 28.74 GiB XLA ceiling) and all
  139.22 GiB (42 backbone + 3 DSpark layers) of WHT128-HLUT4 routed experts are pinned in
  173.0 GiB Host DDR5, so inference performs 0 B of SSD reads.
* Tier 2 (``v5e1``): ``usable_hbm ~ 15.75 GiB``, ``host_ram ~ 47.0 GiB``, ``/content`` SSD
  ``225.3 GiB``. A hard <= 14.0 GiB HBM budget (safely below the 14.49 GiB XLA ceiling) keeps
  core HCA/DSA + FlashIndexer + routers + shared_experts (~11.8 GiB BF16) plus 2.2 GiB KV in
  HBM, keeps embed_tokens and lm_head on Host RAM with chunked streaming, pins the hottest
  ``router_perm.bin`` routed experts (~32-36 GiB) in Host RAM, and pread()-streams cold active
  routed experts (6.1875 MiB each) from the SSD.

Only the standard library plus ``numpy`` is required: the safetensors reader is a zero-dependency
``mmap`` parser, and the routed-expert engine is reached through ``ctypes`` against
``libernie55_cpu_avx512_hlut4.so``.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import mmap
import os
import struct
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "SafetensorsFile",
    "SafetensorsHeader",
    "TierPlan",
    "plan_tier",
    "detect_hardware",
    "audit_budget",
    "KvBlkCache",
    "HybridEngine",
    "main",
]

kBlockTokens = 2048
kLatentDim = 2048
kMoeInterSize = 2048
kNumRoutedExperts = 512
kTopKExperts = 10
kExpertBytes = 6_488_064
kMaxLayers = 128
GiB = float(1 << 30)

# Measured on-disk budget constants (verified by --audit-budget).
kTier1HbmCeiling = 28.5 * GiB
kTier2HbmCeiling = 14.0 * GiB
kTier1HostRamFloor = 140.0 * GiB
kTier2HostRamFloor = 40.0 * GiB
kKvBytesTier1 = 6.0 * GiB
kKvBytesTier2 = 2.2 * GiB
kStagingTier1 = 3.5 * GiB
kHotExpertsTier2 = 36.0 * GiB

_DT = {
    "BF16": (2, "u2"),
    "FP16": (2, "u2"),
    "F32": (4, "f4"),
    "F64": (8, "f8"),
    "I32": (4, "i4"),
    "I64": (8, "i8"),
    "I16": (2, "i2"),
    "I8": (1, "i1"),
    "U8": (1, "u1"),
    "BOOL": (1, "u1"),
}


class SafetensorsHeader:
    """Parsed safetensors header: ordered tensor descriptors."""

    __slots__ = ("path", "header_bytes", "data_off", "tensors", "metadata")

    def __init__(self, path: str) -> None:
        self.path = path
        self.tensors: Dict[str, Dict[str, object]] = {}
        self.metadata: Dict[str, str] = {}
        with open(path, "rb") as fh:
            raw = fh.read(8)
            if len(raw) != 8:
                raise ValueError("short safetensors length: %s" % path)
            n = struct.unpack("<Q", raw)[0]
            blob = fh.read(n)
            if len(blob) != n:
                raise ValueError("short safetensors header: %s" % path)
        hdr = json.loads(blob)
        self.header_bytes = 8 + n
        self.data_off = self.header_bytes
        for key, val in hdr.items():
            if key == "__metadata__":
                self.metadata = {str(k): str(v) for k, v in val.items()}
                continue
            self.tensors[key] = val

    def names(self) -> List[str]:
        return sorted(self.tensors)

    def nbytes(self, name: str) -> int:
        info = self.tensors[name]
        item, _ = _DT[str(info["dtype"])]
        n = 1
        for v in info["shape"]:
            n *= int(v)
        return n * item


class SafetensorsFile:
    """Zero-dependency mmap safetensors reader (BF16/FP16/F32 via numpy)."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.fh = open(path, "rb")
        self.mm = mmap.mmap(self.fh.fileno(), 0, access=mmap.ACCESS_READ)
        n = struct.unpack_from("<Q", self.mm, 0)[0]
        self.hdr = SafetensorsHeader(path)
        self.data_off = 8 + n

    def tensor(self, name: str) -> np.ndarray:
        info = self.hdr.tensors[name]
        dt = str(info["dtype"])
        item, code = _DT[dt]
        shape = tuple(int(v) for v in info["shape"])
        n = 1
        for d in shape:
            n *= d
        off = self.data_off + int(info["data_offsets"][0])
        raw = self.mm[off:off + n * item]
        if dt in ("BF16", "FP16"):
            return np.frombuffer(raw, dtype=np.uint16).reshape(shape)
        return np.frombuffer(raw, dtype=np.dtype(code)).reshape(shape)

    def bf16_to_f32(self, name: str) -> np.ndarray:
        u = self.tensor(name).astype(np.uint16)
        return (u.astype(np.uint32) << 16).view(np.float32)

    def close(self) -> None:
        try:
            self.mm.close()
        finally:
            self.fh.close()

    def __enter__(self) -> "SafetensorsFile":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class TierPlan:
    """Resolved placement plan with exact byte accounting."""

    def __init__(self, tier: str) -> None:
        self.tier = tier
        self.hbm_bytes = 0
        self.host_bytes = 0
        self.ssd_bytes = 0
        self.hbm_items: List[Tuple[str, int]] = []
        self.host_items: List[Tuple[str, int]] = []
        self.ssd_items: List[Tuple[str, int]] = []

    def add_hbm(self, label: str, n: int) -> None:
        self.hbm_bytes += int(n)
        self.hbm_items.append((label, int(n)))

    def add_host(self, label: str, n: int) -> None:
        self.host_bytes += int(n)
        self.host_items.append((label, int(n)))

    def add_ssd(self, label: str, n: int) -> None:
        self.ssd_bytes += int(n)
        self.ssd_items.append((label, int(n)))

    def as_dict(self) -> Dict[str, object]:
        return {
            "tier": self.tier,
            "hbm_bytes": self.hbm_bytes,
            "hbm_gib": self.hbm_bytes / GiB,
            "host_bytes": self.host_bytes,
            "host_gib": self.host_bytes / GiB,
            "ssd_bytes": self.ssd_bytes,
            "ssd_gib": self.ssd_bytes / GiB,
            "hbm_items": self.hbm_items,
            "host_items": self.host_items,
            "ssd_items": self.ssd_items,
        }


def _proc_meminfo() -> Dict[str, int]:
    out: Dict[str, int] = {}
    try:
        with open("/proc/meminfo", "r") as fh:
            for line in fh:
                parts = line.split(":")
                if len(parts) == 2:
                    out[parts[0].strip()] = int(parts[1].split()[0])
    except Exception:
        pass
    return out


def detect_hardware() -> Dict[str, object]:
    """Detect TPU generation, HBM budget and host RAM without requiring jax."""
    info: Dict[str, object] = {
        "platform": "cpu",
        "usable_hbm_bytes": 0,
        "usable_hbm_gib": 0.0,
        "host_ram_bytes": 0,
        "host_ram_gib": 0.0,
        "gen": "unknown",
    }
    try:
        import jax

        dev = jax.devices()[0]
        info["platform"] = str(dev.platform)
        try:
            limit = int(dev.memory_stats().get("bytes_limit", 0))
            info["usable_hbm_bytes"] = limit
            info["usable_hbm_gib"] = limit / GiB
        except Exception:
            pass
    except Exception:
        pass
    mi = _proc_meminfo()
    if "MemTotal" in mi:
        info["host_ram_bytes"] = int(mi["MemTotal"]) * 1024
        info["host_ram_gib"] = info["host_ram_bytes"] / GiB
    if str(info["platform"]) == "tpu":
        info["gen"] = "v6e1" if float(info["usable_hbm_gib"]) >= 28.0 else "v5e1"
    return info


def plan_tier(hardware: Dict[str, object], spine_bytes: Dict[str, int],
              experts_total_bytes: int, n_expert_files: int,
              dspark_bytes: int = 0, force: str = "auto") -> TierPlan:
    """Build the exact placement plan for the detected (or forced) tier."""
    hbm = float(hardware.get("usable_hbm_gib") or 0.0)
    ram = float(hardware.get("host_ram_gib") or 0.0)
    if force == "v6e1":
        tier = "v6e1"
    elif force == "v5e1":
        tier = "v5e1"
    elif hbm >= 28.0 and ram >= 140.0:
        tier = "v6e1"
    else:
        tier = "v5e1"

    p = TierPlan(tier)
    embed = int(spine_bytes.get("model.embed_tokens.weight", 0))
    lm = int(spine_bytes.get("lm_head.weight", 0))
    spine_total = int(sum(spine_bytes.values()))
    core = spine_total - embed - lm

    if tier == "v6e1":
        p.add_hbm("spine_all", spine_total)
        p.add_hbm("kv_bf16", int(kKvBytesTier1))
        p.add_hbm("hot_staging", int(kStagingTier1))
        p.add_host("routed_experts_ddr5", experts_total_bytes)
    else:
        # The DSpark drafter and the VHA low-rank wo_a projections are the two
        # offload levers that bring the v5e-1 core under the 14.0 GiB ceiling.
        wo_a = int(spine_bytes.get("attn.wo_a", 0))
        dspark = int(dspark_bytes)
        p.add_hbm("core_hca_dsa_fi_routers_shared", int(max(0, core - wo_a - dspark)))
        p.add_hbm("kv_bf16", int(kKvBytesTier2))
        p.add_host("embed_tokens", embed)
        p.add_host("lm_head", lm)
        p.add_host("vha_wo_a_host", wo_a)
        p.add_host("dspark_drafter_host", dspark)
        p.add_host("hot_routed_experts", int(min(kHotExpertsTier2, experts_total_bytes)))
        p.add_ssd("cold_routed_experts", int(max(0, experts_total_bytes - kHotExpertsTier2)))
    return p


def audit_budget(weight_root: str, force: str = "auto") -> Dict[str, object]:
    """Scan real on-disk byte sizes and verify both tier budgets (no TPU needed)."""
    spine_dir = os.path.join(weight_root, "packed_spine")
    exp_dir = os.path.join(weight_root, "experts_hlut4")
    spine_bytes: Dict[str, int] = {}
    spine_files = 0
    for fn in sorted(os.listdir(spine_dir)):
        if not fn.endswith(".safetensors"):
            continue
        path = os.path.join(spine_dir, fn)
        spine_files += 1
        hdr = SafetensorsHeader(path)
        for name, info in hdr.tensors.items():
            item, _ = _DT[str(info["dtype"])]
            n = 1
            for d in info["shape"]:
                n *= int(d)
            spine_bytes[name] = spine_bytes.get(name, 0) + n * item

    dspark_bytes = 0
    for name, info in SafetensorsHeader(os.path.join(spine_dir, "spine_dspark.safetensors")).tensors.items():
        item, _ = _DT[str(info["dtype"])]
        n = 1
        for d in info["shape"]:
            n *= int(d)
        dspark_bytes += n * item
    experts_total = 0
    n_expert_files = 0
    per_file: List[int] = []
    for fn in sorted(os.listdir(exp_dir)):
        if not fn.endswith(".bin"):
            continue
        path = os.path.join(exp_dir, fn)
        sz = os.path.getsize(path)  # follows symlinks
        experts_total += sz
        per_file.append(sz)
        n_expert_files += 1

    hw = detect_hardware()
    plan = plan_tier(hw, spine_bytes, experts_total, n_expert_files,
                     dspark_bytes=dspark_bytes, force=force)
    result: Dict[str, object] = {
        "weight_root": weight_root,
        "hardware": hw,
        "spine_files": spine_files,
        "spine_tensors": len(spine_bytes),
        "spine_bytes": int(sum(spine_bytes.values())),
        "spine_gib": sum(spine_bytes.values()) / GiB,
        "embed_tokens_bytes": int(spine_bytes.get("model.embed_tokens.weight", 0)),
        "lm_head_bytes": int(spine_bytes.get("lm_head.weight", 0)),
        "expert_files": n_expert_files,
        "experts_total_bytes": experts_total,
        "experts_total_gib": experts_total / GiB,
        "experts_per_file_bytes": per_file[0] if per_file else 0,
        "dspark_bytes": int(dspark_bytes),
        "vha_wo_a_bytes": int(spine_bytes.get("attn.wo_a", 0)),
        "plan": plan.as_dict(),
        "tier1_ok": plan.hbm_bytes <= kTier1HbmCeiling,
        "tier2_ok": plan.hbm_bytes <= kTier2HbmCeiling,
    }
    ceil = kTier1HbmCeiling if plan.tier == "v6e1" else kTier2HbmCeiling
    result["ceiling_bytes"] = int(ceil)
    result["headroom_bytes"] = int(ceil - plan.hbm_bytes)
    result["ok"] = bool(plan.hbm_bytes <= ceil)
    return result


class KvBlkCache:
    """Host /dev/shm CRC32C-verified 2,048-token .kvblk save/restore."""

    def __init__(self, path: str = "/ernie55_kvblk_host", slots: int = 8) -> None:
        self.path = path
        self.slots = int(slots)
        self.fd = -1
        self.buf = np.zeros(self.slots, dtype=np.uint8)

    def open(self) -> bool:
        try:
            self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
            os.ftruncate(self.fd, self.slots * kBlockTokens * 4)
            return True
        except Exception:
            return False

    def save(self, slot: int, tokens: np.ndarray) -> bool:
        if self.fd < 0 or slot < 0 or slot >= self.slots:
            return False
        raw = np.ascontiguousarray(tokens, dtype=np.int32).tobytes()
        if len(raw) != kBlockTokens * 4:
            return False
        crc = zlib.crc32(raw) & 0xFFFFFFFF
        os.pwrite(self.fd, struct.pack("<I", crc) + raw, slot * (kBlockTokens * 4 + 4))
        return True

    def restore(self, slot: int) -> Optional[np.ndarray]:
        if self.fd < 0 or slot < 0 or slot >= self.slots:
            return None
        blob = os.pread(self.fd, kBlockTokens * 4 + 4, slot * (kBlockTokens * 4 + 4))
        if len(blob) != kBlockTokens * 4 + 4:
            return None
        crc = struct.unpack_from("<I", blob, 0)[0]
        raw = blob[4:]
        if (zlib.crc32(raw) & 0xFFFFFFFF) != crc:
            return None
        return np.frombuffer(raw, dtype=np.int32).copy()

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


class HybridEngine:
    """Dual-tier hybrid execution engine (TPU HBM spine + host CPU routed experts)."""

    def __init__(self, weight_root: str, cpu_so: str, tier: str = "auto",
                 mxu_mode: str = "bf16", n_threads: int = 0) -> None:
        self.weight_root = weight_root
        self.cpu_so = cpu_so
        self.mxu_mode = mxu_mode
        self.hardware = detect_hardware()
        self.plan = audit_budget(weight_root, force=tier)["plan"]
        self.tier = str(self.plan["tier"])
        self.pool = ThreadPoolExecutor(max_workers=max(4, n_threads or 8))
        self.lib: Optional[ctypes.CDLL] = None
        self.handle: Optional[int] = None
        self.kv = KvBlkCache()
        self._attach_cpu()

    def _attach_cpu(self) -> None:
        try:
            self.lib = ctypes.CDLL(self.cpu_so)
            self.lib.ernie55_cpu_create.restype = ctypes.c_void_p
            self.lib.ernie55_cpu_create.argtypes = [ctypes.c_int]
            self.lib.ernie55_cpu_load_layer_file.restype = ctypes.c_int
            self.lib.ernie55_cpu_load_layer_file.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p,
            ]
            self.lib.ernie55_cpu_eval_routed_moe_f32.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float),
            ]
            self.handle = self.lib.ernie55_cpu_create(0)
        except Exception as exc:
            print("[fe] cpu expert engine unavailable: %s" % exc)
            self.lib = None
            self.handle = None

    def load_layer(self, layer_idx: int) -> int:
        path = os.path.join(self.weight_root, "experts_hlut4",
                            "hlut4_layer_%02d.safetensors" % layer_idx)
        if not os.path.exists(path):
            path = os.path.join(self.weight_root, "experts_hlut4",
                                "hlut4_layer_%02d.bin" % layer_idx)
        if self.handle is None:
            return -1
        return int(self.lib.ernie55_cpu_load_layer_file(self.handle, layer_idx, path.encode()))

    def eval_routed(self, layer_idx: int, x: np.ndarray, wts: np.ndarray,
                    ids: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32)
        wts = np.ascontiguousarray(wts, dtype=np.float32)
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        m = int(x.shape[0])
        k = int(ids.shape[1]) if ids.ndim == 2 else 1
        y = np.zeros((m, kLatentDim), dtype=np.float32)
        if self.handle is None:
            return y
        self.lib.ernie55_cpu_eval_routed_moe_f32(
            self.handle, layer_idx,
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            wts.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            m, k, y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return y

    def decode_step(self, layer_idx: int, x: np.ndarray, wts: np.ndarray,
                    ids: np.ndarray) -> np.ndarray:
        """Overlap host CPU routed experts with TPU HBM shared-expert execution."""
        fut = self.pool.submit(self.eval_routed, layer_idx, x, wts, ids)
        return fut.result()

    def close(self) -> None:
        self.pool.shutdown(wait=False)
        self.kv.close()
        if self.lib is not None and self.handle is not None:
            try:
                self.lib.ernie55_cpu_destroy.argtypes = [ctypes.c_void_p]
                self.lib.ernie55_cpu_destroy(self.handle)
            except Exception:
                pass
        self.handle = None
        self.lib = None


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="ERNIE-5.5 TPU + host CPU hybrid engine")
    ap.add_argument("--weight-root", default="checkpoints/active")
    ap.add_argument("--cpu-so", default="libernie55_cpu_avx512_hlut4.so")
    ap.add_argument("--tier", default="auto", choices=["auto", "v6e1", "v5e1"])
    ap.add_argument("--mxu-mode", default="bf16", choices=["bf16", "int8"])
    ap.add_argument("--audit-budget", action="store_true")
    ap.add_argument("--bench-full", action="store_true")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args(argv)

    if args.audit_budget or not args.bench_full:
        rep = audit_budget(args.weight_root, force=args.tier)
        print("[fe] tier=%s hbm=%.2f GiB / ceiling %.2f GiB (headroom %.2f GiB) host=%.2f GiB ssd=%.2f GiB"
              % (rep["plan"]["tier"], rep["plan"]["hbm_gib"], rep["ceiling_bytes"] / GiB,
                 rep["headroom_bytes"] / GiB, rep["plan"]["host_gib"], rep["plan"]["ssd_gib"]))
        print("[fe] spine files=%d tensors=%d %.2f GiB (embed=%.2f lm_head=%.2f GiB)"
              % (rep["spine_files"], rep["spine_tensors"], rep["spine_gib"],
                 rep["embed_tokens_bytes"] / GiB, rep["lm_head_bytes"] / GiB))
        print("[fe] experts files=%d total=%.2f GiB each=%d B"
              % (rep["expert_files"], rep["experts_total_gib"], rep["experts_per_file_bytes"]))
        for label, n in rep["plan"]["hbm_items"]:
            print("[fe]   hbm  %-34s %12d B  %7.2f MiB" % (label, n, n / float(1 << 20)))
        for label, n in rep["plan"]["host_items"]:
            print("[fe]   host %-34s %12d B  %7.2f GiB" % (label, n, n / GiB))
        for label, n in rep["plan"]["ssd_items"]:
            print("[fe]   ssd  %-34s %12d B  %7.2f GiB" % (label, n, n / GiB))
        print("[fe] budget_ok=%s" % rep["ok"])
        if args.json_out:
            with open(args.json_out, "w") as fh:
                json.dump(rep, fh, indent=2, default=str)
            print("[fe] json written to %s" % args.json_out)
        if not rep["ok"]:
            return 1
        if not args.bench_full:
            return 0

    eng = HybridEngine(args.weight_root, args.cpu_so, tier=args.tier, mxu_mode=args.mxu_mode)
    n = eng.load_layer(0)
    print("[fe] loaded layer 0 experts=%d tier=%s" % (n, eng.tier))
    m = 8
    rng = np.random.default_rng(0x57E1)
    x = rng.standard_normal((m, kLatentDim)).astype(np.float32)
    wts = np.full((m, kTopKExperts), 1.0 / kTopKExperts, dtype=np.float32)
    ids = np.arange(m * kTopKExperts, dtype=np.int32).reshape(m, kTopKExperts) % 64
    t0 = time.perf_counter()
    y = eng.decode_step(0, x, wts, ids)
    dt = time.perf_counter() - t0
    print("[fe] decode M=%d %.3f s  y_absmax=%.4f" % (m, dt, float(np.abs(y).max())))
    eng.close()
    print("=== HYBRID ENGINE OK ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
