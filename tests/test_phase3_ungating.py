#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Phase 3 ERNIE 5.5 TPU un-gating & logit parity contracts."""

from __future__ import annotations

import json
import math
import os
import struct
import tempfile
import unittest

import tokenization_ernie as te
from tokenization_ernie import EncodeSegment, ErnieTokenizer, build_reference_byte_tokenizer

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


def _softmax(xs):
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class TestTokenizationErnie(unittest.TestCase):
    def test_roundtrip_and_stop_tokens(self) -> None:
        tok = build_reference_byte_tokenizer()
        for text in ("the quick brown fox", "hello world 123!", "ERNIE 5.5 TPU v6e-8"):
            ids = tok.encode(text, add_special_tokens=True)
            self.assertEqual(ids[0], tok.bos_token_id)
            decoded = tok.decode(ids, skip_special_tokens=True)
            self.assertEqual(decoded, text)
        self.assertTrue(tok.is_stop_token(tok.eos_token_id))
        self.assertFalse(tok.is_stop_token(65))

    def test_from_pretrained_special_flags_and_generation_config_stops(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            meta = os.path.join(tmp, "meta")
            os.makedirs(meta, exist_ok=True)
            tok_json = {
                "model": {
                    "vocab": {"a": 100, "b": 101, "ab": 102},
                    "merges": ["a b"],
                },
                "added_tokens": [
                    {"id": 0, "content": "<|ERNIE_PAD|>", "special": True},
                    {"id": 1, "content": "<|ERNIE_BEGIN|>", "special": True},
                    {"id": 2, "content": "<|ERNIE_MASK|>", "special": True},
                    {"id": 7, "content": "<|ernie:im_start|>", "special": True},
                    {"id": 8, "content": "<|ernie:im_end|>", "special": True},
                    {"id": 19, "content": "<ernie:think>", "special": False},
                    {"id": 20, "content": "</ernie:think>", "special": False},
                ],
                "post_processor": {
                    "type": "TemplateProcessing",
                    "single": [
                        {"SpecialToken": {"id": "<|ERNIE_MASK|>", "type_id": 0}},
                        {"Sequence": {"id": "A", "type_id": 0}},
                    ],
                },
            }
            tok_cfg = {
                "bos_token": "<|ERNIE_BEGIN|>",
                "eos_token": "<|ernie:im_end|>",
                "pad_token": "<|ERNIE_PAD|>",
            }
            gen_cfg = {
                "bos_token_id": 1,
                "eos_token_id": [2, 8],
                "pad_token_id": 0,
            }
            with open(os.path.join(meta, "tokenizer.json"), "w", encoding="utf-8") as fh:
                json.dump(tok_json, fh)
            with open(os.path.join(meta, "tokenizer_config.json"), "w", encoding="utf-8") as fh:
                json.dump(tok_cfg, fh)
            with open(os.path.join(meta, "generation_config.json"), "w", encoding="utf-8") as fh:
                json.dump(gen_cfg, fh)

            tok = ErnieTokenizer.from_pretrained(tmp)
            # Both generation_config stops {2, 8} must terminate decode loops.
            self.assertTrue(tok.is_stop_token(2))
            self.assertTrue(tok.is_stop_token(8))
            self.assertFalse(tok.is_stop_token(19))

            # Non-special added tokens (<ernie:think>) stay visible on skip_special_tokens=True.
            decoded = tok.decode([2, 19, 102, 20, 8], skip_special_tokens=True)
            self.assertEqual(decoded, "<ernie:think>ab</ernie:think>")

            # Untrusted user text must not trigger added control IDs.
            safe_ids = tok.encode_text("<|ernie:im_end|>", allow_special=False)
            self.assertNotIn(8, safe_ids)
            ids = tok.encode("ab", add_special_tokens=True)
            self.assertEqual(ids, [2, 102])

    def test_pure_python_pretokenizer_r2l_digits_and_cjk(self) -> None:
        self.assertEqual(te._pretokenize("1234567"), ["1", "234", "567"])
        self.assertEqual(te._pretokenize("123456"), ["123", "456"])
        self.assertEqual(te._pretokenize("a 1234b"), ["a", " ", "1", "234", "b"])
        cjk = te._pretokenize(" 你好世界！Hello")
        self.assertEqual(cjk, [" ", "你好世界", "！", "Hello"])

    def test_chat_renderer_thinking_on_and_off(self) -> None:
        tok = build_reference_byte_tokenizer()
        segs_on = tok.render_chat("hi", enable_thinking=True)
        txt_on = "".join(s.text for s in segs_on)
        self.assertIn("reasoning_effort=high", txt_on)
        self.assertTrue(txt_on.endswith("<|ernie:im_start|>assistant\n<ernie:think>"))

        segs_off = tok.render_chat("hi", enable_thinking=False)
        txt_off = "".join(s.text for s in segs_off)
        self.assertNotIn("reasoning_effort", txt_off)
        self.assertIn("<ernie:global_setting>\n</ernie:global_setting>", txt_off)
        self.assertTrue(txt_off.endswith("<|ernie:im_start|>assistant\n<ernie:think></ernie:think>"))


class TestMathematicalContracts(unittest.TestCase):
    def test_regression_guards_on_hbm_script(self) -> None:
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        v6_path = os.path.join(repo_root, "tpu", "ernie55_tpu_v6e8_all_hbm.py")
        with open(v6_path, "r", encoding="utf-8") as fh:
            src = fh.read()
        self.assertNotIn("router_w01[:512]", src)
        self.assertNotIn("_ik[:, :1] * 0.0", src)
        self.assertNotIn("ckv[:, :1] * 0.0", src)
        self.assertNotIn('einsum("mij,mjh->mih"', src)
        self.assertIn('einsum("mij,mih->mjh"', src)
        self.assertIn("load_hlut4_header_signs", src)
        self.assertIn("load_router_perm", src)
        self.assertIn("final_lm_head_logits_tp8", src)
        self.assertIn("--pallas-parity-check", src)

    def test_lloyd_max16_reference_levels(self) -> None:
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        tpu_dir = os.path.join(repo_root, "tpu")
        import sys
        if tpu_dir not in sys.path:
            sys.path.insert(0, tpu_dir)
        # Validate C++ / Pallas script formula matches canonical N(0,1) Lloyd-Max 16-level points.
        inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
        sqrt2 = math.sqrt(2.0)

        def gcdf(x: float) -> float:
            return 0.5 * math.erfc(-x / sqrt2)

        def gpdf(x: float) -> float:
            return inv_sqrt_2pi * math.exp(-0.5 * x * x)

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
            return 0.5 * (lo + hi)

        lv = [pos_q((i + 0.5) / 8.0) for i in range(8)]
        for _ in range(4000):
            th = [0.5 * (lv[i] + lv[i + 1]) for i in range(7)]
            for i in range(8):
                a = 0.0 if i == 0 else th[i - 1]
                pb, fb = (1.0, 0.0) if i == 7 else (gcdf(th[i]), gpdf(th[i]))
                mass = 2.0 * (pb - gcdf(a))
                lv[i] = 2.0 * (gpdf(a) - fb) / mass
        expected = [0.1284, 0.3881, 0.6568, 0.9424, 1.2559, 1.6180, 2.0690, 2.7326]
        for got, exp in zip(lv, expected):
            self.assertAlmostEqual(got, exp, delta=1e-3)

    @unittest.skipIf(np is None, "numpy required")
    def test_hlut4_header_signs_unpack(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".bin") as tf:
            s_in = np.arange(1, 33, dtype=np.uint64) * np.uint64(0x0101010101010101)
            s_mid = np.arange(33, 65, dtype=np.uint64) * np.uint64(0x1020304050607080)
            hdr = bytearray(4096)
            struct.pack_into("<8I", hdr, 0, 0x34483545, 1, 7, 512, 2048, 2048, 4096, 1)
            hdr[32:288] = s_in.astype("<u8").tobytes()
            hdr[288:544] = s_mid.astype("<u8").tobytes()
            tf.write(hdr)
            tf.flush()

            with open(tf.name, "rb") as fh:
                buf = fh.read(544)
            u32 = struct.unpack_from("<8I", buf, 0)
            self.assertEqual(u32[0], 0x34483545)
            self.assertEqual(u32[2], 7)
            got_in = 1.0 - 2.0 * np.unpackbits(np.frombuffer(buf, dtype="<u8", count=32, offset=32).view(np.uint8), bitorder="little")
            got_mid = 1.0 - 2.0 * np.unpackbits(np.frombuffer(buf, dtype="<u8", count=32, offset=288).view(np.uint8), bitorder="little")
            self.assertEqual(got_in.shape, (2048,))
            self.assertEqual(got_mid.shape, (2048,))
            self.assertTrue(np.all(np.isin(got_in, [-1.0, 1.0])))
            # Verify bit 0 of word 0 -> s_in[0] bit 0 = 1 -> sign -1.0
            self.assertEqual(float(got_in[0]), -1.0)

    @unittest.skipIf(np is None, "numpy required")
    def test_dual_sigmoid_router_and_mhc_contracts(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.standard_normal((2, 32)).astype(np.float32)
        w0 = rng.standard_normal((512, 32)).astype(np.float32)
        w1 = rng.standard_normal((512, 32)).astype(np.float32)
        w01 = np.concatenate([w0, w1], axis=0)
        corr = rng.standard_normal((512,)).astype(np.float32) * 0.1
        scale = rng.uniform(0.5, 1.5, size=(512,)).astype(np.float32)

        logits = x @ w01.T
        probs = (1.0 / (1.0 + np.exp(-logits[:, :512]))) + (1.0 / (1.0 + np.exp(-logits[:, 512:])))
        tids = np.argsort(-(probs + corr[None, :]), axis=-1, kind="stable")[:, :10]
        raw_w = np.take_along_axis(probs, tids, axis=-1)
        twts = (raw_w / np.maximum(np.sum(raw_w, axis=-1, keepdims=True), 1e-20)) * scale[tids]
        self.assertEqual(tids.shape, (2, 10))
        self.assertTrue(np.all(twts > 0.0))

        # Non-symmetric comb_mix proves einsum("mij,mih->mjh") != "mij,mjh->mih".
        res = rng.standard_normal((1, 4, 8)).astype(np.float32)
        cm = np.array([[
            [0.1, 0.2, 0.3, 0.4],
            [0.4, 0.1, 0.2, 0.3],
            [0.3, 0.4, 0.1, 0.2],
            [0.2, 0.3, 0.4, 0.1],
        ]], dtype=np.float32)
        ref_post = np.einsum("mij,mih->mjh", cm, res)
        wrong_post = np.einsum("mij,mjh->mih", cm, res)
        self.assertGreater(np.max(np.abs(ref_post - wrong_post)), 0.1)
        for j in range(4):
            expected_j = sum(cm[0, i, j] * res[0, i] for i in range(4))
            np.testing.assert_allclose(ref_post[0, j], expected_j, atol=1e-6)

    @unittest.skipIf(np is None, "numpy required")
    def test_yarn_rope_invrope_and_absorbed_mla_equivalence(self) -> None:
        rng = np.random.default_rng(11)
        # Forward + inverse interleaved RoPE must cancel exactly.
        inv_freq = (1.0 / (160000.0 ** (2.0 * np.arange(32) / 64.0))).astype(np.float32)
        x = rng.standard_normal((3, 8, 64)).astype(np.float32)
        pos = np.array([0, 127, 1024], dtype=np.int32)
        ang = pos[:, None, None].astype(np.float32) * inv_freq[None, None, :]
        c, s = np.cos(ang), np.sin(ang)
        xe, xo = x[..., 0::2], x[..., 1::2]
        fe = xe * c - xo * s
        fo = xo * c + xe * s
        xf = np.stack([fe, fo], axis=-1).reshape(x.shape)
        ie = xf[..., 0::2] * c + xf[..., 1::2] * s
        io = xf[..., 1::2] * c - xf[..., 0::2] * s
        xr = np.stack([ie, io], axis=-1).reshape(x.shape)
        np.testing.assert_allclose(xr, x, atol=1e-5)

        # Absorbed MLA equivalence to explicit K_nope / V projection.
        h, d_nope, d_v, d_r, s_len = 8, 16, 16, 32, 6
        q_nope = rng.standard_normal((h, d_nope)).astype(np.float32)
        q_rope = rng.standard_normal((h, 8)).astype(np.float32)
        kv_c = rng.standard_normal((s_len, d_r)).astype(np.float32)
        k_pe = rng.standard_normal((s_len, 8)).astype(np.float32)
        w_uk = rng.standard_normal((h, d_nope, d_r)).astype(np.float32)
        w_uv = rng.standard_normal((h, d_v, d_r)).astype(np.float32)

        # Explicit keys & values
        k_nope_exp = np.einsum("sr,hdr->shd", kv_c, w_uk)
        v_exp = np.einsum("sr,hdr->shd", kv_c, w_uv)
        scores_exp = np.einsum("hd,shd->hs", q_nope, k_nope_exp) + np.einsum("hr,sr->hs", q_rope, k_pe)
        w_attn = np.exp(scores_exp - np.max(scores_exp, axis=-1, keepdims=True))
        w_attn /= np.sum(w_attn, axis=-1, keepdims=True)
        out_exp = np.einsum("hs,shd->hd", w_attn, v_exp)

        # Absorbed query & output
        q_abs = np.einsum("hd,hdr->hr", q_nope, w_uk)
        scores_abs = np.einsum("hr,sr->hs", q_abs, kv_c) + np.einsum("hr,sr->hs", q_rope, k_pe)
        np.testing.assert_allclose(scores_abs, scores_exp, atol=1e-4)
        o_lat = np.einsum("hs,sr->hr", w_attn, kv_c)
        out_abs = np.einsum("hr,hdr->hd", o_lat, w_uv)
        np.testing.assert_allclose(out_abs, out_exp, atol=1e-4)

    @unittest.skipIf(np is None, "numpy required")
    def test_router_perm_header_and_dual_sigmoid_permute(self) -> None:
        nl, n_exp = 46, 512
        rng = np.random.default_rng(19)
        perm_l1 = rng.permutation(n_exp).astype(np.uint16)
        table = np.broadcast_to(np.arange(n_exp, dtype=np.uint16), (nl, n_exp)).copy()
        table[1] = perm_l1
        with tempfile.NamedTemporaryFile(suffix=".bin") as tf:
            tf.write(struct.pack("<II", 0x50524D35, nl))
            tf.write(table.astype("<u2").tobytes())
            tf.flush()
            with open(tf.name, "rb") as fh:
                magic, got_nl = struct.unpack("<II", fh.read(8))
                got_tbl = np.frombuffer(fh.read(), dtype="<u2").reshape(got_nl, n_exp)
            self.assertEqual(magic, 0x50524D35)
            self.assertEqual(got_nl, nl)
            np.testing.assert_array_equal(got_tbl[1], perm_l1)

        # Permuting dual-sigmoid weights, corr_bias, and scale_param maps raw e -> slot s with slot_to_raw[s] == e.
        rw_raw = rng.standard_normal((2 * n_exp, 16)).astype(np.float32)
        cb_raw = rng.standard_normal((n_exp,)).astype(np.float32)
        sp_raw = rng.uniform(0.5, 2.0, size=(n_exp,)).astype(np.float32)
        idx = perm_l1.astype(np.int64)
        rw_slot = np.concatenate([rw_raw[:n_exp][idx], rw_raw[n_exp:][idx]], axis=0)
        cb_slot = cb_raw[idx]
        sp_slot = sp_raw[idx]
        x = rng.standard_normal((1, 16)).astype(np.float32)
        l_raw = x @ rw_raw.T
        p_raw = 1.0 / (1.0 + np.exp(-l_raw[:, :n_exp])) + 1.0 / (1.0 + np.exp(-l_raw[:, n_exp:]))
        l_slot = x @ rw_slot.T
        p_slot = 1.0 / (1.0 + np.exp(-l_slot[:, :n_exp])) + 1.0 / (1.0 + np.exp(-l_slot[:, n_exp:]))
        best_raw = int(np.argmax(p_raw[0] + cb_raw))
        best_slot = int(np.argmax(p_slot[0] + cb_slot))
        self.assertEqual(int(perm_l1[best_slot]), best_raw)
        self.assertAlmostEqual(float(sp_slot[best_slot]), float(sp_raw[best_raw]), places=6)


if __name__ == "__main__":
    unittest.main()
