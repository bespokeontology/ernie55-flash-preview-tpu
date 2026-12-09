#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""ERNIE 5.5 tokenizer compatible with HuggingFace tokenizer.json & chatv2p3.

Supports:
- Exact ordinary-text backend via ``tokenizers.Tokenizer`` (with ``added_tokens=[]``,
  ``post_processor=None``, ``padding=None``, ``truncation=None``) paired with
  source-aware segment encoding so user text cannot inject control tokens.
- Zero-dependency pure-Python ByteLevel BPE fallback implementing ERNIE's
  ``Digits`` + R2L 510/3-digit grouping + CJK/Kana isolation + Unicode class scan.
- Correct ``special_token_ids`` (``"special": true`` only, keeping
  ``<ernie:think>`` / ``<ernie:tool_call>`` / FIM tags visible on decode) and
  ``generation_config.json`` ``eos_token_id`` stop tokens (``{2, 8}``).
- Exact ERNIE chat renderer (``render_chat`` / ``encode_chat``) matching
  ``encoding_ernie.py`` (omitting ``reasoning_effort`` when ``enable_thinking=False``).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union
import unicodedata

try:
    from tokenizers import Tokenizer as _HFTokenizer
except ImportError:  # pragma: no cover - pure-Python fallback path
    _HFTokenizer = None

_ASCII_PUNCT = frozenset("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")


def _bytes_to_unicode() -> Dict[int, str]:
    """GPT-2 / ByteLevel BPE reversible byte-to-unicode table."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_BYTE_ENCODER = _bytes_to_unicode()
_BYTE_DECODER = {v: k for k, v in _BYTE_ENCODER.items()}


def _is_nd(ch: str) -> bool:
    return unicodedata.category(ch) == "Nd"


def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch).startswith("L")


def _is_mark(ch: str) -> bool:
    return unicodedata.category(ch).startswith("M")


def _is_punct_sym(ch: str) -> bool:
    return unicodedata.category(ch)[:1] in ("P", "S")


def _is_cjk_kana(ch: str) -> bool:
    return (
        ("\u4e00" <= ch <= "\u9fa5")
        or ("\u3040" <= ch <= "\u309f")
        or ("\u30a0" <= ch <= "\u30ff")
    )


def _split_r2l_groups(digits: str, group_size: int) -> List[str]:
    n = len(digits)
    if n <= group_size:
        return [digits]
    rem = n % group_size
    out: List[str] = []
    if rem:
        out.append(digits[:rem])
    for idx in range(rem, n, group_size):
        out.append(digits[idx : idx + group_size])
    return out


def _isolate_cjk_kana(text: str) -> List[str]:
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        flag = _is_cjk_kana(text[i])
        j = i + 1
        while j < n and _is_cjk_kana(text[j]) == flag:
            j += 1
        out.append(text[i:j])
        i = j
    return out


def _scan_unicode_pieces(text: str) -> List[str]:
    """Deterministic fallback matching ERNIE's 6-branch Unicode Split regex."""
    pieces: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        # 1. [!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~][A-Za-z]+
        if ch in _ASCII_PUNCT and i + 1 < n and text[i + 1].isascii() and text[i + 1].isalpha():
            j = i + 2
            while j < n and text[j].isascii() and text[j].isalpha():
                j += 1
            pieces.append(text[i:j])
            i = j
            continue

        # 2. [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
        if (
            ch not in ("\r", "\n")
            and not _is_letter(ch)
            and not _is_punct_sym(ch)
            and i + 1 < n
            and (_is_letter(text[i + 1]) or _is_mark(text[i + 1]))
        ):
            j = i + 2
            while j < n and (_is_letter(text[j]) or _is_mark(text[j])):
                j += 1
            pieces.append(text[i:j])
            i = j
            continue

        if _is_letter(ch) or _is_mark(ch):
            j = i + 1
            while j < n and (_is_letter(text[j]) or _is_mark(text[j])):
                j += 1
            pieces.append(text[i:j])
            i = j
            continue

        # 3. ?[\p{P}\p{S}]+[\r\n]*
        if ch == " " and i + 1 < n and _is_punct_sym(text[i + 1]):
            j = i + 2
            while j < n and _is_punct_sym(text[j]):
                j += 1
            while j < n and text[j] in ("\r", "\n"):
                j += 1
            pieces.append(text[i:j])
            i = j
            continue

        if _is_punct_sym(ch):
            j = i + 1
            while j < n and _is_punct_sym(text[j]):
                j += 1
            while j < n and text[j] in ("\r", "\n"):
                j += 1
            pieces.append(text[i:j])
            i = j
            continue

        # 4/5/6. Whitespace rules: \s*[\r\n]+ | \s+(?!\S) | \s+
        if ch.isspace():
            j = i + 1
            while j < n and text[j].isspace():
                j += 1
            last_nl = -1
            for k in range(i, j):
                if text[k] in ("\r", "\n"):
                    last_nl = k
            if last_nl >= i:
                pieces.append(text[i : last_nl + 1])
                i = last_nl + 1
            elif j < n and (j - i) > 1:
                pieces.append(text[i : j - 1])
                i = j - 1
            else:
                pieces.append(text[i:j])
                i = j
            continue

        # Isolated unmatched character (behavior="Isolated").
        pieces.append(ch)
        i += 1
    return pieces


def _pretokenize(text: str) -> List[str]:
    """Deterministic ERNIE pretokenizer: Digits -> R2L 510 -> R2L 3 -> CJK/Kana -> Unicode Split."""
    if not text:
        return []
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        is_dig = _is_nd(text[i])
        j = i + 1
        while j < n and _is_nd(text[j]) == is_dig:
            j += 1
        span = text[i:j]
        if is_dig:
            for chunk510 in _split_r2l_groups(span, 510):
                out.extend(_split_r2l_groups(chunk510, 3))
        else:
            for cjk_or_other in _isolate_cjk_kana(span):
                out.extend(_scan_unicode_pieces(cjk_or_other))
        i = j
    return out


def _get_pairs(word: Tuple[str, ...]) -> Set[Tuple[str, str]]:
    pairs: Set[Tuple[str, str]] = set()
    if len(word) < 2:
        return pairs
    prev = word[0]
    for ch in word[1:]:
        pairs.add((prev, ch))
        prev = ch
    return pairs


@dataclass(frozen=True)
class EncodeSegment:
    """Trusted vs untrusted text segment matching ERNIE's encoding_ernie.py."""

    text: str
    allow_special: bool = False
    assistant: bool = False


class ErnieTokenizer:
    """ERNIE 5.5 Flash Preview tokenizer (tokenizer.json + tokenizer_config.json)."""

    def __init__(
        self,
        vocab: Dict[str, int],
        merges: Sequence[Tuple[str, str]],
        added_tokens: Optional[Dict[str, int]] = None,
        bos_token: str = "<|ERNIE_BEGIN|>",
        eos_token: str = "<|ernie:im_end|>",
        pad_token: str = "<|ERNIE_PAD|>",
        unk_token: str = "<|unk|>",
        extra_stop_tokens: Sequence[str] = (
            "<|ERNIE_MASK|>",
            "<|ernie:im_end|>",
            "<|end_of_sentence|>",
            "</s>",
            "<|eot_id|>",
        ),
        special_tokens: Optional[Iterable[str]] = None,
        extra_stop_ids: Optional[Iterable[int]] = None,
        post_process_prefix_id: Optional[int] = None,
        ordinary_backend: Any = None,
    ) -> None:
        self.encoder: Dict[str, int] = dict(vocab)
        self.added_tokens: Dict[str, int] = dict(added_tokens or {})
        for tok, tid in self.added_tokens.items():
            self.encoder.setdefault(tok, tid)
        self.decoder: Dict[int, str] = {tid: tok for tok, tid in self.encoder.items()}
        self.bpe_ranks: Dict[Tuple[str, str], int] = {
            tuple(m): i for i, m in enumerate(merges)
        }
        self._bpe_cache: Dict[str, Tuple[str, ...]] = {}
        self._ordinary_backend = ordinary_backend
        self._added_ids_set: Set[int] = set(self.added_tokens.values())

        self.bos_token = bos_token
        self.eos_token = eos_token
        self.pad_token = pad_token
        self.unk_token = unk_token

        self.bos_token_id: Optional[int] = self.encoder.get(bos_token)
        self.eos_token_id: Optional[int] = self.encoder.get(eos_token)
        self.pad_token_id: Optional[int] = self.encoder.get(pad_token)
        self.unk_token_id: int = self.encoder.get(unk_token, 0)
        self.post_process_prefix_id: Optional[int] = post_process_prefix_id

        # Only added tokens marked special=True (plus configured bos/eos/pad/unk)
        # belong in special_token_ids so <ernie:think> etc. survive skip_special_tokens=True.
        if special_tokens is None:
            special_names = set(self.added_tokens.keys())
        else:
            special_names = set(special_tokens)
        self.special_token_ids: Set[int] = {
            self.added_tokens[t] for t in special_names if t in self.added_tokens
        }
        for tok in (bos_token, eos_token, pad_token, unk_token):
            if tok in self.encoder:
                self.special_token_ids.add(self.encoder[tok])

        self.stop_token_ids: Set[int] = set()
        if self.eos_token_id is not None:
            self.stop_token_ids.add(self.eos_token_id)
        for tok in extra_stop_tokens:
            if tok in self.encoder:
                self.stop_token_ids.add(self.encoder[tok])
        for tid in (extra_stop_ids or ()):
            self.stop_token_ids.add(int(tid))

        # Compile regex for added tokens (longest first).
        if self.added_tokens:
            escaped = sorted((re.escape(t) for t in self.added_tokens), key=len, reverse=True)
            self._added_re: Optional[re.Pattern[str]] = re.compile("|".join(escaped))
        else:
            self._added_re = None

    @property
    def vocab_size(self) -> int:
        return len(self.encoder)

    @classmethod
    def from_pretrained(cls, model_or_meta_dir: str) -> "ErnieTokenizer":
        """Load from a weight root or meta/ directory containing tokenizer.json."""
        candidates = [
            model_or_meta_dir,
            os.path.join(model_or_meta_dir, "meta"),
        ]
        tok_json = None
        tok_cfg = None
        gen_cfg = None
        for d in candidates:
            p = os.path.join(d, "tokenizer.json")
            if os.path.isfile(p):
                tok_json = p
                c = os.path.join(d, "tokenizer_config.json")
                if os.path.isfile(c):
                    tok_cfg = c
                g = os.path.join(d, "generation_config.json")
                if os.path.isfile(g):
                    gen_cfg = g
                break
        if tok_json is None:
            raise FileNotFoundError(f"tokenizer.json not found in {candidates}")
        return cls.from_files(tok_json, tok_cfg, generation_config_path=gen_cfg)

    @classmethod
    def from_files(
        cls,
        tokenizer_json_path: str,
        tokenizer_config_path: Optional[str] = None,
        generation_config_path: Optional[str] = None,
    ) -> "ErnieTokenizer":
        with open(tokenizer_json_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)

        if generation_config_path is None:
            cand_gen = os.path.join(os.path.dirname(tokenizer_json_path), "generation_config.json")
            if os.path.isfile(cand_gen):
                generation_config_path = cand_gen

        model = data.get("model", {})
        raw_vocab = model.get("vocab", {})
        vocab: Dict[str, int] = {str(k): int(v) for k, v in raw_vocab.items()}

        raw_merges = model.get("merges", [])
        merges: List[Tuple[str, str]] = []
        for item in raw_merges:
            if isinstance(item, str):
                parts = item.split(" ")
                if len(parts) == 2:
                    merges.append((parts[0], parts[1]))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                merges.append((str(item[0]), str(item[1])))

        added_tokens: Dict[str, int] = {}
        special_tokens: List[str] = []
        for entry in data.get("added_tokens", []):
            content = entry.get("content")
            tid = entry.get("id")
            if content is not None and tid is not None:
                c_str = str(content)
                added_tokens[c_str] = int(tid)
                # Preserve legacy synthetic JSONs without a "special" field as special=True,
                # while honoring explicit "special": false in ERNIE tokenizer.json.
                if bool(entry.get("special", "special" not in entry)):
                    special_tokens.append(c_str)

        bos_tok = "<|ERNIE_BEGIN|>"
        eos_tok = "<|ernie:im_end|>"
        pad_tok = "<|ERNIE_PAD|>"
        unk_tok = "<|unk|>"
        if tokenizer_config_path and os.path.isfile(tokenizer_config_path):
            with open(tokenizer_config_path, "r", encoding="utf-8") as fh:
                cfg = json.load(fh)
            for key, default in (
                ("bos_token", bos_tok),
                ("eos_token", eos_tok),
                ("pad_token", pad_tok),
                ("unk_token", unk_tok),
            ):
                val = cfg.get(key, default)
                if isinstance(val, dict):
                    val = val.get("content", default)
                if key == "bos_token" and val:
                    bos_tok = str(val)
                elif key == "eos_token" and val:
                    eos_tok = str(val)
                elif key == "pad_token" and val:
                    pad_tok = str(val)
                elif key == "unk_token" and val:
                    unk_tok = str(val)

        extra_stop_ids: List[int] = []
        if generation_config_path and os.path.isfile(generation_config_path):
            with open(generation_config_path, "r", encoding="utf-8") as fh:
                gen_cfg = json.load(fh)
            eos_cfg = gen_cfg.get("eos_token_id")
            if isinstance(eos_cfg, list):
                extra_stop_ids.extend(int(x) for x in eos_cfg)
            elif eos_cfg is not None:
                extra_stop_ids.append(int(eos_cfg))

        # Inspect post_processor TemplateProcessing leading single token (e.g. <|ERNIE_MASK|>).
        post_prefix_id: Optional[int] = None
        pp = data.get("post_processor") or {}
        if isinstance(pp, dict) and pp.get("type") == "TemplateProcessing":
            single = pp.get("single") or []
            if single and isinstance(single[0], dict) and "SpecialToken" in single[0]:
                sp_name = single[0]["SpecialToken"].get("id")
                if sp_name in added_tokens:
                    post_prefix_id = added_tokens[sp_name]
                elif sp_name in vocab:
                    post_prefix_id = vocab[sp_name]

        ordinary_backend = None
        if _HFTokenizer is not None and data.get("pre_tokenizer") is not None:
            try:
                ord_cfg = dict(data)
                ord_cfg["added_tokens"] = []
                ord_cfg["post_processor"] = None
                ord_cfg["padding"] = None
                ord_cfg["truncation"] = None
                ordinary_backend = _HFTokenizer.from_str(json.dumps(ord_cfg))
            except Exception:
                ordinary_backend = None

        return cls(
            vocab=vocab,
            merges=merges,
            added_tokens=added_tokens,
            bos_token=bos_tok,
            eos_token=eos_tok,
            pad_token=pad_tok,
            unk_token=unk_tok,
            special_tokens=special_tokens,
            extra_stop_ids=extra_stop_ids,
            post_process_prefix_id=post_prefix_id,
            ordinary_backend=ordinary_backend,
        )

    def _bpe(self, token: str) -> Tuple[str, ...]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = tuple(token)
        if len(word) <= 1:
            self._bpe_cache[token] = word
            return word
        pairs = _get_pairs(word)
        while pairs:
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word: List[str] = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                if j < len(word) - 1 and word[j + 1] == second:
                    new_word.append(first + second)
                    i = j + 2
                else:
                    new_word.append(word[j])
                    i = j + 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = _get_pairs(word)
        self._bpe_cache[token] = word
        return word

    def _encode_chunk(self, text: str) -> List[int]:
        if not text:
            return []
        if self._ordinary_backend is not None:
            enc_ids = list(self._ordinary_backend.encode(text, add_special_tokens=False).ids)
            if self._added_ids_set and not self._added_ids_set.isdisjoint(enc_ids):
                raise ValueError(
                    "Ordinary BPE backend produced an added-token ID; text isolation failed."
                )
            return enc_ids
        ids: List[int] = []
        for piece in _pretokenize(text):
            encoded_piece = "".join(_BYTE_ENCODER[b] for b in piece.encode("utf-8"))
            for bpe_tok in self._bpe(encoded_piece):
                ids.append(self.encoder.get(bpe_tok, self.unk_token_id))
        return ids

    def _encode_ordinary_batch(self, texts: List[str]) -> List[List[int]]:
        if not texts:
            return []
        if self._ordinary_backend is not None:
            out: List[List[int]] = []
            for enc in self._ordinary_backend.encode_batch(texts, add_special_tokens=False):
                run_ids = list(enc.ids)
                if self._added_ids_set and not self._added_ids_set.isdisjoint(run_ids):
                    raise ValueError(
                        "Ordinary BPE backend produced an added-token ID; text isolation failed."
                    )
                out.append(run_ids)
            return out
        return [self._encode_chunk(t) for t in texts]

    def encode_segments(self, segments: Iterable[EncodeSegment]) -> List[int]:
        """Compile trusted markers to added-token IDs and merge adjacent ordinary runs before BPE."""
        runs: List[Union[str, int]] = []
        buffer: List[str] = []

        def flush() -> None:
            if buffer:
                runs.append("".join(buffer))
                buffer.clear()

        for segment in segments:
            text = segment.text
            if segment.allow_special and self._added_re is not None:
                cursor = 0
                for match in self._added_re.finditer(text):
                    if match.start() > cursor:
                        buffer.append(text[cursor : match.start()])
                    flush()
                    runs.append(self.added_tokens[match.group()])
                    cursor = match.end()
                text = text[cursor:]
            if text:
                buffer.append(text)
        flush()

        texts = [r for r in runs if isinstance(r, str)]
        encoded_iter = iter(self._encode_ordinary_batch(texts))
        ids: List[int] = []
        for run in runs:
            if isinstance(run, int):
                ids.append(run)
            else:
                ids.extend(next(encoded_iter))
        return ids

    def encode_text(self, text: str, *, allow_special: bool = False) -> List[int]:
        """Encode raw text; safe ordinary-text mode is default."""
        return self.encode_segments([EncodeSegment(text, allow_special=allow_special)])

    def render_chat(
        self,
        prompt_or_messages: Union[str, Sequence[Dict[str, Any]]],
        *,
        enable_thinking: bool = True,
        reasoning_effort: str = "high",
        add_generation_prompt: bool = True,
    ) -> List[EncodeSegment]:
        """Render ERNIE chatv2p3 segments matching encoding_ernie.py."""
        if isinstance(prompt_or_messages, str):
            messages: List[Dict[str, Any]] = [{"role": "user", "content": prompt_or_messages}]
        else:
            messages = list(prompt_or_messages)
        if not messages:
            raise ValueError("Conversation must contain at least one message.")

        start = "<|ernie:im_start|>"
        end = "<|ernie:im_end|>"
        segs: List[EncodeSegment] = [
            EncodeSegment(f"<|ERNIE_MASK|>{start}system\n", allow_special=True)
        ]

        if messages[0].get("role") == "system":
            sys_content = str(messages[0].get("content") or "")
            segs.append(EncodeSegment("<ernie:system_setting>", allow_special=True))
            if sys_content:
                segs.append(EncodeSegment("\n", allow_special=True))
                segs.append(EncodeSegment(sys_content, allow_special=False))
            segs.append(EncodeSegment("\n</ernie:system_setting>\n", allow_special=True))

        segs.append(EncodeSegment("<ernie:global_setting>", allow_special=True))
        if enable_thinking:
            if reasoning_effort not in ("low", "medium", "high"):
                raise ValueError(
                    f"reasoning_effort must be 'low', 'medium', or 'high', got {reasoning_effort!r}"
                )
            segs.append(EncodeSegment("\nreasoning_effort=", allow_special=True))
            segs.append(EncodeSegment(reasoning_effort, allow_special=False))
        segs.append(EncodeSegment("\n</ernie:global_setting>" + end + "\n", allow_special=True))

        rendered_msgs: List[EncodeSegment] = []
        for idx, msg in enumerate(messages):
            role = msg.get("role")
            if role == "system" and idx == 0:
                continue
            content = str(msg.get("content") or "")
            if role in ("user", "system"):
                rendered_msgs.append(EncodeSegment(start + role + "\n", allow_special=True))
                if content:
                    rendered_msgs.append(EncodeSegment(content, allow_special=False))
                rendered_msgs.append(EncodeSegment(end + "\n", allow_special=True))
            elif role == "assistant":
                rendered_msgs.append(EncodeSegment(start + "assistant\n", allow_special=True))
                rendered_msgs.append(EncodeSegment("<ernie:think>", allow_special=True, assistant=True))
                reasoning = str(msg.get("reasoning_content") or "")
                if enable_thinking and reasoning.strip():
                    rendered_msgs.append(EncodeSegment(reasoning, allow_special=False, assistant=True))
                rendered_msgs.append(EncodeSegment("</ernie:think>", allow_special=True, assistant=True))
                if content:
                    rendered_msgs.append(EncodeSegment(content, allow_special=False, assistant=True))
                rendered_msgs.append(EncodeSegment(end, allow_special=True, assistant=True))
                rendered_msgs.append(EncodeSegment("\n", allow_special=True))
            else:
                raise ValueError(f"Unsupported chat role {role!r}")

        # _strip_newlines: strip leading/trailing newlines around message block before assistant prompt
        while rendered_msgs and rendered_msgs[-1].allow_special and rendered_msgs[-1].text.endswith("\n"):
            last = rendered_msgs.pop()
            trimmed = last.text.rstrip("\n")
            if trimmed:
                rendered_msgs.append(EncodeSegment(trimmed, allow_special=True, assistant=last.assistant))
        segs.extend(rendered_msgs)

        if add_generation_prompt:
            prefix = "<ernie:think>" if enable_thinking else "<ernie:think></ernie:think>"
            segs.append(EncodeSegment("\n" + start + "assistant\n" + prefix, allow_special=True))
        return segs

    def encode_chat(
        self,
        prompt_or_messages: Union[str, Sequence[Dict[str, Any]]],
        *,
        enable_thinking: bool = True,
        reasoning_effort: str = "high",
        add_generation_prompt: bool = True,
    ) -> List[int]:
        """Render ERNIE chatv2p3 segments and encode without post-processor prefix duplication."""
        return self.encode_segments(
            self.render_chat(
                prompt_or_messages,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                add_generation_prompt=add_generation_prompt,
            )
        )

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        allow_special: bool = True,
    ) -> List[int]:
        ids: List[int] = []
        if add_special_tokens:
            prefix_id = (
                self.post_process_prefix_id
                if self.post_process_prefix_id is not None
                else self.bos_token_id
            )
            if prefix_id is not None:
                ids.append(prefix_id)
        ids.extend(self.encode_text(text, allow_special=allow_special))
        return ids

    def decode(self, token_ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        byte_buf = bytearray()
        out_chunks: List[str] = []
        for tid in token_ids:
            tid_int = int(tid)
            if skip_special_tokens and tid_int in self.special_token_ids:
                continue
            tok = self.decoder.get(tid_int, "")
            if not tok:
                continue
            if tok in self.added_tokens:
                if byte_buf:
                    out_chunks.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                out_chunks.append(tok)
                continue
            for ch in tok:
                b = _BYTE_DECODER.get(ch)
                if b is not None:
                    byte_buf.append(b)
                else:
                    if byte_buf:
                        out_chunks.append(byte_buf.decode("utf-8", errors="replace"))
                        byte_buf.clear()
                    out_chunks.append(ch)
        if byte_buf:
            out_chunks.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(out_chunks)

    def is_stop_token(self, token_id: int) -> bool:
        return int(token_id) in self.stop_token_ids


def build_reference_byte_tokenizer() -> ErnieTokenizer:
    """Build a self-contained ByteLevel tokenizer for unit tests & fallback."""
    vocab: Dict[str, int] = {}
    for b in range(256):
        vocab[_BYTE_ENCODER[b]] = b
    added = {
        "<|unk|>": 256,
        "<|pad|>": 257,
        "<|begin_of_sentence|>": 258,
        "<|end_of_sentence|>": 259,
    }
    merges = [
        ("t", "h"),
        ("th", "e"),
        ("i", "n"),
        ("e", "r"),
        ("Ġ", "t"),
        ("Ġt", "he"),
    ]
    next_id = 260
    for a, b in merges:
        vocab[a + b] = next_id
        next_id += 1
    return ErnieTokenizer(
        vocab=vocab,
        merges=merges,
        added_tokens=added,
        bos_token="<|begin_of_sentence|>",
        eos_token="<|end_of_sentence|>",
        pad_token="<|pad|>",
        unk_token="<|unk|>",
    )


__all__ = ["EncodeSegment", "ErnieTokenizer", "build_reference_byte_tokenizer"]
