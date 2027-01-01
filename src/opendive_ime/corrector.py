"""Fast local auto-correction for voice transcripts.

Two local backends (both optional, model paths fully configurable, no bundled weights):
  1. `csc`  — MacBERT4CSC ONNX on Intel NPU via OpenVINO (~20–60 ms, tiny BERT model).
  2. `llm`  — any GGUF chat model via local llama-server (OpenVINO NPU/GPU), guarded
              by strict similarity validation so it only fixes, never rewrites.
Rule-based cleanup (fillers, stutters, punctuation, user dictionary) always runs first.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from opendive_ime.config import ImeConfig, cache_root, state_dir

logger = logging.getLogger(__name__)

_CJK_RANGES = ((0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0xF900, 0xFAFF), (0x20000, 0x2A6DF))
_CJK_PUNCT = "，。！？、；：""''（）【】《》〈〉—…·～"
_NEEDS_NO_SPACE = set("，。！？、；：,.!?;:）】》”’)]}…")


def is_cjk(ch: str) -> bool:
    if not ch:
        return False
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in _CJK_RANGES)


def _is_punct(ch: str) -> bool:
    return unicodedata.category(ch).startswith("P") or ch in _CJK_PUNCT


# ---------------------------------------------------------------------------
# Rule-based normalizer
# ---------------------------------------------------------------------------

_LEAD_FILLER_RE = re.compile(
    r"^(?:(?:嗯+|呃+|额+|啊+|哦+|噢+|哎+|诶+|那个|这个|就是|然后|um+|uh+|er+|ah+|well)[，,、\s]*)+",
    re.IGNORECASE,
)
_FILLER_ONLY_RE = re.compile(
    r"^(?:嗯+|呃+|额+|啊+|哦+|噢+|哎+|诶+|嗯哼|那个+|这个+|就是+|然后+|好的?|ok|okay|um+|uh+|ah+|er+)[，,。！？!?.、\s]*$",
    re.IGNORECASE,
)
_STUTTER_RE = re.compile(
    r"(我|你|他|她|它|咱|我们|你们|他们|这个|那个|就是|然后|的|了|是|就|在|和|跟|把|给|要|想|说|一个|一下)\1+"
)
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
# CJK ideographs + Japanese kana + Japanese iteration/prolonged marks: no word spaces.
_JP_CJK_CHARS = r"\u3040-\u30ff\u31f0-\u31ff\uff65-\uff9f\u3400-\u4dbf\u4e00-\u9fff々〆ヵヶー"
_CJK_SPACE_RE = re.compile(rf"(?<=[{_JP_CJK_CHARS}])\s+(?=[{_JP_CJK_CHARS}])")
_JP_PUNCT_SPACE_RE = re.compile(rf"(?<=[。、！？…])\s+(?=[{_JP_CJK_CHARS}])")


def normalize_ja_spacing(text: str) -> str:
    """Remove word-separating spaces inside Japanese/CJK runs (SenseVoice adds token spaces)."""
    s = _CJK_SPACE_RE.sub("", text or "")
    return _JP_PUNCT_SPACE_RE.sub("", s)
_DUP_PUNCT_RE = re.compile(r"([，。！？、；：,!?;:])\1+")
_TRAILING_COMMA_RE = re.compile(r"[，,、；;:：]\s*$")


def parse_dictionary(raw: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for line in (raw or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        for sep in ("=>", "->", "＝>", "="):
            if sep in line:
                src, dst = line.split(sep, 1)
                src, dst = src.strip(), dst.strip()
                if src:
                    pairs.append((src, dst))
                break
    # Longest first so multi-word terms win over substrings
    pairs.sort(key=lambda p: len(p[0]), reverse=True)
    return pairs


def _apply_dictionary(text: str, pairs: list[tuple[str, str]]) -> str:
    out = text
    for src, dst in pairs:
        if src and src in out:
            out = out.replace(src, dst)
    return out


def apply_rules(text: str, cfg: ImeConfig | None = None) -> str:
    """Conservative cleanup: fillers, stutters, spacing, punctuation, user dictionary."""
    t = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not t:
        return ""
    # Normalize full-width space and collapse whitespace (keep newlines if any)
    t = t.replace("\u3000", " ").replace("\u00a0", " ")
    t_lines = []
    for line in t.split("\n"):
        s = _MULTI_SPACE_RE.sub(" ", line).strip()
        s = normalize_ja_spacing(s)
        s = re.sub(r"\s+([，。！？、；：,.!?;:])", r"\1", s)
        t_lines.append(s)
    t = "\n".join(x for x in t_lines).strip()

    if _FILLER_ONLY_RE.match(t):
        return ""

    # Only strip hesitation fillers at the very beginning when real content follows
    m = _LEAD_FILLER_RE.match(t)
    if m and m.end() < len(t):
        rest = t[m.end() :].lstrip("，,、 ")
        if len(re.sub(r"[\W_]+", "", rest)) >= 2:
            t = rest

    # Collapse stutters like "我我我" / "然后然后"
    t = _STUTTER_RE.sub(r"\1", t)
    # Light duplicate punctuation cleanup
    t = _DUP_PUNCT_RE.sub(r"\1", t)
    # Trailing comma/semicolon of a finished utterance -> full stop
    if _TRAILING_COMMA_RE.search(t):
        t = _TRAILING_COMMA_RE.sub("。", t)
    # Capitalize first ASCII letter
    if t and "a" <= t[0] <= "z":
        t = t[0].upper() + t[1:]
    t = re.sub(r"\bi\b", "I", t)

    if cfg is not None:
        t = _apply_dictionary(t, parse_dictionary(cfg.correction_dictionary))
    return t.strip()


# ---------------------------------------------------------------------------
# Auto punctuation (lightweight rules; final trailing punctuation is stripped at commit/final)
# ---------------------------------------------------------------------------

_PUNCT_CHARS = "，。！？；：、,.!?;:"
_PUNCT_SET = set(_PUNCT_CHARS)
_CLOSING_QUOTES = "”’」』）》】\")'"
_TRAILING_PUNCT_RE = re.compile(r"[，。！？；：、,.!?;:]+([" + re.escape(_CLOSING_QUOTES) + r"]*)$")
_ZH_CONJUNCTIONS = (
    "但是", "不过", "可是", "然而", "所以", "因此", "因为", "如果", "假如",
    "虽然", "尽管", "而且", "并且", "然后", "接着", "于是", "另外", "此外",
    "首先", "其次", "总之", "比如", "例如", "也就是说", "换句话说", "否则", "不然",
)
_ZH_CONJ_RE = re.compile("|".join(sorted((re.escape(x) for x in _ZH_CONJUNCTIONS), key=len, reverse=True)))
_ZH_INTERJ_RE = re.compile(r"(^|[，。！？；：、,.!?;:\s])(好吧|行吧|嗯|呃|哎|诶)(?=[^\s，。！？；：,.!?;:])")
_EN_CONJ_RE = re.compile(
    r"(?<=\S)(\s+)(but|because|although|though|however|therefore|otherwise|meanwhile|besides|for example|for instance|so)\b",
    re.IGNORECASE,
)
_EN_INTERJ_RE = re.compile(r"(^|[.!?]\s+)(Well|Okay|OK|Alright|Actually|Basically|Honestly)\b(?!\s*,)\s+", re.IGNORECASE)
_CJK_RE = re.compile(r"[\u3400-\u9fff]")


def split_trailing_punctuation(text: str) -> tuple[str, str]:
    """Split trailing punctuation (keeping closing quotes) from text: ('你好', '。')."""
    s = (text or "").rstrip()
    if not s:
        return "", ""
    m = _TRAILING_PUNCT_RE.search(s)
    if not m:
        return s, ""
    matched = m.group(0)
    closers = m.group(1) or ""
    punc = matched[: len(matched) - len(closers)] if closers else matched
    body = (s[: m.start()] + closers).rstrip()
    return body, punc


def strip_final_punctuation(text: str) -> str:
    body, _punc = split_trailing_punctuation(text)
    return body


def _insert_zh_conjunction_commas(text: str) -> str:
    insert_positions: list[int] = []
    for m in _ZH_CONJ_RE.finditer(text):
        i, j = m.start(), m.end()
        if i <= 0:
            continue
        marker = m.group(0)
        if text[i - 1] in _PUNCT_SET or text[i - 1].isspace():
            continue
        if marker == "不过" and j < len(text) and text[j] in "去来":
            continue
        prev_punct = max(text.rfind(ch, 0, i) for ch in _PUNCT_CHARS)
        seg = text[prev_punct + 1 : i].strip()
        # require a real preceding clause (avoid false splits inside short phrases)
        if len(seg) < 2:
            continue
        insert_positions.append(i)
    if not insert_positions:
        return text
    out: list[str] = []
    last = 0
    for pos in sorted(set(insert_positions)):
        out.append(text[last:pos])
        out.append("，")
        last = pos
    out.append(text[last:])
    return "".join(out)


def _insert_zh_interjection_commas(text: str) -> str:
    # insert a comma after discourse particles like 好吧/嗯/呃 when followed by content
    out: list[str] = []
    last = 0
    for m in _ZH_INTERJ_RE.finditer(text):
        pre = m.group(1)
        word = m.group(2)
        tail_len = len(text[m.end() :].strip())
        if tail_len < 2:
            continue
        out.append(text[last : m.end()])
        out.append("，")
        last = m.end()
    if not out:
        return text
    out.append(text[last:])
    return "".join(out)


def _insert_en_conjunction_commas(text: str) -> str:
    out: list[str] = []
    last = 0
    for m in _EN_CONJ_RE.finditer(text):
        ws, word = m.group(1), m.group(2)
        prefix = text[: m.start()]
        prev_char = prefix.rstrip()[-1:] if prefix.rstrip() else ""
        if not prev_char or prev_char in _PUNCT_SET:
            continue
        # avoid "and so" / "and then" style double conjunctions
        prev_word = re.search(r"([A-Za-z]+)$", prefix.rstrip())
        if prev_word and prev_word.group(1).lower() in ("and", "but", "or", "that"):
            continue
        if word.lower() == "so" and re.match(r"\s+that\b", text[m.end() :], re.IGNORECASE):
            continue
        out.append(text[last : m.start()])
        out.append(", " + word)
        last = m.end()
    if not out:
        return text
    out.append(text[last:])
    return "".join(out)


def _insert_en_interjection_commas(text: str) -> str:
    return _EN_INTERJ_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}, ", text)


def _insert_long_clause_commas(text: str) -> str:
    """Add a comma in a very long CJK run without any punctuation (conservative)."""
    parts = re.split(r"([" + re.escape(_PUNCT_CHARS) + r"\n])", text)
    changed = False
    for idx in range(0, len(parts), 2):
        seg = parts[idx]
        cjk_positions = [i for i, ch in enumerate(seg) if _CJK_RE.match(ch)]
        if len(cjk_positions) < 36:
            continue
        # only operate on predominantly Chinese segments without spaces
        if len(seg) - len(cjk_positions) > 8:
            continue
        cjk_chars = [_CJK_RE.match(ch).group(0) if _CJK_RE.match(ch) else "" for ch in seg]
        # choose a boundary after a Chinese particle within 18..28 chars, else after 24 chars
        target = None
        for pos in range(min(28, len(seg) - 1), 15, -1):
            if cjk_chars[pos] in "的了吗呢吧啊着过地得":
                target = pos + 1
                break
        if target is None:
            target = cjk_positions[min(23, len(cjk_positions) - 1)] + 1
        if 0 < target < len(seg):
            seg = seg[:target] + "，" + seg[target:]
            changed = True
        parts[idx] = seg
    return "".join(parts) if changed else text


def apply_punctuation(text: str, cfg: ImeConfig | None = None) -> str:
    """Lightweight automatic punctuation for voice transcripts (never appends final punctuation)."""
    if cfg is not None and not getattr(cfg, "auto_punctuation", True):
        return text
    t = (text or "").strip()
    if not t:
        return ""
    # Do not touch pure punctuation
    if not re.sub(r"[\W_]+", "", t):
        return t
    out_lines: list[str] = []
    for line in t.split("\n"):
        s = line.strip()
        if not s:
            continue
        if _CJK_RE.search(s):
            s = _insert_zh_conjunction_commas(s)
            s = _insert_zh_interjection_commas(s)
            s = _insert_long_clause_commas(s)
        if re.search(r"[A-Za-z]", s):
            s = _insert_en_interjection_commas(s)
            s = _insert_en_conjunction_commas(s)
        # light normalization without adding trailing punctuation
        s = _DUP_PUNCT_RE.sub(r"\1", s)
        s = _MULTI_SPACE_RE.sub(" ", s).strip()
        s = re.sub(r"\s+([，。！？、；：,.!?;:])", r"\1", s)
        out_lines.append(s)
    return "\n".join(out_lines).strip()


# ---------------------------------------------------------------------------
# CSC backend: MacBERT4CSC ONNX on Intel NPU / GPU / CPU via OpenVINO
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _BasicTok:
    surface: str
    start: int
    end: int


def _basic_tokens(text: str) -> list[_BasicTok]:
    """BERT basic tokenizer with original offsets (CJK chars & punctuation are single tokens)."""
    toks: list[_BasicTok] = []
    buf: list[str] = []
    start = -1

    def flush(end: int) -> None:
        nonlocal start
        if buf:
            toks.append(_BasicTok("".join(buf), start, end))
            buf.clear()
            start = -1

    for idx, ch in enumerate(text):
        if ch.isspace():
            flush(idx)
        elif is_cjk(ch) or _is_punct(ch):
            flush(idx)
            toks.append(_BasicTok(ch, idx, idx + 1))
        else:
            if not buf:
                start = idx
            buf.append(ch.lower())
    flush(len(text))
    return toks


class CscEngine:
    """Per-character Chinese spelling correction with static [1, 128] BERT on OpenVINO."""

    SEQ_LEN = 128

    def __init__(self, model_dir: Path, *, device: str = "NPU", threshold: float = 0.65,
                 npu_lib_dir: str = "", cache_dir: Path | None = None) -> None:
        self.model_dir = Path(model_dir)
        self.device = (device or "NPU").upper()
        self.threshold = float(threshold)
        self.npu_lib_dir = npu_lib_dir
        self.cache_dir = cache_dir or (cache_root() / f"ime_csc_{self.device.lower()}")
        self.available = False
        self.model_path: Path | None = None
        self.state = "unloaded"
        self.error: str | None = None
        self.active_device = "UNINITIALIZED"
        self.compile_ms: float | None = None

        self._lock = threading.Lock()
        self._init_lock = threading.Lock()
        self._req: Any = None
        self._input_names: list[str] = []
        self._vocab: list[str] = []
        self._vmap: dict[str, int] = {}
        self._cls = 101
        self._sep = 102
        self._pad = 0
        self._unk = 100

    def _find_model(self) -> Path | None:
        if not self.model_dir.is_dir():
            return None
        for name in ("model.xml", "model.onnx", "model_int8.onnx", "model_fp16.onnx", "model_quantized.onnx"):
            p = self.model_dir / name
            if p.is_file():
                return p
        return None

    def initialize(self) -> dict[str, Any]:
        with self._init_lock:
            if self.available and self._req is not None:
                return self.status()
            self.state = "loading"
            return self._initialize_locked()

    def _initialize_locked(self) -> dict[str, Any]:
        try:
            self.model_path = self._find_model()
            vocab_path = self.model_dir / "vocab.txt"
            if self.model_path is None:
                raise FileNotFoundError(f"未找到 model.xml / model.onnx（目录：{self.model_dir}）")
            if not vocab_path.is_file():
                raise FileNotFoundError(f"未找到 vocab.txt（目录：{self.model_dir}）")
            # IMPORTANT: split only on '\n' (vocab contains control-char tokens that str.splitlines() splits!)
            raw_vocab = vocab_path.read_text(encoding="utf-8").split("\n")
            if raw_vocab and raw_vocab[-1] == "":
                raw_vocab.pop()
            self._vocab = [ln.rstrip("\r") for ln in raw_vocab]
            self._vmap = {t: i for i, t in enumerate(self._vocab)}
            self._cls = self._vmap.get("[CLS]", 101)
            self._sep = self._vmap.get("[SEP]", 102)
            self._pad = self._vmap.get("[PAD]", 0)
            self._unk = self._vmap.get("[UNK]", 100)

            import openvino as ov

            if self.npu_lib_dir and self.device == "NPU":
                try:
                    from opendive_ime.npu_env import _ensure_npu_driver_env

                    _ensure_npu_driver_env(self.npu_lib_dir)
                except Exception:
                    pass
            core = ov.Core()
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            core.set_property({"CACHE_DIR": str(self.cache_dir)})
            t0 = time.perf_counter()
            model = core.read_model(str(self.model_path))
            shapes: dict[str, list[int]] = {}
            for inp in model.inputs:
                shapes[inp.get_any_name()] = [1, self.SEQ_LEN]
            model.reshape(shapes)
            try:
                model.validate_nodes_and_infer_types()
            except Exception:
                pass
            self._input_names = [i.get_any_name() for i in model.inputs]
            avail = list(core.available_devices)
            ordered: list[str] = []
            for dev in (self.device, "NPU" if self.device != "NPU" else "GPU", "CPU"):
                if dev in avail and dev not in ordered:
                    ordered.append(dev)
            last_err: Exception | None = None
            compiled = None
            for dev in ordered:
                try:
                    t_try = time.perf_counter()
                    compiled = core.compile_model(model, dev)
                    self.active_device = dev
                    self.compile_ms = (time.perf_counter() - (t0 if dev == ordered[0] else t_try)) * 1000.0
                    break
                except Exception as exc:
                    logger.warning("CSC compile failed on %s: %s", dev, exc)
                    last_err = exc
            if compiled is None:
                raise RuntimeError(f"CSC 模型编译失败：{last_err}")
            self._req = compiled.create_infer_request()
            self.available = True
            self.state = "ready"
            self.error = None
            logger.info("CSC corrector ready on %s in %.0f ms (%s)", self.active_device, self.compile_ms or 0, self.model_path)
        except Exception as exc:
            self.available = False
            self.state = "error"
            self.error = str(exc)
            logger.warning("CSC corrector unavailable: %s", exc)
        return self.status()

    def unload(self) -> None:
        with self._lock:
            self._req = None
            self.available = False
            self.active_device = "UNINITIALIZED"
            self.compile_ms = None
            if self.state in ("ready", "loading"):
                self.state = "unloaded"

    def _wordpiece(self, word: str) -> list[str]:
        if len(word) > 100:
            return ["[UNK]"]
        out: list[str] = []
        start = 0
        while start < len(word):
            end = len(word)
            cur: str | None = None
            while start < end:
                sub = word[start:end]
                if start > 0:
                    sub = "##" + sub
                if sub in self._vmap:
                    cur = sub
                    break
                end -= 1
            if cur is None:
                return ["[UNK]"]
            out.append(cur)
            start = end
        return out

    def _run_group(self, sub: str, toks: list[_BasicTok], base: int) -> str:
        import numpy as np

        pieces: list[str] = []
        piece_src: list[str] = []
        # (piece_index, relative char offset, original char)
        candidates: list[tuple[int, int, str]] = []
        for t in toks:
            wp = self._wordpiece(t.surface.lower())
            rel = t.start - base
            is_char = len(t.surface) == 1 and is_cjk(t.surface)
            for k, p in enumerate(wp):
                pidx = len(pieces)
                pieces.append(p)
                piece_src.append(t.surface)
                if is_char and k == 0:
                    candidates.append((pidx, rel, t.surface))
        pieces = pieces[: self.SEQ_LEN - 2]
        ids = [self._cls] + [self._vmap.get(p, self._unk) for p in pieces] + [self._sep]
        used = len(ids)
        pad = self.SEQ_LEN - used
        ids_p = ids + [self._pad] * pad
        mask = [1] * used + [0] * pad
        feed: dict[str, Any] = {}
        for name in self._input_names:
            if name == "input_ids":
                feed[name] = np.array([ids_p], dtype=np.int64)
            elif name == "attention_mask":
                feed[name] = np.array([mask], dtype=np.int64)
            else:
                feed[name] = np.zeros((1, self.SEQ_LEN), dtype=np.int64)
        self._req.infer(feed)
        logits = np.asarray(self._req.get_output_tensor(0).data, dtype=np.float32)[0]
        chars = list(sub)
        for pidx, rel, orig in candidates:
            pos = pidx + 1
            if pos >= logits.shape[0] or rel < 0 or rel >= len(chars):
                continue
            row = logits[pos]
            src = ids[pos]
            pred = int(np.argmax(row))
            if pred == src or pred in (self._pad, self._cls, self._sep, self._unk):
                continue
            if pred < 0 or pred >= len(self._vocab):
                continue
            rep = self._vocab[pred]
            if len(rep) != 1 or not is_cjk(rep) or rep == orig:
                continue
            # Softmax only for the winning token
            row = row - float(row.max())
            ex = float(np.exp(row[pred]))
            denom = float(np.exp(row).sum())
            prob = ex / denom if denom > 0 else 0.0
            if prob >= self.threshold:
                chars[rel] = rep
        return "".join(chars)

    def correct(self, text: str) -> str:
        if not text or not self.available or self._req is None:
            return text
        toks = _basic_tokens(text)
        if not toks:
            return text
        # Group basic tokens so each group stays under SEQ_LEN-2 WordPiece pieces.
        groups: list[tuple[int, int, int]] = []  # (tok_start_idx, tok_end_idx_excl, piece_count)
        punct_chars = set("，。！？；：,.!?;:")
        i = 0
        while i < len(toks):
            pieces = 0
            j = i
            last_punct = -1
            while j < len(toks):
                n = len(self._wordpiece(toks[j].surface.lower()))
                if pieces + n > self.SEQ_LEN - 2 and j > i:
                    break
                pieces += n
                if toks[j].surface in punct_chars:
                    last_punct = j + 1
                j += 1
            # Prefer splitting long text at a sentence/clause punctuation boundary
            if j < len(toks) and last_punct > i + 12:
                j = last_punct
            groups.append((i, j, pieces))
            i = j
        out: list[str] = []
        prev_end = 0
        with self._lock:
            for a, b, _ in groups:
                g_start = toks[a].start
                g_end = toks[b - 1].end
                if g_start > prev_end:
                    out.append(text[prev_end:g_start])
                sub = text[g_start:g_end]
                try:
                    out.append(self._run_group(sub, toks[a:b], g_start))
                except Exception as exc:
                    logger.warning("CSC inference failed, keeping raw text: %s", exc)
                    out.append(sub)
                prev_end = g_end
            if prev_end < len(text):
                out.append(text[prev_end:])
        return "".join(out)

    def status(self) -> dict[str, Any]:
        return {
            "backend": "csc",
            "state": self.state,
            "available": self.available,
            "device": self.active_device,
            "model_path": str(self.model_path or ""),
            "model_dir": str(self.model_dir),
            "threshold": self.threshold,
            "compile_ms": round(self.compile_ms, 1) if self.compile_ms is not None else None,
            "error": self.error,
        }


# ---------------------------------------------------------------------------
# Optional LLM backend: any GGUF chat model via llama-server (OpenVINO NPU/GPU)
# ---------------------------------------------------------------------------

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_health(url: str, timeout: float = 0.5) -> bool:
    try:
        with _OPENER.open(url, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def validate_correction(raw: str, cand: str) -> bool:
    """Reject rewrites, refusals, code dumps and hallucinated expansions from an LLM."""
    r = (raw or "").strip()
    c = (cand or "").strip()
    if not r or not c:
        return False
    if "\n" in c or "```" in c:
        return False
    for bad in ("抱歉", "无法", "作为", "以下是", "改正后", "修正后", "原文", "答案", "要求", "我可以帮你"):
        if bad in c:
            return False
    core_r = re.sub(r"[\s\W_]+", "", r)
    core_c = re.sub(r"[\s\W_]+", "", c)
    if not core_r or not core_c:
        return False
    if len(core_c) > len(core_r) * 1.45 + 6 or len(core_c) < max(1, len(core_r) * 0.6 - 2):
        return False
    dist = _levenshtein(core_r, core_c)
    sim = 1.0 - dist / max(len(core_r), len(core_c))
    min_sim = 0.62 if len(core_r) >= 10 else 0.5
    return sim >= min_sim


class LlmEngine:
    """Managed local llama-server (OpenVINO NPU/GPU/CPU) with validation-safe correction."""

    def __init__(self, cfg: ImeConfig) -> None:
        self._lock = threading.Lock()
        self.state = "idle"
        self.error: str | None = None
        self.ready = False
        self.active_device = cfg.correction_device
        self._proc: subprocess.Popen[Any] | None = None
        self._config = cfg

    def configure(self, cfg: ImeConfig) -> None:
        self._config = cfg

    def _base_url(self) -> str:
        return f"http://127.0.0.1:{int(self._config.correction_port)}"

    def _server_env(self) -> dict[str, str]:
        cfg = self._config
        env = os.environ.copy()
        dev = (cfg.correction_device or "NPU").upper()
        env["GGML_OPENVINO_DEVICE"] = dev
        cache = cfg.corrector_cache_path()
        cache.mkdir(parents=True, exist_ok=True)
        env["GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR"] = str(cache)
        if dev == "NPU" and cfg.npu_lib_dir and Path(cfg.npu_lib_dir).is_dir():
            p = Path(cfg.npu_lib_dir)
            cur = env.get("LD_LIBRARY_PATH", "")
            parts = [x for x in cur.split(":") if x]
            if str(p) not in parts:
                env["LD_LIBRARY_PATH"] = f"{p}:{cur}" if cur else str(p)
            npu_so = p / "libze_intel_npu.so"
            if not npu_so.exists():
                cands = sorted(p.glob("libze_intel_npu.so*"))
                if cands:
                    npu_so = cands[0]
            if npu_so.exists() and not env.get("ZE_ENABLE_ALT_DRIVERS"):
                env["ZE_ENABLE_ALT_DRIVERS"] = str(npu_so)
        return env

    def start(self) -> None:
        cfg = self._config
        with self._lock:
            if self.ready or self.state in ("starting", "warming"):
                return
            model = cfg.resolved_llm_model()
            server = cfg.resolved_llm_server()
            if not model.is_file():
                self.state = "no_model"
                self.error = f"未找到改正模型：{model}"
                return
            if not server or not Path(server).is_file():
                self.state = "no_server"
                self.error = "未找到 llama-server（可在设置中指定路径）"
                return
            port = int(cfg.correction_port)
            base = f"http://127.0.0.1:{port}"
            if _get_health(f"{base}/health"):
                self.ready = True
                self.state = "ready"
                self.error = None
                return
            self.state = "starting"
            self.error = None
        # Spawn outside the lock
        log_path = state_dir() / "ime_corrector.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        args = [
            server, "-m", str(model),
            "--alias", "opendive-corrector",
            "--host", "127.0.0.1", "--port", str(port),
            "-c", "512", "-b", "256", "-ub", "256", "-np", "1",
            "--no-warmup", "-ngl", "99", "--jinja",
        ]
        try:
            with open(log_path, "ab", buffering=0) as logf:
                proc = subprocess.Popen(
                    args, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
                    start_new_session=True, close_fds=True, env=self._server_env(),
                )
            self._proc = proc
        except Exception as exc:
            self.state = "error"
            self.error = str(exc)
            return
        with self._lock:
            self.state = "warming"
        deadline = time.monotonic() + 90.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                self.state = "error"
                self.error = f"llama-server 退出（code {proc.returncode}），详见 {log_path}"
                return
            if _get_health(f"{base}/health"):
                break
            time.sleep(0.25)
        else:
            self.state = "error"
            self.error = "llama-server 启动超时"
            self.stop()
            return
        # Warm up the graph so the first real correction is fast
        try:
            self._chat("你好", max_tokens=4, timeout=60.0)
        except Exception as exc:
            logger.debug("Corrector warmup skipped: %s", exc)
        self.ready = True
        self.state = "ready"
        self.error = None
        logger.info("LLM corrector ready on %s (%s)", self.active_device, model)

    def stop(self) -> None:
        self.ready = False
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if self.state not in ("no_model", "no_server", "error"):
            self.state = "stopped"

    def _chat(self, text: str, *, max_tokens: int, timeout: float) -> str:
        cfg = self._config
        prompt = (cfg.correction_prompt or "").strip()
        payload = {
            "model": "opendive-corrector",
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": text},
            ],
            "temperature": 0.0,
            "top_p": 0.1,
            "max_tokens": int(max_tokens),
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        data = _post_json(f"{self._base_url()}/v1/chat/completions", payload, timeout)
        content = str(data["choices"][0]["message"]["content"])
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
        content = content.strip("`\"'“”‘’ \n\t")
        return content

    def correct(self, text: str) -> str | None:
        if not self.ready or not text:
            return None
        core_len = len(re.sub(r"[\s\W_]+", "", text))
        if core_len < 3:
            return None
        max_tokens = max(12, min(64, int(core_len * 1.6) + 6))
        try:
            cand = self._chat(text, max_tokens=max_tokens, timeout=float(self._config.correction_timeout_s))
        except Exception as exc:
            logger.debug("LLM correction failed: %s", exc)
            return None
        if not validate_correction(text, cand):
            logger.info("Rejected LLM rewrite: %r -> %r", text, cand)
            return None
        return cand

    def status(self) -> dict[str, Any]:
        cfg = self._config
        return {
            "backend": "llm",
            "state": self.state,
            "available": self.ready,
            "device": self.active_device,
            "model_path": str(cfg.resolved_llm_model()),
            "server": cfg.resolved_llm_server(),
            "error": self.error,
        }


# ---------------------------------------------------------------------------
# Facade
# ---------------------------------------------------------------------------


class TextCorrector:
    """Rule cleanup + selected local correction backend, loaded lazily when first used."""

    def __init__(self, cfg: ImeConfig) -> None:
        self._lock = threading.Lock()
        self._cfg = cfg
        self.csc = CscEngine(
            cfg.resolved_corrector_model_dir(),
            device=cfg.correction_device,
            threshold=cfg.correction_threshold,
            npu_lib_dir=cfg.npu_lib_dir,
            cache_dir=cfg.corrector_cache_path(),
        )
        self.llm = LlmEngine(cfg)
        self._thread: threading.Thread | None = None

    def update_config(self, cfg: ImeConfig) -> bool:
        """Update config; return True when backend parameters changed (current models unloaded)."""
        with self._lock:
            old = self._cfg
            self._cfg = cfg
            self.llm.configure(cfg)
            changed = (
                old.correction_enabled != cfg.correction_enabled
                or old.correction_backend != cfg.correction_backend
                or old.correction_device != cfg.correction_device
                or old.correction_model_dir != cfg.correction_model_dir
                or old.correction_llm_model != cfg.correction_llm_model
                or old.correction_llm_server != cfg.correction_llm_server
                or old.correction_threshold != cfg.correction_threshold
                or old.npu_lib_dir != cfg.npu_lib_dir
            )
            if changed:
                try:
                    self.csc.unload()
                except Exception:
                    pass
                self.llm.stop()
                self.csc = CscEngine(
                    cfg.resolved_corrector_model_dir(),
                    device=cfg.correction_device,
                    threshold=cfg.correction_threshold,
                    npu_lib_dir=cfg.npu_lib_dir,
                    cache_dir=cfg.corrector_cache_path(),
                )
            return changed

    def _backend(self) -> str:
        cfg = self._cfg
        if not cfg.correction_enabled:
            return "rules"
        b = cfg.correction_backend
        if b == "rules":
            return "rules"
        if b == "csc":
            return "csc"
        if b == "llm":
            return "llm"
        # auto: prefer the ultra-fast NPU CSC model when present; otherwise optional LLM
        if self.csc.model_path is not None or self.csc._find_model() is not None:
            return "csc"
        if cfg.resolved_llm_model().is_file() and cfg.resolved_llm_server():
            return "llm"
        return "csc"

    def ensure_loaded_sync(self) -> None:
        """Blocking model load (runs inside the model worker process)."""
        backend = self._backend()
        try:
            if backend == "csc":
                if not self.csc.available:
                    self.csc.initialize()
            elif backend == "llm":
                self.llm.start()
        except Exception as exc:
            logger.warning("Corrector preload failed: %s", exc)

    def ensure_loaded_async(self, delay_s: float = 0.0) -> None:
        backend = self._backend()
        if backend == "rules":
            return
        if backend == "csc" and (self.csc.available or self.csc.state == "loading"):
            return
        if backend == "llm" and (self.llm.ready or self.llm.state in ("starting", "warming")):
            return
        if self._thread is not None and self._thread.is_alive():
            return

        def _run() -> None:
            if delay_s > 0:
                time.sleep(delay_s)
            self.ensure_loaded_sync()

        self._thread = threading.Thread(target=_run, name="opendive-ime-corrector", daemon=True)
        self._thread.start()

    def unload(self) -> None:
        try:
            self.csc.unload()
        except Exception:
            pass
        try:
            self.llm.stop()
        except Exception:
            pass

    def correct(self, raw: str) -> tuple[str, str]:
        """Return (corrected_text, backend_used). Loads the correction model lazily if needed."""
        cfg = self._cfg
        ruled = apply_rules(raw, cfg)
        if not ruled:
            return "", "rules"
        fixed = ruled
        backend_used = "rules"
        if cfg.correction_enabled:
            backend = self._backend()
            if backend == "csc":
                if not self.csc.available and self.csc.state != "error":
                    try:
                        self.csc.initialize()
                    except Exception as exc:
                        logger.warning("CSC lazy load failed: %s", exc)
                if self.csc.available:
                    fixed = apply_rules(self.csc.correct(ruled), cfg)
                    backend_used = "csc"
            elif backend == "llm":
                cand = self.llm.correct(ruled)
                if cand:
                    fixed = apply_rules(cand, cfg)
                    backend_used = "llm"
        if cfg.auto_punctuation and fixed:
            fixed = apply_punctuation(fixed, cfg)
            fixed = _DUP_PUNCT_RE.sub(r"\1", fixed).strip()
        return fixed, backend_used

    def stop(self) -> None:
        self.unload()

    def status(self) -> dict[str, Any]:
        cfg = self._cfg
        backend = self._backend()
        csc_st = self.csc.status()
        llm_st = self.llm.status()
        active = csc_st if backend == "csc" else (llm_st if backend == "llm" else {
            "backend": "rules", "state": "ready" if cfg.correction_enabled else "disabled",
            "available": bool(cfg.correction_enabled), "device": "CPU", "error": None,
        })
        return {
            "enabled": bool(cfg.correction_enabled),
            "selected_backend": backend,
            "active": active,
            "csc": csc_st,
            "llm": llm_st,
        }
