"""Local multilingual translation with NLLB-200-distilled-600M (CTranslate2 INT8 CPU).

Lightweight backend: ~620MB model, ~0.8–1GB runtime memory, sub-second load time, no GPU
compilation/memory spikes. Model format: CTranslate2 int8 with shared_vocabulary.txt +
tokenizer.json.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Common target languages (NLLB language codes).
NLLB_TARGETS: list[tuple[str, str]] = [
    ("zho_Hans", "中文（简体）"),
    ("eng_Latn", "English"),
    ("jpn_Jpan", "日本語"),
    ("kor_Hang", "한국어"),
    ("yue_Hant", "粵語"),
    ("fra_Latn", "Français"),
    ("deu_Latn", "Deutsch"),
    ("spa_Latn", "Español"),
    ("rus_Cyrl", "Русский"),
    ("por_Latn", "Português"),
    ("ita_Latn", "Italiano"),
    ("nld_Latn", "Nederlands"),
    ("pol_Latn", "Polski"),
    ("ukr_Cyrl", "Українська"),
    ("tur_Latn", "Türkçe"),
    ("ara_Arab", "العربية"),
    ("hin_Deva", "हिन्दी"),
    ("tha_Thai", "ไทย"),
    ("vie_Latn", "Tiếng Việt"),
    ("ind_Latn", "Bahasa Indonesia"),
]

_SENSEVOICE_TO_NLLB: dict[str, str] = {
    "zh": "zho_Hans",
    "zh-cn": "zho_Hans",
    "zh-hans": "zho_Hans",
    "cmn": "zho_Hans",
    "en": "eng_Latn",
    "eng": "eng_Latn",
    "ja": "jpn_Jpan",
    "jp": "jpn_Jpan",
    "ko": "kor_Hang",
    "kr": "kor_Hang",
    "yue": "yue_Hant",
    "cantonese": "yue_Hant",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "es": "spa_Latn",
    "ru": "rus_Cyrl",
}


def detect_source_nllb(lang: str, text: str = "") -> str:
    """Map SenseVoice language tag or text script to an NLLB language code."""
    raw = (lang or "").strip().lower().strip("<|>").replace("_", "-")
    if raw in _SENSEVOICE_TO_NLLB:
        return _SENSEVOICE_TO_NLLB[raw]
    if raw and len(raw) >= 2 and "_" in raw:
        return lang
    s = text or ""
    if any("\u3040" <= ch <= "\u30ff" for ch in s):
        return "jpn_Jpan"
    if any("\uac00" <= ch <= "\ud7af" for ch in s):
        return "kor_Hang"
    if any("\u3400" <= ch <= "\u9fff" for ch in s):
        return "zho_Hans"
    return "eng_Latn"


class NllbTranslator:
    """NLLB-200 multilingual translator using CTranslate2 INT8 on CPU."""

    REQUIRED_FILES = ("model.bin", "shared_vocabulary.txt", "tokenizer.json", "config.json")

    def __init__(
        self,
        *,
        model_dir: Path,
        device: str = "CPU",
        max_new_tokens: int = 80,
        cache_dir: Path | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.device = "CPU"  # CTranslate2 INT8 CPU lightweight backend
        self.max_new_tokens = max(4, int(max_new_tokens))
        self.cache_dir = cache_dir
        self._lock = threading.Lock()
        self._init_lock = threading.Lock()
        self._tokenizer: Any = None
        self._translator: Any = None
        self._cache: OrderedDict[str, str] = OrderedDict()
        self._cache_max = 512
        self._cache_path: Path | None = (
            (Path(cache_dir) / "translation_cache.json") if cache_dir is not None else None
        )
        self.active_device = "UNINITIALIZED"
        self.state = "unloaded"
        self.error: str | None = None
        self.compile_ms: float | None = None
        self._load_cache()

    @property
    def is_available(self) -> bool:
        return all((self.model_dir / name).is_file() for name in self.REQUIRED_FILES)

    @staticmethod
    def _cache_key(text: str, src: str, tgt: str) -> str:
        return f"{src}\x1f{tgt}\x1f{text.strip()}"

    def _load_cache(self) -> None:
        if self._cache_path is None or not self._cache_path.is_file():
            return
        try:
            data = json.loads(self._cache_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for k, v in list(data.items())[-self._cache_max:]:
                    if isinstance(k, str) and isinstance(v, str):
                        self._cache[k] = v
        except Exception:
            pass

    def _save_cache(self) -> None:
        if self._cache_path is None:
            return
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._cache_path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(dict(list(self._cache.items())[-self._cache_max:]), ensure_ascii=False),
                encoding="utf-8",
            )
            tmp.replace(self._cache_path)
        except Exception:
            pass

    def initialize(self) -> dict[str, Any]:
        with self._init_lock:
            if self._translator is not None:
                return self.status()
            self.state = "loading"
            t0 = time.perf_counter()
            try:
                missing = [n for n in self.REQUIRED_FILES if not (self.model_dir / n).is_file()]
                if missing:
                    raise FileNotFoundError(
                        f"未找到 NLLB CTranslate2 模型文件（目录：{self.model_dir}，缺少：{', '.join(missing)}）"
                    )
                try:
                    import ctranslate2
                except Exception as exc:  # noqa: BLE001
                    raise RuntimeError("翻译需要 ctranslate2 依赖（pip install ctranslate2）") from exc
                try:
                    from tokenizers import Tokenizer
                except Exception as exc:  # noqa: BLE001
                    raise RuntimeError("翻译需要 tokenizers 依赖（pip install tokenizers）") from exc
                self._tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
                self._translator = ctranslate2.Translator(
                    str(self.model_dir),
                    device="cpu",
                    compute_type="int8",
                    inter_threads=1,
                    intra_threads=4,
                )
                self.active_device = "CPU"
                self.compile_ms = (time.perf_counter() - t0) * 1000.0
                self.state = "ready"
                self.error = None
                logger.info(
                    "NLLB translator ready (CTranslate2 INT8 CPU) in %.0f ms (%s)",
                    self.compile_ms, self.model_dir,
                )
            except Exception as exc:
                self.state = "error"
                self.error = str(exc)
                self._translator = None
                self._tokenizer = None
                logger.warning("NLLB translator unavailable: %s", exc)
            return self.status()

    @staticmethod
    def _clean_output(text: str) -> str:
        s = " ".join(str(text or "").split()).strip()
        if not s:
            return ""
        cjk = r"\u3400-\u9fff\u3040-\u30ff\u31f0-\u31ff\uff65-\uff9f々〆ヵヶー"
        s = re.sub(rf"(?<=[{cjk}])\s+(?=[{cjk}])", "", s)
        s = re.sub(r"\s+([，。！？、；：,!?;:])", r"\1", s)
        s = re.sub(r"([，。！？、；：])\s+", r"\1", s)
        return s.strip()

    def translate_batch(self, texts: list[str], src_lang: str, tgt_lang: str) -> list[str]:
        tgt = (tgt_lang or "zho_Hans").strip()
        if not texts:
            return []
        if self._translator is None:
            self.initialize()
        if self._translator is None:
            raise RuntimeError(self.error or "NLLB 模型不可用")
        tok = self._tokenizer
        if tok.token_to_id(tgt) is None:
            raise RuntimeError(f"未知目标语言代码：{tgt}")
        outputs = [""] * len(texts)
        sources: list[list[str]] = []
        indexes: list[int] = []
        cache_keys: list[str] = []
        for i, text in enumerate(texts):
            if not str(text or "").strip():
                continue
            src = detect_source_nllb(src_lang, text)
            if src == tgt:
                continue
            if tok.token_to_id(src) is None:
                raise RuntimeError(f"未知源语言代码：{src}")
            ck = self._cache_key(text, src, tgt)
            cached = self._cache.get(ck)
            if cached is not None:
                outputs[i] = cached
                self._cache.move_to_end(ck)
                continue
            tokens = list(tok.encode(text, add_special_tokens=False).tokens)
            sources.append([src] + tokens[:254] + ["</s>"])
            indexes.append(i)
            cache_keys.append(ck)
        if not sources:
            return outputs
        with self._lock:
            try:
                results = self._translator.translate_batch(
                    sources,
                    target_prefix=[[tgt]] * len(sources),
                    beam_size=1,
                    max_batch_size=max(1, len(sources)),
                    max_decoding_length=self.max_new_tokens,
                )
            except Exception as exc:
                logger.warning("NLLB batch translate failed: %s", exc)
                raise RuntimeError(str(exc)) from exc
            for idx, ck, result in zip(indexes, cache_keys, results):
                hyp = list(result.hypotheses[0]) if result.hypotheses else []
                if hyp and hyp[0] == tgt:
                    hyp = hyp[1:]
                ids = [i for i in (tok.token_to_id(t) for t in hyp) if i is not None]
                out = self._clean_output(tok.decode(ids, skip_special_tokens=True))
                outputs[idx] = out
                if out:
                    self._cache[ck] = out
                    self._cache.move_to_end(ck)
                    while len(self._cache) > self._cache_max:
                        self._cache.popitem(last=False)
            self._save_cache()
            return outputs

    def translate(self, text: str, src_lang: str, tgt_lang: str) -> str:
        return self.translate_batch([text], src_lang, tgt_lang)[0]

    def unload(self) -> None:
        with self._lock:
            self._translator = None
            self._tokenizer = None
            self.state = "unloaded"
            self.active_device = "UNINITIALIZED"
            try:
                import gc

                gc.collect()
            except Exception:
                pass

    def status(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "ready": self.state == "ready",
            "available": self.is_available,
            "device": self.active_device,
            "model_dir": str(self.model_dir),
            "compile_ms": round(self.compile_ms, 1) if self.compile_ms is not None else None,
            "error": self.error,
        }
