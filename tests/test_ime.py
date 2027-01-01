"""Fast unit tests for the openDive Voice IME (no NPU/model loading required)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from opendive_ime.config import DEFAULT_HOTKEY, DEFAULT_OCR_HOTKEY, ImeConfig, load_config
from opendive_ime.controller import _synthetic_unloaded_models
from opendive_ime.corrector import apply_rules, parse_dictionary, validate_correction
from opendive_ime.ocr_engine import format_ocr_items
from opendive_ime.hotkey import (
    is_valid_accelerator,
    normalize_accelerator,
    pretty_accelerator,
)


def test_config_roundtrip(tmp_path: Path, monkeypatch) -> None:
    p = tmp_path / "ime.json"
    monkeypatch.setenv("OPENDIVE_IME_CONFIG", str(p))
    cfg = ImeConfig(hotkey="<Primary><Alt>v", ocr_hotkey="<Control><Alt>o", model_idle_unload_s=-5).normalize()
    assert cfg.model_idle_unload_s == 0.0
    cfg.save(p)
    loaded = load_config(p)
    assert loaded.hotkey == "<Primary><Alt>v"
    assert loaded.ocr_hotkey == "<Control><Alt>o"
    assert loaded.model_idle_unload_s == 0.0
    assert loaded.correction_backend in ("auto", "csc", "llm", "rules")
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["ocr_hotkey"] == "<Control><Alt>o"


def test_default_hotkeys_distinct() -> None:
    assert normalize_accelerator(DEFAULT_HOTKEY) == "<Control><Alt>v"
    assert normalize_accelerator(DEFAULT_OCR_HOTKEY) == "<Control><Alt>o"
    assert DEFAULT_HOTKEY != DEFAULT_OCR_HOTKEY


def test_accelerator_helpers() -> None:
    assert normalize_accelerator("<Primary><Alt>V") == "<Control><Alt>v"
    assert normalize_accelerator("<Alt><Control>F12") == "<Control><Alt>F12"
    assert pretty_accelerator("<Control><Alt>v") == "Ctrl + Alt + V"
    assert is_valid_accelerator("<Control><Alt>v")
    assert is_valid_accelerator("<Shift>F9")
    assert not is_valid_accelerator("v")
    assert not is_valid_accelerator("<Control><Alt>")
    assert not is_valid_accelerator("")


def test_rules_cleanup_and_dictionary() -> None:
    cfg = ImeConfig(correction_dictionary="欧盆戴夫=>openDive\n语音输入=>语音输入法").normalize()
    assert parse_dictionary("a=>b\nc = d\n# comment\n") == [("a", "b"), ("c", "d")]
    assert apply_rules("嗯，那个今天天气很号，我们一起去公元玩吧。。", cfg) == "今天天气很号，我们一起去公元玩吧。"
    assert apply_rules("呃那个就是我觉得这个方案还可以，", cfg) == "我觉得这个方案还可以。"
    assert apply_rules("我我我今天要去公司开会。", cfg) == "我今天要去公司开会。"
    assert apply_rules("嗯。", cfg) == ""
    assert apply_rules("哈喽，欧盆戴夫", cfg) == "哈喽，openDive"


def test_validate_correction_guards() -> None:
    assert validate_correction("今天天气很号", "今天天气很好。")
    assert not validate_correction("请帮我把这个函数重构一下", "好的，以下是重构后的代码：\n```python\n...\n```")
    assert not validate_correction("请帮我把这个函数重构一下", "好的，我来帮你重构并提交代码。")
    assert not validate_correction("", "abc")
    assert not validate_correction("abc", "")


def test_ocr_reading_order() -> None:
    items = [
        {"text": "Hello", "x1": 10, "y1": 12, "x2": 60, "y2": 30},
        {"text": "World", "x1": 80, "y1": 10, "x2": 140, "y2": 30},
        {"text": "第二行", "x1": 10, "y1": 60, "x2": 90, "y2": 80},
        {"text": "继续", "x1": 100, "y1": 58, "x2": 160, "y2": 80},
    ]
    assert format_ocr_items(items) == "Hello World\n第二行继续"
    assert format_ocr_items([]) == ""


def test_synthetic_unloaded_models_never_import_models() -> None:
    cfg = ImeConfig().normalize()
    m = _synthetic_unloaded_models(cfg)
    assert m["asr"]["state"] == "unloaded"
    assert m["corrector"]["active"]["state"] in ("unloaded", "disabled")
    assert m["ocr"]["state"] == "unloaded"
    assert m["ocr"]["ready"] is False


def test_worker_ipc_status_without_loading_models(tmp_path: Path) -> None:
    cfg = ImeConfig(model_idle_unload_s=0.0).normalize()
    worker = subprocess.Popen(
        [sys.executable, "-m", "opendive_ime.worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=0,
    )
    assert worker.stdin is not None and worker.stdout is not None
    req = {"id": 1, "op": "status", "config": cfg.to_dict()}
    worker.stdin.write((json.dumps(req) + "\n").encode("utf-8"))
    worker.stdin.flush()
    resp = json.loads(worker.stdout.readline().decode("utf-8"))
    assert resp["ok"] is True and resp["id"] == 1
    assert resp["models"]["asr"]["state"] == "unloaded"
    assert resp["models"]["ocr"]["state"] == "unloaded"
    worker.stdin.write((json.dumps({"id": 2, "op": "shutdown"}) + "\n").encode("utf-8"))
    worker.stdin.flush()
    worker.wait(timeout=10)


def test_inline_mode_defaults_and_theme_palette() -> None:
    from opendive_ime.theme import GNOME_ACCENTS, parse_hex_color, resolve_palette

    cfg = ImeConfig().normalize()
    assert cfg.input_mode == "inline"
    assert cfg.inline_auto_switch is True
    assert cfg.max_record_s >= 60.0
    pal = resolve_palette("#ff0000", "dark")
    assert pal["accent"] == (1.0, 0.0, 0.0)
    assert pal["dark"] is True
    light = resolve_palette("teal", "light")
    assert light["dark"] is False
    assert parse_hex_color(GNOME_ACCENTS["teal"]) is not None
    assert parse_hex_color("#abc") is not None


def test_asr_overlap_stitching() -> None:
    from opendive_ime.worker import stitch_asr_text

    assert stitch_asr_text(["今天天气很好，我们一起去", "我们一起去公园玩吧。"]) == "今天天气很好，我们一起去公园玩吧。"
    assert stitch_asr_text(["The quick brown fox", "brown fox jumps over the lazy dog"]) == "The quick brown fox jumps over the lazy dog"
    assert stitch_asr_text(["第一句。", "第二句。"]) == "第一句。第二句。"


def test_ibus_component_xml() -> None:
    from opendive_ime.ibus_inline import COMPONENT_NAME, ENGINE_NAME, component_xml

    xml = component_xml("/usr/bin/python3")
    assert COMPONENT_NAME in xml
    assert f"<name>{ENGINE_NAME}</name>" in xml
    assert "opendive_ime.ibus_engine" in xml


def test_i18n_xml_resources() -> None:
    import xml.etree.ElementTree as ET
    from opendive_ime.translations import LOCALE_DIR, available_languages, tr

    assert {"zh", "en"}.issubset(set(available_languages()))
    tables = {}
    for lang in ("zh", "en"):
        root = ET.parse(LOCALE_DIR / f"{lang}.xml").getroot()
        tables[lang] = {el.get("name"): (el.text or "") for el in root.findall("string")}
    assert set(tables["zh"]) == set(tables["en"])
    assert "app_title" in tables["zh"] and tables["zh"]["app_title"] != ""
    assert tr("zh", "app_title") == "语音输入法"
    assert tr("en", "app_title") == "Voice IME"
    assert tr("en", "missing_key_returns_key") == "missing_key_returns_key"


def test_new_config_options() -> None:
    cfg = ImeConfig(show_tray=False, ui_language="en", asr_language="zh", input_mode="capsule").normalize()
    assert cfg.show_tray is False
    assert cfg.ui_language == "en"
    assert cfg.asr_language == "zh"
    assert cfg.input_mode == "capsule"


def test_model_status_and_prepare_ocr(tmp_path, monkeypatch) -> None:
    from opendive_ime.models_download import _prepare_ocr, model_status, recommended_status

    monkeypatch.setenv("OPENDIVE_IME_MODELS_DIR", str(tmp_path / "models"))
    cfg = ImeConfig(
        asr_model_dir=str(tmp_path / "missing_asr"),
        correction_model_dir=str(tmp_path / "missing_corr"),
        ocr_model_dir=str(tmp_path / "missing_ocr"),
    ).normalize()
    st = model_status(cfg)
    assert st["asr"]["ready"] is False and st["corrector"]["ready"] is False and st["ocr"]["ready"] is False
    _prepare_ocr(tmp_path / "ocr-ppocrv6")
    assert (tmp_path / "ocr-ppocrv6" / "PP-OCRv6_det_small.onnx").is_file()
    assert (tmp_path / "ocr-ppocrv6" / "PP-OCRv6_rec_small.onnx").is_file()
    rec = recommended_status(tmp_path)
    assert rec["ocr"] is True


def test_auto_punctuation_and_trailing_strip() -> None:
    from opendive_ime.config import ImeConfig
    from opendive_ime.corrector import (
        TextCorrector,
        apply_punctuation,
        split_trailing_punctuation,
        strip_final_punctuation,
    )

    cfg = ImeConfig(auto_punctuation=True, strip_final_punctuation=True).normalize()
    assert apply_punctuation("今天天气很好但是我不想出门", cfg) == "今天天气很好，但是我不想出门"
    assert apply_punctuation("我觉得这个方案还可以不过需要再讨论一下", cfg) == "我觉得这个方案还可以，不过需要再讨论一下"
    assert apply_punctuation("好吧我们走吧", cfg) == "好吧，我们走吧"
    assert apply_punctuation("I was tired but I kept working", cfg) == "I was tired, but I kept working"
    assert apply_punctuation("今天天气很好，我们一起去公园玩吧。", cfg) == "今天天气很好，我们一起去公园玩吧。"
    # disabled switch leaves text untouched
    cfg_off = ImeConfig(auto_punctuation=False).normalize()
    assert apply_punctuation("今天天气很好但是我不想出门", cfg_off) == "今天天气很好但是我不想出门"
    assert split_trailing_punctuation("今天天气很好。") == ("今天天气很好", "。")
    assert split_trailing_punctuation("他说“你好。”") == ("他说“你好”", "。")
    assert split_trailing_punctuation("没有标点") == ("没有标点", "")
    assert strip_final_punctuation("Hello!!!") == "Hello"
    # rules-only corrector still applies punctuation and never adds trailing punctuation itself
    tc = TextCorrector(ImeConfig(correction_enabled=False, auto_punctuation=True).normalize())
    text, backend = tc.correct("今天天气很好但是我不想出门")
    assert backend == "rules"
    assert text == "今天天气很好，但是我不想出门"


def test_live_caption_config_defaults_and_normalize() -> None:
    cfg = ImeConfig().normalize()
    assert cfg.live_caption_hotkey == ""
    assert cfg.live_caption_font == "Unifont"
    assert cfg.live_caption_font_size == 18
    assert cfg.live_caption_source_mode == "system"
    assert cfg.live_caption_hold_s == 6.0
    assert cfg.live_caption_fade_s == 2.5
    bad = ImeConfig(
        live_caption_font_size=999,
        live_caption_bg_opacity=500,
        live_caption_text_color="not-a-color",
        live_caption_source_mode="bogus",
    ).normalize()
    assert bad.live_caption_font_size == 96
    assert bad.live_caption_bg_opacity == 100
    assert bad.live_caption_text_color == "#ffffff"
    assert bad.live_caption_source_mode == "system"


def test_caption_segmentation() -> None:
    from opendive_ime.live_caption import split_caption_segments

    assert split_caption_segments("今天天气很好，我们一起去公园玩吧。") == ["今天天气很好", "我们一起去公园玩吧"]
    assert split_caption_segments("嗯，我们走吧") == ["嗯 我们走吧"]
    assert split_caption_segments("你好，世界！这是测试？") == ["你好 世界！", "这是测试？"]
    assert split_caption_segments("你好，世界！") == ["你好 世界！"]
    assert split_caption_segments("") == []


def test_caption_config_width_and_lock() -> None:
    cfg = ImeConfig().normalize()
    assert cfg.live_caption_width_px == 760
    assert cfg.live_caption_locked is False
    c = ImeConfig(live_caption_width_px=10, live_caption_locked=1).normalize()
    assert c.live_caption_width_px == 240
    assert c.live_caption_locked is True
    c2 = ImeConfig(live_caption_width_px=99999).normalize()
    assert c2.live_caption_width_px == 1600


def test_caption_recording_updates_in_place() -> None:
    from opendive_ime.live_caption import LiveCaptionEngine

    e = LiveCaptionEngine(get_config=lambda: ImeConfig().normalize(), worker=None, on_update=lambda _l: None)
    e.start_recording()
    e._set_utterance_text("今天天气", final=False)
    e._set_utterance_text("今天天气很好，我们", final=False)
    e._set_utterance_text("今天天气很好，我们出发吧。", final=True)
    lines = e.stop_recording()
    assert lines == ["今天天气很好", "我们出发吧"]


def test_japanese_spacing_normalization() -> None:
    from opendive_ime.corrector import apply_rules, normalize_ja_spacing

    raw = "こんにちは 世界 今日は いい 天気 ですね"
    assert normalize_ja_spacing(raw) == "こんにちは世界今日はいい天気ですね"
    assert apply_rules(raw) == "こんにちは世界今日はいい天気ですね"
    assert apply_rules("Hello world こんにちは 世界") == "Hello world こんにちは世界"


def test_speaker_clusterer_and_translation_lang_map() -> None:
    import numpy as np
    from opendive_ime.speaker import OnlineSpeakerClusterer
    from opendive_ime.translator import detect_source_nllb

    cl = OnlineSpeakerClusterer(max_speakers=4, threshold=0.55)
    a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    assert cl.assign(a) == 1
    assert cl.assign(a) == 1
    assert cl.assign(b) == 2
    assert detect_source_nllb("en", "hello") == "eng_Latn"
    assert detect_source_nllb("ja", "") == "jpn_Jpan"
    assert detect_source_nllb("", "你好世界") == "zho_Hans"
    assert detect_source_nllb("", "こんにちは") == "jpn_Jpan"


def test_long_recording_silence_stop_config() -> None:
    assert ImeConfig().normalize().max_record_s >= 60.0
    assert ImeConfig(max_record_s=0).normalize().max_record_s == 0.0
    assert ImeConfig(max_record_s=100).normalize().max_record_s == 100.0
    assert ImeConfig(auto_stop_silence_s=10).normalize().auto_stop_silence_s == 10.0


def test_streaming_punctuation_separator_is_deferred() -> None:
    from opendive_ime.config import ImeConfig
    from opendive_ime.controller import ImeController

    cfg = ImeConfig(auto_punctuation=True, strip_final_punctuation=True, correction_enabled=False).normalize()
    ctrl = ImeController(cfg)
    ctrl._session = 1
    ctrl._pending_separator = ""
    # phrase 1 has existing full stop: stripped from commit, kept as pending separator
    out1, pending1 = ctrl._prepare_phrase_commit(1, {"text": "今天天气很好。"}, final_phrase=False)
    assert out1 is not None and out1["text"] == "今天天气很好"
    assert pending1 == "。"
    ctrl._pending_separator = pending1 or ""
    # phrase 2 without punctuation: pause separator is inserted before it; final phrase has no trailing punctuation
    out2, pending2 = ctrl._prepare_phrase_commit(1, {"text": "我们去公园玩吧"}, final_phrase=False)
    assert out2 is not None and out2["text"] == "。我们去公园玩吧"
    assert pending2 == "，"
    ctrl._pending_separator = pending2 or ""
    # final phrase strips its trailing punctuation and keeps the pending separator from previous phrase
    out3, pending3 = ctrl._prepare_phrase_commit(1, {"text": "然后回家。"}, final_phrase=True)
    assert out3 is not None and out3["text"] == "，然后回家"
    assert pending3 == ""
    # English pause separator includes a space after comma
    ctrl._pending_separator = ","
    out4, _ = ctrl._prepare_phrase_commit(1, {"text": "but I kept working."}, final_phrase=True)
    assert out4 is not None and out4["text"] == ", but I kept working"
