"""Lightweight clipboard-image OCR (PP-OCRv6 det+rec on Intel NPU via OpenVINO).

Runs only inside the on-demand model worker process. Reads models from a
configurable directory (PP-OCRv6_det_small.onnx + PP-OCRv6_rec_small.onnx),
supports tiled detection for large screenshots, and returns reading-order text.
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from opendive_ime.config import ImeConfig
from opendive_ime.corrector import is_cjk

logger = logging.getLogger(__name__)

DET_NAME = "PP-OCRv6_det_small.onnx"
REC_NAME = "PP-OCRv6_rec_small.onnx"


def _is_cjk_or_punct(ch: str) -> bool:
    if not ch:
        return False
    if is_cjk(ch):
        return True
    return ch in "，。！？、；：“”‘’（）【】《》〈〉—…·～"


def format_ocr_items(items: list[dict[str, Any]]) -> str:
    """Group detected boxes into rows (top-to-bottom) and join them left-to-right."""
    if not items:
        return ""
    rows: list[dict[str, Any]] = []
    for it in sorted(items, key=lambda x: (x["y1"], x["x1"])):
        h = max(1.0, float(it["y2"] - it["y1"]))
        cy = (it["y1"] + it["y2"]) / 2.0
        placed = False
        for row in rows:
            tol = max(row["h"], h) * 0.55
            if abs(cy - row["cy"]) <= tol:
                row["items"].append(it)
                row["cy"] = (row["cy"] * row["n"] + cy) / (row["n"] + 1)
                row["n"] += 1
                row["h"] = max(row["h"], h)
                placed = True
                break
        if not placed:
            rows.append({"cy": cy, "h": h, "n": 1, "items": [it]})
    rows.sort(key=lambda r: r["cy"])
    lines: list[str] = []
    for row in rows:
        row_items = sorted(row["items"], key=lambda x: x["x1"])
        line = ""
        for it in row_items:
            txt = str(it["text"]).strip()
            if not txt:
                continue
            if not line:
                line = txt
                continue
            prev = line[-1]
            nxt = txt[0]
            if _is_cjk_or_punct(prev) or _is_cjk_or_punct(nxt):
                line += txt
            else:
                line += " " + txt
        if line.strip():
            lines.append(line.strip())
    return "\n".join(lines)


class ClipOcrEngine:
    """Static-shape PP-OCRv6 (det 640x960, rec 48x320) with tiled detection for large images."""

    def __init__(self, cfg: ImeConfig) -> None:
        self._cfg = cfg
        self.model_dir = cfg.resolved_ocr_model_dir()
        self.device_pref = (cfg.ocr_device or "NPU").upper()
        self.min_score = float(cfg.ocr_min_score)
        self.det_h, self.det_w = 640, 960
        self.rec_h, self.rec_w = 48, 320
        self.cache_dir = cfg.ocr_cache_path()
        self.npu_lib_dir = cfg.npu_lib_dir
        self._lock = threading.Lock()
        self._det_req: Any = None
        self._rec_req: Any = None
        self._post_det: Any = None
        self._post_rec: Any = None
        self.device = "UNINITIALIZED"
        self.state = "unloaded"
        self.error: str | None = None
        self.last_latency_ms = 0.0
        self.compile_ms: float | None = None

    @property
    def ready(self) -> bool:
        return self._det_req is not None and self._rec_req is not None

    def _model_paths(self) -> tuple[Path, Path]:
        det = self.model_dir / DET_NAME
        rec = self.model_dir / REC_NAME
        return det, rec

    def initialize(self) -> dict[str, Any]:
        with self._lock:
            if self.ready:
                return self.status()
            self.state = "loading"
            try:
                import cv2  # noqa: F401
                import openvino as ov
                import rapidocr
                from rapidocr.ch_ppocr_det.utils import DBPostProcess
                from rapidocr.ch_ppocr_rec.utils import CTCLabelDecode

                det_path, rec_path = self._model_paths()
                if not det_path.is_file() or not rec_path.is_file():
                    raise FileNotFoundError(
                        f"未找到 OCR 模型（目录：{self.model_dir}，需要 {DET_NAME} 与 {REC_NAME}）"
                    )
                if self.npu_lib_dir and self.device_pref == "NPU":
                    try:
                        from opendive_ime.npu_env import _ensure_npu_driver_env

                        _ensure_npu_driver_env(self.npu_lib_dir)
                    except Exception:
                        pass
                core = ov.Core()
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                core.set_property({"CACHE_DIR": str(self.cache_dir)})
                avail = set(core.available_devices)
                ordered: list[str] = []
                for d in (self.device_pref, "NPU" if self.device_pref != "NPU" else "GPU", "CPU"):
                    if d in avail and d not in ordered:
                        ordered.append(d)
                t0 = time.perf_counter()
                det_model = core.read_model(str(det_path))
                det_model.reshape({det_model.inputs[0].get_any_name(): [1, 3, self.det_h, self.det_w]})
                rec_model = core.read_model(str(rec_path))
                chars = rec_model.get_rt_info()["framework"]["character"].value.splitlines()
                rec_model.reshape({rec_model.inputs[0].get_any_name(): [1, 3, self.rec_h, self.rec_w]})
                last_exc: Exception | None = None
                compiled_dev: str | None = None
                for dev in ordered:
                    try:
                        t_try = time.perf_counter()
                        det_cm = core.compile_model(det_model, dev)
                        rec_cm = core.compile_model(rec_model, dev)
                        self._det_req = det_cm.create_infer_request()
                        self._rec_req = rec_cm.create_infer_request()
                        compiled_dev = dev
                        self.compile_ms = (time.perf_counter() - t_try) * 1000.0
                        break
                    except Exception as exc:
                        last_exc = exc
                        logger.warning("PP-OCRv6 compile on %s failed: %s", dev, exc)
                if compiled_dev is None:
                    raise RuntimeError(f"OCR 模型编译失败：{last_exc}")
                self._post_det = DBPostProcess(thresh=0.3, box_thresh=0.45, max_candidates=250, unclip_ratio=1.6)
                self._post_rec = CTCLabelDecode(character=chars)
                self.device = compiled_dev
                self.state = "ready"
                self.error = None
                logger.info(
                    "Clipboard OCR ready on %s in %.0f ms (%.0f ms total)",
                    compiled_dev, self.compile_ms or 0, (time.perf_counter() - t0) * 1000.0,
                )
            except Exception as exc:
                self._det_req = None
                self._rec_req = None
                self.device = "UNAVAILABLE"
                self.state = "error"
                self.error = str(exc)
                logger.warning("Clipboard OCR unavailable: %s", exc)
            return self.status()

    def unload(self) -> None:
        with self._lock:
            self._det_req = None
            self._rec_req = None
            self._post_det = None
            self._post_rec = None
            self.device = "UNINITIALIZED"
            self.state = "unloaded"
            gc.collect()

    def status(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "ready": self.ready,
            "device": self.device,
            "model_dir": str(self.model_dir),
            "det_model_exists": self._model_paths()[0].is_file(),
            "rec_model_exists": self._model_paths()[1].is_file(),
            "min_score": self.min_score,
            "compile_ms": round(self.compile_ms, 1) if self.compile_ms is not None else None,
            "last_latency_ms": round(self.last_latency_ms, 1),
            "error": self.error,
        }

    # ---------------------------------------------------------------- tiles
    def _tile_regions(self, w: int, h: int) -> list[tuple[int, int, int, int]]:
        if w <= self.det_w * 1.25 and h <= self.det_h * 1.25:
            return [(0, 0, w, h)]
        cols = max(1, min(3, int(np.ceil(w / (self.det_w * 0.9)))))
        rows = max(1, min(3, int(np.ceil(h / (self.det_h * 0.9)))))
        if cols == 1 and rows == 1:
            return [(0, 0, w, h)]
        ov_x = int(w * 0.06 / cols) if cols > 1 else 0
        ov_y = int(h * 0.06 / rows) if rows > 1 else 0
        regions: list[tuple[int, int, int, int]] = []
        for r in range(rows):
            y1 = max(0, r * h // rows - ov_y)
            y2 = min(h, (r + 1) * h // rows + ov_y)
            for c in range(cols):
                x1 = max(0, c * w // cols - ov_x)
                x2 = min(w, (c + 1) * w // cols + ov_x)
                regions.append((x1, y1, x2, y2))
        return regions

    @staticmethod
    def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        return inter / max(1e-9, area_a + area_b - inter)

    def _rec_one(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        """Run CTC recognition on a crop whose aspect ratio fits the [48, 320] static input."""
        import cv2

        ch, cw = crop_bgr.shape[:2]
        target_w = min(self.rec_w, max(1, int(round(self.rec_h * cw / max(1, ch)))))
        rc = cv2.resize(crop_bgr, (target_w, self.rec_h), interpolation=cv2.INTER_LINEAR)
        rc_norm = (rc.astype(np.float32) / 255.0 - 0.5) / 0.5
        pad = np.zeros((3, self.rec_h, self.rec_w), dtype=np.float32)
        pad[:, :, :target_w] = rc_norm.transpose(2, 0, 1)
        self._rec_req.infer({0: pad[None, ...]})
        out = self._rec_req.get_output_tensor(0).data
        decoded = self._post_rec(out)
        pair = decoded[0][0] if isinstance(decoded, tuple) else decoded[0]
        return str(pair[0]).strip(), float(pair[1])

    def _rec_long(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        """Recognize a text line of arbitrary width by splitting into overlapping 48x320 chunks."""
        ch, cw = crop_bgr.shape[:2]
        chunk_w = max(64, int(self.rec_h * 6.5))
        if cw <= int(chunk_w * 1.12):
            return self._rec_one(crop_bgr)
        step = max(16, int(chunk_w * 0.72))
        parts: list[tuple[str, float]] = []
        pos = 0
        while pos < cw:
            end = min(cw, pos + chunk_w)
            txt, sc = self._rec_one(np.ascontiguousarray(crop_bgr[:, pos:end]))
            if txt:
                parts.append((txt, sc))
            if end >= cw:
                break
            pos += step
        if not parts:
            return "", 0.0
        out = parts[0][0]
        scores = [parts[0][1]]
        for nxt, sc in parts[1:]:
            scores.append(sc)
            best = 0
            max_k = min(len(out), len(nxt), 16)
            for k in range(max_k, 0, -1):
                if out[-k:] == nxt[:k]:
                    best = k
                    break
            if best > 0:
                out += nxt[best:]
            else:
                # No exact overlap: append, adding a space only between ASCII words
                if out and out[-1].isascii() and out[-1].isalnum() and nxt[0].isascii() and nxt[0].isalnum():
                    out += " "
                out += nxt
        return out, min(scores)

    def recognize_file(self, image_path: str) -> dict[str, Any]:
        """Read an image file (clipboard PNG) and OCR it."""
        try:
            import cv2
        except Exception as exc:
            return {"ok": False, "text": "", "error": f"cv2 unavailable: {exc}"}
        img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img is None:
            return {"ok": False, "text": "", "error": "无法读取图片"}
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.recognize(img)

    def recognize(self, rgb: np.ndarray) -> dict[str, Any]:
        if self._det_req is None or self._rec_req is None:
            if self.state != "error":
                self.initialize()
        if not self.ready:
            return {"ok": False, "text": "", "error": self.error or "OCR 模型不可用", "count": 0}
        import cv2

        t0 = time.perf_counter()
        rgb = np.ascontiguousarray(rgb)
        if rgb.ndim == 2:
            rgb = np.stack([rgb, rgb, rgb], axis=-1)
        if rgb.shape[2] == 4:
            rgb = rgb[:, :, :3]
        rgb = rgb.astype(np.uint8, copy=False)
        full_h, full_w = rgb.shape[:2]
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        regions = self._tile_regions(full_w, full_h)

        # 1) Detect boxes on each tile (RGB -> BGR for PP-OCR)
        raw_boxes: list[tuple[float, float, float, float]] = []
        with self._lock:
            for (x1, y1, x2, y2) in regions:
                roi_bgr = np.ascontiguousarray(rgb[y1:y2, x1:x2, ::-1])
                rh, rw = roi_bgr.shape[:2]
                if rh < 2 or rw < 2:
                    continue
                scale = min(self.det_w / float(rw), self.det_h / float(rh))
                nw = max(1, min(self.det_w, int(round(rw * scale))))
                nh = max(1, min(self.det_h, int(round(rh * scale))))
                resized = cv2.resize(roi_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
                canvas = np.zeros((self.det_h, self.det_w, 3), dtype=np.uint8)
                canvas[:nh, :nw] = resized
                det_inp = (canvas.astype(np.float32) / 255.0 - mean) / std
                det_inp = np.ascontiguousarray(det_inp.transpose(2, 0, 1)[None, ...])
                self._det_req.infer({0: det_inp})
                pred = self._det_req.get_output_tensor(0).data
                boxes, _ = self._post_det(pred, (self.det_h, self.det_w))
                for b in boxes:
                    xs = [float(v) / scale + x1 for v in b[:, 0]]
                    ys = [float(v) / scale + y1 for v in b[:, 1]]
                    bx1 = max(0.0, min(float(full_w), min(xs) - 2.0))
                    by1 = max(0.0, min(float(full_h), min(ys) - 2.0))
                    bx2 = max(0.0, min(float(full_w), max(xs) + 2.0))
                    by2 = max(0.0, min(float(full_h), max(ys) + 2.0))
                    if bx2 - bx1 < 4.0 or by2 - by1 < 4.0:
                        continue
                    raw_boxes.append((bx1, by1, bx2, by2))

            # 2) Stitch boxes cut by tile boundaries: merge horizontally-overlapping
            #    same-row boxes (union box = full text line across adjacent tiles).
            boxes_work = list(raw_boxes)
            merged_any = True
            guard = 0
            while merged_any and guard < 8:
                guard += 1
                merged_any = False
                merged: list[tuple[float, float, float, float]] = []
                for b in boxes_work:
                    bh = max(1.0, b[3] - b[1])
                    for i, m in enumerate(merged):
                        mh = max(1.0, m[3] - m[1])
                        vo = min(b[3], m[3]) - max(b[1], m[1])
                        ho = min(b[2], m[2]) - max(b[0], m[0])
                        if vo / min(bh, mh) >= 0.55 and ho > 6.0:
                            merged[i] = (min(b[0], m[0]), min(b[1], m[1]), max(b[2], m[2]), max(b[3], m[3]))
                            merged_any = True
                            break
                    else:
                        merged.append(b)
                boxes_work = merged
            unique_boxes: list[tuple[float, float, float, float]] = []
            for b in boxes_work:
                if any(self._iou(b, u) > 0.55 for u in unique_boxes):
                    continue
                unique_boxes.append(b)
                if len(unique_boxes) >= 220:
                    break

            # 3) Recognize each unique box (long lines are split into overlapping chunks)
            items: list[dict[str, Any]] = []
            for (bx1, by1, bx2, by2) in unique_boxes:
                ix1, iy1 = int(np.floor(bx1)), int(np.floor(by1))
                ix2, iy2 = int(np.ceil(bx2)), int(np.ceil(by2))
                crop_bgr = np.ascontiguousarray(rgb[iy1:iy2, ix1:ix2, ::-1])
                ch, cw = crop_bgr.shape[:2]
                if ch < 2 or cw < 2:
                    continue
                txt, sc = self._rec_long(crop_bgr)
                if not txt or sc < self.min_score:
                    continue
                items.append({"text": txt, "score": round(sc, 3), "x1": bx1, "y1": by1, "x2": bx2, "y2": by2})

        text = format_ocr_items(items)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.last_latency_ms = dt_ms
        return {
            "ok": True,
            "text": text,
            "count": len(items),
            "latency_ms": round(dt_ms, 1),
            "device": self.device,
            "tiles": len(regions),
            "items": items,
        }
