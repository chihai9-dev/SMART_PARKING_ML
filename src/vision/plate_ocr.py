"""Nhận diện và chuẩn hóa biển số xe Việt Nam."""

from __future__ import annotations

import re
from typing import Any, Optional

import numpy as np

from src.vision.char_pipeline import get_custom_char_alpr
from src.vision.plate_detect import annotate_plate, find_plate_regions
from src.vision.preprocess import (
    ImageInput,
    image_to_jpeg_base64,
    load_image,
    preprocess_for_ocr,
    resize_max,
)

# 51A12345, 51AB12345, 59B112345, cho phép OCR nhầm O/0
_PLATE_RE = re.compile(r"^\d{2}[A-Z]{1,3}\d?\d{4,6}$")


_OCR_DIGIT_FIX = {"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "Z": "2", "S": "5"}
_OCR_LETTER_FIX = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B"}


def normalize_plate(raw: Optional[str]) -> str:
    """Chuẩn hóa biển số Việt Nam và sửa một số lỗi OCR thường gặp.

    OCR camera hay nhầm O/0, I/1, S/5... Vì phần đầu biển có thể là chữ
    còn phần đuôi chủ yếu là số, hàm xử lý từng vùng thay vì đổi toàn chuỗi.
    """
    if raw is None:
        return ""
    text = re.sub(r"[^A-Z0-9]", "", str(raw).upper())
    if not text:
        return ""

    chars = list(text)

    # Hai ký tự đầu luôn là mã tỉnh/thành dạng số.
    for i in range(min(2, len(chars))):
        chars[i] = _OCR_DIGIT_FIX.get(chars[i], chars[i])

    if len(chars) <= 2:
        return "".join(chars)

    # Một số seri xe máy có dạng chữ + chữ số (ví dụ B1). Nếu phần sau
    # chữ số seri còn 4-6 chữ số thì giữ riêng chữ số đó khỏi phần số cuối.
    alphanumeric_series = (
        len(chars) > 4
        and (chars[2].isalpha() or chars[2] in _OCR_LETTER_FIX)
        and (chars[3].isdigit() or chars[3] in _OCR_DIGIT_FIX)
        and 4 <= len(chars) - 4 <= 6
    )

    # Phần sau mã tỉnh: tìm chuỗi số ở cuối, thường dài 4-6 ký tự.
    # Các ký tự ngay trước phần số được coi là seri chữ và sửa 0/1/... -> O/I/...
    tail_len = 0
    for ch in reversed(chars):
        if ch.isdigit():
            tail_len += 1
        else:
            break
    tail_len = min(tail_len, 6)
    prefix_end = len(chars) - tail_len if tail_len >= 4 else min(len(chars), 5)
    if alphanumeric_series:
        prefix_end = 3

    for i in range(2, prefix_end):
        if chars[i].isdigit():
            chars[i] = _OCR_LETTER_FIX.get(chars[i], chars[i])

    # Phần số cuối: sửa ký tự OCR bị đọc thành chữ.
    digit_start = 4 if alphanumeric_series else max(prefix_end, 2)
    if alphanumeric_series:
        chars[3] = _OCR_DIGIT_FIX.get(chars[3], chars[3])
    for i in range(digit_start, len(chars)):
        chars[i] = _OCR_DIGIT_FIX.get(chars[i], chars[i])

    return "".join(chars)


def is_valid_vn_plate(plate: str) -> bool:
    """Kiểm tra biển đã chuẩn hóa có dạng biển VN thông dụng."""
    return bool(_PLATE_RE.match(normalize_plate(plate)))


def plates_match(entry_plate: str, exit_plate: str) -> bool:
    """Hai biển khớp sau khi chuẩn hóa."""
    a, b = normalize_plate(entry_plate), normalize_plate(exit_plate)
    if not a or not b:
        return False
    return a == b


def _pick_best_ocr_text(items: list[tuple[str, float]]) -> tuple[str, float]:
    """Ưu tiên chuỗi giống biển số, sau đó theo độ tin cậy."""
    scored: list[tuple[float, str, float]] = []
    for text, conf in items:
        plate = normalize_plate(text)
        bonus = 2.0 if is_valid_vn_plate(plate) else (0.5 if plate else -1.0)
        scored.append((bonus + conf, plate or normalize_plate(text), conf))
    if not scored:
        return "", 0.0
    scored.sort(reverse=True)
    return scored[0][1], float(scored[0][2])


def _assemble_from_items(items: list[tuple[str, float]]) -> tuple[str, float]:
    """Gộp nhiều dòng OCR (biển xe máy 2 hàng) thành một biển."""
    if not items:
        return "", 0.0
    joined = normalize_plate("".join(text for text, _ in items))
    best, conf = _pick_best_ocr_text(items)
    if is_valid_vn_plate(joined) and (not is_valid_vn_plate(best) or len(joined) >= len(best)):
        avg = sum(c for _, c in items) / max(len(items), 1)
        return joined, float(avg)
    if is_valid_vn_plate(best):
        return best, conf
    return joined or best, conf


class PlateRecognizer:
    """Tìm vùng biển trong ảnh, rồi OCR (RapidOCR → EasyOCR → Tesseract)."""

    def __init__(self) -> None:
        self._rapid = None
        self._rapid_failed = False
        self._easyocr_reader = None
        self._easyocr_failed = False

    def _rapidocr(self):
        if self._rapid_failed:
            return None
        if self._rapid is not None:
            return self._rapid
        try:
            try:
                from rapidocr import RapidOCR
            except ImportError:
                from rapidocr_onnxruntime import RapidOCR
            self._rapid = RapidOCR()
            return self._rapid
        except Exception:
            self._rapid_failed = True
            return None

    def _easyocr(self):
        if self._easyocr_failed:
            return None
        if self._easyocr_reader is not None:
            return self._easyocr_reader
        try:
            import easyocr

            self._easyocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
            return self._easyocr_reader
        except Exception:
            self._easyocr_failed = True
            return None

    def _ocr_image(self, image_bgr: np.ndarray) -> tuple[list[tuple[str, float]], str]:
        """OCR nhiều biến thể ảnh để tăng khả năng đọc biển số webcam."""
        image_bgr = resize_max(image_bgr, 1600)
        variants: list[np.ndarray] = [image_bgr]

        try:
            import cv2
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(
                gray, None, fx=2.0, fy=2.0,
                interpolation=cv2.INTER_CUBIC,
            )
            clahe = cv2.createCLAHE(
                clipLimit=2.5, tileGridSize=(8, 8)
            ).apply(gray)
            denoise = cv2.bilateralFilter(
                clahe, 5, 40, 40
            )
            _, otsu = cv2.threshold(
                denoise, 0, 255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU,
            )
            adaptive = cv2.adaptiveThreshold(
                denoise, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 31, 7,
            )
            variants.extend([
                cv2.cvtColor(denoise, cv2.COLOR_GRAY2BGR),
                cv2.cvtColor(otsu, cv2.COLOR_GRAY2BGR),
                cv2.cvtColor(adaptive, cv2.COLOR_GRAY2BGR),
            ])
        except Exception:
            pass

        def run_rapid(image: np.ndarray) -> list[tuple[str, float]]:
            rapid = self._rapidocr()
            if rapid is None:
                return []

            try:
                output = rapid(image[:, :, ::-1])
                items: list[tuple[str, float]] = []

                if hasattr(output, "txts") and output.txts:
                    scores = list(getattr(output, "scores", []) or [])
                    for i, txt in enumerate(output.txts):
                        text = str(txt).strip()
                        if text:
                            score = float(scores[i]) if i < len(scores) else 0.0
                            items.append((text, score))
                else:
                    rows = output[0] if isinstance(output, tuple) else output
                    if rows:
                        for row in rows:
                            if row is None:
                                continue
                            if isinstance(row, dict):
                                text = str(
                                    row.get("txt")
                                    or row.get("text")
                                    or ""
                                ).strip()
                                score = float(row.get("score") or 0)
                                if text:
                                    items.append((text, score))
                            elif len(row) >= 3:
                                text = str(row[1]).strip()
                                if text:
                                    items.append(
                                        (text, float(row[2]))
                                    )
                return items
            except Exception as exc:
                print(f"RapidOCR frame error: {exc}")
                return []

        # Ảnh gốc được thử trước; grayscale quá mạnh đôi khi làm
        # detector của RapidOCR mất chữ nhỏ trên webcam.
        for variant in variants:
            items = run_rapid(variant)
            if items:
                return items, "rapidocr"

        reader = self._easyocr()
        if reader is not None:
            for variant in variants[:2]:
                try:
                    results = reader.readtext(
                        variant[:, :, ::-1]
                    )
                    items = [
                        (str(text), float(conf))
                        for _, text, conf in results
                        if str(text).strip()
                    ]
                    if items:
                        return items, "easyocr"
                except Exception as exc:
                    print(f"EasyOCR frame error: {exc}")

        best_items: list[tuple[str, float]] = []

        for variant in variants:
            for psm in (7, 6, 11, 13):
                result = _try_tesseract(
                    variant,
                    psm=psm,
                )
                if result is None:
                    continue

                plate, conf, raw = result
                if not raw:
                    continue

                score = (
                    (2.0 if is_valid_vn_plate(plate) else 0.0)
                    + conf
                    + min(len(plate), 10) / 100.0
                )
                current_score = (
                    (
                        2.0
                        if any(
                            is_valid_vn_plate(normalize_plate(t))
                            for t, _ in best_items
                        )
                        else 0.0
                    )
                    + (
                        best_items[0][1]
                        if best_items
                        else 0.0
                    )
                )

                if not best_items or score > current_score:
                    best_items = [(raw, conf)]

        return best_items, "tesseract" if best_items else "none"

    def _recognize_custom_region(
        self,
        region: dict[str, Any],
        include_char_crops_b64: bool = False,
    ) -> dict[str, Any]:
        custom = get_custom_char_alpr()
        res = custom.recognize_plate_crop(
            region["crop"],
            include_char_crops_b64=include_char_crops_b64,
        )
        plate = normalize_plate(res.get("plate"))
        conf = float(res.get("confidence", 0.0))
        out: dict[str, Any] = {
            "plate": plate,
            "raw_candidates": [(res.get("plate") or "", conf)],
            "confidence": conf,
            "engine": res.get("engine", "yolo_plate_charseg_hog_svm"),
            "valid": is_valid_vn_plate(plate),
            "bbox": region["bbox"],
            "region_score": region["score"],
            "line_count": res.get("line_count", 0),
            "characters": res.get("characters", []),
        }
        if res.get("char_annotated_jpeg_b64"):
            out["char_annotated_jpeg_b64"] = res["char_annotated_jpeg_b64"]
        return out

    def recognize(
        self,
        source: ImageInput,
        engine_mode: str = "auto",
        include_char_crops_b64: bool = True,
    ) -> dict[str, Any]:
        image = resize_max(load_image(source), 1600)
        regions = find_plate_regions(image)
        custom = get_custom_char_alpr()
        use_custom = (
            engine_mode == "custom"
            or (engine_mode == "auto" and custom.is_available)
        )

        engine = "yolo_plate_charseg_hog_svm" if use_custom else "none"
        best: dict[str, Any] | None = None

        if use_custom and not custom.is_available:
            best = {
                "plate": "",
                "raw_candidates": [],
                "confidence": 0.0,
                "engine": "custom_unavailable",
                "valid": False,
                "bbox": regions[0]["bbox"] if regions else [0, 0, image.shape[1], image.shape[0]],
                "line_count": 0,
                "characters": [],
                "message": (
                    "Chưa có model phân loại ký tự. Hãy chạy: python train_char_classifier.py"
                ),
            }
        else:
            for region in regions:
                if use_custom:
                    candidate = self._recognize_custom_region(
                        region,
                        include_char_crops_b64=include_char_crops_b64,
                    )
                    engine = candidate["engine"]
                else:
                    items, engine = self._ocr_image(region["crop"])
                    plate, conf = _assemble_from_items(items)
                    candidate = {
                        "plate": plate,
                        "raw_candidates": items,
                        "confidence": conf,
                        "engine": engine,
                        "valid": is_valid_vn_plate(plate),
                        "bbox": region["bbox"],
                        "region_score": region["score"],
                        "line_count": 0,
                        "characters": [],
                    }
                if best is None:
                    best = candidate
                else:
                    best_key = (
                        int(best["valid"]),
                        len(best.get("characters", [])) if best["valid"] else 0,
                        best["confidence"],
                        best.get("region_score", 0),
                    )
                    new_key = (
                        int(candidate["valid"]),
                        len(candidate.get("characters", [])) if candidate["valid"] else 0,
                        candidate["confidence"],
                        candidate["region_score"],
                    )
                    if new_key > best_key:
                        best = candidate
                if candidate["valid"] and candidate["confidence"] >= 0.55:
                    break

            # Dự phòng an toàn ở chế độ auto: nếu ảnh quá mờ khiến bộ tách ký tự không tìm đủ chuỗi hợp lệ
            if (
                engine_mode == "auto"
                and use_custom
                and (best is None or not best.get("valid"))
            ):
                for region in regions[:2]:
                    items, fb_engine = self._ocr_image(region["crop"])
                    if not items:
                        continue
                    fb_plate, fb_conf = _assemble_from_items(items)
                    if is_valid_vn_plate(fb_plate):
                        best = {
                            "plate": fb_plate,
                            "raw_candidates": items,
                            "confidence": fb_conf,
                            "engine": fb_engine,
                            "valid": True,
                            "bbox": region["bbox"],
                            "region_score": region["score"],
                            "line_count": best.get("line_count", 0) if best else 0,
                            "characters": best.get("characters", []) if best else [],
                            "char_annotated_jpeg_b64": best.get("char_annotated_jpeg_b64") if best else None,
                        }
                        break

        if best is None:
            best = {
                "plate": "",
                "raw_candidates": [],
                "confidence": 0.0,
                "engine": engine,
                "valid": False,
                "bbox": [0, 0, image.shape[1], image.shape[0]],
            }

        if engine == "none" and not best["plate"]:
            best["message"] = "Chưa cài engine OCR. Chạy: python -m pip install rapidocr onnxruntime"

        bbox = best.get("bbox") or [0, 0, image.shape[1], image.shape[0]]
        x, y, bw, bh = bbox
        crop = image[y:y + bh, x:x + bw]
        if crop.size == 0:
            crop = image
        annotated = annotate_plate(image, bbox, best.get("plate") or "")
        best["crop_jpeg_b64"] = image_to_jpeg_base64(crop)
        best["annotated_jpeg_b64"] = image_to_jpeg_base64(annotated)
        return best


_DEFAULT_RECOGNIZER: Optional[PlateRecognizer] = None


def get_recognizer() -> PlateRecognizer:
    global _DEFAULT_RECOGNIZER
    if _DEFAULT_RECOGNIZER is None:
        _DEFAULT_RECOGNIZER = PlateRecognizer()
    return _DEFAULT_RECOGNIZER


def recognize_plate(
    source: ImageInput,
    include_char_crops_b64: bool = True,
) -> dict[str, Any]:
    """Nhận diện biển số từ ảnh (đường dẫn, bytes hoặc ndarray)."""
    return get_recognizer().recognize(source, include_char_crops_b64=include_char_crops_b64)


def _try_tesseract(image_bgr: np.ndarray, psm: int = 7) -> Optional[tuple[str, float, str]]:
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return None
    rgb = image_bgr[:, :, ::-1]
    pil = Image.fromarray(rgb)
    raw = pytesseract.image_to_string(
        pil,
        config=f"--psm {psm} -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-.",
    )
    plate = normalize_plate(raw)
    conf = 0.7 if is_valid_vn_plate(plate) else 0.3 if plate else 0.0
    return plate, conf, raw.strip()
