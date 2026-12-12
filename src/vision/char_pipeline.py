"""Pipeline tự xây: Cắt ảnh biển số thành từng ảnh ký tự → Sắp xếp 1–2 dòng từ trên xuống → HOG + SVM."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import re
import time
import warnings
from pathlib import Path
from typing import Any, Optional, Sequence

import joblib
import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

from src.features.char_hog import CHAR_IMAGE_SIZE, extract_char_hog_features, preprocess_char_crop
from src.vision.preprocess import image_to_jpeg_base64

ROOT = Path(__file__).resolve().parents[2]
CHAR_YOLO_ONNX_PATH = ROOT / "models" / "vision" / "char_detect.onnx"
CHAR_SVM_MODEL_PATH = ROOT / "models" / "classification" / "char_svm_model.joblib"
CHAR_SVM_NPZ_PATH = ROOT / "models" / "classification" / "char_svm_weights.npz"
CHAR_LOGISTIC_MODEL_PATH = ROOT / "models" / "classification" / "char_logistic_regression_model.joblib"
CHAR_LDA_MODEL_PATH = ROOT / "models" / "classification" / "char_lda_model.joblib"
CHAR_DECISION_TREE_MODEL_PATH = ROOT / "models" / "classification" / "char_decision_tree_model.joblib"
CHAR_COMPARISON_JSON_PATH = ROOT / "outputs" / "results" / "char_algorithm_comparison.json"

PARALLEL_CHAR_MODELS_SPEC: tuple[tuple[str, str, Path], ...] = (
    ("SVM_RBF", "HOG + SVM (RBF)", CHAR_SVM_MODEL_PATH),
    ("LogisticRegression", "HOG + Logistic Regression", CHAR_LOGISTIC_MODEL_PATH),
    ("LDA", "HOG + LDA", CHAR_LDA_MODEL_PATH),
    ("DecisionTree", "HOG + Decision Tree", CHAR_DECISION_TREE_MODEL_PATH),
)
_VN_PLATE_VALID_RE = re.compile(r"^\d{2}[A-Z]{1,3}\d?\d{4,6}$")

VN_DIGITS = set("0123456789")
VN_LETTERS = set("ABCDEFGHKLMNPRSTUVXYZ")


@dataclass
class CharDetection:
    bbox: list[int]  # [x, y, w, h] trong tọa độ ảnh biển số
    cx: float
    cy: float
    w: float
    h: float
    det_conf: float
    crop: np.ndarray
    row: int = 1
    col: int = 1


def _compute_iou(box_a: Sequence[int], box_b: Sequence[int]) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    x0 = max(ax, bx)
    y0 = max(ay, by)
    x1 = min(ax + aw, bx + bw)
    y1 = min(ay + ah, by + bh)
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return float(inter / max(union, 1))


def deduplicate_char_boxes(
    detections: list[CharDetection],
    iou_thresh: float = 0.42,
) -> list[CharDetection]:
    """Khử box ký tự trùng nhau hoặc nằm lọt bên trong nhau, giữ box tin cậy cao hơn."""
    ordered = sorted(detections, key=lambda d: (d.det_conf, d.w * d.h), reverse=True)
    kept: list[CharDetection] = []
    for det in ordered:
        is_dup = False
        ax, ay, aw, ah = det.bbox
        a_area = max(aw * ah, 1)
        for existing in kept:
            if _compute_iou(det.bbox, existing.bbox) >= iou_thresh:
                is_dup = True
                break
            bx, by, bw, bh = existing.bbox
            inter_w = max(0, min(ax + aw, bx + bw) - max(ax, bx))
            inter_h = max(0, min(ay + ah, by + bh) - max(ay, by))
            inter = inter_w * inter_h
            b_area = max(bw * bh, 1)
            # Một box nằm lọt > 72% diện tích trong box kia (VD lỗ bên trong số 0, 8, B)
            if inter / float(min(a_area, b_area)) >= 0.72:
                is_dup = True
                break
            dx = abs(det.cx - existing.cx)
            dy = abs(det.cy - existing.cy)
            min_w = min(det.w, existing.w)
            min_h = min(det.h, existing.h)
            if dx < 0.35 * min_w and dy < 0.35 * min_h:
                is_dup = True
                break
        if not is_dup:
            kept.append(det)
    return kept


def _estimate_plate_slope(detections: Sequence[CharDetection]) -> float:
    """Ước lượng độ dốc nghiêng ngang a = dy/dx của dòng chữ từ các cặp ký tự lân cận cùng hàng."""
    if len(detections) < 3:
        return 0.0
    med_w = float(np.median([d.w for d in detections]))
    med_h = float(np.median([d.h for d in detections]))
    if med_w <= 1.0 or med_h <= 1.0:
        return 0.0

    slopes: list[float] = []
    by_x = sorted(detections, key=lambda d: d.cx)
    n = len(by_x)
    for i in range(n):
        for j in range(i + 1, n):
            dx = by_x[j].cx - by_x[i].cx
            if dx < 0.45 * med_w:
                continue
            if dx > 2.8 * med_w:
                break
            dy = by_x[j].cy - by_x[i].cy
            # Loại bỏ cặp nhảy khác dòng trên biển 2 dòng (khác dòng thường |dy| > 0.85 * med_h)
            if abs(dy) <= 0.62 * med_h:
                slope = dy / dx
                if abs(slope) <= 0.45:
                    slopes.append(float(slope))

    if len(slopes) < 2:
        return 0.0
    return float(np.clip(np.median(slopes), -0.42, 0.42))


def sort_characters_vn_plate(
    detections: list[CharDetection],
) -> tuple[list[CharDetection], int]:
    """Sắp xếp danh sách ký tự theo đúng thứ tự đọc biển số VN từ trên xuống, trái sang phải.

    Xử lý đồng thời biển 1 dòng (ô tô dài) và biển 2 dòng (xe máy / ô tô vuông), kể cả khi nghiêng:
    1. Ước lượng độ dốc dòng chữ `slope` từ các cặp ký tự kề nhau để bù góc nghiêng:
       `y_corr = cy - slope * (cx - mean_cx)`.
    2. Nếu độ trải `max(y_corr) - min(y_corr) < 0.60 * median(h)` → biển 1 dòng, sắp xếp trái → phải.
    3. Ngược lại → phân cụm K-Means 1D (k=2) trên `y_corr` để tách Dòng 1 (trên) và Dòng 2 (dưới),
       sắp xếp từng dòng từ trái sang phải rồi nối `Dòng 1 + Dòng 2`.
    """
    if not detections:
        return [], 0
    if len(detections) == 1:
        only = detections[0]
        only.row = 1
        only.col = 1
        return [only], 1

    heights = np.array([d.h for d in detections], dtype=np.float32)
    median_h = float(np.median(heights)) if heights.size else 1.0
    xs = np.array([d.cx for d in detections], dtype=np.float32)
    ys = np.array([d.cy for d in detections], dtype=np.float32)
    mean_x = float(np.mean(xs))
    mean_y = float(np.mean(ys))

    slope = _estimate_plate_slope(detections)
    y_corr = ys - slope * (xs - mean_x)
    x_proj = xs + slope * (ys - mean_y)

    def _finalize_single_line(items: Sequence[CharDetection]) -> tuple[list[CharDetection], int]:
        pairs = sorted(
            zip(items, x_proj.tolist()),
            key=lambda pair: pair[1],
        )
        ordered_single: list[CharDetection] = []
        for col_idx, (det, _) in enumerate(pairs, start=1):
            det.row = 1
            det.col = col_idx
            ordered_single.append(det)
        return ordered_single, 1

    y_span = float(np.max(y_corr) - np.min(y_corr))
    if y_span < 0.60 * median_h or len(detections) < 4:
        return _finalize_single_line(detections)

    # K-Means 1D (k=2) xác định trên tọa độ y đã bù góc nghiêng
    c_top = float(np.min(y_corr))
    c_bot = float(np.max(y_corr))
    for _ in range(15):
        assign_top = np.abs(y_corr - c_top) <= np.abs(y_corr - c_bot)
        if not np.any(assign_top) or np.all(assign_top):
            break
        new_top = float(np.mean(y_corr[assign_top]))
        new_bot = float(np.mean(y_corr[~assign_top]))
        if abs(new_top - c_top) < 1e-3 and abs(new_bot - c_bot) < 1e-3:
            c_top, c_bot = new_top, new_bot
            break
        c_top, c_bot = new_top, new_bot

    if c_top > c_bot:
        c_top, c_bot = c_bot, c_top

    if (c_bot - c_top) < 0.60 * median_h:
        return _finalize_single_line(detections)

    top_pairs: list[tuple[CharDetection, float]] = []
    bottom_pairs: list[tuple[CharDetection, float]] = []
    for det, yc, xp in zip(detections, y_corr.tolist(), x_proj.tolist()):
        if abs(yc - c_top) <= abs(yc - c_bot):
            top_pairs.append((det, xp))
        else:
            bottom_pairs.append((det, xp))

    if len(top_pairs) < 2 or len(bottom_pairs) < 2:
        return _finalize_single_line(detections)

    top_pairs.sort(key=lambda pair: pair[1])
    bottom_pairs.sort(key=lambda pair: pair[1])

    top_row: list[CharDetection] = []
    for col_idx, (det, _) in enumerate(top_pairs, start=1):
        det.row = 1
        det.col = col_idx
        top_row.append(det)

    bottom_row: list[CharDetection] = []
    for col_idx, (det, _) in enumerate(bottom_pairs, start=1):
        det.row = 2
        det.col = col_idx
        bottom_row.append(det)

    return top_row + bottom_row, 2


def _split_wide_component(
    binary_roi: np.ndarray,
    bx: int,
    by: int,
    bw: int,
    bh: int,
    expected_char_w: float,
) -> list[tuple[int, int, int, int]]:
    """Tách thành phần liên thông bị dính ngang (2–3 ký tự chạm nhau) tại thung lũng nét dọc."""
    n_parts = int(round(bw / max(expected_char_w, 6.0)))
    n_parts = max(1, min(n_parts, 3))
    if n_parts == 1 or bw < 14:
        return [(bx, by, bw, bh)]

    col_proj = np.sum(binary_roi > 0, axis=0).astype(np.float32)
    if col_proj.size < n_parts * 4:
        return [(bx, by, bw, bh)]

    cuts: list[int] = [0]
    for k in range(1, n_parts):
        ideal = int(round(k * bw / float(n_parts)))
        win = max(2, int(round(bw * 0.16)))
        lo = max(cuts[-1] + 3, ideal - win)
        hi = min(bw - 3, ideal + win)
        if lo >= hi:
            cuts.append(ideal)
            continue
        valley_rel = int(np.argmin(col_proj[lo:hi]))
        valley_idx = lo + valley_rel
        # Chỉ cắt nếu tại thung lũng mật độ nét thực sự thấp hơn trung bình đáng kể
        if col_proj[valley_idx] <= 0.72 * float(np.mean(col_proj)):
            cuts.append(valley_idx)
        else:
            return [(bx, by, bw, bh)]
    cuts.append(bw)

    sub_boxes: list[tuple[int, int, int, int]] = []
    for x_start, x_end in zip(cuts[:-1], cuts[1:]):
        sw = x_end - x_start
        if sw < 3:
            continue
        sub = binary_roi[:, x_start:x_end]
        ys = np.where(np.sum(sub > 0, axis=1) > 0)[0]
        if ys.size >= 3:
            sy0, sy1 = int(ys[0]), int(ys[-1]) + 1
            sub_boxes.append((bx + x_start, by + sy0, sw, max(4, sy1 - sy0)))
        else:
            sub_boxes.append((bx + x_start, by, sw, bh))
    return sub_boxes or [(bx, by, bw, bh)]


def _deskew_plate_if_tilted(plate_bgr: np.ndarray) -> np.ndarray:
    """Tự động xoay thẳng ảnh biển số nếu phát hiện khung nền sáng của biển bị nghiêng (2.5° – 24°)."""
    if cv2 is None or plate_bgr is None or plate_bgr.size == 0:
        return plate_bgr
    h, w = plate_bgr.shape[:2]
    if h < 24 or w < 36:
        return plate_bgr

    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bright = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = max(5, (min(h, w) // 8) | 1)
    closed = cv2.morphologyEx(
        bright, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    )
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return plate_bgr

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 0.32 * (h * w):
        return plate_bgr

    (_, _), (rw, rh), angle = cv2.minAreaRect(largest)
    if rw <= 1 or rh <= 1:
        return plate_bgr
    if rw < rh:
        angle += 90.0
    if angle > 45.0:
        angle -= 90.0
    if angle < -45.0:
        angle += 90.0

    if not (2.5 <= abs(angle) <= 24.0):
        return plate_bgr

    center = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        plate_bgr,
        rot_mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _extract_candidates_from_binary(
    binary: np.ndarray,
    work_w: int,
    work_h: int,
) -> list[tuple[int, int, int, int, float]]:
    """Lọc các connected components có hình thái giống ký tự biển số từ một mặt nạ nhị phân."""
    if cv2 is None:
        return []

    aspect_plate = work_w / float(max(work_h, 1))
    min_h_ratio = 0.16
    max_h_ratio = 0.90 if aspect_plate >= 2.4 else 0.62

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    raw_boxes: list[tuple[int, int, int, int, float]] = []

    for lbl in range(1, num_labels):
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])

        rh = bh / float(work_h)
        rw = bw / float(work_w)
        if not (min_h_ratio <= rh <= max_h_ratio):
            continue
        if rw < 0.012 or rw > 0.46:
            continue

        # Loại bỏ khung viền biển số chạm sát nhiều cạnh ngoài
        touches = (
            int(bx <= 1)
            + int(by <= 1)
            + int(bx + bw >= work_w - 1)
            + int(by + bh >= work_h - 1)
        )
        if touches >= 2:
            continue

        cx = bx + bw / 2.0
        cy = by + bh / 2.0
        if cx < 0.045 * work_w or cx > 0.955 * work_w or cy < 0.05 * work_h or cy > 0.95 * work_h:
            continue

        char_ar = bw / float(max(bh, 1))
        fill_ratio = area / float(max(bw * bh, 1))
        if char_ar < 0.11 or char_ar > 2.35:
            continue
        if fill_ratio < 0.12 or fill_ratio > 0.90:
            continue

        # Nếu 2 ký tự dính nhau (char_ar > 0.92), thử tách tại thung lũng dọc
        if char_ar > 0.92:
            comp_mask = (labels[by : by + bh, bx : bx + bw] == lbl).astype(np.uint8) * 255
            expected_w = 0.48 * bh
            parts = _split_wide_component(comp_mask, bx, by, bw, bh, expected_w)
            for sx, sy, sw, sh in parts:
                s_ar = sw / float(max(sh, 1))
                if 0.11 <= s_ar <= 0.98 and (sh / float(work_h)) >= min_h_ratio * 0.85:
                    raw_boxes.append((sx, sy, sw, sh, 0.84))
        else:
            ar_score = 1.0 - min(abs(char_ar - 0.48) / 0.65, 0.45)
            raw_boxes.append((bx, by, bw, bh, float(np.clip(ar_score, 0.55, 0.98))))

    if not raw_boxes:
        return []

    # Lọc đồng nhất chiều cao: trên cùng 1 biển số, các ký tự có chiều cao xấp xỉ nhau;
    # dấu gạch ngang '-', dấu chấm '.' và đinh ốc có chiều cao nhỏ hơn hẳn median_h.
    best_cluster: list[tuple[int, int, int, int, float]] = []
    for ref in raw_boxes:
        ref_h = ref[3]
        cluster = [
            b
            for b in raw_boxes
            if 0.68 * ref_h <= b[3] <= 1.42 * ref_h and b[2] <= 1.05 * ref_h
        ]
        if len(cluster) > len(best_cluster):
            best_cluster = cluster

    if not best_cluster:
        return []

    med_h = float(np.median([b[3] for b in best_cluster]))
    filtered = [
        b
        for b in best_cluster
        if 0.68 * med_h <= b[3] <= 1.40 * med_h and b[2] <= 1.05 * med_h
    ]
    return filtered


def _score_segmentation_pass(dets: list[CharDetection], plate_w: int, plate_h: int) -> float:
    """Chấm điểm một phương án tách ký tự dựa trên số lượng ký tự biển VN (7–9) và độ đều."""
    n = len(dets)
    if n == 0:
        return -10.0

    # Biển số Việt Nam phổ biến có 7, 8 hoặc 9 ký tự
    if n in (8, 9):
        count_score = 5.0
    elif n == 7:
        count_score = 4.2
    elif n in (6, 10):
        count_score = 2.0
    elif 4 <= n <= 12:
        count_score = 0.6
    else:
        count_score = -2.0

    hs = np.array([d.h for d in dets], dtype=np.float32)
    h_cv = float(np.std(hs) / max(float(np.mean(hs)), 1.0))
    uniformity_score = max(0.0, 1.5 - 3.0 * h_cv)

    ordered, line_count = sort_characters_vn_plate(list(dets))
    layout_bonus = 0.0
    aspect = plate_w / float(max(plate_h, 1))
    if line_count == 2 and aspect < 2.5:
        top_n = sum(1 for d in ordered if d.row == 1)
        bot_n = sum(1 for d in ordered if d.row == 2)
        if top_n in (3, 4) and bot_n in (4, 5):
            layout_bonus = 2.2
    elif line_count == 1 and aspect >= 2.2 and n in (7, 8, 9):
        layout_bonus = 2.0

    return count_score + uniformity_score + layout_bonus


def segment_characters_opencv(
    plate_bgr: np.ndarray,
    pad_ratio: float = 0.06,
) -> list[CharDetection]:
    """Tách ảnh vùng biển số thành danh sách từng ảnh ký tự riêng biệt bằng đa tầng hình thái học."""
    if cv2 is None or plate_bgr is None or plate_bgr.size == 0:
        return []

    orig_h, orig_w = plate_bgr.shape[:2]
    if orig_h < 12 or orig_w < 24:
        return []

    aspect = orig_w / float(max(orig_h, 1))
    target_h = 120 if aspect >= 2.4 else 170
    scale = target_h / float(orig_h)
    work_w = max(32, int(round(orig_w * scale)))
    work_h = max(24, int(round(orig_h * scale)))
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    work_bgr = cv2.resize(plate_bgr, (work_w, work_h), interpolation=interp)

    gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(6, 6)).apply(gray)
    smooth = cv2.bilateralFilter(clahe, 5, 35, 35)

    # Khử viền khung ngoài mảnh (2% và 5.5% sát mép) để cắt cầu nối giữa chữ và ốc vít/khung biển số
    border_x = max(1, int(round(work_w * 0.018)))
    border_y = max(1, int(round(work_h * 0.025)))
    deep_bx = max(2, int(round(work_w * 0.038)))
    deep_by = max(2, int(round(work_h * 0.058)))

    def _trim_outer_frame(mask: np.ndarray, bx_pad: int = border_x, by_pad: int = border_y) -> np.ndarray:
        out = mask.copy()
        out[:by_pad, :] = 0
        out[-by_pad:, :] = 0
        out[:, :bx_pad] = 0
        out[:, -bx_pad:] = 0
        return out

    # 5 phép nhị phân hóa bổ trợ nhau (chịu bóng đổ, ốc vít chạm đầu chữ, và nền trắng/vàng)
    adapt_1 = cv2.adaptiveThreshold(
        smooth, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 29, 8
    )
    adapt_2 = cv2.adaptiveThreshold(
        smooth, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 12
    )
    adapt_deep = cv2.morphologyEx(
        _trim_outer_frame(adapt_1, deep_bx, deep_by),
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
    )

    bh_ksize = max(15, (work_h // 5) | 1)
    bh_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (bh_ksize, bh_ksize))
    blackhat = cv2.morphologyEx(clahe, cv2.MORPH_BLACKHAT, bh_kernel)
    _, bh_otsu = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    inner = smooth[border_y : work_h - border_y, border_x : work_w - border_x]
    otsu_full = np.zeros_like(smooth)
    if inner.size > 0:
        _, inner_bin = cv2.threshold(inner, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        otsu_full[border_y : work_h - border_y, border_x : work_w - border_x] = inner_bin

    passes = [
        _trim_outer_frame(adapt_1),
        _trim_outer_frame(adapt_2),
        adapt_deep,
        _trim_outer_frame(bh_otsu),
        otsu_full,
    ]

    best_dets: list[CharDetection] = []
    best_score = -1e9

    for binary_mask in passes:
        raw_boxes = _extract_candidates_from_binary(binary_mask, work_w, work_h)
        pass_dets: list[CharDetection] = []
        for bx, by, bw, bh, score in raw_boxes:
            # Quy đổi tọa độ về ảnh crop biển số gốc
            ox = bx / scale
            oy = by / scale
            ow = bw / scale
            oh = bh / scale
            pad_x = max(1, int(round(ow * pad_ratio)))
            pad_y = max(1, int(round(oh * pad_ratio)))
            x0 = max(0, int(round(ox)) - pad_x)
            y0 = max(0, int(round(oy)) - pad_y)
            x1 = min(orig_w, int(round(ox + ow)) + pad_x)
            y1 = min(orig_h, int(round(oy + oh)) + pad_y)
            crop = plate_bgr[y0:y1, x0:x1]
            if crop.size == 0 or (x1 - x0) < 2 or (y1 - y0) < 5:
                continue
            pass_dets.append(
                CharDetection(
                    bbox=[int(x0), int(y0), int(x1 - x0), int(y1 - y0)],
                    cx=float(ox + ow / 2.0),
                    cy=float(oy + oh / 2.0),
                    w=float(ow),
                    h=float(oh),
                    det_conf=float(score),
                    crop=crop,
                )
            )
        pass_dets = deduplicate_char_boxes(pass_dets, iou_thresh=0.40)
        pass_score = _score_segmentation_pass(pass_dets, orig_w, orig_h)
        if pass_score > best_score:
            best_score = pass_score
            best_dets = pass_dets
            # Thoát sớm nếu đã tách được bố cục biển 1-2 dòng chuẩn (8-9 ký tự đều nhau)
            if best_score >= 8.3:
                break

    return best_dets


def _prune_row_outliers(
    ordered: list[CharDetection],
    line_count: int,
) -> tuple[list[CharDetection], int]:
    """Loại bỏ nhiễu rìa ngoài nếu một dòng thừa quá số ký tự tối đa hợp lệ của biển số VN."""
    if line_count == 2:
        row1 = [d for d in ordered if d.row == 1]
        row2 = [d for d in ordered if d.row == 2]
        med_h = float(np.median([d.h for d in ordered])) if ordered else 1.0

        def _edge_penalty(item: CharDetection, med_h: float, plate_w: int) -> float:
            pen = abs(item.h - med_h) / max(med_h, 1.0) + (1.0 - item.det_conf)
            if plate_w > 0 and (item.cx < 0.08 * plate_w or item.cx > 0.92 * plate_w):
                pen += 0.85
            if (item.w / max(item.h, 1.0)) < 0.22:
                pen += 0.35
            return pen

        def _trim_row(row_items: list[CharDetection], max_len: int) -> list[CharDetection]:
            items = list(row_items)
            pw = max((int(d.bbox[0] + d.bbox[2]) for d in ordered), default=0)
            while len(items) > max_len:
                left_pen = _edge_penalty(items[0], med_h, pw)
                right_pen = _edge_penalty(items[-1], med_h, pw)
                if left_pen >= right_pen:
                    items.pop(0)
                else:
                    items.pop()
            for idx, d in enumerate(items, start=1):
                d.col = idx
            return items

        row1 = _trim_row(row1, 4)
        row2 = _trim_row(row2, 5)
        return row1 + row2, 2

    if line_count == 1 and len(ordered) > 9:
        med_h = float(np.median([d.h for d in ordered]))
        items = list(ordered)
        while len(items) > 9:
            left_pen = abs(items[0].h - med_h) / max(med_h, 1.0) + (1.0 - items[0].det_conf)
            right_pen = abs(items[-1].h - med_h) / max(med_h, 1.0) + (1.0 - items[-1].det_conf)
            if left_pen >= right_pen:
                items.pop(0)
            else:
                items.pop()
        for idx, d in enumerate(items, start=1):
            d.col = idx
        return items, 1

    return ordered, line_count


def _allowed_charset_for_position(
    pos: int,
    total_len: int,
    row: Optional[int] = None,
    line_count: int = 1,
) -> Optional[set[str]]:
    """Trả về tập ký tự hợp lệ theo quy tắc vị trí & dòng của biển số Việt Nam.

    - Vị trí 0, 1 (đầu Dòng 1): Mã tỉnh/thành → luôn là chữ số 0-9.
    - Vị trí 2 (ký tự thứ 3 Dòng 1): Seri chữ → luôn là chữ cái VN_LETTERS.
    - Biển 2 dòng (`line_count == 2`): Toàn bộ ký tự ở Dòng 2 (`row == 2`) luôn là chữ số 0-9.
    - Biển 1 dòng (`line_count == 1`):
        + Tổng >= 9 ký tự: 5 ký tự cuối luôn là chữ số 0-9.
        + Tổng 7–8 ký tự: 4 ký tự cuối luôn là chữ số 0-9.
    """
    if total_len < 6:
        return None
    if pos in (0, 1):
        return VN_DIGITS
    if pos == 2:
        return VN_LETTERS
    if line_count == 2 and row == 2:
        return VN_DIGITS
    if total_len >= 9 and pos >= total_len - 5:
        return VN_DIGITS
    if total_len >= 7 and pos >= total_len - 4:
        return VN_DIGITS
    return None


def decode_plate_with_constraints(
    prob_matrix: np.ndarray,
    classes: Sequence[str],
    rows: Optional[Sequence[int]] = None,
    line_count: int = 1,
) -> tuple[str, float, list[dict[str, Any]]]:
    """Constrained Decoding: chọn ký tự có xác suất cao nhất thỏa luật vị trí & dòng biển số VN."""
    class_list = [str(c).upper() for c in classes]
    total = len(prob_matrix)
    chosen_chars: list[str] = []
    char_details: list[dict[str, Any]] = []
    row1_count = (
        sum(1 for r in rows if int(r) == 1) if rows is not None and line_count == 2 else 0
    )

    for idx in range(total):
        probs = np.asarray(prob_matrix[idx], dtype=np.float64)
        raw_best_idx = int(np.argmax(probs))
        raw_char = class_list[raw_best_idx]
        raw_conf = float(probs[raw_best_idx])

        row_num = int(rows[idx]) if rows is not None and idx < len(rows) else 1
        allowed = _allowed_charset_for_position(idx, total, row=row_num, line_count=line_count)
        final_char = raw_char
        final_conf = raw_conf
        constrained = False

        if allowed is not None and raw_char not in allowed:
            candidate_indices = [i for i, ch in enumerate(class_list) if ch in allowed]
            if candidate_indices:
                best_allowed_idx = max(candidate_indices, key=lambda i: probs[i])
                best_allowed_conf = float(probs[best_allowed_idx])
                # Chỉ ép sang tập ký tự hợp lệ khi xác suất ứng viên đủ tin cậy hoặc raw_conf thấp;
                # tránh ép ký tự rõ nét thành chữ cái với xác suất < 12% khi bị thiếu/lệch vị trí.
                if best_allowed_conf >= 0.12 or raw_conf < 0.35 or best_allowed_conf >= 0.25 * raw_conf:
                    final_char = class_list[best_allowed_idx]
                    final_conf = best_allowed_conf
                    constrained = True
        elif (
            idx == 3
            and line_count == 2
            and row_num == 1
            and total >= 8
            and raw_char in VN_LETTERS
            and raw_conf < 0.90
            and len(chosen_chars) == 3
            and row1_count == 4
        ):
            # Biển xe máy 2 dòng có 4 ký tự ở Dòng 1 có dạng [2 số][1 chữ][1 số] (VD: 59-N3, 62-F3).
            # Đây là ràng buộc cấu trúc rất mạnh nên luôn chọn chữ số 1–9 có xác suất cao nhất
            # (trừ các seri 2 chữ đặc biệt), giúp tránh nhầm 3->B, 5->S, 2->Z trên ảnh mờ.
            series_pair = chosen_chars[2] + raw_char
            common_two_letter = {
                "MD", "LD", "KT", "NG", "NN", "QT", "CV", "DA", "HC", "CD", "RM", "MK", "TD", "LB",
            }
            if chosen_chars[2] != "A" and series_pair not in common_two_letter:
                # Seri số xe máy Việt Nam ở vị trí thứ 4 luôn từ 1–9 (không có N0, B0, F0...)
                series_digits = VN_DIGITS - {"0"}
                digit_indices = [i for i, ch in enumerate(class_list) if ch in series_digits]
                if digit_indices:
                    best_digit_idx = max(digit_indices, key=lambda i: probs[i])
                    final_char = class_list[best_digit_idx]
                    final_conf = float(probs[best_digit_idx])
                    constrained = True

        chosen_chars.append(final_char)
        char_details.append({
            "position": idx,
            "order": idx + 1,
            "row": row_num,
            "char": final_char,
            "confidence": round(final_conf, 4),
            "raw_char": raw_char,
            "raw_confidence": round(raw_conf, 4),
            "constrained": constrained,
        })

    plate = "".join(chosen_chars)
    mean_conf = (
        float(np.mean([d["confidence"] for d in char_details]))
        if char_details
        else 0.0
    )
    return plate, round(mean_conf, 4), char_details


def annotate_plate_characters(
    plate_bgr: np.ndarray,
    characters: Sequence[dict[str, Any]],
) -> np.ndarray:
    """Vẽ khung từng ký tự và số thứ tự đọc 1..N (màu phân biệt Dòng 1 / Dòng 2) lên ảnh biển số."""
    if cv2 is None or plate_bgr is None or plate_bgr.size == 0:
        return plate_bgr

    h, w = plate_bgr.shape[:2]
    target_w = max(w, 380)
    scale = target_w / float(max(w, 1))
    vis_w = max(1, int(round(w * scale)))
    vis_h = max(1, int(round(h * scale)))
    vis = cv2.resize(
        plate_bgr,
        (vis_w, vis_h),
        interpolation=cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA,
    )

    for item in characters:
        bbox = item.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x0 = int(round(bbox[0] * scale))
        y0 = int(round(bbox[1] * scale))
        bw = int(round(bbox[2] * scale))
        bh = int(round(bbox[3] * scale))
        row_num = int(item.get("row", 1))
        order_num = int(item.get("order", int(item.get("position", 0)) + 1))
        ch = str(item.get("char", ""))

        # Dòng 1: Xanh dương đậm / Cyan; Dòng 2: Xanh lá ngọc
        color = (235, 110, 20) if row_num == 1 else (40, 185, 65)
        cv2.rectangle(vis, (x0, y0), (x0 + bw, y0 + bh), color, 2)

        badge_text = f"{order_num}:{ch}"
        font_scale = max(0.38, min(0.56, vis_h / 320.0))
        (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        by0 = max(0, y0 - th - 6)
        cv2.rectangle(vis, (x0, by0), (min(vis_w - 1, x0 + tw + 6), by0 + th + 5), color, -1)
        cv2.putText(
            vis,
            badge_text,
            (x0 + 3, by0 + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return vis


class _NumpyRbfSvm:
    """Bộ suy luận SVM-RBF + Platt Scaling thuần NumPy (siêu nhẹ ~1.5ms/biển, tương thích mọi bản Python/sklearn)."""

    def __init__(self, npz_path: Path) -> None:
        with np.load(npz_path, allow_pickle=False) as data:
            self.mean = data["scaler_mean"].astype(np.float32)
            self.scale = data["scaler_scale"].astype(np.float32)
            self.sv = data["support_vectors"].astype(np.float32)
            dual_coef = data["dual_coef"].astype(np.float32)
            self.intercept = data["intercept"].astype(np.float64)
            n_support = data["n_support"].astype(np.int32)
            self.gamma = float(data["gamma"][0])
            self.prob_a = data["probA"].astype(np.float64)
            self.prob_b = data["probB"].astype(np.float64)
            self.classes_ = [str(c) for c in data["classes"].tolist()]

        self.sv_norm_sq = np.sum(self.sv * self.sv, axis=1).astype(np.float32)
        n_classes = len(self.classes_)
        n_pairs = n_classes * (n_classes - 1) // 2
        starts = np.concatenate([[0], np.cumsum(n_support)])

        # Tiền tính ma trận trọng số One-vs-One W_ovo [N_sv, N_pairs] để suy luận bằng 1 phép nhân BLAS
        w_ovo = np.zeros((self.sv.shape[0], n_pairs), dtype=np.float32)
        pair_i = np.empty(n_pairs, dtype=np.int32)
        pair_j = np.empty(n_pairs, dtype=np.int32)
        p = 0
        for i in range(n_classes):
            si, ei = int(starts[i]), int(starts[i + 1])
            for j in range(i + 1, n_classes):
                sj, ej = int(starts[j]), int(starts[j + 1])
                w_ovo[si:ei, p] = dual_coef[j - 1, si:ei]
                w_ovo[sj:ej, p] = dual_coef[i, sj:ej]
                pair_i[p] = i
                pair_j[p] = j
                p += 1
        self.w_ovo = w_ovo
        self.pair_i = pair_i
        self.pair_j = pair_j

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, dtype=np.float32) - self.mean) / self.scale
        x_norm_sq = np.sum(Xs * Xs, axis=1, keepdims=True)
        sq_dists = np.maximum(x_norm_sq + self.sv_norm_sq - 2.0 * (Xs @ self.sv.T), 0.0)
        K = np.exp(-self.gamma * sq_dists).astype(np.float32)

        dec = (K @ self.w_ovo).astype(np.float64) + self.intercept
        f_apb = dec * self.prob_a + self.prob_b
        r_pair = np.where(
            f_apb >= 0.0,
            np.exp(-f_apb) / (1.0 + np.exp(-f_apb)),
            1.0 / (1.0 + np.exp(f_apb)),
        )
        r_pair = np.clip(r_pair, 1e-7, 1.0 - 1e-7)

        m = Xs.shape[0]
        k = len(self.classes_)
        r = np.zeros((m, k, k), dtype=np.float64)
        r[:, self.pair_i, self.pair_j] = r_pair
        r[:, self.pair_j, self.pair_i] = 1.0 - r_pair

        # Giải hệ ghép cặp xác suất đa lớp Wu-Lin-Weng đúng chuẩn LibSVM (svm.cpp multiclass_probability)
        Q = -r.transpose(0, 2, 1) * r
        diag_idx = np.arange(k)
        Q[:, diag_idx, diag_idx] = np.sum(r * r, axis=1)
        probs = np.full((m, k), 1.0 / k, dtype=np.float64)
        Qp = np.einsum("mij,mj->mi", Q, probs)
        pQp = np.sum(probs * Qp, axis=1)
        eps = 0.005 / k
        for _ in range(100):
            max_err = float(np.max(np.abs(Qp - pQp[:, None])))
            if max_err < eps:
                break
            for t in range(k):
                q_tt = np.maximum(Q[:, t, t], 1e-12)
                delta = (-Qp[:, t] + pQp) / q_tt
                probs[:, t] += delta
                pQp = (pQp + delta * (delta * q_tt + 2.0 * Qp[:, t])) / ((1.0 + delta) ** 2)
                Qp = (Qp + delta[:, None] * Q[:, t, :]) / (1.0 + delta[:, None])
                probs /= (1.0 + delta[:, None])
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return np.asarray([self.classes_[int(i)] for i in idx])


class CustomCharALPR:
    """Pipeline nhận diện biển số tự xây: Tách từng ảnh ký tự + Sắp xếp 1–2 dòng + HOG & SVM."""

    def __init__(
        self,
        yolo_onnx_path: Path = CHAR_YOLO_ONNX_PATH,
        svm_model_path: Path = CHAR_SVM_MODEL_PATH,
        svm_npz_path: Path = CHAR_SVM_NPZ_PATH,
        input_size: int = 320,
    ) -> None:
        self.yolo_onnx_path = Path(yolo_onnx_path)
        self.svm_model_path = Path(svm_model_path)
        self.svm_npz_path = Path(svm_npz_path)
        self.input_size = input_size
        self._yolo_session = None
        self._yolo_cv2_net = None
        self._yolo_input_name = "images"
        self._svm_model = None
        self._peer_models: dict[str, Any] = {}
        self._benchmark_report: dict[str, Any] = {}
        self._executor = ThreadPoolExecutor(max_workers=4)
        self._loaded = False

    def _ensure_loaded(self) -> bool:
        if self._loaded:
            return self._svm_model is not None
        self._loaded = True

        # Ưu tiên bộ trọng số .npz thuần NumPy (nhanh hơn ~5 lần & tương thích mọi bản Python/scikit-learn);
        # nếu người dùng mới chép đè char_svm_model.joblib mới hơn từ Colab thì ưu tiên nạp file mới đó.
        prefer_joblib = (
            self.svm_model_path.exists()
            and self.svm_npz_path.exists()
            and self.svm_model_path.stat().st_mtime > self.svm_npz_path.stat().st_mtime + 5.0
        )
        if not prefer_joblib and self.svm_npz_path.exists():
            try:
                self._svm_model = _NumpyRbfSvm(self.svm_npz_path)
            except Exception:
                self._svm_model = None

        if self._svm_model is None and self.svm_model_path.exists():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self._svm_model = joblib.load(self.svm_model_path)
            except Exception:
                self._svm_model = None

        if self._svm_model is None and self.svm_npz_path.exists():
            try:
                self._svm_model = _NumpyRbfSvm(self.svm_npz_path)
            except Exception:
                self._svm_model = None

        if self._svm_model is None:
            return False

        # Nạp thêm 3 mô hình đối sánh (Logistic Regression, LDA, Decision Tree) để chạy song song
        for key, _label, model_path in PARALLEL_CHAR_MODELS_SPEC:
            if key == "SVM_RBF" or not model_path.is_file():
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self._peer_models[key] = joblib.load(model_path)
            except Exception:
                continue

        if CHAR_COMPARISON_JSON_PATH.is_file():
            try:
                self._benchmark_report = json.loads(
                    CHAR_COMPARISON_JSON_PATH.read_text(encoding="utf-8")
                )
            except Exception:
                self._benchmark_report = {}

        # Mô hình YOLO tách ký tự là tùy chọn nâng cao; nếu chưa có sẽ dùng bộ tách đa tầng OpenCV
        if self.yolo_onnx_path.exists():
            try:
                import onnxruntime as ort

                self._yolo_session = ort.InferenceSession(
                    str(self.yolo_onnx_path),
                    providers=["CPUExecutionProvider"],
                )
                inp = self._yolo_session.get_inputs()[0]
                self._yolo_input_name = inp.name
                if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and inp.shape[2] > 0:
                    self.input_size = int(inp.shape[2])
            except Exception:
                self._yolo_session = None
                if cv2 is not None and hasattr(cv2, "dnn"):
                    try:
                        self._yolo_cv2_net = cv2.dnn.readNetFromONNX(str(self.yolo_onnx_path))
                    except Exception:
                        self._yolo_cv2_net = None

        return True

    @property
    def is_available(self) -> bool:
        return self._ensure_loaded()

    def _detect_characters_yolo(
        self,
        plate_bgr: np.ndarray,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
        pad_ratio: float = 0.06,
    ) -> list[CharDetection]:
        if (self._yolo_session is None and self._yolo_cv2_net is None) or cv2 is None:
            return []

        h, w = plate_bgr.shape[:2]
        imgsz = self.input_size
        scale = float(imgsz) / max(h, w)
        nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
        resized = cv2.resize(plate_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        canvas[:nh, :nw] = resized

        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, (imgsz, imgsz), swapRB=True)
        if self._yolo_session is not None:
            outputs = self._yolo_session.run(None, {self._yolo_input_name: blob})[0]
        else:
            self._yolo_cv2_net.setInput(blob)
            outputs = self._yolo_cv2_net.forward()

        raw = outputs[0]
        preds = raw.T if raw.shape[0] < raw.shape[1] else raw

        boxes: list[list[int]] = []
        scores: list[float] = []
        for row in preds:
            conf = float(np.max(row[4:])) if len(row) > 5 else float(row[4])
            if conf < conf_thresh:
                continue
            xc, yc, bw, bh = row[:4]
            x0 = max(0, int((xc - bw / 2.0) / scale))
            y0 = max(0, int((yc - bh / 2.0) / scale))
            box_w = min(w - x0, int(bw / scale))
            box_h = min(h - y0, int(bh / scale))
            if box_w < max(4, int(w * 0.02)) or box_h < max(8, int(h * 0.12)):
                continue
            boxes.append([x0, y0, box_w, box_h])
            scores.append(conf)

        if not boxes:
            return []

        indices = cv2.dnn.NMSBoxes(boxes, scores, conf_thresh, iou_thresh)
        detections: list[CharDetection] = []
        for idx_raw in indices:
            idx = int(idx_raw)
            bx, by, bw, bh = boxes[idx]
            pad_x = max(1, int(round(bw * pad_ratio)))
            pad_y = max(1, int(round(bh * pad_ratio)))
            x0 = max(0, bx - pad_x)
            y0 = max(0, by - pad_y)
            x1 = min(w, bx + bw + pad_x)
            y1 = min(h, by + bh + pad_y)
            crop = plate_bgr[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            detections.append(
                CharDetection(
                    bbox=[int(x0), int(y0), int(x1 - x0), int(y1 - y0)],
                    cx=bx + bw / 2.0,
                    cy=by + bh / 2.0,
                    w=float(bw),
                    h=float(bh),
                    det_conf=float(scores[idx]),
                    crop=crop,
                )
            )

        deduped = deduplicate_char_boxes(detections, iou_thresh=iou_thresh)
        if len(deduped) <= 2:
            return deduped
        # Lọc đồng nhất chiều cao tương tự bộ tách OpenCV để loại nhiễu đinh ốc/viền nhỏ
        best_cluster: list[CharDetection] = []
        for ref in deduped:
            cluster = [
                d
                for d in deduped
                if 0.65 * ref.h <= d.h <= 1.45 * ref.h and d.w <= 1.10 * ref.h
            ]
            if len(cluster) > len(best_cluster):
                best_cluster = cluster
        return best_cluster or deduped

    def detect_characters(
        self,
        plate_bgr: np.ndarray,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
        pad_ratio: float = 0.06,
    ) -> tuple[list[CharDetection], str]:
        """Tách vùng biển số thành danh sách từng ảnh ký tự nhỏ (YOLO char hoặc OpenCV Connected Components)."""
        if cv2 is None or plate_bgr is None or plate_bgr.size == 0:
            return [], "none"

        self._ensure_loaded()
        yolo_dets = self._detect_characters_yolo(
            plate_bgr,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            pad_ratio=pad_ratio,
        )
        if len(yolo_dets) >= 8 and min(d.det_conf for d in yolo_dets) >= 0.42:
            return yolo_dets, "yolov8_char_hog_svm"

        cv_dets = segment_characters_opencv(plate_bgr, pad_ratio=pad_ratio)
        if not yolo_dets:
            return (cv_dets, "yolo_plate_charseg_hog_svm") if cv_dets else ([], "none")
        if not cv_dets:
            return yolo_dets, "yolov8_char_hog_svm"

        ph, pw = plate_bgr.shape[:2]
        yolo_score = _score_segmentation_pass(yolo_dets, pw, ph) + 0.35
        cv_score = _score_segmentation_pass(cv_dets, pw, ph)
        if cv_score > yolo_score:
            return cv_dets, "yolo_plate_charseg_hog_svm"
        return yolo_dets, "yolov8_char_hog_svm"

    @staticmethod
    def _crop_contrast(crop: np.ndarray) -> float:
        if crop is None or crop.size == 0:
            return 0.0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if (cv2 is not None and crop.ndim == 3) else crop
        p5, p95 = np.percentile(gray, [5, 95])
        return float(p95 - p5)

    def _drop_edge_noise_boxes(
        self,
        ordered: list[CharDetection],
        probs: np.ndarray,
        plate_w: int,
        line_count: int,
    ) -> tuple[list[CharDetection], int, bool]:
        """Loại bỏ box nhiễu rìa ngoài (độ tương phản thấp + xác suất SVM rất thấp < 12%)."""
        if len(ordered) < 7 or probs.shape[0] != len(ordered):
            return ordered, line_count, False

        contrasts = [self._crop_contrast(d.crop) for d in ordered]
        med_contrast = float(np.median(contrasts)) if contrasts else 0.0
        raw_confs = [float(np.max(probs[i])) for i in range(len(ordered))]

        if line_count == 2:
            row1 = [i for i, d in enumerate(ordered) if d.row == 1]
            row2 = [i for i, d in enumerate(ordered) if d.row == 2]
            edge_indices = set()
            if len(row1) >= 4:
                edge_indices.update([row1[0], row1[-1]])
            if len(row2) >= 5:
                edge_indices.update([row2[0], row2[-1]])
        else:
            edge_indices = {0, len(ordered) - 1} if len(ordered) >= 8 else set()

        drop_indices: set[int] = set()
        for idx in edge_indices:
            det = ordered[idx]
            rc = raw_confs[idx]
            ct = contrasts[idx]
            at_outer_edge = plate_w > 0 and (det.cx < 0.12 * plate_w or det.cx > 0.88 * plate_w)
            low_contrast = med_contrast > 0 and ct < 0.62 * med_contrast
            if rc < 0.12 and (low_contrast or at_outer_edge or det.det_conf < 0.55):
                drop_indices.add(idx)

        if not drop_indices or (len(ordered) - len(drop_indices)) < 6:
            return ordered, line_count, False

        kept = [d for i, d in enumerate(ordered) if i not in drop_indices]
        new_ordered, new_lc = sort_characters_vn_plate(kept)
        return new_ordered, new_lc, True

    @staticmethod
    def _left_right_cavity_ratio(crop: np.ndarray) -> float:
        """Đo tỷ lệ mật độ mực bên trái / bên phải tại 2 khoang trên-dưới (phân biệt số '3' hở trái với '8'/'B' kín trái)."""
        if crop is None or crop.size == 0:
            return 1.0
        norm = preprocess_char_crop(crop, size=CHAR_IMAGE_SIZE)
        ink = (255.0 - norm.astype(np.float32)) / 255.0
        col_ink = ink[4:28, :].mean(axis=0)
        xs = np.where(col_ink > 0.18)[0]
        if xs.size < 6:
            return 1.0
        x0, x1 = int(xs[0]), int(xs[-1]) + 1
        sub = ink[4:28, x0:x1]
        sh, sw = sub.shape
        if sw < 6 or sh < 10:
            return 1.0
        # Bỏ 1px ngoài cùng bên trái nếu bề rộng đủ lớn để tránh nét ký tự lân cận (VD: 'N' sát '3') làm nhiễu
        left_start = 1 if sw >= 9 else 0
        q_w = max(2, int(round(sw * 0.35)))
        band_top = sub[int(sh * 0.18) : int(sh * 0.44), :]
        band_bot = sub[int(sh * 0.56) : int(sh * 0.82), :]
        left_ink = 0.5 * (
            float(band_top[:, left_start : left_start + q_w].mean())
            + float(band_bot[:, left_start : left_start + q_w].mean())
        )
        right_ink = 0.5 * (
            float(band_top[:, -q_w:].mean())
            + float(band_bot[:, -q_w:].mean())
        )
        return float(left_ink / max(right_ink, 1e-4))

    @staticmethod
    def _sharpen_crop(crop: np.ndarray) -> np.ndarray:
        """Làm sắc nét nhẹ (Unsharp Mask) giúp khôi phục biên nét trên ảnh ký tự chụp xa/mờ."""
        if cv2 is None or crop is None or crop.size == 0:
            return crop
        blur = cv2.GaussianBlur(crop, (0, 0), 1.0)
        return cv2.addWeighted(crop, 1.65, blur, -0.65, 0)

    def _predict_proba_tta(
        self,
        detections: Sequence[CharDetection],
        orig_feats: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Kết hợp xác suất SVM từ ảnh gốc và ảnh nét chữ đã tách nền."""
        n = len(detections)
        if orig_feats is None:
            orig_feats = np.vstack([
                extract_char_hog_features(det.crop, size=CHAR_IMAGE_SIZE)
                for det in detections
            ])
        if cv2 is None:
            return self._svm_model.predict_proba(orig_feats)

        glyph_features = []
        for det in detections:
            gray = cv2.cvtColor(det.crop, cv2.COLOR_BGR2GRAY) if det.crop.ndim == 3 else det.crop
            _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
            count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
            glyph = det.crop
            if count > 1:
                component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                x, y, w, h, _ = stats[component]
                if h >= 0.55 * gray.shape[0] and w >= 0.2 * gray.shape[1]:
                    ink = labels[y:y+h, x:x+w] == component
                    glyph = np.where(ink, 0, 255).astype(np.uint8)
                    px, py = max(1, round(w * 0.06)), max(1, round(h * 0.06))
                    glyph = cv2.copyMakeBorder(glyph, py, py, px, px, cv2.BORDER_CONSTANT, value=255)
            glyph_features.append(extract_char_hog_features(glyph, size=CHAR_IMAGE_SIZE))
        both_probs = self._svm_model.predict_proba(np.vstack([orig_feats, glyph_features]))
        p_orig = both_probs[:n]
        p_glyph = both_probs[n:]
        weight = np.where(p_glyph.max(axis=1) > p_orig.max(axis=1), 0.75, 0.4)[:, None]
        combined = (1 - weight) * p_orig + weight * p_glyph
        # Thresholding can break thin strokes. Recheck uncertain disagreements
        # on grayscale intensities with mild smoothing before choosing the class.
        uncertain = np.flatnonzero(
            (combined.max(axis=1) < 0.5) & (p_orig.argmax(axis=1) != p_glyph.argmax(axis=1))
        )
        if uncertain.size:
            smooth_features = [
                extract_char_hog_features(cv2.GaussianBlur(detections[i].crop, (3, 3), 0))
                for i in uncertain
            ]
            smooth = self._svm_model.predict_proba(np.vstack(smooth_features))
            agreement = smooth.argmax(axis=1) == p_orig[uncertain].argmax(axis=1)
            indices = uncertain[agreement]
            combined[indices] = (combined[indices] + smooth[agreement]) / 2
        # For a moderately confident binary reading, check whether sharpening
        # preserves the competing grayscale reading before trusting the mask.
        disputed = np.flatnonzero(
            np.asarray([d.crop.shape[0] <= CHAR_IMAGE_SIZE[1] for d in detections])
            & (p_orig.argmax(axis=1) != p_glyph.argmax(axis=1))
            & (combined.max(axis=1) >= 0.5)
            & (combined.max(axis=1) < 0.6)
            & (combined.argmax(axis=1) == p_glyph.argmax(axis=1))
        )
        if disputed.size:
            sharp = self._svm_model.predict_proba(np.vstack([
                extract_char_hog_features(self._sharpen_crop(detections[i].crop))
                for i in disputed
            ]))
            agrees = sharp.argmax(axis=1) == p_orig[disputed].argmax(axis=1)
            ids = disputed[agrees]
            combined[ids] = (combined[ids] + 2 * p_orig[ids] + 2 * sharp[agrees]) / 5
        return combined

    def _evaluate_peer_model(
        self,
        key: str,
        label: str,
        estimator: Any,
        orig_feats: np.ndarray,
        rows: Sequence[int],
        line_count: int,
    ) -> dict[str, Any]:
        """Suy luận một mô hình phân loại ký tự đối sánh trên cùng ma trận đặc trưng HOG 324 chiều."""
        t0 = time.perf_counter()
        if hasattr(estimator, "predict_proba"):
            probs_m = estimator.predict_proba(orig_feats)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            classes_m = list(estimator.classes_)
            plate_m, conf_m, details_m = decode_plate_with_constraints(
                probs_m,
                classes_m,
                rows=rows,
                line_count=line_count,
            )
        else:
            preds_m = estimator.predict(orig_feats)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            plate_m = "".join(str(p).upper() for p in preds_m)
            conf_m = 0.0
            details_m = [
                {
                    "position": i,
                    "order": i + 1,
                    "row": int(rows[i]),
                    "char": str(p).upper(),
                    "confidence": 0.0,
                    "raw_char": str(p).upper(),
                    "raw_confidence": 0.0,
                    "constrained": False,
                }
                for i, p in enumerate(preds_m)
            ]

        n_chars = max(len(rows), 1)
        bench_algos = (self._benchmark_report or {}).get("algorithms") or {}
        bench = bench_algos.get(key) or {}
        winner_key = (self._benchmark_report or {}).get("winner") or "SVM_RBF"
        return {
            "key": key,
            "label": label,
            "is_winner": key == winner_key,
            "plate": plate_m,
            "valid": bool(_VN_PLATE_VALID_RE.match(plate_m)),
            "confidence": round(float(conf_m), 4),
            "live_ms_per_char": round(float(elapsed_ms / n_chars), 4),
            "total_ms": round(float(elapsed_ms), 4),
            "accuracy": bench.get("accuracy"),
            "f1_macro": bench.get("f1_macro"),
            "ms_per_char": bench.get("ms_per_char"),
            "characters": details_m,
        }

    def _build_parallel_model_predictions(
        self,
        orig_feats: np.ndarray,
        rows: Sequence[int],
        line_count: int,
        svm_plate: str,
        svm_conf: float,
        svm_details: Sequence[dict[str, Any]],
        svm_elapsed_ms: float,
    ) -> list[dict[str, Any]]:
        """Chạy song song các mô hình phân loại ký tự và tổng hợp bảng so sánh 4 thuật toán."""
        n_chars = max(len(rows), 1)
        bench_algos = (self._benchmark_report or {}).get("algorithms") or {}
        svm_bench = bench_algos.get("SVM_RBF") or {}
        winner_key = (self._benchmark_report or {}).get("winner") or "SVM_RBF"

        svm_chars = [
            {
                "position": int(d["position"]),
                "order": int(d.get("order", int(d["position"]) + 1)),
                "row": int(d.get("row", rows[idx] if idx < len(rows) else 1)),
                "char": str(d["char"]),
                "confidence": float(d["confidence"]),
                "raw_char": str(d.get("raw_char", d["char"])),
                "raw_confidence": float(d.get("raw_confidence", d["confidence"])),
                "constrained": bool(d.get("constrained", False)),
            }
            for idx, d in enumerate(svm_details)
        ]

        svm_entry: dict[str, Any] = {
            "key": "SVM_RBF",
            "label": "HOG + SVM (RBF)",
            "is_winner": winner_key == "SVM_RBF",
            "plate": svm_plate,
            "valid": bool(_VN_PLATE_VALID_RE.match(svm_plate)),
            "confidence": round(float(svm_conf), 4),
            "live_ms_per_char": round(float(svm_elapsed_ms / n_chars), 4),
            "total_ms": round(float(svm_elapsed_ms), 4),
            "accuracy": svm_bench.get("accuracy"),
            "f1_macro": svm_bench.get("f1_macro"),
            "ms_per_char": svm_bench.get("ms_per_char"),
            "characters": svm_chars,
        }

        peer_tasks = [
            (key, label, self._peer_models[key])
            for key, label, _path in PARALLEL_CHAR_MODELS_SPEC
            if key != "SVM_RBF" and key in self._peer_models
        ]
        if not peer_tasks:
            return [svm_entry]

        futures = [
            self._executor.submit(
                self._evaluate_peer_model,
                key,
                label,
                estimator,
                orig_feats,
                rows,
                line_count,
            )
            for key, label, estimator in peer_tasks
        ]
        peer_results = [fut.result() for fut in futures]
        return [svm_entry, *peer_results]

    def recognize_plate_crop(
        self,
        plate_bgr: np.ndarray,
        include_char_crops_b64: bool = False,
    ) -> dict[str, Any]:
        """Nhận diện đầy đủ từ ảnh crop biển số → tách từng ảnh ký tự → sắp xếp 1–2 dòng → chạy song song 4 mô hình."""
        if not self._ensure_loaded():
            return {
                "plate": "",
                "confidence": 0.0,
                "line_count": 0,
                "characters": [],
                "model_predictions": [],
                "engine": "custom_unavailable",
            }

        if cv2 is None or plate_bgr is None or not plate_bgr.size:
            return self._read_plate_view(plate_bgr, include_char_crops_b64, run_all_models=True)
        height, width = plate_bgr.shape[:2]
        if not 0.96 <= width / height <= 1.04 or width < 32:
            return self._read_plate_view(plate_bgr, include_char_crops_b64, run_all_models=True)

        def read_fast(view):
            return self._read_plate_view(view, include_char_crops_b64, run_all_models=False)

        # Square exports can stretch both one-row and two-row plates vertically.
        candidates = [(plate_bgr, read_fast(plate_bgr))]
        for aspect in (1.4, 4.4, 2.0, 3.2, 5.6):
            restored = cv2.resize(plate_bgr, (width, round(width / aspect)), interpolation=cv2.INTER_AREA)
            candidates.append((restored, read_fast(restored)))
        if width > 192:
            for aspect in (1.4, 2.0, 4.4):
                compact = cv2.resize(plate_bgr, (192, round(192 / aspect)), interpolation=cv2.INTER_AREA)
                candidates.append((compact, read_fast(compact)))
        if width >= 240:
            gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
            contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
            for aspect in (1.4, 2.0, 4.4):
                compact_gray = cv2.resize(gray, (240, round(240 / aspect)), interpolation=cv2.INTER_AREA)
                enhanced = cv2.cvtColor(contrast.apply(compact_gray), cv2.COLOR_GRAY2BGR)
                candidates.append((enhanced, read_fast(enhanced)))

        def score(item):
            candidate = item[1]
            plate = candidate["plate"]
            length = len(plate)
            agreement = 0.0
            for _v, other in candidates:
                other_plate = other["plate"]
                if length and len(other_plate) == length:
                    matches = sum(a == b for a, b in zip(plate, other_plate))
                    agreement += other["confidence"] * matches / length
            length_penalty = 0.15 * max(0, 7 - length, length - 9)
            format_bonus = 0.3 if re.fullmatch(r"[0-9]{2}[A-Z][A-Z0-9]?[0-9]{4,5}", plate) else 0.0
            return candidate["confidence"] + agreement / len(candidates) + format_bonus - length_penalty

        best_view, _ = max(candidates, key=score)
        return self._read_plate_view(best_view, include_char_crops_b64, run_all_models=True)

    def _read_plate_view(
        self,
        plate_bgr: np.ndarray,
        include_char_crops_b64: bool,
        run_all_models: bool = True,
    ) -> dict[str, Any]:
        working_plate = plate_bgr
        # Phóng to ảnh biển số chụp xa (độ phân giải thấp) trước khi xoay thẳng và cắt ký tự:
        # khi mỗi ký tự chỉ rộng 5-7px, làm tròn tọa độ box (±1-2px) và warpAffine dễ làm dính
        # nét ký tự kề nhau (VD: 'N' lấn sang mép trái số '3' gây nhầm '3' thành '8'/'B').
        if cv2 is not None and working_plate is not None and working_plate.size > 0:
            ph, pw = working_plate.shape[:2]
            if ph >= 12 and pw >= 20:
                aspect = pw / float(max(ph, 1))
                min_target_h = 64 if aspect >= 2.2 else 96
                if ph < min_target_h:
                    up_scale = min(3.0, min_target_h / float(ph))
                    working_plate = cv2.resize(
                        working_plate,
                        (
                            max(1, int(round(pw * up_scale))),
                            max(1, int(round(ph * up_scale))),
                        ),
                        interpolation=cv2.INTER_CUBIC,
                    )

        working_plate = _deskew_plate_if_tilted(working_plate)
        detections, seg_engine = self.detect_characters(working_plate)
        if not detections:
            return {
                "plate": "",
                "confidence": 0.0,
                "line_count": 0,
                "characters": [],
                "model_predictions": [],
                "engine": seg_engine,
            }

        # Nếu nền biển trắng bị cắt sát khiến _deskew_plate_if_tilted không xoay được,
        # dùng chính độ dốc của các box ký tự đã tách để xoay thẳng biển số trước khi trích xuất HOG.
        slope = _estimate_plate_slope(detections)
        angle_deg = float(np.degrees(np.arctan(slope))) if abs(slope) > 1e-4 else 0.0
        if cv2 is not None and 2.5 <= abs(angle_deg) <= 24.0:
            wh, ww = working_plate.shape[:2]
            rot_mat = cv2.getRotationMatrix2D((ww / 2.0, wh / 2.0), angle_deg, 1.0)
            rotated = cv2.warpAffine(
                working_plate,
                rot_mat,
                (ww, wh),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
            rot_dets, rot_engine = self.detect_characters(rotated)
            if len(rot_dets) >= max(len(detections), 6):
                working_plate = rotated
                detections = rot_dets
                seg_engine = rot_engine

        ordered, line_count = sort_characters_vn_plate(detections)
        ordered, line_count = _prune_row_outliers(ordered, line_count)
        rows = [det.row for det in ordered]
        orig_feats = np.vstack([
            extract_char_hog_features(det.crop, size=CHAR_IMAGE_SIZE)
            for det in ordered
        ])

        if hasattr(self._svm_model, "predict_proba"):
            t0_svm = time.perf_counter()
            probs = self._predict_proba_tta(ordered, orig_feats=orig_feats)
            svm_elapsed_ms = (time.perf_counter() - t0_svm) * 1000.0
            ordered_clean, line_count_clean, dropped = self._drop_edge_noise_boxes(
                ordered,
                probs,
                working_plate.shape[1] if working_plate is not None else 0,
                line_count,
            )
            if dropped:
                ordered = ordered_clean
                line_count = line_count_clean
                rows = [det.row for det in ordered]
                orig_feats = np.vstack([
                    extract_char_hog_features(det.crop, size=CHAR_IMAGE_SIZE)
                    for det in ordered
                ])
                t0_svm = time.perf_counter()
                probs = self._predict_proba_tta(ordered, orig_feats=orig_feats)
                svm_elapsed_ms = (time.perf_counter() - t0_svm) * 1000.0

            classes = list(self._svm_model.classes_)
            plate, mean_conf, details = decode_plate_with_constraints(
                probs,
                classes,
                rows=rows,
                line_count=line_count,
            )
            # Hậu kiểm hình học 3 vs 8/B: số '3' luôn hở nét bên trái (tỷ lệ mực trái/phải < 0.62),
            # trong khi '8' và 'B' kín nét 2 bên (~0.98). Chỉ áp dụng tại vị trí cho phép chữ số
            # khi xác suất chưa cao (< 0.65) hoặc vừa bị ép từ B -> 8.
            class_upper = [str(c).upper() for c in classes]
            idx_3 = class_upper.index("3") if "3" in class_upper else -1
            if idx_3 >= 0:
                updated = False
                for i, (det, item) in enumerate(zip(ordered, details)):
                    ch = item["char"]
                    if ch not in ("8", "B"):
                        continue
                    allowed = _allowed_charset_for_position(
                        i, len(ordered), row=int(det.row), line_count=line_count
                    )
                    if allowed is not None and "3" not in allowed:
                        continue
                    uncertain = item["confidence"] < 0.65 or (
                        item["raw_char"] == "B" and ch == "8"
                    )
                    if not uncertain:
                        continue
                    lr_ratio = self._left_right_cavity_ratio(det.crop)
                    if lr_ratio < 0.62:
                        p3 = float(probs[i, idx_3])
                        item["char"] = "3"
                        item["confidence"] = round(max(p3, float(item["confidence"])), 4)
                        item["constrained"] = True
                        updated = True
                if updated:
                    plate = "".join(d["char"] for d in details)
                    mean_conf = round(float(np.mean([d["confidence"] for d in details])), 4)
        else:
            t0_svm = time.perf_counter()
            preds = self._svm_model.predict(orig_feats)
            svm_elapsed_ms = (time.perf_counter() - t0_svm) * 1000.0
            plate = "".join(str(p).upper() for p in preds)
            mean_conf = float(np.mean([d.det_conf for d in ordered]))
            details = [
                {
                    "position": i,
                    "order": i + 1,
                    "row": ordered[i].row,
                    "char": str(p).upper(),
                    "confidence": round(float(ordered[i].det_conf), 4),
                    "raw_char": str(p).upper(),
                    "raw_confidence": round(float(ordered[i].det_conf), 4),
                    "constrained": False,
                }
                for i, p in enumerate(preds)
            ]

        model_predictions: list[dict[str, Any]] = []
        if run_all_models:
            model_predictions = self._build_parallel_model_predictions(
                orig_feats=orig_feats,
                rows=rows,
                line_count=line_count,
                svm_plate=plate,
                svm_conf=mean_conf,
                svm_details=details,
                svm_elapsed_ms=svm_elapsed_ms,
            )

        for det, item in zip(ordered, details):
            item["bbox"] = det.bbox
            item["row"] = int(det.row)
            item["col_in_row"] = int(det.col)
            item["det_confidence"] = round(det.det_conf, 4)
            if include_char_crops_b64:
                item["crop_jpeg_b64"] = image_to_jpeg_base64(det.crop, quality=95)

        result: dict[str, Any] = {
            "plate": plate,
            "confidence": mean_conf,
            "line_count": line_count,
            "characters": details,
            "model_predictions": model_predictions,
            "engine": seg_engine,
        }
        if include_char_crops_b64 and details:
            vis_chars = annotate_plate_characters(working_plate, details)
            result["char_annotated_jpeg_b64"] = image_to_jpeg_base64(vis_chars, quality=92)
        return result


_DEFAULT_CUSTOM_ALPR: Optional[CustomCharALPR] = None


def get_custom_char_alpr() -> CustomCharALPR:
    global _DEFAULT_CUSTOM_ALPR
    if _DEFAULT_CUSTOM_ALPR is None:
        _DEFAULT_CUSTOM_ALPR = CustomCharALPR()
    return _DEFAULT_CUSTOM_ALPR
