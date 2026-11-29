"""Kiểm thử pipeline tách từng ảnh ký tự + sắp xếp 1–2 dòng từ trên xuống + HOG & SVM."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.char_hog import CHAR_IMAGE_SIZE, extract_char_hog_features, preprocess_char_crop
from src.vision.char_pipeline import (
    CharDetection,
    decode_plate_with_constraints,
    deduplicate_char_boxes,
    segment_characters_opencv,
    sort_characters_vn_plate,
)


def _dummy_det(cx: float, cy: float, w: float = 20.0, h: float = 40.0, conf: float = 0.9) -> CharDetection:
    x = int(cx - w / 2)
    y = int(cy - h / 2)
    crop = np.full((int(h), int(w), 3), 220, dtype=np.uint8)
    return CharDetection(bbox=[x, y, int(w), int(h)], cx=cx, cy=cy, w=w, h=h, det_conf=conf, crop=crop)


class TestCharPipeline(unittest.TestCase):
    def test_hog_preserves_shape_and_returns_324_dims(self):
        thin_char = np.full((44, 12, 3), 240, dtype=np.uint8)
        thin_char[6:38, 4:8] = 20
        norm = preprocess_char_crop(thin_char, size=CHAR_IMAGE_SIZE)
        self.assertEqual(norm.shape, (32, 32))
        feat = extract_char_hog_features(thin_char, size=CHAR_IMAGE_SIZE)
        self.assertEqual(feat.shape, (324,))
        self.assertTrue(np.isfinite(feat).all())

    def test_sort_single_line_plate(self):
        xs = [30, 60, 90, 125, 155, 185, 215, 245]
        dets = [_dummy_det(x, 50 + (i % 2) * 2) for i, x in enumerate(xs)]
        shuffled = [dets[5], dets[0], dets[7], dets[2], dets[4], dets[1], dets[6], dets[3]]

        ordered, line_count = sort_characters_vn_plate(shuffled)
        self.assertEqual(line_count, 1)
        self.assertEqual([d.cx for d in ordered], xs)
        self.assertTrue(all(d.row == 1 for d in ordered))

    def test_sort_single_line_tilted_plate_not_mistaken_for_two_lines(self):
        # Biển ô tô 1 dòng bị nghiêng ~11 độ khiến cy chênh nhau tới 42px (> median_h)
        xs = [30, 62, 94, 132, 164, 196, 228, 260]
        dets = [_dummy_det(x, 40 + 0.18 * (x - 30), w=20, h=38) for x in xs]
        shuffled = [dets[6], dets[2], dets[7], dets[0], dets[4], dets[1], dets[5], dets[3]]

        ordered, line_count = sort_characters_vn_plate(shuffled)
        self.assertEqual(line_count, 1)
        self.assertEqual([d.cx for d in ordered], xs)

    def test_sort_two_line_tilted_vn_plate(self):
        top = [_dummy_det(40, 32), _dummy_det(70, 35), _dummy_det(105, 38), _dummy_det(135, 41)]
        bot = [_dummy_det(25, 88), _dummy_det(55, 91), _dummy_det(85, 94), _dummy_det(115, 97), _dummy_det(145, 100)]
        mixed = [bot[2], top[3], bot[0], top[1], bot[4], top[0], bot[1], top[2], bot[3]]

        ordered, line_count = sort_characters_vn_plate(mixed)
        self.assertEqual(line_count, 2)
        self.assertEqual([d.cx for d in ordered], [40, 70, 105, 135, 25, 55, 85, 115, 145])
        self.assertEqual([d.row for d in ordered], [1, 1, 1, 1, 2, 2, 2, 2, 2])

    def test_deduplicate_overlapping_char_boxes(self):
        d1 = _dummy_det(50, 50, 22, 40, conf=0.92)
        d2 = _dummy_det(52, 51, 22, 40, conf=0.71)
        d3 = _dummy_det(90, 50, 22, 40, conf=0.88)
        kept = deduplicate_char_boxes([d2, d3, d1])
        self.assertEqual(len(kept), 2)
        self.assertEqual({round(d.det_conf, 2) for d in kept}, {0.92, 0.88})

    def test_constrained_decoding_fixes_province_series_and_second_row(self):
        classes = ["0", "1", "2", "3", "4", "5", "7", "8", "9", "B", "F", "X"]
        idx = {c: i for i, c in enumerate(classes)}

        # Biển 2 dòng 9 ký tự: 29X5 / 07777 (vị trí 4 đầu dòng 2 bị nhầm 'B' > '0')
        probs = np.full((9, len(classes)), 0.001, dtype=np.float64)
        probs[0, idx["B"]] = 0.55
        probs[0, idx["2"]] = 0.40
        probs[1, idx["9"]] = 0.92
        probs[2, idx["8"]] = 0.54
        probs[2, idx["X"]] = 0.43
        probs[3, idx["5"]] = 0.89
        probs[4, idx["B"]] = 0.61
        probs[4, idx["0"]] = 0.36
        for pos in (5, 6, 7, 8):
            probs[pos, idx["7"]] = 0.91

        rows = [1, 1, 1, 1, 2, 2, 2, 2, 2]
        plate, conf, details = decode_plate_with_constraints(probs, classes, rows=rows, line_count=2)
        self.assertEqual(plate, "29X507777")
        self.assertGreater(conf, 0.65)
        self.assertTrue(details[0]["constrained"])
        self.assertTrue(details[2]["constrained"])
        self.assertTrue(details[4]["constrained"])

    def test_constrained_decoding_does_not_force_implausible_letter(self):
        classes = ["0", "2", "5", "7", "8", "9", "P", "U"]
        idx = {c: i for i, c in enumerate(classes)}
        # Thiếu chữ 'U' nên số '2' lọt vào vị trí 2 (xác suất '2' = 0.88, 'P' = 0.004)
        probs = np.full((8, len(classes)), 0.004, dtype=np.float64)
        probs[0, idx["5"]] = 0.85
        probs[1, idx["9"]] = 0.95
        probs[2, idx["2"]] = 0.88
        probs[3, idx["0"]] = 0.90
        probs[4, idx["9"]] = 0.92
        probs[5, idx["9"]] = 0.92
        probs[6, idx["7"]] = 0.80
        probs[7, idx["8"]] = 0.94

        rows = [1, 1, 1, 2, 2, 2, 2, 2]
        plate, _, details = decode_plate_with_constraints(probs, classes, rows=rows, line_count=2)
        self.assertEqual(plate, "59209978")
        self.assertFalse(details[2]["constrained"])

    def test_constrained_decoding_prefers_digit_at_pos3_on_two_line_motorbike_plate(self):
        classes = ["0", "3", "4", "5", "8", "9", "B", "N"]
        idx = {c: i for i, c in enumerate(classes)}
        # Biển 59-N3 343.88: vị trí 3 ('3') bị mờ đọc nhầm thành 'B' (45.7%), '0' (12.7%), '3' (11%)
        # Seri xe máy ở vị trí thứ 4 luôn từ 1–9 nên phải bỏ qua '0' và chọn '3'
        probs = np.full((9, len(classes)), 0.005, dtype=np.float64)
        probs[0, idx["5"]] = 0.71
        probs[1, idx["9"]] = 0.95
        probs[2, idx["N"]] = 0.94
        probs[3, idx["B"]] = 0.457
        probs[3, idx["0"]] = 0.127
        probs[3, idx["3"]] = 0.115
        probs[4, idx["3"]] = 0.95
        probs[5, idx["4"]] = 0.78
        probs[6, idx["3"]] = 0.99
        probs[7, idx["8"]] = 0.68
        probs[8, idx["8"]] = 0.34

        rows = [1, 1, 1, 1, 2, 2, 2, 2, 2]
        plate, _, details = decode_plate_with_constraints(probs, classes, rows=rows, line_count=2)
        self.assertEqual(plate, "59N334388")
        self.assertTrue(details[3]["constrained"])

    def test_pos3_forced_to_digit_even_when_digit_probability_is_tiny(self):
        classes = ["3", "4", "5", "8", "9", "B", "N"]
        idx = {c: i for i, c in enumerate(classes)}
        # 'B' 45.4%, '3' chỉ 6% (dưới mọi ngưỡng cũ) -> vẫn phải ra '3' do bố cục 4 + 5 ký tự
        probs = np.full((9, len(classes)), 0.003, dtype=np.float64)
        probs[0, idx["5"]] = 0.69
        probs[1, idx["9"]] = 0.96
        probs[2, idx["N"]] = 0.88
        probs[3, idx["B"]] = 0.454
        probs[3, idx["3"]] = 0.06
        probs[3, idx["8"]] = 0.04
        for pos, ch in zip(range(4, 9), "34388"):
            probs[pos, idx[ch]] = 0.9

        rows = [1, 1, 1, 1, 2, 2, 2, 2, 2]
        plate, _, details = decode_plate_with_constraints(probs, classes, rows=rows, line_count=2)
        self.assertEqual(plate, "59N334388")
        self.assertTrue(details[3]["constrained"])

    def test_pos3_keeps_letter_for_two_letter_series(self):
        classes = ["1", "2", "5", "9", "D", "L"]
        idx = {c: i for i, c in enumerate(classes)}
        # Biển seri 2 chữ 59-LD 123.45 -> giữ nguyên 'D'
        probs = np.full((9, len(classes)), 0.003, dtype=np.float64)
        probs[0, idx["5"]] = 0.9
        probs[1, idx["9"]] = 0.9
        probs[2, idx["L"]] = 0.9
        probs[3, idx["D"]] = 0.6
        probs[3, idx["1"]] = 0.2
        for pos, ch in zip(range(4, 9), "12512"):
            probs[pos, idx[ch]] = 0.9

        rows = [1, 1, 1, 1, 2, 2, 2, 2, 2]
        plate, _, _ = decode_plate_with_constraints(probs, classes, rows=rows, line_count=2)
        self.assertEqual(plate[:4], "59LD")

    def test_left_right_cavity_ratio_separates_3_from_8(self):
        from src.vision.char_pipeline import CustomCharALPR

        c3 = np.full((64, 42, 3), 240, dtype=np.uint8)
        cv2.putText(c3, "3", (4, 54), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (20, 20, 20), 5, cv2.LINE_AA)
        c8 = np.full((64, 42, 3), 240, dtype=np.uint8)
        cv2.putText(c8, "8", (4, 54), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (20, 20, 20), 5, cv2.LINE_AA)

        r3 = CustomCharALPR._left_right_cavity_ratio(c3)
        r8 = CustomCharALPR._left_right_cavity_ratio(c8)
        self.assertLess(r3, 0.62)
        self.assertGreater(r8, 0.78)

    def test_drop_edge_noise_boxes_removes_low_contrast_smudge(self):
        from src.vision.char_pipeline import CustomCharALPR

        alpr = CustomCharALPR()
        smudge = np.full((40, 20, 3), 150, dtype=np.uint8)
        real_crop = np.full((40, 20, 3), 240, dtype=np.uint8)
        real_crop[6:34, 4:16] = 20
        dets = [
            CharDetection(bbox=[5, 10, 20, 40], cx=15, cy=30, w=20, h=40, det_conf=0.35, crop=smudge, row=1, col=1),
            CharDetection(bbox=[35, 10, 20, 40], cx=45, cy=30, w=20, h=40, det_conf=0.90, crop=real_crop, row=1, col=2),
            CharDetection(bbox=[65, 10, 20, 40], cx=75, cy=30, w=20, h=40, det_conf=0.90, crop=real_crop, row=1, col=3),
            CharDetection(bbox=[95, 10, 20, 40], cx=105, cy=30, w=20, h=40, det_conf=0.85, crop=real_crop, row=1, col=4),
            CharDetection(bbox=[10, 60, 20, 40], cx=20, cy=80, w=20, h=40, det_conf=0.92, crop=real_crop, row=2, col=1),
            CharDetection(bbox=[38, 60, 20, 40], cx=48, cy=80, w=20, h=40, det_conf=0.92, crop=real_crop, row=2, col=2),
            CharDetection(bbox=[66, 60, 20, 40], cx=76, cy=80, w=20, h=40, det_conf=0.92, crop=real_crop, row=2, col=3),
            CharDetection(bbox=[94, 60, 20, 40], cx=104, cy=80, w=20, h=40, det_conf=0.92, crop=real_crop, row=2, col=4),
            CharDetection(bbox=[122, 60, 20, 40], cx=132, cy=80, w=20, h=40, det_conf=0.92, crop=real_crop, row=2, col=5),
        ]
        probs = np.full((9, 10), 0.05, dtype=np.float64)
        for i in range(1, 9):
            probs[i, 0] = 0.85
        cleaned, lc, dropped = alpr._drop_edge_noise_boxes(dets, probs, plate_w=160, line_count=2)
        self.assertTrue(dropped)
        self.assertEqual(lc, 2)
        self.assertEqual(len(cleaned), 8)
        self.assertEqual(sum(1 for d in cleaned if d.row == 1), 3)

    def test_segment_characters_opencv_splits_two_line_plate_ignoring_hyphen_and_dot(self):
        # Tạo ảnh biển số 2 dòng có khung đen, gạch ngang '-' và dấu chấm '.'
        plate = np.full((180, 260, 3), 242, dtype=np.uint8)
        cv2.rectangle(plate, (3, 3), (256, 176), (25, 25, 25), 4)

        top_specs = [("5", 34), ("9", 74), ("B", 150), ("1", 196)]
        for ch, x in top_specs:
            cv2.putText(plate, ch, (x, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (18, 18, 18), 5, cv2.LINE_AA)
        # Dấu gạch ngang nhỏ giữa 59 và B1
        cv2.rectangle(plate, (118, 48), (138, 55), (20, 20, 20), -1)

        bot_specs = [("2", 22), ("4", 66), ("6", 110), ("8", 168), ("9", 210)]
        for ch, x in bot_specs:
            cv2.putText(plate, ch, (x, 152), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (18, 18, 18), 5, cv2.LINE_AA)
        # Dấu chấm nhỏ giữa 246 và 89
        cv2.circle(plate, (156, 148), 4, (20, 20, 20), -1)

        dets = segment_characters_opencv(plate)
        ordered, line_count = sort_characters_vn_plate(dets)
        self.assertEqual(line_count, 2)
        self.assertEqual(len(ordered), 9)
        self.assertEqual(sum(1 for d in ordered if d.row == 1), 4)
        self.assertEqual(sum(1 for d in ordered if d.row == 2), 5)

    def test_recognize_plate_crop_upscales_low_res_plate_before_char_detection(self):
        from src.vision.char_pipeline import CustomCharALPR

        class _DummySvm:
            classes_ = ["3", "8"]

            def predict_proba(self, X):
                out = np.zeros((len(X), 2), dtype=np.float64)
                out[:, 0] = 0.9
                out[:, 1] = 0.1
                return out

        alpr = CustomCharALPR()
        alpr._loaded = True
        alpr._svm_model = _DummySvm()

        seen_shapes: list[tuple[int, int]] = []

        def _fake_detect(plate_bgr, **_kwargs):
            seen_shapes.append(plate_bgr.shape[:2])
            return [_dummy_det(20, 20, 12, 24)], "fake"

        alpr.detect_characters = _fake_detect  # type: ignore[method-assign]

        tiny_plate = np.full((32, 41, 3), 230, dtype=np.uint8)
        alpr.recognize_plate_crop(tiny_plate, include_char_crops_b64=False)
        self.assertEqual(len(seen_shapes), 1)
        self.assertGreaterEqual(seen_shapes[0][0], 96)
        self.assertGreaterEqual(seen_shapes[0][1], 120)


if __name__ == "__main__":
    unittest.main()
