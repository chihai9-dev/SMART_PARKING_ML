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


if __name__ == "__main__":
    unittest.main()
