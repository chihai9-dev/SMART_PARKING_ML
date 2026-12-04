"""Kiểm thử bước tiền xử lý & chia tập ảnh ký tự."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.prepare_char_dataset import _plate_group, check_leakage


class TestPrepareCharDataset(unittest.TestCase):
    def test_plate_group_uses_source_image_prefix(self):
        self.assertEqual(_plate_group("img001_char3", "A"), "img001")
        self.assertEqual(_plate_group("font_sample", "B"), "B_font_sample")

    def test_leakage_check_counts_shared_groups_and_hashes(self):
        a = pd.DataFrame({"sha1": ["x", "y"], "group": ["p1", "p2"]})
        b = pd.DataFrame({"sha1": ["y", "z"], "group": ["p2", "p3"]})
        report = check_leakage({"train": a, "test": b})
        self.assertEqual(report["train_vs_test"]["duplicate_images"], 1)
        self.assertEqual(report["train_vs_test"]["shared_source_groups"], 1)


if __name__ == "__main__":
    unittest.main()
