"""Tiền xử lý dữ liệu ảnh ký tự biển số + chốt cố định tập train / valid / test.

Tương đương bước `prepare_and_split_dataset` của dự án Email Spam/Ham:
  1. Giải nén `outputs/colab/char_svm_colab.zip` -> `data/char_dataset/{train,valid,test}`.
  2. Thống kê phân bố 31 lớp ký tự và kiểm tra rò rỉ dữ liệu giữa các tập
     (trùng ảnh gốc theo hash, trùng biển số nguồn `<ảnh>_charN`).
  3. Tiền xử lý từng ảnh (cắt sát nét, đảo cực, CLAHE, letterbox 32x32) và trích HOG 324 chiều.
  4. Xuất cố định ra `data/processed/char/`:
        - manifest_{train,valid,test}.csv  (đường dẫn, nhãn, nhóm biển số, hash)
        - char_hog_{train,valid,test}.npz  (X float32 [n, 324], y)
        - split_summary.json               (số mẫu, phân bố lớp, kết quả kiểm tra rò rỉ)
"""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.char_hog import CHAR_IMAGE_SIZE, extract_char_hog_features  # noqa: E402

DEFAULT_ZIP = ROOT / "outputs" / "colab" / "char_svm_colab.zip"
DEFAULT_DATASET_DIR = ROOT / "data" / "char_dataset"
CHAR_PROCESSED_DIR = ROOT / "data" / "processed" / "char"
FIGURES_DIR = ROOT / "outputs" / "figures"
VN_CHAR_CLASSES = list("0123456789ABCDEFGHKLMNPRSTUVXYZ")
SPLITS = ("train", "valid", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def ensure_dataset(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    zip_path: Path = DEFAULT_ZIP,
) -> Path:
    """Giải nén gói dữ liệu ký tự nếu thư mục `data/char_dataset` chưa có."""
    dataset_dir = Path(dataset_dir)
    if all((dataset_dir / s).is_dir() for s in SPLITS):
        return dataset_dir
    if not Path(zip_path).is_file():
        raise FileNotFoundError(f"Không thấy {zip_path} và thiếu thư mục {dataset_dir}")
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.namelist():
            if member.startswith("data/char_dataset/"):
                archive.extract(member, ROOT)
    return dataset_dir


def _plate_group(stem: str, label: str) -> str:
    """Tên nhóm = biển số/ảnh nguồn (`<ảnh>_charN`), dùng để phát hiện rò rỉ giữa các tập."""
    if "_char" in stem:
        return stem.split("_char")[0]
    return f"{label}_{stem}"


def scan_split(split_dir: Path) -> pd.DataFrame:
    """Quét một thư mục tập (train/valid/test) thành bảng manifest."""
    rows: list[dict[str, Any]] = []
    for class_dir in sorted(Path(split_dir).iterdir()):
        if not class_dir.is_dir():
            continue
        label = class_dir.name.strip().upper()
        if label not in VN_CHAR_CLASSES:
            continue
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() not in IMAGE_EXTS:
                continue
            rows.append(
                {
                    "path": path.relative_to(ROOT).as_posix() if ROOT in path.parents else str(path),
                    "label": label,
                    "group": _plate_group(path.stem, label),
                    "sha1": hashlib.sha1(path.read_bytes()).hexdigest(),
                }
            )
    return pd.DataFrame(rows, columns=["path", "label", "group", "sha1"])


def check_leakage(manifests: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Đếm số ảnh trùng (hash) và số biển số nguồn trùng giữa từng cặp tập."""
    report: dict[str, Any] = {}
    names = list(manifests)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            hash_overlap = set(manifests[a]["sha1"]) & set(manifests[b]["sha1"])
            group_overlap = set(manifests[a]["group"]) & set(manifests[b]["group"])
            report[f"{a}_vs_{b}"] = {
                "duplicate_images": len(hash_overlap),
                "shared_source_groups": len(group_overlap),
            }
    return report


def _detect_white_on_black(df: pd.DataFrame, max_samples: int = 40) -> bool:
    values = []
    for rel in df["path"].head(max_samples):
        img = cv2.imdecode(np.fromfile(str(ROOT / rel), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is not None and img.size:
            values.append(float(np.mean(img < 96)))
    return bool(values) and float(np.median(values)) > 0.52


def extract_split_features(df: pd.DataFrame, invert_real: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Tiền xử lý (cắt sát nét/đảo cực/CLAHE/letterbox) + HOG 324 chiều cho một tập."""
    from train_char_classifier import _prepare_real_patch  # tránh vòng import ở mức module
    import random

    rng = random.Random(42)
    feats, labels = [], []
    for rel, label in zip(df["path"], df["label"]):
        raw = np.fromfile(str(ROOT / rel), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            continue
        patch = _prepare_real_patch(img, invert_real=invert_real, rng=rng)
        feats.append(extract_char_hog_features(patch, size=CHAR_IMAGE_SIZE))
        labels.append(label)
    return np.asarray(feats, dtype=np.float32), np.asarray(labels)


def save_distribution_figure(manifests: dict[str, pd.DataFrame], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = pd.DataFrame(
        {s: manifests[s]["label"].value_counts().reindex(VN_CHAR_CLASSES).fillna(0) for s in manifests}
    )
    ax = counts.plot(kind="bar", stacked=True, figsize=(13, 4.6), color=["#6d5a9d", "#10b981", "#f59e0b"])
    ax.set_title("Phân bố 31 lớp ký tự biển số theo tập Train / Valid / Test")
    ax.set_xlabel("Ký tự")
    ax.set_ylabel("Số ảnh")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140)
    plt.close()


def prepare_char_dataset(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    zip_path: Path = DEFAULT_ZIP,
    processed_dir: Path = CHAR_PROCESSED_DIR,
    save_features: bool = True,
) -> dict[str, Any]:
    """Chạy trọn gói: giải nén -> thống kê -> kiểm tra rò rỉ -> HOG -> lưu train/valid/test cố định."""
    dataset_dir = ensure_dataset(dataset_dir, zip_path)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    manifests = {s: scan_split(dataset_dir / s) for s in SPLITS}
    invert = _detect_white_on_black(manifests["train"])

    for split, df in manifests.items():
        df.to_csv(processed_dir / f"manifest_{split}.csv", index=False, encoding="utf-8")

    if save_features:
        for split, df in manifests.items():
            X, y = extract_split_features(df, invert_real=invert)
            np.savez_compressed(processed_dir / f"char_hog_{split}.npz", X=X, y=y)

    summary = {
        "feature_extractor": "HOG (32x32, cell=8x8, block=16x16, nbins=9 -> 324 dims)",
        "invert_real": invert,
        "num_classes": len(VN_CHAR_CLASSES),
        "samples": {s: int(len(df)) for s, df in manifests.items()},
        "class_counts": {s: dict(sorted(Counter(df["label"]).items())) for s, df in manifests.items()},
        "missing_classes": {
            s: sorted(set(VN_CHAR_CLASSES) - set(df["label"])) for s, df in manifests.items()
        },
        "leakage_check": check_leakage(manifests),
    }
    (processed_dir / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    save_distribution_figure(manifests, FIGURES_DIR / "char_class_distribution.png")
    return summary


if __name__ == "__main__":
    result = prepare_char_dataset()
    print(json.dumps({k: result[k] for k in ("samples", "missing_classes", "leakage_check")}, ensure_ascii=False, indent=2))
