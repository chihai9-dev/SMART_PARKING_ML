"""Huấn luyện và so sánh HOG + SVM với Random Forest và KNN cho nhận diện ký tự biển số VN."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import cv2
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import sklearn
from PIL import Image, ImageDraw, ImageFont
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.features.char_hog import CHAR_IMAGE_SIZE, extract_char_hog_features

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = ROOT / "data" / "char_dataset"
SVM_MODEL_OUT = ROOT / "models" / "classification" / "char_svm_model.joblib"
SVM_NPZ_OUT = ROOT / "models" / "classification" / "char_svm_weights.npz"
META_OUT = ROOT / "models" / "classification" / "char_model_metadata.json"
COMPARISON_OUT = ROOT / "outputs" / "results" / "char_algorithm_comparison.json"
CM_FIG_OUT = ROOT / "outputs" / "figures" / "char_confusion_matrix.png"

VN_CHAR_CLASSES = list("0123456789ABCDEFGHKLMNPRSTUVXYZ")
ALLOWED_CLASS_SET = set(VN_CHAR_CLASSES)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

FONT_CANDIDATES = (
    "C:/Windows/Fonts/bahnschrift.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/calibrib.ttf",
    "C:/Windows/Fonts/frankamd.ttf",
    "C:/Windows/Fonts/consolab.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)


def _available_fonts() -> list[str]:
    return [p for p in FONT_CANDIDATES if Path(p).exists()]


def _load_random_font(size: int, rng: random.Random) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    avail = _available_fonts()
    if avail:
        return ImageFont.truetype(rng.choice(avail), size)
    return ImageFont.load_default()


def generate_synthetic_char(label: str, rng: random.Random) -> np.ndarray:
    """Sinh ảnh ký tự biển số giả lập đa phông chữ (mô phỏng crop thực tế từ camera)."""
    canvas_w, canvas_h = rng.randint(38, 52), rng.randint(58, 76)
    bg_val = rng.randint(175, 248)
    fg_val = rng.randint(8, 68)
    img = Image.new("L", (canvas_w, canvas_h), bg_val)
    draw = ImageDraw.Draw(img)
    font = _load_random_font(rng.randint(36, 50), rng)
    bbox = draw.textbbox((0, 0), label, font=font)
    tw, th = max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
    x = (canvas_w - tw) // 2 - bbox[0]
    y = (canvas_h - th) // 2 - bbox[1]
    stroke_w = 1 if rng.random() < 0.35 else 0
    draw.text((x, y), label, fill=fg_val, font=font, stroke_width=stroke_w, stroke_fill=fg_val)

    angle = rng.uniform(-9.5, 9.5)
    img = img.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=bg_val)
    arr = np.asarray(img, dtype=np.uint8)

    # Cắt sát bounding box của nét ký tự + pad 4%..10% mô phỏng sai số box tách ký tự thật
    mask = arr < (bg_val - 35)
    ys, xs = np.where(mask)
    if ys.size >= 4 and xs.size >= 2:
        bw = int(xs.max() - xs.min() + 1)
        bh = int(ys.max() - ys.min() + 1)
        pad_ratio = rng.uniform(0.04, 0.11)
        pad_x = max(1, int(round(bw * pad_ratio)))
        pad_y = max(1, int(round(bh * pad_ratio)))
        x0 = max(0, int(xs.min()) - pad_x)
        y0 = max(0, int(ys.min()) - pad_y)
        x1 = min(canvas_w, int(xs.max()) + 1 + pad_x)
        y1 = min(canvas_h, int(ys.max()) + 1 + pad_y)
        arr = arr[y0:y1, x0:x1]

    # Mô phỏng ảnh camera độ phân giải thấp (downscale -> upscale) + mờ + nhiễu + giảm tương phản
    if rng.random() < 0.35 and arr.shape[0] >= 16 and arr.shape[1] >= 10:
        scale_down = rng.uniform(0.50, 0.78)
        sw = max(6, int(round(arr.shape[1] * scale_down)))
        sh = max(10, int(round(arr.shape[0] * scale_down)))
        arr = cv2.resize(arr, (sw, sh), interpolation=cv2.INTER_AREA)
        arr = cv2.resize(arr, (arr.shape[1] * 2, arr.shape[0] * 2), interpolation=cv2.INTER_LINEAR)

    arr_f = arr.astype(np.float32)
    if rng.random() < 0.40:
        alpha = rng.uniform(0.58, 1.15)
        beta = rng.uniform(-22.0, 28.0)
        arr_f = arr_f * alpha + beta
    if rng.random() < 0.50:
        arr_f = cv2.GaussianBlur(arr_f, (3, 3), 0)
    noise = np.random.default_rng(rng.randint(0, 999999)).normal(0, rng.uniform(2.0, 8.5), arr_f.shape)
    arr_u8 = np.clip(arr_f + noise, 0, 255).astype(np.uint8)
    return cv2.cvtColor(arr_u8, cv2.COLOR_GRAY2BGR)


def augment_real_char_patch(gray: np.ndarray, rng: random.Random) -> np.ndarray:
    """Tăng cường ảnh ký tự thật (xoay nghiêng ±9.5°, mờ camera, giảm tương phản, lệch khung cắt)."""
    out = gray.copy()
    h, w = out.shape[:2]
    if h < 6 or w < 4:
        return out

    # 1. Xoay nhẹ mô phỏng biển số bị nghiêng
    if rng.random() < 0.75:
        angle = rng.uniform(-9.5, 9.5)
        rot_mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        out = cv2.warpAffine(
            out,
            rot_mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    # 2. Lệch nhẹ biên crop (±6%) mô phỏng box YOLO/OpenCV cắt hơi sát hoặc hơi rộng
    if rng.random() < 0.45 and h >= 14 and w >= 10:
        dx = max(1, int(round(w * rng.uniform(0.03, 0.08))))
        dy = max(1, int(round(h * rng.uniform(0.03, 0.08))))
        if rng.random() < 0.5:
            x0 = rng.randint(0, dx)
            y0 = rng.randint(0, dy)
            x1 = w - rng.randint(0, dx)
            y1 = h - rng.randint(0, dy)
            if x1 - x0 >= 6 and y1 - y0 >= 10:
                out = out[y0:y1, x0:x1]
        else:
            pad_val = int(np.percentile(out, 85))
            out = cv2.copyMakeBorder(out, dy, dy, dx, dx, cv2.BORDER_CONSTANT, value=pad_val)

    # 3. Mô phỏng mờ/độ phân giải thấp từ camera xa (xuống tới 45% kích thước)
    if rng.random() < 0.55 and out.shape[0] >= 12 and out.shape[1] >= 8:
        scale_down = rng.uniform(0.45, 0.80)
        sw = max(5, int(round(out.shape[1] * scale_down)))
        sh = max(8, int(round(out.shape[0] * scale_down)))
        small = cv2.resize(out, (sw, sh), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_LINEAR)
    elif rng.random() < 0.35:
        out = cv2.GaussianBlur(out, (3, 3), 0)

    # 4. Biến thiên độ tương phản, ánh sáng & chói lóa 1 bên (mô phỏng biển bị lóa nắng mất 1 phần nét như 59-U2)
    out_f = out.astype(np.float32)
    if rng.random() < 0.45:
        oh, ow = out_f.shape[:2]
        strength = rng.uniform(35.0, 95.0) if rng.random() < 0.70 else rng.uniform(-45.0, -20.0)
        direction = rng.randint(0, 3)
        if direction == 0:  # chói dần sang phải
            grad = np.linspace(0.0, strength, ow, dtype=np.float32)[None, :]
        elif direction == 1:  # chói dần sang trái
            grad = np.linspace(strength, 0.0, ow, dtype=np.float32)[None, :]
        elif direction == 2:  # chói dần lên trên
            grad = np.linspace(strength, 0.0, oh, dtype=np.float32)[:, None]
        else:  # chói dần xuống dưới
            grad = np.linspace(0.0, strength, oh, dtype=np.float32)[:, None]
        out_f = out_f + grad
    if rng.random() < 0.60:
        alpha = rng.uniform(0.50, 1.25)
        beta = rng.uniform(-25.0, 32.0)
        out_f = out_f * alpha + beta
    if rng.random() < 0.45:
        noise = np.random.default_rng(rng.randint(0, 999999)).normal(0, rng.uniform(2.0, 7.5), out_f.shape)
        out_f = out_f + noise

    return np.clip(out_f, 0, 255).astype(np.uint8)


def _detect_folder_white_on_black(dataset_dir: Path) -> bool:
    """Tự động phát hiện dataset ảnh ký tự dạng chữ trắng (255) trên nền đen (0)."""
    samples = []
    for sub in sorted(dataset_dir.rglob("*")):
        if sub.is_file() and sub.suffix.lower() in IMAGE_EXTS:
            img = cv2.imread(str(sub), cv2.IMREAD_GRAYSCALE)
            if img is not None and img.size > 0:
                samples.append(float(np.mean(img < 96)))
                if len(samples) >= 40:
                    break
    if not samples:
        return False
    return float(np.median(samples)) > 0.52


def _prepare_real_patch(img: np.ndarray, invert_real: bool, rng: random.Random) -> np.ndarray:
    """Chuẩn hóa ảnh ký tự thực tế: cắt sát nét chữ + pad 6% đồng nhất với bộ tách ký tự OpenCV/YOLO."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()
    if invert_real:
        # Cắt bỏ lề đen thừa (đặc biệt ở số '1' trong ảnh 60x30 hoặc 28x28) để giữ đúng tỷ lệ thực
        ys, xs = np.where(gray > 90)
        if ys.size >= 4 and xs.size >= 2:
            gray = gray[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
        gray = 255 - gray
        pad_x = max(1, int(round(gray.shape[1] * 0.06)))
        pad_y = max(1, int(round(gray.shape[0] * 0.06)))
        gray = cv2.copyMakeBorder(
            gray, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=255
        )
        if rng.random() < 0.30:
            gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return gray


def _load_split_folder(
    split_dir: Path,
    invert_real: bool = False,
    max_per_class: int = 0,
    seed: int = 42,
    augment_target_per_class: int = 0,
    min_aug_per_class: int = 0,
) -> tuple[list[np.ndarray], list[str], list[str], bool]:
    X, y, groups = [], [], []
    if not split_dir.is_dir():
        return X, y, groups, False

    rng = random.Random(seed)
    seen_hashes: set[str] = set()
    has_plate_char_naming = True

    for class_dir in sorted(split_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        label = class_dir.name.strip().upper()
        if label not in ALLOWED_CLASS_SET:
            continue
        all_files = [p for p in sorted(class_dir.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
        # Ưu tiên giữ toàn bộ ảnh biển số thật (không có tiền tố <label>_ của bộ font in) trước khi lấy mẫu
        plate_crop_files = [p for p in all_files if not p.stem.startswith(f"{label}_")]
        other_files = [p for p in all_files if p.stem.startswith(f"{label}_")]

        if max_per_class > 0 and len(all_files) > max_per_class:
            local_rng = random.Random(seed + ord(label[0]))
            remain = max(0, max_per_class - len(plate_crop_files))
            sampled_other = sorted(local_rng.sample(other_files, min(remain, len(other_files))))
            files = plate_crop_files[:max_per_class] + sampled_other
        else:
            files = all_files

        class_patches: list[np.ndarray] = []
        for img_path in files:
            raw_bytes = img_path.read_bytes()
            digest = hashlib.sha1(raw_bytes).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)

            img = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                continue
            prepared = _prepare_real_patch(img, invert_real=invert_real, rng=rng)
            class_patches.append(prepared)
            X.append(extract_char_hog_features(prepared, size=CHAR_IMAGE_SIZE))
            y.append(label)
            if "_char" in img_path.stem:
                groups.append(img_path.stem.split("_char")[0])
            else:
                has_plate_char_naming = False
                groups.append(f"{label}_{img_path.stem}")

        # Tăng cường ảnh thật (chỉ áp dụng cho tập train): bù thiếu mẫu ở các lớp ít ảnh (N, U, M...)
        # và bổ sung biến thể nghiêng/mờ/giảm tương phản cho mọi lớp.
        if class_patches and (augment_target_per_class > 0 or min_aug_per_class > 0):
            n_need = max(min_aug_per_class, augment_target_per_class - len(class_patches))
            for aug_i in range(n_need):
                base_patch = rng.choice(class_patches)
                aug_patch = augment_real_char_patch(base_patch, rng)
                X.append(extract_char_hog_features(aug_patch, size=CHAR_IMAGE_SIZE))
                y.append(label)
                groups.append(f"aug_{label}_{aug_i}")

    return X, y, groups, has_plate_char_naming


def load_character_dataset(
    dataset_dir: Path,
    synthetic_per_class: int = 110,
    max_real_per_class: int = 320,
    invert_real: str = "auto",
    seed: int = 42,
    augment_target_per_class: int = 360,
    min_aug_per_class: int = 80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Tải tập train/test ký tự (khử trùng lặp ảnh thật + tăng cường mờ/nghiêng + bổ sung đa font VN)."""
    do_invert = (
        _detect_folder_white_on_black(dataset_dir)
        if invert_real == "auto"
        else (invert_real.lower() in {"1", "true", "yes"})
    )

    train_dir = dataset_dir / "train"
    test_dir = dataset_dir / "test" if (dataset_dir / "test").is_dir() else dataset_dir / "valid"

    X_tr_arr = X_te_arr = y_tr_arr = y_te_arr = None
    source_tag = "synthetic_only"

    if train_dir.is_dir() and test_dir.is_dir():
        X_tr, y_tr, _, _ = _load_split_folder(
            train_dir,
            invert_real=do_invert,
            max_per_class=max_real_per_class,
            seed=seed,
            augment_target_per_class=augment_target_per_class,
            min_aug_per_class=min_aug_per_class,
        )
        X_te, y_te, _, _ = _load_split_folder(
            test_dir,
            invert_real=do_invert,
            max_per_class=max(80, max_real_per_class // 3),
            seed=seed + 1,
        )
        if X_tr and X_te:
            X_tr_arr = np.asarray(X_tr, dtype=np.float32)
            X_te_arr = np.asarray(X_te, dtype=np.float32)
            y_tr_arr = np.asarray(y_tr)
            y_te_arr = np.asarray(y_te)
            source_tag = "real_presplit"
    elif dataset_dir.is_dir():
        X_all, y_all, groups, has_plate_groups = _load_split_folder(
            dataset_dir, invert_real=do_invert, max_per_class=max_real_per_class, seed=seed
        )
        if X_all:
            X_arr = np.asarray(X_all, dtype=np.float32)
            y_arr = np.asarray(y_all)
            g_arr = np.asarray(groups)
            if has_plate_groups and len(np.unique(g_arr)) > 50:
                splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
                tr_idx, te_idx = next(splitter.split(X_arr, y_arr, groups=g_arr))
                X_tr_arr, X_te_arr = X_arr[tr_idx], X_arr[te_idx]
                y_tr_arr, y_te_arr = y_arr[tr_idx], y_arr[te_idx]
                source_tag = "real_grouped_holdout"
            else:
                X_tr_arr, X_te_arr, y_tr_arr, y_te_arr = train_test_split(
                    X_arr, y_arr, test_size=0.2, random_state=seed, stratify=y_arr
                )
                source_tag = "real_dedup_stratified"

    rng = random.Random(seed)
    if X_tr_arr is not None and X_te_arr is not None:
        if synthetic_per_class > 0:
            X_aug, y_aug = [], []
            for label in VN_CHAR_CLASSES:
                for _ in range(synthetic_per_class):
                    img = generate_synthetic_char(label, rng)
                    X_aug.append(extract_char_hog_features(img, size=CHAR_IMAGE_SIZE))
                    y_aug.append(label)
            X_tr_arr = np.vstack([X_tr_arr, np.asarray(X_aug, dtype=np.float32)])
            y_tr_arr = np.concatenate([y_tr_arr, np.asarray(y_aug)])
        return X_tr_arr, X_te_arr, y_tr_arr, y_te_arr, source_tag

    X_syn, y_syn = [], []
    per_cls = max(synthetic_per_class, 60)
    for label in VN_CHAR_CLASSES:
        for _ in range(per_cls):
            img = generate_synthetic_char(label, rng)
            X_syn.append(extract_char_hog_features(img, size=CHAR_IMAGE_SIZE))
            y_syn.append(label)
    X_arr = np.asarray(X_syn, dtype=np.float32)
    y_arr = np.asarray(y_syn)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_arr, y_arr, test_size=0.2, random_state=seed, stratify=y_arr
    )
    return X_tr, X_te, y_tr, y_te, "synthetic_only"


def build_candidate_models(seed: int = 42, svm_c: float = 8.0) -> dict[str, object]:
    """Khởi tạo 3 mô hình trên đặc trưng HOG để huấn luyện và so sánh."""
    return {
        "SVM_RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel="rbf",
                C=svm_c,
                gamma="scale",
                class_weight="balanced",
                probability=True,
                random_state=seed,
            )),
        ]),
        "RandomForest": RandomForestClassifier(
            n_estimators=180,
            max_depth=28,
            random_state=seed,
            n_jobs=-1,
        ),
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(n_neighbors=5, weights="distance")),
        ]),
    }


def export_portable_svm_npz(svm_pipeline: Pipeline, out_path: Path) -> None:
    """Xuất trọng số StandardScaler + SVC(RBF, Platt) ra chuẩn NumPy .npz tương thích mọi bản Python/sklearn."""
    scaler: StandardScaler = svm_pipeline.named_steps["scaler"]
    svc: SVC = svm_pipeline.named_steps["classifier"]
    np.savez_compressed(
        out_path,
        scaler_mean=scaler.mean_.astype(np.float32),
        scaler_scale=scaler.scale_.astype(np.float32),
        support_vectors=svc.support_vectors_.astype(np.float32),
        dual_coef=svc.dual_coef_.astype(np.float32),
        intercept=svc.intercept_.astype(np.float64),
        n_support=svc.n_support_.astype(np.int32),
        gamma=np.array([float(svc._gamma)], dtype=np.float64),
        probA=svc.probA_.astype(np.float64),
        probB=svc.probB_.astype(np.float64),
        classes=np.asarray([str(c) for c in svc.classes_], dtype="<U4"),
    )


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray) -> dict[str, float]:
    t0 = time.perf_counter()
    preds = model.predict(X_test)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "accuracy": round(float(accuracy_score(y_test, preds)), 6),
        "precision_macro": round(float(precision_score(y_test, preds, average="macro", zero_division=0)), 6),
        "recall_macro": round(float(recall_score(y_test, preds, average="macro", zero_division=0)), 6),
        "f1_macro": round(float(f1_score(y_test, preds, average="macro", zero_division=0)), 6),
        "ms_per_char": round(float(elapsed_ms / max(len(X_test), 1)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & so sánh HOG + SVM / RF / KNN cho ký tự biển số VN")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--svm-c", type=float, default=8.0)
    parser.add_argument("--max-real-per-class", type=int, default=300)
    parser.add_argument("--synthetic-per-class", type=int, default=120)
    parser.add_argument("--augment-target-per-class", type=int, default=420)
    parser.add_argument("--min-aug-per-class", type=int, default=100)
    parser.add_argument("--invert-real", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"1. Tải dữ liệu ký tự từ: {args.data_dir}")
    X_train, X_test, y_train, y_test, eval_source = load_character_dataset(
        args.data_dir,
        synthetic_per_class=args.synthetic_per_class,
        max_real_per_class=args.max_real_per_class,
        invert_real=args.invert_real,
        seed=args.seed,
        augment_target_per_class=args.augment_target_per_class,
        min_aug_per_class=args.min_aug_per_class,
    )
    classes = sorted(set(y_train.tolist()) | set(y_test.tolist()))
    print(
        f"   Nguồn đánh giá: {eval_source} | Số lớp: {len(classes)} | "
        f"Train: {len(X_train)} | Test (100% real holdout): {len(X_test)} | Chiều HOG: {X_train.shape[1]}"
    )

    print("2. Huấn luyện và so sánh SVM (RBF), Random Forest, KNN trên đặc trưng HOG...")
    models = build_candidate_models(seed=args.seed, svm_c=args.svm_c)
    results: dict[str, dict[str, float]] = {}
    for name, clf in models.items():
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        train_sec = round(time.perf_counter() - t0, 2)
        metrics = evaluate_model(clf, X_test, y_test)
        metrics["train_seconds"] = train_sec
        results[name] = metrics
        print(
            f"   {name:14s} | Acc={metrics['accuracy']:.4f} | "
            f"Macro-F1={metrics['f1_macro']:.4f} | "
            f"{metrics['ms_per_char']:.3f} ms/ký tự | train {train_sec}s"
        )

    for out_path in (SVM_MODEL_OUT, META_OUT, COMPARISON_OUT, CM_FIG_OUT):
        out_path.parent.mkdir(parents=True, exist_ok=True)

    svm_model = models["SVM_RBF"]
    joblib.dump(svm_model, SVM_MODEL_OUT, compress=3, protocol=4)
    export_portable_svm_npz(svm_model, SVM_NPZ_OUT)
    model_sha256 = hashlib.sha256(SVM_MODEL_OUT.read_bytes()).hexdigest()

    svm_preds = svm_model.predict(X_test)
    cm = confusion_matrix(y_test, svm_preds, labels=classes)
    plt.figure(figsize=(13, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, annot_kws={"size": 7})
    plt.title(f"Confusion Matrix - HOG + SVM ({eval_source}, N_test={len(X_test)})")
    plt.xlabel("Predicted Character")
    plt.ylabel("Actual Character")
    plt.tight_layout()
    plt.savefig(CM_FIG_OUT, dpi=150)
    plt.close()

    winner = max(results.items(), key=lambda kv: (kv[1]["f1_macro"], kv[1]["accuracy"]))[0]
    comparison_payload = {
        "feature_extractor": "HOG (32x32, cell=8x8, block=16x16, nbins=9 -> 324 dims)",
        "evaluation_source": eval_source,
        "num_classes": len(classes),
        "classes": classes,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "winner": winner,
        "algorithms": results,
    }
    COMPARISON_OUT.write_text(
        json.dumps(comparison_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    metadata = {
        "task": "Phân loại ký tự biển số xe Việt Nam (Tách từng ký tự + Sắp xếp 1-2 dòng + HOG & SVM)",
        "algorithm": "SVC(kernel='rbf', probability=True)",
        "model_artifact": SVM_MODEL_OUT.name,
        "model_sha256": model_sha256,
        "feature_dim": int(X_train.shape[1]),
        "char_image_size": list(CHAR_IMAGE_SIZE),
        "classes": classes,
        "evaluation_source": eval_source,
        "test_metrics": results["SVM_RBF"],
        "comparison": comparison_payload,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
        },
    }
    META_OUT.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"3. Đã lưu mô hình chính HOG + SVM tại: {SVM_MODEL_OUT} ({SVM_MODEL_OUT.stat().st_size / 1024:.1f} KB)")
    print(f"   Báo cáo so sánh: {COMPARISON_OUT}")
    print(f"   Confusion Matrix: {CM_FIG_OUT}")


if __name__ == "__main__":
    main()
