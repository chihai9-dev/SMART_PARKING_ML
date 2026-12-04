"""Bảng chỉ số Train vs Test của 4 thuật toán ký tự: Accuracy, Macro-F1, ms/ký tự.

Chạy:  python -m src.evaluation.char_train_test_report
Đầu vào : data/processed/char/char_hog_{train,test}.npz  (tạo bởi src/data/prepare_char_dataset.py)
          models/classification/char_*_model.joblib
Đầu ra  : outputs/results/char_train_test_comparison.{csv,json}
          outputs/figures/char_train_test_comparison.png
"""

from __future__ import annotations

import json
import platform
import warnings
from pathlib import Path
from statistics import median
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed" / "char"
MODELS_DIR = ROOT / "models" / "classification"
RESULTS_DIR = ROOT / "outputs" / "results"
FIGURES_DIR = ROOT / "outputs" / "figures"

ARTIFACTS = {
    "SVM_RBF": "char_svm_model.joblib",
    "LogisticRegression": "char_logistic_regression_model.joblib",
    "LDA": "char_lda_model.joblib",
    "DecisionTree": "char_decision_tree_model.joblib",
}


def _ms_per_char(model, X: np.ndarray, n_samples: int = 400, repeats: int = 3) -> float:
    """Tốc độ dự đoán từng ký tự (batch=1, 1 luồng CPU, trung vị của các lần chạy)."""
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X), size=min(n_samples, len(X)), replace=False)
    rows = [X[i].reshape(1, -1) for i in idx]
    with threadpool_limits(limits=1):
        model.predict(rows[0])
        times = []
        for _ in range(repeats):
            start = perf_counter()
            for row in rows:
                model.predict(row)
            times.append((perf_counter() - start) * 1000 / len(rows))
    return round(float(median(times)), 4)


def _scores(model, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
    pred = model.predict(X)
    labels = np.unique(y)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "ms_per_char": _ms_per_char(model, X),
    }


def build_report() -> pd.DataFrame:
    train = np.load(PROCESSED_DIR / "char_hog_train.npz")
    test = np.load(PROCESSED_DIR / "char_hog_test.npz")
    X_tr, y_tr, X_te, y_te = train["X"], train["y"], test["X"], test["y"]

    rows = []
    for key, filename in ARTIFACTS.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = joblib.load(MODELS_DIR / filename)
        tr = _scores(model, X_tr, y_tr)
        te = _scores(model, X_te, y_te)
        rows.append(
            {
                "Thuật toán": key,
                "Train Accuracy": tr["accuracy"],
                "Test Accuracy": te["accuracy"],
                "Chênh lệch Acc (Train-Test)": tr["accuracy"] - te["accuracy"],
                "Train Macro-F1": tr["macro_f1"],
                "Test Macro-F1": te["macro_f1"],
                "Chênh lệch F1 (Train-Test)": tr["macro_f1"] - te["macro_f1"],
                "Train ms/ký tự": tr["ms_per_char"],
                "Test ms/ký tự": te["ms_per_char"],
            }
        )
    df = pd.DataFrame(rows)
    meta = {
        "train_samples": int(len(y_tr)),
        "test_samples": int(len(y_te)),
        "note": "Train = ảnh ký tự thật của tập Train (chưa gồm ảnh giả lập bù lớp R). "
        "ms/ký tự: batch=1, 1 luồng CPU, trung vị 3 lần, 400 mẫu mỗi tập.",
        "platform": platform.platform(),
        "cpu": platform.processor(),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "char_train_test_comparison.csv", index=False, encoding="utf-8-sig")
    (RESULTS_DIR / "char_train_test_comparison.json").write_text(
        json.dumps({"meta": meta, "rows": df.to_dict(orient="records")}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _save_figure(df)
    return df


def _save_figure(df: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    x = np.arange(len(df))
    w = 0.38
    for ax, (tr_col, te_col, title, pct) in zip(
        axes,
        [
            ("Train Accuracy", "Test Accuracy", "Accuracy", True),
            ("Train Macro-F1", "Test Macro-F1", "Macro-F1", True),
            ("Train ms/ký tự", "Test ms/ký tự", "ms / ký tự", False),
        ],
    ):
        scale = 100 if pct else 1
        b1 = ax.bar(x - w / 2, df[tr_col] * scale, w, label="Train", color="#6d5a9d")
        b2 = ax.bar(x + w / 2, df[te_col] * scale, w, label="Test", color="#10b981")
        ax.set_xticks(x)
        ax.set_xticklabels(df["Thuật toán"], rotation=15)
        ax.set_title(title + (" (%)" if pct else ""))
        for bars in (b1, b2):
            ax.bar_label(bars, fmt="%.1f" if pct else "%.3f", fontsize=8)
        ax.legend()
    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES_DIR / "char_train_test_comparison.png", dpi=140)
    plt.close()


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    result = build_report()
    show = result.copy()
    for col in show.columns:
        if "Acc" in col or "F1" in col:
            show[col] = (show[col] * 100).map("{:.2f}%".format)
    print(show.to_string(index=False))
