"""Measure saved classifiers with python -m src.evaluation.char_speed."""

import json
import platform
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from time import perf_counter

import joblib
import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from train_char_classifier import (
    COMPARISON_OUT,
    DEFAULT_DATASET_DIR,
    SVM_MODEL_OUT,
    _detect_folder_white_on_black,
    _load_split_folder,
)


def main() -> None:
    report = json.loads(COMPARISON_OUT.read_text(encoding="utf-8"))
    invert = _detect_folder_white_on_black(DEFAULT_DATASET_DIR / "train")
    features, _, _, _ = _load_split_folder(DEFAULT_DATASET_DIR / "test", invert_real=invert)
    if not features:
        raise ValueError("The character test split is empty")

    # Each call predicts one character from its precomputed HOG features.
    samples = [row.reshape(1, -1) for row in features]
    artifacts = {
        "SVM_RBF": SVM_MODEL_OUT.name,
        "LogisticRegression": "char_logistic_regression_model.joblib",
        "LDA": "char_lda_model.joblib",
        "DecisionTree": "char_decision_tree_model.joblib",
    }
    repeats = 3
    with threadpool_limits(limits=1):
        for key, filename in artifacts.items():
            model = joblib.load(SVM_MODEL_OUT.parent / filename)
            model.predict(samples[0])
            times = []
            for _ in range(repeats):
                start = perf_counter()
                for sample in samples:
                    model.predict(sample)
                times.append((perf_counter() - start) * 1000 / len(samples))
            ms_per_char = round(median(times), 6)
            report["algorithms"][key]["ms_per_char"] = ms_per_char
            print(f"{key}: {ms_per_char:.3f} ms/char", flush=True)

    report["speed_benchmark"] = {
        "scope": "classifier_predict",
        "samples": len(samples),
        "batch_size": 1,
        "statistic": "median_of_run_means",
        "repeats": repeats,
        "threads": 1,
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
    }
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=COMPARISON_OUT.parent, delete=False) as tmp:
        json.dump(report, tmp, ensure_ascii=False, indent=2)
        tmp.write("\n")
    Path(tmp.name).replace(COMPARISON_OUT)


if __name__ == "__main__":
    main()
