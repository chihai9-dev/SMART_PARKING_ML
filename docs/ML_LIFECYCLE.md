# ALPR character-recognition ML workflow

The application focuses on recognizing a Vietnamese license plate by splitting the detected plate into individual character images, classifying each character, and concatenating the predictions in reading order. Plate-color classification is not part of the current system.

## Character dataset and training

Put labeled character crops into the following structure:

```text
data/char_dataset/
  train/
    0/*.jpg
    A/*.jpg
  test/
    0/*.jpg
    A/*.jpg
```

The supported Vietnamese plate character classes are the 31 labels in `train_char_classifier.py`. The training script performs the following steps:

1. Load real character crops and remove duplicate images.
2. Apply optional augmentation and synthetic character generation only to the training data.
3. Normalize each crop to `32x32` grayscale and extract a 324-dimensional HOG descriptor.
4. Fit one `SVC(kernel="rbf", probability=True)` classifier with a `StandardScaler`.
5. Evaluate accuracy, macro-Precision, macro-Recall, macro-F1, latency, and a confusion matrix.
6. Save the portable NumPy weights used by the Flask service.

Run training from the repository root:

```powershell
python train_char_classifier.py
```

The main artifacts are:

- `models/classification/char_svm_model.joblib`
- `models/classification/char_svm_weights.npz`
- `models/classification/char_model_metadata.json`
- `outputs/results/char_algorithm_comparison.json`

The SVM weights are used by `src/vision/char_pipeline.py`. If the optional character YOLO model is absent, the pipeline falls back to OpenCV character segmentation using thresholding, contours, and connected components.

## Inference pipeline

```text
Input image
  -> YOLOv8 plate detection
  -> OpenCV/optional YOLO character segmentation
  -> deskew and 1D K-Means row separation
  -> HOG 324-dimensional features
  -> SVM-RBF character predictions
  -> Vietnamese plate-position constraints
  -> top-to-bottom, left-to-right concatenation
```

RapidOCR, EasyOCR, and Tesseract remain compatibility fallbacks only when the custom character model is unavailable. They are not used as the primary recognition method when the HOG-SVM model is present.

## Full ALPR benchmark

Create a CSV manifest with one row per real camera image. `image_path` is relative to the manifest or absolute. `plate_true` is required; the four bounding-box columns are optional. Bounding boxes use pixel coordinates `x, y, width, height` in the original image. `group_id` identifies a capture session and `source` must be `real`.

```csv
image_path,plate_true,source,group_id,bbox_x,bbox_y,bbox_width,bbox_height
images/entry_001.jpg,59B112345,real,gate_a_day_01,214,318,206,74
images/entry_002.jpg,51A12345,real,gate_b_night_01,92,181,164,59
```

Run the benchmark:

```powershell
python -m src.evaluation.alpr_benchmark --manifest data\real_eval\labels.csv --output-dir outputs\alpr_benchmark
```

The report contains exact normalized plate-match rate, character error rate (CER), optional detector box IoU, OCR-engine counts, average inference latency, capture-group count, and model hashes. Keep benchmark images separate from training and tuning data.

## Database compatibility

Existing SQL Server databases may still contain nullable legacy plate-color columns. The current Python service does not calculate or write those fields. They can remain for backward compatibility with old history rows; removing them is a separate database migration and is not required for character recognition.

## Limitations

- Synthetic scores must not be presented as camera performance.
- Recognition quality depends on plate resolution, blur, lighting, perspective, segmentation quality, and character occlusion.
- A valid-looking plate string is a prediction and should be confirmed before being used for a business decision.
