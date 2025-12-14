# Feature extraction

This document describes how features are extracted from scanned ECG report images.

1) OCR parsing

- We attempt to run OCR (pytesseract) on the scanned image and extract textual fields with regular expressions. The following numeric/text fields are parsed where present:
  - patient_age_years, patient_sex, heart_rate_bpm, pr_interval_ms, qrs_duration_ms,
  - qt_interval_ms, qtc_interval_ms, p_axis_deg, qrs_axis_deg, t_axis_deg,
  - rhythm_label, bundle_branch_block_type, fascicular_block_type,
  - has_left_atrial_enlargement, has_recent_inferior_infarct, has_st_elevation,
  - has_t_wave_abnormality, rv5_mv, sv5_mv


2) Image statistics

- In addition to OCR fields, we compute simple image-based features:
  - mean_intensity, std_intensity, edge_count (Canny), and a 16-bin normalized histogram.

3) Waveform segmentation and CNN features

- The pipeline segments the ECG waveform region from the image using thresholding and contour detection. The segmented region is resized and passed through a pretrained ResNet18 (torchvision) backbone. The resulting 512-dim feature vector is included as `cnn_0`, `cnn_1`, ... in the feature set.

4) Combining features

- `src/features/extract.py` returns a flattened dict with OCR fields (numeric or None), textual labels (lowercased strings), image stats, and CNN features.

5) Feature importance and selection

- The training pipeline fits a RandomForest and uses `feature_importances_` to determine influential features. Features with importance below `importance_threshold` in `configs/config.yaml` are considered not influential and dropped; the model is retrained with the influential subset.

6) Notes on quality

- OCR on scanned reports can be noisy. If a reliable data source of numeric values is available (CSV), prefer loading structured values instead of OCR.
# Feature extraction

This document explains how the `src/features` module extracts features from scanned ECG reports.

- OCR: `pytesseract` is used to extract raw text from the image. The parser `extract_numeric_fields` then looks for common keys (age, heart rate, PR interval, QRS, QT, QTc, axes, RV5/SV5) and returns numeric values when found.
- Image features: A small set of robust features are computed: mean intensity, std intensity, Canny edge density, and gradient energy (approximate HOG-like energy).

Design choices:
- The OCR call is wrapped to accept an injected function (`ocr_fn`) so tests can mock OCR without requiring the Tesseract binary.
- The numeric parser is intentionally permissive; for production use a stricter, template-aware parser is recommended.
