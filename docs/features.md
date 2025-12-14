# Feature Documentation

## Features Used for ECG Classification

### 1. Image Statistics
- **mean_intensity**: Average pixel intensity of the ECG image. Captures overall brightness, which can reflect background and signal strength.
- **std_intensity**: Standard deviation of pixel intensities. Measures contrast and variability in the image, which can indicate signal clarity or noise.
- **edge_count**: Number of edge pixels detected using Canny edge detection. Reflects the amount of sharp transitions, which can correspond to waveform complexity.

### 2. CNN Features (ResNet18)
- **cnn_0** to **cnn_9**: The first 10 features from the output of a ResNet18 convolutional neural network. These features capture complex, high-level patterns in the ECG image that may not be visible through simple statistics. CNNs are known to extract robust representations for image classification tasks.

### 3. (Optional) OCR/Clinical Features
- **patient_age_years, patient_sex, heart_rate_bpm, qrs_duration_ms, etc.**: Extracted from text using OCR. These are not always present, but when available, they provide clinical context.

## Why These Features?
- **Image statistics** are simple, interpretable, and provide a baseline for distinguishing between different ECG types.
- **CNN features** leverage deep learning to capture subtle and complex patterns in ECG images, improving classification performance.
- **OCR/clinical features** (when available) add valuable patient and signal metadata.

## Feature Selection
- Feature importance is computed after initial training. Only the most influential features (as determined by the model) are retained for retraining, improving generalization and reducing overfitting.

---

# Feature Glossary
- **mean_intensity**: Mean pixel value (0-255 for grayscale images).
- **std_intensity**: Standard deviation of pixel values.
- **edge_count**: Number of edge pixels detected.
- **cnn_0 ... cnn_9**: Deep features from ResNet18, capturing abstract image patterns.
- **patient_age_years**: Age of the patient (if available).
- **patient_sex**: Sex of the patient (if available).
- **heart_rate_bpm**: Heart rate in beats per minute (if available).
- **qrs_duration_ms**: QRS complex duration in milliseconds (if available).

---

# Why Not Other Features?
- Simpler features (e.g., raw pixel values) are too high-dimensional and less robust.
- More clinical features could be used if consistently available, but OCR extraction is not always reliable.
- The chosen set balances interpretability, robustness, and predictive power.
