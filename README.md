
# ECG Classification — HIL Inference

This folder is for the `ecg-classification-hil-inference` project.

Purpose
- Explore hardware-in-the-loop (HIL) inference for ECG classification models.
- Store experiments, scripts, and artifacts for reproducible runs.

Suggested layout
- `data/` — sample ECG records and HIL logs
- `models/` — trained models for inference
- `scripts/` — scripts to run HIL experiments and evaluate results
- `notebooks/` — exploratory analysis and visualizations
- `README.md` — this file


## Project Structure

- `data/raw/` — Raw ECG PDFs, organized by class (`abnormal`, `borderline`, `normal`, `otherwise_normal`, `unlabelled`)
- `data/converted/` — PNG images converted from PDFs, organized by class
- `models/` — Trained model files (e.g., `selected_model.pkl`)
- `scripts/` — CLI scripts for conversion, training, and inference
- `configs/` — Configuration files (e.g., `config.yaml`)
- `docs/` — Documentation on features and model
- `train_labels.csv` — CSV mapping image paths to class labels for training
- `requirements.txt` — Python dependencies
- `README.md` — Project overview and instructions

1. Open this folder in VS Code:

```bash
code ecg-classification-hil-inference
```


2. Create a Python virtual environment and install dependencies (including torch, torchvision, etc.):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you see errors about missing `torch` or `torchvision`, install them manually:

```bash
pip install torch torchvision
```

3. Data layout

- Place scanned ECG reports (PDF) in `data/raw/<label>/` where `<label>` is one of `abnormal`, `borderline`, `normal`, `otherwise_normal`, or `unlabelled` for test-only PDFs. Each class directory holds the PDF files (scanned reports).


## CLI Commands

### 1. Convert PDFs to PNGs

```bash
export PYTHONPATH=src
python scripts/convert.py --raw data/raw --out data/converted
```
Converted PNGs will be written to `data/converted/<class>/*.png`.

### 2. Train the Model

```bash
export PYTHONPATH=src
python scripts/train.py --config configs/config.yaml
```
This will train a Random Forest classifier using features from the PNGs and save the model to `models/selected_model.pkl`.

### 3. Run Inference on Test Data

```bash
export PYTHONPATH=src
python scripts/infer.py --model models/selected_model.pkl --converted_dir data/converted --test_dir unlabelled
```
This will output predictions for the unlabelled test set.

5. Train a model (example)

```bash
python scripts/train.py --config configs/config.yaml
```

This will:
- convert PDFs (best-effort),
- extract OCR fields and simple image features from each PNG,
- train a RandomForest classifier on images from `abnormal`, `borderline`, `normal`, `otherwise_normal`,
- evaluate feature importances, then retrain on the influential features and save a model under `models/`.

6. Run inference

```bash
python scripts/infer.py --model models/selected_model.pkl --converted_dir data/processed/pngs --test_dir unlabelled
```


## Features Used
See `docs/features.md` for a detailed description of all features, why they are used, and what they mean.

## Model Used
See `docs/model.md` for details on the Random Forest classifier, rationale, and performance metrics.

## Testing
- Run tests: `pytest -q` from the project root. Tests are designed to be fast and do not require Tesseract or poppler; OCR calls are stubbed/optional for unit tests.

## Notes
- The feature extraction pipeline combines image statistics, CNN features, and (optionally) OCR-extracted clinical fields.
- With a small dataset, models may overfit. For better generalization, consider cross-validation, data augmentation, or more advanced models.

Contact / Next steps
- If you want, I can convert `src/` into an installable package name (for example `ecg_classification`) and add `pyproject.toml` + editable install support.
