"""Training script: orchestrates PDF->PNG conversion, feature extraction and model training."""
from pathlib import Path
import argparse
import logging
import pandas as pd

from ecg_classification.data import dataset
from ecg_classification.features.extract import extract_features
from ecg_classification.models.classifier import train_model, select_influential_features, retrain_with_selected, save_model, load_config


logging.basicConfig(level=logging.INFO)


def train_entry(config_path: str = "configs/config.yaml"):
    cfg = load_config(Path(config_path))
    raw_dir = Path(cfg["data"]["raw_dir"]) if "data" in cfg else Path("data/raw")
    converted_dir = Path(cfg["data"].get("converted_dir", "data/processed/pngs"))
    train_dirs = cfg["data"].get("train_dirs", ["abnormal", "borderline", "normal", "otherwise_normal"])
    test_dir = cfg["data"].get("test_dir", "unlabelled")

    # convert PDFs (best-effort)
    try:
        dataset.prepare_images_from_raw(raw_dir, converted_dir)
    except Exception as e:
        logging.warning(f"Conversion step had issues: {e}")

    train_samples, test_samples = dataset.load_image_paths(converted_dir, train_dirs, test_dir)
    if not train_samples:
        logging.error("No training samples found. Check data/raw and conversion step.")
        return

    # extract features for training
    rows = []
    labels = []
    for path, label in train_samples:
        feats = extract_features(path)
        rows.append(feats)
        labels.append(label)

    X = pd.DataFrame(rows).fillna(0)
    y = pd.Series(labels)

    model_cfg = cfg.get("defaults", {}).get("model", {})
    pipeline, metrics = train_model(X, y, config=model_cfg)
    logging.info(f"Training accuracy: {metrics['accuracy']:.3f}")

    # feature importance analysis
    fi = metrics.get("feature_importances", {})
    selected = select_influential_features(fi, threshold=float(model_cfg.get("importance_threshold", 0.01)))
    logging.info(f"Selected {len(selected)} influential features: {selected}")

    # retrain with selected features
    if selected:
        pipeline2, metrics2 = retrain_with_selected(X, y, selected, config=model_cfg)
        logging.info(f"Retrained accuracy with selected features: {metrics2['accuracy']:.3f}")
        save_model(pipeline2, Path("models/selected_model.pkl"))
    else:
        save_model(pipeline, Path("models/model.pkl"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()
    train_entry(args.config)
"""Training script: extract features, train a simple classifier, and save the model."""

import argparse
import yaml
import pandas as pd
import numpy as np
from ecg_classification.data.dataset import load_labels
from ecg_classification.features.extract import extract_features_from_image_file
from ecg_classification.models.classifier import SimpleClassifier
import os


def train(args):
    cfg = {}
    if args.config:
        with open(args.config) as fh:
            cfg = yaml.safe_load(fh)

    labels_df = load_labels(args.labels)
    rows = []
    y = []
    for _, r in labels_df.iterrows():
        feats = extract_features_from_image_file(r['path'])
        # take numeric values in sorted order for deterministic vector
        vec_keys = sorted(k for k, v in feats.items() if isinstance(v, (int, float)) and v is not None)
        vec = [feats[k] for k in vec_keys]
        rows.append(vec)
        y.append(r['label'])

    X = np.array(rows)
    y = np.array(y)

    clf = SimpleClassifier(config=cfg.get('model'))
    clf.fit(X, y)
    out = args.output or 'models/model.joblib'
    clf.save(out)
    print(f"Saved model to {out}")
    return clf


