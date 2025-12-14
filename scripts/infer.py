"""Lightweight inference script to run feature extraction on test images and print predictions.

This script expects a trained model at `models/selected_model.pkl` or `models/model.pkl`.
"""
from pathlib import Path
import argparse
import joblib
import pandas as pd
from ecg_classification.features.extract import extract_features
from ecg_classification.data import dataset


def infer(model_path: str, converted_dir: str = "data/processed/pngs", test_dir: str = "unlabelled"):
    mp = Path(model_path)
    if not mp.exists():
        raise FileNotFoundError(f"Model not found: {mp}")
    model = joblib.load(str(mp))
    train_dirs = []
    train_samples, test_samples = dataset.load_image_paths(Path(converted_dir), train_dirs, test_dir)
    rows = []
    paths = []
    for p in test_samples:
        rows.append(extract_features(p))
        paths.append(p)
    X = pd.DataFrame(rows).fillna(0)
    preds = model.predict(X)
    for p, pred in zip(paths, preds):
        print(p, pred)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='models/selected_model.pkl')
    parser.add_argument('--converted_dir', default='data/processed/pngs')
    parser.add_argument('--test_dir', default='unlabelled')
    args = parser.parse_args()
    infer(args.model, args.converted_dir, args.test_dir)
"""Inference script: load a saved model and run feature extraction on images in a folder or from a CSV."""
import argparse
import json
from pathlib import Path
from ecg_classification.features.extract import extract_features_from_image_file
from ecg_classification.models.classifier import SimpleClassifier
import pandas as pd


def infer(model_path: str, image_paths: list, output: str = None):
    clf = SimpleClassifier()
    clf.load(model_path)
    rows = []
    for p in image_paths:
        feats = extract_features_from_image_file(p)
        # convert to vector; numeric-only features
        keys = sorted(k for k, v in feats.items() if isinstance(v, (int, float)) and v is not None)
        vec = [feats[k] for k in keys]
        pred = clf.predict([vec])[0]
        row = {'path': p, 'predicted': str(pred)}
        row.update(feats)
        rows.append(row)
    df = pd.DataFrame(rows)
    if output:
        df.to_csv(output, index=False)
    else:
        print(df.to_string())
    return df


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='Path to saved model joblib')
    parser.add_argument('--images', nargs='+', required=True, help='Paths to images to run inference on')
    parser.add_argument('--output', help='CSV output file (optional)')
    args = parser.parse_args()
    infer(args.model, args.images, args.output)
