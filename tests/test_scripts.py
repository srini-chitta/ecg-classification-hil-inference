import tempfile
from pathlib import Path
import joblib
from sklearn.ensemble import RandomForestClassifier
import numpy as np
from ecg_classification.features.extract import extract_features


def test_infer_with_dummy_model(tmp_path: Path, monkeypatch):
    # create a dummy model and save
    X = np.array([[0, 1], [1, 0]])
    y = np.array([0, 1])
    clf = RandomForestClassifier(n_estimators=5, random_state=0)
    clf.fit(X, y)
    model_path = tmp_path / "m.pkl"
    joblib.dump(clf, model_path)

    # create a small converted_dir with one image
    converted = tmp_path / "converted"
    (converted / "unlabelled").mkdir(parents=True)
    img = converted / "unlabelled" / "i.png"
    # write a tiny png
    from PIL import Image

    Image.new("L", (10, 10), color=100).save(img)

    # monkeypatch dataset.load_image_paths to use our converted dir
    from ecg_classification import data

    def fake_load(cd, td, test_dir):
        return [], [img]

    monkeypatch.setattr(data.dataset, "load_image_paths", fake_load)

    # call infer logic directly
    from ecg_classification.data import dataset
    from ecg_classification.features.extract import extract_features
    import pandas as pd
    model = joblib.load(model_path)
    feats = extract_features(img, ocr_text="Heart Rate: 70")
    Xdf = pd.DataFrame([feats]).fillna(0)
    # predict should not raise
    model.predict(Xdf.iloc[:, :2].fillna(0))
import os
from ecg_classification.models.classifier import SimpleClassifier
import numpy as np

def test_infer_smoke(tmp_path, monkeypatch):
    # train and save a small model
    X = np.random.randn(20,4)
    y = np.array([0,1]*10)
    clf = SimpleClassifier()
    clf.fit(X, y)
    model_path = tmp_path / 'model.joblib'
    clf.save(str(model_path))

    # create a dummy image to infer
    from PIL import Image
    p = tmp_path / 'img.png'
    Image.new('L', (10,10), color=128).save(p)

    # monkeypatch extract_features_from_image_file to return 4 numeric features
    import ecg_classification.features.extract as feat_mod
    monkeypatch.setattr(feat_mod, 'extract_features_from_image_file', lambda path: {'a':1.0, 'b':2.0, 'c':3.0, 'd':4.0})

    # import the infer function and run
    from scripts.infer import infer
    df = infer(str(model_path), [str(p)])
    assert 'predicted' in df.columns
