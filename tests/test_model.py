import pandas as pd
from ecg_classification.models.classifier import train_model, select_influential_features, retrain_with_selected


def test_train_and_select():
    # small synthetic dataset
    X = pd.DataFrame({
        "f1": [1, 2, 1, 2],
        "f2": [0, 0, 1, 1],
        "mean_intensity": [10, 20, 12, 22]
    })
    y = pd.Series(["abnormal", "abnormal", "normal", "normal"])
    pipeline, metrics = train_model(X, y, config={"n_estimators": 10, "random_state": 0})
    assert "accuracy" in metrics
    fi = metrics.get("feature_importances", {})
    sel = select_influential_features(fi, threshold=0.0)
    # retrain with selected should not error
    pipeline2, metrics2 = retrain_with_selected(X, y, sel, config={"n_estimators": 5, "random_state": 0})
    assert "accuracy" in metrics2
import numpy as np
from ecg_classification.models.classifier import SimpleClassifier, train_and_evaluate


def test_simple_classifier():
    # simple synthetic data: 2 classes linearly separable
    X = np.vstack([np.random.randn(20,4) + 2.0, np.random.randn(20,4) - 2.0])
    y = np.array([1]*20 + [0]*20)
    res = train_and_evaluate(X, y, test_size=0.25)
    assert 'model' in res and 'accuracy' in res
    assert res['accuracy'] >= 0.0
