import tempfile
from pathlib import Path
from ecg_classification.features.extract import parse_report_text, extract_image_stats, extract_features
from PIL import Image


def test_parse_report_text_basic():
    txt = "Age: 45\nSex: Male\nHeart Rate: 72\nPR: 150\nQRS: 100\nQT: 360\nQTc: 420\nP Axis: 45\nQRS Axis: 30\nT Axis: 40\nRhythm: Sinus Rhythm\n"
    out = parse_report_text(txt)
    assert out["patient_age_years"] == 45
    assert out["patient_sex"] == "male"
    assert out["heart_rate_bpm"] == 72


def test_extract_image_stats(tmp_path: Path):
    # create a simple synthetic image
    im = Image.new("L", (100, 100), color=128)
    p = tmp_path / "img.png"
    im.save(p)
    stats = extract_image_stats(p)
    assert "mean_intensity" in stats
    assert stats["edge_count"] == 0


def test_extract_features_with_mock_text(tmp_path: Path):
    im = Image.new("L", (80, 40), color=200)
    p = tmp_path / "img2.png"
    im.save(p)
    ocr = "Age: 30\nHeart Rate: 80\nQRS: 90"
    feats = extract_features(p, ocr_text=ocr)
    assert feats["patient_age_years"] == 30
    assert feats["heart_rate_bpm"] == 80
    # CNN features should be present and float
    cnn_feats = [k for k in feats if k.startswith("cnn_")]
    assert len(cnn_feats) > 0
    assert all(isinstance(feats[k], float) for k in cnn_feats)
from PIL import Image
import numpy as np
from ecg_classification.features.extract import extract_numeric_fields, image_basic_features, extract_features_from_image_file


def test_extract_numeric_fields_basic():
    text = "Patient age: 65 years\nHeart rate: 72 bpm\nQRS duration: 100 ms"
    fields = extract_numeric_fields(text)
    assert fields['patient_age_years'] == 65.0
    assert fields['heart_rate_bpm'] == 72.0
    assert fields['qrs_duration_ms'] == 100.0


def test_image_basic_features(tmp_path):
    p = tmp_path / 'img.png'
    # create a simple gradient image
    arr = (np.linspace(0, 255, 10000).reshape((100,100))).astype('uint8')
    img = Image.fromarray(arr)
    img.save(p)
    feats = image_basic_features(img)
    assert 'img_mean' in feats and 'edge_density' in feats


def test_extract_features_from_image_file_monkeypatch(tmp_path, monkeypatch):
    # create a dummy image
    p = tmp_path / 'img.png'
    img = Image.new('L', (50,50), color=128)
    img.save(p)

    def fake_ocr(im):
        return "Heart rate: 80 bpm\nAge: 50 years"

    feats = extract_features_from_image_file(str(p), ocr_fn=fake_ocr)
    assert feats['heart_rate_bpm'] == 80.0
    assert 'img_mean' in feats
