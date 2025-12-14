from pathlib import Path
from ecg_classification.data import dataset
import shutil


def test_load_image_paths(tmp_path: Path):
    # create fake converted_dir structure
    converted = tmp_path / "converted"
    (converted / "abnormal").mkdir(parents=True)
    (converted / "unlabelled").mkdir(parents=True)
    # create dummy png files
    p1 = converted / "abnormal" / "a1.png"
    p1.write_bytes(b"\x89PNG\r\n")
    p2 = converted / "unlabelled" / "t1.png"
    p2.write_bytes(b"\x89PNG\r\n")
    train, test = dataset.load_image_paths(converted, ["abnormal"], "unlabelled")
    assert len(train) == 1
    assert len(test) == 1
import pandas as pd
from ecg_classification.data.dataset import load_labels

def test_load_labels(tmp_path):
    csv = tmp_path / "labels.csv"
    # create sample image filenames
    df = pd.DataFrame({'filename': ['img1.png', 'img2.png'], 'label': ['normal', 'abnormal']})
    df.to_csv(csv, index=False)
    out = load_labels(str(csv))
    assert 'path' in out.columns
    assert len(out) == 2
