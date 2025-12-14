"""Utility script to convert PDFs in data/raw to PNG files in processed folder."""
from pathlib import Path
import argparse
from ecg_classification.data import dataset


def main(raw: str = "data/raw", out: str = "data/processed/pngs", force: bool = False):
    raw_dir = Path(raw)
    out_dir = Path(out)
    dataset.prepare_images_from_raw(raw_dir, out_dir, force=force)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', default='data/raw')
    parser.add_argument('--out', default='data/processed/pngs')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    main(args.raw, args.out, args.force)
