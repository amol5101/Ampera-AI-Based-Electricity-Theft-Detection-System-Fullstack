import argparse
import numpy as np

from src.config import resolve_dataset_path
from src.preprocess import clean_readings, load_training_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default=None)
    args = ap.parse_args()

    path = resolve_dataset_path(args.data)
    df, y, cols, dates, fmt = load_training_dataset(path)
    arr = clean_readings(df, cols).to_numpy(dtype=np.float32, copy=False)
    valid_dates = [d for d in dates if d is not None]

    print(f"\nFile: {path.name} | Rows: {len(df):,} | Daily cols: {len(cols):,}")
    print(f"Date format: {fmt} | Span: {min(valid_dates) if valid_dates else '?'} -> {max(valid_dates) if valid_dates else '?'}")
    print(f"FLAG=0: {(y == 0).sum():,} ({(y == 0).mean() * 100:.2f}%) | FLAG=1: {(y == 1).sum():,} ({(y == 1).mean() * 100:.2f}%)")
    print(f"Missing cells: {np.isnan(arr).sum():,} ({np.isnan(arr).mean() * 100:.2f}%) | Zero cells: {(arr == 0).sum():,} ({(arr == 0).mean() * 100:.2f}%)")
    valid = arr[~np.isnan(arr)]
    pcts = np.percentile(valid, [0, 50, 95, 99, 100])
    print("kWh Percentiles -> Min: {:.2f} | Median: {:.2f} | P95: {:.2f} | P99: {:.2f} | Max: {:.2f}".format(*pcts))


if __name__ == "__main__":
    main()
