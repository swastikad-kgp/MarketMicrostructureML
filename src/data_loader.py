from pathlib import Path
import os
import numpy as np

DATA_DIR = Path(
    os.environ.get(
        "LOB_DATA_DIR",
        str(Path.home() / "MLDatasets")
    )
).expanduser()


def load_data(filename):
    path = DATA_DIR / filename

    print("\nLoading:", filename)

    data = np.loadtxt(path, dtype=np.float32)

    print("Original shape:", data.shape)

    if data.shape[0] != 149:
        raise ValueError("Unexpected dataset structure")

    X = data[:40, :].T.copy()
    y = data[-5:, :].T.copy()

    if not np.isfinite(X).all():
        raise ValueError("Invalid feature values")

    if not np.isin(y, [1, 2, 3]).all():
        raise ValueError("Unexpected labels")

    y = y.astype(np.int64) - 1

    print("Features shape:", X.shape)
    print("Labels shape:", y.shape)

    for i, horizon in enumerate([10, 20, 30, 50, 100]):
        counts = np.bincount(y[:, i], minlength=3)

        print("Horizon:", horizon)
        print("Class distribution:", counts)

    return X, y


if __name__ == "__main__":
    files = [
        "Train_Dst_NoAuction_ZScore_CF_7.txt",
        "Test_Dst_NoAuction_ZScore_CF_7.txt",
        "Test_Dst_NoAuction_ZScore_CF_8.txt"
    ]

    for filename in files:
        X, y = load_data(filename) 