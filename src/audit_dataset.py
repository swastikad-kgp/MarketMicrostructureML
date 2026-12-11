import numpy as np
import pandas as pd

from data_loader import load_data


def snapshot_hashes(X):

    return pd.util.hash_pandas_object(
        pd.DataFrame(X),
        index=False
    ).to_numpy()


def main():

    files = {
        "Train": "Train_Dst_NoAuction_ZScore_CF_7.txt",
        "Validation": "Test_Dst_NoAuction_ZScore_CF_7.txt",
        "Test": "Test_Dst_NoAuction_ZScore_CF_8.txt"
    }

    hashes = {}

    for name, filename in files.items():

        X, y = load_data(filename)

        h = snapshot_hashes(X)

        hashes[name] = h

        print("\nDataset:", name)
        print("Total snapshots:", len(h))
        print("Unique snapshot hashes:", len(np.unique(h)))
        print("Repeated hashes:", len(h) - len(np.unique(h)))

        del X, y

    pairs = [
        ("Train", "Validation"),
        ("Train", "Test"),
        ("Validation", "Test")
    ]

    print("\nCross-split overlap audit")

    for first, second in pairs:

        overlap = np.intersect1d(
            hashes[first],
            hashes[second]
        )

        print(
            first, "vs", second,
            "| Shared unique hashes:", len(overlap)
        )

    print("\nDataset audit completed.")


if __name__ == "__main__":
    main()