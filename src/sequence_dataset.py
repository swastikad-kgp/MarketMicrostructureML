import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader
from data_loader import load_data


class OrderBookDataset(Dataset):

    def __init__(self, X, y, window=100, horizon=0):

        self.X = torch.as_tensor(
            np.ascontiguousarray(X),
            dtype=torch.float32
        )

        self.y = torch.as_tensor(
            y[:, horizon],
            dtype=torch.long
        )

        self.window = window

        if len(self.X) != len(self.y):
            raise ValueError("Feature and label lengths differ")

        if len(self.X) < window:
            raise ValueError("Not enough snapshots")

        if self.y.min() < 0 or self.y.max() > 2:
            raise ValueError("Expected labels between 0 and 2")

    def __len__(self):

        return len(self.X) - self.window + 1

    def __getitem__(self, idx):

        end = idx + self.window

        features = self.X[idx:end]
        label = self.y[end - 1]

        return features, label


if __name__ == "__main__":

    X, y = load_data(
        "Train_Dst_NoAuction_ZScore_CF_7.txt"
    )

    dataset = OrderBookDataset(
        X, y,
        window=100,
        horizon=0
    )

    features, label = dataset[0]

    print("\nTotal sequences:", len(dataset))
    print("Sequence shape:", features.shape)
    print("First label:", label.item())

    loader = DataLoader(
        dataset,
        batch_size=128,
        shuffle=True,
        num_workers=0
    )

    batch_X, batch_y = next(iter(loader))

    print("\nBatch feature shape:", batch_X.shape)
    print("Batch label shape:", batch_y.shape)

    assert batch_X.shape == (128, 100, 40)
    assert batch_y.shape == (128,)

    assert torch.equal(
        features[-1],
        dataset.X[99]
    )

    assert label == dataset.y[99]

    print("\nSequence dataset checks passed.")
    