import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from sequence_dataset import OrderBookDataset


class TestSequenceDataset(unittest.TestCase):

    def setUp(self):

        self.X = np.arange(
            150 * 40,
            dtype=np.float32
        ).reshape(150, 40)

        self.y = np.zeros(
            (150, 5),
            dtype=np.int64
        )

        for h in range(5):
            self.y[:, h] = (np.arange(150) + h) % 3

    def test_dataset_length(self):

        dataset = OrderBookDataset(
            self.X, self.y, window=100
        )

        self.assertEqual(len(dataset), 51)

    def test_feature_shape(self):

        dataset = OrderBookDataset(
            self.X, self.y, window=100
        )

        features, label = dataset[0]

        self.assertEqual(features.shape, (100, 40))
        self.assertEqual(label.ndim, 0)

    def test_first_window(self):

        dataset = OrderBookDataset(
            self.X, self.y, window=100
        )

        features, label = dataset[0]

        np.testing.assert_array_equal(
            features.numpy(),
            self.X[:100]
        )

    def test_label_alignment(self):

        for h in range(5):

            dataset = OrderBookDataset(
                self.X,
                self.y,
                window=100,
                horizon=h
            )

            for i in range(len(dataset)):

                features, label = dataset[i]

                self.assertEqual(
                    label.item(),
                    self.y[i + 99, h]
                )

    def test_last_window(self):

        dataset = OrderBookDataset(
            self.X, self.y, window=100
        )

        features, label = dataset[50]

        np.testing.assert_array_equal(
            features.numpy(),
            self.X[50:150]
        )

    def test_data_types(self):

        dataset = OrderBookDataset(
            self.X, self.y
        )

        features, label = dataset[0]

        self.assertEqual(features.dtype, torch.float32)
        self.assertEqual(label.dtype, torch.long)

    def test_insufficient_data(self):

        with self.assertRaises(ValueError):

            OrderBookDataset(
                self.X[:50],
                self.y[:50],
                window=100
            )

    def test_mismatched_lengths(self):

        with self.assertRaises(ValueError):

            OrderBookDataset(
                self.X,
                self.y[:120]
            )

    def test_invalid_labels(self):

        invalid_y = self.y.copy()
        invalid_y[0, 0] = 5

        with self.assertRaises(ValueError):

            OrderBookDataset(
                self.X, invalid_y
            )


if __name__ == "__main__":
    unittest.main()