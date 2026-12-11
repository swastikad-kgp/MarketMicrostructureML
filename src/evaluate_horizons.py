from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from data_loader import load_data
from sequence_dataset import OrderBookDataset
from cnn_lstm_model import CNNLSTMModel


ROOT = Path(__file__).resolve().parents[1]

WINDOW = 100
BATCH_SIZE = 256
HORIZONS = [10, 20, 30, 50, 100]

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def main():

    print("Evaluation device:", device)

    X, y = load_data(
        "Test_Dst_NoAuction_ZScore_CF_8.txt"
    )

    results = []

    for index, horizon in enumerate(HORIZONS):

        print("\n" + "=" * 50)
        print("Evaluating horizon:", horizon)

        prefix = (
            "cnn_lstm" if index == 0
            else f"cnn_lstm_h{horizon}"
        )

        dataset = OrderBookDataset(
            X, y,
            window=WINDOW,
            horizon=index
        )

        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0
        )

        model = CNNLSTMModel().to(device)

        model.load_state_dict(
            torch.load(
                ROOT / "models" / f"{prefix}_best.pt",
                map_location=device,
                weights_only=True
            )
        )

        model.eval()

        predictions = []
        actual = []

        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()

        with torch.inference_mode():

            for features, labels in loader:

                features = features.to(device)

                output = model(features)

                predicted = output.argmax(dim=1)

                predictions.extend(
                    predicted.cpu().tolist()
                )

                actual.extend(labels.tolist())

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        accuracy = accuracy_score(
            actual, predictions
        )

        macro_f1 = f1_score(
            actual,
            predictions,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0
        )

        report = classification_report(
            actual,
            predictions,
            labels=[0, 1, 2],
            target_names=["Up", "Stable", "Down"],
            zero_division=0
        )

        matrix = confusion_matrix(
            actual,
            predictions,
            labels=[0, 1, 2]
        )

        majority = np.bincount(
            actual, minlength=3
        ).argmax()

        baseline = np.full(
            len(actual), majority
        )

        results.append({
            "horizon": horizon,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "majority_accuracy": accuracy_score(
                actual, baseline
            ),
            "majority_macro_f1": f1_score(
                actual,
                baseline,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0
            ),
            "inference_seconds": elapsed,
            "samples": len(actual)
        })

        print("Accuracy:", round(accuracy, 4))
        print("Macro F1:", round(macro_f1, 4))
        print("Inference time:", round(elapsed, 4))
        print(report)

        with open(
            ROOT / "results" /
            f"test_horizon_{horizon}_report.txt",
            "w"
        ) as f:

            f.write(report)
            f.write("\nConfusion matrix:\n")
            f.write(str(matrix))

    df = pd.DataFrame(results)

    df.to_csv(
        ROOT / "results" / "horizon_comparison.csv",
        index=False
    )

    print("\nFinal horizon comparison:")
    print(df.to_string(index=False))

    plt.figure(figsize=(10, 6))

    plt.plot(
        df["horizon"],
        df["accuracy"],
        marker="o",
        label="CNN-LSTM Accuracy"
    )

    plt.plot(
        df["horizon"],
        df["macro_f1"],
        marker="s",
        label="CNN-LSTM Macro F1"
    )

    plt.plot(
        df["horizon"],
        df["majority_accuracy"],
        linestyle="--",
        label="Majority-class Accuracy"
    )

    plt.plot(
        df["horizon"],
        df["majority_macro_f1"],
        linestyle="--",
        label="Majority-class Macro F1"
    )

    plt.xlabel("Prediction Horizon (Events)")
    plt.ylabel("Score")
    plt.title("CNN-LSTM Multi-Horizon Performance")

    plt.xticks(HORIZONS)
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        ROOT / "results" / "horizon_comparison.png",
        dpi=300
    )

    plt.close()

    print("\nMulti-horizon evaluation completed.")
    print("Reports, CSV and graph saved.")


if __name__ == "__main__":
    main()