import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import joblib
import xgboost as xgb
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
from lstm_model import LSTMModel
from cnn_lstm_model import CNNLSTMModel


ROOT = Path(__file__).resolve().parents[1]

WINDOW = 100
HORIZON = 0
BATCH_SIZE = 128

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

results = []


def evaluate(name, actual, predictions, elapsed):

    accuracy = accuracy_score(actual, predictions)

    macro_f1 = f1_score(
        actual, predictions,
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
        actual, predictions, labels=[0, 1, 2]
    )

    print("\nModel:", name)
    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Inference seconds:", round(elapsed, 4))
    print(report)
    print(matrix)

    results.append({
        "model": name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "inference_seconds": elapsed,
        "samples": len(actual)
    })

    with open(
        ROOT / "results" / f"test_{name}_report.txt",
        "w"
    ) as f:
        f.write(report)
        f.write("\nConfusion matrix:\n")
        f.write(str(matrix))


def evaluate_classical(X, actual):

    files = {
        "dummy": "dummy.joblib",
        "logistic": "logistic.joblib",
        "balanced_logistic": "balanced_logistic.joblib"
    }

    for name, filename in files.items():

        model = joblib.load(
            ROOT / "models" / filename
        )

        start = time.perf_counter()
        predictions = model.predict(X)
        elapsed = time.perf_counter() - start

        evaluate(name, actual, predictions, elapsed)


def evaluate_xgboost(X, actual):

    for name in ["xgboost", "xgboost_balanced"]:

        model = xgb.XGBClassifier()
        model.load_model(
            str(ROOT / "models" / f"{name}.json")
        )

        model.set_params(device="cpu")

        start = time.perf_counter()
        predictions = model.predict(X)
        elapsed = time.perf_counter() - start

        evaluate(name, actual, predictions, elapsed)


def evaluate_neural(name, model, loader):

    model = model.to(device)

    model.load_state_dict(
        torch.load(
            ROOT / "models" / f"{name}_best.pt",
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

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(device)

            output = model(X_batch)

            predicted = output.argmax(dim=1)

            predictions.extend(
                predicted.cpu().numpy()
            )

            actual.extend(y_batch.numpy())

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    evaluate(
        name,
        np.array(actual),
        np.array(predictions),
        elapsed
    )


def main():

    print("Evaluation device:", device)

    X, y = load_data(
        "Test_Dst_NoAuction_ZScore_CF_8.txt"
    )

    dataset = OrderBookDataset(
        X, y,
        window=WINDOW,
        horizon=HORIZON
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    X_aligned = X[WINDOW - 1:]
    y_aligned = y[WINDOW - 1:, HORIZON]

    assert len(X_aligned) == len(dataset)
    assert len(y_aligned) == len(dataset)

    print("Evaluation samples:", len(dataset))

    evaluate_classical(X_aligned, y_aligned)

    evaluate_xgboost(X_aligned, y_aligned)

    evaluate_neural(
        "lstm",
        LSTMModel(),
        loader
    )

    evaluate_neural(
        "cnn_lstm",
        CNNLSTMModel(),
        loader
    )

    df = pd.DataFrame(results)

    df = df.sort_values(
        "macro_f1", ascending=False
    )

    df.to_csv(
        ROOT / "results" / "test_model_comparison.csv",
        index=False
    )

    print("\nFinal model comparison:")
    print(df.to_string(index=False))

    ax = df.set_index("model")[
        ["accuracy", "macro_f1"]
    ].plot(
        kind="bar",
        figsize=(12, 6),
        color=["steelblue", "darkorange"]
    )

    ax.set_ylabel("Score")
    ax.set_xlabel("Model")
    ax.set_title("Out-of-Sample Model Comparison")
    ax.set_ylim(0, 1)

    plt.xticks(rotation=25)
    plt.tight_layout()

    plt.savefig(
        ROOT / "results" / "test_model_comparison.png",
        dpi=200
    )

    plt.close()

    print("\nEvaluation completed.")
    print("Reports and comparison graph saved.")


if __name__ == "__main__":
    main()