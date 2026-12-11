from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

from data_loader import load_data
from sequence_dataset import OrderBookDataset
from cnn_lstm_model import CNNLSTMModel


ROOT = Path(__file__).resolve().parents[1]

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

X, y = load_data(
    "Test_Dst_NoAuction_ZScore_CF_8.txt"
)

dataset = OrderBookDataset(
    X, y,
    window=100,
    horizon=0
)

loader = DataLoader(
    dataset,
    batch_size=128,
    shuffle=False,
    num_workers=0
)

model = CNNLSTMModel().to(device)

model.load_state_dict(
    torch.load(
        ROOT / "models" / "cnn_lstm_best.pt",
        map_location=device,
        weights_only=True
    )
)

model.eval()

probabilities = []
actual = []

with torch.inference_mode():

    for X_batch, y_batch in loader:

        X_batch = X_batch.to(device)

        output = model(X_batch)

        probs = torch.softmax(output, dim=1)

        probabilities.append(
            probs.cpu().numpy()
        )

        actual.extend(y_batch.numpy())


probabilities = np.concatenate(probabilities)
actual = np.array(actual)

predictions = probabilities.argmax(axis=1)
confidence = probabilities.max(axis=1)

thresholds = [
    0.0, 0.4, 0.5, 0.6,
    0.7, 0.8, 0.9, 0.95
]

results = []

for threshold in thresholds:

    mask = confidence >= threshold

    count = int(mask.sum())

    if count == 0:
        continue

    accuracy = accuracy_score(
        actual[mask],
        predictions[mask]
    )

    macro_f1 = f1_score(
        actual[mask],
        predictions[mask],
        labels=[0, 1, 2],
        average="macro",
        zero_division=0
    )

    coverage = count / len(actual)

    results.append({
        "threshold": threshold,
        "samples": count,
        "coverage": coverage,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "predicted_up": int(
            (predictions[mask] == 0).sum()
        ),
        "predicted_stable": int(
            (predictions[mask] == 1).sum()
        ),
        "predicted_down": int(
            (predictions[mask] == 2).sum()
        )
    })


df = pd.DataFrame(results)

print("\nConfidence analysis:")
print(df.to_string(index=False))

df.to_csv(
    ROOT / "results" / "confidence_analysis.csv",
    index=False
)

pd.DataFrame({
    "observation_index": np.arange(99, len(X)),
    "actual": actual,
    "prediction": predictions,
    "confidence": confidence,
    "prob_up": probabilities[:, 0],
    "prob_stable": probabilities[:, 1],
    "prob_down": probabilities[:, 2]
}).to_csv(
    ROOT / "results" / "cnn_lstm_predictions.csv",
    index=False
)

plt.figure(figsize=(10, 6))

plt.plot(
    df["threshold"],
    df["accuracy"],
    marker="o",
    label="Accuracy"
)

plt.plot(
    df["threshold"],
    df["macro_f1"],
    marker="s",
    label="Macro F1"
)

plt.plot(
    df["threshold"],
    df["coverage"],
    marker="^",
    label="Coverage"
)

plt.xlabel("Confidence threshold")
plt.ylabel("Score")
plt.title("CNN-LSTM Confidence vs Performance")
plt.ylim(0, 1.05)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    ROOT / "results" / "confidence_analysis.png",
    dpi=200
)

plt.close()

print("\nConfidence analysis completed.")
print("Predictions, CSV and graph saved.")