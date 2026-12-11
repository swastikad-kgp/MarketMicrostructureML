import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import argparse

from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

from data_loader import load_data
from sequence_dataset import OrderBookDataset
from cnn_lstm_model import CNNLSTMModel

ROOT = Path(__file__).resolve().parents[1]

SEED = 42
WINDOW = 100
parser = argparse.ArgumentParser()

parser.add_argument(
    "--horizon",
    type=int,
    choices=[0, 1, 2, 3, 4],
    default=0
)

args = parser.parse_args()

HORIZON = args.horizon
HORIZON_EVENTS = [10, 20, 30, 50, 100][HORIZON]

PREFIX = "cnn_lstm" if HORIZON == 0 else f"cnn_lstm_h{HORIZON_EVENTS}"
BATCH_SIZE = 128
EPOCHS = 5
LR = 0.001

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", device)

X_train, y_train = load_data(
    "Train_Dst_NoAuction_ZScore_CF_7.txt"
)

X_val, y_val = load_data(
    "Test_Dst_NoAuction_ZScore_CF_7.txt"
)

# Conservative exclusion near the training file's end
X_train = X_train[:-100]
y_train = y_train[:-100]

train_dataset = OrderBookDataset(
    X_train, y_train, WINDOW, HORIZON
)

val_dataset = OrderBookDataset(
    X_val, y_val, WINDOW, HORIZON
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

model = CNNLSTMModel().to(device)

counts = np.bincount(
    y_train[WINDOW-1:, HORIZON],
    minlength=3
)

weights = counts.sum() / (3 * counts)

weights = torch.tensor(
    weights,
    dtype=torch.float32,
    device=device
)

criterion = nn.CrossEntropyLoss(weight=weights)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR
)

print("\nClass weights:", weights)
print("Training sequences:", len(train_dataset))
print("Validation sequences:", len(val_dataset))

history = []
best_f1 = -1

for epoch in range(EPOCHS):

    start = time.perf_counter()

    model.train()
    train_loss = 0

    for i, (X, y) in enumerate(train_loader):

        X = X.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        output = model(X)
        loss = criterion(output, y)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0
        )

        optimizer.step()

        train_loss += loss.item()

        if (i+1) % 200 == 0:
            print(
                f"Epoch {epoch+1} | "
                f"Batch {i+1}/{len(train_loader)} | "
                f"Loss: {loss.item():.4f}"
            )

    train_loss /= len(train_loader)

    model.eval()

    val_loss = 0
    predictions = []
    actual = []

    with torch.no_grad():

        for X, y in val_loader:

            X = X.to(device)
            y = y.to(device)

            output = model(X)
            loss = criterion(output, y)

            val_loss += loss.item()

            pred = output.argmax(dim=1)

            predictions.extend(pred.cpu().tolist())
            actual.extend(y.cpu().tolist())

    val_loss /= len(val_loader)

    accuracy = accuracy_score(actual, predictions)

    macro_f1 = f1_score(
        actual, predictions,
        average="macro",
        labels=[0, 1, 2],
        zero_division=0
    )

    elapsed = time.perf_counter() - start

    history.append({
        "epoch": epoch+1,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "seconds": elapsed
    })

    print("\nEpoch:", epoch+1)
    print("Training loss:", round(train_loss, 4))
    print("Validation loss:", round(val_loss, 4))
    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Time:", round(elapsed, 2), "seconds")

    if macro_f1 > best_f1:

        best_f1 = macro_f1

        torch.save(
            model.state_dict(),
            ROOT / "models" / f"{PREFIX}_best.pt"
        )

        report = classification_report(
            actual, predictions,
            labels=[0, 1, 2],
            target_names=["Up", "Stable", "Down"],
            zero_division=0
        )

        matrix = confusion_matrix(
            actual, predictions,
            labels=[0, 1, 2]
        )

        with open(
            ROOT / "results" / f"{PREFIX}_report.txt", "w"
        ) as f:

            f.write(f"Best epoch: {epoch+1}\n")
            f.write(f"Accuracy: {accuracy:.6f}\n")
            f.write(f"Macro F1: {macro_f1:.6f}\n\n")
            f.write(report)
            f.write("\nConfusion matrix:\n")
            f.write(str(matrix))

        print("Best model saved.")

    pd.DataFrame(history).to_csv(
        ROOT / "results" / f"{PREFIX}_history.csv",
        index=False
    )

    print("-" * 50)

df = pd.DataFrame(history)

plt.figure(figsize=(8, 5))

plt.plot(
    df["epoch"], df["train_loss"],
    marker="o", label="Training loss"
)

plt.plot(
    df["epoch"], df["val_loss"],
    marker="o", label="Validation loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("CNN-LSTM Training and Validation Loss")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    ROOT / "results" / f"{PREFIX}_loss.png",
    dpi=300
)

plt.close()

plt.figure(figsize=(8, 5))

plt.plot(
    df["epoch"], df["macro_f1"],
    marker="o", label="Macro F1"
)

plt.plot(
    df["epoch"], df["accuracy"],
    marker="o", label="Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Score")
plt.title("CNN-LSTM Validation Performance")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    ROOT / "results" / f"{PREFIX}_performance.png",
    dpi=300
)

plt.close()

print("\nTraining completed.")
print("Best validation Macro F1:", best_f1)

