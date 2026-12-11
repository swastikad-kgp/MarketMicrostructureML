from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import log_loss


ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    ROOT / "results" / "cnn_lstm_predictions.csv"
)

actual = df["actual"].to_numpy()
predictions = df["prediction"].to_numpy()
confidence = df["confidence"].to_numpy()

probabilities = df[
    ["prob_up", "prob_stable", "prob_down"]
].to_numpy()

assert np.isfinite(probabilities).all()
assert (probabilities >= 0).all()
assert (probabilities <= 1).all()

row_sums = probabilities.sum(axis=1)

print("Maximum probability sum error:",
      np.max(np.abs(row_sums - 1)))

assert np.allclose(row_sums, 1, atol=1e-6, rtol=0)

probabilities = probabilities / row_sums[:, None]

confidence = probabilities.max(axis=1)

assert np.array_equal(
    predictions,
    probabilities.argmax(axis=1)
)

correct = (actual == predictions).astype(float)

bins = np.linspace(0, 1, 11)

results = []
ece = 0.0

for i in range(len(bins) - 1):

    lower = bins[i]
    upper = bins[i + 1]

    if i == len(bins) - 2:
        mask = (
            (confidence >= lower)
            & (confidence <= upper)
        )
    else:
        mask = (
            (confidence >= lower)
            & (confidence < upper)
        )

    count = int(mask.sum())

    if count == 0:
        continue

    avg_confidence = confidence[mask].mean()
    avg_accuracy = correct[mask].mean()

    gap = abs(avg_confidence - avg_accuracy)

    ece += (count / len(actual)) * gap

    results.append({
        "lower_bound": lower,
        "upper_bound": upper,
        "samples": count,
        "mean_confidence": avg_confidence,
        "observed_accuracy": avg_accuracy,
        "calibration_gap": gap
    })


calibration = pd.DataFrame(results)

one_hot = np.eye(3)[actual]

brier_score = np.mean(
    np.sum(
        (probabilities - one_hot) ** 2,
        axis=1
    )
)

nll = log_loss(
    actual,
    probabilities,
    labels=[0, 1, 2]
)

print("\nCalibration results:")
print(calibration.to_string(index=False))

print("\nExpected Calibration Error:", round(ece, 6))
print("Multiclass Brier Score:", round(brier_score, 6))
print("Negative Log Likelihood:", round(nll, 6))

calibration.to_csv(
    ROOT / "results" / "calibration_bins.csv",
    index=False
)

pd.DataFrame([{
    "ece": ece,
    "brier_score": brier_score,
    "negative_log_likelihood": nll
}]).to_csv(
    ROOT / "results" / "calibration_metrics.csv",
    index=False
)


plt.figure(figsize=(7, 7))

plt.plot(
    [0, 1], [0, 1],
    linestyle="--",
    color="gray",
    label="Perfect calibration"
)

plt.plot(
    calibration["mean_confidence"],
    calibration["observed_accuracy"],
    marker="o",
    color="steelblue",
    label="CNN-LSTM"
)

plt.xlabel("Mean predicted confidence")
plt.ylabel("Observed accuracy")
plt.title("CNN-LSTM Reliability Diagram")
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    ROOT / "results" / "reliability_diagram.png",
    dpi=200
)

plt.close()


plt.figure(figsize=(10, 5))

plt.hist(
    confidence,
    bins=20,
    edgecolor="black",
    color="steelblue"
)

plt.xlabel("Prediction confidence")
plt.ylabel("Number of predictions")
plt.title("Distribution of CNN-LSTM Confidence")
plt.tight_layout()

plt.savefig(
    ROOT / "results" / "confidence_distribution.png",
    dpi=200
)

plt.close()

print("\nCalibration analysis completed.")
print("Metrics and graphs saved.")
