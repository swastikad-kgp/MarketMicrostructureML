import numpy as np
import joblib
import time

from pathlib import Path
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from data_loader import load_data

ROOT = Path(__file__).resolve().parents[1]

X_train, y_train = load_data(
    "Train_Dst_NoAuction_ZScore_CF_7.txt"
)

X_val, y_val = load_data(
    "Test_Dst_NoAuction_ZScore_CF_7.txt"
)

# Select the 10-event prediction horizon
y_train = y_train[:, 0]
y_val = y_val[:, 0]

models = {
    "dummy": DummyClassifier(
        strategy="most_frequent"
    ),

    "logistic": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "balanced_logistic": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )
}

for name, model in models.items():

    print("\n" + "=" * 50)
    print("Training:", name)

    start = time.perf_counter()

    model.fit(X_train, y_train)

    elapsed = time.perf_counter() - start

    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)

    f1 = f1_score(
        y_val, predictions,
        average="macro"
    )

    print("Training time:", round(elapsed, 3), "seconds")
    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(f1, 4))

    print("\nClassification report:")

    print(classification_report(
        y_val,
        predictions,
        labels=[0, 1, 2],
        target_names=["Up", "Stable", "Down"],
        zero_division=0
    ))

    print("Confusion matrix:")

    print(confusion_matrix(
        y_val, predictions,
        labels=[0, 1, 2]
    ))

    joblib.dump(
        model,
        ROOT / "models" / f"{name}.joblib"
    )

    print("Model saved.")