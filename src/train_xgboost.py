import numpy as np
import pandas as pd
import joblib
import time

from pathlib import Path
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from sklearn.utils.class_weight import compute_sample_weight

from data_loader import load_data

ROOT = Path(__file__).resolve().parents[1]

X_train, y_train = load_data(
    "Train_Dst_NoAuction_ZScore_CF_7.txt"
)

X_val, y_val = load_data(
    "Test_Dst_NoAuction_ZScore_CF_7.txt"
)

y_train = y_train[:, 0]
y_val = y_val[:, 0]

results = []

for balanced in [False, True]:

    name = "xgboost_balanced" if balanced else "xgboost"

    print("\n" + "=" * 50)
    print("Training:", name)

    weights = None

    if balanced:
        weights = compute_sample_weight(
            class_weight="balanced",
            y=y_train
        )

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        tree_method="hist",
        device="cuda",
        random_state=42
    )

    start = time.perf_counter()

    model.fit(
        X_train,
        y_train,
        sample_weight=weights
    )

    elapsed = time.perf_counter() - start

    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)

    f1 = f1_score(
        y_val, predictions,
        average="macro"
    )

    print("Training time:", round(elapsed, 3))
    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(f1, 4))

    report = classification_report(
        y_val,
        predictions,
        labels=[0, 1, 2],
        target_names=["Up", "Stable", "Down"],
        zero_division=0
    )

    matrix = confusion_matrix(
        y_val, predictions,
        labels=[0, 1, 2]
    )

    print(report)
    print("Confusion matrix:")
    print(matrix)

    model.save_model(
        ROOT / "models" / f"{name}.json"
    )

    with open(
        ROOT / "results" / f"{name}_report.txt",
        "w"
    ) as f:
        f.write(report)
        f.write("\nConfusion matrix:\n")
        f.write(str(matrix))

    results.append({
        "model": name,
        "accuracy": accuracy,
        "macro_f1": f1,
        "training_seconds": elapsed
    })

    print("Model and report saved.")

pd.DataFrame(results).to_csv(
    ROOT / "results" / "xgboost_results.csv",
    index=False
)

print("\nAll XGBoost experiments completed.")
