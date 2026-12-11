import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]

model = XGBClassifier()

model.load_model(
    ROOT / "models" / "xgboost_balanced.json"
)

feature_names = []

for level in range(1, 11):
    feature_names.extend([
        f"Ask Price L{level}",
        f"Ask Volume L{level}",
        f"Bid Price L{level}",
        f"Bid Volume L{level}"
    ])

importance = model.feature_importances_

assert len(importance) == len(feature_names)

df = pd.DataFrame({
    "feature": feature_names,
    "importance": importance
})

df = df.sort_values(
    "importance",
    ascending=False
)

df.to_csv(
    ROOT / "results" / "feature_importance.csv",
    index=False
)

print("\nTop 15 features:\n")
print(df.head(15).to_string(index=False))

top = df.head(15).sort_values("importance")

plt.figure(figsize=(10, 7))

plt.barh(
    top["feature"],
    top["importance"],
    color="steelblue"
)

plt.xlabel("Feature importance (gain)")
plt.ylabel("Order book feature")
plt.title("XGBoost: Top 15 Order Book Features")
plt.grid(axis="x", alpha=0.25)
plt.tight_layout()

plt.savefig(
    ROOT / "results" / "feature_importance.png",
    dpi=300
)

plt.close()

level_importance = importance.reshape(10, 4).sum(axis=1)

plt.figure(figsize=(10, 5))

plt.bar(
    np.arange(1, 11),
    level_importance,
    color="teal"
)

plt.xticks(range(1, 11))
plt.xlabel("Order book depth level")
plt.ylabel("Combined feature importance")
plt.title("Feature Importance Across Order Book Depth")
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()

plt.savefig(
    ROOT / "results" / "depth_importance.png",
    dpi=300
)

plt.close()

print("\nFeature importance analysis completed.")
print("Graphs and CSV saved in results folder.")