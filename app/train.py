"""Train a fraud classifier from data/transactions.csv and save to models/."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = "data/transactions.csv"
MODEL_PATH = "models/model.pkl"

FEATURE_COLUMNS = [
    "amount",
    "hour",
    "distance_from_home",
    "repeat_retailer",
    "used_chip",
    "online_order",
]


def main() -> None:
    df = pd.read_csv(PROJECT_ROOT / DATA_PATH)
    missing = set(FEATURE_COLUMNS + ["fraud"]) - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")

    x = df[FEATURE_COLUMNS].values
    y = df["fraud"].astype(int).values

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(max_iter=500, class_weight="balanced", random_state=42),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)

    acc = float(pipeline.score(x_test, y_test))
    print(f"Hold-out accuracy: {acc:.4f}")

    out = PROJECT_ROOT / MODEL_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "scaler": pipeline.named_steps["scaler"],
        "classifier": pipeline.named_steps["classifier"],
        "threshold": 0.5,
        "feature_columns": FEATURE_COLUMNS,
    }
    joblib.dump(bundle, out)
    print(f"Saved model to {out}")


if __name__ == "__main__":
    main()
