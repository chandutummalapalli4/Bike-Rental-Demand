"""
train.py
--------
Training pipeline for the BoomBikes Demand Prediction project.

Steps:
1. Load and clean the dataset
2. Engineer features (one-hot encode categorical columns)
3. Train and compare three regression models
4. Pick the best model based on R2 score on the test set
5. Save the trained model + feature column list + metrics to disk

Run with: python train.py
"""

import json
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

DATA_PATH = "data/BoomBikes.csv"
MODEL_PATH = "models/bike_model.pkl"
FEATURES_PATH = "models/features.pkl"
METRICS_PATH = "models/metrics.json"

CATEGORICAL_COLUMNS = ["season", "mnth", "weekday", "weathersit"]
DROP_COLUMNS = ["instant", "dteday", "casual", "registered"]
TARGET_COLUMN = "cnt"

LABEL_MAPS = {
    "season": {1: "Spring", 2: "Summer", 3: "Fall", 4: "Winter"},
    "weathersit": {
        1: "Clear / Partly Cloudy",
        2: "Mist / Cloudy",
        3: "Light Rain / Snow",
        4: "Heavy Rain / Snow",
    },
    "weekday": {0: "Sunday", 1: "Monday", 2: "Tuesday", 3: "Wednesday",
                4: "Thursday", 5: "Friday", 6: "Saturday"},
    "yr": {0: "2018", 1: "2019"},
}


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["dteday"] = pd.to_datetime(df["dteday"], format="%d-%m-%Y")
    return df


def build_features(df: pd.DataFrame):
    """Drop unused columns, one-hot encode categoricals, split X/y."""
    model_df = df.drop(columns=DROP_COLUMNS)
    model_df = pd.get_dummies(model_df, columns=CATEGORICAL_COLUMNS, drop_first=True)

    X = model_df.drop(columns=[TARGET_COLUMN])
    y = model_df[TARGET_COLUMN]
    return X, y


def evaluate(model, X_test, y_test) -> dict:
    preds = model.predict(X_test)
    return {
        "r2": round(r2_score(y_test, preds), 4),
        "mae": round(mean_absolute_error(y_test, preds), 2),
        "rmse": round(mean_squared_error(y_test, preds) ** 0.5, 2),
    }


def main():
    print("Loading data...")
    df = load_data(DATA_PATH)
    print(f"  -> {df.shape[0]} rows, {df.shape[1]} columns")

    print("Building features (one-hot encoding categoricals)...")
    X, y = build_features(df)
    print(f"  -> {X.shape[1]} features after encoding")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=12, random_state=42
        ),
    }

    print("\nTraining and comparing models:")
    print(f"{'Model':<20}{'R2':>10}{'MAE':>12}{'RMSE':>12}")
    print("-" * 54)

    results = {}
    fitted = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        metrics = evaluate(model, X_test, y_test)
        results[name] = metrics
        fitted[name] = model
        print(f"{name:<20}{metrics['r2']:>10}{metrics['mae']:>12}{metrics['rmse']:>12}")

    best_name = max(results, key=lambda n: results[n]["r2"])
    best_model = fitted[best_name]
    print(f"\nBest model: {best_name} (R2 = {results[best_name]['r2']})")

    # Feature importance (only meaningful for tree-based models)
    feature_importance = {}
    if hasattr(best_model, "feature_importances_"):
        feature_importance = dict(
            sorted(
                zip(X.columns, best_model.feature_importances_.round(4).tolist()),
                key=lambda x: x[1],
                reverse=True,
            )
        )

    print("\nSaving artifacts to models/ ...")
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(list(X.columns), FEATURES_PATH)

    metrics_out = {
        "best_model": best_name,
        "comparison": results,
        "feature_importance": feature_importance,
        "n_rows": int(df.shape[0]),
        "n_features": int(X.shape[1]),
        "test_size": 0.2,
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics_out, f, indent=2)

    print("Done. Model, features, and metrics saved.")


if __name__ == "__main__":
    main()
