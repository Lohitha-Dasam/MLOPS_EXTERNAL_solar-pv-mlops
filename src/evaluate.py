
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

FEATURES = [
    "forecast_irradiance",
    "cloud_cover",
    "module_temperature",
    "soiling_index",
    "inverter_efficiency",
    "available_capacity",
    "shading_fraction",
    "rain_expected",
    "effective_irradiance",
    "temperature_delta",
    "irradiance_capacity_ratio"
]

TARGET = "solar_output_kw"

os.makedirs("reports", exist_ok=True)

results = []
pooled_actual = []
pooled_best = []
pooled_baseline = []

for version in ["v1", "v2"]:

    print(f"\n========== {version.upper()} TEST EVALUATION ==========")

    # Load training data and locked test data
    train_df = pd.read_csv(f"data/processed/{version}_train.csv")
    test_df = pd.read_csv(f"data/processed/{version}_test.csv")

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    # Load selected best model
    best_model = joblib.load(f"models/best_model_{version}.joblib")
    best_predictions = best_model.predict(X_test)

    # Train Ridge baseline using training data only
    baseline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge())
    ])

    baseline.fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_test)

    # Calculate metrics
    for model_name, predictions in [
        ("Ridge_Baseline", baseline_predictions),
        ("Best_Model", best_predictions)
    ]:

        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)

        print(f"\n{model_name}")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE : {mae:.4f}")
        print(f"R2  : {r2:.4f}")

        results.append({
            "dataset_version": version,
            "model": model_name,
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2
        })

    pooled_actual.extend(y_test.tolist())
    pooled_best.extend(best_predictions.tolist())
    pooled_baseline.extend(baseline_predictions.tolist())

# Pooled evaluation across V1 and V2
print("\n========== POOLED TEST EVALUATION ==========")

for model_name, predictions in [
    ("Ridge_Baseline", pooled_baseline),
    ("Best_Model", pooled_best)
]:

    rmse = np.sqrt(mean_squared_error(pooled_actual, predictions))
    mae = mean_absolute_error(pooled_actual, predictions)
    r2 = r2_score(pooled_actual, predictions)

    print(f"\n{model_name}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE : {mae:.4f}")
    print(f"R2  : {r2:.4f}")

    results.append({
        "dataset_version": "pooled",
        "model": model_name,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2
    })

# Save final results
results_df = pd.DataFrame(results)
results_df.to_csv("reports/test_evaluation.csv", index=False)

print("\n========== TEST EVALUATION COMPLETED ==========")
print(results_df.to_string(index=False))
print("\nSaved: reports/test_evaluation.csv")
