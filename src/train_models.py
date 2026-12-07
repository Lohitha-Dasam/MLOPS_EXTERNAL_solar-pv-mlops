
import os
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

import pandas as pd
import numpy as np
import joblib
import mlflow

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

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

mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("Solar_PV_Power_Prediction")

all_results = []

for version in ["v1", "v2"]:

    print(f"\n========== {version.upper()} MODEL TRAINING ==========")

    train_df = pd.read_csv(f"data/processed/{version}_train.csv")
    val_df = pd.read_csv(f"data/processed/{version}_val.csv")

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]
    X_val = val_df[FEATURES]
    y_val = val_df[TARGET]

    models = {
        "Ridge": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge())
        ]),

        "RandomForest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(random_state=42, n_jobs=-1))
        ]),

        "GradientBoosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", GradientBoostingRegressor(random_state=42))
        ])
    }

    best_rmse = float("inf")
    best_model = None
    best_name = None

    for model_name, pipeline in models.items():

        print(f"\nTraining {model_name}...")

        if model_name == "RandomForest":
            param_grid = {
                "model__n_estimators": [50, 100],
                "model__max_depth": [None]
            }

            search = GridSearchCV(
                pipeline,
                param_grid,
                cv=2,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1
            )

            search.fit(X_train, y_train)
            fitted_model = search.best_estimator_
            best_params = search.best_params_

        else:
            fitted_model = pipeline
            fitted_model.fit(X_train, y_train)
            best_params = {}

        predictions = fitted_model.predict(X_val)

        rmse = np.sqrt(mean_squared_error(y_val, predictions))
        mae = mean_absolute_error(y_val, predictions)
        r2 = r2_score(y_val, predictions)

        print(f"RMSE: {rmse:.4f}")
        print(f"MAE : {mae:.4f}")
        print(f"R2  : {r2:.4f}")

        with mlflow.start_run(run_name=f"{version}_{model_name}"):
            mlflow.log_param("dataset_version", version)
            mlflow.log_param("model_name", model_name)
            mlflow.log_param("feature_count", len(FEATURES))

            for key, value in best_params.items():
                mlflow.log_param(key, value)

            mlflow.log_metric("validation_rmse", rmse)
            mlflow.log_metric("validation_mae", mae)
            mlflow.log_metric("validation_r2", r2)

            # Record model type and metrics in MLflow.
            # Joblib files are saved separately below.

        all_results.append({
            "dataset_version": version,
            "model": model_name,
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2
        })

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = fitted_model
            best_name = model_name

    model_path = f"models/best_model_{version}.joblib"
    joblib.dump(best_model, model_path)

    print(f"\nBest model for {version.upper()}: {best_name}")
    print(f"Best validation RMSE: {best_rmse:.4f}")
    print(f"Saved: {model_path}")

results_df = pd.DataFrame(all_results)
results_df.to_csv("reports/model_comparison.csv", index=False)

print("\n========== ALL TRAINING COMPLETED ==========")
print(results_df.to_string(index=False))
print("\nModels, comparison report and MLflow metrics saved successfully!")
