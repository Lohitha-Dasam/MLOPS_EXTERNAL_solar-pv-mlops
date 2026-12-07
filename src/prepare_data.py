
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Project folders
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
FEATURE_DIR = Path("data/features")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
FEATURE_DIR.mkdir(parents=True, exist_ok=True)


# Create reusable features
def create_features(df):
    df = df.copy()

    # Feature 1: Irradiance remaining after cloud and shading effects
    df["effective_irradiance"] = (
        df["forecast_irradiance"]
        * (1 - df["cloud_cover"] / 100)
        * (1 - df["shading_fraction"] / 100)
    )

    # Feature 2: Module temperature difference from 25°C
    df["temperature_delta"] = df["module_temperature"] - 25

    # Feature 3: Irradiance relative to available capacity
    df["irradiance_capacity_ratio"] = (
        df["forecast_irradiance"] / df["available_capacity"]
    )

    return df


# Process each dataset independently
for version in ["v1", "v2"]:

    print(f"\nProcessing {version.upper()}...")

    input_file = RAW_DIR / f"solar_{version}.csv"
    df = pd.read_csv(input_file)

    # Split: 60% training, 40% temporary
    train_df, temp_df = train_test_split(
        df,
        test_size=0.40,
        random_state=21
    )

    # Split temporary data equally: 20% validation, 20% testing
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=21
    )

    # Create the same features for all three splits
    train_df = create_features(train_df)
    val_df = create_features(val_df)
    test_df = create_features(test_df)

    # Save processed datasets
    splits = {
        "train": train_df,
        "val": val_df,
        "test": test_df
    }

    for split_name, split_df in splits.items():

        processed_file = (
            PROCESSED_DIR / f"{version}_{split_name}.csv"
        )

        feature_file = (
            FEATURE_DIR / f"{version}_{split_name}_features.csv"
        )

        split_df.to_csv(processed_file, index=False)
        split_df.to_csv(feature_file, index=False)

        print(f"{split_name}: {split_df.shape}")

print("\nData splitting and feature engineering completed!")
