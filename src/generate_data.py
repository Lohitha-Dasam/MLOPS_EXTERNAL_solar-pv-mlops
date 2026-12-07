
import numpy as np
import pandas as pd
from pathlib import Path


def generate_dataset(n, seed, version):

    rng = np.random.default_rng(seed)

    # Normalized inputs
    if version == "V1":
        a = rng.uniform(0, 1, n)
        b = rng.uniform(0, 1, n)
        c = rng.uniform(0, 1, n)
        g = rng.uniform(0, 1, n)
    else:
        a = rng.uniform(0, 0.75, n)
        b = rng.uniform(0.25, 1, n)
        c = rng.uniform(0, 0.75, n)
        g = rng.uniform(0.25, 1, n)

    d = rng.uniform(0, 1, n)
    e = rng.uniform(0, 1, n)
    f = rng.uniform(0, 1, n)
    h = rng.binomial(1, 0.5, n)

    # Physical values
    irradiance = np.rint(100 + 1000*a).astype(int)
    cloud = np.rint(100*b).astype(int)
    temperature = np.round(20 + 55*c, 2)
    soiling = np.round(25*d, 2)
    efficiency = np.round(85 + 14*e, 2)
    capacity = np.rint(100 + 400*f).astype(int)
    shading = np.round(35*g, 2)

    # Recalculate normalized inputs
    a = (irradiance - 100) / 1000
    b = cloud / 100
    c = (temperature - 20) / 55
    d = soiling / 25
    e = (efficiency - 85) / 14
    f = (capacity - 100) / 400
    g = shading / 35

    # Mean solar output
    mean = (
        (100 + 400*f)
        * (0.1 + 0.9*a)
        * (1 - 0.4*b)
        * (1 - 0.2*c)
        * (1 - 0.25*d)
        * (0.85 + 0.14*e)
        * (1 - 0.35*g)
        * (1 - 0.08*h)
    )

    # Independent random noise
    noise = rng.normal(0, 9, n)

    solar_output = np.maximum(0, mean + noise)

    df = pd.DataFrame({
        "record_id": [f"{version}_{i+1}" for i in range(n)],
        "forecast_irradiance": irradiance,
        "cloud_cover": cloud,
        "module_temperature": temperature,
        "soiling_index": soiling,
        "inverter_efficiency": efficiency,
        "available_capacity": capacity,
        "shading_fraction": shading,
        "rain_expected": h,
        "solar_output_kw": np.round(solar_output, 2)
    })

    return df


# Generate datasets
v1 = generate_dataset(800, 42, "V1")
v2 = generate_dataset(400, 43, "V2")

# Save datasets
folder = Path("data/raw")
folder.mkdir(parents=True, exist_ok=True)

v1.to_csv(folder / "solar_v1.csv", index=False)
v2.to_csv(folder / "solar_v2.csv", index=False)

print("V1 Dataset:", v1.shape)
print("V2 Dataset:", v2.shape)

print("\nV1 First 5 Records:")
print(v1.head())

print("\nV2 First 5 Records:")
print(v2.head())

print("\nBoth datasets generated successfully!")
