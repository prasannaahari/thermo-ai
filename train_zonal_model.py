
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# 1. LOAD ZONAL DATASET
# ============================================================

dataset_path = "zonal_temperature_training_data.csv"

df = pd.read_csv(dataset_path)

print("\nZONAL DATASET INFORMATION")
print("=" * 60)

print("Total samples:", len(df))
print("Total columns:", len(df.columns))
print("Total scenarios:", df["scenario_id"].nunique())


# ============================================================
# 2. SELECT 37 INPUT FEATURES
# ============================================================

FEATURES = ["outside_temp"]

FEATURES += [
    f"zone_{i}_avg_now"
    for i in range(1, 10)
]

FEATURES += [
    f"zone_{i}_std_now"
    for i in range(1, 10)
]

FEATURES += [
    f"zone_{i}_hvac_rate"
    for i in range(1, 10)
]

FEATURES += [
    f"zone_{i}_heat_rate"
    for i in range(1, 10)
]


# ============================================================
# 3. SELECT NINE PREDICTION TARGETS
# ============================================================

TARGETS = [
    f"zone_{i}_temp_after_5min"
    for i in range(1, 10)
]


X = df[FEATURES].astype(float)

Y = df[TARGETS].astype(float)

groups = df["scenario_id"]


# ============================================================
# 4. DATA VALIDATION
# ============================================================

if X.isnull().any().any():
    raise ValueError("Missing values in input features.")

if Y.isnull().any().any():
    raise ValueError("Missing values in prediction targets.")

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Invalid numerical input values.")

if not np.isfinite(Y.to_numpy()).all():
    raise ValueError("Invalid numerical target values.")


print("\nFEATURE CONFIGURATION")
print("=" * 60)

print("Number of input features:", len(FEATURES))

print("Number of prediction targets:", len(TARGETS))

print("\nInput features:")

for feature in FEATURES:
    print("-", feature)


# ============================================================
# 5. TRAIN-TEST SPLIT
# ============================================================

# Keep complete scenarios separate.
# This prevents samples from the same simulated
# building scenario appearing in both datasets.

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, Y, groups=groups)
)

X_train = X.iloc[train_indices]

X_test = X.iloc[test_indices]

Y_train = Y.iloc[train_indices]

Y_test = Y.iloc[test_indices]


print("\nDATASET SPLITTING")
print("=" * 60)

print("Training samples:", len(X_train))

print("Testing samples:", len(X_test))

print(
    "Training scenarios:",
    groups.iloc[train_indices].nunique()
)

print(
    "Testing scenarios:",
    groups.iloc[test_indices].nunique()
)


# ============================================================
# 6. INITIALIZE MULTI-OUTPUT RANDOM FOREST
# ============================================================

model = RandomForestRegressor(

    n_estimators=300,

    max_depth=None,

    min_samples_leaf=2,

    random_state=42,

    n_jobs=-1
)


# ============================================================
# 7. TRAIN THE MODEL
# ============================================================

print("\nTRAINING ZONAL RANDOM FOREST")
print("=" * 60)

model.fit(
    X_train,
    Y_train
)

print("Training completed successfully!")


# ============================================================
# 8. PREDICT ALL NINE ZONE TEMPERATURES
# ============================================================

predictions = model.predict(X_test)

print("\nPREDICTION COMPLETED")

print("Prediction dimensions:", predictions.shape)


# ============================================================
# 9. MODEL EVALUATION
# ============================================================

print("\nZONE-WISE MODEL PERFORMANCE")
print("=" * 75)

zone_metrics = {}

for index, target in enumerate(TARGETS):

    actual = Y_test[target].to_numpy()

    predicted = predictions[:, index]

    # Model performance

    mae = mean_absolute_error(
        actual,
        predicted
    )

    mse = mean_squared_error(
        actual,
        predicted
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        actual,
        predicted
    )

    # Baseline prediction:
    # Assume zone temperature remains unchanged.

    zone_number = index + 1

    baseline = X_test[
        f"zone_{zone_number}_avg_now"
    ].to_numpy()

    baseline_mae = mean_absolute_error(
        actual,
        baseline
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(
            actual,
            baseline
        )
    )

    zone_metrics[target] = {

        "MAE": mae,

        "MSE": mse,

        "RMSE": rmse,

        "R2": r2,

        "Baseline_MAE": baseline_mae,

        "Baseline_RMSE": baseline_rmse

    }

    print(f"\nZONE {zone_number}")

    print("-" * 55)

    print(f"AI MAE:          {mae:.4f} °C")

    print(f"AI MSE:          {mse:.4f} °C²")

    print(f"AI RMSE:         {rmse:.4f} °C")

    print(f"AI R2:           {r2:.4f}")

    print(f"Baseline MAE:    {baseline_mae:.4f} °C")

    print(f"Baseline RMSE:   {baseline_rmse:.4f} °C")


# ============================================================
# 10. OVERALL MODEL PERFORMANCE
# ============================================================

actual_all = Y_test.to_numpy()

mae_overall = mean_absolute_error(
    actual_all,
    predictions
)

mse_overall = mean_squared_error(
    actual_all,
    predictions
)

rmse_overall = np.sqrt(mse_overall)

r2_overall = r2_score(
    actual_all,
    predictions,
    multioutput="uniform_average"
)

baseline_all = np.column_stack([

    X_test[f"zone_{i}_avg_now"].to_numpy()

    for i in range(1, 10)

])

baseline_mae = mean_absolute_error(
    actual_all,
    baseline_all
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        actual_all,
        baseline_all
    )
)


print("\nOVERALL MODEL PERFORMANCE")
print("=" * 60)

print(f"Overall MAE:          {mae_overall:.4f} °C")

print(f"Overall MSE:          {mse_overall:.4f} °C²")

print(f"Overall RMSE:         {rmse_overall:.4f} °C")

print(f"Overall R2:           {r2_overall:.4f}")

print(f"Baseline MAE:         {baseline_mae:.4f} °C")

print(f"Baseline RMSE:        {baseline_rmse:.4f} °C")


# ============================================================
# 11. FEATURE IMPORTANCE
# ============================================================

importance = pd.Series(
    model.feature_importances_,
    index=FEATURES
).sort_values(ascending=False)

print("\nTOP 15 IMPORTANT FEATURES")
print("=" * 60)

print(
    importance.head(15).to_string()
)


# ============================================================
# 12. SAVE TRAINED MODEL
# ============================================================

model_bundle = {

    "model": model,

    "features": FEATURES,

    "targets": TARGETS,

    "metrics": zone_metrics,

    "overall_metrics": {

        "MAE": mae_overall,

        "MSE": mse_overall,

        "RMSE": rmse_overall,

        "R2": r2_overall

    }

}

joblib.dump(
    model_bundle,
    "zonal_temperature_predictor.joblib"
)


print("\nMODEL SAVING COMPLETED")
print("=" * 60)

print("Saved file: zonal_temperature_predictor.joblib")

print("Input features:", len(FEATURES))

print("Output predictions:", len(TARGETS))

print("\nZONAL RANDOM FOREST TRAINING SUCCESSFUL!")
