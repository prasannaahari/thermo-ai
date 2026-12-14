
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
# 1. LOAD IMPROVED ZONAL DATASET
# ============================================================

df = pd.read_csv(
    "zonal_temperature_training_data_v2.csv"
)

print("\nIMPROVED ZONAL DATASET")
print("=" * 60)

print("Total samples:", len(df))
print("Total columns:", len(df.columns))
print("Total scenarios:", df["scenario_id"].nunique())


# ============================================================
# 2. SELECT 73 INPUT FEATURES
# ============================================================

FEATURES = ["outside_temp"]

# Nine zone average temperatures

FEATURES += [
    f"zone_{i}_avg_now"
    for i in range(1, 10)
]

# Nine zone standard deviations

FEATURES += [
    f"zone_{i}_std_now"
    for i in range(1, 10)
]

# Nine HVAC action rates

FEATURES += [
    f"zone_{i}_hvac_rate"
    for i in range(1, 10)
]

# Nine internal heat-generation rates

FEATURES += [
    f"zone_{i}_heat_rate"
    for i in range(1, 10)
]

# Four directional edge temperatures per zone

for i in range(1, 10):

    FEATURES += [
        f"zone_{i}_top_edge",
        f"zone_{i}_bottom_edge",
        f"zone_{i}_left_edge",
        f"zone_{i}_right_edge"
    ]


# ============================================================
# 3. SELECT NINE OUTPUT TARGETS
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

if len(FEATURES) != 73:
    raise ValueError("Expected 73 input features.")

if len(TARGETS) != 9:
    raise ValueError("Expected 9 prediction targets.")

if X.isnull().any().any():
    raise ValueError("Missing values in input features.")

if Y.isnull().any().any():
    raise ValueError("Missing values in prediction targets.")

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Invalid input values detected.")

if not np.isfinite(Y.to_numpy()).all():
    raise ValueError("Invalid target values detected.")

print("\nFEATURE CONFIGURATION")
print("=" * 60)

print("Input features:", len(FEATURES))
print("Prediction targets:", len(TARGETS))


# ============================================================
# 5. GROUP-BASED TRAIN-TEST SPLIT
# ============================================================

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
# 6. INITIALIZE RANDOM FOREST
# ============================================================

model = RandomForestRegressor(

    n_estimators=300,

    max_depth=None,

    min_samples_leaf=2,

    max_features=0.8,

    random_state=42,

    n_jobs=-1

)


# ============================================================
# 7. TRAIN MODEL
# ============================================================

print("\nTRAINING IMPROVED ZONAL RANDOM FOREST")
print("=" * 60)

model.fit(
    X_train,
    Y_train
)

print("Training completed successfully!")


# ============================================================
# 8. MAKE NINE ZONE PREDICTIONS
# ============================================================

predictions = model.predict(X_test)

print("\nPREDICTION COMPLETED")

print("Prediction dimensions:", predictions.shape)


# ============================================================
# 9. BASELINE PREDICTIONS
# ============================================================

# Baseline assumes that every zone's temperature
# remains unchanged over the next five minutes.

baseline_predictions = np.column_stack([

    X_test[f"zone_{i}_avg_now"].to_numpy()

    for i in range(1, 10)

])


# ============================================================
# 10. EVALUATE EACH ZONE
# ============================================================

print("\nZONE-WISE PERFORMANCE")
print("=" * 75)

zone_metrics = {}

all_actual = []
all_predicted = []
all_baseline = []

for index, target in enumerate(TARGETS):

    actual = Y_test[target].to_numpy()

    predicted = predictions[:, index]

    baseline = baseline_predictions[:, index]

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

    improvement = (
        (baseline_mae - mae) / baseline_mae
    ) * 100

    zone_metrics[target] = {

        "MAE": mae,

        "MSE": mse,

        "RMSE": rmse,

        "R2": r2,

        "Baseline_MAE": baseline_mae,

        "Baseline_RMSE": baseline_rmse,

        "Improvement_Percent": improvement

    }

    all_actual.extend(actual)

    all_predicted.extend(predicted)

    all_baseline.extend(baseline)

    print(f"\nZONE {index + 1}")

    print("-" * 55)

    print(f"AI MAE:          {mae:.4f} °C")

    print(f"AI RMSE:         {rmse:.4f} °C")

    print(f"AI R2:           {r2:.4f}")

    print(f"Baseline MAE:    {baseline_mae:.4f} °C")

    print(f"Baseline RMSE:   {baseline_rmse:.4f} °C")

    print(f"MAE improvement: {improvement:.4f}%")


# ============================================================
# 11. OVERALL PERFORMANCE
# ============================================================

actual_all = np.array(all_actual)

predicted_all = np.array(all_predicted)

baseline_all = np.array(all_baseline)

overall_mae = mean_absolute_error(
    actual_all,
    predicted_all
)

overall_mse = mean_squared_error(
    actual_all,
    predicted_all
)

overall_rmse = np.sqrt(overall_mse)

overall_r2 = r2_score(
    actual_all,
    predicted_all
)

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

overall_improvement = (
    (baseline_mae - overall_mae) / baseline_mae
) * 100

print("\nOVERALL PERFORMANCE")
print("=" * 60)

print(f"AI MAE:              {overall_mae:.4f} °C")

print(f"AI MSE:              {overall_mse:.4f} °C²")

print(f"AI RMSE:             {overall_rmse:.4f} °C")

print(f"AI R2:               {overall_r2:.4f}")

print(f"Baseline MAE:        {baseline_mae:.4f} °C")

print(f"Baseline RMSE:       {baseline_rmse:.4f} °C")

print(f"MAE improvement:     {overall_improvement:.4f}%")


# ============================================================
# 12. FEATURE IMPORTANCE
# ============================================================

importance = pd.Series(
    model.feature_importances_,
    index=FEATURES
).sort_values(ascending=False)

print("\nTOP 20 IMPORTANT FEATURES")
print("=" * 60)

print(
    importance.head(20).to_string()
)


# ============================================================
# 13. SAVE TRAINED MODEL
# ============================================================

model_bundle = {

    "model": model,

    "features": FEATURES,

    "targets": TARGETS,

    "metrics": zone_metrics,

    "overall_metrics": {

        "MAE": overall_mae,

        "MSE": overall_mse,

        "RMSE": overall_rmse,

        "R2": overall_r2,

        "Baseline_MAE": baseline_mae,

        "Baseline_RMSE": baseline_rmse,

        "Improvement_Percent": overall_improvement

    }

}

joblib.dump(
    model_bundle,
    "zonal_temperature_predictor_v2.joblib"
)

print("\nMODEL SAVING COMPLETED")
print("=" * 60)

print(
    "Saved file: zonal_temperature_predictor_v2.joblib"
)

print("Input features:", len(FEATURES))

print("Prediction targets:", len(TARGETS))

print("\nIMPROVED ZONAL MODEL TRAINING COMPLETED!")
