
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
# 1. LOAD UPDATED DATASET
# ============================================================

df = pd.read_csv("temperature_training_data.csv")

print("\nUPDATED DATASET INFORMATION")
print("=" * 55)

print("Total samples:", len(df))
print("Total scenarios:", df["scenario_id"].nunique())
print("Total columns:", len(df.columns))


# ============================================================
# 2. SELECT INPUT FEATURES
# ============================================================

FEATURES = [
    "avg_temp_now",
    "center_temp_now",
    "edge_avg_temp_now",
    "spatial_temp_std",
    "outside_temp",
    "internal_heat_rate",
    "hvac_action_rate",
    "temperature_trend"
]


# Three prediction targets

TARGETS = [
    "avg_temp_after_5min",
    "center_temp_after_5min",
    "spatial_std_after_5min"
]

X = df[FEATURES]

Y = df[TARGETS]

groups = df["scenario_id"]


# Check required data

if X.isnull().any().any() or Y.isnull().any().any():
    raise ValueError("Missing values found in dataset.")

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Invalid input values found.")

if not np.isfinite(Y.to_numpy()).all():
    raise ValueError("Invalid target values found.")


# ============================================================
# 3. TRAIN-TEST SPLIT
# ============================================================

# Keep entire scenarios separate to avoid data leakage.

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
print("=" * 55)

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
# 4. TRAIN THREE RANDOM FOREST MODELS
# ============================================================

models = {}

predictions = {}

baseline_predictions = {}


for target in TARGETS:

    print(f"\nTRAINING MODEL: {target}")
    print("-" * 55)

    model = RandomForestRegressor(

        n_estimators=300,

        max_depth=None,

        min_samples_leaf=2,

        random_state=42,

        n_jobs=-1
    )

    # Train individual prediction model

    model.fit(
        X_train,
        Y_train[target]
    )

    # Predict test data

    y_pred = model.predict(X_test)

    # Save model and predictions

    models[target] = model

    predictions[target] = y_pred

    print("Training completed successfully!")


# ============================================================
# 5. BASELINE PREDICTIONS
# ============================================================

# Baseline assumes the temperature distribution
# does not change during the next five minutes.

baseline_features = {

    "avg_temp_after_5min": "avg_temp_now",

    "center_temp_after_5min": "center_temp_now",

    "spatial_std_after_5min": "spatial_temp_std"
}

for target, feature in baseline_features.items():

    baseline_predictions[target] = (
        X_test[feature].to_numpy()
    )


# ============================================================
# 6. EVALUATE EACH MODEL
# ============================================================

print("\nMODEL PERFORMANCE")
print("=" * 65)

model_metrics = {}

for target in TARGETS:

    actual = Y_test[target].to_numpy()

    predicted = predictions[target]

    baseline = baseline_predictions[target]

    # AI model metrics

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

    # Baseline metrics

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

    model_metrics[target] = {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "Baseline_MAE": baseline_mae,
        "Baseline_RMSE": baseline_rmse
    }

    print(f"\nTARGET: {target}")
    print("-" * 55)

    print(f"AI MAE:              {mae:.4f}")
    print(f"AI MSE:              {mse:.4f}")
    print(f"AI RMSE:             {rmse:.4f}")
    print(f"AI R2:               {r2:.4f}")

    print(f"Baseline MAE:        {baseline_mae:.4f}")
    print(f"Baseline RMSE:       {baseline_rmse:.4f}")


# ============================================================
# 7. FEATURE IMPORTANCE
# ============================================================

for target in TARGETS:

    print(f"\nFEATURE IMPORTANCE: {target}")
    print("-" * 55)

    importance = pd.Series(
        models[target].feature_importances_,
        index=FEATURES
    ).sort_values(ascending=False)

    print(importance.to_string())


# ============================================================
# 8. SAVE ALL THREE TRAINED MODELS
# ============================================================

model_bundle = {

    "models": models,

    "features": FEATURES,

    "targets": TARGETS,

    "metrics": model_metrics
}

joblib.dump(
    model_bundle,
    "temperature_predictor_multi.joblib"
)


print("\nMODEL SAVING COMPLETED")
print("=" * 55)

print("Saved file: temperature_predictor_multi.joblib")

print("Number of trained models:", len(models))

for target in TARGETS:
    print("Saved:", target)

print("\nALL THREE MODELS TRAINED SUCCESSFULLY!")
