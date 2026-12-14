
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

print("\nZONAL DATASET V3")
print("=" * 60)

print("Samples:", len(df))
print("Scenarios:", df["scenario_id"].nunique())


# ============================================================
# 2. DEFINE NEIGHBOUR RELATIONSHIPS
# ============================================================

def get_zone_features(zone_id):

    row = (zone_id - 1) // 3
    col = (zone_id - 1) % 3

    features = [

        "outside_temp",

        f"zone_{zone_id}_avg_now",
        f"zone_{zone_id}_std_now",

        f"zone_{zone_id}_hvac_rate",
        f"zone_{zone_id}_heat_rate",

        f"zone_{zone_id}_top_edge",
        f"zone_{zone_id}_bottom_edge",
        f"zone_{zone_id}_left_edge",
        f"zone_{zone_id}_right_edge"

    ]

    neighbors = []

    # Zone above

    if row > 0:

        neighbors.append((
            zone_id - 3,
            "bottom"
        ))

    # Zone below

    if row < 2:

        neighbors.append((
            zone_id + 3,
            "top"
        ))

    # Zone to the left

    if col > 0:

        neighbors.append((
            zone_id - 1,
            "right"
        ))

    # Zone to the right

    if col < 2:

        neighbors.append((
            zone_id + 1,
            "left"
        ))

    # Include neighbouring zone information

    for neighbor_id, facing_edge in neighbors:

        features.extend([

            f"zone_{neighbor_id}_avg_now",

            f"zone_{neighbor_id}_std_now",

            f"zone_{neighbor_id}_hvac_rate",

            f"zone_{neighbor_id}_heat_rate",

            f"zone_{neighbor_id}_{facing_edge}_edge"

        ])

    return features


# ============================================================
# 3. VALIDATE DATASET
# ============================================================

groups = df["scenario_id"]

for zone_id in range(1, 10):

    required_features = get_zone_features(zone_id)

    target = f"zone_{zone_id}_temp_after_5min"

    missing = [
        feature
        for feature in required_features
        if feature not in df.columns
    ]

    if target not in df.columns:

        raise ValueError(
            f"Missing target: {target}"
        )

    if missing:

        raise ValueError(
            f"Missing features for zone {zone_id}: {missing}"
        )

if df.isnull().any().any():

    raise ValueError(
        "Dataset contains missing values."
    )

print("\nFEATURE VALIDATION SUCCESSFUL")


# ============================================================
# 4. TRAIN-TEST SPLIT
# ============================================================

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(
        df,
        groups=groups
    )
)

train_df = df.iloc[train_indices]

test_df = df.iloc[test_indices]

print("\nDATASET SPLITTING")
print("=" * 60)

print("Training samples:", len(train_df))
print("Testing samples:", len(test_df))

print(
    "Training scenarios:",
    train_df["scenario_id"].nunique()
)

print(
    "Testing scenarios:",
    test_df["scenario_id"].nunique()
)


# ============================================================
# 5. TRAIN NINE INDEPENDENT MODELS
# ============================================================

models = {}

feature_map = {}

zone_metrics = {}

all_actual = []
all_predicted = []
all_baseline = []

print("\nTRAINING NINE INDEPENDENT MODELS")
print("=" * 65)

for zone_id in range(1, 10):

    target = f"zone_{zone_id}_temp_after_5min"

    FEATURES = get_zone_features(zone_id)

    X_train = train_df[FEATURES]

    X_test = test_df[FEATURES]

    y_train = train_df[target]

    y_test = test_df[target]

    print(f"\nTRAINING ZONE {zone_id}")

    print("-" * 50)

    print("Number of features:", len(FEATURES))

    # Independent Random Forest for this zone

    model = RandomForestRegressor(

        n_estimators=400,

        max_depth=None,

        min_samples_leaf=2,

        max_features=0.8,

        random_state=42,

        n_jobs=-1

    )

    model.fit(
        X_train,
        y_train
    )

    # Predict future zone temperature

    predictions = model.predict(X_test)

    actual = y_test.to_numpy()

    # Persistence baseline

    baseline = test_df[
        f"zone_{zone_id}_avg_now"
    ].to_numpy()

    # Calculate model performance

    mae = mean_absolute_error(
        actual,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predictions
        )
    )

    r2 = r2_score(
        actual,
        predictions
    )

    # Baseline performance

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

    # Save trained model

    models[zone_id] = model

    feature_map[zone_id] = FEATURES

    zone_metrics[zone_id] = {

        "MAE": mae,

        "RMSE": rmse,

        "R2": r2,

        "Baseline_MAE": baseline_mae,

        "Baseline_RMSE": baseline_rmse,

        "Improvement_Percent": improvement

    }

    all_actual.extend(actual)

    all_predicted.extend(predictions)

    all_baseline.extend(baseline)

    print(f"MAE: {mae:.4f} °C")

    print(f"RMSE: {rmse:.4f} °C")

    print(f"R2: {r2:.4f}")

    print(f"Baseline MAE: {baseline_mae:.4f} °C")

    print(f"MAE improvement: {improvement:.4f}%")


# ============================================================
# 6. OVERALL PERFORMANCE
# ============================================================

all_actual = np.array(all_actual)

all_predicted = np.array(all_predicted)

all_baseline = np.array(all_baseline)

overall_mae = mean_absolute_error(
    all_actual,
    all_predicted
)

overall_rmse = np.sqrt(
    mean_squared_error(
        all_actual,
        all_predicted
    )
)

overall_r2 = r2_score(
    all_actual,
    all_predicted
)

baseline_mae = mean_absolute_error(
    all_actual,
    all_baseline
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        all_actual,
        all_baseline
    )
)

improvement = (
    (baseline_mae - overall_mae) / baseline_mae
) * 100


# ============================================================
# 7. DISPLAY OVERALL RESULTS
# ============================================================

print("\nOVERALL ZONAL MODEL PERFORMANCE")
print("=" * 65)

print(f"AI MAE: {overall_mae:.4f} °C")

print(f"AI RMSE: {overall_rmse:.4f} °C")

print(f"AI R2: {overall_r2:.4f}")

print(f"Baseline MAE: {baseline_mae:.4f} °C")

print(f"Baseline RMSE: {baseline_rmse:.4f} °C")

print(f"MAE improvement: {improvement:.4f}%")


# ============================================================
# 8. ZONE-WISE FEATURE IMPORTANCE
# ============================================================

for zone_id in range(1, 10):

    importance = pd.Series(

        models[zone_id].feature_importances_,

        index=feature_map[zone_id]

    ).sort_values(ascending=False)

    print(f"\nZONE {zone_id} FEATURE IMPORTANCE")

    print("-" * 50)

    print(
        importance.head(5).to_string()
    )


# ============================================================
# 9. SAVE NINE MODELS
# ============================================================

model_bundle = {

    "models": models,

    "features": feature_map,

    "metrics": zone_metrics,

    "overall_metrics": {

        "MAE": overall_mae,

        "RMSE": overall_rmse,

        "R2": overall_r2,

        "Baseline_MAE": baseline_mae,

        "Baseline_RMSE": baseline_rmse,

        "Improvement_Percent": improvement

    }

}

joblib.dump(
    model_bundle,
    "zonal_temperature_predictor_v3.joblib"
)


print("\nMODEL SAVING COMPLETED")
print("=" * 60)

print("Number of independent models:", len(models))

print(
    "Saved file: zonal_temperature_predictor_v3.joblib"
)

print("\nALL NINE MODELS TRAINED SUCCESSFULLY!")

