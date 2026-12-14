
import numpy as np
import csv

# ============================================================
# 1. ROOM CONFIGURATION
# ============================================================

Lx = 5.0
Ly = 4.0

dx = 0.25
dy = 0.25

alpha = 2.2e-5
dt = 60

nx = int(Lx / dx) + 1
ny = int(Ly / dy) + 1

rx = alpha * dt / dx**2
ry = alpha * dt / dy**2

prediction_steps = 5

hvac_rate = 0.0004

HVAC_ACTIONS = {
    "COOL": -hvac_rate,
    "OFF": 0.0,
    "HEAT": hvac_rate
}

rng = np.random.default_rng(42)


# ============================================================
# 2. FINITE DIFFERENCE SOLVER
# ============================================================

def advance_temperature(
    T,
    outside_temp,
    internal_heat_rate,
    hvac_action,
    steps
):

    T = T.copy()

    for _ in range(steps):

        T_new = T.copy()

        T_new[1:-1, 1:-1] = (

            T[1:-1, 1:-1]

            + rx * (
                T[1:-1, 2:]
                - 2 * T[1:-1, 1:-1]
                + T[1:-1, :-2]
            )

            + ry * (
                T[2:, 1:-1]
                - 2 * T[1:-1, 1:-1]
                + T[:-2, 1:-1]
            )

            + dt * (
                internal_heat_rate + hvac_action
            )
        )

        T = T_new

    return T


# ============================================================
# 3. EXTRACT CURRENT ROOM FEATURES
# ============================================================

def extract_features(
    T,
    outside_temp,
    internal_heat_rate,
    hvac_action,
    previous_avg
):

    interior = T[1:-1, 1:-1]

    current_avg = np.mean(interior)

    center_temp = T[ny // 2, nx // 2]

    edge_values = np.concatenate([
        T[1, 1:-1],
        T[-2, 1:-1],
        T[1:-1, 1],
        T[1:-1, -2]
    ])

    edge_avg = np.mean(edge_values)

    spatial_std = np.std(interior)

    temperature_trend = current_avg - previous_avg

    return {
        "avg_temp_now": current_avg,
        "center_temp_now": center_temp,
        "edge_avg_temp_now": edge_avg,
        "spatial_temp_std": spatial_std,
        "outside_temp": outside_temp,
        "internal_heat_rate": internal_heat_rate,
        "hvac_action_rate": hvac_action,
        "temperature_trend": temperature_trend
    }


# ============================================================
# 4. GENERATE DATASET
# ============================================================

number_of_scenarios = 100

simulation_minutes = 120
interval_minutes = 5

intervals_per_scenario = (
    simulation_minutes // interval_minutes
)

dataset = []

for scenario in range(1, number_of_scenarios + 1):

    # Generate different room conditions

    initial_temp = rng.uniform(24.0, 32.0)

    outside_temp = rng.uniform(12.0, 27.0)

    internal_heat_rate = rng.uniform(
        0.0,
        0.00012
    )

    T = np.full(
        (ny, nx),
        initial_temp,
        dtype=float
    )

    # Apply boundary conditions

    T[0, :] = outside_temp
    T[-1, :] = outside_temp
    T[:, 0] = outside_temp
    T[:, -1] = outside_temp

    previous_avg = np.mean(T[1:-1, 1:-1])

    for interval in range(intervals_per_scenario):

        current_minute = interval * interval_minutes

        for action_name, action_rate in HVAC_ACTIONS.items():

            # Current features

            features = extract_features(
                T,
                outside_temp,
                internal_heat_rate,
                action_rate,
                previous_avg
            )

            # Predict future temperature distribution
            # using the numerical FDM solver

            future_T = advance_temperature(
                T,
                outside_temp,
                internal_heat_rate,
                action_rate,
                prediction_steps
            )

            future_interior = future_T[1:-1, 1:-1]

            future_avg = np.mean(future_interior)

            future_center = future_T[ny // 2, nx // 2]

            future_std = np.std(future_interior)

            # Store all three prediction targets

            row = {
                "scenario_id": scenario,
                "time_minute": current_minute,

                **features,

                "hvac_mode": action_name,

                "avg_temp_after_5min": future_avg,

                "center_temp_after_5min": future_center,

                "spatial_std_after_5min": future_std
            }

            dataset.append(row)

        # Advance the scenario using a randomly
        # selected HVAC action

        selected_action = rng.choice(
            list(HVAC_ACTIONS.values())
        )

        current_avg = np.mean(T[1:-1, 1:-1])

        T = advance_temperature(
            T,
            outside_temp,
            internal_heat_rate,
            selected_action,
            prediction_steps
        )

        previous_avg = current_avg


# ============================================================
# 5. SAVE DATASET
# ============================================================

filename = "temperature_training_data.csv"

columns = [
    "scenario_id",
    "time_minute",
    "avg_temp_now",
    "center_temp_now",
    "edge_avg_temp_now",
    "spatial_temp_std",
    "outside_temp",
    "internal_heat_rate",
    "hvac_action_rate",
    "temperature_trend",
    "hvac_mode",
    "avg_temp_after_5min",
    "center_temp_after_5min",
    "spatial_std_after_5min"
]

with open(
    filename,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=columns
    )

    writer.writeheader()

    writer.writerows(dataset)


# ============================================================
# 6. DISPLAY RESULTS
# ============================================================

print("\nUPDATED DATASET GENERATION COMPLETED")
print("=" * 55)

print("Number of scenarios:", number_of_scenarios)

print("Intervals per scenario:", intervals_per_scenario)

print("HVAC actions:", len(HVAC_ACTIONS))

print("Total training samples:", len(dataset))

print("Prediction horizon:", prediction_steps, "minutes")

print("Number of input features: 8")

print("Number of prediction targets: 3")

print("Saved filename:", filename)

print("\nNEW PREDICTION TARGETS")

for target in [
    "avg_temp_after_5min",
    "center_temp_after_5min",
    "spatial_std_after_5min"
]:
    print("-", target)

print("\nDataset saved successfully!")
