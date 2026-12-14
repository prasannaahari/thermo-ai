
import numpy as np
import pandas as pd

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

intervals_per_scenario = 24

number_of_scenarios = 500

HVAC_ACTIONS = {
    "COOL": -0.0004,
    "OFF": 0.0,
    "HEAT": 0.0004
}

rng = np.random.default_rng(42)

if rx + ry > 0.5:
    raise ValueError("Unstable FDM configuration")


# ============================================================
# 2. DEFINE NINE ZONES
# ============================================================

row_zones = np.array_split(
    np.arange(1, ny - 1), 3
)

col_zones = np.array_split(
    np.arange(1, nx - 1), 3
)

zones = {}

for row in range(3):
    for col in range(3):

        zone_id = row * 3 + col + 1

        zones[zone_id] = (
            row_zones[row],
            col_zones[col]
        )


# ============================================================
# 3. DEFINE 73 INPUT FEATURES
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

# Four directional edge temperatures for each zone

for i in range(1, 10):

    FEATURES += [
        f"zone_{i}_top_edge",
        f"zone_{i}_bottom_edge",
        f"zone_{i}_left_edge",
        f"zone_{i}_right_edge"
    ]


# Nine prediction targets

TARGETS = [
    f"zone_{i}_temp_after_5min"
    for i in range(1, 10)
]


# ============================================================
# 4. INITIALIZE ROOM
# ============================================================

def create_room(initial_temp, outside_temp):

    T = np.full(
        (ny, nx),
        initial_temp,
        dtype=float
    )

    T[0, :] = outside_temp
    T[-1, :] = outside_temp
    T[:, 0] = outside_temp
    T[:, -1] = outside_temp

    return T


# ============================================================
# 5. EXTRACT SPATIAL FEATURES
# ============================================================

def extract_zone_features(T):

    zone_avg = {}
    zone_std = {}
    zone_edges = {}

    for zone_id, (rows, cols) in zones.items():

        zone_grid = T[np.ix_(rows, cols)]

        zone_avg[zone_id] = np.mean(zone_grid)

        zone_std[zone_id] = np.std(zone_grid)

        # Temperatures along the four edges
        # of the zone's current grid region.

        zone_edges[zone_id] = {

            "top": np.mean(zone_grid[0, :]),

            "bottom": np.mean(zone_grid[-1, :]),

            "left": np.mean(zone_grid[:, 0]),

            "right": np.mean(zone_grid[:, -1])

        }

    return zone_avg, zone_std, zone_edges


# ============================================================
# 6. CREATE SPATIAL FIELDS
# ============================================================

def create_spatial_field(zone_values):

    field = np.zeros((ny, nx))

    for zone_id, (rows, cols) in zones.items():

        field[np.ix_(rows, cols)] = zone_values[zone_id]

    return field


# ============================================================
# 7. FINITE DIFFERENCE SOLVER
# ============================================================

def advance_temperature(
    T,
    heat_field,
    hvac_field
):

    T = T.copy()

    for _ in range(prediction_steps):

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
                heat_field[1:-1, 1:-1]
                + hvac_field[1:-1, 1:-1]
            )
        )

        T = T_new

    return T


# ============================================================
# 8. GENERATE TRAINING DATA
# ============================================================

dataset = []

print("\nGENERATING IMPROVED ZONAL DATASET")
print("=" * 60)

for scenario_id in range(
    1,
    number_of_scenarios + 1
):

    # Environmental conditions

    initial_temp = rng.uniform(24.0, 32.0)

    outside_temp = rng.uniform(12.0, 27.0)

    # Zone-specific internal heat

    zone_heat_rates = {

        zone_id: rng.uniform(0.0, 0.00012)

        for zone_id in zones

    }

    T = create_room(
        initial_temp,
        outside_temp
    )

    heat_field = create_spatial_field(
        zone_heat_rates
    )

    # ========================================================
    # 9. SIMULATE 24 CONTROL INTERVALS
    # ========================================================

    for interval in range(intervals_per_scenario):

        current_minute = interval * 5

        # Extract current spatial information

        zone_avg, zone_std, zone_edges = (
            extract_zone_features(T)
        )

        # Random independent HVAC decisions

        selected_actions = {

            zone_id: rng.choice(
                ["COOL", "OFF", "HEAT"],
                p=[0.4, 0.4, 0.2]
            )

            for zone_id in zones

        }

        zone_hvac_rates = {

            zone_id: HVAC_ACTIONS[
                selected_actions[zone_id]
            ]

            for zone_id in zones

        }

        hvac_field = create_spatial_field(
            zone_hvac_rates
        )

        # ====================================================
        # 10. BUILD INPUT ROW
        # ====================================================

        row = {

            "scenario_id": scenario_id,

            "time_minute": current_minute,

            "outside_temp": outside_temp

        }

        for zone_id in zones:

            row[f"zone_{zone_id}_avg_now"] = (
                zone_avg[zone_id]
            )

            row[f"zone_{zone_id}_std_now"] = (
                zone_std[zone_id]
            )

            row[f"zone_{zone_id}_hvac_rate"] = (
                zone_hvac_rates[zone_id]
            )

            row[f"zone_{zone_id}_heat_rate"] = (
                zone_heat_rates[zone_id]
            )

            edges = zone_edges[zone_id]

            row[f"zone_{zone_id}_top_edge"] = (
                edges["top"]
            )

            row[f"zone_{zone_id}_bottom_edge"] = (
                edges["bottom"]
            )

            row[f"zone_{zone_id}_left_edge"] = (
                edges["left"]
            )

            row[f"zone_{zone_id}_right_edge"] = (
                edges["right"]
            )

            row[f"zone_{zone_id}_action"] = (
                selected_actions[zone_id]
            )

        # ====================================================
        # 11. GENERATE FUTURE TEMPERATURE TARGETS
        # ====================================================

        future_T = advance_temperature(
            T,
            heat_field,
            hvac_field
        )

        future_avg, _, _ = extract_zone_features(
            future_T
        )

        for zone_id in zones:

            row[
                f"zone_{zone_id}_temp_after_5min"
            ] = future_avg[zone_id]

        dataset.append(row)

        # Advance scenario using selected HVAC settings

        T = future_T


# ============================================================
# 12. SAVE DATASET
# ============================================================

df = pd.DataFrame(dataset)

filename = "zonal_temperature_training_data_v2.csv"

df.to_csv(
    filename,
    index=False
)


# ============================================================
# 13. DISPLAY DATASET INFORMATION
# ============================================================

print("\nIMPROVED DATASET GENERATION COMPLETED")
print("=" * 60)

print("Scenarios:", number_of_scenarios)

print("Intervals per scenario:", intervals_per_scenario)

print("Total training samples:", len(df))

print("Input features:", len(FEATURES))

print("Prediction targets:", len(TARGETS))

print("Total CSV columns:", len(df.columns))

print("Saved filename:", filename)

print("\nNew spatial features:")

for i in range(1, 10):

    print(
        f"Zone {i}: top, bottom, left, right edge temperatures"
    )

print("\nDataset saved successfully!")
