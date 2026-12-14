
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os

# ============================================================
# 1. LOAD TRAINED ZONAL MODELS
# ============================================================

MODEL_PATH = "zonal_temperature_predictor_v3.joblib"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Run train_zonal_model_v3.py first."
    )

bundle = joblib.load(MODEL_PATH)

models = bundle["models"]
feature_map = bundle["features"]

# Sequential predictions avoid unnecessary parallel workers.

for model in models.values():
    model.set_params(n_jobs=1)

if len(models) != 9:
    raise ValueError("Nine trained models are required.")

print("\nGLOBAL ZONAL AI MODELS LOADED")
print("=" * 60)


# ============================================================
# 2. ROOM CONFIGURATION
# ============================================================

Lx = 5.0
Ly = 4.0

dx = 0.25
dy = 0.25

alpha = 2.2e-5
dt = 60

total_time = 2 * 60 * 60

initial_temperature = 28.0
outside_temp = 20.0

control_interval = 5

steps_per_interval = int(
    control_interval * 60 / dt
)

total_intervals = int(
    total_time / (control_interval * 60)
)

setpoint = 24.0

internal_heat_rate = 0.00008

nx = int(Lx / dx) + 1
ny = int(Ly / dy) + 1

rx = alpha * dt / dx**2
ry = alpha * dt / dy**2

HVAC_ACTIONS = {
    "COOL": -0.0004,
    "OFF": 0.0,
    "HEAT": 0.0004
}

# Global objective weights

uniformity_weight = 0.15
worst_zone_weight = 0.10
energy_penalty = 0.02
switching_penalty = 0.005

# ============================================================
# HVAC ELECTRICAL POWER CONFIGURATION
# ============================================================

COOLING_POWER_KW_PER_ZONE = 0.35
HEATING_POWER_KW_PER_ZONE = 0.35

coordinate_descent_passes = 3

if rx + ry > 0.5:
    raise ValueError("Unstable FDM configuration.")


# ============================================================
# 3. DEFINE NINE ZONES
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
# 4. INITIALIZE ROOM
# ============================================================

def create_room():

    T = np.full(
        (ny, nx),
        initial_temperature,
        dtype=float
    )

    T[0, :] = outside_temp
    T[-1, :] = outside_temp
    T[:, 0] = outside_temp
    T[:, -1] = outside_temp

    return T


# ============================================================
# 5. EXTRACT ALL SPATIAL FEATURES
# ============================================================

def extract_all_zone_features(
    T,
    zone_hvac_rates,
    zone_heat_rates
):

    values = {
        "outside_temp": outside_temp
    }

    for zone_id, (rows, cols) in zones.items():

        zone_grid = T[np.ix_(rows, cols)]

        values[f"zone_{zone_id}_avg_now"] = (
            np.mean(zone_grid)
        )

        values[f"zone_{zone_id}_std_now"] = (
            np.std(zone_grid)
        )

        values[f"zone_{zone_id}_hvac_rate"] = (
            zone_hvac_rates[zone_id]
        )

        values[f"zone_{zone_id}_heat_rate"] = (
            zone_heat_rates[zone_id]
        )

        values[f"zone_{zone_id}_top_edge"] = (
            np.mean(zone_grid[0, :])
        )

        values[f"zone_{zone_id}_bottom_edge"] = (
            np.mean(zone_grid[-1, :])
        )

        values[f"zone_{zone_id}_left_edge"] = (
            np.mean(zone_grid[:, 0])
        )

        values[f"zone_{zone_id}_right_edge"] = (
            np.mean(zone_grid[:, -1])
        )

    return values


# ============================================================
# 6. PREDICT ALL NINE ZONES
# ============================================================

def predict_all_zones(
    T,
    zone_hvac_rates,
    zone_heat_rates
):

    all_features = extract_all_zone_features(
        T,
        zone_hvac_rates,
        zone_heat_rates
    )

    predictions = {}

    for zone_id in zones:

        selected_features = feature_map[zone_id]

        input_row = {
            feature: all_features[feature]
            for feature in selected_features
        }

        input_df = pd.DataFrame(
            [input_row],
            columns=selected_features
        )

        predictions[zone_id] = float(
            models[zone_id].predict(input_df)[0]
        )

    return predictions


# ============================================================
# 7. CONVERT ACTIONS INTO HVAC RATES
# ============================================================

def get_hvac_rates(actions):

    return {
        zone_id: HVAC_ACTIONS[actions[zone_id]]
        for zone_id in zones
    }


def create_spatial_field(zone_values):

    field = np.zeros((ny, nx))

    for zone_id, (rows, cols) in zones.items():

        field[np.ix_(rows, cols)] = (
            zone_values[zone_id]
        )

    return field


# ============================================================
# 8. GLOBAL OBJECTIVE FUNCTION
# ============================================================

def calculate_global_score(
    predictions,
    actions,
    previous_actions
):

    predicted_values = np.array([
        predictions[zone_id]
        for zone_id in zones
    ])

    # Objective 1: Average comfort error

    comfort_cost = np.mean(
        (predicted_values - setpoint) ** 2
    )

    # Objective 2: Temperature variation between zones

    uniformity_cost = np.var(
        predicted_values
    )

    # Objective 3: Worst individual zone deviation

    worst_zone_cost = np.max(
        (predicted_values - setpoint) ** 2
    )

    # Objective 4: HVAC activation cost

    active_fraction = np.mean([
        actions[zone_id] != "OFF"
        for zone_id in zones
    ])

    operating_cost = (
        energy_penalty * active_fraction
    )

    # Objective 5: Switching cost

    switch_fraction = np.mean([
        actions[zone_id] != previous_actions[zone_id]
        for zone_id in zones
    ])

    switch_cost = (
        switching_penalty * switch_fraction
    )

    total_score = (

        comfort_cost

        + uniformity_weight * uniformity_cost

        + worst_zone_weight * worst_zone_cost

        + operating_cost

        + switch_cost
    )

    return total_score


# ============================================================
# 9. GLOBAL ZONAL AI DECISION
# ============================================================

def global_ai_decision(
    T,
    zone_heat_rates,
    previous_actions
):

    selected_actions = previous_actions.copy()

    # Coordinate descent:
    # Optimize one zone while evaluating all nine
    # predicted temperatures after every candidate change.

    for iteration in range(coordinate_descent_passes):

        for zone_id in zones:

            candidate_scores = {}

            for action_name in HVAC_ACTIONS:

                trial_actions = selected_actions.copy()

                trial_actions[zone_id] = action_name

                trial_rates = get_hvac_rates(
                    trial_actions
                )

                # Predict the entire room

                predictions = predict_all_zones(
                    T,
                    trial_rates,
                    zone_heat_rates
                )

                candidate_scores[action_name] = (
                    calculate_global_score(
                        predictions,
                        trial_actions,
                        previous_actions
                    )
                )

            # Select the action with minimum global cost

            selected_actions[zone_id] = min(
                candidate_scores,
                key=candidate_scores.get
            )

    final_rates = get_hvac_rates(
        selected_actions
    )

    final_predictions = predict_all_zones(
        T,
        final_rates,
        zone_heat_rates
    )

    final_score = calculate_global_score(
        final_predictions,
        selected_actions,
        previous_actions
    )

    return (
        selected_actions,
        final_predictions,
        final_score
    )


# ============================================================
# 10. CONVENTIONAL ZONAL THERMOSTAT
# ============================================================

def thermostat_decision(
    temperature,
    previous_mode
):

    deadband = 0.5

    if previous_mode == "COOL":

        if temperature <= setpoint:
            return "OFF"

        return "COOL"

    if previous_mode == "HEAT":

        if temperature >= setpoint:
            return "OFF"

        return "HEAT"

    if temperature > setpoint + deadband:
        return "COOL"

    if temperature < setpoint - deadband:
        return "HEAT"

    return "OFF"


# ============================================================
# 11. TEMPERATURE MEASUREMENTS
# ============================================================

def get_zone_temperatures(T):

    result = {}

    for zone_id, (rows, cols) in zones.items():

        grid = T[np.ix_(rows, cols)]

        result[zone_id] = np.mean(grid)

    return result


# ============================================================
# 12. FDM SOLVER
# ============================================================

def advance_temperature(
    T,
    heat_field,
    hvac_field
):

    T = T.copy()

    for _ in range(steps_per_interval):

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
# 13. RESULT STORAGE
# ============================================================

def initialize_results(T):

    return {

        "grid": T.copy(),

        "time": [0],

        "average": [
            np.mean(T[1:-1, 1:-1])
        ],

        "center": [
            T[ny // 2, nx // 2]
        ],

        "spatial_std": [
            np.std(T[1:-1, 1:-1])
        ],

        "zone_history": [
            get_zone_temperatures(T)
        ],

        "actions": [],

        "predictions": [],

        "actual_predictions": []

    }


def record_results(results, T, minute):

    results["grid"] = T.copy()

    results["time"].append(minute)

    results["average"].append(
        np.mean(T[1:-1, 1:-1])
    )

    results["center"].append(
        T[ny // 2, nx // 2]
    )

    results["spatial_std"].append(
        np.std(T[1:-1, 1:-1])
    )

    results["zone_history"].append(
        get_zone_temperatures(T)
    )


# ============================================================
# 14. CONVENTIONAL ZONAL SIMULATION
# ============================================================

def run_thermostat(heat_field, zone_heat_rates):

    T = create_room()

    results = initialize_results(T)

    previous_actions = {
        zone_id: "OFF"
        for zone_id in zones
    }

    for interval in range(total_intervals):

        current_temps = get_zone_temperatures(T)

        actions = {}

        for zone_id in zones:

            actions[zone_id] = thermostat_decision(
                current_temps[zone_id],
                previous_actions[zone_id]
            )

        rates = get_hvac_rates(actions)

        hvac_field = create_spatial_field(rates)

        T = advance_temperature(
            T,
            heat_field,
            hvac_field
        )

        results["actions"].append(actions.copy())

        record_results(
            results,
            T,
            (interval + 1) * control_interval
        )

        previous_actions = actions.copy()

    return results


# ============================================================
# 15. GLOBAL AI SIMULATION
# ============================================================

def run_global_ai(heat_field, zone_heat_rates):

    T = create_room()

    results = initialize_results(T)

    previous_actions = {
        zone_id: "OFF"
        for zone_id in zones
    }

    for interval in range(total_intervals):

        actions, predictions, score = global_ai_decision(
            T,
            zone_heat_rates,
            previous_actions
        )

        rates = get_hvac_rates(actions)

        hvac_field = create_spatial_field(rates)

        # Advance actual numerical simulation

        T = advance_temperature(
            T,
            heat_field,
            hvac_field
        )

        actual = get_zone_temperatures(T)

        results["actions"].append(actions.copy())

        results["predictions"].append(
            predictions.copy()
        )

        results["actual_predictions"].append(
            actual.copy()
        )

        record_results(
            results,
            T,
            (interval + 1) * control_interval
        )

        previous_actions = actions.copy()

        if interval in [0, 11, 23]:

            print(
                f"\nAI GLOBAL DECISION AT "
                f"{(interval + 1) * control_interval} MINUTES"
            )

            print(
                "Global objective score:",
                f"{score:.6f}"
            )

            for zone_id in zones:

                print(
                    f"Zone {zone_id}: "
                    f"{actions[zone_id]} | "
                    f"Predicted {predictions[zone_id]:.4f}°C"
                )

    return results


# ============================================================
# 16. CREATE IDENTICAL BUILDING CONDITIONS
# ============================================================

rng = np.random.default_rng(2026)

zone_heat_rates = {

    zone_id: rng.uniform(0.0, 0.00012)

    for zone_id in zones

}

heat_field = create_spatial_field(
    zone_heat_rates
)

print("\nBUILDING CONFIGURATION")
print("=" * 60)

print("Room:", Lx, "x", Ly, "metres")
print("Zones:", len(zones))
print("Target:", setpoint, "°C")
print("Simulation duration:", total_time / 3600, "hours")


# ============================================================
# 17. RUN BOTH CONTROLLERS
# ============================================================

print("\nRUNNING CONVENTIONAL THERMOSTAT")

thermostat_results = run_thermostat(
    heat_field,
    zone_heat_rates
)

print("Completed.")

print("\nRUNNING GLOBAL ZONAL AI")

ai_results = run_global_ai(
    heat_field,
    zone_heat_rates
)

print("Completed.")

# ============================================================
# HVAC ENERGY CONSUMPTION CALCULATOR
# ============================================================

def calculate_energy_consumption(results):

    actions = results["actions"]

    cooling_count = 0
    heating_count = 0
    off_count = 0

    # Count all zone operating intervals

    for interval_actions in actions:

        for zone_id in zones:

            action = interval_actions[zone_id]

            if action == "COOL":
                cooling_count += 1

            elif action == "HEAT":
                heating_count += 1

            elif action == "OFF":
                off_count += 1

    # Convert five-minute intervals into hours

    interval_hours = control_interval / 60

    # Calculate energy consumed

    cooling_energy = (
        cooling_count
        * interval_hours
        * COOLING_POWER_KW_PER_ZONE
    )

    heating_energy = (
        heating_count
        * interval_hours
        * HEATING_POWER_KW_PER_ZONE
    )

    total_energy = cooling_energy + heating_energy

    return {

        "cooling_zone_intervals": cooling_count,

        "heating_zone_intervals": heating_count,

        "off_zone_intervals": off_count,

        "cooling_energy_kwh": cooling_energy,

        "heating_energy_kwh": heating_energy,

        "total_energy_kwh": total_energy

    }


# ============================================================
# 18. CALCULATE PERFORMANCE METRICS
# ============================================================

def calculate_metrics(results):

    zone_matrix = np.array([

        [
            row[zone_id]
            for zone_id in zones
        ]

        for row in results["zone_history"]

    ])

    errors = np.abs(
        zone_matrix - setpoint
    )

    actions = results["actions"]

    cooling = sum(
        actions[i][zone] == "COOL"
        for i in range(len(actions))
        for zone in zones
    ) * control_interval

    heating = sum(
        actions[i][zone] == "HEAT"
        for i in range(len(actions))
        for zone in zones
    ) * control_interval

    off = sum(
        actions[i][zone] == "OFF"
        for i in range(len(actions))
        for zone in zones
    ) * control_interval

    return {

        "final_room_average": np.mean(
            results["grid"][1:-1, 1:-1]
        ),

        "final_center_zone": zone_matrix[-1, 4],

        "mean_zone_comfort_deviation": np.mean(errors),

        "time_in_comfort_zone_percent": (
            np.mean(errors <= 0.5) * 100
        ),

        "mean_spatial_std": np.mean(
            results["spatial_std"]
        ),

        "cooling_zone_minutes": cooling,

        "heating_zone_minutes": heating,

        "off_zone_minutes": off,

        "total_active_zone_minutes": cooling + heating

    }


thermostat_metrics = calculate_metrics(
    thermostat_results
)

ai_metrics = calculate_metrics(
    ai_results
)


# ============================================================
# 19. DISPLAY PERFORMANCE COMPARISON
# ============================================================

print("\nGLOBAL CONTROLLER PERFORMANCE")
print("=" * 65)

for name, metrics in [

    ("CONVENTIONAL ZONAL THERMOSTAT", thermostat_metrics),

    ("GLOBAL PREDICTIVE AI", ai_metrics)

]:

    print(f"\n{name}")

    print("-" * 50)

    for key, value in metrics.items():

        print(f"{key}: {value:.4f}")


# ============================================================
# 20. DISPLAY FINAL ZONE TEMPERATURES
# ============================================================

print("\nFINAL AI ZONE TEMPERATURES")
print("=" * 55)

final_temperatures = get_zone_temperatures(
    ai_results["grid"]
)

for zone_id, temp in final_temperatures.items():

    print(
        f"Zone {zone_id}: {temp:.4f} °C"
    )


# ============================================================
# 21. CLOSED-LOOP PREDICTION ACCURACY
# ============================================================

print("\nGLOBAL AI CLOSED-LOOP PREDICTION ACCURACY")
print("=" * 65)

for zone_id in zones:

    predicted = np.array([

        row[zone_id]

        for row in ai_results["predictions"]

    ])

    actual = np.array([

        row[zone_id]

        for row in ai_results["actual_predictions"]

    ])

    mae = np.mean(
        np.abs(predicted - actual)
    )

    print(
        f"Zone {zone_id} MAE: {mae:.4f} °C"
    )


# ============================================================
# 22. HVAC OPERATING DISTRIBUTION
# ============================================================

print("\nGLOBAL AI HVAC ACTION DISTRIBUTION")
print("=" * 65)

for zone_id in zones:

    actions = [
        row[zone_id]
        for row in ai_results["actions"]
    ]

    for action in ["COOL", "OFF", "HEAT"]:

        duration = (
            actions.count(action) * control_interval
        )

        print(
            f"Zone {zone_id} - {action}: "
            f"{duration} minutes"
        )


# ============================================================
# 23. GRAPH: ROOM TEMPERATURE COMPARISON
# ============================================================

fig1, ax = plt.subplots(
    figsize=(11, 6),
    constrained_layout=True
)

ax.plot(
    thermostat_results["time"],
    thermostat_results["average"],
    label="Zonal Thermostat",
    linewidth=2
)

ax.plot(
    ai_results["time"],
    ai_results["average"],
    label="Global Predictive AI",
    linewidth=2
)

ax.axhline(
    setpoint,
    linestyle="--",
    label="Target 24°C"
)

ax.set_title("Global Predictive AI vs Zonal Thermostat")

ax.set_xlabel("Time (Minutes)")
ax.set_ylabel("Average Room Temperature (°C)")

ax.legend()
ax.grid(alpha=0.3)


# ============================================================
# 24. GRAPH: FINAL TEMPERATURE DISTRIBUTION
# ============================================================

fig2, axes = plt.subplots(
    1,
    2,
    figsize=(11, 5),
    constrained_layout=True
)

vmin = min(
    thermostat_results["grid"].min(),
    ai_results["grid"].min()
)

vmax = max(
    thermostat_results["grid"].max(),
    ai_results["grid"].max()
)

for ax, data, title in [

    (
        axes[0],
        thermostat_results["grid"],
        "Conventional Zonal Thermostat"
    ),

    (
        axes[1],
        ai_results["grid"],
        "Global Predictive AI"
    )

]:

    image = ax.imshow(
        data,
        origin="lower",
        extent=[0, Lx, 0, Ly],
        aspect="equal",
        cmap="inferno",
        vmin=vmin,
        vmax=vmax
    )

    ax.set_title(title)

    ax.set_xlabel("Room Length (m)")
    ax.set_ylabel("Room Width (m)")

fig2.colorbar(
    image,
    ax=axes,
    label="Temperature (°C)",
    shrink=0.85
)


# ============================================================
# 25. GRAPH: INDIVIDUAL ZONE TEMPERATURES
# ============================================================

fig3, ax = plt.subplots(
    figsize=(11, 6),
    constrained_layout=True
)

for zone_id in zones:

    values = [
        row[zone_id]
        for row in ai_results["zone_history"]
    ]

    ax.plot(
        ai_results["time"],
        values,
        label=f"Zone {zone_id}"
    )

ax.axhline(
    setpoint,
    linestyle="--",
    label="Target 24°C"
)

ax.set_title("Global AI-Controlled Zone Temperatures")

ax.set_xlabel("Time (Minutes)")
ax.set_ylabel("Temperature (°C)")

ax.legend(ncol=3)
ax.grid(alpha=0.3)


# ============================================================
# 26. DISPLAY VISUALIZATIONS
# ============================================================

# ============================================================
# HVAC ENERGY CONSUMPTION COMPARISON
# ============================================================

thermostat_energy = calculate_energy_consumption(
    thermostat_results
)

ai_energy = calculate_energy_consumption(
    ai_results
)

print("\nHVAC ENERGY CONSUMPTION ANALYSIS")
print("=" * 65)

for name, energy in [

    ("CONVENTIONAL ZONAL THERMOSTAT", thermostat_energy),

    ("GLOBAL PREDICTIVE AI", ai_energy)

]:

    print(f"\n{name}")

    print("-" * 50)

    print(
        f"Cooling energy: "
        f"{energy['cooling_energy_kwh']:.4f} kWh"
    )

    print(
        f"Heating energy: "
        f"{energy['heating_energy_kwh']:.4f} kWh"
    )

    print(
        f"Total energy: "
        f"{energy['total_energy_kwh']:.4f} kWh"
    )


# ============================================================
# ENERGY SAVINGS COMPARISON
# ============================================================

baseline_energy = thermostat_energy["total_energy_kwh"]

ai_consumption = ai_energy["total_energy_kwh"]

energy_difference = baseline_energy - ai_consumption

if baseline_energy > 0:

    energy_savings_percentage = (
        energy_difference / baseline_energy
    ) * 100

else:

    energy_savings_percentage = 0.0


print("\nENERGY SAVINGS ANALYSIS")
print("=" * 65)

print(
    f"Thermostat energy: {baseline_energy:.4f} kWh"
)

print(
    f"AI energy: {ai_consumption:.4f} kWh"
)

print(
    f"Energy difference: {energy_difference:.4f} kWh"
)

print(
    f"Estimated energy savings: "
    f"{energy_savings_percentage:.4f}%"
)

plt.show()
