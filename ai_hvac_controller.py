
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# ============================================================
# 1. LOAD THREE TRAINED MODELS
# ============================================================

bundle = joblib.load("temperature_predictor_multi.joblib")

models = bundle["models"]
FEATURES = bundle["features"]

print("\nSPATIAL AI MODELS LOADED")
print("=" * 60)

for target in models:
    print("Loaded:", target)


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

internal_heat_rate = 0.00008

nx = int(round(Lx / dx)) + 1
ny = int(round(Ly / dy)) + 1

rx = alpha * dt / dx**2
ry = alpha * dt / dy**2

control_interval = 5

steps_per_interval = int(
    control_interval * 60 / dt
)

total_intervals = int(
    total_time / (control_interval * 60)
)

setpoint = 24.0

HVAC_ACTIONS = {
    "COOL": -0.0004,
    "OFF": 0.0,
    "HEAT": 0.0004
}

# Illustrative HVAC activation penalty.
# This is NOT measured electricity consumption.

energy_penalty = 0.02


# ============================================================
# 3. FINITE DIFFERENCE SOLVER
# ============================================================

def advance_temperature(T, hvac_action):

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
                internal_heat_rate + hvac_action
            )
        )

        T = T_new

    return T


# ============================================================
# 4. EXTRACT SPATIAL FEATURES
# ============================================================

def extract_features(T, hvac_action, previous_avg):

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
# 5. PREDICT TEMPERATURE FOR EACH HVAC ACTION
# ============================================================

def predict_future_temperature(T, previous_avg):

    predictions = {}

    for action_name, action_rate in HVAC_ACTIONS.items():

        features = extract_features(
            T,
            action_rate,
            previous_avg
        )

        input_df = pd.DataFrame(
            [features],
            columns=FEATURES
        )

        predictions[action_name] = {

            target: float(
                model.predict(input_df)[0]
            )

            for target, model in models.items()
        }

    return predictions


# ============================================================
# 6. AI DECISION-MAKING
# ============================================================

def ai_decision(T, previous_avg):

    predictions = predict_future_temperature(
        T,
        previous_avg
    )

    scores = {}

    for action_name, prediction in predictions.items():

        predicted_avg = prediction[
            "avg_temp_after_5min"
        ]

        predicted_center = prediction[
            "center_temp_after_5min"
        ]

        predicted_std = max(
            0.0,
            prediction["spatial_std_after_5min"]
        )

        # Temperature comfort errors

        average_error = (
            predicted_avg - setpoint
        ) ** 2

        center_error = (
            predicted_center - setpoint
        ) ** 2

        spatial_penalty = predicted_std ** 2

        # Penalize HVAC activation

        activation_penalty = (
            energy_penalty
            if action_name != "OFF"
            else 0.0
        )

        # Combined objective function

        scores[action_name] = (

            average_error

            + 0.1 * center_error

            + 0.1 * spatial_penalty

            + activation_penalty
        )

    # Select action with the minimum score

    best_action = min(
        scores,
        key=scores.get
    )

    return best_action, predictions, scores


# ============================================================
# 7. CONVENTIONAL THERMOSTAT
# ============================================================

def thermostat_decision(current_avg, current_mode):

    deadband = 0.5

    if current_avg > setpoint + deadband:

        return "COOL"

    elif current_avg < setpoint - deadband:

        return "HEAT"

    elif current_mode == "COOL" and current_avg <= setpoint:

        return "OFF"

    elif current_mode == "HEAT" and current_avg >= setpoint:

        return "OFF"

    return current_mode


# ============================================================
# 8. RUN CONTROLLER SIMULATION
# ============================================================

def run_controller(controller_type):

    # Initialize room temperature

    T = np.full(
        (ny, nx),
        initial_temperature,
        dtype=float
    )

    # Fixed temperature boundaries

    T[0, :] = outside_temp
    T[-1, :] = outside_temp
    T[:, 0] = outside_temp
    T[:, -1] = outside_temp

    initial_grid = T.copy()

    # Temperature history

    time_history = [0.0]

    avg_history = [
        np.mean(T[1:-1, 1:-1])
    ]

    center_history = [
        T[ny // 2, nx // 2]
    ]

    spatial_history = [
        np.std(T[1:-1, 1:-1])
    ]

    actions = []

    predicted_avg_history = []
    actual_avg_history = []

    predicted_center_history = []
    actual_center_history = []

    predicted_std_history = []
    actual_std_history = []

    thermostat_mode = "OFF"

    previous_avg = avg_history[0]

    # --------------------------------------------------------
    # MAIN CONTROL LOOP
    # --------------------------------------------------------

    for interval in range(total_intervals):

        current_avg = np.mean(
            T[1:-1, 1:-1]
        )

        # ====================================================
        # AI CONTROLLER
        # ====================================================

        if controller_type == "AI":

            action, predictions, scores = ai_decision(
                T,
                previous_avg
            )

            selected_prediction = predictions[action]

            predicted_avg_history.append(
                selected_prediction["avg_temp_after_5min"]
            )

            predicted_center_history.append(
                selected_prediction["center_temp_after_5min"]
            )

            predicted_std_history.append(
                selected_prediction["spatial_std_after_5min"]
            )

            # =================================================
            # DEBUG: DISPLAY AI DECISION-MAKING
            # =================================================

            if interval % 4 == 0 or interval == total_intervals - 1:

                print("\n")
                print("=" * 65)

                print(
                    f"AI DECISION AT "
                    f"{interval * control_interval} MINUTES"
                )

                print("=" * 65)

                print(
                    f"Current average: {current_avg:.4f} °C"
                )

                print(
                    f"Current centre: "
                    f"{T[ny // 2, nx // 2]:.4f} °C"
                )

                print(
                    f"Current spatial std: "
                    f"{np.std(T[1:-1, 1:-1]):.4f}"
                )

                print(
                    f"Target temperature: {setpoint:.4f} °C"
                )

                # Display predicted outcomes for all actions

                for candidate in ["COOL", "OFF", "HEAT"]:

                    p = predictions[candidate]

                    print(f"\nACTION: {candidate}")

                    print(
                        f"Predicted average: "
                        f"{p['avg_temp_after_5min']:.4f} °C"
                    )

                    print(
                        f"Predicted centre: "
                        f"{p['center_temp_after_5min']:.4f} °C"
                    )

                    print(
                        f"Predicted spatial std: "
                        f"{p['spatial_std_after_5min']:.4f}"
                    )

                    print(
                        f"Objective score: "
                        f"{scores[candidate]:.6f}"
                    )

                print("\nSELECTED ACTION:", action)

        # ====================================================
        # CONVENTIONAL THERMOSTAT
        # ====================================================

        elif controller_type == "THERMOSTAT":

            action = thermostat_decision(
                current_avg,
                thermostat_mode
            )

            thermostat_mode = action

        else:

            raise ValueError(
                "Invalid controller type"
            )

        # ====================================================
        # APPLY HVAC ACTION
        # ====================================================

        hvac_action = HVAC_ACTIONS[action]

        actions.append(action)

        # Advance numerical simulation

        T = advance_temperature(
            T,
            hvac_action
        )

        # Calculate actual future temperatures

        actual_avg = np.mean(
            T[1:-1, 1:-1]
        )

        actual_center = T[ny // 2, nx // 2]

        actual_std = np.std(
            T[1:-1, 1:-1]
        )

        if controller_type == "AI":

            actual_avg_history.append(
                actual_avg
            )

            actual_center_history.append(
                actual_center
            )

            actual_std_history.append(
                actual_std
            )

        # Record temperature history

        avg_history.append(actual_avg)

        center_history.append(actual_center)

        spatial_history.append(actual_std)

        time_history.append(
            (interval + 1) * control_interval
        )

        previous_avg = current_avg

    return {

        "initial_grid": initial_grid,

        "final_grid": T,

        "time": time_history,

        "average": avg_history,

        "center": center_history,

        "spatial_std": spatial_history,

        "actions": actions,

        "predicted_avg": predicted_avg_history,

        "actual_avg": actual_avg_history,

        "predicted_center": predicted_center_history,

        "actual_center": actual_center_history,

        "predicted_std": predicted_std_history,

        "actual_std": actual_std_history

    }


# ============================================================
# 9. EXECUTE BOTH CONTROLLERS
# ============================================================

print("\nRUNNING CONVENTIONAL THERMOSTAT")

thermostat_results = run_controller(
    "THERMOSTAT"
)

print("\nThermostat simulation completed.")


print("\nRUNNING SPATIAL AI CONTROLLER")

ai_results = run_controller(
    "AI"
)

print("\nSpatial AI controller completed.")


# ============================================================
# 10. CALCULATE PERFORMANCE METRICS
# ============================================================

def calculate_metrics(results):

    average = np.array(
        results["average"]
    )

    center = np.array(
        results["center"]
    )

    spatial_std = np.array(
        results["spatial_std"]
    )

    actions = results["actions"]

    return {

        "final_average": average[-1],

        "final_center": center[-1],

        "mean_comfort_deviation": np.mean(
            np.abs(average - setpoint)
        ),

        "center_comfort_deviation": np.mean(
            np.abs(center - setpoint)
        ),

        "mean_spatial_std": np.mean(
            spatial_std
        ),

        "time_in_comfort_zone_percent": (
            np.mean(
                np.abs(average - setpoint) <= 0.5
            ) * 100
        ),

        "cooling_minutes": (
            actions.count("COOL") * control_interval
        ),

        "heating_minutes": (
            actions.count("HEAT") * control_interval
        ),

        "off_minutes": (
            actions.count("OFF") * control_interval
        )

    }


thermostat_metrics = calculate_metrics(
    thermostat_results
)

ai_metrics = calculate_metrics(
    ai_results
)


# ============================================================
# 11. DISPLAY CONTROLLER COMPARISON
# ============================================================

print("\nCONTROLLER PERFORMANCE COMPARISON")

print("=" * 65)

for name, metrics in [

    ("CONVENTIONAL THERMOSTAT", thermostat_metrics),

    ("SPATIAL AI CONTROLLER", ai_metrics)

]:

    print(f"\n{name}")

    print("-" * 50)

    for key, value in metrics.items():

        print(
            f"{key}: {value:.4f}"
        )


# ============================================================
# 12. EVALUATE CLOSED-LOOP PREDICTION ACCURACY
# ============================================================

print("\nAI PREDICTION ACCURACY")

print("=" * 65)

prediction_targets = [

    (
        "Average temperature",
        ai_results["predicted_avg"],
        ai_results["actual_avg"]
    ),

    (
        "Centre temperature",
        ai_results["predicted_center"],
        ai_results["actual_center"]
    ),

    (
        "Spatial temperature variation",
        ai_results["predicted_std"],
        ai_results["actual_std"]
    )

]

for name, predicted, actual in prediction_targets:

    mae = np.mean(
        np.abs(
            np.array(predicted) -
            np.array(actual)
        )
    )

    print(
        f"{name} MAE: {mae:.4f}"
    )


# ============================================================
# 13. AI HVAC ACTION DISTRIBUTION
# ============================================================

print("\nAI HVAC ACTION DISTRIBUTION")

print("=" * 65)

for action in HVAC_ACTIONS:

    count = ai_results["actions"].count(
        action
    )

    print(
        f"{action}: {count} intervals "
        f"({count * control_interval:.4f} minutes)"
    )


# ============================================================
# 14. TEMPERATURE PERFORMANCE GRAPH
# ============================================================

fig1, ax = plt.subplots(
    figsize=(11, 6),
    constrained_layout=True
)

ax.plot(
    thermostat_results["time"],
    thermostat_results["average"],
    label="Thermostat - Average",
    linewidth=2
)

ax.plot(
    ai_results["time"],
    ai_results["average"],
    label="Spatial AI - Average",
    linewidth=2
)

ax.plot(
    thermostat_results["time"],
    thermostat_results["center"],
    linestyle=":",
    label="Thermostat - Centre"
)

ax.plot(
    ai_results["time"],
    ai_results["center"],
    linestyle=":",
    label="Spatial AI - Centre"
)

ax.axhline(
    y=setpoint,
    linestyle="--",
    label="Target Temperature (24°C)"
)

ax.set_title(
    "Spatial AI HVAC vs Conventional Thermostat"
)

ax.set_xlabel("Time (Minutes)")

ax.set_ylabel("Temperature (°C)")

ax.legend()

ax.grid(alpha=0.3)


# ============================================================
# 15. SPATIAL TEMPERATURE DISTRIBUTION
# ============================================================

fig2, axes = plt.subplots(
    1,
    2,
    figsize=(11, 5),
    constrained_layout=True
)

vmin = min(
    np.min(thermostat_results["final_grid"]),
    np.min(ai_results["final_grid"])
)

vmax = max(
    np.max(thermostat_results["final_grid"]),
    np.max(ai_results["final_grid"])
)

for ax, data, title in [

    (
        axes[0],
        thermostat_results["final_grid"],
        "Thermostat-Controlled Room"
    ),

    (
        axes[1],
        ai_results["final_grid"],
        "Spatial AI-Controlled Room"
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
# 16. PREDICTED VS ACTUAL TEMPERATURE GRAPHS
# ============================================================

fig3, axes = plt.subplots(
    1,
    3,
    figsize=(15, 5),
    constrained_layout=True
)

prediction_graphs = [

    (
        "Average Temperature",
        ai_results["predicted_avg"],
        ai_results["actual_avg"]
    ),

    (
        "Centre Temperature",
        ai_results["predicted_center"],
        ai_results["actual_center"]
    ),

    (
        "Spatial Temperature Variation",
        ai_results["predicted_std"],
        ai_results["actual_std"]
    )

]

prediction_times = np.arange(
    control_interval,
    total_time / 60 + 0.001,
    control_interval
)

for ax, (title, predicted, actual) in zip(
    axes,
    prediction_graphs
):

    ax.plot(
        prediction_times,
        actual,
        label="Actual"
    )

    ax.plot(
        prediction_times,
        predicted,
        linestyle="--",
        label="Predicted"
    )

    ax.set_title(title)

    ax.set_xlabel("Time (Minutes)")

    ax.set_ylabel("Temperature (°C)")

    ax.legend()

    ax.grid(alpha=0.3)


# ============================================================
# 17. DISPLAY ALL VISUALIZATIONS
# ============================================================

plt.show()
