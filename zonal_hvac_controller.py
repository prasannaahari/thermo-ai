
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1. ROOM CONFIGURATION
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

hvac_rate = 0.0004

nx = int(Lx / dx) + 1
ny = int(Ly / dy) + 1

rx = alpha * dt / dx**2
ry = alpha * dt / dy**2

number_of_steps = int(total_time / dt)

control_interval = 5
steps_per_interval = int(control_interval * 60 / dt)

total_intervals = int(
    total_time / (control_interval * 60)
)

setpoint = 24.0
deadband = 0.5

if rx + ry > 0.5:
    raise ValueError("Numerical instability detected.")


# ============================================================
# 2. DEFINE NINE INDEPENDENT ZONES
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

        zone_number = row * 3 + col + 1

        zones[zone_number] = (
            row_zones[row],
            col_zones[col]
        )


print("\nROOM CONFIGURATION")
print("=" * 55)

print("Room dimensions:", Lx, "x", Ly, "metres")
print("Grid dimensions:", ny, "x", nx)
print("Total grid points:", nx * ny)
print("Number of independent zones:", len(zones))


# ============================================================
# 3. INITIALIZE ROOM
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
# 4. CALCULATE INDIVIDUAL ZONE TEMPERATURES
# ============================================================

def get_zone_temperatures(T):

    zone_temperatures = {}

    for zone_id, (rows, cols) in zones.items():

        zone_grid = T[np.ix_(rows, cols)]

        zone_temperatures[zone_id] = np.mean(
            zone_grid
        )

    return zone_temperatures


# ============================================================
# 5. CONVENTIONAL THERMOSTAT DECISION
# ============================================================

def thermostat_decision(
    temperature,
    previous_mode
):

    if previous_mode == "COOL":

        if temperature <= setpoint:
            return "OFF"

        return "COOL"

    elif previous_mode == "HEAT":

        if temperature >= setpoint:
            return "OFF"

        return "HEAT"

    else:

        if temperature > setpoint + deadband:
            return "COOL"

        elif temperature < setpoint - deadband:
            return "HEAT"

        return "OFF"


# ============================================================
# 6. FINITE DIFFERENCE SOLVER WITH SPATIAL HVAC
# ============================================================

def advance_temperature(T, hvac_field):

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
                internal_heat_rate
                + hvac_field[1:-1, 1:-1]
            )
        )

        T = T_new

    return T


# ============================================================
# 7. CREATE UNIFORM HVAC FIELD
# ============================================================

def create_uniform_hvac_field(action):

    field = np.zeros((ny, nx))

    if action == "COOL":
        rate = -hvac_rate

    elif action == "HEAT":
        rate = hvac_rate

    else:
        rate = 0.0

    field[1:-1, 1:-1] = rate

    return field


# ============================================================
# 8. SIMULATION RESULT STORAGE
# ============================================================

def create_result_storage(T):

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
        ]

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


# ============================================================
# 9. SCENARIO 1: NO HVAC
# ============================================================

def simulate_no_hvac():

    T = create_room()

    results = create_result_storage(T)

    field = np.zeros((ny, nx))

    for interval in range(total_intervals):

        T = advance_temperature(T, field)

        record_results(
            results,
            T,
            (interval + 1) * control_interval
        )

    return results


# ============================================================
# 10. SCENARIO 2: GLOBAL THERMOSTAT
# ============================================================

def simulate_global_thermostat():

    T = create_room()

    results = create_result_storage(T)

    mode = "OFF"

    actions = []

    for interval in range(total_intervals):

        current_avg = np.mean(T[1:-1, 1:-1])

        mode = thermostat_decision(
            current_avg,
            mode
        )

        actions.append(mode)

        field = create_uniform_hvac_field(mode)

        T = advance_temperature(T, field)

        record_results(
            results,
            T,
            (interval + 1) * control_interval
        )

    results["actions"] = actions

    return results


# ============================================================
# 11. SCENARIO 3: NINE-ZONE THERMOSTAT
# ============================================================

def simulate_zonal_thermostat():

    T = create_room()

    results = create_result_storage(T)

    # Every zone has an independent operating mode

    zone_modes = {
        zone_id: "OFF"
        for zone_id in zones
    }

    action_history = []

    zone_temperature_history = []

    for interval in range(total_intervals):

        # Measure every zone independently

        zone_temperatures = get_zone_temperatures(T)

        # Initialize spatial HVAC field

        hvac_field = np.zeros((ny, nx))

        interval_actions = {}

        # Determine HVAC action for each zone

        for zone_id, temperature in zone_temperatures.items():

            new_mode = thermostat_decision(
                temperature,
                zone_modes[zone_id]
            )

            zone_modes[zone_id] = new_mode

            interval_actions[zone_id] = new_mode

            rows, cols = zones[zone_id]

            if new_mode == "COOL":

                hvac_field[np.ix_(rows, cols)] = -hvac_rate

            elif new_mode == "HEAT":

                hvac_field[np.ix_(rows, cols)] = hvac_rate

            else:

                hvac_field[np.ix_(rows, cols)] = 0.0

        action_history.append(interval_actions)

        zone_temperature_history.append(
            zone_temperatures.copy()
        )

        # Advance the complete room simulation

        T = advance_temperature(
            T,
            hvac_field
        )

        record_results(
            results,
            T,
            (interval + 1) * control_interval
        )

    results["actions"] = action_history

    results["zone_temperature_history"] = (
        zone_temperature_history
    )

    results["final_zone_temperatures"] = (
        get_zone_temperatures(T)
    )

    return results


# ============================================================
# 12. RUN ALL THREE SIMULATIONS
# ============================================================

print("\nRUNNING SIMULATIONS")
print("=" * 55)

print("Scenario 1: No HVAC")

no_hvac = simulate_no_hvac()

print("Completed.")

print("\nScenario 2: Global thermostat")

global_results = simulate_global_thermostat()

print("Completed.")

print("\nScenario 3: Nine-zone thermostat")

zonal_results = simulate_zonal_thermostat()

print("Completed.")


# ============================================================
# 13. PERFORMANCE ANALYSIS
# ============================================================

def calculate_metrics(results):

    average = np.array(results["average"])

    center = np.array(results["center"])

    return {

        "Final average temperature": average[-1],

        "Final centre temperature": center[-1],

        "Mean comfort deviation": np.mean(
            np.abs(average - setpoint)
        ),

        "Mean spatial standard deviation": np.mean(
            results["spatial_std"]
        )

    }


print("\nOVERALL PERFORMANCE")
print("=" * 60)

for name, result in [

    ("NO HVAC", no_hvac),

    ("GLOBAL THERMOSTAT", global_results),

    ("NINE-ZONE THERMOSTAT", zonal_results)

]:

    print("\n", name)

    for metric, value in calculate_metrics(result).items():

        print(f"{metric}: {value:.4f}")


# ============================================================
# 14. INDIVIDUAL ZONE TEMPERATURE RESULTS
# ============================================================

print("\nFINAL TEMPERATURE OF EACH ZONE")
print("=" * 55)

for zone_id, temperature in (
    zonal_results["final_zone_temperatures"].items()
):

    print(
        f"ZONE {zone_id}: {temperature:.4f} °C"
    )


# ============================================================
# 15. ZONAL HVAC OPERATING ANALYSIS
# ============================================================

print("\nZONE HVAC OPERATING ANALYSIS")
print("=" * 55)

for zone_id in zones:

    cooling = sum(
        1
        for actions in zonal_results["actions"]
        if actions[zone_id] == "COOL"
    )

    heating = sum(
        1
        for actions in zonal_results["actions"]
        if actions[zone_id] == "HEAT"
    )

    off = sum(
        1
        for actions in zonal_results["actions"]
        if actions[zone_id] == "OFF"
    )

    print(f"\nZONE {zone_id}")

    print(f"Cooling: {cooling * control_interval} minutes")

    print(f"Heating: {heating * control_interval} minutes")

    print(f"OFF: {off * control_interval} minutes")


# ============================================================
# 16. TEMPERATURE DISTRIBUTION HEATMAPS
# ============================================================

fig1, axes = plt.subplots(
    1,
    3,
    figsize=(15, 5),
    constrained_layout=True
)

temperature_maps = [

    (no_hvac["grid"], "Without HVAC"),

    (global_results["grid"], "Global Thermostat"),

    (zonal_results["grid"], "Nine-Zone Thermostat")

]

vmin = min(
    data.min()
    for data, title in temperature_maps
)

vmax = max(
    data.max()
    for data, title in temperature_maps
)

for ax, (data, title) in zip(
    axes,
    temperature_maps
):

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

fig1.colorbar(
    image,
    ax=axes,
    label="Temperature (°C)",
    shrink=0.85
)


# ============================================================
# 17. AVERAGE TEMPERATURE COMPARISON
# ============================================================

fig2, ax = plt.subplots(
    figsize=(10, 5),
    constrained_layout=True
)

for results, label in [

    (no_hvac, "Without HVAC"),

    (global_results, "Global Thermostat"),

    (zonal_results, "Nine-Zone Thermostat")

]:

    ax.plot(
        results["time"],
        results["average"],
        label=label
    )

ax.axhline(
    setpoint,
    linestyle="--",
    label="Target 24°C"
)

ax.set_title("Average Room Temperature Comparison")

ax.set_xlabel("Time (Minutes)")

ax.set_ylabel("Temperature (°C)")

ax.legend()

ax.grid(alpha=0.3)


# ============================================================
# 18. CENTRE TEMPERATURE COMPARISON
# ============================================================

fig3, ax = plt.subplots(
    figsize=(10, 5),
    constrained_layout=True
)

for results, label in [

    (no_hvac, "Without HVAC"),

    (global_results, "Global Thermostat"),

    (zonal_results, "Nine-Zone Thermostat")

]:

    ax.plot(
        results["time"],
        results["center"],
        label=label
    )

ax.axhline(
    setpoint,
    linestyle="--",
    label="Target 24°C"
)

ax.set_title("Centre Temperature Comparison")

ax.set_xlabel("Time (Minutes)")

ax.set_ylabel("Temperature (°C)")

ax.legend()

ax.grid(alpha=0.3)


# ============================================================
# 19. TEMPERATURE OF ALL NINE ZONES
# ============================================================

fig4, ax = plt.subplots(
    figsize=(11, 6),
    constrained_layout=True
)

zone_times = np.arange(
    1,
    total_intervals + 1
) * control_interval

for zone_id in zones:

    zone_values = [

        record[zone_id]

        for record in (
            zonal_results["zone_temperature_history"]
        )

    ]

    ax.plot(
        zone_times,
        zone_values,
        label=f"Zone {zone_id}"
    )

ax.axhline(
    setpoint,
    linestyle="--",
    label="Target 24°C"
)

ax.set_title("Individual Zone Temperature Progression")

ax.set_xlabel("Time (Minutes)")

ax.set_ylabel("Temperature (°C)")

ax.legend(ncol=3)

ax.grid(alpha=0.3)


# ============================================================
# 20. DISPLAY VISUALIZATIONS
# ============================================================

plt.show()
