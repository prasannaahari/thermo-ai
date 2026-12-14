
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

# Internal heat generation
internal_heat_rate = 0.00008  # Effective °C/second


# ============================================================
# 2. GRID INITIALIZATION
# ============================================================

nx = int(round(Lx / dx)) + 1
ny = int(round(Ly / dy)) + 1

number_of_steps = int(total_time / dt)

print("\nROOM CONFIGURATION")
print("=" * 45)

print(f"Room length: {Lx:.4f} m")
print(f"Room width: {Ly:.4f} m")
print(f"Grid dimensions: {ny} x {nx}")
print(f"Total grid points: {nx * ny}")
print(f"Simulation duration: {total_time / 3600:.4f} hours")


# ============================================================
# 3. STABILITY ANALYSIS
# ============================================================

rx = alpha * dt / dx**2
ry = alpha * dt / dy**2

print("\nSTABILITY ANALYSIS")
print("=" * 45)

print(f"rx: {rx:.4f}")
print(f"ry: {ry:.4f}")

if rx + ry > 0.5:
    raise ValueError(
        "Numerical instability! Reduce the time step."
    )

print("Stability condition satisfied.")


# ============================================================
# 4. COMMON FINITE DIFFERENCE SIMULATION FUNCTION
# ============================================================

def run_simulation(hvac_enabled=False):

    # Initialize temperature grid

    T = np.full(
        (ny, nx),
        initial_temperature,
        dtype=float
    )

    # Apply fixed-temperature boundaries

    T[0, :] = outside_temp
    T[-1, :] = outside_temp
    T[:, 0] = outside_temp
    T[:, -1] = outside_temp

    initial_T = T.copy()

    # Temperature history

    time_history = [0.0]

    avg_history = [
        np.mean(T[1:-1, 1:-1])
    ]

    center_history = [
        T[ny // 2, nx // 2]
    ]

    # HVAC configuration

    setpoint = 24.0
    deadband = 0.5

    hvac_rate = 0.0004

    hvac_mode = "OFF"

    hvac_modes = []

    # ========================================================
    # 5. TIME-DEPENDENT SIMULATION
    # ========================================================

    for step in range(number_of_steps):

        current_avg = np.mean(
            T[1:-1, 1:-1]
        )

        hvac_action = 0.0

        # ----------------------------------------------------
        # THERMOSTAT CONTROL
        # ----------------------------------------------------

        if hvac_enabled:

            if current_avg > setpoint + deadband:
                hvac_mode = "COOL"

            elif current_avg < setpoint - deadband:
                hvac_mode = "HEAT"

            elif hvac_mode == "COOL" and current_avg <= setpoint:
                hvac_mode = "OFF"

            elif hvac_mode == "HEAT" and current_avg >= setpoint:
                hvac_mode = "OFF"

            # Convert HVAC mode into effective heat source

            if hvac_mode == "COOL":
                hvac_action = -hvac_rate

            elif hvac_mode == "HEAT":
                hvac_action = hvac_rate

        else:
            hvac_mode = "OFF"

        hvac_modes.append(hvac_mode)

        # ----------------------------------------------------
        # FINITE DIFFERENCE CALCULATION
        # ----------------------------------------------------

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

            # Internal heat + HVAC effect

            + dt * (
                internal_heat_rate + hvac_action
            )
        )

        # Update temperature grid

        T = T_new

        # ----------------------------------------------------
        # RECORD RESULTS
        # ----------------------------------------------------

        time_history.append(
            (step + 1) * dt / 60
        )

        avg_history.append(
            np.mean(T[1:-1, 1:-1])
        )

        center_history.append(
            T[ny // 2, nx // 2]
        )

    return (
        initial_T,
        T,
        time_history,
        avg_history,
        center_history,
        hvac_modes
    )


# ============================================================
# 6. RUN TWO SIMULATION SCENARIOS
# ============================================================

# Scenario 1: Without HVAC

(
    initial_T,
    T_no_hvac,
    time_history,
    avg_no_hvac,
    center_no_hvac,
    modes_no_hvac
) = run_simulation(hvac_enabled=False)


# Scenario 2: With thermostat-controlled HVAC

(
    _,
    T_hvac,
    _,
    avg_hvac,
    center_hvac,
    hvac_modes
) = run_simulation(hvac_enabled=True)


# ============================================================
# 7. PERFORMANCE RESULTS
# ============================================================

setpoint = 24.0

print("\nSIMULATION RESULTS")
print("=" * 55)

print("\nWITHOUT HVAC")
print("-" * 40)

print(
    f"Final average temperature: "
    f"{avg_no_hvac[-1]:.4f} °C"
)

print(
    f"Final centre temperature: "
    f"{center_no_hvac[-1]:.4f} °C"
)

print(
    f"Minimum temperature: "
    f"{np.min(T_no_hvac):.4f} °C"
)

print(
    f"Maximum temperature: "
    f"{np.max(T_no_hvac):.4f} °C"
)


print("\nWITH THERMOSTAT HVAC")
print("-" * 40)

print(f"Target temperature: {setpoint:.4f} °C")

print(
    f"Final average temperature: "
    f"{avg_hvac[-1]:.4f} °C"
)

print(
    f"Final centre temperature: "
    f"{center_hvac[-1]:.4f} °C"
)

print(
    f"Minimum temperature: "
    f"{np.min(T_hvac):.4f} °C"
)

print(
    f"Maximum temperature: "
    f"{np.max(T_hvac):.4f} °C"
)


# HVAC operating duration

cooling_minutes = (
    hvac_modes.count("COOL") * dt / 60
)

heating_minutes = (
    hvac_modes.count("HEAT") * dt / 60
)

off_minutes = (
    hvac_modes.count("OFF") * dt / 60
)

print("\nHVAC OPERATING ANALYSIS")
print("-" * 40)

print(f"Cooling duration: {cooling_minutes:.4f} minutes")
print(f"Heating duration: {heating_minutes:.4f} minutes")
print(f"OFF duration: {off_minutes:.4f} minutes")


# ============================================================
# 8. TEMPERATURE DISTRIBUTION HEATMAPS
# ============================================================

fig1, axes = plt.subplots(
    1,
    3,
    figsize=(16, 5),
    constrained_layout=True
)

color_min = outside_temp

color_max = max(
    initial_temperature,
    np.max(T_no_hvac),
    np.max(T_hvac)
)

heatmaps = [
    initial_T,
    T_no_hvac,
    T_hvac
]

titles = [
    "Initial Temperature\nDistribution",
    "After 2 Hours\nWithout HVAC",
    "After 2 Hours\nWith HVAC"
]

for ax, data, title in zip(
    axes,
    heatmaps,
    titles
):

    image = ax.imshow(
        data,
        origin="lower",
        extent=[0, Lx, 0, Ly],
        aspect="equal",
        cmap="inferno",
        vmin=color_min,
        vmax=color_max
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
# 9. HVAC VS NON-HVAC TEMPERATURE COMPARISON
# ============================================================

fig2, ax = plt.subplots(
    figsize=(11, 6),
    constrained_layout=True
)

# Average temperature without HVAC

ax.plot(
    time_history,
    avg_no_hvac,
    label="Average - Without HVAC",
    linewidth=2
)

# Average temperature with HVAC

ax.plot(
    time_history,
    avg_hvac,
    label="Average - With HVAC",
    linewidth=2
)

# Centre temperature without HVAC

ax.plot(
    time_history,
    center_no_hvac,
    label="Centre - Without HVAC",
    linestyle=":"
)

# Centre temperature with HVAC

ax.plot(
    time_history,
    center_hvac,
    label="Centre - With HVAC",
    linestyle=":"
)

# Target temperature

ax.axhline(
    y=setpoint,
    linestyle="--",
    label="Target Temperature (24°C)"
)

ax.set_title(
    "Smart Building Temperature Control Performance"
)

ax.set_xlabel("Time (Minutes)")
ax.set_ylabel("Temperature (°C)")

ax.legend()
ax.grid(True, alpha=0.3)


# ============================================================
# 10. DISPLAY VISUALIZATIONS
# ============================================================

plt.show()
