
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

# Stability check

if rx + ry > 0.5:
    raise ValueError("Unstable simulation!")


# ============================================================
# 2. INITIAL TEMPERATURE GRID
# ============================================================

def create_room():

    T = np.full(
        (ny, nx),
        initial_temperature,
        dtype=float
    )

    # Fixed-temperature boundaries

    T[0, :] = outside_temp
    T[-1, :] = outside_temp
    T[:, 0] = outside_temp
    T[:, -1] = outside_temp

    return T


# ============================================================
# 3. DIVIDE ROOM INTO NINE ZONES
# ============================================================

row_zones = np.array_split(
    np.arange(1, ny - 1),
    3
)

col_zones = np.array_split(
    np.arange(1, nx - 1),
    3
)

# Each zone receives its own HVAC heat-source field.

hvac_fields = {}

for row in range(3):

    for col in range(3):

        zone_number = row * 3 + col + 1

        hvac_fields[zone_number] = np.zeros(
            (ny, nx)
        )

# Apply cooling only to central zone (Zone 5).

center_rows = row_zones[1]
center_cols = col_zones[1]

hvac_fields[5][
    np.ix_(center_rows, center_cols)
] = -hvac_rate


# ============================================================
# 4. CREATE UNIFORM HVAC FIELD
# ============================================================

uniform_hvac = np.zeros((ny, nx))

uniform_hvac[1:-1, 1:-1] = -hvac_rate


# ============================================================
# 5. FINITE DIFFERENCE SOLVER
# ============================================================

def simulate_room(hvac_field):

    T = create_room()

    avg_history = [
        np.mean(T[1:-1, 1:-1])
    ]

    center_history = [
        T[ny // 2, nx // 2]
    ]

    for step in range(number_of_steps):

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

        avg_history.append(
            np.mean(T[1:-1, 1:-1])
        )

        center_history.append(
            T[ny // 2, nx // 2]
        )

    return T, avg_history, center_history


# ============================================================
# 6. RUN THREE SIMULATION SCENARIOS
# ============================================================

no_hvac_field = np.zeros((ny, nx))

print("\nRUNNING NO-HVAC SIMULATION")

T_no_hvac, avg_no_hvac, center_no_hvac = (
    simulate_room(no_hvac_field)
)

print("Completed.")

print("\nRUNNING UNIFORM HVAC SIMULATION")

T_uniform, avg_uniform, center_uniform = (
    simulate_room(uniform_hvac)
)

print("Completed.")

print("\nRUNNING CENTRAL ZONE HVAC SIMULATION")

T_zonal, avg_zonal, center_zonal = (
    simulate_room(hvac_fields[5])
)

print("Completed.")


# ============================================================
# 7. DISPLAY TEMPERATURE RESULTS
# ============================================================

print("\nZONAL HVAC PERFORMANCE")
print("=" * 55)

scenarios = {

    "NO HVAC": T_no_hvac,

    "UNIFORM HVAC": T_uniform,

    "CENTRAL ZONE HVAC": T_zonal

}

for name, T in scenarios.items():

    print(f"\n{name}")

    print("-" * 35)

    print(
        "Average temperature:",
        f"{np.mean(T[1:-1, 1:-1]):.4f} °C"
    )

    print(
        "Centre temperature:",
        f"{T[ny // 2, nx // 2]:.4f} °C"
    )


# ============================================================
# 8. FINAL TEMPERATURE DISTRIBUTION
# ============================================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(15, 5),
    constrained_layout=True
)

temperature_maps = [

    (T_no_hvac, "Without HVAC"),

    (T_uniform, "Uniform HVAC"),

    (T_zonal, "Central Zone HVAC")

]

vmin = min(
    T_no_hvac.min(),
    T_uniform.min(),
    T_zonal.min()
)

vmax = max(
    T_no_hvac.max(),
    T_uniform.max(),
    T_zonal.max()
)

for ax, (temperature, title) in zip(
    axes,
    temperature_maps
):

    image = ax.imshow(
        temperature,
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

fig.colorbar(
    image,
    ax=axes,
    label="Temperature (°C)",
    shrink=0.85
)


# ============================================================
# 9. TEMPERATURE PROGRESSION
# ============================================================

time_minutes = np.arange(
    number_of_steps + 1
) * dt / 60

fig2, axes = plt.subplots(
    1,
    2,
    figsize=(12, 5),
    constrained_layout=True
)

# Average temperature

axes[0].plot(
    time_minutes,
    avg_no_hvac,
    label="Without HVAC"
)

axes[0].plot(
    time_minutes,
    avg_uniform,
    label="Uniform HVAC"
)

axes[0].plot(
    time_minutes,
    avg_zonal,
    label="Central Zone HVAC"
)

axes[0].set_title("Average Room Temperature")

axes[0].set_xlabel("Time (Minutes)")
axes[0].set_ylabel("Temperature (°C)")

axes[0].legend()
axes[0].grid(alpha=0.3)


# Centre temperature

axes[1].plot(
    time_minutes,
    center_no_hvac,
    label="Without HVAC"
)

axes[1].plot(
    time_minutes,
    center_uniform,
    label="Uniform HVAC"
)

axes[1].plot(
    time_minutes,
    center_zonal,
    label="Central Zone HVAC"
)

axes[1].set_title("Centre Temperature")

axes[1].set_xlabel("Time (Minutes)")
axes[1].set_ylabel("Temperature (°C)")

axes[1].legend()
axes[1].grid(alpha=0.3)


# ============================================================
# 10. DISPLAY VISUALIZATIONS
# ============================================================

plt.show()
