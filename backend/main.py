
import os
import time
from pathlib import Path
from functools import wraps

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# ============================================================
# 1. INITIALIZE FASTAPI
# ============================================================

app = FastAPI(
    title="Smart Building Temperature Prediction API",
    description=(
        "Finite Difference Method and AI-based temperature "
        "prediction and zonal HVAC control for smart buildings."
    ),
    version="1.3.0",
)


# ============================================================
# 2. CORS CONFIGURATION
# ============================================================

# Production frontend and local development origins.
allowed_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "https://thermo-ai-one.vercel.app",
]

# Optional comma-separated list for custom domains.
extra_frontend_urls = os.getenv("FRONTEND_URL", "")
allowed_origins.extend(
    url.strip().rstrip("/")
    for url in extra_frontend_urls.split(",")
    if url.strip()
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    # Supports Vercel preview deployment URLs.
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# 3. LOAD THE NINE TRAINED ZONAL AI MODELS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Production environment variables:
# MODEL_REPO_ID = "your-huggingface-username/thermo-ai-model"
# MODEL_FILENAME = "zonal_temperature_predictor_v3.joblib"
# HF_TOKEN = token only if the Hugging Face repository is private
# HF_HOME = optional cache directory

MODEL_FILENAME = os.getenv(
    "MODEL_FILENAME",
    "zonal_temperature_predictor_v3.joblib",
)
MODEL_REPO_ID = os.getenv("MODEL_REPO_ID", "").strip()
HF_TOKEN = os.getenv("HF_TOKEN") or None

LOCAL_MODEL_PATH = Path(
    os.getenv(
        "MODEL_LOCAL_PATH",
        str(PROJECT_ROOT / MODEL_FILENAME),
    )
)

MODEL_PATH = None
MODEL_SOURCE = "not configured"

models = {}
feature_map = {}
model_load_error = None


def resolve_model_path():
    """Download the model from Hugging Face or use the local copy."""

    if MODEL_REPO_ID:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as error:
            raise RuntimeError(
                "huggingface_hub is required when MODEL_REPO_ID is set. "
                "Add huggingface_hub to requirements.txt."
            ) from error

        print(
            f"Downloading {MODEL_FILENAME} from "
            f"Hugging Face repository {MODEL_REPO_ID}..."
        )

        downloaded_path = hf_hub_download(
            repo_id=MODEL_REPO_ID,
            filename=MODEL_FILENAME,
            token=HF_TOKEN,
            cache_dir=os.getenv("HF_HOME") or None,
        )
        return Path(downloaded_path), "huggingface"

    if LOCAL_MODEL_PATH.is_file():
        return LOCAL_MODEL_PATH, "local"

    raise FileNotFoundError(
        "AI model file not found. Configure MODEL_REPO_ID and "
        "MODEL_FILENAME for Hugging Face deployment, or provide "
        f"the model locally at: {LOCAL_MODEL_PATH}"
    )


try:
    MODEL_PATH, MODEL_SOURCE = resolve_model_path()

    print(f"Loading AI model bundle from: {MODEL_PATH}")
    bundle = joblib.load(MODEL_PATH)

    models = bundle["models"]
    feature_map = bundle["features"]

    expected_zone_ids = set(range(1, 10))

    if len(models) != 9 or len(feature_map) != 9:
        raise ValueError(
            "Expected nine independently trained zonal models."
        )

    if set(models.keys()) != expected_zone_ids:
        raise ValueError("Model IDs must be exactly 1 through 9.")

    if set(feature_map.keys()) != expected_zone_ids:
        raise ValueError(
            "Feature-map IDs must be exactly 1 through 9."
        )

    for model in models.values():
        model.set_params(n_jobs=1)

    print("\nNINE ZONAL AI MODELS LOADED SUCCESSFULLY")
    print(f"Model source: {MODEL_SOURCE}")

except Exception as error:
    model_load_error = str(error)
    models = {}
    feature_map = {}

    print("\nWARNING: AI MODELS COULD NOT BE LOADED")
    print(model_load_error)


# ============================================================
# 4. ROOM AND FDM CONFIGURATION
# ============================================================

ROOM_LENGTH = 5.0
ROOM_WIDTH = 4.0

DX = 0.25
DY = 0.25

ALPHA = 2.2e-5
TIME_STEP_SECONDS = 60

NX = int(ROOM_LENGTH / DX) + 1
NY = int(ROOM_WIDTH / DY) + 1

RX = ALPHA * TIME_STEP_SECONDS / DX**2
RY = ALPHA * TIME_STEP_SECONDS / DY**2

CONTROL_INTERVAL_MINUTES = 5

STEPS_PER_CONTROL_INTERVAL = int(
    CONTROL_INTERVAL_MINUTES * 60
    / TIME_STEP_SECONDS
)

HVAC_ACTIONS = {
    "COOL": -0.0004,
    "OFF": 0.0,
    "HEAT": 0.0004,
}

# Illustrative electrical power assumptions.
# These are not measured HVAC equipment ratings.

COOLING_POWER_KW_PER_ZONE = 0.35
HEATING_POWER_KW_PER_ZONE = 0.35

# Global objective weights

UNIFORMITY_WEIGHT = 0.15
WORST_ZONE_WEIGHT = 0.10
ENERGY_PENALTY = 0.05
SWITCHING_PENALTY = 0.01

COORDINATE_DESCENT_PASSES = 3

if RX + RY > 0.5:
    raise RuntimeError(
        "The configured explicit FDM scheme is unstable."
    )


def single_native_thread(function):
    """Limit native numeric-library threads during tiny-batch inference."""

    @wraps(function)
    def wrapper(*args, **kwargs):
        with threadpool_limits(limits=1):
            return function(*args, **kwargs)

    return wrapper




# ============================================================
# 5. DIVIDE THE ROOM INTO NINE ZONES
# ============================================================

ROW_ZONES = np.array_split(
    np.arange(1, NY - 1), 3
)

COL_ZONES = np.array_split(
    np.arange(1, NX - 1), 3
)

ZONES = {}

for row in range(3):
    for col in range(3):

        zone_id = row * 3 + col + 1

        ZONES[zone_id] = (
            ROW_ZONES[row],
            COL_ZONES[col]
        )


# ============================================================
# 6. BUILD ACTION DEPENDENCIES
# ============================================================

# A zone's HVAC rate is used only by its own model
# and the models of its direct neighbouring zones.
#
# Therefore, changing one zone's HVAC action does not
# require recalculating all nine model predictions.

ACTION_DEPENDENCIES = {}

for changed_zone_id in ZONES:

    changed_feature = (
        f"zone_{changed_zone_id}_hvac_rate"
    )

    affected_models = [

        model_zone_id

        for model_zone_id, selected_features
        in feature_map.items()

        if changed_feature in selected_features
    ]

    # Fallback for unexpected feature-map configurations.

    if not affected_models:
        affected_models = list(ZONES)

    ACTION_DEPENDENCIES[changed_zone_id] = tuple(
        affected_models
    )


if feature_map:

    print("\nACTION-DEPENDENCY CACHE INITIALIZED")

    print(
        "Affected models per zone action:",
        {
            zone_id: len(model_ids)
            for zone_id, model_ids
            in ACTION_DEPENDENCIES.items()
        }
    )


# ============================================================
# 7. REQUEST MODELS
# ============================================================

class SimulationRequest(BaseModel):

    initial_temperature: float = Field(
        default=28.0,
        ge=-20,
        le=60
    )

    outside_temperature: float = Field(
        default=20.0,
        ge=-30,
        le=60
    )

    duration_minutes: int = Field(
        default=120,
        ge=1,
        le=720
    )

    internal_heat_rate: float = Field(
        default=0.00008,
        ge=0,
        le=0.001
    )


class ZoneInput(BaseModel):

    zone_id: int = Field(
        ge=1,
        le=9
    )

    avg_temperature: float

    spatial_std: float = Field(
        ge=0
    )

    hvac_rate: float

    heat_rate: float = Field(
        ge=0
    )

    top_edge_temperature: float

    bottom_edge_temperature: float

    left_edge_temperature: float

    right_edge_temperature: float


class ZonalPredictionRequest(BaseModel):

    outside_temperature: float = Field(
        ge=-30,
        le=60
    )

    zones: list[ZoneInput] = Field(
        min_length=9,
        max_length=9
    )


class ControlRequest(BaseModel):

    initial_temperature: float = Field(
        default=28.0,
        ge=-20,
        le=60
    )

    outside_temperature: float = Field(
        default=20.0,
        ge=-30,
        le=60
    )

    duration_minutes: int = Field(
        default=120,
        ge=5,
        le=720
    )

    setpoint: float = Field(
        default=24.0,
        ge=10,
        le=35
    )

    internal_heat_rate: float = Field(
        default=0.00008,
        ge=0,
        le=0.001
    )

    # Optional individual heat rates for all nine zones.

    zone_heat_rates: list[float] | None = Field(
        default=None,
        min_length=9,
        max_length=9
    )


# ============================================================
# 8. BASIC ENDPOINTS
# ============================================================

@app.get("/")
def home():

    return {
        "message": "Smart Building Temperature Prediction API",
        "status": "running",
        "version": "1.3.0"
    }


@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "application": "Smart Building",
        "backend": "FastAPI"
    }


@app.get("/model-health")
def model_health():

    if model_load_error:

        return {
            "status": "unavailable",
            "error": model_load_error
        }

    return {
        "status": "loaded",
        "number_of_models": len(models),
        "prediction_horizon_minutes": (
            CONTROL_INTERVAL_MINUTES
        ),
        "model_file": MODEL_FILENAME,
        "model_source": MODEL_SOURCE
    }


# ============================================================
# 9. FDM TEMPERATURE SIMULATION
# ============================================================

@app.post("/simulate")
def simulate_temperature(request: SimulationRequest):

    T = np.full(
        (NY, NX),
        request.initial_temperature,
        dtype=float
    )

    outside_temp = request.outside_temperature

    # Boundary conditions

    T[0, :] = outside_temp
    T[-1, :] = outside_temp
    T[:, 0] = outside_temp
    T[:, -1] = outside_temp

    initial_T = T.copy()

    average_history = [
        float(np.mean(T[1:-1, 1:-1]))
    ]

    center_history = [
        float(T[NY // 2, NX // 2])
    ]

    time_history = [0]

    # FDM time iteration

    for step in range(request.duration_minutes):

        T_new = T.copy()

        T_new[1:-1, 1:-1] = (

            T[1:-1, 1:-1]

            + RX * (
                T[1:-1, 2:]
                - 2 * T[1:-1, 1:-1]
                + T[1:-1, :-2]
            )

            + RY * (
                T[2:, 1:-1]
                - 2 * T[1:-1, 1:-1]
                + T[:-2, 1:-1]
            )

            + TIME_STEP_SECONDS
            * request.internal_heat_rate

        )

        T = T_new

        average_history.append(
            float(np.mean(T[1:-1, 1:-1]))
        )

        center_history.append(
            float(T[NY // 2, NX // 2])
        )

        time_history.append(step + 1)

    return {

        "status": "success",

        "parameters": {

            "room_length_m": ROOM_LENGTH,

            "room_width_m": ROOM_WIDTH,

            "initial_temperature_c": (
                request.initial_temperature
            ),

            "outside_temperature_c": outside_temp,

            "duration_minutes": request.duration_minutes,

            "internal_heat_rate": request.internal_heat_rate

        },

        "grid": {

            "rows": NY,

            "columns": NX,

            "total_points": NX * NY

        },

        "stability": {

            "rx": round(RX, 6),

            "ry": round(RY, 6),

            "stable": True

        },

        "time_minutes": time_history,

        "average_temperature_c": [
            round(x, 4)
            for x in average_history
        ],

        "center_temperature_c": [
            round(x, 4)
            for x in center_history
        ],

        "initial_temperature_grid_c": np.round(
            initial_T, 4
        ).tolist(),

        "final_temperature_grid_c": np.round(
            T, 4
        ).tolist(),

        "final_average_temperature_c": round(
            float(np.mean(T[1:-1, 1:-1])), 4
        ),

        "final_center_temperature_c": round(
            float(T[NY // 2, NX // 2]), 4
        )

    }


# ============================================================
# 10. AI ZONAL PREDICTION ENDPOINT
# ============================================================

@app.post("/predict")
def predict_zonal_temperature(
    request: ZonalPredictionRequest
):

    if model_load_error:

        raise HTTPException(
            status_code=503,
            detail=f"AI models unavailable: {model_load_error}"
        )

    zone_ids = [
        zone.zone_id
        for zone in request.zones
    ]

    if len(set(zone_ids)) != 9:

        raise HTTPException(
            status_code=422,
            detail="Each zone ID must appear exactly once."
        )

    if set(zone_ids) != set(range(1, 10)):

        raise HTTPException(
            status_code=422,
            detail="Zone IDs must range from 1 to 9."
        )

    zone_data = {
        zone.zone_id: zone
        for zone in request.zones
    }

    all_features = {
        "outside_temp": request.outside_temperature
    }

    for zone_id in range(1, 10):

        zone = zone_data[zone_id]

        all_features[
            f"zone_{zone_id}_avg_now"
        ] = zone.avg_temperature

        all_features[
            f"zone_{zone_id}_std_now"
        ] = zone.spatial_std

        all_features[
            f"zone_{zone_id}_hvac_rate"
        ] = zone.hvac_rate

        all_features[
            f"zone_{zone_id}_heat_rate"
        ] = zone.heat_rate

        all_features[
            f"zone_{zone_id}_top_edge"
        ] = zone.top_edge_temperature

        all_features[
            f"zone_{zone_id}_bottom_edge"
        ] = zone.bottom_edge_temperature

        all_features[
            f"zone_{zone_id}_left_edge"
        ] = zone.left_edge_temperature

        all_features[
            f"zone_{zone_id}_right_edge"
        ] = zone.right_edge_temperature

    predictions = {}

    for zone_id in range(1, 10):

        selected_features = feature_map[zone_id]

        input_row = {
            feature: all_features[feature]
            for feature in selected_features
        }

        input_df = pd.DataFrame(
            [input_row],
            columns=selected_features
        )

        predicted_temperature = (
            models[zone_id].predict(input_df)[0]
        )

        predictions[
            f"zone_{zone_id}"
        ] = round(
            float(predicted_temperature), 4
        )

    return {

        "status": "success",

        "model": "Nine Independent Random Forest Models",

        "prediction_horizon_minutes": (
            CONTROL_INTERVAL_MINUTES
        ),

        "number_of_zones": 9,

        "predictions": predictions

    }


# ============================================================
# 11. ROOM AND ZONE HELPER FUNCTIONS
# ============================================================

def create_room(
    initial_temperature,
    outside_temperature
):

    T = np.full(
        (NY, NX),
        initial_temperature,
        dtype=float
    )

    T[0, :] = outside_temperature
    T[-1, :] = outside_temperature
    T[:, 0] = outside_temperature
    T[:, -1] = outside_temperature

    return T


def get_zone_temperatures(T):

    result = {}

    for zone_id, (rows, cols) in ZONES.items():

        zone_grid = T[np.ix_(rows, cols)]

        result[zone_id] = float(
            np.mean(zone_grid)
        )

    return result


def extract_all_zone_features(
    T,
    zone_hvac_rates,
    zone_heat_rates,
    outside_temperature
):

    values = {
        "outside_temp": outside_temperature
    }

    for zone_id, (rows, cols) in ZONES.items():

        zone_grid = T[np.ix_(rows, cols)]

        values[
            f"zone_{zone_id}_avg_now"
        ] = float(np.mean(zone_grid))

        values[
            f"zone_{zone_id}_std_now"
        ] = float(np.std(zone_grid))

        values[
            f"zone_{zone_id}_hvac_rate"
        ] = float(zone_hvac_rates[zone_id])

        values[
            f"zone_{zone_id}_heat_rate"
        ] = float(zone_heat_rates[zone_id])

        values[
            f"zone_{zone_id}_top_edge"
        ] = float(np.mean(zone_grid[0, :]))

        values[
            f"zone_{zone_id}_bottom_edge"
        ] = float(np.mean(zone_grid[-1, :]))

        values[
            f"zone_{zone_id}_left_edge"
        ] = float(np.mean(zone_grid[:, 0]))

        values[
            f"zone_{zone_id}_right_edge"
        ] = float(np.mean(zone_grid[:, -1]))

    return values


def predict_all_zones(
    T,
    zone_hvac_rates,
    zone_heat_rates,
    outside_temperature,
    profile=None,
):
    """Predict all zones and optionally collect inference timings."""

    feature_started = time.perf_counter()
    all_features = extract_all_zone_features(
        T,
        zone_hvac_rates,
        zone_heat_rates,
        outside_temperature
    )
    if profile is not None:
        profile["feature_preparation_seconds"] += (
            time.perf_counter() - feature_started
        )

    predictions = {}

    for zone_id in ZONES:
        selected_features = feature_map[zone_id]

        feature_started = time.perf_counter()
        input_row = {
            feature: all_features[feature]
            for feature in selected_features
        }
        input_df = pd.DataFrame(
            [input_row],
            columns=selected_features
        )
        if profile is not None:
            profile["feature_preparation_seconds"] += (
                time.perf_counter() - feature_started
            )

        prediction_started = time.perf_counter()
        predicted = models[zone_id].predict(input_df)[0]
        if profile is not None:
            profile["model_prediction_seconds"] += (
                time.perf_counter() - prediction_started
            )
            profile["model_predict_calls"] += 1

        predictions[zone_id] = float(predicted)

    return predictions


# ============================================================
# 12. HVAC ACTION HELPERS
# ============================================================

def get_hvac_rates(actions):

    return {
        zone_id: HVAC_ACTIONS[actions[zone_id]]
        for zone_id in ZONES
    }


def create_spatial_field(zone_values):

    field = np.zeros(
        (NY, NX),
        dtype=float
    )

    for zone_id, (rows, cols) in ZONES.items():

        field[np.ix_(rows, cols)] = (
            zone_values[zone_id]
        )

    return field


# ============================================================
# 13. GLOBAL OBJECTIVE FUNCTION
# ============================================================

def calculate_global_score(
    predictions,
    actions,
    previous_actions,
    setpoint
):

    predicted_values = np.array(
        [
            predictions[zone_id]
            for zone_id in ZONES
        ],
        dtype=float
    )

    # Comfort error

    comfort_cost = np.mean(
        (predicted_values - setpoint) ** 2
    )

    # Temperature uniformity

    uniformity_cost = np.var(
        predicted_values
    )

    # Worst-zone deviation

    worst_zone_cost = np.max(
        (predicted_values - setpoint) ** 2
    )

    # HVAC activation cost

    active_fraction = np.mean([
        actions[zone_id] != "OFF"
        for zone_id in ZONES
    ])

    operating_cost = (
        ENERGY_PENALTY * active_fraction
    )

    # Switching cost

    switch_fraction = np.mean([
        actions[zone_id] != previous_actions[zone_id]
        for zone_id in ZONES
    ])

    switch_cost = (
        SWITCHING_PENALTY * switch_fraction
    )

    total_score = (

        comfort_cost

        + UNIFORMITY_WEIGHT * uniformity_cost

        + WORST_ZONE_WEIGHT * worst_zone_cost

        + operating_cost

        + switch_cost

    )

    return float(total_score)


# ============================================================
# 14. OPTIMIZED PREDICTION CACHING
# ============================================================

def predict_affected_models_for_action_candidates(
    T,
    candidate_actions,
    zone_heat_rates,
    outside_temperature,
    affected_model_ids,
    current_predictions,
    profile=None,
):
    """Predict candidate actions while reusing temperature-only features."""

    # All candidate actions share the same temperature field and internal
    # heat rates. Only HVAC-rate features differ between candidates.
    feature_started = time.perf_counter()
    reference_rates = get_hvac_rates(candidate_actions[0])
    reference_features = extract_all_zone_features(
        T,
        reference_rates,
        zone_heat_rates,
        outside_temperature
    )

    candidate_feature_values = []
    for actions in candidate_actions:
        candidate_features = reference_features.copy()
        for zone_id in ZONES:
            candidate_rate = HVAC_ACTIONS[actions[zone_id]]
            if candidate_rate != reference_rates[zone_id]:
                candidate_features[
                    f"zone_{zone_id}_hvac_rate"
                ] = candidate_rate
        candidate_feature_values.append(candidate_features)

    candidate_predictions = [
        current_predictions.copy()
        for _ in candidate_actions
    ]

    if profile is not None:
        profile["feature_preparation_seconds"] += (
            time.perf_counter() - feature_started
        )
        profile["candidate_batches"] += 1

    for model_zone_id in affected_model_ids:
        selected_features = feature_map[model_zone_id]

        feature_started = time.perf_counter()
        input_rows = [
            {
                feature: feature_values[feature]
                for feature in selected_features
            }
            for feature_values in candidate_feature_values
        ]
        input_df = pd.DataFrame(
            input_rows,
            columns=selected_features
        )
        if profile is not None:
            profile["feature_preparation_seconds"] += (
                time.perf_counter() - feature_started
            )

        prediction_started = time.perf_counter()
        predicted_values = models[model_zone_id].predict(input_df)
        if profile is not None:
            profile["model_prediction_seconds"] += (
                time.perf_counter() - prediction_started
            )
            profile["model_predict_calls"] += 1

        for candidate_index, predicted_temperature in enumerate(predicted_values):
            candidate_predictions[candidate_index][model_zone_id] = float(
                predicted_temperature
            )

    return candidate_predictions


# ============================================================
# 15. GLOBAL AI DECISION - OPTIMIZED
# ============================================================

@single_native_thread
def global_ai_decision(
    T,
    zone_heat_rates,
    previous_actions,
    outside_temperature,
    setpoint,
    profile=None,
):
    """Run coordinate descent with exact convergence stopping and profiling."""

    if profile is None:
        profile = {
            "feature_preparation_seconds": 0.0,
            "model_prediction_seconds": 0.0,
            "objective_scoring_seconds": 0.0,
            "model_predict_calls": 0,
            "candidate_batches": 0,
            "passes_used": 0,
        }

    selected_actions = previous_actions.copy()

    current_predictions = predict_all_zones(
        T,
        get_hvac_rates(selected_actions),
        zone_heat_rates,
        outside_temperature,
        profile=profile,
    )

    score_started = time.perf_counter()
    final_score = calculate_global_score(
        current_predictions,
        selected_actions,
        previous_actions,
        setpoint
    )
    profile["objective_scoring_seconds"] += (
        time.perf_counter() - score_started
    )

    # Coordinate descent. If a complete pass changes no action, the
    # next pass would repeat the same deterministic candidates and scores.
    # Stopping here therefore preserves the converged result exactly.
    for _ in range(COORDINATE_DESCENT_PASSES):
        profile["passes_used"] += 1
        actions_changed_in_pass = False

        for zone_id in ZONES:
            action_before = selected_actions[zone_id]

            trial_action_sets = []
            for action_name in HVAC_ACTIONS:
                trial_actions = selected_actions.copy()
                trial_actions[zone_id] = action_name
                trial_action_sets.append(trial_actions)

            affected_model_ids = ACTION_DEPENDENCIES[zone_id]

            predictions_by_candidate = (
                predict_affected_models_for_action_candidates(
                    T,
                    trial_action_sets,
                    zone_heat_rates,
                    outside_temperature,
                    affected_model_ids,
                    current_predictions,
                    profile=profile,
                )
            )

            candidate_scores = []
            for index in range(len(trial_action_sets)):
                score_started = time.perf_counter()
                score = calculate_global_score(
                    predictions_by_candidate[index],
                    trial_action_sets[index],
                    previous_actions,
                    setpoint
                )
                profile["objective_scoring_seconds"] += (
                    time.perf_counter() - score_started
                )
                candidate_scores.append(score)

            best_index = int(np.argmin(candidate_scores))
            selected_actions = trial_action_sets[best_index]
            current_predictions = predictions_by_candidate[best_index]
            final_score = candidate_scores[best_index]

            if selected_actions[zone_id] != action_before:
                actions_changed_in_pass = True

        if not actions_changed_in_pass:
            break

    return selected_actions, current_predictions, float(final_score)


# ============================================================
# 16. CONVENTIONAL THERMOSTAT DECISION
# ============================================================

def thermostat_decision(
    temperature,
    previous_mode,
    setpoint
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
# 17. FDM SOLVER FOR HVAC CONTROL
# ============================================================

def advance_temperature(
    T,
    heat_field,
    hvac_field
):

    current = T.copy()

    for _ in range(STEPS_PER_CONTROL_INTERVAL):

        updated = current.copy()

        updated[1:-1, 1:-1] = (

            current[1:-1, 1:-1]

            + RX * (
                current[1:-1, 2:]
                - 2 * current[1:-1, 1:-1]
                + current[1:-1, :-2]
            )

            + RY * (
                current[2:, 1:-1]
                - 2 * current[1:-1, 1:-1]
                + current[:-2, 1:-1]
            )

            + TIME_STEP_SECONDS * (
                heat_field[1:-1, 1:-1]
                + hvac_field[1:-1, 1:-1]
            )

        )

        current = updated

    return current


# ============================================================
# 18. STORE SIMULATION RESULTS
# ============================================================

def initialize_controller_results(T):

    return {

        "initial_grid": T.copy(),

        "grid": T.copy(),

        "time": [0],

        "average": [
            float(np.mean(T[1:-1, 1:-1]))
        ],

        "center": [
            float(T[NY // 2, NX // 2])
        ],

        "spatial_std": [
            float(np.std(T[1:-1, 1:-1]))
        ],

        "zone_history": [
            get_zone_temperatures(T)
        ],

        "actions": [],

        "predictions": [],

        "actual_predictions": [],

        "objective_scores": []

    }


def record_controller_results(
    results,
    T,
    minute
):

    results["grid"] = T.copy()

    results["time"].append(minute)

    results["average"].append(
        float(np.mean(T[1:-1, 1:-1]))
    )

    results["center"].append(
        float(T[NY // 2, NX // 2])
    )

    results["spatial_std"].append(
        float(np.std(T[1:-1, 1:-1]))
    )

    results["zone_history"].append(
        get_zone_temperatures(T)
    )


# ============================================================
# 19. RUN THERMOSTAT OR AI CONTROLLER
# ============================================================

def run_controller(
    controller_type,
    initial_temperature,
    outside_temperature,
    duration_minutes,
    setpoint,
    zone_heat_rates
):

    T = create_room(
        initial_temperature,
        outside_temperature
    )

    results = initialize_controller_results(T)

    # Temporary performance profiling: measure decision and FDM costs.
    controller_started_at = time.perf_counter()
    decision_seconds = 0.0
    fdm_seconds = 0.0
    decision_profile = {
        "feature_preparation_seconds": 0.0,
        "model_prediction_seconds": 0.0,
        "objective_scoring_seconds": 0.0,
        "model_predict_calls": 0,
        "candidate_batches": 0,
        "passes_used": 0,
    }

    heat_field = create_spatial_field(
        zone_heat_rates
    )

    previous_actions = {
        zone_id: "OFF"
        for zone_id in ZONES
    }

    number_of_intervals = (
        duration_minutes // CONTROL_INTERVAL_MINUTES
    )

    for interval in range(number_of_intervals):

        if controller_type == "ai":

            decision_started_at = time.perf_counter()

            actions, predictions, objective_score = (
                global_ai_decision(
                    T,
                    zone_heat_rates,
                    previous_actions,
                    outside_temperature,
                    setpoint,
                    profile=decision_profile,
                )
            )

            decision_seconds += (
                time.perf_counter() - decision_started_at
            )

            results["predictions"].append(
                predictions.copy()
            )

            results["objective_scores"].append(
                float(objective_score)
            )

        else:

            current_temperatures = (
                get_zone_temperatures(T)
            )

            actions = {

                zone_id: thermostat_decision(
                    current_temperatures[zone_id],
                    previous_actions[zone_id],
                    setpoint
                )

                for zone_id in ZONES

            }

        rates = get_hvac_rates(actions)

        hvac_field = create_spatial_field(
            rates
        )

        # Advance FDM simulation by five minutes.

        fdm_started_at = time.perf_counter()

        T = advance_temperature(
            T,
            heat_field,
            hvac_field
        )

        fdm_seconds += (
            time.perf_counter() - fdm_started_at
        )

        actual_temperatures = (
            get_zone_temperatures(T)
        )

        results["actions"].append(
            actions.copy()
        )

        if controller_type == "ai":

            results["actual_predictions"].append(
                actual_temperatures.copy()
            )

        record_controller_results(
            results,
            T,
            (interval + 1) * CONTROL_INTERVAL_MINUTES
        )

        previous_actions = actions.copy()

    results["timing"] = {
        "total_seconds": round(
            time.perf_counter() - controller_started_at, 4
        ),
        "decision_seconds": round(decision_seconds, 4),
        "fdm_seconds": round(fdm_seconds, 4),
        "other_seconds": round(
            max(
                0.0,
                time.perf_counter() - controller_started_at
                - decision_seconds - fdm_seconds
            ),
            4,
        ),
    }

    if controller_type == "ai":
        interval_count = max(1, number_of_intervals)
        results["timing"]["decision_breakdown"] = {
            "feature_preparation_seconds": round(
                decision_profile["feature_preparation_seconds"], 4
            ),
            "model_prediction_seconds": round(
                decision_profile["model_prediction_seconds"], 4
            ),
            "objective_scoring_seconds": round(
                decision_profile["objective_scoring_seconds"], 4
            ),
            "model_predict_calls": int(
                decision_profile["model_predict_calls"]
            ),
            "candidate_batches": int(
                decision_profile["candidate_batches"]
            ),
            "coordinate_descent_passes_used_total": int(
                decision_profile["passes_used"]
            ),
            "average_passes_per_interval": round(
                decision_profile["passes_used"] / interval_count, 2
            ),
            "configured_passes_per_interval": COORDINATE_DESCENT_PASSES,
        }

    return results


# ============================================================
# 20. ENERGY CONSUMPTION
# ============================================================

def calculate_energy_consumption(results):

    cooling_count = 0
    heating_count = 0
    off_count = 0

    for interval_actions in results["actions"]:

        for zone_id in ZONES:

            action = interval_actions[zone_id]

            if action == "COOL":
                cooling_count += 1

            elif action == "HEAT":
                heating_count += 1

            elif action == "OFF":
                off_count += 1

    interval_hours = (
        CONTROL_INTERVAL_MINUTES / 60
    )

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

    return {

        "cooling_zone_intervals": cooling_count,

        "heating_zone_intervals": heating_count,

        "off_zone_intervals": off_count,

        "cooling_energy_kwh": float(cooling_energy),

        "heating_energy_kwh": float(heating_energy),

        "total_energy_kwh": float(
            cooling_energy + heating_energy
        )

    }


# ============================================================
# 21. CONTROLLER PERFORMANCE METRICS
# ============================================================

def calculate_controller_metrics(
    results,
    setpoint
):

    zone_matrix = np.array(

        [
            [
                row[zone_id]
                for zone_id in ZONES
            ]

            for row in results["zone_history"]

        ],

        dtype=float

    )

    absolute_errors = np.abs(
        zone_matrix - setpoint
    )

    energy = calculate_energy_consumption(
        results
    )

    cooling_minutes = sum(

        action[zone] == "COOL"

        for action in results["actions"]

        for zone in ZONES

    ) * CONTROL_INTERVAL_MINUTES

    heating_minutes = sum(

        action[zone] == "HEAT"

        for action in results["actions"]

        for zone in ZONES

    ) * CONTROL_INTERVAL_MINUTES

    off_minutes = sum(

        action[zone] == "OFF"

        for action in results["actions"]

        for zone in ZONES

    ) * CONTROL_INTERVAL_MINUTES

    return {

        "final_room_average_c": float(
            np.mean(results["grid"][1:-1, 1:-1])
        ),

        "final_center_zone_c": float(
            zone_matrix[-1, 4]
        ),

        "mean_zone_comfort_deviation_c": float(
            np.mean(absolute_errors)
        ),

        "time_within_setpoint_plus_minus_0_5_percent": float(
            np.mean(absolute_errors <= 0.5) * 100
        ),

        "mean_spatial_std_c": float(
            np.mean(results["spatial_std"])
        ),

        "cooling_zone_minutes": int(
            cooling_minutes
        ),

        "heating_zone_minutes": int(
            heating_minutes
        ),

        "off_zone_minutes": int(
            off_minutes
        ),

        "total_active_zone_minutes": int(
            cooling_minutes + heating_minutes
        ),

        "estimated_energy": energy

    }


# ============================================================
# 22. RESPONSE FORMATTING
# ============================================================

def zone_values_for_json(values, precision=4):

    return {

        f"zone_{zone_id}": round(
            float(values[zone_id]), precision
        )

        for zone_id in ZONES

    }


def calculate_prediction_metrics(results):

    """Summarise one-step zonal prediction errors across the AI run."""

    if not results["predictions"] or not results["actual_predictions"]:
        return {
            "mae_c": None,
            "rmse_c": None,
            "max_absolute_error_c": None,
            "number_of_predictions": 0,
        }

    errors = []
    for predicted, actual in zip(
        results["predictions"],
        results["actual_predictions"],
    ):
        for zone_id in ZONES:
            errors.append(
                float(predicted[zone_id]) - float(actual[zone_id])
            )

    error_array = np.asarray(errors, dtype=float)

    return {
        "mae_c": float(np.mean(np.abs(error_array))),
        "rmse_c": float(np.sqrt(np.mean(error_array ** 2))),
        "max_absolute_error_c": float(np.max(np.abs(error_array))),
        "number_of_predictions": int(error_array.size),
    }


def controller_results_for_json(
    results,
    metrics,
    include_ai_details
):

    formatted_metrics = {}

    for key, value in metrics.items():

        if key == "estimated_energy":

            formatted_metrics[key] = {

                energy_key: (

                    round(float(energy_value), 4)

                    if isinstance(
                        energy_value,
                        (float, np.floating)
                    )

                    else int(energy_value)

                )

                for energy_key, energy_value in value.items()

            }

        elif isinstance(value, (float, np.floating)):

            formatted_metrics[key] = round(
                float(value), 4
            )

        else:

            formatted_metrics[key] = int(value)

    response = {

        "metrics": formatted_metrics,

        "time_minutes": [
            int(x) for x in results["time"]
        ],

        "average_temperature_c": [
            round(float(x), 4)
            for x in results["average"]
        ],

        "center_temperature_c": [
            round(float(x), 4)
            for x in results["center"]
        ],

        "spatial_std_c": [
            round(float(x), 4)
            for x in results["spatial_std"]
        ],

        "zone_temperature_history_c": [

            zone_values_for_json(row)

            for row in results["zone_history"]

        ],

        "actions": [

            {
                "minute": (
                    (index + 1)
                    * CONTROL_INTERVAL_MINUTES
                ),

                **{

                    f"zone_{zone_id}": action[zone_id]

                    for zone_id in ZONES

                }

            }

            for index, action in enumerate(
                results["actions"]
            )

        ],

        "initial_temperature_grid_c": np.round(
            results["initial_grid"], 4
        ).tolist(),

        "final_temperature_grid_c": np.round(
            results["grid"], 4
        ).tolist()

    }

    if include_ai_details:

        response["predicted_zone_temperatures_c"] = [

            zone_values_for_json(row)

            for row in results["predictions"]

        ]

        response["actual_zone_temperatures_after_control_c"] = [

            zone_values_for_json(row)

            for row in results["actual_predictions"]

        ]

        response["global_objective_scores"] = [

            round(float(score), 6)

            for score in results["objective_scores"]

        ]

    return response


# ============================================================
# 23. GLOBAL AI HVAC CONTROL ENDPOINT
# ============================================================

@app.post("/control")
def control_smart_building(
    request: ControlRequest
):

    if model_load_error:

        raise HTTPException(
            status_code=503,
            detail=f"AI models unavailable: {model_load_error}"
        )

    if request.duration_minutes % CONTROL_INTERVAL_MINUTES != 0:

        raise HTTPException(
            status_code=422,
            detail=(
                "duration_minutes must be a multiple of "
                f"{CONTROL_INTERVAL_MINUTES}."
            )
        )

    # Prepare zone-specific internal heat rates.

    if request.zone_heat_rates is None:

        zone_heat_rates = {

            zone_id: request.internal_heat_rate

            for zone_id in ZONES

        }

    else:

        if len(request.zone_heat_rates) != 9:

            raise HTTPException(
                status_code=422,
                detail=(
                    "zone_heat_rates must contain "
                    "exactly nine values."
                )
            )

        if any(
            rate < 0 or rate > 0.001
            for rate in request.zone_heat_rates
        ):

            raise HTTPException(
                status_code=422,
                detail=(
                    "Each zone heat rate must be "
                    "between 0 and 0.001."
                )
            )

        zone_heat_rates = {

            zone_id: float(
                request.zone_heat_rates[zone_id - 1]
            )

            for zone_id in ZONES

        }

    control_started_at = time.perf_counter()

    # Run conventional thermostat.

    thermostat_results = run_controller(

        controller_type="thermostat",

        initial_temperature=request.initial_temperature,

        outside_temperature=request.outside_temperature,

        duration_minutes=request.duration_minutes,

        setpoint=request.setpoint,

        zone_heat_rates=zone_heat_rates

    )

    # Run global predictive AI controller.

    ai_results = run_controller(

        controller_type="ai",

        initial_temperature=request.initial_temperature,

        outside_temperature=request.outside_temperature,

        duration_minutes=request.duration_minutes,

        setpoint=request.setpoint,

        zone_heat_rates=zone_heat_rates

    )

    # Calculate performance metrics.

    thermostat_metrics = calculate_controller_metrics(
        thermostat_results,
        request.setpoint
    )

    ai_metrics = calculate_controller_metrics(
        ai_results,
        request.setpoint
    )

    baseline_energy = (
        thermostat_metrics[
            "estimated_energy"
        ]["total_energy_kwh"]
    )

    ai_energy = (
        ai_metrics[
            "estimated_energy"
        ]["total_energy_kwh"]
    )

    if baseline_energy > 0:

        estimated_energy_savings_percent = (

            (baseline_energy - ai_energy)
            / baseline_energy

        ) * 100

    else:

        estimated_energy_savings_percent = 0.0

    baseline_comfort = (
        thermostat_metrics[
            "mean_zone_comfort_deviation_c"
        ]
    )

    ai_comfort = (
        ai_metrics[
            "mean_zone_comfort_deviation_c"
        ]
    )

    if baseline_comfort > 0:

        comfort_deviation_improvement_percent = (

            (baseline_comfort - ai_comfort)
            / baseline_comfort

        ) * 100

    else:

        comfort_deviation_improvement_percent = 0.0

    execution_time_seconds = (
        time.perf_counter() - control_started_at
    )

    return {

        "status": "success",

        "controller": (
            "Global Predictive AI with Coordinate Descent"
        ),

        "prediction_horizon_minutes": (
            CONTROL_INTERVAL_MINUTES
        ),

        "control_interval_minutes": (
            CONTROL_INTERVAL_MINUTES
        ),

        "number_of_zones": 9,

        "controller_weights": {
            "uniformity": UNIFORMITY_WEIGHT,
            "worst_zone": WORST_ZONE_WEIGHT,
            "energy_penalty": ENERGY_PENALTY,
            "switching_penalty": SWITCHING_PENALTY,
            "coordinate_descent_passes": COORDINATE_DESCENT_PASSES,
        },

        "execution_time_seconds": round(
            float(execution_time_seconds), 4
        ),

        # Detailed timings used to identify simulation bottlenecks.
        "performance_profile": {
            "thermostat": thermostat_results["timing"],
            "ai_controller": ai_results["timing"],
            "ai_decision_and_prediction_seconds": (
                ai_results["timing"]["decision_seconds"]
            ),
            "ai_fdm_seconds": ai_results["timing"]["fdm_seconds"],
            "thermostat_fdm_seconds": (
                thermostat_results["timing"]["fdm_seconds"]
            ),
        },

        "parameters": {

            "room_length_m": ROOM_LENGTH,

            "room_width_m": ROOM_WIDTH,

            "grid_rows": NY,

            "grid_columns": NX,

            "initial_temperature_c": (
                request.initial_temperature
            ),

            "outside_temperature_c": (
                request.outside_temperature
            ),

            "duration_minutes": (
                request.duration_minutes
            ),

            "setpoint_c": request.setpoint,

            "zone_heat_rates": zone_values_for_json(
                zone_heat_rates, precision=8
            ),

            "fdm_rx": round(RX, 6),

            "fdm_ry": round(RY, 6),

            "fdm_stable": True

        },

        "conventional_thermostat": (
            controller_results_for_json(
                thermostat_results,
                thermostat_metrics,
                include_ai_details=False
            )
        ),

        "ai_controller": {
            **controller_results_for_json(
                ai_results,
                ai_metrics,
                include_ai_details=True
            ),
            "prediction_metrics": {
                key: (
                    round(value, 6)
                    if isinstance(value, (float, np.floating))
                    else value
                )
                for key, value in calculate_prediction_metrics(ai_results).items()
            },
        },

        "comparison": {

            "comfort_deviation_improvement_percent": round(
                float(
                    comfort_deviation_improvement_percent
                ),
                4
            ),

            "estimated_energy_savings_percent": round(
                float(
                    estimated_energy_savings_percent
                ),
                4
            ),

            "energy_estimate_note": (
                "Estimated using an assumed 0.35 kW per active zone. "
                "This is an illustrative comparison, not measured "
                "HVAC energy."
            )

        }

    }
