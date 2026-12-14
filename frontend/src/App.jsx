
import { useEffect, useMemo, useState } from "react";

import {
  Activity,
  AlertCircle,
  CheckCircle2,
  Clock3,
  Cpu,
  Play,
  RefreshCw,
  Server,
  Thermometer,
  Zap,
} from "lucide-react";

import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import "./App.css";

const API_URL = "http://127.0.0.1:8000";

const DEFAULT_RATES = [
  "0.00002",
  "0.00004",
  "0.00006",
  "0.00008",
  "0.00010",
  "0.00012",
  "0.00003",
  "0.00007",
  "0.00011",
];

const UNIFORM_RATE = "0.00008";

// =============================================================
// MAIN APPLICATION
// =============================================================

function App() {
  // Backend status
  const [backendStatus, setBackendStatus] = useState("Checking");
  const [modelStatus, setModelStatus] = useState("Checking");

  // Navigation
  const [activeSection, setActiveSection] = useState("dashboard");

  // Simulation configuration
  const [form, setForm] = useState({
    initial_temperature: "25",
    outside_temperature: "20",
    setpoint: "24",
    duration_minutes: "60",
  });

  // Zone heating configuration
  const [heatRates, setHeatRates] = useState(DEFAULT_RATES);
  const [heatLoadMode, setHeatLoadMode] = useState("unequal");

  // Simulation state
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  // =========================================================
  // BACKEND HEALTH CHECK
  // =========================================================

  async function checkBackend() {
    try {
      const [healthResponse, modelResponse] = await Promise.all([
        fetch(`${API_URL}/health`),
        fetch(`${API_URL}/model-health`),
      ]);

      if (!healthResponse.ok || !modelResponse.ok) {
        throw new Error("Backend unavailable");
      }

      const healthData = await healthResponse.json();
      const modelData = await modelResponse.json();

      setBackendStatus(
        healthData.status === "healthy" ? "Online" : "Offline"
      );

      setModelStatus(
        modelData.status === "loaded" &&
          modelData.number_of_models === 9
          ? "9 / 9 Loaded"
          : "Unavailable"
      );
    } catch {
      setBackendStatus("Offline");
      setModelStatus("Unavailable");
    }
  }

  useEffect(() => {
    checkBackend();
  }, []);

  // =========================================================
  // NAVIGATION
  // =========================================================

  function navigateToSection(sectionId) {
    setActiveSection(sectionId);

    const section = document.getElementById(sectionId);

    if (section) {
      section.scrollIntoView({
        behavior: "smooth",
        block: "start",
      });
    }
  }

  // =========================================================
  // FORM HANDLERS
  // =========================================================

  function updateForm(event) {
    const { name, value } = event.target;

    setForm((previous) => ({
      ...previous,
      [name]: value,
    }));
  }

  function updateRate(index, value) {
    setHeatRates((previous) =>
      previous.map((rate, i) =>
        i === index ? value : rate
      )
    );

    setHeatLoadMode("custom");
  }

  // =========================================================
  // UNIFORM / UNEQUAL LOAD PRESETS
  // =========================================================

  function applyUniformLoad() {
    setHeatRates(Array(9).fill(UNIFORM_RATE));
    setHeatLoadMode("uniform");
  }

  function applyUnequalLoad() {
    setHeatRates([...DEFAULT_RATES]);
    setHeatLoadMode("unequal");
  }

  // =========================================================
  // RUN SIMULATION
  // =========================================================

  async function runSimulation(event) {
    event.preventDefault();

    setError("");
    setResult(null);

    const duration = Number(form.duration_minutes);
    const rates = heatRates.map(Number);

    if (
      !Number.isFinite(duration) ||
      duration < 5 ||
      duration > 720 ||
      duration % 5 !== 0
    ) {
      setError(
        "Duration must be a multiple of 5, between 5 and 720 minutes."
      );
      return;
    }

    if (
      rates.some(
        (rate) =>
          !Number.isFinite(rate) ||
          rate < 0 ||
          rate > 0.001
      )
    ) {
      setError(
        "Invalid zone heat rate. Allowed range: 0 to 0.001."
      );
      return;
    }

    const payload = {
      initial_temperature: Number(form.initial_temperature),
      outside_temperature: Number(form.outside_temperature),
      duration_minutes: duration,
      setpoint: Number(form.setpoint),
      internal_heat_rate: 0.00008,
      zone_heat_rates: rates,
    };

    setLoading(true);

    try {
      const response = await fetch(`${API_URL}/control`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(payload),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || "Simulation failed."
        );
      }

      setResult(data);
      setActiveSection("dashboard");

      window.scrollTo({
        top: 0,
        behavior: "smooth",
      });
    } catch (err) {
      setError(
        err.message ||
          "Unable to connect to FastAPI. Check the backend server."
      );
    } finally {
      setLoading(false);
    }
  }

  // =========================================================
  // FORMAT NUMBERS
  // =========================================================

  function metricValue(value, digits = 2) {
    if (
      value === null ||
      value === undefined ||
      value === ""
    ) {
      return "--";
    }

    const number = Number(value);

    return Number.isFinite(number)
      ? number.toFixed(digits)
      : "--";
  }

  // =========================================================
  // CHART DATA
  // =========================================================

  const chartData = useMemo(() => {
    if (!result) return [];

    const aiController = result.ai_controller;
    const conventional = result.conventional_thermostat;

    if (
      !Array.isArray(aiController?.time_minutes) ||
      !Array.isArray(aiController?.average_temperature_c) ||
      !Array.isArray(conventional?.average_temperature_c)
    ) {
      return [];
    }

    return aiController.time_minutes.map((minute, index) => ({
      minute,
      ai: aiController.average_temperature_c[index],
      conventional:
        conventional.average_temperature_c[index],
    }));
  }, [result]);

  // =========================================================
  // LATEST ZONE TEMPERATURES
  // =========================================================

  const latestZones = useMemo(() => {
    if (!result) return [];

    const history =
      result.ai_controller?.zone_temperature_history_c;

    if (!Array.isArray(history) || history.length === 0) {
      return [];
    }

    const latest = history[history.length - 1];

    return Array.from({ length: 9 }, (_, index) => ({
      id: index + 1,
      temperature: latest?.[`zone_${index + 1}`],
    }));
  }, [result]);

  // =========================================================
  // LATEST HVAC ACTIONS
  // =========================================================

  const latestActions = useMemo(() => {
    if (!result) return null;

    const actions = result.ai_controller?.actions;

    return Array.isArray(actions) && actions.length > 0
      ? actions[actions.length - 1]
      : null;
  }, [result]);

  // =========================================================
  // RESULT METRICS
  // =========================================================

  const ai = result?.ai_controller?.metrics;

  const traditional =
    result?.conventional_thermostat?.metrics;

  const comparison = result?.comparison;

  const predictionMetrics =
    result?.ai_controller?.prediction_metrics;

  const aiEnergy =
    ai?.estimated_energy?.total_energy_kwh;

  const traditionalEnergy =
    traditional?.estimated_energy?.total_energy_kwh;

  const comfortImprovement =
    Number(comparison?.comfort_deviation_improvement_percent);

  const energySavings =
    Number(comparison?.estimated_energy_savings_percent);

  const comfortColor = Number.isFinite(comfortImprovement)
    ? comfortImprovement >= 0
      ? "success"
      : "danger"
    : "info";

  const energyColor = Number.isFinite(energySavings)
    ? energySavings >= 0
      ? "success"
      : "danger"
    : "warning";

  // =========================================================
  // RENDER APPLICATION
  // =========================================================

  return (
    <div className="app-shell">

      {/* =====================================================
          TOP HORIZONTAL NAVIGATION
      ===================================================== */}

      <aside className="sidebar d-flex flex-column text-white p-4">

        {/* BRAND */}

        <div className="d-flex align-items-center gap-3 mb-5">
          <div className="brand-icon">
            <Activity size={25} />
          </div>

          <div>
            <h4 className="fw-bold mb-0">
              ThermoAI
            </h4>

            <small className="text-white-50">
              SMART BUILDING SYSTEM
            </small>
          </div>
        </div>

        <div className="sidebar-heading">
          WORKSPACE
        </div>

        {/* DASHBOARD */}

        <button
          type="button"
          className={`sidebar-link ${
            activeSection === "dashboard" ? "active" : ""
          }`}
          onClick={() => navigateToSection("dashboard")}
        >
          <Activity size={18} />
          Dashboard
        </button>

        {/* TEMPERATURE CONTROL */}

        <button
          type="button"
          className={`sidebar-link ${
            activeSection === "temperature-control"
              ? "active"
              : ""
          }`}
          onClick={() =>
            navigateToSection("temperature-control")
          }
        >
          <Thermometer size={18} />
          Temperature Control
        </button>

        {/* AI PREDICTION */}

        <button
          type="button"
          className={`sidebar-link ${
            activeSection === "ai-prediction"
              ? "active"
              : ""
          }`}
          onClick={() =>
            navigateToSection("ai-prediction")
          }
        >
          <Cpu size={18} />
          AI Prediction
        </button>

        {/* ENERGY ANALYSIS */}

        <button
          type="button"
          className={`sidebar-link ${
            activeSection === "energy-analysis"
              ? "active"
              : ""
          }`}
          onClick={() =>
            navigateToSection("energy-analysis")
          }
        >
          <Zap size={18} />
          Energy Analysis
        </button>

        {/* BACKEND STATUS */}

        <div className="mt-auto pt-4">

          <div className="sidebar-status">
            <span
              className={`status-dot ${
                backendStatus === "Online"
                  ? "online"
                  : "offline"
              }`}
            />

            Backend

            <strong className="ms-auto">
              {backendStatus}
            </strong>
          </div>

          <div className="sidebar-status">
            <span
              className={`status-dot ${
                modelStatus === "9 / 9 Loaded"
                  ? "online"
                  : "offline"
              }`}
            />

            AI Models

            <strong className="ms-auto">
              {modelStatus}
            </strong>
          </div>

          <hr className="border-secondary" />

          <small className="text-white-50">
            Smart Building Project · v1.4
          </small>
        </div>
      </aside>

      {/* =====================================================
          MAIN DASHBOARD
      ===================================================== */}

      <main className="main-content flex-grow-1 p-4">

        {/* HEADER */}

        <header
          id="dashboard"
          className="d-flex justify-content-between align-items-center flex-wrap gap-3 mb-4"
        >
          <div>
            <small className="text-primary fw-bold">
              SMART BUILDING MANAGEMENT
            </small>

            <h2 className="fw-bold mb-0">
              Control Dashboard
            </h2>
          </div>

          <button
            className="btn btn-outline-primary"
            onClick={checkBackend}
            type="button"
          >
            <RefreshCw size={16} className="me-2" />
            Refresh Status
          </button>
        </header>

        {/* =====================================================
            BUILDING OVERVIEW
        ===================================================== */}

        <div className="mb-3 d-flex justify-content-between align-items-center flex-wrap gap-2">

          <div>
            <h5 className="fw-bold mb-1">
              Building Overview
            </h5>

            <p className="text-secondary mb-0">
              Monitor temperature distribution and AI-based HVAC control.
            </p>
          </div>

          <span className="badge text-bg-success p-2">
            SIMULATION ENVIRONMENT
          </span>
        </div>

        {/* =====================================================
            SYSTEM STATUS CARDS
        ===================================================== */}

        <div className="row g-3 mb-4">

          <StatusCard
            title="Backend Status"
            value={backendStatus}
            icon={<Server size={22} />}
            color="primary"
          />

          <StatusCard
            title="AI Prediction Models"
            value={modelStatus}
            icon={<Cpu size={22} />}
            color="success"
          />

          <StatusCard
            title="Room Dimensions"
            value="5m × 4m"
            icon={<Thermometer size={22} />}
            color="warning"
          />

          <StatusCard
            title="Prediction Horizon"
            value="5 Minutes"
            icon={<Clock3 size={22} />}
            color="info"
          />

        </div>

        {/* =====================================================
            TEMPERATURE CONTROL SECTION
        ===================================================== */}

        <section
          id="temperature-control"
          className="card border-0 shadow-sm mb-4"
        >
          <div className="card-body p-4">

            <div className="mb-4">
              <small className="text-primary fw-bold">
                SIMULATION CONFIGURATION
              </small>

              <h5 className="fw-bold mt-1 mb-1">
                Run Temperature Simulation
              </h5>

              <p className="text-secondary small mb-0">
                Configure room conditions and individual zone heating rates.
              </p>
            </div>

            <form onSubmit={runSimulation}>

              {/* ROOM CONFIGURATION */}

              <div className="row g-3">

                <FormField
                  label="Initial Temperature (°C)"
                  name="initial_temperature"
                  value={form.initial_temperature}
                  onChange={updateForm}
                />

                <FormField
                  label="Outside Temperature (°C)"
                  name="outside_temperature"
                  value={form.outside_temperature}
                  onChange={updateForm}
                />

                <FormField
                  label="Desired Setpoint (°C)"
                  name="setpoint"
                  value={form.setpoint}
                  onChange={updateForm}
                />

                <FormField
                  label="Duration (minutes)"
                  name="duration_minutes"
                  value={form.duration_minutes}
                  onChange={updateForm}
                />

              </div>

              <hr className="my-4" />

              {/* ZONE HEATING RATES */}

              <div className="d-flex justify-content-between align-items-center flex-wrap gap-3 mb-3">

                <div>
                  <h6 className="fw-bold mb-1">
                    Zone Heating Rates
                  </h6>

                  <small className="text-secondary">
                    Internal heat generation rate for each zone.
                  </small>
                </div>

                {/* UNIFORM / UNEQUAL PRESETS */}

                <div className="d-flex gap-2">

                  <button
                    type="button"
                    className={`btn btn-sm ${
                      heatLoadMode === "uniform"
                        ? "btn-primary"
                        : "btn-outline-secondary"
                    }`}
                    onClick={applyUniformLoad}
                  >
                    Uniform Load
                  </button>

                  <button
                    type="button"
                    className={`btn btn-sm ${
                      heatLoadMode === "unequal"
                        ? "btn-primary"
                        : "btn-outline-secondary"
                    }`}
                    onClick={applyUnequalLoad}
                  >
                    Unequal Load
                  </button>

                </div>
              </div>

              {/* NINE ZONE INPUTS */}

              <div className="row g-3">

                {heatRates.map((rate, index) => (
                  <div
                    className="col-12 col-sm-6 col-lg-4"
                    key={index}
                  >
                    <label className="form-label small fw-semibold">
                      Zone {index + 1}
                    </label>

                    <input
                      type="number"
                      className="form-control"
                      min="0"
                      max="0.001"
                      step="0.00001"
                      value={rate}
                      onChange={(event) =>
                        updateRate(index, event.target.value)
                      }
                      required
                    />
                  </div>
                ))}

              </div>

              {/* ERROR MESSAGE */}

              {error && (
                <div className="alert alert-danger mt-3 d-flex align-items-center gap-2">
                  <AlertCircle size={18} />
                  {error}
                </div>
              )}

              {/* RUN SIMULATION */}

              <div className="d-flex justify-content-between align-items-center flex-wrap gap-3 mt-4 pt-3 border-top">

                <small className="text-secondary">
                  9 zones · 5-minute control interval · FDM simulation
                </small>

                <button
                  className="btn btn-primary px-4"
                  type="submit"
                  disabled={
                    loading ||
                    backendStatus !== "Online" ||
                    modelStatus !== "9 / 9 Loaded"
                  }
                >
                  {loading ? (
                    <>
                      <span className="spinner-border spinner-border-sm me-2" />
                      Running...
                    </>
                  ) : (
                    <>
                      <Play size={16} className="me-2" />
                      Run AI Simulation
                    </>
                  )}
                </button>

              </div>

            </form>
          </div>
        </section>

        {/* =====================================================
            LOADING INDICATOR
        ===================================================== */}

        {loading && (
          <div className="card border-0 shadow-sm text-center p-5 mb-4">

            <div className="spinner-border text-primary mx-auto mb-3" />

            <h5>Simulation in progress</h5>

            <p className="text-secondary mb-0">
              Evaluating AI and conventional temperature control.
            </p>

          </div>
        )}

        {/* =====================================================
            SIMULATION RESULTS
        ===================================================== */}

        {result && (
          <>

            {/* RESULTS HEADING */}

            <div className="d-flex justify-content-between align-items-center flex-wrap gap-2 mb-3">

              <div>
                <small className="text-primary fw-bold">
                  SIMULATION RESULTS
                </small>

                <h4 className="fw-bold mb-1">
                  Performance Overview
                </h4>

                <small className="text-secondary">
                  Completed in{" "}
                  {metricValue(result.execution_time_seconds, 3)} seconds.
                </small>
              </div>

              <span className="badge text-bg-success p-2">
                <CheckCircle2 size={14} className="me-1" />
                Simulation Completed
              </span>

            </div>

            {/* FIVE PERFORMANCE METRICS */}

            <div className="row row-cols-1 row-cols-sm-2 row-cols-lg-3 row-cols-xxl-5 g-3 mb-4">

              <MetricCard
                title="AI Room Temperature"
                value={`${metricValue(ai?.final_room_average_c)}°C`}
                subtitle="Final room average"
                color="primary"
                icon={<Thermometer size={22} />}
              />

              <MetricCard
                title="Comfort Improvement"
                value={`${metricValue(
                  comparison?.comfort_deviation_improvement_percent
                )}%`}
                subtitle="Compared with thermostat"
                color={comfortColor}
                icon={<Activity size={22} />}
              />

              <MetricCard
                title="Estimated AI Energy"
                value={`${metricValue(aiEnergy)} kWh`}
                subtitle={`${metricValue(
                  comparison?.estimated_energy_savings_percent
                )}% estimated savings`}
                color={energyColor}
                icon={<Zap size={22} />}
              />

              <MetricCard
                title="Prediction MAE"
                value={`${metricValue(
                  predictionMetrics?.mae_c,
                  4
                )}°C`}
                subtitle="Five-minute prediction error"
                color="info"
                icon={<Cpu size={22} />}
              />

              {/* NEW EXECUTION TIME CARD */}

              <MetricCard
                title="Execution Time"
                value={`${metricValue(
                  result.execution_time_seconds,
                  3
                )} s`}
                subtitle="Backend simulation runtime"
                color="warning"
                icon={<Clock3 size={22} />}
              />

            </div>
          </>
        )}

        {/* =====================================================
            AI PREDICTION SECTION
        ===================================================== */}

        <section
          id="ai-prediction"
          className="card border-0 shadow-sm mb-4"
        >
          <div className="card-body p-4">

            <small className="text-primary fw-bold">
              AI PREDICTION ANALYSIS
            </small>

            <h5 className="fw-bold mt-1">
              Room Temperature Over Time
            </h5>

            <p className="text-secondary small">
              AI controller versus conventional thermostat.
            </p>

            {result ? (
              <>
                <div className="chart-container">

                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={chartData}>

                      <CartesianGrid strokeDasharray="3 3" />

                      <XAxis
                        dataKey="minute"
                        tickFormatter={(value) => `${value}m`}
                      />

                      <YAxis domain={["auto", "auto"]} />

                      <Tooltip
                        formatter={(value) =>
                          `${metricValue(value)}°C`
                        }
                        labelFormatter={(value) =>
                          `Minute ${value}`
                        }
                      />

                      <Legend />

                      <Line
                        type="monotone"
                        dataKey="ai"
                        name="AI Controller"
                        stroke="#3978e7"
                        strokeWidth={3}
                        dot={false}
                      />

                      <Line
                        type="monotone"
                        dataKey="conventional"
                        name="Conventional Thermostat"
                        stroke="#e6a044"
                        strokeWidth={2}
                        dot={false}
                      />

                    </LineChart>
                  </ResponsiveContainer>

                </div>

                {/* PREDICTION ACCURACY */}

                <hr className="my-4" />

                <h6 className="fw-bold mb-3">
                  Prediction Accuracy
                </h6>

                <div className="row g-3">

                  <div className="col-12 col-sm-4">
                    <div className="p-3 rounded bg-light">

                      <small className="text-secondary">
                        Mean Absolute Error
                      </small>

                      <h5 className="fw-bold mt-2 mb-0">
                        {metricValue(predictionMetrics?.mae_c, 4)}°C
                      </h5>

                    </div>
                  </div>

                  <div className="col-12 col-sm-4">
                    <div className="p-3 rounded bg-light">

                      <small className="text-secondary">
                        Root Mean Squared Error
                      </small>

                      <h5 className="fw-bold mt-2 mb-0">
                        {metricValue(predictionMetrics?.rmse_c, 4)}°C
                      </h5>

                    </div>
                  </div>

                  <div className="col-12 col-sm-4">
                    <div className="p-3 rounded bg-light">

                      <small className="text-secondary">
                        Maximum Absolute Error
                      </small>

                      <h5 className="fw-bold mt-2 mb-0">
                        {metricValue(
                          predictionMetrics?.max_absolute_error_c,
                          4
                        )}°C
                      </h5>

                    </div>
                  </div>

                </div>
              </>
            ) : (
              <EmptySection
                icon={<Cpu size={30} />}
                message="No prediction results available."
                description="Run a temperature simulation to view AI predictions, temperature trends and prediction accuracy."
              />
            )}

          </div>
        </section>

        {/* =====================================================
            NINE ZONE TEMPERATURE MAP
        ===================================================== */}

        {result && (
          <section className="card border-0 shadow-sm mb-4">

            <div className="card-body p-4">

              <h5 className="fw-bold">
                Nine-Zone Temperature Map
              </h5>

              <p className="text-secondary small">
                Final average temperature of each zone.
              </p>

              <div className="row g-3">

                {latestZones.map((zone) => (
                  <div
                    className="col-12 col-sm-4"
                    key={zone.id}
                  >
                    <div className="zone-box">

                      <small className="text-secondary fw-bold">
                        ZONE {zone.id}
                      </small>

                      <h4 className="fw-bold my-2">
                        {metricValue(zone.temperature)}°C
                      </h4>

                      <small className="text-secondary">
                        {Number.isFinite(Number(zone.temperature))
                          ? Number(zone.temperature) > Number(form.setpoint)
                            ? "Above setpoint"
                            : Number(zone.temperature) < Number(form.setpoint)
                              ? "Below setpoint"
                              : "At setpoint"
                          : "Temperature unavailable"}
                      </small>

                    </div>
                  </div>
                ))}

              </div>

            </div>
          </section>
        )}

        {/* =====================================================
            HVAC ACTIONS
        ===================================================== */}

        {result && (
          <section className="card border-0 shadow-sm mb-4">

            <div className="card-body p-4">

              <h5 className="fw-bold">
                Latest HVAC Actions
              </h5>

              <p className="text-secondary small">
                AI controller decisions at minute{" "}
                {latestActions?.minute ?? "--"}.
              </p>

              <div className="row g-3">

                {Array.from({ length: 9 }, (_, index) => {
                  const action =
                    latestActions?.[`zone_${index + 1}`] || "OFF";

                  return (
                    <div
                      className="col-12 col-sm-4"
                      key={index}
                    >
                      <div className="action-box">

                        <span>Zone {index + 1}</span>

                        <span
                          className={`badge action-badge action-${String(
                            action
                          ).toLowerCase()}`}
                        >
                          {action}
                        </span>

                      </div>
                    </div>
                  );
                })}

              </div>

            </div>
          </section>
        )}

        {/* =====================================================
            ENERGY ANALYSIS SECTION
        ===================================================== */}

        <section
          id="energy-analysis"
          className="card border-0 shadow-sm mb-4"
        >
          <div className="card-body p-4">

            <small className="text-primary fw-bold">
              ENERGY AND PERFORMANCE
            </small>

            <h5 className="fw-bold mt-1">
              AI vs Conventional Thermostat
            </h5>

            <p className="text-secondary small">
              Controller performance and estimated energy comparison.
            </p>

            {result ? (
              <>
                {/* ENERGY SUMMARY */}

                <div className="row g-3 mb-4">

                  <div className="col-12 col-md-6">
                    <div className="p-3 rounded bg-light">

                      <small className="text-secondary">
                        Conventional Energy
                      </small>

                      <h4 className="fw-bold mt-2 mb-0">
                        {metricValue(traditionalEnergy, 4)} kWh
                      </h4>

                    </div>
                  </div>

                  <div className="col-12 col-md-6">
                    <div className="p-3 rounded bg-light">

                      <small className="text-secondary">
                        AI Controller Energy
                      </small>

                      <h4 className="fw-bold mt-2 mb-0">
                        {metricValue(aiEnergy, 4)} kWh
                      </h4>

                    </div>
                  </div>

                </div>

                {/* COMPARISON TABLE */}

                <div className="table-responsive">

                  <table className="table table-hover align-middle">

                    <thead className="table-light">
                      <tr>
                        <th>Metric</th>
                        <th>Conventional</th>
                        <th>AI Controller</th>
                      </tr>
                    </thead>

                    <tbody>

                      <ComparisonRow
                        label="Final room temperature"
                        baseline={`${metricValue(
                          traditional?.final_room_average_c
                        )}°C`}
                        aiValue={`${metricValue(
                          ai?.final_room_average_c
                        )}°C`}
                      />

                      <ComparisonRow
                        label="Comfort deviation"
                        baseline={`${metricValue(
                          traditional?.mean_zone_comfort_deviation_c,
                          4
                        )}°C`}
                        aiValue={`${metricValue(
                          ai?.mean_zone_comfort_deviation_c,
                          4
                        )}°C`}
                      />

                      <ComparisonRow
                        label="Time within comfort band"
                        baseline={`${metricValue(
                          traditional?.time_within_setpoint_plus_minus_0_5_percent
                        )}%`}
                        aiValue={`${metricValue(
                          ai?.time_within_setpoint_plus_minus_0_5_percent
                        )}%`}
                      />

                      <ComparisonRow
                        label="Estimated energy"
                        baseline={`${metricValue(
                          traditionalEnergy,
                          4
                        )} kWh`}
                        aiValue={`${metricValue(
                          aiEnergy,
                          4
                        )} kWh`}
                      />

                      <ComparisonRow
                        label="Spatial temperature variation"
                        baseline={`${metricValue(
                          traditional?.mean_spatial_std_c,
                          4
                        )}°C`}
                        aiValue={`${metricValue(
                          ai?.mean_spatial_std_c,
                          4
                        )}°C`}
                      />

                    </tbody>
                  </table>

                </div>

                {/* ESTIMATED ENERGY DISCLAIMER */}

                <div className="alert alert-warning small mb-0">

                  <AlertCircle size={16} className="me-2" />

                  Energy is estimated using an assumed 0.35 kW per active
                  zone. It is not measured electricity consumption.

                </div>

              </>
            ) : (
              <EmptySection
                icon={<Zap size={30} />}
                message="No energy analysis available."
                description="Run a simulation to compare HVAC energy estimates, comfort deviation and controller performance."
              />
            )}

          </div>
        </section>

        {/* =====================================================
            READY STATE
        ===================================================== */}

        {!result && !loading && (
          <div className="card border-0 shadow-sm text-center p-5 mb-4">

            <Activity
              size={35}
              className="text-primary mx-auto mb-3"
            />

            <h5 className="fw-bold">
              Ready to simulate
            </h5>

            <p className="text-secondary mb-0">
              Configure the building conditions and run the simulation
              to view AI predictions and performance.
            </p>

          </div>
        )}

        {/* =====================================================
            FOOTER
        ===================================================== */}

        <footer className="text-center text-secondary small py-4">

          Finite Difference-Based Prediction of Temperature Distribution
          in AI-Controlled Smart Buildings

        </footer>

      </main>
    </div>
  );
}

// =============================================================
// STATUS CARD
// =============================================================

function StatusCard({ title, value, icon, color }) {
  return (
    <div className="col-12 col-sm-6 col-xl-3">

      <div className="card border-0 shadow-sm h-100">

        <div className="card-body d-flex align-items-center gap-3">

          <div className={`status-icon bg-${color}-subtle text-${color}`}>
            {icon}
          </div>

          <div>
            <small className="text-secondary">
              {title}
            </small>

            <div className="fw-bold">
              {value}
            </div>
          </div>

        </div>
      </div>
    </div>
  );
}

// =============================================================
// FORM FIELD
// =============================================================

function FormField({ label, name, value, onChange }) {
  return (
    <div className="col-12 col-md-6 col-xl-3">

      <label className="form-label small fw-semibold">
        {label}
      </label>

      <input
        type="number"
        step="0.1"
        className="form-control"
        name={name}
        value={value}
        onChange={onChange}
        required
      />

    </div>
  );
}

// =============================================================
// PERFORMANCE METRIC CARD
// =============================================================

function MetricCard({
  title,
  value,
  subtitle,
  color,
  icon,
}) {
  return (
    <div className="col">

      <div className="card border-0 shadow-sm h-100">

        <div className="card-body">

          <div className={`status-icon bg-${color}-subtle text-${color} mb-3`}>
            {icon}
          </div>

          <small className="text-secondary">
            {title}
          </small>

          <h3 className="fw-bold my-2">
            {value}
          </h3>

          <small className="text-secondary">
            {subtitle}
          </small>

        </div>
      </div>
    </div>
  );
}

// =============================================================
// COMPARISON TABLE ROW
// =============================================================

function ComparisonRow({ label, baseline, aiValue }) {
  return (
    <tr>

      <td className="fw-semibold">
        {label}
      </td>

      <td>
        {baseline}
      </td>

      <td className="fw-bold text-primary">
        {aiValue}
      </td>

    </tr>
  );
}

// =============================================================
// EMPTY SECTION PLACEHOLDER
// =============================================================

function EmptySection({ icon, message, description }) {
  return (
    <div className="text-center py-5">

      <div className="text-primary mb-3">
        {icon}
      </div>

      <h6 className="fw-bold">
        {message}
      </h6>

      <p className="text-secondary small mb-0">
        {description}
      </p>

    </div>
  );
}

export default App;
