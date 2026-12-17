import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "../App";
import { api } from "../services/api";

vi.mock("../services/api", () => ({
  ApiError: class extends Error {
    status = 500;
  },
  api: {
    getBaseUrl: () => "http://127.0.0.1:8000",
    getHealth: vi.fn(),
    listChannels: vi.fn(),
    getChannel: vi.fn(),
    getChannelTelemetry: vi.fn(),
    listModels: vi.fn(),
    getModelDetail: vi.fn(),
    validateTelemetry: vi.fn(),
    predict: vi.fn(),
    listPredictions: vi.fn(),
    getPredictionRun: vi.fn(),
    getPredictionAnomalies: vi.fn(),
  },
}));

const MOCK_HEALTH = {
  status: "ok",
  database: { status: "ok", schema_version: 1 },
  registry: { status: "ok", registered_models: 1 },
  cache: { loaded_count: 1, max_size: 4, hits: 2, misses: 1, evictions: 0, cached_model_ids: ["ae_p1"] },
  cpu_inference_available: true,
};

const MOCK_CHANNELS = {
  total: 1,
  limit: 200,
  offset: 0,
  channels: [
    {
      chan_id: "P-1",
      spacecraft: "SMAP",
      feature_count: 25,
      metadata: { anomaly_classes: ["contextual"] },
      updated_at_utc: "2026-12-16T00:00:00Z",
    },
  ],
};

const MOCK_MODELS = [
  {
    model_id: "ae_p1",
    model_family: "lstm_autoencoder",
    algorithm_name: "lstm_autoencoder",
    chan_id: "P-1",
    created_at_utc: "2026-12-16T00:00:00Z",
    val_loss: 0.051,
    evaluation_protocol: "v1",
    evaluation_metrics: { ev_f1: 0.17 },
  },
];

describe("SPACECRAFT AI Frontend", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(api.getHealth).mockResolvedValue(MOCK_HEALTH);
    vi.mocked(api.listChannels).mockResolvedValue(MOCK_CHANNELS);
    vi.mocked(api.listModels).mockResolvedValue(MOCK_MODELS);
    vi.mocked(api.listPredictions).mockResolvedValue({
      total: 1,
      limit: 20,
      offset: 0,
      runs: [
        {
          run_id: "run-123",
          chan_id: "P-1",
          model_id: "ae_p1",
          model_family: "lstm_autoencoder",
          executed_at_utc: "2026-12-16T00:00:00Z",
          evaluated_timesteps: 60,
          raw_anomaly_count: 5,
          interval_count: 1,
          applied_threshold: 2.2,
          runtime_sec: 0.03,
          summary: {},
        },
      ],
    });
  });

  it("renders Overview dashboard with real backend data", async () => {
    render(
      <MemoryRouter initialEntries={["/"]}>
        <AppRoutes />
      </MemoryRouter>
    );
    await waitFor(() => expect(screen.getByText("Backend Connected")).toBeInTheDocument());
    expect(screen.getAllByText("ae_p1").length).toBeGreaterThanOrEqual(1);
  });

  it("shows disconnected banner when backend fails", async () => {
    vi.mocked(api.getHealth).mockRejectedValue(new Error("Connection refused"));
    render(
      <MemoryRouter initialEntries={["/health"]}>
        <AppRoutes />
      </MemoryRouter>
    );
    await waitFor(() => expect(screen.getByText("Backend Disconnected")).toBeInTheDocument());
    expect(screen.getByText("Backend Unreachable")).toBeInTheDocument();
  });

  it("renders Telemetry Explorer with Plotly chart", async () => {
    vi.mocked(api.getChannelTelemetry).mockResolvedValue({
      chan_id: "P-1",
      spacecraft: "SMAP",
      split: "test",
      offset: 0,
      limit: 800,
      total_timesteps: 8505,
      feature_count: 25,
      selected_features: [0],
      timestamps: [0, 1, 2],
      series: { f0: [0.1, 0.2, 0.3] },
      anomaly_sequences: [[1, 2]],
    });
    render(
      <MemoryRouter initialEntries={["/telemetry"]}>
        <AppRoutes />
      </MemoryRouter>
    );
    await waitFor(() => expect(screen.getByTestId("plotly-chart")).toBeInTheDocument());
  });

  it("validates invalid JSON and runs anomaly detection", async () => {
    vi.mocked(api.predict).mockResolvedValue({
      run_id: "run-999",
      chan_id: "P-1",
      model_id: "ae_p1",
      model_family: "lstm_autoencoder",
      evaluated_timesteps: 2,
      raw_scores: [0.1, 5.0],
      raw_predictions: [false, true],
      valid_mask: [true, true],
      post_processed_intervals: [
        { start_idx: 1, end_idx: 1, peak_score: 5.0, mean_score: 5.0, severity: "critical" },
      ],
      applied_threshold: 2.2,
      runtime_sec: 0.02,
    });

    render(
      <MemoryRouter initialEntries={["/detect"]}>
        <AppRoutes />
      </MemoryRouter>
    );
    await waitFor(() => expect(screen.getByText("Run Detection")).toBeInTheDocument());

    const textarea = screen.getByLabelText(/Telemetry Input Matrix/i);
    fireEvent.change(textarea, { target: { value: "not-json" } });
    fireEvent.click(screen.getByText("Run Detection"));
    await waitFor(() => expect(screen.getByText("Inference Error")).toBeInTheDocument());

    fireEvent.change(textarea, { target: { value: "[[0.1,0.0],[5.0,0.0]]" } });
    fireEvent.click(screen.getByText("Run Detection"));
    await waitFor(() => expect(screen.getByText("run-999")).toBeInTheDocument());
  });

  it("loads Prediction History and inspects run anomalies", async () => {
    vi.mocked(api.getPredictionRun).mockResolvedValue({
      run_id: "run-123",
      chan_id: "P-1",
      model_id: "ae_p1",
      model_family: "lstm_autoencoder",
      executed_at_utc: "2026-12-16T00:00:00Z",
      evaluated_timesteps: 60,
      raw_anomaly_count: 5,
      interval_count: 1,
      applied_threshold: 2.2,
      runtime_sec: 0.03,
      summary: {},
    });
    vi.mocked(api.getPredictionAnomalies).mockResolvedValue([
      {
        detection_id: 1,
        run_id: "run-123",
        chan_id: "P-1",
        start_idx: 10,
        end_idx: 14,
        peak_score: 4.5,
        mean_score: 3.1,
        applied_threshold: 2.2,
        severity: "high",
      },
    ]);

    render(
      <MemoryRouter initialEntries={["/history"]}>
        <AppRoutes />
      </MemoryRouter>
    );
    await waitFor(() => expect(screen.getByText("Details")).toBeInTheDocument());
    fireEvent.click(screen.getByText("Details"));
    await waitFor(() => expect(screen.getByText("[10, 14]")).toBeInTheDocument());
  });
});
