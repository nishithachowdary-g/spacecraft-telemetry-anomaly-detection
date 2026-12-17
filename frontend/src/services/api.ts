import type {
  AnomalyDetectionRecord,
  ChannelListResponse,
  ChannelSummary,
  ChannelTelemetryResponse,
  HealthResponse,
  InferenceRunListResponse,
  InferenceRunSummary,
  ModelDetailResponse,
  ModelSummary,
  PredictRequest,
  PredictResponse,
  TelemetryValidateResponse,
} from "../types/api";

const BASE_URL = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "http://127.0.0.1:8000";
const DEFAULT_TIMEOUT_MS = Number(import.meta.env.VITE_API_TIMEOUT_MS ?? 15000);

export class ApiError extends Error {
  status: number;
  code: string;

  constructor(message: string, status = 0, code = "NETWORK_ERROR") {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

async function request<T>(path: string, init?: RequestInit, timeoutMs = DEFAULT_TIMEOUT_MS): Promise<T> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(`${BASE_URL}${path}`, {
      ...init,
      signal: controller.signal,
      headers: {
        "Content-Type": "application/json",
        ...(init?.headers ?? {}),
      },
    });

    if (!response.ok) {
      let detail = `HTTP ${response.status}`;
      let code = "HTTP_ERROR";
      try {
        const body = (await response.json()) as { detail?: string; error_code?: string };
        if (body.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
        if (body.error_code) code = body.error_code;
      } catch {
        // ignore JSON parse failure
      }
      throw new ApiError(detail, response.status, code);
    }

    return (await response.json()) as T;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiError(`Request timed out after ${timeoutMs} ms`, 0, "TIMEOUT");
    }
    throw new ApiError("Unable to reach SPACECRAFT AI backend", 0, "DISCONNECTED");
  } finally {
    window.clearTimeout(timer);
  }
}

export const api = {
  getBaseUrl: () => BASE_URL,
  getHealth: () => request<HealthResponse>("/health"),
  listChannels: (params?: { limit?: number; offset?: number; spacecraft?: string }) => {
    const qs = new URLSearchParams();
    if (params?.limit) qs.set("limit", String(params.limit));
    if (params?.offset !== undefined) qs.set("offset", String(params.offset));
    if (params?.spacecraft) qs.set("spacecraft", params.spacecraft);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return request<ChannelListResponse>(`/channels${suffix}`);
  },
  getChannel: (channelId: string) => request<ChannelSummary>(`/channels/${encodeURIComponent(channelId)}`),
  getChannelTelemetry: (
    channelId: string,
    params: { split: "train" | "test"; offset: number; limit: number; features: string }
  ) => {
    const qs = new URLSearchParams({
      split: params.split,
      offset: String(params.offset),
      limit: String(params.limit),
      features: params.features,
    });
    return request<ChannelTelemetryResponse>(
      `/channels/${encodeURIComponent(channelId)}/telemetry?${qs.toString()}`
    );
  },
  listModels: (params?: { family?: string; chan_id?: string }) => {
    const qs = new URLSearchParams();
    if (params?.family) qs.set("family", params.family);
    if (params?.chan_id) qs.set("chan_id", params.chan_id);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return request<ModelSummary[]>(`/models${suffix}`);
  },
  getModelDetail: (modelId: string) => request<ModelDetailResponse>(`/models/${encodeURIComponent(modelId)}`),
  validateTelemetry: (chan_id: string, telemetry: number[][]) =>
    request<TelemetryValidateResponse>("/telemetry", {
      method: "POST",
      body: JSON.stringify({ chan_id, telemetry }),
    }),
  predict: (payload: PredictRequest) =>
    request<PredictResponse>(
      "/predict",
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
      30000
    ),
  listPredictions: (params?: { limit?: number; offset?: number; chan_id?: string; model_id?: string }) => {
    const qs = new URLSearchParams();
    if (params?.limit) qs.set("limit", String(params.limit));
    if (params?.offset !== undefined) qs.set("offset", String(params.offset));
    if (params?.chan_id) qs.set("chan_id", params.chan_id);
    if (params?.model_id) qs.set("model_id", params.model_id);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return request<InferenceRunListResponse>(`/predictions${suffix}`);
  },
  getPredictionRun: (runId: string) => request<InferenceRunSummary>(`/predictions/${encodeURIComponent(runId)}`),
  getPredictionAnomalies: (runId: string) =>
    request<AnomalyDetectionRecord[]>(`/predictions/${encodeURIComponent(runId)}/anomalies`),
};
