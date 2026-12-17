export interface HealthResponse {
  status: string;
  app_version?: string;
  uptime_seconds?: number;
  database: {
    status: string;
    schema_version?: number;
    path?: string;
    error?: string;
  };
  registry: {
    status: string;
    registered_models?: number;
    verified_models?: number;
    missing_artifacts?: number;
    error?: string;
  };
  cache: {
    loaded_count: number;
    max_size: number;
    hits: number;
    misses: number;
    evictions: number;
    cached_model_ids: string[];
  };
  cpu_inference_available: boolean;
  recent_failures?: Array<{
    timestamp_utc: string;
    error_code: string;
    detail: string;
  }>;
}

export interface ChannelSummary {
  chan_id: string;
  spacecraft: string;
  feature_count: number;
  metadata: {
    train_shape?: [number, number];
    test_shape?: [number, number];
    num_anomalies?: number;
    anomaly_classes?: string[];
    [key: string]: unknown;
  };
  updated_at_utc: string;
}

export interface ChannelListResponse {
  total: number;
  limit: number;
  offset: number;
  channels: ChannelSummary[];
}

export interface ChannelTelemetryResponse {
  chan_id: string;
  spacecraft: string;
  split: "train" | "test";
  offset: number;
  limit: number;
  total_timesteps: number;
  feature_count: number;
  selected_features: number[];
  timestamps: number[];
  series: Record<string, number[]>;
  anomaly_sequences: [number, number][];
}

export interface ModelSummary {
  model_id: string;
  model_family: string;
  algorithm_name: string;
  chan_id: string;
  created_at_utc: string;
  val_loss: number | null;
  evaluation_protocol: string;
  evaluation_metrics: Record<string, number>;
}

export interface ModelDetailResponse extends ModelSummary {
  model_config: Record<string, unknown>;
  training_config: Record<string, unknown>;
  preprocessing_config: Record<string, unknown>;
  calibration_config: Record<string, unknown>;
  artifact_paths: Record<string, string>;
  artifact_status: string;
  software_versions: Record<string, string>;
}

export type ScoreMode = "target_col" | "mean_all" | "standardized_all" | "weighted_target_cmd";
export type SmoothingMethod = "none" | "rolling_median" | "ewma";

export interface PostProcessingParams {
  enabled: boolean;
  smoothing_method?: SmoothingMethod;
  smoothing_alpha: number;
  rolling_window?: number;
  min_segment_length: number;
  merge_gap: number;
}

export interface AnomalyInterval {
  start_idx: number;
  end_idx: number;
  peak_score: number;
  mean_score: number;
  severity: "low" | "medium" | "high" | "critical" | string;
}

export interface PredictRequest {
  chan_id: string;
  model_id: string;
  telemetry: number[][];
  score_mode?: ScoreMode;
  postprocessing?: PostProcessingParams;
}

export interface PredictResponse {
  run_id: string | null;
  chan_id: string;
  model_id: string;
  model_family: string;
  evaluated_timesteps: number;
  raw_scores: number[];
  raw_predictions: boolean[];
  valid_mask: boolean[];
  post_processed_intervals: AnomalyInterval[];
  applied_threshold: number;
  runtime_sec: number;
}

export interface InferenceRunSummary {
  run_id: string;
  chan_id: string;
  model_id: string;
  model_family: string;
  executed_at_utc: string;
  evaluated_timesteps: number;
  raw_anomaly_count: number;
  interval_count: number;
  applied_threshold: number;
  runtime_sec: number;
  summary: Record<string, unknown>;
}

export interface InferenceRunListResponse {
  total: number;
  limit: number;
  offset: number;
  runs: InferenceRunSummary[];
}

export interface AnomalyDetectionRecord {
  detection_id: number;
  run_id: string;
  chan_id: string;
  start_idx: number;
  end_idx: number;
  peak_score: number;
  mean_score: number;
  applied_threshold: number;
  severity: string;
}

export interface TelemetryValidateResponse {
  chan_id: string;
  valid: boolean;
  sequence_length: number;
  feature_count: number;
  channel_known: boolean;
}
