import { useEffect, useMemo, useState } from "react";
import type { Data } from "plotly.js";
import { EmptyState } from "../components/EmptyState";
import { LoadingSkeleton } from "../components/LoadingSkeleton";
import { StatusBadge } from "../components/StatusBadge";
import { TelemetryChart } from "../components/TelemetryChart";
import { useScrollChoreography } from "../hooks/useScrollChoreography";
import { api } from "../services/api";
import type {
  ChannelSummary,
  ModelSummary,
  PredictResponse,
  ScoreMode,
  SmoothingMethod,
} from "../types/api";

export function AnomalyDetectionPage() {
  const [channels, setChannels] = useState<ChannelSummary[]>([]);
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [selectedChan, setSelectedChan] = useState("");
  const [selectedModelId, setSelectedModelId] = useState("");
  const [telemetryJson, setTelemetryJson] = useState("");
  const [scoreMode, setScoreMode] = useState<ScoreMode>("target_col");
  const [ppEnabled, setPpEnabled] = useState(true);
  const [smoothingMethod, setSmoothingMethod] = useState<SmoothingMethod>("none");
  const [smoothingAlpha, setSmoothingAlpha] = useState(0.25);
  const [rollingWindow, setRollingWindow] = useState(5);
  const [minSegLen, setMinSegLen] = useState(3);
  const [mergeGap, setMergeGap] = useState(2);
  const [loadingInit, setLoadingInit] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);

  const scopeRef = useScrollChoreography([loadingInit, result?.run_id]);

  useEffect(() => {
    Promise.all([api.listChannels({ limit: 200 }), api.listModels()])
      .then(([chRes, modRes]) => {
        setChannels(chRes.channels);
        setModels(modRes);
        const defaultModel = modRes[0];
        if (defaultModel) {
          setSelectedChan(defaultModel.chan_id);
          setSelectedModelId(defaultModel.model_id);
        } else if (chRes.channels[0]) {
          setSelectedChan(chRes.channels[0].chan_id);
        }
      })
      .catch((err) => setError(err instanceof Error ? err.message : "Failed loading metadata"))
      .finally(() => setLoadingInit(false));
  }, []);

  const compatibleModels = useMemo(
    () => models.filter((m) => m.chan_id === selectedChan),
    [models, selectedChan]
  );

  const selectedModel = useMemo(
    () => compatibleModels.find((m) => m.model_id === selectedModelId) ?? null,
    [compatibleModels, selectedModelId]
  );
  const isAutoencoder = selectedModel?.model_family === "lstm_autoencoder";

  useEffect(() => {
    if (compatibleModels.length > 0 && !compatibleModels.some((m) => m.model_id === selectedModelId)) {
      setSelectedModelId(compatibleModels[0].model_id);
    } else if (compatibleModels.length === 0) {
      setSelectedModelId("");
    }
  }, [compatibleModels, selectedModelId]);

  const loadSampleTelemetry = async () => {
    if (!selectedChan) return;
    setError(null);
    const ch = channels.find((c) => c.chan_id === selectedChan);
    const featCount = ch?.feature_count && ch.feature_count > 0 ? ch.feature_count : 25;
    try {
      const featureList = Array.from({ length: Math.min(featCount, 10) }, (_, i) => i).join(",");
      const resp = await api.getChannelTelemetry(selectedChan, {
        split: "test",
        offset: 0,
        limit: 120,
        features: featureList,
      });
      const matrix: number[][] = resp.timestamps.map((_, rIdx) => {
        const row = new Array<number>(featCount).fill(0);
        resp.selected_features.forEach((fIdx) => {
          row[fIdx] = resp.series[`f${fIdx}`][rIdx] ?? 0;
        });
        return row;
      });
      setTelemetryJson(JSON.stringify(matrix));
    } catch {
      const synth = Array.from({ length: 80 }, (_, idx) => {
        const row = new Array<number>(featCount).fill(0);
        row[0] = idx >= 35 && idx <= 44 ? 6.5 : Math.sin(idx * 0.2) * 0.2;
        return row;
      });
      setTelemetryJson(JSON.stringify(synth));
    }
  };

  const handleRun = async () => {
    setError(null);
    setResult(null);
    if (!selectedChan || !selectedModelId) {
      setError("Select a channel and a compatible registered model.");
      return;
    }
    let parsed: number[][];
    try {
      parsed = JSON.parse(telemetryJson) as number[][];
      if (!Array.isArray(parsed) || parsed.length === 0) {
        throw new Error("Telemetry must be a non-empty 2D JSON array.");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Invalid JSON telemetry matrix.");
      return;
    }

    setRunning(true);
    try {
      const res = await api.predict({
        chan_id: selectedChan,
        model_id: selectedModelId,
        telemetry: parsed,
        ...(isAutoencoder ? { score_mode: scoreMode } : {}),
        postprocessing: {
          enabled: ppEnabled,
          smoothing_method: smoothingMethod,
          smoothing_alpha: smoothingAlpha,
          rolling_window: rollingWindow,
          min_segment_length: minSegLen,
          merge_gap: mergeGap,
        },
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Inference failed");
    } finally {
      setRunning(false);
    }
  };

  if (loadingInit) return <LoadingSkeleton rows={6} />;

  const scoreTraces: Data[] = result
    ? [
        {
          x: result.raw_scores.map((_, i) => i),
          y: result.raw_scores,
          type: "scatter",
          mode: "lines",
          name: "Raw Anomaly Score",
          line: { color: "#7a9bc2", width: 1.5 },
        },
        {
          x: result.raw_scores.map((_, i) => i),
          y: result.raw_predictions.map((flag, i) => (flag ? result.raw_scores[i] : null)),
          type: "scatter",
          mode: "markers",
          name: "Raw Pointwise Predictions",
          marker: { color: "#b8864b", size: 6 },
        },
      ]
    : [];

  const postIntervals =
    result?.post_processed_intervals.map((iv) => ({
      start: iv.start_idx,
      end: iv.end_idx,
    })) ?? [];

  return (
    <div ref={scopeRef} className="space-y-6 pb-8">
      <div className="glass-obsidian spatial-card grid gap-4 rounded-2xl p-5 lg:grid-cols-3">
        <div>
          <label className="block text-[11px] uppercase tracking-wider text-[#8b93a2]" htmlFor="detect-channel">
            Telemetry Channel
          </label>
          <select
            id="detect-channel"
            value={selectedChan}
            onChange={(e) => setSelectedChan(e.target.value)}
            className="mt-1.5 w-full rounded-xl border border-white/10 bg-[#050608] px-3 py-2 text-xs text-[#e6e9ef]"
          >
            {channels.map((c) => (
              <option key={c.chan_id} value={c.chan_id}>
                {c.chan_id} ({c.spacecraft} · {c.feature_count} dims)
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="block text-[11px] uppercase tracking-wider text-[#8b93a2]" htmlFor="detect-model">
            Compatible Registered Model
          </label>
          <select
            id="detect-model"
            value={selectedModelId}
            onChange={(e) => setSelectedModelId(e.target.value)}
            disabled={compatibleModels.length === 0}
            className="mt-1.5 w-full rounded-xl border border-white/10 bg-[#050608] px-3 py-2 font-mono text-xs text-[#e6e9ef] disabled:opacity-50"
          >
            {compatibleModels.length === 0 ? (
              <option value="">No registered model for {selectedChan}</option>
            ) : (
              compatibleModels.map((m) => (
                <option key={m.model_id} value={m.model_id}>
                  {m.model_id} ({m.model_family})
                </option>
              ))
            )}
          </select>
        </div>

        <div className="flex items-end gap-2.5">
          <button
            type="button"
            onClick={loadSampleTelemetry}
            className="rounded-xl border border-white/10 bg-[#12151c] px-3.5 py-2 text-xs font-medium text-[#d4d8e0] transition hover:border-[#8ba6c4]/40"
          >
            Load Sample Telemetry
          </button>
          <button
            type="button"
            disabled={running || !selectedModelId}
            onClick={handleRun}
            className="rounded-xl border border-[#8ba6c4]/40 bg-[#6b8cae]/25 px-4 py-2 text-xs font-semibold text-[#f1f3f7] transition hover:bg-[#6b8cae]/40 disabled:opacity-45"
          >
            {running ? "Running Inference..." : "Run Detection"}
          </button>
        </div>
      </div>

      <div className="glass-obsidian spatial-card grid gap-5 rounded-2xl p-5 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <label className="block text-[11px] uppercase tracking-wider text-[#8b93a2]" htmlFor="telemetry-matrix">
            Telemetry Input Matrix (JSON 2D array: [timesteps][features])
          </label>
          <textarea
            id="telemetry-matrix"
            rows={4}
            value={telemetryJson}
            onChange={(e) => setTelemetryJson(e.target.value)}
            placeholder='Click "Load Sample Telemetry" or paste [[0.1, 0.0, ...], ...]'
            className="mt-1.5 w-full rounded-xl border border-white/10 bg-[#050608] p-3 font-mono text-xs text-[#d4d8e0]"
          />
        </div>
        <div className="space-y-3 text-xs">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-[#d4d8e0]">
            ML &amp; Post-Processing Controls
          </div>
          {isAutoencoder && (
            <div>
              <label className="block text-[#8b93a2]" htmlFor="ae-score-mode">
                Autoencoder Score Mode
              </label>
              <select
                id="ae-score-mode"
                value={scoreMode}
                onChange={(e) => setScoreMode(e.target.value as ScoreMode)}
                className="mt-1 w-full rounded-lg border border-white/10 bg-[#050608] px-2.5 py-1.5 font-mono text-[#e6e9ef]"
              >
                <option value="target_col">target_col (Primary Telemetry)</option>
                <option value="mean_all">mean_all (Unweighted All Features)</option>
                <option value="standardized_all">standardized_all (MAD Standardized)</option>
                <option value="weighted_target_cmd">weighted_target_cmd (Target + Cmd)</option>
              </select>
            </div>
          )}
          <label className="flex items-center gap-2 text-[#b4bac5]">
            <input
              type="checkbox"
              checked={ppEnabled}
              onChange={(e) => setPpEnabled(e.target.checked)}
              className="accent-[#6b8cae]"
            />
            Enable Post-Processing (Merge &amp; Filter)
          </label>
          <div className="grid grid-cols-2 gap-2.5">
            <div>
              <label className="block text-[#8b93a2]" htmlFor="smoothing-method">
                Smoothing
              </label>
              <select
                id="smoothing-method"
                value={smoothingMethod}
                onChange={(e) => setSmoothingMethod(e.target.value as SmoothingMethod)}
                disabled={!ppEnabled}
                className="mt-1 w-full rounded-lg border border-white/10 bg-[#050608] px-2 py-1.5 font-mono text-[#e6e9ef] disabled:opacity-45"
              >
                <option value="none">none</option>
                <option value="rolling_median">rolling_median</option>
                <option value="ewma">ewma</option>
              </select>
            </div>
            {smoothingMethod === "rolling_median" && (
              <div>
                <label className="block text-[#8b93a2]" htmlFor="rolling-window">
                  Median Window
                </label>
                <input
                  id="rolling-window"
                  type="number"
                  min={1}
                  max={101}
                  value={rollingWindow}
                  disabled={!ppEnabled}
                  onChange={(e) =>
                    setRollingWindow(Math.min(101, Math.max(1, Number(e.target.value) || 5)))
                  }
                  className="mt-1 w-full rounded-lg border border-white/10 bg-[#050608] px-2.5 py-1.5 font-mono text-[#e6e9ef] disabled:opacity-45"
                />
              </div>
            )}
            {smoothingMethod === "ewma" && (
              <div>
                <label className="block text-[#8b93a2]" htmlFor="ewma-alpha">
                  EWMA Alpha
                </label>
                <input
                  id="ewma-alpha"
                  type="number"
                  step={0.05}
                  min={0.05}
                  max={1.0}
                  value={smoothingAlpha}
                  disabled={!ppEnabled}
                  onChange={(e) =>
                    setSmoothingAlpha(
                      Math.min(1.0, Math.max(0.05, Number(e.target.value) || 0.25))
                    )
                  }
                  className="mt-1 w-full rounded-lg border border-white/10 bg-[#050608] px-2.5 py-1.5 font-mono text-[#e6e9ef] disabled:opacity-45"
                />
              </div>
            )}
          </div>
          <div className="grid grid-cols-2 gap-2.5">
            <div>
              <span className="text-[#8b93a2]">Min Length</span>
              <input
                type="number"
                min={1}
                value={minSegLen}
                disabled={!ppEnabled}
                onChange={(e) => setMinSegLen(Math.max(1, Number(e.target.value) || 1))}
                className="mt-1 w-full rounded-lg border border-white/10 bg-[#050608] px-2.5 py-1.5 font-mono text-[#e6e9ef] disabled:opacity-45"
              />
            </div>
            <div>
              <span className="text-[#8b93a2]">Merge Gap</span>
              <input
                type="number"
                min={0}
                value={mergeGap}
                disabled={!ppEnabled}
                onChange={(e) => setMergeGap(Math.max(0, Number(e.target.value) || 0))}
                className="mt-1 w-full rounded-lg border border-white/10 bg-[#050608] px-2.5 py-1.5 font-mono text-[#e6e9ef] disabled:opacity-45"
              />
            </div>
          </div>
        </div>
      </div>

      {error && <EmptyState title="Inference Error" description={error} tone="error" />}

      {result && (
        <div className="space-y-5">
          <div className="grid gap-3.5 sm:grid-cols-2 xl:grid-cols-5">
            <div className="glass-graphite rounded-2xl p-4 text-xs">
              <div className="text-[#8b93a2]">Run ID</div>
              <div className="mt-1 truncate font-mono text-[#9cb4cf]">{result.run_id ?? "—"}</div>
            </div>
            <div className="glass-graphite rounded-2xl p-4 text-xs">
              <div className="text-[#8b93a2]">Evaluated Steps</div>
              <div className="mt-1 font-mono text-lg font-semibold text-[#e6e9ef]">
                {result.evaluated_timesteps}
              </div>
            </div>
            <div className="glass-graphite rounded-2xl p-4 text-xs">
              <div className="text-[#8b93a2]">Applied Threshold</div>
              <div className="mt-1 font-mono text-lg font-semibold text-[#d8b482]">
                {result.applied_threshold.toFixed(4)}
              </div>
            </div>
            <div className="glass-graphite rounded-2xl p-4 text-xs">
              <div className="text-[#8b93a2]">Raw vs Post-Processed</div>
              <div className="mt-1 font-mono text-sm text-[#e6e9ef]">
                {result.raw_predictions.filter(Boolean).length} pts →{" "}
                <span className="text-[#df9ca2]">
                  {result.post_processed_intervals.length} intervals
                </span>
              </div>
            </div>
            <div className="glass-graphite rounded-2xl p-4 text-xs">
              <div className="text-[#8b93a2]">Runtime</div>
              <div className="mt-1 font-mono text-lg font-semibold text-[#e6e9ef]">
                {result.runtime_sec.toFixed(3)}s
              </div>
            </div>
          </div>

          <TelemetryChart
            title={`Anomaly Scores — ${result.chan_id} (${result.model_id})`}
            traces={scoreTraces}
            intervals={postIntervals}
            threshold={result.applied_threshold}
            yTitle="Anomaly Score"
          />

          <div className="glass-obsidian rounded-2xl p-5">
            <h3 className="text-xs font-semibold uppercase tracking-[0.16em] text-[#d4d8e0]">
              Post-Processed Anomaly Intervals
            </h3>
            {result.post_processed_intervals.length === 0 ? (
              <p className="mt-2.5 text-xs text-[#8b93a2]">
                No anomaly intervals exceeded threshold.
              </p>
            ) : (
              <table className="mt-3 w-full text-left text-xs">
                <thead className="border-b border-white/[0.06] text-[#8b93a2]">
                  <tr>
                    <th className="py-2">Start</th>
                    <th className="py-2">End</th>
                    <th className="py-2">Peak Score</th>
                    <th className="py-2">Mean Score</th>
                    <th className="py-2">Severity</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05]">
                  {result.post_processed_intervals.map((iv, idx) => (
                    <tr key={idx}>
                      <td className="py-2.5 font-mono">{iv.start_idx}</td>
                      <td className="py-2.5 font-mono">{iv.end_idx}</td>
                      <td className="py-2.5 font-mono">{iv.peak_score.toFixed(4)}</td>
                      <td className="py-2.5 font-mono">{iv.mean_score.toFixed(4)}</td>
                      <td className="py-2.5">
                        <StatusBadge
                          label={iv.severity.toUpperCase()}
                          tone={iv.severity === "critical" || iv.severity === "high" ? "danger" : "warn"}
                        />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
