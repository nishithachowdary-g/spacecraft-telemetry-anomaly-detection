import { useCallback, useEffect, useState } from "react";
import type { Data } from "plotly.js";
import { EmptyState } from "../components/EmptyState";
import { LoadingSkeleton } from "../components/LoadingSkeleton";
import { StatusBadge } from "../components/StatusBadge";
import { TelemetryChart } from "../components/TelemetryChart";
import { useScrollChoreography } from "../hooks/useScrollChoreography";
import { api } from "../services/api";
import type { ChannelSummary, ChannelTelemetryResponse } from "../types/api";

// Desaturated Deep Space trace palette (steel-blue, silver, slate, brass)
const TRACE_COLORS = ["#7a9bc2", "#d4d8e0", "#6c7a8e", "#b8864b", "#5c7694"];

export function TelemetryExplorerPage() {
  const [channels, setChannels] = useState<ChannelSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [split, setSplit] = useState<"train" | "test">("test");
  const [offset, setOffset] = useState(0);
  const [limit, setLimit] = useState(800);
  const [featureInput, setFeatureInput] = useState("0");
  const [telemetry, setTelemetry] = useState<ChannelTelemetryResponse | null>(null);
  const [loadingChannels, setLoadingChannels] = useState(true);
  const [loadingSeries, setLoadingSeries] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const scopeRef = useScrollChoreography([loadingChannels, telemetry?.chan_id]);

  useEffect(() => {
    let active = true;
    setLoadingChannels(true);
    api
      .listChannels({ limit: 200 })
      .then((res) => {
        if (!active) return;
        setChannels(res.channels);
        if (res.channels.length > 0) {
          const preferred = res.channels.find((c) => c.chan_id === "P-1") ?? res.channels[0];
          setSelectedId(preferred.chan_id);
        }
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Failed loading channels");
      })
      .finally(() => {
        if (active) setLoadingChannels(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const loadSeries = useCallback(async () => {
    if (!selectedId) return;
    setLoadingSeries(true);
    setError(null);
    try {
      const data = await api.getChannelTelemetry(selectedId, {
        split,
        offset,
        limit,
        features: featureInput.trim() || "0",
      });
      setTelemetry(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed loading telemetry");
      setTelemetry(null);
    } finally {
      setLoadingSeries(false);
    }
  }, [selectedId, split, offset, limit, featureInput]);

  useEffect(() => {
    void loadSeries();
  }, [loadSeries]);

  if (loadingChannels) return <LoadingSkeleton rows={6} />;

  const selectedMeta = channels.find((c) => c.chan_id === selectedId);
  const traces: Data[] = telemetry
    ? Object.entries(telemetry.series).map(([key, vals], idx) => ({
        x: telemetry.timestamps,
        y: vals,
        type: "scatter",
        mode: "lines",
        name: key === "f0" ? "Telemetry (f0)" : `Command (${key})`,
        line: { color: TRACE_COLORS[idx % TRACE_COLORS.length], width: 1.5 },
      }))
    : [];

  const intervals =
    telemetry?.anomaly_sequences
      .filter(([s, e]) => e >= telemetry.offset && s <= telemetry.offset + telemetry.limit)
      .map(([s, e]) => ({ start: s, end: e })) ?? [];

  return (
    <div ref={scopeRef} className="space-y-6 pb-8">
      <div className="glass-obsidian spatial-card grid gap-4 rounded-2xl p-5 md:grid-cols-5">
        <div>
          <label className="block text-[11px] uppercase tracking-wider text-[#8b93a2]" htmlFor="explorer-channel">
            Channel
          </label>
          <select
            id="explorer-channel"
            value={selectedId}
            onChange={(e) => {
              setSelectedId(e.target.value);
              setOffset(0);
            }}
            className="mt-1.5 w-full rounded-xl border border-white/10 bg-[#050608] px-3 py-2 text-xs text-[#e6e9ef]"
          >
            {channels.map((c) => (
              <option key={c.chan_id} value={c.chan_id}>
                {c.chan_id} ({c.spacecraft})
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="block text-[11px] uppercase tracking-wider text-[#8b93a2]" htmlFor="explorer-split">
            Split
          </label>
          <select
            id="explorer-split"
            value={split}
            onChange={(e) => {
              setSplit(e.target.value as "train" | "test");
              setOffset(0);
            }}
            className="mt-1.5 w-full rounded-xl border border-white/10 bg-[#050608] px-3 py-2 text-xs text-[#e6e9ef]"
          >
            <option value="test">Test Stream (Labeled)</option>
            <option value="train">Train Stream (Nominal)</option>
          </select>
        </div>

        <div>
          <label className="block text-[11px] uppercase tracking-wider text-[#8b93a2]" htmlFor="explorer-offset">
            Offset
          </label>
          <input
            id="explorer-offset"
            type="number"
            min={0}
            step={200}
            value={offset}
            onChange={(e) => setOffset(Math.max(0, Number(e.target.value) || 0))}
            className="mt-1.5 w-full rounded-xl border border-white/10 bg-[#050608] px-3 py-2 font-mono text-xs text-[#e6e9ef]"
          />
        </div>

        <div>
          <label className="block text-[11px] uppercase tracking-wider text-[#8b93a2]" htmlFor="explorer-limit">
            Window Points (max 2000)
          </label>
          <input
            id="explorer-limit"
            type="number"
            min={50}
            max={2000}
            step={100}
            value={limit}
            onChange={(e) => setLimit(Math.min(2000, Math.max(50, Number(e.target.value) || 500)))}
            className="mt-1.5 w-full rounded-xl border border-white/10 bg-[#050608] px-3 py-2 font-mono text-xs text-[#e6e9ef]"
          />
        </div>

        <div>
          <label className="block text-[11px] uppercase tracking-wider text-[#8b93a2]" htmlFor="explorer-features">
            Feature Indices (csv)
          </label>
          <input
            id="explorer-features"
            type="text"
            value={featureInput}
            onChange={(e) => setFeatureInput(e.target.value)}
            placeholder="0,1,2"
            className="mt-1.5 w-full rounded-xl border border-white/10 bg-[#050608] px-3 py-2 font-mono text-xs text-[#e6e9ef]"
          />
        </div>
      </div>

      {selectedMeta && (
        <div className="glass-graphite spatial-card flex flex-wrap items-center gap-3 rounded-2xl px-5 py-3.5 text-xs">
          <StatusBadge label={selectedMeta.spacecraft} tone="info" />
          <span className="text-[#8b93a2]">
            Features: <strong className="font-mono text-[#e6e9ef]">{selectedMeta.feature_count}</strong>
          </span>
          {telemetry && (
            <span className="text-[#8b93a2]">
              Total {split} steps:{" "}
              <strong className="font-mono text-[#e6e9ef]">{telemetry.total_timesteps}</strong>
            </span>
          )}
          {selectedMeta.metadata.anomaly_classes && (
            <span className="text-[#8b93a2]">
              Classes:{" "}
              <span className="text-[#d4d8e0]">
                {(selectedMeta.metadata.anomaly_classes as string[]).join(", ")}
              </span>
            </span>
          )}
        </div>
      )}

      {loadingSeries ? (
        <LoadingSkeleton rows={6} />
      ) : error ? (
        <EmptyState title="Telemetry Load Failed" description={error} onRetry={loadSeries} tone="error" />
      ) : telemetry ? (
        <TelemetryChart
          title={`${telemetry.chan_id} — ${telemetry.split.toUpperCase()} Telemetry [${telemetry.offset}..${
            telemetry.offset + telemetry.timestamps.length - 1
          }]`}
          traces={traces}
          intervals={intervals}
          yTitle="Telemetry Value"
          height={440}
        />
      ) : (
        <EmptyState title="No Telemetry Selected" description="Choose a channel to inspect." />
      )}
    </div>
  );
}
