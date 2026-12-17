import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowUpRight, Compass, Cpu, Layers, ShieldCheck } from "lucide-react";
import { EmptyState } from "../components/EmptyState";
import { LoadingSkeleton } from "../components/LoadingSkeleton";
import { StatusBadge } from "../components/StatusBadge";
import { useScrollChoreography } from "../hooks/useScrollChoreography";
import { api } from "../services/api";
import type { ChannelSummary, HealthResponse, InferenceRunSummary, ModelSummary } from "../types/api";

interface Props {
  health: HealthResponse | null;
  onRefreshHealth: () => void;
}

const MISSION_MODULES = [
  {
    code: "01 // INGEST",
    title: "NASA SMAP & MSL Streams",
    detail: "Memory-mapped .npy telemetry across 81 deduplicated channels with zero-leakage train/val splits.",
    to: "/telemetry",
    icon: Compass,
  },
  {
    code: "02 // DETECT",
    title: "Dual-Paradigm Neural Scoring",
    detail: "CPU-optimized PyTorch LSTM Forecaster & LSTM Autoencoder with causal post-processing.",
    to: "/detect",
    icon: ShieldCheck,
  },
  {
    code: "03 // REGISTRY",
    title: "SHA-256 Verified Artifacts",
    detail: "Protocol-locked JSON registry with bounded LRU cache (max 4 models) for 8 GB RAM.",
    to: "/models",
    icon: Cpu,
  },
  {
    code: "04 // PERSIST",
    title: "SQLite Mission Ledger",
    detail: "Atomic foreign-keyed inference runs and severity-ranked anomaly intervals.",
    to: "/history",
    icon: Layers,
  },
];

export function OverviewPage({ health, onRefreshHealth }: Props) {
  const [channels, setChannels] = useState<ChannelSummary[]>([]);
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [runs, setRuns] = useState<InferenceRunSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const scopeRef = useScrollChoreography([loading, runs.length, models.length]);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [chResp, modResp, runResp] = await Promise.all([
        api.listChannels({ limit: 200 }),
        api.listModels(),
        api.listPredictions({ limit: 8 }),
      ]);
      setChannels(chResp.channels);
      setModels(modResp);
      setRuns(runResp.runs);
      onRefreshHealth();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load overview data");
    } finally {
      setLoading(false);
    }
  }, [onRefreshHealth]);

  useEffect(() => {
    void load();
  }, [load]);

  if (loading) return <LoadingSkeleton rows={6} />;
  if (error) return <EmptyState title="Overview Unavailable" description={error} onRetry={load} tone="error" />;

  const smapCount = channels.filter((c) => c.spacecraft === "SMAP").length;
  const mslCount = channels.filter((c) => c.spacecraft === "MSL").length;
  const totalIntervals = runs.reduce((acc, r) => acc + r.interval_count, 0);

  return (
    <div ref={scopeRef} className="space-y-8 pb-10">
      {/* Cinematic Planetary Hero */}
      <section className="glass-obsidian spatial-card relative overflow-hidden rounded-3xl p-7 sm:p-10">
        <div className="parallax-slow max-w-2xl space-y-4">
          <div className="inline-flex items-center gap-2 rounded-full border border-[#8ba6c4]/25 bg-white/[0.03] px-3 py-1 text-[11px] tracking-[0.18em] uppercase text-[#9cb4cf]">
            <span className="h-1.5 w-1.5 rounded-full bg-[#8ba6c4]" />
            Orbital Telemetry Intelligence
          </div>
          <h2 className="text-3xl font-semibold tracking-tight text-[#f1f3f7] sm:text-4xl">
            Deep-Space Anomaly Detection &amp; Mission Monitoring
          </h2>
          <p className="text-sm leading-relaxed text-[#8b93a2]">
            Real-time CPU inference over NASA SMAP satellite and MSL Curiosity rover telemetry,
            backed by SHA-256 verified PyTorch models, bounded LRU caching, and SQLite persistence.
          </p>
          <div className="flex flex-wrap gap-3 pt-2">
            <Link
              to="/detect"
              className="inline-flex items-center gap-2 rounded-xl border border-[#8ba6c4]/35 bg-[#161c26]/90 px-4 py-2.5 text-xs font-semibold tracking-wide text-[#e6e9ef] transition hover:border-[#8ba6c4]/60 hover:bg-[#1d2533]"
            >
              Launch Detection Workstation
              <ArrowUpRight className="h-3.5 w-3.5 text-[#8ba6c4]" />
            </Link>
            <Link
              to="/telemetry"
              className="inline-flex items-center gap-2 rounded-xl border border-white/10 bg-black/50 px-4 py-2.5 text-xs font-medium text-[#b4bac5] transition hover:border-white/20 hover:text-[#e6e9ef]"
            >
              Explore Raw Telemetry
            </Link>
          </div>
        </div>
      </section>

      {/* Spatial KPI Cards */}
      <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="glass-obsidian spatial-card rounded-2xl p-5">
          <div className="text-[11px] font-medium uppercase tracking-[0.16em] text-[#8b93a2]">
            Available Channels
          </div>
          <div className="mt-2.5 font-mono text-3xl font-semibold text-[#e6e9ef]">
            {channels.length}
          </div>
          <div className="mt-2 text-xs text-[#8ba6c4]">
            SMAP: {smapCount} · MSL: {mslCount}
          </div>
        </div>

        <div className="glass-obsidian spatial-card rounded-2xl p-5">
          <div className="text-[11px] font-medium uppercase tracking-[0.16em] text-[#8b93a2]">
            Model Registry
          </div>
          <div className="mt-2.5 font-mono text-3xl font-semibold text-[#e6e9ef]">
            {models.length}
          </div>
          <div className="mt-2 text-xs text-[#8b93a2]">
            LRU Cache:{" "}
            <span className="font-mono text-[#d4d8e0]">
              {health ? `${health.cache.loaded_count}/${health.cache.max_size}` : "—"}
            </span>
          </div>
        </div>

        <div className="glass-obsidian spatial-card rounded-2xl p-5">
          <div className="text-[11px] font-medium uppercase tracking-[0.16em] text-[#8b93a2]">
            Recent Inference Runs
          </div>
          <div className="mt-2.5 font-mono text-3xl font-semibold text-[#e6e9ef]">
            {runs.length}
          </div>
          <div className="mt-2 text-xs text-[#8b93a2]">
            Detected intervals:{" "}
            <span className="font-mono text-[#d8b482]">{totalIntervals}</span>
          </div>
        </div>

        <div className="glass-obsidian spatial-card rounded-2xl p-5">
          <div className="text-[11px] font-medium uppercase tracking-[0.16em] text-[#8b93a2]">
            Platform Status
          </div>
          <div className="mt-3">
            <StatusBadge
              label={health?.status === "ok" ? "Operational" : "Degraded"}
              tone={health?.status === "ok" ? "ok" : "warn"}
            />
          </div>
          <div className="mt-2.5 text-xs text-[#8b93a2]">
            SQLite: {health?.database.status ?? "unknown"} · CPU:{" "}
            {health?.cpu_inference_available ? "Available" : "Unavailable"}
          </div>
        </div>
      </section>

      {/* Horizontal Architecture Strip */}
      <section className="stagger-group space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="text-xs font-semibold uppercase tracking-[0.18em] text-[#8b93a2]">
            System Architecture Pipeline
          </h3>
        </div>
        <div className="flex snap-x snap-mandatory gap-4 overflow-x-auto pb-2">
          {MISSION_MODULES.map(({ code, title, detail, to, icon: Icon }) => (
            <Link
              key={code}
              to={to}
              className="glass-graphite stagger-item min-w-[260px] flex-1 snap-start rounded-2xl p-4 transition hover:border-[#8ba6c4]/35"
            >
              <div className="flex items-center justify-between text-[10px] font-mono tracking-[0.18em] text-[#6b8cae]">
                <span>{code}</span>
                <Icon className="h-3.5 w-3.5 text-[#8ba6c4]" />
              </div>
              <div className="mt-2 text-sm font-semibold text-[#e6e9ef]">{title}</div>
              <p className="mt-1.5 text-xs leading-relaxed text-[#8b93a2]">{detail}</p>
            </Link>
          ))}
        </div>
      </section>

      {/* Live Tables */}
      <div className="grid gap-6 lg:grid-cols-2">
        <section className="glass-obsidian spatial-card stagger-group rounded-2xl p-5">
          <div className="flex items-center justify-between border-b border-white/[0.06] pb-3">
            <h2 className="text-xs font-semibold uppercase tracking-[0.16em] text-[#d4d8e0]">
              Recent Inference Runs
            </h2>
            <Link to="/history" className="text-xs text-[#8ba6c4] hover:underline">
              View All
            </Link>
          </div>
          {runs.length === 0 ? (
            <div className="mt-4">
              <EmptyState
                title="No Inference Runs Recorded"
                description="Run anomaly detection on any channel to persist results into SQLite."
              />
            </div>
          ) : (
            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-white/[0.06] text-[#8b93a2]">
                  <tr>
                    <th className="py-2 pr-3">Channel</th>
                    <th className="py-2 pr-3">Model</th>
                    <th className="py-2 pr-3">Steps</th>
                    <th className="py-2 pr-3">Intervals</th>
                    <th className="py-2">Runtime</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05]">
                  {runs.map((r) => (
                    <tr key={r.run_id} className="stagger-item hover:bg-white/[0.03]">
                      <td className="py-2.5 pr-3 font-mono text-[#9cb4cf]">{r.chan_id}</td>
                      <td className="py-2.5 pr-3 font-mono text-[#d4d8e0]">{r.model_id}</td>
                      <td className="py-2.5 pr-3 font-mono">{r.evaluated_timesteps}</td>
                      <td className="py-2.5 pr-3">
                        <StatusBadge
                          label={String(r.interval_count)}
                          tone={r.interval_count > 0 ? "danger" : "ok"}
                        />
                      </td>
                      <td className="py-2.5 font-mono text-[#8b93a2]">
                        {r.runtime_sec.toFixed(3)}s
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section className="glass-obsidian spatial-card stagger-group rounded-2xl p-5">
          <div className="flex items-center justify-between border-b border-white/[0.06] pb-3">
            <h2 className="text-xs font-semibold uppercase tracking-[0.16em] text-[#d4d8e0]">
              Registered Models
            </h2>
            <Link to="/models" className="text-xs text-[#8ba6c4] hover:underline">
              Open Registry
            </Link>
          </div>
          {models.length === 0 ? (
            <div className="mt-4">
              <EmptyState
                title="No Models Registered"
                description="Register trained models in artifacts/registry/registry.json."
              />
            </div>
          ) : (
            <div className="mt-3 space-y-2.5">
              {models.slice(0, 6).map((m) => (
                <div
                  key={m.model_id}
                  className="stagger-item flex items-center justify-between rounded-xl border border-white/[0.06] bg-black/45 px-3.5 py-2.5 text-xs"
                >
                  <div>
                    <div className="font-mono font-medium text-[#e6e9ef]">{m.model_id}</div>
                    <div className="text-[#8b93a2]">
                      {m.model_family} · Channel{" "}
                      <span className="font-mono text-[#9cb4cf]">{m.chan_id}</span>
                    </div>
                  </div>
                  <div className="text-right font-mono text-[#8b93a2]">
                    {m.val_loss !== null ? `val_loss ${m.val_loss.toFixed(4)}` : "—"}
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
