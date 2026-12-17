import { useCallback, useEffect, useState } from "react";
import { EmptyState } from "../components/EmptyState";
import { LoadingSkeleton } from "../components/LoadingSkeleton";
import { StatusBadge } from "../components/StatusBadge";
import { useScrollChoreography } from "../hooks/useScrollChoreography";
import { api } from "../services/api";
import type { AnomalyDetectionRecord, InferenceRunSummary } from "../types/api";

export function PredictionHistoryPage() {
  const [runs, setRuns] = useState<InferenceRunSummary[]>([]);
  const [chanFilter, setChanFilter] = useState("");
  const [offset, setOffset] = useState(0);
  const limit = 20;
  const [selectedRun, setSelectedRun] = useState<InferenceRunSummary | null>(null);
  const [anomalies, setAnomalies] = useState<AnomalyDetectionRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const scopeRef = useScrollChoreography([loading, runs.length]);

  const loadRuns = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.listPredictions({
        limit,
        offset,
        chan_id: chanFilter.trim() || undefined,
      });
      setRuns(res.runs);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed loading prediction history");
    } finally {
      setLoading(false);
    }
  }, [offset, chanFilter]);

  useEffect(() => {
    void loadRuns();
  }, [loadRuns]);

  const inspectRun = async (runId: string) => {
    try {
      const [run, anoms] = await Promise.all([
        api.getPredictionRun(runId),
        api.getPredictionAnomalies(runId),
      ]);
      setSelectedRun(run);
      setAnomalies(anoms);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed loading run details");
    }
  };

  if (loading) return <LoadingSkeleton rows={6} />;
  if (error) return <EmptyState title="History Unavailable" description={error} onRetry={loadRuns} tone="error" />;

  return (
    <div ref={scopeRef} className="space-y-6 pb-8">
      <div className="glass-obsidian spatial-card flex flex-wrap items-center justify-between gap-4 rounded-2xl p-5">
        <div className="flex items-center gap-3">
          <label className="text-[11px] uppercase tracking-wider text-[#8b93a2]" htmlFor="hist-chan">
            Filter Channel
          </label>
          <input
            id="hist-chan"
            type="text"
            value={chanFilter}
            onChange={(e) => {
              setChanFilter(e.target.value);
              setOffset(0);
            }}
            placeholder="e.g. P-1"
            className="rounded-xl border border-white/10 bg-[#050608] px-3 py-1.5 font-mono text-xs text-[#e6e9ef]"
          />
        </div>
        <div className="flex items-center gap-2 text-xs">
          <button
            type="button"
            disabled={offset === 0}
            onClick={() => setOffset(Math.max(0, offset - limit))}
            className="rounded-lg border border-white/10 bg-black/50 px-3 py-1.5 text-[#d4d8e0] disabled:opacity-40"
          >
            Prev
          </button>
          <span className="font-mono text-[#8b93a2]">Offset {offset}</span>
          <button
            type="button"
            disabled={runs.length < limit}
            onClick={() => setOffset(offset + limit)}
            className="rounded-lg border border-white/10 bg-black/50 px-3 py-1.5 text-[#d4d8e0] disabled:opacity-40"
          >
            Next
          </button>
        </div>
      </div>

      {runs.length === 0 ? (
        <EmptyState
          title="No Inference Runs Found"
          description="Execute a prediction in the Anomaly Detection workspace to view history here."
        />
      ) : (
        <div className="grid gap-5 lg:grid-cols-3">
          <div className="glass-obsidian spatial-card stagger-group overflow-x-auto rounded-2xl p-5 lg:col-span-2">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-white/[0.06] text-[#8b93a2]">
                <tr>
                  <th className="py-2 pr-3">Run ID</th>
                  <th className="py-2 pr-3">Channel</th>
                  <th className="py-2 pr-3">Model</th>
                  <th className="py-2 pr-3">Intervals</th>
                  <th className="py-2 pr-3">Runtime</th>
                  <th className="py-2">Inspect</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.05]">
                {runs.map((r) => (
                  <tr key={r.run_id} className="stagger-item hover:bg-white/[0.03]">
                    <td className="py-2.5 pr-3 font-mono text-[#d4d8e0]">{r.run_id.slice(0, 10)}…</td>
                    <td className="py-2.5 pr-3 font-mono text-[#9cb4cf]">{r.chan_id}</td>
                    <td className="py-2.5 pr-3 font-mono text-[#8b93a2]">{r.model_id}</td>
                    <td className="py-2.5 pr-3">
                      <StatusBadge
                        label={String(r.interval_count)}
                        tone={r.interval_count > 0 ? "danger" : "ok"}
                      />
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-[#8b93a2]">
                      {r.runtime_sec.toFixed(3)}s
                    </td>
                    <td className="py-2.5">
                      <button
                        type="button"
                        onClick={() => void inspectRun(r.run_id)}
                        className="rounded-lg border border-[#8ba6c4]/30 bg-[#8ba6c4]/10 px-2.5 py-1 text-[#d4d8e0] transition hover:bg-[#8ba6c4]/20"
                      >
                        Details
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="glass-graphite spatial-card rounded-2xl p-5 text-xs">
            <h2 className="text-xs font-semibold uppercase tracking-[0.16em] text-[#e6e9ef]">
              Mission Run Details
            </h2>
            {selectedRun ? (
              <div className="mt-4 space-y-3">
                <div className="truncate font-mono text-[#9cb4cf]">{selectedRun.run_id}</div>
                <div className="text-[#8b93a2]">
                  Executed: <span className="text-[#e6e9ef]">{selectedRun.executed_at_utc}</span>
                </div>
                <div className="text-[#8b93a2]">
                  Threshold:{" "}
                  <span className="font-mono text-[#d8b482]">
                    {selectedRun.applied_threshold.toFixed(4)}
                  </span>
                </div>
                <div className="text-[#8b93a2]">Detected Intervals ({anomalies.length}):</div>
                {anomalies.length === 0 ? (
                  <p className="text-[#8b93a2]">None</p>
                ) : (
                  <div className="space-y-2">
                    {anomalies.map((a) => (
                      <div
                        key={a.detection_id}
                        className="rounded-xl border border-white/[0.06] bg-black/55 p-2.5"
                      >
                        <div className="flex justify-between font-mono text-[#e6e9ef]">
                          <span>
                            [{a.start_idx}, {a.end_idx}]
                          </span>
                          <StatusBadge label={a.severity.toUpperCase()} tone="danger" />
                        </div>
                        <div className="mt-1 text-[11px] text-[#8b93a2]">
                          Peak {a.peak_score.toFixed(3)} · Mean {a.mean_score.toFixed(3)}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              <p className="mt-3 leading-relaxed text-[#8b93a2]">
                Select a run to inspect persisted anomaly intervals.
              </p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
