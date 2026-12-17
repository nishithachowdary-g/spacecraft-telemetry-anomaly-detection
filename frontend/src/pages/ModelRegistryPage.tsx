import { useCallback, useEffect, useState } from "react";
import { EmptyState } from "../components/EmptyState";
import { LoadingSkeleton } from "../components/LoadingSkeleton";
import { StatusBadge } from "../components/StatusBadge";
import { useScrollChoreography } from "../hooks/useScrollChoreography";
import { api } from "../services/api";
import type { ModelDetailResponse, ModelSummary } from "../types/api";

export function ModelRegistryPage() {
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [familyFilter, setFamilyFilter] = useState("");
  const [channelFilter, setChannelFilter] = useState("");
  const [selectedDetail, setSelectedDetail] = useState<ModelDetailResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [detailLoading, setDetailLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const scopeRef = useScrollChoreography([loading, models.length]);

  const loadModels = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.listModels({
        family: familyFilter || undefined,
        chan_id: channelFilter.trim() || undefined,
      });
      setModels(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load model registry");
    } finally {
      setLoading(false);
    }
  }, [familyFilter, channelFilter]);

  useEffect(() => {
    void loadModels();
  }, [loadModels]);

  const inspectModel = async (modelId: string) => {
    setDetailLoading(true);
    try {
      const detail = await api.getModelDetail(modelId);
      setSelectedDetail(detail);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed loading model details");
    } finally {
      setDetailLoading(false);
    }
  };

  if (loading) return <LoadingSkeleton rows={6} />;
  if (error) return <EmptyState title="Model Registry Error" description={error} onRetry={loadModels} tone="error" />;

  return (
    <div ref={scopeRef} className="space-y-6 pb-8">
      <div className="glass-obsidian spatial-card flex flex-wrap items-end gap-4 rounded-2xl p-5">
        <div>
          <label className="block text-[11px] uppercase tracking-wider text-[#8b93a2]" htmlFor="filter-family">
            Model Family
          </label>
          <select
            id="filter-family"
            value={familyFilter}
            onChange={(e) => setFamilyFilter(e.target.value)}
            className="mt-1.5 rounded-xl border border-white/10 bg-[#050608] px-3 py-2 text-xs text-[#e6e9ef]"
          >
            <option value="">All Families</option>
            <option value="lstm_autoencoder">lstm_autoencoder</option>
            <option value="lstm_forecaster">lstm_forecaster</option>
            <option value="isolation_forest">isolation_forest</option>
            <option value="statistical">statistical</option>
          </select>
        </div>

        <div>
          <label className="block text-[11px] uppercase tracking-wider text-[#8b93a2]" htmlFor="filter-chan">
            Channel ID
          </label>
          <input
            id="filter-chan"
            type="text"
            value={channelFilter}
            onChange={(e) => setChannelFilter(e.target.value)}
            placeholder="e.g. P-1"
            className="mt-1.5 rounded-xl border border-white/10 bg-[#050608] px-3 py-2 font-mono text-xs text-[#e6e9ef]"
          />
        </div>
      </div>

      {models.length === 0 ? (
        <EmptyState
          title="No Matching Models"
          description="Adjust family or channel filters, or register trained models."
        />
      ) : (
        <div className="grid gap-5 lg:grid-cols-3">
          <div className="glass-obsidian spatial-card stagger-group overflow-x-auto rounded-2xl p-5 lg:col-span-2">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-white/[0.06] text-[#8b93a2]">
                <tr>
                  <th className="py-2 pr-3">Model ID</th>
                  <th className="py-2 pr-3">Family</th>
                  <th className="py-2 pr-3">Channel</th>
                  <th className="py-2 pr-3">Val Loss</th>
                  <th className="py-2">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.05]">
                {models.map((m) => (
                  <tr key={m.model_id} className="stagger-item hover:bg-white/[0.03]">
                    <td className="py-2.5 pr-3 font-mono text-[#e6e9ef]">{m.model_id}</td>
                    <td className="py-2.5 pr-3">
                      <StatusBadge label={m.model_family} tone="info" />
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-[#9cb4cf]">{m.chan_id}</td>
                    <td className="py-2.5 pr-3 font-mono text-[#d4d8e0]">
                      {m.val_loss !== null ? m.val_loss.toFixed(5) : "—"}
                    </td>
                    <td className="py-2.5">
                      <button
                        type="button"
                        onClick={() => void inspectModel(m.model_id)}
                        className="rounded-lg border border-[#8ba6c4]/30 bg-[#8ba6c4]/10 px-2.5 py-1 text-[#d4d8e0] transition hover:bg-[#8ba6c4]/20"
                      >
                        Inspect
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="glass-graphite spatial-card rounded-2xl p-5 text-xs">
            <h2 className="text-xs font-semibold uppercase tracking-[0.16em] text-[#e6e9ef]">
              Model Intelligence Details
            </h2>
            {detailLoading ? (
              <div className="mt-3">
                <LoadingSkeleton rows={4} />
              </div>
            ) : selectedDetail ? (
              <div className="mt-4 space-y-3.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate font-mono text-[#9cb4cf]">
                    {selectedDetail.model_id}
                  </span>
                  <StatusBadge
                    label={selectedDetail.artifact_status}
                    tone={selectedDetail.artifact_status === "verified" ? "ok" : "danger"}
                  />
                </div>
                <div>
                  <div className="text-[#8b93a2]">Evaluation Protocol</div>
                  <div className="mt-0.5 font-mono text-[#e6e9ef]">
                    {selectedDetail.evaluation_protocol}
                  </div>
                </div>
                <div>
                  <div className="text-[#8b93a2]">Model Config</div>
                  <pre className="mt-1 overflow-x-auto rounded-xl border border-white/[0.06] bg-black/60 p-2.5 font-mono text-[11px] text-[#d4d8e0]">
                    {JSON.stringify(selectedDetail.model_config, null, 2)}
                  </pre>
                </div>
                <div>
                  <div className="text-[#8b93a2]">Evaluation Metrics</div>
                  <pre className="mt-1 overflow-x-auto rounded-xl border border-white/[0.06] bg-black/60 p-2.5 font-mono text-[11px] text-[#d4d8e0]">
                    {JSON.stringify(selectedDetail.evaluation_metrics, null, 2)}
                  </pre>
                </div>
              </div>
            ) : (
              <p className="mt-3 leading-relaxed text-[#8b93a2]">
                Select any registered model to verify SHA-256 artifact integrity and inspect metadata.
              </p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
