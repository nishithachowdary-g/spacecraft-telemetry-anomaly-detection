import { EmptyState } from "../components/EmptyState";
import { StatusBadge } from "../components/StatusBadge";
import { useScrollChoreography } from "../hooks/useScrollChoreography";
import type { ConnectionState } from "../hooks/useBackendHealth";
import type { HealthResponse } from "../types/api";

interface Props {
  health: HealthResponse | null;
  connection: ConnectionState;
  errorMessage: string | null;
  onRefresh: () => void;
}

export function SystemHealthPage({ health, connection, errorMessage, onRefresh }: Props) {
  const scopeRef = useScrollChoreography([connection, health?.cache.loaded_count]);

  if (connection === "disconnected" || !health) {
    return (
      <EmptyState
        title="Backend Unreachable"
        description={errorMessage ?? "FastAPI health endpoint did not respond."}
        onRetry={onRefresh}
        tone="error"
      />
    );
  }

  return (
    <div ref={scopeRef} className="grid gap-5 pb-8 md:grid-cols-2">
      <div className="glass-obsidian spatial-card space-y-3.5 rounded-2xl p-6 text-xs">
        <div className="flex items-center justify-between">
          <h2 className="text-xs font-semibold uppercase tracking-[0.16em] text-[#e6e9ef]">
            Core Services
          </h2>
          <StatusBadge
            label={health.status.toUpperCase()}
            tone={health.status === "ok" ? "ok" : "warn"}
          />
        </div>
        <div className="flex justify-between border-t border-white/[0.06] pt-3.5">
          <span className="text-[#8b93a2]">Version / Uptime</span>
          <span className="font-mono text-[#e6e9ef]">
            v{health.app_version ?? "0.1.0"} ·{" "}
            {health.uptime_seconds !== undefined ? `${health.uptime_seconds.toFixed(1)}s` : "—"}
          </span>
        </div>
        <div className="flex justify-between">
          <span className="text-[#8b93a2]">SQLite Database</span>
          <StatusBadge
            label={`${health.database.status} (v${health.database.schema_version ?? "?"})`}
            tone={health.database.status === "ok" ? "ok" : "danger"}
          />
        </div>
        <div className="flex justify-between">
          <span className="text-[#8b93a2]">Model Registry</span>
          <StatusBadge
            label={`${health.registry.status} (${health.registry.verified_models ?? health.registry.registered_models ?? 0}/${health.registry.registered_models ?? 0} verified)`}
            tone={health.registry.status === "ok" ? "ok" : "danger"}
          />
        </div>
        <div className="flex justify-between">
          <span className="text-[#8b93a2]">CPU Inference (PyTorch)</span>
          <StatusBadge
            label={health.cpu_inference_available ? "Available" : "Unavailable"}
            tone={health.cpu_inference_available ? "ok" : "danger"}
          />
        </div>
      </div>

      <div className="glass-graphite spatial-card space-y-3.5 rounded-2xl p-6 text-xs">
        <h2 className="text-xs font-semibold uppercase tracking-[0.16em] text-[#e6e9ef]">
          Bounded LRU Model Cache
        </h2>
        <div className="grid grid-cols-2 gap-3 border-t border-white/[0.06] pt-3.5">
          <div>
            <div className="text-[#8b93a2]">Loaded / Capacity</div>
            <div className="mt-1 font-mono text-lg font-semibold text-[#9cb4cf]">
              {health.cache.loaded_count} / {health.cache.max_size}
            </div>
          </div>
          <div>
            <div className="text-[#8b93a2]">Hits / Misses / Evictions</div>
            <div className="mt-1 font-mono text-lg font-semibold text-[#e6e9ef]">
              {health.cache.hits} / {health.cache.misses} / {health.cache.evictions}
            </div>
          </div>
        </div>
        <div>
          <div className="text-[#8b93a2]">Currently Cached Model IDs</div>
          {health.cache.cached_model_ids.length === 0 ? (
            <div className="mt-1.5 text-[#8b93a2]">
              Cache is empty (lazy load on first /predict)
            </div>
          ) : (
            <ul className="mt-1.5 space-y-1 font-mono text-[#9cb4cf]">
              {health.cache.cached_model_ids.map((id) => (
                <li key={id}>• {id}</li>
              ))}
            </ul>
          )}
        </div>
      </div>
      <div className="glass-obsidian spatial-card space-y-3 rounded-2xl p-6 text-xs md:col-span-2">
        <h2 className="text-xs font-semibold uppercase tracking-[0.16em] text-[#e6e9ef]">
          Recent Operational Failures
        </h2>
        {!health.recent_failures || health.recent_failures.length === 0 ? (
          <div className="border-t border-white/[0.06] pt-3 text-[#8b93a2]">
            No recent inference or operational failures recorded in this session.
          </div>
        ) : (
          <div className="space-y-2 border-t border-white/[0.06] pt-3">
            {health.recent_failures.map((f, idx) => (
              <div
                key={`${f.timestamp_utc}-${idx}`}
                className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-white/[0.06] bg-[#050608]/80 px-3 py-2"
              >
                <span className="font-mono text-[#d48b8b]">{f.error_code}</span>
                <span className="flex-1 truncate text-[#b4bac5]">{f.detail}</span>
                <span className="font-mono text-[11px] text-[#8b93a2]">{f.timestamp_utc}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
