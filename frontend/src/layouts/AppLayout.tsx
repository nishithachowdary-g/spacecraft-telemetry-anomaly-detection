import {
  Activity,
  Cpu,
  Database,
  History,
  LayoutDashboard,
  LineChart,
  RefreshCw,
  Satellite,
  ShieldAlert,
} from "lucide-react";
import { Suspense, lazy } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import { StatusBadge } from "../components/StatusBadge";
import type { ConnectionState } from "../hooks/useBackendHealth";
import type { HealthResponse } from "../types/api";

const SpaceCanvas = lazy(() =>
  import("../components/SpaceCanvas").then((mod) => ({ default: mod.SpaceCanvas }))
);

interface Props {
  health: HealthResponse | null;
  connection: ConnectionState;
  errorMessage: string | null;
  onRefresh: () => void;
}

const NAV_ITEMS = [
  { to: "/", label: "Overview", icon: LayoutDashboard },
  { to: "/telemetry", label: "Telemetry Explorer", icon: LineChart },
  { to: "/detect", label: "Anomaly Detection", icon: ShieldAlert },
  { to: "/models", label: "Model Registry", icon: Cpu },
  { to: "/history", label: "Prediction History", icon: History },
  { to: "/health", label: "System Health", icon: Activity },
];

export function AppLayout({ health, connection, errorMessage, onRefresh }: Props) {
  const location = useLocation();
  const current = NAV_ITEMS.find((n) => n.to === location.pathname)?.label ?? "SPACECRAFT AI";

  const connBadge =
    connection === "connected" ? (
      <StatusBadge label="Backend Connected" tone="ok" />
    ) : connection === "loading" ? (
      <StatusBadge label="Connecting..." tone="info" />
    ) : (
      <StatusBadge label="Backend Disconnected" tone="danger" />
    );

  return (
    <div className="relative flex min-h-screen bg-black text-[#d4d8e0]">
      <Suspense fallback={null}>
        <SpaceCanvas />
      </Suspense>

      {/* Translucent Obsidian Sidebar */}
      <aside className="sticky top-0 z-20 hidden h-screen w-64 shrink-0 flex-col border-r border-white/[0.07] bg-[#050608]/75 backdrop-blur-xl lg:flex">
        <div className="flex items-center gap-3 border-b border-white/[0.07] px-5 py-5">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-[#8ba6c4]/30 bg-[#12151c]/80 text-[#9cb4cf]">
            <Satellite className="h-4.5 w-4.5" />
          </div>
          <div>
            <div className="text-xs font-semibold tracking-[0.22em] text-[#e6e9ef]">
              SPACECRAFT AI
            </div>
            <div className="text-[10px] tracking-[0.16em] text-[#6b8cae]">
              DEEP SPACE TELEMETRY
            </div>
          </div>
        </div>

        <nav className="flex-1 space-y-1 p-3.5" aria-label="Primary Navigation">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === "/"}
              className={({ isActive }) =>
                `flex items-center gap-3 rounded-xl px-3.5 py-2.5 text-xs font-medium tracking-wide transition-all ${
                  isActive
                    ? "border border-[#8ba6c4]/25 bg-[#12151c]/85 text-[#e6e9ef] shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]"
                    : "border border-transparent text-[#8b93a2] hover:bg-white/[0.04] hover:text-[#d4d8e0]"
                }`
              }
            >
              <Icon className="h-4 w-4 shrink-0 text-[#8ba6c4]" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="border-t border-white/[0.07] p-4 text-[11px] text-[#8b93a2]">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5">
              <Database className="h-3.5 w-3.5 text-[#6b8cae]" />
              SQLite
            </span>
            <span className="font-mono text-[#d4d8e0]">
              {health?.database.status === "ok" ? `v${health.database.schema_version ?? 1}` : "—"}
            </span>
          </div>
          <div className="mt-2.5 flex items-center justify-between">
            <span>LRU Model Cache</span>
            <span className="font-mono text-[#d4d8e0]">
              {health ? `${health.cache.loaded_count}/${health.cache.max_size}` : "—"}
            </span>
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="relative z-10 flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.07] bg-[#050608]/70 px-6 py-3.5 backdrop-blur-xl">
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="text-sm font-semibold tracking-[0.12em] uppercase text-[#e6e9ef]">
              {current}
            </h1>
            <nav className="flex flex-wrap gap-1 lg:hidden" aria-label="Mobile Navigation">
              {NAV_ITEMS.map(({ to, label }) => (
                <NavLink
                  key={to}
                  to={to}
                  end={to === "/"}
                  className={({ isActive }) =>
                    `rounded-lg px-2 py-1 text-[11px] ${
                      isActive
                        ? "border border-[#8ba6c4]/30 bg-[#12151c] text-[#e6e9ef]"
                        : "text-[#8b93a2]"
                    }`
                  }
                >
                  {label}
                </NavLink>
              ))}
            </nav>
          </div>

          <div className="flex items-center gap-2.5">
            {connBadge}
            {health && (
              <StatusBadge
                label={health.cpu_inference_available ? "CPU Ready" : "CPU Unavailable"}
                tone={health.cpu_inference_available ? "info" : "warn"}
              />
            )}
            <button
              type="button"
              onClick={onRefresh}
              className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-[#0b0d12]/80 px-3 py-1.5 text-xs font-medium text-[#d4d8e0] transition hover:border-[#8ba6c4]/35 hover:bg-[#12151c]"
            >
              <RefreshCw className="h-3.5 w-3.5 text-[#8ba6c4]" />
              Refresh
            </button>
          </div>
        </header>

        {connection === "disconnected" && (
          <div className="mx-6 mt-4 rounded-xl border border-[#a64d55]/40 bg-[#12080a]/85 px-4 py-3 text-xs text-[#df9ca2] backdrop-blur-md">
            <strong>Backend Disconnected:</strong>{" "}
            {errorMessage ?? "Unable to reach FastAPI server."}
          </div>
        )}

        <main className="flex-1 px-6 py-6">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
