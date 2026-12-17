import { useCallback, useEffect, useState } from "react";
import { api } from "../services/api";
import type { HealthResponse } from "../types/api";

export type ConnectionState = "loading" | "connected" | "disconnected" | "error";

export function useBackendHealth(pollIntervalMs = 30000) {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [connection, setConnection] = useState<ConnectionState>("loading");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const data = await api.getHealth();
      setHealth(data);
      setConnection(data.status === "ok" ? "connected" : "error");
      setErrorMessage(null);
    } catch (err) {
      setHealth(null);
      setConnection("disconnected");
      setErrorMessage(err instanceof Error ? err.message : "Backend unavailable");
    }
  }, []);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => void refresh(), pollIntervalMs);
    return () => window.clearInterval(timer);
  }, [refresh, pollIntervalMs]);

  return { health, connection, errorMessage, refresh };
}
