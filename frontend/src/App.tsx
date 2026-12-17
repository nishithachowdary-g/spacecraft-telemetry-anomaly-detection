import { BrowserRouter, Route, Routes } from "react-router-dom";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { useBackendHealth } from "./hooks/useBackendHealth";
import { AppLayout } from "./layouts/AppLayout";
import { AnomalyDetectionPage } from "./pages/AnomalyDetectionPage";
import { ModelRegistryPage } from "./pages/ModelRegistryPage";
import { OverviewPage } from "./pages/OverviewPage";
import { PredictionHistoryPage } from "./pages/PredictionHistoryPage";
import { SystemHealthPage } from "./pages/SystemHealthPage";
import { TelemetryExplorerPage } from "./pages/TelemetryExplorerPage";

export function AppRoutes() {
  const { health, connection, errorMessage, refresh } = useBackendHealth();

  return (
    <Routes>
      <Route
        element={
          <AppLayout
            health={health}
            connection={connection}
            errorMessage={errorMessage}
            onRefresh={refresh}
          />
        }
      >
        <Route path="/" element={<OverviewPage health={health} onRefreshHealth={refresh} />} />
        <Route path="/telemetry" element={<TelemetryExplorerPage />} />
        <Route path="/detect" element={<AnomalyDetectionPage />} />
        <Route path="/models" element={<ModelRegistryPage />} />
        <Route path="/history" element={<PredictionHistoryPage />} />
        <Route
          path="/health"
          element={
            <SystemHealthPage
              health={health}
              connection={connection}
              errorMessage={errorMessage}
              onRefresh={refresh}
            />
          }
        />
      </Route>
    </Routes>
  );
}

export default function App() {
  return (
    <ErrorBoundary>
      <BrowserRouter basename={import.meta.env.BASE_URL}>
        <AppRoutes />
      </BrowserRouter>
    </ErrorBoundary>
  );
}
