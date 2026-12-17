import React from "react";

interface State {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends React.Component<{ children: React.ReactNode }, State> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, message: "" };
  }

  static getDerivedStateFromError(error: Error): State {
    return { hasError: true, message: error.message || "Unexpected rendering error" };
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="m-6 rounded-xl border border-rose-500/40 bg-rose-950/30 p-6 text-rose-200">
          <h2 className="text-lg font-semibold">Interface Error</h2>
          <p className="mt-2 text-sm text-rose-300">{this.state.message}</p>
          <button
            type="button"
            onClick={() => window.location.reload()}
            className="mt-4 rounded-lg border border-rose-400/40 bg-rose-500/20 px-4 py-2 text-xs font-medium hover:bg-rose-500/30"
          >
            Reload Application
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
