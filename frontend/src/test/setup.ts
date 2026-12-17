import "@testing-library/jest-dom";
import React from "react";
import { vi } from "vitest";

// Stub matchMedia for jsdom (GSAP ScrollTrigger & reduced-motion checks)
Object.defineProperty(window, "matchMedia", {
  writable: true,
  value: vi.fn().mockImplementation((query: string) => ({
    matches: query.includes("reduce"),
    media: query,
    onchange: null,
    addListener: vi.fn(),
    removeListener: vi.fn(),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
    dispatchEvent: vi.fn(),
  })),
});

vi.mock("plotly.js-dist-min", () => ({
  default: {},
}));

vi.mock("react-plotly.js/factory", () => ({
  default: () =>
    function MockPlot({ data }: { data: unknown[] }) {
      return React.createElement("div", {
        "data-testid": "plotly-chart",
        "data-traces": data.length,
      });
    },
}));
