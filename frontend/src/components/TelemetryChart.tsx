import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "plotly.js-dist-min";
import type { Data, Layout, Shape } from "plotly.js";

const Plot = createPlotlyComponent(Plotly);

interface TelemetryChartProps {
  title: string;
  traces: Data[];
  intervals?: Array<{ start: number; end: number; label?: string; color?: string }>;
  threshold?: number;
  xTitle?: string;
  yTitle?: string;
  height?: number;
}

export function TelemetryChart({
  title,
  traces,
  intervals = [],
  threshold,
  xTitle = "Timestep",
  yTitle = "Value",
  height = 380,
}: TelemetryChartProps) {
  const shapes: Partial<Shape>[] = intervals.map((iv) => ({
    type: "rect",
    xref: "x",
    yref: "paper",
    x0: iv.start,
    x1: iv.end,
    y0: 0,
    y1: 1,
    fillcolor: iv.color ?? "rgba(166, 77, 85, 0.22)",
    line: { width: 1, color: "rgba(166, 77, 85, 0.55)" },
  }));

  if (threshold !== undefined) {
    shapes.push({
      type: "line",
      xref: "paper",
      yref: "y",
      x0: 0,
      x1: 1,
      y0: threshold,
      y1: threshold,
      line: { color: "#b8864b", width: 1.5, dash: "dash" },
    });
  }

  const layout: Partial<Layout> = {
    title: { text: title, font: { color: "#d4d8e0", size: 13 } },
    paper_bgcolor: "rgba(5, 6, 8, 0)",
    plot_bgcolor: "rgba(5, 6, 8, 0.65)",
    font: { color: "#8b93a2", size: 11 },
    height,
    margin: { l: 55, r: 20, t: 44, b: 46 },
    xaxis: {
      title: { text: xTitle },
      gridcolor: "rgba(212, 216, 224, 0.06)",
      zerolinecolor: "rgba(212, 216, 224, 0.14)",
    },
    yaxis: {
      title: { text: yTitle },
      gridcolor: "rgba(212, 216, 224, 0.06)",
      zerolinecolor: "rgba(212, 216, 224, 0.14)",
    },
    legend: {
      orientation: "h",
      y: -0.2,
      font: { color: "#b4bac5", size: 11 },
    },
    shapes,
    hovermode: "x unified",
  };

  return (
    <div className="glass-obsidian spatial-card rounded-2xl p-3.5">
      <Plot
        data={traces}
        layout={layout}
        config={{
          responsive: true,
          displaylogo: false,
          modeBarButtonsToRemove: ["lasso2d", "select2d"],
        }}
        style={{ width: "100%" }}
        useResizeHandler
      />
    </div>
  );
}
