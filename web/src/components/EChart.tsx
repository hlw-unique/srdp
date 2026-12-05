import { useEffect, useRef } from "react";
import * as echarts from "echarts";

export function EChart({
  option,
  height = 320,
}: {
  option: echarts.EChartsOption;
  height?: number;
}) {
  const container = useRef<HTMLDivElement>(null);
  const chart = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    if (!container.current) return;
    chart.current = echarts.init(container.current, undefined, { renderer: "canvas" });
    const observer = new ResizeObserver(() => chart.current?.resize());
    observer.observe(container.current);
    return () => {
      observer.disconnect();
      chart.current?.dispose();
      chart.current = null;
    };
  }, []);

  useEffect(() => {
    chart.current?.setOption(option, true);
  }, [option]);

  return <div ref={container} style={{ width: "100%", height }} />;
}

export const palette = [
  "#0f766e",
  "#b45309",
  "#1d4ed8",
  "#be123c",
  "#7c3aed",
  "#0e7490",
  "#4d7c0f",
];

export const axisStyle = {
  axisLine: { lineStyle: { color: "#94a3b8" } },
  axisLabel: { color: "#475569", fontSize: 11 },
  splitLine: { lineStyle: { color: "#e2e8f0" } },
};
