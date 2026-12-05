import type { AnalyzeResponse, SceneBundle, SweepResponse } from "./types";

const BASE = "";

async function post<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(BASE + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body ?? {}),
  });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(`${response.status}: ${text.slice(0, 400)}`);
  }
  return (await response.json()) as T;
}

export async function fetchSchema(): Promise<SceneBundle> {
  const response = await fetch(BASE + "/api/schema");
  if (!response.ok) throw new Error("无法读取参数 schema");
  return (await response.json()) as SceneBundle;
}

export function analyze(config: Record<string, unknown>) {
  return post<AnalyzeResponse>("/api/analyze", config);
}

export function runSweep(
  config: Record<string, unknown>,
  options: { n_trials: number; snr_grid_db: number[]; detectors: string[] },
) {
  return post<SweepResponse>("/api/sweep", { ...config, sweep: options });
}
