import { useCallback, useEffect, useMemo, useState } from "react";
import { analyze, fetchSchema, runSweep } from "./api";
import type { AnalyzeResponse, JsonSchema, SceneBundle, SweepResponse } from "./types";
import { SchemaForm } from "./components/SchemaForm";
import { EChart, axisStyle, palette } from "./components/EChart";

type Tab = "signal" | "track" | "detect" | "mltf" | "sweep";

const TABS: { id: Tab; label: string }[] = [
  { id: "signal", label: "信号与噪声" },
  { id: "track", label: "航线" },
  { id: "detect", label: "检测" },
  { id: "mltf", label: "ML 时频" },
  { id: "sweep", label: "性能对比" },
];

const fmt = (value: number | null | undefined, digits = 2) =>
  value === null || value === undefined || Number.isNaN(value) ? "—" : value.toFixed(digits);

export default function App() {
  const [bundle, setBundle] = useState<SceneBundle | null>(null);
  const [config, setConfig] = useState<Record<string, unknown> | null>(null);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [sweep, setSweep] = useState<SweepResponse | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("signal");
  const [playhead, setPlayhead] = useState(0);
  const [showRaw, setShowRaw] = useState(false);

  useEffect(() => {
    fetchSchema()
      .then((data) => {
        setBundle(data);
        setConfig(data.defaults);
      })
      .catch((err) => setError(String(err)));
  }, []);

  const runAnalyze = useCallback(
    async (next?: Record<string, unknown>) => {
      const payload = next ?? config;
      if (!payload) return;
      setBusy("仿真中…");
      setError(null);
      try {
        const data = await analyze(payload);
        setResult(data);
        setPlayhead(Math.round(data.trajectory.cpa_time_s * data.sample_rate_hz));
      } catch (err) {
        setError(String(err));
      } finally {
        setBusy(null);
      }
    },
    [config],
  );

  useEffect(() => {
    if (config && !result && !busy) void runAnalyze(config);
  }, [config, result, busy, runAnalyze]);

  const signalOption = useMemo(() => {
    if (!result) return {};
    const t = result.t;
    const ch = result.channels_nt;
    const series: any[] = [
      { name: "去噪后 ΔT", type: "line", showSymbol: false, data: ch.dt_denoised, lineStyle: { width: 1.4 }, color: palette[0] },
      { name: "真值 ΔT", type: "line", showSymbol: false, data: ch.dt_target, lineStyle: { width: 1.2 }, color: palette[1] },
    ];
    if (showRaw) {
      series.unshift({
        name: "原始测量 ΔT",
        type: "line",
        showSymbol: false,
        data: ch.dt_measured,
        lineStyle: { width: 0.8, opacity: 0.55 },
        color: "#94a3b8",
      });
    }
    return {
      grid: { left: 58, right: 18, top: 40, bottom: 46 },
      legend: { top: 6, textStyle: { fontSize: 11 } },
      tooltip: { trigger: "axis" },
      xAxis: { type: "category", data: t.map((x) => x.toFixed(1)), name: "时间 (s)", nameLocation: "middle", nameGap: 28, ...axisStyle },
      yAxis: { type: "value", name: "ΔT (nT)", ...axisStyle },
      dataZoom: [{ type: "inside" }],
      series,
    } as any;
  }, [result, showRaw]);

  const noiseOption = useMemo(() => {
    if (!result) return {};
    const ch = result.channels_nt;
    const t = result.t;
    const series = [
      ["载机 TL", ch.dt_tl, palette[2]],
      ["海浪", ch.dt_wave, palette[3]],
      ["日变", ch.dt_diurnal, palette[4]],
      ["传感器", ch.dt_sensor, palette[5]],
    ].map(([name, data, color]) => ({
      name,
      type: "line",
      showSymbol: false,
      lineStyle: { width: 1 },
      data: data as number[],
      color: color as string,
    }));
    return {
      grid: { left: 58, right: 18, top: 34, bottom: 40 },
      legend: { top: 2, textStyle: { fontSize: 11 } },
      tooltip: { trigger: "axis" },
      xAxis: { type: "category", data: t.map((x) => x.toFixed(1)), ...axisStyle },
      yAxis: { type: "value", name: "nT", ...axisStyle },
      series,
    } as any;
  }, [result]);

  const trackOption = useMemo(() => {
    if (!result) return {};
    const tr = result.trajectory;
    const calib: number[][] = [];
    const measure: number[][] = [];
    tr.t.forEach((_, i) => {
      const point = [tr.east_m[i], tr.north_m[i]];
      if (tr.segment[i] === 0) calib.push(point);
      else measure.push(point);
    });
    const index = Math.min(playhead, tr.t.length - 1);
    return {
      grid: { left: 66, right: 22, top: 34, bottom: 46 },
      legend: { top: 2, textStyle: { fontSize: 11 } },
      tooltip: { trigger: "item" },
      xAxis: { type: "value", name: "东 (m)", ...axisStyle },
      yAxis: { type: "value", name: "北 (m)", ...axisStyle },
      series: [
        { name: "标定段", type: "line", showSymbol: false, data: calib, lineStyle: { color: palette[3], width: 1.2 } },
        { name: "测量段", type: "line", showSymbol: false, data: measure, lineStyle: { color: palette[2], width: 1.4 } },
        {
          name: "目标",
          type: "scatter",
          symbolSize: 14,
          itemStyle: { color: "#be123c" },
          data: [[tr.target_east_m, tr.target_north_m]],
        },
        {
          name: "载机",
          type: "scatter",
          symbolSize: 12,
          itemStyle: { color: palette[0] },
          data: [[tr.east_m[index], tr.north_m[index]]],
        },
        {
          name: "检测",
          type: "scatter",
          symbolSize: 11,
          itemStyle: { color: palette[1] },
          data: (result.detections ?? []).map((d) => {
            const k = Math.min(Math.round(d.time_s * result.sample_rate_hz), tr.east_m.length - 1);
            return [tr.east_m[k], tr.north_m[k]];
          }),
        },
      ],
    } as any;
  }, [result, playhead]);

  const detectOption = useMemo(() => {
    if (!result) return {};
    const { t, value, threshold } = result.score;
    const isML = result.detector === "ml_tf" || result.detector === "ml";
    return {
      grid: { left: 62, right: 22, top: 34, bottom: 44 },
      legend: { top: 2, textStyle: { fontSize: 11 } },
      tooltip: { trigger: "axis" },
      xAxis: { type: "category", data: t.map((x) => x.toFixed(1)), name: "时间 (s)", nameLocation: "middle", nameGap: 26, ...axisStyle },
      yAxis: { type: "value", name: isML ? "概率" : "λ", ...axisStyle },
      series: [
        { name: isML ? "ML 概率" : "OBF 统计量", type: "line", showSymbol: false, data: value, lineStyle: { width: 1.2 }, color: palette[0] },
        {
          name: "门限",
          type: "line",
          showSymbol: false,
          data: value.map(() => threshold),
          lineStyle: { type: "dashed", width: 1.2 },
          color: palette[1],
        },
        {
          name: "检测点",
          type: "scatter",
          symbolSize: 12,
          color: palette[3],
          data: (result.detections ?? []).map((d) => {
            const k = Math.min(Math.round(d.time_s / Math.max(result.t[1] - result.t[0], 1e-9)), value.length - 1);
            return [k, value[k]];
          }),
        },
      ],
    } as any;
  }, [result]);

  const sweepOption = useMemo(() => {
    if (!sweep) return {};
    return {
      grid: { left: 62, right: 22, top: 40, bottom: 46 },
      legend: { top: 4, textStyle: { fontSize: 11 } },
      tooltip: { trigger: "axis" },
      xAxis: { type: "value", name: "SNR_eff (dB)", ...axisStyle },
      yAxis: { type: "value", name: "Pd", min: 0, max: 1, ...axisStyle },
      series: Object.entries(sweep.curves).map(([key, curve], index) => ({
        name: key,
        type: "line",
        showSymbol: true,
        symbolSize: 5,
        data: curve.snr_db.map((snr, i) => [snr, curve.pd[i]]),
        color: palette[index % palette.length],
      })),
    } as any;
  }, [sweep]);

  const tfOption = useMemo(() => {
    const tf = result?.tf_image;
    if (!tf || !tf.values?.length) return {};
    const data: number[][] = [];
    tf.values.forEach((row, y) => row.forEach((value, x) => data.push([x, y, value])));
    let lo = Infinity;
    let hi = -Infinity;
    data.forEach(([, , value]) => {
      lo = Math.min(lo, value);
      hi = Math.max(hi, value);
    });
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi <= lo) {
      lo = 0;
      hi = 1;
    }
    return {
      grid: { left: 70, right: 24, top: 40, bottom: 78 },
      tooltip: { position: "top" },
      xAxis: {
        type: "category",
        data: tf.time_s.map((x) => x.toFixed(1)),
        name: "时间 (s)",
        nameLocation: "middle",
        nameGap: 28,
        ...axisStyle,
      },
      yAxis: {
        type: "category",
        data: tf.freq_hz.map((x) => x.toFixed(2)),
        name: "频率 (Hz)",
        ...axisStyle,
      },
      visualMap: {
        min: lo,
        max: hi,
        calculable: true,
        orient: "horizontal",
        left: "center",
        bottom: 4,
        inRange: { color: ["#0b1220", "#1d4ed8", "#f59e0b", "#fde68a"] },
        textStyle: { fontSize: 10 },
      },
      series: [
        {
          name: "log 功率",
          type: "heatmap",
          data,
          emphasis: { itemStyle: { borderColor: "#f8fafc", borderWidth: 1 } },
        },
      ],
    } as any;
  }, [result]);

  const runSweepNow = async () => {
    if (!config) return;
    setBusy("扫描中…（首次约 1-2 分钟）");
    try {
      const data = await runSweep(config, {
        n_trials: 12,
        snr_grid_db: [-20, -15, -12, -10, -6, -3, 0],
        detectors: ["obf", "energy"],
      });
      setSweep(data);
      setTab("sweep");
    } catch (err) {
      setError(String(err));
    } finally {
      setBusy(null);
    }
  };

  const truth = result?.truth ?? {};
  const telemetry = result
    ? {
        t: result.trajectory.t[Math.min(playhead, result.trajectory.t.length - 1)],
        lon: result.trajectory.lon_deg[Math.min(playhead, result.trajectory.t.length - 1)],
        lat: result.trajectory.lat_deg[Math.min(playhead, result.trajectory.t.length - 1)],
        roll: result.trajectory.roll_deg[Math.min(playhead, result.trajectory.t.length - 1)],
        pitch: result.trajectory.pitch_deg[Math.min(playhead, result.trajectory.t.length - 1)],
        yaw: result.trajectory.yaw_deg[Math.min(playhead, result.trajectory.t.length - 1)],
      }
    : null;

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="logo">◎</span>
          <div>
            <h1>机载磁异常仿真与检测</h1>
            <p>海洋移动平台 · 仿真 → 去噪 → 检测 → 评估</p>
          </div>
        </div>
        <div className="topbar-actions">
          <span className={`status ${busy ? "busy" : ""}`}>{busy ?? "就绪"}</span>
          <button className="primary" onClick={() => void runAnalyze()} disabled={Boolean(busy)}>
            运行仿真
          </button>
        </div>
      </header>

      <div className="layout">
        <aside className="sidebar">
          <div className="preset">
            <label>场景预设</label>
            <select
              onChange={(e) => {
                const preset = bundle?.presets?.[e.target.value];
                if (!bundle) return;
                const merged = merge(bundle.defaults, preset ?? {});
                setConfig(merged);
                void runAnalyze(merged);
              }}
            >
              {Object.keys(bundle?.presets ?? { default: {} }).map((key) => (
                <option key={key} value={key}>{key}</option>
              ))}
            </select>
          </div>
          {bundle && config ? (
            <SchemaForm schema={bundle.schema as JsonSchema} value={config} onChange={setConfig} />
          ) : null}
        </aside>

        <main className="main">
          {error ? <div className="error">{error}</div> : null}

          <div className="cards">
            <Card label="目标峰值 ΔT" value={`${fmt(truth.dt_target_peak_nt, 3)} nT`} />
            <Card label="磁矩" value={`${fmt((truth.target_moment_am2 ?? 0) / 1e5, 2)} ×10⁵ A·m²`} />
            <Card label="原始 SNR" value={`${fmt(result?.denoise.snr_raw_db, 1)} dB`} />
            <Card label="去噪后 SNR" value={`${fmt(result?.denoise.snr_eff_db, 1)} dB`} highlight />
            <Card label="TL 残差" value={`${fmt(result?.denoise.residual_rms_nt, 3)} nT`} />
            <Card label="检测数" value={String(result?.detections.length ?? "—")} />
          </div>

          <nav className="tabs">
            {TABS.map((item) => (
              <button
                key={item.id}
                className={tab === item.id ? "active" : ""}
                onClick={() => setTab(item.id)}
              >
                {item.label}
              </button>
            ))}
          </nav>

          {tab === "signal" ? (
            <section className="panel">
              <div className="panel-head">
                <h2>ΔT 时序</h2>
                <label className="toggle">
                  <input type="checkbox" checked={showRaw} onChange={(e) => setShowRaw(e.target.checked)} />
                  叠加原始测量
                </label>
              </div>
              <EChart option={signalOption} height={330} />
              <h2>噪声分量</h2>
              <EChart option={noiseOption} height={240} />
            </section>
          ) : null}

          {tab === "track" ? (
            <section className="panel">
              <div className="panel-head">
                <h2>航线（东-北平面）</h2>
                <span className="mono">
                  {telemetry
                    ? `t=${fmt(telemetry.t, 1)}s  经纬 ${fmt(telemetry.lon, 4)}, ${fmt(telemetry.lat, 4)}  roll ${fmt(telemetry.roll, 1)}°  pitch ${fmt(telemetry.pitch, 1)}°  yaw ${fmt(telemetry.yaw, 1)}°`
                    : ""}
                </span>
              </div>
              <EChart option={trackOption} height={430} />
              <input
                className="playhead"
                type="range"
                min={0}
                max={Math.max((result?.trajectory.t.length ?? 1) - 1, 0)}
                value={playhead}
                onChange={(e) => setPlayhead(Number(e.target.value))}
              />
            </section>
          ) : null}

          {tab === "detect" ? (
            <section className="panel">
              <h2>{result?.detector === "ml_tf" ? "ML 概率与门限" : "OBF 统计量与门限"}</h2>
              <EChart option={detectOption} height={380} />
              <table className="table">
                <thead>
                  <tr>
                    <th>时间 (s)</th>
                    <th>{result?.detector === "ml_tf" ? "概率" : "统计量 λ"}</th>
                    <th>门限</th>
                    <th>τ (s)</th>
                  </tr>
                </thead>
                <tbody>
                  {(result?.detections ?? []).map((d, i) => (
                    <tr key={i}>
                      <td>{fmt(d.time_s, 2)}</td>
                      <td>{fmt(d.score, result?.detector === "ml_tf" ? 3 : 1)}</td>
                      <td>{fmt(d.threshold, result?.detector === "ml_tf" ? 3 : 1)}</td>
                      <td>{fmt(d.tau_s, 2)}</td>
                    </tr>
                  ))}
                  {(result?.detections ?? []).length === 0 ? (
                    <tr><td colSpan={4}>无检测</td></tr>
                  ) : null}
                </tbody>
              </table>
            </section>
          ) : null}

          {tab === "mltf" ? (
            <section className="panel">
              <div className="panel-head">
                <h2>同步压缩时频图（score 最高的窗口）</h2>
                <span className="mono">{result?.tf_image ? `窗口得分 ${fmt(result.tf_image.score, 3)}` : ""}</span>
              </div>
              {result?.tf_image ? (
                <EChart option={tfOption} height={430} />
              ) : (
                <p className="hint">
                  把检测方法设为 <code>ml_tf</code> 并运行仿真后，这里会显示去噪残差经 SSQ-STFT
                  得到的时频图。模型权重路径见检测配置中的 <code>ml_tf.model_path</code>。
                </p>
              )}
            </section>
          ) : null}


          {tab === "sweep" ? (
            <section className="panel">
              <div className="panel-head">
                <h2>检测率 vs 有效 SNR</h2>
                <button onClick={() => void runSweepNow()} disabled={Boolean(busy)}>运行扫描</button>
              </div>
              <EChart option={sweepOption} height={400} />
              {sweep ? (
                <table className="table">
                  <thead>
                    <tr><th>方法</th><th>平均虚警数/航次</th><th>至少一次虚警的比例</th></tr>
                  </thead>
                  <tbody>
                    {Object.entries(sweep.null_false_alarm).map(([key, value]) => (
                      <tr key={key}>
                        <td>{key}</td>
                        <td>{fmt(value.mean_false_alarms, 2)}</td>
                        <td>{fmt(value.alarm_rate, 2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : null}
            </section>
          ) : null}

          <footer className="foot">
            内部 SI 单位 · ENU/NED/FRD 坐标系 · 模型版本 {String(result?.meta?.model_version ?? "v1.0")}
          </footer>
        </main>
      </div>
    </div>
  );
}

function Card({ label, value, highlight }: { label: string; value: string; highlight?: boolean }) {
  return (
    <div className={`card ${highlight ? "highlight" : ""}`}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function merge(base: Record<string, unknown>, patch: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = { ...base };
  for (const [key, value] of Object.entries(patch)) {
    const current = out[key];
    if (value && typeof value === "object" && !Array.isArray(value) && current && typeof current === "object") {
      out[key] = merge(current as Record<string, unknown>, value as Record<string, unknown>);
    } else {
      out[key] = value;
    }
  }
  return out;
}
