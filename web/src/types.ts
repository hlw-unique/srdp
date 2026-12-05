export type JsonSchema = {
  type?: string;
  title?: string;
  description?: string;
  default?: unknown;
  minimum?: number;
  maximum?: number;
  enum?: (string | number)[];
  properties?: Record<string, JsonSchema>;
  items?: JsonSchema;
  $ref?: string;
  unit?: string;
  physical_basis?: string;
};

export type SceneBundle = {
  schema: JsonSchema;
  defaults: Record<string, unknown>;
  presets: Record<string, Record<string, unknown>>;
};

export type AnalyzeResponse = {
  elapsed_s: number;
  sample_count: number;
  sample_rate_hz: number;
  t: number[];
  channels_nt: Record<string, number[]>;
  score: { t: number[]; value: number[]; threshold: number };
  detector?: string;
  tf_image?: {
    values: number[][];
    freq_hz: number[];
    time_s: number[];
    score: number;
  } | null;
  detections: { index: number; time_s: number; score: number; threshold: number; tau_s: number }[];
  truth: Record<string, any>;
  meta: Record<string, any>;
  denoise: {
    stages: Record<string, any>[];
    snr_raw_db: number | null;
    snr_eff_db: number | null;
    residual_rms_nt: number | null;
  };
  trajectory: {
    t: number[];
    east_m: number[];
    north_m: number[];
    alt_m: number[];
    lat_deg: number[];
    lon_deg: number[];
    roll_deg: number[];
    pitch_deg: number[];
    yaw_deg: number[];
    segment: number[];
    target_east_m: number;
    target_north_m: number;
    target_depth_m: number;
    cpa_time_s: number;
    tau_s: number;
  };
  config: Record<string, unknown>;
};

export type SweepResponse = {
  curves: Record<string, { snr_db: number[]; pd: number[]; mean_false_alarms: number[] }>;
  null_false_alarm: Record<string, { mean_false_alarms: number; alarm_rate: number; trials: number }>;
  sweep: Record<string, any>;
};
