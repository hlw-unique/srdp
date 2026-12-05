# 04 · 接口与命令

## 1. Python 调用

```python
from srdp_mag.core.config import load_config
from srdp_mag.sim.scene import Scene
from srdp_mag.denoise.pipeline import run_denoise
from srdp_mag.detect.obf import obf_detect

cfg  = load_config("configs/default.yaml")      # 或 SceneConfig()
sc   = Scene(cfg).run()                         # 一次完整仿真
den  = run_denoise(sc, cfg.denoise)             # 去噪
tau  = sc.trajectory.tau
bank = [tau * f for f in cfg.detection.obf.tau_bank]
res  = obf_detect(den.dt_clean_nt, sc.sample_rate_hz, bank,
                  pfa=1e-3, valid=sc.trajectory.segment == 1)
print(sc.truth["dt_target_peak_nt"], den.snr_eff_db, res["detections"])
```

`SceneResult` 的主要字段：

| 字段 | 形状 | 含义 |
|---|---|---|
| `t` / `pos_enu` / `vel_enu` | (N,) / (N,3) | 时间、ENU 位置、速度 |
| `euler_deg` | (N,3) | roll、pitch、yaw（度）|
| `b_earth_body` | (N,3) | 传感器处的环境场（含日变），体坐标系 |
| `b_measured_body` | (N,3) | 经传感器模型后的实际读数 |
| `dt` | dict[str, (N,)] | 各分量的标量异常（T）：`target / wave / aircraft_tl / sensor_noise / diurnal` |
| `dt_measured` / `dt_clean` | (N,) | |B| − F₀ |
| `vectors_body` | dict[str, (N,3)] | 各分量的体坐标向量 |
| `wave_reference` | (N,) | 航迹正下方海面波高（LMS 参考）|
| `truth` / `meta` | dict | 目标磁矩、模型模式、SNR、系数等元数据 |

## 2. HTTP 接口

启动：`python scripts/serve.py --port 8000`，浏览器打开 `http://127.0.0.1:8000`
（`web/dist` 存在时后端直接托管前端；开发时用 `cd web && npm run dev`，代理到 8000）。

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 存活检查 |
| GET | `/api/schema` | 配置 JSON Schema + 默认值 + 预设 |
| GET | `/api/config` | 默认配置 |
| POST | `/api/config/save` | `{path, config}` 保存 YAML |
| POST | `/api/analyze` | 传 `SceneConfig`（可直接平铺或放在 `scene` 键下），返回波形、检测、真值、去噪诊断 |
| POST | `/api/sweep` | `{...scene, sweep:{n_trials, snr_grid_db, detectors}}`，返回 Pd–SNR 曲线与虚警统计 |

`/api/analyze` 返回（节选）：

```json
{
  "sample_count": 1951, "sample_rate_hz": 10.0,
  "t": [...], "channels_nt": {"dt_measured": [...], "dt_denoised": [...], "dt_target": [...]},
  "score": {"t": [...], "value": [...], "threshold": 18.05},
  "detections": [{"time_s": 158.4, "score": 27.6, "tau_s": 3.3}],
  "denoise": {"stages": [...], "snr_raw_db": -78.4, "snr_eff_db": -4.6, "residual_rms_nt": 0.26},
  "trajectory": {"east_m": [...], "target_east_m": 0.0, "cpa_time_s": 157.5, "tau_s": 3.3},
  "truth": {"dt_target_peak_nt": 0.51, "target_moment_am2": 2.4e5, ...}
}
```

长序列在响应里**只做显示降采样**（≤ 900 点），计算全部用全分辨率。

### 2.1 检测器注册表与 `ml_tf`

所有检测器现在走同一个注册表（`detect/registry.py`）：

```python
from srdp_mag.detect.registry import DetectorInput, run_detector
res = run_detector("ml_tf", DetectorInput(
    signal=den.dt_clean_nt, fs=sc.sample_rate_hz, tau_s=sc.trajectory.tau,
    valid=sc.trajectory.segment == 1, detection=cfg.detection,
))
```

- `available_detectors()` 返回 `obf / vector_obf / energy / ml / ml_tf`。
- `ml_tf` 的模型与预处理见 `docs/05_ML_TF.md`；checkpoint 缺失时 `/api/analyze` 返回 400 和明确错误。
- `method=ml_tf` 时响应额外包含 `tf_image`（≤64×64 的时频图、频率/时间轴、窗口得分），
  前端“ML 时频”页直接画热力图。
- `/api/sweep` 的 `detectors` 可传 `["ml_tf","obf","energy"]`，模型在进程内缓存。

## 3. 命令行

```powershell
$PY = "C:\Users\kk\dl\.venv\Scripts\python.exe"

& $PY -m pytest                                    # 测试
& $PY scripts\gen_dataset.py --out artifacts       # 生成数据 + 图
& $PY scripts\run_detect.py                        # 检测并打印 JSON
& $PY scripts\run_sweep.py --trials 20             # Pd–SNR 曲线
& $PY scripts\train_ml.py --scenes 40 --epochs 30  # 训练 1D CNN
& $PY scripts\train_ml_tf.py build-dataset --scenes 120   # 时频图数据集
& $PY scripts\train_ml_tf.py train --device cuda --epochs 40
& $PY scripts\train_ml_tf.py eval --device cuda
& $PY scripts\serve.py                             # 起 Web 服务
```

前端：`cd web; npm install; npm run build`（产物 `web/dist` 由后端托管）。

## 4. 配置

`configs/*.yaml` 即 `SceneConfig` 的序列化。加参数只需改 `core/config.py` 的 pydantic 模型，
前端参数面板会**自动出现**（schema 驱动），无需改前端。

校验规则（会直接报错，不会静默取默认）：

- `denoise.order` 必须是 `["diurnal","tl","wave"]` 的排列
- `trajectory.calibration.enabled=false` 且 `denoise.tl_fit_source="calibration"` → 报错
- `aircraft.permanent_nt` 必须 3 个；`induced`、`eddy` 必须 3×3
- 数值区间由 `Field(ge=..., le=...)` 强制

## 5. 扩展一个新模型

1. 在 `sources/` 新建类，继承 `FieldSource`，声明 `frame` 与 `name`，实现 `field(ctx) -> (N,3)`
2. 在 `core/config.py` 加对应的配置子模型，挂到 `SceneConfig`
3. 在 `sim/scene.py` 里注册（一行）
4. 加单测（量级、对称性、退化情形）

**不需要**改前端、不需要改数据集格式 —— 新通道会自动进入 `dt` 字典与导出表。
