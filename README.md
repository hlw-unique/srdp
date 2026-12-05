# SRDP · 海洋移动平台机载磁异常模拟与检测

水下铁磁目标（~20×10×10 m）在海底产生的微弱磁异常，被载机三分量磁力仪在 150 m 高度观测；
本项目做**全流程仿真 → 多源去噪 → 磁异常检测 → 性能评估**，并提供浏览器端可视化分析工具。

- 需求基线：`docs/00_ALIGNMENT.md`（先读这个）
- 物理约定与公式出处：`docs/01_PHYSICS.md`
- 实验与指标定义：`docs/02_EXPERIMENTS.md`
- 后续升级路线：`docs/03_ROADMAP.md`
- 时频图 + 注意力 ResNet 插件（数据/训练/迁移）：`docs/05_ML_TF.md`

## 环境

Python 3.12 环境已在 `C:\Users\kk\dl\.venv`（不要新建虚拟环境）。本项目以可编辑模式装入该环境：

```powershell
$env:UV_CACHE_DIR = "C:\Users\kk\srdp\.uvcache"   # 沙箱不允许写 %LOCALAPPDATA%\uv\cache
uv pip install -e "C:\Users\kk\srdp" --python "C:\Users\kk\dl\.venv\Scripts\python.exe"
```

前端（Node 22，使用 npm）：

```powershell
cd web
npm install
npm run build      # 产物 web/dist，由后端直接托管
```

## 常用命令

```powershell
# 跑测试
& "C:\Users\kk\dl\.venv\Scripts\python.exe" -m pytest

# 生成一份仿真数据（CSV/Parquet + 图）
& "C:\Users\kk\dl\.venv\Scripts\python.exe" scripts\gen_dataset.py --config configs\default.yaml --out artifacts

# 去噪 + 检测，打印指标
& "C:\Users\kk\dl\.venv\Scripts\python.exe" scripts\run_detect.py --config configs\default.yaml

# SNR 扫描，出 Pd–SNR 曲线
& "C:\Users\kk\dl\.venv\Scripts\python.exe" scripts\run_sweep.py --config configs\default.yaml --out artifacts

# 训练 CNN
& "C:\Users\kk\dl\.venv\Scripts\python.exe" scripts\train_ml.py --config configs\default.yaml --epochs 20

# 时频图数据集（CPU 可跑；GPU 机器也可直接跑）
& "C:\Users\kk\dl\.venv\Scripts\python.exe" scripts\train_ml_tf.py build-dataset `
  --config configs\default.yaml --out artifacts\ml_tf\dataset --scenes 120

# 训练时频图注意力 ResNet（正式训练在带独显的机器上）
& "C:\Users\kk\dl\.venv\Scripts\python.exe" scripts\train_ml_tf.py train `
  --dataset artifacts\ml_tf\dataset --out artifacts\ml_tf\resnet18_cbam.pt `
  --device cuda --epochs 40 --batch 64

# 记录级评估：Pd–SNR / 虚警 / 定位误差
& "C:\Users\kk\dl\.venv\Scripts\python.exe" scripts\train_ml_tf.py eval `
  --model artifacts\ml_tf\resnet18_cbam.pt --dataset artifacts\ml_tf\dataset --device cuda

# 启动 Web 工具（http://127.0.0.1:8000）
& "C:\Users\kk\dl\.venv\Scripts\python.exe" scripts\serve.py
```

## 目录

```
src/srdp_mag/core      单位、坐标系、配置 schema、随机流
src/srdp_mag/geo       地磁要素、航迹与姿态、日变
src/srdp_mag/sources   目标（偶极/椭球/阵列）、载机 TL、海浪、传感器噪声
src/srdp_mag/sensor    磁力仪模型（噪声/带宽/量化/失准）
src/srdp_mag/sim       场景合成、SNR 标定、数据集
src/srdp_mag/denoise   TL 岭回归、日变高斯拟合、LMS 海浪抑制
src/srdp_mag/detect    OBF（尺度库+CFAR）、矢量 OBF、能量基线、1D-CNN、ml_tf（时频图+CBAM ResNet）
src/srdp_mag/eval      指标与扫描
src/srdp_mag/api       FastAPI
web                    React + Vite + ECharts
```

## 默认场景的实测结果

| 项目 | 数值 |
|---|---|
| 目标 | 20×10×10 m，χ=300，Q=0.1，m ≈ 2.4×10⁵ A·m² |
| 几何 | H=150 m，h=60 m，cpa=200 m，v=80 m/s，τ≈3.3 s |
| 目标峰值 ΔT | 0.51 nT |
| TL 未补偿 → 补偿后 | 1 492 nT → **0.24 nT**（改进比 ≈ 6 200） |
| SNR_raw → SNR_eff | −78.4 dB → **−4.6 dB** |
| OBF 检测 | 命中，0 虚警 |

复现：`python scripts/run_detect.py` 与 `python scripts/run_sweep.py --trials 20`。

## 约定

- 内部一律 SI（T、m、s、rad），只在输出时转 nT/deg。
- 世界系 ENU，大地系 NED，载体系 FRD，姿态 ZYX 欧拉角，磁偏角东偏为正。
- 所有模型实现同一个 `FieldSource` 协议，换模型只改配置。
- 参数面板由 pydantic schema 自动生成，新增参数不用改前端。

