# 05 · 时频图 + 注意力 ResNet 磁异常检测插件

> 状态：v1 实现完成，训练在另一台带独显（RTX 4060 级）的机器上进行。
> 本机的角色是**场景生成、时频图缓存、推理验证和 Web 联调**，不承担正式训练。

---

## 1. 它是什么

在原有 `obf / vector_obf / energy / ml` 之外新增一个检测器：

```
去噪残差 → 带通 → 滑窗 → SSQ-STFT 时频图 → ResNet18 + CBAM → 概率
```

- **输入**：`run_denoise` 之后的标量 ΔT 残差。数据构造与 `eval/sweep.py` 完全一致：
  `signal = residual + sqrt(10^(SNR_eff/10) * Pn / Ps) * target`。
- **标签**：Hot_value 用目标能量分布 `p(t)=s(t)²/Σs(t)²`，峰值在 CPA、积分为 1；
  窗口标签 `y=Σ_{window}p(t)`，是 [0,1] 的软标签，不是硬 0/1。
- **模型**：torchvision `resnet18`，单通道输入，每个残差块后接 CBAM；
  双头输出：目标质量分类 + CPA 偏移回归（单位 τ）。
- **评估**：记录级 Pd–SNR_eff、虚警数/航次、定位误差，与 OBF/能量基线同图对比。

代码位置：

```
src/srdp_mag/detect/registry.py       检测器注册表（懒加载）
src/srdp_mag/detect/ml_tf/tf.py       STFT + 自实现同步压缩、带通、归一化
src/srdp_mag/detect/ml_tf/labels.py   Hot_value
src/srdp_mag/detect/ml_tf/dataset.py  场景→窗口→时频图缓存
src/srdp_mag/detect/ml_tf/model.py    ResNet18 + CBAM
src/srdp_mag/detect/ml_tf/train.py    训练 + 窗口级指标
src/srdp_mag/detect/ml_tf/infer.py    滑窗推理（OBF 同构输出）
src/srdp_mag/detect/ml_tf/evaluate.py 记录级评估
scripts/train_ml_tf.py                build-dataset / train / eval
```

---

## 2. 迁移到 GPU 机器

### 2.1 需要拷贝什么

最少拷贝：

```
整个仓库（含 src/ scripts/ configs/ pyproject.toml requirements-ml-tf.txt）
artifacts/ml_tf/dataset/       如果本机已经生成；否则在 GPU 机器上生成
```

数据集文件夹是自包含的：

```
images.npy       float16 (N, H, W)
labels.npz       y / offset / snr_db / scene_id / split / centre / t_cpa / tau_s
manifest.json    预处理参数、场景 specs、train 统计、标签定义
split.json       train / val / test / null 的场景 id
```

`manifest.json` 里的 `scene_specs` 足以重建每条航次，因此 GPU 机器**不需要**本机的
随机数状态，也不需要重新跑一遍训练集场景。

### 2.2 固定环境（uv）

Windows PowerShell：

```powershell
cd <repo>
powershell -ExecutionPolicy Bypass -File scripts\setup_ml_tf.ps1
```

Linux / Git Bash：

```bash
bash scripts/setup_ml_tf.sh
```

脚本做三件事，并且**先装 CUDA 版 torch，再装项目**，避免 `uv pip install -e` 把
torch 换成 CPU 版：

```powershell
$env:UV_CACHE_DIR = "<repo>\.uvcache"
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe `
    "torch==2.14.0" "torchvision==0.29.0" `
    --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv\Scripts\python.exe -e ".[mltf]"
```

版本固定在 `requirements-ml-tf.txt`。4060 用 `cu124` 即可；如果驱动只支持 CUDA 12.1，
把 index 换成 `cu121`。装完先验证：

```powershell
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 2.3 数据生成放在哪都可以

数据生成只依赖 numpy/scipy/pandas，CPU 即可。两种方式等价：

```powershell
# 本机生成后把 artifacts/ml_tf/dataset 整个拷过去（推荐，省 GPU 机时间）
python scripts\train_ml_tf.py build-dataset --config configs\default.yaml `
    --out artifacts\ml_tf\dataset --scenes 300

# 或者在 GPU 机器上生成
uv run python scripts/train_ml_tf.py build-dataset --scenes 300
```

首版建议 `--scenes 100~120` 跑通流程，再扩到 300~500。默认 `120` 场景约产生
1.7 万张 128×128 图（约 550 MB, float16）。

---

## 3. 命令

### 3.1 构建数据集

```powershell
uv run python scripts\train_ml_tf.py build-dataset `
    --config configs\default.yaml `
    --out artifacts\ml_tf\dataset `
    --scenes 120 --null-scenes 24 `
    --window 512 --nfft 256 --hop 8 --image-size 128 `
    --tf-method sst --norm record_sigma `
    --snr "-20,-15,-12,-10,-6,-3,0"
```

- `--tf-method stft` 用于消融对照。
- `--norm window_std` 会抹掉绝对幅度信息，不建议作为主方案。
- `split` 在切窗之前按 **scene** 划分，训练/验证/测试不会共享同一条航次。

### 3.2 训练

```powershell
uv run python scripts\train_ml_tf.py train `
    --dataset artifacts\ml_tf\dataset `
    --out artifacts\ml_tf\resnet18_cbam.pt `
    --device cuda --epochs 40 --batch 64 --amp
```

- 显存不足：`--batch 32`。
- 监控指标是 **val AUC**，不是 accuracy（软标签下 accuracy 只作参考）。
- 早停默认 patience=8；最佳 checkpoint 自动保存。
- 消融：`--arch resnet18` 关闭 CBAM；数据集用 `--tf-method stft` 关闭 SST。

### 3.3 评估

```powershell
uv run python scripts\train_ml_tf.py eval `
    --model artifacts\ml_tf\resnet18_cbam.pt `
    --dataset artifacts\ml_tf\dataset `
    --device cuda `
    --detectors ml_tf,obf,energy
```

输出：

```
artifacts/ml_tf/eval.json
artifacts/ml_tf/pd_vs_snr_ml_tf.png
```

包含：

- 测试场景的 Pd–SNR_eff（记录级，命中 = 检测点落在 `t_cpa ± 2τ`）；
- 无目标场景的虚警数/航次；
- 定位误差 MAE；
- 窗口级 AUC/accuracy（辅助指标，不作为主要结论）；
- 空场景标定出的 `calibrated_threshold`（null 分位数）。

若要把标定门限写回 checkpoint，让 Web/API 使用，加 `--write-threshold`：

```powershell
uv run python scripts\train_ml_tf.py eval ... --write-threshold
```

然后在配置里设 `detection.ml_tf.threshold_mode: null_calibrated`。

---

## 4. 接入 Web / API

`core/config.py` 已加入：

```yaml
detection:
  method: ml_tf
  ml_tf:
    model_path: artifacts/ml_tf/resnet18_cbam.pt
    window: 512
    nfft: 256
    hop: 8
    fmin_hz: 0.02
    fmax_hz: 1.0
    image_size: 128
    tf_method: sst
    norm: record_sigma
    bandpass_enabled: true
    bandpass_hz: [0.02, 0.6]
    step_fraction: 0.25
    threshold: 0.5
    threshold_mode: fixed
    min_separation_s: 5.0
    batch: 64
    device: auto
```

- 参数面板由 pydantic schema 自动生成，不需要改 `SchemaForm`。
- `/api/analyze` 在 `method=ml_tf` 时返回 `tf_image`（≤64×64 的降采样热力图）。
- 前端“ML 时频”标签页显示 score 最高窗口的时频图。
- `/api/sweep` 的 `detectors` 可直接传 `["ml_tf","obf","energy"]`。
- 模型在进程内按 `(path, mtime, device)` 缓存，sweep 不会每个 trial 重新加载。

**注意**：checkpoint 里的预处理参数是权威值；`ml_tf.*` 中的 `window/nfft/hop/band/
image_size` 主要用于数据集构建和没有 checkpoint 时的回退。改预处理必须重新训练。

---

## 5. 评估口径与必须写进报告的坑

1. **Pd 只与 SNR_eff 关联**。每个点同时给出 τ 与窗长；文献里的 −3 dB/77.4% 不能直接
   对标，因为 SNR 定义和窗长不同。
2. 本项目现有基准在 `SNR_eff=−12 dB` 时 OBF Pd≈0.90，`−3 dB` 已接近 1.0。
   ML 的定位不是“高 SNR 打败 OBF”，而是：
   - 提供一条独立的数据驱动证据；
   - 在有色残差、矢量输入、端到端场景中有潜力；
   - 用注意力显式定位时频图中的微弱能量脊线。
3. **必须做消融**：`STFT vs SST`、`ResNet18 vs ResNet18+CBAM`。Anderson 脉冲是宽带
   瞬态，SST 的收益不是先验必然，必须用数据说话。
4. **不要只看窗口 accuracy**。窗口来自同一航次且正负样本按设计平衡，accuracy 会高估
   实际检测能力；结论用记录级 Pd 与虚警。
5. **归一化方式影响结论**：`record_sigma` 保留绝对 SNR；`window_std` 只看形状。
   主方案用前者，后者只做消融。

---

## 6. 常见问题

| 现象 | 处理 |
|---|---|
| `torchvision is required` | GPU 机器没装 `.[mltf]`，或装成了 CPU 版 |
| `torch.cuda.is_available()` 为 False | 用 CUDA index 重装 torch/torchvision；检查驱动 |
| CUDA out of memory | `--batch 32` 或 `--image-size 96`（需重新生成数据集） |
| `checkpoint not found` | 先把 `resnet18_cbam.pt` 拷到配置的 `model_path` |
| 推理结果全 0/全 1 | 检查 checkpoint 的 `image_mean/image_std` 与数据集 manifest 是否同源；检查 `threshold` |
| 数据集太大 | 降 `--scenes`、`--image-size`，或把 `cache_dtype` 改成 float16（默认） |
| Windows DataLoader 卡住 | `--workers 0`（默认） |
