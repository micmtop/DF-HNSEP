# DF-HNSEP

轻量化的 HN-SEP 谐波 / 噪声分离（Harmonic-Noise Separation）ONNX 模型，提供 **FP32** 与 **FP16** 两个版本。

相比原版 HN-SEP（59.05 MB），DF-HNSEP 将模型体积和参数量缩减 **75%**，FP16 版本更是缩减 **87%**（仅 7.51 MB）；在纯 CPU 上使用 FP32 版本可获得约 **3 倍推理加速**，同时保持与原版几乎一致的谐波与气声分离质量。

- **License**：Apache-2.0（详见 `LICENSE` 与 `NOTICE`）
- **运行环境**：ONNX Runtime（支持 Python / Rust / C++ 等，CPU 与 GPU 均可）
- **模型下载**：见 [Releases](https://github.com/micmtop/DF-HNSEP/releases/latest)

---

## 1. 与原版对比

| 指标 | 原版 HN-SEP | DF-HNSEP（FP32） | DF-HNSEP（FP16） |
|---|---:|---:|---:|
| 模型文件体积 | 59.05 MB | **14.81 MB**（-75%） | **7.51 MB**（-87%） |
| 参数量 | 14.74 M | **3.68 M**（-75%） | **3.68 M** |
| 计算量（GMACs / 秒音频） | 22.83 | **6.26**（-72.6%） | **6.26** |
| CPU 推理耗时（4 线程，约 3 秒音频） | 675 ms | **233 ms（约 2.9× 加速）** | 361 ms（约 1.9× 加速） |
| 分离质量（与原版输出的谐波 SI-SDR） | —（基准） | **34.0 dB**（115 段未见歌手样本均值） | 与 FP32 版差异 SNR **≈92 dB** |
| 合成多条件谐波还原 SNR（对纯净谐波） | 29.90 dB | **29.86 dB**（基本持平） | 与 FP32 一致 |
| 推荐场景 | 原版基准 | **纯 CPU 日常推理首选** | **最小分发体积 / GPU（CUDA、DML、CoreML）推理首选** |

> 说明：
> - FP32 与 FP16 结构完全相同，只是内部权重存储精度不同，**输入输出接口均为 FP32**。
> - FP16 版本在纯 CPU 上因 ONNX Runtime 需将 FP16 权重转回 FP32 计算，速度低于 FP32 版本；在 GPU / DML / CoreML 等支持半精度的后端上更合适。
> - 上述 `34.0 dB` 为在 115 段按歌手隔离的真实歌声样本上、轻量版谐波输出与原版谐波输出的 SI-SDR（越高越接近原版）；气声（Breathy）子集均值为 33.8 dB。上表 CPU 耗时在干净 CPU 环境下以相同条件测得，不同机器绝对耗时会有差异。

![模型体积、参数量、CPU 速度与分离质量对比](assets/comparison_overview.png)

### 频谱试听对比

下图在一段真实人声（含气声唱法）上对比了输入、原版 HN-SEP 与 DF-HNSEP（FP32）分离出的谐波分量和噪声/气声分量（右上角为两者谐波的差异频谱，色标范围与原版完全相同）：

![原版与 DF-HNSEP 分离频谱对比](assets/spectrogram_comparison.png)

---

## 2. 下载

前往 [Releases](https://github.com/micmtop/DF-HNSEP/releases/latest) 下载对应模型文件：

- `df_hnsep_fp32.onnx`（14.81 MB）：默认推荐，CPU 上速度最快、质量与原版几乎一致。
- `df_hnsep_fp16.onnx`（7.51 MB）：体积极小，质量与 FP32 版几乎一致，适合分发包内置或 GPU 推理。
- `SHA256SUMS.txt`：文件完整性校验值。

---

## 3. 快速上手

### 方式一：使用附带的 Python 参考脚本（无需 PyTorch）

依赖只有 `numpy`、`onnxruntime`（读写音频示例另需 `soundfile`）：

```bash
pip install numpy onnxruntime soundfile
```

命令行直接分离（输入需为 44.1 kHz 单声道/立体声 wav）：

```bash
python inference.py df_hnsep_fp32.onnx input.wav out_dir
# 生成 out_dir/harmonic.wav 与 out_dir/noise.wav
```

或在代码中调用：

```python
import soundfile as sf
from inference import DFHNSEP

wav, sr = sf.read("input.wav", dtype="float32")  # 44.1 kHz
if wav.ndim > 1:
    wav = wav.mean(axis=1)

model = DFHNSEP("df_hnsep_fp32.onnx")
harmonic, noise = model.separate(wav)  # 输出长度与输入完全一致

sf.write("harmonic.wav", harmonic, 44100)
sf.write("noise.wav", noise, 44100)
```

### 方式二：直接调用 ONNX 接口（集成到自己的引擎）

模型是一个纯频谱 mask 网络，方便嵌入已有的 STFT/ISTFT 流程：

- **输入 `spec`**：`float32`，形状 `[B, 2, 1025, T]`
  - `B`（batch）与 `T`（帧数）均为动态维度，其中 **`T` 需为 32 的整数倍**；
  - 通道 `0` 为频谱实部，通道 `1` 为虚部；STFT 参数：`n_fft = 2048`，`hop_length = 512`，周期 Hann 窗（`periodic=True`），`center=True` 零填充。
- **输出 `mask`**：`float32`，形状 `[B, 2, 1025, T]`
  - 通道 `0` / `1` 分别为复数掩码的实部与虚部（已做 `tanh` 限幅）。
- 复数相乘得到谐波频谱 `H = spec * mask` 后做 ISTFT 即得谐波波形；噪声可直接取输入波形与谐波波形之差 `noise = mix - harmonic`。

若使用 `diffical-cli`，也可通过 `--hnsep <df_hnsep_fp32.onnx>` 或环境变量 `DIFFICAL_HNSEP` 直接指定本模型。

### 剪枝与导出代码

模型对应的结构化剪枝、权重迁移与 ONNX 导出代码也已开源在仓库中（普通推理无需使用）：

- `tools/hnsep_prune/model.py`：可配置宽度的 `PrunedCascadedNet` 与 `MaskExport` 包装器；
- `tools/hnsep_prune/prune.py`：基于 `torch.fx` 的通道剪枝与权重热迁移；
- `tools/hnsep_prune/train_distill.py`：剪枝微调与 ONNX 导出脚本（预设 `Light_4M` 即本仓库发布结构）。

详细用法见 [`tools/hnsep_prune/README.md`](tools/hnsep_prune/README.md)。

---

## 4. 许可证与鸣谢

本仓库在 **Apache License 2.0** 下发布（见 `LICENSE`）。

DF-HNSEP 是 HN-SEP 模型的轻量化衍生版本，并非上游官方发布。模型结构源自 HN-SEP（[yxlllc/vocal-remover](https://github.com/yxlllc/vocal-remover) 发布的 `hnsep_240512`，MIT License）以及 MDX-Net `CascadedNet`（U-Net + ASPP + LSTM）设计，部分网络定义参考自 hifisampler（Apache-2.0）。完整上游版权与许可声明见 [`NOTICE`](NOTICE)。
