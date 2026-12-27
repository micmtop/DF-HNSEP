# 剪枝与蒸馏复现代码（`tools/hnsep_prune`）

本目录包含从原版 HN-SEP 权重得到本仓库轻量 ONNX 模型所用的完整 Python 代码。Release 中提供的 ONNX 模型可以直接使用，**普通推理用户无需运行本目录代码**。

## 文件说明

| 文件 | 作用 |
|---|---|
| `model.py` | `PrunedCascadedNet`：可配置各阶段基础宽度、ASPP 宽度与 LSTM 宽度的 `CascadedNet` 变体（继承原版 STFT/ISTFT 与 `forward`）；`MaskExport`：实部/虚部双通道输入输出的 mask 包装器，带平滑开方保证反向传播数值稳定。 |
| `prune.py` | 基于 `torch.fx` 通道标签追踪的结构化通道剪枝器：自动追踪跨层 `cat`（通道维/频率维）、`Decoder` 双输入跳跃连接、切片与上采样的通道来源，按激活 RMS 重要性挑选 Top-K 通道并精确迁移卷积、BN 与双向 LSTM 权重。 |
| `train_distill.py` | 剪枝热启动、教师蒸馏微调（AMP、TensorBoard、余弦学习率、断点续训）、验证集指标评估、ONNX（opset 17，动态 batch/帧数）导出及 ORT 一致性/CPU 基准测试。内置 `Light_4M` 等预设宽度。 |

原版网络定义位于 `backend/vocoder/hnsep_nets.py`（未改动，供教师模型加载与 `PrunedCascadedNet` 继承）。

## 环境依赖

```bash
pip install -r requirements-train.txt
```

## 运行示例

在**仓库根目录**执行（使 `tools` 与 `backend` 包可导入）：

```bash
python -m tools.hnsep_prune.train_distill \
  --teacher-ckpt /path/to/original_hnsep/model.pt \
  --gtsinger-root /path/to/gtsinger \
  --work-dir ./runs \
  --run-name Light_4M --preset Light_4M \
  --steps 4000 --batch-size 6 --lr 2e-4 --min-lr 1e-5 --amp 1
```

- `--gtsinger-root` 指向按 `<语言>/<歌手>/.../*.wav` 组织的 GTSinger 目录（也可用环境变量 `GTSINGER_ROOT`）。验证集默认按 `HOLDOUT_SINGERS` 中的歌手整目录隔离。
- 脚本结束后会在 `./runs/Light_4M/` 下生成 `best.pt`、`history.json`、`summary.json` 和 `Light_4M.onnx`。
- 支持用 `--resume <last.pt>` 继续未完成的训练（保留优化器与全局学习率进度），或用 `--init-weights <best.pt>` 从已有权重做二次微调。

## 加载仓库中的 `.pt` 结构自行导出 / 转 FP16

```python
import torch
from tools.hnsep_prune.model import PrunedCascadedNet, MaskExport

ckpt = torch.load("best.pt", map_location="cpu", weights_only=False)
net = PrunedCascadedNet(ckpt["cfg"])
net.load_state_dict(ckpt["model"])
net.eval()

torch.onnx.export(
    MaskExport(net), (torch.zeros(1, 2, 1025, 160),), "model_fp32.onnx",
    input_names=["spec"], output_names=["mask"],
    dynamic_axes={"spec": {0: "batch", 3: "frames"}, "mask": {0: "batch", 3: "frames"}},
    opset_version=17, do_constant_folding=True,
)
```

如需 FP16 版本（保持输入输出为 FP32）：

```python
import onnx
from onnxruntime.transformers.float16 import convert_float_to_float16

m = onnx.load("model_fp32.onnx")
onnx.save(convert_float_to_float16(m, keep_io_types=True), "model_fp16.onnx")
```
