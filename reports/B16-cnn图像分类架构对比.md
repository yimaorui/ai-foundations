# B16：经典 CNN 图像分类架构对比（LeNet / AlexNetMini / VGGNetMini）

## 1. 任务目标
在 MNIST 手写数字识别任务（输入 `[B, 1, 28, 28]`，按均值 `0.1307`、标准差 `0.3081` 标准化）上，控制训练数据与协议一致，依次实现并对比 **LeNet**、**AlexNetMini**、**VGGNetMini** 三类经典卷积网络架构的准确率、参数量与推理效率，并将三个模型权重打包为 `models-v1` 格式的 `submission/model.pt`。

## 2. 核心实现（TODO S1–S7）
- **`LeNet`（S1–S2，`61,706` 参数）**：`Conv(1→6, 5×5, p=2) → ReLU → MaxPool(2)` + `Conv(6→16, 5×5) → ReLU → MaxPool(2)`，接 `400 → 120 → 84 → 10` 三层全连接。
- **`AlexNetMini`（S3–S4，`422,538` 参数）**：三层卷积（`32 → 64 → 128`）加 `AdaptiveAvgPool2d((3, 3))`，分类头 `1152 → 256 → 128 → 10` 并在隐藏层后接两层 `Dropout(0.5)`。
- **`VGGNetMini`（S5–S6，`584,170` 参数）**：三组「双 `3×3` 卷积块」（`32 / 64 / 128` 通道）配合两次 `MaxPool(2)` 与 `AdaptiveAvgPool2d((3, 3))`，分类头 `1152 → 256 → 10`（含一层 `Dropout(0.5)`）。
- **`train_one_model()`（S7）**：补全统一五步训练循环（清梯度 → 前向 → 交叉熵损失 → 反向传播 → 参数更新）。

## 3. 实验结果与训练优化
1. **默认 5 轮基准对比**（`student.py` 默认配置，CUDA RTX 4060）：
   - `LeNet` 参数最少（`61,706`）、单样本推理最快（`0.0249 ms`），综合效率指数（`EI`）最高（`64,017.79`）；
   - `AlexNetMini`（`422,538` 参数）与 `VGGNetMini`（`584,170` 参数）表达能力更强，但在仅 5 轮训练下明显欠拟合。
2. **独立未见验证集优化对比**：
   由于本地 `data/test.npz` 与 `data/train.npz` 存在 1,000 张重叠样本，优化脚本 [train_optimized.py](../labs/B16-cnn图像分类架构对比/train_optimized.py) 从 `train.npz`（8,000 张）按类别分层切分出严格零重叠的 **7,000 训练 / 1,000 未见验证**集，在三类模型架构与 `state_dict` 键名 100% 不变的前提下，对比默认 5 轮基线与 60 轮 GPU 优化方案（动态 `RandomAffine` 仿射增强 + `AdamW(lr=1.5e-3, wd=2e-4)` + 余弦退火 + `label_smoothing=0.05` + 末 12 轮 SWA）：

| 模型 | 参数量 | 5 轮基线（1,000 未见验证） | 60 轮优化（1,000 未见验证） | 提升幅度 |
| --- | ---: | ---: | ---: | ---: |
| `LeNet` | `61,706` | `97.00%` | **`99.00%`** | `+2.00%` |
| `AlexNetMini` | `422,538` | `97.40%` | **`99.70%`** | `+2.30%` |
| `VGGNetMini` | `584,170` | `97.50%` | **`99.60%`** | `+2.10%` |
| **三模型均值** | — | **`97.30%`** | **`99.43%`** | **`+2.13%`** |

- 确认三模型均稳定受益且 `VGGNetMini` 在 `lr=1.5e-3` 下收敛稳定后，使用优胜配方在全量 8,000 张样本上重训（训练集拟合分别为 `7994/8000`、`7995/8000`、`7999/8000`）并打包导出 `submission/model.pt`。
- 独立 CPU 复测通过：`format=models-v1`、`weights_only=True`、`strict=True`，参数量精确匹配且前向输出 `[8, 10]` 均为有限值（预期平台得分约 **99+** 分）。

![三类 CNN 训练损失对比曲线](../labs/B16-cnn图像分类架构对比/results/cnn_loss_comparison.png)

## 4. 代码与提交文件
- 提交代码：[submission/student.py](../labs/B16-cnn图像分类架构对比/submission/student.py)
- 导出权重：[submission/model.pt](../labs/B16-cnn图像分类架构对比/submission/model.pt)（`format=models-v1`，含 `LeNet`、`AlexNetMini`、`VGGNetMini`）
- 优化与验证脚本：[train_optimized.py](../labs/B16-cnn图像分类架构对比/train_optimized.py) | [verify_submission.py](../labs/B16-cnn图像分类架构对比/verify_submission.py) | [validation.json](../labs/B16-cnn图像分类架构对比/results/validation.json)
