# B14：PyTorch 训练流程与 TensorBoard（MNIST CNN + 日志可视化）

## 1. 任务目标
在 MNIST 手写数字识别任务上补全完整 PyTorch 训练五步与 TensorBoard 关键日志记录（标量、计算图、参数分布直方图、输入样本图像），本地训练 CNN（`features + classifier`，`206,922` 参数）并导出 `submission/model.pt`。

## 2. 核心实现
- **训练五步（TODO S1）**：`optimizer.zero_grad()` → `outputs = model(images)` → `loss = criterion(outputs, labels)` → `loss.backward()` → `optimizer.step()`。
- **TensorBoard 标量与直方图（TODO S2）**：每轮记录 `Train/Loss`、`Test/Accuracy`，并遍历 `model.named_parameters()` 调用 `writer.add_histogram(name, param, epoch)`。
- **TensorBoard 样本图像（TODO S3）**：每轮取 `train_loader` 前 16 张图像调用 `writer.add_images("MNIST/Samples", sample_batch[0][:16], epoch)`。
- **日志完整性校验**：直接解析 `runs/mnist_tensorboard/events.out.tfevents.*`，确认模型计算图（Graph）、10 轮 `Train/Loss` 与 `Test/Accuracy` 标量、8×10 组参数直方图及 10 组 `MNIST/Samples` 样本网格全部完整写入。

## 3. 泛化优化与实验结果
由于本地 `test.npz` 与 `train.npz` 存在重叠，本地优化脚本 [train_optimized.py](../labs/B14-pytorch训练与tensorboard/train_optimized.py) 在 8,000 张训练集上严格分层切分 **7,000 / 1,000（零重叠）** 独立验证集对比三种方案（保持 `CNN` 网络结构与 `206,922` 参数键名完全不变）：

| 训练方案 | 1,000 张独立未见验证准确率 |
| --- | ---: |
| Baseline（默认 Adam，10 轮，无增强） | `97.60%` |
| GPU 仿射增强 + AdamW + 余弦退火 + SWA（60 轮） | `99.10%` |
| **GPU 仿射增强 + 训练期函数式 Dropout(0.2) + AdamW + 余弦退火 + SWA** | **`99.20%`**（**+1.60%**） |

- 使用最优方案在全量 8,000 张样本上重训 60 轮并导出 `submission/model.pt`（预期平台得分约 **98.8–99.2+** 分，远超 97 分优秀线）。
- CPU `weights_only=True`、`strict=True` 加载与前向推理复测通过（参数量 `206,922`，输出 `[B, 10]` 数值稳定）。

![CNN 训练损失曲线](../labs/B14-pytorch训练与tensorboard/results/loss_curve.png)

## 4. 代码与提交文件
- 提交代码：[submission/student.py](../labs/B14-pytorch训练与tensorboard/submission/student.py)
- 导出权重：[submission/model.pt](../labs/B14-pytorch训练与tensorboard/submission/model.pt)（`format=state-dict-v1`）
- 本地优化脚本与指标：[train_optimized.py](../labs/B14-pytorch训练与tensorboard/train_optimized.py) | [pytorch_tensorboard_results.json](../labs/B14-pytorch训练与tensorboard/results/pytorch_tensorboard_results.json)
