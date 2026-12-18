# B05：基础 RNN 实现（序列模式 `[7, 5]` 二分类）

## 1. 任务目标
搭建单层基础循环神经网络 `RNNClassifier`，判断长度为 20 的数字序列（取值 `0..9`）中是否包含连续子模式 `[7, 5]`，完成本地训练并导出 `submission/model.pt`。

## 2. 核心实现
- **`RNNClassifier.__init__`**：`self.rnn = nn.RNN(input_size=1, hidden_size=64, batch_first=True)`，`self.fc = nn.Linear(64, 2)`，总参数量严格为 **`4,418`**。
- **`RNNClassifier.forward`**：执行 `_, hidden = self.rnn(x)`，取最后时间步隐藏状态 `hidden[-1]`（形状 `[B, 64]`）送入 `self.fc` 输出 `[B, 2]` logits。
- **单 batch 训练**：在反向传播与参数更新之间加入 `nn.utils.clip_grad_norm_(model.parameters(), grad_clip)` 抑制 RNN 梯度爆炸。

## 3. 训练优化与结果
- 默认 30 轮基础 RNN 在 8,000 条样本上容易收敛不充分，基线测试准确率仅 `90.30%`。
- 保持 `RNNClassifier` 结构完全不变，在 [train_optimized.py](../labs/B05-基础rnn实现/train_optimized.py) 中利用 `dataset.make_synthetic` 扩充同分布序列（60,000 条）并结合 `AdamW` + 余弦退火训练：

| 方案 | 独立未见测试准确率 | 本地 `rnn_test.npz` |
| --- | --- | --- |
| 默认 30 轮基线 | — | `90.30%` |
| 同分布扩充 + 余弦退火 | **`98.04%`**（10,000 条独立未见序列） | **`98.50%`** |

- 已完成 CPU `strict=True` 加载与推理验证（参数量 `4,418`，单样本时延 `0.0579 ms`）。

![基线训练损失曲线](../labs/B05-基础rnn实现/results/rnn_loss_curve.png)

## 4. 代码与提交文件
- 提交代码：[submission/student.py](../labs/B05-基础rnn实现/submission/student.py)
- 导出权重：[submission/model.pt](../labs/B05-基础rnn实现/submission/model.pt)
- 本地优化脚本：[train_optimized.py](../labs/B05-基础rnn实现/train_optimized.py)
