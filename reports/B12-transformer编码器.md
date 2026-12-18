# B12：Transformer 编码器（AG News 4 类新闻分类）

## 1. 任务目标
在 AG News 英文新闻数据集（120,000 条训练样本，4 个类别，词表大小 `42,254`，最大序列长度 `64`）上实现 `TransformerEncoder`（Token Embedding + 可学习 Position Embedding + 2 层 4 头自注意力编码器 + 全局平均池化 + 分类头），本地训练并导出附带 `vocab` metadata 的 `submission/model.pt`。

## 2. 核心实现
- **`TransformerEncoder.__init__`**：构建 `self.embedding(42254, 128)`、`self.position_embedding(64, 128)`、2 层 `TransformerEncoderLayer(128, 4, 256)` 及 `self.classifier(128, 4)`，总参数量严格匹配 **`5,682,180`**（其中词嵌入占比超 95%）。
- **`TransformerEncoder.forward`**：将词嵌入与位置嵌入相加后依次通过 2 层 EncoderLayer，沿序列维 `dim=1` 做全局平均池化后经分类头输出 `[B, 4]` logits（不含 Softmax）。
- **`main` 训练循环**：补全清梯度、前向、交叉熵损失、反向传播、参数更新五步。

## 3. 防过拟合优化与实验结果
由于模型 95% 以上的参数集中在 42,254×128 词嵌入表中，默认 10 轮无正则化训练极易在第 3 轮后过拟合；且本地 `test.csv` 抽自训练集。本地优化脚本 [train_optimized.py](../labs/B12-transformer编码器/train_optimized.py) 在 120,000 条训练集上做严格不重叠的 **108,000 / 12,000 切分**对比：

| 训练策略 | 最佳轮次 | 12,000 条未见验证正确数 | 未见验证准确率 |
| --- | ---: | ---: | ---: |
| Baseline（默认 Adam，无正则） | Epoch 5 | `10,761 / 12,000` | `89.68%` |
| **Regularized AdamW（训练期函数式 Dropout + 权重衰减 + 标签平滑）** | **Epoch 1** | **`11,008 / 12,000`** | **`91.73%`**（**+2.06%**） |

- 保持模型结构与 `vocab` 映射 100% 一致，最终按最优正则化配方在全量 120,000 条样本上重训并导出 `submission/model.pt`（预期平台得分约 **91–92+** 分，远超 90 分优秀线）。
- CPU `weights_only=True`、`strict=True` 加载与 `metadata["vocab"]` 词表一致性复测全部通过。

![Transformer 训练损失曲线](../labs/B12-transformer编码器/results/loss_curve.png)

## 4. 代码与提交文件
- 提交代码：[submission/student.py](../labs/B12-transformer编码器/submission/student.py)
- 导出权重：[submission/model.pt](../labs/B12-transformer编码器/submission/model.pt)（`format=state-dict-v1`，含 `vocab` metadata）
- 本地优化脚本与记录：[train_optimized.py](../labs/B12-transformer编码器/train_optimized.py) | [optimization.json](../labs/B12-transformer编码器/results/optimization.json)
