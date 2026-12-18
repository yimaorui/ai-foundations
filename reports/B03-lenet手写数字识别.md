# B03：LeNet 手写数字识别（MNIST 10 分类）

## 1. 任务目标
按题目规范搭建经典卷积神经网络 `LeNet`，完成 MNIST 手写数字识别的本地训练与权重导出，在评测端纯推理阶段取得高分类准确率。

## 2. 核心实现
- **`self.features`**：`Conv2d(1,6,5,padding=2) -> ReLU -> MaxPool2d(2,2) -> Conv2d(6,16,5) -> ReLU -> MaxPool2d(2,2)`（特征图 $28\times28 \to 14\times14 \to 5\times5$）
- **`self.classifier`**：`Flatten -> Linear(400,120) -> ReLU -> Linear(120,84) -> ReLU -> Linear(84,10)`（不含 Softmax）
- **总参数量**：严格匹配 **`61,706`**；单 batch 训练补全清梯度、前向、交叉熵损失、反向传播、参数更新五步。

## 3. 训练优化记录
1. **初始基线**：按默认 10 轮裸训（无增强、固定 `lr=0.001`）提交，平台隐藏测试集得分 **`96.3` 分**。
2. **原因分析**：本地训练集仅 8,000 张（且本地 `test.npz` 与训练集有重叠），固定学习率裸训 10 轮容易轻度过拟合，在未见测试图上泛化不足。
3. **优化方案**（[train_optimized.py](../labs/B03-lenet手写数字识别/train_optimized.py)，不改网络结构）：
   - 加入 **GPU 批量随机仿射增强**（旋转 ±10°、平移 ±8%、缩放 0.92–1.08、剪切 ±5°）
   - 采用 `AdamW`（`lr=1.5e-3, weight_decay=2e-4`）+ 80 轮 `CosineAnnealingLR` + `LabelSmoothing=0.05` + SWA 权重平均
4. **效果对比**：

| 方案 | 独立未见验证集（1,000 张） | 平台隐藏测试集得分 |
| --- | --- | --- |
| 默认 10 轮裸训 | `97.60%` | `96.3` |
| 增强 + 余弦退火 + SWA | **`99.00%–99.20%`** | **`98.6`** |

- 最终权重已通过 CPU `strict=True` 加载复测，单样本推理时延约 `0.0686 ms`。

![基线训练损失曲线](../labs/B03-lenet手写数字识别/results/loss_curve.png)

## 4. 代码与提交文件
- 提交代码：[submission/student.py](../labs/B03-lenet手写数字识别/submission/student.py)
- 导出权重：[submission/model.pt](../labs/B03-lenet手写数字识别/submission/model.pt)
- 本地优化脚本：[train_optimized.py](../labs/B03-lenet手写数字识别/train_optimized.py)
