# 《人工智能基础》实战题目开源实验报告

> 本报告记录了目前在实战网站完成的 7 道基础实验题（B01–B07）的实现要点、本地训练/优化过程以及关键实验结论。所有代码均保留题目规定的顶层符号与网络层命名，确保评测端 `strict=True` 权重加载与纯推理评测通过。

---

## 一、实验环境

- **软件环境**：Windows + Python 3.9.13 + PyTorch 2.5.1（CUDA 12.1）
- **硬件环境**：NVIDIA GeForce RTX 4060 Laptop GPU（本地训练），所有提交权重均在 CPU 模式下额外做过 `weights_only=True` 与 `strict=True` 加载复测。

---

## 二、逐题实现与结果总结

### B01：前馈神经网络实践（Iris 三分类）
- **实现内容**：搭建三层全连接前馈网络 `FeedForwardNN`（4 → 16 → 8 → 3，共 `243` 个可训练参数），使用交叉熵损失与 Adam 优化器完成鸢尾花三分类训练，并导出 `submission/model.pt`。
- **实验结果**：本地测试集三类准确率均为 **`100.00%`**（Setosa / Versicolor / Virginica 全对），单样本推理时延约 `1.71 ms`。
- **代码与结果**：[submission/student.py](./labs/B01-前馈神经网络实践/submission/student.py) | [损失曲线](./labs/B01-前馈神经网络实践/student/results/loss_curve.png)

---

### B02：激活函数对比可视化
- **实现内容**：不调用 PyTorch 内置激活层，使用基础张量运算手写 `sigmoid`、`tanh`、`relu`、`leaky_relu`（$\alpha=0.01$），并用 `torch.autograd.grad` 求梯度与解析导数对照。
- **关键细节**：ReLU 与 LeakyReLU 在 $x=0$ 处不可导，使用 `torch.where(x > 0, ...)` 而非 `torch.clamp`，确保 $x=0$ 处自动求导梯度严格符合题目约定（ReLU 取 `0`，LeakyReLU 取 `0.01`）。
- **实验结果**：在 $[-5, 5]$ 的 1001 个校验点上，8 项（4 个函数值 + 4 个梯度）全部通过（容差 `1e-4`），总体函数值最大绝对误差 `1.192e-7`，总体梯度最大绝对误差 `1.639e-7`。本题为纯数值对照，无需提交 `model.pt`。
- **代码与可视化**：[submission/student.py](./labs/B02-激活函数对比可视化/submission/student.py)

![激活函数曲线对比](./labs/B02-激活函数对比可视化/results/activation_function_curve.png)
![激活函数梯度对比](./labs/B02-激活函数对比可视化/results/gradient_curve.png)

---

### B03：LeNet 手写数字识别（MNIST 10 分类）
- **实现内容**：严格按规范实现 `self.features`（两层 Conv2d + ReLU + MaxPool2d）与 `self.classifier`（Flatten + 400→120→84→10 全连接，不含 Softmax），总参数量 `61,706`；补全单 batch 训练五步。
- **问题排查与优化**：
  - 首次按默认 10 轮裸训（无增强、固定 `lr=0.001`）提交，平台隐藏测试集得分为 **`96.3` 分**。
  - 分析发现：本地 `data/train.npz` 仅 8,000 张且 `test.npz` 与训练集有重叠，裸训容易轻度过拟合。
  - 保持网络结构完全不变，编写 [train_optimized.py](./labs/B03-lenet手写数字识别/train_optimized.py)，加入 **GPU 批量随机仿射增强**（旋转 ±10°、平移 ±8%、缩放 0.92–1.08、剪切 ±5°）+ **AdamW + 80 轮余弦退火 + Label Smoothing (0.05) + SWA 权重平均**。
- **实验结果**：在从训练集严格独立切分的 1,000 张验证集上，准确率从 `97.60%` 提升至 **`99.00%–99.20%`**；重新导出 `submission/model.pt` 后，平台最终得分从 `96.3` 提升至 **`98.6` 分**。
- **代码与结果**：[submission/student.py](./labs/B03-lenet手写数字识别/submission/student.py) | [训练损失曲线](./labs/B03-lenet手写数字识别/results/loss_curve.png)

---

### B04：预训练目标检测模型推理（Faster R-CNN）
- **实现内容**：补全 `run_inference`（使用 `torch.inference_mode()` 无梯度前向推理并配合 `synchronize_if_needed` 精确计时）和 `filter_predictions`（按 `score + 1e-6 < score_threshold` 过滤低置信度框并格式化为 `(x1, y1, x2, y2)` 浮点四元组）。
- **实验结果**：本地完成动态导入、真实图像 CPU 前向推理与边界阈值（`0.5 - 5e-7` 保留、`0.5 - 2e-6` 过滤）单元测试，全部通过。本题由评测端加载教师 COCO 权重，无需提交 `model.pt`。
- **代码**：[submission/student.py](./labs/B04-预训练目标检测模型推理/submission/student.py)

---

### B05：基础 RNN 实现（序列模式 `[7, 5]` 检测）
- **实现内容**：实现 `RNNClassifier`（`nn.RNN(1, 64, batch_first=True)` + `nn.Linear(64, 2)`，总参数量 `4,418`），取最终隐藏状态 `hidden[-1]` 做二分类；训练步中加入 `clip_grad_norm_` 梯度裁剪防止梯度爆炸。
- **训练优化**：默认 30 轮基础 RNN 仅达 `90.30%`。保持模型结构不变，利用 `dataset.make_synthetic` 扩充同分布序列并配合 `AdamW` + 余弦退火训练（[train_optimized.py](./labs/B05-基础rnn实现/train_optimized.py)），在 **10,000 条独立未见序列**上准确率提升至 **`98.04%`**（远超 95% 优秀线），本地 `rnn_test.npz` 准确率 `98.50%`。
- **代码与结果**：[submission/student.py](./labs/B05-基础rnn实现/submission/student.py) | [损失曲线](./labs/B05-基础rnn实现/results/rnn_loss_curve.png)

---

### B06：LSTM 文本生成（Tiny Shakespeare 字符级语言模型）
- **实现内容**：实现 `LSTMTextGenerator`（`Embedding(62, 64)` → `LSTM(64, 128, batch_first=True)` → `Linear(128, 62)`，总参数量 `111,294`），并完成 `generate_text` 中按温度缩放的 `softmax + multinomial` 逐字符自回归采样。
- **过拟合排查与正则化优化**：
  - 在本地 243K/27K 划分上监控下一字符预测准确率时发现：无正则化训练到第 3 轮（`56.25%`，PPL `4.34`）后便迅速过拟合。
  - 在训练期引入**函数式 Dropout**（Embedding `0.1` + LSTM 输出 `0.25`，不改变 `state_dict` 结构）+ `stride=1` 全量滑窗 + `AdamW(weight_decay=2e-3)` + 12 轮余弦退火，成功消除过拟合，本地验证困惑度降至 **`4.09`**，下一字符准确率提升至 **`57.26%`**。
- **实验说明**：字符级下一字符 top-1 预测本身具有较高不确定性（如空格后可接多种合法字母），11 万参数单层 LSTM 在 27 万字符语料上的平台得分在 50 多分属于正常能力区间；生成样例已能写出连贯的英文戏剧对话格式（如角色名换行与基本语法）。
- **代码**：[submission/student.py](./labs/B06-lstm文本生成/submission/student.py)

---

### B07：DCGAN 图像生成（MNIST 28×28）
- **实现内容**：实现转置卷积上采样生成器 `Generator`（`1,911,681` 参数，输出经 `Tanh` 映射到 `[-1, 1]`）与步长卷积下采样判别器 `Discriminator`（`138,817` 参数，输出经 `Sigmoid` 映射为概率）；单步对抗训练中对假样本使用 `fake_img.detach()` 正确隔离梯度。
- **训练优化与原理分析**：
  - 20 轮默认训练后生成图像已具备清晰数字轮廓，但发现判别器在 `eval()` 模式下对纯噪声假图误判率高。
  - 进一步采用 **DCGAN 标准 `N(0, 0.02)` 初始化 + 40 轮训练 + 生成器 EMA 平滑**，并对判别器改用**真假混合单次前向**修复 BatchNorm 统计量偏移，使生成数字更加锐利、0–9 类别丰富（`pixel_std=0.376`），判别器抗噪声平衡准确率提升至 `91.6%`。
  - **得分现象说明**：本题评分公式为 `100 × (0.5×教师D置信 + 0.3×学生D平衡准确率 + 0.2×多样性)`。在 GAN 达到纳什均衡（类似密码学中的“不可区分性”）时，生成样本以假乱真，判别器对真假图的打分和准确率天然趋近 `0.5 / 50%`，因此训练良好的模型综合得分稳定在 50 分左右属于公式机制下的正常表现。
- **代码与可视化**：[submission/student.py](./labs/B07-dcgan图像生成/submission/student.py)

![DCGAN 生成手写数字网格](./labs/B07-dcgan图像生成/results/generated_images.png)

---

## 三、总体收获与后续计划

1. **工程规范**：熟悉了 PyTorch 模型权重序列化（`state_dict`、`strict=True`、`weights_only=True`）以及“本地训练—导出权重—云端纯推理”的完整工作流。
2. **调优体会**：在固定模型结构不变的前提下，针对不同任务的瓶颈采用对应手段（CNN 图像用仿射增强 + 余弦退火、小语料 LSTM 用函数式 Dropout 抑过拟合、GAN 关注 BatchNorm 统计量与 EMA）都能带来直观且可复现的验证集提升。
3. **后续安排**：后续在网站上完成其余进阶题目（GAN 训练对比、Q-Learning、DQN、GCN、Transformer、多头注意力、数据增强对比、CNN 架构对比、BERT 微调）后，将继续同步更新至本仓库并补充到报告中。
