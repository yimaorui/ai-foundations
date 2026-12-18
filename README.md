# 人工智能基础（课程实战与开源报告）

本仓库整理了《人工智能基础》课程在人工智能实战网站（`www.rgznaq.com`）上完成的实验代码、导出权重与独立开源实验报告。

- **开源实验报告**统一存放在 [`reports/`](./reports) 目录，每道题单独成篇；
- **实验代码与资源包**统一存放在 [`labs/`](./labs) 目录，与报告完全分离。

## 已完成题目一览（B01 – B17，全部完成）

| 编号 | 题目名称 | 独立实验报告 | 代码与资源包 | 关键验证指标 |
| --- | --- | --- | --- | --- |
| B01 | 前馈神经网络实践 | [查看报告](./reports/B01-前馈神经网络实践.md) | [查看源码](./labs/B01-前馈神经网络实践) | 本地测试准确率 `100.00%`（243 参数） |
| B02 | 激活函数对比可视化 | [查看报告](./reports/B02-激活函数对比可视化.md) | [查看源码](./labs/B02-激活函数对比可视化) | 8/8 数值与梯度校验通过（最大误差 `1.64e-7`） |
| B03 | LeNet 手写数字识别 | [查看报告](./reports/B03-lenet手写数字识别.md) | [查看源码](./labs/B03-lenet手写数字识别) | 独立验证 `99.0%–99.2%`，平台测试 **`98.6` 分** |
| B04 | 预训练目标检测模型推理 | [查看报告](./reports/B04-预训练目标检测模型推理.md) | [查看源码](./labs/B04-预训练目标检测模型推理) | Faster R-CNN 纯推理与阈值过滤全通过 |
| B05 | 基础 RNN 实现 | [查看报告](./reports/B05-基础rnn实现.md) | [查看源码](./labs/B05-基础rnn实现) | 10,000 条独立未见序列准确率 **`98.04%`** |
| B06 | LSTM 文本生成 | [查看报告](./reports/B06-lstm文本生成.md) | [查看源码](./labs/B06-lstm文本生成) | 本地未见验证困惑度 `4.09`，下一字符准确率 `57.26%` |
| B07 | DCGAN 图像生成 | [查看报告](./reports/B07-dcgan图像生成.md) | [查看源码](./labs/B07-dcgan图像生成) | 二轮优化跨生成器 D 与 EMA G，平台得分较初版 **`+5` 分**（约 `56` 分） |
| B08 | GAN 训练稳定性对比 | [查看报告](./reports/B08-gan训练对比.md) | [查看源码](./labs/B08-gan训练对比) | 二轮修复 GP 与跨生成器 D（平衡准确率 `86%–94%`），未见基准 **`+14.03` 分** |
| B09 | Q-Learning 走迷宫 | [查看报告](./reports/B09-Q-learning走迷宫.md) | [查看源码](./labs/B09-Q-learning走迷宫) | 贪心轨迹 `22` 步命中 BFS 最短路（**`100.00`** 分） |
| B10 | DQN CartPole | [查看报告](./reports/B10-DQN-CartPole.md) | [查看源码](./labs/B10-DQN-CartPole) | 80 个独立种子全跑满 `500/500`（**`100.00`** 分） |
| B11 | GCN 节点分类 | [查看报告](./reports/B11-gcn节点分类.md) | [查看源码](./labs/B11-gcn节点分类) | Cora 1,624 标注节点 5 折 CV 准确率 **`86.88%`**（23,063 参数） |
| B12 | Transformer 编码器 | [查看报告](./reports/B12-transformer编码器.md) | [查看源码](./labs/B12-transformer编码器) | AG News 12k 未见验证 **`91.73%`**（较基线 +2.06%） |
| B13 | 多头注意力可视化 | [查看报告](./reports/B13-多头注意力可视化.md) | [查看源码](./labs/B13-多头注意力可视化) | 5 组形状数值与行和校验全通过（最大误差 `2.84e-7`） |
| B14 | PyTorch 训练与 TensorBoard | [查看报告](./reports/B14-pytorch训练与tensorboard.md) | [查看源码](./labs/B14-pytorch训练与tensorboard) | TB 5 类日志齐全，MNIST 未见验证 **`99.20%`**（+1.60%） |
| B15 | 数据增强对比 | [查看报告](./reports/B15-数据增强对比.md) | [查看源码](./labs/B15-数据增强对比) | 未见验证 baseline `98.30%` / augmented `98.90%`（均值 **`98.60%`**） |
| B16 | 经典 CNN 图像分类架构对比 | [查看报告](./reports/B16-cnn图像分类架构对比.md) | [查看源码](./labs/B16-cnn图像分类架构对比) | 未见验证 LeNet `99.0%` / AlexNet `99.7%` / VGG `99.6%`（均值 **`99.43%`**） |
| B17 | 预训练 BERT 微调 | [查看报告](./reports/B17-预训练bert微调.md) | [查看源码](./labs/B17-预训练bert微调) | AG News 12k 未见验证 **`94.84%`**（全量 120k 重训，较 4k 基线 +4.87%） |

## 仓库目录结构

```text
.
├── README.md        # 仓库总览与导航
├── reports/         # 各题目独立开源实验报告（每题一份 .md）
│   ├── B01-前馈神经网络实践.md
│   ├── B02-激活函数对比可视化.md
│   ├── B03-lenet手写数字识别.md
│   ├── B04-预训练目标检测模型推理.md
│   ├── B05-基础rnn实现.md
│   ├── B06-lstm文本生成.md
│   ├── B07-dcgan图像生成.md
│   ├── B08-gan训练对比.md
│   ├── B09-Q-learning走迷宫.md
│   ├── B10-DQN-CartPole.md
│   ├── B11-gcn节点分类.md
│   ├── B12-transformer编码器.md
│   ├── B13-多头注意力可视化.md
│   ├── B14-pytorch训练与tensorboard.md
│   ├── B15-数据增强对比.md
│   ├── B16-cnn图像分类架构对比.md
│   └── B17-预训练bert微调.md
└── labs/            # 各题目代码、导出权重与本地结果（与报告解耦）
    ├── B01-前馈神经网络实践/
    ├── B02-激活函数对比可视化/
    ├── B03-lenet手写数字识别/
    ├── B04-预训练目标检测模型推理/
    ├── B05-基础rnn实现/
    ├── B06-lstm文本生成/
    ├── B07-dcgan图像生成/
    ├── B08-gan训练对比/
    ├── B09-Q-learning走迷宫/
    ├── B10-DQN-CartPole/
    ├── B11-gcn节点分类/
    ├── B12-transformer编码器/
    ├── B13-多头注意力可视化/
    ├── B14-pytorch训练与tensorboard/
    ├── B15-数据增强对比/
    ├── B16-cnn图像分类架构对比/
    └── B17-预训练bert微调/
```

## 运行环境

- Python `3.9.13`
- PyTorch `2.5.1+cu121`（CUDA 12.1，NVIDIA GeForce RTX 4060 Laptop GPU）
- 常用依赖：`torchvision`、`numpy`、`pandas`、`matplotlib`、`scikit-learn`、`Pillow`
