# 人工智能基础（课程实战与开源报告）

本仓库整理了《人工智能基础》课程在人工智能实战网站（`www.rgznaq.com`）上完成的实验代码、导出权重与开源实验报告。

详细实验总结请直接查看 👉 **[开源实验报告（REPORT.md）](./REPORT.md)**。

## 已完成题目一览（B01 – B07）

| 编号 | 题目名称 | 核心模型 / 任务 | 提交文件 | 关键验证指标 |
| --- | --- | --- | --- | --- |
| B01 | [前馈神经网络实践](./labs/B01-前馈神经网络实践) | MLP（Iris 三分类，243 参数） | `submission/student.py`、`submission/model.pt` | 本地测试准确率 `100.00%` |
| B02 | [激活函数对比可视化](./labs/B02-激活函数对比可视化) | 手写 Sigmoid / Tanh / ReLU / LeakyReLU 与自动求导 | `submission/student.py` | 8/8 数值与梯度校验通过（最大误差 `1.64e-7`） |
| B03 | [LeNet 手写数字识别](./labs/B03-lenet手写数字识别) | LeNet-5（MNIST 10 分类，61,706 参数） | `submission/student.py`、`submission/model.pt` | 独立验证 `99.0%–99.2%`，平台测试 **`98.6` 分** |
| B04 | [预训练目标检测模型推理](./labs/B04-预训练目标检测模型推理) | Faster R-CNN ResNet50-FPN v2（纯推理） | `submission/student.py` | 推理与阈值边界过滤全部通过 |
| B05 | [基础 RNN 实现](./labs/B05-基础rnn实现) | 单层 RNN（长度 20 序列 `[7, 5]` 检测，4,418 参数） | `submission/student.py`、`submission/model.pt` | 10,000 条独立未见序列准确率 **`98.04%`** |
| B06 | [LSTM 文本生成](./labs/B06-lstm文本生成) | 字符级 LSTM（Tiny Shakespeare，111,294 参数） | `submission/student.py`、`submission/model.pt` | 本地未见验证困惑度 `4.09`，下一字符准确率 `57.26%` |
| B07 | [DCGAN 图像生成](./labs/B07-dcgan图像生成) | DCGAN（MNIST 28×28 生成，G 191万 / D 13.9万参数） | `submission/student.py`、`submission/model.pt` | 生成数字清晰多样（`pixel_std=0.376`），D 抗噪平衡准确率 `91.6%` |

## 运行环境

- Python `3.9.13`
- PyTorch `2.5.1+cu121`（CUDA 12.1，RTX 4060 Laptop GPU）
- 常用依赖：`torchvision`、`numpy`、`pandas`、`matplotlib`、`scikit-learn`、`Pillow`

## 目录结构

```text
.
├── README.md        # 仓库首页与题目总览
├── REPORT.md        # 独立的开源实验报告
└── labs/            # 各题目代码、导出权重与实验结果（按 B01–B07 编号归档）
    ├── B01-前馈神经网络实践/
    ├── B02-激活函数对比可视化/
    ├── B03-lenet手写数字识别/
    ├── B04-预训练目标检测模型推理/
    ├── B05-基础rnn实现/
    ├── B06-lstm文本生成/
    └── B07-dcgan图像生成/
```

每个题目目录内包含：

- `submission/student.py`：提交至平台的最终代码
- `submission/model.pt`：需要权重题目的本地训练导出权重
- `student.py` / `train_optimized.py`：本地运行与训练优化脚本
- `results/`：本地评测指标、损失曲线与可视化结果图
