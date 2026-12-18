# B17：预训练 BERT 微调（AG News 4 分类）

## 1. 任务目标
在 AG News 4 分类新闻文本任务（世界 / 体育 / 商业 / 科技）上，基于预训练 `bert-base-uncased` 骨干模型构建 `BertClassifier`（取 `[CLS]` 池化向量 `pooler_output` → `Dropout(0.3)` → `Linear(768, 4)`，总参数量 `109,485,316`），完成微调训练与评估，并将单模型权重导出为 `state-dict-v1` 格式的 `submission/model.pt`。

## 2. 核心实现（TODO S1–S4）
- **`BertClassifier.__init__`（S1）**：加载预训练 `BertModel.from_pretrained("bert-base-uncased")`，接 `Dropout(0.3)` 与 `Linear(self.bert.config.hidden_size, 4)`。
- **`BertClassifier.forward`（S2）**：接收 `[B, 128]` 的 `input_ids` 与 `attention_mask`（`int64`），取 `outputs.pooler_output` 经 Dropout 和分类头输出 `[B, 4]` `float32` logits。
- **`AGNewsDataset.__getitem__`（S3）**：使用 `BertTokenizer` 按 `padding="max_length"`、`truncation=True`、`max_length=128` 编码单条文本，返回 `[128]` 的 `input_ids`、`attention_mask` 与 `int64` 标量标签。
- **`main()` 训练循环（S4）**：补全标准微调五步（清梯度 → 前向 → 交叉熵损失 → 反向传播 → 参数更新）。

## 3. 实验结果与全量数据微调优化
默认 `student.py` 仅从 120,000 条 AG News 样本中抽取 **4,000** 条训练 2 轮，且本地 `data/AGNews/test.csv`（1,000 条）与 `train.csv` 100% 重叠。为此，优化脚本 [train_optimized.py](../labs/B17-预训练bert微调/train_optimized.py) 在保持 `BertClassifier` 结构与 `state_dict` 键名 100% 不变的前提下，完成以下对比与全量微调：

1. **严格零重叠切分与预分词校验**：从全量 120,000 条均衡样本中去除重复文本后分层抽取 **12,000** 条作为严格零重叠未见验证集（`text_overlap = 0`），其余 **108,000** 条作为训练池；用 `BertTokenizerFast` 预编码并校验与 `BertTokenizer` 100/100 逐元素完全一致。
2. **4k 基线 vs 全量 108k `bf16` 微调对比**（RTX 4060 GPU，batch=32，`AdamW(lr=2.5e-5, wd=0.01)` 排除 bias/LayerNorm 衰减，10% 线性预热 + 余弦退火，`label_smoothing=0.05`，梯度裁剪 `1.0`）：

| 训练方案 | 训练样本数 | 轮数 | 12,000 未见验证准确率 | 正确数 / 总数 |
| --- | ---: | ---: | ---: | ---: |
| 默认基线（`student.py` 配方） | `4,000` | 2 | `89.98%` | `10,797 / 12,000` |
| 全量 `bf16` 微调（Epoch 1） | `108,000` | 1 | `94.21%` | `11,305 / 12,000` |
| 全量 `bf16` 微调（Epoch 2） | `108,000` | 2 | `94.75%` | `11,370 / 12,000` |
| **全量 `bf16` 微调（Epoch 3，优胜）** | **`108,000`** | **3** | **`94.84%`** | **`11,381 / 12,000`** |

- 相比 4,000 样本默认基线，全量微调在 12,000 未见验证集上提升 **`+4.87%`**（由 `89.98%` 跃升至 `94.84%`），达到 `bert-base-uncased` 在 AG News 上的标杆水准。
- 选用最优轮数（`3 epochs`）在全量 **120,000** 条样本上重训并导出 `float32` 权重至 `submission/model.pt`。
- 独立 CPU 复测通过：`format=state-dict-v1`、`weights_only=True`、201 个 `float32` 有限张量、`strict=True` 精确匹配 `109,485,316` 参数，前向输出 `[4, 4]` `float32` logits 全部正常（预期平台得分约 **94.5–95.0** 分）。

![默认基线微调训练损失曲线](../labs/B17-预训练bert微调/results/loss_curve.png)

## 4. 代码与提交文件
- 提交代码：[submission/student.py](../labs/B17-预训练bert微调/submission/student.py)
- 导出权重：`labs/B17-预训练bert微调/submission/model.pt`（约 `438 MB`，超出 GitHub 单文件 `100 MB` 限制，仅保留本地用于平台提交，可通过运行 [train_optimized.py](../labs/B17-预训练bert微调/train_optimized.py) 与 `local_train_basic.py --problem B17` 复现）
- 优化与验证脚本：[train_optimized.py](../labs/B17-预训练bert微调/train_optimized.py) | [verify_submission.py](../labs/B17-预训练bert微调/verify_submission.py) | [validation.json](../labs/B17-预训练bert微调/results/validation.json)
