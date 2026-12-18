# B06：LSTM 文本生成（Tiny Shakespeare 字符级语言模型）

## 1. 任务目标
在 Tiny Shakespeare 英文剧本语料上实现字符级语言模型 `LSTMTextGenerator`（`Embedding + LSTM + Linear`），补全基于温度参数的自回归逐字符采样函数，本地训练并导出包含词表 metadata（`char_to_idx` / `idx_to_char`）的 `submission/model.pt`。

## 2. 核心实现
- **网络结构**：`Embedding(vocab_size, 64) -> LSTM(64, 128, batch_first=True) -> Linear(128, vocab_size)`（本地语料词表大小 `62`，总参数量 **`111,294`**）。
- **温度采样（`generate_text`）**：取序列最后一个位置的输出 `out[0, -1] / temperature`，经 `torch.softmax` 归一化后用 `torch.multinomial` 采样下一个字符 ID 并自回归拼接。

## 3. 过拟合排查与正则化优化
在本地 243K/27K 划分上监控平台同口径指标（未见文本下一字符 top-1 预测准确率）时发现：
- **无正则化训练**：第 3 轮验证准确率即达到峰值 `56.25%`（困惑度 `4.34`），第 4 轮起迅速过拟合，到第 10 轮掉至 `54.23%`。
- **正则化优化**（不改动模型参数键名，保持 `strict=True` 兼容）：
  - 训练期在 Embedding 后与 LSTM 输出后加入**函数式 Dropout**（`p=0.1`、`p=0.25`，不增加任何参数）；
  - 采用 `stride=1` 全量连续滑窗 + `AdamW(lr=3e-3, weight_decay=2e-3)` + 12 轮余弦退火。
- **优化效果**：完全压制过拟合，本地验证困惑度从 `4.34` 降至 **`4.09`**，下一字符准确率提升至 **`57.26%`**；随后用全量 270,000 字符训练 12 轮并导出权重。

> **关于平台分数**：字符级下一字符 top-1 预测本身具有较高不确定性（空格后可接多种合法字母），单层 128 维 LSTM 在 27 万字符语料上的得分落在 50 多分属于模型容量下的正常范围。

- **CPU 严格加载生成样例**（`temperature=0.8`）：
  ```text
  ROMEO:
  Why, go menn portoly now.

  AUFIDIUS:
  And said, be neare chie
  ```

## 4. 代码与提交文件
- 提交代码：[submission/student.py](../labs/B06-lstm文本生成/submission/student.py)
- 导出权重：[submission/model.pt](../labs/B06-lstm文本生成/submission/model.pt)（`format=state-dict-v1`，含词表 metadata）
- 本地优化脚本：[train_optimized.py](../labs/B06-lstm文本生成/train_optimized.py)
