# B11：GCN 节点分类（Cora 引用网络 7 分类）

## 1. 任务目标
在 Cora 论文引用网络（2,708 个节点、1,433 维词袋特征、7 个研究领域类别）上实现图卷积层 `GraphConvolution` 与两层图卷积网络 `GCN`（`1433 -> 16 -> 7`），仅在训练节点掩码上计算交叉熵损失完成训练，并导出 `submission/model.pt`。

## 2. 核心实现
- **`GraphConvolution.forward(x, adj)`**：按 $H' = \hat{A}(XW) + b$ 先做线性变换 `torch.mm(x, self.weight)`，再左乘对称归一化邻接矩阵 `torch.mm(adj, support)` 完成邻居聚合，最后加偏置 `self.bias`。
- **`GCN.forward(x, adj)`**：`gc1 -> F.relu -> F.dropout(training=self.training) -> gc2`，输出 `[2708, 7]` logits（不含 Softmax），总参数量严格为 **`23,063`**。
- **训练掩码损失**：仅对 `train_mask` 节点计算 `F.cross_entropy(output[train_mask], y[train_mask])`，避免验证/测试节点泄露。

## 3. 5 折交叉验证调优与结果
本地 `cora.npz` 仅 `train_mask`（1,624 个节点）包含真实标签，其余节点标签为占位 `0`。因此本地优化脚本 [train_optimized.py](../labs/B11-gcn节点分类/train_optimized.py) 严格在 1,624 个有效标注节点内部做 **5 折交叉验证**，对比 5 组超参配方（不改动模型结构）：

| 训练配方 | 5 折累计正确节点数 | 5 折 CV 准确率 |
| --- | ---: | ---: |
| **Baseline（`lr=0.01, wd=5e-4, 200 ep`）** | **1,411 / 1,624** | **`86.88%`** |
| Strong weight decay | 1,408 / 1,624 | `86.70%` |
| Cosine LR | 1,404 / 1,624 | `86.45%` |
| Label smoothing | 1,395 / 1,624 | `85.90%` |
| Light weight decay | 1,388 / 1,624 | `85.47%` |

- 实测默认超参配方（`lr=0.01, weight_decay=5e-4, epochs=200`）在 5 折 CV 中表现最优（**`86.88%`**，超过题面 `85%` 优秀线），最终使用全部 1,624 个有效训练节点重训并导出权重。
- CPU `weights_only=True` 与 `strict=True` 加载复测通过，输出形状 `[2708, 7]` 数值稳定。

![GCN 训练损失曲线](../labs/B11-gcn节点分类/results/loss_curve.png)

## 4. 代码与提交文件
- 提交代码：[submission/student.py](../labs/B11-gcn节点分类/submission/student.py)
- 导出权重：[submission/model.pt](../labs/B11-gcn节点分类/submission/model.pt)（`format=state-dict-v1`）
- 交叉验证脚本与结果：[train_optimized.py](../labs/B11-gcn节点分类/train_optimized.py) | [cv_results.json](../labs/B11-gcn节点分类/results/cv_results.json)
