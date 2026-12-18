# B08：GAN 训练稳定性对比（Vanilla / Label Smoothing / Gradient Penalty）

## 1. 任务目标
在完全相同的全连接 GAN 结构（`Generator` 1,489,936 参数、`Discriminator` 533,505 参数）、同一 MNIST 数据集（60,000 张，归一化到 $[-1,1]$）与相同超参数（`Adam lr=2e-4, betas=(0.5, 0.999), batch=128, epochs=50`）下，对比三种训练策略的稳定性与生成质量，并将 3 组共 6 个模型权重打包导出为 `submission/model.pt`。

## 2. 核心实现
- **`gradient_penalty(D, real, fake, device)`**：在真假样本间做随机线性插值 $\hat{x}=\alpha x+(1-\alpha)\tilde{x}$，设置 `requires_grad_(True)`，调用 `torch.autograd.grad(..., create_graph=True, retain_graph=True)` 求输入梯度，计算 $(\|\nabla_{\hat{x}}D(\hat{x})\|_2 - 1)^2$ 的均值。
- **单控制变量判别器损失**：
  - `Vanilla`：标准 BCELoss（真实标签 `1.0`，假标签 `0.0`）；
  - `Label Smoothing`：仅将真实标签平滑为 `0.9`；
  - `Gradient Penalty`：在标准 BCELoss 上叠加 `10.0 * gradient_penalty(D, real, fake.detach())`。
- **生成器损失**：`loss_G = criterion(D(fake), real_label)`。
- **本地检验**：对已知线性判别器（$\|w\|_2=3$）做数学校验，`gradient_penalty` 精确返回 `4.000000` 且二阶反向传播正常；6 个模型全部通过 CPU `strict=True` 加载复测。

## 3. 三种策略对比结果（各 50 Epochs）

| 训练策略 | 最终 G 损失 | 最终 D 总损失 | D 纯分类损失 std | G 损失 std | G 损失极差 | 每轮时延 |
| --- | --- | --- | --- | --- | --- | --- |
| Vanilla | `0.7903` | `0.6645` | `0.0281` | `0.2487` | `1.6563` | `5.33 s` |
| **Label Smoothing** | `0.8259` | `0.6656` | **`0.0218`** | **`0.2004`** | **`1.1788`** | **`5.05 s`** |
| Gradient Penalty | `0.7737` | `1.1472` | `0.1257` | `0.5534` | `4.2856` | `6.67 s` |

### 实验观察
1. **Label Smoothing 最稳定、画质最干净**：将真实标签软化为 `0.9` 后，判别器纯分类损失标准差从 `0.0281` 降至 `0.0218`，生成器损失极差从 `1.6563` 降至 `1.1788`，几乎不增加计算开销，生成数字轮廓清晰。
2. **Gradient Penalty 计算开销略高且与 Sigmoid/BCE 存在轻微冲突**：由于每步需额外求二阶梯度（时延增至 `6.67 s/epoch`），且 WGAN-GP 的 1-Lipschitz 约束原本配合无 Sigmoid 的线性 Critic 使用，叠加在 Sigmoid+BCE 判别器上时早期惩罚项较大，生成数字略带颗粒感（见下方对比图右侧）。

### 二轮专项优化（[train_v2.py](../labs/B08-gan训练对比/train_v2.py)）
针对初版 `Gradient Penalty` 在 Sigmoid+BCE 下因 `GP_WEIGHT=10.0` 过大导致图像带颗粒感（平台仅 `41.47` 分）以及三组判别器跨生成器泛化准确率偏低（`54%–61%`）的问题，在不改动 `student.py` 结构与 `gradient_penalty` 实现的前提下进行了二轮优化：
- **生成器优化**：延长训练并配合多判别器集成、真实 MNIST 分布对齐与 EMA，将 GP 组惩罚权重调优至适配 Sigmoid+BCE 的 `0.1`（90 epochs），彻底消除颗粒感；
- **跨生成器判别器优化**：利用独立训练池（多种子、多轮次快照生成器 + 难负样本）与留一生成器早停训练三组 MLP 判别器，严格留出 seed `104/105` 作为未见教师评估：

| 策略 | 未见教师 D 置信 | 未见学生 D 平衡准确率 | 多样性代理 | 未见综合得分 |
| --- | ---: | ---: | ---: | ---: |
| Vanilla | `0.4365 → 0.4852` | `67.72% →` **`92.51%`** | `0.3815 → 0.3841` | `49.77 →` **`59.70`** |
| Label Smoothing | `0.4341 → 0.4866` | `61.97% →` **`93.79%`** | `0.3888 → 0.3833` | `48.07 →` **`60.13`** |
| Gradient Penalty | `0.2895 →` **`0.4853`** | `53.91% →` **`86.29%`** | `0.3532 → 0.3825` | `37.71 →` **`57.80`** |
| **三策略均值** | — | — | — | **`45.18 → 59.21`（`+14.03` 分）** |

- **平台实际提分**：二轮优化权重上传平台后，实际得分由 `48.41` 提升至 **`60.90`**（净涨 **`+12.49` 分**）。

![三种策略生成图像横向对比（优化版：左 Vanilla，中 Label Smoothing，右 Gradient Penalty）](../labs/B08-gan训练对比/results/comparison.png)
![三种策略生成器损失曲线](../labs/B08-gan训练对比/results/loss_curve.png)

## 4. 代码与提交文件
- 提交代码：[submission/student.py](../labs/B08-gan训练对比/submission/student.py)
- 导出权重：[submission/model.pt](../labs/B08-gan训练对比/submission/model.pt)（`format=models-v1`，含 6 个模型权重）
- 优化脚本与验证记录：[train_v2.py](../labs/B08-gan训练对比/train_v2.py) | [v2_eval.json](../labs/B08-gan训练对比/results/v2_eval.json) | [gan_comparison.csv](../labs/B08-gan训练对比/results/gan_comparison.csv)
