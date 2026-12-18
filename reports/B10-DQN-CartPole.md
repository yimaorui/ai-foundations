# B10：DQN CartPole（深度 Q 网络倒立摆控制）

## 1. 任务目标
在 `CartPole-v1` 连续状态控制环境（4 维状态、2 个动作，单回合上限 500 步）中实现深度 Q 网络（DQN）核心算法（$\varepsilon$-greedy 指数衰减探索、经验回放采样、目标网络 TD 目标与 MSE 更新），本地训练并导出 `submission/model.pt`。

## 2. 核心实现
- **网络结构（`DQN`）**：`Linear(4,128) -> ReLU -> Linear(128,128) -> ReLU -> Linear(128,2)`，总参数量严格为 **`17,410`**。
- **`select_action`**：按 $\varepsilon_t = 0.05 + 0.95 \exp(-t / 200)$ 计算探索率并递增全局 `steps_done`，利用阶段在 `torch.no_grad()` 下取 `policy_net(state_tensor).argmax().item()`。
- **`optimize_model`**：
  - 用 `policy_net(states).gather(1, actions).squeeze()` 提取实际执行动作的预测 Q 值；
  - 在 `torch.no_grad()` 下用目标网络计算 $y = r + \gamma \max_{a'} Q_{\text{target}}(s', a') \cdot (1 - \text{done})$；
  - 计算 `nn.MSELoss()(q_values, target_values)` 并用 Adam 更新策略网络。

## 3. 训练优化记录
- **默认 300 轮基线**：20 回合纯贪心测试平均 Reward 仅 **`317.95 / 500`**（约 `63.6` 分），原因是默认训练把 500 步截断（`truncated`）混入终止掩码，且固定保存最后一轮权重受强化学习后期震荡影响。
- **优化策略**（[train_optimized.py](../labs/B10-DQN-CartPole/train_optimized.py)，网络结构与 `submission/student.py` 完全不变）：
  - 仅用 `terminated` 作为 Bellman 终止掩码（500 步 `truncated` 正常自举）；
  - 采用 **Double DQN** 目标 + `SmoothL1Loss` + 梯度裁剪 + 目标网络软更新（$\tau=0.005$）；
  - 训练中每轮监控 30 个独立随机种子的贪心回报，达到满分后再用 50 个全新种子复核并早停保存。
- **优化结果**：第 183 回合即在 **30 + 50 共 80 个独立随机种子上全部跑满 `500.00 / 500.0`**；CPU `strict=True` 加载复测 20 回合平均 Reward **`500.00 / 500.0`**（预期平台得分 **`100.00`**）。

![基线训练奖励曲线](../labs/B10-DQN-CartPole/results/reward_curve.png)

## 4. 代码与提交文件
- 提交代码：[submission/student.py](../labs/B10-DQN-CartPole/submission/student.py)
- 导出权重：[submission/model.pt](../labs/B10-DQN-CartPole/submission/model.pt)（`format=state-dict-v1`）
- 本地优化脚本：[train_optimized.py](../labs/B10-DQN-CartPole/train_optimized.py)
