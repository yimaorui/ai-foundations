# B09：Q-Learning 走迷宫（12×12 表格型强化学习）

## 1. 任务目标
在 $12\times12$ 离散迷宫环境（144 个状态、4 个动作，起点 `(0, 0)`、终点 `(11, 11)`，步进奖励 `-1`、撞墙 `-5`、终点 `+100`）中实现表格型 Q-Learning 智能体，训练 2,000 个回合后将 Q 表导出为 `tensor-v1` 格式的 `submission/model.pt`。

## 2. 核心实现
在 `QLearningAgent` 中补全 3 个核心方法（Q 表尺寸 `(144, 4)`，共 576 个状态-动作值）：
- **`choose_action(state, training)`**：`training=True` 时以概率 $\varepsilon$ 随机探索；否则在当前状态 Q 值最大且 `np.isclose` 并列最优的动作中随机抽取，避免固定方向偏好。
- **`update(state, action, reward, next_state, done)`**：区分终止与非终止两种情形做 Bellman 更新（终止时 $y = r$，非终止时 $y = r + \gamma \max_{a'} Q(s', a')$，其中 $\gamma=0.95, \alpha=0.1$）。
- **`decay_epsilon()`**：每回合结束后按 $\varepsilon \leftarrow \max(\varepsilon_{\min}, \varepsilon \times \varepsilon_{\text{decay}})$ 衰减探索率（从 `1.0` 衰减至 `0.05`）。

## 3. 实验结果
| 指标 | 数值 |
| --- | --- |
| 训练回合数 | `2000` |
| 前 100 轮 → 末 100 轮平均奖励 | `-349.86` → **`75.78`** |
| 前 100 轮 → 末 100 轮平均步数 | `154.50` → **`23.14`** |
| 末 100 轮到达终点成功率 | **`100.00%`**（全程 `97.60%`） |
| 贪心路径是否成功 | **`True`** |
| 贪心路径步数 / BFS 理论最短路 | **`22 步` / `22 步`**（命中理论最优，预期得分 **`100.00`**） |

![迷宫最优路径可视化](../labs/B09-Q-learning走迷宫/results/maze_solution.png)
![Q-Learning 训练奖励曲线](../labs/B09-Q-learning走迷宫/results/reward_curve.png)

## 4. 代码与提交文件
- 提交代码：[submission/student.py](../labs/B09-Q-learning走迷宫/submission/student.py)
- 导出权重：[submission/model.pt](../labs/B09-Q-learning走迷宫/submission/model.pt)（`format=tensor-v1`，含 `q_table`）
- 策略与指标：[policy.txt](../labs/B09-Q-learning走迷宫/results/policy.txt) | [qlearning_results.json](../labs/B09-Q-learning走迷宫/results/qlearning_results.json)
