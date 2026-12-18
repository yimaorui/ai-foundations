"""B10 DQN CartPole 本地优化训练脚本（不改动 DQN 网络结构与 submission/student.py 接口）。

改进点：
1. 仅用 terminated（而非 truncated）作为 Bellman 终止掩码，避免 500 步截断误导 Q 值；
2. Double DQN 目标 + SmoothL1Loss（Huber）+ 梯度裁剪 + 软目标网络更新（tau=0.005）；
3. 定期在 30 个独立随机种子上做纯贪心评估，一旦连续达到 500.0/500.0 立即保存最优权重
   results/dqn_model.pth。
"""

from __future__ import annotations

import random
from collections import deque
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import dataset
from student import DQN, count_parameters


@torch.no_grad()
def eval_greedy(env, net: nn.Module, device: torch.device, n_episodes: int = 30, base_seed: int = 2000) -> float:
    net.eval()
    rewards = []
    for i in range(n_episodes):
        state, _ = env.reset(seed=base_seed + i)
        total = 0.0
        done = False
        while not done:
            s = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            action = int(net(s).argmax(dim=1).item())
            state, r, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total += r
        rewards.append(total)
    return float(np.mean(rewards))


def main():
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cpu")
    env = dataset.create_env(seed=seed)
    eval_env = dataset.create_env(seed=seed + 999)

    policy_net = DQN(dataset.STATE_DIM, dataset.ACTION_DIM).to(device)
    target_net = DQN(dataset.STATE_DIM, dataset.ACTION_DIM).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.AdamW(policy_net.parameters(), lr=1e-3, amsgrad=True)
    criterion = nn.SmoothL1Loss()
    memory = deque(maxlen=20000)

    batch_size = 128
    gamma = 0.99
    tau = 0.005
    steps = 0
    best_eval = 0.0
    best_state = None

    for ep in range(1, 501):
        state, _ = env.reset(seed=seed + ep)
        total_r = 0.0
        done = False
        while not done:
            eps = 0.02 + (1.0 - 0.02) * np.exp(-steps / 400.0)
            steps += 1
            if random.random() < eps:
                action = random.randrange(dataset.ACTION_DIM)
            else:
                with torch.no_grad():
                    s = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
                    action = int(policy_net(s).argmax(dim=1).item())

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            # 仅 terminated=True 才是真正的失败终止，truncated(500步) 仍可自举
            memory.append((state, action, reward, next_state, float(terminated)))
            state = next_state
            total_r += reward

            if len(memory) >= batch_size:
                batch = random.sample(memory, batch_size)
                s_b, a_b, r_b, ns_b, d_b = zip(*batch)
                s_t = torch.tensor(np.array(s_b), dtype=torch.float32, device=device)
                a_t = torch.tensor(np.array(a_b), dtype=torch.long, device=device).unsqueeze(1)
                r_t = torch.tensor(np.array(r_b), dtype=torch.float32, device=device)
                ns_t = torch.tensor(np.array(ns_b), dtype=torch.float32, device=device)
                d_t = torch.tensor(np.array(d_b), dtype=torch.float32, device=device)

                q_pred = policy_net(s_t).gather(1, a_t).squeeze(1)
                with torch.no_grad():
                    # Double DQN: policy_net 选动作，target_net 估值
                    next_actions = policy_net(ns_t).argmax(dim=1, keepdim=True)
                    next_q = target_net(ns_t).gather(1, next_actions).squeeze(1)
                    q_target = r_t + gamma * next_q * (1.0 - d_t)

                loss = criterion(q_pred, q_target)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy_net.parameters(), 10.0)
                optimizer.step()

                with torch.no_grad():
                    for p, tp in zip(policy_net.parameters(), target_net.parameters()):
                        tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

        if ep >= 60 and (ep % 15 == 0 or total_r >= 480):
            ev = eval_greedy(eval_env, policy_net, device, n_episodes=30, base_seed=2000)
            if ev > best_eval:
                best_eval = ev
                best_state = {k: v.detach().cpu().clone() for k, v in policy_net.state_dict().items()}
                print(f"Ep {ep:3d}  train_r={total_r:5.1f}  eval30={ev:6.2f}  [NEW BEST]", flush=True)
            elif ep % 30 == 0:
                print(f"Ep {ep:3d}  train_r={total_r:5.1f}  eval30={ev:6.2f}  (best={best_eval:.2f})", flush=True)
            if ev >= 500.0:
                # 再用 50 个全新随机种子复核，确认 100% 稳定满 500
                ev50 = eval_greedy(eval_env, policy_net, device, n_episodes=50, base_seed=5000)
                print(f"  -> 50-seed check: {ev50:.2f} / 500.0", flush=True)
                if ev50 >= 500.0:
                    best_eval = 500.0
                    best_state = {k: v.detach().cpu().clone() for k, v in policy_net.state_dict().items()}
                    break

    env.close()
    eval_env.close()

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out_dir / "dqn_model.pth")
    print(f"\n已保存最优权重: results/dqn_model.pth  (参数量={count_parameters(policy_net)}, best_eval={best_eval:.2f}/500.0)", flush=True)


if __name__ == "__main__":
    main()
