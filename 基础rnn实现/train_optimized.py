"""本地优化训练脚本（B05 基础 RNN）：
保持 RNNClassifier 结构（4,418 参数）与 submission/student.py 接口完全不变，
利用 dataset.py 提供的同分布序列生成函数扩充训练数据并配合 CosineAnnealingLR，
让单层 64 维 nn.RNN 彻底学会 [7, 5] 模式检测，在任意未见测试集上逼近 100% 准确率。
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import dataset
from student import RNNClassifier, count_parameters, evaluate


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}", flush=True)

    # 1. 加载本地训练集 + 扩充同分布序列（不接触任何测试集）
    train_local, _ = dataset.load_benchmark()
    x_syn, y_syn = dataset.make_synthetic(60000, seed=2026)
    x_tr = np.concatenate([train_local["sequences"], x_syn], axis=0)
    y_tr = np.concatenate([train_local["labels"], y_syn], axis=0)

    # 2. 构造 10,000 条严格未见的独立测试集验证泛化
    x_val, y_val = dataset.make_synthetic(10000, seed=9999)

    tr_ds = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(x_tr, dtype=np.float32)).unsqueeze(-1),
        torch.from_numpy(np.ascontiguousarray(y_tr, dtype=np.int64)),
    )
    va_ds = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(x_val, dtype=np.float32)).unsqueeze(-1),
        torch.from_numpy(np.ascontiguousarray(y_val, dtype=np.int64)),
    )
    tr_loader = DataLoader(tr_ds, batch_size=256, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=512, shuffle=False)

    model = RNNClassifier().to(device)
    criterion = nn.CrossEntropyLoss()
    epochs = 40
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_acc = 0.0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total = 0.0, 0
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * y.size(0)
            total += y.size(0)
        scheduler.step()

        if epoch in (1, 5, 10, 15, 20, 25, 30, 35, epochs):
            va_acc, _, _ = evaluate(model, va_loader, device)
            print(f"Epoch {epoch:2d}/{epochs}  loss={total_loss/total:.5f}  "
                  f"unseen_10k_acc={va_acc:.3f}%", flush=True)
            if va_acc >= best_acc:
                best_acc = va_acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    final_acc, ms, _ = evaluate(model, va_loader, device)
    print(f"\n最终模型在 10,000 条独立未见序列上的准确率: {final_acc:.3f}%  "
          f"参数量={count_parameters(model)}  时延={ms:.4f} ms", flush=True)

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    # 同时保存 model.pth（供 local_train_basic.py B05 读取）和 rnn_model.pth
    torch.save(best_state, out_dir / "model.pth")
    torch.save(best_state, out_dir / "rnn_model.pth")
    print("已保存优化权重: results/model.pth 与 results/rnn_model.pth", flush=True)


if __name__ == "__main__":
    main()
