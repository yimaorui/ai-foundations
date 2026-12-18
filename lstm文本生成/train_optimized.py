"""本地 GPU 向量化优化训练脚本（B06 LSTM 文本生成）。

保持 LSTMTextGenerator 结构（111,873 参数）与 submission/student.py 接口完全不变：
1. 在 GPU 上直接通过索引切片构造 [B, 100] 批次，速度比逐样本 collate_batch 快 10x+；
2. 先在 90%/10% 本地划分上监控「下一字符预测准确率（与平台评分口径一致）」与困惑度，
   选出最优训练轮次（避免过拟合）；
3. 再用全部 270,000 字符训练相同轮次，按 student.py 规定格式保存 results/lstm_model.pth。
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

import dataset
from student import LSTMTextGenerator, EMBED_SIZE, HIDDEN_SIZE, SEQ_LENGTH, count_parameters, generate_text


def encode_text(text: str, char_to_idx: dict) -> torch.Tensor:
    return torch.tensor([char_to_idx[c] for c in text], dtype=torch.long)


@torch.no_grad()
def eval_next_char(model: nn.Module, data_gpu: torch.Tensor, seq_len: int, batch_size: int = 512):
    """在非重叠/滑窗验证文本上计算平均交叉熵、困惑度与下一字符预测准确率(%)。"""
    model.eval()
    n = len(data_gpu) - seq_len
    # 按步长 seq_len 覆盖整段验证文本（无重复计权）
    starts = torch.arange(0, n, seq_len, device=data_gpu.device)
    offsets = torch.arange(seq_len, device=data_gpu.device)
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss, total_correct, total_tokens = 0.0, 0, 0
    for i in range(0, len(starts), batch_size):
        s = starts[i:i + batch_size]
        idx = s.unsqueeze(1) + offsets.unsqueeze(0)
        x = data_gpu[idx]
        y = data_gpu[idx + 1]
        out = model(x)
        total_loss += criterion(out.reshape(-1, out.size(-1)), y.reshape(-1)).item()
        total_correct += (out.argmax(-1) == y).sum().item()
        total_tokens += y.numel()
    ce = total_loss / total_tokens
    acc = 100.0 * total_correct / total_tokens
    return ce, math.exp(ce), acc


def train_gpu(train_ids: torch.Tensor, val_ids: torch.Tensor | None, vocab_size: int,
              device: torch.device, epochs: int = 12, batch_size: int = 256,
              lr: float = 3e-3, weight_decay: float = 1e-4, stride: int = 1, seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    data_gpu = train_ids.to(device)
    val_gpu = val_ids.to(device) if val_ids is not None else None

    starts_all = torch.arange(0, len(data_gpu) - SEQ_LENGTH, stride, device=device)
    offsets = torch.arange(SEQ_LENGTH, device=device)

    model = LSTMTextGenerator(vocab_size, EMBED_SIZE, HIDDEN_SIZE).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    best_acc, best_epoch, best_state = 0.0, 1, None
    for ep in range(1, epochs + 1):
        model.train()
        perm = starts_all[torch.randperm(len(starts_all), device=device)]
        total_loss, total_tokens = 0.0, 0
        for i in range(0, len(perm), batch_size):
            s = perm[i:i + batch_size]
            idx = s.unsqueeze(1) + offsets.unsqueeze(0)
            x = data_gpu[idx]
            y = data_gpu[idx + 1]
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out.reshape(-1, out.size(-1)), y.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()
        scheduler.step()

        msg = f"Epoch {ep:2d}/{epochs}  train_ce={total_loss/total_tokens:.4f}  lr={scheduler.get_last_lr()[0]:.5f}"
        if val_gpu is not None:
            v_ce, v_ppl, v_acc = eval_next_char(model, val_gpu, SEQ_LENGTH)
            msg += f"  val_ce={v_ce:.4f}  val_ppl={v_ppl:.2f}  val_acc={v_acc:.2f}%"
            if v_acc > best_acc:
                best_acc = v_acc
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(msg, flush=True)

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best_epoch, best_acc


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}", flush=True)

    bench = dataset.load_benchmark()
    char_to_idx = bench["char_to_idx"]
    idx_to_char = bench["idx_to_char"]
    vocab_size = bench["vocab_size"]
    print(f"vocab_size={vocab_size}", flush=True)

    tr_ids = encode_text(bench["train_text"], char_to_idx)
    va_ids = encode_text(bench["val_text"], char_to_idx)

    # 1. 本地验证集寻找最优轮次（stride=2 每轮 ~12万窗口，极快且几乎无冗余）
    print("\n--- [阶段 1] 本地验证集选优（监控 heldout 下一字符准确率）---", flush=True)
    _, best_ep, best_val_acc = train_gpu(
        tr_ids, va_ids, vocab_size, device,
        epochs=15, batch_size=256, lr=3e-3, weight_decay=1e-4, stride=2, seed=42,
    )
    print(f"[选优结果] 最佳轮次={best_ep}  本地验证下一字符准确率={best_val_acc:.2f}%", flush=True)

    # 2. 使用完整本地语料（270,000 字符）训练最终模型
    full_text = dataset.load_text()
    full_ids = encode_text(full_text, char_to_idx)
    final_epochs = max(best_ep, 8)
    print(f"\n--- [阶段 2] 全量本地语料（{len(full_text)} 字符）训练 {final_epochs} 轮 ---", flush=True)
    final_model, _, _ = train_gpu(
        full_ids, None, vocab_size, device,
        epochs=final_epochs, batch_size=256, lr=3e-3, weight_decay=1e-4, stride=2, seed=42,
    )

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": final_model.state_dict(),
        "char_to_idx": char_to_idx,
        "idx_to_char": idx_to_char,
    }, out_dir / "lstm_model.pth")

    torch.manual_seed(42)
    sample = generate_text(final_model, "ROMEO:\n", char_to_idx, idx_to_char,
                           length=200, temperature=0.8, device=device)
    (out_dir / "generated_text.txt").write_text(sample, encoding="utf-8")
    print(f"\n参数量: {count_parameters(final_model):,}", flush=True)
    print("生成文本样例:\n" + sample[:220], flush=True)
    print("已保存: results/lstm_model.pth", flush=True)


if __name__ == "__main__":
    main()
