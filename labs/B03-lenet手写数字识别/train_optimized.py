"""本地优化训练脚本（不改动 LeNet 结构与 submission/student.py 接口）。

使用 GPU 批量仿射增强（F.affine_grid + F.grid_sample）加速训练：
1. 从 data/train.npz（8,000 张）做分层切分（7,000 训练 / 1,000 独立未见验证），
   对比原始 10 轮裸训 vs 优化策略的真实未见泛化准确率；
2. 确认大幅提升后，使用全部 8,000 张训练数据训练最终 LeNet 模型，
   保存到 results/model.pth，供 local_train_basic.py 导出为 submission/model.pt。
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import dataset
from student import LeNet, MEAN, STD, count_parameters, evaluate


def gpu_random_affine(x: torch.Tensor, max_deg: float = 10.0, max_trans: float = 0.08,
                      scale_range: tuple[float, float] = (0.92, 1.08), max_shear: float = 5.0) -> torch.Tensor:
    """对 [B, 1, 28, 28]（取值 [0,1]）做批量 GPU 随机仿射变换。"""
    b = x.size(0)
    device, dtype = x.device, x.dtype

    angle = (torch.rand(b, device=device, dtype=dtype) * 2 - 1) * (max_deg * math.pi / 180.0)
    shear = (torch.rand(b, device=device, dtype=dtype) * 2 - 1) * (max_shear * math.pi / 180.0)
    scale = torch.empty(b, device=device, dtype=dtype).uniform_(scale_range[0], scale_range[1])
    tx = (torch.rand(b, device=device, dtype=dtype) * 2 - 1) * (max_trans * 2.0)
    ty = (torch.rand(b, device=device, dtype=dtype) * 2 - 1) * (max_trans * 2.0)

    cos_a = torch.cos(angle)
    sin_a = torch.sin(angle)
    tan_s = torch.tan(shear)
    inv_s = 1.0 / scale

    theta = torch.zeros(b, 2, 3, device=device, dtype=dtype)
    theta[:, 0, 0] = inv_s * cos_a
    theta[:, 0, 1] = inv_s * (sin_a + cos_a * tan_s)
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = -inv_s * sin_a
    theta[:, 1, 1] = inv_s * (cos_a - sin_a * tan_s)
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, x.size(), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def normalize_batch(x: torch.Tensor) -> torch.Tensor:
    return (x - MEAN) / STD


def stratified_split(images: np.ndarray, labels: np.ndarray, val_ratio: float = 0.125, seed: int = 42):
    rng = np.random.default_rng(seed)
    tr_idx, va_idx = [], []
    for c in range(10):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_ratio))
        va_idx.append(idx[:n_val])
        tr_idx.append(idx[n_val:])
    tr_idx = np.concatenate(tr_idx)
    va_idx = np.concatenate(va_idx)
    rng.shuffle(tr_idx)
    rng.shuffle(va_idx)
    return (images[tr_idx], labels[tr_idx]), (images[va_idx], labels[va_idx])


def make_loader(images: np.ndarray, labels: np.ndarray, batch_size: int, shuffle: bool, seed: int = 42, norm: bool = False):
    x = torch.from_numpy(np.ascontiguousarray(images, dtype=np.float32))
    if norm:
        x = normalize_batch(x)
    y = torch.from_numpy(np.ascontiguousarray(labels, dtype=np.int64))
    ds = TensorDataset(x, y)
    g = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g)


def train_baseline(tr_imgs, tr_lbls, va_loader, device, seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr_loader = make_loader(tr_imgs, tr_lbls, batch_size=64, shuffle=True, seed=seed, norm=True)
    model = LeNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(10):
        model.train()
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
    acc, _, _ = evaluate(model, va_loader, device)
    return acc, model


def train_optimized(tr_imgs, tr_lbls, va_loader, device, epochs: int = 80, seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr_loader = make_loader(tr_imgs, tr_lbls, batch_size=64, shuffle=True, seed=seed, norm=False)

    model = LeNet().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    swa_states = []
    swa_start = int(epochs * 0.8)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total = 0.0, 0
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            x = normalize_batch(gpu_random_affine(x))
            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * y.size(0)
            total += y.size(0)
        scheduler.step()

        if epoch >= swa_start:
            swa_states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

        if epoch in (1, 10, 20, 40, 60, epochs):
            msg = f"Epoch {epoch:2d}/{epochs}  loss={total_loss/total:.4f}  lr={scheduler.get_last_lr()[0]:.6f}"
            if va_loader is not None:
                va_acc, _, _ = evaluate(model, va_loader, device)
                msg += f"  unseen_val_acc={va_acc:.2f}%"
            print(msg, flush=True)

    avg_state = copy.deepcopy(swa_states[0])
    for k in avg_state:
        avg_state[k] = sum(s[k] for s in swa_states) / len(swa_states)
    model.load_state_dict(avg_state)

    acc = None
    if va_loader is not None:
        acc, _, _ = evaluate(model, va_loader, device)
        print(f"[SWA 权重平均后] unseen_val_acc={acc:.2f}%", flush=True)
    return acc, model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}", flush=True)

    train, _ = dataset.load_benchmark()
    images, labels = train["images"], train["labels"]
    print(f"训练集规模: {images.shape}", flush=True)

    (tr_imgs, tr_lbls), (va_imgs, va_lbls) = stratified_split(images, labels, val_ratio=0.125, seed=42)
    va_loader = make_loader(va_imgs, va_lbls, batch_size=128, shuffle=False, norm=True)

    print("\n--- [对照 1] 原始基线（10 epochs, 无增强, Adam 1e-3）---", flush=True)
    base_acc, _ = train_baseline(tr_imgs, tr_lbls, va_loader, device, seed=42)
    print(f"[基线] 独立验证集准确率: {base_acc:.2f}%", flush=True)

    print("\n--- [对照 2] 优化策略（80 epochs, GPU 仿射增强 + AdamW + CosineLR + LabelSmoothing + SWA）---", flush=True)
    opt_acc, _ = train_optimized(tr_imgs, tr_lbls, va_loader, device, epochs=80, seed=42)
    print(f"[优化] 独立验证集准确率: {opt_acc:.2f}%  (提升 {opt_acc - base_acc:+.2f}%)", flush=True)

    print("\n--- [最终训练] 全量 8,000 张训练集（80 epochs）---", flush=True)
    _, final_model = train_optimized(images, labels, None, device, epochs=80, seed=42)

    out_path = Path("results") / "model.pth"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(final_model.state_dict(), out_path)
    print(f"\n已保存优化权重: {out_path}  (参数量={count_parameters(final_model)})", flush=True)


if __name__ == "__main__":
    main()
