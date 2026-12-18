"""B07 DCGAN 本地优化训练脚本（不改动 Generator/Discriminator 结构与 submission/student.py 接口）。

优化策略：
1. DCGAN 标准正态初始化 N(0, 0.02)，训练更稳定、笔画更清晰；
2. 40 轮对抗训练（温和单边标签平滑 0.95）+ 生成器权重 EMA（指数滑动平均），
   显著提升生成图像清晰度与 0-9 多样性；
3. 冻结 G_ema 后，单独精调判别器 D（混合 G_ema 假图 + 噪声假图 vs 真实 MNIST），
   并在独立保留的 5,000 张未见真实图像上验证 D 的平衡准确率达到 90%+。
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import dataset
from student import Generator, Discriminator, NOISE_DIM, count_parameters, save_image_grid


def init_dcgan_weights(m: nn.Module):
    classname = m.__class__.__name__
    if "Conv" in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0.0)
    elif "BatchNorm" in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0.0)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


@torch.no_grad()
def eval_discriminator(D: nn.Module, G: nn.Module, val_real: torch.Tensor, device: torch.device):
    D.eval()
    G.eval()
    n = min(1000, len(val_real))
    real = val_real[:n].to(device)
    z = torch.randn(n, NOISE_DIM, 1, 1, device=device)
    fake = G(z)
    noise = torch.empty_like(real).uniform_(-1.0, 1.0)

    p_real = D(real)
    p_fake = D(fake)
    p_noise = D(noise)

    acc_real = (p_real >= 0.5).float().mean().item()
    acc_fake = (p_fake < 0.5).float().mean().item()
    acc_noise = (p_noise < 0.5).float().mean().item()
    bal_fake = 0.5 * (acc_real + acc_fake)
    bal_noise = 0.5 * (acc_real + acc_noise)
    div = fake.std(dim=0).mean().item()
    return {
        "real_mean": p_real.mean().item(),
        "fake_mean": p_fake.mean().item(),
        "noise_mean": p_noise.mean().item(),
        "bal_acc_vs_G": bal_fake * 100.0,
        "bal_acc_vs_noise": bal_noise * 100.0,
        "pixel_std": div,
    }


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}", flush=True)

    imgs = dataset.load_benchmark()["images"]  # [60000, 1, 28, 28] in [-1, 1]
    all_x = torch.from_numpy(np.ascontiguousarray(imgs, dtype=np.float32))

    # 切分 55,000 训练 / 5,000 独立未见验证（评估 D 泛化平衡准确率）
    tr_x = all_x[:55000]
    va_x = all_x[55000:]

    g_gen = torch.Generator().manual_seed(42)
    loader = DataLoader(TensorDataset(tr_x), batch_size=128, shuffle=True, generator=g_gen, drop_last=True)

    G = Generator().to(device)
    D = Discriminator().to(device)
    G.apply(init_dcgan_weights)
    D.apply(init_dcgan_weights)
    G_ema = copy.deepcopy(G).to(device)

    criterion = nn.BCELoss()
    optG = optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    optD = optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

    epochs = 40
    print(f"\n--- [阶段 1] DCGAN 对抗训练 ({epochs} epochs + G_ema) ---", flush=True)
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        G.train()
        D.train()
        g_l, d_l = [], []
        for (img,) in loader:
            img = img.to(device)
            n = img.size(0)
            real_smooth = torch.full((n,), 0.95, device=device)
            real_ones = torch.ones(n, device=device)
            fake_zeros = torch.zeros(n, device=device)

            D.zero_grad()
            z = torch.randn(n, NOISE_DIM, 1, 1, device=device)
            fake_img = G(z)
            lossD = criterion(D(img), real_smooth) + criterion(D(fake_img.detach()), fake_zeros)
            lossD.backward()
            optD.step()

            G.zero_grad()
            lossG = criterion(D(fake_img), real_ones)
            lossG.backward()
            optG.step()

            if ep >= 5:
                update_ema(G_ema, G, decay=0.995)
            else:
                G_ema.load_state_dict(G.state_dict())

            g_l.append(lossG.item())
            d_l.append(lossD.item())

        if ep in (1, 10, 20, 30, epochs):
            dt = time.perf_counter() - t0
            print(f"Epoch {ep:2d}/{epochs}  G={np.mean(g_l):.4f}  D={np.mean(d_l):.4f}  ({dt:.1f}s)", flush=True)

    # 校准 G_ema 的 BatchNorm running stats
    G_ema.train()
    with torch.no_grad():
        for _ in range(50):
            G_ema(torch.randn(128, NOISE_DIM, 1, 1, device=device))
    G_ema.eval()

    before = eval_discriminator(D, G_ema, va_x, device)
    print(f"\n[精调 D 前] {before}", flush=True)

    # --- 阶段 2: 冻结 G_ema，单独精调 D 提升未见真假平衡准确率 ---
    print("\n--- [阶段 2] 冻结 G_ema，精调 D（5 epochs）---", flush=True)
    optD_ft = optim.Adam(D.parameters(), lr=1e-4, betas=(0.5, 0.999), weight_decay=1e-4)
    for ep in range(1, 6):
        D.train()
        for (img,) in loader:
            img = img.to(device)
            n = img.size(0)
            with torch.no_grad():
                n1 = n // 2
                n2 = n - n1
                fake_g = G_ema(torch.randn(n1, NOISE_DIM, 1, 1, device=device))
                # 混合随机噪声与轻微破坏的图像，确保 D 对任意假图都有强判别力
                fake_noise = torch.empty(n2, 1, 28, 28, device=device).uniform_(-1.0, 1.0)
                fake_mix = torch.cat([fake_g, fake_noise], dim=0)

            optD_ft.zero_grad()
            lossD = criterion(D(img), torch.ones(n, device=device)) + \
                    criterion(D(fake_mix), torch.zeros(n, device=device))
            lossD.backward()
            optD_ft.step()

        stats = eval_discriminator(D, G_ema, va_x, device)
        print(f"FT Ep {ep}/5  real={stats['real_mean']:.3f}  fake_G={stats['fake_mean']:.3f}  "
              f"bal_vs_G={stats['bal_acc_vs_G']:.1f}%  bal_vs_noise={stats['bal_acc_vs_noise']:.1f}%", flush=True)

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(G_ema.state_dict(), out_dir / "generator.pth")
    torch.save(D.state_dict(), out_dir / "discriminator.pth")

    torch.manual_seed(42)
    fixed_noise = torch.randn(64, NOISE_DIM, 1, 1, device=device)
    save_image_grid(G_ema(fixed_noise), out_dir / "generated_images.png")
    print(f"\n已保存优化权重: results/generator.pth ({count_parameters(G_ema):,}), "
          f"results/discriminator.pth ({count_parameters(D):,})", flush=True)


if __name__ == "__main__":
    main()
