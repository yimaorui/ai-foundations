"""Compare MNIST recipes on a fixed holdout, then refit the winner."""
import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.optim.swa_utils import AveragedModel

from student import BASE_DIR, CNN, MEAN, STD, MODEL_PATH, RESULT_DIR

SEED = 42


def augment(x, rng):
    # Inverse sampling map for a rotation, isotropic zoom and horizontal shear.
    a, dx, dy, z, h = (torch.rand(5, len(x), device=x.device, generator=rng) * 2 - 1)
    angle = a * math.radians(10)
    shear = torch.tan(h * math.radians(5))
    scale = 1 + .08 * z
    c, s = angle.cos() / scale, angle.sin() / scale
    u, v = c + shear * s, s - shear * c
    # Normalized coordinates span two units across the image.
    theta = torch.stack([u, v, -.16 * (u * dx + v * dy),
                         -s, c, -.16 * (c * dy - s * dx)], 1).view(-1, 2, 3)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False)


def fit(x, y, recipe):
    torch.manual_seed(SEED)
    rng = torch.Generator(device=x.device).manual_seed(SEED)
    model = CNN().to(x.device)
    optimized = recipe != "baseline"
    epochs = 60 if optimized else 10
    if optimized:
        opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.0002)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        swa = AveragedModel(model)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=.001)
    for epoch in range(1, epochs + 1):
        for idx in torch.randperm(len(y), device=x.device, generator=rng).split(64):
            batch = augment(x[idx], rng) if optimized else x[idx]
            batch = (batch - MEAN) / STD
            opt.zero_grad()
            if recipe == "optimized_dropout":
                logits = model.classifier(F.dropout(model.features(batch), p=.2, training=True))
            else:
                logits = model(batch)
            loss = F.cross_entropy(logits, y[idx], label_smoothing=.05 if optimized else 0.)
            loss.backward()
            opt.step()
        if optimized:
            schedule.step()
            if epoch > 48:
                swa.update_parameters(model)
        if epoch % 10 == 0:
            print(recipe, len(y), epoch, round(loss.item(), 4), flush=True)
    return (swa.module if optimized else model).eval()


def main():
    with np.load(BASE_DIR / "data/train.npz") as data:
        images, labels = data["images"], data["labels"]
    train, val = train_test_split(np.arange(len(labels)), test_size=1000,
                                  stratify=labels, random_state=SEED)
    assert len(train) == 7000 and not np.intersect1d(train, val).size
    assert set(map(bytes, images[train])).isdisjoint(map(bytes, images[val]))
    x = torch.as_tensor(images, device="cuda", dtype=torch.float32)
    y = torch.as_tensor(labels, device="cuda", dtype=torch.long)
    scores = {}
    for recipe in ("baseline", "optimized", "optimized_dropout"):
        model = fit(x[train], y[train], recipe)
        with torch.no_grad():
            pred = model((x[val] - MEAN) / STD).argmax(1)
            scores[recipe] = (pred == y[val]).sum().item() / len(val)
        print(scores, flush=True)
    best = max(scores, key=scores.get)
    RESULT_DIR.mkdir(exist_ok=True)
    report = dict(seed=SEED, validation_accuracy=scores, winner=best)
    (RESULT_DIR / "validation.json").write_text(json.dumps(report, indent=2))
    final = fit(x, y, best)
    torch.save(final.cpu().state_dict(), MODEL_PATH)


if __name__ == "__main__":
    main()
