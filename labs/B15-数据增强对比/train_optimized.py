"""Validate on train.npz only, then refit both submission models."""
import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.optim.swa_utils import AveragedModel

from student import BASE_DIR, RESULT_DIR, LeNet, MEAN, STD, build_tensors


def affine(x):
    # Invert the forward transform for grid_sample, in centered coordinates.
    angle, dx, dy, zoom = torch.rand(4, len(x), device=x.device) * 2 - 1
    angle = angle * math.radians(10)
    scale = 1 + .1 * zoom
    c, s = angle.cos() / scale, angle.sin() / scale
    theta = torch.stack((c, s, -.2 * (c * dx + s * dy),
                         -s, c, .2 * (s * dx - c * dy)), 1).reshape(-1, 2, 3)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", align_corners=False)


def fit(name, x, y):
    torch.manual_seed(42)
    model = LeNet().to(x.device)
    epochs = dict(vanilla=10, baseline=30, augmented=80)[name]
    optimized = name != "vanilla"
    if optimized:
        opt = torch.optim.AdamW(model.parameters(), lr=.003, fused=True)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        swa = AveragedModel(model)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=.001)
    for epoch in range(1, epochs + 1):
        images = affine(x) if name == "augmented" else x
        images = (images - MEAN) / STD
        for idx in torch.randperm(len(x), device=x.device).split(128 if optimized else 64):
            opt.zero_grad(set_to_none=True)
            features = model.features(images[idx])
            if name == "baseline":
                features = F.dropout(features, p=.15, training=model.training)
            logits = model.classifier(features)
            loss = F.cross_entropy(logits, y[idx], label_smoothing=.05 if optimized else 0.)
            loss.backward()
            opt.step()
        if optimized:
            schedule.step()
            if epoch > epochs * .75:
                swa.update_parameters(model)
        if epoch % 10 == 0:
            print(name, len(x), epoch, "last batch loss", round(loss.item(), 4), flush=True)
    return (swa.module if optimized else model).eval()


def main():
    RESULT_DIR.mkdir(exist_ok=True)
    with np.load(BASE_DIR / "data/train.npz") as data:
        x, y = build_tensors(data)
    train, val = train_test_split(np.arange(len(y)), test_size=1000,
                                  stratify=y.numpy(), random_state=42)
    assert len(train) == 7000 and not np.intersect1d(train, val).size
    assert len({img.tobytes() for img in x.numpy()}) == 8000
    print(torch.cuda.get_device_name(), "disjoint 7000/1000 split")
    x, y = x.cuda(), y.cuda()
    scores = {}
    for name in ("vanilla", "baseline", "augmented"):
        model = fit(name, x[train], y[train])
        with torch.no_grad():
            pred = model((x[val] - MEAN) / STD).argmax(1)
            scores[name] = (pred == y[val]).sum().item() / len(val)
        print("validation", scores, flush=True)
    scores["mean"] = (scores["baseline"] + scores["augmented"]) / 2
    (RESULT_DIR / "validation.json").write_text(json.dumps(scores, indent=2))
    for name in ("baseline", "augmented"):
        model = fit(name, x, y)
        torch.save(model.cpu().state_dict(), RESULT_DIR / f"{name}_model.pth")


if __name__ == "__main__":
    main()
