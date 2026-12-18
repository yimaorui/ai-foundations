"""Compare recipes on a fixed split, then refit the winners on all examples."""
import json
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel
import student as lab


def split(images, labels):
    rng = np.random.default_rng(lab.DEFAULT_SEED)
    quotas = np.bincount(labels) / 8
    counts = quotas.astype(int)
    counts[np.argsort(counts - quotas)[:1000 - counts.sum()]] += 1
    val = np.concatenate([rng.permutation(np.flatnonzero(labels == c))[:n]
                          for c, n in enumerate(counts)])
    train = np.setdiff1d(np.arange(len(labels)), val)
    assert (len(train), len(val)) == (7000, 1000)
    seen = {images[i].tobytes() for i in train}
    assert all(images[i].tobytes() not in seen for i in val)
    return train, val


def augment(x):
    # Independent inverse affine maps in normalized grid coordinates.
    angle, dx, dy, scale, shear = torch.rand(5, len(x), device=x.device) * 2 - 1
    angle = angle * math.radians(10)
    shear = (shear * math.radians(5)).tan()
    scale = 1 + scale * .08
    c, s = angle.cos() / scale, angle.sin() / scale
    a, b = c - shear * s, s + shear * c
    theta = torch.stack((a, b, -.16 * (a * dx + b * dy),
                         -s, c, .16 * (s * dx - c * dy)), 1).view(-1, 2, 3)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False)


def normalize(x):
    return (x - lab.MEAN) / lab.STD


def fit(cls, x, y, optimized, lr=.0015):
    torch.manual_seed(lab.DEFAULT_SEED)
    model = cls().cuda()
    if optimized:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.0002, fused=True)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)
        avg = AveragedModel(model)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lab.DEFAULT_LR)
    epochs = 60 if optimized else 5
    for epoch in range(1, epochs + 1):
        total = x.new_zeros(())
        order = torch.randperm(len(x), device=x.device)
        for idx in order.split(128 if optimized else lab.DEFAULT_BATCH_SIZE):
            batch = augment(x[idx]) if optimized else x[idx]
            opt.zero_grad(set_to_none=True)
            logits = model(normalize(batch))
            loss = F.cross_entropy(logits, y[idx], label_smoothing=.05 if optimized else 0.)
            loss.backward()
            opt.step()
            total += loss.detach() * len(idx)
        if optimized:
            schedule.step()
            if epoch > 48:
                avg.update_parameters(model)
        if epoch % 10 == 0 or epoch == epochs:
            value = total.item() / len(x)
            print(cls.__name__, len(x), epoch, round(value, 5), flush=True)
            if not math.isfinite(value) or (optimized and value > 2.2):
                raise FloatingPointError("Training stalled")
    return (avg.module if optimized else model).eval()


@torch.no_grad()
def correct(model, x, y):
    pred = torch.cat([model(normalize(batch)).argmax(1) for batch in x.split(128)])
    return (pred == y).sum().item()


def main():
    print(torch.cuda.get_device_name())
    out = lab.RESULT_DIR
    out.mkdir(exist_ok=True)
    with np.load(lab.BASE_DIR / 'data/train.npz') as data:
        images, labels = data['images'], data['labels']
    tr, va = split(images, labels)
    np.savez(out / 'split.npz', train=tr, val=va)
    x, y = torch.from_numpy(images).cuda(), torch.from_numpy(labels).cuda()
    classes = lab.LeNet, lab.AlexNetMini, lab.VGGNetMini
    scores = {}
    for cls in classes:
        name = cls.__name__
        lr = .0015
        baseline = fit(cls, x[tr], y[tr], False)
        try:
            optimized = fit(cls, x[tr], y[tr], True, lr)
        except FloatingPointError:
            if cls is not lab.VGGNetMini:
                raise
            lr = .001
            optimized = fit(cls, x[tr], y[tr], True, lr)
        b, o = [correct(m, x[va], y[va]) for m in (baseline, optimized)]
        scores[name] = dict(baseline_correct=b, optimized_correct=o, total=len(va),
                            optimized_lr=lr, use_optimized=o > b)
        print(name, scores[name], flush=True)
        (out / 'validation.json').write_text(json.dumps(scores, indent=2))
    for cls in classes:
        row = scores[cls.__name__]
        model = fit(cls, x, y, row['use_optimized'], row['optimized_lr'])
        print('Refit train correct', correct(model, x, y), flush=True)
        torch.save(model.cpu().state_dict(), out / (cls.__name__ + '.pth'))


if __name__ == '__main__':
    main()
