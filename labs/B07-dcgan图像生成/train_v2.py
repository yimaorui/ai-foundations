"""Run with --refs first, then without flags for optimization and evaluation."""
import argparse
import copy
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from student import Generator, Discriminator, build_loader, save_image_grid

R = Path('results')
C = R / 'v2'
POOL = (101, 102, 103)
TEST = (104, 105)
B = 128
bce = nn.BCELoss()


def split():
    x = np.load('data/dcgan_train.npz')['images']
    assert x.shape == (60000, 1, 28, 28) and x.min() == -1 and x.max() == 1
    x = x[np.random.default_rng(42).permutation(len(x))]
    return x[:55000], x[55000:]


def noise(n=B, rng=None):
    return torch.randn(n, 100, 1, 1, device='cuda', generator=rng)


def adam(model, lr=2e-4):
    return torch.optim.Adam(model.parameters(), lr=lr, betas=(.5, .999))


def reference(train, seed):
    if (C / f'ref{seed}.pt').exists():
        return
    torch.manual_seed(seed)
    np.random.seed(seed)
    loader = build_loader(train, B, seed)
    g, d = Generator().cuda(), Discriminator().cuda()
    og, od = adam(g), adam(d)
    fixed = noise(64)
    for epoch in range(1, 21):
        start = time.time()
        for x, _ in loader:
            x = x.cuda(non_blocking=True)
            one = x.new_ones(len(x))
            d.zero_grad()
            y = g(noise(len(x)))
            ld = bce(d(x), one) + bce(d(y.detach()), 1-one)
            ld.backward()
            od.step()
            g.zero_grad()
            lg = bce(d(y), one)
            lg.backward()
            og.step()
        print(seed, epoch, round(lg.item(), 4), round(ld.item(), 4), round(time.time()-start, 2))
        with torch.no_grad():
            g(fixed)
        if seed in POOL and epoch in (10, 15, 20):
            torch.save(g.state_dict(), C / f'g{seed}_{epoch}.pt')
    with torch.no_grad():
        g(fixed)
    torch.save(dict(G=g.state_dict(), D=d.state_dict()), C / 'writing.pt')
    (C / 'writing.pt').replace(C / f'ref{seed}.pt')


def read(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def frozen(cls, state):
    model = cls()
    model.load_state_dict(state, strict=True)
    return model.cuda().eval().requires_grad_(False)


def pair(state):
    return frozen(Generator, state['G']), frozen(Discriminator, state['D'])


def rng(seed):
    return torch.Generator(device='cuda').manual_seed(seed)


def batches(net, x):
    return torch.cat([net(b) for b in x.split(256)])


@torch.no_grad()
def eval_against_teachers(G, D, unseen_teachers, val_real):
    n = len(val_real)
    fake = batches(G, noise(n, rng(702)))
    div = fake.std(dim=0).mean().clamp(0, 1).item()
    real_acc = (batches(D, val_real) >= .5).sum().item() / n
    rows = {}
    for seed, (tg, td) in unseen_teachers.items():
        conf = batches(td, fake).mean().item()
        generated = batches(tg, noise(n, rng(800 + seed)))
        fake_acc = (batches(D, generated) < .5).sum().item() / n
        bal = (real_acc + fake_acc) / 2
        rows[str(seed)] = dict(teacher_D_conf=conf, student_D_bal_acc=bal,
                               diversity_proxy=div, real_acc=real_acc, fake_acc=fake_acc,
                               score=100*(.5*conf + .3*bal + .2*div))
    rows['mean'] = {k: sum(row[k] for row in rows.values()) / len(rows)
                    for k in rows[str(seed)]}
    return rows


@torch.no_grad()
def baseline(val):
    teachers = {s: pair(read(C / f'ref{s}.pt')) for s in TEST}
    real = {str(s): batches(td, val).mean().item() for s, (_, td) in teachers.items()}
    real['mean'] = sum(real.values()) / len(real)
    print('Real MNIST teacher confidence', real, 'diversity', val.std(0).mean().item())
    before = eval_against_teachers(*pair(read(C / 'baseline.pt')['models']), teachers, val)
    print('Baseline', before)
    return dict(real_teacher_conf=real, real_diversity=val.std(0).mean().item(),
                before=before, split_seed=42, n_eval=len(val))


def train_recognizer(train):
    # Only the training split contributes to the auxiliary digit recognizer.
    indices = np.random.default_rng(42).permutation(60000)[:len(train)]
    labels = torch.tensor(np.load('data/dcgan_train.npz')['labels'][indices].astype('int64'),
                          device='cuda').flatten()
    net = nn.Sequential(nn.Conv2d(1, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Flatten(), nn.Linear(1600, 128), nn.ReLU(), nn.Dropout(.3),
                        nn.Linear(128, 10)).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=.001)
    for _ in range(4):
        for idx in torch.randperm(len(train), device='cuda').split(256):
            opt.zero_grad()
            F.cross_entropy(net(train[idx]), labels[idx]).backward()
            opt.step()
    return net.eval().requires_grad_(False)


@torch.no_grad()
def calibrate(model, inputs):
    model.train()
    norms = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    for m in norms:
        m.reset_running_stats()
        m.momentum = None
    for x in inputs:
        model(x)
    for m in norms:
        m.momentum = .1
    model.eval()


def shifted(x, i):
    # Integer translations preserve stroke edges and the black background.
    top, left = divmod(i % 9, 3)
    return F.pad(x, (1, 1, 1, 1), value=-1)[:, :, top:top+28, left:left+28]


@torch.no_grad()
def check_generator(g, judges, recognizer, mu, sigma, epoch):
    stream = rng(211)
    calibrate(g, (noise(B, stream) for _ in range(64)))
    x = batches(g, noise(2048, rng(212)))
    prob = batches(recognizer, x).softmax(1)
    confidence = prob.max(1).values.mean().item()
    frequencies = prob.argmax(1).bincount(minlength=10) / len(x)
    balance = (frequencies - .1).abs().sum().item()
    spread = x.std(0).mean().item()
    error = ((x.mean(0)-mu).abs().mean() + (x.std(0)-sigma).abs().mean()).item()
    direct = torch.stack([batches(d, x).mean() for d in judges]).mean().item()
    translated = sum(batches(d, shifted(x, i)).mean().item()
                     for i, d in enumerate(judges)) / len(judges)
    merit = (.4*direct + .6*translated + 1.5*confidence - .35*balance
             - 1.2*error - abs(spread-.42))
    print('G', epoch, 'direct/shifted/conf/div/error/merit',
          *[round(t, 5) for t in (direct, translated, confidence, spread, error, merit)],
          'class %', (frequencies*100).round().tolist())
    save_image_grid(x[:64], C / f'grid{epoch}.png')
    return merit


def optimize_g(train):
    torch.manual_seed(303)
    recognizer = train_recognizer(train)
    judges = [frozen(Discriminator, read(C / f'ref{s}.pt')['D']) for s in POOL]
    g = frozen(Generator, read(C / 'g101_20.pt')).train().requires_grad_(True)
    ema = copy.deepcopy(g).requires_grad_(False)
    live = [Discriminator().cuda() for _ in range(2)]
    opts = [adam(d) for d in live]
    opt = adam(g, 6e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 14, eta_min=1.5e-5)
    mu, sigma = train.mean(0), train.std(0)
    y = torch.cat([train.new_ones(B), train.new_zeros(B)])
    best = -float('inf')
    for epoch in range(1, 15):
        for step, idx in enumerate(torch.randperm(len(train), device='cuda')[:B*429].split(B)):
            real = train[idx]
            x = g(noise())
            adversarial = 0
            for j, (d, od) in enumerate(zip(live, opts)):
                inputs = torch.cat([real, x])
                if j:
                    inputs = shifted(inputs, step+epoch)
                d.requires_grad_(True)
                od.zero_grad()
                bce(d(inputs.detach()), y*.96).backward()
                od.step()
                d.requires_grad_(False)
                adversarial = adversarial + .5*bce(d(inputs)[B:], y[:B])
            proxy = sum(bce(d(x), y[:B]) for d in judges) / len(judges)
            std = x.std(0)
            stats = ((x.mean(0)-mu).square().mean() + (std-sigma).square().mean()
                     + (x.mean()-mu.mean()).abs())
            diversity = F.relu(.43-std.mean())
            classes = recognizer(x).softmax(1).mean(0)
            balance = (classes-.1).square().sum()
            loss = adversarial + .55*proxy + 4*stats + 1.3*diversity + 2*balance
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                for target, src in zip(ema.parameters(), g.parameters()):
                    target.lerp_(src, .005)
        schedule.step()
        merit = check_generator(ema, judges, recognizer, mu, sigma, epoch)
        if merit > best:
            best = merit
            torch.save(ema.state_dict(), C / 'G.pt')
            print('Selected epoch', epoch)


def optimize_d(train, g):
    torch.manual_seed(404)
    sources = [frozen(Generator, read(C / f'g{s}_{e}.pt'))
               for s in POOL for e in (10, 15, 20)]
    sources.extend([g, frozen(Generator, read(C / 'ref106.pt')['G'])])
    d = Discriminator().cuda()
    opt = torch.optim.AdamW(d.parameters(), lr=2e-4, weight_decay=1e-4)
    epochs = 18
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1e-5)
    target = torch.cat((train.new_full((B,), .98), train.new_full((B,), .02)))

    @torch.no_grad()
    def mixed(idx, step, hard=True):
        n = 16 if hard else 0
        fake = sources[step % len(sources)](noise(B-n))
        if hard:
            x = train[torch.randint(len(train), (n,), device='cuda')]
            blurred = F.avg_pool2d(F.pad(x, (1,)*4, value=-1), 3, stride=1)
            extra = torch.lerp(x, blurred, .18) if step % 2 else (x+.025*torch.randn_like(x)).clamp(-1, 1)
            fake = torch.cat([fake, extra])
        return torch.cat([train[idx], fake])

    for epoch in range(epochs):
        acc = train.new_zeros(2)
        for i, idx in enumerate(torch.randperm(len(train), device='cuda').split(B)):
            if len(idx) != B:
                break
            opt.zero_grad()
            p = d(mixed(idx, i + epoch))
            loss = bce(p, target)
            loss.backward()
            opt.step()
            with torch.no_grad():
                acc += ((p >= .5) == (target >= .5)).view(2, B).float().mean(1)
        schedule.step()
        print('D', epoch+1, 'train real/fake acc', (acc/(len(train)//B)).tolist())
    calibrate(d, (mixed(torch.randint(len(train), (B,), device='cuda'), i, False)
                  for i in range(110)))
    torch.save(d.state_dict(), C / 'D.pt')
    return d.eval()


def run():
    train, val = split()
    val = torch.from_numpy(val).cuda()
    if not (C / 'baseline.pt').exists():
        shutil.copy2('submission/model.pt', C / 'baseline.pt')
    summary = baseline(val)
    train = torch.from_numpy(train).cuda()
    optimize_g(train)
    g = frozen(Generator, read(C / 'G.pt'))
    d = optimize_d(train, g)
    teachers = {s: pair(read(C / f'ref{s}.pt')) for s in TEST}
    summary['after'] = eval_against_teachers(g, d, teachers, val)
    print('Candidate', summary['after'])
    save_image_grid(g(noise(64, rng(702))), R / 'generated_images_v2.png')
    (R / 'v2_eval.json').write_text(json.dumps(summary, indent=2))


@torch.no_grad()
def verify():
    from submission.student import Generator as SubmittedG, Discriminator as SubmittedD
    model = read('submission/model.pt')
    assert model['format'] == 'models-v1' and set(model['models']) == {'G', 'D'}
    print('CPU models-v1 weights_only=True strict=True')
    g, d = SubmittedG().eval(), SubmittedD().eval()
    for key, net, expected in [('G', g, 1911681), ('D', d, 138817)]:
        state = model['models'][key]
        status = net.load_state_dict(state, strict=True)
        count = sum(p.numel() for p in net.parameters())
        assert count == expected
        candidate = read(C / f'{key}.pt')
        assert all(torch.equal(candidate[k], v) and torch.isfinite(v).all() for k, v in state.items())
        print(key, count, status)
    torch.manual_seed(42)
    images = g(torch.randn(64, 100, 1, 1))
    prob = d(images)
    assert images.shape == (64, 1, 28, 28) and prob.shape == (64,)
    assert images.abs().max() <= 1 and prob.min() >= 0 and prob.max() <= 1
    for key, t in [('G', images), ('D', prob)]:
        assert torch.isfinite(t).all()
        print(key, tuple(t.shape), 'finite=True', 'range', t.min().item(), t.max().item())


if __name__ == '__main__':
    C.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('--refs', action='store_true')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if args.refs:
        training, _ = split()
        for s in (*POOL, *TEST, 106):
            reference(training, s)
    elif args.verify:
        verify()
    else:
        run()
