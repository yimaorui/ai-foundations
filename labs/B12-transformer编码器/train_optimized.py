"""Compare recipes on a grouped holdout, then retrain the winner from scratch."""
import json
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

import dataset
from student import TransformerEncoder, count_parameters, set_seed

OUT = Path(__file__).resolve().parent / "results"
SEED = 42
BATCH = 256
EPOCHS = 8


def split_rows(x):
    # Group even articles that become identical only after truncation or UNK.
    groups = {}
    for i, row in enumerate(x.numpy()):
        groups.setdefault(row.tobytes(), []).append(i)
    groups = list(groups.values())
    train, val = [], []
    for i in torch.randperm(len(groups), generator=torch.Generator().manual_seed(SEED)):
        group = groups[i]
        (val if len(val) + len(group) <= 12000 else train).extend(group)
    assert len(train) == 108000 and len(val) == 12000
    assert len(set(train + val)) == 120000
    return torch.tensor(train, device="cuda"), torch.tensor(val, device="cuda")


def regularized_forward(model, ids):
    pos = torch.arange(ids.size(1), device=ids.device).unsqueeze(0)
    x = model.embedding(ids) + model.position_embedding(pos)
    x = F.dropout(x, p=0.4, training=model.training)
    for layer in model.layers:
        x = layer(x)
    return model.classifier(F.dropout(x.mean(1), p=0.25, training=model.training))


@torch.no_grad()
def score(model, x, y, val):
    model.eval()
    return sum((model(x[i]).argmax(1) == y[i]).sum() for i in val.split(BATCH)).item()


def fit(name, x, y, size, train, epochs, val=None):
    set_seed(SEED)
    model = TransformerEncoder(size).cuda()
    regularized = name == "regularized"
    if regularized:
        # Smaller initial embeddings let rare words learn in fewer updates.
        torch.nn.init.normal_(model.embedding.weight, std=0.05)
        torch.nn.init.normal_(model.position_embedding.weight, std=0.01)
        opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.05, fused=True)
        # Keep the original cosine horizon even if refitting a shorter prefix.
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=0.0001)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=0.001, fused=True)
    rng = torch.Generator(device="cuda").manual_seed(SEED)
    history = []
    for epoch in range(1, epochs + 1):
        start = perf_counter()
        model.train()
        total = torch.zeros((), device="cuda")
        order = train[torch.randperm(len(train), generator=rng, device="cuda")]
        for i in order.split(BATCH):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = regularized_forward(model, x[i]) if regularized else model(x[i])
                loss = F.cross_entropy(logits, y[i], label_smoothing=0.05 if regularized else 0.)
            loss.backward()
            if regularized:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            total += loss.detach() * len(i)
        row = dict(recipe=name, epoch=epoch, loss=total.item()/len(train), lr=opt.param_groups[0]["lr"])
        if val is not None:
            row["correct"] = score(model, x, y, val)
            row["accuracy"] = row["correct"]/len(val)
        if regularized:
            scheduler.step()
        print(row, round(perf_counter()-start, 2), "s", flush=True)
        history.append(row)
    return model, history


def main():
    OUT.mkdir(exist_ok=True)
    loader, _, vocab = dataset.load_data()
    ds = loader.dataset
    assert ds.vocab is vocab
    x = torch.stack([ids for ids, _ in ds])
    train, val = split_rows(x)
    x, y = x.cuda(), torch.tensor(ds.labels, device="cuda")
    print(len(vocab), len(train), len(val), y[val].bincount().tolist())
    trials = []
    for name in ("baseline", "regularized"):
        _, history = fit(name, x, y, len(vocab), train, EPOCHS, val)
        trials.extend(history)
    best = max(trials, key=lambda row: row["correct"])
    print("Selected", best)
    model, refit = fit(best["recipe"], x, y, len(vocab), torch.arange(len(x), device="cuda"), best["epoch"])
    torch.save(model.cpu().state_dict(), OUT / "transformer_encoder.pth")
    report = dict(seed=SEED, batch=BATCH, vocab_size=len(vocab), parameters=count_parameters(model),
                  train=len(train), validation=len(val), trials=trials, best=best, refit=refit)
    (OUT / "optimization.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
