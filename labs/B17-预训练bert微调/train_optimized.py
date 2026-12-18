"""Offline AG News comparison and full refit."""
import os
os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"

import json
import time
import numpy as np
import pandas as pd
import torch
from transformers import BertTokenizer, BertTokenizerFast, get_cosine_schedule_with_warmup
from student import (BASE_DIR, RESULT_DIR, MODEL_PATH, MODEL_NAME, MAX_LEN,
                     BertClassifier, DEFAULT_SEED, set_seed)


def prepare():
    df = pd.read_csv(BASE_DIR / "data/AGNews/train.csv")
    assert df.label.value_counts().sort_index().tolist() == [30000] * 4
    unique = df[~df.text.duplicated(keep=False)]
    val = unique.groupby("label").sample(n=3000, random_state=DEFAULT_SEED)
    train = df.drop(val.index)
    assert len(val) == 12000 and set(train.text).isdisjoint(val.text)
    pool = np.random.default_rng(DEFAULT_SEED).permutation(train.index)
    print("Disjoint split:", len(pool), len(val), "validation per class:", val.label.value_counts().tolist())

    fast = BertTokenizerFast.from_pretrained(MODEL_NAME)
    slow = BertTokenizer.from_pretrained(MODEL_NAME)
    opts = dict(max_length=MAX_LEN, padding="max_length", truncation=True, return_tensors="pt")
    keys = ("input_ids", "attention_mask", "token_type_ids")
    encoded = {k: torch.empty((len(df), MAX_LEN), dtype=torch.long) for k in keys}
    for start in range(0, len(df), 2048):
        rows = df.text.iloc[start:start + 2048]
        batch = fast(rows.tolist(), **opts)
        for k in keys:
            encoded[k][start:start + len(rows)] = batch[k]
    check = df.sample(n=100, random_state=DEFAULT_SEED)
    reference = slow(check.text.tolist(), **opts)
    assert set(reference) == set(encoded)
    for k in keys:
        assert torch.equal(encoded[k][check.index.to_numpy()], reference[k]), k
    print("Tokenizer equality passed on 100 rows")
    data = (encoded["input_ids"], encoded["attention_mask"], torch.tensor(df.label.to_numpy()))
    return tuple(t.cuda() for t in data), torch.tensor(pool), torch.tensor(val.index.to_numpy())


@torch.inference_mode()
def score(model, data, val):
    model.eval()
    correct = torch.zeros((), device="cuda", dtype=torch.long)
    for idx in val.cuda().split(32):
        ids, mask, labels = (t[idx] for t in data)
        correct += (model(ids, mask).argmax(1) == labels).sum()
    n = correct.item()
    return dict(correct=n, total=len(val), accuracy_pct=100 * n / len(val))


def fit(data, indices, epochs, phase, val=None):
    set_seed()
    optimized = phase != "baseline"
    torch.backends.cuda.matmul.allow_tf32 = optimized
    torch.backends.cudnn.allow_tf32 = optimized
    model = BertClassifier().cuda()
    batch_size = 32 if optimized else 16
    if optimized:
        groups = [[], []]
        for name, param in model.named_parameters():
            groups[int(name.endswith(".bias") or "LayerNorm" in name)].append(param)
        optimizer = torch.optim.AdamW([dict(params=groups[0]), dict(params=groups[1], weight_decay=0.)],
                                      lr=2.5e-5, weight_decay=0.01, fused=True)
        steps = epochs * ((len(indices) + batch_size - 1) // batch_size)
        schedule = get_cosine_schedule_with_warmup(optimizer, round(steps * 0.1), steps)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05 if optimized else 0.)
    history = {}
    for epoch in range(1, epochs + 1):
        model.train()
        start = time.monotonic()
        batches = indices[torch.randperm(len(indices))].cuda().split(batch_size)
        for step, idx in enumerate(batches, 1):
            ids, mask, labels = (t[idx] for t in data)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=optimized):
                loss = criterion(model(ids, mask), labels)
            loss.backward()
            if optimized:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if optimized:
                schedule.step()
            if step % 500 == 0 or step == len(batches) or step == 100:
                print(phase, epoch, step, "/", len(batches), "loss", round(loss.item(), 5),
                      "elapsed", round(time.monotonic() - start, 1))
                assert torch.isfinite(loss).item()
        if val is not None and (optimized or epoch == epochs):
            history[epoch] = score(model, data, val)
            print(phase, epoch, history[epoch])
    if phase == "refit":
        tmp = MODEL_PATH.with_suffix(".tmp")
        torch.save(model.float().cpu().state_dict(), tmp)
        tmp.replace(MODEL_PATH)
        print("Saved", MODEL_PATH)
    return history


def main():
    assert torch.cuda.is_bf16_supported()
    RESULT_DIR.mkdir(exist_ok=True)
    data, pool, val = prepare()
    baseline = fit(data, pool[:4000], 2, "baseline", val)[2]
    full = fit(data, pool, 3, "full", val)
    best = max((2, 3), key=lambda e: full[e]["correct"])
    metrics = dict(seed=DEFAULT_SEED, train_size=len(pool), val_size=len(val),
                   text_overlap=0, baseline=baseline, full=full, best_epochs=best)
    (RESULT_DIR / "validation.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    print("Refitting on all rows for", best, "epochs")
    fit(data, torch.arange(len(data[0])), best, "refit")


if __name__ == "__main__":
    main()
