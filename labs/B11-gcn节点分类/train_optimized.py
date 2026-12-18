"""Select a Cora training recipe by stratified five-fold CV on labeled nodes."""
import json
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

import dataset
from student import BASE_DIR, DEFAULT_OUTPUT_DIR, GCN, split_data


@dataclass(frozen=True)
class Recipe:
    lr: float
    weight_decay: float
    epochs: int
    cosine: bool = False
    smoothing: float = 0.0


RECIPES = {
    "baseline": Recipe(0.01, 5e-4, 200),
    "cosine": Recipe(0.02, 5e-4, 200, True),
    "light_decay": Recipe(0.015, 1e-4, 250, True),
    "smooth": Recipe(0.02, 2e-4, 200, True, 0.05),
    "strong_decay": Recipe(0.015, 1e-3, 150, True),
}


def stratified_folds(labels):
    rng = np.random.default_rng(42)
    # Round-robin across shuffled class blocks balances both classes and sizes.
    order = np.concatenate([
        rng.permutation(np.flatnonzero(labels == c)) for c in range(7)
    ])
    folds = np.empty(len(labels), dtype=int)
    folds[order] = np.arange(len(labels)) % 5
    return folds


def fit(x, adj, nodes, labels, recipe, seed):
    torch.manual_seed(seed)
    model = GCN(1433, 16, 7).to(x.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=recipe.lr,
                                 weight_decay=recipe.weight_decay)
    if recipe.cosine:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, recipe.epochs)
    model.train()
    for _ in range(recipe.epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x, adj)[nodes], labels,
                               label_smoothing=recipe.smoothing)
        loss.backward()
        optimizer.step()
        if recipe.cosine:
            scheduler.step()
    return model.eval()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, adj, y = dataset.load_cora()
    mask, _, _ = split_data(len(x), seed=42)
    with np.load(BASE_DIR / "data/Cora/cora.npz") as data:
        if not np.array_equal(mask.numpy(), data["label_mask"]):
            raise ValueError("Training mask differs from public label_mask")
    labels = y[mask]
    folds = torch.from_numpy(stratified_folds(labels.numpy())).to(device)
    nodes = mask.nonzero(as_tuple=True)[0].to(device)
    x, adj, labels = x.to(device), adj.to(device), labels.to(device)
    sizes = torch.bincount(folds).tolist()
    print(device, "labeled:", len(nodes), "fold sizes:", sizes)
    scores = {}
    for name, recipe in RECIPES.items():
        correct = []
        for i in range(5):
            train, val = folds != i, folds == i
            model = fit(x, adj, nodes[train], labels[train], recipe, 42 + i)
            with torch.no_grad():
                pred = model(x, adj)[nodes[val]].argmax(dim=1)
                correct.append(int((pred == labels[val]).sum()))
        scores[name] = dict(recipe=asdict(recipe), correct=correct,
                            accuracy=sum(correct) / len(nodes))
        print(name, correct, sum(correct), scores[name]["accuracy"], flush=True)

    best = max(scores, key=lambda name: scores[name]["accuracy"])
    final = fit(x, adj, nodes, labels, RECIPES[best], 42)
    DEFAULT_OUTPUT_DIR.mkdir(exist_ok=True)
    torch.save(final.cpu().state_dict(), DEFAULT_OUTPUT_DIR / "gcn_model.pth")
    report = dict(fold_sizes=sizes, scores=scores, selected=best)
    (DEFAULT_OUTPUT_DIR / "cv_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print("Refit on all labeled nodes:", best)


if __name__ == "__main__":
    main()
