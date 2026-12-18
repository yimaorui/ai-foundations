"""Verify the exported B17 files entirely on CPU."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"

from pathlib import Path
import torch
from submission.student import BertClassifier


def main():
    root = Path(__file__).resolve().parent
    folder = root / "submission"
    assert (root / "student.py").read_bytes() == (folder / "student.py").read_bytes()
    print("student.py byte-identical: True")
    assert not torch.cuda.is_available()
    bundle = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    assert bundle["format"] == "state-dict-v1"
    state = bundle["state_dict"]
    for key, value in state.items():
        assert value.dtype == torch.float32 and torch.isfinite(value).all(), key
    print(f"CPU weights_only=True, state-dict-v1, {len(state)} finite float32 tensors")
    model = BertClassifier().cpu().eval()
    print(model.load_state_dict(state, strict=True))
    count = sum(p.numel() for p in model.parameters())
    assert count == 109485316
    print(f"Parameters: {count:,}")
    ids = torch.randint(0, model.bert.config.vocab_size, (4, 128), dtype=torch.long)
    with torch.inference_mode():
        logits = model(ids, torch.ones_like(ids))
    assert logits.shape == (4, 4) and logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    print("CPU logits: [4, 4] float32, finite=True")


if __name__ == "__main__":
    main()
