"""Run from the lab folder, where the provided dataset module is available."""
from pathlib import Path

import torch
from submission import student

counts = {'LeNet': 61706, 'AlexNetMini': 422538, 'VGGNetMini': 584170}
assert Path(student.__file__).read_bytes() == Path('student.py').read_bytes()
bundle = torch.load('submission/model.pt', map_location='cpu', weights_only=True)
assert bundle['format'] == 'models-v1'
assert bundle['models'].keys() == counts.keys()
print('CPU models-v1 weights_only=True exact model keys OK')
torch.manual_seed(42)
with torch.inference_mode():
    for name, expected in counts.items():
        model = getattr(student, name)().cpu().eval()
        state = bundle['models'][name]
        result = model.load_state_dict(state, strict=True)
        assert student.count_parameters(model) == expected
        saved = torch.load(f'results/{name}.pth', map_location='cpu', weights_only=True)
        assert state.keys() == saved.keys()
        assert all(torch.equal(t, saved[k]) and torch.isfinite(t).all()
                   for k, t in state.items())
        logits = model(torch.randn(8, 1, 28, 28))
        assert logits.shape == (8, 10) and torch.isfinite(logits).all()
        print(name, expected, 'strict=True', result, 'finite logits', list(logits.shape))
