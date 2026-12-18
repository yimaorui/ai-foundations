import importlib.util
from pathlib import Path
import torch

p = Path('submission/student.py')
assert p.read_bytes() == Path('student.py').read_bytes()
spec = importlib.util.spec_from_file_location('submitted', p)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
torch.manual_seed(42)
m = mod.MultiHeadAttention(128, 4).cpu().eval()
with torch.no_grad():
    for b,l in [(1,1),(1,10),(2,7),(3,16),(4,33)]:
        x = torch.randn(b,l,128)
        y,a = m(x)
        assert y.shape == (b,l,128) and a.shape == (b,4,l,l)
        def project(t, layer):
            return t @ layer.weight.double().T + layer.bias.double()
        q,k,v = [project(x.double(), layer).chunk(4,-1) for layer in (m.q_linear,m.k_linear,m.v_linear)]
        weights, heads = [], []
        for qi,ki,vi in zip(q,k,v):
            s = torch.einsum('bid,bjd->bij',qi,ki) / 32**0.5
            e = (s-s.amax(-1,keepdim=True)).exp()
            w = e/e.sum(-1,keepdim=True)
            weights.append(w)
            heads.append(torch.bmm(w,vi))
        ref = project(torch.cat(heads,-1),m.out_linear)
        errors = [(a.sum(-1)-1).abs().max().item(), (y-ref).abs().max().item(), (a-torch.stack(weights,1)).abs().max().item()]
        print(b,l,errors)
        assert all(err < 1e-6 for err in errors)
