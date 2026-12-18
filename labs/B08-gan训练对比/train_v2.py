"""Run references, fit, evaluate, then publish after visual review."""
import sys, time, json, shutil, subprocess, copy
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from student import Generator, Discriminator, gradient_penalty, build_loader

R = Path('results')
V = R/'v2'
V.mkdir(exist_ok=True)
base = V/'baseline.pt'
if not base.exists():
    shutil.copy2('submission/model.pt', base)
names = dict(vanilla='Vanilla', smoothing='Label Smoothing', gp='Gradient Penalty')
start = time.time()

def log(*args):
    print(round(time.time()-start,1), *args, flush=True)

def data():
    x = np.load('data/gan_train.npz')['images']
    assert x.shape == (60000,1,28,28) and x.min()==-1 and x.max()==1
    return torch.from_numpy(x[np.random.default_rng(42).permutation(len(x))]).float().cuda().split([55000,5000])

def noise(n):
    return torch.randn(n,100,device='cuda')

def read(path):
    return torch.load(path,map_location='cpu',weights_only=True)

def frozen(cls,path):
    m = cls()
    m.load_state_dict(read(path),strict=True)
    return m.cuda().eval().requires_grad_(False)

def fit_g(x,seed,kind=None):
    refs = [frozen(Discriminator,V/f'D{i}.pt') for i in (101,102,103)] if kind else []
    torch.manual_seed(seed)
    g,d = Generator().cuda(),Discriminator().cuda()
    ema = copy.deepcopy(g).requires_grad_(False)
    mu,sigma = x.mean(0),x.std(0)
    def adam(m):
        return torch.optim.Adam(m.parameters(),lr=.0002,betas=(.5,.999),capturable=True,fused=True)
    og,od = adam(g),adam(d)
    guide = torch.zeros((),device='cuda')
    def step(real):
        n = len(real)
        pos = real.new_full((n,1),.9 if kind=='smoothing' else 1.)
        fake = g(noise(n)).detach()
        bce = F.binary_cross_entropy
        ld = (bce(d(real),pos)+bce(d(fake),torch.zeros_like(pos)))/2
        if kind=='gp':
            ld = ld + .1*gradient_penalty(d,real,fake,device='cuda')
        od.zero_grad(set_to_none=True)
        ld.backward()
        od.step()
        d.requires_grad_(False)
        y = g(noise(n))
        lg = bce(d(y),pos)
        if kind:
            match = (y.mean(0)-mu).abs().mean()+(y.std(0)-sigma).abs().mean()
            lg = lg + 2*match + guide*sum(bce(r(y),torch.ones_like(pos)) for r in refs)/3
        og.zero_grad(set_to_none=True)
        lg.backward()
        og.step()
        d.requires_grad_(True)
        if kind:
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()),list(g.parameters()),.005)
        return ld,lg

    # Same shuffled indices and final partial batch as student.build_loader.
    loader = build_loader(np.arange(len(x)),128,seed)
    buf = torch.empty_like(x[:128])
    graph = torch.cuda.CUDAGraph()
    epochs = 90 if kind=='gp' else (75 if kind else 50)
    for ep in range(1,epochs+1):
        guide.fill_(.35*min(1,max(0,(ep-5)/15)))
        # DataLoader draws its base seed before iterating the batch sampler.
        torch.empty((),dtype=torch.int64).random_(generator=loader.generator)
        shuffled = x[torch.tensor(list(loader.sampler),device='cuda')]
        for j,b in enumerate(shuffled.split(128)):
            if (ep==1 and j<5) or len(b)<128:
                losses = step(b)
            else:
                buf.copy_(b)
                if ep==1 and j==5:
                    with torch.cuda.graph(graph):
                        captured = step(buf)
                graph.replay()
        if ep==1 or ep%5==0:
            log(kind or 'ref',seed,ep,*[round(float(v),4) for v in losses])
        if not kind and (ep==50 or (seed<=103 and ep in (20,35))):
            torch.save(g.state_dict(),V/f'G{seed}_{ep}.pt')
    if not kind:
        torch.save(d.state_dict(),V/f'D{seed}.pt')
        return
    with torch.no_grad():
        for m in ema.modules():
            if isinstance(m,torch.nn.BatchNorm1d):
                m.reset_running_stats()
                m.momentum=None
        for _ in range(64):
            ema(noise(1024))
    torch.save(ema.state_dict(),V/f'{kind}_G.pt')

def references(x):
    for i in range(101,107):
        if not (V/f'D{i}.pt').exists():
            fit_g(x,i)

def student_gens():
    return [frozen(Generator,V/f'{k}_G.pt') for k in names]

@torch.no_grad()
def sample(g,n):
    return torch.cat([g(z) for z in noise(n).split(1024)])

def fit_d(x,kind,seed):
    # Seed 106 has no influence on the three optimized generators.
    pool = [frozen(Generator,V/f'G{i}_{e}.pt') for i in (101,102,103)
            for e in (20,35,50)] + student_gens()
    extra = frozen(Generator,V/'G106_50.pt')
    torch.manual_seed(seed)
    xx = x[torch.randperm(len(x),device='cuda')]
    check = sample(extra,4000)
    center = x.mean(0)
    def run(tune,epochs):
        torch.manual_seed(seed+int(tune))
        real = xx[4000:] if tune else xx
        sources = pool if tune else pool+[extra]
        d = Discriminator().cuda()
        opt = torch.optim.AdamW(d.parameters(),lr=.0003,weight_decay=.0001,fused=True)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,60)
        history = []
        for ep in range(1,epochs+1):
            # Each minibatch mixes fresh generator samples and hard negatives.
            hard = real[torch.randint(len(real),(4000,),device='cuda')]
            a,b = hard.chunk(2)
            neg = torch.cat([sample(g,(len(real)-4000)//len(sources)+1) for g in sources]
                            + [.75*a+.25*(F.avg_pool2d(a+1,3,1,1)-1),
                               (b+.035*torch.randn_like(b)).clamp(-1,1)])
            pos = real[torch.randperm(len(real),device='cuda')]
            neg = neg[torch.randperm(len(neg),device='cuda')[:len(real)]]
            for p,q in zip(pos.split(512),neg.split(512)):
                p,q = p-center,q-center
                h = torch.cat([p,q]).flatten(1)
                for i,layer in enumerate(d.model):
                    h = layer(h)
                    if i in (1,3):
                        h = F.dropout(h,.15)
                labels = torch.zeros_like(h)
                labels[:len(p)] = .9 if kind=='smoothing' else 1.
                loss = F.binary_cross_entropy(h,labels)
                if kind=='gp':
                    loss = loss + .001*gradient_penalty(d,p,q,device='cuda')
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            schedule.step()
            if tune:
                with torch.no_grad():
                    acc = ((d(xx[:4000]-center)>=.5).float().mean()+
                           (d(check-center)<.5).float().mean())/2
                    history.append(float(acc))
                if ep%10==0:
                    log(kind,'leave 106 out',ep,history[-1])
        if tune:
            (V/f'{kind}_selection.json').write_text(json.dumps(history))
            return int(np.argmax(history))+1
        with torch.no_grad():
            first = d.model[0]
            first.bias.sub_(first.weight @ center.flatten())
        torch.save(d.state_dict(),V/f'{kind}_D.pt')
    best = run(True,60)
    log(kind,'refitting with 106',best)
    run(False,best)

def fit(x):
    for j,k in enumerate(names):
        if not (V/f'{k}_G.pt').exists():
            fit_g(x,201+j,k)
    grid()
    for j,k in enumerate(names):
        if not (V/f'{k}_D.pt').exists():
            fit_d(x,k,301+j)

@torch.no_grad()
def grid():
    from PIL import Image,ImageDraw
    gs = student_gens()
    torch.manual_seed(42)
    z = noise(64)
    im = Image.new('RGB',(3*256,288),'#1b2028')
    draw = ImageDraw.Draw(im)
    for j,(name,g) in enumerate(zip(names.values(),gs)):
        draw.text((j*256+14,8),name,fill='white')
        for i,y in enumerate(g(z)):
            tile = ((y[0]+1)*127.5).round().byte().cpu().numpy()
            im.paste(Image.fromarray(tile),(j*256+i%8*31+5,32+i//8*31))
    im.resize((1536,576),Image.Resampling.NEAREST).save(R/'comparison_v2.png')

def candidate():
    return {f'{k}_{t}':read(V/f'{k}_{t}.pt') for k in names for t in 'GD'}

@torch.no_grad()
def evaluate(val):
    states = {'before':read(base)['models'],'after':candidate()}
    report = dict(n_real=5000,n_fake=5000,split_seed=42,
                  diversity='mean pixelwise sample std on [-1,1]',teachers={})
    for i in (104,105):
        tg = frozen(Generator,V/f'G{i}_50.pt')
        td = frozen(Discriminator,V/f'D{i}.pt')
        torch.manual_seed(400+i)
        fake = sample(tg,len(val))
        z = noise(len(val))
        row = {'real_conf':float(td(val).mean())}
        log(i,'real',row['real_conf'])
        report['teachers'][i] = row
        for version,models in states.items():
            scores = {}
            row[version] = scores
            for k in names:
                g,d = Generator().cuda().eval(),Discriminator().cuda().eval()
                g.load_state_dict(models[k+'_G'])
                d.load_state_dict(models[k+'_D'])
                y = g(z)
                conf = float(td(y).mean())
                tpr = int((d(val)>=.5).sum())/len(val)
                tnr = int((d(fake)<.5).sum())/len(fake)
                acc = (tpr+tnr)/2
                div = float(y.std(0).mean())
                scores[k] = dict(conf=conf,acc=acc,div=div,tpr=tpr,tnr=tnr,
                                 score=50*conf+30*acc+20*div)
                log(i,version,k,scores[k])
            scores['mean'] = sum(v['score'] for v in scores.values())/3
    report['passed'] = all(r['after'][k]['score']>r['before'][k]['score']+2
                           for r in report['teachers'].values() for k in names)
    (R/'v2_eval.json').write_text(json.dumps(report,indent=2,allow_nan=False))

@torch.no_grad()
def verify():
    import importlib.util
    spec = importlib.util.spec_from_file_location('submitted','submission/student.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    obj = read('submission/model.pt')
    expected = candidate()
    assert obj['format']=='models-v1' and obj['models'].keys()==expected.keys()
    print('CPU models-v1 weights_only=True exact keys=6')
    for k,state in obj['models'].items():
        is_g = k.endswith('_G')
        model = (mod.Generator() if is_g else mod.Discriminator()).cpu().eval()
        status = model.load_state_dict(state,strict=True)
        assert all(torch.equal(v,expected[k][p]) and torch.isfinite(v).all() for p,v in state.items())
        n = sum(p.numel() for p in model.parameters())
        assert n==(1489936 if is_g else 533505)
        y = model(torch.randn(32,100) if is_g else torch.rand(32,1,28,28)*2-1)
        assert torch.isfinite(y).all()
        print(k,n,'strict=True',status,tuple(y.shape),'finite=True')

def publish():
    assert json.loads((R/'v2_eval.json').read_text())['passed']
    backup = V/'original'
    backup.mkdir(exist_ok=True)
    files = {R/f'{name}_{part}.pth':V/f'{k}_{t}.pt' for k,name in names.items()
             for t,part in [('G','generator'),('D','discriminator')]}
    files[R/'comparison.png'] = R/'comparison_v2.png'
    for path in files:
        if not (backup/path.name).exists():
            shutil.copy2(path,backup/path.name)
    try:
        for path,src in files.items():
            shutil.copy2(src,path)
        subprocess.run([sys.executable,'local_train_basic.py','--problem','B08',
                        '--out','submission/model.pt'],check=True)
        verify()
    except BaseException:
        for path in files:
            shutil.copy2(backup/path.name,path)
        shutil.copy2(base,'submission/model.pt')
        raise

if __name__=='__main__':
    action = sys.argv[1] if len(sys.argv)>1 else 'all'
    if action=='publish-reviewed':
        publish()
    elif action=='verify':
        verify()
    else:
        assert action in ('all','refs','fit','eval')
        with torch.cuda.stream(torch.cuda.Stream()):
            train,val = data()
            if action in ('all','refs'):
                references(train)
            if action in ('all','fit'):
                fit(train)
            if action in ('all','eval'):
                evaluate(val)


