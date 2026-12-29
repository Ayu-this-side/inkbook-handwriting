"""Local CPU search. Run from the project root after hybrid.py."""
import json, hashlib, random, time
from pathlib import Path
import torch as t, numpy as np, cv2
from hybrid import ann, Hybrid, inputs, run
from cnn import CNN
from rnn import RNN
from alphabet import isolated

out=Path('data/search')
out.mkdir(exist_ok=True,parents=True)
seed=152
t.set_num_threads(3)
t.use_deterministic_algorithms(True)
models={'ann':ann,'rnn':RNN,'cnn':CNN,'hybrid':Hybrid}
glyph=dict(isolated())
chars=''.join(glyph)
rows=[]
with np.load('aligned.npz') as d:
    for key in d.files:
        i,w,j=key.split('_')
        if j=='0':rows.append((w,[]))
        rows[-1][1].append(d[key])
singles=[(c,[a]) for c,a in glyph.items()]
testwords=set(w.lower() for w in np.load('benchmark.npz')['words'].tolist())
vocab={w.lower() for w,_ in rows}
valwords=set(random.Random(seed).sample(sorted(vocab-testwords),30))
assert not valwords & testwords
def pack(records):
    x=inputs([w for w,g in records],chars)
    y=t.zeros(*x.shape,49,16)
    y[x>0]=t.from_numpy(np.stack([cv2.resize(a,(16,49)) for w,gs in records for a in gs])).float()/255
    return x,y
def subset(words,train=False):
    return pack([r for r in rows if r[0].lower() in words]+(singles if train else []))
train=subset(vocab-valwords-testwords,True)
valid=subset(valwords)
test=subset(testwords)
np.testing.assert_allclose(test[1][test[0]>0].numpy(),np.load('benchmark.npz')['target'],atol=1e-7)

def metrics(p,y):
    a,b=p>.5,y>.5
    dice=float(2*(a&b).sum()/(a.sum()+b.sum()))
    mae=float((p-y).abs().mean())
    ratio=float(a.sum()/b.sum())
    return dict(dice=dice,mae=mae,mse=float((p-y).square().mean()),ink_ratio=ratio,
                score=dice-.05*abs(1-ratio)-.5*mae)
def fit(name,dataset,config,steps,validation=None):
    t.manual_seed(seed)
    net=models[name](len(chars))
    lr,iso,ink=config
    x,y=dataset
    weights=t.where((x>0).sum(1)==1,float(iso),1.)
    opt=t.optim.AdamW(net.parameters(),lr=lr)
    hist=[]
    for step in range(1,steps+1):
        ix=t.multinomial(weights,48,replacement=True)
        batch=x[ix]
        logits=run(net,batch)
        loss=t.nn.functional.binary_cross_entropy_with_logits(logits,y[ix][batch>0],pos_weight=t.tensor(float(ink)))
        opt.zero_grad();loss.backward();opt.step()
        if validation and step in (200,400,600):
            p,m=evaluate(net,validation)
            hist.append(dict(config=config,steps=step,**m))
    return net,hist
@t.no_grad()
def evaluate(net,dataset):
    x,y=dataset
    p=run(net.eval(),x).sigmoid()
    net.train()
    return p,metrics(p,y[x>0])

def main():
    import itertools
    grid=list(itertools.product([.0015,.003,.005,.007],[2,5,10],[1.25,1.75,2.5,3.5]))
    configs=[(.003,10,1)]+random.Random(seed).sample(grid,5)
    report=dict(seed=seed,torch=str(t.__version__),configs=configs,validation=sorted(valwords),test=sorted(testwords),
                hashes={k:hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in ['aligned.npz','benchmark.npz','data/alphabet.png']},models={})
    print(configs,train[0].shape,valid[0].shape,flush=True)
    for name in models:
        history=[]
        for config in configs:
            net,hist=fit(name,train,config,600,valid)
            history+=hist
            print(name,config,round(max(r['score'] for r in hist),4),flush=True)
        best=max(history,key=lambda r:r['score'])
        report['models'][name]=dict(history=history,best=best)
        (out/'search.json').write_text(json.dumps(report,indent=2))
    # Lock all choices before test evaluation. Refit on all development words.
    dev=subset(vocab-testwords,True)
    for name,info in report['models'].items():
        best=info['best']
        for key,cfg,steps in [('baseline',configs[0],1000),('selected',best['config'],best['steps'])]:
            net,_=fit(name,dev,cfg,steps)
            p,m=evaluate(net,test)
            np.save(out/f'{name}_{key}.npy',p.numpy())
            info[key]=m
            print(name,key,m,flush=True)
        net,_=fit(name,pack(rows+singles),best['config'],best['steps'])
        t.save(dict(chars=chars,state=net.state_dict()),out/f'{name}.pt')
        (out/'results.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
