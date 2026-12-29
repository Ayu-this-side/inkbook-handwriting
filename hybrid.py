import torch as t, numpy as np, cv2, random, json
from torch import nn
from pathlib import Path
from functools import lru_cache
t.set_num_threads(3)
ROOT=Path(__file__).parent
class Hybrid(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.emb=nn.Embedding(n+1,40,padding_idx=0)
        self.seq=nn.LSTM(40,64,batch_first=True,bidirectional=True)
        self.seed=nn.Linear(168,16*13*4)
        self.image=nn.Sequential(nn.Conv2d(16,24,3,padding=1),nn.SiLU(),
            nn.Conv2d(24,16,3,padding=1),nn.PixelShuffle(4))
    def forward(self,x):
        e=self.emb(x)
        packed=nn.utils.rnn.pack_padded_sequence(e,(x>0).sum(1).cpu(),batch_first=True,enforce_sorted=False)
        h,_=nn.utils.rnn.pad_packed_sequence(self.seq(packed)[0],batch_first=True,total_length=x.size(1))
        z=self.seed(t.cat([e[x>0],h[x>0]],1))
        return self.image(z.reshape(-1,16,13,4))[:,0,:49]

def ann(n):
    return nn.Sequential(nn.Embedding(n+1,32),nn.Flatten(),nn.Linear(96,192),nn.SiLU(),nn.Linear(192,256),nn.SiLU(),nn.Linear(256,784))
def inputs(words,chars):
    return nn.utils.rnn.pad_sequence([t.tensor([chars.index(c)+1 for c in w]) for w in words],batch_first=True)
def run(net,x):
    if isinstance(net,Hybrid) or getattr(net,"sequence_input",False): return net(x)
    pad=nn.functional.pad(x,(1,1))
    return net(t.stack([x,pad[:,:-2],pad[:,2:]],2)[x>0]).reshape(-1,49,16)
def fit(net,rows,chars,steps):
    x=inputs([w for w,g in rows],chars)
    y=t.zeros(*x.shape,49,16)
    y[x>0]=t.from_numpy(np.stack([cv2.resize(a,(16,49)) for w,gs in rows for a in gs])).float()/255
    opt=t.optim.AdamW(net.parameters(),lr=.003)
    weights=t.tensor([10. if len(w)==1 else 1. for w,g in rows])
    for step in range(steps):
        ix=t.multinomial(weights,48,replacement=True)
        batch=x[ix]
        out=run(net,batch)
        loss=nn.functional.binary_cross_entropy_with_logits(out,y[ix][batch>0])
        opt.zero_grad();loss.backward();opt.step()
        if step%250==0:print(type(net).__name__,step,round(loss.item(),4),flush=True)
    return net.eval()
def main():
    from alphabet import isolated
    t.manual_seed(51)
    glyph=dict(isolated());chars=''.join(glyph)
    rows=[]
    with np.load(ROOT/'aligned.npz') as f:
        for k in f.files:
            i,w,j=k.split('_')
            if j=='0':rows.append((w,[]))
            rows[-1][1].append(f[k])
    singles=[(c,[g]) for c,g in glyph.items()]
    vocab=sorted(set(w.lower() for w,g in rows))
    held=set(random.Random(51).sample(vocab,len(vocab)//5))
    train=[r for r in rows if r[0].lower() not in held]+singles
    test=[r for r in rows if r[0].lower() in held]
    print(len(rows),len(test),len(held),flush=True)
    x=inputs([w for w,g in test],chars)
    target=np.stack([cv2.resize(a,(16,49)) for w,gs in test for a in gs])/255
    results={'target':target,'words':[w for w,g in test]}
    for name,net in [('ANN',ann(len(chars))),('Hybrid',Hybrid(len(chars)))]:
        fit(net,train,chars,1000)
        with t.no_grad():results[name]=run(net,x).sigmoid().numpy()
    np.savez_compressed(ROOT/'benchmark.npz',**results)
    net=fit(Hybrid(len(chars)),rows+singles,chars,1200)
    t.save({'chars':chars,'state':net.state_dict()},ROOT/'data/hybrid.pt')
if __name__=='__main__':main()


@lru_cache
def loaded():
    d=t.load(ROOT/'data/hybrid.pt',map_location='cpu',weights_only=True)
    net=Hybrid(len(d['chars']))
    net.load_state_dict(d['state'])
    return net.eval(),d['chars']

@lru_cache(maxsize=512)
@t.inference_mode()
def decode(word):
    net,chars=loaded()
    return net(inputs([word],chars)).sigmoid().numpy()


