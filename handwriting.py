import numpy as np, re, cv2
from PIL import Image
from collections import defaultdict
from pathlib import Path
from functools import lru_cache

ROOT=Path(__file__).parent

@lru_cache
def model():
    with np.load(ROOT/'decoder.npz') as d:
        return dict(d)

@lru_cache(maxsize=4096)
def predict(c,left='',right=''):
    m=model()
    ids=['']+m['chars'].tolist()
    a=m['0.weight'][[ids.index(i) for i in (c,left,right)]].flatten()
    for layer in ('2','4','6'):
        a=np.einsum('ij,j->i',m[layer+'.weight'],a)+m[layer+'.bias']
        if layer!='6':a=a/(1+np.exp(-a.clip(-50,50)))
    return (1/(1+np.exp(-a.clip(-50,50)))).reshape(49,16)

@lru_cache
def load():
    bank=defaultdict(list)
    with np.load(ROOT/'natural.npz') as data:
        for key in data.files:
            w=key.split('_')[0]
            if key=='widths' or len(w)<2:continue
            g=data[key]
            if not any(c in "gjpqyfQ" for c in w):g[35:]=0
            if not any(c.isupper() or c in "bdfhijklt" for c in w):g[:11]=0
            g[:4]=0
            n,ids,stats,_=cv2.connectedComponentsWithStats((g>32).astype(np.uint8))
            for k in range(1,n):
                x,y,w0,h,area=stats[k]
                if area<3 or y+h<8 or y>32:g[ids==k]=0
            rows=np.where((g>85).sum(1)>max(1,g.shape[1]*.095))[0]
            if len(rows):
                shift=int(np.clip(30-rows[-1],-2,6))
                g=np.roll(g,shift,axis=0)
                if shift>0:g[:shift]=0
            bank[w].append(g)
        widths=dict(zip(model()['chars'],model()['width']))
        for c in widths:bank[c]=[]
    return bank,widths

@lru_cache
def anchors():
    from alphabet import isolated
    return {c:cv2.resize(g,(16,49)).astype(np.float32)/255 for c,g in isolated()}

@lru_cache
def replacements():
    path=ROOT/'data/letters/letters.npz'
    if not path.exists():return {}
    with np.load(path) as f:return dict(f)

def generate(token,rng,hybrid=False,tuned=False):
    widths=load()[1]
    if tuned:
        from tuned import decode as searched
        name = "hybrid" if hybrid is True else hybrid or "ann"
        def decode(text):
            return searched(name, text)
        context=decode(token)
    elif hybrid:
        from importlib import import_module
        name = "hybrid" if hybrid is True else hybrid
        if name not in ('ann', 'hybrid', 'cnn', 'rnn') or name == "ann":
            raise ValueError("Unknown sequence model")
        decode = import_module(name).decode
        context=decode(token)
    parts=[]
    for j,c in enumerate(token):
        a=decode(c)[0] if (hybrid or tuned) else predict(c)
        if len(token)>1:
            b=context[j] if (hybrid or tuned) else predict(c,token[j-1] if j else '',token[j+1:j+2])
            overlap=np.minimum(a,b).sum()/max(1,np.maximum(a,b).sum())
            if overlap>.32:a=.72*a+.28*b
        if tuned:
            # The weighted loss increases background probabilities. Use the original
            # alphabet as an ink prior and limit additions beyond its stroke edges.
            ref=replacements().get(c,anchors()[c]) if name in ("ann","hybrid") else anchors()[c]
            support=cv2.dilate(ref,np.ones((3,3),np.uint8))
            a=.65*ref+.35*np.clip((a-.12)/.84,0,1)*np.minimum(1,support+.18)
        width=widths[c]
        if tuned and name in ("ann","hybrid") and c in replacements():
            width=dict(t=15,s=13,b=14,r=18,p=12)[c]
        w=round(width*rng.uniform(2.84,3.12))
        g=cv2.resize(a,(w,147),interpolation=cv2.INTER_CUBIC)
        g=.56*g+.44*cv2.dilate(g,np.ones((3,3),np.uint8))
        g[:9]=0
        g=np.sqrt(np.maximum(g-(.036 if tuned else .012),0))
        g=np.roll(g,rng.randint(-2,2),axis=0)
        parts.append(np.clip((g-.025)*410,0,255).astype('uint8'))
        parts.append(np.zeros((147,rng.randint(2,4)),np.uint8))
    return np.hstack(parts)

def render(word,rng,hybrid=False,tuned=False):
    bank,_=load()
    result=[]
    for token in re.findall('[a-zA-Z]+|.',word):
        if bank.get(token) and not (tuned and hybrid in (False,True,"hybrid","ann") and any(c in replacements() for c in token)):
            g=rng.choice(bank[token])
            result.append(cv2.resize(g,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
        else:
            result.append(generate(token,rng,hybrid,tuned))
    return Image.fromarray(np.hstack(result))
