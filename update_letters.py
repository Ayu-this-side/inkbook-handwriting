import json
import cv2,numpy as np
from pathlib import Path
from hybrid import inputs,run,t
from tuned import load

def main():
    out=Path('data/letters')
    out.mkdir(exist_ok=True)
    im=cv2.imread('data/letter_update.png')
    if im is None: raise FileNotFoundError("Expected data/letter_update.png")
    gray=im[:,:,2]
    diff=cv2.subtract(cv2.GaussianBlur(gray,(0,0),9),gray)
    ink=np.clip((diff.astype(float)-21)*2.8,0,255).astype('uint8')
    spec=json.loads(Path("data/letter_boxes.json").read_text())
    rows=[]
    for c,(base,boxes) in spec.items():
     for l,r,w,j in boxes:
        if w[j]!=c: raise ValueError(f"Check the letter index in {w}")
        crop=ink[base-68:base+(49 if c=='p' else 12),l:r]
        y,x=np.where(crop>70)
        if not len(x): raise ValueError(f"No ink detected for {w}")
        g=crop[y.min():y.max()+1,x.min():x.max()+1]
        h={'t':21,'s':17,'b':22,'r':16,'p':30}[c]
        top=30-h+(11 if c=='p' else 0)
        mask=np.zeros((49,16),np.float32)
        mask[top:top+h]=cv2.resize(g,(16,h),interpolation=cv2.INTER_AREA)/255
        rows.append((w,j,mask))
    np.savez_compressed(out/'letters.npz',**{w:g for w,j,g in rows if len(w)==1})
    for name in ('ann','hybrid'):
        net,chars=load(name,original=True)
        net.requires_grad_(False)
        emb=(net[0] if name=='ann' else net.emb).weight
        orig=emb.detach().clone()
        emb.requires_grad_(True)
        x=inputs([w for w,j,g in rows],chars)
        idx=t.tensor(np.cumsum([0]+[len(w) for w,j,g in rows[:-1]])+[j for w,j,g in rows])
        y=t.tensor(np.stack([g for w,j,g in rows]))
        wt=t.tensor([4. if len(w)==1 else 1. for w,j,g in rows])
        opt=t.optim.Adam([emb],lr=.035)
        active=t.zeros_like(emb)
        active[[chars.index(c)+1 for c in spec]]=1
        for step in range(101):
            logits=run(net,x)[idx]
            loss=(t.nn.functional.binary_cross_entropy_with_logits(logits,y,reduction='none').mean((1,2))*wt).mean()
            if step in (0,100):print(name,step,loss.item())
            if step==100:break
            opt.zero_grad();loss.backward();emb.grad.mul_(active);opt.step()
        assert t.equal(emb[active==0],orig[active==0])
        t.save(dict(chars=chars,state=net.state_dict()),out/(name+'.pt'))

if __name__=="__main__":
    main()
