import argparse, json
import cv2,numpy as np
from pathlib import Path
from hybrid import inputs,run,t
from tuned import load

def main():
    parser=argparse.ArgumentParser(description="Update selected case-sensitive embeddings, keeping prior custom letters.")
    parser.add_argument("--faint",action="store_true",help="Suppress notebook ruling and normalize faint ink per crop")
    parser.add_argument("--image",default="data/letter_update.png")
    parser.add_argument("--boxes",type=Path,default=Path("data/letter_boxes.json"))
    parser.add_argument("--output",type=Path,default=Path("data/letters"))
    args=parser.parse_args()
    out=args.output
    out.mkdir(exist_ok=True)
    im=cv2.imread(args.image)
    if im is None: raise FileNotFoundError(args.image)
    gray=im[:,:,2]
    diff=cv2.subtract(cv2.GaussianBlur(gray,(0,0),9),gray)
    ink=np.clip((diff.astype(float)-21)*2.8,0,255).astype('uint8')
    if args.faint:
        rule=cv2.morphologyEx(diff,cv2.MORPH_OPEN,np.ones((1,48),np.uint8))
        ink=cv2.subtract(diff,rule)
    spec=json.loads(args.boxes.read_text(encoding="utf-8-sig"))
    rows=[]
    for c,(base,boxes) in spec.items():
     if not any(box[2]==c for box in boxes):
        raise ValueError(f"Missing isolated example for {c}")
     for l,r,w,j,*override in boxes:
        baseline=override[0] if override else base
        if w[j]!=c: raise ValueError(f"Check the letter index in {w}")
        above=80 if c in 'dO' else 68
        below={'g':87,'y':82,'p':49}.get(c,12)
        crop=ink[max(0,baseline-above):baseline+below,l:r]
        if args.faint:
            peak=max(15,np.percentile(crop,99))
            crop=np.clip((crop.astype(float)-.24*peak)*255/(.66*peak),0,255).astype('uint8')
        y,x=np.where(crop>70)
        if not len(x): raise ValueError(f"No ink detected for {w}")
        g=crop[y.min():y.max()+1,x.min():x.max()+1]
        h={'t':21,'s':17,'b':22,'r':16,'p':30,'d':22,'y':33,'c':15,'g':32,'O':23}[c]
        top=30-h+{'p':11,'y':18,'g':18}.get(c,0)
        mask=np.zeros((49,16),np.float32)
        mask[top:top+h]=cv2.resize(g,(16,h),interpolation=cv2.INTER_AREA)/255
        rows.append((w,j,mask))
    prior=Path('data/letters/letters.npz')
    masks={}
    if prior.exists():
        with np.load(prior) as saved:
            masks.update(saved)
    masks.update({w:g for w,j,g in rows if len(w)==1})
    for name in ('ann','hybrid','cnn','rnn'):
        net,chars=load(name)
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

    np.savez_compressed(out/'letters.npz',**masks)

if __name__=="__main__":
    main()
