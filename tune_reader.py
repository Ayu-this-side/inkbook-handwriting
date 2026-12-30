"""Cache local TrOCR encoder features and tune the decoder on reviewed line pairs."""
from pathlib import Path
import random, argparse, json
import torch
import numpy as np
from PIL import Image
import notebook_ocr as ocr
root=Path('data/friend')
test={3,12,18,25,28}
dev={2,15,23}

def prepare(source):
    import pymupdf
    if root.exists() and any(root.iterdir()):
        raise ValueError("Choose a fresh directory to avoid mixing cached features.")
    root.mkdir(parents=True,exist_ok=True)
    with pymupdf.open(source) as doc:
        for i,page in enumerate(doc,1):
            if 4<=i<=9:continue
            z=1400/page.rect.width
            image=page.get_pixmap(matrix=pymupdf.Matrix(z,z),colorspace=pymupdf.csGRAY).pil_image()
            for j,(_,crop) in enumerate(ocr.lines(image)):
                crop.save(root/f'{i}_{j}.png')


def cache():
    files=sorted(root.glob('*_*.png'),key=lambda p:tuple(map(int,p.stem.split('_'))))
    files=[p for p in files if not p.with_suffix('.pt').exists()]
    with torch.no_grad():
        for i in range(0,len(files),6):
            batch=files[i:i+6]
            x=np.stack([np.asarray(Image.open(p).convert('RGB').resize((384,384),Image.Resampling.BICUBIC)) for p in batch])
            hidden=model.encoder(pixel_values=torch.tensor(x).permute(0,3,1,2).float()/127.5-1).last_hidden_state
            for p,h in zip(batch,hidden):torch.save(h.half().clone(),p.with_suffix('.pt'))
            print(i,len(files),flush=True)


def pairs():
    samples={}
    for line in (root/'transcripts.txt').read_text(encoding='utf-8-sig').splitlines():
        key,words=line.split(' ',1)
        page,start=map(int,key.split(':'))
        for i,text in enumerate(words.split('|'),start):
            k=(page,i)
            if not text.strip() or k in samples or not (root/f'{page}_{i}.png').is_file():
                raise ValueError(f"Empty, duplicate or missing crop at {k}")
            samples[k]=text
    return samples

def distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        new=[i]
        for j,y in enumerate(b,1):
            new.append(min(row[j]+1,new[-1]+1,row[j-1]+(x!=y)))
        row=new
    return row[-1]

def run():
    from transformers.modeling_outputs import BaseModelOutput

    samples=pairs()
    train=[k for k in samples if k[0] not in dev|test]
    valid=[k for k in samples if k[0] in dev]
    held=[k for k in samples if k[0] in test]
    if not train or not valid or not held or dev & test:
        raise ValueError("Use separate, nonempty training, validation and test page sets.")
    print('train validation test',len(train),len(valid),len(held))
    def features(keys):
        def read(k):
            file=root/('%s_%s.pt'%k)
            return torch.load(file,weights_only=True).float()
        return torch.stack([read(k) for k in keys])
    def batches(keys):
        for i in range(0,len(keys),6):yield keys[i:i+6]
    def loss(keys):
        labels=[torch.tensor([i+1 for i in sp.encode(samples[k])]+[2]) for k in keys]
        y=torch.nn.utils.rnn.pad_sequence(labels,batch_first=True,padding_value=-100)
        x=torch.full_like(y,2)
        x[:,1:]=y[:,:-1].masked_fill(y[:,:-1]==-100,1)
        logits=model.decoder(input_ids=x,encoder_hidden_states=features(keys),use_cache=False).logits
        return torch.nn.functional.cross_entropy(logits.flatten(0,1),y.flatten())
    @torch.no_grad()
    def validate():
        model.eval()
        return sum(loss(batch).item()*len(batch) for batch in batches(valid))/len(valid)
    @torch.inference_mode()
    def measure(name):
        model.eval()
        out=[]
        for batch in batches(held):
            enc=BaseModelOutput(last_hidden_state=features(batch))
            ids=model.generate(encoder_outputs=enc,max_new_tokens=80,num_beams=3,use_cache=True,no_repeat_ngram_size=5)
            for key,row in zip(batch,ids.tolist()):
                text=sp.decode([i-1 for i in row if 4<=i<=sp.get_piece_size()]).strip()
                out.append((key,samples[key],text))
        (root/(name+'.json')).write_text(json.dumps(out,indent=2),encoding='utf8')
        for metric,unit in [('CER',list),('WER',str.split)]:
            errors=sum(distance(unit(a),unit(b)) for _,a,b in out)
            total=sum(len(unit(a)) for _,a,b in out)
            print(name,metric,errors,total,errors/total)
    params={k:v for k,v in model.named_parameters() if '.encoder_attn' in k}
    for k,v in model.named_parameters():v.requires_grad_(k in params)
    opt=torch.optim.AdamW(params.values(),lr=5e-5)
    rng=random.Random(42)
    original={k:v.detach().clone() for k,v in params.items()}
    best=validate()
    print('baseline validation',best)
    checkpoint=root/'candidate.pt'
    if checkpoint.exists():
        raise FileExistsError("Use a new training folder to preserve the previous candidate.")
    selected=0
    for epoch in range(1,6):
        rng.shuffle(train)
        model.decoder.train()
        total=0.
        for batch in batches(train):
            opt.zero_grad(set_to_none=True)
            value=loss(batch)
            value.backward()
            torch.nn.utils.clip_grad_norm_(params.values(),1.)
            opt.step()
            total+=value.item()*len(batch)
        score=validate()
        print(epoch,total/len(train),score)
        if score<best:
            best,selected=score,epoch
            torch.save({k:v.detach().cpu() for k,v in params.items()},checkpoint)
        if epoch-selected>=2:break
    print('selected epoch',selected)
    del opt
    model.load_state_dict(original,strict=False)
    measure('baseline')
    if selected:
        model.load_state_dict(torch.load(checkpoint,weights_only=True),strict=False)
        measure('adapted')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','cache','train'])
    parser.add_argument('--pdf',type=Path)
    parser.add_argument('--folder',type=Path,default=root)
    args=parser.parse_args()
    root=args.folder
    if args.stage=='prepare':
        if not args.pdf:parser.error('--pdf is required for prepare')
        prepare(args.pdf)
    else:
        torch.manual_seed(42)
        model,sp=ocr.reader()
        if args.stage=='cache':cache()
        else:run()
