import hashlib
import re
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT=Path(__file__).parent/'data'
MODEL=ROOT/'trocr'
PERSONAL=MODEL/'personal.pt'

def lines(im):
    gray=np.array(im.convert('L'))
    h,w=gray.shape
    k=max(2,w/190)
    diff=cv2.subtract(cv2.GaussianBlur(gray,(0,0),k),gray)
    for shape in [(1,max(30,w//20)),(max(60,h//6),1)]:
        diff=cv2.subtract(diff,cv2.morphologyEx(diff,cv2.MORPH_OPEN,np.ones(shape,np.uint8)))
    mask=(diff>27).astype('uint8')
    n,ids,stats,_=cv2.connectedComponentsWithStats(mask)
    keep=(stats[:,4]>=max(8,w//100)) & (stats[:,3]>=4)
    keep[0]=False
    mask=keep[ids]
    density=mask.sum(1)
    smooth=cv2.GaussianBlur(density.astype('float32')[:,None],(1,0),sigmaX=0,sigmaY=max(2,w/300)).ravel()
    active=smooth>max(3,w*.005)
    edges=np.flatnonzero(np.diff(np.r_[False,active,False])).reshape(-1,2)
    for a,b in edges:
        if b-a<max(6,w//140):continue
        peaks=[i for i in range(a,b) if smooth[i]==max(smooth[max(a,i-w//50):min(b,i+w//50+1)])]
        cuts=[a]
        for u,v in zip(peaks,peaks[1:]):
            j=u+smooth[u:v].argmin() if v>u else u
            if v-u>w/39 and smooth[j]<.64*min(smooth[u],smooth[v]):cuts.append(j)
        cuts.append(b)
        for u,v in zip(cuts,cuts[1:]):
            cols=mask[u:v].sum(0)
            xs=np.where(cols>=max(3,(v-u)*.055))[0]
            # Trim isolated ruling and dust outside the written line.
            groups=np.split(xs,np.where(np.diff(xs)>max(35,v-u))[0]+1)
            good=[part for part in groups if len(part)>=6 and cols[part].sum()>max(60,(v-u)*1.4)]
            if not good:continue
            xs=np.concatenate(good)
            if len(xs)<8:continue
            pad=max(4,(v-u)//12)
            left=max(0,xs.min()-pad);right=min(w,xs.max()+pad)
            top=max(0,u-pad);bottom=min(h,v+pad)
            patch=diff[top:bottom,left:right].astype(float)
            clean=255-np.clip((patch-15)*4.6,0,255).astype('uint8')
            yield (left,top,right,bottom),ImageOps.expand(Image.fromarray(clean),border=5,fill=255)

@lru_cache
def reader(personal=False):
    import torch
    import sentencepiece as sp
    from transformers import VisionEncoderDecoderModel
    torch.set_num_threads(3)
    model=VisionEncoderDecoderModel.from_pretrained(str(MODEL),local_files_only=True,weights_only=True).eval()
    if personal:
        weights=torch.load(PERSONAL,map_location='cpu',weights_only=True)
        expected={k for k,_ in model.named_parameters() if '.encoder_attn' in k}
        if not expected or set(weights)!=expected:
            raise ValueError("Invalid local OCR checkpoint. Select Original handwriting OCR.")
        model.load_state_dict(weights,strict=False)
    return model,sp.SentencePieceProcessor(model_file=str(MODEL/'sentencepiece.bpe.model'))

def recognize(images,personal=False):
    import torch
    model,sp=reader(personal)
    result=[]
    with torch.inference_mode():
        for i in range(0,len(images),4):
            pixels=np.stack([np.asarray(im.convert('RGB').resize((384,384),Image.Resampling.BICUBIC)) for im in images[i:i+4]])
            x=torch.tensor(pixels).permute(0,3,1,2).float()/127.5-1
            ids=model.generate(x,max_new_tokens=80,num_beams=3,use_cache=True,no_repeat_ngram_size=5)
            result.extend(sp.decode([j-1 for j in row if 4<=j<=sp.get_piece_size()]).strip() for row in ids.tolist())
    return result

def transcript_path(upload):
    key=hashlib.sha256(upload.read()).hexdigest()
    upload.seek(0)
    return ROOT/'reviewed'/(key+'.txt')

def segments(crop):
    """Keep isolated arrows out of the language decoder and limit horizontal compression."""
    ink=(np.asarray(crop)<155).astype('uint8')
    h,w=ink.shape
    _,labels,stats,_=cv2.connectedComponentsWithStats(ink)
    for idx,(x,y,width,height,area) in enumerate(stats[1:],1):
        if not (height>=max(8,h*.16) and 1.2*height<width<3*height
                and min(x,w-x-width)>h*.5 and area>width):continue
        component=labels[y:y+height,x:x+width]==idx
        yy,xx=np.nonzero(component)
        u=xx/(width-1)
        v=yy/(height-1)
        # Thin central shaft, upper and lower diagonals converging on the right.
        shaft=v[u<.5]
        if len(shaft)<width*.4 or np.mean(abs(shaft-.5)<.18)<.9:continue
        if not all(np.any((u>.38)&(u<.82)&side) for side in (v<.16,v>.84)):continue
        if not np.any((u>.88)&(abs(v-.5)<.15)):continue
        if np.mean((abs(v-.5)<.15)|((u>.38)&(abs(abs(v-.5)-(1-u)*1.25)<.19)))<.87:continue
        if np.any(ink[:,x:x+width].sum(0)-component.sum(0)>h*.04):continue
        return [crop.crop((0,0,x,h)),crop.crop((x+width,0,w,h))],' → '
    if w>13*h:
        blank=ink.sum(0)<max(3,round(h*.045))
        gaps=np.flatnonzero(np.diff(np.r_[False,blank,False])).reshape(-1,2)
        choices=[(b-a,(a+b)//2) for a,b in gaps if b-a>.3*h and .32*w<(a+b)/2<.68*w]
        if choices:
            _,mid=max(choices)
            return [crop.crop((0,0,mid,h)),crop.crop((mid,0,w,h))],' '
    return [crop],''

def handwritten(im,personal=False):
    from page_layout import layout
    crops=layout(im,lines)
    if not crops:return ''
    groups=[segments(crop) for _,crop,_ in crops]
    readings=iter(recognize([part for parts,_ in groups for part in parts],personal))
    texts=[sep.join(next(readings) for _ in parts) for parts,sep in groups]
    rows=[]
    previous=None
    for ((left,top,right,bottom),_,continuation),text in zip(crops,texts):
        if previous is not None and top-previous>.25*(bottom-top):
            rows.append('')
        text=re.sub(r"[_]{4,}", "", text).strip()
        text=re.sub(r'\s+([.,:;!?])',r'\1',text)
        if text.endswith('. "') and text.count('"')==1:text=text[:-2]
        if continuation and rows:
            rows[-1]+=" / "+text
        else:
            rows.append(text)
        previous=bottom
    return '\n'.join(rows).strip()

def group_boxes(result):
    # Fallback OCR often returns individual words in arbitrary order.
    rows=[]
    for points,text,*_ in sorted(result,key=lambda item:np.mean(np.asarray(item[0])[:,1])):
        x,y=np.asarray(points).T
        center=float(y.mean())
        height=float(np.ptp(y))
        if not rows or abs(center-rows[-1][0])>.56*max(height,rows[-1][1]):
            rows.append((center,height,[]))
        rows[-1][2].append((x.min(),text))
    return '\n'.join(' '.join(text for _,text in sorted(row)) for _,_,row in rows)
