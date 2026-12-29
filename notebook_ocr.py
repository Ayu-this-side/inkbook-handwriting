import hashlib
import re
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT=Path(__file__).parent/'data'
MODEL=ROOT/'trocr'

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
def reader():
    import torch
    import sentencepiece as sp
    from transformers import VisionEncoderDecoderModel
    torch.set_num_threads(3)
    model=VisionEncoderDecoderModel.from_pretrained(str(MODEL),local_files_only=True,weights_only=True).eval()
    return model,sp.SentencePieceProcessor(model_file=str(MODEL/'sentencepiece.bpe.model'))

def recognize(images):
    import torch
    model,sp=reader()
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

def handwritten(im):
    crops=list(lines(im))
    if not crops:return ''
    texts=recognize([crop for _,crop in crops])
    rows=[]
    previous=None
    for ((left,top,right,bottom),_),text in zip(crops,texts):
        if previous is not None and top-previous>.25*(bottom-top):
            rows.append('')
        rows.append(re.sub(r"[_]{4,}", "", text).strip())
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
