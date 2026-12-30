import cv2
import numpy as np
from PIL import Image

def flatten(im):
    gray=np.array(im.convert('L'))
    h,w=gray.shape
    if w<500 or h<w*.8:return im,[],[]
    dark=cv2.subtract(cv2.GaussianBlur(gray,(0,0),w/170),gray)
    # Track near-horizontal ruling using narrow vertical strips.
    step=w//40
    xs=np.arange(step//2,w,step)
    scores=[]
    for x in xs:
        strip=dark[:,max(0,x-step//2):x+step//2]
        scores.append(np.percentile(strip,64,axis=1))
    scores=np.array(scores)
    center=len(xs)//2
    profile=scores[center-2:center+3].mean(0)
    peaks=np.flatnonzero((profile>23)&(profile==cv2.dilate(profile[:,None],np.ones((w//34,1),np.uint8)).ravel()))
    if len(peaks)<9:return im,[],[]
    gaps=np.diff(peaks)
    gaps=gaps[(gaps>w/37)&(gaps<w/14)]
    if len(gaps)<7:return im,[],[]
    pitch=np.median(gaps)
    # Reject grids and diagrams without regular notebook spacing.
    if np.count_nonzero(abs(np.diff(peaks)-pitch)<.18*pitch)<max(7,len(peaks)*.45):
        return im,[],[]
    paths=np.zeros((len(xs),len(peaks)),float)
    paths[center]=peaks
    for sign in (1,-1):
        for j in range(center+sign,len(xs) if sign>0 else -1,sign):
            prev=paths[j-sign]
            dy=np.arange(-int(pitch*.22),int(pitch*.22)+1)
            score=scores[j,np.clip(prev.astype(int)[:,None]+dy,0,h-1)]
            delta=dy[(score-abs(dy)*2).argmax(1)]
            paths[j]=prev+np.median(delta)
    off=paths[:,0]-peaks[0]
    if np.ptp(off)<2:off[:]=0
    shift=np.interp(np.arange(w),xs,off)
    yy,xx=np.indices((h,w),dtype=np.float32)
    flat=cv2.remap(gray,xx,yy+shift.astype('float32'),cv2.INTER_LINEAR,borderValue=255)
    return Image.fromarray(flat),peaks,off

def layout(im,detector):
    flat,peaks,off=flatten(im)
    if not len(peaks):return [(b,c,False) for b,c in detector(im)]
    a=np.array(flat)
    h,w=a.shape
    pitch=int(np.median(np.diff(peaks)))
    # Locate borders even where ink intersects them.
    ink=(cv2.subtract(cv2.GaussianBlur(a,(0,0),w/180),a)>32).astype('uint8')
    vertical=cv2.morphologyEx(cv2.dilate(ink,np.ones((5,7),np.uint8)),cv2.MORPH_OPEN,np.ones((max(42,pitch*2),1),np.uint8))
    coverage=vertical.sum(0)
    xs=np.where(coverage>h*.15)[0]
    groups=[g for g in np.split(xs,np.where(np.diff(xs)>w*.025)[0]+1) if len(g)]
    margins=[g for g in groups if .06*w<g.mean()<.35*w]
    if margins and margins[-1].mean()>w*.22 and len(margins)>1:
        a[:,:int(margins[0].mean()+w*.018)]=255
    if peaks[0]<.23*h and peaks[0]>.06*h:
        a[:max(0,peaks[0]-pitch//2)]=255
    dividers=[]
    for g in groups:
        if w*.35<g.mean()<w*.8:
            ys=np.nonzero(vertical[:,g].sum(1))[0]
            dividers.append((int(g.mean()),ys.min(),ys.max()))
    a[vertical>0]=255
    # Suppress page ruling and trim thin debris outside text.
    horizontal=cv2.morphologyEx(cv2.dilate(ink,np.ones((3,1),np.uint8)),cv2.MORPH_OPEN,np.ones((1,w//22),np.uint8))
    # Retain crossings where the stroke continues above and below the rule.
    nearby=cv2.dilate(ink,np.ones((1,5),np.uint8))
    cross=np.roll(nearby,4,axis=0)&np.roll(nearby,-4,axis=0)
    a[(horizontal>0)&(cross==0)]=255
    rows=[]
    for b,c in detector(Image.fromarray(a)):
        l,t,r,y=b
        mark=np.asarray(c)<175
        col=mark.sum(0)>max(3,pitch*.08)
        runs=np.where(col)[0]
        runs=[g for g in np.split(runs,np.where(np.diff(runs)>pitch*.72)[0]+1) if len(g)>pitch*.22]
        if not runs or col.sum()<pitch*.55:continue
        x1=max(0,runs[0].min()-9);x2=min(c.width,runs[-1].max()+10)
        if x2-x1<w*.1 and (y<h*.15 or t>h*.9):continue
        cut=[x for x,u,v in dividers if u-pitch*.4<(t+y)/2<v+pitch*.4 and l<x<r]
        rows.append((b,c,x1,x2,cut))
    # Borderless tables have repeated column starts after conspicuous gaps.
    starts=[]
    for j,((l,t,r,y),c,x1,x2,cut) in enumerate(rows):
        cols=np.where((np.asarray(c)<175).sum(0)>pitch*.09)[0]
        for u,v in zip(cols,cols[1:]):
            if v-u>pitch*1.4 and u-x1>pitch and x2-v>pitch and .4*w<l+v<.8*w:
                starts.append((j,l+v-5,l+(u+v)//2-5))
    inferred={}
    for j,x,mid in starts:
        cluster=[(k,m) for k,z,m in starts if abs(z-x)<pitch*.45 and abs(k-j)<=4]
        if len(set(k for k,m in cluster))>=3:
            inferred.update(cluster)
    result=[]
    for j,(b,c,x1,x2,cut) in enumerate(rows):
        l,t,r,y=b
        cuts=cut or ([inferred[j]] if j in inferred else [])
        edges=[x1]+[x-l+5 for x in cuts if x1+pitch<x-l+5<x2-pitch]+[x2]
        if len(edges)>2:
            cells=[]
            for start,end in zip(edges,edges[1:]):
                cell=c.crop((start,0,end,c.height))
                pos=np.where((np.asarray(cell)<175).sum(0)>pitch*.08)[0]
                if len(pos)<pitch*.5:continue
                cell=cell.crop((max(0,pos.min()-8),0,min(cell.width,pos.max()+9),cell.height))
                cells.append((b,cell,bool(cells)))
            if cells:
                result.extend(cells)
                continue
        result.append((b,c.crop((x1,0,x2,c.height)),False))
    return result
