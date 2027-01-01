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

@lru_cache
def spacing():
    path=ROOT/"data/spacing_refs.npz"
    if not path.exists():return {}
    import string
    with np.load(path) as refs:
        words=refs.files
        x=np.array([[w.count(c) for c in string.ascii_letters] for w in words],float)
        # Normalize the photo to the output baseline scale. Regularize rare letters.
        y=np.array([refs[w].shape[1]*1.18+4*(len(w)-1) for w in words])
    prior=np.array([3*dict(t=15,s=13,b=14,r=18,p=12).get(c,load()[1][c]) for c in string.ascii_letters])
    advances=np.linalg.solve(x.T@x+2*np.eye(len(prior)),x.T@y+2*prior)
    return dict(zip(string.ascii_letters, np.clip(advances/prior,.78,1.24)))

def join_masks(parts, gap):
    """Join masks with pixel spacing, combining overlapping ink by opacity."""
    starts = [0]
    for left, right in zip(parts, parts[1:]):
        shift = max(gap, -min(left.shape[1], right.shape[1]) // 3)
        starts.append(starts[-1] + left.shape[1] + shift)
    result = np.zeros((147, starts[-1] + parts[-1].shape[1]), np.uint8)
    for start, part in zip(starts, parts):
        area = result[:, start:start + part.shape[1]]
        np.maximum(area, part, out=area)
    return result


def space_sample(mask, token, gap):
    """Split a saved word near low-ink columns without stretching the strokes."""
    if not gap or len(token) < 2:
        return mask
    width = mask.shape[1]
    advances = np.array([load()[1][c] for c in token])
    centers = np.cumsum(advances)[:-1] * width / advances.sum()
    density = mask.sum(axis=0) / 255
    cuts = []
    for i, center in enumerate(centers):
        radius = min(10, int(.36 * min(advances[i:i+2]) * width / advances.sum()))
        xs = np.arange(max(1, int(center)-radius), min(width, int(center)+radius+1))
        if xs.size:
            cuts.append(int(xs[np.argmin(density[xs] + .12*(xs-center)**2)]))
    return join_masks(np.split(mask, sorted(set(cuts)), axis=1), gap)


def typeset(parts,token,tracking=0):
    result=parts[0]
    for j,right in enumerate(parts[1:],1):
        if not (token[j-1].islower() and token[j].islower()):
            result=join_masks([result,right],2+tracking)
            continue
        # Keep the body of each letter intact, joining only near the writing line.
        left=result
        band=slice(73,96)
        ly,lx=np.where(left[band]>90)
        ry,rx=np.where(right[band]>90)
        overlap=min(4,right.shape[1]//6,left.shape[1]//6) + min(-tracking,right.shape[1]//5,left.shape[1]//5)
        # Leave room for the open c and the upper loop of g before the next stem.
        if token[j-1] in 'cg' and token[j-1] in replacements():
            overlap-=6
        overlap-=tracking if tracking>0 else 0
        result=np.pad(left,((0,0),(0,right.shape[1]-overlap)))
        start=left.shape[1]-overlap
        result[:,start:]=np.maximum(result[:,start:],right)
        if tracking<=0 and len(lx) and len(rx):
            l=np.argmax(lx+.17*ly)
            r=np.argmin(rx-.17*ry)
            dx=start+rx[r]-lx[l]
            if 0<dx<11 and abs(ry[r]-ly[l])<9:
                cv2.line(result,(int(lx[l]),73+int(ly[l])),(start+int(rx[r]),73+int(ry[r])),185,2,cv2.LINE_AA)
    return result

def generate(token,rng,hybrid=False,tuned=False,tracking=0):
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
    factors=spacing() if len(token)>1 else {}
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
            ref=replacements().get(c,anchors()[c])
            support=cv2.dilate(ref,np.ones((3,3),np.uint8))
            a=.65*ref+.35*np.clip((a-.12)/.84,0,1)*np.minimum(1,support+.18)
        width=widths[c]
        if tuned and c in replacements():
            width=dict(t=15,s=13,b=14,r=18,p=12,d=16,y=11,c=13,g=12,O=18)[c]
        w=round(width*rng.uniform(2.84,3.12)*factors.get(c,1))
        g=cv2.resize(a,(w,147),interpolation=cv2.INTER_CUBIC)
        if not factors:g=.56*g+.44*cv2.dilate(g,np.ones((3,3),np.uint8))
        g[:9]=0
        g=np.maximum(g-(.036 if tuned else .012),0)**(.70 if factors else .5)
        g=np.roll(g,rng.randint(-2,2),axis=0)
        parts.append(np.clip((g-.025)*410,0,255).astype('uint8'))
        gap=rng.randint(2,4)
        if not factors and not tracking:parts.append(np.zeros((147,gap),np.uint8))
    if factors:
        return typeset(parts,token,tracking)
    return join_masks(parts,3+tracking) if tracking else np.hstack(parts)

def render(word,rng,hybrid=False,tuned=False,tracking=0):
    bank,_=load()
    result=[]
    for token in re.findall('[a-zA-Z]+|.',word):
        if bank.get(token) and not (tuned and len(token)<=2) and not (tuned and any(c in replacements() for c in token)):
            g=rng.choice(bank[token])
            result.append(space_sample(cv2.resize(g,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC),token,tracking))
        else:
            result.append(generate(token,rng,hybrid,tuned,tracking))
    return Image.fromarray(join_masks(result,tracking))


DEFAULT_SMOOTHNESS = 55


def _soften(mask, amount):
    """Round uneven ink contours without moving the word or blurring the paper."""
    if not amount:
        return mask
    strength=amount/100
    alpha=np.asarray(mask,dtype=np.float32)/255
    # Smooth the contour, then restore contrast around the pen edge.
    soft=cv2.GaussianBlur(alpha,(0,0),.45+1.55*strength,borderType=cv2.BORDER_CONSTANT)
    rounded=np.clip((soft-.38)*1.85+.38,0,1)
    # Keep hairlines and small dots that a hard threshold would erase.
    rounded=np.maximum(rounded,soft*.32)
    blend=min(1,strength*1.75)
    out=alpha*(1-blend)+rounded*blend
    return Image.fromarray(np.rint(out*255).astype(np.uint8))


def _rounded_contours(mask, radius):
    """Smooth closed pen outlines along their length, including inner loops."""
    padded = np.pad(np.asarray(mask), 12)
    blurred = cv2.GaussianBlur(padded, (0, 0), 1.2)
    contours, _ = cv2.findContours((blurred > 82).astype(np.uint8),
                                   cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    canvas = np.zeros((padded.shape[0]*3, padded.shape[1]*3), np.uint8)
    loops = []
    for contour in contours:
        if len(contour) < 7:
            continue
        points = contour[:, 0].astype(np.float32)
        sigma = min(radius, len(points)/14)
        offsets = np.arange(-int(sigma*3), int(sigma*3)+1)
        weights = np.exp(-.5*(offsets/sigma)**2)
        weights /= weights.sum()
        curve = sum(np.roll(points, shift, axis=0)*weight
                    for weight, shift in zip(weights, offsets))
        loops.append(np.rint((curve+.5)*3-1).astype(np.int32))
    if not loops:
        return mask
    cv2.fillPoly(canvas, loops, 231, lineType=cv2.LINE_AA)
    canvas = cv2.erode(canvas, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    reduced = cv2.resize(canvas, padded.shape[::-1], interpolation=cv2.INTER_AREA)
    return Image.fromarray(reduced[12:-12, 12:-12])


def smooth_strokes(mask, amount=DEFAULT_SMOOTHNESS):
    """Option D at the default, with a continuous transition on either side."""
    if not amount:
        return mask
    low = min(1., amount/DEFAULT_SMOOTHNESS)
    high = max(0., (amount-DEFAULT_SMOOTHNESS)/(100-DEFAULT_SMOOTHNESS))
    soft = _soften(mask, 100*low)
    contours = _rounded_contours(mask, 1+low+1.6*high)
    return Image.blend(soft, contours, .46*low+.42*high)
