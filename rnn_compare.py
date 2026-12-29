import numpy as np
from PIL import Image,ImageDraw,ImageFont
d=dict(np.load('benchmark.npz'))
models={'Your sample':d['target'],'ANN':d['ANN'],'RNN':np.load('data/rnn_eval.npy'),'CNN':np.load('data/cnn_eval.npy'),'CNN + LSTM':d['Hybrid']}
page=Image.new('RGB',(1440,630),'white')
draw=ImageDraw.Draw(page)
def label(x,y,s,size=16):draw.text((x,y),s,font=ImageFont.truetype('arial.ttf',size),fill='#1b384b')
label(20,15,'Unseen words   /   Raw model predictions',24)
y=d['target']
for i,(name,a) in enumerate(models.items()):
    assert a.shape==y.shape and np.isfinite(a).all()
    print(name,abs(a-y).mean(),((a-y)**2).mean(),2*((a>.5)&(y>.5)).sum()/((a>.5).sum()+(y>.5).sum()))
    x=132+i*162
    if name=='RNN':draw.rectangle((x-9,57,x+145,620),fill='#eaf7f3')
    label(x,68,name)
    seen=set()
    start=0
    for w in d['words']:
        stop=start+len(w)
        if 4<=len(w)<=8 and w not in seen and len(seen)<8:
            yp=105+len(seen)*65
            if not i:label(18,yp+15,w)
            mask=Image.fromarray(np.clip(np.hstack(a[start:stop])*255,0,255).astype('uint8'))
            page.paste('#142e60',(x,yp,x+mask.width,yp+49),mask)
            seen.add(w)
        start=stop
page.save('RNN-comparison.png')
