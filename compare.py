import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import random
import handwriting
def report():
    d=dict(np.load('benchmark.npz'))
    y=d['target']
    print(len(y),d['words'])
    for name in ['ANN','Hybrid']:
        a=d[name]
        print(name,'MAE',abs(a-y).mean(),'MSE',((a-y)**2).mean(),'Dice',2*((a>.5)&(y>.5)).sum()/((a>.5).sum()+(y>.5).sum()))
    page=Image.new('RGB',(1050,710),'white')
    draw=ImageDraw.Draw(page)
    font=ImageFont.truetype('arial.ttf',19)
    def label(x,y,s):draw.text((x,y),s,font=font,fill='#223953')
    def paste(a,x,y):
        ink=Image.fromarray(np.clip(a*255,0,255).astype('uint8'))
        page.paste('#172f67',(x,y,x+ink.width,y+ink.height),ink)
    for x,title in zip([25,200,490,780],['Held-out word','Your writing','ANN','CNN + LSTM']):label(x,18,title)
    start=0
    seen=set()
    for w in d['words']:
        stop=start+len(w)
        if 4<=len(w)<=8 and w not in seen and len(seen)<6:
            yp=58+len(seen)*62
            label(25,yp+10,w)
            for x,k in zip([200,490,780],['target','ANN','Hybrid']):
                a=np.hstack(d[k][start:stop])
                paste(a,x,yp)
            seen.add(w)
        start=stop
    draw.line((25,441,1020,441),fill='#abbccd')
    label(25,457,'Full models   /   New text with whole-word lookup disabled')
    for i,h in enumerate([False,True]):
        rng=random.Random(4)
        label(25,520+i*94,['Current ANN','CNN + LSTM'][i])
        x=200
        for w in 'Bright zebras quickly jump over lazy foxes'.split():
            a=handwriting.generate(w,rng,h)
            im=Image.fromarray(a).resize((round(a.shape[1]*.39),57),Image.Resampling.LANCZOS)
            paste(np.asarray(im)/255,x,502+i*94)
            x+=im.width+11
    page.save('Comparison.png')
if __name__=='__main__':report()
