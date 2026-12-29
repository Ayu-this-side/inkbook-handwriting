from pathlib import Path
import json, csv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import app
out=Path('data/search')
names={'ann':'ANN','cnn':'CNN','rnn':'RNN','hybrid':'CNN + LSTM'}
report=json.loads((out/'results.json').read_text())
with (out/'validation.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['model','learning_rate','isolated_weight','ink_weight','steps','score','dice','mae','mse','ink_ratio'])
    for key,rec in report['models'].items():
        for h in rec['history']:
            writer.writerow([key,*h['config'],*[h[m] for m in ('steps','score','dice','mae','mse','ink_ratio')]])
with (out/'test.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['model','run','dice','mae','mse','ink_ratio','score'])
    for key,rec in report['models'].items():
        for run in ['baseline','selected']:
            writer.writerow([key,run,*[rec[run][m] for m in ('dice','mae','mse','ink_ratio','score')]])
        print(key,rec['best']['config'],rec['best']['steps'],rec['baseline'],rec['selected'])
# Exercise production PDF rendering with new text. Verify no whole-word reuse.
import handwriting
text='Bright zebras quickly jump over lazy foxes'
assert all(not handwriting.load()[0].get(w) for w in text.split())
page=Image.new('RGB',(1100,780),'white')
draw=ImageDraw.Draw(page)
def label(x,y,s,size=18):
    draw.text((x,y),s,fill='#193747',font=ImageFont.truetype('arial.ttf',size))
label(24,16,'Inkbook   /   Original and tuned models',28)
label(24,60,'PDF output on unfamiliar words. No whole words were copied from the library.')
client=app.app.test_client()
assert all(f'value="{key}"'.encode() in client.get('/').data for key in names)
for i,(name,title) in enumerate(names.items()):
    for j,mode in enumerate(['original','tuned']):
        response=client.post('/write',data=dict(model=name,weights=mode,text=text))
        assert response.status_code==200,response.data[:180]
        doc=app.pdf.open(stream=response.data,filetype='pdf')
        assert len(doc)==1 and doc[0].get_images()
        pix=doc[0].get_pixmap(matrix=app.pdf.Matrix(2.6,2.6),clip=(68,52,405,81))
        y=94+i*170+j*78
        label(24,y+16,title if not j else '',16)
        label(158,y+16,mode.title(),16)
        page.paste(Image.frombytes('RGB',(pix.width,pix.height),pix.samples),(220,y))
    draw.line((24,y+78,1070,y+78),fill='#d3dedc')
page.save(out/'Preview.png')

# Matched comparisons average across all 3 step budgets for each model.
def mean_score(model,config):
    return float(np.mean([row['score'] for row in model['history'] if tuple(row['config'])==config]))
effects=[]
for model in report['models'].values():
    center=mean_score(model,(.005,2,1.25))
    effects.append((mean_score(model,(.005,2,1.75))-center,
                    center-mean_score(model,(.003,2,1.25))))
print('Mean matched validation deltas for positive weighting and LR',np.mean(effects,axis=0))

bench=np.load('benchmark.npz')
words=bench['words']
images={'Sample':bench['target']}
for k,v in names.items():
    images[v]=np.load(out/(k+'_selected.npy'))
page=Image.new('RGB',(1060,655),'white')
draw=ImageDraw.Draw(page)
label(20,15,'Held-out words   /   Raw tuned predictions',25)
for i,(key,a) in enumerate(images.items()):
    x=152+i*180
    label(x,68,key)
    seen=set()
    pos=0
    for w in words:
        end=pos+len(w)
        if 4<=len(w)<=8 and w not in seen and len(seen)<8:
            y=105+len(seen)*68
            if i==0:label(18,y+12,w)
            mask=Image.fromarray(np.clip(np.hstack(a[pos:end])*255,0,255).astype('uint8'))
            page.paste('#142e60',(x,y,x+mask.width,y+mask.height),mask)
            seen.add(w)
        pos=end
page.save(out/'Held-out.png')
