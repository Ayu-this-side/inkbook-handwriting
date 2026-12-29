import io, string, random, re
from pathlib import Path
from functools import lru_cache
import pymupdf as pdf
import numpy as np
from PIL import Image, ImageOps
from flask import Flask, request, send_file, jsonify

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 40*1024**2
chars = string.ascii_letters + string.digits + ".,!?-:;()'"+'"'+"+/=%&@#"
def cells():
    for i,c in enumerate(chars):
        yield c, 34+66*(i%8), 85+73*(i//8)

def sheet():
    d=pdf.open()
    p=d.new_page(width=595,height=842)
    p.insert_text((34,40),"Your handwriting sample",fontsize=22,fontname="hebo",color=(.06,.25,.24))
    p.insert_text((34,60),"Copy each label in dark ink inside its box. Rest letters on the guide. Leave space around the edges.",fontsize=10)
    for c,x,y in cells():
        p.insert_text((x+2,y-3),c,fontsize=11,fontname="cour")
        p.draw_rect((x,y,x+62,y+55),color=(.68,.8,.8))
        p.draw_line((x,y+39),(x+62,y+39),color=(.8,.87,.91))
    p.insert_text((34,822),"Scan the whole page upright, cropped to the paper edges. Use a second copy for more variation.",fontsize=10)
    d.save("Sample.pdf")

def pages(f):
    data=f.read()
    if data.startswith(b"%PDF"):
        with pdf.open(stream=data,filetype="pdf") as d:
            if d.page_count>20: raise ValueError("Use up to 20 pages.")
            for p in d:
                z=2400/max(p.rect.width,p.rect.height)
                pix=p.get_pixmap(matrix=pdf.Matrix(z,z),colorspace=pdf.csGRAY)
                yield Image.frombytes("L",(pix.width,pix.height),pix.samples)
    else:
        yield ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("L")

def profile(images):
    samples={}
    for img in images:
        a=np.asarray(img.resize((1785,2526)))
        for c,x,y in cells():
            crop=a[3*(y+3):3*(y+52),3*(x+3):3*(x+59)]
            rows,cols=np.where(crop<140)
            if len(rows)<15: continue
            mask=Image.fromarray(np.clip((185-crop.astype(float))*2,0,255).astype('uint8'))
            mask=mask.crop((cols.min(),0,cols.max()+1,147))
            samples.setdefault(c,[]).append(mask)
    return samples

@lru_cache
def engine():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()

@app.get("/")
def home(): return send_file("index.html")
@app.get("/sheet")
def template(): return send_file("Sample.pdf",as_attachment=True)

@app.post("/read")
def read():
    lines=[]
    for im in pages(request.files["source"]):
        result=engine()(np.array(im.convert("RGB")))
        if isinstance(result,tuple): result=result[0]
        lines.append("\n".join(item[1] for item in result or []))
    return jsonify(text="\n\n".join(lines))

MODELS = ('ann', 'hybrid', 'cnn', 'rnn')

@app.post("/write")
def write():
    s=profile(im for f in request.files.getlist("sample") for im in pages(f))
    text=request.form["text"].strip().replace("’","'").replace("–","-")
    if not text or len(text)>12000: raise ValueError("Enter 1 to 12,000 characters.")
    import handwriting
    natural=not request.files.getlist("sample")
    tracking=int(request.form.get("letters",0))
    word_gap=int(request.form.get("words",6))
    if not -6 <= tracking <= 20 or not 1 <= word_gap <= 24:
        raise ValueError("Spacing is outside the supported range.")
    model=request.form.get("model","ann")
    tuned=request.form.get("weights")=="tuned"
    def render(word):
        return handwriting.render(word,rng,False if model=="ann" else model,tuned=tuned,tracking=tracking)
    if natural:
        if model not in MODELS:
            raise ValueError("Unknown handwriting model. Refresh the page.")
        if tuned and not (handwriting.ROOT / f"data/search/{model}.pt").is_file():
            raise ValueError("Tuned weights unavailable. Select Original or run tune.py.")
        if not tuned and model!="ann" and not (handwriting.ROOT / f"data/{model}.pt").is_file():
            raise ValueError("Train this model first or select ANN.")
        if not all((handwriting.ROOT / f).is_file() for f in ("natural.npz","decoder.npz")):
            raise ValueError("Upload a completed sample sheet or train a local profile first.")
        s=handwriting.load()[0]
    missing=sorted(set(text)-set(s)-set(string.whitespace))
    if missing: raise ValueError("Missing or unsupported characters. Check the sheet or edit the text. "+" ".join(missing))
    rng=random.Random(7)
    doc=pdf.open()
    def new():
        p=doc.new_page(width=595,height=842)
        for h in range(72,800,24): p.draw_line((30,h),(565,h),color=(.8,.87,.93),width=.45)
        p.draw_line((61,32),(61,811),color=(.94,.72,.72),width=.6)
        return p,72,72
    p,x,y=new()
    for word in re.findall(r"\n|[^\S\n]+|\S+",text):
        if word=="\n": x,y=72,y+24; continue
        if word.isspace(): x+=word_gap; continue
        if natural:
            glyphs=[render(word)] if len(word)<=100 else []
            if not glyphs or glyphs[0].width*.15>488:
                glyphs=[render(c) for c in word]
        else:
            glyphs=[rng.choice(s[c]) for c in word]
        extra=tracking*.15 if len(glyphs)>1 else 0
        if x>72 and x+sum(g.width*.15+1.65 for g in glyphs)+extra*(len(glyphs)-1)>560: x,y=72,y+24
        for index,g in enumerate(glyphs):
            w=g.width*.15
            if x+w>560: x,y=72,y+24
            if y>792: p,x,y=new()
            top=y-(13.8 if natural else 16.2)+rng.uniform(-.45,.45)
            ink=Image.new("RGBA",g.size,(23,54,124))
            ink.putalpha(g)
            buf=io.BytesIO()
            ink.save(buf,"PNG")
            p.insert_image((x,top,x+w,top+g.height*.15),stream=buf.getvalue())
            x+=w+1.65+(extra if index+1<len(glyphs) else 0)
    return send_file(io.BytesIO(doc.tobytes(garbage=4,deflate=True)),download_name="Handwriting.pdf",mimetype="application/pdf")

@app.post("/preview")
def preview():
    # Rasterize the very same PDF blob the browser offers for download.
    with pdf.open(stream=request.get_data(),filetype="pdf") as doc:
        number=max(0,min(len(doc)-1,int(request.args.get("page",0))))
        page=doc[number]
        scale=min(2,1800/max(page.rect.width,page.rect.height))
        png=page.get_pixmap(matrix=pdf.Matrix(scale,scale)).tobytes("png")
        return png,200,{"Content-Type":"image/png","X-Pages":str(len(doc)),"Cache-Control":"no-store"}

@app.errorhandler(Exception)
def error(e): return jsonify(error=str(e)),400

if __name__=="__main__":
    if not Path("Sample.pdf").exists(): sheet()
    app.run(port=5132)
