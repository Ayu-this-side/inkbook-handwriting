import io, string, random, re
from pathlib import Path
from functools import lru_cache
import pymupdf as pdf
import numpy as np
from PIL import Image, ImageOps
from werkzeug.exceptions import HTTPException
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

def validate_source(upload):
    if not upload:
        raise ValueError("Choose a PDF, JPEG or PNG.")
    header=upload.read(8)
    upload.seek(0)
    if not header.startswith((b"%PDF-", b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")):
        raise ValueError("Choose a valid PDF, JPEG or PNG.")
    return upload


def pages(f, *, notebook=False):
    validate_source(f)
    data=f.read()
    if data.startswith(b"%PDF"):
        with pdf.open(stream=data,filetype="pdf") as d:
            if d.needs_pass or not d.page_count: raise ValueError("Choose an unlocked PDF containing pages.")
            if d.page_count>20: raise ValueError("Use up to 20 pages.")
            for p in d:
                z=2400/max(p.rect.width,p.rect.height)
                if notebook and p.rect.height>=p.rect.width:
                    z=min(z,1400/p.rect.width)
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

@app.post("/review")
def review():
    from notebook_ocr import transcript_path
    upload=validate_source(request.files.get("source"))
    next(pages(upload))
    upload.seek(0)
    path=transcript_path(upload)
    text=request.form.get("text","").strip()
    if not text or len(text)>12000:raise ValueError("Enter 1 to 12,000 characters.")
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(text,encoding="utf8")
    return jsonify(saved=True)

@app.post("/read")
def read():
    from notebook_ocr import MODEL,PERSONAL,transcript_path,handwritten,group_boxes
    upload=validate_source(request.files.get("source"))
    path=transcript_path(upload)
    mode=request.form.get("reader","auto")
    if mode not in ("auto","standard","hand","original"):raise ValueError("Unknown reader.")
    if mode=="auto" and path.is_file():
        return jsonify(text=path.read_text(encoding="utf8"),reader="Saved transcript")
    ready=all((MODEL/f).is_file() for f in ("pytorch_model.bin","config.json","sentencepiece.bpe.model"))
    if mode in ("hand","original") and not ready:
        raise ValueError("Install the optional handwriting reader or select Standard OCR.")
    use_hand=mode in ("hand","original") or (mode=="auto" and ready)
    personal=use_hand and mode!="original" and PERSONAL.is_file()
    lines=[]
    for im in pages(upload,notebook=use_hand):
        if use_hand:
            lines.append(handwritten(im,personal=personal))
        else:
            result=engine()(np.array(im.convert("RGB")))
            if isinstance(result,tuple): result=result[0]
            lines.append(group_boxes(result or []))
    label="Personalized handwriting OCR" if personal else "Handwriting OCR" if use_hand else "Standard OCR"
    return jsonify(text="\n\n".join(lines),reader=label)

MODELS = ('ann', 'hybrid', 'cnn', 'rnn')

def smooth_strokes(mask, amount):
    """Round uneven ink contours without moving the word or blurring the paper."""
    if not amount:
        return mask
    import cv2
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

def balance_ink(mask):
    """Match local pen density at preview scale, keeping soft stroke edges."""
    import cv2
    alpha=np.asarray(mask,dtype=np.float32)/255
    # Estimate nearby stroke strength, ignoring isolated background pixels.
    density=cv2.GaussianBlur(alpha,(0,0),1.6,borderType=cv2.BORDER_CONSTANT)
    peak=cv2.dilate(density,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    gain=np.clip(.80/np.maximum(peak,.15),.80,2.5)
    # Spread only faint strokes slightly so they survive PDF downsampling.
    expanded=cv2.dilate(alpha,cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3)))
    alpha+=np.clip((gain-1)*.65,0,.75)*(expanded-alpha)
    return Image.fromarray(np.rint(np.minimum(alpha*gain,1)*255).astype(np.uint8))

@app.post("/write")
def write():
    s=profile(im for f in request.files.getlist("sample") for im in pages(f))
    text=request.form.get("text","").strip().replace("’","'").replace("–","-")
    if not text or len(text)>12000: raise ValueError("Enter 1 to 12,000 characters.")
    import handwriting
    natural=not request.files.getlist("sample")
    smoothness=int(request.form.get("smoothness",55))
    if not 0<=smoothness<=100:
        raise ValueError("Smoothness must be between 0% and 100%.")
    intensity=int(request.form.get("intensity",100))
    if not 40<=intensity<=160:
        raise ValueError("Ink intensity must be between 40% and 160%.")
    strength=intensity/100
    # Deepen saturated strokes too, without changing the paper or ruling.
    shade=1-max(0,strength-1)
    color=tuple(round(v*shade) for v in (23,54,124))
    underline=tuple(v*shade for v in (.1,.2,.4))
    opacity=[min(255,round(v*strength)) for v in range(256)]
    tracking=int(request.form.get("letters",0))
    word_gap=int(request.form.get("words",6))
    if not -6 <= tracking <= 20 or not 1 <= word_gap <= 24:
        raise ValueError("Spacing is outside the supported range.")
    model=request.form.get("model","ann")
    # Older clients may still send a weights field. Always use the tuned generator.
    def render(word):
        return handwriting.render(word,rng,False if model=="ann" else model,tuned=True,tracking=tracking)
    if not natural and not s:raise ValueError("No handwriting found. Upload a filled sample sheet.")
    if natural:
        if model not in MODELS:
            raise ValueError("Unknown handwriting model. Refresh the page.")
        if not any((handwriting.ROOT / "data" / folder / f"{model}.pt").is_file() for folder in ("letters","search")):
            raise ValueError("Tuned weights unavailable. Run tune.py to prepare this model.")
        if not all((handwriting.ROOT / f).is_file() for f in ("natural.npz","decoder.npz")):
            raise ValueError("Upload a completed sample sheet or train a local profile first.")
        s=handwriting.load()[0]
    text=re.sub(r" *(?:->|→) *"," → ",text).strip()
    size=float(request.form.get("size",1))
    if not .8<=size<=1.8:raise ValueError("Invalid size")
    missing=sorted(set(text)-set(s)-set(string.whitespace)-{"→"})
    if missing: raise ValueError("Missing or unsupported characters. Check the sheet or edit the text. "+" ".join(missing))
    rng=random.Random(7)
    doc=pdf.open()
    def new():
        p=doc.new_page(width=595,height=842)
        for h in range(72,793,round(24*size)): p.draw_line((30,h),(565,h),color=(.8,.87,.93),width=.45)
        p.draw_line((61,32),(61,811),color=(.94,.72,.72),width=.6)
        return p,72,72
    p,x,y=new()
    title=request.form.get("title")=="yes"
    for word in re.findall(r"\n|[^\S\n]+|\S+",text):
        if word=="\n":
            if title and x>72:
                p.draw_line((72,y+4),(x-2,y+4),color=underline,width=.8,stroke_opacity=min(1,strength))
            title=False
            x,y=72,y+round(24*size)
            continue
        if word.isspace(): x+=word_gap*size; continue
        if word=="→":
            from PIL import ImageDraw
            arrow=Image.new("L",(113,147))
            pen=ImageDraw.Draw(arrow)
            pen.line([(6,65),(103,64)],255,5)
            pen.line([(77,41),(104,64),(76,85)],255,5)
            glyphs=[arrow]
        elif natural:
            glyphs=[render(word)] if len(word)<=100 else []
            if not glyphs or glyphs[0].width*.15*size>488:
                glyphs=[render(c) for c in word]
        else:
            glyphs=[rng.choice(s[c]) for c in word]
        extra=tracking*.15*size if len(glyphs)>1 else 0
        if x>72 and x+size*sum(g.width*.15+1.65 for g in glyphs)+extra*(len(glyphs)-1)>560: x,y=72,y+round(24*size)
        for index,g in enumerate(glyphs):
            w=g.width*.15*size
            if x+w>560: x,y=72,y+round(24*size)
            if y>792: p,x,y=new()
            top=y-size*(13.8 if natural else 16.2)+rng.uniform(-.45,.45)
            ink=Image.new("RGBA",g.size,color)
            ink.putalpha(smooth_strokes(balance_ink(g),smoothness).point(opacity))
            buf=io.BytesIO()
            ink.save(buf,"PNG")
            p.insert_image((x,top,x+w,top+g.height*.15*size),stream=buf.getvalue())
            x+=w+1.65*size+(extra if index+1<len(glyphs) else 0)
    if title and x>72:p.draw_line((72,y+4),(x-2,y+4),color=underline,width=.8,stroke_opacity=min(1,strength))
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
def error(e):
    if isinstance(e, HTTPException):
        response=e.get_response()
        response.data=jsonify(error="File too large. Maximum 40 MB." if e.code==413 else e.description).data
        response.content_type="application/json"
        return response
    if isinstance(e,(pdf.FileDataError, pdf.EmptyFileError, Image.UnidentifiedImageError)):
        return jsonify(error="Cannot open this file. Check that it is a readable image or PDF."),400
    if isinstance(e,ValueError):
        return jsonify(error=str(e)),400
    app.logger.exception("Inkbook request failed")
    return jsonify(error="Could not complete this request. Please retry."),500

if __name__=="__main__":
    if not Path("Sample.pdf").exists(): sheet()
    app.run(port=5132)
