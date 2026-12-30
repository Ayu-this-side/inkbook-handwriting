import io
from pathlib import Path
import tempfile
from unittest.mock import patch
import app
import notebook_ocr as ocr

client=app.app.test_client()
def upload(data=None):
    if data is None:data=Path("Sample.pdf").read_bytes()
    return (io.BytesIO(data),"scan.jpg")

def box(x,y):
    return [[x,y],[x+20,y],[x+20,y+10],[x,y+10]]

assert ocr.group_boxes([(box(40,2),"two"),(box(0,30),"three"),(box(0,0),"one")])=="one two\nthree"
with tempfile.TemporaryDirectory() as tmp,patch.object(ocr,"ROOT",Path(tmp)):
    text="A -> B\n\nOne two three"
    assert client.post("/review",data=dict(source=upload(),text=text)).status_code==200
    assert client.post("/read",data=dict(source=upload())).json==dict(text=text,reader="Saved transcript")
    assert client.post("/read",data=dict(source=upload(b"different"),reader="standard")).status_code==400
    with patch.object(app,"engine",return_value=lambda image:[]):
        assert client.post("/read",data=dict(source=upload(),reader="standard")).json["text"]==""
print("Transcript and line grouping checks passed")
assert client.get("/missing").status_code==404
assert client.get("/write").status_code==405
for endpoint in ("read","review","preview","write"):
    assert client.post("/"+endpoint).status_code==400,endpoint
assert client.post("/preview",data=b"bad pdf").status_code==400
with patch.dict(app.app.config,MAX_CONTENT_LENGTH=10):
    assert client.post("/preview",data=b"x"*11).status_code==413
print("HTTP error checks passed")

from PIL import Image, ImageDraw
row=Image.new("L",(500,90),255)
pen=ImageDraw.Draw(row)
for x in (30,350):
    pen.rectangle((x,25,x+110,65),outline=0,width=3)
pen.line([(210,45),(260,45)],fill=0,width=3)
assert ocr.segments(row)[1]==""
pen.line([(240,30),(260,45),(240,60)],fill=0,width=3)
parts,separator=ocr.segments(row)
assert separator==" \u2192 " and len(parts)==2
wide=Image.new("L",(1450,90),255)
draw=ImageDraw.Draw(wide)
for x in (20,770):
    draw.rectangle((x,20,x+650,65),outline=0,width=4)
parts,separator=ocr.segments(wide)
assert separator==" " and sum(c.width for c in parts)==wide.width
print("Arrow and long-line segmentation checks passed")

# Exercise reader routing without loading a checkpoint or touching private corrections.
with tempfile.TemporaryDirectory() as tmp,patch.object(ocr,"ROOT",Path(tmp)),patch.object(ocr,"MODEL",Path(tmp)),patch.object(ocr,"PERSONAL",Path(tmp)/"personal.pt"),patch.object(ocr,"handwritten",return_value="test") as hand:
    for name in ("pytorch_model.bin","config.json","sentencepiece.bpe.model"):
        (Path(tmp)/name).touch()
    assert client.post("/read",data=dict(source=upload(),reader="hand")).json["reader"]=="Handwriting OCR"
    assert not hand.call_args.kwargs["personal"]
    ocr.PERSONAL.touch()
    for mode in ("auto","hand","original"):
        result=client.post("/read",data=dict(source=upload(),reader=mode))
        assert result.status_code==200 and hand.call_args.kwargs["personal"]==(mode!="original")
print("Personalized reader and original fallback checks passed")
