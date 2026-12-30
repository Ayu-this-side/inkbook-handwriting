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
