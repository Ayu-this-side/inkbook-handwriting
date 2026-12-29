import io
from pathlib import Path
import tempfile
from unittest.mock import patch
import app
import notebook_ocr as ocr

client=app.app.test_client()
def upload(data=b"test"):
    return (io.BytesIO(data),"scan.jpg")

def box(x,y):
    return [[x,y],[x+20,y],[x+20,y+10],[x,y+10]]

assert ocr.group_boxes([(box(40,2),"two"),(box(0,30),"three"),(box(0,0),"one")])=="one two\nthree"
with tempfile.TemporaryDirectory() as tmp,patch.object(ocr,"ROOT",Path(tmp)):
    text="A -> B\n\nOne two three"
    assert client.post("/review",data=dict(source=upload(),text=text)).status_code==200
    assert client.post("/read",data=dict(source=upload())).json==dict(text=text,reader="Saved transcript")
    assert client.post("/read",data=dict(source=upload(b"different"),reader="standard")).status_code==400
    assert client.post("/read",data=dict(source=upload(),reader="standard")).status_code==400
print("Transcript and line grouping checks passed")
