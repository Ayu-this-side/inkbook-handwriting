"""Local, offline regression checks for the vision reader adapter."""
import base64
import io
import json
from unittest.mock import patch
from PIL import Image
import app
import vision_reader as vision

def check():
    client=app.app.test_client()
    pdf=app.pdf.open()
    for _ in range(2):
        pdf.new_page(width=240,height=320)
    def read():
        return client.post("/read",data={"reader":"vision","source":(io.BytesIO(pdf.tobytes()),"two.pdf")})
    def reply(text,reason="stop"):
        return json.dumps({"response":text,"done_reason":reason}).encode()
    with patch.object(vision.http.client,"HTTPConnection") as connection:
        conn=connection.return_value
        response=conn.getresponse.return_value
        response.status=200
        response.read.side_effect=[reply("• 2×2"),reply("Note -> [?]")]
        result=read()
        assert result.status_code==200 and result.json["text"]=="- 2x2\n\nNote → (?)"
        assert conn.request.call_count==2 and conn.close.call_count==2
        payload=json.loads(conn.request.call_args.args[2])
        assert connection.call_args.args==("127.0.0.1",11434)
        assert payload["model"]==vision.MODEL
        with Image.open(io.BytesIO(base64.b64decode(payload["images"][0]))) as im:
            assert im.format=="PNG"
        for bad in [reply(""),reply("partial","length"),reply("a"*12001)]:
            response.read.side_effect=[bad]
            assert read().status_code==400
        response.status=404
        assert "ollama pull" in read().json["error"]
        conn.request.side_effect=ConnectionRefusedError()
        assert read().status_code==400
    print("Vision routing, PDF order, normalization and error cases passed")

if __name__=="__main__":
    check()
