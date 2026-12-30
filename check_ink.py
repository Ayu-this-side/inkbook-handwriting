import app
import numpy as np
from PIL import Image,ImageDraw

def test_balance():
    mask=Image.new("L",(94,147))
    pen=ImageDraw.Draw(mask)
    pen.line((20,20,20,115),fill=110,width=4)
    pen.line((65,20,65,115),fill=255,width=7)
    out=app.balance_ink(mask)
    assert out.size==mask.size and out.mode=="L"
    assert out.getpixel((20,65))>110
    assert 0<out.getpixel((65,65))<255
    assert not np.asarray(out)[:,33:50].any()
    assert not app.balance_ink(Image.new("L",(1,147))).getbbox()
    def difference(image):
        small=np.asarray(image.resize((28,44),Image.Resampling.LANCZOS))
        return abs(int(small[20,:14].max())-int(small[20,14:].max()))
    assert difference(out)<difference(mask)

if __name__=="__main__":
    test_balance()
    print("Ink balance passed")

def test_pdf_intensity(field="intensity",levels=(40,100,160)):
    client=app.app.test_client()
    for v in (levels[0]-1,levels[-1]+1,"invalid"):
        assert client.post("/write",data=dict(text="a",**{field:v})).status_code==400
    for model in app.MODELS:
        images=[]
        for v in levels:
            response=client.post("/write",data=dict(text="Bright past zebras",model=model,title="yes",**{field:v}))
            assert response.status_code==200,response.data[:200]
            preview=client.post("/preview",data=response.data,content_type="application/pdf")
            with app.pdf.open(stream=response.data,filetype="pdf") as doc:
                pix=doc[0].get_pixmap(matrix=app.pdf.Matrix(2,2))
                assert preview.data==pix.tobytes("png")
                images.append(np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,3))
        light,normal,dark=images
        if field=="intensity":
            assert light[:160].mean()>normal[:160].mean()>dark[:160].mean()
        else:
            assert not np.array_equal(light,normal) and not np.array_equal(normal,dark)
        assert np.array_equal(light[170:],dark[170:])
        print(model,field,"and PDF preview passed")

if __name__=="__main__":
    import sys
    if "--models" in sys.argv:
        test_pdf_intensity()
        test_pdf_intensity("smoothness",(0,55,100))
