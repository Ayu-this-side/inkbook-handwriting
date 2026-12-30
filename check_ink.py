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
