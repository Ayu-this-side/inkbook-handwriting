from PIL import Image, ImageDraw
from page_layout import flatten, layout
from notebook_ocr import lines
import numpy as np

def ruled():
    page=Image.new("L",(900,1200),255)
    draw=ImageDraw.Draw(page)
    for y in range(120,1150,44):
        draw.line((0,y,899,y),fill=45,width=2)
    return page

def check():
    blank=Image.new("L",(900,1200),255)
    assert flatten(blank)[0] is blank
    assert not layout(ruled(),lines)
    page=ruled()
    a=np.asarray(page)
    curve=(np.linspace(-1,1,page.width)**2*35).astype(int)
    y,x=np.indices(a.shape)
    warped=Image.fromarray(a[(y-curve)%page.height,x])
    flat,peaks,offset=flatten(warped)
    assert len(peaks)>15 and np.ptp(offset)>12
    draw=ImageDraw.Draw(page)
    draw.line((450,125,450,770),fill=0,width=3)
    for y in range(128,760,44):
        for x in [130,510]:
            for j in range(15):
                draw.rectangle((x+j*16,y,x+j*16+9,y+27),outline=0,width=3)
    crops=layout(page,lines)
    assert sum(right for _,_,right in crops)>=10
    print("Notebook layout checks passed")

if __name__=="__main__":check()
