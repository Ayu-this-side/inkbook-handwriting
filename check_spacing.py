import io
import app
client=app.app.test_client()
def export(**opts):
    r=client.post('/write',data=opts)
    assert r.status_code==200,r.data[:250]
    return app.pdf.open(stream=r.data,filetype='pdf')
def coords(d):
    return [item['bbox'] for item in d[0].get_image_info()]
def preview(d):
    r=client.post('/preview?page=999',data=d.tobytes(),content_type='application/pdf')
    assert r.status_code==200 and int(r.headers['X-Pages'])==len(d)
    assert r.data==d[-1].get_pixmap(matrix=app.pdf.Matrix(2,2)).tobytes('png')
sheet=app.pdf.open('Sample.pdf')
for c,x,y in app.cells():
    sheet[0].insert_text((x+20,y+39),c,fontsize=27)
import sys
for name in ['sheet']+(list(app.MODELS) if '--models' in sys.argv else []):
    def make(l,w):
        opts=dict(model=name,weights='tuned',text='test zebra',letters=l,words=w)
        if name=='sheet':opts['sample']=(io.BytesIO(sheet.tobytes()),'sheet.pdf')
        return export(**opts)
    tight,normal,loose,spaces=[coords(make(*args)) for args in [(-6,6),(0,6),(20,6),(0,24)]]
    assert tight[-1][2]<normal[-1][2]<loose[-1][2],name
    assert abs(spaces[-1][2]-normal[-1][2]-18)<.02,name
    assert normal==coords(make(0,6))
    print(name,'OK',flush=True)
    preview(make(20,6))
d=export(text='zebra '*220,letters=20,words=24,sample=(io.BytesIO(sheet.tobytes()),'sheet.pdf'))
assert len(d)>1
preview(d)
for page in d:
    assert all(item['bbox'][2]<=560.01 for item in page.get_image_info())
assert client.post('/write',data=dict(text='a',letters=100)).status_code==400
print('pagination, margins, bounds and PDF parity OK')
