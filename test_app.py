import app as a
from io import BytesIO
client=a.app.test_client()
d=a.pdf.open('Sample.pdf')
p=d[0]
p.get_pixmap(matrix=a.pdf.Matrix(.65,.65)).save("check.png")
for c,x,y in a.cells(): p.insert_text((x+20,y+39),c,fontsize=27)
data=d.tobytes()
assert not a.profile(a.pages(open("Sample.pdf","rb")))
r=client.post('/write',data=dict(text=a.chars+'\nHello world!'*42,sample=(BytesIO(data),'sheet.pdf')))
assert r.status_code==200,r.data[:300]
out=a.pdf.open(stream=r.data,filetype="pdf")
print(len(out))
out[0].get_pixmap(clip=(40,30,560,160)).save("preview.png")
im=a.pdf.open()
im.new_page(width=600,height=250).insert_text((40,100),"Hello world",fontsize=40)
for ext,b in [('pdf',im.tobytes()),('png',im[0].get_pixmap().tobytes()),('jpeg',im[0].get_pixmap().tobytes("jpeg"))]:
    print(ext,client.post('/read',data=dict(reader='standard',source=(BytesIO(b),'page.'+ext))).json)
