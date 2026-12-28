import app
text="Machine learning and prediction.\nUse the kernel function to calculate loss.\nEvery attribute must be atomic.\nBright zebras quickly jump over lazy foxes.\nA fresh notebook holds 56789 ideas."
r=app.app.test_client().post('/write',data={'text':text})
assert r.status_code==200,r.data[:200]
open('Example.pdf','wb').write(r.data)
d=app.pdf.open(stream=r.data,filetype='pdf')
d[0].get_pixmap(matrix=app.pdf.Matrix(2,2),clip=(45,43,490,200)).save('Example.png')
