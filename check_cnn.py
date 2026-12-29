import app
client=app.app.test_client()
r=client.post('/write',data={'model':'cnn','text':'Bright zebras quickly jump over lazy foxes.\nMachine learning and prediction.\nEvery attribute must be atomic.\nUse the kernel function to calculate loss.'})
assert r.status_code==200,r.data[:300]
open('CNN-example.pdf','wb').write(r.data)
d=app.pdf.open(stream=r.data,filetype='pdf')
d[0].get_pixmap(matrix=app.pdf.Matrix(2,2),clip=(45,43,435,166)).save('CNN-example.png')

