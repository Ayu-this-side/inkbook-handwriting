from hybrid import ROOT, inputs, fit, nn, t, np, cv2, lru_cache

class CNN(nn.Module):
    sequence_input=True
    def __init__(self,n):
        super().__init__()
        self.emb=nn.Embedding(n+1,48,padding_idx=0)
        self.context=nn.Sequential(nn.Conv1d(48,64,3,padding=1), nn.SiLU())
        self.seed=nn.Conv1d(112,16*13*4,1)
        self.image=nn.Sequential(nn.Conv2d(16,24,3,padding=1),nn.SiLU(),
            nn.Conv2d(24,16,3,padding=1),nn.PixelShuffle(4))
    def forward(self,x):
        e=self.emb(x).transpose(1,2)
        z=self.seed(t.cat([e,self.context(e)],1)).transpose(1,2)[x>0]
        return self.image(z.reshape(-1,16,13,4))[:,0,:49]

def main():
    from alphabet import isolated
    t.manual_seed(51)
    glyph=dict(isolated())
    chars=''.join(glyph)
    rows=[]
    with np.load(ROOT/'aligned.npz') as data:
        for key in data.files:
            i,w,j=key.split('_')
            if j=='0':rows.append((w,[]))
            rows[-1][1].append(data[key])
    singles=[(c,[a]) for c,a in glyph.items()]
    with np.load(ROOT/'benchmark.npz') as bench:
        words=bench['words'].tolist()
        held={w.lower() for w in words}
        train=[r for r in rows if r[0].lower() not in held]+singles
        test=[r for r in rows if r[0].lower() in held]
        assert words==[w for w,g in test]
        np.testing.assert_allclose(bench['target'],np.stack([cv2.resize(a,(16,49)) for w,g in test for a in g])/255)
    print(len(train),len(test),len(held))
    for name,samples,steps in [('cnn_eval',train,1000),('cnn',rows+singles,1200)]:
        net=fit(CNN(len(chars)),samples,chars,steps)
        t.save(dict(chars=chars,state=net.state_dict()),ROOT/f'data/{name}.pt')
        if name=='cnn_eval':
            with t.no_grad():np.save(ROOT/'data/cnn_eval.npy',net(inputs(words,chars)).sigmoid().numpy())

@lru_cache
def loaded():
    d=t.load(ROOT/'data/cnn.pt',map_location='cpu',weights_only=True)
    net=CNN(len(d['chars']))
    net.load_state_dict(d['state'])
    return net.eval(),d['chars']

@lru_cache(maxsize=512)
@t.inference_mode()
def decode(word):
    net,chars=loaded()
    return net(inputs([word],chars)).sigmoid().numpy()

if __name__=='__main__':main()
