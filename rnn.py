from hybrid import ROOT, inputs, fit, nn, t, np, cv2, lru_cache

class RNN(nn.Module):
    sequence_input=True
    def __init__(self,n):
        super().__init__()
        self.emb=nn.Embedding(n+1,48,padding_idx=0)
        self.seq=nn.RNN(48,96,batch_first=True,bidirectional=True,nonlinearity='tanh')
        self.image=nn.Sequential(nn.Linear(192,256),nn.SiLU(),nn.Linear(256,784))
    def forward(self,x):
        packed=nn.utils.rnn.pack_padded_sequence(self.emb(x),(x>0).sum(1).cpu(),batch_first=True,enforce_sorted=False)
        h,_=nn.utils.rnn.pad_packed_sequence(self.seq(packed)[0],batch_first=True,total_length=x.shape[1])
        return self.image(h[x>0]).reshape(-1,49,16)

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
    for name,samples,steps in [('rnn_eval',train,1000),('rnn',rows+singles,1200)]:
        net=fit(RNN(len(chars)),samples,chars,steps)
        t.save(dict(chars=chars,state=net.state_dict()),ROOT/f'data/{name}.pt')
        if name=='rnn_eval':
            with t.no_grad():np.save(ROOT/'data/rnn_eval.npy',net(inputs(words,chars)).sigmoid().numpy())

@lru_cache
def loaded():
    d=t.load(ROOT/'data/rnn.pt',map_location='cpu',weights_only=True)
    net=RNN(len(d['chars']))
    net.load_state_dict(d['state'])
    return net.eval(),d['chars']

@lru_cache(maxsize=512)
@t.inference_mode()
def decode(word):
    net,chars=loaded()
    return net(inputs([word],chars)).sigmoid().numpy()

if __name__=='__main__':main()
