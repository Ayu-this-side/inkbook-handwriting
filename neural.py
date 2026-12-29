import torch,cv2,numpy as np
from torch import nn
from alphabet import isolated
torch.set_num_threads(3)
torch.manual_seed(51)
def encode(w,j,chars):
    return [chars.index(w[j])+1,chars.index(w[j-1])+1 if j else 0,chars.index(w[j+1])+1 if j+1<len(w) else 0]
def train():
    glyph=dict(isolated())
    chars=list(glyph)
    data=[]
    def add(w,j,g):
        a=cv2.resize(g,(16,49),interpolation=cv2.INTER_LINEAR)
        data.append((encode(w,j,chars),a))
    with np.load('aligned.npz') as d:
        for k in d.files:
            i,w,j=k.split('_')
            add(w,int(j),d[k])
    print('connected characters',len(data),flush=True)
    for c,g in glyph.items():add(c,0,g)
    x=torch.tensor([a for a,b in data])
    y=torch.tensor(np.stack([b for a,b in data])).float().flatten(1)/255
    emb=nn.Embedding(len(chars)+1,32)
    net=nn.Sequential(emb,nn.Flatten(),nn.Linear(96,192),nn.SiLU(),nn.Linear(192,256),nn.SiLU(),nn.Linear(256,784))
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    weights=torch.ones(len(x));weights[-len(chars):]=10
    for step in range(1400):
        ix=torch.multinomial(weights,128,replacement=True)
        pred=net(x[ix])
        loss=nn.functional.binary_cross_entropy_with_logits(pred,y[ix])
        opt.zero_grad();loss.backward();opt.step()
        if step%350==0:print(step,loss.item(),flush=True)
    np.savez_compressed('decoder.npz',chars=chars,width=[g.shape[1] for g in glyph.values()],**{k:v.detach().numpy() for k,v in net.state_dict().items()})
    print('isolated MAE', (net(x[-len(chars):]).sigmoid()-y[-len(chars):]).abs().mean().item())
if __name__=='__main__':train()
