"""Natural-068. Token 0 is BOS; segment IDs are masks, not embeddings."""
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
D,V,L=256,4096,512

def read(root,name):
    p=Path(root)/name
    x=np.fromfile(str(p)+'.u16',dtype='<u2')
    s=np.fromfile(str(p)+'.idx',dtype='<u4').astype('int64')
    if not (s[0]==0 and s[-1]==len(x) and (np.diff(s)>0).all() and x.min()>0 and x.max()<V):
        raise ValueError('bad stream')
    return torch.from_numpy(x.astype('int64')),torch.from_numpy(s)

def batch(data,offset,start,b=8,l=L):
    # A row restart keeps exactly the immediately preceding id if mid-document.
    t=torch.arange(start,start+b*l,device=data.device).view(b,l)
    seg=torch.searchsorted(offset,t,right=True)-1
    begins=offset[seg]
    x=torch.where(t==begins,0,data[(t-1).clamp_min(0)])
    pos=t-torch.maximum(begins,t[:,:1])
    return x,data[t],seg,pos

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln=nn.LayerNorm(D)
        self.q,self.k,self.v,self.o=[nn.Linear(D,D,bias=False) for _ in range(4)]
        self.ff=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,4*D,bias=False),nn.GELU(),nn.Linear(4*D,D,bias=False))
    @staticmethod
    def split(x):
        return x.view(*x.shape[:2],4,D//4).transpose(1,2)
    def memory(self,h):
        return self.split(self.k(h)),self.split(self.v(h))
    def update(self,x,h,kv,mask=None):
        a=F.scaled_dot_product_attention(self.split(self.q(h)),*kv,attn_mask=mask)
        y=x+self.o(a.transpose(1,2).reshape_as(x))
        return y+self.ff(y)

class R(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(V,D)
        nn.init.normal_(self.emb.weight,std=.02)
        self.bottom=nn.ModuleList(Block() for _ in range(4))
        self.upper=nn.ModuleList(Block() for _ in range(2))
        self.out=nn.LayerNorm(D)
        u=torch.arange(L)[:,None]*torch.exp(-math.log(10000.)*torch.arange(0,D,2)/D)
        self.register_buffer('pe',.02*torch.stack([u.sin(),u.cos()],dim=-1).flatten(1))
    def project(self,x):return F.linear(x,self.emb.weight)
    def forward(self,x,seg,pos,inspect=False,depths=None):
        mask=(seg[:,:,None]==seg[:,None,:]).tril().unsqueeze(1)
        z=self.emb(x)+self.pe[pos]
        kv=[]
        for m in self.bottom:
            h=m.ln(z)
            kv.append(m.memory(h))
            z=m.update(z,h,kv[-1],mask)
        kv.extend(m.memory(m.ln(z)) for m in self.upper)
        states=[]
        for k in range(4):
            prev=z
            for m,pair in zip(self.upper,kv[4:]):
                z=m.update(z,m.ln(z),pair,mask)
            if depths is not None:
                z=torch.where((depths>k).unsqueeze(-1),z,prev)
            states.append(self.out(z))
        logits=self.project(torch.stack(states,2))
        return (logits,states[0],kv) if inspect else logits

class Stream:
    """Single-document reference. The upper states are transient, only the lower writes persist."""
    def __init__(self,model):
        self.m=model
        self.history=[None]*6
        self.t=0
    def append(self,i,pair):
        old=self.history[i]
        self.history[i]=pair if old is None else tuple(torch.cat([a,b],dim=2) for a,b in zip(old,pair))
    def step(self,prev,choose):
        m=self.m
        if self.t==L:
            self.history=[None]*6
            self.t=0
        z=m.emb(torch.tensor([[prev]],device=m.pe.device))+m.pe[self.t]
        self.t+=1
        for i,b in enumerate(m.bottom):
            h=b.ln(z);self.append(i,b.memory(h))
            z=b.update(z,h,self.history[i])
        for i,b in enumerate(m.upper,4):self.append(i,b.memory(b.ln(z)))
        for k in range(1,5):
            for i,b in enumerate(m.upper,4):
                z=b.update(z,b.ln(z),self.history[i])
            if k==1:
                shallow=m.out(z)
                depth=int(choose(shallow))
                if depth not in range(1,5):raise ValueError(depth)
            if k==depth:
                return m.project(shallow if k==1 else m.out(z))[0,0],shallow,depth

def loss(scores,target):
    return F.cross_entropy(scores.flatten(0,2),target[...,None].expand(-1,-1,4).reshape(-1))
