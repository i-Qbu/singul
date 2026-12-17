"""FLOPs: useful matrix arithmetic, one fused multiply-add counted as two."""
import math,itertools
import torch
import numpy as np
from torch import nn
from model import batch,read,D,V

def cost(n,arm='fixed'):
    n=np.asarray(n,dtype=np.float64)[:,None]
    k=np.arange(1,5,dtype=np.float64)
    base=4*(12*D**2+2*n*D)+4*D**2+D*V
    again=2*(10*D**2+2*n*D)
    if arm in ('C','D'):base+=(D+4)*32
    if arm=='H':base=base+(1+4)*32+(k>1)*D*V
    return 2*(base+k*again)

def mix(l,c,budget):
    # Fixed policy convex hull. L and C are sums across all scored positions.
    x,y=c.sum(0),l.sum(0)
    points=[(float(y[i]),i+1,i+1,0.) for i in range(4) if x[i]<=budget]
    for i,j in itertools.combinations(range(4),2):
        if x[i]<=budget<x[j]:
            w=(budget-x[i])/(x[j]-x[i])
            points.append((float((1-w)*y[i]+w*y[j]),i+1,j+1,float(w)))
    return min(points)

def choose(g,c,budget,equalize=False):
    """Pick using only expected gains, calibrated price, and prior length."""
    rows=np.arange(len(g))
    def take(v):
        d=(g-v*(c-c[:,:1])).argmax(1)
        return d,c[rows,d].sum()
    lo,hi=0.,1.
    if take(0.)[1]<=budget:
        if not equalize:return 0.,*take(0.)
        lo=-1.
        if c[:,-1].sum()<=budget:return lo,*take(lo)
        while take(lo)[1]<=budget:lo*=2
    if c[:,0].sum()>budget:raise ValueError('infeasible')
    while take(hi)[1]>budget:hi*=2
    for _ in range(72):
        mid=(lo+hi)*.5
        if take(mid)[1]>budget:lo=mid
        else:hi=mid
    return hi,*take(hi)

def bound(l,c,budget):
    lam,_,_=choose(l[:,:1]-l,c,budget)
    return float((l+lam*c).min(1).sum()-lam*budget),float(lam)

def paired(l,k,pairs):
    i,j=pairs.T
    a,b=k[i],k[j]
    return float((l[i,b]+l[j,a]-l[i,a]-l[j,b]).sum())

def match(h,n,doc,prev,edges):
    # Exact same prefix length, previous-token category, different articles.
    groups={}
    for i,key in enumerate(zip(np.searchsorted(edges,h),n,prev)):
        groups.setdefault(key,[]).append(i)
    pairs=[]
    for group in groups.values():
        ids=sorted(group,key=lambda i:h[i])
        while len(ids)>1:
            i=ids.pop()
            for p in range(len(ids)-1,-1,-1):
                if doc[ids[p]]!=doc[i]:
                    pairs.append((i,ids.pop(p)));break
    return np.asarray(pairs,dtype=int).reshape(-1,2)

@torch.no_grad()
def sample(net,root,name,limit=48,width=48):
    assert name in ('dev','train_sel')
    data,starts=read(root,name)
    parts=[]
    for doc,start in enumerate(starts[:-1].tolist()):
        if int(starts[doc+1])-start<width:continue
        x,t,s,p=batch(data,starts,start,1,width)
        z,h,_=net(x,s,p,True)
        logp=z[0].log_softmax(-1)
        loss=-logp.gather(-1,t.view(width,1,1).expand(-1,4,1)).squeeze(-1)/math.log(2)
        entropy=-(logp[:,0].exp()*logp[:,0]).sum(-1)/math.log(2)
        parts.append((loss,h[0],entropy,p[0]+1,torch.full((width,),doc),x[0],t[0]))
        if len(parts)==limit:break
    assert len(parts)==limit
    return [torch.cat(xs).numpy() for xs in zip(*parts)]

def fit(a,arm,edges,classes,steps=16):
    l,z,h,n,doc,prev,_=a
    features=h[:,None] if arm=='H' else z
    model=nn.Sequential(nn.Linear(features.shape[1],32),nn.GELU(),nn.Linear(32,4))
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    x=torch.tensor(features)
    mu=x.mean(0);sd=x.std(0).clamp_min(1e-5)
    g=torch.tensor(l[:,:1]-l)
    i,j=match(h,n,doc,classes[prev],edges).T
    assert len(i)>0
    units=cost(n,arm)/1e6
    c=torch.tensor(units,dtype=torch.float32)
    for step in range(steps):
        v=model((x-mu)/sd)
        pred=v-v[:,:1]
        if arm=='C':
            # MoR-style soft routing: expected CE plus dual price per additional MFLOP.
            penalty=.002*(step%4)
            objective=(v.softmax(1)*(-g+penalty*(c-c[:,:1]))).sum(1).mean()
        else:
            err=pred-g
            objective=err.square().mean()
            if arm=='D':objective=objective+(err[i]-err[j]).square().mean()
        opt.zero_grad(set_to_none=True);objective.backward();opt.step()
        assert torch.isfinite(objective)
    def predict(features):
        v=model((features-mu)/sd)
        return v-v[...,:1]
    return predict,dict(updates=steps,loss=float(objective.detach()),pairs=len(i))

def raw_bytes(tok):
    # Inverse of ByteLevel alphabet (IDs can end inside a UTF-8 character).
    direct=list(range(33,127))+list(range(161,173))+list(range(174,256))
    inverse={chr(i):i for i in direct}
    for j,b in enumerate(i for i in range(256) if i not in direct):inverse[chr(256+j)]=b
    return [b'']+[bytes(inverse[k] for k in tok.id_to_token(i)) for i in range(4095)]

def evaluate(net,root,tok):
    seq=raw_bytes(tok)
    classes=np.array([0 if not b else 1 if b[0]<128 else 2 if b[0]<192 else 3 for b in seq])
    train=sample(net,root,'train_sel')
    l,z,h,n,docs,prev,t=sample(net,root,'dev')
    l=l.astype(float)
    edges=np.quantile(h,np.arange(1,10)/10)
    pairs=match(h,n,docs,classes[prev],edges)
    assert len(pairs)>0
    nb=sum(len(seq[v]) for v in t)
    report=dict(bytes=nb,positions=len(l),pairs=len(pairs),edges=edges.tolist(),fixed=[],arms={},budgets={})
    c=cost(n)
    for k in range(4):
        report['fixed'].append(dict(k=k+1,bpb=l[:,k].sum()/nb,ppl=2**l[:,k].mean(),flops=c[:,k].sum()))
    rows=np.arange(len(l))
    for arm in ('D','C','H'):
        predict,report['arms'][arm]=fit(train,arm,edges,classes)
        with torch.no_grad():g=predict(torch.tensor(h[:,None] if arm=='H' else z)).numpy().astype(float)
        ca=cost(n,arm)
        for k in [1.5,2.,2.5]:
            budget=(c[:,0]+(k-1)*(c[:,1]-c[:,0])).sum()
            fixed=mix(l,c,budget)
            lower,oracle_price=bound(l,c,budget)
            price,depths,actual=choose(g,ca,budget,equalize=True)
            bits=l[rows,depths].sum()
            possible=1-lower/fixed[0]
            key=str(k)
            rec=report['budgets'].setdefault(key,dict(budget=budget,mix=fixed,lower_bpb=lower/nb,
                oracle_price=oracle_price,room=possible,gate1='POSSIBLE' if possible>=.01 else 'STOP'))
            delta=paired(l,depths,pairs)
            rec[arm]=dict(price=price,counts=np.bincount(depths,minlength=4).tolist(),flops=actual,
                          ratio=actual/budget,matched=bool(abs(actual/budget-1)<=.01),
                          swap_bits=delta,changed=int((depths[pairs[:,0]]!=depths[pairs[:,1]]).sum()),
                          bpb=bits/nb,ppl=2**(bits/len(l)))
            if arm=='D' and k==2.:
                def route(state,fn=predict,p=price):
                    g=fn(state)[0,0].detach().numpy()
                    return g,p
            if arm=='H':
                best=min(fixed[0]/nb,rec['C']['bpb'])
                rec['D_gain_vs_stronger']=1-rec['D']['bpb']/best
                rec['screen_only']=bool(rec['D_gain_vs_stronger']>=.01 and rec['D']['matched']
                                         and rec['C']['matched'] and rec['D']['swap_bits']>0)
    return report,route
