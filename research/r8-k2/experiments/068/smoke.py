import json,hashlib,math,sys
from pathlib import Path
import torch
from tokenizers import Tokenizer
import numpy as np
from model import R,Stream,batch,read,loss
from gates import evaluate,cost,raw_bytes
from codec import roundtrip
from test_model import check
def same(a,b):
    return torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
def sha(x):return hashlib.sha256(x).hexdigest()
def digest(m):
    return sha(b''.join(x.detach().numpy().tobytes() for x in m.parameters()))
def save(p,d):p.write_text(json.dumps(d,sort_keys=True,allow_nan=False,indent=2)+'\n')
@torch.no_grad()
def audit(net,route,dev):
    x,t,s,p=batch(*dev,0,1,512)
    l,h,kv=net(x,s,p,True)
    z=x.clone();z[0,257:]=1+z[0,257:]%4095
    w,j,v=net(z,s,p,True)
    def take(t,a):
        g,pr=route(a)
        return int(np.argmax(g-pr*cost([t],'D')[0]))+1
    assert same(l[:,:257],w[:,:257]) and same(h[:,:257],j[:,:257])
    assert not same(l[:,257:],w[:,257:])
    for a,b in zip(kv,v):
        for va,vb in zip(a,b):assert same(va[:,:,:257],vb[:,:,:257])
    for i in range(257):
        assert take(int(p[0,i])+1,h[:,i:i+1])==take(int(p[0,i])+1,j[:,i:i+1])
    forced=torch.ones_like(x)
    base,_,_=net(x,s,p,True,forced)
    assert same(base[:,:,3],l[:,:,0])
    for i in (0,1,127,255,510):
        for k in (2,3,4):
            q=forced.clone();q[0,i]=k
            alt,u,items=net(x,s,p,True,q)
            assert same(alt[:,i,3],l[:,i,k-1]) and not same(alt[:,i,3],base[:,i,3])
            assert same(alt[:,i+1:],base[:,i+1:]) and same(u,h)
            for a,b in zip(kv,items):
                for va,vb in zip(a,b):assert same(va,vb)
    # Active incremental computation with real variable passes, no mask-only shortcut.
    streams=[Stream(net) for _ in range(4)]
    one=None;maxerr=0.
    for i in range(40):
        if p[0,i]==0:streams=[Stream(net) for _ in range(4)]
        outs=[]
        for k,st in enumerate(streams,1):
            choose=k if i%7==0 else 1
            o,sh,_=st.step(int(x[0,i]),lambda h:choose)
            err=float((o-l[0,i,choose-1]).abs().max())
            maxerr=max(maxerr,err)
            if k==1:one=sh
            else:assert same(sh,one)
            outs.append(o)
            for a,b in zip(st.history,streams[0].history):
                for va,vb in zip(a,b):assert same(va,vb)
        if i%7:assert all(same(outs[0],v) for v in outs)
    assert maxerr<1e-4
    # Negative control for the context cut. A differing token outside the new row is invisible.
    long=torch.arange(1024)%4095+1
    off=torch.tensor([0,1024])
    def tail(z):
        a,b,c,d=batch(z,off,512,1,16)
        return net(a,c,d)
    r=tail(long);long[0]+=1;assert same(tail(long),r)
    long[511]+=1;assert not same(tail(long),r)
    # Free generation is diagnostic only.
    ref=Stream(net);prev=0;ids=[]
    for i in range(80):
        scores,_,_=ref.step(prev,lambda a:take(ref.t,a))
        prev=int(scores[1:].argmax())+1
        ids.append(prev)
    cycles=[k for k in range(1,17) if any(ids[i:i+4*k]==ids[i:i+k]*4 for i in range(81-4*k))]
    return dict(future=257,changed_suffix=255,depth_interventions=15,history_pairs=6,stream_steps=40,
                stream_paths=4,stream_vs_batch_max_abs=maxerr,changed_prefix_outside_window='invisible',
                changed_boundary='visible',negative_controls=True,free_ids=ids,short_cycles=cycles,bit_diffs=0,
                prefix_sha=sha(l[:,:257].numpy().tobytes()))
def main(folder,out):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    check()
    torch.manual_seed(67);m=R()
    tok=Tokenizer.from_file(str(folder/'bpe.json'))
    assert len(raw_bytes(tok))==4096
    opt=torch.optim.AdamW(m.parameters(),lr=3e-4)
    start=digest(m)
    train=read(folder,'train_main')
    losses=[]
    for i in range(12):
        x,t,s,p=batch(*train,i*128,2,64)
        opt.zero_grad(set_to_none=True)
        ce=loss(m(x,s,p),t)
        ce.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step();losses.append(float(ce.detach()))
    assert digest(m)!=start
    m.eval()
    metrics,route=evaluate(m,folder,tok)
    dev=read(folder,'dev')
    audit_out=audit(m,route,dev)
    streams=[]
    raw_hashes=json.loads((folder/'dev.articles.json').read_text())
    for i,(a,b) in enumerate(zip(dev[1],dev[1][1:])):
        if not 80<=int(b-a)<=320:continue
        encoded,dec=roundtrip(m,route,dev[0][a:b].tolist(),tok)
        assert dec['raw_sha']==raw_hashes[i][3]
        dec['index']=i
        (out/f'dev{len(streams)}.ac').write_bytes(encoded)
        streams.append(dec)
        if len(streams)==3:break
    assert len(streams)==3
    save(out/'smoke.json',dict(initial=start,final=digest(m),params=sum(p.numel() for p in m.parameters()),
             losses=losses,smoke_positions=12*128,audit=audit_out,arithmetic=streams,gate=metrics))
    print('CPU audit PASS',len(streams),sum(u['bytes'] for u in streams))
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
