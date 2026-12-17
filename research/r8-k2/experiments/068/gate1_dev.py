"""Post-return gate 1. Re-score complete dev documents locally, never read the sealed stream."""
import io,json,sys,zipfile,math
from pathlib import Path
import numpy as np
import torch
from model import R,read,batch
from gates import bound,mix,cost

@torch.no_grad()
def score(net,dev):
    data,offsets=dev
    all_loss=[];lengths=[]
    for start,end in zip(offsets.tolist(),offsets[1:].tolist()):
        for i in range(start,end,512):
            width=min(512,end-i)
            x,y,s,pos=batch(data,offsets,i,1,width)
            scores=net(x,s,pos)[0]
            losses=-scores.log_softmax(-1).gather(2,y.reshape(width,1,1).expand(-1,4,1)).squeeze(-1)/math.log(2)
            all_loss.append(losses.double().cpu().numpy())
            lengths.extend(range(1,width+1))
    assert len(lengths)==len(data)
    return np.concatenate(all_loss),cost(lengths)
def report(losses,c,nb):
    out={}
    for k in [1.5,2.,2.5]:
        budget=float((c[:,0]+(k-1)*(c[:,1]-c[:,0])).sum())
        lower,price=bound(losses,c,budget)
        fixed=mix(losses,c,budget)
        out[str(k)]=dict(fixed=fixed,lower_bpb=lower/nb,mix_bpb=fixed[0]/nb,price=price,budget=budget,
                         room=1-lower/fixed[0],gate1='STOP' if 1-lower/fixed[0]<.01 else 'POSSIBLE')
    return out
def main():
    try:
        import launch
    except ImportError as exc:
        raise RuntimeError("gate1_dev.main() requires the internal remote launcher module (excluded from the public release); use score()/report() directly.") from exc
    torch.set_num_threads(1)
    ledger=json.loads((launch.STATE/'ledger.json').read_text())
    if not ledger['done'] or ledger['active'] is not None:raise RuntimeError('unresolved job')
    job=ledger['job']
    b=(launch.STATE/job['id']/'return.bin').read_bytes()
    if launch.sha(b)!=ledger['result_sha'] or launch.sha(launch.package())!=job['sha']:raise RuntimeError('hash')
    launch.verify(b,job,'finished')
    with zipfile.ZipFile(io.BytesIO(launch.opened(b))) as z:
        net=R().eval()
        net.load_state_dict(torch.load(io.BytesIO(z.read('state.pt')),weights_only=True,map_location='cpu')['model'])
    path=launch.BASE/'ranked'
    data=read(path,'dev')
    meta=json.loads((path/'summary.json').read_text())['splits']['dev']
    losses,c=score(net,data)
    if len(losses)!=meta['tokens']:raise ValueError('position count')
    print(json.dumps(report(losses,c,meta['bytes']),indent=1,allow_nan=False))
if __name__=='__main__':main()
