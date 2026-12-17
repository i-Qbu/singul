"""R only. Runs in a fresh verified L4 cell. No network entry points here."""
import hashlib,io,json,math,os,time,zipfile
from pathlib import Path
import torch
from model import R,read,batch,loss
STEPS=4096
BATCH=8
WIDTH=512
SEED=67
PARAMS=5773824
def feasible(done,elapsed,left):
    return (0<done<=STEPS and math.isfinite(elapsed) and elapsed>0 and
            (STEPS-done)*elapsed/done*1.05<=left)
def sha(data):return hashlib.sha256(data).hexdigest()
def atomic(path,data):
    tmp=path.with_suffix('.partial')
    tmp.write_bytes(data)
    os.replace(tmp,path)

def pack(job,root,model,opt,meta):
    buf=io.BytesIO()
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),
                    gpu_rng=torch.cuda.get_rng_state() if meta['device']=='cuda' else None,
                    position=meta['steps']*4096,source=job['sha']),buf)
    blob=buf.getvalue()
    meta=dict(meta,id=job['id'],sha=job['sha'],weight_sha=sha(blob))
    ret=io.BytesIO()
    with zipfile.ZipFile(ret,'w') as z:
        z.writestr('state.pt',blob)
        z.writestr('receipt.json',json.dumps(meta,sort_keys=True,allow_nan=False))
    b=ret.getvalue()
    atomic(root/'return.bin',sha(b).encode()+b'\n'+b)
    flag='done.txt' if meta['status']=='finished' else 'aborted.txt'
    atomic(root/flag,(job['id']+' '+job['sha']).encode())

def step(net,opt,data,i):
    x,y,seg,pos=batch(*data,(i-1)*4096,BATCH,WIDTH)
    opt.zero_grad(set_to_none=True)
    objective=loss(net(x,seg,pos),y)
    objective.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return objective.detach()

def work(job,root):
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('need one CUDA GPU')
    gpu=torch.cuda.get_device_name(0)
    if gpu.split()[-1:]!=['L4']:raise RuntimeError('need L4')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(SEED)
    net=R().float().cuda().train()
    if sum(p.numel() for p in net.parameters())!=PARAMS:raise ValueError('shape')
    opt=torch.optim.AdamW(net.parameters(),lr=.0003)
    data=tuple(x.cuda() for x in read(root/'src'/'ranked','train_main'))
    if len(data[0])<4096*STEPS:raise ValueError('too few tokens')
    meta=dict(device='cuda',gpu=gpu,dtype='fp32',seed=SEED,batch=BATCH,width=WIDTH,arm='R',
              params=PARAMS,steps=0,status='budget_stop',trace=[],torch_version=str(torch.__version__))
    torch.cuda.synchronize()
    start=time.monotonic()
    for i in range(1,STEPS+1):
        if time.time()>=job['stop']:break
        obj=step(net,opt,data,i)
        meta['steps']=i
        if i%100==0 or i==STEPS:
            torch.cuda.synchronize()
            elapsed=time.monotonic()-start
            left=job['stop']-time.time()
            meta['trace'].append([i,elapsed,float(obj),i*4096/elapsed,left])
            if i==STEPS:
                if left>=0:meta['status']='finished'
                break
            if not feasible(i,elapsed,left):break
    pack(job,root,net,opt,meta)
