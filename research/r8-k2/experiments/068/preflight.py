"""One full R training update, CPU checkpoint restore, exact next update on held scheduling boundary."""
from pathlib import Path
import sys,torch,io,json,hashlib
import worker
from model import R,read,batch
def fingerprint(m):return hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in m.parameters())).hexdigest()
def run(folder):
    torch.set_num_threads(1);torch.manual_seed(67)
    torch.use_deterministic_algorithms(True)
    m=R();opt=torch.optim.AdamW(m.parameters(),lr=.0003)
    data=read(folder,'train_main')
    assert data[0].numel()>=4096**2
    # Vectorized independent boundary audit over the complete learning schedule.
    starts=data[1][:-1];starts=starts[starts<4096**2]
    for i in range(0,4096,128):
        x,y,s,p=batch(*data,i*4096,128*8,512)
        assert torch.equal(y.flatten(),data[0][i*4096:(i+128)*4096])
        assert (x==0).sum()==((starts>=i*4096)&(starts<(i+128)*4096)).sum()
        a=x.flatten()[1:];b=y.flatten()[:-1]
        assert torch.all((a==0)|(a==b)) and p.min()>=0 and p.max()<512
    a=float(worker.step(m,opt,data,1))
    buf=io.BytesIO();torch.save([m.state_dict(),opt.state_dict()],buf)
    before=fingerprint(m)
    def resume(model,optim):
        loss=float(worker.step(model,optim,data,2))
        return loss,fingerprint(model)
    b,after=resume(m,opt)
    m2=R();opt2=torch.optim.AdamW(m2.parameters(),lr=.0003)
    w,o=torch.load(io.BytesIO(buf.getvalue()),map_location='cpu',weights_only=True)
    m2.load_state_dict(w);opt2.load_state_dict(o)
    assert before!=after and (b,after)==resume(m2,opt2)
    print(json.dumps(dict(schedule=4096,positions=4096**2,bos=len(starts),unused=len(data[0])-4096**2,
                          fp32=[a,b],before=before,after=after,restore_next_exact=True),sort_keys=True))
if __name__=='__main__':run(Path(sys.argv[1]))
