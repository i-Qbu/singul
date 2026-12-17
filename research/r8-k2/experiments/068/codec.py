"""Integer arithmetic coding. No teacher probabilities, choices or states in the bitstream."""
import bisect,struct,math,hashlib
import numpy as np
import torch
from model import Stream
from gates import cost
FULL=1<<32
HALF=FULL//2
Q=HALF//2
TOT=1<<20
def integer_cdf(p):
    x=np.cumsum(p,dtype=np.float64)
    out=np.arange(len(p)+1,dtype=np.int64)
    out[1:]+=np.floor((TOT-len(p))*x/x[-1]).astype(np.int64)
    out[-1]=TOT
    assert out[-1]==TOT and np.all(np.diff(out)>0)
    return out
class coder:
    def __init__(self):
        self.a=0;self.b=FULL-1;self.pending=0;self.bits=[]
    def send(self,b):
        self.bits.append(b);self.bits.extend([1-b]*self.pending);self.pending=0
    def scale(self,c,t):
        r=self.b-self.a+1
        self.b=self.a+r*int(c[t+1])//TOT-1
        self.a+=r*int(c[t])//TOT
        while True:
            if self.b<HALF:offset=0;self.send(0)
            elif self.a>=HALF:offset=HALF;self.send(1)
            elif self.a>=Q and self.b<3*Q:offset=Q;self.pending+=1
            else:break
            self.a=(self.a-offset)*2
            self.b=(self.b-offset)*2+1
            self.shift(offset)
    def shift(self,u):pass
    def put(self,c,t):self.scale(c,t)
    def finish(self):
        self.pending+=1
        self.send(int(self.a>=Q))
        return np.packbits(self.bits).tobytes()
class decoder(coder):
    def __init__(self,buf):
        super().__init__()
        self.source=iter(np.unpackbits(np.frombuffer(buf,dtype=np.uint8)).tolist())
        self.value=0
        for _ in range(32):self.shift(0)
    def shift(self,u):self.value=(self.value-u)*2+next(self.source,0)
    def send(self,b):self.pending=0
    def get(self,c):
        f=((self.value-self.a+1)*TOT-1)//(self.b-self.a+1)
        t=bisect.bisect_right(c,f)-1
        self.scale(c,t)
        return t

@torch.no_grad()
def roundtrip(net,route,ids,tok):
    def process(stream,n,teacher=None):
        ref=Stream(net);prev=0;out=[];trace=hashlib.sha256();bits=quant=0.
        def select(h):
            gain,price=route(h)
            return 1+(gain-price*cost([ref.t],'D')[0]).argmax()
        for i in range(n):
            z,_,k=ref.step(prev,select)
            logp=z.double().log_softmax(0).numpy()
            c=integer_cdf(np.exp(logp))
            trace.update(bytes([k]));trace.update(c.tobytes())
            if teacher is None:t=stream.get(c)
            else:
                t=int(teacher[i])
                stream.put(c,t)
            assert t>0
            bits-=logp[t]/math.log(2);quant-=math.log2((c[t+1]-c[t])/TOT)
            out.append(t);prev=t
        return out,trace.hexdigest(),bits,quant
    enc=coder()
    target,trace,bits,qbits=process(enc,len(ids),ids)
    buf=struct.pack('>I',len(ids))+enc.finish()
    # Decoder sees only uint32 count, arithmetic stream and shared model/price/BPE.
    got,check,_,_=process(decoder(buf[4:]),struct.unpack('>I',buf[:4])[0])
    assert check==trace and target==got
    def raw(v):return tok.decode([x-1 for x in v]).encode()
    b=raw(target)
    assert raw(got)==b
    return buf,dict(tokens=len(ids),bytes=len(b),raw_sha=hashlib.sha256(b).hexdigest(),cdf_sha=trace,
        ideal_bpb=bits/len(b),ppl=2**(bits/len(ids)),integer_ideal_bpb=qbits/len(b),file_bits=len(buf)*8,
        file_bpb=len(buf)*8/len(b),exact=True)
