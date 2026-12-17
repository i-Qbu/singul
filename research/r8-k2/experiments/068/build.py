"""Priority by whole article, disjoint BPE fitting set, no text samples or model access to test."""
from pathlib import Path
import ctypes as ct,gzip,hashlib,json,unicodedata,re,sys,os
import numpy as np
from tokenizers import Tokenizer,models,pre_tokenizers,trainers,decoders
raw=Path(__file__).resolve().parent/'raw_wiki'
def sha(x):return hashlib.sha256(x).hexdigest()
def norm(x):return ''.join(unicodedata.normalize('NFKC',x).casefold().split())
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=1)+'\n')
lib=ct.CDLL(str(Path(os.environ.get('GRAMS','./grams.so')).resolve()))
lib.probe.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t,ct.c_int]
class Index:
    def __init__(self,bits=23):self.arr=np.zeros(1<<bits,dtype=np.uint64)
    def lookup(self,x,op):
        v=np.frombuffer(x.encode('utf-32le'),dtype='<u4') if isinstance(x,str) else np.ascontiguousarray(x,dtype='<u4')
        ans=lib.probe(self.arr.ctypes.data,len(self.arr)-1,v.ctypes.data,len(v),op)
        assert ans>=0
        return bool(ans)
    def add(self,x):self.lookup(x,1)
    def hit(self,x):return self.lookup(x,0)
def articles():
    meta=(raw/'SOURCE_META.json').read_bytes()
    assert sha(meta)=='f5f7cb8ffc6e0728edf0caa2238c437831d0323e2f1d25f9a7ac8b7027c08149'
    m=json.loads(meta)
    src=raw/m['extracted_file']
    assert src.stat().st_size==m['extracted_bytes'] and sha(src.read_bytes())==m['extracted_sha256']
    seen=set(); groups={}; out=[]; ids=set()
    with gzip.open(src) as f:
        for row in f:
            a=json.loads(row)
            uid=str(a['id']);assert uid not in ids;ids.add(uid)
            text=a['text']; z=norm(text)
            if len(z)<13:continue
            hx=sha(z.encode())
            if hx in seen:continue
            seen.add(hx)
            # Cluster matching normalized opening and ending. Retain one deterministic representative.
            key=sha((z[:96]+'\0'+z[-96:]).encode())
            if key in groups:continue
            groups[key]=uid
            out.append((key,uid,text,z,a['url']))
    assert len(ids)==45000
    out.sort()
    print('dedup',len(ids),len(seen),len(out),flush=True)
    return out,dict(source=len(ids),distinct=len(seen),clusters=len(out),meta=sha(meta),source_sha=m['extracted_sha256'])
def fit(anchors):
    tok=Tokenizer(models.BPE())
    tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder=decoders.ByteLevel()
    tok.train_from_iterator((r[2] for r in anchors),trainer=trainers.BpeTrainer(vocab_size=4095,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=False))
    assert tok.get_vocab_size()==4095
    return tok
def select(rows,tok,anchors):
    sets={}; stats={}; protected=[]; bad=set()
    for name,goal,lo,hi in [('sealed_test',2**20,0,30),('dev',2**18,30,45),('train_sel',2**20,45,75),('train_main',2**24,75,256)]:
        docs=[];count=0;char_drop=token_drop=0
        for r in rows:
            if not lo<=int(r[0][:2],16)<hi:continue
            if any(c.hit(r[3]) for c,t in protected):
                char_drop+=1;bad.add(r[0]);continue
            enc=tok.encode(r[2]).ids
            ids=np.array(enc,dtype='<u2')+1
            if any(t.hit(ids) for c,t in protected):
                token_drop+=1;bad.add(r[0]);continue
            assert tok.decode(enc).encode()==r[2].encode()
            count+=len(ids)
            docs.append((r,ids))
            if count>=goal:break
        if name!='train_main':
            c=Index();t=Index()
            for r,ids in docs:c.add(r[3]);t.add(ids)
            protected.append((c,t))
        stats[name]=dict(articles=len(docs),tokens=count,requested=goal,bytes=sum(len(r[2].encode()) for r,_ in docs),char_drop=char_drop,token_drop=token_drop,roundtrip=len(docs))
        print(name,stats[name],flush=True)
        sets[name]=docs
    return sets,stats
def crosscheck(sets):
    checks={}
    for i,n in enumerate(sets):
        if i==3:break
        c=Index();t=Index()
        for r,ids in sets[n]:c.add(r[3]);t.add(ids)
        for m in list(sets)[i+1:]:
            vals=[sum(c.hit(r[3]) for r,ids in sets[m]),sum(t.hit(ids) for r,ids in sets[m])]
            assert vals==[0,0]
            checks[n+' / '+m]=vals
    return checks
def build(dest):
    from order import ranked
    rows,info=articles()
    rows=ranked(rows)
    anchors=[];sz=0
    for r in rows:
        if int(r[0][:2],16)>=75:
            anchors.append(r);sz+=len(r[2])
            if sz>=650000:break
    for step in range(15):
        print('fit',step,len(anchors),sum(len(r[2]) for r in anchors),flush=True)
        tok=fit(anchors)
        sets,stats=select(rows,tok,anchors)
        good={r[0] for r,_ in sets['train_main']}
        if all(r[0] in good for r in anchors):break
        anchors=[r for r in anchors if r[0] in good]
    else:raise RuntimeError('BPE training set did not stabilize')
    info.update(splits=stats,fit_ids=[r[1] for r in anchors],iteration=step+1,pairs=crosscheck(sets))
    dest.mkdir(exist_ok=True)
    # No lexical special token. ID zero is exclusively structural BOS.
    dump(dest/'bpe.json',json.loads(tok.to_str()))
    for name,docs in sets.items():
        offsets=[0];index=[]
        with (dest/(name+'.u16')).open('wb') as fp:
            for r,ids in docs:
                ids.tofile(fp);offsets.append(offsets[-1]+len(ids))
                index.append([r[1],r[0],r[4],sha(r[2].encode())])
        np.array(offsets,dtype='<u4').tofile(dest/(name+'.idx'))
        dump(dest/(name+'.articles.json'),index)
    dump(dest/'summary.json',info)
if __name__=='__main__':build(Path(sys.argv[1]))
