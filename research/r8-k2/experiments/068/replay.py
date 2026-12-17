"""Rebuild in a temporary directory. Hash the regenerated artifacts, not the originals."""
import hashlib,os,subprocess,sys,tempfile
from pathlib import Path
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def manifest(path):
    return {line.split('  ',1)[1]:line[:64] for line in Path(path).read_text().splitlines()}
def run(*args,**kw):
    subprocess.run(list(map(str,args)),check=True,**kw)
def py(*args,**kw):run(sys.executable,'-B',*args,**kw)
with tempfile.TemporaryDirectory(prefix='natural068-') as tmp:
    root=Path(tmp);out=root/'primary';out.mkdir()
    data=root/'ranked'
    for name,var in [('grams','GRAMS'),('priority','RANK')]:
        lib=root/(name+'.so')
        run('g++','-std=c++20','-O3','-fPIC','-shared',name+'.cpp','-o',lib)
        os.environ[var]=str(lib)
    py('check_data.py')
    py('build.py',data)
    py('controls.py',data)
    want=manifest('expected.sha256')
    def verify(folder):
        paths={str(f.relative_to(root)):digest(f) for f in folder.iterdir() if f.is_file()}
        expected={k:v for k,v in want.items() if k.startswith(folder.name+'/')}
        if paths!=expected:
            raise ValueError([k for k in set(paths)|set(expected) if paths.get(k)!=expected.get(k)])
        print(folder.name,len(paths),'sha256 OK',flush=True)
    verify(data)
    for test in ['test_gate.py','test_codec.py','test_worker.py']:py(test)
    py('smoke.py',data,out)
    with (out/'preflight.json').open('wb') as f:py('preflight.py',data,stdout=f)
    with (out/'offline.json').open('wb') as f:py('test_offline.py',stdout=f)
    verify(out)
    for k in ['grams.so','priority.so']:
        if digest(root/k)!=want[k]:raise ValueError(k)
    assert set(want)=={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
    print('rebuilt',len(want),'files, all SHA-256 match')
