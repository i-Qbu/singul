import ctypes as ct,os
from pathlib import Path
import numpy as np
def ranked(rows):
    lib=ct.CDLL(str(Path(os.environ.get('RANK','./priority.so')).resolve()))
    lib.rank13.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_char_p,ct.c_size_t,ct.c_uint16]
    cells=np.zeros(2**29,dtype='uint32')
    def freq(r,i=0):
        return lib.rank13(cells.ctypes.data,len(cells)-1,r[3].encode('utf-32le'),len(r[3]),i)
    for i,r in enumerate(rows,1):freq(r,i)
    return sorted(rows,key=lambda r: (freq(r) if int(r[0][:2],16)<75 else 65536,r[0]))
