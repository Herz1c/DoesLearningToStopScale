import json,struct,urllib.request,os,hashlib,numpy as np
from concurrent.futures import ThreadPoolExecutor
C='runs/forensics_cache'; os.makedirs(C,exist_ok=True)
def _one(url,a,b):
    import time
    for i in range(8):
        try:
            r=urllib.request.Request(url,headers={'User-Agent':'python'})
            if a is not None: r.add_header('Range','bytes=%d-%d'%(a,b))
            d=urllib.request.urlopen(r,timeout=30).read()
            if a is None or len(d)==b-a+1: return d
        except Exception as e:
            if getattr(e,'code',None) in (401,403,404): raise
            err=e; time.sleep(0.5*(i+1))
    raise err
POOL=ThreadPoolExecutor(12)
def get(url,rng=None):
    k=os.path.join(C,hashlib.sha1((url+str(rng)).encode()).hexdigest())
    if os.path.exists(k): return open(k,'rb').read()
    if rng is None: d=_one(url,None,None)
    else:
        a,b=rng; S=3_000_000
        d=b''.join(POOL.map(lambda x:_one(url,x,min(x+S-1,b)),range(a,b+1,S)))
    open(k+'.t','wb').write(d); os.rename(k+'.t',k)
    return d
class Repo:
    def __init__(s,repo):
        s.b=f'https://huggingface.co/{repo}/resolve/main/'
        try: s.map=json.loads(get(s.b+'model.safetensors.index.json'))['weight_map']
        except Exception as e: s.map=None; s.err=e; return
        s.h={}
    def hdr(s,f):
        if f not in s.h:
            n=struct.unpack('<Q',get(s.b+f,(0,7)))[0]
            s.h[f]=(8+n,json.loads(get(s.b+f,(8,7+n))))
        return s.h[f]
    def info(s,k): o,h=s.hdr(s.map[k]); return h[k]
    def raw(s,k):
        o,h=s.hdr(s.map[k]); a,b=h[k]['data_offsets']; return get(s.b+s.map[k],(o+a,o+b-1)),h[k]
    def t(s,k):
        d,i=s.raw(k)
        if i['dtype']=='BF16': x=(np.frombuffer(d,'<u2').astype('<u4')<<16).view('<f4')
        elif i['dtype']=='F32': x=np.frombuffer(d,'<f4')
        elif i['dtype']=='F16': x=np.frombuffer(d,'<f2').astype('f4')
        else: raise ValueError(i['dtype'])
        return x.reshape(i['shape'])
