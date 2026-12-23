import sys
from st import *; import re
def sv(d):
    g=(d@d.T if d.shape[0]<=d.shape[1] else d.T@d).astype('f8')
    return np.sqrt(np.maximum(np.linalg.eigvalsh(g)[::-1],0))
def analyse(a,b):
    d=(b-a).astype('f4'); n=float(np.linalg.norm(d)); rel=n/float(np.linalg.norm(a))
    if n==0: return 'IDENTICAL'
    s=sv(d); rng=np.random.default_rng(0); f=sv(d*rng.choice(np.array([-1,1],'f4'),d.shape))
    r=int(np.argmax(s<=f)) if (s<=f).any() else len(s)
    e=(s**2)/(s**2).sum()
    rat=s[:200]/s[1:201]; top=np.argsort(-rat[2:])[:3]+3
    return 'rel %.2e chg %.2f signflip-rank %d (edge %.3g) gaps@%s E1 %.2f E16 %.2f E32 %.2f E64 %.2f | s: %s'%(rel,(d!=0).mean(),r,f[0],','.join('%d(x%.2f)'%(t,rat[t-1]) for t in top),e[0],e[:16].sum(),e[:32].sum(),e[:64].sum(),' '.join('%.3g'%s[i] for i in (0,1,3,7,11,15,16,17,23,31,32,33,47,63,64,65,127,128) if i<len(s)))
if __name__=='__main__':
    B,F=Repo(sys.argv[1]),Repo(sys.argv[2])
    for k in sys.argv[3:]:
        try:
            m=re.match(r'(.*)\[(\d+)\]$',k)
            if m: 
                def sl(R):
                    kk=m[1]; o,h=R.hdr(R.map[kk]); i=h[kk]; p=int(np.prod(i['shape'][1:]))*2; st=o+i['data_offsets'][0]+int(m[2])*p
                    x=get(R.b+R.map[kk],(st,st+p-1)); return (np.frombuffer(x,'<u2').astype('<u4')<<16).view('<f4').reshape(i['shape'][1:])
                a,b=sl(B),sl(F)
            else: a,b=B.t(k),F.t(k)
            if a.ndim==1: print(k,a.shape,'changed %.3f'%(a!=b).mean(),flush=True); continue
            print(k.replace('model.language_model.',''),a.shape,analyse(a,b),flush=True)
        except Exception as e: print(k,'ERR',repr(e)[:200],flush=True)
