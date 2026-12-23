import json,sys,numpy as np,collections
R='runs/stop_v3/dev/'
def load(n):
    d=collections.defaultdict(list)
    for l in open(R+n+'/rollouts.jsonl'):
        r=json.loads(l); d[r['question_id']].append((r['thinking_tokens'],r['correct'],r['closed'],r['tokens'],r['domain']))
    return d
b=load('base')
qs=sorted(b)
gm=lambda v:np.exp(np.mean(np.log(np.maximum(v,1))))
B={q:gm([x[0] for x in b[q]]) for q in qs}
# split-half base-vs-base slope for attenuation reference
def fit(x,y):
    x=np.log(x);y=np.log(y);s,i=np.polyfit(x,y,1);return s,i,np.corrcoef(x,y)[0,1]
h1=np.array([gm([x[0] for x in b[q][:2]]) for q in qs]);h2=np.array([gm([x[0] for x in b[q][2:]]) for q in qs])
print('base half vs half: slope %.3f r %.3f'%(fit(h1,h2)[0],fit(h1,h2)[2]))
edges=[(0,500),(500,2000),(2000,8000),(8000,1e9)]
print('run            slope  r   acc | matched ratio & acc delta (pp) by base geo-mean thinking <.5k .5-2k 2-8k >8k (n)')
for n in ['e1','e2a','e2b','e2c','e2d','e3a_step50','e3b_step40','e3b_step50']:
    d=load(n); y=np.array([gm([x[0] for x in d[q]]) for q in qs]); x=np.array([B[q] for q in qs])
    s,i,r=fit(x,y)
    out=[]
    for lo,hi in edges:
        m=(x>=lo)&(x<hi); q2=[q for q,k in zip(qs,m) if k]
        ra=np.exp(np.mean(np.log(y[m]/x[m]))); da=100*(np.mean([np.mean([t[1] for t in d[q]]) for q in q2])-np.mean([np.mean([t[1] for t in b[q]]) for q in q2]))
        out.append('%.2f/%+.1f(%d)'%(ra,da,m.sum()))
    print('%-13s %.3f %.3f %.1f | %s'%(n,s,r,100*np.mean([t[1] for q in qs for t in d[q]]),'  '.join(out)))
