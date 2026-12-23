import json,collections,numpy as np
R='runs/stop_v3/'
def load(p):
    d=collections.defaultdict(list)
    for l in open(R+p):
        r=json.loads(l); d[r['question_id']].append((r['thinking_tokens'],r['correct']))
    return d
rng=np.random.default_rng(0)
def sim(d,k,name,gate=8000):
    q=[v for v in d.values() if np.exp(np.mean([np.log(max(x[0],1)) for x in v]))>=gate]
    p=np.array([np.mean([x[1] for x in v]) for v in q]); n=len(p)
    # two identical models: draw k and k binomials per resampled question; shrink p toward pooled via beta to limit 0/1 degeneracy
    m=len(q[0]); a=p.mean()*1.0; pp=(p*m+a)/(m+1); D=[]
    for _ in range(4000):
        i=rng.integers(0,n,n); D.append((rng.binomial(k,pp[i])/k-rng.binomial(k,pp[i])/k).mean())
    D=100*np.array(D); print('%s: %d questions, %d draws each: identical models differ by sd %.1f pp; P(drop worse than -3 pp by chance) %.0f%%'%(name,n,k,D.std(),100*(D<-3).mean()))
b=load('dev/base/rollouts.jsonl'); c=load('archive/runs/4b_long_cal/rollouts.jsonl')
sim(b,4,'dev >=8k'); sim(b,4,'dev 2-8k+',2000); sim(c,2,'cal >=8k'); sim(c,4,'cal >=8k'); sim(c,8,'cal >=8k')
