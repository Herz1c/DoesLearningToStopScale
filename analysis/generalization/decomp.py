import json,collections,numpy as np,re
R='runs/stop_v3/'
mk=re.compile(r'\s*(wait|but|alternatively|hmm|maybe|perhaps|however|actually|let me (check|verify|double)|no,)',re.I)
def feats(r):
    t=r['text'].split('</think>')[0]; P=[p for p in t.split('\n\n') if p.strip()]
    k=sum(bool(mk.match(p)) for p in P); return r['thinking_tokens'],len(P),k,len(P)-k
for name,p in [('dev','dev/base/rollouts.jsonl'),('cal','archive/runs/4b_long_cal/rollouts.jsonl')]:
    d=collections.defaultdict(list)
    for l in open(R+p):
        r=json.loads(l)
        if r['correct'] and r['closed'] and r['thinking_tokens']>50: d[r['question_id']].append(feats(r))
    for lo,hi in [(500,2000),(2000,8000),(8000,1e9)]:
        X=[]
        nq=0
        for q,v in d.items():
            if len(v)<2: continue
            v=np.array(v,float); m=np.exp(np.log(v[:,0]).mean())
            if not lo<=m<hi: continue
            nq+=1; lv=np.log(np.c_[v[:,0],v[:,1],v[:,0]/v[:,1],v[:,2]+1,v[:,3]+1]); X.append(lv-lv.mean(0))
        X=np.concatenate(X); L=X[:,0]; tot=(L**2).sum()
        # marker-led vs other paragraph growth per unit of log length
        sl=lambda y:(L*y).sum()/tot
        print(name,(lo,hi),'q',nq,'n',len(X),'share of within-question length variance: paragraph count %.2f, tokens per paragraph %.2f | d log(marker-led paras)/d log L %.2f, d log(other paras)/d log L %.2f'%(sl(X[:,1]),sl(X[:,2]),sl(X[:,3]),sl(X[:,4])))
