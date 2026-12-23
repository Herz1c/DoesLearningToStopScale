import json,collections,numpy as np,zlib
R='runs/stop_v3/'
def rows(p):
    for l in open(p): yield json.loads(l)
def loop(t):
    # share of 8-gram word windows already seen earlier in the trace
    w=t.split(); s=set(); rep=0; n=0
    for i in range(0,len(w)-8):
        g=' '.join(w[i:i+8]); n+=1
        if g in s: rep+=1
        else: s.add(g)
    tail=t[-6000:].encode(); z=len(zlib.compress(tail))/max(1,len(tail))
    return rep/max(1,n),z
for name,p in [('dev base (4 draws)','dev/base/rollouts.jsonl'),('long_cal (draws/q)','archive/runs/4b_long_cal/rollouts.jsonl')]:
    d=collections.defaultdict(list)
    for r in rows(R+p):
        t=r['text'].split('</think>')[0]; a,z=loop(t)
        d[r['question_id']].append((r['thinking_tokens'],r['correct'],r['closed'],a,z,r['domain']))
    print('\n##',name,'questions',len(d),'draws',collections.Counter(len(v) for v in d.values()).most_common(3))
    B=collections.defaultdict(list)
    for q,v in d.items():
        L=np.array([x[0] for x in v],float); c=np.array([x[1] for x in v],bool); m=np.exp(np.log(np.maximum(L,1)).mean())
        b=0 if m<500 else 1 if m<2000 else 2 if m<8000 else 3
        B[b].append((L,c,v))
    for b in sorted(B):
        rat=[];sd=[];eligible=0;tok=0;lcor=[];linc=[];within=[]
        for L,c,v in B[b]:
            tok+=L.sum()
            if c.sum()>=2:
                eligible+=1; lc=L[c]; rat.append(lc.min()/lc.mean()); sd.append(np.log(lc).std(ddof=1))
            if c.any() and (~c).any(): within.append(np.log(L[~c]).mean()-np.log(L[c]).mean())
        allv=[x for _,_,v in B[b] for x in v]
        print(['<.5k','.5-2k','2-8k','>=8k'][b],'q',len(B[b]),'tokens %.2fM'%(tok/1e6),'with>=2 correct',eligible,
          '| shortest/mean correct %.2f'%np.mean(rat) if rat else '','sd log len %.2f'%np.mean(sd) if sd else '',
          '| wrong/right length ratio %.2f (n=%d)'%(np.exp(np.mean(within)),len(within)) if within else '',
          '| not closed %.1f%%'%(100*np.mean([not x[2] for x in allv])),'repeat-8gram share %.2f'%np.average([x[3] for x in allv],weights=[x[0]+1 for x in allv]),
          'traces with tail compress<.12: %.1f%%'%(100*np.mean([x[4]<.12 for x in allv])))
