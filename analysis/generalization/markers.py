import json,re,collections,numpy as np
R='runs/stop_v3/dev/'
M=['wait','but','alternatively','hmm','maybe','perhaps','however','actually','let me check','double-check','another way','no,','so','therefore']
pat={m:re.compile(r'(?<![a-z])'+re.escape(m)+(r'(?![a-z])' if m[-1].isalpha() else ''),re.I) for m in M}
edges=[(0,1000),(1000,4000),(4000,8000),(8000,16000),(16000,1e9)]
for n in ['base','e2a','e2b','e2d','e3b_step50']:
    cnt=collections.defaultdict(lambda:collections.Counter()); tok=collections.Counter()
    by=collections.defaultdict(list)
    seg=collections.Counter()
    for l in open(R+n+'/rollouts.jsonl'):
        r=json.loads(l); t=r['text'].split('</think>')[0]; N=r['thinking_tokens']
        if N<50: continue
        cpt=len(t)/N
        # by depth, approximating token position by character share
        for m,p in pat.items():
            for x in p.finditer(t):
                pos=x.start()/cpt
                for lo,hi in edges:
                    if lo<=pos<hi: cnt[(lo,hi)][m]+=1
        for lo,hi in edges: tok[(lo,hi)]+=max(0,min(N,hi)-lo)
        paras=[p for p in t.split('\n\n') if p.strip()]
        k=[bool(re.match(r'\s*(wait|but|alternatively|hmm|maybe|perhaps|however|actually|let me (check|verify|double)|no,)',p,re.I)) for p in paras]
        ch=[len(p) for p in paras]
        b='<2k' if N<2000 else '2-8k' if N<8000 else '>=8k'
        by[b].append((sum(k),len(k),sum(c for c,f in zip(ch,k) if f)/max(1,sum(ch)),N,r['correct']))
    print('\n==',n,'markers per 1k thinking tokens by depth')
    print('%-14s'%''+' '.join('%10s'%('%dk+'%(lo//1000)) for lo,_ in edges))
    for m in M: print('%-14s'%m+' '.join('%10.2f'%(1000*cnt[e][m]/max(1,tok[e])) for e in edges))
    print('tokens',[int(tok[e]) for e in edges])
    for b,v in sorted(by.items()):
        v=np.array(v,float); print(b,'n',len(v),'marker-led paras per trace %.1f, share of paras %.3f, share of text %.3f, tokens/para %.0f'%(v[:,0].mean(),v[:,0].sum()/v[:,1].sum(),(v[:,2]*v[:,3]).sum()/v[:,3].sum(),v[:,3].sum()/v[:,1].sum()))
