import json,collections,numpy as np,re
R='runs/stop_v3/'
W=re.compile(r"\s*([A-Za-z']+)")
def rec(r):
    t=r['text'].split('</think>')[0].replace('<think>',''); P=[p for p in t.split('\n\n') if p.strip()]
    N=r['thinking_tokens']; cpt=max(1e-9,len(t)/max(N,1)); pos=0; first=[]
    for p in t.split('\n\n'):
        m=W.match(p)
        if m: first.append((m[1],pos/cpt))
        pos+=len(p)+2
    return N,first,r['correct'],r['closed']
d=collections.defaultdict(list)
for l in open(R+'archive/runs/4b_long_cal/rollouts.jsonl'):
    r=json.loads(l); d[(r['question_id'],r['domain'])].append(rec(r))
MK={'Wait','But','Alternatively','Hmm','Maybe','Perhaps','However','Actually','No'}
S=collections.Counter();Lg=collections.Counter();sT=lT=0;agree=collections.defaultdict(list);early=[]
npair=0
for q,v in d.items():
    if len(v)!=2 or not all(x[2] and x[3] for x in v): continue
    a,b=sorted(v,key=lambda x:x[0]); 
    if np.sqrt(a[0]*b[0])<2000: continue
    npair+=1; ca=collections.Counter(w for w,_ in a[1]); cb=collections.Counter(w for w,_ in b[1])
    S.update(ca);Lg.update(cb);sT+=a[0];lT+=b[0]
    for w in set(ca)|set(cb): agree[w].append((np.sign(cb[w]-ca[w]),cb[w]/b[0]-ca[w]/a[0]))
    f=lambda x:sum(w in MK for w,p in x[1] if p<1500)
    early.append((np.log(b[0]/a[0]),f(b)-f(a)))
print('pairs both correct, geo-mean>=2k:',npair,'tokens short %d long %d'%(sT,lT),'pooled excess tokens %d'%(lT-sT))
tot=sum(S.values())+sum(Lg.values()); ex=sum(Lg.values())-sum(S.values())
print('paragraphs short %d long %d'%(sum(S.values()),sum(Lg.values())))
rows=[]
for w in set(S)|set(Lg):
    n=S[w]+Lg[w]
    if n<300: continue
    rows.append((Lg[w]-S[w],w,S[w],Lg[w],1000*S[w]/sT,1000*Lg[w]/lT,np.mean([x[1]>0 for x in agree[w]])))
rows.sort(reverse=True)
print('%-14s %7s %7s %8s %8s %7s %9s %9s'%('first word','short','long','/1k s','/1k l','ratio','share ex.','rate up in'))
for e,w,s,l,x,y,g in rows[:28]: print('%-14s %7d %7d %8.2f %8.2f %7.2f %8.1f%% %8.0f%%'%(w,s,l,x,y,y/x if x else 0,100*e/ex,100*g))
E1=np.array(early); print('early marker-led paras (first 1.5k tokens) difference vs log length difference: r=%.2f, n=%d; sign agreement %.0f%% of non-ties'%(np.corrcoef(E1.T)[0,1],len(E1),100*np.mean(E1[E1[:,1]!=0][:,1]>0)))
