"""Prints every results table of the paper from the stored predictions. Usage: python make_tables.py"""
import json
from sklearn.metrics import f1_score, accuracy_score
from analyse import *
L=np.load("out/labels.npz"); y,yo,lk=L["dedup"],L["orig"],L["leaked"]
S=lambda n,t=y:Set(f"out/predictions_{n}.npz",t)
D,O=S("dedup"),S("orig",yo); M=["word","char","bpe","chi2","ga"]; CL,T,K="clean|0","typos|0.2","combined|1.0"
F=lambda a,p:f1_score(a,p,average="macro"); tm=json.load(open("out/timing.json"))
ci=lambda r:f"{r['est']:+.3f} ({r['lo']:+.3f}, {r['hi']:+.3f})"
m=lambda s,k,c:s.g(k,c)[1].mean(); sd=lambda s,k,c:s.g(k,c)[1].std(ddof=1)
print("Table 3 (clean orig, clean dedup, worst orig, worst dedup)")
for k in M: print(k,*[f"{v:.3f}" for v in (m(O,k,CL),m(D,k,CL),*[min(m(s,k,c.split('|',1)[1]) for c in s.z if c.startswith(k+'|') and 'clean' not in c) for s in (O,D)])])
X=json.load(open("out/cross.json")); print("\nTable 4 extra cells",{a:{k:round(F(yo if a.endswith("te_orig") else y,np.array(v)),3) for k,v in q.items()} for a,q in X.items()})
print("\nTable 5"); 
for k in ["word","char"]:
    p=O.z[f"{k}|{CL}"][0]
    for n,q in [("leaked",lk),("unleaked",~lk),("all",lk|True)]:
        W=np.random.default_rng(1).multinomial(q.sum(),np.ones(q.sum())/q.sum(),size=B).astype(np.float32); print(k,n,q.sum(),f"{F(yo[q],p[q]):.3f}",np.percentile(f1_grid(yo[q],p[q][None],W),[2.5,97.5]).round(3),f"accuracy {accuracy_score(yo[q],p[q]):.2f}")
print("\nTable 6")
for k in M: print(k,*[f"{m(D,k,c):.3f}±{sd(D,k,c):.3f}" for c in (CL,"special_removal|1.0","tone_mark_removal|1.0",T,K)],"worst",ci(D.score(k,K)),f"fit {np.mean(tm[k]):.2f}s")
print("\nTable 7")
P=[(a,b,c) for a,b,cs in [("char","word",(CL,T,K)),("char","bpe",(CL,T,K)),("bpe","word",(T,K)),("ga","chi2",(CL,T,K)),("ga","char",(CL,T,K))] for c in cs]
d=[D.diff(*p) for p in P]; h=holm([r["p"] for r in d]); dr=[(p,D.ddrop(*p)) for p in P if p[2]!=CL]; hd=dict(zip([p for p,_ in dr],holm([r["p"] for _,r in dr]))); dr=dict(dr)
for p,r,q in zip(P,d,h): print(*p,ci(r),f"SDtest {r['sd_test']:.3f} SDdraw {r['sd_draw']:.3f} first higher {r['share_pos']:.0%} Holm p {q:.3f}","| drop "+ci(dr[p])+f" Holm p {hd[p]:.3f}" if p in dr else "")
print("\nTable 8 and mitigation differences"); C8=[CL,"digit3|1.0","special_removal|1.0","keyboard|0.05","keyboard|0.1","keyboard|0.2","realistic|0.5","realistic|1.0"]
for k in ["word","word_fold","word_aug","char","char_fold","char_aug"]: print(k,*[f"{c} {m(D,k,c):.3f}±{sd(D,k,c):.3f};" for c in C8])
MT=[(b,t,c,D.diff(f"{b}_{t}",b,c)) for b in("word","char") for t in("fold","aug") for c in C8]
for r,q in zip(MT,holm([r[3]["p"] for r in MT])): print(*r[:3],ci(r[3]),f"Holm p {q:.3f}")
print("\nTable 9")
for n in ("dedup","majority","last","remove"):
    s=S(n)
    for c in (CL,T,K): print(n,c,*[f"{k} {m(s,k,c):.3f}" for k in M])
    for p in [("char","word",T),("char","word",K),("char","bpe",K),("ga","chi2",T),("ga","chi2",K)]: print("   ",*p,ci(s.diff(*p)))
N=np.load("out/noconf_orig.npz"); q=N["leaked"]; r=S("remove"); print("conflicts removed from original splits: n",len(q),"leaked",q.sum())
for k in M: a=np.mean([F(N["y"],p) for p in N[k]]); print(k,f"clean {a:.3f}, loss after deduplication {a-m(r,k,CL):.3f}, leaked {np.mean([F(N['y'][q],p[q]) for p in N[k]]):.3f}")
W=lambda t,s,k:100*np.mean([f1_score(t,p,average="weighted") for p in s.z[f"{k}|{CL}"]])
print("\nTable 10",{k:(round(W(yo,O,k),1),round(W(y,D,k),1)) for k in M})
