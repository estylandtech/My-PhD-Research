"""Fits every model and stores test-set predictions for 200 independent corruption draws per condition.
Output: predictions_*.npz (int8 arrays: draw x test tweet). Usage: python run_experiments.py data.csv OUTDIR"""
import sys, time, re, pickle, json
from multiprocessing import Pool
from robust_lib import *
SRC,OUT=sys.argv[1],sys.argv[2]; os.makedirs(OUT,exist_ok=True)
R=200; NS=5
SYN=[(c,l) for c in ["special_removal","tone_mark_removal","typos","combined"] for l in CORR[c][1]]
REAL=[(c,l) for c in ["digit3","keyboard","realistic"] for l in CORR[c][1]]
MAXS=[("special_removal",1.),("tone_mark_removal",1.),("typos",.2),("combined",1.)]

def fold(t):
    t=strip_tone_marks(t,1.1,np.random.default_rng(0)); t="".join(SPECIAL.get(c,c) for c in t)
    t=re.sub(r"(?<=[^\W\d_])3|3(?=[^\W\d_])","e",t); return t.lower()
AUG=["digit3","special_removal","keyboard","realistic"]
def augment(X,y,seed):
    """clean text + two noisy copies; each tweet gets a random family and one of that family's test severities"""
    rng=np.random.default_rng(10**6+seed); XX,yy=list(X),list(y)
    for _ in range(2):
        for t,l in zip(X,y):
            f,lv=CORR[AUG[int(rng.integers(4))]]; XX.append(f(t,lv[int(rng.integers(len(lv)))],rng)); yy.append(l)
    return XX,yy
def fit_family(X,y,ga_seeds=range(NS)):
    m={"word":[Lin("word").fit(X,y)],"char":[Lin("char").fit(X,y)],"bpe":[BPE().fit(X,y)],"chi2":[Chi2().fit(X,y)]}
    m["ga"]=[GA().fit(X,y,seed=s) for s in ga_seeds]; return m
def predict_all(models,texts,d=None):
    """d=None: every replicate; else replicate d mod n"""
    A=models["char"][0].v.transform(texts) if "char" in models else None; o={}
    for k,ms in models.items():
        use=ms if d is None else [ms[d%len(ms)]]; T=[fold(t) for t in texts] if k.endswith("fold") else texts
        r=[]
        for m in use:
            if k=="char": r.append(m.c.predict(A))
            elif k in("chi2","ga"): r.append(m.c.predict(A[:,m.idx]))
            else: r.append(m.predict(T))
        o[k]=np.array(r,dtype=np.int8)
    return o
def work(a):
    d,conds=a; res={}
    for c,l in conds:
        T=corrupt(G["te"],c,l,d)
        if G["mode"]=="tie": res[(c,l)]=predict_all(G["ties"][d%len(G["ties"])],T,0)
        else: res[(c,l)]=predict_all(G["m"],T,d)
    return d,res
def run(name,models,te,conds,R,mode="",ties=None):
    global G; G=dict(m=models,te=te,mode=mode,ties=ties); t=time.time(); ks=list((models or ties[0]).keys())
    store={}
    if mode=="tie":
        for k in ks: store[f"{k}|clean|0"]=np.vstack([predict_all(z,te,0)[k] for z in ties])
    else:
        for k,v in predict_all(models,te).items(): store[f"{k}|clean|0"]=v
    with Pool(2) as p: rs=dict(p.map(work,[(d,conds) for d in range(R)],chunksize=5))
    for c,l in conds:
        for k in ks: store[f"{k}|{c}|{l}"]=np.vstack([rs[d][(c,l)][k] for d in range(R)])
    np.savez_compressed(f"{OUT}/predictions_{name}.npz",**store); print(name,"done",round(time.time()-t),"s",flush=True)

df=load(SRC); first=df.drop_duplicates("text"); y=lambda d:d.label.tolist()
tro,teo=df[df.split!="test"],df[df.split=="test"]; tr,te=first[first.split!="test"],first[first.split=="test"]
np.savez(f"{OUT}/labels.npz",orig=teo.label.values,dedup=te.label.values,leaked=teo.text.isin(set(tro.text)).values)
X,Y=tr.text.tolist(),y(tr)
# timing: five fits each, one process
tm={}
for k,f in {"word":lambda s:Lin("word").fit(X,Y),"char":lambda s:Lin("char").fit(X,Y),"bpe":lambda s:BPE().fit(X,Y),"chi2":lambda s:Chi2().fit(X,Y),"ga":lambda s:GA().fit(X,Y,seed=s)}.items():
    z=[]
    for s in range(5): t=time.perf_counter(); f(s); z.append(time.perf_counter()-t)
    tm[k]=z
json.dump(tm,open(f"{OUT}/timing.json","w")); print({k:round(np.mean(v),3) for k,v in tm.items()},flush=True)
M=fit_family(X,Y); print("GA kept",[len(m.idx) for m in M["ga"]],flush=True)
M["word_fold"]=[Lin("word").fit([fold(t) for t in X],Y)]; M["char_fold"]=[Lin("char").fit([fold(t) for t in X],Y)]
au=[augment(X,Y,s) for s in range(NS)]
M["word_aug"]=[Lin("word").fit(*a) for a in au]; M["char_aug"]=[Lin("char").fit(*a) for a in au]
run("dedup",M,te.text.tolist(),SYN+REAL,R)
Mo=fit_family(tro.text.tolist(),y(tro)); run("orig",Mo,teo.text.tolist(),SYN,R)
# 2x2 extra cells
json.dump({"tr_dedup_te_orig":{k:predict_all({q:M[q] for q in["word","char"]},teo.text.tolist())[k][0].tolist() for k in["word","char"]},
           "tr_orig_te_dedup":{k:predict_all({q:Mo[q] for q in["word","char"]},te.text.tolist())[k][0].tolist() for k in["word","char"]}},open(f"{OUT}/cross.json","w"))
# conflicting-label policies: the 730 test tweets are the same under all of them
n=df.groupby("text").label.nunique(); conf=set(n[n>1].index); T=te.text.tolist()
last=df.drop_duplicates("text",keep="last").set_index("text").label
ylast=[int(last[t]) if t in conf else l for t,l in zip(X,Y)]
rm=tr[~tr.text.isin(conf)]
print("train sizes",len(tr),len(rm),"labels changed by last-occurrence",sum(a!=b for a,b in zip(ylast,Y)),"conflicting test tweets left",sum(t in conf for t in T),flush=True)
run("last",fit_family(X,ylast),T,MAXS,R)
run("remove",fit_family(rm.text.tolist(),y(rm)),T,MAXS,R)
ties=[]
for s in range(10):
    r=np.random.default_rng(777+s); yy=[b if r.random()<.5 else a for a,b in zip(Y,ylast)]
    ties.append(fit_family(X,yy,[s%5]))
run("majority",None,T,MAXS,R,"tie",ties)
# original splits with every conflicting text removed: does the leakage effect survive?
a,b=tro[~tro.text.isin(conf)],teo[~teo.text.isin(conf)]
Mc=fit_family(a.text.tolist(),y(a)); P=predict_all(Mc,b.text.tolist())
np.savez_compressed(f"{OUT}/noconf_orig.npz",y=b.label.values,leaked=b.text.isin(set(a.text)).values,**P)
