
"""Shared code: data, corruptions, models for the AfriSenti Twi leakage and spelling-robustness study."""
import os, random, tempfile, unicodedata, warnings
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score

SPECIAL = {"\u025b":"e","\u0254":"o","\u014b":"n","\u0256":"d","\u0192":"f","\u0263":"g","\u028b":"v",
           "\u0190":"E","\u0186":"O","\u014a":"N","\u0189":"D","\u0191":"F","\u0194":"G","\u01b2":"V"}
ALPHABET = list("abcdefghijklmnopqrstuvwxyz")
QWERTY = {"q":"wa","w":"qeas","e":"wrsd","r":"etdf","t":"ryfg","y":"tugh","u":"yihj","i":"uojk","o":"ipkl","p":"ol",
          "a":"qwsz","s":"awedxz","d":"serfcx","f":"drtgvc","g":"ftyhbv","h":"gyujnb","j":"huikmn","k":"jiolm","l":"kop",
          "z":"asx","x":"zsdc","c":"xdfv","v":"cfgb","b":"vghn","n":"bhjm","m":"njk"}

def svc():
    """linear SVM with a fixed seed: the solver shuffles the data internally"""
    return LinearSVC(C=1.0, random_state=0)

def load(path):
    df = pd.read_csv(path)[["text","label","split"]].dropna()
    df["text"] = df["text"].map(lambda s: unicodedata.normalize("NFC", str(s)))
    df["o"] = df["split"].map({"train":0,"validation":1,"test":2})
    return df.sort_values("o", kind="stable").reset_index(drop=True)

def strip_special(t,p,rng):
    return "".join(SPECIAL[c] if (c in SPECIAL and rng.random()<p) else c for c in t)
def strip_tone_marks(t,p,rng):
    out=[]
    for c in unicodedata.normalize("NFD",t):
        if unicodedata.combining(c) and rng.random()<p: continue
        out.append(c)
    return unicodedata.normalize("NFC","".join(out))
def typos(text,p,rng):
    chars,out,i=list(text),[],0
    while i<len(chars):
        c=chars[i]
        if c.isalpha() and rng.random()<p:
            op=rng.choice(["ins","del","sub","swap"])
            if op=="ins": out+=[c,rng.choice(ALPHABET)]
            elif op=="del": pass
            elif op=="sub": out.append(rng.choice(ALPHABET))
            elif op=="swap" and i+1<len(chars): out+=[chars[i+1],c]; i+=1
            else: out.append(c)
        else: out.append(c)
        i+=1
    return "".join(out)
def combined(t,p,rng): return typos(strip_special(t,p,rng),p/2,rng)
def digit3(t,p,rng):
    return "".join("3" if (c in "\u025b\u0190" and rng.random()<p) else c for c in t)
def keyboard(text,p,rng):
    out=[]
    for c in text:
        if c.lower() in QWERTY and rng.random()<p:
            nb=QWERTY[c.lower()]; k=nb[int(rng.integers(len(nb)))]
            op=int(rng.integers(3))
            if op==0: out.append(k)
            elif op==1: out+=[c,k]
        else: out.append(c)
    return "".join(out)
def realistic(t,p,rng): return keyboard(digit3(t,p,rng),p/5,rng)

CORR={"special_removal":(strip_special,[.25,.5,1.]),"tone_mark_removal":(strip_tone_marks,[.25,.5,1.]),
      "typos":(typos,[.05,.10,.20]),"combined":(combined,[.25,.5,1.]),
      "digit3":(digit3,[.5,1.]),"keyboard":(keyboard,[.05,.10,.20]),"realistic":(realistic,[.5,1.])}
def corrupt(texts,name,lv,draw):
    rng=np.random.default_rng(1000*draw+int(lv*100)); f=CORR[name][0]
    return [f(s,lv,rng) for s in texts]

def vec(kind):
    if kind=="word": return TfidfVectorizer(analyzer="word",lowercase=True,ngram_range=(1,2),sublinear_tf=True)
    return TfidfVectorizer(analyzer="char_wb",lowercase=True,ngram_range=(2,5),sublinear_tf=True)

class Lin:
    def __init__(s,kind): s.kind=kind
    def fit(s,X,y): s.v=vec(s.kind); s.c=svc().fit(s.v.fit_transform(X),y); return s
    def predict(s,X): return s.c.predict(s.v.transform(X))
class BPE:
    def fit(s,X,y,seed=0):
        import sentencepiece as spm
        d=tempfile.mkdtemp(); f=os.path.join(d,"t.txt")
        open(f,"w",encoding="utf-8").write("\n".join(x.replace("\n"," ").lower() for x in X))
        spm.SentencePieceTrainer.train(input=f,model_prefix=os.path.join(d,"m"),vocab_size=2000,model_type="bpe",
            character_coverage=1.0,hard_vocab_limit=False,minloglevel=2)
        s.sp=spm.SentencePieceProcessor(model_file=os.path.join(d,"m.model"))
        s.v=TfidfVectorizer(analyzer=lambda t:s.sp.encode(t.lower(),out_type=str),sublinear_tf=True)
        s.c=svc().fit(s.v.fit_transform(X),y); return s
    def predict(s,X): return s.c.predict(s.v.transform(X))
class Chi2:
    def fit(s,X,y):
        s.v=vec("char"); A=s.v.fit_transform(X); s.k=SelectKBest(chi2,k=3000).fit(A,y)
        s.idx=np.flatnonzero(s.k.get_support()); s.c=svc().fit(A[:,s.idx],y); return s
    def predict(s,X): return s.c.predict(s.v.transform(X)[:,s.idx])
class GA(Chi2):
    def fit(s,X,y,seed=0,pop=30,gens=20):
        from deap import base,creator,tools,algorithms
        y=np.asarray(y); s.v=vec("char"); A=s.v.fit_transform(X)
        pool=np.flatnonzero(SelectKBest(chi2,k=3000).fit(A,y).get_support()); P=A[:,pool].tocsr()
        folds=[(P[a],y[a],P[b],y[b]) for a,b in StratifiedKFold(3).split(P,y)]
        if not hasattr(creator,"FitM"):
            creator.create("FitM",base.Fitness,weights=(1.0,)); creator.create("Ind",list,fitness=creator.FitM)
        random.seed(seed); np.random.seed(seed); tb=base.Toolbox()
        tb.register("bit",random.randint,0,1); tb.register("individual",tools.initRepeat,creator.Ind,tb.bit,3000)
        tb.register("population",tools.initRepeat,list,tb.individual)
        def ev(ind):
            m=np.flatnonzero(ind)
            if not len(m): return (0.,)
            f=[f1_score(yb,svc().fit(a[:,m],ya).predict(b[:,m]),average="macro") for a,ya,b,yb in folds]
            return (round(float(np.mean(f))-0.02*len(m)/3000,10),)   # rounded so that float noise cannot decide a tournament
        tb.register("evaluate",ev); tb.register("mate",tools.cxTwoPoint)
        tb.register("mutate",tools.mutFlipBit,indpb=.01); tb.register("select",tools.selTournament,tournsize=3)
        p=tb.population(n=pop); hof=tools.HallOfFame(1)
        algorithms.eaSimple(p,tb,cxpb=.6,mutpb=.3,ngen=gens,halloffame=hof,verbose=False)
        s.idx=pool[np.flatnonzero(hof[0])]; s.c=svc().fit(A[:,s.idx],y); return s
