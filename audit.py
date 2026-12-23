
"""Recomputes the audit numbers in the paper. Usage: python audit.py data.csv"""
import sys,re,collections
from robust_lib import *
from sklearn.metrics.pairwise import cosine_similarity
df=load(sys.argv[1]); S=df.split; print("rows",len(df),S.value_counts().to_dict(),"unique",df.text.nunique(),"duplicate rows",df.text.duplicated().sum(),"%.1f%%"%(100*df.text.duplicated().mean()))
tr,va,te=[df[S==k] for k in("train","validation","test")]
print("inside train",tr.text.duplicated().sum(),"inside val",va.text.duplicated().sum(),"val rows also in train",va.drop_duplicates("text").text.isin(set(tr.text)).sum(),"inside test",te.text.duplicated().sum())
seen=set(tr.text)|set(va.text); lk=te.text.isin(seen); print("leaked test",lk.sum(),"%.1f%%"%(100*lk.mean()))
n=df.groupby("text").label.nunique(); print("conflicting texts",(n>1).sum(),"rows",df.text.isin(n[n>1].index).sum())
E=(df.text.str.count("\u025b")+df.text.str.count("\u0190")).sum(); three=re.compile(r"(?<=[^\W\d_])3|3(?=[^\W\d_])")
print("letter epsilon",E,"digit 3 touching a letter",sum(len(three.findall(t)) for t in df.text),"tweets with 3:",df.text.map(lambda t:bool(three.search(t))).sum(),"with eps/open-o",df.text.str.contains("[\u025b\u0254\u0190\u0186]").sum())
tok=collections.Counter(w for t in df.text.str.lower() for w in re.findall(r"\w+",t) if three.search(w)); print(tok.most_common(6))
print("special %.1f%%"%(100*df.text.map(lambda t:any(c in SPECIAL for c in t)).mean()),"combining %.1f%%"%(100*df.text.map(lambda t:any(unicodedata.combining(c) for c in unicodedata.normalize("NFD",t))).mean()),"ascii %.1f%%"%(100*df.text.map(str.isascii).mean()),
 "chars mean %.1f median %d"%(df.text.str.len().mean(),df.text.str.len().median()),"words %.1f %d"%(df.text.str.split().str.len().mean(),df.text.str.split().str.len().median()))
nrm=lambda t:" ".join(re.sub(r"[^\w\s]|_"," ",re.sub(r"https?://\S+|@\w+"," ",t.lower())).split())
A=[nrm(t) for t in pd.concat([tr,va]).text]; Bq=[nrm(t) for t in te.text]; ne=~lk.values
_s=set(A); print("extra overlap after normalising",sum(b in _s for b,x in zip(Bq,ne) if x))
v=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5)).fit(A+Bq); m=cosine_similarity(v.transform(np.array(Bq,dtype=object)[ne]),v.transform(A)).max(1); print("near-dup >=.9",(m>=.9).sum(),">=.8",(m>=.8).sum())
dd=df.drop_duplicates("text"); t=dd[dd.split=="test"].label; print("dedup",dd.split.value_counts().to_dict(),"class shares",t.value_counts(normalize=True).sort_index().round(3).to_dict(),"majority F1 %.3f"%f1_score(t,np.zeros(len(t)),average="macro"))
