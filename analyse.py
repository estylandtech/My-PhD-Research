
"""Uncertainty for macro-F1 from two sources at once: which tweets are in the test set, and which corruption was drawn.
Target quantity: expected macro-F1 over the corruption process. Crossed bootstrap, B=5000 replicates: resample test tweets
(multinomial weights); resample corruption draws (first the 5 training replicates of stochastic models, then the 40 draws
that belong to each); average macro-F1 over the resampled draws. Methods in a comparison share tweets and draws (paired).
Pooling single-draw bootstrap values instead would count corruption noise twice, because it is already present in the
tweet-to-tweet variation inside one draw. sd_test / sd_draw: SD from resampling only tweets / SD of the score between draws."""
import numpy as np
B=5000; R=200; NS=5; C=(0,1,2)
_r=np.random.default_rng(12345)
IDX=(_r.integers(0,NS,(B,NS))[:,:,None]+NS*_r.integers(0,R//NS,(B,NS,R//NS))).reshape(B,R)
def f1_grid(y,P,W):
    out=np.zeros((W.shape[0],P.shape[0]),np.float32)
    for c in C:
        t=(y==c).astype(np.float32); p=(P==c).astype(np.float32)
        out+=2*(W@(p*t).T)/np.maximum(W@p.T+(W@t)[:,None],1e-9)
    return out/3
class Set:
    def __init__(s,npz,y,seed=0):
        s.z=dict(np.load(npz)); s.y=y; n=len(y)
        s.W=np.random.default_rng(seed).multinomial(n,np.ones(n)/n,size=B).astype(np.float32); s.one=np.ones((1,n),np.float32); s.c={}
    def g(s,k,cond):
        key=f"{k}|{cond}"
        if key not in s.c:
            P=s.z[key]
            if cond.startswith("clean"): P=P[np.arange(R)%len(P)]
            u,inv=np.unique(P,axis=0,return_inverse=True); inv=np.asarray(inv).ravel()
            s.c[key]=(f1_grid(s.y,u,s.W)[:,inv],f1_grid(s.y,u,s.one)[0][inv])
        return s.c[key]
    def score(s,k,cond): return summ(*s.g(k,cond))
    def diff(s,a,b,cond):
        x,z=s.g(a,cond),s.g(b,cond); return summ(x[0]-z[0],x[1]-z[1])
    def ddrop(s,a,b,cond):
        q=[s.g(k,c) for k,c in((a,"clean|0"),(a,cond),(b,"clean|0"),(b,cond))]
        return summ(*[(q[0][i]-q[1][i])-(q[2][i]-q[3][i]) for i in(0,1)])
def summ(G,pt):
    v=np.take_along_axis(G,IDX,1).mean(1); lo,hi=np.percentile(v,[2.5,97.5])
    p=min(1,2*(1+min((v<=0).sum(),(v>=0).sum()))/(len(v)+1))
    return dict(est=float(pt.mean()),lo=float(lo),hi=float(hi),sd_draw=float(pt.std(ddof=1)),sd_test=float(G.mean(1).std(ddof=1)),p=float(p),share_pos=float((pt>0).mean()))
def holm(ps):
    ps=np.asarray(ps); o=np.argsort(ps); a=np.empty(len(ps)); r=0
    for i,j in enumerate(o): r=max(r,(len(ps)-i)*ps[j]); a[j]=min(1,r)
    return a
