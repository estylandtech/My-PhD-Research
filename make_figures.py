"""Redraws Figures 1-3 from the stored predictions into figs/. Usage: python make_figures.py"""
import json,os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyse import *
plt.rcParams.update({"font.size":7.5,"axes.labelsize":8.5,"axes.titlesize":8.5,"axes.titlelocation":"left","legend.fontsize":7.5,"xtick.labelsize":7.2,"ytick.labelsize":7.2,"axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False,"savefig.dpi":400})
os.makedirs("figs",exist_ok=True); D=Set("out/predictions_dedup.npz",np.load("out/labels.npz")["dedup"]); tm=json.load(open("out/timing.json"))
CL="clean|0"; ST={"word":("Word TF-IDF","#0072B2","o","-"),"char":("Character n-gram TF-IDF","#C77C00","s","-"),"bpe":("Subword (BPE) TF-IDF","#009E73","^","--"),"chi2":(r"Char n-grams, top 3k by $\chi^2$","#B65A93","D","-."),"ga":("Char n-grams + genetic algorithm","#D55E00","v",":")}
err=lambda r:[[z["est"]-z["lo"] for z in r],[z["hi"]-z["est"] for z in r]]; est=lambda r:np.array([z["est"] for z in r])
def drop(k,c): a,b=D.g(k,CL),D.g(k,c); return summ(a[0]-b[0],a[1]-b[1])
fig,ax=plt.subplots(2,2,figsize=(5.0,4.7),sharey=True,layout="constrained")
for a,l,(c,t,v) in zip(ax.ravel(),"abcd",[("special_removal","Special-letter removal",[.25,.5,1.]),("tone_mark_removal","Tone-mark removal",[.25,.5,1.]),("typos","Typing errors",[.05,.1,.2]),("combined","Combined",[.25,.5,1.])]):
    x=np.array([0]+v)
    for i,(k,(n,co,mk,ls)) in enumerate(ST.items()):
        r=[D.score(k,CL)]+[D.score(k,f"{c}|{z}") for z in v]; a.errorbar(x+(i-2)*.016*v[-1],est(r),yerr=err(r),color=co,marker=mk,ls=ls,ms=4,lw=1.4,elinewidth=.7,label=n)
    a.set_title(t); a.set_xticks(x); a.set_ylim(.33,.58); a.yaxis.grid(True,alpha=.25,lw=.5); a.text(-.1,1.02,l,transform=a.transAxes,fontweight="bold",fontsize=10)
for a in ax[1]: a.set_xlabel("Corruption severity $p$")
for a in ax[:,0]: a.set_ylabel("Macro-F1")
fig.legend(*ax[0,0].get_legend_handles_labels(),loc="outside lower center",ncols=2); fig.savefig("figs/Fig1.png"); plt.close(fig)
mx=[("special_removal|1.0","Special letters\nremoved (1.0)"),("tone_mark_removal|1.0","Tone marks\nremoved (1.0)"),("typos|0.2","Typing errors\n(0.20)"),("combined|1.0","Combined\n(1.0)")]
fig,a=plt.subplots(figsize=(5.0,3.2),layout="constrained")
for i,(k,(n,co,mk,_)) in enumerate(ST.items()): r=[drop(k,c) for c,_ in mx]; a.errorbar(np.arange(4)+(i-2)*.14,est(r),yerr=err(r),color=co,marker=mk,ls="none",ms=5,elinewidth=1,capsize=2,label=n)
a.axhline(0,color="#6B6B6B",lw=.8,zorder=0); a.set_xticks(range(4),[t for _,t in mx]); a.set_ylabel("Drop in macro-F1 from clean text"); a.yaxis.grid(True,alpha=.25,lw=.5)
fig.legend(*a.get_legend_handles_labels(),loc="outside lower center",ncols=2); fig.savefig("figs/Fig2.png"); plt.close(fig)
fig,ax=plt.subplots(1,3,figsize=(5.0,2.4),sharey=True,layout="constrained")
for i,(k,(n,co,mk,_)) in enumerate(ST.items()):
    for a,c in zip(ax,[CL,"combined|1.0"]): r=[D.score(k,c)]; a.errorbar(est(r),[-i],xerr=err(r),color=co,marker=mk,ms=5,elinewidth=1,capsize=2)
    ax[2].plot(np.mean(tm[k]),-i,color=co,marker=mk,ms=5)
ax[0].set_yticks([-i for i in range(5)],["Word TF-IDF","Character n-gram\nTF-IDF","Subword (BPE)\nTF-IDF","Char n-grams,\ntop 3k by $\\chi^2$","Char n-grams +\ngenetic algorithm"])
for a,t in zip(ax,["Clean macro-F1","Worst-case\nmacro-F1","Training time\n(s, log scale)"]): a.set_xlabel(t); a.grid(True,alpha=.25,lw=.5)
ax[0].set_xlim(.33,.58); ax[1].set_xlim(.33,.58); ax[2].set_xscale("log"); ax[2].set_xlim(.05,30); ax[2].set_xticks([.1,1,10],["0.1","1","10"])
for a in ax[:2]: a.set_xticks([.35,.45,.55])
for a,l in zip(ax,"abc"): a.text(-.05,1.02,l,transform=a.transAxes,fontweight="bold",fontsize=10)
fig.savefig("figs/Fig3.png")
