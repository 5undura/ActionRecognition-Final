"""보고서 슬라이드용 학습 곡선 (held-out 손실, held-out 발차기 BA 두 줄). results/curves/*.json → results/figures/training_curves_slide.png"""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
R = str(ROOT / "results" / "curves") + "/"
def load(n):
    d=json.load(open(R+n+".json"))
    return d,{k:np.array([[e[k] for e in r["epochs"]] for r in d["runs"]]) for k in ("train_ce","heldout_ce","kbal_acc")}
names=[("lr3e-4","lr 3e-4"),("wd","weight decay 1e-3"),("ls","label smoothing 0.1"),("cw","class weights"),
       ("sgd","SGD (mom. 0.9, lr 1e-2)"),("adamw","AdamW (wd 1e-2)"),("cosine","cosine schedule")]
_,base=load("base")
plt.rcParams.update({"font.size":8})
fig,axes=plt.subplots(2,7,figsize=(12.2,2.65),sharex=True,sharey="row")
for j,(n,lab) in enumerate(names):
    d,c=load(n)
    for i,k in enumerate(["heldout_ce","kbal_acc"]):
        ax=axes[i,j]
        for cur,col in [(base[k],"#666666"),(c[k],"#f47230")]:
            ep=np.arange(1,cur.shape[1]+1); m,s=cur.mean(0),cur.std(0)
            ax.plot(ep,m,color=col,lw=1.6); ax.fill_between(ep,m-s,m+s,color=col,alpha=0.15,lw=0)
        ax.axvline(10,color="#666666",ls="--",lw=0.7)
        if k=="kbal_acc":
            ax.axhline(1/3,color="#666666",ls=":",lw=0.7); ax.set_ylim(0.3,0.5)
        ax.grid(color="#e7e7e7",lw=0.5)
        for sp in ("top","right"): ax.spines[sp].set_visible(False)
        if i==0: ax.set_title(lab,fontsize=8.5,color="#f47230" if True else None)
        if i==1: ax.set_xticks([1,5,10,15,20])
    axes[0,0].set_ylabel("held-out loss",fontsize=8.5); axes[1,0].set_ylabel("held-out kick BA",fontsize=8.5)
fig.tight_layout(w_pad=0.4,h_pad=0.3)
fig.savefig(ROOT / "results" / "figures" / "training_curves_slide.png", dpi=200)
# sanity: epoch10 BA values
for n,_ in [("base","")]+names:
    d,c=load(n); print(n, round(c["kbal_acc"][:,9].mean(),3), round(c["heldout_ce"][:,9].mean(),2))
