"""보고서 슬라이드용 학습 곡선. results/curves/*.json → results/figures/training_curves_slide.png

위 줄: 손실 (실선 held-out, 점선 학습). 학습 손실과 held-out 손실이 벌어지는 모습을 한 칸에서 보이게 겹쳐 그렸다.
아래 줄: held-out 발차기 BA. 회색이 기준(1D-CNN, Adam 1e-3), 주황이 하나만 바꾼 설정. 선은 9번 평균, 띠는 표준편차.
마지막에 epoch 10의 값(슬라이드 표의 held-out 손실 열)을 출력한다."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
R = str(ROOT / "results" / "curves") + "/"
def load(n):
    d=json.load(open(R+n+".json"))
    return d,{k:np.array([[e[k] for e in r["epochs"]] for r in d["runs"]]) for k in ("train_ce","heldout_ce","kbal_acc")}
names=[("lr3e-4","lr 3e-4"),("wd","weight decay 1e-3"),("ls","label smoothing 0.1"),("cw","class weights"),
       ("sgd","SGD (mom. 0.9, lr 1e-2)"),("adamw","AdamW (wd 1e-2)"),("cosine","cosine schedule")]
GRAY, ORANGE = "#666666", "#f47230"
_,base=load("base")
plt.rcParams.update({"font.size":8})
fig,axes=plt.subplots(2,7,figsize=(12.2,2.65),sharex=True,sharey="row")
def band(ax,cur,col,ls="-",lw=1.6,alpha=0.15):
    ep=np.arange(1,cur.shape[1]+1); m,s=cur.mean(0),cur.std(0)
    ax.plot(ep,m,color=col,lw=lw,ls=ls); ax.fill_between(ep,m-s,m+s,color=col,alpha=alpha,lw=0)
for j,(n,lab) in enumerate(names):
    d,c=load(n)
    ax=axes[0,j]
    for src,col in [(base,GRAY),(c,ORANGE)]:
        band(ax,src["heldout_ce"],col)
        band(ax,src["train_ce"],col,ls=(0,(2.2,1.4)),lw=1.4,alpha=0.10)
    ax.set_ylim(0,6.4); ax.set_yticks([0,2,4,6])
    ax=axes[1,j]
    for src,col in [(base,GRAY),(c,ORANGE)]:
        band(ax,src["kbal_acc"],col)
    ax.axhline(1/3,color=GRAY,ls=":",lw=0.7); ax.set_ylim(0.3,0.5)
    ax.set_xticks([1,5,10,15,20])
    for i in range(2):
        a=axes[i,j]; a.axvline(10,color=GRAY,ls="--",lw=0.7); a.grid(color="#e7e7e7",lw=0.5)
        for sp in ("top","right"): a.spines[sp].set_visible(False)
    axes[0,j].set_title(lab,fontsize=8.5,color=ORANGE)
axes[0,0].set_ylabel("loss",fontsize=8.5); axes[1,0].set_ylabel("held-out kick BA",fontsize=8.5)
axes[0,0].legend(handles=[Line2D([],[],color="#333333",lw=1.6,label="held-out"),
                          Line2D([],[],color="#333333",lw=1.4,ls=(0,(2.2,1.4)),label="train")],
                 loc="upper left",fontsize=7,frameon=False,handlelength=2.2,borderaxespad=0.1,labelspacing=0.2)
fig.tight_layout(w_pad=0.4,h_pad=0.3)
fig.savefig(ROOT / "results" / "figures" / "training_curves_slide.png", dpi=200)
# 슬라이드 표 확인용: epoch 10의 held-out BA, held-out 손실, 학습 손실 (9번 평균)
for n,_ in [("base","")]+names:
    d,c=load(n); print(n, round(c["kbal_acc"][:,9].mean(),3), round(c["heldout_ce"][:,9].mean(),2), round(c["train_ce"][:,9].mean(),2))
# epoch 5·20 설정은 같은 Adam 1e-3 학습을 그 epoch에서 멈춘 것이라 기준 곡선의 그 epoch 값과 같다
print("base ep5", round(base["kbal_acc"][:,4].mean(),3), round(base["heldout_ce"][:,4].mean(),2),
      "ep20", round(base["kbal_acc"][:,19].mean(),3), round(base["heldout_ce"][:,19].mean(),2))
