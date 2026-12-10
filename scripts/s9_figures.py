"""
[9단계] 보고서용 그림 (results/figures/)

1. chain.png      실험 흐름: 실험마다 발차기 윈도우 balanced accuracy (평균 ± 표준편차), 베이스라인·목표·우연 수준 선
2. confusion.png  베이스라인과 최종 모델의 혼동 행렬 (교차검증, 발차기 윈도우, 9번 평균 확률)
3. leg.png        영상별 왼발로 찬 비율과 그 영상의 정답률 (차는 다리 치우침 확인)

필요한 것: s6_cv.py --save-preds 로 만든 results/cv/<tag>_preds.npz (2, 3번)

사용: python s9_figures.py --chain R0_mlp_raw R7_cnn_raw T1_lr3e-4 ... --base R0_mlp_raw --final K1_synth_all  (전체 태그 목록은 README.md)
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import DATA_DIR, RESULTS_DIR  # noqa: E402

CLS = ["#257de0", "#f47230", "#00b894"]   # 앞차기·돌려차기·돌개차기 (고정 순서)
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
LABEL = {"R0_mlp_raw": "MLP, raw (baseline)", "R1_mlp_ours": "MLP, post-processed input",
         "R2_mlp_raw_idle": "MLP, raw + idle class", "R3_mlp_ours_idle": "MLP, post-proc. + idle",
         "R7_cnn_raw": "1D-CNN, raw", "R4_cnn_ours": "1D-CNN, post-processed input",
         "R6_cnn_raw_idle": "1D-CNN, raw + idle class", "R5_cnn_ours_idle": "1D-CNN, post-proc. + idle",
         "T1_lr3e-4": "CNN + lr 3e-4", "T2_wd": "CNN + weight decay 1e-3", "T3_ls": "CNN + label smoothing 0.1",
         "T4_cw": "CNN + class weights", "T5_leg": "CNN + kicking leg -> right", "T6_ep20": "CNN + 20 epochs",
         "T7_ep5": "CNN + 5 epochs", "T8_mirror": "CNN + left-right flip aug.",
         "K1_synth_all": "CNN + Kimodo synthetic (final)", "Z1_s": "CNN + Kimodo, no depth (x, y)",
         "Z7_ens_s": "CNN + Kimodo, joint·bone·velocity ensemble", "ZF_ens_s": "no-depth joint·bone·velocity ensemble", "K2_synth_round": "CNN + Kimodo roundhouse only",
         "K3_synth_clean": "CNN + Kimodo synthetic, no noise", "R8_lstm_raw": "LSTM, raw",
         "O1_sgd": "CNN + SGD momentum 0.9, lr 1e-2", "O2_adamw": "CNN + AdamW (wd 1e-2)", "O3_cosine": "CNN + cosine LR schedule"}
SHORT = {"front_kick": "front", "roundhouse_kick": "roundhouse", "tornado_kick": "tornado"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def chain(tags, base, out, final=None):
    rows = []
    for t in tags:
        d = json.load(open(RESULTS_DIR / "cv" / f"{t}.json", encoding="utf-8"))
        m, s = d["summary"]["kbal_acc"]
        rows.append((t, d["desc"], m, s))
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1.2))
    y = np.arange(len(rows))[::-1]
    b = next(r[2] for r in rows if r[0] == base)
    for yi, (t, desc, m, s) in zip(y, rows):
        ax.barh(yi, m, height=0.6, color="#257de0" if t in (base, final) else "#9dc8f7")
        ax.errorbar(m, yi, xerr=s, color=INK, capsize=3, lw=1)
        ax.text(m + s + 0.01, yi, f"{m:.3f}", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, [LABEL.get(r[0], r[0]) for r in rows], fontsize=8)
    for x, lab, ls, ha in [(1 / 3, "chance 0.33 ", ":", "right"), (b, " baseline", "--", "left"), (0.60, " goal 0.60", "-", "left")]:
        ax.axvline(x, color=INK2, ls=ls, lw=1)
        ax.text(x, len(rows) - 0.3, lab, color=INK2, fontsize=8, ha=ha)
    ax.set_xlim(0.25, 0.7)
    ax.set_xlabel("kick-window balanced accuracy (CV, 3 fold splits × 3 seeds)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "chain.png", dpi=200)
    plt.close(fig)


def load_preds(tag):
    z = np.load(RESULTS_DIR / "cv" / f"{tag}_preds.npz")
    return z["P"], z["y"], z["g"], z["kick"], z["ev"], [str(n) for n in z["names"]]


def confusion(tags, titles, out):
    fig, axes = plt.subplots(1, len(tags), figsize=(4.2 * len(tags), 3.8))
    for ax, t, title in zip(np.atleast_1d(axes), tags, titles):
        P, y, g, kick, ev, names = load_preds(t)
        m = ev & (kick > -0.4)
        cm = np.zeros((3, 3))
        for a, p in zip(y[m], P[m].argmax(1)):
            cm[a, p] += 1
        cm = cm / cm.sum(1, keepdims=True)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="#ffffff" if cm[i, j] > 0.55 else INK)
        lab = [SHORT[n] for n in names]
        ax.set_xticks(range(3), lab)
        ax.set_yticks(range(3), lab)
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
        ax.set_title(title, fontsize=10, color=INK)
        ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "confusion.png", dpi=200)
    plt.close(fig)


def leg(tag, dataset, out):
    P, y, g, kick, ev, names = load_preds(tag)
    X = np.concatenate([np.load(DATA_DIR / dataset / f"X_{s}.npy") for s in ("train", "val")])
    n = len(X)   # 합성 동작을 넣은 실험은 예측 파일 뒤쪽에 합성 윈도우가 붙어 있음 → 실제 영상만
    P, y, g, kick, ev = P[:n], y[:n], g[:n], kick[:n], ev[:n]
    W = X.reshape(len(X), 30, 33, 3)
    hip = W[:, :, [23, 24], 1].mean(2)
    left = (W[:, :, 27, 1] - hip).max(1) > (W[:, :, 28, 1] - hip).max(1)
    km = kick > -0.4
    fig, ax = plt.subplots(figsize=(6, 4))
    for c, n in enumerate(names):
        xs, ys, ss = [], [], []
        for v in np.unique(g[y == c]):
            m = (g == v) & km
            if m.sum() < 3:
                continue
            xs.append(left[m].mean())
            ys.append((P[m].argmax(1) == c).mean())
            ss.append(m.sum())
        ax.scatter(xs, ys, s=np.array(ss) * 1.5 + 20, color=CLS[c], label=SHORT[n], edgecolor="#ffffff", lw=1.5)
    ax.set_xlabel("share of kick windows where the LEFT ankle is higher")
    ax.set_ylabel("kick-window accuracy of that video (CV)")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False, title="class (marker size = kick windows)", fontsize=8, title_fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "leg.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", nargs="+", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--final", required=True)
    ap.add_argument("--dataset", default="dataset")
    a = ap.parse_args()
    out = RESULTS_DIR / "figures"
    out.mkdir(parents=True, exist_ok=True)
    chain(a.chain, a.base, out, a.final)
    confusion([a.base, a.final], ["baseline (MLP)", "final"], out)
    leg(a.final, a.dataset, out)
    print(f"→ {out}")


if __name__ == "__main__":
    main()
