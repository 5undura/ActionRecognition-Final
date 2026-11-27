"""
[10단계] 학습 곡선: epoch마다 학습 손실과 평가 겹의 발차기 윈도우 balanced accuracy (보고서 그림)

왜: epoch 10 고정의 근거, 'val loss가 일찍 오른다(과적합)'는 관찰, MLP와 1D-CNN의 학습 양상 차이를 그림으로 보이려고.
방법: s6_cv.py와 같은 겹(겹 배정 0)과 시드 42로, 겹마다 30 epoch 학습하면서 매 epoch 평가 겹을 잰다. 5겹 평균.
     평가 겹의 점수로 epoch을 고르지는 않는다 (그림으로만 본다).
사용: python s10_curves.py → results/figures/curves.png, results/figures/curves.json
"""
import json
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from common import DATA_DIR, RESULTS_DIR, video_to_windows
from models import build_model
from s3_train import predict_probs
from s6_cv import kick_score, make_folds

EPOCHS = 30


def run(model_name, X, y, g, folds, kick, n_cls, synth=None):
    curves = []
    for f in sorted(set(folds.values())):
        fv = np.array([folds.get(int(v), -1) for v in g])
        tr, te = fv != f, fv == f
        Xtr, ytr = X[tr], y[tr]
        if synth is not None:
            Xtr, ytr = np.concatenate([Xtr, synth[0]]), np.concatenate([ytr, synth[1]])
        torch.manual_seed(42)
        np.random.seed(42)
        m = build_model(model_name, n_cls, frame_dim=X.shape[2], seq_len=X.shape[1])
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        crit = nn.CrossEntropyLoss()
        dl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)), batch_size=16, shuffle=True,
                        generator=torch.Generator().manual_seed(42))
        km = te & (kick > -0.4)
        rows = []
        for ep in range(EPOCHS):
            m.train()
            tot, n = 0.0, 0
            for xb, yb in dl:
                loss = crit(m(xb), yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot, n = tot + loss.item() * len(xb), n + len(xb)
            P = predict_probs(m, X[km], torch.device("cpu"))
            te_loss = float(nn.functional.nll_loss(torch.log(torch.from_numpy(P) + 1e-9), torch.from_numpy(y[km])))
            pred = P.argmax(1)
            ba = np.mean([(pred[y[km] == c] == c).mean() for c in range(n_cls) if (y[km] == c).any()])
            rows.append((tot / n, te_loss, float(ba)))
        curves.append(rows)
    return np.array(curves).mean(0)   # (EPOCHS, 3)


def main():
    ds = DATA_DIR / "dataset"
    videos = [v for v in json.load(open(ds / "videos.json")) if v["split"] in ("train", "val")]
    X = np.concatenate([np.load(ds / f"X_{s}.npy") for s in ("train", "val")])
    y = np.concatenate([np.load(ds / f"y_{s}.npy") for s in ("train", "val")])
    g = np.concatenate([np.load(ds / f"g_{s}.npy") for s in ("train", "val")])
    labels = json.load(open(ds / "labels.json"))
    kick = kick_score(X)
    folds = make_folds(videos)
    Xs, ys = [], []
    for n, c in labels.items():
        for p in sorted((DATA_DIR / "synth_keypoints" / n).glob("*.npz")):
            w, _ = video_to_windows(p)
            Xs.append(w)
            ys.append(np.full(len(w), c, y.dtype))
    synth = (np.concatenate(Xs).astype(np.float32), np.concatenate(ys))
    res = {"MLP (baseline)": run("mlp", X, y, g, folds, kick, 3),
           "1D-CNN": run("cnn", X, y, g, folds, kick, 3),
           "1D-CNN + Kimodo": run("cnn", X, y, g, folds, kick, 3, synth)}
    out = RESULTS_DIR / "figures"
    json.dump({k: v.tolist() for k, v in res.items()}, open(out / "curves.json", "w"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"MLP (baseline)": "#257de0", "1D-CNN": "#f47230", "1D-CNN + Kimodo": "#00b894"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    ep = np.arange(1, EPOCHS + 1)
    for k, v in res.items():
        axes[0].plot(ep, v[:, 0], color=colors[k], lw=2, label=k)
        axes[1].plot(ep, v[:, 1], color=colors[k], lw=2, label=k)
        axes[2].plot(ep, v[:, 2], color=colors[k], lw=2, label=k)
    for ax, t in zip(axes, ["train loss", "held-out loss (kick windows)", "held-out kick-window balanced acc"]):
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("epoch")
        ax.axvline(10, color="#666666", ls="--", lw=1)
        ax.grid(color="#e7e7e7", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[2].axhline(1 / 3, color="#666666", ls=":", lw=1)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=200)
    print("→", out / "curves.png")


if __name__ == "__main__":
    main()
