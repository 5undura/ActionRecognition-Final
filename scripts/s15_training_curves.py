"""
[15단계] 학습 과정 실험(T)의 before/after 학습 곡선

1D-CNN + 원본 좌표(R7, 기준)와 학습 과정을 하나씩 바꾼 설정을 같은 데이터, 같은 겹 배정, 같은 시드로 다시 학습하면서
epoch마다 학습 손실, 평가 겹 손실, 평가 겹 발차기 윈도우 balanced accuracy를 잰다.
  base     Adam 1e-3, weight decay 0, CrossEntropy            (results/cv/R7_cnn_raw.json)
  lr3e-4   학습률 1e-3 → 3e-4                                  (T1_lr3e-4)
  wd       weight decay 1e-3                                   (T2_wd)
  ls       label smoothing 0.1                                 (T3_ls)
  cw       클래스 가중치                                        (T4_cw)
epoch 5와 20(T7, T6)은 같은 시드에서 기준 곡선의 5번째, 20번째 지점이라 따로 돌리지 않고 기준을 20 epoch까지 돌려서 본다.

s6_cv.py와 같은 순서로 학습하므로(겹 배정 3가지 × 시드 42·43·44, 5겹의 예측을 모아서 지표 계산),
epoch 10의 값이 results/cv/<tag>.json의 kbal_acc와 같아야 한다. 실행 끝에 그 차이를 출력한다.
손실은 설정끼리 비교할 수 있게 label smoothing과 가중치를 뺀 일반 cross entropy로 잰다 (학습에 쓴 손실도 같이 저장).

사용: python s15_training_curves.py --config base      (설정 하나, CPU에서 약 5분. 여러 개를 동시에 돌려도 된다)
      python s15_training_curves.py --plot             (results/curves/*.json → results/figures/training_curves.png)
결과: results/curves/<config>.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from common import DATA_DIR, RESULTS_DIR
from models import build_model
from s3_train import predict_probs
from s6_cv import SEEDS, kick_score, make_folds, make_optimizer, make_scheduler
from torch.utils.data import DataLoader, TensorDataset

CONFIGS = {
    "base": dict(tag="R7_cnn_raw", label="baseline (lr 1e-3)"),
    "lr3e-4": dict(tag="T1_lr3e-4", label="lr 3e-4", lr=3e-4),
    "wd": dict(tag="T2_wd", label="weight decay 1e-3", weight_decay=1e-3),
    "ls": dict(tag="T3_ls", label="label smoothing 0.1", label_smoothing=0.1),
    "cw": dict(tag="T4_cw", label="class weights", class_weight=True),
    "sgd": dict(tag="O1_sgd", label="SGD momentum 0.9, lr 1e-2", optimizer="sgd", lr=1e-2),
    "adamw": dict(tag="O2_adamw", label="AdamW (weight decay 1e-2)", optimizer="adamw", weight_decay=1e-2),
    "cosine": dict(tag="O3_cosine", label="Adam + cosine (0 at epoch 10)", scheduler="cosine", sched_epochs=10),
}
EPOCH_TAGS = {5: "T7_ep5", 20: "T6_ep20"}   # 기준 곡선의 epoch 5, 20 지점과 비교할 기록


def train_curve(Xtr, ytr, Xte, n_cls, cfg, seed, epochs):
    """s6_cv.train_eval과 같은 순서로 학습하면서 epoch마다 평가 겹 확률을 돌려준다"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model("cnn", n_cls, frame_dim=Xtr.shape[2], seq_len=Xtr.shape[1])
    w = None
    if cfg.get("class_weight"):
        cnt = np.bincount(ytr, minlength=n_cls).astype(np.float64)
        w = torch.tensor(cnt.sum() / (n_cls * np.maximum(cnt, 1)), dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=cfg.get("label_smoothing", 0.0))
    from types import SimpleNamespace
    a = SimpleNamespace(lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("weight_decay", 0.0), optimizer=cfg.get("optimizer", "adam"),
                        momentum=0.9, scheduler=cfg.get("scheduler", "none"), sched_epochs=cfg.get("sched_epochs"), epochs=epochs)
    opt = make_optimizer(model.parameters(), a)
    sched = make_scheduler(opt, a)
    dl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)), batch_size=16, shuffle=True,
                    generator=torch.Generator().manual_seed(seed))
    probs, losses = [], []
    for _ in range(epochs):
        model.train()
        ce, obj, n = 0.0, 0.0, 0
        for xb, yb in dl:
            out = model(xb)
            loss = crit(out, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ce += nn.functional.cross_entropy(out.detach(), yb).item() * len(xb)
            obj += loss.item() * len(xb)
            n += len(xb)
        if sched is not None:
            sched.step()
        with torch.no_grad():
            probs.append(predict_probs(model, Xte, torch.device("cpu")))
        losses.append((ce / n, obj / n))
    return probs, losses


def run(name, epochs, fold_repeats):
    cfg = CONFIGS[name]
    ds = DATA_DIR / "dataset"
    videos = [v for v in json.load(open(ds / "videos.json", encoding="utf-8")) if v["split"] in ("train", "val")]
    X = np.concatenate([np.load(ds / f"X_{s}.npy") for s in ("train", "val")])
    y = np.concatenate([np.load(ds / f"y_{s}.npy") for s in ("train", "val")])
    g = np.concatenate([np.load(ds / f"g_{s}.npy") for s in ("train", "val")])
    n_cls = len(json.load(open(ds / "labels.json", encoding="utf-8")))
    km = kick_score(X) > -0.4
    fold_sets = [make_folds(videos)] + [make_folds(videos, rng=np.random.default_rng(1000 + r)) for r in range(1, fold_repeats)]
    runs = []
    for rep_i, fold in enumerate(fold_sets):
        fvec = np.array([fold.get(int(v), -1) for v in g])
        for seed in SEEDS:
            P = np.zeros((epochs, len(X), n_cls), np.float32)
            tl = np.zeros((epochs, 2))
            n_tr = 0
            for f in sorted(set(fold.values())):
                tr, te = fvec != f, fvec == f
                probs, losses = train_curve(X[tr], y[tr], X[te], n_cls, cfg, seed, epochs)
                P[:, te] = np.stack(probs)
                tl += np.array(losses) * tr.sum()
                n_tr += tr.sum()
            tl /= n_tr
            rows = []
            for e in range(epochs):
                pred = P[e].argmax(1)
                krec = [float((pred[km & (y == c)] == c).mean()) for c in range(n_cls)]
                nll = float(-np.log(P[e][km, y[km]] + 1e-9).mean())
                rows.append(dict(train_ce=float(tl[e, 0]), train_objective=float(tl[e, 1]), heldout_ce=nll,
                                 kbal_acc=float(np.mean(krec)), krecall=krec))
            runs.append(dict(fold_rep=rep_i, seed=seed, epochs=rows))
            print(f"[{name}] folds {rep_i} seed {seed}: epoch 10 kick BA {rows[min(9, epochs - 1)]['kbal_acc']:.3f}", flush=True)
    out = RESULTS_DIR / "curves"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(dict(config=name, **cfg, epochs=epochs, fold_repeats=fold_repeats, seeds=SEEDS, runs=runs),
              open(out / f"{name}.json", "w"), indent=1)
    check(name)


def load(name):
    d = json.load(open(RESULTS_DIR / "curves" / f"{name}.json"))
    return d, {k: np.array([[e[k] for e in r["epochs"]] for r in d["runs"]]) for k in ("train_ce", "heldout_ce", "kbal_acc")}


def check(name):
    """epoch 10 (기준은 5, 20도)의 값을 results/cv의 기록과 비교"""
    d, c = load(name)
    pairs = [(10, d["tag"])] + (list(EPOCH_TAGS.items()) if name == "base" else [])
    for ep, tag in pairs:
        if ep > d["epochs"]:
            continue
        rec = json.load(open(RESULTS_DIR / "cv" / f"{tag}.json", encoding="utf-8"))
        ref = np.array([r["kbal_acc"] for r in rec["runs"]])[:len(c["kbal_acc"])]
        mine = c["kbal_acc"][:, ep - 1]
        print(f"[{name}] epoch {ep}: {mine.mean():.3f} ± {mine.std():.3f} | 기록 {tag} {ref.mean():.3f} ± {ref.std():.3f} | "
              f"실행별 최대 차이 {np.abs(mine - ref).max():.4f}")


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [n for n in CONFIGS if n != "base" and (RESULTS_DIR / "curves" / f"{n}.json").exists()]
    _, base = load("base")
    cols = [("train_ce", "train loss (cross entropy)"), ("heldout_ce", "held-out loss (kick windows)"),
            ("kbal_acc", "held-out kick-window balanced acc")]
    fig, axes = plt.subplots(len(names), 3, figsize=(12, 2.6 * len(names)), sharex=True, squeeze=False)
    for i, n in enumerate(names):
        d, c = load(n)
        for j, (k, title) in enumerate(cols):
            ax = axes[i, j]
            for cur, color, lab in [(base[k], "#666666", CONFIGS["base"]["label"]), (c[k], "#f47230", d["label"])]:
                ep = np.arange(1, cur.shape[1] + 1)
                m, s = cur.mean(0), cur.std(0)
                ax.plot(ep, m, color=color, lw=2, label=lab)
                ax.fill_between(ep, m - s, m + s, color=color, alpha=0.15, lw=0)
            for x in (5, 10, 20):
                ax.axvline(x, color="#666666", ls="--" if x == 10 else ":", lw=0.8)
            if k == "kbal_acc":
                ax.axhline(1 / 3, color="#666666", ls=":", lw=0.8)
                ax.set_ylim(0.3, 0.6)
            if i == 0:
                ax.set_title(title, fontsize=10)
            if i == len(names) - 1:
                ax.set_xlabel("epoch")
            ax.grid(color="#e7e7e7", lw=0.6)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        axes[i, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("1D-CNN, raw input: baseline vs one training change (mean ± std over 3 fold splits × 3 seeds)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out = RESULTS_DIR / "figures" / "training_curves.png"
    fig.savefig(out, dpi=180)
    print("→", out)
    for n in ["base"] + names:
        check(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=list(CONFIGS) + ["all"], default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--fold-repeats", type=int, default=3)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    for n in (list(CONFIGS) if a.config == "all" else [a.config] if a.config else []):
        run(n, a.epochs, a.fold_repeats)
    if a.plot:
        plot()


if __name__ == "__main__":
    main()
