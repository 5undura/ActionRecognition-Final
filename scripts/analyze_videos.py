"""
[분석] 영상별로 '몸이 카메라를 어느 방향으로 보고 있나'와 '교차검증에서 얼마나 맞혔나'를 나란히 본다 → E7(시점 정규화) 근거 확인

몸 방향(yaw): 오른쪽→왼쪽 엉덩이 벡터의 x-z 평면 각도. 0° = 엉덩이 선이 카메라 화면과 평행 (정면 또는 뒷모습),
             ±90° = 엉덩이 선이 카메라 쪽을 향함 (옆모습). 영상 안 중앙값과 흩어진 정도(IQR)를 같이 봄.
맞힌 비율: s6_cv.py와 같은 설정(채널 5겹, 시드 하나)으로 돌려서, 그 영상이 평가될 때 윈도우를 몇 % 맞혔나
사용: python analyze_videos.py --model mlp --dataset dataset_ours
출력: results/analysis/videos_<dataset>_<model>.csv, .png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import DATA_DIR, RESULTS_DIR
from s6_cv import kick_score, make_folds, train_eval


def yaw_deg(X):
    W = X.reshape(len(X), X.shape[1], 33, 3)
    v = W[:, :, 23] - W[:, :, 24]
    return np.degrees(np.arctan2(v[..., 2], v[..., 0])).ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlp")
    ap.add_argument("--dataset", default="dataset_ours")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    ns = argparse.Namespace(model=a.model, epochs=10, lr=1e-3, mirror=False, dropout=0.0, class_weight=False, weight_decay=0.0)
    ds = Path(DATA_DIR) / a.dataset
    names = [k for k, _ in sorted(json.load(open(ds / "labels.json")).items(), key=lambda kv: kv[1])]
    videos = [v for v in json.load(open(ds / "videos.json")) if v["split"] in ("train", "val")]
    X = np.concatenate([np.load(ds / f"X_{s}.npy") for s in ("train", "val")])
    y = np.concatenate([np.load(ds / f"y_{s}.npy") for s in ("train", "val")])
    g = np.concatenate([np.load(ds / f"g_{s}.npy") for s in ("train", "val")])
    fold = make_folds(videos)
    fv = np.array([fold[int(v)] for v in g])
    P = np.zeros((len(X), len(names)), np.float32)
    for f in sorted(set(fold.values())):
        P[fv == f] = train_eval(X[fv != f], y[fv != f], X[fv == f], len(names), ns, a.seed, torch.device("cpu"))
    pred = P.argmax(1)
    kick = kick_score(X) > -0.4
    rows = []
    for v in videos:
        m = g == v["id"]
        yw = yaw_deg(X[m])
        rows.append(dict(video=v["name"], action=v["action"], windows=int(m.sum()), kick_pct=round(float(kick[m].mean()) * 100),
                         yaw_med=round(float(np.median(yw))), yaw_iqr=round(float(np.subtract(*np.percentile(yw, [75, 25])))),
                         acc=round(float((pred[m] == y[m]).mean()), 2),
                         acc_kick=round(float((pred[m & kick] == y[m & kick]).mean()), 2) if (m & kick).any() else None,
                         predicted_most=names[int(np.bincount(pred[m], minlength=len(names)).argmax())]))
    out = Path(RESULTS_DIR) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    import csv
    with open(out / f"videos_{a.dataset}_{a.model}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['action'][:9]:9s} {r['video'][:22]:22s} win {r['windows']:3d} kick {r['kick_pct']:3d}% yaw {r['yaw_med']:5d}° (IQR {r['yaw_iqr']:3d}) "
              f"acc {r['acc']:.2f} acc_kick {r['acc_kick']} → {r['predicted_most']}")
    fig, ax = plt.subplots(figsize=(6, 4))
    col = {"front_kick": "#d1242f", "roundhouse_kick": "#0969da", "tornado_kick": "#1a7f37"}
    for r in rows:
        ax.scatter(abs(r["yaw_med"]), r["acc"], color=col[r["action"]], s=20 + r["windows"] / 3, alpha=.7, label=r["action"])
    h, l = ax.get_legend_handles_labels(); d = dict(zip(l, h)); ax.legend(d.values(), d.keys(), fontsize=8)
    ax.set_xlabel("|body yaw| median [deg] (0 = facing camera or back, 90 = side view)"); ax.set_ylabel("CV window accuracy")
    fig.tight_layout(); fig.savefig(out / f"videos_{a.dataset}_{a.model}.png", dpi=130)


if __name__ == "__main__":
    main()
