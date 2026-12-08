"""
[7단계] 최종 모델 학습 + 고정 test 영상 평가 (한 번만) + 데모용 타임라인 저장

교차검증(s6_cv.py)으로 고른 설정을 학습·검증 영상 전체로 다시 학습하고, 학습·선택에 한 번도 안 쓴 test 영상으로 평가한다.
시드 42·43·44로 세 번 학습해서 test 지표는 평균 ± 표준편차로, 데모 타임라인은 세 모델 확률의 평균으로 만든다.

영상 판정
  idle 클래스로 학습한 모델은 서 있는 장면을 idle로 보낸다. 그런데 test 영상도 대부분 서 있는 장면이라,
  모든 윈도우 확률을 평균하면 서 있는 장면이 판정을 흐린다 (G5 실험).
  그래서 영상 판정은 발차기 윈도우(발목이 엉덩이 아래 0.4m보다 높이 올라간 윈도우)의 발차기 3클래스 확률만 평균한다.
  발차기 윈도우가 하나도 없으면 전체 윈도우 평균으로 대신한다.

저장 (results/final/<tag>/)
  metrics.json     test 지표 (시드별 + 평균), 영상별 판정
  videos.csv       영상별 정답·예측·확률
  confusion.png    발차기 윈도우 혼동 행렬 (세 모델 평균 확률 기준)
  timeline/<영상>.json   프레임마다 예측 (데모 영상용, s8_demo_overlay.py가 읽음)
checkpoints/<tag>_s<seed>.pth  학습된 모델 (제출물)

사용: python s7_final.py --tag final_cnn_idle --model cnn --dataset dataset_ours --idle-class -0.4

앙상블 (--inputs 를 여러 개 주면, Z 실험의 합친 설정)
  입력 종류마다 모델을 따로 학습하고(같은 시드), 세 모델의 확률을 평균한 것을 그 시드의 예측으로 쓴다.
  예: --inputs xy bone_xy vel_xy  → 깊이(z)를 뺀 관절·뼈·속도 앙상블
  체크포인트는 checkpoints/<tag>_<입력>_s<seed>.pth, 입력 목록은 checkpoints/<tag>.json 에 저장한다.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from common import (CHECKPOINT_DIR, DATA_DIR, MAX_GAP, MODEL_INPUTS, N_JOINTS, RESULTS_DIR, SEQ_LENGTH, STRIDE,
                    load_keypoints, model_input)
from s3_train import mirror, predict_probs
from s6_cv import SEEDS, kick_score, train_eval

KICK = -0.4


def leg_normalize(X):
    """s6_cv.py --leg-norm 과 같음: 더 높이 올라간 발목이 왼쪽인 윈도우는 좌우 반전"""
    W = X.reshape(len(X), X.shape[1], 33, 3)
    hip = W[:, :, [23, 24], 1].mean(2)
    left = (W[:, :, 27, 1] - hip).max(1) > (W[:, :, 28, 1] - hip).max(1)
    X = X.copy()
    X[left] = mirror(X[left])
    return X


def windows_with_frames(npz_path):
    """common.video_to_windows 와 같은 윈도우를 만들되, 윈도우마다 '첫 프레임 번호'도 같이 돌려줌 (타임라인용)"""
    frames, motion = load_keypoints(npz_path)
    if len(frames) == 0:
        return np.zeros((0, SEQ_LENGTH, N_JOINTS * 3), np.float32), np.zeros(0, np.int64)
    segs, cur, start = [], [motion[0]], frames[0]
    for i in range(1, len(frames)):
        gap = frames[i] - frames[i - 1] - 1
        if gap > MAX_GAP:
            segs.append((start, np.asarray(cur, np.float32)))
            cur, start = [motion[i]], frames[i]
            continue
        for k in range(1, gap + 1):
            t = k / (gap + 1)
            cur.append((1 - t) * motion[i - 1] + t * motion[i])
        cur.append(motion[i])
    segs.append((start, np.asarray(cur, np.float32)))
    X, F = [], []
    for st, seg in segs:
        for s in range(0, len(seg) - SEQ_LENGTH + 1, STRIDE):
            X.append(seg[s:s + SEQ_LENGTH].reshape(SEQ_LENGTH, -1))
            F.append(st + s)
    return np.asarray(X, np.float32).reshape(-1, SEQ_LENGTH, N_JOINTS * 3), np.asarray(F, np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", choices=["mlp", "lstm", "cnn"], required=True)
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--idle-class", type=float, default=None)
    ap.add_argument("--leg-norm", action="store_true")
    ap.add_argument("--synth", default=None, help="data/<폴더>/<클래스>/*.npz 합성 동작을 학습에 추가 (s6_cv.py --synth와 같음)")
    ap.add_argument("--speed-aug", type=float, nargs="+", default=None, help="s6_cv.py --speed-aug와 같음 (실제 학습 영상 + 합성)")
    ap.add_argument("--speed-classes", nargs="+", default=None)
    ap.add_argument("--kick-from", default=None, help="H: test 발차기 윈도우 판정을 이 데이터셋의 좌표로 (s6_cv.py --kick-from과 같음)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--inputs", nargs="+", choices=MODEL_INPUTS, default=["world"],
                    help="모델 입력 종류. 여러 개면 입력마다 모델을 학습해 확률을 평균 (앙상블)")
    a = ap.parse_args()
    # s6의 train_eval이 쓰는 나머지 옵션 (최종 설정에서는 모두 끔)
    a.mirror, a.class_weight, a.dropout, a.weight_decay, a.standardize = False, False, 0.0, 0.0, False

    ds = DATA_DIR / a.dataset
    labels = json.load(open(ds / "labels.json", encoding="utf-8"))
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    n_cls = len(names)
    videos = json.load(open(ds / "videos.json", encoding="utf-8"))
    Xtr = np.concatenate([np.load(ds / f"X_{s}.npy") for s in ("train", "val")])
    ytr = np.concatenate([np.load(ds / f"y_{s}.npy") for s in ("train", "val")])
    if a.speed_aug:
        from common import speed_windows
        sfx0 = a.dataset.replace("dataset", "")
        for v in videos:
            if v["split"] == "test" or (a.speed_classes and v["action"] not in a.speed_classes):
                continue
            for f in a.speed_aug:
                w = speed_windows(DATA_DIR / f"raw_keypoints{sfx0}" / v["action"] / f"{v['name']}.npz", f)
                Xtr, ytr = np.concatenate([Xtr, w]), np.concatenate([ytr, np.full(len(w), labels[v["action"]], ytr.dtype)])
    if a.synth:
        from common import video_to_windows, speed_windows
        for c, n in enumerate(names):
            for p in sorted((DATA_DIR / a.synth / n).glob("*.npz")):
                w, _ = video_to_windows(p)
                if a.speed_aug and (not a.speed_classes or n in a.speed_classes):
                    w = np.concatenate([w] + [speed_windows(p, f) for f in a.speed_aug])
                Xtr, ytr = np.concatenate([Xtr, w]), np.concatenate([ytr, np.full(len(w), c, ytr.dtype)])
    Xte, yte, gte = (np.load(ds / f"{k}_test.npy") for k in ("X", "y", "g"))
    ktr, kte = kick_score(Xtr), kick_score(Xte)
    if a.kick_from:   # H: test의 발차기 윈도우 판정을 기준 데이터셋(원본 좌표)으로 → 입력만 바꾼 모델을 같은 윈도우로 평가
        Xref, gref = np.load(DATA_DIR / a.kick_from / "X_test.npy"), np.load(DATA_DIR / a.kick_from / "g_test.npy")
        assert len(Xref) == len(Xte) and (gref == gte).all(), f"{a.kick_from}와 {a.dataset}의 test 윈도우가 1:1로 맞지 않음"
        kte = kick_score(Xref)
    Xte_raw = Xte
    if a.leg_norm:
        Xtr, Xte = leg_normalize(Xtr), leg_normalize(Xte)
    ytr_fit = ytr.copy()
    n_out = n_cls
    if a.idle_class is not None:
        ytr_fit[ktr <= a.idle_class] = n_cls
        n_out = n_cls + 1

    # 타임라인용: test 영상별 윈도우와 시작 프레임 (데이터셋의 test 윈도우와 같은지 확인)
    sfx = a.dataset.replace("dataset", "")
    test_videos = [v for v in videos if v["split"] == "test"]
    tl_inputs = {}
    for v in test_videos:
        Xv, Fv = windows_with_frames(DATA_DIR / f"test_keypoints{sfx}" / v["action"] / f"{v['name']}.npz")
        assert np.allclose(Xv, Xte_raw[gte == v["id"]]), f"{v['name']}: 데이터셋 test 윈도우와 다름"
        tl_inputs[v["name"]] = (leg_normalize(Xv) if a.leg_norm else Xv, Fv)

    device = torch.device("cpu")
    out = RESULTS_DIR / "final" / a.tag
    (out / "timeline").mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    km = kte > KICK
    runs, Pall, Tl = [], [], {k: [] for k in tl_inputs}
    ens = a.inputs != ["world"]
    if ens:
        json.dump(dict(inputs=a.inputs, seeds=list(SEEDS)), open(CHECKPOINT_DIR / f"{a.tag}.json", "w"))
    for seed in SEEDS:
        Ps, Tseed = [], {k: [] for k in tl_inputs}
        for inp in a.inputs:
            P1, model, _ = train_eval(model_input(Xtr, inp), ytr_fit, model_input(Xte, inp), n_out, a, seed, device,
                                      return_model=True)
            name = f"{a.tag}_{inp}_s{seed}.pth" if ens else f"{a.tag}_s{seed}.pth"
            torch.save(dict(model=a.model, num_classes=n_out, labels=labels, idle=a.idle_class is not None,
                            leg_norm=a.leg_norm, dataset=a.dataset, input=inp, state_dict=model.state_dict()),
                       CHECKPOINT_DIR / name)
            Ps.append(P1)
            for k, (Xv, _) in tl_inputs.items():
                Tseed[k].append(predict_probs(model, model_input(Xv, inp), device))
        P = np.mean(Ps, 0)          # 입력이 하나면 그대로, 여러 개면 앙상블
        Pall.append(P)
        Pk = P[:, :n_cls] / P[:, :n_cls].sum(1, keepdims=True)
        pred = Pk.argmax(1)
        rec = [float((pred[yte == c] == c).mean()) for c in range(n_cls)]
        krec = [float((pred[km & (yte == c)] == c).mean()) for c in range(n_cls)]
        vt, vp = [], []
        for v in test_videos:
            m = gte == v["id"]
            mk = m & km
            vt.append(int(yte[m][0]))
            vp.append(int(Pk[mk if mk.any() else m].mean(0).argmax()))
        runs.append(dict(seed=seed, bal_acc=float(np.mean(rec)), kbal_acc=float(np.mean(krec)),
                         video_acc=float(np.mean(np.array(vt) == np.array(vp))),
                         **{f"krecall_{names[c]}": krec[c] for c in range(n_cls)}))
        for k in tl_inputs:
            Tl[k].append(np.mean(Tseed[k], 0))
        print(f"[{a.tag}] seed {seed}: test kick BA {runs[-1]['kbal_acc']:.3f} | all BA {runs[-1]['bal_acc']:.3f} | "
              f"video {runs[-1]['video_acc']:.3f}")

    # 세 모델 평균 확률로 영상별 판정과 혼동 행렬
    Pm = np.mean(Pall, 0)
    Pk = Pm[:, :n_cls] / Pm[:, :n_cls].sum(1, keepdims=True)
    rows = []
    for v in test_videos:
        m = gte == v["id"]
        mk = m & km
        p = Pk[mk if mk.any() else m].mean(0)
        rows.append(dict(video=v["name"], actual=v["action"], predicted=names[int(p.argmax())],
                         correct=v["action"] == names[int(p.argmax())], kick_windows=int(mk.sum()),
                         windows=int(m.sum()), **{f"p_{n}": round(float(p[c]), 3) for c, n in enumerate(names)}))
    with open(out / "videos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cm = np.zeros((n_cls, n_cls), np.int64)
    for t, p in zip(yte[km], Pk[km].argmax(1)):
        cm[t, p] += 1
    keys = ["bal_acc", "kbal_acc", "video_acc"] + [f"krecall_{n}" for n in names]
    summ = {k: (float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))) for k in keys}
    json.dump(dict(tag=a.tag, args=vars(a), runs=runs, summary=summ, ensemble_videos=rows,
                   ensemble_video_acc=float(np.mean([r["correct"] for r in rows])),
                   confusion_kick_windows=cm.tolist(), names=names),
              open(out / "metrics.json", "w"), indent=1, ensure_ascii=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.imshow(cm, cmap="Blues")
        for i in range(n_cls):
            for j in range(n_cls):
                ax.text(j, i, cm[i, j], ha="center", va="center")
        ax.set_xticks(range(n_cls), names, rotation=20)
        ax.set_yticks(range(n_cls), names)
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
        ax.set_title("test, kick windows (3-seed mean)")
        fig.tight_layout()
        fig.savefig(out / "confusion.png", dpi=150)
    except ImportError:
        pass

    # 데모 타임라인: 프레임마다, 그 프레임을 포함하는 윈도우들의 평균 확률
    for k, (Xv, Fv) in tl_inputs.items():
        Pv = np.mean(Tl[k], 0)
        kick_v = kick_score(Xv) > KICK
        frames = {}
        for p, f0, kk in zip(Pv, Fv, kick_v):
            for f in range(f0, f0 + SEQ_LENGTH):
                frames.setdefault(int(f), []).append((p, kk))
        tl = []
        for f in sorted(frames):
            ps = np.mean([p for p, _ in frames[f]], 0)
            kick = any(kk for _, kk in frames[f])
            pk = ps[:n_cls] / ps[:n_cls].sum()
            tl.append(dict(frame=f, kick=bool(kick), idle=float(ps[n_cls]) if n_out > n_cls else None,
                           probs=[round(float(x), 3) for x in pk]))
        v = next(x for x in test_videos if x["name"] == k)
        json.dump(dict(video=k, actual=v["action"], names=names, frames=tl,
                       verdict=next(r["predicted"] for r in rows if r["video"] == k)),
                  open(out / "timeline" / f"{k}.json", "w"), ensure_ascii=False)

    print(f"→ {a.tag}: test kick BA {summ['kbal_acc'][0]:.3f} ± {summ['kbal_acc'][1]:.3f}, "
          f"video (3-model mean) {np.mean([r['correct'] for r in rows]):.3f}  → {out}")
    for r in rows:
        print(f"   {'O' if r['correct'] else 'X'} {r['video']:26s} {r['actual']:16s} → {r['predicted']}")


if __name__ == "__main__":
    main()
