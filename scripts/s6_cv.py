"""
[6단계] 채널 단위 교차검증 + balanced accuracy

왜 바꿨나 (docs/evaluation_change.md)
  - (처음 만들 때, 12/9 이전 데이터) 고정 test 8영상은 윈도우의 73%가 앞차기라서, 무조건 앞차기라고 해도 윈도우 정확도가 0.728. 판단에 못 씀
  - val은 클래스당 영상 1~2개 → 어떤 설정이 나은지 고르는 도구로 너무 작음
  → 학습·검증 영상(지금 23영상, 17채널)을 채널(사람) 단위 5겹으로 돌려 가며 하나씩 빼서 평가하고,
    balanced accuracy를 주 지표로 쓴다. 고정 test(지금 9영상, s7_final.py)는 설정을 고르는 데 쓰지 않는다.

겹(fold) 나누기: 같은 채널은 항상 같은 겹 (여러 클래스에 걸친 채널은 그 클래스들을 같이 뺌)
  각 겹 = 클래스마다 채널이 고르게 빠짐 → 23영상 기준 학습 약 18영상, 평가 약 5영상. 5겹이면 모든 영상이 한 번씩 평가됨.
  --fold-repeats 3이면 채널 배정을 3가지로 바꿔 반복한다 (겹 배정 3 × 시드 3 = 9번).
학습: epoch 고정 (기본 10. 고정 분할 실험 E1~E4 6개의 val 기준 best epoch이 2~14였고 6개 중 5개가 10 이하, results/early_split/experiments.md).
  평가 영상으로 epoch을 고르면 정보가 새므로 고정.

지표 (5겹의 평가 결과를 모아서 계산, 반복 전체의 평균 ± 표준편차)
  kbal_acc     발차기 윈도우(발목이 엉덩이 아래 0.4m보다 위)만 본 balanced accuracy. 보고서의 주 지표
  bal_acc      윈도우 단위 balanced accuracy = 클래스별 재현율 평균 (우연 수준 0.33, 클래스 수가 달라도 공정)
  recall_<cls> 클래스별 재현율 (어느 클래스를 못 맞히나)
  video_acc    학습·검증 영상 중 맞힌 비율 (영상 전체 윈도우 확률 평균의 최댓값)
  video_acc_kick  발차기 윈도우만 평균해서 영상 판정 (발차기 필터로 학습한 모델은 서 있는 장면을 배운 적이 없으므로)

사용: python s6_cv.py --tag E1cv --model mlp --dataset dataset
      python s6_cv.py --tag E5cv --model lstm --dataset dataset_ours --kick-filter -0.4
결과: results/cv/<tag>.json, results/cv/summary.md (실행할 때마다 한 줄씩 갱신)
"""
import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from common import DATA_DIR, FINAL_ROOT, RESULTS_DIR, angle_features, normalize_windows
from models import build_model, build_graph_model
from s3_train import mirror, predict_probs

SEEDS = [42, 43, 44]


def kick_score(X):
    """윈도우 안에서 발목이 엉덩이 기준으로 가장 높이 올라간 높이 [m] (y 위쪽 +). 서 있으면 약 -0.65"""
    W = X.reshape(len(X), X.shape[1], 33, 3)
    hip = W[:, :, [23, 24], 1].mean(2)
    return (W[:, :, [27, 28], 1] - hip[:, :, None]).max(axis=(1, 2))


def video_channel():
    return {r["video_id"]: r["channel"] for r in csv.DictReader(open(FINAL_ROOT / "sources.csv", encoding="utf-8"))}


def make_folds(videos, n_folds=5, rng=None):
    """채널을 겹에 배정. 여러 클래스에 걸친 채널을 먼저 배정해서, 각 겹에 클래스별로 채널이 하나씩 가도록.
    rng를 주면 같은 조건의 채널끼리 순서를 섞어서 다른 배정을 만든다 (--fold-repeats)"""
    ch = video_channel()
    by_ch = {}
    for v in videos:
        c = ch.get(v["name"].rsplit("_", 1)[0], v["name"])
        by_ch.setdefault(c, set()).add(v["action"])
    tie = {c: (rng.random() if rng is not None else 0.0) for c in by_ch}
    order = sorted(by_ch, key=lambda c: (-len(by_ch[c]), tie[c], c))
    # 겹마다 클래스별 채널 수를 세서, 이 채널의 클래스가 가장 적게 들어간 겹에 넣는다
    # (처음 버전은 클래스 '종류'만 봐서, 돌개차기 채널 7개가 3·1·1·1·1로 한 겹에 몰렸음 → 2·2·1·1·1로 고침)
    fold_of, cnt = {}, [dict() for _ in range(n_folds)]
    for c in order:
        f = min(range(n_folds), key=lambda k: (max(cnt[k].get(x, 0) for x in by_ch[c]), sum(cnt[k].values()), k))
        fold_of[c] = f
        for x in by_ch[c]:
            cnt[f][x] = cnt[f].get(x, 0) + 1
    return {v["id"]: fold_of[ch.get(v["name"].rsplit("_", 1)[0], v["name"])] for v in videos}


def make_optimizer(params, a):
    """O 실험: 옵티마이저 종류 (기본 adam이면 예전과 완전히 같음)"""
    name = getattr(a, "optimizer", "adam")
    if name == "sgd":
        return torch.optim.SGD(params, lr=a.lr, momentum=getattr(a, "momentum", 0.9), weight_decay=a.weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    return torch.optim.Adam(params, lr=a.lr, weight_decay=a.weight_decay)


def make_scheduler(opt, a):
    """O3: cosine 스케줄. epoch마다 갱신하고 sched_epochs(기본 = epochs) 뒤에는 학습률 0으로 둠. 기본 none"""
    if getattr(a, "scheduler", "none") != "cosine":
        return None
    T = getattr(a, "sched_epochs", None) or a.epochs
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 0.5 * (1 + math.cos(math.pi * min(e, T) / T)))


def train_eval(Xtr, ytr, Xte, n_cls, a, seed, device, return_model=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if getattr(a, "standardize", False):
        # 특징마다 (학습 겹의) 평균 0, 표준편차 1로 맞춤. 평가 겹의 통계는 쓰지 않음 (정보 누출 방지)
        mu = Xtr.reshape(-1, Xtr.shape[2]).mean(0)
        sd = Xtr.reshape(-1, Xtr.shape[2]).std(0) + 1e-6
        Xtr, Xte = ((Xtr - mu) / sd).astype(np.float32), ((Xte - mu) / sd).astype(np.float32)
    if a.mirror:
        Xtr, ytr = np.concatenate([Xtr, mirror(Xtr)]), np.concatenate([ytr, ytr])
    if a.model in ("stgcn", "transformer"):   # G: 그래프 합성곱과 작은 Transformer (크기는 --model-size)
        model = build_graph_model(a.model, a.model_size, n_cls, frame_dim=Xtr.shape[2]).to(device)
    else:
        model = build_model(a.model, n_cls, dropout=a.dropout, frame_dim=Xtr.shape[2], seq_len=Xtr.shape[1]).to(device)
    if a.class_weight:
        cnt = np.bincount(ytr, minlength=n_cls).astype(np.float64)
        w = torch.tensor(cnt.sum() / (n_cls * np.maximum(cnt, 1)), dtype=torch.float32, device=device)
        crit = nn.CrossEntropyLoss(weight=w, label_smoothing=getattr(a, "label_smoothing", 0.0))
    else:
        crit = nn.CrossEntropyLoss(label_smoothing=getattr(a, "label_smoothing", 0.0))
    opt = make_optimizer(model.parameters(), a)
    sched = make_scheduler(opt, a)
    dl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)), batch_size=16, shuffle=True,
                    generator=torch.Generator().manual_seed(seed))
    mix, crop = getattr(a, "mixup", 0.0), getattr(a, "crop_aug", False)
    for _ in range(a.epochs):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            if crop and np.random.rand() < 0.5:   # Z6: 시간축 자르기·늘리기 (배치 전체에 같은 구간)
                T = xb.shape[1]
                L = np.random.randint(20, T)
                s0 = np.random.randint(0, T - L + 1)
                xb = torch.nn.functional.interpolate(xb[:, s0:s0 + L].transpose(1, 2), size=T, mode="linear",
                                                     align_corners=True).transpose(1, 2).contiguous()
            if mix > 0:   # Z5: 두 윈도우를 lam : 1-lam 으로 섞고, 손실도 같은 비율로 섞음
                lam = float(np.random.beta(mix, mix))
                perm = torch.randperm(len(xb), generator=torch.Generator().manual_seed(int(np.random.randint(1 << 30))))
                out_ = model(lam * xb + (1 - lam) * xb[perm])
                loss = lam * crit(out_, yb) + (1 - lam) * crit(out_, yb[perm])
            else:
                loss = crit(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if sched is not None:
            sched.step()
    if return_model:
        return predict_probs(model, Xte, device), model, (mu, sd) if getattr(a, "standardize", False) else None
    return predict_probs(model, Xte, device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--desc", default="")
    ap.add_argument("--model", choices=["mlp", "lstm", "cnn", "stgcn", "transformer"], required=True)
    ap.add_argument("--model-size", choices=["s", "l"], default="s",
                    help="G: stgcn/transformer 크기. s = 1D-CNN과 비슷한 파라미터 수, l = 약 10배 (models.GRAPH_CONFIGS)")
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--kick-filter", type=float, default=None,
                    help="학습 윈도우 중 발목이 엉덩이 기준 이 높이[m]보다 높이 올라간 것만 사용 (평가 윈도우는 그대로)")
    ap.add_argument("--train-videos", type=int, default=None,
                    help="E9: 겹마다 클래스당 학습 영상을 이 개수만 무작위로 사용 (영상 수 학습 곡선)")
    ap.add_argument("--features", choices=["coords", "angles", "both"], default="coords",
                    help="B: coords=좌표 99개, angles=관절 각도·속도 등 22개, both=둘 다")
    ap.add_argument("--standardize", action="store_true", help="특징마다 학습 겹 평균·표준편차로 표준화")
    ap.add_argument("--idle-class", type=float, default=None,
                    help="G1: 학습에서 발목이 엉덩이 기준 이 높이[m]보다 안 올라간 윈도우를 'idle'(4번째 클래스)로 다시 라벨. "
                         "판정은 발차기 3클래스 중 최댓값")
    ap.add_argument("--leg-norm", action="store_true",
                    help="G2: 윈도우마다 더 높이 올라간 발목이 왼쪽이면 좌우 반전해서, 차는 다리를 항상 오른쪽으로 맞춤 (학습·평가 모두)")
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--class-weight", action="store_true")
    ap.add_argument("--label-smoothing", type=float, default=0.0,
                    help="정답 확률을 1 대신 1-ε로 두고 나머지 클래스에 ε를 나눠 줌. 라벨 잡음이 많을 때 과신을 줄임")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--optimizer", choices=["adam", "adamw", "sgd"], default="adam", help="O: 옵티마이저 종류")
    ap.add_argument("--momentum", type=float, default=0.9, help="O1: SGD momentum")
    ap.add_argument("--scheduler", choices=["none", "cosine"], default="none", help="O3: 학습률 스케줄")
    ap.add_argument("--sched-epochs", type=int, default=None, help="cosine이 0이 되는 epoch (기본 = --epochs)")
    ap.add_argument("--eval-used-only", action="store_true",
                    help="sources.csv에서 use=no인 영상은 평가에서 뺌 (학습에는 남음). 데이터 정리 전·후를 같은 영상으로 비교할 때")
    ap.add_argument("--eval-same-as", default=None,
                    help="이 tag의 결과에 있던 영상만 평가 (학습은 전부). 영상을 추가했을 때 같은 평가 영상으로 비교")
    ap.add_argument("--save-preds", action="store_true",
                    help="9번(겹 배정 × 시드)의 윈도우별 확률 평균을 results/cv/<tag>_preds.npz로 저장 (그림·실패 분석용)")
    ap.add_argument("--synth", default=None,
                    help="K: data/<이 폴더>/<클래스>/*.npz 합성 동작(Kimodo)을 모든 겹의 학습에만 추가. 평가는 실제 영상만")
    ap.add_argument("--synth-classes", nargs="+", default=None, help="이 클래스의 합성 동작만 추가 (기본: 전부)")
    ap.add_argument("--synth-ratio", type=float, default=None,
                    help="R: 합성 윈도우를 실제 학습·검증 윈도우 수의 이 배율만큼만 (클래스별 같은 수, 시드 0으로 무작위 선택)")
    ap.add_argument("--speed-aug", type=float, nargs="+", default=None,
                    help="V: 영상을 이 배율로 빠르게 재생한 윈도우를 학습에 추가 (예: 1.5 2.0). 평가에는 안 씀")
    ap.add_argument("--speed-on", choices=["all", "real", "synth"], default="all",
                    help="속도 증강을 실제 영상·합성 동작 중 어디에 적용할지")
    ap.add_argument("--speed-classes", nargs="+", default=None,
                    help="속도 증강을 이 클래스에만 (기본: 전부). 클래스마다 속도 분포를 맞추려고")
    ap.add_argument("--kick-from", default=None,
                    help="H: 발차기 윈도우 판정을 이 데이터셋의 좌표로 (예: dataset). 입력만 바꾼 데이터셋을 같은 윈도우로 평가할 때")
    ap.add_argument("--fold-repeats", type=int, default=1,
                    help="겹 배정을 이 횟수만큼 바꿔 가며 반복 (1 = 기본 배정만). 겹 배정에 따른 흔들림까지 평균·편차에 넣기 위해")
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS,
                    help="S: 시드 목록 (기본 42 43 44). 시드 확장 검증에서 42~51처럼 늘릴 때")
    ap.add_argument("--device", default="cpu", help="S: cpu(기본) 또는 cuda")
    # Z 실험 (docs/plans/plan_accuracy_z.md). 기본값이면 예전과 똑같이 동작
    ap.add_argument("--input", choices=["world", "xy", "img", "world_img", "bone", "vel", "motionbert"], default="world",
                    help="Z1 xy=깊이 빼기, Z2 img=화면 2D+visibility, Z3 world_img=둘 다, Z7 bone·vel=뼈 벡터·속도")
    ap.add_argument("--drop-z", action="store_true", help="Z1+Z7 합친 설정용: bone·vel 입력에서도 깊이(z)를 뺌")
    ap.add_argument("--img-dataset", default="dataset_img", help="--input img/world_img 일 때 실제 영상의 2D 윈도우 (z0_build_img.py)")
    ap.add_argument("--mixup", type=float, default=0.0, help="Z5: mixup 알파 (0이면 끔)")
    ap.add_argument("--crop-aug", action="store_true", help="Z6: 배치마다 50%% 확률로 20~29프레임을 잘라 30프레임으로 늘림")
    ap.add_argument("--save-run-preds", action="store_true", help="Z7·Z8: 실행마다 확률을 따로 저장 (<tag>_runs.npz)")
    ap.add_argument("--random-split", action="store_true", help="ZR: 채널 대신 윈도우 단위 무작위 5겹 (보고서용 비교)")
    ap.add_argument("--deterministic", action="store_true",
                    help="S: torch.use_deterministic_algorithms(True). GPU면 CUBLAS_WORKSPACE_CONFIG=:4096:8도 켬")
    a = ap.parse_args()
    if a.deterministic:
        # cuBLAS는 이 환경변수가 CUDA 초기화 전에 있어야 같은 입력에 같은 결과를 낸다
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    t_start = time.time()

    ds = Path(a.data_dir) / a.dataset
    labels = json.load(open(ds / "labels.json", encoding="utf-8"))
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    videos = [v for v in json.load(open(ds / "videos.json", encoding="utf-8")) if v["split"] in ("train", "val")]
    X = np.concatenate([np.load(ds / f"X_{s}.npy") for s in ("train", "val")])
    y = np.concatenate([np.load(ds / f"y_{s}.npy") for s in ("train", "val")])
    g = np.concatenate([np.load(ds / f"g_{s}.npy") for s in ("train", "val")])
    n_real = len(X)
    aug = np.zeros(len(X), bool)   # 증강으로 만든 윈도우 (평가에서 제외)
    if a.speed_aug and a.speed_on in ("all", "real"):
        from common import speed_windows
        sfx = a.dataset.replace("dataset", "")
        Xa, ya, ga = [], [], []
        for v in videos:
            if a.speed_classes and v["action"] not in a.speed_classes:
                continue
            p = Path(a.data_dir) / f"raw_keypoints{sfx}" / v["action"] / f"{v['name']}.npz"
            for f in a.speed_aug:
                w = speed_windows(p, f)   # (속도 증강은 30프레임 데이터에서만 썼음)
                Xa.append(w)
                ya.append(np.full(len(w), labels[v["action"]], y.dtype))
                ga.append(np.full(len(w), v["id"], g.dtype))   # 원래 영상과 같은 번호 → 같은 겹 (평가 영상의 빠른 버전이 학습에 새지 않게)
        n0 = len(X)
        X, y, g = np.concatenate([X] + Xa).astype(np.float32), np.concatenate([y] + ya), np.concatenate([g] + ga)
        aug = np.concatenate([aug, np.ones(len(X) - n0, bool)])
        print(f"실제 영상 속도 증강 {len(X) - n0}개 추가 (배율 {a.speed_aug})")
    if a.synth:
        from common import video_to_windows
        Xs, ys = [], []
        for c, n in enumerate(names):
            if a.synth_classes and n not in a.synth_classes:
                continue
            for p in sorted((Path(a.data_dir) / a.synth / n).glob("*.npz")):
                w, _ = video_to_windows(p, X.shape[1])   # 실제 데이터와 같은 윈도우 길이
                if a.speed_aug and a.speed_on in ("all", "synth") and (not a.speed_classes or n in a.speed_classes):
                    from common import speed_windows
                    w = np.concatenate([w] + [speed_windows(p, f) for f in a.speed_aug])
                Xs.append(w)
                ys.append(np.full(len(w), c, y.dtype))
        n0 = len(X)
        if a.synth_ratio is not None:
            Xs_all, ys_all = np.concatenate(Xs), np.concatenate(ys)
            per = int(round(a.synth_ratio * n_real / len(names)))
            rs = np.random.default_rng(0)
            keep = np.concatenate([rs.choice(np.where(ys_all == c)[0], min(per, int((ys_all == c).sum())), replace=False)
                                   for c in range(len(names))])
            Xs, ys = [Xs_all[keep]], [ys_all[keep]]
        X = np.concatenate([X] + Xs).astype(np.float32)
        y = np.concatenate([y] + ys)
        g = np.concatenate([g, np.full(len(X) - n0, -1, g.dtype)])   # 영상 번호 -1 = 합성 (어느 겹에도 안 들어감 → 항상 학습)
        aug = np.concatenate([aug, np.ones(len(X) - n0, bool)])
        print(f"합성 윈도우 {len(X) - n0}개 추가: " + ", ".join(f"{n} {int((y[n0:] == c).sum())}" for c, n in enumerate(names)))
    kick = kick_score(X)  # 정규화 전 좌표로 판정
    if a.kick_from:   # H: 입력 좌표를 바꿔도 같은 윈도우를 '발차기 윈도우'로 평가하려고, 판정만 기준 데이터셋의 좌표로 한다
        ref = Path(a.data_dir) / a.kick_from
        Xr, yr, gr = (np.concatenate([np.load(ref / f"{k}_{sp}.npy") for sp in ("train", "val")]) for k in ("X", "y", "g"))
        if len(Xr) != n_real or not (yr == y[:n_real]).all() or not (gr == g[:n_real]).all():
            raise SystemExit(f"{a.kick_from}와 {a.dataset}의 윈도우가 1:1로 맞지 않음 ({len(Xr)} vs {n_real}) → 같은 프레임으로 만든 데이터셋인지 확인")
        kick[:n_real] = kick_score(Xr)
    if a.leg_norm:
        W = X.reshape(len(X), X.shape[1], 33, 3)
        hip = W[:, :, [23, 24], 1].mean(2)
        left = (W[:, :, 27, 1] - hip).max(1) > (W[:, :, 28, 1] - hip).max(1)
        X = X.copy()
        X[left] = mirror(X[left])
    if a.normalize:
        X = normalize_windows(X)
    if a.input != "world":
        from common import bone_input, pseudo_2d, velocity_input
        if a.input in ("img", "world_img", "motionbert"):
            ri = Path(a.data_dir) / a.img_dataset
            Xi = np.concatenate([np.load(ri / f"X_{sp}.npy") for sp in ("train", "val")])
            gi = np.concatenate([np.load(ri / f"g_{sp}.npy") for sp in ("train", "val")])
            if len(Xi) != n_real or not (gi == g[:n_real]).all():
                raise SystemExit("2D 데이터셋과 윈도우가 맞지 않음 (z0_build_img.py 다시 실행)")
            I = np.concatenate([Xi, pseudo_2d(X[n_real:])]) if len(X) > n_real else Xi
            if a.input == "motionbert":   # Z9: 고정 인코더 특징 (N, 1, 1024). --model mlp 와 같이 씀
                from z9_motionbert import cached_features
                X = cached_features(I, f"{a.dataset}_{a.synth}", a.device)
            else:
                X = I if a.input == "img" else np.concatenate([X, I], -1)
        elif a.input == "xy":
            X = np.ascontiguousarray(X.reshape(len(X), X.shape[1], 33, 3)[..., :2].reshape(len(X), X.shape[1], 66))
        elif a.input == "bone":
            X = bone_input(X)
        elif a.input == "vel":
            X = velocity_input(X)
        X = X.astype(np.float32)
    if getattr(a, "drop_z", False) and X.shape[2] == 99:
        X = np.ascontiguousarray(X.reshape(len(X), X.shape[1], 33, 3)[..., :2].reshape(len(X), X.shape[1], 66))
    if a.features != "coords":
        F = angle_features(X)
        X = F if a.features == "angles" else np.concatenate([X, F], -1)
    fold_sets = [make_folds(videos)] + [make_folds(videos, rng=np.random.default_rng(1000 + r))
                                        for r in range(1, a.fold_repeats)]
    fold = fold_sets[0]
    excluded = {r["video_id"] for r in csv.DictReader(open(FINAL_ROOT / "sources.csv", encoding="utf-8"))
                if r.get("use", "yes") == "no"} if a.eval_used_only else set()
    evalable = {v["id"] for v in videos if v["name"].rsplit("_", 1)[0] not in excluded}
    if a.eval_same_as:
        prev = json.load(open(Path(a.results_dir) / "cv" / f"{a.eval_same_as}.json", encoding="utf-8"))
        prev_eval = set(prev["folds"])
        if prev["args"].get("eval_used_only"):
            prev_eval = {n for n in prev_eval if n.rsplit("_", 1)[0] not in excluded}
        evalable = {v["id"] for v in videos if v["name"] in prev_eval and v["id"] in evalable}
    ev = np.array([int(v) in evalable for v in g]) & ~aug

    n_cls = len(names)
    device = torch.device(a.device)

    runs, P_all = [], []
    for rep_i, fold in enumerate(fold_sets):
      fvec = np.array([fold.get(int(v), -1) for v in g])
      if a.random_split:   # ZR: 같은 영상의 이웃 윈도우가 학습과 평가로 갈라짐 (합성은 항상 학습)
          rr = np.random.default_rng(2000 + rep_i).integers(0, 5, len(X))
          fvec = np.where(g >= 0, rr, -1)
      for seed in a.seeds:
        P = np.zeros((len(X), n_cls), np.float32)
        for f in sorted(set(fold.values())):
            tr, te = fvec != f, fvec == f
            if a.train_videos:
                rng = np.random.default_rng(seed * 100 + f)
                keep_v = []
                for c in range(n_cls):
                    vids = np.unique(g[tr & (y == c)])
                    keep_v += list(rng.choice(vids, min(a.train_videos, len(vids)), replace=False))
                tr = tr & np.isin(g, keep_v)
            if a.kick_filter is not None:
                tr = tr & (kick > a.kick_filter)
            ytr = y[tr].copy()
            n_out = n_cls
            if a.idle_class is not None:
                ytr[kick[tr] <= a.idle_class] = n_cls
                n_out = n_cls + 1
            Q = train_eval(X[tr], ytr, X[te], n_out, a, seed, device)[:, :n_cls]
            P[te] = Q / Q.sum(1, keepdims=True)
        P_all.append(P.copy())
        pred = P.argmax(1)
        rec = [float((pred[ev & (y == c)] == c).mean()) for c in range(n_cls)]
        km = kick > -0.4
        krec = [float((pred[ev & km & (y == c)] == c).mean()) for c in range(n_cls)]
        vt, vp, vpk = [], [], []
        for vid in np.unique(g[ev]):
            m = g == vid
            vt.append(int(y[m][0]))
            vp.append(int(P[m].mean(0).argmax()))
            mk = m & (kick > -0.4)
            vpk.append(int(P[mk].mean(0).argmax()) if mk.any() else vp[-1])
        runs.append(dict(seed=seed, fold_rep=rep_i, bal_acc=float(np.mean(rec)), kbal_acc=float(np.mean(krec)),
                         idle_acc=float((pred[ev & ~km] == y[ev & ~km]).mean()),
                         **{f"krecall_{names[c]}": krec[c] for c in range(n_cls)}, window_acc=float((pred[ev] == y[ev]).mean()),
                         video_acc=float(np.mean(np.array(vt) == np.array(vp))),
                         video_acc_kick=float(np.mean(np.array(vt) == np.array(vpk))),
                         **{f"recall_{names[c]}": rec[c] for c in range(n_cls)},
                         wrong_videos=[videos_by_id(videos, int(v))["name"] for v, t, p in zip(np.unique(g[ev]), vt, vp) if t != p]))
        print(f"[{a.tag}] folds {rep_i} seed {seed}: bal_acc {runs[-1]['bal_acc']:.3f} | kick {runs[-1]['kbal_acc']:.3f} | video {runs[-1]['video_acc']:.3f} | "
              + " ".join(f"{n[:5]} {r:.2f}" for n, r in zip(names, rec)))

    keys = (["bal_acc", "kbal_acc", "idle_acc", "video_acc", "video_acc_kick"] + [f"recall_{n}" for n in names]
            + [f"krecall_{n}" for n in names])
    summ = {k: (float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))) for k in keys}
    out = Path(a.results_dir) / "cv"
    out.mkdir(parents=True, exist_ok=True)
    if a.save_preds:
        np.savez_compressed(out / f"{a.tag}_preds.npz", P=np.mean(P_all, 0), y=y, g=g, kick=kick, ev=ev, names=np.array(names))
    if a.save_run_preds:
        np.savez_compressed(out / f"{a.tag}_runs.npz", P=np.array(P_all, np.float16), y=y, g=g, kick=kick, ev=ev,
                            names=np.array(names), keys=np.array([(r["fold_rep"], r["seed"]) for r in runs]))
    env = dict(torch=torch.__version__, device=str(device), seconds=round(time.time() - t_start, 1),
               gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
               cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
    json.dump(dict(tag=a.tag, desc=a.desc, args=vars(a), folds={v["name"]: fold_sets[0][v["id"]] for v in videos},
                   runs=runs, summary=summ, env=env), open(out / f"{a.tag}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    # 같은 폴더에 s20의 *_compare.json처럼 summary가 없는 파일도 있어서 건너뛴다. 윈도우(cp949)에서도 읽히게 utf-8로 연다
    rows = [r for r in (json.load(open(p, encoding="utf-8")) for p in sorted(out.glob("*.json"))) if "summary" in r]
    md = ["| 실험 | 바꾼 것 | balanced acc | 발차기 윈도우 bal acc | 영상 정확도 | " + " | ".join(f"재현율 {n}" for n in names) + " |",
          "|---" * (5 + n_cls) + "|"]
    for r in rows:
        s = r["summary"]
        kb = f"{s['kbal_acc'][0]:.3f} ± {s['kbal_acc'][1]:.3f}" if "kbal_acc" in s else "-"
        md.append(f"| {r['tag']} | {r['desc']} | {s['bal_acc'][0]:.3f} ± {s['bal_acc'][1]:.3f} | {kb} | "
                  f"{s['video_acc'][0]:.3f} ± {s['video_acc'][1]:.3f} | "
                  + " | ".join(f"{s['recall_' + n][0]:.2f}" for n in names) + " |")
    md.append("\n채널 단위 5겹 교차검증, 시드 42·43·44 평균 ± 표준편차. 우연 수준 balanced acc = 0.33. "
              "발차기 윈도우 = 발목이 엉덩이 아래 0.4m보다 높이 올라간 윈도우만 평가 (재현율 열은 전체 윈도우 기준)")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"→ {a.tag}: bal_acc {summ['bal_acc'][0]:.3f} ± {summ['bal_acc'][1]:.3f}, kick {summ['kbal_acc'][0]:.3f} ± {summ['kbal_acc'][1]:.3f}, video {summ['video_acc'][0]:.3f}")


def videos_by_id(videos, vid):
    return next(v for v in videos if v["id"] == vid)


if __name__ == "__main__":
    main()
