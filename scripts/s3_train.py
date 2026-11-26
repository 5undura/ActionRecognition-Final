"""
[3단계] 학습 + 테스트 평가 (실험 A: --model mlp, 실험 B: --model lstm)

제공 코드 p3_train_mlp.py 와 같은 점 (공정한 비교를 위해 그대로 유지)
  - Adam, lr=0.001, batch 16, epoch 30, CrossEntropyLoss, seed 42
  - val 정확도가 가장 높은 epoch의 모델을 저장
달라진 점
  - 버그 수정: 클래스 수를 labels.json에서 읽음 (제공 코드는 2로 고정 → 3클래스면 에러)
  - Apple GPU(mps) 사용
  - --model 로 MLP / LSTM 선택 (모델 외 모든 설정이 같음)
  - --train-videos N : 동작마다 train 영상을 N개만 사용 (가설 2: 10/5/3개)
      영상 순서를 seed로 한 번 섞고 앞에서 N개를 쓰므로 3개 ⊂ 5개 ⊂ 10개 (같은 영상이 포함됨)
      val/test는 항상 똑같이 유지
  - 학습이 끝나면 best 모델로 test 영상을 평가 (학습·모델 선택에는 test를 전혀 쓰지 않음)
      · 윈도우 단위 정확도: 30프레임 조각 하나하나를 맞혔나
      · 영상 단위 정확도: 영상 하나의 모든 윈도우 확률을 평균 → 가장 높은 동작 (p4_predict.py 방식)
  - results/<tag>/ 에 설정, epoch별 기록, 학습 곡선, 혼동 행렬, 영상별 예측 결과 자동 저장

사용 예:
  python s3_train.py --model mlp
  python s3_train.py --model lstm
  python s3_train.py --model lstm --train-videos 3
"""
import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from common import normalize_windows, CHECKPOINT_DIR, DATA_DIR, RESULTS_DIR
from models import build_model


MIN_MOTION = 0.0
# MediaPipe 왼쪽 ↔ 오른쪽 관절 쌍 (좌우 반전 증강용)
LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20),
            (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]


def mirror(X):
    """좌우 반전: x좌표 부호를 바꾸고 왼쪽·오른쪽 관절 번호를 맞바꿈.
    오른발 돌려차기 ↔ 왼발 돌려차기가 되므로 라벨은 그대로. 태권도는 양발로 다 차니까 자연스러운 증강."""
    M = X.reshape(len(X), X.shape[1], 33, 3).copy()
    M[..., 0] *= -1
    idx = np.arange(33)
    for a, b in LR_PAIRS:
        idx[a], idx[b] = b, a
    return M[:, :, idx].reshape(X.shape)


def load_split(ds_dir, split):
    X = np.load(ds_dir / f"X_{split}.npy")
    y = np.load(ds_dir / f"y_{split}.npy")
    g = np.load(ds_dir / f"g_{split}.npy")
    mp_ = ds_dir / f"m_{split}.npy"
    if MIN_MOTION > 0 and mp_.exists():                 # 거의 안 움직이는 윈도우 제외 (라벨 잡음 줄이기)
        keep = np.load(mp_) >= MIN_MOTION
        X, y, g = X[keep], y[keep], g[keep]
    return X, y, g


def subset_train_videos(y, g, n_per_class, seed):
    """동작마다 train 영상 n개만 남기는 마스크. 섞는 순서가 seed로 고정이라 n이 작을수록 부분집합."""
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y):
        vids = np.unique(g[y == c])
        vids = vids[rng.permutation(len(vids))]
        if n_per_class > len(vids):
            print(f"  ⚠ 동작 {c}: train 영상이 {len(vids)}개뿐이라 {n_per_class}개 대신 전부 사용")
        keep.extend(vids[:n_per_class].tolist())
    return np.isin(g, keep), sorted(keep)


@torch.no_grad()
def predict_probs(model, X, device, batch=256):
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch]).to(device)
        out.append(torch.softmax(model(xb), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0))


def confusion(y_true, y_pred, n):
    m = np.zeros((n, n), np.int64)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m


def plot_confusion(m, names, title, path):
    fig, ax = plt.subplots(figsize=(1.2 * len(names) + 2.5, 1.2 * len(names) + 2))
    ax.imshow(m, cmap="Blues")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, m[i, j], ha="center", va="center",
                    color="white" if m[i, j] > m.max() / 2 else "black")
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("predicted"); ax.set_ylabel("actual"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mlp", "lstm"], required=True)
    ap.add_argument("--train-videos", type=int, default=None, help="동작마다 사용할 train 영상 수 (기본: 전부)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--dataset", default="dataset", help="data/<이름> 폴더 (s2 --source 에 따라 dataset / dataset_provided / dataset_ours)")
    ap.add_argument("--normalize", action="store_true", help="E5: 윈도우마다 몸 방향·크기 정규화 (common.normalize_windows)")
    ap.add_argument("--class-weight", action="store_true", help="E5: 클래스별 윈도우 수에 반비례하는 손실 가중치")
    ap.add_argument("--mirror", action="store_true", help="실험 4: 좌우 반전으로 train 데이터 2배")
    ap.add_argument("--dropout", type=float, default=0.0, help="실험 4: 드롭아웃 비율")
    ap.add_argument("--weight-decay", type=float, default=0.0, help="실험 4: 가중치 감쇠 (Adam의 L2)")
    ap.add_argument("--patience", type=int, default=0, help="실험 4: val 정확도가 이 epoch 수만큼 안 오르면 멈춤 (0 = 끔)")
    ap.add_argument("--min-motion", type=float, default=0.0,
                    help="움직임 점수(발목·손목 m/프레임)가 이보다 작은 윈도우는 학습·평가에서 제외 (0 = 끔)")
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    ap.add_argument("--checkpoint-dir", default=str(CHECKPOINT_DIR))
    args = ap.parse_args()
    global MIN_MOTION
    MIN_MOTION = args.min_motion

    tag = args.tag or f"{args.model}_v{args.train_videos or 'all'}_s{args.seed}" + (f"_mm{args.min_motion:g}" if args.min_motion else "")
    ds_dir = Path(args.data_dir) / args.dataset
    out_dir = Path(args.results_dir) / tag
    ckpt_dir = Path(args.checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")

    labels = json.load(open(ds_dir / "labels.json", encoding="utf-8"))
    videos = json.load(open(ds_dir / "videos.json", encoding="utf-8"))
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    n_cls = len(names)

    X_tr, y_tr, g_tr = load_split(ds_dir, "train")
    X_va, y_va, g_va = load_split(ds_dir, "val")
    X_te, y_te, g_te = load_split(ds_dir, "test")
    used_train_videos = sorted(np.unique(g_tr).tolist())
    if args.train_videos:
        mask, used_train_videos = subset_train_videos(y_tr, g_tr, args.train_videos, args.seed)
        X_tr, y_tr, g_tr = X_tr[mask], y_tr[mask], g_tr[mask]
    if args.normalize:
        X_tr, X_va, X_te = normalize_windows(X_tr), normalize_windows(X_va), normalize_windows(X_te)
    if args.mirror:
        X_tr = np.concatenate([X_tr, mirror(X_tr)])
        y_tr, g_tr = np.concatenate([y_tr, y_tr]), np.concatenate([g_tr, g_tr])
    print(f"[{tag}] device={device} | classes={names}")
    print(f"train {len(X_tr)} windows ({len(used_train_videos)} videos) | val {len(X_va)} | test {len(X_te)}")

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
                              batch_size=args.batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(args.seed))
    model = build_model(args.model, n_cls, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if args.class_weight:
        # 많은 클래스는 덜, 적은 클래스는 더 중요하게: 가중치 = 전체 / (클래스 수 × 그 클래스 윈도우 수)
        cnt = np.bincount(y_tr, minlength=n_cls).astype(np.float64)
        w = torch.tensor(cnt.sum() / (n_cls * np.maximum(cnt, 1)), dtype=torch.float32, device=device)
        print(f"class weights: {dict(zip(names, np.round(w.cpu().numpy(), 2)))}")
        criterion = nn.CrossEntropyLoss(weight=w)
    else:
        criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    hist, best_acc, best_epoch = [], -1.0, -1
    ckpt_path = ckpt_dir / f"{tag}.pth"
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, correct, n = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tot += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            n += len(yb)
        p_va = predict_probs(model, X_va, device)
        val_loss = float(-np.log(np.clip(p_va[np.arange(len(y_va)), y_va], 1e-8, None)).mean())
        val_acc = float((p_va.argmax(1) == y_va).mean())
        hist.append(dict(epoch=epoch, train_loss=tot / n, train_acc=correct / n, val_loss=val_loss, val_acc=val_acc))
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            torch.save({"model": args.model, "num_classes": n_cls, "labels": labels,
                        "state_dict": model.state_dict()}, ckpt_path)
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {tot/n:.4f} acc {correct/n:.3f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.3f}")
        if args.patience and epoch - best_epoch >= args.patience:
            print(f"early stopping: {args.patience} epoch 동안 val 정확도가 안 오름")
            break
    train_time = time.time() - t0

    # ---- best 모델로 평가
    model.load_state_dict(torch.load(ckpt_path, map_location=device)["state_dict"])
    metrics = dict(tag=tag, model=args.model, params=n_params, best_epoch=best_epoch,
                   best_val_window_acc=best_acc, train_windows=int(len(X_tr)),
                   train_videos_per_class=args.train_videos, train_time_s=round(train_time, 1))
    for split, X, y, g in (("val", X_va, y_va, g_va), ("test", X_te, y_te, g_te)):
        if len(X) == 0:
            continue
        p = predict_probs(model, X, device)
        win_pred = p.argmax(1)
        metrics[f"{split}_window_acc"] = float((win_pred == y).mean())
        plot_confusion(confusion(y, win_pred, n_cls), names, f"{tag} {split} (windows)",
                       out_dir / f"confusion_{split}_windows.png")
        rows, vt, vp = [], [], []
        for vid in np.unique(g):
            m = g == vid
            avg = p[m].mean(0)
            info = videos[int(vid)]
            rows.append(dict(video=info["name"], actual=info["action"], predicted=names[int(avg.argmax())],
                             correct=names[int(avg.argmax())] == info["action"], windows=int(m.sum()),
                             window_acc=round(float((win_pred[m] == y[m]).mean()), 3),
                             **{f"p_{c}": round(float(avg[i]), 4) for i, c in enumerate(names)}))
            vt.append(int(y[m][0])); vp.append(int(avg.argmax()))
        metrics[f"{split}_video_acc"] = float(np.mean(np.array(vt) == np.array(vp)))
        metrics[f"{split}_videos"] = len(vt)
        plot_confusion(confusion(vt, vp, n_cls), names, f"{tag} {split} (videos)",
                       out_dir / f"confusion_{split}_videos.png")
        with open(out_dir / f"{split}_videos.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)

    with open(out_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0]))
        w.writeheader(); w.writerows(hist)
    cfg = dict(vars(args), tag=tag, device=str(device), classes=names,
               used_train_video_ids=used_train_videos,
               used_train_videos=[videos[i]["name"] for i in used_train_videos])
    json.dump(cfg, open(out_dir / "config.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    json.dump(metrics, open(out_dir / "metrics.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [h["train_loss"] for h in hist], label="train"); ax[0].plot(ep, [h["val_loss"] for h in hist], label="val")
    ax[0].set_title("loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, [h["train_acc"] for h in hist], label="train"); ax[1].plot(ep, [h["val_acc"] for h in hist], label="val")
    ax[1].axvline(best_epoch, ls="--", c="gray", lw=1); ax[1].set_title("accuracy (windows)"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.suptitle(tag); fig.tight_layout(); fig.savefig(out_dir / "curves.png", dpi=120); plt.close(fig)

    print(f"\n[{tag}] best epoch {best_epoch} | val window acc {best_acc:.3f}", end="")
    if "test_window_acc" in metrics:
        print(f" | TEST window acc {metrics['test_window_acc']:.3f}, "
              f"video acc {metrics['test_video_acc']:.3f} ({metrics['test_videos']} videos)")
    else:
        print(" | test 영상 없음")
    print(f"결과: {out_dir}")


if __name__ == "__main__":
    main()
