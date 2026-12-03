"""
[23단계] 동작 프라이어로 추적 실패 구간 채우기 (실험 F)

왜: 빠른 회전에서 MediaPipe가 다리를 놓치면 지금은 앞뒤 프레임을 직선으로 잇는다.
    사람 동작을 미리 배운 작은 모델이 가려진 관절을 채우면 직선보다 정답에 가까운지 AIST++ 정답으로 잰다.
    채운 값은 '측정'이 아니라 '생성'이므로 measured 표시(프레임 × 관절)를 같이 저장하고, 오차도 따로 적는다.
    생성한 프레임은 분류기 학습에 쓰지 않는다.

모델 (PriorNet): 시간축 합성곱 6층(은닉 256, 커널 5, 팽창 1·2·4·8·1·1). 분류기 1D-CNN과 같은 종류의 층이다.
  v1 (계획한 모델): 아래처럼 가린 관절을 0으로 넣고 좌표를 바로 맞힌다. 검증에서 직선 보간보다 나빴다.
  v2 (검증 결과를 보고 추가): 가린 관절을 직선 보간 값으로 넣고, 직선 보간에서 고칠 양만 내놓는다. 나머지는 v1과 같다.
  입력  (창 60프레임 = 2초) 엉덩이 중심 COCO 17관절 좌표 51채널 + 관절별 '측정됨' 표시 17채널. 가린 관절의 좌표는 0
  출력  17관절 좌표 51채널 (모든 프레임)
  손실  L1, 가린 관절은 가중치 3

학습 데이터: AIST++ 정답 3D (data/gt_aist/keypoints3d, 60fps → 30fps). 평가 30시퀀스에 나오는 춤꾼의 시퀀스는 전부 빼서
  평가와 사람이 겹치지 않게 한다. 남은 춤꾼 중 2명은 검증용 (언제 멈출지만 정함).
  정답은 세계 좌표라서 평가 때의 좌표(카메라 방향, y 위, 엉덩이 중심, 왼손 좌표계)처럼 보이게 바꾼다:
    수직축으로 무작위 회전 → z 부호 뒤집기 → 크기 0.9~1.15배 → 엉덩이 중심.
  보이는 관절에는 MediaPipe를 흉내 낸 느린 잡음(1.5cm, 깊이 3배. k2와 같은 방식)을 더하고, 다리·팔을 6~30프레임 가린다.

평가 (실험 C의 30시퀀스, MediaPipe 원본 좌표, 정답은 카메라 좌표)
  (i)  일부러 만든 구멍: 무릎·발목 4관절을 6~30프레임 가림 (시드 0, 프레임의 약 20%). 직선 보간 / 직선 + Butterworth 6Hz / 프라이어
  (ii) 실제 실패 프레임: 한쪽 다리의 화면 속 길이가 시퀀스 중앙값의 30% 아래이거나 무릎·발목 신뢰도가 0.5 아래.
       그 다리의 무릎·발목을 '없음'으로 보고 채움. MediaPipe 값 그대로 / 직선 보간 / 프라이어

출력: checkpoints/prior_fill_v1.pth, prior_fill_v2.pth, results/capture/prior_fill.json, prior_fill.md, results/figures/prior_fill.png,
      data/aist_keypoints_filled/fps30/<시퀀스>.npz (coords (T,17,3), measured (T,17), frames)
사용: python s23_prior_fill.py            # v1, v2 학습 + 평가 (CPU 약 20분)
      python s23_prior_fill.py --eval-only
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import motion_post as pp  # noqa: E402
import s17_gt_eval as ev  # noqa: E402
from common import CHECKPOINT_DIR, DATA_DIR, RESULTS_DIR  # noqa: E402
from s16_gt_fetch_aist import NumpyOnly  # noqa: E402

WIN, HIDDEN, EPOCHS, PATIENCE = 60, 256, 30, 5
LEGS = {"L": (ev.L_HIP, ev.L_KN, ev.L_AN), "R": (ev.R_HIP, ev.R_KN, ev.R_AN)}
LEG_JOINTS = [ev.L_KN, ev.R_KN, ev.L_AN, ev.R_AN]
GROUPS = [[ev.L_KN, ev.L_AN], [ev.R_KN, ev.R_AN], LEG_JOINTS, [ev.L_EL, ev.L_WR], [ev.R_EL, ev.R_WR]]   # 학습 때 가리는 묶음
GAP_BINS = {"0.2~0.4s": (6, 12), "0.4~0.7s": (13, 20), "0.7~1.0s": (21, 30)}


class PriorNet(nn.Module):
    """residual=False (v1): 가린 관절을 0으로 넣고 좌표를 바로 맞힘.
    residual=True (v2): 가린 관절을 직선 보간 값으로 넣고, 직선 보간에서 고칠 양만 내놓음 (마지막 층을 0으로 시작 → 처음엔 직선 보간과 같음)"""

    def __init__(self, hidden=HIDDEN, residual=False):
        super().__init__()
        self.residual = residual
        dil = [1, 2, 4, 8, 1, 1]
        chans = [68] + [hidden] * len(dil)
        self.convs = nn.ModuleList(nn.Conv1d(chans[i], chans[i + 1], 5, padding=2 * d, dilation=d) for i, d in enumerate(dil))
        self.out = nn.Conv1d(hidden, 51, 1)
        if residual:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, x, m):
        """x: (B,T,17,3) 가린 곳은 0 (v2는 직선 보간 값), m: (B,T,17) 측정됐으면 1 → (B,T,17,3)"""
        B, T = x.shape[:2]
        h = torch.cat([x.reshape(B, T, 51), m], 2).transpose(1, 2)
        for i, conv in enumerate(self.convs):
            y = torch.relu(conv(h))
            h = y if i == 0 else h + y                                 # 잔차 연결
        y = self.out(h).transpose(1, 2).reshape(B, T, 17, 3)
        return x + y if self.residual else y


# ------------------------------------------------------------------ 학습 데이터
def dancer(seq):
    return seq.split("_")[3]


def load_train_sequences(data):
    raw = data / "gt_aist"
    eval_seqs = (data / "aist_gt" / "subset.txt").read_text().split()
    eval_dancers = {dancer(s) for s in eval_seqs}
    ignore = set((raw / "ignore_list.txt").read_text().split())
    names = sorted(p.stem for p in (raw / "keypoints3d").glob("*.pkl") if p.stem not in ignore and dancer(p.stem) not in eval_dancers)
    dancers = sorted({dancer(n) for n in names})
    val_dancers = set(dancers[-2:])
    train, val = [], []
    for n in names:
        with open(raw / "keypoints3d" / f"{n}.pkl", "rb") as f:
            k = NumpyOnly(f).load()["keypoints3d_optim"][::2].astype(np.float32) / 100.0       # 30fps, m
        if len(k) < WIN or not np.isfinite(k).all():
            continue
        (val if dancer(n) in val_dancers else train).append(k)
    info = dict(eval_dancers=sorted(eval_dancers), train_dancers=sorted(set(dancers) - val_dancers), val_dancers=sorted(val_dancers),
                n_train_seq=len(train), n_val_seq=len(val), train_frames=int(sum(map(len, train))), val_frames=int(sum(map(len, val))))
    return train, val, info


def windows_of(seqs, stride=20):
    return np.stack([s[i:i + WIN] for s in seqs for i in range(0, len(s) - WIN + 1, stride)])


def to_eval_like(X, rng):
    """세계 좌표 창 (B,T,17,3) → 평가 좌표처럼: 수직축 회전, z 뒤집기(왼손 좌표계), 크기, 엉덩이 중심"""
    B = len(X)
    th = rng.uniform(0, 2 * np.pi, B)
    c, s = np.cos(th), np.sin(th)
    R = np.zeros((B, 3, 3), np.float32)
    R[:, 0, 0], R[:, 0, 2], R[:, 1, 1], R[:, 2, 0], R[:, 2, 2] = c, s, 1, -s, c
    Y = np.einsum("btjc,bdc->btjd", X, R)
    Y[..., 2] *= -1
    Y *= rng.uniform(0.9, 1.15, (B, 1, 1, 1)).astype(np.float32)
    return Y - Y[:, :, [ev.L_HIP, ev.R_HIP]].mean(2, keepdims=True)


def slow_noise(shape, rng, sigma=0.015, depth_mult=3.0, k=5):
    """관절마다 천천히 변하는 잡음 (이동 평균으로 부드럽게 만든 가우시안). 깊이(z)는 더 크게. k2_kimodo_to_mediapipe 와 같은 방식"""
    B, T = shape[:2]
    n = rng.normal(0, 1, (B, T + 2 * k, 17, 3)).astype(np.float32)
    cs = np.cumsum(np.concatenate([np.zeros((B, 1, 17, 3), np.float32), n], 1), 1)
    n = (cs[:, 2 * k + 1:] - cs[:, :-(2 * k + 1)]) / (2 * k + 1)
    n = n / (n.std() + 1e-9) * sigma
    n[..., 2] *= depth_mult
    return n


def random_mask(B, rng):
    """측정됨 표시 (B,T,17). 창마다 0~2개 묶음을 6~30프레임 가림"""
    m = np.ones((B, WIN, 17), np.float32)
    for b in range(B):
        for _ in range(rng.choice([0, 1, 1, 1, 2])):
            g = GROUPS[rng.integers(len(GROUPS))]
            n = rng.integers(6, 31)
            s = rng.integers(0, WIN - n + 1)
            m[b, s:s + n, g] = 0
    return m


def make_batch(Xw, rng, residual=False):
    clean = to_eval_like(Xw, rng)
    m = random_mask(len(Xw), rng)
    x = (clean + slow_noise(clean.shape, rng)) * m[..., None]
    if residual:                                                       # v2: 가린 곳을 직선 보간으로 채워서 넣음
        mb = m.astype(bool)
        x = np.stack([linear_fill(x[b], mb[b]) if not mb[b].all() else x[b] for b in range(len(x))]).astype(np.float32)
    return torch.from_numpy(x), torch.from_numpy(m), torch.from_numpy(clean)


def loss_fn(pred, clean, m):
    w = 1 + 2 * (1 - m)                                               # 가린 관절은 가중치 3
    return ((pred - clean).abs().sum(-1) * w).mean()


def train(data, ckpt, residual=False):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    tr, va, info = load_train_sequences(data)
    Xtr, Xva = windows_of(tr), windows_of(va)
    vx, vm, vc = make_batch(Xva, np.random.default_rng(1), residual)  # 검증 묶음은 고정 (v1, v2가 같은 구멍)
    net = PriorNet(residual=residual)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    best, bad, hist, t0 = 1e9, 0, [], time.time()
    print(f"학습 창 {len(Xtr)}개 ({info['n_train_seq']}시퀀스, 춤꾼 {len(info['train_dancers'])}명), 검증 창 {len(Xva)}개 ({info['val_dancers']})")
    for ep in range(EPOCHS):
        net.train()
        order, tot = rng.permutation(len(Xtr)), 0.0
        for i in range(0, len(order), 64):
            x, m, c = make_batch(Xtr[order[i:i + 64]], rng, residual)
            loss = loss_fn(net(x, m), c, m)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(x)
        net.eval()
        with torch.no_grad():
            pv = torch.cat([net(vx[i:i + 256], vm[i:i + 256]) for i in range(0, len(vx), 256)])
            vl = loss_fn(pv, vc, vm).item()
            miss = (1 - vm).bool()
            v_mm = ((pv - vc).norm(dim=-1)[miss]).mean().item() * 1000   # 가린 관절의 평균 오차
        hist.append(dict(epoch=ep + 1, train_loss=tot / len(order), val_loss=vl, val_masked_mm=v_mm))
        print(f"epoch {ep + 1:2d}: train {tot / len(order):.4f}  val {vl:.4f}  가린 관절 {v_mm:.1f}mm  ({time.time() - t0:.0f}s)")
        if vl < best - 1e-5:
            best, bad = vl, 0
            ckpt.parent.mkdir(exist_ok=True)
            torch.save(net.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    info.update(history=hist, best_val_loss=best, train_windows=int(len(Xtr)), val_windows=int(len(Xva)), seconds=time.time() - t0,
                params=int(sum(p.numel() for p in net.parameters())))
    return info


# ------------------------------------------------------------------ 채우기
@torch.no_grad()
def prior_fill(net, X, measured, stride=15):
    """X: (T,17,3) 엉덩이 중심, measured: (T,17) bool → 가린 곳만 모델 출력으로 채운 (T,17,3).
    60프레임 창을 15프레임씩 밀며 돌리고 겹치는 곳은 평균. 측정된 값은 그대로 둔다."""
    T = len(X)
    pad = max(0, WIN - T)
    Xp = np.concatenate([X, np.repeat(X[-1:], pad, 0)]) if pad else X
    Mp = np.concatenate([measured, np.repeat(measured[-1:], pad, 0)]) if pad else measured
    starts = sorted(set(list(range(0, len(Xp) - WIN + 1, stride)) + [len(Xp) - WIN]))
    Xin = linear_fill(Xp, Mp) if net.residual else Xp * Mp[:, :, None]   # v2는 시퀀스 전체에서 직선 보간한 값을 넣음
    xb = torch.from_numpy(np.stack([Xin[s:s + WIN] for s in starts]).astype(np.float32))
    mb = torch.from_numpy(np.stack([Mp[s:s + WIN] for s in starts]).astype(np.float32))
    out = net(xb, mb).numpy()
    acc, cnt = np.zeros_like(Xp, dtype=np.float64), np.zeros(len(Xp))
    for s, o in zip(starts, out):
        acc[s:s + WIN] += o
        cnt[s:s + WIN] += 1
    pred = (acc / cnt[:, None, None])[:T]
    return np.where(measured[..., None], X, pred)


def linear_fill(X, measured):
    """가린 관절을 앞뒤의 측정된 프레임 사이 직선으로 (끝에서는 가장 가까운 값)"""
    out = X.copy()
    t = np.arange(len(X))
    for j in range(17):
        ok = measured[:, j]
        if ok.all() or not ok.any():
            continue
        for c in range(3):
            out[~ok, j, c] = np.interp(t[~ok], t[ok], X[ok, j, c])
    return out


def synthetic_gaps(T, det, rng, target=0.20):
    """겹치지 않는 6~30프레임 구멍들 [(시작, 길이), ...]. 양 끝 10프레임과 구멍 사이 15프레임은 남김. 검출 안 된 프레임은 피함"""
    free = det.copy()
    free[:10] = free[-10:] = False
    gaps, covered = [], 0
    for _ in range(200):
        if covered >= target * T:
            break
        n = int(rng.integers(6, 31))
        s = int(rng.integers(10, max(11, T - n - 10)))
        if s + n + 15 <= T and free[max(0, s - 15):s + n + 15].all():
            gaps.append((s, n))
            free[max(0, s - 15):s + n + 15] = False
            covered += n
    return sorted(gaps)


def real_failures(d, t, det):
    """실제 실패: (T,17) bool. 다리마다 화면 속 길이가 중앙값의 30% 아래(collapse)이거나 무릎·발목 신뢰도 0.5 아래(lowvis)인 프레임의 무릎·발목"""
    img = d["image"][t][:, :, :2].astype(np.float64)
    vis = d["image"][t][:, :, 3].astype(np.float64)
    collapse, lowvis = np.zeros((len(t), 17), bool), np.zeros((len(t), 17), bool)
    for hip, kn, an in LEGS.values():
        h, k, a = (ev.COCO2MP[x] for x in (hip, kn, an))
        L = np.linalg.norm(img[:, h] - img[:, k], axis=1) + np.linalg.norm(img[:, k] - img[:, a], axis=1)
        c = det & (L < 0.3 * np.nanmedian(L[det]))
        v = det & ((vis[:, k] < 0.5) | (vis[:, a] < 0.5))
        collapse[:, [kn, an]] |= c[:, None]
        lowvis[:, [kn, an]] |= v[:, None]
    return collapse, lowvis


def err_mm(P, G, m):
    """표시된 관절·프레임의 평균 위치 오차 [mm]"""
    return float(np.linalg.norm(P - G, axis=2)[m].mean() * 1000) if m.any() else None


def evaluate(nets, data, save_dir):
    """nets: {"prior_v1": 계획한 모델, "prior": 직선 보간을 고치는 모델(v2)}"""
    kp_dir, gt_dir = data / "aist_keypoints" / "fps30", data / "aist_gt"
    flip = np.array([1.0, -1.0, 1.0])
    per_seq = {}
    save_dir.mkdir(parents=True, exist_ok=True)
    for si, seq in enumerate((gt_dir / "subset.txt").read_text().split()):
        d = ev.load_sequence(seq, kp_dir, gt_dir)
        frames, fps = d["frames"], d["fps"]
        t = np.arange(frames.min(), frames.max() + 1)
        gi = np.round(d["src_frames"][t] * 60.0 / d["src_fps"]).astype(int)
        keep = gi < len(d["gt"])
        t, gi = t[keep], gi[keep]
        det = np.isin(t, frames)
        _, raw, _, _ = pp.fill_gaps(frames, d["world"], d["image"])
        X = ev.centered(raw[keep][:, ev.COCO2MP])                       # MediaPipe 원본 (검출 안 된 프레임은 s17처럼 직선 보간된 값)
        G = ev.centered((d["gt"][gi] @ d["R"].T + d["t"]) * flip / 100.0)
        T = len(X)
        r = dict(seq=seq, frames=T)

        # (i) 일부러 만든 구멍
        gaps = synthetic_gaps(T, det, np.random.default_rng(si))
        meas = np.ones((T, 17), bool)
        glen = np.zeros(T, int)
        for s, n in gaps:
            meas[s:s + n, LEG_JOINTS] = False
            glen[s:s + n] = n
        miss = ~meas
        lin = linear_fill(X, meas)
        fills = {"mediapipe": X, "linear": lin, "linear_butter": pp.smooth(lin, fps), **{k: prior_fill(n, X, meas) for k, n in nets.items()}}
        r["synthetic"] = dict(n_gaps=len(gaps), n_entries=int(miss.sum()), frac_frames=float(miss.any(1).mean()),
                              **{k: err_mm(v, G, miss) for k, v in fills.items()})
        for name, (lo, hi) in GAP_BINS.items():
            mb = miss & ((glen >= lo) & (glen <= hi))[:, None]
            r["synthetic"][name] = dict(n=int(mb.sum()), **{k: err_mm(v, G, mb) for k, v in fills.items()})
        # (ii) 실제 실패 프레임
        collapse, lowvis = real_failures(d, np.arange(frames.min(), frames.max() + 1)[keep], det)
        fail = collapse | lowvis
        meas2 = ~fail
        fills2 = {"mediapipe": X, "linear": linear_fill(X, meas2), **{k: prior_fill(n, X, meas2) for k, n in nets.items()}}
        r["real"] = {name: dict(n=int(m.sum()), **{k: err_mm(v, G, m) for k, v in fills2.items()})
                     for name, m in (("any", fail), ("collapse", collapse), ("lowvis_only", lowvis & ~collapse))}
        r["real"]["frac_frames"] = float(fail.any(1).mean())
        # 실패 구간 길이별 (연속으로 실패한 프레임 수가 30 이하 / 초과)
        run_len = np.zeros((T, 17), int)
        for j in LEG_JOINTS:
            for s, e in pp.runs_of(fail[:, j]):
                run_len[s:e + 1, j] = e - s + 1
        for name, m in (("run<=30", fail & (run_len <= 30)), ("run>30", fail & (run_len > 30))):
            r["real"][name] = dict(n=int(m.sum()), **{k: err_mm(v, G, m) for k, v in fills2.items()})
        np.savez_compressed(save_dir / f"{seq}.npz", coords=fills2["prior"].astype(np.float32), measured=meas2, frames=t, fps=fps,
                            note="measured=False 인 값은 모델이 생성한 값 (측정 아님)")
        per_seq[seq] = r
        sy = r["synthetic"]
        print(f"[ok] {seq}: 구멍 {sy['n_gaps']}개 직선 {sy['linear']:.0f} v1 {sy['prior_v1']:.0f} v2 {sy['prior']:.0f} mm | 실제 실패 {r['real']['any']['n']}개")
    return per_seq


def summarize(per_seq):
    seqs = list(per_seq)

    def block(get, methods, base):
        vals = {m: {s: get(per_seq[s]).get(m) for s in seqs} for m in methods}
        n = int(sum(get(per_seq[s]).get("n", get(per_seq[s]).get("n_entries", 0)) for s in seqs))
        means = {m: (float(np.mean([v for v in vals[m].values() if v is not None])) if any(v is not None for v in vals[m].values()) else None)
                 for m in methods}
        # 관절·프레임 수로 가중한 전체 평균 (시퀀스마다 개수가 크게 달라서 같이 적음)
        wts = {s: get(per_seq[s]).get("n", get(per_seq[s]).get("n_entries", 0)) for s in seqs}
        pooled = {m: (float(sum(vals[m][s] * wts[s] for s in seqs if vals[m][s] is not None) / max(1, sum(wts[s] for s in seqs if vals[m][s] is not None))))
                  for m in methods}
        return dict(n_entries=n, n_seq=int(sum(v is not None for v in vals[methods[0]].values())), means=means, pooled=pooled,
                    prior_minus={b: ev.paired(vals[b], vals["prior"]) for b in base},
                    prior_v1_minus={b: ev.paired(vals[b], vals["prior_v1"]) for b in base})

    S = ["mediapipe", "linear", "linear_butter", "prior_v1", "prior"]
    R = ["mediapipe", "linear", "prior_v1", "prior"]
    out = dict(synthetic=dict(all=block(lambda r: r["synthetic"], S, ["linear", "linear_butter", "mediapipe"]),
                              **{k: block(lambda r, k=k: r["synthetic"][k], S, ["linear"]) for k in GAP_BINS}),
               real={k: block(lambda r, k=k: r["real"][k], R, ["linear", "mediapipe"]) for k in ("any", "collapse", "lowvis_only", "run<=30", "run>30")})
    out["real"]["linear_minus_mediapipe"] = ev.paired({s: per_seq[s]["real"]["any"].get("mediapipe") for s in seqs},
                                                       {s: per_seq[s]["real"]["any"].get("linear") for s in seqs})
    out["real"]["frac_frames"] = float(np.mean([per_seq[s]["real"]["frac_frames"] for s in seqs]))
    return out


def write_md(r, path):
    s, tr = r["summary"], r["train"]["v2"]
    f, fd = ev.fmt, ev.fmt_diff
    sy = s["synthetic"]
    v1 = r["train"]["v1"]
    lines = ["# 동작 프라이어로 빈 곳 채우기 (실험 F)", "",
             "`scripts/s23_prior_fill.py`가 만든 표. 오차는 가린(또는 실패한) 관절·프레임에서만 잰 평균 위치 오차 [mm], 시퀀스 평균. 차이의 [ ]는 시퀀스 단위 부트스트랩 95% 구간.",
             f"모델: 파라미터 {tr['params'] / 1e6:.2f}M, 학습 {tr['n_train_seq']}시퀀스({tr['train_windows']}창, 춤꾼 {len(tr['train_dancers'])}명), "
             f"검증 춤꾼 {', '.join(tr['val_dancers'])}. 평가 춤꾼과 겹치지 않음.",
             f"v1 = 계획한 모델(좌표를 바로 맞힘): {len(v1['history'])} epoch, CPU {v1['seconds'] / 60:.1f}분, 검증에서 가린 관절 오차 {min(h['val_masked_mm'] for h in v1['history']):.0f}mm. "
             f"v2 = 직선 보간에서 고칠 양만 맞힘(검증 결과를 보고 추가): {len(tr['history'])} epoch, CPU {tr['seconds'] / 60:.1f}분, {min(h['val_masked_mm'] for h in tr['history']):.0f}mm. "
             "표의 '프라이어'는 v2.", "",
             "## (i) 일부러 만든 구멍 (무릎·발목 4관절)", "",
             "| 구멍 길이 | 관절·프레임 수 | 안 가렸을 때 MediaPipe | 직선 보간 | 직선 + Butterworth | v1 | 프라이어(v2) | v2 − 직선 | 좋아진 시퀀스 | v1 − 직선 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, lab in [("all", "전체")] + [(k, k) for k in GAP_BINS]:
        b = sy[k]
        p = b["prior_minus"]["linear"]
        lines.append(f"| {lab} | {b['n_entries']} | {f(b['means']['mediapipe'])} | {f(b['means']['linear'])} | {f(b['means']['linear_butter'])} | {f(b['means']['prior_v1'])} | "
                     f"{f(b['means']['prior'])} | {fd(p)} | {p['n_lower']}/{p['n']} | {fd(b['prior_v1_minus']['linear'])} |")
    a = sy["all"]["prior_minus"]
    lines += ["", f"프라이어 − (직선 + Butterworth): {fd(a['linear_butter'])}. 프라이어 − 안 가린 MediaPipe: {fd(a['mediapipe'])}.", "",
              "## (ii) 실제 실패 프레임", "",
              f"실패로 본 프레임 비율(시퀀스 평균): {s['real']['frac_frames'] * 100:.1f}%", "",
              "| 조건 | 관절·프레임 수 | 시퀀스 수 | MediaPipe 그대로 | 직선 보간 | v1 | 프라이어(v2) | v2 − 직선 | v2 − MediaPipe | 직선 − MediaPipe |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, lab in (("any", "전체 (둘 중 하나)"), ("collapse", "다리 길이 30% 아래"), ("lowvis_only", "신뢰도 0.5 아래만"), ("run<=30", "연속 30프레임 이하"), ("run>30", "연속 30프레임 초과")):
        b = s["real"][k]
        vals = {m: {q: r["per_seq"][q]["real"][k].get(m) for q in r["per_seq"]} for m in ("mediapipe", "linear")}
        lines.append(f"| {lab} | {b['n_entries']} | {b['n_seq']} | {f(b['means']['mediapipe'])} | {f(b['means']['linear'])} | {f(b['means']['prior_v1'])} | {f(b['means']['prior'])} | "
                     f"{fd(b['prior_minus']['linear'])} | {fd(b['prior_minus']['mediapipe'])} | {fd(ev.paired(vals['mediapipe'], vals['linear']))} |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def kick_example(net, data, name="tornado_kick/dJcLrZRc1Bc_115-150.0"):
    """내 발차기 영상(정답 없음)에서 다리를 놓친 구간을 채운 예시. 반환: 그림에 쓸 값"""
    path = data / "raw_keypoints" / f"{name}.npz"
    if not path.exists():
        return None
    z = np.load(path, allow_pickle=True)
    frames, world = pp.provided_load(path)
    d = dict(image=z["image"])
    t = np.arange(frames.min(), frames.max() + 1)
    det = np.isin(t, frames)
    _, raw, _, _ = pp.fill_gaps(frames, world, z["image"])
    X = ev.centered(raw[:, ev.COCO2MP])
    collapse, lowvis = real_failures(d, t, det)
    fail = collapse | lowvis
    img = z["image"][t][:, :, :2].astype(np.float64)
    ratio = {}
    for side, (hip, kn, an) in LEGS.items():
        h, k, a = (ev.COCO2MP[x] for x in (hip, kn, an))
        L = np.linalg.norm(img[:, h] - img[:, k], axis=1) + np.linalg.norm(img[:, k] - img[:, a], axis=1)
        ratio[side] = L / np.nanmedian(L[det])
    return dict(name=name, fps=float(z["fps"]), t=t, X=X, fail=fail, collapse=collapse, ratio=ratio,
                linear=linear_fill(X, ~fail), prior=prior_fill(net, X, ~fail), n_fail=int(fail.sum()), n_collapse=int(collapse.sum()))


def figure(r, ex, path):
    s = r["summary"]
    fig = plt.figure(figsize=(14, 6.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.5])
    cols = {"mediapipe": "#666666", "linear": "#f47230", "linear_butter": "#f7a37a", "prior_v1": "#a9c9f3", "prior": "#257de0"}
    lab = {"mediapipe": "MediaPipe (not masked / as is)", "linear": "linear interp.", "linear_butter": "linear + Butterworth",
           "prior_v1": "prior v1 (direct)", "prior": "prior v2 (residual on linear)"}
    a = fig.add_subplot(gs[0, :2])
    keys = ["all"] + list(GAP_BINS)
    x = np.arange(len(keys))
    for i, m in enumerate(["mediapipe", "linear", "linear_butter", "prior_v1", "prior"]):
        vals = [s["synthetic"][k]["means"][m] for k in keys]
        a.bar(x + (i - 2) * 0.17, vals, 0.16, color=cols[m], label=lab[m])
        for xi, v in zip(x + (i - 2) * 0.17, vals):
            a.text(xi, v + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    a.set_xticks(x, ["all gaps"] + [f"gap {k}" for k in GAP_BINS])
    a.set_title("(i) Synthetic leg gaps on AIST++: error of filled knee/ankle joints (mm)", loc="left", fontsize=10)
    a.legend(frameon=False, ncol=5, fontsize=7.5, loc="upper left")
    a.set_ylim(0, a.get_ylim()[1] * 1.25)
    a = fig.add_subplot(gs[1, :2])
    keys = ["any", "collapse", "lowvis_only", "run<=30", "run>30"]
    x = np.arange(len(keys))
    for i, m in enumerate(["mediapipe", "linear", "prior_v1", "prior"]):
        vals = [s["real"][k]["means"][m] or 0 for k in keys]
        a.bar(x + (i - 1.5) * 0.2, vals, 0.19, color=cols[m])
        for xi, v in zip(x + (i - 1.5) * 0.2, vals):
            a.text(xi, v + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    a.set_xticks(x, [f"{n}\n(n={s['real'][k]['n_entries']})" for k, n in zip(keys, ["all failures", "2D leg < 30%", "low visibility only", "run <= 1 s", "run > 1 s"])], fontsize=8)
    a.set_title("(ii) Real MediaPipe failure frames on AIST++: error of the affected knee/ankle joints (mm)", loc="left", fontsize=10)
    a.set_ylim(0, a.get_ylim()[1] * 1.15)
    if ex is not None:
        tt = ex["t"] / ex["fps"]
        side = "L" if ex["collapse"][:, ev.L_KN].sum() >= ex["collapse"][:, ev.R_KN].sum() else "R"
        kn, an = (ev.L_KN, ev.L_AN) if side == "L" else (ev.R_KN, ev.R_AN)
        cf = np.where(ex["collapse"][:, an])[0]                         # 다리 길이가 무너진 프레임 앞뒤 2초만 확대
        zoom = (tt[cf[0]] - 2, tt[cf[-1]] + 2) if len(cf) else (tt[0], tt[-1])
        a = fig.add_subplot(gs[0, 2])
        a.plot(tt, ex["ratio"][side], color="#191919", lw=1)
        a.axhline(0.3, color="#c2c2c2", ls="--", lw=1)
        for s_, e_ in pp.runs_of(ex["fail"][:, an]):
            a.axvspan(tt[s_], tt[e_], color="#fde3d6", lw=0)
        a.set_title(f"Kick video {ex['name'].split('/')[1][:11]} (no GT): 2D {'left' if side == 'L' else 'right'} leg length / median", loc="left", fontsize=10)
        a.set_ylim(0, 2)
        a.set_xlim(*zoom)
        a = fig.add_subplot(gs[1, 2])
        for s_, e_ in pp.runs_of(ex["fail"][:, an]):
            a.axvspan(tt[s_], tt[e_], color="#fde3d6", lw=0)
        a.plot(tt, ex["X"][:, an, 1], color=cols["mediapipe"], lw=1, marker=".", ms=3, label="MediaPipe (measured)")
        a.plot(tt, np.where(ex["fail"][:, an], ex["linear"][:, an, 1], np.nan), color=cols["linear"], lw=1.6, marker="o", ms=3, label="linear (generated)")
        a.plot(tt, np.where(ex["fail"][:, an], ex["prior"][:, an, 1], np.nan), color=cols["prior"], lw=1.6, marker="o", ms=3, label="prior v2 (generated)")
        a.set_title("Ankle height rel. to hips (m); shaded = flagged", loc="left", fontsize=10)
        a.set_xlabel("time (s)")
        a.set_xlim(*zoom)
        a.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    ap.add_argument("--train", nargs="*", default=["v1", "v2"], help="새로 학습할 모델 (v1 = 계획한 모델, v2 = 직선 보간을 고치는 모델). 나머지는 저장된 것을 씀")
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()
    data, res = Path(a.data_dir), Path(a.results_dir)
    out_json = res / "capture" / "prior_fill.json"
    torch.set_num_threads(4)
    tr = json.load(open(out_json, encoding="utf-8"))["train"] if out_json.exists() else {}
    nets = {}
    for v, key in (("v1", "prior_v1"), ("v2", "prior")):
        ckpt = CHECKPOINT_DIR / f"prior_fill_{v}.pth"
        if v in a.train and not a.eval_only:
            tr[v] = train(data, ckpt, residual=v == "v2")
        nets[key] = PriorNet(residual=v == "v2")
        nets[key].load_state_dict(torch.load(ckpt, map_location="cpu"))
        nets[key].eval()
    per_seq = evaluate(nets, data, data / "aist_keypoints_filled" / "fps30")
    r = dict(train=tr, summary=summarize(per_seq), per_seq=per_seq)
    json.dump(r, open(out_json, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    write_md(r, res / "capture" / "prior_fill.md")
    ex = kick_example(nets["prior"], data)
    if ex is not None:
        r["kick_example"] = dict(name=ex["name"], frames=int(len(ex["t"])), failed_entries=ex["n_fail"], collapse_entries=ex["n_collapse"])
        json.dump(r, open(out_json, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    figure(r, ex, res / "figures" / "prior_fill.png")


if __name__ == "__main__":
    main()
