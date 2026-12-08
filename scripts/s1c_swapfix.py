"""
[1c단계] MediaPipe 좌우 뒤바뀜(left-right swap) 보정

왜: 최종 test에서 돌려차기 3개가 모두 돌개차기로 틀렸다. 원인을 재 보니 test 돌려차기의 발차기 구간에서 골반이 도는 각도가
    학습 돌려차기의 두 배가 넘었고, 한 영상(8fIb)은 1초에 298°였다. 2D 화면 좌표를 보면 빠르게 돌 때 MediaPipe가
    왼쪽·오른쪽 관절을 바꿔 잡는 순간이 있었다. 이 '가짜 회전'이 모델에게 돌개차기처럼 보였다고 본다.
    오픈소스 모션캡처 파이프라인들도 2D 추정기의 좌우 뒤바뀜을 시간적 연속성으로 고친다 (예: Pose2Sim 계열의 좌우 교정).

방법 (프레임마다, 직전 '보정된' 프레임과 비교)
  same = Σ |P_t[i] − Q_{t-1}[i]|           (그대로 둘 때 관절들이 움직인 거리)
  swap = Σ |P_t[mirror(i)] − Q_{t-1}[i]|   (왼쪽·오른쪽 번호를 바꿨을 때)
  swap < ratio × same 이면 이 프레임은 좌우를 바꾼다.
  1) 몸 전체(팔·다리·얼굴 짝 전부)를 먼저 보고, 2) 그다음 다리만 따로 본다 (MediaPipe가 다리만 바꿔 잡는 경우).
  진짜 회전은 30fps에서 한 프레임에 몸이 거울처럼 뒤집힐 수 없으므로, 순간적인 뒤바뀜만 잡힌다.
  ratio 0.5: 바꾼 쪽이 두 배 이상 가까울 때만 (옆으로 서서 좌우가 가까운 자세에서 헷갈려 바꾸지 않게).

입력/출력: data/raw_keypoints, data/test_keypoints → data/raw_keypoints_swapfix, data/test_keypoints_swapfix (같은 npz 형식)
           영상별로 바꾼 프레임 수를 results/swapfix_stats.json에 저장
사용: python s1c_swapfix.py [--ratio 0.5]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import DATA_DIR, RESULTS_DIR

BODY_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
              (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
LEG_PAIRS = [(23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]   # 하체: 엉덩이·무릎·발목·뒤꿈치·발끝
LEG_IDX = [23, 24, 25, 26, 27, 28, 29, 30, 31, 32]


def mirror_index(pairs):
    idx = np.arange(33)
    for a, b in pairs:
        idx[a], idx[b] = b, a
    return idx


BODY = mirror_index(BODY_PAIRS)
LEGS = mirror_index(LEG_PAIRS)


def fix_swaps(M, ratio=0.5):
    """M: (T, 33, 3) 연속된 검출 프레임 → 보정된 좌표, 몸 전체 뒤집힘 사건 수, 다리 뒤집힘 사건 수

    원본의 이웃한 두 프레임만 비교해서 '뒤집힘 사건'을 찾는다 (보정된 프레임과 비교하지 않음 → 잘못된 교정이 연쇄로 번지지 않음).
    사건이 날 때마다 상태를 켜고 끈다: MediaPipe가 좌우를 바꿔 잡으면 다시 바꿔 잡을 때까지 그 상태가 이어지기 때문.
    처음 버전은 보정된 직전 프레임과 비교했더니, 다리만 바꾼 프레임 다음에 팔까지 바뀌는 연쇄가 생겨
    한 영상(YANw)에서 778프레임이 잘못 뒤집혔다."""
    Q = M.copy()
    n_body = n_legs = 0
    body_state = legs_state = False
    for t in range(1, len(M)):
        prev, cur = M[t - 1], M[t]
        same = np.linalg.norm(cur - prev, axis=1).sum()
        body_flip = np.linalg.norm(cur[BODY] - prev, axis=1).sum() < ratio * same
        legs_flip = False
        if not body_flip:
            same_l = np.linalg.norm(cur[LEG_IDX] - prev[LEG_IDX], axis=1).sum()
            legs_flip = np.linalg.norm(cur[LEGS][LEG_IDX] - prev[LEG_IDX], axis=1).sum() < ratio * same_l
        body_state ^= bool(body_flip)
        legs_state ^= bool(legs_flip)
        n_body += int(body_flip)
        n_legs += int(legs_flip)
        q = cur[BODY] if body_state else cur
        Q[t] = q[LEGS] if legs_state else q
    return Q, n_body, n_legs


def process(src, dst, ratio):
    z = np.load(src, allow_pickle=True)
    data = np.asarray(z["data"], np.float64)
    out = dict(z)
    if len(data) == 0:
        np.savez_compressed(dst, **out)
        return 0, 0, 0
    frames = np.unique(data[:, 0]).astype(int)
    full = [f for f in frames if (data[:, 0] == f).sum() == 33]
    rows = {f: data[data[:, 0] == f] for f in full}
    for f in full:
        rows[f] = rows[f][np.argsort(rows[f][:, 1])]
    # 프레임이 비어 있으면(사람 미검출) 그 앞뒤는 따로 이어 붙이지 않고 구간별로 보정
    segs, cur = [], [full[0]] if full else []
    for a, b in zip(full[:-1], full[1:]):
        if b - a > 5:
            segs.append(cur)
            cur = [b]
        else:
            cur.append(b)
    if cur:
        segs.append(cur)
    nb = nl = 0
    for seg in segs:
        M = np.stack([rows[f][:, 2:5] for f in seg])
        Q, b, l = fix_swaps(M, ratio)
        nb, nl = nb + b, nl + l
        for f, q in zip(seg, Q):
            rows[f][:, 2:5] = q
    out["data"] = np.concatenate([rows[f] for f in full]) if full else data
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **out)
    return len(full), nb, nl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratio", type=float, default=0.5)
    a = ap.parse_args()
    stats = {}
    for split in ("raw_keypoints", "test_keypoints"):
        for p in sorted((DATA_DIR / split).glob("*/*.npz")):
            dst = DATA_DIR / f"{split}_swapfix" / p.parent.name / p.name
            T, nb, nl = process(p, dst, a.ratio)
            stats[f"{split}/{p.parent.name}/{p.stem}"] = dict(frames=T, body_swaps=nb, leg_swaps=nl)
            print(f"{split[:4]} {p.parent.name[:5]} {p.stem[:22]:22s} frames {T:5d}  몸 전체 뒤집힘 {nb:3d}  다리만 {nl:3d}")
    json.dump(stats, open(RESULTS_DIR / "swapfix_stats.json", "w"), indent=1)


if __name__ == "__main__":
    main()
