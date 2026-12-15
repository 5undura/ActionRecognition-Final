"""
[33단계] 점프 기준 확인용으로 체공이 있는 새 AIST++ 20시퀀스를 고른다 (docs/mocap/mocap_jump_confirm.md)

규칙(계획에 먼저 적은 것 그대로):
  후보 = keypoints3d 주석 − ignore_list − data/aist_gt/subset.txt − data/aist_gt_new/subset.txt − 3600프레임 초과
         중 정답에 체공 구간이 있는 것 (s17 gt_signals의 air를 30fps로 바꿔 3프레임 이상, 처음·끝에 닿지 않는 구간)
  20개를 열 장르에 2개씩. 후보가 모자란 장르의 남은 자리는 장르 이름순으로 후보가 남은 장르에 하나씩.
  장르마다 후보를 이름순으로 놓고 s16의 pick_evenly.
출력: data/aist_gt_jump/subset.txt
사용: python s33_pick_aist_jump.py
"""
import numpy as np

import s17_gt_eval as ev
from common import DATA_DIR
from s16_gt_fetch_aist import NumpyOnly, pick_evenly

N_TOTAL = 20
MAX_FRAMES = 3600
MIN_RUN = 3                                   # 30fps에서 0.1초 (s22: max(3, round(0.1 * fps)))


def n_flights(path):
    """반환: (정답 프레임 수, 체공 구간 수)"""
    with open(path, "rb") as f:
        kp = NumpyOnly(f).load()["keypoints3d_optim"].astype(np.float64)
    air = ev.gt_signals(dict(gt=kp))["air"][::2]                       # 60fps → 30fps
    runs = [(s, e) for s, e in ev.runs_min(air, MIN_RUN) if s > 0 and e < len(air) - 1]
    return len(kp), len(runs)


def allocate(counts, total):
    """장르별 후보 수 → 장르별 고를 개수 (2개씩, 남는 자리는 이름순으로 하나씩)"""
    genres = sorted(counts)
    base = total // len(genres)
    n = {g: min(base, counts[g]) for g in genres}
    left = total - sum(n.values())
    while left > 0 and any(n[g] < counts[g] for g in genres):
        for g in genres:
            if left > 0 and n[g] < counts[g]:
                n[g] += 1
                left -= 1
    return n


def main():
    raw = DATA_DIR / "gt_aist"
    ignore = set((raw / "ignore_list.txt").read_text().split())
    used = set((DATA_DIR / "aist_gt" / "subset.txt").read_text().split()) | set((DATA_DIR / "aist_gt_new" / "subset.txt").read_text().split())
    names = sorted(p.stem for p in (raw / "keypoints3d").glob("*.pkl") if p.stem not in ignore and p.stem not in used)
    pool = {}
    for x in names:
        nf, nj = n_flights(raw / "keypoints3d" / f"{x}.pkl")
        if nf <= MAX_FRAMES and nj > 0:
            pool.setdefault(x[:3], []).append(x)
    counts = {g: len(v) for g, v in pool.items()}
    n = allocate(counts, N_TOTAL)
    out = []
    for g in sorted(pool):
        got = pick_evenly(sorted(pool[g]), n[g])
        print(f"{g}: 후보 {counts[g]}개 → {len(got)}개")
        out += got
    assert not (set(out) & used) and len(out) == len(set(out))
    dst = DATA_DIR / "aist_gt_jump" / "subset.txt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out) + "\n")
    print(f"후보 장르 {len(pool)}개, 시퀀스 {len(out)}개 → {dst}")


if __name__ == "__main__":
    main()
