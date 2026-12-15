"""
[32단계] 공중 판정 규칙 (c) 확인용 새 AIST++ 30시퀀스를 고른다 (docs/mocap/mocap_flight_confirm.md)

규칙(계획에 먼저 적은 것 그대로):
  후보 = keypoints3d 주석이 있는 시퀀스 − ignore_list − 기존 30시퀀스(data/aist_gt/subset.txt) − 정답 3600프레임(60초) 초과
  장르·상황별 개수: gBR sBM 4 + sFM 2, gKR sBM 3 + sFM 2, gHO sBM 3 + sFM 2, 나머지 일곱 장르 sBM 2씩
  장르·상황마다 이름순으로 놓고 s16의 pick_evenly(같은 간격)로 고른다.
출력: data/aist_gt_new/subset.txt (cAll 이름)
사용: python s32_pick_aist_new.py
"""
from pathlib import Path

from common import DATA_DIR
from s16_gt_fetch_aist import NumpyOnly, pick_evenly

PLAN_NEW = [("gBR", 4, 2), ("gKR", 3, 2), ("gHO", 3, 2),
            ("gJB", 2, 0), ("gJS", 2, 0), ("gLH", 2, 0), ("gLO", 2, 0), ("gMH", 2, 0), ("gPO", 2, 0), ("gWA", 2, 0)]
MAX_FRAMES = 3600


def n_frames(path):
    with open(path, "rb") as f:
        return len(NumpyOnly(f).load()["keypoints3d_optim"])


def main():
    raw = DATA_DIR / "gt_aist"
    ignore = set((raw / "ignore_list.txt").read_text().split())
    old = set((DATA_DIR / "aist_gt" / "subset.txt").read_text().split())
    names = sorted(p.stem for p in (raw / "keypoints3d").glob("*.pkl") if p.stem not in ignore and p.stem not in old)
    out = []
    for genre, n_basic, n_free in PLAN_NEW:
        for situation, n in (("sBM", n_basic), ("sFM", n_free)):
            if n == 0:
                continue
            pool = [x for x in names if x.startswith(f"{genre}_{situation}_")]
            pool = [x for x in pool if n_frames(raw / "keypoints3d" / f"{x}.pkl") <= MAX_FRAMES]
            got = pick_evenly(pool, n)
            print(f"{genre} {situation}: 후보 {len(pool)}개 → {len(got)}개")
            out += got
    assert not (set(out) & old) and len(out) == len(set(out))
    dst = DATA_DIR / "aist_gt_new" / "subset.txt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out) + "\n")
    print(f"시퀀스 {len(out)}개 → {dst}")


if __name__ == "__main__":
    main()
