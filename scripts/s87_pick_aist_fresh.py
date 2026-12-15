"""
[87단계] 골반 경로 P6 판정용 새 AIST++ 30시퀀스를 고른다 (docs/mocap/mocap_drift.md 11절)

규칙(계획에 먼저 적은 것 그대로):
  후보 = keypoints3d 주석이 있는 시퀀스 − ignore_list − 이미 쓴 세트(data/aist_gt, aist_gt_new, aist_gt_jump 의 subset.txt)
         − 정답 3600프레임(60초) 초과 − 정답 1800프레임(30초) 미만
  긴 영상에서 경로가 흐르는 문제를 보려는 것이라 자유 안무(sFM)만 쓴다. 열 장르에서 3개씩.
  장르마다 이름순으로 놓고 s16 의 pick_evenly(같은 간격)로 고른다.
출력: data/aist_gt_fresh/subset.txt (cAll 이름)
사용: python s87_pick_aist_fresh.py
"""
from common import DATA_DIR
from s16_gt_fetch_aist import pick_evenly
from s32_pick_aist_new import n_frames

GENRES = ["gBR", "gHO", "gJB", "gJS", "gKR", "gLH", "gLO", "gMH", "gPO", "gWA"]
PER_GENRE, MIN_FRAMES, MAX_FRAMES = 3, 1800, 3600
USED = ["aist_gt", "aist_gt_new", "aist_gt_jump"]


def main():
    raw = DATA_DIR / "gt_aist"
    ignore = set((raw / "ignore_list.txt").read_text().split())
    used = set()
    for u in USED:
        used |= set((DATA_DIR / u / "subset.txt").read_text().split())
    names = sorted(p.stem for p in (raw / "keypoints3d").glob("*.pkl") if p.stem not in ignore and p.stem not in used)
    out = []
    for g in GENRES:
        pool = [x for x in names if x.startswith(f"{g}_sFM_")]
        pool = [x for x in pool if MIN_FRAMES <= n_frames(raw / "keypoints3d" / f"{x}.pkl") <= MAX_FRAMES]
        got = pick_evenly(pool, PER_GENRE)
        print(f"{g} sFM: 후보 {len(pool)}개 → {len(got)}개")
        out += got
    assert not (set(out) & used) and len(out) == len(set(out))
    dst = DATA_DIR / "aist_gt_fresh" / "subset.txt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out) + "\n")
    print(f"시퀀스 {len(out)}개 → {dst}")


if __name__ == "__main__":
    main()
