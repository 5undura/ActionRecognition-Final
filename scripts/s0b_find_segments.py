"""
[0b단계] 구간(start_s, end_s)이 아직 없는 영상에서 발차기가 몰려 있는 구간을 자동으로 찾는다 (맥북에서 실행)

왜 필요한가
  튜토리얼 영상은 앞부분이 설명이고 발차기 시연은 중간 어딘가에 있다. 영상마다 사람이 시각을 적는 대신
  관절 좌표로 '발이 올라간 순간'을 찾아서 그 순간이 가장 많이 몰린 구간을 고른다.

sources.csv 규칙
  end_s가 비어 있고 use가 no가 아닌 줄 = 구간을 찾아야 하는 영상
  start_s가 적혀 있으면 그 시각부터만 찾는다 (예: 앞부분에 다른 발차기가 나오는 영상)

하는 일
  1. s0_download_sources.py와 같은 방법으로 영상 전체를 data/source_videos/<id>.mp4에 내려받음
  2. 약 15fps로 프레임을 골라 MediaPipe(가벼운 모델)로 world 좌표를 구하고,
     발목이 엉덩이보다 0.4m 아래 지점보다 높이 올라간 프레임을 '발이 올라간 순간'으로 표시
     (s6_cv.py의 발차기 윈도우 기준과 같은 높이)
  3. 발이 올라간 순간을 4초 이내 간격끼리 묶고, 발차기 횟수(올라갔다 내려온 횟수)가 가장 많은 묶음을 고름
     앞뒤로 1.5초씩 여유를 두고, 90초가 넘으면 발차기가 가장 많은 90초만 남김
  4. 고른 구간을 sources.csv의 start_s, end_s에 적고 note에 'auto segment'를 덧붙임
  5. 눈으로 확인할 수 있게 고른 구간을 data/segment_previews/<split>/<class>/에 짧은 mp4로 저장 (git에 안 올라감)
     높이 그래프용 숫자는 results/segments/<id>.npz, 요약은 results/segments/proposals.csv

그다음: 미리보기 영상을 보고 이상한 구간이 없으면
  python s0_download_sources.py  →  python s1_extract_keypoints.py

사용: python s0b_find_segments.py
"""
import csv
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from common import DATA_DIR, RESULTS_DIR
from s0_download_sources import SOURCES, cut, download

KICK_H = -0.4       # 발목 높이 - 엉덩이 높이 [m]가 이보다 크면 발이 올라간 것
GAP_S = 4.0         # 이 간격보다 가까운 발차기는 같은 묶음
PAD_S = 1.5
MAX_LEN_S = 90.0
TARGET_FPS = 15.0


def heights(path, start_s):
    """영상 → (시각[s], 발목-엉덩이 최대 높이[m], 검출 여부). 검출 안 된 프레임은 높이 NaN"""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps / TARGET_FPS))
    f0 = int((start_s or 0) * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1, smooth_landmarks=True,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)
    ts, hs = [], []
    i = f0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if (i - f0) % step == 0:
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            h = np.nan
            if res.pose_world_landmarks:
                lm = res.pose_world_landmarks.landmark
                hip = (lm[23].y + lm[24].y) / 2           # MediaPipe world y는 아래쪽이 +
                h = max(hip - lm[27].y, hip - lm[28].y)   # 위쪽 + 로 바꾼 발목 높이
            ts.append(i / fps)
            hs.append(h)
        i += 1
    cap.release()
    pose.close()
    return np.asarray(ts), np.asarray(hs, np.float64)


def pick_segment(t, h):
    """발이 올라간 순간이 가장 많이 몰린 구간 → (start, end, 발차기 횟수). 없으면 None"""
    up = np.nan_to_num(h, nan=-9) > KICK_H
    rises = t[1:][up[1:] & ~up[:-1]]                       # 올라가기 시작한 시각 = 발차기 한 번
    if up[0]:
        rises = np.r_[t[0], rises]
    if len(rises) == 0:
        return None
    groups, cur = [], [rises[0]]
    for r in rises[1:]:
        if r - cur[-1] <= GAP_S:
            cur.append(r)
        else:
            groups.append(cur)
            cur = [r]
    groups.append(cur)
    best = max(groups, key=len)
    if best[-1] - best[0] + 2 * PAD_S > MAX_LEN_S:         # 너무 길면 발차기가 가장 많은 90초만
        b = np.asarray(best)
        win = MAX_LEN_S - 2 * PAD_S
        counts = [(np.sum((b >= s) & (b <= s + win)), s) for s in b]
        _, s = max(counts)
        best = list(b[(b >= s) & (b <= s + win)])
    start = max(t[0], best[0] - PAD_S)
    end = min(t[-1], best[-1] + PAD_S)
    return round(float(start), 1), round(float(end), 1), len(best)


def main():
    rows = list(csv.DictReader(open(SOURCES, encoding="utf-8")))
    fields = list(rows[0].keys())
    out_dir = RESULTS_DIR / "segments"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for r in rows:
        if r.get("use", "yes") == "no" or r["end_s"]:
            continue
        vid = r["video_id"]
        src = download(vid)
        if src is None:
            print(f"[fail] {vid} 다운로드 실패")
            continue
        start = float(r["start_s"]) if r["start_s"] else 0.0
        t, h = heights(src, start)
        np.savez(out_dir / f"{vid}.npz", t=t, h=h)
        seg = pick_segment(t, h)
        det = float(np.mean(~np.isnan(h))) if len(h) else 0.0
        if seg is None:
            print(f"[none] {vid}: 발이 올라간 장면을 못 찾음 (검출률 {det*100:.0f}%)")
            summary.append(dict(video_id=vid, cls=r["class"], split=r["split"], start_s="", end_s="", kicks=0, detection=round(det, 3)))
            continue
        s, e, n = seg
        r["start_s"], r["end_s"] = f"{s:g}", f"{e:g}"
        r["note"] = (r["note"] + "; " if r["note"] else "") + "auto segment"
        dst = DATA_DIR / "segment_previews" / r["split"] / r["class"] / f"{vid}_{s:g}-{e:g}.mp4"
        cut(src, dst, s, e)
        print(f"[ok]   {vid} ({r['class']}, {r['split']}): {s:g}~{e:g}s, 발차기 {n}번, 검출률 {det*100:.0f}%")
        summary.append(dict(video_id=vid, cls=r["class"], split=r["split"], start_s=s, end_s=e, kicks=n, detection=round(det, 3)))

    with open(SOURCES, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    if summary:
        with open(out_dir / "proposals.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            w.writeheader()
            w.writerows(summary)
        print(f"\nsources.csv에 구간을 적었다. 미리보기: {DATA_DIR / 'segment_previews'}")
    else:
        print("구간을 찾을 영상이 없음 (end_s가 비어 있는 줄이 없음)")


if __name__ == "__main__":
    main()
