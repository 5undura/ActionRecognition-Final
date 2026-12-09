"""
[0단계] sources.csv에 적힌 유튜브 영상 구간을 내려받아 클래스별 폴더에 넣는다 (맥북에서 실행)

왜 맥북에서? 클라우드 서버에서는 유튜브가 '봇 확인'으로 영상 다운로드를 막는다.

sources.csv 한 줄 = 영상 한 구간
  class      : front_kick / roundhouse_kick / tornado_kick  (폴더 이름 = 라벨)
  split      : train (학습·검증) / test (테스트 전용, 학습에 절대 쓰지 않음) / test2 (모델을 확정한 뒤 한 번만 평가하는 새 test)
  video_id   : 유튜브 영상 id (youtu.be/<id>)
  start_s, end_s : 쓸 구간 [초]. end_s가 비어 있으면 아직 구간을 안 정한 영상이라 건너뜀 (s0b_find_segments.py가 채움)
  channel    : 채널 이름 (같은 사람이 train과 test에 동시에 들어가지 않게 확인용)
  note       : 메모
  use        : no 이면 건너뜀 (태권도가 아니거나 두 사람이 나오는 영상 등, 이유는 exclude_reason)

하는 일
  1. 영상 전체를 720p(소리 없음)로 data/source_videos/<id>.mp4 에 한 번만 내려받음 (ffmpeg 필요 없음)
  2. OpenCV로 구간만 잘라 data/raw_videos/<class>/ 또는 data/test_videos/<class>/ 에 저장
     → 파일 이름: <id>_<start>-<end>.mp4
  3. fps가 45 이상(예: 60fps)이면 프레임을 건너뛰어 약 30fps로 맞춤
     (모델은 30프레임 = 약 1초 창을 보므로, 영상마다 fps가 다르면 같은 30프레임이 다른 시간 길이가 됨)
그다음: python s1_extract_keypoints.py  → data/raw_keypoints/<class>/*.npz

사용: python s0_download_sources.py              (sources.csv 전부, 이미 있는 건 건너뜀)
      python s0_download_sources.py --check      (다운로드 없이 sources.csv 검사만: 채널 겹침, 클래스별 개수)
"""
import argparse
import csv
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from common import DATA_DIR, FINAL_ROOT

SOURCES = FINAL_ROOT / "sources.csv"
CACHE = DATA_DIR / "source_videos"
SPLIT_DIR = {"train": "raw_videos", "test": "test_videos", "test2": "test2_videos"}   # test2: 마지막에 한 번만 평가할 새 test


def read_sources():
    rows = list(csv.DictReader(open(SOURCES, encoding="utf-8")))
    for r in rows:
        r["start_s"] = float(r["start_s"]) if r.get("start_s") else None
        r["end_s"] = float(r["end_s"]) if r.get("end_s") else None
    return rows


def check(rows):
    """클래스·split별 개수, train과 test에 같은 채널이 섞였는지 (use=no 인 줄은 빼고 셈)"""
    rows = [r for r in rows if r.get("use", "yes") != "no"]
    cnt = Counter((r["class"], r["split"]) for r in rows)
    for c in sorted({r["class"] for r in rows}):
        print(f"{c:16s} train {cnt[(c, 'train')]:2d}  test {cnt[(c, 'test')]:2d}  test2 {cnt[(c, 'test2')]:2d}")
    ch = defaultdict(set)
    for r in rows:
        ch[r["channel"]].add(r["split"])
    both = [c for c, s in ch.items() if len(s) > 1 and c]
    if both:
        print("⚠ train과 test에 같은 채널이 있음 (테스트가 '처음 보는 사람'이 아니게 됨):", ", ".join(both))
    return not both


def download(vid):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{vid}.mp4"
    if not path.exists():
        cmd = [sys.executable, "-m", "yt_dlp", "-f", "bv*[height<=720][ext=mp4]/b[ext=mp4]",
               "-o", str(path), f"https://youtu.be/{vid}"]
        subprocess.run(cmd, check=False)
    return path if path.exists() else None


def cut(src, dst, start_s, end_s):
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps / 30)) if fps >= 45 else 1
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    f0 = int((start_s or 0) * fps)
    f1 = int(end_s * fps) if end_s else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    dst.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps / step, (w, h))
    n = 0
    for i in range(f0, f1):
        ok, frame = cap.read()
        if not ok:
            break
        if (i - f0) % step == 0:
            out.write(frame)
            n += 1
    cap.release()
    out.release()
    return n, fps / step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    rows = read_sources()
    check(rows)
    if a.check:
        return
    for r in rows:
        if r.get("use", "yes") == "no":
            continue
        if r["end_s"] is None:
            print(f"[wait] {r['video_id']}: 구간이 없음 → 먼저 python s0b_find_segments.py")
            continue
        tag = f"{r['video_id']}_{r['start_s'] or 0:g}-{r['end_s'] or 'end'}"
        dst = DATA_DIR / SPLIT_DIR[r["split"]] / r["class"] / f"{tag}.mp4"
        if dst.exists():
            print(f"[skip] {dst.relative_to(DATA_DIR)}")
            continue
        src = download(r["video_id"])
        if src is None:
            print(f"[fail] {r['video_id']} 다운로드 실패")
            continue
        n, fps = cut(src, dst, r["start_s"], r["end_s"])
        print(f"[ok] {dst.relative_to(DATA_DIR)}: {n} frames @ {fps:.0f}fps")


if __name__ == "__main__":
    main()
