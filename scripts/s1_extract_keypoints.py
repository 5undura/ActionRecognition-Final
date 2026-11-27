"""
[1단계] 내가 찍은 영상 폴더 → MediaPipe 3D 관절 좌표(npz)

제공 코드 p1_create_raw_keypoints.py 와 달라진 점
  - 유튜브 URL 대신 로컬 폴더의 영상을 한 번에 처리한다.
      data/raw_videos/<동작>/*.mp4   →  data/raw_keypoints/<동작>/<영상이름>.npz   (학습·검증용)
      data/test_videos/<동작>/*.mp4  →  data/test_keypoints/<동작>/<영상이름>.npz  (테스트 전용)
    → 결과가 동작별 폴더로 나뉘어서 p2(데이터셋 만들기)에 바로 들어간다.
  - 이미 처리한 영상은 건너뜀 (--overwrite 로 다시 처리)
  - 영상마다 사람 검출률을 results/extraction_report.csv 에 기록 (보고서·실패 분석용)
  - 아이폰 .mov 도 처리
좌표 추출 방식(MediaPipe 설정, world landmark, y축 뒤집기, npz 형식)은 제공 코드와 똑같다.

사용 예:
  python s1_extract_keypoints.py
  python s1_extract_keypoints.py --only test      # 테스트 영상만
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from common import DATA_DIR, RESULTS_DIR, VIDEO_EXTS, list_class_dirs

SPLITS = {"train": ("raw_videos", "raw_keypoints"), "test": ("test_videos", "test_keypoints"),
          "test2": ("test2_videos", "test2_keypoints")}


def extract(video_path, pose):
    """영상 하나 → (rows, 통계). rows 형식은 제공 코드와 동일: [frame, landmark, x, y, z, visibility]"""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    rows, frame_idx, detected, longest_gap, gap = [], 0, 0, 0, 0
    image = []   # 2D 화면 좌표 (T, 33, 4) = x[px], y[px], z, visibility. 안 잡힌 프레임은 NaN
                 # → MotionPostProcessing 후처리(접촉 판정·높이 복원)에 필요
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        h, w = frame.shape[:2]
        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                rows.append([frame_idx, i, lm.x, -lm.y, lm.z, lm.visibility])  # y 뒤집기 (제공 코드와 동일)
            image.append([[l.x * w, l.y * h, l.z * w, l.visibility] for l in res.pose_landmarks.landmark])
        else:
            image.append(np.full((33, 4), np.nan).tolist())
        if res.pose_world_landmarks:
            detected += 1
            gap = 0
        else:
            gap += 1
            longest_gap = max(longest_gap, gap)
        frame_idx += 1
    cap.release()
    stats = dict(frames=frame_idx, fps=round(fps, 2), detected=detected,
                 detection_rate=round(detected / max(frame_idx, 1), 3), longest_gap=longest_gap)
    stats["image"] = np.asarray(image, np.float32).reshape(-1, 33, 4)
    return np.asarray(rows, dtype=np.float64).reshape(-1, 6), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--only", choices=list(SPLITS))
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    report_rows = []
    pose = mp.solutions.pose.Pose(
        static_image_mode=False, model_complexity=2, smooth_landmarks=True,
        enable_segmentation=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)

    for split, (vid_dir, kp_dir) in SPLITS.items():
        if args.only and split != args.only:
            continue
        for class_dir in list_class_dirs(data_dir / vid_dir):
            out_dir = data_dir / kp_dir / class_dir.name
            out_dir.mkdir(parents=True, exist_ok=True)
            videos = sorted(p for p in class_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS)
            for v in videos:
                out = out_dir / f"{v.stem}.npz"
                if out.exists() and not args.overwrite:
                    print(f"[skip] {split}/{class_dir.name}/{v.name} (이미 있음)")
                    continue
                # MediaPipe는 이전 프레임을 기억(tracking)하므로 영상마다 새로 만든다
                pose.close()
                pose = mp.solutions.pose.Pose(
                    static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                    enable_segmentation=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
                t0 = time.time()
                rows, st = extract(v, pose)
                np.savez(out, data=rows, image=st.pop("image"), fps=st["fps"], total_frames=st["frames"])
                st.update(split=split, action=class_dir.name, video=v.name, seconds=round(time.time() - t0, 1))
                report_rows.append(st)
                warn = "  ⚠ 검출률 낮음" if st["detection_rate"] < 0.8 else ""
                print(f"[ok]   {split}/{class_dir.name}/{v.name}: {st['frames']} frames, "
                      f"검출 {st['detection_rate']*100:.0f}%, 최장 공백 {st['longest_gap']}f, "
                      f"{st['seconds']}s{warn}")
    pose.close()

    if report_rows:
        results_dir = Path(args.results_dir)
        results_dir.mkdir(parents=True, exist_ok=True)
        path = results_dir / "extraction_report.csv"
        keys = ["split", "action", "video", "frames", "fps", "detected", "detection_rate", "longest_gap", "seconds"]
        exists = path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            if not exists:
                w.writeheader()
            w.writerows({k: r[k] for k in keys} for r in report_rows)
        print(f"\n기록: {path}")
    else:
        print("처리할 새 영상이 없습니다. data/raw_videos/<동작>/ 또는 data/test_videos/<동작>/ 에 영상을 넣으세요.")


if __name__ == "__main__":
    main()
