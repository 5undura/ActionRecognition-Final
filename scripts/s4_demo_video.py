"""
[4단계, 초기 버전] 시연 영상 만들기: 영상 위에 '예측한 동작 이름 + 확률'을 표시해서 mp4로 저장 (필수 제출물)

제공 코드 p4_predict.py 와의 관계
  - p4는 미리 뽑아 둔 npz로 예측하고, 3D 뼈대를 브라우저(viser)에 보여준다. 영상 위 라벨 표시는 없음.
  - 이 스크립트는 원본 영상을 한 프레임씩 읽으면서
      MediaPipe로 관절 추출 → 최근 30프레임을 모아 모델에 넣기 → 결과를 그 프레임 위에 그리기
    를 반복한다. 즉 '실시간으로 지금 하는 동작'을 보여준다.
  - 사람이 잠깐 안 잡히면 학습 때와 같은 규칙으로 처리 (짧으면 보간, 길면 30프레임을 새로 모음)
  - 영상 전체 판정은 p4와 같은 방식 (모든 윈도우 확률의 평균)

사용 예:
  python s4_demo_video.py --video ../data/test_videos/squat/test1.mp4 --tag lstm_vall_s42
  python s4_demo_video.py --all-test --tag lstm_vall_s42        # 테스트 영상 전부
"""
import argparse
import json
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch

from common import CHECKPOINT_DIR, DATA_DIR, MAX_GAP, POSE_CONNECTIONS, RESULTS_DIR, SEQ_LENGTH, VIDEO_EXTS
from models import build_model

COLORS = [(66, 135, 245), (60, 180, 75), (245, 130, 48), (145, 30, 180), (240, 50, 230), (0, 128, 128)]


def load_model(tag, device, ckpt_dir=CHECKPOINT_DIR):
    ckpt = torch.load(Path(ckpt_dir) / f"{tag}.pth", map_location=device)
    model = build_model(ckpt["model"], ckpt["num_classes"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    names = [k for k, _ in sorted(ckpt["labels"].items(), key=lambda kv: kv[1])]
    return model, names


def draw_skeleton(frame, landmarks):
    h, w = frame.shape[:2]
    pts = [(int(l.x * w), int(l.y * h)) for l in landmarks.landmark]
    for a, b in POSE_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (255, 255, 255), 3, cv2.LINE_AA)
    for i, p in enumerate(pts):
        if i >= 11:
            cv2.circle(frame, p, 4, (0, 200, 255), -1, cv2.LINE_AA)


def draw_panel(frame, names, probs, actual=None, status=None):
    h, w = frame.shape[:2]
    s = max(0.6, w / 1280)                            # 해상도에 맞춰 글자 크기 조정
    pad, bar_w, line = int(12 * s), int(260 * s), int(34 * s)
    box_h = pad * 3 + line * (len(names) + 1) + (line if actual else 0)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (bar_w + pad * 2 + int(150 * s), box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    y = pad + line
    if probs is None:
        cv2.putText(frame, status or "collecting frames...", (pad, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8 * s, (200, 200, 200), max(1, int(2 * s)), cv2.LINE_AA)
        return
    k = int(probs.argmax())
    ok = actual is None or names[k] == actual
    cv2.putText(frame, f"{names[k]}  {probs[k]*100:.0f}%", (pad, y), cv2.FONT_HERSHEY_SIMPLEX,
                1.1 * s, (80, 255, 80) if ok else (80, 80, 255), max(2, int(3 * s)), cv2.LINE_AA)
    for i, n in enumerate(names):
        yy = y + pad + line * (i + 1)
        cv2.rectangle(frame, (pad, yy - int(18 * s)), (pad + int(bar_w * probs[i]), yy + int(4 * s)),
                      COLORS[i % len(COLORS)], -1)
        cv2.putText(frame, f"{n} {probs[i]*100:4.1f}%", (pad + 4, yy), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 * s, (255, 255, 255), max(1, int(2 * s)), cv2.LINE_AA)
    if actual:
        cv2.putText(frame, f"actual: {actual}", (pad, y + pad + line * (len(names) + 1)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (220, 220, 220), max(1, int(2 * s)), cv2.LINE_AA)


def process(video_path, model, names, device, out_path, actual=None):
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    writer, buf, last, gap = None, deque(maxlen=SEQ_LENGTH), None, 0
    all_probs, probs = [], None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        status = None
        if res.pose_world_landmarks:
            cur = np.array([[l.x, -l.y, l.z] for l in res.pose_world_landmarks.landmark], np.float32)
            if last is not None and 0 < gap <= MAX_GAP:          # 짧은 공백 → 보간 (학습 때와 동일)
                for k in range(1, gap + 1):
                    t = k / (gap + 1)
                    buf.append((1 - t) * last + t * cur)
            buf.append(cur)
            last, gap = cur, 0
            draw_skeleton(frame, res.pose_landmarks)
            if len(buf) == SEQ_LENGTH:
                x = torch.from_numpy(np.stack(buf).reshape(1, SEQ_LENGTH, -1)).to(device)
                with torch.no_grad():
                    probs = torch.softmax(model(x), 1)[0].cpu().numpy()
                all_probs.append(probs)
        else:
            gap += 1
            if gap > MAX_GAP:                                    # 긴 공백 → 처음부터 다시 모음
                buf.clear(); last = None; probs = None
                status = "no person detected"
        draw_panel(frame, names, probs, actual, status)
        writer.write(frame)
    cap.release()
    pose.close()
    if writer:
        writer.release()
    if not all_probs:
        return None
    avg = np.mean(all_probs, 0)
    return dict(video=Path(video_path).name, actual=actual, predicted=names[int(avg.argmax())],
                **{f"p_{n}": round(float(avg[i]), 4) for i, n in enumerate(names)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="checkpoints/<tag>.pth (s3에서 정한 이름)")
    ap.add_argument("--video", help="영상 하나")
    ap.add_argument("--all-test", action="store_true", help="data/test_videos/ 전부")
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    ap.add_argument("--checkpoint-dir", default=str(CHECKPOINT_DIR))
    args = ap.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, names = load_model(args.tag, device, args.checkpoint_dir)
    out_dir = Path(args.results_dir) / "demo" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    if args.video:
        v = Path(args.video)
        jobs.append((v, v.parent.name if v.parent.name in names else None))
    if args.all_test:
        for d in sorted((Path(args.data_dir) / "test_videos").glob("*")):
            jobs += [(v, d.name) for v in sorted(d.iterdir()) if v.suffix.lower() in VIDEO_EXTS]
    if not jobs:
        raise SystemExit("--video 또는 --all-test 필요")

    summary = []
    for v, actual in jobs:
        out = out_dir / f"{actual + '_' if actual else ''}{v.stem}.mp4"
        r = process(v, model, names, device, out, actual)
        print(f"{v.name}: " + (f"예측 {r['predicted']} (정답 {actual})" if r else "30프레임 이상 검출 안 됨") + f" → {out}")
        if r:
            summary.append(r)
    json.dump(summary, open(out_dir / "summary.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
