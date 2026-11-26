"""
[8단계] 데모 영상 만들기 (맥북에서 실행, torch·mediapipe 필요 없음)

s7_final.py가 저장한 타임라인(results/final/<tag>/timeline/<영상>.json)을 읽어서
test 영상 위에 프레임마다 예측한 동작과 확률을 그리고, 영상들을 하나로 이어 붙인다.

화면에 그리는 것
  - 위쪽 큰 글씨: 지금 예측한 발차기 (발차기 윈도우일 때만). 서 있는 장면은 'standing (no kick)'으로 표시
  - 클래스별 확률 막대
  - 아래쪽: 이 영상 전체 판정과 정답, 맞으면 초록 / 틀리면 빨강
  - 처음 3초: 클래스 이름 안내 화면

길이: 데모는 1~3분이어야 해서, 긴 영상은 첫 발차기 2초 전부터 --max-sec 초만 쓴다.

사용: python s8_demo_overlay.py --tag final_cnn_idle
결과: results/final/<tag>/demo.mp4 (원본 영상이 들어 있으므로 git에 올리지 않음)
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
W, H = 1280, 720
SHOW = {"front_kick": "Front kick", "roundhouse_kick": "Roundhouse kick", "tornado_kick": "Tornado kick"}
COLORS = [(224, 125, 37), (48, 114, 244), (148, 184, 0)]   # BGR: 그림과 같은 파랑·주황·청록


def letterbox(frame):
    h, w = frame.shape[:2]
    s = min(W / w, H / h)
    img = cv2.resize(frame, (int(w * s), int(h * s)))
    out = np.zeros((H, W, 3), np.uint8)
    y0, x0 = (H - img.shape[0]) // 2, (W - img.shape[1]) // 2
    out[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    return out


def text(img, s, org, scale=1.0, color=(255, 255, 255), thick=2):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw(img, entry, names, verdict, actual):
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (W, 150), (0, 0, 0), -1)
    cv2.rectangle(overlay, (0, H - 60), (W, H), (0, 0, 0), -1)
    img[:] = cv2.addWeighted(overlay, 0.5, img, 0.5, 0)
    if entry is None:
        text(img, "no person detected", (20, 50), 1.2, (180, 180, 180))
    else:
        p = entry["probs"]
        top = int(np.argmax(p))
        if entry["kick"]:
            text(img, f"{SHOW[names[top]]}  {p[top] * 100:.0f}%", (20, 55), 1.5, COLORS[top], 3)
        else:
            text(img, "standing (no kick)", (20, 55), 1.2, (200, 200, 200))
        for c, n in enumerate(names):
            y = 80 + c * 22
            cv2.rectangle(img, (20, y), (20 + int(300 * p[c]), y + 16), COLORS[c], -1)
            text(img, f"{SHOW[n]} {p[c] * 100:.0f}%", (330, y + 14), 0.5, (255, 255, 255), 1)
    ok = verdict == actual
    text(img, f"video verdict: {SHOW[verdict]}   (true: {SHOW[actual]})  {'CORRECT' if ok else 'WRONG'}",
         (20, H - 20), 0.8, (80, 220, 80) if ok else (60, 60, 240))


def title_card(names, fps):
    img = np.zeros((H, W, 3), np.uint8)
    text(img, "Taekwondo kick recognition (unseen test videos)", (60, 200), 1.2)
    for c, n in enumerate(names):
        text(img, f"{c}. {SHOW[n]}", (100, 300 + c * 60), 1.1, COLORS[c])
    text(img, "label shown only while a leg is raised; standing frames are not judged", (60, 560), 0.7, (200, 200, 200), 1)
    return [img] * int(3 * fps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-sec", type=float, default=25.0)
    ap.add_argument("--fps", type=float, default=30.0)
    a = ap.parse_args()
    out_dir = ROOT / "results" / "final" / a.tag
    tls = sorted((out_dir / "timeline").glob("*.json"))
    writer = cv2.VideoWriter(str(out_dir / "demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, H))
    names = json.load(open(tls[0]))["names"]
    for f in title_card(names, a.fps):
        writer.write(f)
    total = 3.0
    for p in tls:
        tl = json.load(open(p))
        video = ROOT / "data" / "test_videos" / tl["actual"] / f"{tl['video']}.mp4"
        if not video.exists():
            print(f"[skip] 영상 없음: {video}")
            continue
        by_frame = {e["frame"]: e for e in tl["frames"]}
        kicks = [e["frame"] for e in tl["frames"] if e["kick"]]
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        start = max(0, (kicks[0] if kicks else 0) - int(2 * fps))
        stop = start + int(a.max_sec * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        i, n = start, 0
        while i < stop:
            ok, frame = cap.read()
            if not ok:
                break
            img = letterbox(frame)
            draw(img, by_frame.get(i), names, tl["verdict"], tl["actual"])
            writer.write(img)
            i, n = i + 1, n + 1
        cap.release()
        total += n / fps
        print(f"[ok] {tl['video']}: {n / fps:.1f}s, 판정 {tl['verdict']} (정답 {tl['actual']})")
    writer.release()
    print(f"→ {out_dir / 'demo.mp4'}  (약 {total:.0f}초)")


if __name__ == "__main__":
    main()
