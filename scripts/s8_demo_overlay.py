"""
[8단계] 데모 영상 만들기 (맥북에서 실행, torch·mediapipe 필요 없음)

s7_final.py가 저장한 타임라인(results/final/<tag>/timeline/<영상>.json)을 읽어서
test 영상 위에 프레임마다 예측한 동작과 확률을 그리고, 영상들을 하나로 이어 붙인다.

화면에 그리는 것
  - 위쪽 큰 글씨: 지금 예측한 발차기 (발차기 윈도우일 때만). 서 있는 장면은 'standing (no kick)'으로 표시
  - 클래스별 확률 막대
  - 아래쪽: 이 영상 전체 판정과 정답, 맞으면 초록 / 틀리면 빨강
  - 처음 4초: 제목·클래스 색·화면 읽는 법, 영상 사이 1.5초: 몇 번째 test 영상인지와 정답
  - 영상 순서: 앞차기, 돌려차기, 돌개차기 순으로 모은다

길이: 데모는 1~3분이어야 해서, 긴 영상은 첫 발차기 2초 전부터 --max-sec 초만 쓴다.

사용: python s8_demo_overlay.py --tag final_cnn_idle
결과: results/final/<tag>/demo.mp4 (원본 영상이 들어 있으므로 git에 올리지 않음)

--skeleton: 원본 영상 대신 저장소에 있는 test 키포인트(data/test_keypoints, 이미지 좌표)로
검은 화면에 2D 뼈대를 그린다. 영상을 받지 않고 저장소만으로 데모를 돌려 볼 때 쓴다.
결과: results/final/<tag>/demo_skeleton.mp4

--captures: 데모를 만들면서 보고서용 캡처 한 장(results/final/<tag>/demo_captures_video.png)도 저장한다.
맞힌 영상(AL09)에서 확신이 가장 높은 프레임, 근소하게 맞힌 영상(dGQu)에서 확률이 가장 엇갈린 프레임,
틀린 영상(f8G9)에서 틀린 클래스 확률이 가장 높은 프레임을 가로로 붙인다. 원본 영상이 들어 있으므로 git에 올리지 않는다.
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
    if actual is None:   # 정답을 모르는 새 영상 (s89_predict.py)
        text(img, f"video verdict: {SHOW[verdict]}", (20, H - 20), 0.8)
        return
    ok = verdict == actual
    text(img, f"video verdict: {SHOW[verdict]}   (true: {SHOW[actual]})  {'CORRECT' if ok else 'WRONG'}",
         (20, H - 20), 0.8, (80, 220, 80) if ok else (60, 60, 240))


# MediaPipe 33관절 중 몸통·팔·다리 연결 (얼굴 점은 코만 쓴다)
BONES = [(11, 12), (11, 23), (12, 24), (23, 24), (11, 13), (13, 15), (12, 14), (14, 16),
         (23, 25), (25, 27), (27, 29), (29, 31), (27, 31), (24, 26), (26, 28), (28, 30), (30, 32), (28, 32), (0, 11), (0, 12)]


def skeleton_frames(npz_path, start, stop):
    """키포인트 이미지 좌표(픽셀)를 이 구간의 몸 범위에 맞춰 화면 크기로 늘려 뼈대를 그린다."""
    z = np.load(npz_path)
    img_kp = z["image"]                       # (T, 33, 4): x, y(픽셀), z, visibility
    seg = img_kp[start:stop]
    ok = seg[..., 3] > 0.3
    xy = seg[..., :2][ok]
    if len(xy) == 0:
        return
    lo, hi = xy.min(0), xy.max(0)
    s = min((W - 200) / max(hi[0] - lo[0], 1), (H - 260) / max(hi[1] - lo[1], 1))
    off = np.array([(W - s * (hi[0] - lo[0])) / 2, 160 + (H - 220 - s * (hi[1] - lo[1])) / 2])
    for t in range(len(seg)):
        img = np.full((H, W, 3), 30, np.uint8)
        p = (seg[t, :, :2] - lo) * s + off
        v = seg[t, :, 3] > 0.3
        for a, b in BONES:
            if v[a] and v[b]:
                col = (90, 200, 255) if a in (24, 26, 28, 30) or b in (24, 26, 28, 30) else (230, 230, 230)
                cv2.line(img, tuple(p[a].astype(int)), tuple(p[b].astype(int)), col, 4, cv2.LINE_AA)
        for j in range(33):
            if v[j] and (j == 0 or j >= 11):
                cv2.circle(img, tuple(p[j].astype(int)), 5, (255, 255, 255), -1, cv2.LINE_AA)
        yield img


BG = (40, 30, 22)   # BGR: 짙은 남색 배경


def center(img, s, y, scale, color=(255, 255, 255), thick=2):
    (w, _), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    cv2.putText(img, s, ((W - w) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def title_card(names, fps, n_videos):
    """처음 4초: 제목, 클래스 색, 화면 읽는 법."""
    img = np.full((H, W, 3), BG, np.uint8)
    center(img, "Taekwondo Kick Recognition", 150, 1.7, (255, 255, 255), 3)
    center(img, f"MediaPipe 3D pose -> PyTorch classifier  |  {n_videos} test videos never used in training", 205, 0.75, (200, 200, 200), 1)
    cv2.line(img, (340, 240), (W - 340, 240), (120, 110, 100), 1)
    widths = [55 + cv2.getTextSize(SHOW[n], cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0][0] for n in names]
    gap = 90
    x = (W - sum(widths) - gap * (len(names) - 1)) // 2
    for c, n in enumerate(names):
        cv2.rectangle(img, (x, 300), (x + 40, 340), COLORS[c], -1)
        cv2.putText(img, SHOW[n], (x + 55, 332), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        x += widths[c] + gap
    lines = ["Top: predicted kick and class probabilities for the current 30-frame window",
             "Bottom: verdict for the whole video vs. true label (green = correct, red = wrong)",
             "A kick is judged only while the ankle is above hip - 0.4 m; otherwise 'standing'"]
    for k, l in enumerate(lines):
        center(img, l, 440 + k * 45, 0.7, (220, 220, 220), 1)
    return [img] * int(4 * fps)


def video_card(k, n, actual, fps):
    """영상 사이 1.5초: 몇 번째 영상인지와 정답."""
    img = np.full((H, W, 3), BG, np.uint8)
    center(img, f"Test video {k} / {n}", 320, 1.4, (255, 255, 255), 3)
    center(img, f"true label: {SHOW[actual]}", 400, 1.0, (220, 220, 220), 2)
    return [img] * int(1.5 * fps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-sec", type=float, default=25.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--skeleton", action="store_true", help="원본 영상 대신 test 키포인트로 뼈대를 그린다")
    ap.add_argument("--from-predict", action="store_true",
                    help="s89_predict.py가 만든 results/predict/<tag>/timeline 을 그린다 (기본은 s7_final.py의 test 타임라인)")
    ap.add_argument("--captures", action="store_true", help="보고서용 캡처 demo_captures_video.png 도 저장")
    a = ap.parse_args()
    caps = {}   # 영상 앞 4글자 -> (점수, 그림)
    out_dir = ROOT / "results" / ("predict" if a.from_predict else "final") / a.tag
    order = {"front_kick": 0, "roundhouse_kick": 1, "tornado_kick": 2}
    tls = sorted((out_dir / "timeline").glob("*.json"),
                 key=lambda p: (order.get(json.load(open(p)).get("actual"), 3), p.name))   # 클래스별로 모아 보여 준다
    out_name = "demo_skeleton.mp4" if a.skeleton else "demo.mp4"
    writer = cv2.VideoWriter(str(out_dir / out_name), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, H))
    names = json.load(open(tls[0]))["names"]
    for f in title_card(names, a.fps, len(tls)):
        writer.write(f)
    total = 4.0
    for k, p in enumerate(tls, 1):
        tl = json.load(open(p))
        if tl.get("actual") is not None:
            for f in video_card(k, len(tls), tl["actual"], a.fps):
                writer.write(f)
            total += 1.5
        by_frame = {e["frame"]: e for e in tl["frames"]}
        kicks = [e["frame"] for e in tl["frames"] if e["kick"]]
        if a.skeleton:
            kp = Path(tl["source"]) if tl.get("source", "").endswith(".npz") else \
                ROOT / "data" / "test_keypoints" / tl["actual"] / f"{tl['video']}.npz"
            if not kp.exists():
                print(f"[skip] 키포인트 없음: {kp}")
                continue
            start = max(0, (kicks[0] if kicks else 0) - int(2 * a.fps))
            n = 0
            for i, img in enumerate(skeleton_frames(kp, start, start + int(a.max_sec * a.fps)), start):
                e = by_frame.get(i)
                draw(img, e, names, tl["verdict"], tl["actual"])
                writer.write(img)
                n += 1
                if a.captures and e is not None and e["kick"]:
                    key, score = capture_score(tl["video"], e, names, tl["actual"])
                    if key and score > caps.get(key, (-1, None))[0]:
                        caps[key] = (score, img.copy())
            total += n / a.fps
            print(f"[ok] {tl['video']}: {n / a.fps:.1f}s, 판정 {tl['verdict']} (정답 {tl['actual']})")
            continue
        video = Path(tl["source"]) if tl.get("source") and not tl["source"].endswith(".npz") else \
            ROOT / "data" / "test_videos" / str(tl["actual"]) / f"{tl['video']}.mp4"
        if not video.exists():
            print(f"[skip] 영상 없음: {video}")
            continue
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
            e = by_frame.get(i)
            draw(img, e, names, tl["verdict"], tl["actual"])
            writer.write(img)
            if a.captures and e is not None and e["kick"]:
                key, score = capture_score(tl["video"], e, names, tl["actual"])
                if key and score > caps.get(key, (-1, None))[0]:
                    caps[key] = (score, img.copy())
            i, n = i + 1, n + 1
        cap.release()
        total += n / fps
        print(f"[ok] {tl['video']}: {n / fps:.1f}s, 판정 {tl['verdict']} (정답 {tl['actual']})")
    writer.release()
    print(f"→ {out_dir / out_name}  (약 {total:.0f}초)")
    if a.captures:
        row = [cv2.resize(caps[k][1], (W // 2, H // 2)) for k in CAPTURE_ORDER if k in caps]
        if row:
            cap_name = "demo_captures_skeleton.png" if a.skeleton else "demo_captures_video.png"
            cv2.imwrite(str(out_dir / cap_name), np.hstack(row))
            print(f"→ {out_dir / cap_name} ({', '.join(k for k in CAPTURE_ORDER if k in caps)})")


CAPTURE_ORDER = ["AL09", "dGQu", "f8G9"]


def capture_score(video, e, names, actual):
    """캡처할 프레임 고르기: AL09는 정답 확률이 높을수록, dGQu는 1·2위 확률 차이가 작을수록, f8G9는 틀린 클래스 확률이 높을수록."""
    key = video[:4]
    if key not in CAPTURE_ORDER:
        return None, 0
    p = np.array(e["probs"])
    t = names.index(actual)
    if key == "AL09":
        return key, p[t]
    if key == "dGQu":
        s = np.sort(p)
        return key, 1 - (s[-1] - s[-2])
    return key, 1 - p[t]


if __name__ == "__main__":
    main()
