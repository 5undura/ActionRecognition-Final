"""
[8단계] 데모 영상 만들기 (맥북에서 실행, torch·mediapipe 필요 없음)

s7_final.py가 저장한 타임라인(results/final/<tag>/timeline/<영상>.json)을 읽어서
test 영상 위에 프레임마다 예측한 동작과 확률을 그리고, 영상들을 하나로 이어 붙인다.

화면에 그리는 것
  - 왼쪽 위 패널: 지금 예측한 발차기와 클래스별 확률 막대 (발차기 윈도우일 때만 크게 표시, 서 있는 장면은 'Standing, not judged')
  - 오른쪽 위: 몇 번째 test 영상인지
  - 아래 가운데: 이 영상 전체 판정과 정답, 맞으면 초록 CORRECT / 틀리면 빨강 WRONG
  - 처음 5초: 제목·클래스 색·화면 읽는 법, 영상 사이 2초: 몇 번째 test 영상인지와 정답 (앞뒤로 서서히 밝아짐)
  - 글자는 Pillow로 TrueType 글꼴(맥은 Helvetica Neue, 없으면 matplotlib의 DejaVu Sans)을 쓴다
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
from PIL import Image, ImageDraw, ImageFont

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


# ---- 글꼴: OpenCV 기본 글꼴은 거칠어서 Pillow로 TrueType 글꼴을 쓴다 (Pillow는 matplotlib과 같이 설치됨)
FONT_CANDIDATES = ["/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/Helvetica.ttc",
                   "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf"]


def _find_fonts():
    import matplotlib
    mpl = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for path in FONT_CANDIDATES:
        if not Path(path).exists():
            continue
        if path.endswith(".ttc"):
            styles = {}
            for i in range(12):
                try:
                    styles.setdefault(ImageFont.truetype(path, 10, index=i).getname()[1], i)
                except OSError:
                    break
            if "Regular" in styles and "Bold" in styles:
                return (path, styles["Regular"]), (path, styles["Bold"])
        else:
            bold = path.replace(".ttf", " Bold.ttf")
            return (path, 0), ((bold if Path(bold).exists() else path), 0)
    return (str(mpl / "DejaVuSans.ttf"), 0), (str(mpl / "DejaVuSans-Bold.ttf"), 0)


_FONTS, _CACHE = None, {}


def font(size, bold=False):
    global _FONTS
    if _FONTS is None:
        _FONTS = _find_fonts()
    key = (size, bold)
    if key not in _CACHE:
        path, idx = _FONTS[1 if bold else 0]
        _CACHE[key] = ImageFont.truetype(path, size, index=idx)
    return _CACHE[key]


def rgb(bgr):
    return bgr[2], bgr[1], bgr[0]


def tw(d, s, f):
    return d.textlength(s, font=f)


def blend(img, layer):
    """RGBA 레이어(Pillow)를 BGR 프레임 위에 덮는다."""
    arr = np.asarray(layer).astype(np.float32)
    al = arr[..., 3:4] / 255.0
    img[:] = (img * (1 - al) + arr[..., [2, 1, 0]] * al).astype(np.uint8)


PANEL = (12, 16, 24, 175)      # 반투명 남색 판
MUTED = (170, 178, 190, 255)
GREEN, RED = (72, 199, 116, 255), (235, 87, 87, 255)


def draw(img, entry, names, verdict, actual, chip=None):
    """한 프레임 위에 예측 패널(왼쪽 위), 영상 정보(오른쪽 위), 영상 판정(아래 가운데)을 그린다."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    x0, y0, pw = 28, 28, 500
    d.rounded_rectangle((x0, y0, x0 + pw, y0 + 196), 18, fill=PANEL)
    d.text((x0 + 22, y0 + 16), "WINDOW PREDICTION", font=font(15, True), fill=MUTED)
    if entry is None:
        d.text((x0 + 22, y0 + 42), "No person detected", font=font(32, True), fill=MUTED)
        p = None
    else:
        p = entry["probs"]
        top = int(np.argmax(p))
        if entry["kick"]:
            d.text((x0 + 22, y0 + 40), SHOW[names[top]], font=font(36, True), fill=rgb(COLORS[top]) + (255,))
            pct = f"{p[top] * 100:.0f}%"
            d.text((x0 + pw - 22 - tw(d, pct, font(36, True)), y0 + 40), pct, font=font(36, True), fill=(255, 255, 255, 255))
        else:
            d.text((x0 + 22, y0 + 44), "Standing, not judged", font=font(30, True), fill=MUTED)
    for c, n in enumerate(names):
        y = y0 + 100 + c * 30
        d.text((x0 + 22, y), SHOW[n], font=font(17), fill=(225, 230, 238, 255))
        bx, bw = x0 + 190, 220
        d.rounded_rectangle((bx, y + 4, bx + bw, y + 18), 7, fill=(255, 255, 255, 40))
        if p is not None and p[c] > 0.03:
            d.rounded_rectangle((bx, y + 4, bx + int(bw * p[c]), y + 18), 7, fill=rgb(COLORS[c]) + (255,))
        if p is not None:
            v = f"{p[c] * 100:.0f}%"
            d.text((x0 + pw - 22 - tw(d, v, font(17)), y), v, font=font(17), fill=(225, 230, 238, 255))
    if chip:
        f = font(18, True)
        cw = tw(d, chip, f) + 36
        d.rounded_rectangle((W - 28 - cw, 28, W - 28, 70), 21, fill=PANEL)
        d.text((W - 28 - cw + 18, 38), chip, font=f, fill=(235, 238, 244, 255))
    if actual is None:   # 정답을 모르는 새 영상 (s89_predict.py)
        parts = [("Video verdict  ", MUTED), (SHOW[verdict], (255, 255, 255, 255))]
    else:
        ok = verdict == actual
        parts = [("Video verdict  ", MUTED), (SHOW[verdict], (255, 255, 255, 255)),
                 ("   true  ", MUTED), (SHOW[actual], (255, 255, 255, 255)),
                 ("   CORRECT" if ok else "   WRONG", GREEN if ok else RED)]
    f = font(22, True)
    total = sum(tw(d, t, f) for t, _ in parts) + 48
    bx = (W - total) / 2
    d.rounded_rectangle((bx, H - 76, bx + total, H - 28), 24, fill=PANEL)
    x = bx + 24
    for t, col in parts:
        d.text((x, H - 66), t, font=f, fill=col)
        x += tw(d, t, f)
    blend(img, layer)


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


def background():
    """세로 그라데이션 배경 (짙은 남색)."""
    t = np.linspace(0, 1, H)[:, None, None]
    top, bot = np.array([46, 30, 22]), np.array([20, 12, 8])          # BGR
    return np.broadcast_to(top * (1 - t) + bot * t, (H, W, 3)).astype(np.uint8).copy()


def fade(frames, fps, sec=0.4):
    """카드 앞뒤를 검은 화면에서 서서히 밝아지고 어두워지게."""
    n = max(1, int(sec * fps))
    out = []
    for i, f in enumerate(frames):
        k = min(1.0, (i + 1) / n, (len(frames) - i) / n)
        out.append((f * k).astype(np.uint8) if k < 1 else f)
    return out


def ctext(d, s, y, f, fill):
    d.text(((W - tw(d, s, f)) / 2, y), s, font=f, fill=fill)


def title_card(names, fps, n_videos):
    """처음 5초: 제목, 클래스 색, 화면 읽는 법."""
    base = background()
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    ctext(d, "AI & MACHINE LEARNING  FINAL PROJECT", 112, font(16, True), (120, 160, 230, 255))
    ctext(d, "Taekwondo Kick Recognition", 140, font(62, True), (255, 255, 255, 255))
    ctext(d, f"MediaPipe 3D pose  >  PyTorch classifier   \u00b7   {n_videos} test videos never used in training",
          226, font(20), MUTED)
    f = font(22, True)
    widths = [tw(d, SHOW[n], f) + 64 for n in names]
    gap = 22
    x = (W - sum(widths) - gap * (len(names) - 1)) / 2
    for c, n in enumerate(names):
        d.rounded_rectangle((x, 292, x + widths[c], 340), 24, fill=(255, 255, 255, 22), outline=rgb(COLORS[c]) + (255,), width=2)
        d.ellipse((x + 20, 309, x + 34, 323), fill=rgb(COLORS[c]) + (255,))
        d.text((x + 44, 302), SHOW[n], font=f, fill=(255, 255, 255, 255))
        x += widths[c] + gap
    d.rounded_rectangle((200, 392, W - 200, 586), 18, fill=(255, 255, 255, 14))
    rows = [("Top left", "prediction for the current 30-frame window (about 1 s)"),
            ("Bottom", "verdict for the whole video, compared with the true label"),
            ("Note", "judged only while an ankle is raised (above hip height - 0.4 m)")]
    for k, (h, t) in enumerate(rows):
        y = 416 + k * 54
        d.text((240, y), h, font=font(19, True), fill=(120, 160, 230, 255))
        d.text((370, y), t, font=font(19), fill=(225, 230, 238, 255))
    blend(base, layer)
    return fade([base] * int(5 * fps), fps)


def video_card(k, n, actual, names, fps):
    """영상 사이 2초: 몇 번째 영상인지와 정답."""
    base = background()
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    col = rgb(COLORS[names.index(actual)]) + (255,)
    ctext(d, f"TEST VIDEO {k:02d} / {n:02d}", 268, font(20, True), MUTED)
    ctext(d, SHOW[actual], 302, font(64, True), col)
    d.rounded_rectangle((W / 2 - 40, 396, W / 2 + 40, 400), 2, fill=col)
    ctext(d, "true label", 414, font(18), MUTED)
    blend(base, layer)
    return fade([base] * int(2 * fps), fps)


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
    writer = cv2.VideoWriter(str(out_dir / out_name), cv2.VideoWriter_fourcc(*"avc1"), a.fps, (W, H))
    if not writer.isOpened():   # H.264를 못 쓰는 OpenCV면 예전 코덱으로
        writer = cv2.VideoWriter(str(out_dir / out_name), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, H))
    names = json.load(open(tls[0]))["names"]
    for f in title_card(names, a.fps, len(tls)):
        writer.write(f)
    total = 5.0
    for k, p in enumerate(tls, 1):
        tl = json.load(open(p))
        if tl.get("actual") is not None:
            for f in video_card(k, len(tls), tl["actual"], names, a.fps):
                writer.write(f)
            total += 2.0
        chip = f"Test {k} / {len(tls)}"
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
                draw(img, e, names, tl["verdict"], tl["actual"], chip)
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
            draw(img, e, names, tl["verdict"], tl["actual"], chip)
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
