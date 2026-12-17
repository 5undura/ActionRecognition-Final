"""
[8단계] 데모 영상 만들기 (맥북에서 실행, torch·mediapipe 필요 없음)

s7_final.py가 저장한 타임라인(results/final/<tag>/timeline/<영상>.json)을 읽어서
test 영상 위에 프레임마다 예측한 동작과 확률을 그리고, 영상들을 하나로 이어 붙인다.

화면에 그리는 것
  - 왼쪽 위 패널: 지금 1초 창의 예측과 클래스별 확률 막대 (서 있는 장면은 'Standing, not judged')
  - 오른쪽 위: 몇 번째 test 영상인지
  - 왼쪽 아래: 이 영상 전체 판정과 정답, 맞으면 초록 CORRECT / 틀리면 빨강 WRONG
  - 처음 5초: 제목·클래스 색·화면 읽는 법, 영상 사이 2초: 몇 번째 test 영상인지와 정답 (앞뒤로 서서히 밝아짐)
  - 글자는 Pillow로 저장소의 Inter 글꼴(assets/fonts, SIL OFL)을 쓴다
  - 영상 순서: 앞차기, 돌려차기, 돌개차기 순으로 모은다

길이: 데모는 1~3분이어야 해서, 긴 영상은 첫 발차기 2초 전부터 --max-sec 초만 쓴다.

사용: python s8_demo_overlay.py --tag final_cnn_raw_kimodo
결과: results/final/<tag>/demo.mp4 (원본 영상이 들어 있으므로 git에 올리지 않음)

--skeleton: 원본 영상 대신 저장소에 있는 test 키포인트(data/test_keypoints, 이미지 좌표)로
검은 화면에 2D 뼈대를 그린다. 영상을 받지 않고 저장소만으로 데모를 돌려 볼 때 쓴다.
결과: results/final/<tag>/demo_skeleton.mp4

--captures: 데모를 만들면서 보고서용 캡처 한 장(results/final/<tag>/demo_captures_video.png)도 저장한다.
맞힌 영상(AL09)에서 확신이 가장 높은 프레임, 근소하게 맞힌 영상(dGQu)에서 확률이 가장 엇갈린 프레임,
틀린 영상(f8G9)에서 틀린 클래스 확률이 가장 높은 프레임을 가로로 붙인다. 원본 영상이 들어 있으므로 git에 올리지 않는다.
--skeleton 과 같이 쓰면 뼈대 그림으로 demo_captures_skeleton.png 를 만든다 (영상이 없어 git에 올림).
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


# ---- 글꼴: 저장소에 넣어 둔 Inter (SIL OFL, assets/fonts) 를 Pillow로 그린다. 없으면 matplotlib의 DejaVu Sans
FONT_DIR = ROOT / "assets" / "fonts"
FONT_FILES = {"regular": "Inter-Regular.ttf", "medium": "Inter-Medium.ttf", "semibold": "Inter-SemiBold.ttf",
              "bold": "InterDisplay-Bold.ttf", "black": "InterDisplay-Black.ttf"}
_CACHE = {}


def font(size, weight="regular"):
    key = (size, weight)
    if key not in _CACHE:
        path = FONT_DIR / FONT_FILES[weight]
        if not path.exists():
            import matplotlib
            mpl = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
            path = mpl / ("DejaVuSans.ttf" if weight in ("regular", "medium") else "DejaVuSans-Bold.ttf")
        _CACHE[key] = ImageFont.truetype(str(path), size)
    return _CACHE[key]


def hexc(h, a=255):
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), a


# 화면 색 (RGB). 클래스 색은 보고서 그림과 같은 계열(파랑·주황·청록)을 조금 부드럽게
INK = hexc("F4F4F5")          # 본문 흰색
MUTED = hexc("9A9AA3")        # 보조 글자
FAINT = hexc("5B5B63")
PANEL = hexc("0B0B0E", 200)   # 반투명 검정 판
TRACK = hexc("FFFFFF", 38)
GREEN, RED = hexc("4ADE80"), hexc("F87171")
CLASS_HEX = {"front_kick": "6EA8FE", "roundhouse_kick": "FFA94D", "tornado_kick": "38D9A9"}


def ccol(name, a=255):
    return hexc(CLASS_HEX[name], a)


def tw(d, s, f, track=0):
    return d.textlength(s, font=f) + track * max(len(s) - 1, 0)


def spaced(d, xy, s, f, fill, track=2.0):
    """자간을 벌린 작은 대문자 라벨."""
    x, y = xy
    for ch in s:
        d.text((x, y), ch, font=f, fill=fill)
        x += d.textlength(ch, font=f) + track


def blend(img, layer):
    """RGBA 레이어(Pillow)를 BGR 프레임 위에 덮는다."""
    arr = np.asarray(layer).astype(np.float32)
    al = arr[..., 3:4] / 255.0
    img[:] = (img * (1 - al) + arr[..., [2, 1, 0]] * al).astype(np.uint8)


def shade(img):
    """위·아래 가장자리를 살짝 어둡게 해서 글자가 잘 보이게 (띠 대신 부드러운 그림자)."""
    y = np.arange(H)[:, None, None].astype(np.float32)
    k = 1 - 0.45 * np.clip(1 - y / 230, 0, 1) - 0.55 * np.clip((y - (H - 200)) / 200, 0, 1)
    img[:] = (img * k).astype(np.uint8)


def draw(img, entry, names, verdict, actual, chip=None):
    """프레임 위에: 왼쪽 위 = 지금 1초 창의 예측, 오른쪽 위 = 몇 번째 영상, 왼쪽 아래 = 영상 전체 판정."""
    shade(img)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    x0, y0, pw, ph = 32, 32, 400, 178
    d.rounded_rectangle((x0, y0, x0 + pw, y0 + ph), 14, fill=PANEL)
    spaced(d, (x0 + 22, y0 + 18), "PREDICTION  \u00b7  1 S WINDOW", font(12, "semibold"), MUTED)
    p = None if entry is None else entry["probs"]
    if entry is None:
        d.text((x0 + 22, y0 + 40), "Not judged", font=font(28, "semibold"), fill=MUTED)   # 30프레임 창에 안 들어간 프레임 (사람이 안 잡혔거나 구간 끝)
    elif entry["kick"]:
        top = int(np.argmax(p))
        d.ellipse((x0 + 22, y0 + 54, x0 + 34, y0 + 66), fill=ccol(names[top]))
        d.text((x0 + 44, y0 + 40), SHOW[names[top]], font=font(30, "bold"), fill=INK)
        pct = f"{p[top] * 100:.0f}%"
        d.text((x0 + pw - 22 - tw(d, pct, font(30, "bold")), y0 + 40), pct, font=font(30, "bold"), fill=ccol(names[top]))
    else:
        d.text((x0 + 22, y0 + 40), "Standing", font=font(30, "bold"), fill=MUTED)
        d.text((x0 + 22 + tw(d, "Standing", font(30, "bold")) + 12, y0 + 54), "not judged", font=font(16), fill=FAINT)
    for c, n in enumerate(names):
        y = y0 + 98 + c * 24
        d.text((x0 + 22, y), SHOW[n], font=font(14, "medium"), fill=MUTED)
        bx, bw = x0 + 150, 180
        d.rounded_rectangle((bx, y + 6, bx + bw, y + 11), 3, fill=TRACK)
        if p is not None and p[c] > 0.02:
            d.rounded_rectangle((bx, y + 6, bx + max(6, int(bw * p[c])), y + 11), 3,
                                    fill=ccol(n, 255 if entry["kick"] else 90))
        if p is not None:
            v = f"{p[c] * 100:.0f}"
            d.text((x0 + pw - 22 - tw(d, v, font(14, "medium")), y), v, font=font(14, "medium"), fill=MUTED)
    if chip:
        f = font(13, "semibold")
        cw = tw(d, chip, f, 2.0)
        spaced(d, (W - 36 - cw, 44), chip, f, INK)
    # 왼쪽 아래: 영상 전체 판정
    bx, by = 32, H - 116
    d.rounded_rectangle((bx, by, bx + 4, by + 84), 2, fill=ccol(verdict))
    spaced(d, (bx + 20, by), "VIDEO VERDICT", font(12, "semibold"), MUTED)
    d.text((bx + 20, by + 18), SHOW[verdict], font=font(34, "bold"), fill=INK)
    if actual is not None:
        ok = verdict == actual
        d.text((bx + 20, by + 62), f"Ground truth  {SHOW[actual]}", font=font(16), fill=MUTED)
        tag = "CORRECT" if ok else "WRONG"
        col = GREEN if ok else RED
        tx = bx + 20 + tw(d, SHOW[verdict], font(34, "bold")) + 16
        f = font(12, "bold")
        w = tw(d, tag, f, 1.5) + 22
        d.rounded_rectangle((tx, by + 28, tx + w, by + 52), 12, fill=col[:3] + (40,), outline=col, width=1)
        spaced(d, (tx + 11, by + 33), tag, f, col, 1.5)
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
    """거의 검은 배경 + 오른쪽 위에 아주 옅은 빛."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((xx - W * 0.85) / W) ** 2 + ((yy - H * 0.1) / H) ** 2)
    glow = np.clip(1 - r / 0.9, 0, 1)[..., None] ** 2
    base = np.array([12, 10, 10], np.float32)               # BGR
    tint = np.array([60, 34, 22], np.float32)               # 푸른 기운
    return (base + tint * glow).astype(np.uint8)


def fade(frames, fps, sec=0.5):
    """카드 앞뒤를 검은 화면에서 서서히 밝아지고 어두워지게."""
    n = max(1, int(sec * fps))
    out = []
    for i, f in enumerate(frames):
        k = min(1.0, (i + 1) / n, (len(frames) - i) / n)
        out.append((f * k).astype(np.uint8) if k < 1 else f)
    return out


def title_card(names, fps, n_videos):
    """처음 5초: 제목, 클래스, 화면 읽는 법."""
    base = background()
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    x = 112
    spaced(d, (x, 128), "AI & MACHINE LEARNING  \u00b7  FINAL PROJECT", font(14, "semibold"), MUTED, 2.5)
    d.text((x, 156), "Taekwondo Kick", font=font(84, "black"), fill=INK)
    d.text((x, 248), "Recognition", font=font(84, "black"), fill=FAINT)
    d.text((x, 364), f"MediaPipe 3D pose  \u2192  1D-CNN classifier,  evaluated on {n_videos} unseen test videos",
           font=font(20), fill=MUTED)
    d.line((x, 430, W - x, 430), fill=hexc("FFFFFF", 30), width=1)
    colw = (W - 2 * x) / len(names)
    for c, n in enumerate(names):
        cx = x + c * colw
        d.rectangle((cx, 458, cx + 28, 461), fill=ccol(n))
        spaced(d, (cx, 474), f"CLASS {c + 1}", font(12, "semibold"), FAINT)
        d.text((cx, 494), SHOW[n], font=font(28, "bold"), fill=INK)
    d.text((x, 590), "Top left: prediction for the current 1 s window.   Bottom left: verdict for the whole video.",
           font=font(15), fill=FAINT)
    d.text((x, 614), "A window is judged only while an ankle is raised above hip height minus 0.4 m.",
           font=font(15), fill=FAINT)
    blend(base, layer)
    return fade([base] * int(5 * fps), fps)


def video_card(k, n, actual, names, fps):
    """영상 사이 2초: 몇 번째 영상인지와 정답."""
    base = background()
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    x = 112
    big = f"{k:02d}"
    d.text((W - x - tw(d, big, font(300, "black")), 170), big, font=font(300, "black"), fill=hexc("FFFFFF", 16))
    spaced(d, (x, 300), f"TEST VIDEO {k:02d} / {n:02d}", font(14, "semibold"), MUTED, 2.5)
    d.text((x, 326), SHOW[actual], font=font(72, "black"), fill=ccol(actual))
    d.text((x, 420), "ground truth label", font=font(18), fill=FAINT)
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
    tls = sorted((json.load(open(p)) for p in (out_dir / "timeline").glob("*.json")),
                 key=lambda t: (order.get(t.get("actual"), 3), t["video"]))   # 클래스별로 모아 보여 준다
    if not tls:
        raise SystemExit(f"타임라인 없음: {out_dir / 'timeline'} (s7_final.py 또는 s89_predict.py 먼저)")

    def source(tl):   # 그릴 키포인트(--skeleton) 또는 원본 영상 경로
        src = tl.get("source") or ""
        if a.skeleton:
            return Path(src) if src.endswith(".npz") else ROOT / "data" / "test_keypoints" / str(tl["actual"]) / f"{tl['video']}.npz"
        return Path(src) if src and not src.endswith(".npz") else ROOT / "data" / "test_videos" / str(tl["actual"]) / f"{tl['video']}.mp4"

    kept = []
    for tl in tls:   # 파일이 없는 영상은 카드와 번호에서도 뺀다
        if source(tl).exists():
            kept.append(tl)
        else:
            print(f"[skip] {'키포인트' if a.skeleton else '영상'} 없음: {source(tl)}")
    if not kept:
        raise SystemExit("그릴 영상이 하나도 없음 (원본 영상이 없으면 --skeleton)")
    tls = kept
    out_name = "demo_skeleton.mp4" if a.skeleton else "demo.mp4"
    writer = cv2.VideoWriter(str(out_dir / out_name), cv2.VideoWriter_fourcc(*"avc1"), a.fps, (W, H))
    if not writer.isOpened():   # H.264를 못 쓰는 OpenCV면 예전 코덱으로
        writer = cv2.VideoWriter(str(out_dir / out_name), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, H))
    if not writer.isOpened():
        raise SystemExit("VideoWriter를 열 수 없음 (avc1, mp4v 둘 다 실패)")
    names = tls[0]["names"]
    for f in title_card(names, a.fps, len(tls)):
        writer.write(f)
    total = 5.0
    for k, tl in enumerate(tls, 1):
        if tl.get("actual") is not None:
            for f in video_card(k, len(tls), tl["actual"], names, a.fps):
                writer.write(f)
            total += 2.0
        chip = f"TEST {k:02d} / {len(tls):02d}"
        by_frame = {e["frame"]: e for e in tl["frames"]}
        kicks = [e["frame"] for e in tl["frames"] if e["kick"]]
        if a.skeleton:
            kp = source(tl)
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
        video = source(tl)
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        start = max(0, (kicks[0] if kicks else 0) - int(2 * fps))
        stop = start + int(a.max_sec * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        i, n, w = start, 0, 0
        while i < stop:
            ok, frame = cap.read()
            if not ok:
                break
            img = letterbox(frame)
            e = by_frame.get(i)
            draw(img, e, names, tl["verdict"], tl["actual"], chip)
            while w < round((n + 1) * a.fps / fps):   # 원본 fps가 a.fps와 달라도 재생 속도가 같게 프레임을 빼거나 겹쳐 씀
                writer.write(img)
                w += 1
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
    if key not in CAPTURE_ORDER or actual is None:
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
