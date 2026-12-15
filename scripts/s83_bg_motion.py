"""
[83단계] 영상의 배경 움직임(카메라 움직임)을 프레임마다 잰다 (계획: docs/mocap/mocap_cam_contact.md 2.1)

GEM-X와 같은 프레임(사람 상자 npz의 src_frames)마다 앞 프레임과의 배경 호모그래피를 구한다.
  가리개   사람 상자(가운데 기준 가로세로 1.3배) 밖. 앞 프레임과 이 프레임 상자를 둘 다 뺀다.
           상자가 없으면(--no-select) MediaPipe 33관절의 최소·최대 상자 (mp_body_boxes)
  기본     가로 640px 흑백에서 SIFT(최대 1500개) → 거리 비율 0.75 → RANSAC 호모그래피(3px). 인라이어 20개 이상이면 씀
  대신     Farneback 광류(가로 320px, s82_camera_flow와 같은 파라미터)의 배경 화소 x, y 중앙값 → 평행 이동
  실패     배경 화소가 화면의 10% 미만이면 bg_ok False, H = 단위 행렬
저장: bg_H (T,3,3) 앞 프레임 → 이 프레임 [원래 화소], bg_shift_pct (T,) 화면 9점(가로·세로 0.25/0.5/0.75)을 H로 옮긴 거리 평균을
      화면 가로 대비 %/초로 (실패 프레임 NaN, 첫 프레임은 둘째 값), bg_ok (T,), bg_method (T,) 0 실패 1 SIFT 2 Farneback,
      src_frames, size (가로, 세로), fps (src_frames 간격 기준)
이 파일은 MIT 라이선스로 새로 썼다. OpenCV(Apache-2.0)의 SIFT, RANSAC, Farneback만 쓴다.
사용
  영상 폴더:  python s83_bg_motion.py --videos <폴더> --boxes <s60 상자 폴더> --out <폴더>
  상자 없이:  python s83_bg_motion.py --videos <폴더> --mp-dir <MediaPipe npz 폴더> --out <폴더>   (영상과 같은 상대 경로)
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

SMALL_W, FLOW_W = 640, 320
ENLARGE, MIN_BG = 1.3, 0.10
SIFT_N, RATIO, RANSAC_PX, MIN_INLIERS = 1500, 0.75, 3.0, 20
GRID = (0.25, 0.5, 0.75)


def mask_from_boxes(shape, boxes, scale):
    """boxes: 이 프레임에서 뺄 상자들 [(x0,y0,x1,y1) 원래 화소]. 반환 uint8 가리개 (배경 255)"""
    m = np.full(shape, 255, np.uint8)
    for b in boxes:
        if b is None or not np.all(np.isfinite(b)):
            continue
        x0, y0, x1, y1 = np.asarray(b, np.float64) * scale
        cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 * ENLARGE, (y1 - y0) / 2 * ENLARGE
        m[max(0, int(cy - hh)):max(0, int(cy + hh) + 1), max(0, int(cx - hw)):max(0, int(cx + hw) + 1)] = 0
    return m


def shift_pct(H, W, Hh, fps):
    pts = np.array([[gx * W, gy * Hh] for gx in GRID for gy in GRID])
    q = np.c_[pts, np.ones(len(pts))] @ H.T
    q = q[:, :2] / q[:, 2:3]
    return float(np.linalg.norm(q - pts, axis=1).mean() / W * 100 * fps)


def sift_h(sift, g0, g1, m0, m1):
    k0, d0 = sift.detectAndCompute(g0, m0)
    k1, d1 = sift.detectAndCompute(g1, m1)
    if d0 is None or d1 is None or len(k0) < MIN_INLIERS or len(k1) < MIN_INLIERS:
        return None, 0
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d0, d1, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
    if len(good) < MIN_INLIERS:
        return None, len(good)
    a = np.float32([k0[m.queryIdx].pt for m in good])
    b = np.float32([k1[m.trainIdx].pt for m in good])
    H, inl = cv2.findHomography(a, b, cv2.RANSAC, RANSAC_PX)
    if H is None or inl is None or int(inl.sum()) < MIN_INLIERS:
        return None, 0 if inl is None else int(inl.sum())
    return H, int(inl.sum())


def flow_shift(f0, f1, mask):
    """Farneback 배경 광류 중앙값 [이 화면 화소]. 배경이 모자라면 None"""
    fl = cv2.calcOpticalFlowFarneback(f0, f1, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    m = mask > 0
    if m.sum() < MIN_BG * m.size:
        return None
    return np.median(fl[m], axis=0)


def measure(video, src_frames, boxes=None):
    """video: 영상 경로, src_frames: (T,) 쓸 원본 프레임 번호(오름차순), boxes: (T,4) 같은 프레임의 사람 상자 또는 None"""
    src_frames = np.asarray(src_frames, int)
    want = {int(f): i for i, f in enumerate(src_frames)}
    T = len(src_frames)
    cap = cv2.VideoCapture(str(video))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sift = cv2.SIFT_create(nfeatures=SIFT_N)
    Hs = np.repeat(np.eye(3)[None], T, 0)
    shift = np.full(T, np.nan)
    ok = np.zeros(T, bool)
    method = np.zeros(T, np.int8)
    inliers = np.zeros(T, int)
    prev, i, size = None, 0, None
    last = int(src_frames.max()) if T else -1
    while i <= last:
        r, bgr = cap.read()
        if not r:
            break
        j = want.get(i)
        i += 1
        if j is None:
            continue
        Hh, W = bgr.shape[:2]
        size = (W, Hh)
        s, sf = SMALL_W / W, FLOW_W / W
        g = cv2.cvtColor(cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        gf = cv2.cvtColor(cv2.resize(bgr, None, fx=sf, fy=sf, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        cur = dict(j=j, g=g, gf=gf, box=None if boxes is None else boxes[j])
        if prev is not None and prev["j"] == j - 1:
            bx = [prev["box"], cur["box"]]
            m0 = mask_from_boxes(g.shape, bx, s)
            H, n = sift_h(sift, prev["g"], g, m0, m0)
            inliers[j] = n
            if H is not None:
                S = np.diag([s, s, 1.0])
                Hs[j] = np.linalg.inv(S) @ H @ S
                method[j], ok[j] = 1, True
            else:
                d = flow_shift(prev["gf"], gf, mask_from_boxes(gf.shape, bx, sf))
                if d is not None:
                    Hs[j] = np.array([[1, 0, d[0] / sf], [0, 1, d[1] / sf], [0, 0, 1.0]])
                    method[j], ok[j] = 2, True
        prev = cur
    cap.release()
    step = float(np.median(np.diff(src_frames))) if T > 1 else 1.0
    fps = src_fps / step
    if size is not None:
        for j in range(1, T):
            if ok[j]:
                Hs[j] /= Hs[j][2, 2]
                shift[j] = shift_pct(Hs[j], size[0], size[1], fps)
    ok[0], method[0] = (ok[1], method[1]) if T > 1 else (True, 0)
    shift[0] = shift[1] if T > 1 else 0.0
    return dict(bg_H=Hs.astype(np.float64), bg_shift_pct=shift, bg_ok=ok, bg_method=method, bg_inliers=inliers,
                src_frames=src_frames, size=np.asarray(size if size else (0, 0)), fps=float(fps), read_frames=int(i))


def mp_body_boxes(mp_npz, src_frames):
    """MediaPipe 33관절 최소·최대 상자 (T,4). 검출 안 된 프레임은 앞뒤로 보간. src_frames로 맞춘다"""
    z = np.load(mp_npz, allow_pickle=True)
    img = np.asarray(z["image"], np.float64)[..., :2]
    det = np.zeros(len(img), bool)
    if len(z["data"]):
        det[np.unique(z["data"][:, 0]).astype(int).clip(0, len(img) - 1)] = True
    if "src_frames" in z.files:
        idx = np.clip(np.searchsorted(z["src_frames"], src_frames), 0, len(img) - 1)
        good = det[idx] & (np.asarray(z["src_frames"])[idx] == src_frames)
    else:
        idx = np.clip(np.arange(len(src_frames)), 0, len(img) - 1)
        good = det[idx]
    b = np.concatenate([img[idx].min(1), img[idx].max(1)], 1)
    t = np.arange(len(src_frames))
    if good.sum() == 0:
        return None
    for c in range(4):
        b[:, c] = np.interp(t, t[good], b[good, c])
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boxes", default=None, help="s60 상자 폴더 (영상과 같은 상대 경로 .npz, src_frames 사용)")
    ap.add_argument("--mp-dir", default=None, help="상자 대신 MediaPipe 몸 상자 (src_frames도 여기서)")
    ap.add_argument("--step", type=int, default=None, help="--mp-dir 에 src_frames가 없을 때 프레임 간격")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    root, out = Path(a.videos), Path(a.out)
    rows = []
    for v in sorted(root.rglob("*.mp4")):
        rel = v.relative_to(root).with_suffix(".npz")
        dst = out / rel
        if dst.exists() and not a.overwrite:
            continue
        t0 = time.time()
        if a.boxes:
            bp = Path(a.boxes) / rel
            if not bp.exists():
                print(f"[없음] 상자 {bp}", flush=True)
                continue
            b = np.load(bp, allow_pickle=True)
            src, boxes = np.asarray(b["src_frames"], int), np.asarray(b["boxes_xyxy"], np.float64)
        else:
            mp = Path(a.mp_dir) / rel
            z = np.load(mp, allow_pickle=True)
            if "src_frames" in z.files:
                src = np.asarray(z["src_frames"], int)
            else:
                src = np.arange(len(z["image"])) * (a.step or 1)
            boxes = mp_body_boxes(mp, src)
        r = measure(v, src, boxes)
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst, **r, box_source=np.asarray("s60" if a.boxes else "mediapipe"))
        s = r["bg_shift_pct"]
        row = dict(video=str(rel), frames=len(src), ok=float(r["bg_ok"].mean()), sift=float((r["bg_method"] == 1).mean()),
                   farneback=float((r["bg_method"] == 2).mean()), shift_median=float(np.nanmedian(s)) if np.isfinite(s).any() else None,
                   seconds=round(time.time() - t0, 1))
        rows.append(row)
        print(f"[bg] {rel}: SIFT {row['sift']:.0%} Farneback {row['farneback']:.0%} 이동 중앙값 {row['shift_median']} %/s ({row['seconds']}s)", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "bg_motion_log.json", "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
