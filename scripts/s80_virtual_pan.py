"""
[80단계] 고정 카메라 AIST++ 영상에서 움직이는 창을 잘라 '움직이는 카메라' 영상을 만든다 (계획: docs/mocap/mocap_camera.md 세트 B)

원본 c01 영상(1920×1080, 60fps)의 프레임마다 창을 잘라 1280×720 60fps 영상으로 쓴다. 프레임 수와 프레임 번호가 원본과 같아서
정답(data/aist_gt)과 MediaPipe(data/aist_keypoints/fps30)의 프레임 맞추기가 그대로 된다.
  사람 상자: 정답 3D 관절 17개를 정답 카메라로 투영한 상자 + 위 15%(머리), 아래 5%, 옆 10% (키 기준)
  pan  : 창 1280×720 고정. 세로 위치는 시퀀스마다 고정(상자 세로 중심의 중앙값, 화면 안).
         가로 x0(t) = (상자 가로 중심을 1초 가우시안으로 다듬은 것 − 640) + 200px × s(t),
         s(t) = 주기 2~6초 사인 3개(무작위 위상)의 합을 최대 절댓값 1로. 상자가 창 안, 창이 화면 안에 들게 자르고
         0.25초 가우시안으로 다시 다듬고 다시 자른다.
  zoom : 창 가로 w(t) = w_lo + (1920 − w_lo)(0.5 + 0.5 s2(t)), s2 = 주기 3~8초 사인 3개, w_lo = max(1152, 상자 높이 최대 × 1.1 × 16/9),
         세로 = w × 9/16. 창 가운데는 1초로 다듬은 상자 가운데, 화면 안으로 자른다. 잘라낸 창을 1280×720으로 줄인다(INTER_AREA).
  시드: numpy default_rng([--seed-base + 시퀀스 번호, 종류(pan 0, zoom 1)]). --seed-base 기본 0 (docs/mocap/mocap_camera.md 세트 B와 같음),
        docs/mocap/mocap_cam_contact.md 판정 세트(AIST++ 새 30, --gt-dir data/aist_gt_new)는 100
출력: <out>/<종류>/<c01 이름>.mp4 (영상, 저장소에 안 올림), <out>/<종류>/<c01 이름>_crop.npz
      (x0, y0, w, h: 원본 프레임마다 실제로 자른 창 [px], inside: 상자가 창 안에 다 든 프레임, K, dist, src_fps, seed)
사용 (OpenCV, SciPy, imageio-ffmpeg가 있는 환경, 예: gemx_env):
  python s80_virtual_pan.py --videos C:/3DMoCap/cam_work/aist --out C:/3DMoCap/cam_work/virtual
  --kinds pan zoom, --only 이름 일부
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

REPO = Path(__file__).resolve().parent.parent
GT_DIR = REPO / "data" / "aist_gt"
OUT_W, OUT_H = 1280, 720
KINDS = {"pan": 0, "zoom": 1}


def project(Xc, K, dist):
    """s17_gt_eval.project와 같다 (왜곡은 첫 계수만). Xc: 카메라 좌표 [cm]"""
    x, y = Xc[..., 0] / Xc[..., 2], Xc[..., 1] / Xc[..., 2]
    f = 1 + dist[0] * (x * x + y * y)
    return np.stack([K[0, 0] * x * f + K[0, 2], K[1, 1] * y * f + K[1, 2]], -1)


def person_boxes(g, n_frames, src_fps):
    """원본 영상 프레임마다 사람 상자 (x0, y0, x1, y1). 정답 프레임은 s22.evaluate와 같이 round(i × 60 / src_fps)"""
    uv = project(g["kp3d"].astype(np.float64) @ g["R"].T + g["t"], g["K"], g["dist"])
    lo, hi = np.nanmin(uv, 1), np.nanmax(uv, 1)
    ok = np.isfinite(lo).all(1) & np.isfinite(hi).all(1)
    idx = np.arange(len(uv))
    for a in (lo, hi):                                                   # 정답이 빈 프레임은 앞뒤로 잇는다
        for k in range(2):
            a[:, k] = np.interp(idx, idx[ok], a[ok, k])
    hgt = hi[:, 1] - lo[:, 1]
    box = np.stack([lo[:, 0] - 0.10 * hgt, lo[:, 1] - 0.15 * hgt, hi[:, 0] + 0.10 * hgt, hi[:, 1] + 0.05 * hgt], 1)
    gi = np.minimum(np.round(np.arange(n_frames) * 60.0 / src_fps).astype(int), len(box) - 1)
    return box[gi]


def wave(rng, n, fps, periods):
    """주기 periods 범위에서 고른 사인 3개의 합, 최대 절댓값 1"""
    t = np.arange(n) / fps
    s = sum(np.sin(2 * np.pi * t / rng.uniform(*periods) + rng.uniform(0, 2 * np.pi)) for _ in range(3))
    return s / np.abs(s).max()


def pan_path(box, fps, rng, W, H):
    n = len(box)
    cx, cy = (box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2
    y0 = float(np.clip(np.median(cy) - OUT_H / 2, 0, H - OUT_H))
    x0 = gaussian_filter1d(cx, fps, mode="nearest") - OUT_W / 2 + 200.0 * wave(rng, n, fps, (2.0, 6.0))

    def clip(x):
        lo = np.maximum(box[:, 2] - OUT_W, 0.0)                         # 상자 오른쪽이 창 안
        hi = np.minimum(box[:, 0], W - OUT_W)                           # 상자 왼쪽이 창 안
        hi = np.maximum(hi, lo)                                         # 상자가 창보다 넓으면 왼쪽 기준
        return np.clip(x, lo, hi)

    x0 = clip(gaussian_filter1d(clip(x0), 0.25 * fps, mode="nearest"))
    w = np.full(n, float(OUT_W))
    return x0, np.full(n, y0), w, w * OUT_H / OUT_W


def zoom_path(box, fps, rng, W, H):
    n = len(box)
    w_lo = max(1152.0, float((box[:, 3] - box[:, 1]).max()) * 1.1 * 16 / 9)
    w_lo = min(w_lo, float(W))
    w = w_lo + (W - w_lo) * (0.5 + 0.5 * wave(rng, n, fps, (3.0, 8.0)))
    h = w * OUT_H / OUT_W
    cx = gaussian_filter1d((box[:, 0] + box[:, 2]) / 2, fps, mode="nearest")
    cy = gaussian_filter1d((box[:, 1] + box[:, 3]) / 2, fps, mode="nearest")
    x0 = np.clip(cx - w / 2, 0, W - w)
    y0 = np.clip(cy - h / 2, 0, H - h)
    return x0, y0, w, h


def make(video, kind, seq_index, out_dir, gt_dir=GT_DIR, seed_base=0):
    import imageio_ffmpeg
    seq = video.stem.replace("_c01_", "_cAll_")
    g = np.load(Path(gt_dir) / f"{seq}.npz")
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    seed = [seed_base + seq_index, KINDS[kind]]
    rng = np.random.default_rng(seed)
    box = person_boxes(g, n, fps)
    x0, y0, w, h = (pan_path if kind == "pan" else zoom_path)(box, fps, rng, W, H)
    xi, yi = np.round(x0).astype(int), np.round(y0).astype(int)        # 실제로 자르는 정수 창
    wi = np.round(w).astype(int)
    hi = np.round(wi * OUT_H / OUT_W).astype(int)
    xi, yi = np.clip(xi, 0, W - wi), np.clip(yi, 0, H - hi)
    inside = (box[:, 0] >= xi) & (box[:, 2] <= xi + wi) & (box[:, 1] >= yi) & (box[:, 3] <= yi + hi)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / video.name
    writer = imageio_ffmpeg.write_frames(str(dst), (OUT_W, OUT_H), fps=fps, codec="libx264", pix_fmt_in="rgb24",
                                         output_params=["-crf", "17"], macro_block_size=1)
    writer.send(None)
    i = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        k = min(i, n - 1)
        crop = bgr[yi[k]:yi[k] + hi[k], xi[k]:xi[k] + wi[k]]
        if crop.shape[1] != OUT_W:
            crop = cv2.resize(crop, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
        writer.send(np.ascontiguousarray(crop[:, :, ::-1]))
        i += 1
    writer.close()
    cap.release()
    if i != n:
        raise SystemExit(f"{video.name}: 읽은 프레임 {i}, 헤더 {n}")
    np.savez(out_dir / f"{video.stem}_crop.npz", x0=xi.astype(np.float32), y0=yi.astype(np.float32), w=wi.astype(np.float32),
             h=hi.astype(np.float32), inside=inside, K=g["K"], dist=g["dist"], src_fps=float(fps), size=np.asarray([W, H]),
             seed=np.asarray(seed), kind=np.asarray(kind))
    pan_speed = np.abs(np.diff(xi + wi / 2)) * fps                     # 창 가운데의 가로 속도 [px/s] (원본 화소)
    return dict(video=video.name, kind=kind, frames=n, inside=float(inside.mean()), pan_speed_p95_px_s=float(np.percentile(pan_speed, 95)),
                x_range_px=float((xi + wi / 2).max() - (xi + wi / 2).min()), zoom_range=[float(W / wi.max()), float(W / wi.min())])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, help="원본 c01 영상 폴더 (s16으로 받음)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kinds", nargs="+", default=list(KINDS), choices=list(KINDS))
    ap.add_argument("--only", default=None)
    ap.add_argument("--gt-dir", default=str(GT_DIR), help="정답 폴더 (subset.txt와 시퀀스 npz)")
    ap.add_argument("--seed-base", type=int, default=0)
    a = ap.parse_args()
    seqs = (Path(a.gt_dir) / "subset.txt").read_text().split()
    rows = []
    for kind in a.kinds:
        for i, seq in enumerate(seqs):
            video = Path(a.videos) / (seq.replace("_cAll_", "_c01_") + ".mp4")
            if a.only and a.only not in video.name:
                continue
            r = make(video, kind, i, Path(a.out) / kind, a.gt_dir, a.seed_base)
            rows.append(r)
            print(f"[{kind}] {video.name}: 상자가 창 안 {r['inside']:.1%}, 창 가로 이동 {r['x_range_px']:.0f}px, "
                  f"배율 {r['zoom_range'][0]:.2f}~{r['zoom_range'][1]:.2f}", flush=True)
    json.dump(rows, open(Path(a.out) / "virtual_pan.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
