"""
[20단계] 2뷰 상한: 두 번째 카메라(c02)를 더해 삼각측량하면 관절 좌표가 얼마나 정확해지는지 (실험 D)

왜: 깊이 지도(s21)가 두 번째 카메라를 대신할 수 있는지 보려면, '진짜 카메라가 2대였다면'의 숫자가 먼저 필요하다.
    AIST++는 9대 카메라로 찍었으므로 c01 옆의 c02 영상에도 MediaPipe를 돌리고, 공개된 카메라 파라미터로 두 화면의 2D 점을
    삼각측량하면 그 상한을 잴 수 있다.

하는 일
  1. 주석과 카메라 파라미터(s16과 같은 파일)를 받고, c02 영상을 data/gt_aist/videos/ 에 받는다 (저장소에 안 올림)
  2. s16과 같은 MediaPipe 설정으로 c02 영상에서 30fps 관절 좌표를 뽑는다             → data/aist_keypoints_c02/fps30/<시퀀스>.npz
  3. c01과 c02의 2D 점(왜곡 보정)을 DLT로 삼각측량한다. 각 화면의 식은 visibility로 가중 → data/aist_two_view/fps30/<시퀀스>.npz
     c02에서 검출이 안 된 프레임은 비워 두고(NaN), 평가할 때 c01 원본으로 채운다.
  4. 확인: 정답을 c02 화면에 투영한 점과 c02 MediaPipe 2D의 거리(시간을 ±3 정답 프레임 밀어 가며), 삼각측량한 점의 재투영 거리

평가 함수(prepare, measure, aggregate)는 s21_depth_probe.py가 불러 쓴다. 지표는 s17_gt_eval.py의 함수를 그대로 쓴다.
최종 표(원본, GVHMR, 2뷰, 깊이 보정)는 s21이 만든다. 이 스크립트를 혼자 돌리면 2뷰와 원본·GVHMR만 화면에 찍는다.

사용: python s20_two_view.py                 # 받기 + c02 추출 + 삼각측량 + 간단한 결과
      python s20_two_view.py --workers 6     # MediaPipe를 프로세스 6개로 나눠 돌림
"""
import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import motion_post as pp
import s16_gt_fetch_aist as s16
import s17_gt_eval as s17
from common import DATA_DIR

CAM2 = "c02"
FLIP = np.array([1.0, -1.0, 1.0])


# ------------------------------------------------------------------ 받기와 추출
def camera(raw_dir, seq, name):
    """AIST 카메라 파라미터 (K, 왜곡 5개, R, t[cm])"""
    mapping = dict(line.split() for line in (raw_dir / "cameras" / "mapping.txt").read_text().splitlines() if line.strip())
    cams = json.loads((raw_dir / "cameras" / f"{mapping[seq]}.json").read_text())
    c = next(c for c in cams if c["name"] == name)
    return dict(K=np.asarray(c["matrix"], float), dist=np.asarray(c["distortions"], float),
                R=s16.rodrigues(np.asarray(c["rotation"], float)), t=np.asarray(c["translation"], float), setting=mapping[seq])


def video_path(raw_dir, seq, cam):
    return raw_dir / "videos" / (seq.replace("cAll", cam) + ".mp4")


def extract_one(args):
    seq, raw_dir, out_dir, step = args
    out = out_dir / f"{seq}.npz"
    if out.exists():
        return seq, "skip", 0.0
    video = video_path(raw_dir, seq, CAM2)
    s16.download(s16.VIDEO_URL + video.name, video)
    t0 = time.time()
    st = s16.extract(video, step)
    np.savez_compressed(out, **st)
    return seq, f"{st['total_frames']} frames, 검출 {len(np.unique(st['data'][:, 0])) / max(st['total_frames'], 1) * 100:.0f}%", time.time() - t0


# ------------------------------------------------------------------ 삼각측량
def undistort(px, cam):
    """화면 px (N,2) → 정규화 좌표 (N,2). OpenCV 왜곡 모델 전체(k1,k2,p1,p2,k3)"""
    import cv2
    return cv2.undistortPoints(px.reshape(-1, 1, 2).astype(np.float64), cam["K"], cam["dist"]).reshape(-1, 2)


def triangulate(img1, img2, cam1, cam2):
    """img: (T,33,4) [x px, y px, z, visibility]. 두 화면 모두 값이 있는 점만 DLT. 반환 (T,33,3) 세계 좌표 cm (없는 점 NaN)"""
    T = img1.shape[0]
    out = np.full((T, 33, 3), np.nan)
    ok = np.isfinite(img1[..., 0]) & np.isfinite(img2[..., 0])
    if not ok.any():
        return out
    rows = []
    for img, cam in ((img1, cam1), (img2, cam2)):
        xy = undistort(img[ok][:, :2], cam)
        w = np.clip(img[ok][:, 3], 0.05, 1.0)[:, None]
        P = np.hstack([cam["R"], cam["t"][:, None]])
        rows += [w * (xy[:, :1] * P[2] - P[0]), w * (xy[:, 1:] * P[2] - P[1])]
    A = np.stack(rows, 1)                                   # (N,4,4)
    _, _, Vt = np.linalg.svd(A)
    X = Vt[:, -1]
    out[ok] = X[:, :3] / X[:, 3:]
    return out


def reproject(Xw, cam):
    import cv2
    m = np.isfinite(Xw[..., 0])
    px = np.full(Xw.shape[:-1] + (2,), np.nan)
    if m.any():
        rv, _ = cv2.Rodrigues(cam["R"])
        p, _ = cv2.projectPoints(Xw[m].reshape(-1, 1, 3), rv, cam["t"], cam["K"], cam["dist"])
        px[m] = p.reshape(-1, 2)
    return px


def build_two_view(seq, data, raw_dir):
    """c01 MediaPipe(실험 C 파일)와 c02 MediaPipe를 같은 원본 프레임끼리 맞춰 삼각측량"""
    z1 = np.load(data / "aist_keypoints" / "fps30" / f"{seq}.npz", allow_pickle=True)
    z2 = np.load(data / "aist_keypoints_c02" / "fps30" / f"{seq}.npz", allow_pickle=True)
    c1, c2 = camera(raw_dir, seq, s16.CAMERA), camera(raw_dir, seq, CAM2)
    src1, src2 = z1["src_frames"], z2["src_frames"]
    pos = np.clip(np.searchsorted(src2, src1), 0, len(src2) - 1)
    has = src2[pos] == src1
    img2 = np.where(has[:, None, None], z2["image"][pos], np.nan)
    img1 = z1["image"].astype(np.float64)
    Xw = triangulate(img1, img2.astype(np.float64), c1, c2)
    err = {}
    for name, img, cam in (("c01", img1, c1), ("c02", img2, c2)):
        px = reproject(Xw, cam)
        d = np.linalg.norm(px[:, s17.COCO2MP][:, s17.BODY] - img[:, s17.COCO2MP][:, s17.BODY, :2], axis=2)
        err[name] = float(np.nanmedian(d))
    # 정답의 c01 카메라 좌표와 같은 방향·단위로 (y 뒤집기, m)
    Xc = (Xw @ c1["R"].T + c1["t"]) * FLIP / 100.0
    det2 = np.isfinite(img2[:, 0, 0])
    np.savez_compressed(data / "aist_two_view" / "fps30" / f"{seq}.npz", cam_c01=Xc.astype(np.float32), world_cm=Xw.astype(np.float32),
                        src_frames=src1, det_c02=det2, reproj_px=json.dumps(err), setting=c1["setting"])
    return err, float(det2.mean())


def c02_sync_check(seq, data, raw_dir):
    """정답을 c02 화면에 투영한 점과 c02 MediaPipe 2D의 거리 중앙값 [px], 정답 시간을 −3~+3 프레임 밀어 가며 (s17과 같은 방식)"""
    z2 = np.load(data / "aist_keypoints_c02" / "fps30" / f"{seq}.npz", allow_pickle=True)
    g = np.load(data / "aist_gt" / f"{seq}.npz", allow_pickle=True)["kp3d"].astype(np.float64)
    cam = camera(raw_dir, seq, CAM2)
    img = z2["image"][:, s17.COCO2MP, :2].astype(np.float64)
    gi = np.round(z2["src_frames"] * 60.0 / float(z2["src_fps"])).astype(int)
    m = np.isfinite(img[:, 0, 0]) & (gi < len(g))
    out = {}
    for lag in range(-3, 4):
        j = np.clip(gi[m] + lag, 0, len(g) - 1)
        px = s17.project(g[j] @ cam["R"].T + cam["t"], cam["K"], cam["dist"])
        out[lag] = float(np.nanmedian(np.linalg.norm(px[:, s17.BODY] - img[m][:, s17.BODY], axis=2)))
    return out


# ------------------------------------------------------------------ 평가 (s17과 같은 프레임·지표)
def prepare(seq, data, with_hmr=True):
    """s17.evaluate_sequence 앞부분과 같은 시간 맞춤·정답 변환. 비교 대상은 이 ctx의 시간축(t)에 맞춘 (T,33,3)로 넣는다"""
    kp_dir, gt_dir = data / "aist_keypoints" / "fps30", data / "aist_gt"
    hmr_dir = data / "aist_keypoints_gvhmr" / "fps30" if with_hmr else None
    d = s17.load_sequence(seq, kp_dir, gt_dir, hmr_dir)
    fps, frames = d["fps"], d["frames"]
    t = np.arange(frames.min(), frames.max() + 1)
    gi = np.round(d["src_frames"][t] * 60.0 / d["src_fps"]).astype(int)
    keep = gi < len(d["gt"])
    t, gi = t[keep], gi[keep]
    det = np.isin(t, frames)
    g_cam = s17.centered((d["gt"][gi] @ d["R"].T + d["t"]) * FLIP / 100.0)
    sig = s17.gt_signals(d)
    acc_g = np.zeros_like(g_cam)
    acc_g[1:-1] = (g_cam[2:] - 2 * g_cam[1:-1] + g_cam[:-2]) * fps ** 2
    _, raw, _, _ = pp.fill_gaps(frames, d["world"], d["image"])
    ctx = dict(seq=seq, d=d, fps=fps, t=t, gi=gi, keep=keep, det=det, g_cam=g_cam, acc_g=acc_g, raw=raw[keep],
               image=d["image"][t], ankle_speed=sig["ankle_speed"][gi], yaw_rate=sig["yaw_rate"][gi])
    if d["hmr"] is not None:
        h = d["hmr"]
        pos = np.clip(np.searchsorted(h["src_frames"], d["src_frames"][t]), 0, len(h["src_frames"]) - 1)
        ctx["hmr"] = h["world"][pos]
        ctx["hmr_has"] = h["src_frames"][pos] == d["src_frames"][t]
    return ctx


def measure(ctx, seq33, m):
    """s17.evaluate_sequence 안의 measure와 같은 계산. m: 평가할 프레임. 반환: 시퀀스 값, 프레임별 값(평가 안 한 프레임은 NaN)"""
    g_cam, fps = ctx["g_cam"], ctx["fps"]
    B = s17.BODY
    p = s17.centered(seq33[:, s17.COCO2MP])
    fr = {"mpjpe_cam": np.linalg.norm(p[:, B] - g_cam[:, B], axis=2).mean(1) * 1000}
    pm = np.nan_to_num(p)
    aligned, scale = s17.procrustes(pm[:, B], g_cam[:, B])
    fr["pa_mpjpe"] = np.linalg.norm(aligned - g_cam[:, B], axis=2).mean(1) * 1000
    for key, triples in s17.ANGLES.items():
        fr[f"ang_{key}"] = np.mean([np.abs(s17.joint_angle(p, *tr) - s17.joint_angle(g_cam, *tr)) for tr in triples], axis=0)
    fr = {k: np.where(m, x, np.nan) for k, x in fr.items()}
    ok3 = m.copy()
    ok3[1:] &= m[:-1]
    ok3[:-1] &= m[1:]
    ok3[[0, -1]] = False
    acc_p = np.zeros_like(p)
    acc_p[1:-1] = (p[2:] - 2 * p[1:-1] + p[:-2]) * fps ** 2
    corr = [float(np.corrcoef(p[m][:, B, c].ravel(), g_cam[m][:, B, c].ravel())[0, 1]) for c in range(3)]
    v = dict(n_eval=int(m.sum()), bone_cv=s17.bone_cv(p[m]), scale=float(np.median(scale[m])),
             accel=float(np.linalg.norm(acc_p[ok3][:, B] - ctx["acc_g"][ok3][:, B], axis=2).mean()),
             corr_x=corr[0], corr_y=corr[1], corr_z=corr[2])
    return v, fr


def base_candidates(ctx):
    """원본과 GVHMR (실험 C, H-C와 같은 프레임)"""
    out = {"raw": (ctx["raw"], ctx["det"])}
    if "hmr" in ctx:
        out["gvhmr"] = (ctx["hmr"], ctx["det"] & ctx["hmr_has"])
    return out


def two_view_candidates(ctx, data):
    """2뷰: c02가 없는 프레임은 c01 원본으로 채운 것(주 결과)과, 두 화면 모두 검출된 프레임만 본 것"""
    z = np.load(data / "aist_two_view" / "fps30" / f"{ctx['seq']}.npz", allow_pickle=True)
    d = ctx["d"]
    pos = np.clip(np.searchsorted(z["src_frames"], d["src_frames"][ctx["t"]]), 0, len(z["src_frames"]) - 1)
    X = z["cam_c01"][pos].astype(np.float64)
    both = ctx["det"] & np.isfinite(X[:, s17.COCO2MP][:, s17.BODY]).all((1, 2))
    filled = np.where(both[:, None, None], X, ctx["raw"])
    ctx["two_view_filled"] = int((ctx["det"] & ~both).sum())
    return {"two_view": (filled, ctx["det"]), "two_view_both": (np.where(both[:, None, None], X, 0.0), both)}


def aggregate(results, frames, names, base_pairs):
    """results: 시퀀스 → 이름 → (시퀀스 값, 프레임별 값). 구간 기준값은 원본이 평가된 전체 프레임에서 한 번 (s17과 같음).
    base_pairs: [(기준, 바꾼 것)] 짝 비교 목록. 반환: 시퀀스별 표와 묶음별 평균·짝 비교"""
    pool = lambda key: np.concatenate([frames[s][key][frames[s]["det"]] for s in frames])   # noqa: E731
    thr = dict(fast=float(np.percentile(pool("ankle_speed"), 80)), rot=float(np.percentile(pool("yaw_rate"), 80)))
    per_seq = {}
    for seq, res in results.items():
        f = frames[seq]
        masks = dict(all=f["det"], fast=f["det"] & (f["ankle_speed"] >= thr["fast"]), rot=f["det"] & (f["yaw_rate"] >= thr["rot"]))
        per_seq[seq] = {}
        for name, (v, fr) in res.items():
            v = dict(v)
            for key, x in fr.items():
                for sname, msk in masks.items():
                    y = x[msk]
                    y = y[np.isfinite(y)]
                    v[f"{key}_{sname}"] = float(y.mean()) if len(y) >= s17.MIN_SEG_FRAMES else None
            per_seq[seq][name] = v
    keys = [f"{k}_{s}" for k in ["mpjpe_cam", "pa_mpjpe"] for s in s17.SEGMENTS] + \
           ["ang_knee_all", "ang_hip_all", "ang_elbow_all", "bone_cv", "accel", "corr_z", "scale"]
    ok = sorted(per_seq)
    groups = dict(all=ok, gBR=[s for s in ok if s.startswith("gBR")], other=[s for s in ok if not s.startswith("gBR")])
    col = lambda seqs, n, k: {s: per_seq[s][n].get(k) for s in seqs if n in per_seq[s]}   # noqa: E731

    def mean(dct):
        x = [v for v in dct.values() if v is not None]
        return float(np.mean(x)) if x else None

    summary = {}
    for gname, seqs in groups.items():
        g = dict(n=len(seqs), means={n: {k: mean(col(seqs, n, k)) for k in keys} for n in names}, paired={})
        for a, b in base_pairs:
            g["paired"][f"{b}-{a}"] = {k: s17.paired(col(seqs, a, k), col(seqs, b, k)) for k in keys}
        summary[gname] = g
    return dict(thresholds=thr, per_seq=per_seq, summary=summary)


def frame_info(ctx):
    return dict(det=ctx["det"], ankle_speed=ctx["ankle_speed"], yaw_rate=ctx["yaw_rate"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    data = Path(a.data_dir)
    raw_dir = data / "gt_aist"
    for sub in ("aist_keypoints_c02/fps30", "aist_two_view/fps30"):
        (data / sub).mkdir(parents=True, exist_ok=True)
    s16.fetch_annotations(raw_dir)
    subset = (data / "aist_gt" / "subset.txt").read_text().split()

    t0 = time.time()
    with Pool(a.workers) as pool:
        for seq, msg, sec in pool.imap_unordered(extract_one, [(s, raw_dir, data / "aist_keypoints_c02" / "fps30", 2) for s in subset]):
            print(f"[c02] {seq}: {msg} {sec:.0f}s", flush=True)
    t_extract = time.time() - t0

    info = {}
    for seq in subset:
        err, cov = build_two_view(seq, data, raw_dir)
        info[seq] = dict(reproj_px=err, c02_detected=cov, sync_px=c02_sync_check(seq, data, raw_dir))
        print(f"[2뷰] {seq}: 재투영 c01 {err['c01']:.1f} / c02 {err['c02']:.1f}px, c02 검출 {cov * 100:.0f}%, "
              f"c02 투영 거리 (lag 0) {info[seq]['sync_px'][0]:.1f}px", flush=True)
    json.dump(dict(info=info, extract_seconds=t_extract), open(data / "aist_two_view" / "fps30" / "check.json", "w", encoding="utf-8"), indent=1)

    results, frames = {}, {}
    for seq in subset:
        ctx = prepare(seq, data)
        cands = {**base_candidates(ctx), **two_view_candidates(ctx, data)}
        results[seq] = {n: measure(ctx, x, m) for n, (x, m) in cands.items()}
        frames[seq] = frame_info(ctx)
    agg = aggregate(results, frames, ["raw", "gvhmr", "two_view", "two_view_both"], [("raw", "two_view"), ("gvhmr", "two_view")])
    for n in ["raw", "gvhmr", "two_view", "two_view_both"]:
        m = agg["summary"]["all"]["means"][n]
        print(f"{n:14s} MPJPE {m['mpjpe_cam_all']:.1f}  PA {m['pa_mpjpe_all']:.1f}")


if __name__ == "__main__":
    main()
