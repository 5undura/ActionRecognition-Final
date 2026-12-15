"""
[50단계] MADS 가라테·태극권에서 캡처 정확도를 잰다 (계획: docs/mocap/mocap_mads.md, 결과를 보기 전에 커밋)

입력
  data/mads_gt/<동작>_<시퀀스>.npz, main_camera.json   s50_mads_fetch.py (정답 cm, COCO 17관절 순서, 카메라 3대)
  data/mads_keypoints/C<c>/*.npz                       s50_mads_fetch.py --extract (s16.extract, 15fps)
  data/gvhmr_out/mads/C<c>/*.npz, data/gemx_out/mads/C<c>/*.npz   colab/gvhmr_batch.py, colab/gemx_batch.py --chunk-sec 50
      (각 프레임을 두 번씩 쓴 30fps 영상을 넣었으므로 출력 2k번째 = 원래 k번째 프레임. 짝수 프레임만 쓴다)

방법: mp_raw (MediaPipe 원본), mp_full (s17.run_post), gvhmr, gemx, gemx_hc (GEM-X + s22 Ga2 높이 복원 + s26 규칙 c)
지표: s17·s22와 같은 식 (s20.measure, s17.height_metrics, s22.foot_slide). 정답 신호와 디딤 판정은 60fps가 박혀 있어서
      같은 식을 fps를 받게 여기 다시 둔다 (gt_signals, gt_foot_contact).
평가 프레임: 정답이 NaN이 아니고, MediaPipe가 검출했고, GVHMR·GEM-X 결과가 모두 있는 프레임.
비교: s17.paired (시퀀스 단위 짝 차이, 부트스트랩 1만 번, 시드 0).
사후: 카메라 3대의 GEM-X를 세계 좌표로 옮겨 평균 (s40_view_eval.fuse_gemx 의 단순 평균과 같은 방식).

출력: results/capture/mads.json, mads.md, results/figures/capture_mads.png
사용: python s50_mads_eval.py
"""
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

import motion_post as pp
import s17_gt_eval as ev
import s18_hmr_to_mediapipe as s18
import s20_two_view as s20
import s22_hybrid as hy
import s28_gemx_to_mediapipe as s28
from common import DATA_DIR, RESULTS_DIR
from s26_flight_fix import height_with_rule

FPS = 15.0
FLIP = np.array([1.0, -1.0, 1.0])
HIPS, ANKLES = [pp.L_HIP, pp.R_HIP], [pp.L_ANKLE, pp.R_ANKLE]
METHODS = ["mp_raw", "mp_full", "gvhmr", "gemx", "gemx_hc"]
BONES = {"어깨 폭": (5, 6), "위팔": (5, 7), "아래팔": (7, 9), "엉덩이 폭": (11, 12), "넓적다리": (11, 13), "정강이": (13, 15)}   # COCO 번호, 왼쪽 (사후)
KO = {"mp_raw": "MediaPipe 원본", "mp_full": "MediaPipe + 후처리", "gvhmr": "GVHMR", "gemx": "GEM-X", "gemx_hc": "GEM-X + 높이 복원 + 규칙 c"}
FRAME_KEYS = ["mpjpe_cam", "pa_mpjpe", "ang_knee", "ang_hip", "ang_elbow"]
SEGS = ["all", "fast", "rot"]
GROUPS = {"all": None, "Kata": "Kata", "Taichi": "Taichi"}
JOINT_KO = {5: "왼어깨", 6: "오른어깨", 7: "왼팔꿈치", 8: "오른팔꿈치", 9: "왼손목", 10: "오른손목", 11: "왼엉덩이", 12: "오른엉덩이",
            13: "왼무릎", 14: "오른무릎", 15: "왼발목", 16: "오른발목"}
SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]      # COCO 좌우 바꾸기
AIST_GEMX_MPJPE = 62.6


# ------------------------------------------------------------------ 정답
def interp_nan(x):
    """(T,J,3) 시간 방향 선형 보간 (신호 계산용. 평가에서는 원래 NaN 프레임을 뺀다)"""
    y = x.copy()
    T = len(y)
    idx = np.arange(T)
    for j in range(y.shape[1]):
        for c in range(3):
            v = y[:, j, c]
            ok = np.isfinite(v)
            if ok.any() and not ok.all():
                y[:, j, c] = np.interp(idx, idx[ok], v[ok])
    return y


def gt_signals(g_cm, fps):
    """s17.gt_signals 와 같은 식, 60 대신 fps"""
    g = g_cm / 100.0
    v = np.linalg.norm(np.gradient(g[:, [ev.L_AN, ev.R_AN]], axis=0), axis=2) * fps
    hip_line = g[:, ev.L_HIP] - g[:, ev.R_HIP]
    yaw = np.unwrap(np.arctan2(hip_line[:, 2], hip_line[:, 0]))
    low_ankle, low_wrist = g[:, [ev.L_AN, ev.R_AN], 1].min(1), g[:, [ev.L_WR, ev.R_WR], 1].min(1)
    stand = np.percentile(low_ankle, 10)
    air = (low_ankle > stand + 0.10) & (low_wrist > stand + 0.10)
    return dict(ankle_speed=v.max(1), yaw_rate=np.abs(np.degrees(np.gradient(yaw))) * fps,
                pelvis_h=g[:, [ev.L_HIP, ev.R_HIP], 1].mean(1), air=air)


def gt_foot_contact(g_cm, fps):
    """s22.gt_foot_contact 와 같은 식, 60 대신 fps"""
    g = g_cm / 100.0
    out = []
    for a in (ev.L_AN, ev.R_AN):
        stand = np.percentile(g[:, a, 1], 10)
        speed = np.linalg.norm(np.gradient(g[:, a][:, [0, 2]], axis=0), axis=1) * fps
        out.append((g[:, a, 1] < stand + 0.05) & (speed < 0.5))
    return np.stack(out, 1)


def project_bouguet(Xc, K, kc):
    """카메라 좌표 → 화면 px, Bouguet 왜곡 (k1 k2 p1 p2 k3)"""
    x, y = Xc[..., 0] / Xc[..., 2], Xc[..., 1] / Xc[..., 2]
    r2 = x * x + y * y
    rad = 1 + kc[0] * r2 + kc[1] * r2 ** 2 + kc[4] * r2 ** 3
    dx = 2 * kc[2] * x * y + kc[3] * (r2 + 2 * x * x)
    dy = kc[2] * (r2 + 2 * y * y) + 2 * kc[3] * x * y
    return np.stack([K[0, 0] * (x * rad + dx) + K[0, 2], K[1, 1] * (y * rad + dy) + K[1, 2]], -1)


# ------------------------------------------------------------------ 추정 결과 읽기
def load_hmr(est, cam, name, n):
    """짝수 출력 프레임만 → 원래 프레임 (n,33,3). 반환: 카메라 좌표(y 아래), 세계 좌표(y 위), K, 있는지, 처리 시간"""
    p = DATA_DIR / f"{est}_out" / "mads" / f"C{cam}" / f"{name}_C{cam}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    names = z["joint_names"]
    if est == "gvhmr":
        C, W = s18.smplx_to_mp33(z["joints_incam"], names), s18.smplx_to_mp33(z["joints_global"], names)
    else:
        C, W = s28.soma_names_to_mp33(z["joints_incam"], names, y_down=True), s28.soma_names_to_mp33(z["joints_global"], names, y_down=False)
    src = z["src_frames"]
    even = src % 2 == 0
    k = src[even] // 2
    Cn, Wn = np.full((n, 33, 3), np.nan), np.full((n, 33, 3), np.nan)
    ok = k < n
    Cn[k[ok]], Wn[k[ok]] = C[even][ok], W[even][ok]
    has = np.isfinite(Cn).all((1, 2))
    return dict(C=Cn, W=Wn, K=z["K"].astype(np.float64), has=has, seconds=float(z["seconds"]) if "seconds" in z.files else None,
                n_out=int(len(src)), n_src=int(z["n_src_frames"]), filled=int(z["filled_frames"]) if "filled_frames" in z.files else None)


def fill_frames(x, has):
    """추정기가 빈 프레임을 낸 경우 높이 복원 계산이 끊기지 않게 시간 보간 (평가 프레임은 has인 곳만)"""
    if has.all():
        return x
    return interp_nan(np.where(has[:, None, None], x, np.nan))


# ------------------------------------------------------------------ 시퀀스 하나
def evaluate(name, cam):
    g = np.load(DATA_DIR / "mads_gt" / f"{name}.npz")
    gt_raw = g["kp3d"].astype(np.float64)
    valid = g["valid"]
    gt = interp_nan(gt_raw)
    K, kc, R, tt = g["K"][cam], g["dist"][cam], g["R"][cam], g["t"][cam]
    n = len(gt)
    kp = DATA_DIR / "mads_keypoints" / f"C{cam}" / f"{name}.npz"
    z = np.load(kp, allow_pickle=True)
    frames, world = pp.provided_load(kp)
    image = z["image"]
    assert abs(float(z["fps"]) - FPS) < 1e-6
    t = np.arange(frames.min(), frames.max() + 1)
    t = t[t < n]
    det = np.isin(t, frames)
    hm = {est: load_hmr(est, cam, name, n) for est in ("gvhmr", "gemx")}
    if any(h is None for h in hm.values()):
        return None
    m = det & valid[t] & hm["gvhmr"]["has"][t] & hm["gemx"]["has"][t]

    g_cam = ev.centered((gt[t] @ R.T + tt) * FLIP / 100.0)
    acc_g = np.zeros_like(g_cam)
    acc_g[1:-1] = (g_cam[2:] - 2 * g_cam[1:-1] + g_cam[:-2]) * FPS ** 2
    ctx = dict(g_cam=g_cam, fps=FPS, acc_g=acc_g)
    sig = gt_signals(gt, FPS)
    gt_h, air = sig["pelvis_h"][t], sig["air"][t]
    jumps = [(s, e) for s, e in ev.runs_min(air, max(3, int(round(0.1 * FPS)))) if s > 0 and e < len(t) - 1]
    gt_contact = gt_foot_contact(gt, FPS)[t] & m[:, None]
    consecutive = m.copy()
    consecutive[1:] &= m[:-1]
    consecutive[0] = False

    # 확인: 정답 투영 ↔ MediaPipe 2D (정답을 −3~+3프레임 밀면서), 좌우를 바꾼 정답과도
    img = image[t][:, ev.COCO2MP, :2].astype(np.float64)
    md = det & valid[t]
    reproj = {}
    for lag in range(-3, 4):
        j = np.clip(t + lag, 0, n - 1)
        px = project_bouguet(gt_raw[j] @ R.T + tt, K, kc)
        reproj[str(lag)] = float(np.nanmedian(np.linalg.norm(px[md][:, ev.BODY] - img[md][:, ev.BODY], axis=2)))
    px = project_bouguet(gt_raw[t][:, SWAP] @ R.T + tt, K, kc)
    reproj_swapped = float(np.nanmedian(np.linalg.norm(px[md][:, ev.BODY] - img[md][:, ev.BODY], axis=2)))

    # 각 방법의 (T,33,3) 자세와 세계 좌표
    _, raw, _, _ = pp.fill_gaps(frames, world, image)
    raw = raw[:len(t)]
    t0 = time.time()
    full, _, _ = ev.run_post(frames, world, image, FPS)
    post_sec = time.time() - t0
    full = full[:len(t)]
    pose = {"mp_raw": raw, "mp_full": full}
    heights = {"mp_full": full[:, HIPS, 1].mean(1)}
    worlds = {}
    for est in ("gvhmr", "gemx"):
        h = hm[est]
        C = fill_frames(h["C"], h["has"])[t]
        W = fill_frames(h["W"], h["has"])[t]
        q = C * FLIP
        pose[est] = q - q[:, HIPS].mean(1, keepdims=True)                 # s18/s28.to_npz_frame 과 같은 방향
        worlds[est] = W
        heights[est] = W[:, HIPS, 1].mean(1)
    W, C = worlds["gemx"], fill_frames(hm["gemx"]["C"], hm["gemx"]["has"])[t]
    Rw = hy.world_to_cam_rot(W, C)
    img_gx = s18.project(C, hm["gemx"]["K"])[..., :2].astype(np.float64)
    t0 = time.time()
    hgt, contact_c, _ = height_with_rule(hy.to_npz_frame(W, Rw), img_gx, FPS, "c", W)
    hc_sec = time.time() - t0
    worlds["gemx_hc"] = hy.set_pelvis_height(W, hgt)
    heights["gemx_hc"] = worlds["gemx_hc"][:, HIPS, 1].mean(1)
    pose["gemx_hc"] = pose["gemx"]

    out = dict(name=name, act=str(g["act"]), cam=cam, n_frames=n, n_eval=int(m.sum()), n_gt_invalid=int((~valid).sum()),
               mp_fail=float(1 - len(frames) / n), reproj_px=reproj, reproj_swapped_px=reproj_swapped, n_jumps=len(jumps),
               gt_contact_frames=int(gt_contact.any(1).sum()), gt_slide=hy.foot_slide(gt[t][:, [ev.L_AN, ev.R_AN]] / 100.0, gt_contact, consecutive, FPS),
               air_frames_gt=int((air & m).sum()), air_frames_pred_c=int((~contact_c & m).sum()),
               seconds=dict(mediapipe=float(z["seconds"]) if "seconds" in z.files else None, post=post_sec,
                            gvhmr=hm["gvhmr"]["seconds"], gemx=hm["gemx"]["seconds"], height_c=hc_sec),
               hmr_frames=dict(gvhmr_out=hm["gvhmr"]["n_out"], gemx_out=hm["gemx"]["n_out"], gemx_filled=hm["gemx"]["filled"]),
               methods={})
    frame = dict(t=t, m=m, ankle_speed=sig["ankle_speed"][t], yaw_rate=sig["yaw_rate"][t], err={}, joint_err={})
    for meth in METHODS:
        v, fr = s20.measure(ctx, pose[meth], m)
        if meth in heights:
            v.update(ev.height_metrics(heights[meth], gt_h, m, jumps))
        if meth in worlds:
            v["foot_slide"] = hy.foot_slide(worlds[meth][:, ANKLES], gt_contact, consecutive, FPS)
        out["methods"][meth] = v
        frame["err"][meth] = fr
        p = ev.centered(pose[meth][:, ev.COCO2MP])
        frame["joint_err"][meth] = np.where(m[:, None], np.linalg.norm(p[:, ev.BODY] - g_cam[:, ev.BODY], axis=2) * 1000, np.nan)
    out["scale_check"] = dict(gt_hip_width_cm=float(np.nanmean(np.linalg.norm(gt_raw[:, 11] - gt_raw[:, 12], axis=1))),
                              gemx_hip_width_cm=float(np.nanmean(np.linalg.norm(pose["gemx"][m][:, pp.L_HIP] - pose["gemx"][m][:, pp.R_HIP], axis=1)) * 100))
    # 사후(결과를 본 뒤 추가): 뼈 길이 비교. MADS 정답은 HumanEva 원통 몸 모델의 끝점이라 관절 위치 정의가 추정기와 다를 수 있다.
    bl = {}
    for meth, arr in [("gt", gt_raw[t][m])] + [(k, pose[k][m][:, ev.COCO2MP] * 100) for k in ("mp_raw", "gvhmr", "gemx")]:
        bl[meth] = {b_: float(np.nanmedian(np.linalg.norm(arr[:, i] - arr[:, j], axis=1))) for b_, (i, j) in BONES.items()}
    out["bone_check"] = bl
    return out, frame


# ------------------------------------------------------------------ 사후: 여러 시점 합치기
def fusion(name, cams=(0, 1, 2), main=0):
    g = np.load(DATA_DIR / "mads_gt" / f"{name}.npz")
    gt_raw, valid = g["kp3d"].astype(np.float64), g["valid"]
    gt = interp_nan(gt_raw)
    n = len(gt)
    kp = DATA_DIR / "mads_keypoints" / f"C{main}" / f"{name}.npz"
    frames, _ = pp.provided_load(kp)
    t = np.arange(frames.min(), frames.max() + 1)
    t = t[t < n]
    det = np.isin(t, frames)
    Xw, has = {}, {}
    for c in cams:
        h = load_hmr("gemx", c, name, n)
        if h is None:
            return None
        X = (h["C"] * 100.0 - g["t"][c]) @ g["R"][c]                     # 세계 좌표 cm (X_cam = R·X + t 의 역)
        Xw[c] = (X - X[:, HIPS].mean(1, keepdims=True))[t]
        has[c] = h["has"][t]
    gvh = load_hmr("gvhmr", main, name, n)
    R0, t0 = g["R"][main], g["t"][main]
    g_cam = ev.centered((gt[t] @ R0.T + t0) * FLIP / 100.0)
    acc_g = np.zeros_like(g_cam)
    acc_g[1:-1] = (g_cam[2:] - 2 * g_cam[1:-1] + g_cam[:-2]) * FPS ** 2
    ctx = dict(g_cam=g_cam, fps=FPS, acc_g=acc_g)
    m = det & valid[t] & gvh["has"][t] & np.all([has[c] for c in cams], 0)   # 본 평가와 같은 프레임 + 다른 카메라 결과도 있는 프레임
    res = {}
    for combo in [(main,), (main, 1), (main, 2), tuple(cams)]:
        X = np.nanmean(np.stack([Xw[c] for c in combo]), 0)
        q = (X @ R0.T) * FLIP / 100.0
        q -= q[:, HIPS].mean(1, keepdims=True)
        v, fr = s20.measure(ctx, q, m)
        res["+".join(f"C{c}" for c in combo)] = dict(mpjpe=float(np.nanmean(fr["mpjpe_cam"][m])), pa=float(np.nanmean(fr["pa_mpjpe"][m])),
                                                    ang_knee=float(np.nanmean(fr["ang_knee"][m])), accel=v["accel"], n_eval=int(m.sum()))
    return res


# ------------------------------------------------------------------ 모으기
def summarize(per, frames):
    names = list(per)
    pool = lambda k: np.concatenate([frames[s][k][frames[s]["m"]] for s in names])   # noqa: E731
    thr = dict(fast=float(np.percentile(pool("ankle_speed"), 80)), rot=float(np.percentile(pool("yaw_rate"), 80)))
    for s in names:
        f = frames[s]
        masks = dict(all=f["m"], fast=f["m"] & (f["ankle_speed"] >= thr["fast"]), rot=f["m"] & (f["yaw_rate"] >= thr["rot"]))
        per[s]["segment_frames"] = {k: int(x.sum()) for k, x in masks.items()}
        for meth in METHODS:
            for key in FRAME_KEYS:
                for sg, mk in masks.items():
                    x = f["err"][meth][key][mk]
                    x = x[np.isfinite(x)]
                    per[s]["methods"][meth][f"{key}_{sg}"] = float(x.mean()) if len(x) >= ev.MIN_SEG_FRAMES else None
    keys = [f"{k}_{sg}" for k in FRAME_KEYS for sg in SEGS] + ["accel", "bone_cv", "scale", "height_rmse", "foot_slide"]
    col = lambda seqs, meth, k: {s: per[s]["methods"][meth].get(k) for s in seqs}   # noqa: E731

    def mean(d):
        x = [v for v in d.values() if v is not None]
        return float(np.mean(x)) if x else None

    out = dict(thresholds=thr, groups={})
    for gname, act in GROUPS.items():
        seqs = [s for s in names if act is None or per[s]["act"] == act]
        G = dict(n=len(seqs), means={meth: {k: mean(col(seqs, meth, k)) for k in keys} for meth in METHODS})
        pairs = {"gemx_minus_gvhmr": ("gvhmr", "gemx"), "gvhmr_minus_mp_raw": ("mp_raw", "gvhmr"), "gemx_minus_mp_raw": ("mp_raw", "gemx"),
                 "mp_full_minus_mp_raw": ("mp_raw", "mp_full"), "gemx_hc_minus_gemx": ("gemx", "gemx_hc"),
                 "gemx_hc_minus_mp_full": ("mp_full", "gemx_hc"), "gemx_minus_mp_full": ("mp_full", "gemx")}
        G["pairs"] = {pn: {k: ev.paired(col(seqs, a, k), col(seqs, b, k)) for k in keys
                           if any(v is not None for v in col(seqs, a, k).values()) and any(v is not None for v in col(seqs, b, k).values())}
                      for pn, (a, b) in pairs.items()}
        G["gemx_mpjpe_ci"] = ev.bootstrap_ci([per[s]["methods"]["gemx"]["mpjpe_cam_all"] for s in seqs])
        G["gt_slide"] = mean({s: per[s]["gt_slide"] for s in seqs})
        out["groups"][gname] = G
    A = out["groups"]["all"]
    out["verdict"] = dict(
        H1=("맞음" if A["pairs"]["gemx_minus_gvhmr"]["mpjpe_cam_all"]["ci"][1] < 0 and A["pairs"]["gvhmr_minus_mp_raw"]["mpjpe_cam_all"]["ci"][1] < 0 else "아님"),
        H2=("맞음" if A["gemx_mpjpe_ci"][0] > AIST_GEMX_MPJPE else "아님"),
        H3=("맞음" if A["pairs"]["gemx_hc_minus_gemx"]["height_rmse"]["ci"][1] < 0 else "아님"))
    return out


def worst_scenes(per, frames, k=10, gap=15):
    """GEM-X 프레임별 MPJPE가 큰 프레임 (시퀀스 안에서 gap 프레임 이상 떨어진 것만)"""
    cand = []
    for s in per:
        f = frames[s]
        e = f["err"]["gemx"]["mpjpe_cam"]
        for i in np.where(f["m"])[0]:
            cand.append((float(e[i]), s, int(i)))
    cand.sort(reverse=True)
    picked = []
    for e, s, i in cand:
        if any(p[1] == s and abs(p[2] - i) < gap for p in picked):
            continue
        picked.append((e, s, i))
        if len(picked) == k:
            break
    out = []
    for e, s, i in picked:
        f = frames[s]
        je = f["joint_err"]["gemx"][i]
        order = np.argsort(-je)
        out.append(dict(seq=s, frame=int(f["t"][i]), gemx_mpjpe=e, worst_joint=JOINT_KO[ev.BODY[order[0]]], worst_joint_mm=float(je[order[0]]),
                        second_joint=JOINT_KO[ev.BODY[order[1]]], second_joint_mm=float(je[order[1]]),
                        others={meth: float(f["err"][meth]["mpjpe_cam"][i]) for meth in ("mp_raw", "mp_full", "gvhmr")},
                        ankle_speed=float(f["ankle_speed"][i]), yaw_rate=float(f["yaw_rate"][i]),
                        seq_gemx_mean=float(np.nanmean(f["err"]["gemx"]["mpjpe_cam"][f["m"]]))))
    return out


def joint_table(per, frames):
    out = {}
    for gname, act in GROUPS.items():
        seqs = [s for s in per if act is None or per[s]["act"] == act]
        out[gname] = {}
        for meth in ("mp_raw", "gvhmr", "gemx"):
            per_seq = np.stack([np.nanmean(frames[s]["joint_err"][meth][frames[s]["m"]], 0) for s in seqs])
            out[gname][meth] = {JOINT_KO[j]: float(v) for j, v in zip(ev.BODY, per_seq.mean(0))}
    return out


def aist_reference():
    cap = RESULTS_DIR / "capture"
    r = {}
    g = json.load(open(cap / "gemx.json", encoding="utf-8"))
    a = json.load(open(cap / "aist_fps30.json", encoding="utf-8"))["summary"]["all"]
    ax = json.load(open(cap / "aist_fps30_gemx.json", encoding="utf-8"))["summary"]["all"]["hmr"]
    fs = json.load(open(cap / "foot_slide.json", encoding="utf-8"))["summary"]
    hyb = json.load(open(cap / "hybrid.json", encoding="utf-8"))["summary"]
    for k in ("mpjpe_cam_all", "pa_mpjpe_all", "ang_knee_all", "ang_hip_all", "ang_elbow_all", "accel"):
        r[k] = dict(mp_raw=a["hmr"]["raw_means"].get(k), mp_full=a["means"]["full"].get(k), gvhmr=a["hmr"]["means"].get(k), gemx=ax["means"].get(k))
    r["height_rmse"] = dict(mp_full=a["means"]["full"]["height_rmse"], gvhmr=g["compare"]["means"]["height_rmse"]["gvhmr"],
                            gemx=g["height"]["means"]["G0"]["height_rmse"], gemx_hc=fs["means"]["base"]["height_rmse"])
    r["foot_slide"] = dict(gvhmr=hyb["means"]["G0"]["foot_slide"], gemx=fs["g0_slide"], gemx_hc=fs["means"]["base"]["foot_slide"], gt=fs["gt_slide"])
    r["n"] = g["compare"]["n"]
    return r


def environment():
    def ver(py, code):
        try:
            return subprocess.run([py, "-c", code], capture_output=True, text=True, timeout=120).stdout.strip()
        except Exception as e:                                          # noqa: BLE001
            return f"확인 못 함 ({e})"
    root = Path(__file__).resolve().parents[2]
    env = dict(platform=platform.platform(), eval_python=platform.python_version())
    for name in ("gemx_env", "gvhmr_env"):
        py = root / name / "Scripts" / "python.exe"
        if py.exists():
            env[name] = ver(str(py), "import sys,torch;print(sys.version.split()[0],torch.__version__,torch.cuda.get_device_name(0))")
    mp_log = [p for p in (DATA_DIR / "gemx_out" / "mads").glob("C*/log.csv")]
    env["gpu"] = sorted({line.split(",")[-1] for p in mp_log for line in p.read_text(encoding="utf-8").splitlines()[1:] if line})
    return env


# ------------------------------------------------------------------ 표와 그림
def f(x, nd=1):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def fd(p, nd=1):
    return f"{p['mean']:+.{nd}f} [{p['ci'][0]:+.{nd}f}, {p['ci'][1]:+.{nd}f}] ({p['n_lower']}/{p['n']} 낮음)"


def write_md(r, path):
    S, A = r["summary"], r["aist"]
    L = ["# MADS 가라테·태극권 캡처 정확도 (주 카메라 C0, 15fps)", "",
         "계획과 해석: `docs/mocap/mocap_mads.md`. `scripts/s50_mads_eval.py`가 만든 표. 지표는 s17·s22와 같은 정의(몸 12관절, 카메라 기준, 엉덩이 중심). "
         "짝 차이는 시퀀스 단위 부트스트랩 95% 구간(1만 번, 시드 0), 괄호는 낮아진 시퀀스 수.", ""]
    ck = r["checks"]
    L += [f"- 확인: 정답 투영과 MediaPipe 2D 거리 중앙값(시퀀스 중앙값) " + ", ".join(f"{k}프레임 {v:.1f}px" for k, v in ck["reproj_by_lag"].items())
          + f". 좌우를 바꾼 정답과는 {ck['reproj_swapped']:.1f}px.",
          f"- 평가 프레임 {ck['n_eval']}개 (전체 {ck['n_frames']}, 정답 NaN {ck['n_invalid']}). MediaPipe 검출 실패율 {ck['mp_fail'] * 100:.1f}%. "
          f"구간 기준: 발목 속도 {S['thresholds']['fast']:.2f} m/s 이상(fast), 골반 회전 {S['thresholds']['rot']:.0f} 도/s 이상(rot).", ""]
    rows = [("mpjpe_cam_all", "MPJPE [mm]", 1), ("mpjpe_cam_fast", "MPJPE fast [mm]", 1), ("mpjpe_cam_rot", "MPJPE rot [mm]", 1),
            ("pa_mpjpe_all", "PA-MPJPE [mm]", 1), ("ang_knee_all", "무릎 각도 [도]", 1), ("ang_hip_all", "엉덩이 각도 [도]", 1),
            ("ang_elbow_all", "팔꿈치 각도 [도]", 1), ("accel", "가속도 오차 [m/s²]", 1), ("height_rmse", "골반 높이 RMSE [cm]", 2),
            ("foot_slide", "발 미끄러짐 [cm/s]", 1)]
    for gname, title in (("all", "전체"), ("Kata", "가라테"), ("Taichi", "태극권")):
        G = S["groups"][gname]
        L += [f"## 방법별: {title} ({G['n']}시퀀스)", "", "| 지표 | " + " | ".join(KO[m_] for m_ in METHODS) + " |", "|---|" + "---|" * len(METHODS)]
        for k, lab, nd in rows:
            L.append(f"| {lab} | " + " | ".join(f(G["means"][m_].get(k), nd) for m_ in METHODS) + " |")
        L += ["", f"정답 발목으로 같은 방식으로 잰 발 미끄러짐 {f(G['gt_slide'])} cm/s.", "",
              "| 짝 차이 | MPJPE | PA-MPJPE | 무릎 각도 | 가속도 오차 | 골반 높이 RMSE | 발 미끄러짐 |", "|---|---|---|---|---|---|---|"]
        for pn, lab in (("gemx_minus_gvhmr", "GEM-X − GVHMR"), ("gvhmr_minus_mp_raw", "GVHMR − MediaPipe 원본"), ("gemx_minus_mp_raw", "GEM-X − MediaPipe 원본"),
                        ("mp_full_minus_mp_raw", "MediaPipe 후처리 − 원본"), ("gemx_hc_minus_gemx", "GEM-X 높이 복원 − GEM-X"),
                        ("gemx_hc_minus_mp_full", "GEM-X 높이 복원 − MediaPipe 후처리")):
            P = G["pairs"][pn]
            cell = lambda k, nd=1: fd(P[k], nd) if k in P and P[k]["n"] else "-"   # noqa: E731
            L.append(f"| {lab} | {cell('mpjpe_cam_all')} | {cell('pa_mpjpe_all')} | {cell('ang_knee_all')} | {cell('accel')} | "
                     f"{cell('height_rmse', 2)} | {cell('foot_slide')} |")
        L += ["", f"GEM-X MPJPE 시퀀스 평균의 95% 구간 [{G['gemx_mpjpe_ci'][0]:.1f}, {G['gemx_mpjpe_ci'][1]:.1f}] mm (AIST++ {AIST_GEMX_MPJPE}).", ""]
    v = S["verdict"]
    L += ["## 가설 판단 (12시퀀스)", "", f"- H1 (GEM-X < GVHMR < MediaPipe, MPJPE): {v['H1']}", f"- H2 (GEM-X MPJPE > AIST++ 62.6mm): {v['H2']}",
          f"- H3 (높이 복원이 골반 높이 RMSE를 줄임): {v['H3']}", "",
          "## AIST++와 나란히 (AIST++는 30시퀀스, c01, 30fps, s17·s29·s22·s36 결과)", "",
          "| 지표 | 방법 | AIST++ | MADS 전체 | 가라테 | 태극권 |", "|---|---|---|---|---|---|"]
    for k, lab, nd in rows:
        if k in ("mpjpe_cam_fast", "mpjpe_cam_rot"):
            continue
        for m_ in METHODS:
            ref = A.get(k, {}).get(m_)
            vals = [S["groups"][g_]["means"][m_].get(k) for g_ in ("all", "Kata", "Taichi")]
            if ref is None and all(x is None for x in vals):
                continue
            if m_ == "gemx_hc" and k not in ("height_rmse", "foot_slide"):
                continue
            L.append(f"| {lab} | {KO[m_]} | {f(ref, nd)} | " + " | ".join(f(x, nd) for x in vals) + " |")
    L += ["", "AIST++ 발 미끄러짐 정답 기준값 " + f(A["foot_slide"].get("gt")) + " cm/s. 가속도 오차는 프레임 간격이 달라(15 대 30fps) 크기를 직접 비교하지 않는다.", "",
          "## 가장 많이 틀린 장면 (GEM-X 프레임별 MPJPE 상위 10, 같은 시퀀스 안에서는 15프레임 이상 떨어진 것만)", "",
          "| 시퀀스 | 프레임 | GEM-X MPJPE | 가장 틀린 관절 | 둘째 | MediaPipe 원본 / 후처리 / GVHMR | 정답 발목 속도 [m/s] | 골반 회전 [도/s] | 시퀀스 GEM-X 평균 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for w in r["worst"]:
        L.append(f"| {w['seq']} | {w['frame']} | {w['gemx_mpjpe']:.0f} | {w['worst_joint']} {w['worst_joint_mm']:.0f} | {w['second_joint']} {w['second_joint_mm']:.0f} | "
                 f"{w['others']['mp_raw']:.0f} / {w['others']['mp_full']:.0f} / {w['others']['gvhmr']:.0f} | {w['ankle_speed']:.2f} | {w['yaw_rate']:.0f} | {w['seq_gemx_mean']:.0f} |")
    L += ["", "## 관절별 평균 오차 [mm] (시퀀스 평균)", "", "| 관절 | " + " | ".join(f"{g_} {m_}" for g_ in ("Kata", "Taichi") for m_ in ("mp_raw", "gvhmr", "gemx")) + " |",
          "|---|" + "---|" * 6]
    for j in JOINT_KO.values():
        L.append(f"| {j} | " + " | ".join(f(r["joints"][g_][m_][j]) for g_ in ("Kata", "Taichi") for m_ in ("mp_raw", "gvhmr", "gemx")) + " |")
    L += ["", "## 사후: 뼈 길이 비교 [cm] (평가 프레임 중앙값의 시퀀스 평균, 왼쪽 기준)", "",
          "정답의 관절 위치는 HumanEva 원통 몸 모델의 끝점이다. 정답과 추정의 뼈 길이가 다르면 그 차이만큼은 자세가 맞아도 MPJPE에 남는다.", "",
          "| 뼈 | " + " | ".join(f"{g_} {m_}" for g_ in ("Kata", "Taichi") for m_ in ("gt", "mp_raw", "gvhmr", "gemx")) + " |", "|---|" + "---|" * 8]
    for b_ in BONES:
        L.append(f"| {b_} | " + " | ".join(f(np.mean([r["per_seq"][s]["bone_check"][m_][b_] for s in r["per_seq"] if r["per_seq"][s]["act"] == g_]))
                                          for g_ in ("Kata", "Taichi") for m_ in ("gt", "mp_raw", "gvhmr", "gemx")) + " |")
    fu = r.get("fusion_summary")
    if fu:
        L += ["", "## 사후: 여러 시점 합치기 (GEM-X 카메라 3대를 세계 좌표로 옮겨 단순 평균, C0 좌표에서 평가)", "",
              "| 조합 | MPJPE 전체 | 가라테 | 태극권 | PA-MPJPE 전체 | 무릎 각도 | 가속도 오차 |", "|---|---|---|---|---|---|---|"]
        for combo, row in fu["means"].items():
            L.append(f"| {combo} | {f(row['all']['mpjpe'])} | {f(row['Kata']['mpjpe'])} | {f(row['Taichi']['mpjpe'])} | {f(row['all']['pa'])} | "
                     f"{f(row['all']['ang_knee'])} | {f(row['all']['accel'])} |")
        L += ["", "짝 차이 (MPJPE): " + ", ".join(f"{k} {fd(p)}" for k, p in fu["pairs"].items()), ""]
    tm = r["timing"]
    L += ["## 환경과 처리 시간", "", f"- GPU: {', '.join(r['env']['gpu'])}. 평가: Python {r['env']['eval_python']}, {r['env']['platform']}",
          f"- GEM-X 환경 (python, torch, GPU): {r['env'].get('gemx_env')}. GVHMR 환경: {r['env'].get('gvhmr_env')}",
          "- 처리 시간 (36개 영상 = 12시퀀스 × 카메라 3대, 추정기는 프레임을 두 번씩 쓴 30fps 영상이라 처리한 프레임이 원래의 2배): "
          + ", ".join(f"{k} {v['seconds']:.0f}s ({v['per_src_frame'] * 1000:.0f} ms/원래 프레임)" for k, v in tm.items()), ""]
    Path(path).write_text("\n".join(L), encoding="utf-8")


def figure(r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S, A = r["summary"], r["aist"]
    cols = {"mp_raw": "#666666", "mp_full": "#9b9b9b", "gvhmr": "#257de0", "gemx": "#f47230", "gemx_hc": "#c0392b"}
    lab = {"mp_raw": "MediaPipe raw", "mp_full": "MediaPipe + post", "gvhmr": "GVHMR", "gemx": "GEM-X", "gemx_hc": "GEM-X + height + rule c"}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw=dict(width_ratios=[1.1, 1, 1.2]))
    sets = [("AIST++", None), ("MADS karate", "Kata"), ("MADS tai chi", "Taichi")]
    x = np.arange(len(sets))
    for i, m_ in enumerate(["mp_raw", "gvhmr", "gemx"]):
        vals = [A["mpjpe_cam_all"][m_] if g_ is None else S["groups"][g_]["means"][m_]["mpjpe_cam_all"] for _, g_ in sets]
        ax[0].bar(x + (i - 1) * 0.27, vals, 0.26, color=cols[m_], label=lab[m_])
        for xi, v in zip(x + (i - 1) * 0.27, vals):
            ax[0].text(xi, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    ax[0].set_xticks(x, [s for s, _ in sets])
    ax[0].set_title("MPJPE, hip-centered (mm)", loc="left", fontsize=10)
    ax[0].legend(frameon=False, fontsize=8)
    hm = ["mp_full", "gvhmr", "gemx", "gemx_hc"]
    for i, m_ in enumerate(hm):
        vals = [A["height_rmse"][m_] if g_ is None else S["groups"][g_]["means"][m_]["height_rmse"] for _, g_ in sets]
        ax[1].bar(x + (i - 1.5) * 0.2, vals, 0.19, color=cols[m_], label=lab[m_])
        for xi, v in zip(x + (i - 1.5) * 0.2, vals):
            ax[1].text(xi, v + 0.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    ax[1].set_xticks(x, [s for s, _ in sets])
    ax[1].set_title("Pelvis height RMSE (cm, median removed)", loc="left", fontsize=10)
    ax[1].legend(frameon=False, fontsize=7)
    joints = list(JOINT_KO.values())
    en = ["L sh", "R sh", "L el", "R el", "L wr", "R wr", "L hip", "R hip", "L kn", "R kn", "L an", "R an"]
    y = np.arange(len(joints))
    for i, (g_, c_) in enumerate((("Kata", "#f47230"), ("Taichi", "#8e44ad"))):
        ax[2].barh(y + (i - 0.5) * 0.38, [r["joints"][g_]["gemx"][j] for j in joints], 0.37, color=c_, label=f"GEM-X, {'karate' if g_ == 'Kata' else 'tai chi'}")
    ax[2].set_yticks(y, en, fontsize=8)
    ax[2].invert_yaxis()
    ax[2].set_title("GEM-X error per joint (mm)", loc="left", fontsize=10)
    ax[2].legend(frameon=False, fontsize=8)
    fig.suptitle(f"MADS (12 sequences, main camera C0, 15 fps) vs AIST++ ({A['n']} sequences, c01, 30 fps)", x=0.01, ha="left", fontsize=9, color="#666666")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    t_start = time.time()
    names = (DATA_DIR / "mads_gt" / "subset.txt").read_text().split()
    main_cam = json.load(open(DATA_DIR / "mads_gt" / "main_camera.json", encoding="utf-8"))["choice"]
    per, frames, skipped = {}, {}, {}
    for name in names:
        cam = int(main_cam[name.split("_")[0]]["main"][1:])
        res = evaluate(name, cam)
        if res is None:
            skipped[name] = "추정기 결과 없음"
            print(f"[빼기] {name}", flush=True)
            continue
        per[name], frames[name] = res
        print(f"[ok] {name} C{cam}: 평가 {per[name]['n_eval']}프레임", flush=True)
    reproj = {str(l): float(np.median([per[s]["reproj_px"][str(l)] for s in per])) for l in range(-3, 4)}
    if reproj["0"] > 20:
        raise SystemExit(f"멈춤 규칙: 정답 투영과 MediaPipe 2D 거리 중앙값 {reproj['0']:.1f}px > 20px")
    summary = summarize(per, frames)
    checks = dict(reproj_by_lag=reproj, reproj_swapped=float(np.median([per[s]["reproj_swapped_px"] for s in per])),
                  n_eval=sum(per[s]["n_eval"] for s in per), n_frames=sum(per[s]["n_frames"] for s in per),
                  n_invalid=sum(per[s]["n_gt_invalid"] for s in per),
                  mp_fail=float(np.mean([per[s]["mp_fail"] for s in per])), skipped=skipped)
    # 사후: 여러 시점 합치기
    fres = {s: fusion(s) for s in per}
    fres = {s: v for s, v in fres.items() if v is not None}
    combos = list(next(iter(fres.values())).keys()) if fres else []
    fsum = None
    if fres:
        fsum = dict(means={c: {g_: {k: float(np.mean([fres[s][c][k] for s in fres if act is None or per[s]["act"] == act]))
                                    for k in ("mpjpe", "pa", "ang_knee", "accel")} for g_, act in GROUPS.items()} for c in combos},
                    pairs={f"{c} − C0": ev.paired({s: fres[s]["C0"]["mpjpe"] for s in fres}, {s: fres[s][c]["mpjpe"] for s in fres}) for c in combos[1:]},
                    check_c0_vs_main=float(max(abs(fres[s]["C0"]["mpjpe"] - per[s]["methods"]["gemx"]["mpjpe_cam_all"]) for s in fres)))
    # 처리 시간 (카메라 3대 모두)
    timing = {}
    for est in ("gvhmr", "gemx"):
        secs, nsrc = [], []
        for name in names:
            for c in (0, 1, 2):
                n = len(np.load(DATA_DIR / "mads_gt" / f"{name}.npz")["valid"])
                h = load_hmr(est, c, name, n)
                if h is not None and h["seconds"] is not None:
                    secs.append(h["seconds"])
                    nsrc.append(n)
        timing[est] = dict(seconds=float(sum(secs)), per_src_frame=float(sum(secs) / max(sum(nsrc), 1)), n_videos=len(secs))
    secs, nsrc = [], []
    for name in names:
        for c in (0, 1, 2):
            p = DATA_DIR / "mads_keypoints" / f"C{c}" / f"{name}.npz"
            if p.exists():
                z = np.load(p, allow_pickle=True)
                if "seconds" in z.files:
                    secs.append(float(z["seconds"]))
                    nsrc.append(int(z["total_frames"]))
    timing["mediapipe"] = dict(seconds=float(sum(secs)), per_src_frame=float(sum(secs) / max(sum(nsrc), 1)), n_videos=len(secs))
    r = dict(summary=summary, checks=checks, aist=aist_reference(), worst=worst_scenes(per, frames), joints=joint_table(per, frames),
             fusion_summary=fsum, fusion_per_seq=fres, timing=timing, env=environment(), per_seq=per, main_camera=main_cam,
             eval_seconds=time.time() - t_start)
    out = RESULTS_DIR / "capture"
    json.dump(r, open(out / "mads.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    write_md(r, out / "mads.md")
    figure(r, RESULTS_DIR / "figures" / "capture_mads.png")
    print((out / "mads.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
