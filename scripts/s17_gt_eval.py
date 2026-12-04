"""
[17단계] MediaPipe 관절 좌표와 후처리 결과를 정답(AIST++)과 비교한다 (실험 C: 캡처 정확도)

입력: s16_gt_fetch_aist.py 가 만든 data/aist_keypoints/fps30/*.npz (MediaPipe), data/aist_gt/*.npz (정답 + 카메라)
비교 대상 (같은 영상, 같은 프레임. 후처리 함수는 motion_post.py 것을 그대로 부른다)
  raw            보간만 한 원본
  full           후처리 전체 (실제 영상 모드: 바닥선 3초 창)
  no_outlier ... full에서 한 단계만 뺀 것 6가지 (튀는 값 제거, 떨림 제거, 뼈 길이 고정, 기울기 보정, 디딘 발 고정, 체공 높이)
  provided       제공 코드의 높이 보정 (높이 비교에만)

좌표 맞추기
  정답(세계 좌표, cm) → 카메라 좌표 X_cam = R·X + t → y를 뒤집고 m로 → 엉덩이 중심을 원점으로.
  내 npz는 MediaPipe world 좌표에서 y만 뒤집은 것이라 이렇게 하면 축 방향이 같다 (x 화면 오른쪽, y 위, z 카메라에서 멀어지는 쪽).
  COCO 17관절 ↔ MediaPipe 번호는 COCO2MP. 오차는 몸 12관절(어깨·팔꿈치·손목·엉덩이·무릎·발목)로 잰다.

지표
  mpjpe_cam   엉덩이 중심 관절 위치 오차 [mm], 카메라 기준
  mpjpe_grav  같은 오차인데 정답을 '진짜 수직'에 맞춰 세운 기준 (기울기 보정을 한 결과는 이쪽이 목표)
  pa_mpjpe    프레임마다 회전·크기·이동을 맞춘 뒤의 오차 [mm] (자세 모양만 봄)
  ang_*       관절 각도 오차 [도]: 무릎(엉덩이-무릎-발목), 엉덩이(어깨-엉덩이-무릎), 팔꿈치(어깨-팔꿈치-손목)
  bone_cv     팔다리 뼈 8개 길이의 변동계수 [%],  accel  가속도 오차 [m/s²],  fail  검출 실패율
  height_rmse 골반 높이 오차 (시퀀스 중앙값을 뺀 뒤) [cm],  점프 높이 오차는 정답의 체공 구간마다
구간: 전체 / 정답 발목 속도 상위 20% (fast) / 정답 골반 회전 속도 상위 20% (rot). 기준값은 전체 프레임에서 한 번 정한다.
비교: 시퀀스마다 차이를 구해 평균과 부트스트랩 95% 구간 (시퀀스 단위 1만 번, 시드 0).

출력: results/capture/aist_fps30.json (시퀀스별 숫자 전부), results/capture/summary.md, results/figures/capture_*.png
      (capture_accuracy, capture_height. --hmr 결과가 있으면 capture_gvhmr 도)
사용: python s17_gt_eval.py                # 30fps
      python s17_gt_eval.py --fps 60       # 60fps 추출 결과
      python s17_gt_eval.py --hmr gvhmr    # GVHMR 결과(s18이 만든 data/aist_keypoints_gvhmr/fps30)도 같은 지표로
      python s17_gt_eval.py --hmr gemx     # GEM-X 결과(s28) → results/capture/aist_fps30_gemx.json 만 (요약 표·그림은 안 건드림)
      python s17_gt_eval.py --figures-only # 저장된 json으로 표와 그림만 다시
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import motion_post as pp  # noqa: E402
from common import DATA_DIR, RESULTS_DIR  # noqa: E402

COCO2MP = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]   # COCO 순서 → MediaPipe 번호
BODY = list(range(5, 17))                 # COCO 번호로 어깨~발목 12관절
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = range(5, 17)
BONES = [(L_SH, L_EL), (L_EL, L_WR), (R_SH, R_EL), (R_EL, R_WR), (L_HIP, L_KN), (L_KN, L_AN), (R_HIP, R_KN), (R_KN, R_AN)]
ANGLES = {"knee": [(L_HIP, L_KN, L_AN), (R_HIP, R_KN, R_AN)], "hip": [(L_SH, L_HIP, L_KN), (R_SH, R_HIP, R_KN)],
          "elbow": [(L_SH, L_EL, L_WR), (R_SH, R_EL, R_WR)]}
STEPS = ["outlier", "smooth", "bones", "level", "footlock", "flight"]
VARIANTS = ["raw", "full"] + [f"no_{s}" for s in STEPS]
HMR = "gvhmr"                            # s18이 만든 GVHMR 결과가 있으면 같이 평가하는 비교 대상 이름
FRAME_KEYS = ["mpjpe_cam", "mpjpe_grav", "pa_mpjpe", "ang_knee", "ang_hip", "ang_elbow"]
SEGMENTS = ["all", "fast", "rot"]
MIN_SEG_FRAMES = 10                       # 구간 프레임이 이보다 적은 시퀀스는 그 구간 평균에서 뺌
INK, INK2 = "#191919", "#666666"
C_RAW, C_FULL, C_GT = "#666666", "#257de0", "#191919"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


# ------------------------------------------------------------------ 후처리 (motion_post.process 와 같은 순서, 파일 저장만 뺌)
def run_post(frames, world, image, fps, skip=None, ground_window=3.0):
    """skip: 뺄 단계 이름 하나 (None이면 전체). 반환: 좌표 (T,33,3), 닿음 판정 (T,), 기울기 보정 회전 행렬"""
    pp.CONTACT.update(window_s=ground_window, fps=fps, tol=0.04)
    t, raw, img, _ = pp.fill_gaps(frames, world, image)
    seq, img_s = raw.copy(), img.copy()
    if skip != "outlier":
        seq, _ = pp.hampel(seq, floor=0.01)
        img_s, _ = pp.hampel(img_s, floor=2.0)
    if skip != "smooth":
        seq, img_s = pp.smooth(seq, fps), pp.smooth(img_s, fps)
    if skip != "bones":
        seq = pp.fix_bones(seq)
    contact, ground_px, leg_px = pp.detect_contact(img_s)
    R_lvl = np.eye(3)
    if skip != "level":
        before = seq
        seq, _ = pp.level(seq, contact)
        R_lvl = np.linalg.lstsq(before.reshape(-1, 3), seq.reshape(-1, 3), rcond=None)[0].T   # seq = before @ R.T
    if skip != "footlock":
        seq, _ = pp.foot_lock(seq, pp.foot_contact_each(img_s, ground_px, leg_px), fps)
    if skip != "flight":
        out, _, _ = pp.height(seq, img_s, contact, fps, ground_px)
    else:
        out = seq.copy()
        out[:, :, 1] -= out[:, pp.FOOT, 1].min(1)[:, None]
    return out, contact, R_lvl


# ------------------------------------------------------------------ 좌표·지표
def rot_to_y(u):
    """벡터 u를 +y로 보내는 가장 작은 회전"""
    y = np.array([0.0, 1.0, 0.0])
    axis = np.cross(u, y)
    s, c = np.linalg.norm(axis), float(u @ y)
    if s < 1e-9:
        return np.eye(3)
    k = axis / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def centered(x):
    """엉덩이 중심을 원점으로. x: (T,17,3) COCO 순서"""
    return x - x[:, [L_HIP, R_HIP]].mean(1, keepdims=True)


def procrustes(X, Y):
    """프레임마다 X를 Y에 맞춤 (회전·크기·이동). X, Y: (T,J,3). 맞춘 X와 크기 비율을 돌려줌"""
    mx, my = X.mean(1, keepdims=True), Y.mean(1, keepdims=True)
    A, B = X - mx, Y - my
    U, S, Vt = np.linalg.svd(np.transpose(A, (0, 2, 1)) @ B)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.stack([np.ones_like(d), np.ones_like(d), d], 1)
    R = (U * D[:, None, :]) @ Vt
    scale = (S * D).sum(1) / (A ** 2).sum((1, 2))
    return scale[:, None, None] * (A @ R) + my, scale


def joint_angle(x, a, b, c):
    """b에서 a, c로 가는 두 뼈 사이 각도 [도]"""
    u, v = x[:, a] - x[:, b], x[:, c] - x[:, b]
    cos = (u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def bone_cv(x):
    """뼈 8개 길이의 (표준편차 ÷ 평균) 평균 [%]. 프레임별 정답에는 빈 값(NaN)이 있어서 빼고 계산"""
    L = np.stack([np.linalg.norm(x[:, a] - x[:, b], axis=1) for a, b in BONES], 1)
    return float((np.nanstd(L, 0) / np.nanmean(L, 0)).mean() * 100)


def project(Xc, K, dist):
    """카메라 좌표(cm) → 화면 px. 왜곡은 OpenCV의 첫 계수(k1)만"""
    x, y = Xc[..., 0] / Xc[..., 2], Xc[..., 1] / Xc[..., 2]
    r2 = x * x + y * y
    f = 1 + dist[0] * r2
    return np.stack([K[0, 0] * x * f + K[0, 2], K[1, 1] * y * f + K[1, 2]], -1)


def runs_min(mask, n):
    return [(s, e) for s, e in pp.runs_of(mask) if e - s + 1 >= n]


def lift(h, s, e):
    """체공 구간 [s, e]에서 골반이 올라간 높이: 구간 최고점 − 구간 바로 앞뒤 높이의 평균 (motion_post.height 와 같은 정의)"""
    base = np.mean([h[i] for i in (s - 1, e + 1) if 0 <= i < len(h)])
    return float(h[s:e + 1].max() - base)


# ------------------------------------------------------------------ 시퀀스 하나
def load_sequence(seq, kp_dir, gt_dir, hmr_dir=None):
    path = kp_dir / f"{seq}.npz"
    z = np.load(path, allow_pickle=True)
    g = np.load(gt_dir / f"{seq}.npz", allow_pickle=True)
    frames, world = pp.provided_load(path)
    hmr = None
    if hmr_dir is not None and (hmr_dir / f"{seq}.npz").exists():
        h = np.load(hmr_dir / f"{seq}.npz", allow_pickle=True)
        _, hw = pp.provided_load(hmr_dir / f"{seq}.npz")
        hmr = dict(world=hw, world_global=h["world_global"].astype(np.float64), src_frames=h["src_frames"])
    return dict(seq=seq, path=path, frames=frames, world=world, image=z["image"], fps=float(z["fps"]), hmr=hmr,
                src_frames=z["src_frames"], src_fps=float(z["src_fps"]), total=int(z["total_frames"]),
                gt=g["kp3d"].astype(np.float64), gt_frame=g["kp3d_frame"].astype(np.float64),
                K=g["K"], dist=g["dist"], R=g["R"], t=g["t"])


def gt_signals(d):
    """정답에서 구간을 나누는 데 쓸 값 (정답의 60fps 그대로 계산): 발목 속도 [m/s], 골반 회전 속도 [도/s], 골반 높이 [m], 체공 여부"""
    g = d["gt"] / 100.0
    v = np.linalg.norm(np.gradient(g[:, [L_AN, R_AN]], axis=0), axis=2) * 60.0
    hip_line = g[:, L_HIP] - g[:, R_HIP]
    yaw = np.unwrap(np.arctan2(hip_line[:, 2], hip_line[:, 0]))
    low_ankle, low_wrist = g[:, [L_AN, R_AN], 1].min(1), g[:, [L_WR, R_WR], 1].min(1)
    stand = np.percentile(low_ankle, 10)                       # 서 있을 때 발목 높이
    air = (low_ankle > stand + 0.10) & (low_wrist > stand + 0.10)
    return dict(ankle_speed=v.max(1), yaw_rate=np.abs(np.degrees(np.gradient(yaw))) * 60.0,
                pelvis_h=g[:, [L_HIP, R_HIP], 1].mean(1), air=air)


def evaluate_sequence(d):
    """한 시퀀스의 모든 비교 대상에 대해 프레임별 오차와 시퀀스 값을 계산"""
    fps, frames = d["fps"], d["frames"]
    n_gt = len(d["gt"])
    t = np.arange(frames.min(), frames.max() + 1)                       # 처음~마지막 검출 프레임
    gi = np.round(d["src_frames"][t] * 60.0 / d["src_fps"]).astype(int)  # 각 프레임에 해당하는 정답 번호 (영상은 59.94fps)
    keep = gi < n_gt
    t, gi = t[keep], gi[keep]
    det = np.isin(t, frames)                                            # 실제로 검출된 프레임 (False = 보간으로 채운 프레임)

    # 정답을 카메라 좌표 → 내 npz 방향으로
    flip = np.array([1.0, -1.0, 1.0])
    g_cam_cm = d["gt"][gi] @ d["R"].T + d["t"]
    g_cam = centered(g_cam_cm * flip / 100.0)
    up = (d["R"] @ np.array([0.0, 1.0, 0.0])) * flip                    # 진짜 위쪽이 내 좌표에서 가리키는 방향
    g_grav = g_cam @ rot_to_y(up).T
    sig = gt_signals(d)

    # 확인용: 정답을 화면에 투영한 점과 MediaPipe 2D의 거리 (카메라 파라미터·시간 맞춤이 맞는지). 시간을 ±3 정답 프레임 밀어서도 잼
    img = d["image"][t][:, COCO2MP, :2].astype(np.float64)
    reproj = {}
    for lag in range(-3, 4):
        j = np.clip(gi + lag, 0, n_gt - 1)
        px = project(d["gt"][j] @ d["R"].T + d["t"], d["K"], d["dist"])
        reproj[lag] = float(np.nanmedian(np.linalg.norm(px[det][:, BODY] - img[det][:, BODY], axis=2)))

    out = dict(seq=d["seq"], fps=fps, n_frames=int(d["total"]), n_eval=int(det.sum()), fail=1 - len(frames) / d["total"],
               filled=int((~det).sum()), tilt_true_deg=float(np.degrees(np.arccos(np.clip(up[1], -1, 1)))),
               reproj_px=reproj, gt_bone_cv=bone_cv(d["gt"][gi]), gt_frame_bone_cv=bone_cv(d["gt_frame"][gi]),
               gt_optim_vs_frame_mm=float(np.nanmean(np.linalg.norm(d["gt"][gi][:, BODY] - d["gt_frame"][gi][:, BODY], axis=2)) * 10),
               variants={})
    frame = dict(gi=gi, det=det, ankle_speed=sig["ankle_speed"][gi], yaw_rate=sig["yaw_rate"][gi])

    # 가속도는 앞뒤 프레임이 모두 검출된 프레임에서만
    ok3 = det.copy()
    ok3[1:] &= det[:-1]
    ok3[:-1] &= det[1:]
    ok3[[0, -1]] = False
    acc_g = np.zeros_like(g_cam)
    acc_g[1:-1] = (g_cam[2:] - 2 * g_cam[1:-1] + g_cam[:-2]) * fps ** 2

    gt_h = sig["pelvis_h"][gi]
    air = sig["air"][gi]
    jumps = runs_min(air, max(3, int(round(0.1 * fps))))
    jumps = [(s, e) for s, e in jumps if s > 0 and e < len(t) - 1]
    out["jumps"] = [dict(start=int(s), end=int(e), gt_lift=lift(gt_h, s, e)) for s, e in jumps]

    def axis_corr(p, m):
        """확인용: 축마다 정답과의 상관 (축 방향이 맞으면 셋 다 양수)"""
        return [float(np.corrcoef(p[m][:, BODY, c].ravel(), g_cam[m][:, BODY, c].ravel())[0, 1]) for c in range(3)]

    def measure(seq33, R_lvl, det, ok3):
        """(T,33,3) 좌표 하나를 정답과 비교. det: 평가할 프레임, ok3: 가속도를 잴 프레임"""
        p = centered(seq33[:, COCO2MP])
        fr = {}
        fr["mpjpe_cam"] = np.linalg.norm(p[:, BODY] - g_cam[:, BODY], axis=2).mean(1) * 1000
        fr["mpjpe_grav"] = np.linalg.norm(p[:, BODY] - g_grav[:, BODY], axis=2).mean(1) * 1000
        aligned, scale = procrustes(p[:, BODY], g_cam[:, BODY])
        fr["pa_mpjpe"] = np.linalg.norm(aligned - g_cam[:, BODY], axis=2).mean(1) * 1000
        for key, triples in ANGLES.items():
            fr[f"ang_{key}"] = np.mean([np.abs(joint_angle(p, *tr) - joint_angle(g_cam, *tr)) for tr in triples], axis=0)
        acc_p = np.zeros_like(p)
        acc_p[1:-1] = (p[2:] - 2 * p[1:-1] + p[:-2]) * fps ** 2
        v = dict(bone_cv=bone_cv(p[det]), scale=float(np.median(scale[det])),
                 accel=float(np.linalg.norm(acc_p[ok3][:, BODY] - acc_g[ok3][:, BODY], axis=2).mean()),
                 tilt_err_deg=float(np.degrees(np.arccos(np.clip((R_lvl @ up)[1], -1, 1)))),
                 mpjpe_filled=(float(fr["mpjpe_cam"][~det].mean()) if (~det).any() else None))
        return v, fr, p

    results = {}
    for name in VARIANTS:
        if name == "raw":
            _, raw, _, _ = pp.fill_gaps(frames, d["world"], d["image"])
            seq33, contact, R_lvl = raw, None, np.eye(3)
        else:
            seq33, contact, R_lvl = run_post(frames, d["world"], d["image"], fps, skip=None if name == "full" else name[3:])
        seq33 = seq33[keep]
        v, fr, p = measure(seq33, R_lvl, det, ok3)
        if name == "raw":
            out["axis_corr"] = axis_corr(p, det)
        if name != "raw":                                              # 높이 (골반 y가 바닥 기준 높이)
            h = seq33[:, [pp.L_HIP, pp.R_HIP], 1].mean(1)
            v.update(height_metrics(h, gt_h, det, jumps))
            if name == "full":
                pred_air = ~contact[keep]
                v["air_precision"] = float((pred_air & air).sum() / max(pred_air.sum(), 1))
                v["air_recall"] = float((pred_air & air).sum() / max(air.sum(), 1))
                v["air_frames_gt"], v["air_frames_pred"] = int(air.sum()), int(pred_air.sum())
        results[name] = (v, fr)

    out["standing_lean"] = standing_lean(d, keep, g_cam)

    if d.get("hmr") is not None:                                       # 몸 모델 기반 추정기 (s18이 만든 npz). MediaPipe가 검출한 프레임에서만 비교
        h = d["hmr"]
        pos = np.searchsorted(h["src_frames"], d["src_frames"][t])
        pos = np.clip(pos, 0, len(h["src_frames"]) - 1)
        has = h["src_frames"][pos] == d["src_frames"][t]               # 그 프레임의 GVHMR 결과가 있는지
        m = det & has
        ok3h = m.copy()
        ok3h[1:] &= m[:-1]
        ok3h[:-1] &= m[1:]
        ok3h[[0, -1]] = False
        v, fr, p = measure(h["world"][pos], np.eye(3), m, ok3h)
        v["n_missing"] = int((det & ~has).sum())
        v["axis_corr"] = axis_corr(p, m)
        gy = h["world_global"][pos][:, [pp.L_HIP, pp.R_HIP], 1].mean(1)   # 세계 좌표의 골반 높이 (y 위)
        v.update(height_metrics(gy, gt_h, m, jumps))
        fr = {k: np.where(m, x, np.nan) for k, x in fr.items()}        # GVHMR이 없는 프레임은 구간 평균에서 빠지게
        results[HMR] = (v, fr)

    # 제공 코드의 높이 보정: 검출된 프레임만 있으므로 같은 시간축으로 보간해서 비교
    prof = pp.provided_height_correction(d["world"])
    h_prof = np.interp(t, frames, prof[:, [pp.L_HIP, pp.R_HIP], 1].mean(1))
    results["provided"] = (height_metrics(h_prof, gt_h, det, jumps), {})
    return out, frame, results


def standing_lean(d, keep, g_cam):
    """기울기 보정이 기준으로 삼는 '다리를 펴고 서 있는 프레임'에서 엉덩이→발 방향이 수직에서 얼마나 벗어나 있는지.
    MediaPipe와 정답 각각: 벗어난 각도 [도], 깊이(z) 성분 (음수 = 엉덩이가 발보다 카메라 쪽)"""
    fps = d["fps"]
    pp.CONTACT.update(window_s=3.0, fps=fps, tol=0.04)
    _, raw, img, _ = pp.fill_gaps(d["frames"], d["world"], d["image"])
    seq = pp.fix_bones(pp.smooth(pp.hampel(raw, floor=0.01)[0], fps))
    contact, _, _ = pp.detect_contact(pp.smooth(pp.hampel(img, floor=2.0)[0], fps))
    stand = (contact & (pp.leg_straightness(seq) > 0.97))[keep]
    if stand.sum() < 5:
        return None
    out = {}
    for name, x, hips, ankles in (("mp", seq[keep], [pp.L_HIP, pp.R_HIP], [pp.L_ANKLE, pp.R_ANKLE]), ("gt", g_cam, [L_HIP, R_HIP], [L_AN, R_AN])):
        u = (x[stand][:, hips].mean(1) - x[stand][:, ankles].mean(1)).mean(0)
        u /= np.linalg.norm(u)
        out[f"{name}_deg"], out[f"{name}_z"] = float(np.degrees(np.arccos(np.clip(u[1], -1, 1)))), float(u[2])
    return out


def height_metrics(h, gt_h, det, jumps):
    """골반 높이: 시퀀스 중앙값을 뺀 뒤의 RMSE [cm] (바닥 기준점과 관절 정의 차이를 빼려고), 점프마다 올라간 높이 [m]"""
    e = (h[det] - np.median(h[det])) - (gt_h[det] - np.median(gt_h[det]))
    return dict(height_rmse=float(np.sqrt(np.mean(e ** 2)) * 100), jump_lift=[lift(h, s, e_) for s, e_ in jumps])


# ------------------------------------------------------------------ 모으기
def bootstrap_ci(x, n=10000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def paired(a, b):
    """시퀀스별 값 a, b (dict: 시퀀스 → 값)에서 b − a 의 평균과 95% 구간"""
    keys = [k for k in a if k in b and a[k] is not None and b[k] is not None]
    diff = np.array([b[k] - a[k] for k in keys])
    return dict(n=len(keys), mean=float(diff.mean()) if len(keys) else float("nan"), ci=bootstrap_ci(diff),
                n_lower=int((diff < 0).sum()))


def run(fps_tag, data_dir, results_dir, hmr=None):
    kp_dir, gt_dir = data_dir / "aist_keypoints" / f"fps{fps_tag}", data_dir / "aist_gt"
    hmr_dir = data_dir / f"aist_keypoints_{hmr}" / f"fps{fps_tag}" if hmr else None
    subset = (gt_dir / "subset.txt").read_text().split()
    per_seq, frames, res = {}, {}, {}
    for seq in subset:
        if not (kp_dir / f"{seq}.npz").exists():
            print(f"[없음] {seq}")
            continue
        d = load_sequence(seq, kp_dir, gt_dir, hmr_dir)
        if len(d["frames"]) < 30:
            print(f"[제외] {seq}: 검출된 프레임 {len(d['frames'])}개")
            per_seq[seq] = dict(seq=seq, n_frames=d["total"], n_eval=0, fail=1 - len(d["frames"]) / d["total"], variants={})
            continue
        per_seq[seq], frames[seq], res[seq] = evaluate_sequence(d)
        m = res[seq]
        print(f"[ok] {seq}: 평가 {per_seq[seq]['n_eval']}f, 실패율 {per_seq[seq]['fail'] * 100:.1f}%, 투영 {per_seq[seq]['reproj_px'][0]:.0f}px, "
              f"MPJPE raw {m['raw'][1]['mpjpe_cam'][frames[seq]['det']].mean():.0f} / full {m['full'][1]['mpjpe_cam'][frames[seq]['det']].mean():.0f} mm")

    # 구간 기준값: 평가한 모든 프레임에서 한 번
    pool = lambda key: np.concatenate([frames[s][key][frames[s]["det"]] for s in frames])   # noqa: E731
    thr = dict(fast=float(np.percentile(pool("ankle_speed"), 80)), rot=float(np.percentile(pool("yaw_rate"), 80)))
    for seq in frames:
        f, det = frames[seq], frames[seq]["det"]
        masks = dict(all=det, fast=det & (f["ankle_speed"] >= thr["fast"]), rot=det & (f["yaw_rate"] >= thr["rot"]))
        per_seq[seq]["segment_frames"] = {k: int(m.sum()) for k, m in masks.items()}
        for name, (v, fr) in res[seq].items():
            for key in fr:
                for sname, m in masks.items():
                    x = fr[key][m]
                    x = x[np.isfinite(x)]
                    v[f"{key}_{sname}"] = float(x.mean()) if len(x) >= MIN_SEG_FRAMES else None
            per_seq[seq]["variants"][name] = v

    ok = [s for s in per_seq if per_seq[s]["n_eval"] > 0]
    groups = dict(all=ok, gBR=[s for s in ok if s.startswith("gBR")], other=[s for s in ok if not s.startswith("gBR")])
    col = lambda seqs, var, key: {s: per_seq[s]["variants"][var].get(key) for s in seqs}   # noqa: E731
    mean = lambda dct: (float(np.mean([x for x in dct.values() if x is not None])) if any(x is not None for x in dct.values()) else None)  # noqa: E731
    seq_keys = [f"{k}_{s}" for k in FRAME_KEYS for s in SEGMENTS] + ["bone_cv", "accel", "scale", "tilt_err_deg", "height_rmse"]
    summary = {}
    for gname, seqs in groups.items():
        g = dict(n=len(seqs), means={}, full_minus_raw={}, ablation_minus_full={})
        for var in VARIANTS + ["provided"]:
            g["means"][var] = {k: mean(col(seqs, var, k)) for k in seq_keys if any(k in per_seq[s]["variants"][var] for s in seqs)}
        hs = [s for s in seqs if HMR in per_seq[s]["variants"]]          # GVHMR 결과가 있는 시퀀스끼리만 짝 비교
        if hs:
            g["hmr"] = dict(n=len(hs), means={k: mean(col(hs, HMR, k)) for k in seq_keys},
                            raw_means={k: mean(col(hs, "raw", k)) for k in seq_keys if k != "height_rmse"},
                            minus_raw={k: paired(col(hs, "raw", k), col(hs, HMR, k)) for k in seq_keys if k != "height_rmse"},
                            full_means={k: mean(col(hs, "full", k)) for k in seq_keys},
                            minus_full={k: paired(col(hs, "full", k), col(hs, HMR, k)) for k in seq_keys},
                            height_minus_full=paired(col(hs, "full", "height_rmse"), col(hs, HMR, "height_rmse")),
                            n_missing=int(sum(per_seq[s]["variants"][HMR]["n_missing"] for s in hs)),
                            axis_corr=np.mean([per_seq[s]["variants"][HMR]["axis_corr"] for s in hs], axis=0).tolist())
        for k in seq_keys:
            if k == "height_rmse":
                continue
            g["full_minus_raw"][k] = paired(col(seqs, "raw", k), col(seqs, "full", k))
        # 가설 4: 같은 시퀀스 안에서 빠른 구간이 전체보다 오차가 큰가 (원본)
        g["raw_segment_minus_all"] = {f"{k}_{sg}": paired(col(seqs, "raw", f"{k}_all"), col(seqs, "raw", f"{k}_{sg}"))
                                      for k in ("mpjpe_cam", "pa_mpjpe") for sg in ("fast", "rot")}
        # 사후 확인 (계획에 없던 비교): 기울기 보정만 뺀 후처리 − 원본
        g["no_level_minus_raw"] = {k: paired(col(seqs, "raw", k), col(seqs, "no_level", k)) for k in seq_keys if k != "height_rmse"}
        for var in VARIANTS[2:]:
            g["ablation_minus_full"][var] = {k: paired(col(seqs, "full", k), col(seqs, var, k)) for k in seq_keys}
        g["height"] = dict(full_minus_provided=paired(col(seqs, "provided", "height_rmse"), col(seqs, "full", "height_rmse")),
                           full_minus_no_flight=paired(col(seqs, "no_flight", "height_rmse"), col(seqs, "full", "height_rmse")))
        summary[gname] = g

    # 점프: 체공 구간을 모두 모아서
    jumps = []
    for s in ok:
        for i, j in enumerate(per_seq[s]["jumps"]):
            jumps.append(dict(seq=s, gt=j["gt_lift"], frames=j["end"] - j["start"] + 1,
                              **{v: per_seq[s]["variants"][v]["jump_lift"][i] for v in ("full", "no_flight", "provided", HMR)
                                 if v in per_seq[s]["variants"]}))
    jump = dict(n=len(jumps), n_seq=len({j["seq"] for j in jumps}))
    if jumps:
        jump["gt_mean_cm"] = float(np.mean([j["gt"] for j in jumps]) * 100)
        for v in ("full", "no_flight", "provided"):
            err = np.array([j[v] - j["gt"] for j in jumps]) * 100
            jump[v] = dict(mae_cm=float(np.abs(err).mean()), bias_cm=float(err.mean()))
        jh = [j for j in jumps if HMR in j]
        if jh:
            err = np.array([j[HMR] - j["gt"] for j in jh]) * 100
            err_f = np.array([j["full"] - j["gt"] for j in jh]) * 100
            jump[HMR] = dict(n=len(jh), mae_cm=float(np.abs(err).mean()), bias_cm=float(err.mean()), full_mae_cm_same_jumps=float(np.abs(err_f).mean()))
        for v in ("no_flight", "provided"):                            # 시퀀스 단위로 묶어서 |오차| 차이
            by = {}
            for j in jumps:
                by.setdefault(j["seq"], []).append((abs(j["full"] - j["gt"]) - abs(j[v] - j["gt"])) * 100)
            jump[f"full_minus_{v}_abs_cm"] = dict(mean=float(np.mean([np.mean(x) for x in by.values()])),
                                                  ci=bootstrap_ci([np.mean(x) for x in by.values()]), n=len(by))
        pa = [per_seq[s]["variants"]["full"] for s in ok]
        tp_p, tp_r = sum(v["air_precision"] * v["air_frames_pred"] for v in pa), sum(v["air_recall"] * v["air_frames_gt"] for v in pa)
        jump["air_frames_gt"], jump["air_frames_pred"] = sum(v["air_frames_gt"] for v in pa), sum(v["air_frames_pred"] for v in pa)
        jump["air_precision"] = tp_p / max(jump["air_frames_pred"], 1)
        jump["air_recall"] = tp_r / max(jump["air_frames_gt"], 1)

    sanity = dict(reproj_px_median={str(l): float(np.median([per_seq[s]["reproj_px"][l] for s in ok])) for l in range(-3, 4)},
                  gt_bone_cv=float(np.mean([per_seq[s]["gt_bone_cv"] for s in ok])),
                  gt_frame_bone_cv=float(np.mean([per_seq[s]["gt_frame_bone_cv"] for s in ok])),
                  gt_optim_vs_frame_mm=float(np.mean([per_seq[s]["gt_optim_vs_frame_mm"] for s in ok])),
                  tilt_true_deg=float(np.mean([per_seq[s]["tilt_true_deg"] for s in ok])),
                  standing_lean=(lambda L: dict(n=len(L), mp_deg_median=float(np.median([x["mp_deg"] for x in L])),
                                                gt_deg_median=float(np.median([x["gt_deg"] for x in L])),
                                                mp_z_mean=float(np.mean([x["mp_z"] for x in L])), gt_z_mean=float(np.mean([x["gt_z"] for x in L])),
                                                n_mp_toward_camera=int(sum(x["mp_z"] < 0 for x in L))))(
                      [per_seq[s]["standing_lean"] for s in ok if per_seq[s]["standing_lean"]]),
                  axis_corr=np.mean([per_seq[s]["axis_corr"] for s in ok], axis=0).tolist(),
                  scale_raw=float(np.mean([per_seq[s]["variants"]["raw"]["scale"] for s in ok])))
    total = sum(per_seq[s]["n_frames"] for s in per_seq)
    result = dict(fps=fps_tag, hmr=hmr, n_sequences=len(per_seq), n_evaluated=len(ok), frames_total=total,
                  frames_evaluated=sum(per_seq[s]["n_eval"] for s in ok),
                  fail_rate=float(1 - sum(per_seq[s]["n_frames"] * (1 - per_seq[s]["fail"]) for s in per_seq) / total),
                  thresholds=dict(fast_ankle_speed_mps=thr["fast"], rot_yaw_rate_dps=thr["rot"]),
                  sanity=sanity, summary=summary, jump=jump, jumps=jumps, per_seq=per_seq)
    out = results_dir / "capture"
    out.mkdir(parents=True, exist_ok=True)
    for s in per_seq.values():
        if "reproj_px" in s:
            s["reproj_px"] = {str(k): v for k, v in s["reproj_px"].items()}
    name = f"aist_fps{fps_tag}.json" if hmr in (None, HMR) else f"aist_fps{fps_tag}_{hmr}.json"   # gvhmr 말고 다른 추정기는 따로 저장
    json.dump(result, open(out / name, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return result


# ------------------------------------------------------------------ 표와 그림
def fmt(x, nd=1):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def fmt_diff(p, nd=1):
    return f"{p['mean']:+.{nd}f} [{p['ci'][0]:+.{nd}f}, {p['ci'][1]:+.{nd}f}]"


def write_summary(results_dir):
    out = results_dir / "capture"
    lines = ["# 캡처 정확도: MediaPipe와 후처리를 AIST++ 정답과 비교 (실험 C)", "",
             "`scripts/s17_gt_eval.py`가 만든 표. 숫자 전체는 같은 폴더의 `aist_fps*.json`.",
             "정답은 9대 카메라 삼각측량 결과(마커 모캡 아님)이고 길이 단위는 근사값이다. 차이의 [ ] 안은 시퀀스 단위 부트스트랩 95% 구간.", ""]
    for path in sorted(out.glob("aist_fps*.json")):
        r = json.load(open(path, encoding="utf-8"))
        th, sa = r["thresholds"], r["sanity"]
        lines += [f"## {r['fps']}fps ({r['n_evaluated']}시퀀스, 평가 {r['frames_evaluated']}프레임)", "",
                  f"- 검출 실패율 {r['fail_rate'] * 100:.1f}% (전체 {r['frames_total']}프레임)",
                  f"- 구간 기준: 발목 속도 {th['fast_ankle_speed_mps']:.2f} m/s 이상(fast), 골반 회전 {th['rot_yaw_rate_dps']:.0f} 도/s 이상(rot)",
                  f"- 확인: 정답을 화면에 투영한 점과 MediaPipe 2D의 거리 중앙값 {sa['reproj_px_median']['0']:.1f}px "
                  f"(정답을 1프레임 앞뒤로 밀면 {sa['reproj_px_median']['-1']:.1f} / {sa['reproj_px_median']['1']:.1f}px), "
                  f"카메라 기울기 {sa['tilt_true_deg']:.1f}도",
                  f"- 확인: 축마다 MediaPipe와 정답의 상관 x {sa['axis_corr'][0]:.2f}, y {sa['axis_corr'][1]:.2f}, z(깊이) {sa['axis_corr'][2]:.2f}. "
                  f"MediaPipe 몸 크기 ÷ 정답 몸 크기 {1 / sa['scale_raw']:.2f}",
                  f"- 다리를 펴고 서 있는 프레임이 있는 {sa['standing_lean']['n']}시퀀스에서 엉덩이→발 방향이 수직에서 벗어난 각도(중앙값): "
                  f"MediaPipe {sa['standing_lean']['mp_deg_median']:.1f}도, 정답 {sa['standing_lean']['gt_deg_median']:.1f}도. "
                  f"깊이 성분 평균 MediaPipe {sa['standing_lean']['mp_z_mean']:.2f}, 정답 {sa['standing_lean']['gt_z_mean']:.3f} "
                  f"(MediaPipe가 카메라 쪽으로 기운 시퀀스 {sa['standing_lean']['n_mp_toward_camera']}개)",
                  f"- 정답 자체의 뼈 길이 변동계수 {sa['gt_bone_cv']:.1f}% (프레임별 삼각측량 버전은 {sa['gt_frame_bone_cv']:.1f}%), "
                  f"두 정답 버전의 차이 {sa['gt_optim_vs_frame_mm']:.1f}mm", ""]
        for gname, title in (("all", "전체"), ("gBR", "브레이크"), ("other", "나머지 장르")):
            g = r["summary"][gname]
            lines += [f"### {title} ({g['n']}시퀀스)", "", "| 지표 | 구간 | 원본 | 후처리 전체 | 차이 (후처리 − 원본) | 좋아진 시퀀스 |", "|---|---|---|---|---|---|"]
            for key, label in (("mpjpe_cam", "MPJPE 카메라 기준 [mm]"), ("mpjpe_grav", "MPJPE 수직 기준 [mm]"), ("pa_mpjpe", "PA-MPJPE [mm]"),
                               ("ang_knee", "무릎 각도 [도]"), ("ang_hip", "엉덩이 각도 [도]"), ("ang_elbow", "팔꿈치 각도 [도]")):
                for s in SEGMENTS:
                    k = f"{key}_{s}"
                    p = g["full_minus_raw"][k]
                    lines.append(f"| {label} | {s} | {fmt(g['means']['raw'][k])} | {fmt(g['means']['full'][k])} | {fmt_diff(p)} | {p['n_lower']}/{p['n']} |")
            for k, label, nd in (("bone_cv", "뼈 길이 변동계수 [%]", 1), ("accel", "가속도 오차 [m/s²]", 1), ("tilt_err_deg", "진짜 수직과 결과의 y축 사이 각도 [도]", 1)):
                p = g["full_minus_raw"][k]
                lines.append(f"| {label} | all | {fmt(g['means']['raw'][k], nd)} | {fmt(g['means']['full'][k], nd)} | {fmt_diff(p, nd)} | {p['n_lower']}/{p['n']} |")
            lines.append("")
        for gname, title in (("all", "전체"), ("gBR", "브레이크"), ("other", "나머지 장르")):
            hm = r["summary"][gname].get("hmr")
            if not hm:
                continue
            lines += [f"### GVHMR 대 MediaPipe 원본: {title} ({hm['n']}시퀀스, MediaPipe가 검출한 프레임에서 비교)", "",
                      "| 지표 | 구간 | MediaPipe 원본 | GVHMR | 차이 (GVHMR − 원본) | 좋아진 시퀀스 |", "|---|---|---|---|---|---|"]
            for key, label in (("mpjpe_cam", "MPJPE 카메라 기준 [mm]"), ("pa_mpjpe", "PA-MPJPE [mm]"), ("ang_knee", "무릎 각도 [도]"),
                               ("ang_hip", "엉덩이 각도 [도]"), ("ang_elbow", "팔꿈치 각도 [도]")):
                for sg in SEGMENTS:
                    k = f"{key}_{sg}"
                    p = hm["minus_raw"][k]
                    lines.append(f"| {label} | {sg} | {fmt(hm['raw_means'][k])} | {fmt(hm['means'][k])} | {fmt_diff(p)} | {p['n_lower']}/{p['n']} |")
            for k, label in (("bone_cv", "뼈 길이 변동계수 [%]"), ("accel", "가속도 오차 [m/s²]")):
                p = hm["minus_raw"][k]
                lines.append(f"| {label} | all | {fmt(hm['raw_means'][k])} | {fmt(hm['means'][k])} | {fmt_diff(p)} | {p['n_lower']}/{p['n']} |")
            lines += ["", "GVHMR − 후처리 전체 (같은 시퀀스): " + ", ".join(
                f"{lab} {fmt(hm['full_means'][k])} → {fmt(hm['means'][k])}, {fmt_diff(hm['minus_full'][k])}" for k, lab in (
                    ("mpjpe_cam_all", "MPJPE"), ("pa_mpjpe_all", "PA-MPJPE"), ("pa_mpjpe_fast", "PA-MPJPE fast"), ("pa_mpjpe_rot", "PA-MPJPE rot"),
                    ("ang_knee_all", "무릎 각도"), ("accel", "가속도 오차")))]
            lines += ["", f"GVHMR 축 상관 x {hm['axis_corr'][0]:.2f}, y {hm['axis_corr'][1]:.2f}, z {hm['axis_corr'][2]:.2f}. GVHMR 결과가 없어서 뺀 프레임 {hm['n_missing']}개. "
                      f"골반 높이 RMSE {fmt(hm['means']['height_rmse'])}cm (GVHMR − 내 후처리 {fmt_diff(hm['height_minus_full'])})"
                      + (f". 점프 {r['jump'][HMR]['n']}개의 높이 오차: GVHMR {r['jump'][HMR]['mae_cm']:.1f}cm, 내 후처리 {r['jump'][HMR]['full_mae_cm_same_jumps']:.1f}cm"
                         if gname == "all" and HMR in r["jump"] else ""), ""]
        g = r["summary"]["all"]
        lines += ["### 한 단계씩 뺐을 때 (뺀 것 − 전체, 전체 시퀀스). 양수면 그 단계가 오차를 줄이고 있었다는 뜻", "",
                  "| 뺀 단계 | MPJPE 수직 기준 all | fast | rot | PA-MPJPE all | fast | 무릎 각도 all | 가속도 오차 | 뼈 길이 CV |", "|---|---|---|---|---|---|---|---|---|"]
        for var in VARIANTS[2:]:
            a = g["ablation_minus_full"][var]
            lines.append(f"| {var[3:]} | " + " | ".join(fmt_diff(a[k]) for k in ("mpjpe_grav_all", "mpjpe_grav_fast", "mpjpe_grav_rot", "pa_mpjpe_all",
                                                                                 "pa_mpjpe_fast", "ang_knee_all", "accel", "bone_cv")) + " |")
        nl, sm = g["no_level_minus_raw"], g["raw_segment_minus_all"]
        lines += ["", "원본에서 같은 시퀀스의 (구간 − 전체): " + ", ".join(f"{lab} {fmt_diff(sm[k])} ({sm[k]['n']}시퀀스)" for k, lab in (
                      ("mpjpe_cam_fast", "MPJPE fast"), ("mpjpe_cam_rot", "MPJPE rot"), ("pa_mpjpe_fast", "PA-MPJPE fast"), ("pa_mpjpe_rot", "PA-MPJPE rot"))),
                  "", "사후 확인 (계획에 없던 비교): 기울기 보정만 뺀 후처리 − 원본. "
                  + ", ".join(f"{lab} {fmt_diff(nl[k])} ({nl[k]['n_lower']}/{nl[k]['n']})" for k, lab in (
                      ("mpjpe_cam_all", "MPJPE 카메라 기준 all"), ("mpjpe_cam_fast", "fast"), ("mpjpe_cam_rot", "rot"), ("pa_mpjpe_all", "PA-MPJPE all")))]
        j, h = r["jump"], g["height"]
        lines += ["", "### 높이", "",
                  f"- 골반 높이 RMSE [cm] (중앙값을 뺀 뒤): 제공 {fmt(g['means']['provided']['height_rmse'])}, 체공 높이 뺀 것 {fmt(g['means']['no_flight']['height_rmse'])}, "
                  f"전체 {fmt(g['means']['full']['height_rmse'])}. 전체 − 제공 {fmt_diff(h['full_minus_provided'])}, 전체 − 체공 뺀 것 {fmt_diff(h['full_minus_no_flight'])}"]
        if j["n"]:
            lines += [f"- 정답의 체공 구간 {j['n']}개 ({j['n_seq']}시퀀스), 정답 평균 높이 {j['gt_mean_cm']:.1f}cm",
                      "- 점프 높이 오차 [cm] (평균 절대 오차 / 평균 부호 오차): " + ", ".join(
                          f"{lab} {j[v]['mae_cm']:.1f} / {j[v]['bias_cm']:+.1f}" for v, lab in (("provided", "제공"), ("no_flight", "체공 높이 뺀 것"), ("full", "전체"))),
                      f"- |오차| 차이: 전체 − 제공 {fmt_diff(j['full_minus_provided_abs_cm'])}, 전체 − 체공 뺀 것 {fmt_diff(j['full_minus_no_flight_abs_cm'])}",
                      f"- 체공 프레임 판정: 정답 {j['air_frames_gt']}프레임, 내 판정 {j['air_frames_pred']}프레임, 정밀도 {j['air_precision']:.2f}, 재현율 {j['air_recall']:.2f}"]
        lines.append("")
    p30, p60 = out / "aist_fps30.json", out / "aist_fps60.json"
    if p30.exists() and p60.exists():                                  # 프레임 속도만 바꿨을 때 (같은 시퀀스끼리 60fps − 30fps)
        a, b = (json.load(open(p, encoding="utf-8"))["per_seq"] for p in (p30, p60))
        both = [s for s in a if s in b and a[s]["n_eval"] and b[s]["n_eval"]]
        lines += ["## 프레임 속도의 영향 (같은 시퀀스의 60fps − 30fps)", "", "| 비교 대상 | MPJPE 카메라 기준 all | fast | rot | PA-MPJPE all | fast | rot |", "|---|---|---|---|---|---|---|"]
        for var, lab in (("raw", "원본"), ("full", "후처리 전체")):
            cells = [paired({s: a[s]["variants"][var].get(k) for s in both}, {s: b[s]["variants"][var].get(k) for s in both})
                     for k in ("mpjpe_cam_all", "mpjpe_cam_fast", "mpjpe_cam_rot", "pa_mpjpe_all", "pa_mpjpe_fast", "pa_mpjpe_rot")]
            lines.append(f"| {lab} | " + " | ".join(f"{fmt_diff(c)} ({c['n']})" for c in cells) + " |")
        fa = sum(a[s]["n_frames"] * a[s]["fail"] for s in a) / sum(a[s]["n_frames"] for s in a)
        fb = sum(b[s]["n_frames"] * b[s]["fail"] for s in b) / sum(b[s]["n_frames"] for s in b)
        lines += ["", f"검출 실패율 30fps {fa * 100:.1f}%, 60fps {fb * 100:.1f}%. 구간(fast, rot)은 fps마다 기준값을 따로 정해서 프레임 구성이 조금 다르다.", ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"표 → {out / 'summary.md'}")


def figures(results_dir, data_dir, fps_tag=30):
    r = json.load(open(results_dir / "capture" / f"aist_fps{fps_tag}.json", encoding="utf-8"))
    fig_dir = results_dir / "figures"
    g = r["summary"]["all"]

    # 그림 1: 원본 대 후처리 (구간별), 단계별 효과
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
    seg_label = ["all frames", "fast ankle\n(top 20%)", "fast pelvis turn\n(top 20%)"]
    for a, key, title in ((ax[0], "mpjpe_grav", "MPJPE, hip-centered, upright reference (mm)"), (ax[1], "pa_mpjpe", "PA-MPJPE (mm)")):
        x = np.arange(3)
        bars = [("raw", C_RAW, "raw MediaPipe", g["means"]["raw"]), ("full", C_FULL, "post-processed", g["means"]["full"])]
        width = 0.76 / len(bars)
        for i, (var, col, lab, means) in enumerate(bars):
            off = (i - (len(bars) - 1) / 2) * width
            vals = [means[f"{key}_{s}"] for s in SEGMENTS]
            a.bar(x + off, vals, width * 0.95, color=col, label=lab)
            for xi, v in zip(x + off, vals):
                a.text(xi, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=9, color=INK)
        a.set_xticks(x, seg_label)
        a.set_title(title, loc="left", color=INK, fontsize=10)
        a.set_ylim(0, max(g["means"][v][f"{key}_{s}"] for s in SEGMENTS for v in ("raw", "full")) * 1.3)
    ax[0].legend(frameon=False, loc="upper left", ncol=2)
    names = VARIANTS[2:]
    y = np.arange(len(names))[::-1]
    for off, key, col, lab in ((0.2, "mpjpe_grav_all", C_FULL, "all frames"), (-0.2, "mpjpe_grav_fast", "#f47230", "fast ankle")):
        d = [g["ablation_minus_full"][n][key] for n in names]
        m = np.array([p["mean"] for p in d])
        lo, hi = np.array([p["ci"][0] for p in d]), np.array([p["ci"][1] for p in d])
        ax[2].errorbar(m, y + off, xerr=[m - lo, hi - m], fmt="o", color=col, ms=5, capsize=2, label=lab)
    ax[2].axvline(0, color="#c2c2c2", lw=1)
    ax[2].set_yticks(y, [f"without {n[3:]}" for n in names])
    ax[2].set_title("Change in MPJPE when one step is removed (mm, 95% CI)\n> 0: the step was reducing error", loc="left", color=INK, fontsize=10)
    ax[2].legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(fig_dir / "capture_accuracy.png", dpi=150)
    plt.close(fig)

    # 그림 3: GVHMR이 있는 시퀀스끼리 원본·후처리·GVHMR (시퀀스 수가 다를 수 있어서 그림 1과 따로 그림)
    if "hmr" in g:
        hm = g["hmr"]
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw=dict(width_ratios=[1, 1, 0.9]))
        bars = [(C_RAW, "raw MediaPipe", hm["raw_means"]), (C_FULL, "post-processed", hm["full_means"]), ("#00b894", "GVHMR", hm["means"])]
        x = np.arange(3)
        for a, key, title in ((ax[0], "mpjpe_cam", "MPJPE, hip-centered (mm)"), (ax[1], "pa_mpjpe", "PA-MPJPE (mm)")):
            for i, (col, lab, means) in enumerate(bars):
                vals = [means[f"{key}_{sg}"] for sg in SEGMENTS]
                a.bar(x + (i - 1) * 0.26, vals, 0.25, color=col, label=lab)
                for xi, v in zip(x + (i - 1) * 0.26, vals):
                    a.text(xi, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=INK)
            a.set_xticks(x, seg_label)
            a.set_title(title, loc="left", color=INK, fontsize=10)
            a.set_ylim(0, max(m[f"{key}_{sg}"] for _, _, m in bars for sg in SEGMENTS) * 1.3)
        ax[0].legend(frameon=False, loc="upper left", ncol=3, fontsize=9, columnspacing=1.0, handlelength=1.2)
        keys = [("ang_knee_all", "knee"), ("ang_hip_all", "hip"), ("ang_elbow_all", "elbow")]
        for i, (col, lab, means) in enumerate(bars):
            vals = [means[k] for k, _ in keys]
            ax[2].bar(x + (i - 1) * 0.26, vals, 0.25, color=col)
            for xi, v in zip(x + (i - 1) * 0.26, vals):
                ax[2].text(xi, v + 0.2, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=INK)
        ax[2].set_xticks(x, [k for _, k in keys])
        ax[2].set_title("Joint angle error (deg)", loc="left", color=INK, fontsize=10)
        fig.suptitle(f"AIST++, {hm['n']} sequences with GVHMR output (same frames for all three)", x=0.01, ha="left", fontsize=10, color=INK2)
        fig.tight_layout()
        fig.savefig(fig_dir / "capture_gvhmr.png", dpi=150)
        plt.close(fig)

    # 그림 2: 골반 높이 예시 (정답 체공 구간이 가장 많은 시퀀스)
    if r["jump"]["n"]:
        count = {}
        for j in r["jumps"]:
            count[j["seq"]] = count.get(j["seq"], 0) + 1
        seq = max(sorted(count), key=lambda s: count[s] if not s.split("_")[1] == "sFM" else 0)
        d = load_sequence(seq, data_dir / "aist_keypoints" / f"fps{fps_tag}", data_dir / "aist_gt")
        _, fr, res = evaluate_sequence(d)
        frames, fps = d["frames"], d["fps"]
        t = np.arange(frames.min(), frames.max() + 1)[:len(fr["gi"])]
        sig = gt_signals(d)
        full, _, _ = run_post(frames, d["world"], d["image"], fps)
        h_full = full[:len(t), [pp.L_HIP, pp.R_HIP], 1].mean(1)
        prof = pp.provided_height_correction(d["world"])
        h_prof = np.interp(t, frames, prof[:, [pp.L_HIP, pp.R_HIP], 1].mean(1))
        h_gt = sig["pelvis_h"][fr["gi"]]
        fig, a = plt.subplots(figsize=(10, 3.4))
        tt = t / fps
        for s_, e_ in pp.runs_of(sig["air"][fr["gi"]]):
            a.axvspan(tt[s_], tt[e_], color="#e7e7e7", lw=0)
        a.plot(tt, (h_gt - np.median(h_gt)) * 100, color=C_GT, lw=1.8, label="ground truth (AIST++)")
        a.plot(tt, (h_prof - np.median(h_prof)) * 100, color="#f47230", lw=1.2, label="provided height correction")
        a.plot(tt, (h_full - np.median(h_full)) * 100, color=C_FULL, lw=1.2, label="my post-processing")
        a.set_xlabel("time (s)")
        a.set_ylabel("pelvis height − median (cm)")
        a.set_title(f"Pelvis height, {seq.replace('_cAll', '')} (gray: airborne in ground truth)", loc="left", color=INK, fontsize=10)
        a.set_ylim(top=a.get_ylim()[1] + 9)
        a.legend(frameon=False, ncol=3, loc="upper right")
        fig.tight_layout()
        fig.savefig(fig_dir / "capture_height.png", dpi=150)
        plt.close(fig)
    print(f"그림 → {fig_dir}/capture_*.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    ap.add_argument("--fps", type=int, default=30, help="data/aist_keypoints/fps<값> 을 평가")
    ap.add_argument("--hmr", default=None, help="몸 모델 기반 추정기 결과도 같이 평가 (gvhmr → data/aist_keypoints_gvhmr/fps<값>, s18이 만듦. gemx → data/aist_keypoints_gemx, s28이 만듦, 결과는 aist_fps<값>_gemx.json)")
    ap.add_argument("--figures-only", action="store_true")
    a = ap.parse_args()
    data_dir, results_dir = Path(a.data_dir), Path(a.results_dir)
    if not a.figures_only:
        r = run(a.fps, data_dir, results_dir, a.hmr)
        g = r["summary"]["all"]
        print(f"\n{r['n_evaluated']}시퀀스, 실패율 {r['fail_rate'] * 100:.1f}%  MPJPE(수직 기준) raw {g['means']['raw']['mpjpe_grav_all']:.1f} → "
              f"full {g['means']['full']['mpjpe_grav_all']:.1f} mm,  PA raw {g['means']['raw']['pa_mpjpe_all']:.1f} → full {g['means']['full']['pa_mpjpe_all']:.1f} mm")
    if a.hmr not in (None, HMR):                                       # 다른 추정기(gemx 등)는 json만. 요약 표와 그림은 그대로 둔다
        return
    write_summary(results_dir)
    figures(results_dir, data_dir, 30 if (results_dir / "capture" / "aist_fps30.json").exists() else a.fps)


if __name__ == "__main__":
    main()
