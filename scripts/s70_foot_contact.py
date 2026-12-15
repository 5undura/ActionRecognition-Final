"""
[70단계] 디딤 판정 C1: 세계 좌표의 높이·속도 규칙에 화면 2D 단서를 더한다 (docs/mocap/mocap_foot_slide2.md)

발마다 다음이 모두 맞으면 디딤이다.
  높이   뒤꿈치·발끝 중 낮은 점이 바닥(y=0)에서 h [m] 안
  움직임 3D 발목 수평 속도 < v [m/s]
         또는 (화면 2D 단서) MediaPipe 2D 뒤꿈치·발끝의 화면 속도(5프레임 중앙값 필터 뒤, 둘 중 큰 값)를
         몸 크기(시퀀스의 MediaPipe 2D 어깨 중심~엉덩이 중심 거리 중앙값, px)로 나눈 값 < k [몸/초],
         그 발 가시도 ≥ 0.5, MediaPipe 검출 프레임, 고정 카메라 구간일 때만
  길이   0.1초 이상 이어진 구간
고정 카메라 구간: 프레임별 세계→카메라 회전이 시퀀스 평균 회전과 STATIC_DEG(15도) 안.
k=None 이면 화면 단서를 쓰지 않는다 (3D 규칙만).

움직이는 카메라용 (docs/mocap/mocap_cam_contact.md, 기존 함수의 기본 동작은 그대로):
  static_from_bg     배경 움직임(s83_bg_motion.py의 bg_shift_pct)으로 고정 카메라 판정 (M1, M3)
  foot_speed_2d_comp 앞뒤 프레임 발 위치를 배경 호모그래피로 이 프레임 화면에 옮긴 뒤 잰 2D 발 속도 (M2, M3)

사후 C2 (gemx_contact): GEM-X 접촉 확률(s70_gemx_contact.py)에서 발마다 발목·발 중 큰 값 > p.

MediaPipe 33관절 번호: 엉덩이 23/24, 발목 27/28, 뒤꿈치 29/30, 발끝 31/32, 어깨 11/12.
"""
import numpy as np
from scipy.ndimage import median_filter

FEET = ((27, (29, 31)), (28, (30, 32)))       # (발목, (뒤꿈치, 발끝)): 왼발, 오른발
STATIC_DEG = 15.0
VIS_MIN = 0.5
MIN_SEC = 0.1


def drop_short(mask, n):
    """True가 n프레임 미만으로 이어진 구간을 지운다. mask: (T,) bool"""
    out = mask.copy()
    T, t = len(out), 0
    while t < T:
        if out[t]:
            e = t
            while e + 1 < T and out[e + 1]:
                e += 1
            if e - t + 1 < n:
                out[t:e + 1] = False
            t = e + 1
        else:
            t += 1
    return out


def min_frames(fps):
    return max(2, int(round(MIN_SEC * fps)))


def mean_rotation(R):
    """회전 행렬들 (T,3,3)의 평균에 가장 가까운 회전"""
    U, _, Vt = np.linalg.svd(R.mean(0))
    return U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def static_frames(R, deg=STATIC_DEG):
    """프레임별 회전이 시퀀스 평균 회전과 deg도 안인 프레임 (T,) bool"""
    R0 = mean_rotation(R)
    tr = np.trace(np.transpose(R, (0, 2, 1)) @ R0, axis1=1, axis2=2)
    return np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1))) < deg


def body_size_px(img, det):
    """MediaPipe 2D 어깨 중심~엉덩이 중심 거리의 중앙값 [px]. img: (T,33,2), det: (T,) bool"""
    sh, hp = img[det][:, [11, 12]].mean(1), img[det][:, [23, 24]].mean(1)
    return float(np.median(np.linalg.norm(sh - hp, axis=1)))


def foot_speed_2d(img, vis, det, fps):
    """발마다 화면 속도 / 몸 크기 [몸/초] (T,2). 검출 안 된 프레임, 가시도가 낮은 프레임은 inf"""
    body = body_size_px(img, det)
    out = np.full((len(img), 2), np.inf)
    for f, (_, pts) in enumerate(FEET):
        p = img[:, list(pts)].astype(np.float64)                              # (T,2점,2)
        p = np.where(det[:, None, None], p, np.nan)
        idx = np.arange(len(p))
        for j in range(2):                                                    # 빈 프레임은 필터 전에 보간 (속도는 아래에서 다시 막음)
            for c in range(2):
                v = p[:, j, c]
                ok = np.isfinite(v)
                if ok.sum() >= 2:
                    p[:, j, c] = np.interp(idx, idx[ok], v[ok])
        p = median_filter(p, size=(5, 1, 1), mode="nearest")
        sp = np.linalg.norm(np.gradient(p, axis=0), axis=2).max(1) * fps / body
        good = det & (vis[:, list(pts)].min(1) >= VIS_MIN)
        out[good, f] = sp[good]
    return out


def warp(H, p):
    """호모그래피 H (T,3,3)로 점 p (T,N,2)를 옮긴다"""
    q = np.concatenate([p, np.ones(p.shape[:-1] + (1,))], -1) @ np.transpose(H, (0, 2, 1))
    return q[..., :2] / q[..., 2:3]


def foot_speed_2d_comp(img, vis, det, fps, H):
    """M2 (docs/mocap/mocap_cam_contact.md 2.2): foot_speed_2d와 같되 카메라 움직임을 뺀 속도.
    H: (T,3,3) 앞 프레임 → 이 프레임 배경 호모그래피 (첫 프레임은 무시). 이웃 프레임 발 위치를 이 프레임 화면으로 옮긴 뒤
    가운데 차분 v_t = (H_{t+1}^-1 p_{t+1} − H_t p_{t-1}) / 2. 모든 H가 단위 행렬이면 foot_speed_2d와 같다."""
    body = body_size_px(img, det)
    T = len(img)
    out = np.full((T, 2), np.inf)
    H = np.asarray(H, np.float64)
    Hinv = np.linalg.inv(H)
    for f, (_, pts) in enumerate(FEET):
        p = img[:, list(pts)].astype(np.float64)
        p = np.where(det[:, None, None], p, np.nan)
        idx = np.arange(T)
        for j in range(2):
            for c in range(2):
                v = p[:, j, c]
                ok = np.isfinite(v)
                if ok.sum() >= 2:
                    p[:, j, c] = np.interp(idx, idx[ok], v[ok])
        p = median_filter(p, size=(5, 1, 1), mode="nearest")
        d = np.zeros_like(p)
        if T >= 2:
            nxt = warp(Hinv[1:], p[1:])                                       # t+1 → t 화면 (t = 0..T-2)
            prv = warp(H[1:], p[:-1])                                         # t-1 → t 화면 (t = 1..T-1)
            d[1:-1] = (nxt[1:] - prv[:-1]) / 2
            d[0] = nxt[0] - p[0]
            d[-1] = p[-1] - prv[-1]
        sp = np.linalg.norm(d, axis=2).max(1) * fps / body
        good = det & (vis[:, list(pts)].min(1) >= VIS_MIN)
        out[good, f] = sp[good]
    return out


def static_from_bg(shift, ok, fallback, thr):
    """M1·M3 고정 카메라 판정: 배경 이동 [%/초]의 5프레임 중앙값 < thr. 배경을 못 잰 프레임(ok False)은 fallback (static_frames)"""
    s = np.where(ok, shift, np.nan).astype(np.float64)
    idx = np.arange(len(s))
    good = np.isfinite(s)
    if good.sum() >= 1:
        s = np.interp(idx, idx[good], s[good])                                # 필터 전에 빈 값 보간 (아래에서 fallback으로 덮음)
        s = median_filter(s, size=5, mode="nearest")
        st = s < thr
    else:
        st = np.zeros(len(s), bool)
    return np.where(good, st, np.asarray(fallback, bool))


def contact_c1(W, fps, h, v, k=None, img=None, vis=None, det=None, static=None, v2d=None):
    """디딤 판정 (T,2) = 왼발, 오른발. W: (T,33,3) 세계 좌표 (y 위, 바닥 y=0).
    v2d: 미리 잰 2D 발 속도 (T,2) [몸/초] (M2·M3의 foot_speed_2d_comp). 없으면 foot_speed_2d (지금과 같음)"""
    T = len(W)
    if k is not None and v2d is None:
        v2d = foot_speed_2d(img, vis, det, fps)
    out = []
    for f, (ank, pts) in enumerate(FEET):
        low = W[:, list(pts), 1].min(1)
        speed = np.linalg.norm(np.gradient(W[:, ank][:, [0, 2]], axis=0), axis=1) * fps
        still = speed < v
        if k is not None:
            cue = v2d[:, f] < k
            if static is not None:
                cue &= static
            still = still | cue
        out.append(drop_short((low < h) & still, min_frames(fps)))
    return np.stack(out, 1) if T else np.zeros((0, 2), bool)


def gemx_contact(prob, fps, p):
    """사후 C2: GEM-X 접촉 확률 (T,6: 왼발목, 왼발, 오른발목, 오른발, 왼손목, 오른손목) → (T,2)"""
    left, right = prob[:, [0, 1]].max(1) > p, prob[:, [2, 3]].max(1) > p
    n = min_frames(fps)
    return np.stack([drop_short(left, n), drop_short(right, n)], 1)


def contact_c3(c1, prob, fps, p):
    """C3 (docs/mocap/mocap_contact_recall.md): C1 판정 (T,2) 에 GEM-X 접촉 확률이 p 를 넘는 프레임(gemx_contact, 짧은 구간 지움)을 더한다"""
    return np.asarray(c1, bool) | gemx_contact(prob, fps, p)


def counts(pred, gt, mask):
    """정밀도·재현율 계산용 개수 (발·프레임 단위). mask: (T,) 평가 프레임"""
    m = mask[:, None] & np.ones_like(pred, bool)
    return dict(tp=int((pred & gt & m).sum()), n_pred=int((pred & m).sum()), n_gt=int((gt & m).sum()), n=int(m.sum()))


def prf(c):
    p = c["tp"] / max(c["n_pred"], 1)
    r = c["tp"] / max(c["n_gt"], 1)
    return dict(precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-12), pred_ratio=c["n_pred"] / max(c["n"], 1), gt_ratio=c["n_gt"] / max(c["n"], 1))
