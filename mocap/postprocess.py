"""
GEM-X 결과 하나를 BVH와 관절 파일로 만드는 후처리 (mocap/run.py의 마지막 단계, GPU 필요 없음)

순서는 보고서 6장에서 고른 설정 그대로다 (docs/mocap/mocap_foot_slide2.md, scripts/s72_foot_slide2_posthoc.py의 C1F1).
  1. GEM-X 카메라 좌표·세계 좌표를 MediaPipe 33관절 자리로 바꾼다 (s28.soma_names_to_mp33).
  2. 골반 높이 복원 + 공중 판정 규칙 c + 공중 구간 앞뒤 잇기 = s26.height_with_rule의 ce. 몸 전체를 수직으로 옮긴다.
     (ce는 공중으로 들어가고 나오는 프레임에서 골반이 수십 cm 건너뛰던 것을 고친 것, results/capture/mocap_height_step.md)
  3. 디딤 판정. 기본 C1 = 3D 발 높이·속도 + MediaPipe 2D 발 속도 (s70_foot_contact.contact_c1, AIST++에서 고른 h 0.12, v 0.5, k 0.5).
     --contact c2 이면 GEM-X 접촉 확률 0.25 넘는 프레임 (gemx_batch.py --save-contact 로 저장한 값이 있을 때만).
  4. 디딘 발목이 수평으로 안 움직이게 몸 전체를 옮긴다 (s36.fix_trajectory, F1).
  5. SOMA 뼈대로 BVH를 쓰고, 다시 읽어 순운동학으로 관절을 구해 원래 관절과 거리를 잰다 (s35.skeleton, write_bvh, fk_from_bvh).
옮기는 것은 몸 전체(골반 위치)뿐이라 관절 각도는 GEM-X 그대로다.

출력 (<out>/<이름>):
  <이름>.bvh            SOMA 뼈대 (손가락 빼면 관절 수가 줄어든다), 단위 m가 아니라 BVH 관례대로 cm
  <이름>_joints.npz     world_mp33 (T,33,3) [m] y 위·바닥 y=0, joints_soma (T,J,3) BVH와 같은 관절,
                        contact (T,2) 왼발·오른발 디딤, air (T,) 공중, root_shift (T,3) 옮긴 양, src_frames, fps,
                        contact_prob (T,6) GEM-X 접촉 확률 (있을 때만)
  <이름>_mixamo.bvh     같은 동작을 Mixamo 이름 22관절 뼈대로 (mocap/retarget.py, T자세·+Z 앞·+Y 위 그대로). 목 두 마디를 하나로 합쳐서
                        머리 위치가 SOMA BVH와 조금 다를 수 있고, 그 차이를 보고 파일 skeletons에 적는다
  <이름>_report.json    프레임 수, 디딤·공중 비율, 옮긴 양, BVH 왕복 오차, 조각 경고 등
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

C1 = dict(h=0.12, v=0.5, k=0.5)          # results/capture/foot_slide2_tune.json 의 c1 (AIST++ 처음 30 시퀀스에서 고름)
C2_THRESHOLD = 0.25                     # docs/mocap/mocap_foot_slide2.md 사후 비교 C2
C3_P = 0.4                              # C3 = C1 ∪ GEM-X 접촉(확률 > p) 의 p (docs/mocap/mocap_contact_recall.md), 조정 세트에서 고른 값 (results/capture/mocap_contact_recall.md)
HEIGHT_RULE = "ce"                      # s26.height_with_rule. 보고서 표 13·14와 s72 C1F1은 c (ce와 공중 프레임 높이만 다름)
HIPS = (23, 24)
CAM_CONTACT = "m0"                      # 움직이는 카메라 디딤 판정 (docs/mocap/mocap_cam_contact.md). m0 = 지금 그대로
CAM_THR = dict(m1=30.0, m3=30.0)        # M1·M3 배경 이동 문턱 [%/초], 조정 세트에서 고른 값 (results/capture/mocap_cam_contact.json tune.chosen_thr)
PATH_MODE = "p0"                        # 골반 수평 경로 (docs/mocap/mocap_drift.md). p0 = 지금 그대로
PATH_TAU = 2.0                          # P2 차단 주기 τ [초], 조정 세트에서 고른 값 (results/capture/mocap_drift.md). 기본 p0 에서는 안 쓴다
PATH_EPS = 0.0                          # P4 디딘 프레임 몫 ε (docs/mocap/mocap_drift.md 9절), 조정 세트에서 고른 값 (results/capture/mocap_drift.md P4)
PATH_P4_DILATE = 2                      # P4: 디딤 판정 앞뒤로 이만큼 프레임을 디딘 것으로 넓힌다 (놓친 디딤 보호, 미리 정한 값)
PATH_P5_BLEND = 0.1                     # P5 디딤이 끝난 뒤 다리 보정을 0 으로 돌리는 시간 [초] (docs/mocap/mocap_drift.md 10절), 조정 세트에서 고른 값 (results/capture/mocap_drift.md P5)
PATH_P6_OMAX = 0.05                     # P6 디딤 한 번에 다리가 흡수하는 양의 상한 [m] (docs/mocap/mocap_drift.md 11절), 조정 세트에서 고른 값 (results/capture/mocap_drift.md P6). None = 상한 없음
PATH_MIN_STATIC = 0.9                   # 배경 움직임 고정 판정 비율이 이보다 낮으면 P0
PATH_GATE_THR = 6.42                    # 경로용 고정 판정 문턱 [%/초]: AIST++ 처음 30 원본 배경 이동 99백분위 × 3 (docs/mocap/mocap_drift.md 7.1)


def anchor_contacts(W, contact):
    """P3 (docs/mocap/mocap_drift.md 3절): 디딤 구간마다 발목을 그 구간 평균 위치에 고정하고, 구간 사이 보정은 직선으로 잇는다.
    보정이 쌓이지 않는다 (F1 = s36.fix_trajectory 와 다른 점). 반환: 고친 세계 좌표, 옮긴 양 (T,3)"""
    import s36_foot_slide as s36
    T = len(W)
    ank = W[:, [s36.pp.L_ANKLE, s36.pp.R_ANKLE]][:, :, [0, 2]]
    acc, cnt = np.zeros((T, 2)), np.zeros(T)
    for f in range(2):
        m = np.asarray(contact[:, f], bool)
        t = 0
        while t < T:
            if m[t]:
                e = t
                while e + 1 < T and m[e + 1]:
                    e += 1
                A = ank[t:e + 1, f].mean(0)
                acc[t:e + 1] += A - ank[t:e + 1, f]
                cnt[t:e + 1] += 1
                t = e + 1
            else:
                t += 1
    has = cnt > 0
    delta = np.zeros((T, 2))
    if has.any():
        delta[has] = acc[has] / cnt[has, None]
        idx = np.arange(T)
        for c in range(2):
            delta[:, c] = np.interp(idx, idx[has], delta[has, c])
    shift = np.zeros((T, 3))
    shift[:, [0, 2]] = delta
    return W + shift[:, None], shift


def camera_path(W, C, R, mode, tau, fps):
    """P1·P2·P3의 골반 수평 경로 (T,2): 카메라 좌표 골반을 평균 회전 하나로 세계 방향으로 돌린 것 (P2는 느린 성분만)"""
    import s70_foot_contact as fc
    from scipy.ndimage import gaussian_filter1d
    Rb = fc.mean_rotation(R)
    q = C[:, list(HIPS)].mean(1) @ Rb.T                            # w @ R = c 이므로 c @ Rᵀ = w
    w = W[:, list(HIPS)].mean(1)[:, [0, 2]]
    p1 = q[:, [0, 2]] - q[:, [0, 2]].mean(0) + w.mean(0)
    if mode != "p2":
        return p1
    sig = tau / (2 * np.pi) * fps
    lp = lambda x: gaussian_filter1d(x, sig, axis=0, mode="nearest")  # noqa: E731
    return lp(p1) + (w - lp(w))


def spread_correction(F, target, contact, tau, eps, fps, dilate=PATH_P4_DILATE):
    """P4 (docs/mocap/mocap_drift.md 9절): F1 뒤 경로 F (T,2)를 목표 경로 target (T,2, P2 경로) 쪽으로 천천히 옮기되,
    옮기는 속도를 디딘 프레임에는 ε 배만 주고 나머지를 안 디딘 프레임에 몰아 준다.
    g = 저역(target − F, τ), 프레임 증가분 dg 에 가중치 w = ε + (1−ε)·(안 디딤) 을 곱하고, 길이 τ 창 평균 w 로 나눠 창 안 총량을 지킨다.
    ε = 1 이면 F1 뒤에 저역 보정을 그대로 더한 것, ε = 0 이면 디딘 프레임에서 발이 전혀 안 밀린다. 반환: 보정 (T,2)"""
    from scipy.ndimage import binary_dilation, gaussian_filter1d, uniform_filter1d
    sig = tau / (2 * np.pi) * fps
    g = gaussian_filter1d(target - F, sig, axis=0, mode="nearest")
    planted = np.asarray(contact, bool).any(1)
    if dilate > 0:
        planted = binary_dilation(planted, iterations=dilate)
    w = eps + (1.0 - eps) * (~planted).astype(np.float64)
    win = max(1, int(round(tau * fps)))
    wm = uniform_filter1d(w, win, mode="nearest")
    dg = np.diff(g, axis=0)
    v = dg * (w[1:] / np.maximum(wm[1:], 1e-6))[:, None]
    return np.vstack([g[:1], g[:1] + np.cumsum(v, axis=0)])


def rot_between(a, b):
    """(T,3) 벡터 a 를 b 방향으로 돌리는 가장 작은 회전 (T,3,3), 열 벡터 기준 R @ a ∥ b"""
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    v, c = np.cross(a, b), np.clip((a * b).sum(1), -1.0, 1.0)
    K = np.zeros((len(a), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = v[:, 2], -v[:, 1], v[:, 0]
    f = 1.0 / np.maximum(1.0 + c, 1e-9)
    return np.eye(3)[None] + K + (K @ K) * f[:, None, None]


def two_bone_ik(H, K, A, target):
    """엉덩이 H, 무릎 K, 발목 A (T,3)와 발목 목표 → 새 무릎, 새 발목, 못 닿은 거리 [m]. 뼈 길이와 무릎이 굽는 쪽은 그대로 둔다"""
    L1, L2 = np.linalg.norm(K - H, axis=1), np.linalg.norm(A - K, axis=1)
    v = target - H
    dist = np.linalg.norm(v, axis=1)
    dc = np.clip(dist, np.abs(L1 - L2) + 1e-4, L1 + L2 - 1e-4)
    u = v / np.maximum(dist, 1e-9)[:, None]
    ca = np.clip((L1 ** 2 + dc ** 2 - L2 ** 2) / (2 * L1 * dc), -1.0, 1.0)
    w = (K - H) - ((K - H) * u).sum(1)[:, None] * u
    wn = np.linalg.norm(w, axis=1)
    fb = np.cross(u, np.array([0.0, 1.0, 0.0]))
    fb /= np.maximum(np.linalg.norm(fb, axis=1), 1e-9)[:, None]
    w = np.where(wn[:, None] > 1e-6, w / np.maximum(wn, 1e-9)[:, None], fb)
    K2 = H + L1[:, None] * (ca[:, None] * u + np.sqrt(1.0 - ca ** 2)[:, None] * w)
    A2 = H + dc[:, None] * u
    return K2, A2, np.linalg.norm(A2 - target, axis=1)


def leg_offsets(d, contact, fps, blend_sec):
    """P5 (docs/mocap/mocap_drift.md 10절): 몸을 d (T,2) 만큼 옮길 때 디딘 발목을 되돌릴 양 (T,2발,2).
    디딤 구간 안에서는 구간 시작부터 쌓인 d, 구간이 끝나면 blend_sec 동안 직선으로 0 까지 줄인다"""
    from scipy.ndimage import label
    T = len(d)
    o = np.zeros((T, 2, 2))
    nb = max(1, int(round(blend_sec * fps)))
    for f in (0, 1):
        lab, n = label(np.asarray(contact[:, f], bool))
        for i in range(1, n + 1):
            idx = np.where(lab == i)[0]
            s0, e0 = idx[0], idx[-1]
            o[idx, f] = d[idx] - d[s0]
            for j in range(1, nb + 1):
                if e0 + j >= T or contact[e0 + j, f]:
                    break
                o[e0 + j, f] = o[e0, f] * (1.0 - j / (nb + 1))
    return o


MP_LEGS = ((23, 25, 27, (29, 31)), (24, 26, 28, (30, 32)))     # MediaPipe 33: 엉덩이, 무릎, 발목, (뒤꿈치, 발끝)


def reach_limited(F, d, contact, fps, blend_sec, iters=3, omax=None):
    """P6 (docs/mocap/mocap_drift.md 11절): P5 에서 다리가 다 펴져 디딘 발목이 목표에 못 닿는 프레임은 그만큼 골반을 덜 옮긴다.
    omax: 디딤 한 번 동안 다리가 흡수하는 양의 상한 [m] (넘는 만큼도 골반을 덜 옮긴다, None 이면 없음).
    F: 몸 전체를 옮기기 전(C1F1 등 뒤) MediaPipe 33 세계 좌표, d: 옮길 양 (T,2). 반환: 고친 d, 그 d 로 만든 발목 되돌림 양 o"""
    d = d.copy()
    for _ in range(iters):
        X = F.copy()
        X[:, :, [0, 2]] += d[:, None]
        o = leg_offsets(d, contact, fps, blend_sec)
        miss = np.zeros((len(F), 2))
        cnt = np.zeros(len(F))
        for f, (h, k, a, _) in enumerate(MP_LEGS):
            m = np.abs(o[:, f]).sum(1) > 0
            if not m.any():
                continue
            of = o[m, f]
            excess = np.zeros_like(of)
            if omax is not None:                                       # 흡수 상한을 넘는 몫
                n = np.linalg.norm(of, axis=1)
                big = n > omax
                excess[big] = of[big] * (1 - omax / n[big])[:, None]
            tgt = X[m, a].copy()
            tgt[:, [0, 2]] -= of - excess
            _, A2, r = two_bone_ik(X[m, h], X[m, k], X[m, a], tgt)
            gap = (tgt - A2)[:, [0, 2]] - excess                        # 못 닿은 몫 + 상한을 넘는 몫 (발목 목표 쪽 방향)
            far = np.linalg.norm(gap, axis=1) > 1e-4
            mi = np.where(m)[0][far]
            miss[mi] += gap[far]
            cnt[mi] += 1
        hit = cnt > 0
        if not hit.any():
            break
        d[hit] += miss[hit] / cnt[hit, None]                      # 발목 목표 쪽으로 모자란 만큼 골반도 따라간다 (= 덜 옮김)
    return d, leg_offsets(d, contact, fps, blend_sec)


def apply_leg_ik_mp33(W, o):
    """MediaPipe 33 세계 좌표 W 에서 발목을 (발목 − o) 로 옮기도록 다리 IK. 반환: 새 W, 못 닿은 거리 (T,2)"""
    W = W.copy()
    resid = np.zeros((len(W), 2))
    for f, (h, k, a, feet) in enumerate(MP_LEGS):
        m = np.abs(o[:, f]).sum(1) > 0
        if not m.any():
            continue
        tgt = W[:, a].copy()
        tgt[:, [0, 2]] -= o[:, f]
        K2, A2, r = two_bone_ik(W[m, h], W[m, k], W[m, a], tgt[m])
        dA = A2 - W[m, a]
        W[m, k], W[m, a] = K2, A2
        for q in feet:
            W[m, q] += dA
        resid[m, f] = r
    return W, resid


def align_bg(bg, src_frames):
    """s83 배경 npz(dict 또는 np.load)를 GEM-X 프레임에 맞춘다 → H (T,3,3), shift (T,), ok (T,).
    GEM-X 앞 프레임과 이 프레임이 배경 파일에서도 바로 이웃이면 그 H, 아니면 단위 행렬·ok False"""
    bs = np.asarray(bg["src_frames"], int)
    src_frames = np.asarray(src_frames, int)
    pos = np.clip(np.searchsorted(bs, src_frames), 0, len(bs) - 1)
    hit = bs[pos] == src_frames
    T = len(src_frames)
    H = np.repeat(np.eye(3)[None], T, 0)
    shift, ok = np.full(T, np.nan), np.zeros(T, bool)
    adj = hit.copy()
    adj[1:] &= hit[:-1] & (pos[1:] == pos[:-1] + 1)
    adj[0] = hit[0]
    bH, bshift, bok = np.asarray(bg["bg_H"], np.float64), np.asarray(bg["bg_shift_pct"], np.float64), np.asarray(bg["bg_ok"], bool)
    H[adj] = bH[pos[adj]]
    ok[adj] = bok[pos[adj]]
    shift[adj] = bshift[pos[adj]]
    H[~ok] = np.eye(3)
    return H, shift, ok


def load_mediapipe(z, kp_path):
    """GEM-X 프레임마다의 MediaPipe 2D. 파일이 없으면 None (C1이 3D만으로 판정한다)"""
    if kp_path is None:
        return None
    from s72_foot_slide2_posthoc import mp_for
    return mp_for(z, kp_path)


def contact_prob(z):
    if "static_conf_logits" not in z.files:
        return None
    return 1.0 / (1.0 + np.exp(-z["static_conf_logits"].astype(np.float64)))


def solve(z, mp=None, contact="c1", height_rule=None, bg=None, cam_contact=None, cam_thr=None, path=None, path_tau=None, path_eps=None, c3_p=None,
          path_blend=None, path_omax="default"):
    """GEM-X npz (np.load 결과) → 최종 세계 좌표와 중간값 dict. 파일을 쓰지 않는다 (시험용).
    bg: s83 배경 npz (없으면 M1~M3를 못 쓰고 M0), cam_contact: m0~m3 (기본 CAM_CONTACT), cam_thr: M1·M3 문턱 (기본 CAM_THR)
    path: p0~p4 골반 수평 경로 (기본 PATH_MODE), path_tau: P2·P4 τ (기본 PATH_TAU), path_eps: P4 ε (기본 PATH_EPS).
    bg로 고정 카메라가 확인될 때만 P1~P4, 아니면 P0"""
    import s22_hybrid as hy
    import s36_foot_slide as s36
    import s70_foot_contact as fc
    from s18_hmr_to_mediapipe import project
    from s26_flight_fix import height_with_rule
    from s28_gemx_to_mediapipe import soma_names_to_mp33

    names = z["joint_names"]
    fps = float(z["src_fps"]) / int(z["step"])
    C = soma_names_to_mp33(z["joints_incam"], names, y_down=True).astype(np.float64)
    W = soma_names_to_mp33(z["joints_global"], names, y_down=False).astype(np.float64)
    R = hy.world_to_cam_rot(W, C)
    img = project(C, z["K"])[..., :2].astype(np.float64)
    h, ground, _ = height_with_rule(hy.to_npz_frame(W, R), img, fps, height_rule or HEIGHT_RULE, W)
    static = fc.static_frames(R)
    pmode, pused, path_static = path or PATH_MODE, path or PATH_MODE, None
    if pmode not in ("p0", "p1", "p2", "p3", "p4", "p5", "p6"):
        raise ValueError(f"모르는 경로 방법: {pmode}")
    Wp, p4_target = W, None
    if pmode != "p0":
        gthr = PATH_GATE_THR
        if bg is None or gthr is None:
            pused = "p0"                                           # 고정 카메라인지 모르면 지금 그대로
        else:
            Hg, sg, og = align_bg(bg, z["src_frames"])
            path_static = float(fc.static_from_bg(sg, og, static, gthr).mean())
            if path_static < PATH_MIN_STATIC:
                pused = "p0"
        if pused != "p0":
            tau = path_tau if path_tau is not None else PATH_TAU
            if pmode in ("p2", "p4", "p5", "p6") and tau is None:
                raise ValueError(f"{pmode} 에는 τ 가 필요하다 (path_tau)")
            if pmode in ("p4", "p5", "p6"):                        # P4·P5·P6: 경로는 F1 뒤에 고친다 (아래)
                p4_target = camera_path(W, C, R, "p2", tau, fps)
                p4_eps = 1.0 if pmode in ("p5", "p6") else (path_eps if path_eps is not None else PATH_EPS)
                if p4_eps is None:
                    raise ValueError("p4 에는 ε 가 필요하다 (path_eps)")
                p5_blend = path_blend if path_blend is not None else PATH_P5_BLEND
                if pmode in ("p5", "p6") and p5_blend is None:
                    raise ValueError("p5 에는 blend 가 필요하다 (path_blend)")
            else:
                pxz = camera_path(W, C, R, pmode, tau, fps)
                Wp = W.copy()
                Wp[:, :, [0, 2]] += (pxz - W[:, list(HIPS)].mean(1)[:, [0, 2]])[:, None]
    base = hy.set_pelvis_height(Wp, h)
    prob = contact_prob(z)
    mode = cam_contact or CAM_CONTACT
    if mode not in ("m0", "m1", "m2", "m3"):
        raise ValueError(f"모르는 카메라 디딤 방법: {mode}")
    used, static_bg, shift, v2d = mode, None, None, None
    if bg is not None:
        Hb, shift, okb = align_bg(bg, z["src_frames"])
        thr = cam_thr if cam_thr is not None else CAM_THR.get(mode)
        if mode in ("m1", "m3"):
            if thr is None:
                raise ValueError(f"{mode} 문턱이 정해지지 않았다 (cam_thr)")
            static_bg = fc.static_from_bg(shift, okb, static, thr)
        if mode in ("m2", "m3") and mp is not None:
            v2d = fc.foot_speed_2d_comp(mp["img"], mp["vis"], mp["det"], fps, Hb)
    elif mode != "m0":
        used = "m0"                                                # 배경 파일이 없으면 지금 그대로
    cue_static = static_bg if static_bg is not None else static
    static_bg_ratio = None                                         # 보고용: 배경 움직임 고정 판정 비율 (M1 문턱, 없으면 M3 문턱)
    if bg is not None:
        rthr = cam_thr if (cam_thr is not None and mode in ("m1", "m3")) else (CAM_THR.get(mode) if mode in ("m1", "m3") else (CAM_THR["m1"] or CAM_THR["m3"]))
        if rthr is not None:
            static_bg_ratio = float(fc.static_from_bg(shift, okb, static, rthr).mean())
    if contact == "c1":
        c = fc.contact_c1(base, fps, C1["h"], C1["v"], C1["k"] if mp is not None else None, static=cue_static, v2d=v2d, **(mp or {}))
    elif contact == "c2":
        if prob is None:
            raise ValueError("--contact c2 에는 GEM-X 접촉 값이 필요하다 (gemx_batch.py --save-contact 로 다시 돌리기)")
        c = fc.gemx_contact(prob, fps, C2_THRESHOLD)
    elif contact == "c3":                                          # C1 에 GEM-X 접촉 확률을 더한다 (docs/mocap/mocap_contact_recall.md)
        if prob is None:
            raise ValueError("--contact c3 에는 GEM-X 접촉 값이 필요하다 (gemx_batch.py --save-contact 로 다시 돌리기)")
        p3 = c3_p if c3_p is not None else C3_P
        if p3 is None:
            raise ValueError("c3 문턱이 정해지지 않았다 (c3_p)")
        c1 = fc.contact_c1(base, fps, C1["h"], C1["v"], C1["k"] if mp is not None else None, static=cue_static, v2d=v2d, **(mp or {}))
        c = fc.contact_c3(c1, prob, fps, p3)
    else:
        raise ValueError(f"모르는 판정: {contact}")
    final = anchor_contacts(base, c)[0] if pused == "p3" else s36.fix_trajectory(base, c)[0]
    leg_o, ik_resid = None, None
    if p4_target is not None and pused in ("p4", "p5", "p6"):
        Fh = final[:, list(HIPS)].mean(1)[:, [0, 2]]
        target = p4_target - p4_target.mean(0) + Fh.mean(0)         # 목표는 모양만 쓰고 위치는 F1 뒤 경로 평균에 맞춘다
        corr = spread_correction(Fh, target, c, tau, p4_eps, fps)
        if pused == "p6":
            corr = reach_limited(final, corr, c, fps, p5_blend, omax=PATH_P6_OMAX if path_omax == "default" else path_omax)[0]
        final = final.copy()
        final[:, :, [0, 2]] += corr[:, None]
        if pused in ("p5", "p6"):                                  # 디딘 발은 그 자리에 두고 다리 IK 로 흡수 (10절)
            leg_o = leg_offsets(corr, c, fps, p5_blend)
    shift_root = (final - W)[:, list(HIPS)].mean(1)                # 몸 전체를 옮긴 양 (모든 관절이 같다)
    assert np.allclose(final - W, shift_root[:, None], atol=1e-6), "후처리가 몸 전체 이동이 아님"
    if leg_o is not None:
        final, ik_resid = apply_leg_ik_mp33(final, leg_o)
    return dict(world=final, leg_offset=leg_o, ik_resid=ik_resid, base=base, raw=W, shift=shift_root, contact=c, air=~np.asarray(ground, bool), static=cue_static, static_rot=static,
                fps=fps, prob=prob, cam_contact=used, bg_shift=shift, static_bg_ratio=static_bg_ratio,
                path=pused, path_static_ratio=path_static)


SOMA_LEGS = (("LeftLeg", "LeftShin", "LeftFoot"), ("RightLeg", "RightShin", "RightFoot"))


def soma_leg_ik(names, par, Rl, offsets, Jw, o):
    """P5: SOMA 뼈대(부모 기준 회전 Rl (T,J,3,3), 열 벡터 기준)에서 발목(Foot 관절)을 (발목 − o) 로 옮기도록 허벅지·정강이 회전을 바꾸고,
    발은 세계 방향을 그대로 둔다. Jw: 지금 세계 관절 (T,J,3). 반환: 새 Rl, 새 세계 관절 (FK)"""
    J = len(names)
    idx = {n: i for i, n in enumerate(names)}
    G = [None] * J
    for j in range(J):
        G[j] = Rl[:, j] if par[j] < 0 else G[par[j]] @ Rl[:, j]
    Rl = Rl.copy()
    for f, (hn, kn, an) in enumerate(SOMA_LEGS):
        m = np.abs(o[:, f]).sum(1) > 0
        if not m.any():
            continue
        h, k, a = idx[hn], idx[kn], idx[an]
        H, K, A = Jw[m, h], Jw[m, k], Jw[m, a]
        tgt = A.copy()
        tgt[:, [0, 2]] -= o[m, f]
        K2, A2, _ = two_bone_ik(H, K, A, tgt)
        Rth = rot_between(K - H, K2 - H)
        Gh = Rth @ G[h][m]
        Rsh = rot_between(np.einsum("tij,tj->ti", Rth, A - K), A2 - K2)
        Gk = Rsh @ Rth @ G[k][m]
        Gp = G[par[h]][m] if par[h] >= 0 else np.repeat(np.eye(3)[None], m.sum(), 0)
        Rl[m, h] = np.swapaxes(Gp, -1, -2) @ Gh
        Rl[m, k] = np.swapaxes(Gh, -1, -2) @ Gk
        Rl[m, a] = np.swapaxes(Gk, -1, -2) @ G[a][m]                   # 발의 세계 회전은 그대로
    G = [None] * J
    P = np.zeros_like(Jw)
    for j in range(J):
        if par[j] < 0:
            G[j], P[:, j] = Rl[:, j], Jw[:, j]
        else:
            G[j] = G[par[j]] @ Rl[:, j]
            P[:, j] = P[:, par[j]] + np.einsum("tij,j->ti", G[par[j]], offsets[j])
    return Rl, P


def process(gemx_npz, out_dir, mp_npz=None, contact="c1", fingers=False, name=None, skeletons=("mixamo",), bg_npz=None, cam_contact=None,
            path=None):
    """GEM-X npz 파일 → BVH, 관절 npz, 보고 json. 반환: 보고 dict"""
    from s35_export_bvh_gemx import fk_from_bvh, skeleton, write_bvh

    gemx_npz = Path(gemx_npz)
    name = name or gemx_npz.stem
    z = np.load(gemx_npz, allow_pickle=True)
    if "global_body_pose" not in z.files:
        raise ValueError(f"{gemx_npz.name}: 관절 회전(global_body_pose, global_global_orient)이 없어 BVH를 쓸 수 없다. "
                         "관절 위치만 저장한 예전 결과이니 colab/gemx_batch.py 로 다시 돌린다")
    mp = load_mediapipe(z, mp_npz)
    bg = dict(np.load(bg_npz, allow_pickle=True)) if bg_npz is not None and Path(bg_npz).exists() else None
    s = solve(z, mp, contact, bg=bg, cam_contact=cam_contact, path=path)
    names, par, Rl, offsets, root, spread, Jg = skeleton(z, fingers=fingers)
    shift = s["shift"]
    if s.get("leg_offset") is not None:                                # P5: SOMA 다리 회전도 같은 발목 목표로 바꾼다
        Rl, Jg = soma_leg_ik(names, par, Rl, offsets, Jg + shift[:, None], s["leg_offset"])
        Jg = Jg - shift[:, None]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bvh = out_dir / f"{name}.bvh"
    write_bvh(bvh, names, par, Rl, offsets, root + shift, int(z["step"]) / float(z["src_fps"]))
    joints = Jg + shift[:, None]
    err = np.linalg.norm(fk_from_bvh(bvh, names) - joints, axis=2) * 1000
    extra = {}
    for kind in skeletons:                                            # 캐릭터에 입히기 쉬운 뼈대 (mocap/retarget.py)
        from retarget import SKELETONS, reduce_skeleton
        rn, rp, rR, ro, keep = reduce_skeleton(names, par, Rl, offsets, SKELETONS[kind])
        kpath = out_dir / f"{name}_{kind}.bvh"                         # path(골반 경로 인자)와 이름이 겹치지 않게
        write_bvh(kpath, rn, rp, rR, ro, root + shift, int(z["step"]) / float(z["src_fps"]))
        e = np.linalg.norm(fk_from_bvh(kpath, rn) - joints[:, keep], axis=2) * 1000
        worst = int(e.max(0).argmax())
        extra[kind] = dict(bvh=kpath.name, joints=len(rn), roundtrip_err_mean_mm=float(e.mean()), roundtrip_err_max_mm=float(e.max()),
                           worst_joint=rn[worst])
    save = dict(world_mp33=s["world"].astype(np.float32), joints_soma=joints.astype(np.float32), joint_names=np.asarray(names),
                contact=s["contact"], air=s["air"], root_shift=shift.astype(np.float32), src_frames=z["src_frames"], fps=s["fps"])
    if s["prob"] is not None:
        save["contact_prob"] = s["prob"].astype(np.float32)
        save["contact_names"] = z["contact_names"] if "contact_names" in z.files else np.asarray([])
    np.savez_compressed(out_dir / f"{name}_joints.npz", **save)
    hor = np.linalg.norm(shift[:, [0, 2]] - shift[0, [0, 2]], axis=1)
    warnings = []
    if "chunk_starts" in z.files:
        if "shared_shape" in z.files:                                 # gemx_batch.py --shared-shape: 모든 조각이 같은 몸 크기
            warnings.append(f"60초 넘는 영상이라 GEM-X를 조각 {len(z['chunk_starts'])}개로 나눠 돌렸다. 몸 크기는 조각마다 따로 추정하지 않고 "
                            f"하나로 정했다({z['shared_shape']}). 조각 경계에서 자세가 조금 바뀔 수 있다")
        else:
            warnings.append(f"60초 넘는 영상이라 GEM-X를 조각 {len(z['chunk_starts'])}개로 나눠 돌렸다. 조각 경계에서 세계 좌표가 튈 수 있고, "
                            f"조각마다 몸 크기를 따로 추정해 BVH 뼈 길이(평균)와 최대 {spread:.1f}mm, 관절 위치는 최대 {err.max():.1f}mm 다를 수 있다")
    if s["cam_contact"] != (cam_contact or CAM_CONTACT):
        warnings.append(f"배경 움직임 파일이 없어 디딤 판정을 {cam_contact or CAM_CONTACT} 대신 m0(지금 그대로)로 했다")
    if s["path"] != (path or PATH_MODE):
        warnings.append(f"골반 경로를 {path or PATH_MODE} 대신 p0(GEM-X 세계 좌표)로 했다: "
                        + ("배경 움직임 파일이 없어 고정 카메라인지 모른다" if bg is None else
                           f"배경 움직임으로 본 고정 카메라 프레임 비율 {s['path_static_ratio']:.2f} < {PATH_MIN_STATIC}"))
    if mp is None and contact in ("c1", "c3"):
        warnings.append("MediaPipe 2D가 없어 C1을 3D 높이·속도만으로 판정했다 (k 없음)")
    if spread > 5 and "chunk_starts" not in z.files:
        warnings.append(f"뼈 길이가 프레임마다 {spread:.1f}mm까지 달라 BVH 오프셋(평균)과 차이가 있다")
    rep = dict(name=name, gemx=str(gemx_npz), mediapipe=str(mp_npz) if mp_npz else None, frames=int(len(root)), fps=s["fps"],
               joints=len(names), fingers=fingers, contact_mode=contact, height_rule=HEIGHT_RULE,
               contact_ratio_left=float(s["contact"][:, 0].mean()), contact_ratio_right=float(s["contact"][:, 1].mean()),
               air_frames=int(s["air"].sum()), static_camera_ratio=float(s["static_rot"].mean()), cam_contact=s["cam_contact"], path=s["path"],
               path_static_ratio=s["path_static_ratio"],
               ik_reach_miss_p99_cm=(float(np.percentile(s["ik_resid"][np.abs(s["leg_offset"]).sum(2) > 0], 99) * 100)
                                     if s.get("ik_resid") is not None and (np.abs(s["leg_offset"]).sum(2) > 0).any() else None),
               static_camera_ratio_bg=s["static_bg_ratio"], static_cue_ratio=float(s["static"].mean()),
               bg_shift_pct_median=(float(np.nanmedian(s["bg_shift"])) if s["bg_shift"] is not None and np.isfinite(s["bg_shift"]).any() else None),
               height_shift_cm=[float(shift[:, 1].min() * 100), float(shift[:, 1].max() * 100)],
               horizontal_shift_max_cm=float(hor.max() * 100), offset_spread_mm=float(spread),
               bvh=bvh.name, bvh_kb=round(bvh.stat().st_size / 1024, 1),
               bvh_roundtrip_err_mean_mm=float(err.mean()), bvh_roundtrip_err_max_mm=float(err.max()),
               has_gemx_contact=s["prob"] is not None, skeletons=extra, warnings=warnings)
    for k in ("boxes_from", "filled_frames"):
        if k in z.files:
            v = z[k]
            rep[k] = v.item() if v.ndim == 0 else v.tolist()
    json.dump(rep, open(out_dir / f"{name}_report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return rep
