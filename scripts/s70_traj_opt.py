"""
[70단계] O1 골반 경로 최적화: 몸 전체의 수평 이동량을 프레임마다 변수로 두고 가중 최소제곱으로 푼다 (docs/mocap/mocap_foot_slide2.md)

변수: s_t = (x, z) 프레임마다 몸 전체를 수평으로 옮기는 양 [m]. 관절 회전, 자세, 높이는 그대로.
항 (모두 s에 대해 선형, 가중치는 제곱 잔차에 곱함)
  (a) 디딤      앞 프레임과 이 프레임에서 모두 디딘 발마다 (발목_t + s_t) − (발목_t−1 + s_t−1) = 0           가중치 wa
  (b) 화면      골반·두 발목을 옮긴 세계 좌표 → 고정 카메라 (c = w·R0 + T0, 행벡터) → MediaPipe 2D 광선과의 옆 거리
                X + (cx − u)·Z/fx = 0, Y + (cy − v)·Z/fy = 0                                                 가중치 wb
                u, v는 관절마다 (MediaPipe 2D − GEM-X 카메라 좌표 관절의 투영)의 시퀀스 중앙값을 뺀 MediaPipe 2D.
                MediaPipe 검출 프레임이고 그 관절 가시도 ≥ 0.5 인 것만.
  (c) 매끄러움  옮긴 골반 수평 경로의 2차 차분 = 0                                                               가중치 wc
  정해짐 항     s의 시퀀스 평균 = 0 (가중치 1). 몸 전체를 한꺼번에 옮기는 자유도만 막는다
R0: 프레임별 세계→카메라 회전(s22.world_to_cam_rot)의 평균에 가장 가까운 회전.
T0: (카메라 좌표 골반 − 세계 골반·R0)의 시퀀스 평균.
풀이: scipy.sparse 행렬로 쌓고 scipy.sparse.linalg.lsqr.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr

from s70_foot_contact import VIS_MIN, mean_rotation

HIPS, ANKLES = (23, 24), (27, 28)
W_REG = 1.0


class _Rows:
    def __init__(self):
        self.r, self.c, self.v, self.b, self.n = [], [], [], [], 0

    def add(self, cols, vals, rhs, w):
        sw = np.sqrt(w)
        for c, v in zip(cols, vals):
            self.r.append(self.n)
            self.c.append(c)
            self.v.append(v * sw)
        self.b.append(rhs * sw)
        self.n += 1

    def matrix(self, n_var):
        return coo_matrix((self.v, (self.r, self.c)), shape=(self.n, n_var)).tocsr(), np.asarray(self.b)


def camera_points(W, C):
    """세 점 (골반, 왼발목, 오른발목) (T,3,3): 세계 좌표와 카메라 좌표"""
    pw = np.stack([W[:, list(HIPS)].mean(1), W[:, ANKLES[0]], W[:, ANKLES[1]]], 1)
    pc = np.stack([C[:, list(HIPS)].mean(1), C[:, ANKLES[0]], C[:, ANKLES[1]]], 1)
    return pw, pc


def image_points(img, vis):
    """MediaPipe 2D의 같은 세 점 (T,3,2)와 가시도 (T,3)"""
    pi = np.stack([img[:, list(HIPS)].mean(1), img[:, ANKLES[0]], img[:, ANKLES[1]]], 1)
    pv = np.stack([vis[:, list(HIPS)].min(1), vis[:, ANKLES[0]], vis[:, ANKLES[1]]], 1)
    return pi, pv


def project(X, K):
    return np.stack([K[0, 0] * X[..., 0] / X[..., 2] + K[0, 2], K[1, 1] * X[..., 1] / X[..., 2] + K[1, 2]], -1)


def optimize_path(W, contact, wa=1.0, wb=0.0, wc=1.0, C=None, R=None, K=None, img=None, vis=None, det=None):
    """반환: 옮긴 세계 좌표 (T,33,3), 옮긴 양 (T,3), 정보 dict.
    W: (T,33,3) 세계 좌표 (y 위), contact: (T,2) 디딤, C: GEM-X 카메라 좌표 (T,33,3, OpenCV), R: (T,3,3) 세계→카메라 회전,
    K: (3,3), img: MediaPipe 2D (T,33,2) px, vis: (T,33), det: (T,) MediaPipe 검출 프레임. wb=0이면 C, R, K, img는 필요 없다."""
    T = len(W)
    n_var = 2 * T
    rows = _Rows()
    ank = W[:, list(ANKLES)][:, :, [0, 2]]
    for t in range(1, T):                                                         # (a)
        for f in range(2):
            if contact[t, f] and contact[t - 1, f]:
                d = ank[t, f] - ank[t - 1, f]
                for k in range(2):
                    rows.add([2 * t + k, 2 * (t - 1) + k], [1.0, -1.0], -d[k], wa)
    pel = W[:, list(HIPS)].mean(1)[:, [0, 2]]
    for t in range(1, T - 1):                                                     # (c)
        acc = pel[t + 1] - 2 * pel[t] + pel[t - 1]
        for k in range(2):
            rows.add([2 * (t + 1) + k, 2 * t + k, 2 * (t - 1) + k], [1.0, -2.0, 1.0], -acc[k], wc)
    info = dict(n_contact_rows=rows.n - 2 * max(T - 2, 0))
    n_img = 0
    if wb > 0:                                                                    # (b)
        R0 = mean_rotation(R)
        pw, pc = camera_points(W, C)
        T0 = (pc[:, 0] - pw[:, 0] @ R0).mean(0)
        pi, pv = image_points(img, vis)
        good = det[:, None] & (pv >= VIS_MIN) & np.isfinite(pi).all(2)
        bias = np.zeros((3, 2))
        proj = project(pc, K)
        for j in range(3):
            if good[:, j].any():
                bias[j] = np.median(pi[good[:, j], j] - proj[good[:, j], j], axis=0)
        c0 = pw @ R0 + T0                                                         # s=0일 때 카메라 좌표 (T,3점,3)
        ex, ez = R0[0], R0[2]                                                     # s_x, s_z 한 단위가 카메라 좌표에서 움직이는 양
        for t in range(T):
            for j in range(3):
                if not good[t, j]:
                    continue
                u, v = pi[t, j] - bias[j]
                for axis, a in ((0, (K[0, 2] - u) / K[0, 0]), (1, (K[1, 2] - v) / K[1, 1])):
                    cx_ = ex[axis] + a * ex[2]
                    cz_ = ez[axis] + a * ez[2]
                    rows.add([2 * t, 2 * t + 1], [cx_, cz_], -(c0[t, j, axis] + a * c0[t, j, 2]), wb)
                    n_img += 1
        info.update(bias_px=bias.tolist(), R0_T0=dict(T0=T0.tolist()))
    info["n_image_rows"] = n_img
    for k in range(2):                                                            # 정해짐 항: s의 평균 = 0
        rows.add(list(range(k, n_var, 2)), [1.0 / T] * T, 0.0, W_REG)
    A, b = rows.matrix(n_var)
    sol = lsqr(A, b, atol=1e-12, btol=1e-12, iter_lim=20 * n_var)
    s = sol[0].reshape(T, 2)
    info.update(lsqr_istop=int(sol[1]), lsqr_iters=int(sol[2]))
    shift = np.zeros((T, 3))
    shift[:, [0, 2]] = s
    return W + shift[:, None], shift, info
