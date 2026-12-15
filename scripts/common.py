"""
모든 스크립트가 같이 쓰는 함수 모음.

제공 코드(p2, p4)와 달라진 점
  - 사람이 안 잡힌 프레임 처리:
      제공 코드는 그 프레임을 그냥 건너뛰어서, 앞뒤 프레임이 붙어 시간이 '점프'한 시퀀스가 생긴다.
      여기서는 짧은 구멍(MAX_GAP 프레임 이하)은 앞뒤 좌표로 선형 보간해 메우고,
      긴 구멍이 있으면 거기서 영상을 여러 구간으로 나눈다 (구간을 넘어서는 윈도우는 만들지 않음).
  - 33개 관절이 다 없는 프레임은 버린다.
  - npz 파일 형식은 제공 코드와 같다 (columns = frame, landmark, x, y, z, visibility)
    → 제공된 p2/p4로도 그대로 읽을 수 있다.
"""
from pathlib import Path

import numpy as np

FINAL_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = FINAL_ROOT / "data"
RESULTS_DIR = FINAL_ROOT / "results"
CHECKPOINT_DIR = FINAL_ROOT / "checkpoints"

N_JOINTS = 33
SEQ_LENGTH = 30      # 한 샘플 = 30프레임 (30fps 영상이면 1초)
STRIDE = 15          # 윈도우를 15프레임씩 밀면서 자름 (절반씩 겹침)
MAX_GAP = 5          # 이 프레임 수 이하로 사람이 안 잡히면 보간, 넘으면 구간을 끊음
VIDEO_EXTS = (".mp4", ".mov", ".m4v", ".avi")

# MediaPipe BlazePose 관절 연결 (시각화용)
POSE_CONNECTIONS = [
    (11, 12), (12, 14), (14, 16), (11, 13), (13, 15),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (28, 30), (30, 32), (27, 31), (28, 32),
]


def list_class_dirs(folder):
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))


def load_keypoints(npz_path):
    """npz -> (frames, motion)
    frames: (T,) 실제 영상의 프레임 번호, motion: (T, 33, 3)"""
    data = np.load(npz_path, allow_pickle=True)["data"]
    if len(data) == 0:
        return np.zeros(0, np.int64), np.zeros((0, N_JOINTS, 3), np.float32)
    data = np.asarray(data, dtype=np.float64)
    frames_out, motion = [], []
    order = np.lexsort((data[:, 1], data[:, 0]))   # frame, landmark 순으로 정렬
    data = data[order]
    for f in np.unique(data[:, 0]):
        rows = data[data[:, 0] == f]
        if len(rows) != N_JOINTS:                  # 관절이 일부만 있는 프레임은 버림
            continue
        frames_out.append(int(f))
        motion.append(rows[:, 2:5])
    return np.asarray(frames_out, np.int64), np.asarray(motion, np.float32)


def fill_gaps(frames, motion, max_gap=MAX_GAP):
    """사람이 안 잡힌 프레임 처리.
    짧은 구멍은 선형 보간, 긴 구멍에서는 구간을 나눠서 [(T_i, 33, 3), ...] 리스트로 반환."""
    if len(frames) == 0:
        return []
    segments = []
    current = [motion[0]]
    for i in range(1, len(frames)):
        gap = frames[i] - frames[i - 1] - 1         # 두 검출 프레임 사이에 빠진 프레임 수
        prev, nxt = motion[i - 1], motion[i]
        if gap > max_gap:                           # 너무 길게 비면 → 구간을 끊고 새로 시작
            segments.append(np.asarray(current, np.float32))
            current = [nxt]
            continue
        for k in range(1, gap + 1):                 # 짧게 비면 → 앞뒤 좌표 사이를 직선으로 채움
            t = k / (gap + 1)                       # 예) gap=1이면 t=0.5 → 정확히 중간값
            current.append((1 - t) * prev + t * nxt)
        current.append(nxt)
    segments.append(np.asarray(current, np.float32))
    return segments


def make_windows(segment, seq_length=SEQ_LENGTH, stride=STRIDE):
    """(T, 33, 3) -> (N, seq_length, 99). 구간보다 짧으면 빈 배열."""
    out = [segment[s:s + seq_length].reshape(seq_length, N_JOINTS * 3)
           for s in range(0, len(segment) - seq_length + 1, stride)]
    return np.asarray(out, np.float32).reshape(-1, seq_length, N_JOINTS * 3)


def window_motion(windows):
    """윈도우마다 '얼마나 움직였나' 점수: 발목·손목(27,28,15,16)의 프레임 간 이동 거리 평균 [m/프레임]
    튜토리얼 영상에는 설명하며 서 있는 장면이 섞여 있어서, 그런 윈도우에도 발차기 라벨이 붙는다(라벨 잡음).
    이 점수로 '거의 안 움직이는 윈도우'를 걸러낼 수 있다 (s3_train.py --min-motion)."""
    if len(windows) == 0:
        return np.zeros(0, np.float32)
    w = windows.reshape(len(windows), windows.shape[1], N_JOINTS, 3)[:, :, [15, 16, 27, 28]]
    return np.linalg.norm(np.diff(w, axis=1), axis=-1).mean(axis=(1, 2)).astype(np.float32)


def normalize_windows(X):
    """[E5 후보] 몸 방향·크기 정규화 (윈도우마다)
    MediaPipe world 좌표는 엉덩이가 원점이지만 x·z 축은 '카메라 방향' 기준이다.
    그래서 같은 발차기도 정면에서 찍은 영상과 옆에서 찍은 영상의 좌표가 완전히 다르다.
    1) 회전: 윈도우 첫 프레임의 '오른쪽 엉덩이 → 왼쪽 엉덩이' 방향이 +x축이 되게 y축(수직) 기준으로 돌림
       (첫 프레임 하나로만 정하므로 윈도우 안에서 몸이 도는 것, 즉 돌개차기의 회전 정보는 그대로 남음)
    2) 크기: 윈도우 평균 몸통 길이(어깨 중심 ~ 엉덩이 중심)로 나눔 → 키가 다른 사람도 같은 크기
    입력·출력: (N, T, 99)"""
    W = X.reshape(len(X), X.shape[1], N_JOINTS, 3).astype(np.float64)
    hip_vec = W[:, 0, 23] - W[:, 0, 24]                          # 오른쪽(24) → 왼쪽(23) 엉덩이
    ang = np.arctan2(hip_vec[:, 2], hip_vec[:, 0])               # x-z 평면에서의 각도
    c, s_ = np.cos(-ang), np.sin(-ang)
    x, z = W[..., 0].copy(), W[..., 2].copy()
    W[..., 0] = c[:, None, None] * x - s_[:, None, None] * z
    W[..., 2] = s_[:, None, None] * x + c[:, None, None] * z
    torso = np.linalg.norm(W[:, :, [11, 12]].mean(2) - W[:, :, [23, 24]].mean(2), axis=-1).mean(1)
    W /= np.maximum(torso, 1e-6)[:, None, None, None]
    return W.reshape(X.shape).astype(np.float32)


# 관절 각도: (가운데 관절, 한쪽 끝, 다른 쪽 끝)
ANGLES = [(13, 11, 15), (14, 12, 16),   # 팔꿈치 L/R
          (11, 23, 13), (12, 24, 14),   # 어깨 (몸통-위팔) L/R
          (23, 11, 25), (24, 12, 26),   # 엉덩이 (몸통-허벅지) L/R → 다리를 얼마나 들었나
          (25, 23, 27), (26, 24, 28)]   # 무릎 L/R → 접었다 폈다


def angle_features(X, fps=30.0):
    """[B] 좌표 대신 '사람·카메라에 따라 덜 변하는' 특징 (윈도우마다, 프레임마다)
      - 관절 각도 8개 [rad] 와 프레임당 변화량 8개
      - 발목 높이 2개, 엉덩이-발목 거리 2개 (다리 길이로 나눔 → 키와 상관없음)
      - 몸 회전: 윈도우 첫 프레임 대비 엉덩이 선이 돈 각도(수직축 기준) 와 그 속도 → 돌개차기 단서
    각도는 세 점 사이의 각이라 카메라 방향·사람 크기에 영향을 받지 않는다 (좌표는 둘 다에 영향을 받음).
    입력 (N, T, 99) → 출력 (N, T, 22)"""
    W = X.reshape(len(X), X.shape[1], N_JOINTS, 3).astype(np.float64)
    feats = []
    for c, a, b in ANGLES:
        u, v = W[:, :, a] - W[:, :, c], W[:, :, b] - W[:, :, c]
        cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-8)
        feats.append(np.arccos(np.clip(cos, -1, 1)))
    ang = np.stack(feats, -1)                                       # (N, T, 8)
    vel = np.gradient(ang, axis=1)                                 # 프레임당 변화량 (rad/프레임, 값 크기를 각도와 비슷하게)
    leg = (np.linalg.norm(W[:, :, 23] - W[:, :, 25], axis=-1) + np.linalg.norm(W[:, :, 25] - W[:, :, 27], axis=-1)).mean(1)
    leg = np.maximum(leg, 1e-6)[:, None, None]
    hip_c = W[:, :, [23, 24]].mean(2)
    ank_h = (W[:, :, [27, 28], 1] - hip_c[:, :, None, 1]) / leg      # 발목 높이 (엉덩이 기준)
    ank_d = np.linalg.norm(W[:, :, [27, 28]] - hip_c[:, :, None], axis=-1) / leg
    hv = W[:, :, 23] - W[:, :, 24]
    yaw = np.unwrap(np.arctan2(hv[..., 2], hv[..., 0]), axis=1)
    yaw = yaw - yaw[:, :1]                                         # 첫 프레임 대비 회전량
    yaw_v = np.gradient(yaw, axis=1)
    F = np.concatenate([ang, vel, ank_h, ank_d, yaw[..., None], yaw_v[..., None]], -1)
    return F.astype(np.float32)


def video_to_windows(npz_path, seq_length=SEQ_LENGTH, stride=STRIDE):
    """npz 하나 -> (N, seq_length, 99) 윈도우 + 통계 (기본 30프레임, 15 간격)"""
    frames, motion = load_keypoints(npz_path)
    segments = fill_gaps(frames, motion)
    windows = [make_windows(s, seq_length, stride) for s in segments]
    windows = np.concatenate(windows) if windows else np.zeros((0, seq_length, N_JOINTS * 3), np.float32)
    stats = dict(detected_frames=int(len(frames)), segments=len(segments),
                 usable_frames=int(sum(len(s) for s in segments)), windows=int(len(windows)))
    return windows, stats


def speed_windows(npz_path, factor):
    """영상을 factor배 빠르게 재생한 것처럼 만든 뒤 윈도우로 자름 (속도 증강).
    끊긴 구간마다 시간축을 선형 보간으로 다시 뽑는다: 새 프레임 i = 원래 시간 i*factor.
    예) factor 2 → 60프레임 동작이 30프레임이 되어, 같은 30프레임 창 안에 동작이 두 배 빠르게 들어간다."""
    frames, motion = load_keypoints(npz_path)
    out = []
    for seg in fill_gaps(frames, motion):
        T = len(seg)
        t = np.arange(0, T - 1 + 1e-9, factor)
        i0 = np.floor(t).astype(int)
        i1 = np.minimum(i0 + 1, T - 1)
        w = (t - i0)[:, None, None]
        out.append(make_windows(((1 - w) * seg[i0] + w * seg[i1]).astype(np.float32)))
    return np.concatenate(out) if out else np.zeros((0, SEQ_LENGTH, N_JOINTS * 3), np.float32)


# ---------------------------------------------------------------------------
# Z 실험 (docs/plans/plan_accuracy_z.md): 입력을 바꾸는 함수들. 기존 함수는 건드리지 않음
# ---------------------------------------------------------------------------
def _norm_2d(W):
    """(N, T, 33, 3) [x, y(위쪽 +), visibility] → 프레임마다 엉덩이 중심을 빼고, 윈도우 평균 몸통 길이(2D)로 나눔"""
    W = W.astype(np.float64).copy()
    hip = W[:, :, [23, 24], :2].mean(2, keepdims=True)
    W[..., :2] -= hip
    torso = np.linalg.norm(W[:, :, [11, 12], :2].mean(2), axis=-1).mean(1)   # 엉덩이 중심이 원점이므로 어깨 중심까지 거리
    W[..., :2] /= np.maximum(torso, 1e-6)[:, None, None, None]
    return W.astype(np.float32)


def image_windows(npz_path, seq_length=SEQ_LENGTH, stride=STRIDE):
    """[Z2] video_to_windows와 '같은 프레임·같은 윈도우'를 화면 2D 좌표로 만든다.
    npz의 image는 프레임 번호로 인덱싱된 (전체 프레임, 33, [x px, y px, z, visibility]).
    world 좌표로 고른 프레임(frames)을 그대로 써서, 빈 곳 채우기와 윈도우 자르기도 world와 똑같이 한다.
    출력 (N, T, 99) = 관절마다 [x, y(위쪽 +), visibility], 2D는 엉덩이 중심·몸통 길이로 정규화"""
    z = np.load(npz_path, allow_pickle=True)
    frames, _ = load_keypoints(npz_path)
    img = z["image"]
    if len(frames) == 0 or not np.abs(img).any():
        return None                                                  # 합성 데이터처럼 화면 좌표가 없음
    m = np.stack([img[frames, :, 0], -img[frames, :, 1], img[frames, :, 3]], -1).astype(np.float32)
    segments = fill_gaps(frames, m)
    windows = [make_windows(s, seq_length, stride) for s in segments]
    windows = np.concatenate(windows) if windows else np.zeros((0, seq_length, N_JOINTS * 3), np.float32)
    return _norm_2d(windows.reshape(len(windows), seq_length, N_JOINTS, 3)).reshape(windows.shape)


def pseudo_2d(X):
    """[Z2] 화면 좌표가 없는 윈도우(합성)용: world x, y를 그대로 화면 좌표처럼 쓰고 visibility는 1"""
    W = X.reshape(len(X), X.shape[1], N_JOINTS, 3).copy()
    W[..., 2] = 1.0
    return _norm_2d(W).reshape(X.shape)


# 뼈 벡터용 부모 관절 (엉덩이 두 점은 엉덩이 중심=원점이 부모라서 좌표 그대로)
_PARENT = {0: None, 1: 0, 2: 1, 3: 2, 4: 0, 5: 4, 6: 5, 7: 3, 8: 6, 9: 0, 10: 0,
           11: 23, 12: 24, 13: 11, 14: 12, 15: 13, 16: 14, 17: 15, 18: 16, 19: 15, 20: 16, 21: 15, 22: 16,
           23: None, 24: None, 25: 23, 26: 24, 27: 25, 28: 26, 29: 27, 30: 28, 31: 27, 32: 28}


def bone_input(X):
    """[Z7] 관절 좌표 → 뼈 벡터 (관절 - 부모 관절). 코의 부모는 어깨 중심"""
    W = X.reshape(len(X), X.shape[1], N_JOINTS, 3)
    B = W.copy()
    for j, p in _PARENT.items():
        if p is not None:
            B[:, :, j] = W[:, :, j] - W[:, :, p]
    B[:, :, 0] = W[:, :, 0] - W[:, :, [11, 12]].mean(2)
    return B.reshape(X.shape).astype(np.float32)


def velocity_input(X):
    """[Z7] 관절 좌표 → 프레임 간 변화량 (첫 프레임은 0)"""
    V = np.zeros_like(X)
    V[:, 1:] = X[:, 1:] - X[:, :-1]
    return V.astype(np.float32)


MODEL_INPUTS = ("world", "xy", "bone_xy", "vel_xy")


def _drop_z(X):
    return np.ascontiguousarray(X.reshape(len(X), X.shape[1], N_JOINTS, 3)[..., :2].reshape(len(X), X.shape[1], N_JOINTS * 2))


def model_input(X, kind):
    """[최종 앙상블] 원본 윈도우 (N, 30, 99) → 모델 입력. s6_cv.py 의 Zcj·Zcb·Zcv 와 같은 변환
    world: 그대로 / xy: 깊이(z) 빼기 / bone_xy: 뼈 벡터에서 z 빼기 / vel_xy: 프레임 간 변화량에서 z 빼기"""
    if kind == "world":
        return X
    if kind == "xy":
        return _drop_z(X).astype(np.float32)
    if kind == "bone_xy":
        return _drop_z(bone_input(X))
    if kind == "vel_xy":
        return _drop_z(velocity_input(X))
    raise ValueError(kind)
