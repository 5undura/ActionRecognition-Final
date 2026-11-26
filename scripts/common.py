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
       (첫 프레임 하나로만 정하므로 윈도우 안에서 몸이 도는 것, 즉 회오리 발차기의 회전 정보는 그대로 남음)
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


def video_to_windows(npz_path):
    """npz 하나 -> (N, 30, 99) 윈도우 + 통계"""
    frames, motion = load_keypoints(npz_path)
    segments = fill_gaps(frames, motion)
    windows = [make_windows(s) for s in segments]
    windows = np.concatenate(windows) if windows else np.zeros((0, SEQ_LENGTH, N_JOINTS * 3), np.float32)
    stats = dict(detected_frames=int(len(frames)), segments=len(segments),
                 usable_frames=int(sum(len(s) for s in segments)), windows=int(len(windows)))
    return windows, stats
