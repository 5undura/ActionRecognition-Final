"""
[복사본] 5undura/MotionPostProcessing 저장소의 scripts/postprocess.py (별도 과제에서 만든 후처리).
이 저장소만으로 재현할 수 있게 그대로 복사함. 수정은 원본 저장소에서 하고 다시 복사할 것.

[2단계] 후처리 — 제공 코드 p1_2_post_processing.py 를 고친 버전

제공 코드: 프레임마다 가장 낮은 발끝(31,32)을 y=0으로 내리고, 0 아래는 0으로 자름.
  → 발이 땅에 닿아 있을 때는 맞지만, 점프해서 공중에 떠 있을 때도 발을 바닥에 붙여 버린다.
    (MediaPipe world 좌표는 엉덩이가 항상 원점이라 '몸 전체의 실제 높이'가 데이터에 없기 때문)

이 파일의 후처리 순서 (각 단계는 --no-xxx 로 끌 수 있음 → 단계별 효과 비교)
  1. fill_gaps     사람이 안 잡힌 프레임을 앞뒤 좌표로 선형 보간 (제공 코드는 그냥 건너뜀 → 시간이 점프)
  2. hampel        튀는 값(이상치) 제거: 앞뒤 7프레임 중앙값에서 너무 먼 값을 중앙값으로 바꿈 (Pose2Sim 방식)
  3. smooth        떨림 제거: 저역통과 필터(Butterworth 6Hz, 앞뒤로 한 번씩 = 위상 지연 없음)
  4. fix_bones     팔다리 뼈 길이를 영상 전체의 중앙값으로 고정 (방향은 유지, 길이만 맞춤)
  5. level         카메라가 기울어 '위쪽'이 비뚤어진 걸 보정 (다리를 편 채 서 있는 프레임의 엉덩이→발 방향 = 수직)
  6. foot_lock     디딘 발 고정: 발이 바닥에 닿고 거의 안 움직이는 동안 발목의 수평 위치를 고정하고,
                   무릎은 2관절 IK로 다시 계산 (뼈 길이 유지) → 발 미끄러짐 제거
  7. height        발 접촉 기반 높이 복원  ← 핵심
       - 2D 화면 좌표로 발이 땅에 닿았는지 판정 (카메라 고정 가정)
       - 닿은 프레임: 제공 코드처럼 가장 낮은 발 관절(뒤꿈치 29,30 + 발끝 31,32)을 y=0에
       - 공중 프레임: 화면에서 엉덩이가 올라간 픽셀 × (m/px 비율)로 실제 높이 추정
       - 0 아래 자르기(clamp)는 하지 않음 (문제를 숨기지 않기 위해)

출력 (data/processed/):
  <이름>_raw.npy    보간만 한 원본 (T,33,3)
  <이름>_prof.npy   제공 코드 방식 결과 (비교 기준)
  <이름>_ours.npy   이 파일의 결과,  <이름>_ours.csv  Unity용 (제공 코드와 같은 형식)
  <이름>_info.json  발 접촉, 체공 구간, 기울기 각도 등

사용: python postprocess.py                 (data/raw_keypoints/*.npz 전부)
      python postprocess.py --no-smooth     (떨림 제거만 빼고 → 단계별 효과 비교용)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw_keypoints"
OUT_DIR = ROOT / "data" / "processed"

G = 9.81
FOOT = [29, 30, 31, 32]            # 뒤꿈치 L/R, 발끝 L/R
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 23, 24, 25, 26, 27, 28
# (부모, 자식) — 몸통에서 바깥쪽 순서. 부모를 먼저 고쳐야 자식 위치가 맞음
LIMB_BONES = [(11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
              (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
              (23, 25), (25, 27), (27, 29), (27, 31),
              (24, 26), (26, 28), (28, 30), (28, 32)]


# ------------------------------------------------------------------ 제공 코드 (비교 기준)
def _load_provided_module():
    """provided/scripts/p1_2_post_processing.py 를 수정 없이 그대로 불러온다.
    그 파일은 맨 위에서 viser(3D 뷰어)를 import 하는데, 계산에는 필요 없으니 없으면 빈 모듈로 대신한다."""
    import importlib.util
    import sys
    import types
    prov = ROOT / "provided"
    if str(prov) not in sys.path:
        sys.path.insert(0, str(prov))
    try:
        import utils.viser_test  # noqa: F401
    except ImportError:
        stub = types.ModuleType("utils.viser_test")
        stub.PoseViser = None
        sys.modules.setdefault("utils", types.ModuleType("utils"))
        sys.modules["utils.viser_test"] = stub
    spec = importlib.util.spec_from_file_location("p1_2_post_processing", prov / "scripts" / "p1_2_post_processing.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PROVIDED = _load_provided_module()


def provided_load(npz_path):
    """제공 코드 load_raw_keypoints 와 같음: 사람이 잡힌 프레임만 순서대로 (빈 프레임은 그냥 건너뜀)"""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    frames, seq = [], []
    for f, group in df.groupby("frame"):
        frames.append(int(f))
        seq.append(group.sort_values("landmark")[["x", "y", "z"]].values)
    return np.asarray(frames), np.asarray(seq, dtype=np.float64)


def provided_height_correction(raw_seq):
    """제공 코드의 create_height_corrected_target 을 그대로 호출"""
    return PROVIDED.create_height_corrected_target(raw_seq)


# ------------------------------------------------------------------ 1. 빈 프레임 보간
def fill_gaps(frames, world, image):
    """world: 검출된 프레임만 (N,33,3) / image: 모든 프레임 (T,33,4, 빈 프레임은 NaN)
    → 처음~마지막 검출 프레임 구간을 잘라, 그 사이 빈 프레임을 선형 보간"""
    first, last = frames.min(), frames.max()
    t_all = np.arange(first, last + 1)
    w = np.empty((len(t_all), 33, 3))
    for j in range(33):
        for c in range(3):
            w[:, j, c] = np.interp(t_all, frames, world[:, j, c])
    img = image[first:last + 1, :, :2].astype(np.float64)
    ok = np.isfinite(img[:, 0, 0])
    for j in range(33):
        for c in range(2):
            img[:, j, c] = np.interp(t_all, t_all[ok], img[ok, j, c])
    gaps = np.diff(frames) - 1
    return t_all, w, img, dict(filled_frames=int(gaps[gaps > 0].sum()), longest_gap=int(gaps.max(initial=0)))


# ------------------------------------------------------------------ 2. 튀는 값 제거
def hampel(arr, half=3, n_sigma=3.0, floor=0.01):
    """Hampel 필터 (Pose2Sim의 reject_outliers 와 같은 생각)
    값마다 앞뒤 half 프레임(총 7프레임)의 중앙값 m 과 '중앙값으로부터 떨어진 정도'(MAD)를 구해서,
    |값 − m| > n_sigma × 1.4826 × MAD 이면 튄 값으로 보고 m 으로 바꾼다.
    (1.4826 × MAD 는 정규분포에서 표준편차와 같아지게 하는 상수. floor 는 MAD가 0에 가까울 때 최소 허용 폭)
    평균 대신 중앙값을 쓰는 이유: 튄 값 하나가 평균은 끌고 가지만 중앙값은 거의 안 바뀜.
    → Butterworth 필터 앞에 둬야 함. 필터는 튄 값을 지우지 못하고 앞뒤 프레임으로 '번지게' 만들기 때문."""
    T = len(arr)
    if T < 2 * half + 1:
        return arr, np.zeros(arr.shape, bool)
    pad = np.concatenate([np.repeat(arr[:1], half, 0), arr, np.repeat(arr[-1:], half, 0)])
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * half + 1, axis=0)   # (T, ..., 7)
    med = np.median(win, axis=-1)
    mad = np.median(np.abs(win - med[..., None]), axis=-1)
    bad = np.abs(arr - med) > np.maximum(n_sigma * 1.4826 * mad, floor)
    return np.where(bad, med, arr), bad


# ------------------------------------------------------------------ 3. 떨림 제거
def butter2_lowpass(fps, cutoff):
    """2차 Butterworth 저역통과 필터 계수 (쌍선형 변환). scipy.signal.butter(2, ...) 와 같은 값"""
    k = np.tan(np.pi * cutoff / fps)
    norm = 1 / (1 + np.sqrt(2) * k + k * k)
    b0 = k * k * norm
    return (b0, 2 * b0, b0), (2 * (k * k - 1) * norm, (1 - np.sqrt(2) * k + k * k) * norm)


def lfilter_once(x, b, a):
    """y[n] = b0·x[n] + b1·x[n-1] + b2·x[n-2] − a1·y[n-1] − a2·y[n-2]  (시작값은 첫 샘플로 채워 튀지 않게)"""
    y = np.empty_like(x)
    x1 = x2 = y1 = y2 = x[0]
    for n in range(len(x)):
        y[n] = b[0] * x[n] + b[1] * x1 + b[2] * x2 - a[0] * y1 - a[1] * y2
        x2, x1, y2, y1 = x1, x[n], y1, y[n]
    return y


def smooth(arr, fps, cutoff=6.0):
    """떨림 제거: 2차 Butterworth 저역통과 필터를 앞→뒤로 한 번, 뒤→앞으로 한 번 (= filtfilt, 위상 지연 없음)
    6Hz: 사람 몸 움직임은 대부분 6Hz 이하라 동작은 남기고 그보다 빠른 떨림만 제거 (보행 분석에서 흔히 쓰는 값)
    (scipy가 이 macOS에서 로드되지 않아 직접 구현)"""
    if len(arr) < 10:
        return arr
    b, a = butter2_lowpass(fps, cutoff)
    pad = min(len(arr) - 1, int(fps))                      # 양 끝을 거울처럼 늘려서 가장자리 왜곡 방지
    x = np.concatenate([2 * arr[0] - arr[pad:0:-1], arr, 2 * arr[-1] - arr[-2:-pad - 2:-1]])
    y = lfilter_once(x, b, a)
    y = lfilter_once(y[::-1], b, a)[::-1]
    return y[pad:pad + len(arr)]


def one_euro(arr, fps, min_cutoff=1.0, beta=1.0, d_cutoff=1.0, scale=1.0, both_ways=True):
    """One Euro 필터 (Casiez 2012). Pose2Sim one_euro_filter_1d 처럼 앞→뒤, 뒤→앞 두 번 적용해 시간 지연을 없앰.
    핵심: cutoff = min_cutoff + beta × |속도|  → 가만히 있으면 강하게(min_cutoff), 빨리 움직이면 약하게 거름.
    Butterworth는 cutoff가 고정(6Hz)이라 '서 있을 때 떨림'과 '점프처럼 빠른 동작'을 같은 세기로 거른다.
    scale: 속도 단위를 맞추는 값. world(m)는 1, 화면(px)은 'px/m'를 넣어 같은 beta를 쓸 수 있게 함."""
    def alpha(cutoff):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau * fps)

    def once(x):
        y = np.empty_like(x)
        y[0], dx = x[0], np.zeros_like(x[0])
        a_d = alpha(d_cutoff)
        for n in range(1, len(x)):
            dx = dx + a_d * ((x[n] - y[n - 1]) * fps - dx)                # 속도도 한 번 걸러서 씀
            a = alpha(min_cutoff + beta * np.abs(dx) / scale)
            y[n] = y[n - 1] + a * (x[n] - y[n - 1])
        return y

    y = once(arr)
    return once(y[::-1])[::-1] if both_ways else y


# ------------------------------------------------------------------ 4. 뼈 길이 고정
def bone_lengths(seq):
    return np.stack([np.linalg.norm(seq[:, c] - seq[:, p], axis=1) for p, c in LIMB_BONES], 1)


def fix_bones(seq):
    """뼈마다 영상 전체의 길이 중앙값을 '진짜 길이'로 보고, 매 프레임 그 길이로 맞춘다.
    새 자식 위치 = (이미 고친) 부모 위치 + 진짜 길이 × (원래 뼈 방향)"""
    target = np.median(bone_lengths(seq), axis=0)
    out = seq.copy()
    for k, (p, c) in enumerate(LIMB_BONES):
        d = seq[:, c] - seq[:, p]
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        out[:, c] = out[:, p] + target[k] * d
    return out


# ------------------------------------------------------------------ 5. 기울기 보정
def leg_straightness(seq):
    """1에 가까우면 다리를 쭉 편 상태 (엉덩이→발목 직선거리 / 허벅지+정강이 길이)"""
    s = []
    for h, k, a in ((L_HIP, L_KNEE, L_ANKLE), (R_HIP, R_KNEE, R_ANKLE)):
        s.append(np.linalg.norm(seq[:, a] - seq[:, h], axis=1) /
                 (np.linalg.norm(seq[:, k] - seq[:, h], axis=1) + np.linalg.norm(seq[:, a] - seq[:, k], axis=1)))
    return np.minimum(*s)


def level(seq, contact):
    """다리를 편 채 서 있는 프레임에서 '발 중심 → 엉덩이 중심' 방향을 진짜 위쪽(+y)으로 보고 몸 전체를 회전"""
    standing = contact & (leg_straightness(seq) > 0.97)
    if standing.sum() < 5:
        return seq, 0.0
    hip = seq[standing][:, [L_HIP, R_HIP]].mean(1)
    feet = seq[standing][:, [L_ANKLE, R_ANKLE]].mean(1)
    up = (hip - feet).mean(0)
    up /= np.linalg.norm(up)
    target = np.array([0.0, 1.0, 0.0])
    angle = float(np.degrees(np.arccos(np.clip(up @ target, -1, 1))))
    axis = np.cross(up, target)
    if np.linalg.norm(axis) < 1e-8:
        return seq, angle
    axis /= np.linalg.norm(axis)
    th = np.radians(angle)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K        # 로드리게스 회전 공식
    return seq @ R.T, angle


# ------------------------------------------------------------------ 6. 디딘 발 고정 (foot lock)
LEGS = [(L_HIP, L_KNEE, L_ANKLE, (29, 31)), (R_HIP, R_KNEE, R_ANKLE, (30, 32))]


def foot_contact_each(img, ground_px, leg_px, tol_ratio=None, min_len=5):
    """발마다 따로 '닿음' 판정 (왼발, 오른발). 화면에서 그 발의 뒤꿈치·발끝이 바닥 높이 근처면 닿음"""
    tol_ratio = tol_ratio or CONTACT["tol"]
    out = []
    for _, _, _, (heel, toe) in LEGS:
        c = img[:, [heel, toe], 1].max(1) > ground_px - tol_ratio * leg_px
        for s_, e_ in runs_of(c):                        # 너무 짧게 닿은 건 무시
            if e_ - s_ + 1 < min_len:
                c[s_:e_ + 1] = False
        out.append(c)
    return np.stack(out, 1)                              # (T, 2)


def foot_lock(seq, foot_contact, fps, max_speed=0.3, ramp=3):
    """디딘 발의 수평 위치(x, z)를 고정해 미끄러짐을 없앤다.
    1) 고정할 구간: 그 발이 닿아 있고(foot_contact) 발목의 수평 속도가 max_speed[m/s] 미만인 연속 구간
       (속도 조건: 실제로 발을 끌거나 옮기는 동작까지 붙잡지 않으려고.
        '멈춰 있나'는 느린 성질이라 속도는 2Hz로 한 번 더 부드럽게 한 발목으로 잰다. 6Hz 그대로 재면 남은 떨림 때문에
        가만히 있는 발도 0.3m/s를 넘는 프레임이 20% 넘게 나옴)
    2) 구간마다 발목 수평 위치의 중앙값을 '디딘 자리'로 정함
    3) 발목을 그 자리로 옮기되, 엉덩이는 그대로 두고 무릎을 2관절 IK로 다시 계산 → 허벅지·정강이 길이 유지
       뒤꿈치·발끝은 '발 전체를 하나의 판'으로 보고, 구간 동안 발목에서의 위치(중앙값)에 고정
       (발 뼈는 7~20cm로 짧아서, 필터 후 남은 1cm 떨림도 발이 덜덜 도는 것처럼 보이기 때문)
    4) 구간 시작·끝 ramp 프레임은 0→1로 서서히 적용 (갑자기 '툭' 튀지 않게)
    엉덩이가 원점에 고정된 world 좌표라서, 실제로 몸이 이동하는 걸음걸이는 이 방법으로 표현 못 함 (한계)"""
    out = seq.copy()
    locked = np.zeros(foot_contact.shape, bool)
    for side, (h, k, a, (heel, toe)) in enumerate(LEGS):
        vel = np.gradient(smooth(seq[:, a, [0, 2]], fps, cutoff=2.0), axis=0) * fps
        still = foot_contact[:, side] & (np.linalg.norm(vel, axis=1) < max_speed)
        L1 = np.median(np.linalg.norm(seq[:, k] - seq[:, h], axis=1))
        L2 = np.median(np.linalg.norm(seq[:, a] - seq[:, k], axis=1))
        for s_, e_ in runs_of(still):
            n = e_ - s_ + 1
            if n < 5:
                continue
            locked[s_:e_ + 1, side] = True
            anchor = np.median(seq[s_:e_ + 1, a][:, [0, 2]], axis=0)
            foot_off = np.median(seq[s_:e_ + 1][:, [heel, toe]] - seq[s_:e_ + 1, a][:, None], axis=0)   # (2, 3)
            foot_len = np.median(np.linalg.norm(seq[s_:e_ + 1][:, [heel, toe]] - seq[s_:e_ + 1, a][:, None], axis=2), 0)
            foot_off *= (foot_len / np.linalg.norm(foot_off, axis=1))[:, None]    # 뼈 길이 유지
            w = np.minimum(1.0, np.minimum(np.arange(1, n + 1), np.arange(n, 0, -1)) / ramp)
            for i, t in enumerate(range(s_, e_ + 1)):
                H, K, A = seq[t, h], seq[t, k], seq[t, a]
                target = A.copy()
                target[[0, 2]] += w[i] * (anchor - A[[0, 2]])
                D = target - H
                dist = np.clip(np.linalg.norm(D), abs(L1 - L2) + 1e-4, L1 + L2 - 1e-4)
                u = D / (np.linalg.norm(D) + 1e-9)
                bend = (K - H) - ((K - H) @ u) * u                # 원래 무릎이 굽은 방향 유지
                bend /= np.linalg.norm(bend) + 1e-9
                cos_h = (L1 ** 2 + dist ** 2 - L2 ** 2) / (2 * L1 * dist)      # 코사인 법칙
                newK = H + L1 * (cos_h * u + np.sqrt(max(0.0, 1 - cos_h ** 2)) * bend)
                newA = H + dist * u
                out[t, k], out[t, a] = newK, newA
                cur_off = seq[t, [heel, toe]] - A
                off = (1 - w[i]) * cur_off + w[i] * foot_off
                off *= (foot_len / np.linalg.norm(off, axis=1))[:, None]
                out[t, [heel, toe]] = newA + off
    return out, locked


# ------------------------------------------------------------------ 7. 발 접촉 기반 높이
# 접촉 판정 설정 (영상마다 process()나 ablation.py가 채움). window_s=None이면 바닥선 하나
CONTACT = dict(window_s=None, fps=30.0, tol=0.04)


def detect_contact(img, min_flight=None, tol_ratio=0.04, window_s="cfg", fps=None):
    """화면(픽셀)에서 발이 땅 높이에 있으면 '닿음'.  (화면 y는 아래로 갈수록 커짐)
    땅 높이 = 발이 가장 낮게 내려온 위치 근처(90 백분위수)
    허용 오차 = 다리 길이의 4% (약 3~4cm)
    window_s: None이면 영상 전체에서 땅 높이 하나 (가짜 데이터처럼 사람이 제자리에 있을 때).
              숫자(초)면 '실제 영상 모드': 사람이 카메라 쪽으로 다가오거나 멀어지면 화면 속 바닥선이 위아래로 움직임
              (실제 태권도 영상에서 ±20px인데 허용 오차는 7px였음) → 바닥선을 시간에 따라 다시 잼.
              1차 시도: 창마다 발 높이 90 백분위 → 착지 후 다른 깊이에 서면 1초 넘게 '공중'으로 오판
              2차(현재): '화면에서 발이 멈춰 있으면 땅에 닿은 것' (공중의 발은 계속 움직임)
                → 발이 0.15초 이상 멈춘 프레임들의 높이를 이어 붙여 바닥선으로 쓰고, 멈춘 프레임은 무조건 '닿음'
                → 허용 오차 12%, 공중은 0.15초 이상만 인정"""
    if window_s == "cfg":
        window_s = CONTACT["window_s"]
    fps = fps or CONTACT["fps"]
    if min_flight is None:
        min_flight = max(3, int(round(0.1 * fps)))       # 0.1초보다 짧은 '공중'은 잡음
    foot_y = img[:, FOOT, 1].max(1)
    leg_seq = np.linalg.norm(img[:, [L_HIP, R_HIP]] - img[:, [L_ANKLE, R_ANKLE]], axis=2).mean(1)
    leg_px = np.median(leg_seq)
    if window_s is None:
        ground_seq = np.full(len(foot_y), np.percentile(foot_y, 90))
        leg_tol = np.full(len(foot_y), leg_px)
        still = np.zeros(len(foot_y), bool)
    else:
        tol_ratio = max(tol_ratio, 0.12)
        min_flight = max(min_flight, int(round(0.15 * fps)))
        speed = np.abs(np.gradient(foot_y)) * fps / leg_px          # 발의 화면 속 속도 [다리 길이/초]
        still = speed < 0.5
        for s_, e_ in runs_of(still):
            if e_ - s_ + 1 < int(0.15 * fps):
                still[s_:e_ + 1] = False
        k = np.where(still)[0]
        g_raw = np.interp(np.arange(len(foot_y)), k, foot_y[k]) if len(k) else foot_y
        half = max(1, int(window_s * fps / 2))
        idx = [slice(max(0, i - half), i + half + 1) for i in range(len(foot_y))]
        ground_seq = np.array([np.percentile(g_raw[w], 90) for w in idx])
        leg_tol = np.array([np.median(leg_seq[w]) for w in idx])
    CONTACT["tol"] = tol_ratio
    contact = (foot_y > ground_seq - tol_ratio * leg_tol) | still
    # 너무 짧은 '공중'(min_flight 프레임 미만)은 잡음으로 보고 닿음으로 처리
    runs = runs_of(~contact)
    for s, e in runs:
        if e - s + 1 < min_flight:
            contact[s:e + 1] = True
        elif window_s is not None:
            # 실제 영상 모드: 발이 다리 길이의 25%(약 20cm)도 안 떴으면 점프가 아니라 스텝·피벗으로 봄
            # (실제 회오리 발차기 4번은 53~159%, 오검출된 스텝은 17%)
            lift = (ground_seq[s:e + 1] - foot_y[s:e + 1]) / leg_tol[s:e + 1]
            if lift.max() < 0.25:
                contact[s:e + 1] = True
    ground = ground_seq if window_s is not None else float(ground_seq[0])
    return contact, ground, float(leg_px)


def runs_of(mask):
    """True가 연속된 구간 [(시작, 끝), ...]"""
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        if not v and start is not None:
            out.append((start, i - 1)); start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def scale_to_height(seq, standing, height_m):
    """[선택] 실제 키로 몸 크기 보정 (Sports2D의 '실제 키 ÷ 화면 속 키' 생각을 world 좌표에 적용)
    MediaPipe world 좌표의 미터는 모델이 추정한 값이라 실제 몸 크기와 다를 수 있다 → 점프 높이도 같은 비율로 틀림.
    머리 꼭대기 관절이 없어서 키 = (코 높이 − 가장 낮은 발 높이) ÷ 0.92 로 근사 (코는 대략 키의 92% 높이, 인체 치수 근사값).
    서 있는 프레임들의 중앙값으로 비율 k = 실제 키 / 추정 키 를 구해 좌표 전체에 곱함."""
    if standing.sum() < 5:
        return seq, 1.0
    est = np.median((seq[standing, 0, 1] - seq[standing][:, FOOT, 1].min(1)) / 0.92)
    k = float(height_m / est)
    return seq * k, k


def fit_ballistic(off, contact, fps):
    """[선택] 공중 구간을 포물선으로 맞추기 (Rokoko의 'jumping arc' 아이디어 + 물리)
    공중에서는 중력만 받으니 높이 h(t) = h0 + v0·t − ½·g·t².  g는 알고 있으니 모르는 값은 h0, v0 두 개뿐.
    → 'h(t) + ½·g·t²' 가 t에 대한 직선이 되므로 직선 맞추기(최소제곱)로 h0, v0를 구한다.
    프레임마다 따로 잰 화면 측정값의 잡음을 구간 전체로 평균하는 효과.
    한계: 포물선을 따르는 건 무게중심이지 엉덩이가 아님 (공중에서 다리를 접으면 몇 cm 어긋남)."""
    out = off.copy()
    resid = []
    for s, e in runs_of(~contact):
        n = e - s + 1
        if n < 3:
            continue
        tt = np.arange(n) / fps
        v0, h0 = np.polyfit(tt, off[s:e + 1] + 0.5 * G * tt ** 2, 1)
        fit = h0 + v0 * tt - 0.5 * G * tt ** 2
        resid.append(float(np.sqrt(np.mean((off[s:e + 1] - fit) ** 2))))
        out[s:e + 1] = fit
    return out, resid


def height(seq, img, contact, fps, ground_px, ballistic=False):
    """프레임마다 몸 전체를 위로 올릴 양(offset = 엉덩이 높이)을 정한다. 결과 = seq + offset (y축)

    닿은 프레임: 가장 낮은 발 관절을 y=0에 (제공 코드와 같은 생각, 3D라서 정확)
    공중 프레임: 화면에서 직접 잰 '바닥선 → 엉덩이' 높이(px) × m/px 비율
                 단, 2D 측정과 3D 값은 기준점이 조금 달라서, 닿은 프레임들에서 둘의 차이(bias)를 구해 빼 준다
    """
    off = -seq[:, FOOT, 1].min(1)
    # m/px: world 다리 길이(x,y 평면) ÷ 화면 다리 길이, 닿은 프레임들의 중앙값
    leg_w = np.linalg.norm(seq[:, [L_HIP, R_HIP], :2] - seq[:, [L_ANKLE, R_ANKLE], :2], axis=2).mean(1)
    leg_p = np.linalg.norm(img[:, [L_HIP, R_HIP]] - img[:, [L_ANKLE, R_ANKLE]], axis=2).mean(1)
    mpp = float(np.median(leg_w[contact] / leg_p[contact]))
    hip_px = img[:, [L_HIP, R_HIP], 1].mean(1)
    h2d = (np.asarray(ground_px) - hip_px) * mpp          # 화면으로 잰 엉덩이 높이 (모든 프레임). 바닥선이 프레임마다 다를 수 있음
    bias = float(np.median(h2d[contact] - off[contact]))  # 2D와 3D 기준 차이 보정값
    off[~contact] = h2d[~contact] - bias
    resid = []
    if ballistic:
        off, resid = fit_ballistic(off, contact, fps)
    flights = []
    for i_run, (s, e) in enumerate(runs_of(~contact)):
        n = e - s + 1
        base = np.mean([off[i] for i in (s - 1, e + 1) if 0 <= i < len(off)])
        t_air = (n + 1) / fps
        flights.append(dict(start=int(s), end=int(e), frames=int(n), seconds=round(t_air, 3),
                            peak_lift_m=round(float(off[s:e + 1].max() - base), 3),
                            physics_peak_m=round(G * t_air ** 2 / 8, 3),   # 체공시간 T → 최고 높이 g·T²/8
                            parabola_resid_cm=(round(resid[i_run] * 100, 2) if ballistic and i_run < len(resid) else None)))
    out = seq.copy()
    out[:, :, 1] += off[:, None]
    return out, flights, mpp


# ------------------------------------------------------------------ 저장
def export_unity_csv(motion, path):
    """제공 코드 export_unity_csv 와 같은 형식"""
    T = len(motion)
    rows = np.column_stack([np.repeat(np.arange(T), 33), np.tile(np.arange(33), T),
                            motion.reshape(-1, 3), np.ones(T * 33)])
    pd.DataFrame(rows, columns=["frame", "landmark", "x", "y", "z", "visibility"]).astype(
        {"frame": int, "landmark": int}).to_csv(path, index=False, encoding="utf-8")


def process(npz_path, opts):
    z = np.load(npz_path, allow_pickle=True)
    if "image" not in z:
        raise SystemExit(f"{npz_path.name}: 2D 좌표가 없습니다. scripts/extract.py 로 다시 추출하세요.")
    fps = float(z["fps"])
    CONTACT.update(window_s=opts.ground_window, fps=fps)
    frames, world = provided_load(npz_path)
    prof = provided_height_correction(world)

    t, raw, img, gap_info = fill_gaps(frames, world, z["image"])
    seq, img_s = raw.copy(), img.copy()
    n_out = 0
    if opts.outlier:
        seq, bad = hampel(seq, floor=0.01)
        img_s, _ = hampel(img_s, floor=2.0)
        n_out = int(bad.any(2).sum())
    if opts.smooth:
        if opts.filter == "oneeuro":            # 3D만 One Euro, 2D는 Butterworth (filter_compare.py 결과)
            seq, img_s = one_euro(seq, fps, 2.0, 5.0), smooth(img_s, fps)
        else:
            seq, img_s = smooth(seq, fps), smooth(img_s, fps)
    if opts.bones:
        seq = fix_bones(seq)
    contact, ground_px, leg_px = detect_contact(img_s)
    tilt = 0.0
    if opts.level:
        seq, tilt = level(seq, contact)
    scale_k = 1.0
    if opts.height_m:
        seq, scale_k = scale_to_height(seq, contact & (leg_straightness(seq) > 0.97), opts.height_m)
    feet_c = foot_contact_each(img_s, ground_px, leg_px)
    locked = np.zeros_like(feet_c)
    if opts.footlock:
        seq, locked = foot_lock(seq, feet_c, fps)
    if opts.flight:
        ours, flights, mpp = height(seq, img_s, contact, fps, ground_px, ballistic=opts.ballistic)
    else:                                   # 체공 복원 없이: 매 프레임 발 4개 중 최저점을 0에 (clamp 없음)
        ours, flights, mpp = seq.copy(), [], None
        ours[:, :, 1] -= ours[:, FOOT, 1].min(1)[:, None]

    name = npz_path.stem + opts.suffix
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / f"{name}_raw.npy", raw)
    np.save(OUT_DIR / f"{name}_prof.npy", prof)
    np.save(OUT_DIR / f"{name}_ours.npy", ours)
    export_unity_csv(ours, OUT_DIR / f"{name}_ours.csv")
    info = dict(source=npz_path.name, fps=fps, frames=t.tolist(), prof_frames=frames.tolist(),
                contact=contact.astype(int).tolist(), foot_contact=feet_c.astype(int).tolist(),
                locked=locked.astype(int).tolist(), outlier_joint_frames=n_out, flights=flights, tilt_deg=round(tilt, 2), scale_k=round(scale_k, 3),
                m_per_px=mpp, ground_px=np.round(np.atleast_1d(ground_px), 1).tolist(), ground_window_s=opts.ground_window, leg_px=leg_px, steps=vars(opts), **gap_info)
    json.dump(info, open(OUT_DIR / f"{name}_info.json", "w"), indent=1)
    fl = ", ".join(f"{f['seconds']}s 체공→{f['peak_lift_m']*100:.0f}cm (물리식 {f['physics_peak_m']*100:.0f}cm)"
                   for f in flights) or "없음"
    print(f"[{name}] {len(t)} frames, 보간 {gap_info['filled_frames']}f, 튄 값 {n_out}개, 발 고정 {locked.any(1).mean()*100:.0f}%, "
          f"기울기 {tilt:.1f}°, "
          f"닿음 {contact.mean()*100:.0f}% | 점프: {fl}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-outlier", dest="outlier", action="store_false")
    ap.add_argument("--no-smooth", dest="smooth", action="store_false")
    ap.add_argument("--no-bones", dest="bones", action="store_false")
    ap.add_argument("--no-level", dest="level", action="store_false")
    ap.add_argument("--no-footlock", dest="footlock", action="store_false")
    ap.add_argument("--no-flight", dest="flight", action="store_false")
    ap.add_argument("--filter", choices=["butter", "oneeuro"], default="butter",
                    help="떨림 제거 필터. oneeuro = 3D만 One Euro(2Hz, β5), 2D는 Butterworth")
    ap.add_argument("--ballistic", action="store_true", help="공중 구간을 포물선으로 맞춤")
    ap.add_argument("--ground-window", type=float, default=None,
                    help="화면 속 바닥선을 몇 초 창마다 따로 잴지 (실제 영상은 3 정도. 생략하면 영상 전체에서 하나)")
    ap.add_argument("--height-m", type=float, default=None, help="실제 키[m]. 주면 몸 크기를 키에 맞춤")
    ap.add_argument("--suffix", default="", help="출력 이름 뒤에 붙일 말 (단계별 비교용)")
    ap.add_argument("--only", help="이 이름의 npz만 처리")
    opts = ap.parse_args()
    paths = sorted(RAW_DIR.glob(f"{opts.only or '*'}.npz"))
    if not paths:
        raise SystemExit(f"관절 파일이 없습니다: {RAW_DIR}  (먼저 extract.py)")
    for p in paths:
        process(p, opts)


if __name__ == "__main__":
    main()
