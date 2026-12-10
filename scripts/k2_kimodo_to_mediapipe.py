"""
[K2] Kimodo가 만든 동작(SOMA 77관절)을 실제 영상 데이터와 같은 MediaPipe 33관절 형식으로 바꾼다

왜: 학습 돌려차기 영상이 차는 다리 한쪽에 치우쳐 있어서(7개 중 4개가 거의 오른발), 왼발·여러 카메라 각도의
    합성 동작을 넣으면 돌려차기가 나아질 것이라고 봤다. 학습 방법을 바꿔서는 안 움직였으므로(T 실험), 데이터로 채워 보는 실험이다.
    결과: 이 가설은 맞지 않았다. 세 클래스 합성을 넣으면 앞차기·돌개차기 재현율이 오르고 돌려차기는 조금 내려갔고,
    돌려차기 합성만 넣으면 거의 그대로였다 (보고서 4.4).
    Kimodo(NVIDIA, 2026)는 700시간 모션캡처로 학습한 동작 생성 모델로, 글로 쓴 설명대로 3D 동작을 만든다.

좌표 맞추기
  Kimodo: 미터, y 위쪽, 사람이 +z 방향을 봄, 사람의 왼쪽이 +x
  내 npz(MediaPipe world, s1에서 y를 뒤집어 저장): 미터, y 위쪽, 카메라 쪽이 -z, 카메라를 보는 사람의 왼쪽이 +x, 엉덩이 중심이 원점
  → 카메라가 사람 정면(+z)에 있다고 보면 (x, y, z)_npz = (X, Y, -Z), 그리고 매 프레임 엉덩이 중심을 빼면 된다.
  카메라 방향을 바꾼 효과를 내려고 y축 기준으로 몸을 돌린 뒤 변환한다 (--yaw).

관절 대응 (SOMA 이름 → MediaPipe 번호)
  어깨 Arm→11/12, 팔꿈치 ForeArm→13/14, 손목 Hand→15/16, 새끼·검지·엄지 → 17~22
  엉덩이 Leg→23/24, 무릎 Shin→25/26, 발목 Foot→27/28, 발끝 ToeEnd→31/32
  뒤꿈치 29/30: SOMA에 없어서 발목에서 발끝 반대 방향으로 6cm, 아래로 4cm 내린 점으로 만든다
  얼굴 0~10: 눈(LeftEye/RightEye), 머리(Head), 턱(Jaw)으로 근사 (분류에 거의 안 쓰이는 점들)

MediaPipe 흉내 (--noise): 실제 입력은 MediaPipe 추정값이라 떨리고 깊이(z)가 부정확하다.
  관절마다 천천히 변하는 오차(약 1.5cm, 깊이는 3배)를 더한다. 모션 후처리 과제에서 가짜 데이터를 만들 때 쓴 방식과 같다.

사용: python k2_kimodo_to_mediapipe.py --src ../data/kimodo_raw --dst ../data/synth_keypoints --yaw 0 30 -30 --noise
  입력: <src>/<클래스>/*.npz (k1_generate_kimodo.py 결과, posed_joints (T,77,3))
  출력: <dst>/<클래스>/<이름>_yaw<각도>.npz  (s1_extract_keypoints.py 결과와 같은 형식: data = 프레임, 관절, x, y, z, 신뢰도)
  확인용 그림: <dst>/preview/<이름>.png
"""
import argparse
from pathlib import Path

import numpy as np

SOMA77 = ['Hips', 'Spine1', 'Spine2', 'Chest', 'Neck1', 'Neck2', 'Head', 'HeadEnd', 'Jaw', 'LeftEye', 'RightEye',
          'LeftShoulder', 'LeftArm', 'LeftForeArm', 'LeftHand', 'LeftHandThumb1', 'LeftHandThumb2', 'LeftHandThumb3',
          'LeftHandThumbEnd', 'LeftHandIndex1', 'LeftHandIndex2', 'LeftHandIndex3', 'LeftHandIndex4', 'LeftHandIndexEnd',
          'LeftHandMiddle1', 'LeftHandMiddle2', 'LeftHandMiddle3', 'LeftHandMiddle4', 'LeftHandMiddleEnd', 'LeftHandRing1',
          'LeftHandRing2', 'LeftHandRing3', 'LeftHandRing4', 'LeftHandRingEnd', 'LeftHandPinky1', 'LeftHandPinky2',
          'LeftHandPinky3', 'LeftHandPinky4', 'LeftHandPinkyEnd', 'RightShoulder', 'RightArm', 'RightForeArm', 'RightHand',
          'RightHandThumb1', 'RightHandThumb2', 'RightHandThumb3', 'RightHandThumbEnd', 'RightHandIndex1',
          'RightHandIndex2', 'RightHandIndex3', 'RightHandIndex4', 'RightHandIndexEnd', 'RightHandMiddle1',
          'RightHandMiddle2', 'RightHandMiddle3', 'RightHandMiddle4', 'RightHandMiddleEnd', 'RightHandRing1',
          'RightHandRing2', 'RightHandRing3', 'RightHandRing4', 'RightHandRingEnd', 'RightHandPinky1', 'RightHandPinky2',
          'RightHandPinky3', 'RightHandPinky4', 'RightHandPinkyEnd', 'LeftLeg', 'LeftShin', 'LeftFoot', 'LeftToeBase',
          'LeftToeEnd', 'RightLeg', 'RightShin', 'RightFoot', 'RightToeBase', 'RightToeEnd']
I = {n: i for i, n in enumerate(SOMA77)}

# MediaPipe 번호 → SOMA 관절 이름 (뒤꿈치 29·30과 얼굴 일부는 아래에서 따로 계산)
DIRECT = {11: 'LeftArm', 12: 'RightArm', 13: 'LeftForeArm', 14: 'RightForeArm', 15: 'LeftHand', 16: 'RightHand',
          17: 'LeftHandPinky1', 18: 'RightHandPinky1', 19: 'LeftHandIndex1', 20: 'RightHandIndex1',
          21: 'LeftHandThumb2', 22: 'RightHandThumb2', 23: 'LeftLeg', 24: 'RightLeg', 25: 'LeftShin', 26: 'RightShin',
          27: 'LeftFoot', 28: 'RightFoot', 31: 'LeftToeEnd', 32: 'RightToeEnd',
          2: 'LeftEye', 5: 'RightEye'}
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
         (27, 29), (27, 31), (24, 26), (26, 28), (28, 30), (28, 32), (0, 11), (0, 12)]


def soma_to_mp33(P):
    """P: (T, 77, 3) SOMA 관절 위치 [m] → (T, 33, 3), 같은 좌표계"""
    T = len(P)
    out = np.zeros((T, 33, 3), np.float32)
    for k, n in DIRECT.items():
        out[:, k] = P[:, I[n]]
    head, jaw = P[:, I['Head']], P[:, I['Jaw']]
    le, re = P[:, I['LeftEye']], P[:, I['RightEye']]
    eye_mid = (le + re) / 2
    fwd = eye_mid - head                                  # 머리 중심 → 눈 방향 (얼굴 앞쪽)
    side = (le - re) / 2                                  # 오른눈 → 왼눈 방향 절반
    out[:, 0] = eye_mid + 0.5 * fwd - np.array([0, 0.03, 0])          # 코: 눈 사이에서 조금 앞·아래
    out[:, 1], out[:, 3] = le - 0.3 * side, le + 0.3 * side            # 왼눈 안쪽·바깥쪽
    out[:, 4], out[:, 6] = re + 0.3 * side, re - 0.3 * side            # 오른눈 안쪽·바깥쪽
    out[:, 7], out[:, 8] = head + 2.2 * side, head - 2.2 * side        # 귀: 머리 중심에서 옆으로
    mouth = jaw + 0.6 * fwd
    out[:, 9], out[:, 10] = mouth + 0.6 * side, mouth - 0.6 * side     # 입 왼쪽·오른쪽
    for heel, ankle, toe in [(29, 27, 31), (30, 28, 32)]:
        d = out[:, toe] - out[:, ankle]
        d[:, 1] = 0
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
        out[:, heel] = out[:, ankle] - 0.06 * d - np.array([0, 0.04, 0])
    return out


def to_ours(mp, yaw_deg):
    """Kimodo 좌표(y 위, +z 정면) → 내 npz 형식. 몸을 yaw만큼 돌린 뒤 (X, Y, -Z), 엉덩이 중심을 원점으로"""
    t = np.deg2rad(yaw_deg)
    R = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]], np.float32)
    q = mp @ R.T
    q[..., 2] *= -1
    return q - q[:, [23, 24]].mean(1, keepdims=True)


def mediapipe_noise(x, rng, sigma=0.015, depth_mult=3.0, smooth=5):
    """관절마다 천천히 변하는 오차 (이동 평균으로 부드럽게 만든 가우시안). 깊이(z) 오차는 더 크게"""
    T = len(x)
    n = rng.normal(0, 1, (T + 2 * smooth, 33, 3))
    k = np.ones(2 * smooth + 1) / (2 * smooth + 1)
    n = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 0, n)[:T]
    n = n / (n.std() + 1e-9) * sigma
    n[..., 2] *= depth_mult
    return (x + n).astype(np.float32)


def save_npz(path, mp, fps):
    T = len(mp)
    f = np.repeat(np.arange(T), 33)
    lm = np.tile(np.arange(33), T)
    data = np.column_stack([f, lm, mp.reshape(-1, 3), np.ones(T * 33)]).astype(np.float64)
    np.savez_compressed(path, data=data, image=np.zeros((T, 33, 4), np.float32), fps=np.float32(fps),
                        total_frames=np.int64(T))


def preview(path, mp, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    idx = np.linspace(0, len(mp) - 1, 8).astype(int)
    fig, axes = plt.subplots(1, 8, figsize=(16, 2.6))
    for ax, t in zip(axes, idx):
        p = mp[t]
        for a, b in BONES:
            c = "#257de0" if a in (11, 13, 15, 23, 25, 27, 29, 31) and b in (13, 15, 25, 27, 29, 31) else \
                "#f47230" if b in (14, 16, 26, 28, 30, 32) else "#666666"
            ax.plot([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]], color=c, lw=2)
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1.2, 1.0)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"f{t}", fontsize=8)
    fig.suptitle(title + "  (blue = left limbs, orange = right limbs, camera view)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="../data/kimodo_raw")
    ap.add_argument("--dst", default="../data/synth_keypoints")
    ap.add_argument("--yaw", type=float, nargs="+", default=[0.0])
    ap.add_argument("--noise", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    src, dst = Path(a.src), Path(a.dst)
    (dst / "preview").mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(src.glob("*/*.npz")):
        z = np.load(p, allow_pickle=True)
        P = z["posed_joints"].astype(np.float32)
        fps = float(z["fps"]) if "fps" in z.files else 30.0
        mp = soma_to_mp33(P)
        for yaw in a.yaw:
            q = to_ours(mp, yaw)
            if a.noise:
                q = mediapipe_noise(q, rng)
            out = dst / p.parent.name / f"{p.stem}_yaw{int(yaw):+d}.npz"
            out.parent.mkdir(parents=True, exist_ok=True)
            save_npz(out, q, fps)
            if yaw == a.yaw[0]:
                preview(dst / "preview" / f"{p.parent.name}_{p.stem}.png", q, f"{p.parent.name}/{p.stem}")
            n += 1
    print(f"→ {n}개 저장: {dst}")


if __name__ == "__main__":
    main()
