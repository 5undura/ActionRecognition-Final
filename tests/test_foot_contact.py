"""scripts/s70_foot_contact.py (디딤 판정)와 scripts/s70_traj_opt.py (경로 최적화)의 시험. 가짜 궤적, GPU 필요 없음

사용: python tests/test_foot_contact.py   (pytest가 있으면 python -m pytest tests 로도 된다)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import s70_foot_contact as fc  # noqa: E402
import s70_traj_opt as to  # noqa: E402

FPS = 30.0
T = 90


def body(pelvis, left_foot, right_foot):
    """골반 위치 (T,3)와 두 발 위치 (T,3, 발목 바닥 높이) → MediaPipe 33관절 세계 좌표 (T,33,3, y 위)"""
    W = np.zeros((len(pelvis), 33, 3))
    W[:] = pelvis[:, None]
    W[:, 11] = W[:, 12] = pelvis + [0, 0.5, 0]                     # 어깨
    W[:, 23], W[:, 24] = pelvis + [0.1, 0, 0], pelvis - [0.1, 0, 0]
    for ank, heel, toe, foot in ((27, 29, 31, left_foot), (28, 30, 32, right_foot)):
        W[:, ank] = foot + [0, 0.08, 0]
        W[:, heel] = foot + [0, 0.0, -0.05]
        W[:, toe] = foot + [0, 0.0, 0.15]
    return W


def walk():
    """왼발 디딤 0~44, 오른발 디딤 45~89. 디딤이 아닌 발은 10cm 들고 앞으로 간다"""
    t = np.arange(T)
    lf, rf = np.zeros((T, 3)), np.zeros((T, 3))
    lf[:, 0], rf[:, 0] = 0.1, -0.1
    lf[45:, 1] = 0.10
    lf[45:, 2] = np.linspace(0, 0.6, T - 45)
    rf[:45, 1] = 0.10
    rf[:45, 2] = np.linspace(-0.3, 0.3, 45)
    rf[45:, 2] = 0.3
    pel = np.zeros((T, 3))
    pel[:, 1] = 0.9
    pel[:, 2] = t / T * 0.6
    return pel, lf, rf


def test_static_segments_3d():
    W = body(*walk())
    c = fc.contact_c1(W, FPS, h=0.05, v=0.5)
    assert c[:45, 0].all() and not c[45:, 0].any(), "왼발 디딤 구간"
    assert c[45:, 1].all() and not c[:45, 1].any(), "오른발 디딤 구간"


def test_drop_short():
    m = np.array([0, 1, 1, 0, 1, 1, 1, 1, 0], bool)
    assert fc.drop_short(m, 3).tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 0]


def test_2d_cue_recovers_drifting_foot():
    """세계 좌표에서는 디딘 왼발이 1 m/s로 흐르지만 화면에서는 멈춰 있으면 화면 단서로 디딤으로 잡는다"""
    pel, lf, rf = walk()
    drift = np.zeros((T, 3))
    drift[:, 2] = np.arange(T) / FPS * 1.0
    W = body(pel, lf + drift * (np.arange(T) < 45)[:, None], rf)
    img = np.zeros((T, 33, 2))
    img[:, 11] = img[:, 12] = [500, 300]
    img[:, 23] = img[:, 24] = [500, 500]                            # 몸 크기 200px
    img[:, 29], img[:, 31] = [480, 900], [480, 920]                 # 왼발: 화면에서 멈춤
    img[:, 30] = img[:, 32] = np.stack([520 + np.arange(T) * 3.0, np.full(T, 900)], 1)   # 오른발: 화면에서 움직임 (90px/s)
    vis = np.ones((T, 33))
    det = np.ones(T, bool)
    off = fc.contact_c1(W, FPS, h=0.05, v=0.5)
    on = fc.contact_c1(W, FPS, h=0.05, v=0.5, k=0.1, img=img, vis=vis, det=det, static=np.ones(T, bool))
    assert off[:45, 0].sum() == 0, "3D 규칙만으로는 흐르는 발을 못 잡는다"
    assert on[:45, 0].all(), "화면 단서로 잡는다"
    no_static = fc.contact_c1(W, FPS, h=0.05, v=0.5, k=0.1, img=img, vis=vis, det=det, static=np.zeros(T, bool))
    assert no_static[:45, 0].sum() == 0, "고정 카메라 구간이 아니면 화면 단서를 쓰지 않는다"


def test_static_frames():
    R = np.repeat(np.eye(3)[None], 10, 0)
    a = np.radians(30)
    R[5] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    s = fc.static_frames(R)
    assert s.sum() == 9 and not s[5]


def test_optimization_stops_sliding_foot():
    """디딘 발이 몸 전체 이동 오차 때문에 1.5 cm/프레임 미끄러지면, 최적화 뒤 디딘 발의 수평 속도가 거의 0이 된다"""
    pel, lf, rf = walk()
    W_true = body(pel, lf, rf)
    err = np.zeros((T, 3))
    err[:, 0] = np.arange(T) * 0.015
    W = W_true + err[:, None]
    contact = fc.contact_c1(W_true, FPS, h=0.05, v=0.5)
    before = np.linalg.norm(np.diff(W[:45, 27][:, [0, 2]], axis=0), axis=1).mean() * FPS
    Wo, shift, info = to.optimize_path(W, contact, wa=1.0, wb=0.0, wc=1.0)
    after_l = np.linalg.norm(np.diff(Wo[:45, 27][:, [0, 2]], axis=0), axis=1).mean() * FPS
    after_r = np.linalg.norm(np.diff(Wo[46:, 28][:, [0, 2]], axis=0), axis=1).mean() * FPS
    assert before > 0.4
    assert after_l < 0.02 and after_r < 0.02, (before, after_l, after_r)
    assert np.allclose(np.diff(Wo, axis=1), np.diff(W, axis=1)), "관절끼리의 상대 위치는 그대로"
    assert np.allclose(shift[:, 1], 0), "높이는 바꾸지 않는다"


def test_image_term_pulls_path_to_camera_ray():
    """세계 경로가 2배로 늘어나 있어도, 고정 카메라에서 본 MediaPipe 2D를 따르면 실제 경로 쪽으로 돌아온다"""
    pel, lf, rf = walk()
    pel = pel.copy()
    pel[:, 0] = np.sin(np.arange(T) / 15.0) * 0.5                  # 옆으로 흔들리는 실제 경로
    lf, rf = lf.copy(), rf.copy()
    lf[:, 0] += pel[:, 0]
    rf[:, 0] += pel[:, 0]
    W_true = body(pel, lf, rf)
    Rwc = np.diag([1.0, -1.0, -1.0])                                # 세계 y 위 → 카메라 y 아래, 카메라는 −z를 본다
    Tc = np.array([0.0, 1.0, 5.0])
    C = W_true @ Rwc + Tc
    K = np.array([[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]])
    img = np.zeros((T, 33, 2))
    for j in range(33):
        img[:, j] = to.project(C[:, j], K)
    stretch = np.zeros((T, 3))
    stretch[:, 0] = pel[:, 0]                                       # 세계 좌표 경로가 실제의 2배로 흔들림
    W = W_true + stretch[:, None]
    R = np.repeat(Rwc[None], T, 0)
    no_contact = np.zeros((T, 2), bool)
    Wo, _, info = to.optimize_path(W, no_contact, wa=1.0, wb=1.0, wc=1.0, C=C, R=R, K=K, img=img,
                                   vis=np.ones((T, 33)), det=np.ones(T, bool))
    err_before = np.abs(W[:, 23, 0] - W_true[:, 23, 0]).mean()
    err_after = np.abs((Wo[:, 23, 0] - Wo[:, 23, 0].mean()) - (W_true[:, 23, 0] - W_true[:, 23, 0].mean())).mean()
    assert info["n_image_rows"] > 0
    assert err_after < 0.2 * err_before, (err_before, err_after)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"[ok] {name}")
