"""
결과 확인용 영상: 원본 영상 위에 GEM-X 관절(MediaPipe 33관절 자리로 바꾼 것)을 화면에 투영해 그린다 (mocap/run.py가 씀)

- 뼈대: GEM-X 카메라 좌표 관절을 K로 투영한 것. 후처리는 몸 전체를 세계 좌표에서 옮길 뿐이라 화면 위 자세는 같다.
- 발: 디딤으로 판정한 프레임은 발목·뒤꿈치·발끝 점을 초록, 아니면 빨강으로 칠한다.
- 왼쪽 위 글자: 프레임 번호, 공중 판정(AIR), 사람 상자를 보간으로 채운 프레임(box interp).
GEM-X가 쓰지 않은 원본 프레임(45fps 이상 영상에서 건너뛴 프레임)은 그리지 않고, 결과 영상은 GEM-X 프레임만 담는다.
"""
from pathlib import Path

import numpy as np

LEFT_FOOT, RIGHT_FOOT = (27, 29, 31), (28, 30, 32)


def render(video, gemx_npz, joints_npz, dst, box_npz=None, max_width=960):
    import cv2
    from common import POSE_CONNECTIONS
    from s18_hmr_to_mediapipe import project
    from s28_gemx_to_mediapipe import soma_names_to_mp33

    z = np.load(gemx_npz, allow_pickle=True)
    jz = np.load(joints_npz, allow_pickle=True)
    C = soma_names_to_mp33(z["joints_incam"], z["joint_names"], y_down=True).astype(np.float64)
    img = project(C, z["K"])[..., :2]
    src = np.asarray(z["src_frames"])
    contact, air = jz["contact"].astype(bool), jz["air"].astype(bool)
    interp = None
    if box_npz is not None and Path(box_npz).exists():
        b = np.load(box_npz, allow_pickle=True)
        if np.array_equal(b["src_frames"], src):
            interp = np.asarray(b["source"]) == 0
    row = {int(f): i for i, f in enumerate(src)}
    cap = cv2.VideoCapture(str(video))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = min(1.0, max_width / max(w, 1))
    size = (int(round(w * s)) // 2 * 2, int(round(h * s)) // 2 * 2)
    fps = float(z["src_fps"]) / int(z["step"])
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    f, n = 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i = row.get(f)
        f += 1
        if i is None:
            continue
        frame = cv2.resize(frame, size) if s != 1.0 else frame
        p = img[i] * s
        th = max(1, int(round(2 * size[0] / 960)))
        for a, b in POSE_CONNECTIONS:
            cv2.line(frame, tuple(int(v) for v in p[a]), tuple(int(v) for v in p[b]), (255, 200, 0), th, cv2.LINE_AA)
        for side, idx in enumerate((LEFT_FOOT, RIGHT_FOOT)):
            col = (0, 200, 0) if contact[i, side] else (0, 0, 230)
            for k in idx:
                cv2.circle(frame, tuple(int(v) for v in p[k]), th + 3, col, -1, cv2.LINE_AA)
        text = f"{int(src[i])}" + ("  AIR" if air[i] else "") + ("  box interp" if interp is not None and interp[i] else "")
        cv2.putText(frame, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        out.write(frame)
        n += 1
    cap.release()
    out.release()
    return dict(preview=dst.name, preview_frames=n, gemx_frames=int(len(src)))
