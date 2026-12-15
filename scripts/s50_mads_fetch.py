"""
[50단계] MADS(가라테·태극권) 정답 변환, 주 카메라 고르기, 추정기 입력 영상, MediaPipe 추출 (docs/mocap/mocap_mads.md)

MADS 멀티뷰 데이터(받아서 푼 multi_view_data 폴더)를 우리 평가 형식으로 바꾼다. 영상과 zip은 저장소 밖에 둔다.

1. 정답: <동작>_<시퀀스>_GT.mat 의 GTpose2 (프레임마다 15×3, mm, 세계 좌표 y 위, 영상 프레임과 1:1).
   관절 순서는 MADS의 bodypose2pose.m (HumanEva 원통 몸 모델의 끝점):
     0 몸통 위(목) 1 몸통 아래(골반) 2 왼엉덩이 3 왼무릎 4 왼발목 5 오른엉덩이 6 오른무릎 7 오른발목
     8 왼어깨 9 왼팔꿈치 10 왼손목 11 오른어깨 12 오른팔꿈치 13 오른손목 14 머리 끝
   s17이 쓰는 COCO 17관절 순서(코·눈·귀·어깨·팔꿈치·손목·엉덩이·무릎·발목)로 옮긴다. 얼굴 5점은 대응이 없어서 NaN.
   단위는 s17과 같은 cm. NaN이 있는 프레임은 valid=False (README: 평가하지 말 것).
   카메라: Calib_CamN.mat (Bouguet 툴박스 형식) KK, kc(k1 k2 p1 p2 k3), om_ext(회전 벡터), T_ext(mm).
   X_cam = R·X + T. 화면 크기 512×384 (원본 1024×768을 반으로 줄인 영상).
   → data/mads_gt/<동작>_<시퀀스>.npz, subset.txt, COPYRIGHT.txt (MADS 저작권 표시, 재배포 조건)
2. 주 카메라: 동작(가라테/태극권)마다, 정답의 골반 좌우 방향으로 정한 몸 정면과 카메라 방향 사이의 수평 각도
   (s40_view_eval.azimuth 와 같은 정의)의 시퀀스별 중앙값을 6시퀀스 평균해 가장 작은 카메라.
   확인용으로 정답을 화면에 투영했을 때 왼쪽 엉덩이가 오른쪽 엉덩이보다 화면 오른쪽에 있는 프레임 비율도 적는다.
   → data/mads_gt/main_camera.json
3. 추정기 입력 영상 (--videos30 폴더, 저장소 밖): MADS 영상은 15fps로 찍었는데(배포 페이지, mk_multiview_data.m의 FrameRate 15)
   avi 머리 정보에는 30fps로 적혀 있다. gvhmr_batch.py, gemx_batch.py는 영상을 30fps로 다시 쓰므로 그대로 넣으면 동작이 2배 빨라진다.
   그래서 ffmpeg로 15fps로 읽어 각 프레임을 두 번씩 쓴 30fps mp4를 만든다(실제 시간 속도 유지). 추정 결과에서는 짝수 프레임만 쓴다.
4. MediaPipe (--extract): s16_gt_fetch_aist.extract 를 그대로 step 1로 부르고, fps와 src_fps만 15로 고쳐 저장한다.
   → data/mads_keypoints/C<카메라>/<동작>_<시퀀스>.npz (s16과 같은 키)

사용 (MediaPipe가 있는 환경에서):
  python s50_mads_fetch.py --src <...>/multi_view_data --videos30 <저장소 밖 폴더> --ffmpeg <ffmpeg.exe> --extract
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from common import DATA_DIR

ACTS = {"Kata": ["F2", "F3", "F4", "N2", "N3", "P3"], "Taichi": ["S1", "S2", "S3", "S4", "S5", "S6"]}
CAMS = [0, 1, 2]
FPS = 15.0
SIZE = (512, 384)
MADS15 = ["neck", "pelvis", "l_hip", "l_knee", "l_ankle", "r_hip", "r_knee", "r_ankle",
          "l_shoulder", "l_elbow", "l_wrist", "r_shoulder", "r_elbow", "r_wrist", "head_top"]
# COCO 17관절 → MADS 번호 (None = 대응 없음, 비교에서 뺌)
COCO_FROM_MADS = [None, None, None, None, None, 8, 11, 9, 12, 10, 13, 2, 5, 3, 6, 4, 7]


def rodrigues(rvec):
    th = np.linalg.norm(rvec)
    if th < 1e-12:
        return np.eye(3)
    k = rvec / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def load_gt(src, act, seq):
    import scipy.io as sio
    g = sio.loadmat(src / act / f"{act}_{seq}_GT.mat")["GTpose2"][0]
    kp15 = np.stack([np.asarray(x, np.float64).reshape(15, 3) for x in g]) / 10.0      # mm → cm
    coco = np.full((len(kp15), 17, 3), np.nan)
    for c, m in enumerate(COCO_FROM_MADS):
        if m is not None:
            coco[:, c] = kp15[:, m]
    return kp15, coco, np.isfinite(kp15).all((1, 2))


def load_cams(src, act):
    import scipy.io as sio
    K, dist, R, t = [], [], [], []
    for c in CAMS:
        m = sio.loadmat(src / act / f"Calib_Cam{c}.mat")
        K.append(m["KK"])
        dist.append(m["kc"].ravel())
        R.append(rodrigues(m["om_ext"].ravel()))
        t.append(m["T_ext"].ravel() / 10.0)                                                   # mm → cm
    return np.stack(K), np.stack(dist), np.stack(R), np.stack(t)


def azimuth(coco_cm, R, t):
    """프레임별 |몸 정면 − 카메라 방향| 수평 각도 [도] (s40_view_eval.azimuth 와 같은 계산)"""
    g = coco_cm / 100.0
    fwd = np.cross(g[:, 11] - g[:, 12], [0.0, 1.0, 0.0])
    fwd[:, 1] = 0
    pel = (g[:, 11] + g[:, 12]) / 2
    C = -R.T @ t / 100.0
    v = C[None] - pel
    v[:, 1] = 0
    cosang = (fwd * v).sum(1) / (np.linalg.norm(fwd, axis=1) * np.linalg.norm(v, axis=1) + 1e-12)
    return np.degrees(np.arccos(np.clip(cosang, -1, 1)))


def left_on_right(coco_cm, K, R, t):
    """정답 투영에서 왼엉덩이가 오른엉덩이보다 화면 오른쪽인 프레임 비율 (사람이 카메라를 보고 있으면 1에 가까움)"""
    Xc = coco_cm[:, [11, 12]] @ R.T + t
    u = K[0, 0] * Xc[..., 0] / Xc[..., 2] + K[0, 2]
    ok = np.isfinite(u).all(1)
    return float((u[ok, 0] > u[ok, 1]).mean())


def make_videos30(src, out, ffmpeg, seqs):
    out.mkdir(parents=True, exist_ok=True)
    for act, seq in seqs:
        for c in CAMS:
            dst = out / f"C{c}" / f"{act}_{seq}_C{c}.mp4"
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-r", str(int(FPS)), "-i", str(src / act / f"{act}_{seq}_C{c}.avi"),
                            "-vf", "fps=30", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", str(dst)], check=True)
            print(f"[30fps] {dst.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="MADS의 multi_view_data 폴더 (Kata/, Taichi/ 가 있는 곳)")
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--videos30", default=None, help="추정기 입력용 30fps(프레임 두 번씩) mp4를 둘 폴더 (저장소 밖)")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--extract", action="store_true", help="MediaPipe 추출도 (mediapipe, cv2 필요)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    src, data = Path(a.src), Path(a.data_dir)
    gt_dir = data / "mads_gt"
    gt_dir.mkdir(parents=True, exist_ok=True)
    seqs = [(act, s) for act, ss in ACTS.items() for s in ss]

    # 1. 정답
    cams = {act: load_cams(src, act) for act in ACTS}
    info = {}
    for act, seq in seqs:
        kp15, coco, valid = load_gt(src, act, seq)
        K, dist, R, t = cams[act]
        name = f"{act}_{seq}"
        np.savez_compressed(gt_dir / f"{name}.npz", kp15=kp15.astype(np.float32), kp3d=coco.astype(np.float32), valid=valid,
                            joint_names15=np.asarray(MADS15), K=K, dist=dist, R=R, t=t, size=np.asarray(SIZE), fps=FPS,
                            act=act, seq=seq)
        info[name] = dict(frames=len(kp15), invalid=int((~valid).sum()))
        print(f"[정답] {name}: {len(kp15)}프레임, NaN 프레임 {(~valid).sum()}", flush=True)
    (gt_dir / "subset.txt").write_text("\n".join(f"{a_}_{s}" for a_, s in seqs) + "\n")

    # 2. 주 카메라
    choice = {}
    for act in ACTS:
        K, _, R, t = cams[act]
        per = {}
        for c in CAMS:
            med, lr = [], []
            for seq in ACTS[act]:
                _, coco, valid = load_gt(src, act, seq)
                med.append(float(np.median(azimuth(coco[valid], R[c], t[c]))))
                lr.append(left_on_right(coco[valid], K[c], R[c], t[c]))
            per[f"C{c}"] = dict(azimuth_median_per_seq=med, azimuth_mean=float(np.mean(med)), left_hip_on_image_right=float(np.mean(lr)),
                                camera_center_cm=(-R[c].T @ t[c]).tolist())
        best = min(per, key=lambda k: per[k]["azimuth_mean"])
        choice[act] = dict(main=best, cameras=per)
        print(f"[주 카메라] {act}: {best} " + ", ".join(f"{k} {v['azimuth_mean']:.0f}도 (왼엉덩이 오른쪽 {v['left_hip_on_image_right']:.2f})"
                                                     for k, v in per.items()), flush=True)
    json.dump(dict(rule="몸 정면과 카메라 방향의 수평 각도(시퀀스별 중앙값)의 6시퀀스 평균이 가장 작은 카메라", choice=choice, gt=info),
              open(gt_dir / "main_camera.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    # 3. 추정기 입력 영상
    if a.videos30:
        make_videos30(src, Path(a.videos30), a.ffmpeg, seqs)

    # 4. MediaPipe
    if a.extract:
        import s16_gt_fetch_aist as s16
        for c in CAMS:
            kp_dir = data / "mads_keypoints" / f"C{c}"
            kp_dir.mkdir(parents=True, exist_ok=True)
            for act, seq in seqs:
                out = kp_dir / f"{act}_{seq}.npz"
                if out.exists() and not a.overwrite:
                    continue
                t0 = time.time()
                st = s16.extract(src / act / f"{act}_{seq}_C{c}.avi", 1)
                st["header_fps"] = st["fps"]
                st["fps"], st["src_fps"] = FPS, FPS                                            # 머리 정보(30)가 아니라 실제 촬영 속도
                st["seconds"] = time.time() - t0
                np.savez_compressed(out, **st)
                det = len(np.unique(st["data"][:, 0])) / max(st["total_frames"], 1)
                print(f"[MediaPipe] C{c} {act}_{seq}: {st['total_frames']}프레임, 검출 {det * 100:.0f}%, {st['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
