"""
[16단계] 정답 3D 좌표가 있는 영상(AIST++)을 받아서 MediaPipe 관절 좌표를 뽑는다 (실험 C: 캡처 정확도)

왜: 내 유튜브 영상에는 정답이 없어서, 후처리가 '보기 좋아진 것'인지 '정확해진 것'인지 가릴 수 없었다.
    AIST++는 춤 영상을 9대 고정 카메라로 찍고 3D 관절 좌표(COCO 17관절)를 공개한 데이터라, 같은 영상에
    MediaPipe를 돌려 정답과 직접 비교할 수 있다. 브레이크댄스에 빠른 회전·점프가 많아 돌개차기와 비슷하다.

하는 일
  1. 주석(keypoints3d.zip 876MB, cameras.zip, ignore_list.txt)을 data/gt_aist/ 에 받는다        (저장소에 안 올림)
  2. 시퀀스 30개를 정해진 규칙으로 고른다 (제외 목록을 빼고 이름순으로 같은 간격)                 → data/aist_gt/subset.txt
  3. 고른 시퀀스의 정답과 카메라 파라미터만 작은 npz로 저장                                      → data/aist_gt/<시퀀스>.npz
  4. 정면 카메라(c01) 영상을 AIST Dance DB에서 받는다                                            → data/gt_aist/videos/ (안 올림)
  5. s1과 같은 설정으로 MediaPipe 추출. --step 2 면 한 프레임씩 건너뜀 (60fps → 30fps)            → data/aist_keypoints/fps30/<시퀀스>.npz

단위와 좌표 (받아서 확인함)
  정답: cm, y가 위쪽. 바닥이 y=0이 아니다 (서 있을 때 발목이 y=70 근처). 길이 단위는 사람 크기로 맞춘 근사값.
  카메라: X_cam = R · X_world + t  (rotation은 로드리게스 벡터, translation은 cm). 영상 좌표는 OpenCV 방식.

라이선스: 주석은 Google LLC, CC BY 4.0. 영상은 AIST Dance Video Database (연구용 무료, 재배포 금지, 사용 전 신청서 작성).
  https://google.github.io/aistplusplus_dataset/   https://aistdancedb.ongaaccel.jp/terms_of_use/

사용: python s16_gt_fetch_aist.py                 # 받기 + 30fps 추출
      python s16_gt_fetch_aist.py --step 1        # 60fps 그대로 한 번 더 (data/aist_keypoints/fps60/)
      python s16_gt_fetch_aist.py --n-scale 0.34  # 10시퀀스로 줄일 때
      python s16_gt_fetch_aist.py --subset-file ../data/aist_gt_new/subset.txt --gt-name aist_gt_new \
             --kp-name aist_keypoints_new --video-dir ../data/gt_aist/videos_new   # 미리 정한 목록 (docs/mocap/mocap_flight_confirm.md)
"""
import argparse
import json
import pickle
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from common import DATA_DIR

RELEASE = "https://github.com/google/aistplusplus_dataset/releases/download/v1.0/"
VIDEO_URL = "https://aistdancedb.ongaaccel.jp/v1.0.0/video/10M/"
CAMERA = "c01"
# (장르, 기본 sBM 개수, 자유 sFM 개수). 브레이크를 많이, 나머지 장르는 1~2개
PLAN = [("gBR", 14, 2), ("gHO", 2, 0), ("gJB", 2, 0), ("gJS", 1, 0), ("gKR", 2, 0), ("gLH", 2, 0),
        ("gLO", 1, 0), ("gMH", 2, 0), ("gPO", 1, 0), ("gWA", 1, 0)]


class NumpyOnly(pickle.Unpickler):
    """받은 pkl에서 numpy 배열만 읽는다 (pickle은 임의 코드를 실행할 수 있어서 다른 클래스는 막음)"""
    OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"),
          ("numpy._core.multiarray", "_reconstruct")}

    def find_class(self, module, name):
        if (module, name) in self.OK:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"허용하지 않는 클래스: {module}.{name}")


def download(url, path):
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(path)
    print(f"[받음] {path.name} ({path.stat().st_size / 1e6:.1f}MB)")


def fetch_annotations(raw_dir):
    for name in ("cameras.zip", "keypoints3d.zip", "ignore_list.txt"):
        download(RELEASE + name, raw_dir / name)
    for name in ("cameras", "keypoints3d"):
        if not (raw_dir / name).exists():
            with zipfile.ZipFile(raw_dir / f"{name}.zip") as z:
                z.extractall(raw_dir, [m for m in z.namelist() if not m.startswith("__MACOSX")])


def pick_evenly(names, n):
    """이름순 목록에서 같은 간격으로 n개"""
    if n <= 0 or not names:
        return []
    idx = np.round(np.linspace(0, len(names) - 1, min(n, len(names)))).astype(int)
    return [names[i] for i in sorted(set(idx))]


def choose_subset(raw_dir, n_scale=1.0):
    ignore = set((raw_dir / "ignore_list.txt").read_text().split())
    names = sorted(p.stem for p in (raw_dir / "keypoints3d").glob("*.pkl") if p.stem not in ignore)
    out = []
    for genre, n_basic, n_free in PLAN:
        for situation, n in (("sBM", n_basic), ("sFM", n_free)):
            pool = [x for x in names if x.startswith(f"{genre}_{situation}_")]
            out += pick_evenly(pool, int(round(n * n_scale)) if n_scale < 1 else n)
    return out


def rodrigues(rvec):
    """회전 벡터(축 × 각도) → 3×3 회전 행렬"""
    th = np.linalg.norm(rvec)
    if th < 1e-12:
        return np.eye(3)
    k = rvec / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def save_gt(raw_dir, gt_dir, seq):
    """정답(cm, 세계 좌표)과 c01 카메라 파라미터를 한 파일로"""
    out = gt_dir / f"{seq}.npz"
    if out.exists():
        return
    with open(raw_dir / "keypoints3d" / f"{seq}.pkl", "rb") as f:
        d = NumpyOnly(f).load()
    mapping = dict(line.split() for line in (raw_dir / "cameras" / "mapping.txt").read_text().splitlines() if line.strip())
    cams = json.loads((raw_dir / "cameras" / f"{mapping[seq]}.json").read_text())
    cam = next(c for c in cams if c["name"] == CAMERA)
    np.savez_compressed(out, kp3d=d["keypoints3d_optim"].astype(np.float32),      # 시간 방향으로 다듬은 버전 (평가에 씀)
                        kp3d_frame=d["keypoints3d"].astype(np.float32),           # 프레임마다 따로 삼각측량한 버전 (정답 잡음 확인용)
                        K=np.asarray(cam["matrix"]), dist=np.asarray(cam["distortions"]),
                        R=rodrigues(np.asarray(cam["rotation"])), t=np.asarray(cam["translation"]),
                        size=np.asarray(cam["size"]), fps=60.0, setting=mapping[seq], camera=CAMERA)


def extract(video_path, step):
    """s1_extract_keypoints.extract 와 같은 방식. step 프레임마다 하나씩만 MediaPipe에 넣는다.
    rows의 frame은 '건너뛴 뒤의 순번'이고, 원래 영상의 프레임 번호는 src_frames 에 따로 남긴다."""
    import cv2
    import mediapipe as mp
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                                  enable_segmentation=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    rows, image, src_frames, i = [], [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            k = len(src_frames)
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            h, w = frame.shape[:2]
            if res.pose_world_landmarks:
                for j, lm in enumerate(res.pose_world_landmarks.landmark):
                    rows.append([k, j, lm.x, -lm.y, lm.z, lm.visibility])      # y 뒤집기 (s1과 동일)
                image.append([[l.x * w, l.y * h, l.z * w, l.visibility] for l in res.pose_landmarks.landmark])
            else:
                image.append(np.full((33, 4), np.nan).tolist())
            src_frames.append(i)
        i += 1
    cap.release()
    pose.close()
    return dict(data=np.asarray(rows, np.float64).reshape(-1, 6), image=np.asarray(image, np.float32).reshape(-1, 33, 4),
                fps=fps / step, total_frames=len(src_frames), src_frames=np.asarray(src_frames), src_fps=fps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--step", type=int, default=2, help="몇 프레임마다 하나씩 쓸지 (2 = 60fps 영상을 30fps로)")
    ap.add_argument("--n-scale", type=float, default=1.0, help="시퀀스 수를 이 비율로 줄임 (멈춤 규칙용, 0.34면 약 10개)")
    ap.add_argument("--skip-extract", action="store_true", help="받기와 정답 정리만")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--subset-file", default=None, help="고르는 규칙 대신 이 목록 파일의 시퀀스를 씀 (docs/mocap/mocap_flight_confirm.md)")
    ap.add_argument("--gt-name", default="aist_gt", help="정답 부분집합 폴더 이름 (data/ 아래)")
    ap.add_argument("--kp-name", default="aist_keypoints", help="MediaPipe 키포인트 폴더 이름 (data/ 아래)")
    ap.add_argument("--video-dir", default=None, help="영상을 받을 폴더 (기본 data/gt_aist/videos)")
    a = ap.parse_args()
    data = Path(a.data_dir)
    raw_dir, gt_dir = data / "gt_aist", data / a.gt_name
    kp_dir = data / a.kp_name / f"fps{round(60 / a.step)}"
    video_dir = Path(a.video_dir) if a.video_dir else raw_dir / "videos"
    gt_dir.mkdir(parents=True, exist_ok=True)
    kp_dir.mkdir(parents=True, exist_ok=True)

    fetch_annotations(raw_dir)
    if a.subset_file:                                                  # 미리 정해 커밋한 목록을 그대로 씀
        subset = Path(a.subset_file).read_text().split()
        if Path(a.subset_file).resolve() != (gt_dir / "subset.txt").resolve():
            (gt_dir / "subset.txt").write_text("\n".join(subset) + "\n")
    else:
        subset = choose_subset(raw_dir, a.n_scale)
        (gt_dir / "subset.txt").write_text("\n".join(subset) + "\n")
    print(f"시퀀스 {len(subset)}개 → {gt_dir / 'subset.txt'}")
    for seq in subset:
        save_gt(raw_dir, gt_dir, seq)
    if a.skip_extract:
        return

    for seq in subset:
        out = kp_dir / f"{seq}.npz"
        if out.exists() and not a.overwrite:
            print(f"[skip] {seq} (이미 있음)")
            continue
        video = video_dir / (seq.replace("cAll", CAMERA) + ".mp4")
        download(VIDEO_URL + video.name, video)
        t0 = time.time()
        st = extract(video, a.step)
        np.savez_compressed(out, **st)
        det = len(np.unique(st["data"][:, 0])) / max(st["total_frames"], 1)
        print(f"[ok]   {seq}: {st['total_frames']} frames ({st['fps']:.2f}fps), 검출 {det * 100:.0f}%, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
