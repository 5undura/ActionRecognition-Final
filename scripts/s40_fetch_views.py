"""
[40단계] AIST++ 기존 30시퀀스를 카메라 c02~c09로 받고 MediaPipe 키포인트를 뽑는다 (docs/mocap/mocap_views.md)

s16_gt_fetch_aist.py를 고치지 않고 함수(download, extract, VIDEO_URL)만 불러 쓴다.
  영상: data/gt_aist/videos_views/c0X/<시퀀스 c0X>.mp4 (저장소에 안 올림)
  키포인트: data/aist_keypoints_views/c0X/fps30/<시퀀스 cAll>.npz (s16과 같은 형식, 원본 짝수 프레임)
  c01은 data/aist_keypoints/fps30(실험 C), c02는 data/aist_keypoints_c02/fps30(실험 D, 같은 extract)을 복사한다.
사용:
  python s40_fetch_views.py --download            # 영상만 받기 (SSL 때문에 truststore가 있는 파이썬으로)
  python s40_fetch_views.py --extract --workers 6 # MediaPipe (저장소 가상환경으로)
"""
import argparse
import shutil
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import s16_gt_fetch_aist as s16
from common import DATA_DIR

CAMS = [f"c0{i}" for i in range(1, 10)]
STEP = 2


def video_dir(data, cam):
    return data / "gt_aist" / "videos_views" / cam


def kp_dir(data, cam):
    return data / "aist_keypoints_views" / cam / "fps30"


def subset(data):
    return (data / "aist_gt" / "subset.txt").read_text().split()


def download_all(data, cams):
    try:
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass
    for cam in cams:
        for seq in subset(data):
            v = video_dir(data, cam) / (seq.replace("cAll", cam) + ".mp4")
            try:
                s16.download(s16.VIDEO_URL + v.name, v)
            except Exception as e:                                        # noqa: BLE001
                print(f"[실패] {v.name}: {e}")


def extract_one(args):
    data, cam, seq = args
    out = kp_dir(data, cam) / f"{seq}.npz"
    if out.exists():
        return cam, seq, "skip", 0.0
    v = video_dir(data, cam) / (seq.replace("cAll", cam) + ".mp4")
    if not v.exists():
        return cam, seq, "영상 없음", 0.0
    t0 = time.time()
    st = s16.extract(v, STEP)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **st)
    det = len(np.unique(st["data"][:, 0])) / max(st["total_frames"], 1)
    return cam, seq, f"{st['total_frames']} frames, 검출 {det * 100:.0f}%", time.time() - t0


def copy_existing(data):
    for cam, src in (("c01", data / "aist_keypoints" / "fps30"), ("c02", data / "aist_keypoints_c02" / "fps30")):
        dst = kp_dir(data, cam)
        dst.mkdir(parents=True, exist_ok=True)
        for seq in subset(data):
            if not (dst / f"{seq}.npz").exists() and (src / f"{seq}.npz").exists():
                shutil.copy2(src / f"{seq}.npz", dst / f"{seq}.npz")
        print(f"{cam}: {len(list(dst.glob('*.npz')))}개 (복사)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--cams", nargs="*", default=CAMS[1:], help="받을 카메라 (기본 c02~c09)")
    a = ap.parse_args()
    data = Path(a.data_dir)
    if a.download:
        download_all(data, a.cams)
    if a.extract:
        copy_existing(data)
        jobs = [(data, cam, seq) for cam in a.cams if cam not in ("c01", "c02") for seq in subset(data)]
        t0 = time.time()
        with Pool(a.workers) as pool:
            for cam, seq, msg, sec in pool.imap_unordered(extract_one, jobs):
                print(f"[{cam}] {seq}: {msg} ({sec:.0f}s)", flush=True)
        print(f"MediaPipe 끝: {len(jobs)}개, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
