"""실험 T: GVHMR이 MediaPipe와 같은 사람을 잡았는지 영상마다 확인한다.

화면 좌표(`image`)에서 MediaPipe 엉덩이 중심과 GVHMR 엉덩이 중심 사이 거리가
몸길이(MediaPipe 어깨 중심~발목 중심 거리)의 0.5배를 넘는 프레임의 비율을 센다.
두 쪽 모두 관절이 있는 프레임만 센다.

사용: python scripts/s22_track_mismatch.py [--hmr-suffix _hmr] [--out results/track_select/mismatch.csv]
"""
import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ["raw_keypoints", "test_keypoints", "test2_keypoints"]


def mismatch(mp_img, hmr_img, thr=0.5):
    n = min(len(mp_img), len(hmr_img))
    a, b = mp_img[:n, :, :2].astype(float), hmr_img[:n, :, :2].astype(float)
    ok = (np.abs(a).sum((1, 2)) > 0) & (np.abs(b).sum((1, 2)) > 0)
    ok &= np.isfinite(a).all((1, 2)) & np.isfinite(b).all((1, 2))
    hip_a = (a[:, 23] + a[:, 24]) / 2
    hip_b = (b[:, 23] + b[:, 24]) / 2
    body = np.linalg.norm((a[:, 11] + a[:, 12]) / 2 - (a[:, 27] + a[:, 28]) / 2, axis=1)
    d = np.linalg.norm(hip_a - hip_b, axis=1)
    bad = d > thr * body
    return float(bad[ok].mean()) if ok.any() else float("nan"), int(ok.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hmr-suffix", default="_hmr", help="비교할 폴더 접미사 (_hmr 또는 _hmr_v1)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = []
    for sp in SPLITS:
        for f in sorted((ROOT / "data" / (sp + a.hmr_suffix)).glob("*/*.npz")):
            mp = ROOT / "data" / sp / f.parent.name / f.name
            if not mp.exists():
                continue
            r, n = mismatch(np.load(mp)["image"], np.load(f)["image"])
            rows.append({"split": sp, "class": f.parent.name, "video": f.stem, "mismatch": round(r, 4), "frames": n})
            print(f"{sp:16s} {f.parent.name:14s} {f.stem:28s} {r:6.1%}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
