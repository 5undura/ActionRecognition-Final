"""
[82단계] 발차기 영상에서 카메라가 얼마나 움직이는지 배경 광류로 재고, 많이 움직이는 영상을 고른다 (계획: docs/mocap/mocap_camera.md 세트 C)

영상마다 5프레임마다 다음 프레임과의 Farneback 광류를 가로 320px로 줄인 흑백 화면에서 구한다. 사람 상자(data/gemx_boxes/sel,
s60이 고른 트랙, 1.3배로 키움) 밖 화소의 광류 크기 중앙값을 화면 너비 대비 %/초로 바꾸고, 영상마다 그 중앙값을 점수로 한다.
상자 파일이 없는 영상은 후보에서 빼고 적는다.
입력: s0_download_sources.py와 같은 이름·폴더 구조로 자른 영상 (<videos>/<split 폴더>/<class>/<id>_<start>-<end>.mp4, 30fps 이하)
출력: results/capture/mocap_camera_flow.json (영상별 점수, 고른 영상)
사용: python s82_camera_flow.py --videos C:/3DMoCap/cam_work/kicks --top 5
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
BOX_DIR = REPO / "data" / "gemx_boxes" / "sel"
SPLIT = {"raw_videos": "train", "test_videos": "test", "test2_videos": "test2"}
SMALL_W, EVERY, ENLARGE = 320, 5, 1.3


def flow_score(video, boxes):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, i = [], 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if i % EVERY in (0, 1):
            frames.append((i, bgr))
        i += 1
    cap.release()
    scores = []
    for (i0, a), (i1, b) in zip(frames[:-1], frames[1:]):
        if i1 != i0 + 1 or i0 >= len(boxes):
            continue
        s = SMALL_W / a.shape[1]
        g0 = cv2.cvtColor(cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        g1 = cv2.cvtColor(cv2.resize(b, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        fl = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mask = np.ones(g0.shape, bool)
        x0, y0, x1, y1 = boxes[i0] * s
        cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 * ENLARGE, (y1 - y0) / 2 * ENLARGE
        mask[max(0, int(cy - hh)):int(cy + hh) + 1, max(0, int(cx - hw)):int(cx + hw) + 1] = False
        if mask.sum() < 0.1 * mask.size:
            continue
        mag = np.linalg.norm(fl[mask], axis=1)
        scores.append(float(np.median(mag)) / SMALL_W * 100 * fps)
    return float(np.median(scores)) if scores else None, len(scores), float(fps), i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args()
    rows, skipped = [], {}
    for v in sorted(Path(a.videos).rglob("*.mp4")):
        rel = v.relative_to(a.videos)
        split, cls = SPLIT.get(rel.parts[0], rel.parts[0]), rel.parts[1]
        box = BOX_DIR / split / cls / f"{v.stem}.npz"
        if not box.exists():
            skipped[str(rel)] = "사람 상자 파일 없음"
            continue
        b = np.load(box, allow_pickle=True)["boxes_xyxy"].astype(np.float64)
        score, n, fps, frames = flow_score(v, b)
        rows.append(dict(video=v.stem, split=split, cls=cls, flow_pct_width_per_s=score, pairs=n, fps=fps, frames=frames))
        print(f"{split}/{cls}/{v.stem}: 배경 광류 {score if score is None else round(score, 2)} %/s ({n}쌍)", flush=True)
    ranked = sorted([r for r in rows if r["flow_pct_width_per_s"] is not None], key=lambda r: -r["flow_pct_width_per_s"])
    out = dict(method=f"Farneback, 가로 {SMALL_W}px 흑백, {EVERY}프레임마다 다음 프레임과, 사람 상자 {ENLARGE}배 밖 화소의 광류 크기 중앙값 → 화면 너비 %/초, 영상마다 중앙값",
               videos=rows, skipped=skipped, picked=[r["video"] for r in ranked[:a.top]])
    json.dump(out, open(REPO / "results" / "capture" / "mocap_camera_flow.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("고른 영상:", out["picked"])


if __name__ == "__main__":
    main()
