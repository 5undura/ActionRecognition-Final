"""
[14단계] 데이터셋 영상별 표와 Kimodo 예시 그림 (보고서 2장)

1. results/dataset_videos.md   sources.csv와 키포인트(npz)에서 영상별 길이, fps, 윈도우 수, 발차기 윈도우 수, 왼발 비율을 계산
2. results/figures/kimodo_examples.png   k2_kimodo_to_mediapipe.py가 만든 확인 그림 4장을 세로로 이어 붙임
   (노이즈를 넣지 않은 변환 data/synth_keypoints_clean/preview/ 의 그림을 쓴다. 동작 모양을 보려는 그림이라서)

발차기 윈도우와 왼발 비율의 계산은 s6_cv.kick_score, s9_figures.leg와 같다.
사용: python s14_dataset_table.py            (표만)
      python s14_dataset_table.py --examples  (그림도. 먼저 k2_kimodo_to_mediapipe.py --dst ../data/synth_keypoints_clean --yaw 0 30 -30 실행)
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from common import DATA_DIR, RESULTS_DIR, load_keypoints, video_to_windows

ROOT = Path(__file__).resolve().parent.parent
SHORT = {"front_kick": "front", "roundhouse_kick": "roundhouse", "tornado_kick": "tornado"}
FOLDER = {"train": "raw_keypoints", "test": "test_keypoints"}
NAME = {"train": "학습·검증", "test": "test"}
EXAMPLES = ["front_kick_p0_s01", "roundhouse_kick_p0_s00", "roundhouse_kick_p1_s02", "tornado_kick_p0_s00"]


def video_row(r):
    name = f"{r['video_id']}_{float(r['start_s']):g}-{float(r['end_s'])}"
    path = DATA_DIR / FOLDER[r["split"]] / r["class"] / f"{name}.npz"
    X, _ = video_to_windows(path)
    frames, _ = load_keypoints(path)
    fps = float(np.load(path, allow_pickle=True)["fps"])
    W = X.reshape(len(X), X.shape[1], 33, 3)
    hip = W[:, :, [23, 24], 1].mean(2)
    left = (W[:, :, 27, 1] - hip).max(1) > (W[:, :, 28, 1] - hip).max(1)
    kick = (W[:, :, [27, 28], 1] - hip[:, :, None]).max(axis=(1, 2)) > -0.4   # s6_cv.kick_score와 같은 계산
    ratio = f"{left[kick].mean():.2f}" if kick.any() else "-"
    sec = round((frames[-1] - frames[0] + 1) / fps)   # 사람이 처음 검출된 프레임부터 마지막 검출 프레임까지
    return (f"| {NAME[r['split']]} | {SHORT[r['class']]} | {r['video_id']} | {r['channel'][:24]} | {sec} | {fps:.0f} | "
            f"{len(X)} | {int(kick.sum())} | {ratio} | {r['note'][:40]} |")


def table():
    rows = list(csv.DictReader(open(ROOT / "sources.csv", encoding="utf-8")))
    used = [r for r in rows if r["use"] == "yes" and r["split"] in FOLDER]
    used.sort(key=lambda r: (r["split"] != "train", r["class"], r["video_id"]))
    md = ["# 데이터셋 영상별 표 (s14_dataset_table.py로 생성)", "",
          "발차기 윈도우 = 발목이 엉덩이 아래 0.4m보다 위로 올라간 30프레임 윈도우. 왼발 비율 = 발차기 윈도우 중 왼발이 더 높이 올라간 비율.", "",
          "| 용도 | 클래스 | 영상 id | 채널 | 길이(초) | fps | 윈도우 | 발차기 윈도우 | 왼발 비율 | 메모 |", "|---|---|---|---|---|---|---|---|---|---|"]
    md += [video_row(r) for r in used]
    md += ["", "## 제외한 영상", "| 클래스 | 영상 id | 채널 | 이유 |", "|---|---|---|---|"]
    md += [f"| {r['class']} | {r['video_id']} | {r['channel']} | {r['exclude_reason']} |" for r in rows if r["use"] == "no"]
    return "\n".join(md) + "\n"


def examples(out):
    from PIL import Image
    imgs = [Image.open(DATA_DIR / "synth_keypoints_clean" / "preview" / f"{n}.png").convert("RGB") for n in EXAMPLES]
    sheet = Image.new("RGB", (max(im.width for im in imgs), sum(im.height for im in imgs)), "white")
    y = 0
    for im in imgs:
        sheet.paste(im, (0, y))
        y += im.height
    sheet.save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", action="store_true", help="kimodo_examples.png도 만든다")
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    a = ap.parse_args()
    out = Path(a.results_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "dataset_videos.md").write_text(table(), encoding="utf-8")
    print(f"→ {out / 'dataset_videos.md'}")
    if a.examples:
        examples(out / "figures" / "kimodo_examples.png")
        print(f"→ {out / 'figures' / 'kimodo_examples.png'}")


if __name__ == "__main__":
    main()
