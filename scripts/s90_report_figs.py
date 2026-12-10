"""
최종 보고서(PDF 슬라이드)에만 쓰는 그림 두 개. 저장소의 키포인트와 s7_final.py 타임라인만 쓴다 (영상 필요 없음).

  results/figures/label_examples.png  클래스마다 학습 영상 하나에서 발이 가장 높이 올라간 순간 앞뒤 뼈대 (화면 좌표)
  results/figures/demo_captures.png   데모 화면 캡처: s8_demo_overlay.py --skeleton 과 같은 그림 (맞힌 장면 2, 틀린 장면 1)

사용: python s90_report_figs.py
"""
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import json

from s8_demo_overlay import BONES, draw, skeleton_frames

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "results" / "figures"
LEFT = {11, 13, 15, 23, 25, 27, 29, 31}
EXAMPLES = [("front_kick", "D01r29wCzwI_265-355.0", "앞차기"),
            ("roundhouse_kick", "YANw1yTjDeY_222-312.0", "돌려차기"),
            ("tornado_kick", "RlxAAeqyAmA_38-52.0", "돌개차기")]


def kick_peak(img):
    """엉덩이보다 발목이 가장 높이 올라간 프레임 (화면 y는 아래가 +)"""
    hip = img[:, [23, 24], 1].mean(1)
    lift = hip - img[:, [27, 28], 1].min(1)
    lift[np.isnan(lift)] = -1e9
    return int(np.argmax(lift))


def label_examples():
    fm = matplotlib.font_manager
    for f in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:   # 리눅스에서 한글 글꼴
        if Path(f).exists():
            fm.fontManager.addfont(f)
    have = {x.name for x in fm.fontManager.ttflist}
    plt.rcParams["font.family"] = [f for f in ["Malgun Gothic", "AppleGothic", "Noto Sans CJK JP"] if f in have] + ["DejaVu Sans"]
    offs = [-18, -9, 0, 9, 18]
    fig, axes = plt.subplots(len(EXAMPLES), len(offs), figsize=(10, 6.2))
    for r, (cls, name, kor) in enumerate(EXAMPLES):
        img = np.load(ROOT / "data" / "raw_keypoints" / cls / f"{name}.npz")["image"]
        t0 = kick_peak(img)
        seg = img[max(0, t0 - 18):t0 + 19, :, :2]
        lo, hi = np.nanmin(seg.reshape(-1, 2), 0), np.nanmax(seg.reshape(-1, 2), 0)
        for c, o in enumerate(offs):
            ax = axes[r, c]
            t = int(np.clip(t0 + o, 0, len(img) - 1))
            p = img[t]
            for a, b in BONES:
                if p[a, 3] > 0.3 and p[b, 3] > 0.3:
                    col = "#2a78d6" if a in LEFT and b in LEFT else ("#e8743b" if a not in LEFT and b not in LEFT and a >= 11 and b >= 11 else "#555555")
                    ax.plot(p[[a, b], 0], p[[a, b], 1], color=col, lw=2.2)
            ax.set_xlim(lo[0] - 20, hi[0] + 20)
            ax.set_ylim(hi[1] + 20, lo[1] - 20)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(f"{o / 30:+.1f}초" if o else "발이 가장 높음", fontsize=9, color="#444444")
        axes[r, 0].text(-0.15, 0.5, kor, transform=axes[r, 0].transAxes, fontsize=12, ha="right", va="center")
    fig.tight_layout()
    fig.savefig(FIG / "label_examples.png", dpi=200)
    plt.close(fig)


def demo_captures():
    tl_dir = ROOT / "results" / "final" / "final_cnn_raw_kimodo" / "timeline"
    picks = [("AL09XBAL4i8_143.2-196.5", 0), ("RHvPB8NLPsg_8-17.0", 2), ("f8G9l5L7T24_8-14.0", 2)]   # 맞힘, 맞힘, 틀림
    tiles = []
    for name, cls in picks:
        tl = json.load(open(tl_dir / f"{name}.json"))
        kicks = [e for e in tl["frames"] if e["kick"]]
        best = max(kicks, key=lambda e: e["probs"][cls])
        f = best["frame"]
        kp = ROOT / "data" / "test_keypoints" / tl["actual"] / f"{name}.npz"
        img = next(skeleton_frames(kp, f, f + 1))
        draw(img, best, tl["names"], tl["verdict"], tl["actual"])
        tiles.append(img)
    row = np.concatenate([cv2.resize(t, (640, 360)) for t in tiles], 1)
    cv2.imwrite(str(FIG / "demo_captures.png"), row)


if __name__ == "__main__":
    label_examples()
    demo_captures()
    print("->", FIG / "label_examples.png", FIG / "demo_captures.png")
