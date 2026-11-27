"""
[11단계] test 영상의 프레임별 예측 타임라인 그림 (보고서 분석용)

s7_final.py가 저장한 타임라인(results/final/<tag>/timeline/*.json)에서 영상 몇 개를 골라,
프레임마다 세 발차기의 확률을 선으로 그리고 발차기 구간(발목이 엉덩이 아래 0.4m보다 위)을 회색 띠로 표시한다.
사용: python s11_timeline_fig.py --tag final_cnn_raw_kimodo --videos 0KcjUUnD7Fg_75-165.0 8fIblMEcMec_26-32.0 BBSV6f2JNEA_35-59.0 D3kQzD361uY_62-76.0
결과: results/figures/timeline.png
"""
import argparse
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import RESULTS_DIR  # noqa: E402

CLS = ["#257de0", "#f47230", "#00b894"]
SHORT = {"front_kick": "front", "roundhouse_kick": "roundhouse", "tornado_kick": "tornado"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--videos", nargs="+", required=True)
    a = ap.parse_args()
    fig, axes = plt.subplots(len(a.videos), 1, figsize=(10, 2.0 * len(a.videos)), sharex=False)
    for ax, v in zip(np.atleast_1d(axes), a.videos):
        tl = json.load(open(RESULTS_DIR / "final" / a.tag / "timeline" / f"{v}.json"))
        fr = np.array([e["frame"] for e in tl["frames"]]) / 30.0
        P = np.array([e["probs"] for e in tl["frames"]])
        kick = np.array([e["kick"] for e in tl["frames"]])
        for i in np.where(kick)[0]:
            ax.axvspan(fr[i] - 0.5 / 30, fr[i] + 0.5 / 30, color="#e7e7e7", lw=0)
        for c, n in enumerate(tl["names"]):
            ax.plot(fr, P[:, c], color=CLS[c], lw=1.8, label=SHORT[n])
        ok = tl["verdict"] == tl["actual"]
        ax.set_title(f"{v.split('_')[0]}  true: {SHORT[tl['actual']]}  →  verdict: {SHORT[tl['verdict']]}  "
                     f"({'correct' if ok else 'wrong'})", fontsize=9, loc="left", color="#191919")
        ax.set_ylim(0, 1)
        ax.set_ylabel("p", fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    np.atleast_1d(axes)[-1].set_xlabel("frame / 30   (grey = kick windows, the only frames used for the verdict)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "figures" / "timeline.png", dpi=180)
    print("→", RESULTS_DIR / "figures" / "timeline.png")


if __name__ == "__main__":
    main()
