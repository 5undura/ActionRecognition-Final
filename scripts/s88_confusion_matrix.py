"""
혼동 행렬을 보고서 템플릿의 코드(sklearn ConfusionMatrixDisplay)로 다시 저장한다.

- 교차검증: results/cv/<tag>_preds.npz (s6_cv.py --save-preds). 발차기 윈도우만(ev & kick > -0.4), 9번 평균 확률의 argmax.
  윈도우를 모두 모아 센 것이라 보고서의 발차기 BA(9번 각각의 평균)와 조금 다를 수 있다.
- test: results/final/<tag>/metrics.json 의 confusion_kick_windows (s7_final.py, 세 시드 평균 확률 기준).

결과: results/confusion_matrix.png (최종 모델 교차검증, 템플릿 경로)
      results/confusion_matrix_all.png (베이스라인·최종 × 교차검증·test 네 칸)

사용: python s88_confusion_matrix.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
SHORT = {"front_kick": "front", "roundhouse_kick": "roundhouse", "tornado_kick": "tornado"}


def cv_cm(tag):
    z = np.load(ROOT / "results" / "cv" / f"{tag}_preds.npz", allow_pickle=True)
    k = z["ev"].astype(bool) & (z["kick"] > -0.4)   # 평가 윈도우 중 발차기 윈도우 (s9_figures.py와 같은 기준)
    y_true, y_pred = z["y"][k], z["P"][k].argmax(1)
    names = [str(n) for n in z["names"]]
    return confusion_matrix(y_true, y_pred, labels=range(len(names))), names


def test_cm(tag):
    m = json.load(open(ROOT / "results" / "final" / tag / "metrics.json"))
    return np.array(m["confusion_kick_windows"]), m["names"]


def main():
    out = ROOT / "results"
    cm, names = cv_cm("K1_synth_all")
    labels = [SHORT[n] for n in names]
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(cmap="Blues")
    plt.title("final (1D-CNN + Kimodo), cross-validation, kick windows")
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=200)
    plt.close()

    panels = [("baseline MLP, CV", cv_cm("R0_mlp_raw")[0]),
              ("final, CV", cm),
              ("baseline MLP, test", test_cm("final_mlp_raw_baseline")[0]),
              ("final, test", test_cm("final_cnn_raw_kimodo")[0])]
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, (title, c) in zip(axes.ravel(), panels):
        ConfusionMatrixDisplay(c, display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False)
        rec = np.diag(c) / c.sum(1)
        ax.set_title(f"{title}\nrecall " + " / ".join(f"{r:.2f}" for r in rec))
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix_all.png", dpi=200)
    for title, c in panels:
        print(title, c.tolist())
    print("->", out / "confusion_matrix.png", out / "confusion_matrix_all.png")


if __name__ == "__main__":
    main()
