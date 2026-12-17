"""
[평가 이후] 차는 다리 정렬이 왼발 발차기에 도움이 되는지 영상별로 보기

서술형 평가(12/16) 뒤에 한 실험이다. 최종 설정(1D-CNN + Kimodo, K1_synth_all)에
'윈도우마다 더 높이 올라간 발목이 왼쪽이면 좌우 반전해서 차는 다리를 항상 오른쪽으로 맞춤'(s6_cv.py --leg-norm)을
더한 P1_K1_leg 와 비교한다. 1D-CNN 위에서는 이미 T5로 해 봤고(−0.003), 합성 데이터와 같이 쓴 적은 없었다.

입력: results/cv/<tag>_preds.npz (s6_cv.py --save-preds, 9번 평균 확률)
결과: results/analysis/post_exam_leg.md
사용: python s92_leg_post_exam.py K1_synth_all P1_K1_leg
"""
import json
import sys

import numpy as np

from common import DATA_DIR, RESULTS_DIR

SHORT = {"front_kick": "앞차기", "roundhouse_kick": "돌려차기", "tornado_kick": "돌개차기"}


def load(tag, n):
    z = np.load(RESULTS_DIR / "cv" / f"{tag}_preds.npz")
    return z["P"][:n], z["y"][:n], z["g"][:n], z["kick"][:n], z["ev"][:n], [str(s) for s in z["names"]]


def main():
    base, new = (sys.argv[1:3] if len(sys.argv) >= 3 else ["K1_synth_all", "P1_K1_leg"])
    ds = DATA_DIR / "dataset"
    X = np.concatenate([np.load(ds / f"X_{s}.npy") for s in ("train", "val")])
    n = len(X)   # 합성 윈도우는 예측 파일 뒤쪽에 붙어 있으므로 실제 영상만 본다
    W = X.reshape(n, 30, 33, 3)
    hip = W[:, :, [23, 24], 1].mean(2)
    left = (W[:, :, 27, 1] - hip).max(1) > (W[:, :, 28, 1] - hip).max(1)
    videos = {v["id"]: v for v in json.load(open(ds / "videos.json")) if v["split"] in ("train", "val")}
    res = {t: load(t, n) for t in (base, new)}
    _, y, g, kick, ev, names = res[base]
    m = ev & (kick > -0.4)
    pred = {t: r[0].argmax(1) for t, r in res.items()}

    def acc(t, mask):
        return float((pred[t][mask] == y[mask]).mean()) if mask.any() else float("nan")

    lines = [f"# 평가 이후 실험: 차는 다리 정렬 ({base} → {new})", "",
             "교차검증 발차기 윈도우, 9번 평균 확률로 판정한 정답률. 왼발 = 그 윈도우에서 왼발목이 더 높이 올라감.", "",
             "## 차는 발별 정답률", "", f"| 클래스 | 차는 발 | 윈도우 | {base} | {new} |", "|---|---|---|---|---|"]
    for c, nm in enumerate(names):
        for side, sm in (("왼발", left), ("오른발", ~left)):
            mm = m & (y == c) & sm
            lines.append(f"| {SHORT[nm]} | {side} | {int(mm.sum())} | {acc(base, mm):.2f} | {acc(new, mm):.2f} |")
    lines += ["", "## 돌려차기 영상별", "", f"| 영상 | 발차기 윈도우 | 왼발 비율 | {base} | {new} |", "|---|---|---|---|---|"]
    c = names.index("roundhouse_kick")
    for vid in sorted(np.unique(g[m & (y == c)]), key=lambda v: -left[m & (g == v)].mean()):
        mm = m & (g == vid)
        lines.append(f"| {videos[int(vid)]['name'].rsplit('_', 1)[0]} | {int(mm.sum())} | {left[mm].mean():.2f} | "
                     f"{acc(base, mm):.2f} | {acc(new, mm):.2f} |")
    out = RESULTS_DIR / "analysis" / "post_exam_leg.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"→ {out}")


if __name__ == "__main__":
    main()
