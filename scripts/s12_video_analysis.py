"""
[12단계] 영상별 분석: 영상마다 발차기 윈도우 정답률, 영상 단위로 평균한 지표, 영상을 다시 뽑는 부트스트랩 구간

교차검증 숫자 하나(예: 0.504)가 영상 몇 개에 크게 기대고 있을 수 있다. 학습·검증 영상이 18개뿐이라
어떤 영상이 맞고 틀리는지, 영상을 바꿔 뽑으면 숫자가 얼마나 흔들리는지 같이 본다.
입력: s6_cv.py --save-preds 가 만든 results/cv/<tag>_preds.npz (9번 평균 확률)
결과: results/analysis/video_<tag>.md, results/figures/per_video.png (여러 tag 비교)
사용: python s12_video_analysis.py R0_mlp_raw R7_cnn_raw K1_synth_all
"""
import json
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import DATA_DIR, RESULTS_DIR  # noqa: E402

SHORT = {"front_kick": "front", "roundhouse_kick": "roundhouse", "tornado_kick": "tornado"}
CLS = ["#257de0", "#f47230", "#00b894"]


def analyze(tag, videos, B=2000, seed=0):
    z = np.load(RESULTS_DIR / "cv" / f"{tag}_preds.npz")
    P, y, g, kick, ev = z["P"], z["y"], z["g"], z["kick"], z["ev"]
    names = [str(n) for n in z["names"]]
    m = ev & (kick > -0.4)
    pred = P.argmax(1)
    per = []
    for v in videos:
        mv = m & (g == v["id"])
        if mv.sum() == 0:
            continue
        per.append(dict(name=v["name"], cls=v["action"], n=int(mv.sum()), acc=float((pred[mv] == y[mv]).mean())))
    # 윈도우 기준 BA (9번 평균 확률로 판정)
    win_ba = np.mean([(pred[m & (y == c)] == c).mean() for c in range(3)])
    # 영상 단위: 클래스마다 영상 정답률의 평균 → 클래스 평균
    vid_ba = np.mean([np.mean([p["acc"] for p in per if p["cls"] == n]) for n in names])
    # 부트스트랩: 클래스마다 영상을 복원 추출해서 윈도우 기준 BA를 다시 계산
    rng = np.random.default_rng(seed)
    by_cls = {n: [v for v in videos if v["action"] == n and (m & (g == v["id"])).any()] for n in names}
    bs = []
    for _ in range(B):
        recs = []
        for c, n in enumerate(names):
            pick = rng.choice(len(by_cls[n]), len(by_cls[n]), replace=True)
            mm = np.concatenate([np.where(m & (g == by_cls[n][i]["id"]))[0] for i in pick])
            recs.append((pred[mm] == c).mean())
        bs.append(np.mean(recs))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(tag=tag, per=per, win_ba=float(win_ba), vid_ba=float(vid_ba), ci=(float(lo), float(hi)),
                vid_cls={SHORT[n]: float(np.mean([p["acc"] for p in per if p["cls"] == n])) for n in names})


def main():
    tags = sys.argv[1:] or ["R0_mlp_raw", "R7_cnn_raw", "K1_synth_all"]
    ds = DATA_DIR / "dataset"
    videos = [v for v in json.load(open(ds / "videos.json")) if v["split"] in ("train", "val")]
    res = [analyze(t, videos) for t in tags]
    out = RESULTS_DIR / "analysis"
    out.mkdir(exist_ok=True)
    lines = ["# 영상별 분석 (교차검증, 발차기 윈도우, 9번 평균 확률로 판정)", "",
             "| 모델 | 윈도우 기준 BA | 95% 구간 (영상 부트스트랩) | 영상 단위 BA | 앞차기 | 돌려차기 | 돌개차기 (영상 평균) |",
             "|---|---|---|---|---|---|---|"]
    for r in res:
        vc = r["vid_cls"]
        lines.append(f"| {r['tag']} | {r['win_ba']:.3f} | {r['ci'][0]:.2f} ~ {r['ci'][1]:.2f} | {r['vid_ba']:.3f} | "
                     f"{vc['front']:.2f} | {vc['roundhouse']:.2f} | {vc['tornado']:.2f} |")
    lines += ["", "## 영상별 발차기 윈도우 정답률", "", "| 클래스 | 영상 | 발차기 윈도우 | " + " | ".join(r["tag"] for r in res) + " |",
              "|---|---|---|" + "---|" * len(res)]
    for i, p in enumerate(res[0]["per"]):
        lines.append(f"| {SHORT[p['cls']]} | {p['name'].rsplit('_', 1)[0]} | {p['n']} | " +
                     " | ".join(f"{r['per'][i]['acc']:.2f}" for r in res) + " |")
    (out / "per_video.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # 그림: 마지막 tag 기준 영상별 정답률 (막대), 클래스 색
    r = res[-1]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    xs = np.arange(len(r["per"]))
    for i, p in enumerate(r["per"]):
        c = list(SHORT).index(p["cls"])
        ax.bar(i, p["acc"], color=CLS[c], width=0.75)
        ax.text(i, p["acc"] + 0.02, str(p["n"]), ha="center", fontsize=7, color="#666666")
    ax.set_xticks(xs, [p["name"][:4] for p in r["per"]], rotation=60, fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("kick-window accuracy")
    ax.axhline(1 / 3, color="#666666", ls=":", lw=1)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=CLS[c], label=n) for c, n in enumerate(SHORT.values())],
              frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    ax.set_title(f"{'final model' if r['tag'] == 'K1_synth_all' else r['tag']}: per-video accuracy in CV (numbers = kick windows)", fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "figures" / "per_video.png", dpi=180)
    print("\n".join(lines[:8]))


if __name__ == "__main__":
    main()
