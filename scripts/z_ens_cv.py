"""
[최종 앙상블] 교차검증 결과를 다른 실험과 같은 형식(results/cv/<tag>.json, <tag>_preds.npz)으로 만든다.

s6_cv.py --save-run-preds 로 저장한 입력별 실행 확률(<tag>_runs.npz)을 같은 겹 배정·시드끼리 평균해서,
s6_cv.py 와 같은 지표(발차기 BA, 클래스별 재현율, 영상 정답률 등)를 다시 계산한다. 학습은 다시 하지 않는다.
이렇게 해 두면 그림 스크립트(s9_figures.py, s12_video_analysis.py, s88_confusion_matrix.py)가 태그 하나로 앙상블을 그린다.

사용: python z_ens_cv.py --out ZF_ens_s --tags Z1_s Zcb_s Zcv_s
"""
import argparse
import json

import numpy as np

from common import DATA_DIR, RESULTS_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--desc", default="1D-CNN + Kimodo, 깊이 뺀 관절·뼈·속도 앙상블 (최종)")
    a = ap.parse_args()
    cv = RESULTS_DIR / "cv"
    zs = [np.load(cv / f"{t}_runs.npz") for t in a.tags]
    for z in zs[1:]:
        assert (z["keys"] == zs[0]["keys"]).all() and (z["y"] == zs[0]["y"]).all(), "실행 순서나 윈도우가 다름"
    z0 = zs[0]
    y, g, kick, ev = z0["y"], z0["g"], z0["kick"], z0["ev"].astype(bool)
    names = [str(n) for n in z0["names"]]
    n_cls = len(names)
    videos = {v["id"]: v["name"] for v in json.load(open(DATA_DIR / "dataset" / "videos.json", encoding="utf-8"))}
    km = kick > -0.4
    runs, P_all = [], []
    for i, (rep, seed) in enumerate(z0["keys"]):
        P = np.mean([z["P"][i].astype(np.float32) for z in zs], 0)
        P_all.append(P)
        pred = P.argmax(1)
        rec = [float((pred[ev & (y == c)] == c).mean()) for c in range(n_cls)]
        krec = [float((pred[ev & km & (y == c)] == c).mean()) for c in range(n_cls)]
        vids = np.unique(g[ev])
        vt, vp, vpk = [], [], []
        for vid in vids:
            m = g == vid
            vt.append(int(y[m][0]))
            vp.append(int(P[m].mean(0).argmax()))
            mk = m & km
            vpk.append(int(P[mk].mean(0).argmax()) if mk.any() else vp[-1])
        runs.append(dict(seed=int(seed), fold_rep=int(rep), bal_acc=float(np.mean(rec)), kbal_acc=float(np.mean(krec)),
                         idle_acc=float((pred[ev & ~km] == y[ev & ~km]).mean()),
                         **{f"krecall_{names[c]}": krec[c] for c in range(n_cls)},
                         window_acc=float((pred[ev] == y[ev]).mean()),
                         video_acc=float(np.mean(np.array(vt) == np.array(vp))),
                         video_acc_kick=float(np.mean(np.array(vt) == np.array(vpk))),
                         **{f"recall_{names[c]}": rec[c] for c in range(n_cls)},
                         wrong_videos=[videos[int(v)] for v, t, p in zip(vids, vt, vp) if t != p]))
    keys = (["bal_acc", "kbal_acc", "idle_acc", "video_acc", "video_acc_kick"] + [f"recall_{n}" for n in names]
            + [f"krecall_{n}" for n in names])
    summ = {k: (float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))) for k in keys}
    base = json.load(open(cv / f"{a.tags[0]}.json", encoding="utf-8"))
    json.dump(dict(tag=a.out, desc=a.desc, args=dict(ensemble_of=a.tags), folds=base["folds"], runs=runs, summary=summ),
              open(cv / f"{a.out}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    np.savez_compressed(cv / f"{a.out}_preds.npz", P=np.mean(P_all, 0), y=y, g=g, kick=kick, ev=ev, names=np.array(names))
    print(f"{a.out}: 발차기 BA {summ['kbal_acc'][0]:.3f} ± {summ['kbal_acc'][1]:.3f} | "
          + " / ".join(f"{summ['krecall_' + n][0]:.2f}" for n in names) + f"  ({len(runs)}번)")


if __name__ == "__main__":
    main()
