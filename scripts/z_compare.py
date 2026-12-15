"""
[Z] 결과 비교 (docs/plans/plan_accuracy_z.md 의 판단 방법을 그대로 코드로 옮김)
1. 고르기: 시드 42~44 × 겹 배정 3 = 9쌍. 기준(Z0)과 짝 차이 평균이 +0.02 이상이면 판정으로.
2. 판정: 시드 45~54 × 겹 배정 3 = 30쌍. 짝 차이 평균 +0.05 이상이고 부트스트랩 95% 구간 하한 > 0 이면 채택.
   고르기를 통과하지 못한 설정은 판정 세트 숫자를 표에 쓰지 않는다 (같이 돌렸어도 보지 않음).
3. Z7 앙상블: Z0·Z7b·Z7v 의 실행별 확률(같은 겹 배정·시드)을 평균해서 같은 지표를 계산.
4. Z8 영상 판정: Z0 의 실행별 확률로, 평가 영상 18개를 발차기 윈도우 확률 평균 / 중앙값 / 다수결로 판정해 맞힌 비율 비교.
5. ZR: 판단에 쓰지 않고 숫자만 적는다.
지표는 발차기 윈도우 balanced accuracy (s6_cv.py 와 같은 계산).

사용: python z_compare.py --suffix _g     (GPU 결과)
      python z_compare.py --suffix _s --screen-only   (이 컴퓨터 CPU 고르기 결과)
결과: results/cv/Z_compare<suffix>.md, .json
"""
import argparse
import json
from pathlib import Path

import numpy as np

CV = Path(__file__).resolve().parent.parent / "results" / "cv"
SCREEN, JUDGE = range(42, 45), range(45, 55)
NAMES = ["Z1", "Z2", "Z3", "Z4", "Z5", "Z6", "Z7", "Z9"]


def runs(tag):
    p = CV / f"{tag}.json"
    if not p.exists():
        return None
    return {(r["fold_rep"], r["seed"]): r["kbal_acc"] for r in json.load(open(p, encoding="utf-8"))["runs"]}


def kick_ba(P, y, ev, kick, n):
    pred, m = P.argmax(1), ev & (kick > -0.4)
    return float(np.mean([(pred[m & (y == c)] == c).mean() for c in range(n)]))


def ensemble_runs(tags):
    zs = [np.load(CV / f"{t}_runs.npz") for t in tags]
    if any(not (z["keys"] == zs[0]["keys"]).all() for z in zs):
        raise SystemExit("앙상블할 실험들의 실행 순서가 다름")
    z0 = zs[0]
    y, ev, kick, n = z0["y"], z0["ev"].astype(bool), z0["kick"], len(z0["names"])
    out = {}
    for i, (rep, seed) in enumerate(z0["keys"]):
        P = np.mean([z["P"][i].astype(np.float32) for z in zs], 0)
        out[(int(rep), int(seed))] = kick_ba(P, y, ev, kick, n)
    return out


def verdict_runs(tag):
    z = np.load(CV / f"{tag}_runs.npz")
    y, g, ev, kick, n = z["y"], z["g"], z["ev"].astype(bool), z["kick"], len(z["names"])
    vids = np.unique(g[ev])
    res = {"mean": {}, "median": {}, "vote": {}}
    for i, (rep, seed) in enumerate(z["keys"]):
        P = z["P"][i].astype(np.float32)
        hit = {k: [] for k in res}
        for v in vids:
            m = (g == v) & ev
            mk = m & (kick > -0.4)
            Q = P[mk] if mk.any() else P[m]
            t = y[m][0]
            hit["mean"].append(Q.mean(0).argmax() == t)
            hit["median"].append(np.median(Q, 0).argmax() == t)
            hit["vote"].append(np.bincount(Q.argmax(1), minlength=n).argmax() == t)
        for k in res:
            res[k][(int(rep), int(seed))] = float(np.mean(hit[k]))
    return res


def paired(base, new, seeds):
    keys = sorted(k for k in base if k[1] in seeds and k in new)
    d = np.array([new[k] - base[k] for k in keys])
    if len(d) == 0:
        return None
    rng = np.random.default_rng(0)
    bm = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return dict(n=len(d), base=float(np.mean([base[k] for k in keys])), new=float(np.mean([new[k] for k in keys])),
                diff=float(d.mean()), up=int((d > 0).sum()), lo=float(np.percentile(bm, 2.5)), hi=float(np.percentile(bm, 97.5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="_g")
    ap.add_argument("--screen-only", action="store_true")
    a = ap.parse_args()
    sfx = a.suffix
    base = runs(f"Z0{sfx}")
    cand = {n: runs(f"{n}{sfx}") for n in NAMES if n not in ("Z7",)}
    if all((CV / f"{t}{sfx}_runs.npz").exists() for t in ("Z0", "Z7b", "Z7v")):
        cand["Z7"] = ensemble_runs([f"Z0{sfx}", f"Z7b{sfx}", f"Z7v{sfx}"])
    rows, js = [], {}
    md = [f"# Z 비교 ({sfx})", "", "발차기 윈도우 balanced accuracy, 기준 Z0 (K1 설정)과 같은 겹 배정·시드끼리 짝 비교.", "",
          "| 실험 | 고르기 9쌍: 기준 → 바꾼 것 | 차이 (오른 횟수) | 통과(+0.02) | 판정 30쌍: 차이 [95% 구간] (오른 횟수) | 채택 |",
          "|---|---|---|---|---|---|"]
    for n in NAMES:
        r = cand.get(n)
        if r is None:
            continue
        s = paired(base, r, SCREEN)
        ok = s["diff"] >= 0.02
        j = paired(base, r, JUDGE) if ok and not a.screen_only else None
        adopt = j is not None and j["diff"] >= 0.05 and j["lo"] > 0
        js[n] = dict(screen=s, judge=j, adopt=adopt)
        jt = f"{j['diff']:+.3f} [{j['lo']:+.3f}, {j['hi']:+.3f}] ({j['up']}/{j['n']})" if j else "-"
        md.append(f"| {n} | {s['base']:.3f} → {s['new']:.3f} | {s['diff']:+.3f} ({s['up']}/{s['n']}) | {'예' if ok else '아니오'} | {jt} | {'채택' if adopt else '-'} |")
    if (CV / f"Z0{sfx}_runs.npz").exists():
        v = verdict_runs(f"Z0{sfx}")
        md += ["", "## Z8 영상 판정 규칙 (Z0 예측, 학습·검증 영상 중 맞힌 비율)", "",
               "| 규칙 | 고르기 9번 평균 | 평균 대비 (오른 횟수) | 판정 30번: 평균 대비 [95% 구간] |", "|---|---|---|---|"]
        js["Z8"] = {}
        for k in ("mean", "median", "vote"):
            s = paired(v["mean"], v[k], SCREEN)
            j = paired(v["mean"], v[k], JUDGE) if k != "mean" and s["diff"] >= 0.02 and not a.screen_only else None
            js["Z8"][k] = dict(screen=s, judge=j)
            jt = f"{j['diff']:+.3f} [{j['lo']:+.3f}, {j['hi']:+.3f}]" if j else "-"
            md.append(f"| {k} | {s['new']:.3f} | {s['diff']:+.3f} ({s['up']}/{s['n']}) | {jt} |")
    if all((CV / f"{t}{sfx}_runs.npz").exists() for t in ("Zc0", "Zcj", "Zcb", "Zcv")):
        c = paired(runs(f"Zc0{sfx}"), ensemble_runs([f"Zcj{sfx}", f"Zcb{sfx}", f"Zcv{sfx}"]), range(55, 65))
        c["adopt"] = c["diff"] >= 0.05 and c["lo"] > 0
        js["Zc"] = c
        md += ["", "## 합친 설정 (깊이 뺀 관절·뼈·속도 앙상블, 시드 55~64, 30쌍)", "",
               f"기준 {c['base']:.3f} → {c['new']:.3f}, 차이 {c['diff']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}] ({c['up']}/{c['n']}), "
               + ("채택" if c["adopt"] else "미채택")]
    zr = runs(f"ZR{sfx}")
    if zr:
        s = paired(base, zr, SCREEN)
        js["ZR"] = s
        md += ["", "## ZR 분할 방식 비교 (판단에 안 씀)", "",
               f"같은 K1 설정: 채널 단위 5겹 {s['base']:.3f}, 윈도우 단위 무작위 5겹 {s['new']:.3f} (차이 {s['diff']:+.3f}, 9번 평균)."]
    md += ["", "고르기 = 시드 42~44, 판정 = 시드 45~54 (각각 겹 배정 3가지). 부트스트랩 10000번, 난수 시드 0."]
    (CV / f"Z_compare{sfx}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    json.dump(js, open(CV / f"Z_compare{sfx}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("\n".join(md))


if __name__ == "__main__":
    main()
