"""영상 단위 짝 부트스트랩 (계획: docs/plans/plan_optimizer.md)

지금까지의 95% 구간은 같은 23영상 위에서 시드·겹 배정만 바꾼 흔들림이다.
여기서는 저장된 9번 평균 확률(results/cv/<tag>_preds.npz)로, 클래스마다 영상(또는 채널)을 복원 추출하고
뽑힌 영상의 발차기 윈도우로 두 모델의 발차기 BA 차이를 구한다. 다시 학습하지 않는다.

사용: python s21b_video_bootstrap.py   → results/cv/video_bootstrap.md, .json
"""
import csv
import json

import numpy as np

from common import DATA_DIR, FINAL_ROOT, RESULTS_DIR

PAIRS = [("R0_mlp_raw", "R7_cnn_raw"), ("R7_cnn_raw", "K1_synth_all"), ("R0_mlp_raw", "K1_synth_all")]
NAMES = {"R0_mlp_raw": "MLP", "R7_cnn_raw": "1D-CNN", "K1_synth_all": "1D-CNN + Kimodo"}
N_BOOT = 10000


def load(tag):
    d = np.load(RESULTS_DIR / "cv" / f"{tag}_preds.npz", allow_pickle=True)
    m = d["ev"] & (d["kick"] > -0.4)
    return d["P"].argmax(1), d["y"], d["g"], m


def per_video(pred, y, g, m):
    """영상마다 (맞힌 발차기 윈도우 수, 발차기 윈도우 수). 영상의 정답 클래스는 하나"""
    return {int(v): (int((pred[m & (g == v)] == y[m & (g == v)]).sum()), int((m & (g == v)).sum())) for v in np.unique(g)}


def kick_ba(pv, vids_per_cls):
    # 복원 추출이라 같은 영상이 여러 번 뽑히면 그 영상의 윈도우를 그만큼 센다
    rec = []
    for vids in vids_per_cls:
        hit = sum(pv[v][0] for v in vids)
        tot = sum(pv[v][1] for v in vids)
        rec.append(hit / tot if tot else np.nan)
    return np.nanmean(rec)


def main():
    videos = [v for v in json.load(open(DATA_DIR / "dataset" / "videos.json", encoding="utf-8")) if v["split"] in ("train", "val")]
    names = json.load(open(DATA_DIR / "dataset" / "labels.json", encoding="utf-8"))
    names = names if isinstance(names, list) else [k for k, _ in sorted(names.items(), key=lambda kv: kv[1])]
    ch = {r["video_id"]: r["channel"] for r in csv.DictReader(open(FINAL_ROOT / "sources.csv", encoding="utf-8"))}
    raw = {t: load(t) for t in {t for p in PAIRS for t in p}}
    _, y, g, m = next(iter(raw.values()))
    preds = {t: per_video(*r) for t, r in raw.items()}
    has_kick = {v["id"] for v in videos if (m & (g == v["id"])).any()}
    by_cls = [[v for v in videos if v["action"] == n and v["id"] in has_kick] for n in names]
    out = {}
    for unit in ("video", "channel"):
        rng = np.random.default_rng(0)
        draws = []
        for _ in range(N_BOOT):
            sel = []
            for vs in by_cls:
                if unit == "video":
                    sel.append([vs[i]["id"] for i in rng.integers(0, len(vs), len(vs))])
                else:
                    groups = {}
                    for v in vs:
                        groups.setdefault(ch.get(v["name"][:11], v["name"]), []).append(v["id"])
                    keys = list(groups)
                    sel.append([i for k in rng.choice(keys, len(keys)) for i in groups[k]])
            draws.append(sel)
        for a, b in PAIRS:
            full = [[v["id"] for v in vs] for vs in by_cls]
            base = kick_ba(preds[b], full) - kick_ba(preds[a], full)
            d = np.array([kick_ba(preds[b], s) - kick_ba(preds[a], s) for s in draws])
            lo, hi = np.percentile(d, [2.5, 97.5])
            out[f"{unit}:{a}->{b}"] = dict(diff=float(base), lo=float(lo), hi=float(hi), p_pos=float((d > 0).mean()),
                                           n_units=[len(vs) for vs in by_cls] if unit == "video" else
                                           [len({ch.get(v["name"][:11], v["name"]) for v in vs}) for vs in by_cls])
    json.dump(out, open(RESULTS_DIR / "cv" / "video_bootstrap.json", "w"), indent=1)
    L = ["# 영상 단위 짝 부트스트랩 (s21b_video_bootstrap.py)", "",
         "9번 평균 확률로 판정한 발차기 윈도우. 클래스마다 영상(또는 채널)을 복원 추출 1만 번(난수 시드 0)하고, "
         "같은 뽑기에서 두 모델의 발차기 BA 차이를 구했다. 다시 학습하지 않았다.", "",
         "| 단위 | 비교 | 차이 (전체 영상) | 95% 구간 | 차이 > 0인 비율 | 클래스별 단위 수 |", "|---|---|---|---|---|---|"]
    for k, r in out.items():
        unit, pair = k.split(":")
        a, b = pair.split("->")
        L.append(f"| {'영상' if unit == 'video' else '채널'} | {NAMES[a]} → {NAMES[b]} | {r['diff']:+.3f} | "
                 f"[{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['p_pos']:.2f} | {r['n_units']} |")
    (RESULTS_DIR / "cv" / "video_bootstrap.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
