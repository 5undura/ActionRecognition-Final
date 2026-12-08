"""
[19단계] 입력 좌표만 바꾼 교차검증 결과를 짝 비교한다 (실험 H-K: MediaPipe 좌표 대 GVHMR 좌표)

s6_cv.py 결과(results/cv/<tag>.json)는 겹 배정 3가지 × 시드 3 = 9번의 값을 담고 있다. 두 태그를 같은 겹 배정·시드끼리 빼서
평균 차이, 차이의 표준편차, 오른 횟수를 낸다. 채택 기준은 docs/goals_and_rules.md 그대로: +0.05 이상이고 표준편차보다 클 것.

사후 확인: GVHMR과 MediaPipe가 서로 다른 사람을 잡은 영상(--exclude)을 평가에서 뺐을 때의 값도 같이 적는다.
  이 값은 9번의 확률을 평균해 판정한 것(<tag>_preds.npz)이라 본문의 '9번 각각의 평균'과 산출 방식이 다르다.

출력: results/cv/H_compare.md, results/cv/H_compare.json
사용: python s19_hk_compare.py --pairs R0_mlp_raw:H1_mlp_hmr R7_cnn_raw:H2_cnn_hmr K1_synth_all:H3_cnn_hmr_synth H3_cnn_hmr_synth:H3b_cnn_hmr_synth_clean \\
          --exclude rERjXT_2xTo_54-79.0 RlxAAeqyAmA_38-52.0
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import DATA_DIR, RESULTS_DIR

KICK = -0.4          # 발차기 윈도우 기준: 발목이 엉덩이 아래 0.4m보다 위 (s6_cv.py와 같은 값)
KEYS = ["kbal_acc", "krecall_front_kick", "krecall_roundhouse_kick", "krecall_tornado_kick", "video_acc_kick"]


def load(cv, tag):
    d = json.load(open(cv / f"{tag}.json", encoding="utf-8"))
    return {(r["fold_rep"], r["seed"]): r for r in d["runs"]}, d


def kick_ba(P, y, mask):
    """평균 확률로 판정한 발차기 윈도우 balanced accuracy와 클래스별 재현율"""
    pred = P[mask, :3].argmax(1)
    rec = [float((pred[y[mask] == c] == c).mean()) for c in range(3)]
    return float(np.mean(rec)), rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", required=True, help="기준:바꾼것 형식의 태그 쌍")
    ap.add_argument("--exclude", nargs="*", default=[], help="사후 확인에서 평가에서 뺄 영상 이름")
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    a = ap.parse_args()
    cv = Path(a.results_dir) / "cv"
    videos = json.load(open(DATA_DIR / "dataset" / "videos.json", encoding="utf-8"))
    ex_ids = [v["id"] for v in videos if v["name"] in a.exclude]
    out, lines = {}, ["# H-K: 입력 좌표만 바꾼 짝 비교 (겹 배정 3 × 시드 3 = 9쌍)", "",
                      "`scripts/s19_hk_compare.py`가 만든 표. 발차기 윈도우 판정은 모두 원본(MediaPipe) 좌표 기준 (`--kick-from dataset`).", "",
                      "| 기준 → 바꾼 것 | 기준 발차기 BA | 바꾼 것 | 짝 차이 평균 | 차이 표준편차 | 오른 횟수 | 최소 ~ 최대 | 채택 기준 |", "|---|---|---|---|---|---|---|---|"]
    rec_lines = ["", "클래스별 발차기 재현율 (앞차기 / 돌려차기 / 돌개차기)와 영상 정답률", "", "| 태그 | 앞차기 | 돌려차기 | 돌개차기 | 영상 정답률 (발차기 윈도우 판정) |", "|---|---|---|---|---|"]
    seen = []
    for pair in a.pairs:
        base, new = pair.split(":")
        rb, db = load(cv, base)
        rn, dn = load(cv, new)
        keys = sorted(set(rb) & set(rn))
        diff = np.array([rn[k]["kbal_acc"] - rb[k]["kbal_acc"] for k in keys])
        mb, sb = db["summary"]["kbal_acc"]
        mn, sn = dn["summary"]["kbal_acc"]
        ok = bool(diff.mean() >= 0.05 and diff.mean() > max(sb, sn))
        out[pair] = dict(n=len(keys), base=[mb, sb], new=[mn, sn], diff_mean=float(diff.mean()), diff_std=float(diff.std()),
                         wins=int((diff > 0).sum()), diff_min=float(diff.min()), diff_max=float(diff.max()), adopt=ok,
                         recall_diff={k: float(np.mean([rn[q][k] - rb[q][k] for q in keys])) for k in KEYS[1:]})
        lines.append(f"| {base} → {new} | {mb:.3f} ± {sb:.3f} | {mn:.3f} ± {sn:.3f} | {diff.mean():+.3f} | {diff.std():.3f} | {int((diff > 0).sum())}/{len(keys)} | "
                     f"{diff.min():+.3f} ~ {diff.max():+.3f} | {'넘음' if ok else '못 넘음'} |")
        for tag, d in ((base, db), (new, dn)):
            if tag not in seen:
                seen.append(tag)
                s = d["summary"]
                rec_lines.append(f"| {tag} | " + " | ".join(f"{s[k][0]:.2f}" for k in KEYS[1:4]) + f" | {s['video_acc_kick'][0]:.3f} |")
    lines += rec_lines
    if ex_ids:
        lines += ["", f"사후 확인 (계획에 없던 것): 두 방법이 다른 사람을 잡은 영상 {', '.join(a.exclude)} 을 평가에서 뺐을 때. "
                  "9번의 확률을 평균해 판정한 발차기 BA라 위 표와 산출 방식이 다르다.", "",
                  "| 태그 | 전체 영상 | 뺀 뒤 | 뺀 뒤 재현율 (앞 / 돌 / 회) |", "|---|---|---|---|"]
        out["posthoc_exclude"] = dict(videos=a.exclude, tags={})
        for tag in seen:
            z = np.load(cv / f"{tag}_preds.npz", allow_pickle=True)
            m = (z["kick"] > KICK) & z["ev"]                     # 발차기 윈도우이면서 평가 대상(실제 영상)인 것
            full, _ = kick_ba(z["P"], z["y"], m)
            part, rec = kick_ba(z["P"], z["y"], m & ~np.isin(z["g"], ex_ids))
            out["posthoc_exclude"]["tags"][tag] = dict(all=full, excluded=part, recall=rec)
            lines.append(f"| {tag} | {full:.3f} | {part:.3f} | " + " / ".join(f"{r:.2f}" for r in rec) + " |")
    (cv / "H_compare.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump(out, open(cv / "H_compare.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
