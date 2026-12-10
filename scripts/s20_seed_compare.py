"""
[20단계] 같은 겹 배정·시드끼리의 짝 비교 표 (처음에는 시드 확장 실험 S용, 지금은 보고서의 모든 짝 비교 표를 만든다)

s19_hk_compare.py와 같은 방식: 두 태그의 결과(results/cv/<tag>.json)를 같은 겹 배정·시드끼리 빼서
발차기 윈도우 balanced accuracy의 짝 차이 평균, 표준편차, 오른 횟수를 낸다. 여기에 부트스트랩 95% 구간을 더한다.
  부트스트랩: 짝 차이(30개)를 복원 추출로 10000번 다시 뽑아 평균을 내고, 그 2.5%·97.5% 값을 구간으로 쓴다 (난수 시드 0).
  구간이 0을 포함하지 않으면, 시드·겹 배정을 바꿔도 차이의 방향이 유지된다고 본다.
비교를 위해 기존 시드 42·43·44(9쌍)만 골라 낸 값도 같이 적는다.
'채택 기준' 열은 보고서 3.3의 규칙(짝 차이 평균 +0.05 이상이고 95% 구간 하한이 0보다 위)을 그대로 적용한 표시다.
표는 숫자만 낸다. 어느 표로 무엇을 결정했는지는 보고서에 적었다 (최종 모델 결정은 4.6, S_compare.md).

출력: results/cv/<out>.md, results/cv/<out>.json (기본 out = S_compare)
사용: python s20_seed_compare.py --pairs S_R0_mlp:S_R7_cnn S_R7_cnn:S_K1_synth S_R0_mlp:S_H1_mlp_hmr \\
          S_R7_cnn:S_H2_cnn_hmr S_K1_synth:S_H3_cnn_hmr_synth
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import RESULTS_DIR

OLD_SEEDS = (42, 43, 44)
N_BOOT = 10000


def load(cv, tag):
    d = json.load(open(cv / f"{tag}.json", encoding="utf-8"))
    return {(r["fold_rep"], r["seed"]): r for r in d["runs"]}, d


def boot_ci(diff, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", required=True, help="기준:바꾼것 형식의 태그 쌍")
    ap.add_argument("--out", default="S_compare")
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    a = ap.parse_args()
    cv = Path(a.results_dir) / "cv"

    out, tags = {}, []
    rows = []
    for pair in a.pairs:
        base, new = pair.split(":")
        rb, db = load(cv, base)
        rn, dn = load(cv, new)
        keys = sorted(set(rb) & set(rn))
        diff = np.array([rn[k]["kbal_acc"] - rb[k]["kbal_acc"] for k in keys])
        old = np.array([rn[k]["kbal_acc"] - rb[k]["kbal_acc"] for k in keys if k[1] in OLD_SEEDS])
        lo, hi = boot_ci(diff)
        mb, sb = db["summary"]["kbal_acc"]
        mn, sn = dn["summary"]["kbal_acc"]
        adopt = bool(diff.mean() >= 0.05 and lo > 0)   # 보고서 3.3의 규칙 (+0.05 이상, 구간 하한 > 0)
        out[pair] = dict(n=len(keys), base=[mb, sb], new=[mn, sn], diff_mean=float(diff.mean()), diff_std=float(diff.std()),
                         wins=int((diff > 0).sum()), ci95=[lo, hi], diff_min=float(diff.min()), diff_max=float(diff.max()),
                         adopt_rule=adopt, excludes_zero=bool(lo > 0 or hi < 0),
                         old9=dict(n=len(old), diff_mean=float(old.mean()), wins=int((old > 0).sum())))
        rows.append(f"| {base} → {new} | {mb:.3f} ± {sb:.3f} | {mn:.3f} ± {sn:.3f} | {diff.mean():+.3f} | {diff.std():.3f} | "
                    f"{int((diff > 0).sum())}/{len(keys)} | [{lo:+.3f}, {hi:+.3f}] | {diff.min():+.3f} ~ {diff.max():+.3f} | "
                    f"{'넘음' if adopt else '못 넘음'} | {old.mean():+.3f} ({int((old > 0).sum())}/{len(old)}) |")
        for t, d in ((base, db), (new, dn)):
            if t not in [x[0] for x in tags]:
                tags.append((t, d))

    n_runs = {len(d["runs"]) for _, d in tags}
    lines = [f"# 짝 비교 `{a.out}` (겹 배정 3 × 시드 {'/'.join(str(n // 3) for n in sorted(n_runs))})", "",
             "`scripts/s20_seed_compare.py`가 만든 표. 지표는 발차기 윈도우 balanced accuracy, 같은 겹 배정·시드끼리의 짝 비교. "
             f"95% 구간은 짝 차이를 복원 추출 {N_BOOT}번(난수 시드 0)한 부트스트랩. "
             "'채택 기준' 열은 보고서 3.3의 규칙(짝 차이 평균 +0.05 이상이고 95% 구간 하한이 0보다 위)을 적용한 표시다. "
             "이 표는 숫자만 내고, 어느 표로 무엇을 결정했는지는 보고서에 적었다(최종 모델 결정은 4.6). "
             "장치가 다른 실행(CPU와 GPU)끼리의 짝 비교는 아래 '실행 환경' 표로 확인한다.", "",
             "| 기준 → 바꾼 것 | 기준 | 바꾼 것 | 짝 차이 평균 | 차이 표준편차 | 오른 횟수 | 95% 구간 | 최소 ~ 최대 | 채택 기준 | 시드 42~44만 (9쌍) |",
             "|---|---|---|---|---|---|---|---|---|---|"] + rows
    lines += ["", "클래스별 발차기 재현율 (앞차기 / 돌려차기 / 돌개차기)", "",
              "| 태그 | 발차기 BA | 앞차기 | 돌려차기 | 돌개차기 | 실행 수 |", "|---|---|---|---|---|---|"]
    for t, d in tags:
        s = d["summary"]
        lines.append(f"| {t} | {s['kbal_acc'][0]:.3f} ± {s['kbal_acc'][1]:.3f} | "
                     + " | ".join(f"{s[k][0]:.2f}" for k in ("krecall_front_kick", "krecall_roundhouse_kick", "krecall_tornado_kick"))
                     + f" | {len(d['runs'])} |")
    lines += ["", "실행 환경", "", "| 태그 | 장치 | GPU | torch | 결정적 실행 | 실행 시간 |", "|---|---|---|---|---|---|"]
    for t, d in tags:
        e = d.get("env", {})
        lines.append(f"| {t} | {e.get('device', 'cpu')} | {e.get('gpu') or '-'} | {e.get('torch', '-')} | "
                     f"{'예' if d['args'].get('deterministic') else '아니오'} | {e.get('seconds', 0) / 60:.1f}분 |")
    (cv / f"{a.out}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump(out, open(cv / f"{a.out}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
