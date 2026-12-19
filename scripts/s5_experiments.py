"""
[5단계] 보고서용 실험을 한 번에: 한 번에 한 가지만 바꾸고, 시드 3개(42, 43, 44)의 평균 ± 표준편차로 비교

  E1  MLP  + 원본 입력                       ← 제공 베이스라인 (필수 비교 대상)
  E2  LSTM + 원본 입력                       ← 모델만 바꿈 (E1 대비): 시간 순서를 읽으면 나아지나?
  E3a LSTM + 제공 후처리 입력                ← 입력만 바꿈 (E2 대비)
  E3b LSTM + 내 후처리 입력                  ← 입력만 바꿈 (E2 대비): 데이터 품질이 정확도를 바꾸나?
  E4a (E3 중 나은 입력) + 좌우 반전 증강     ← 학습 데이터만 바꿈
  E4b E4a + 드롭아웃 0.3 + weight decay 1e-4 + early stopping 8 ← 정규화만 바꿈 (E4a 대비)
E4는 E3 결과를 보고 입력을 고르므로 E3가 끝난 뒤 실행된다 (--stage 로 나눠 돌릴 수도 있음).

출력: results/early_split/experiments.md (표), experiments.json, 각 실행 결과는 results/early_split/<tag>/
사용: python s5_experiments.py               (전부)
      python s5_experiments.py --stage 1     (E1~E3만)  /  --stage 2 (E4만)
      python s5_experiments.py --epochs 5    (빠른 확인용)
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from common import DATA_DIR, RESULTS_DIR

SEEDS = [42, 43, 44]
KEYS = ["test_video_acc", "test_window_acc", "val_window_acc", "best_epoch"]


def run(tag, args, seed, extra, epochs, data_dir, results_dir):
    t = f"{tag}_s{seed}"
    cmd = [sys.executable, str(Path(__file__).parent / "s3_train.py"), "--tag", t, "--seed", str(seed),
           "--epochs", str(epochs), "--data-dir", str(data_dir), "--results-dir", str(results_dir)] + args + extra
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return json.load(open(Path(results_dir) / t / "metrics.json"))


def summarize(rows):
    out = {}
    for k in KEYS:
        v = np.array([r.get(k, np.nan) for r in rows], float)
        out[k] = (float(np.nanmean(v)), float(np.nanstd(v)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--min-motion", type=float, default=0.0, help="모든 실험에 같은 움직임 필터 적용")
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--results-dir", default=str(RESULTS_DIR / "early_split"))
    a = ap.parse_args()
    res_dir = Path(a.results_dir)
    jpath = res_dir / "experiments.json"
    done = json.load(open(jpath)) if jpath.exists() else {}
    extra = ["--min-motion", str(a.min_motion)] if a.min_motion else []

    plan1 = [("E1_mlp_raw", "MLP + 원본 (베이스라인)", ["--model", "mlp", "--dataset", "dataset"]),
             ("E2_lstm_raw", "LSTM + 원본 (모델만 바꿈)", ["--model", "lstm", "--dataset", "dataset"]),
             ("E3a_lstm_provided", "LSTM + 제공 후처리 입력", ["--model", "lstm", "--dataset", "dataset_provided"]),
             ("E3b_lstm_ours", "LSTM + 내 후처리 입력", ["--model", "lstm", "--dataset", "dataset_ours"])]
    todo = [] if a.stage == 2 else plan1
    if a.stage != 1:
        # E3 중 val 정확도(테스트 아님!)가 가장 높은 입력을 고름 → 테스트 점수로 고르면 테스트를 학습에 쓴 셈
        cand = {k: done[k]["summary"]["val_window_acc"][0] for k in ("E2_lstm_raw", "E3a_lstm_provided", "E3b_lstm_ours") if k in done}
        if a.stage == 2 and not cand:
            raise SystemExit("E2~E3 결과 없음. 먼저 --stage 1")
        best = max(cand, key=cand.get) if cand else None
        ds = {"E2_lstm_raw": "dataset", "E3a_lstm_provided": "dataset_provided", "E3b_lstm_ours": "dataset_ours"}.get(best, "dataset")
        base = ["--model", "lstm", "--dataset", ds]
        plan2 = [("E4a_mirror", f"E3 최선 입력({ds}) + 좌우 반전", base + ["--mirror"]),
                 ("E4b_mirror_reg", "E4a + 드롭아웃·weight decay·early stopping",
                  base + ["--mirror", "--dropout", "0.3", "--weight-decay", "1e-4", "--patience", "8"])]
        if a.stage == 2:
            todo = plan2
        else:
            todo = plan1 + [None] + plan2       # None = E3 끝난 뒤 입력 다시 고르기
    i = 0
    while i < len(todo):
        item = todo[i]
        if item is None:                         # E3 결과로 E4 입력 결정
            cand = {k: done[k]["summary"]["val_window_acc"][0] for k in ("E2_lstm_raw", "E3a_lstm_provided", "E3b_lstm_ours") if k in done}
            best = max(cand, key=cand.get)
            ds = {"E2_lstm_raw": "dataset", "E3a_lstm_provided": "dataset_provided", "E3b_lstm_ours": "dataset_ours"}[best]
            base = ["--model", "lstm", "--dataset", ds]
            todo[i + 1] = ("E4a_mirror", f"E3 최선 입력({ds}) + 좌우 반전", base + ["--mirror"])
            todo[i + 2] = ("E4b_mirror_reg", "E4a + 드롭아웃·weight decay·early stopping",
                           base + ["--mirror", "--dropout", "0.3", "--weight-decay", "1e-4", "--patience", "8"])
            print(f"→ E4 입력: {ds} (E2/E3 중 val 정확도 최고: {best})")
            i += 1
            continue
        tag, desc, args = item
        rows = [run(tag, args, s, extra, a.epochs, a.data_dir, res_dir) for s in SEEDS]
        done[tag] = dict(desc=desc, args=args, seeds=SEEDS, runs=rows, summary=summarize(rows))
        sm = done[tag]["summary"]
        print(f"{tag:18s} test video {sm['test_video_acc'][0]:.3f}±{sm['test_video_acc'][1]:.3f} | "
              f"test window {sm['test_window_acc'][0]:.3f}±{sm['test_window_acc'][1]:.3f} | val window {sm['val_window_acc'][0]:.3f}")
        json.dump(done, open(jpath, "w"), indent=1, ensure_ascii=False)
        i += 1

    md = ["| 실험 | 바꾼 것 | test 영상 정확도 | test 윈도우 정확도 | val 윈도우 정확도 | best epoch |", "|---|---|---|---|---|---|"]
    for tag, d in done.items():
        sm = d["summary"]
        md.append(f"| {tag} | {d['desc']} | " + " | ".join(f"{sm[k][0]:.3f} ± {sm[k][1]:.3f}" if k != "best_epoch"
                                                              else f"{sm[k][0]:.1f}" for k in KEYS) + " |")
    md.append(f"\n시드 {SEEDS} 평균 ± 표준편차. 입력 선택(E4)은 val 정확도로만 결정 (테스트는 마지막 평가에만 사용).")
    (res_dir / "experiments.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
