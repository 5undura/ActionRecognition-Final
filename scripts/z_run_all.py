"""
[Z] 계획(docs/plans/plan_accuracy_z.md)의 교차검증을 한 번에 돌린다. GPU 컴퓨터용 (docs/plans/gpu_run_z.md).
시드 42~54 × 겹 배정 3 = 39번씩. 고르기(42~44)와 판정(45~54)은 z_compare.py 가 시드로 나눠서 본다.

사용: python z_run_all.py                      # GPU, 결정적 실행
      python z_run_all.py --motionbert          # Z9 도 (data/motionbert 준비 후)
      python z_run_all.py --only Z5 Z6          # 일부만
      python z_run_all.py --combo               # Z1·Z7 둘 다 채택이면 합친 설정 (시드 55~64)
결과: results/cv/<이름>_g.json, <이름>_g_runs.npz, <이름>_g.log
"""
import argparse
import subprocess
import sys
from pathlib import Path

SEEDS = [str(s) for s in range(42, 55)]
CONFIGS = [
    ("Z0", "[Z0] 기준 K1", []),
    ("Z1", "[Z1] 깊이(z) 빼기", ["--input", "xy"]),
    ("Z2", "[Z2] 화면 2D + visibility", ["--input", "img"]),
    ("Z3", "[Z3] world + 화면 2D", ["--input", "world_img"]),
    ("Z4", "[Z4] 좌표 + 각도 특징", ["--features", "both"]),
    ("Z5", "[Z5] mixup 0.2", ["--mixup", "0.2"]),
    ("Z6", "[Z6] 시간 자르기·늘리기", ["--crop-aug"]),
    ("Z7b", "[Z7] 뼈 벡터 입력 (앙상블용)", ["--input", "bone"]),
    ("Z7v", "[Z7] 속도 입력 (앙상블용)", ["--input", "vel"]),
    ("ZR", "[ZR] 윈도우 단위 무작위 5겹 (보고서용)", ["--random-split"]),
]
# 합친 설정 (Z1과 Z7이 둘 다 판정을 통과했을 때만, 시드 55~64): 깊이를 뺀 관절·뼈·속도 앙상블과 같은 시드의 기준
COMBO = [("Zc0", "[Zc] 기준 K1 (시드 55~64)", []),
         ("Zcj", "[Zc] 깊이 뺀 관절", ["--input", "xy"]),
         ("Zcb", "[Zc] 깊이 뺀 뼈", ["--input", "bone", "--drop-z"]),
         ("Zcv", "[Zc] 깊이 뺀 속도", ["--input", "vel", "--drop-z"])]
COMBO_SEEDS = [str(s) for s in range(55, 65)]
MB = ("Z9", "[Z9] MotionBERT 고정 인코더 + MLP", ["--input", "motionbert", "--model", "mlp"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--motionbert", action="store_true")
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--combo", action="store_true", help="합친 설정만 돌림 (z_compare.py 에서 Z1·Z7 둘 다 채택일 때)")
    ap.add_argument("--suffix", default="_g")
    a = ap.parse_args()
    cfgs = COMBO if a.combo else CONFIGS + ([MB] if a.motionbert else [])
    if a.only:
        cfgs = [c for c in cfgs if c[0] in a.only]
    out = Path(__file__).resolve().parent.parent / "results" / "cv"
    out.mkdir(parents=True, exist_ok=True)
    for name, desc, extra in cfgs:
        tag = name + a.suffix
        if (out / f"{tag}.json").exists():
            print(f"{tag}: 이미 있음, 건너뜀")
            continue
        cmd = [sys.executable, "s6_cv.py", "--tag", tag, "--desc", desc, "--model", "cnn", "--dataset", "dataset",
               "--synth", "synth_keypoints", "--fold-repeats", "3", "--seeds", *(COMBO_SEEDS if a.combo else SEEDS), "--save-run-preds",
               "--device", a.device, "--deterministic", *extra]
        print(" ".join(cmd), flush=True)
        with open(out / f"{tag}.log", "w", encoding="utf-8") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=Path(__file__).resolve().parent)
        print(f"{tag}: {'끝' if r.returncode == 0 else '실패 (로그 확인)'}", flush=True)


if __name__ == "__main__":
    main()
