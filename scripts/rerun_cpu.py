"""
태권도 영상만으로 데이터셋을 다시 만든 뒤 (2026-12-09), CPU로 돌릴 수 있는 교차검증 실험을 같은 설정으로 전부 다시 돌린다.
계획과 판단 규칙: docs/rerun_taekwondo.md

하는 일
  1. 데이터셋 다시 만들기: 후처리 입력(s1b), 좌우 보정 입력(s1c), s2 (raw, ours, swapfix, 윈도우 45·60), 화면 2D 윈도우(z0)
  2. results/cv/<tag>.json 에 저장돼 있던 옵션(args)을 그대로 읽어서 s6_cv.py를 다시 실행 (결과 파일을 덮어씀. 옛 결과는 git 기록에 남아 있음)
     OMP_NUM_THREADS=1 로 여러 개를 동시에 돌린다
  3. 앙상블 결과(ZF_ens_s, Z7_ens_s)를 다시 계산
끝난 실험은 results/cv/rerun_done.txt 에 적어서, 중간에 멈춰도 다시 실행하면 이어서 한다.

사용: python rerun_cpu.py                 (전부)
      python rerun_cpu.py --skip-data     (데이터셋은 이미 만든 경우)
      python rerun_cpu.py --only R0_mlp_raw R7_cnn_raw
      python rerun_cpu.py --skip-data --device cuda --jobs 1 --only G_stgcn_s ...   (GPU 컴퓨터에서, ST-GCN·Transformer는 CPU로 너무 느림)
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import RESULTS_DIR

HERE = Path(__file__).resolve().parent
CV = RESULTS_DIR / "cv"
DONE = CV / "rerun_done.txt"

# 보고서에 나오는 CPU 실험. 시간이 오래 걸리는 시드 10개짜리(G_, S_)는 뒤에 둔다
TAGS = """
R0_mlp_raw R7_cnn_raw K1_synth_all
R1_mlp_ours R2_mlp_raw_idle R3_mlp_ours_idle R4_cnn_ours R5_cnn_ours_idle R6_cnn_raw_idle R8_lstm_raw
T1_lr3e-4 T2_wd T3_ls T4_cw T5_leg T6_ep20 T7_ep5 T8_mirror
K2_synth_round K3_synth_clean K4_synth_more R05_synth_ratio R10_synth_ratio R15_synth_ratio
N1_k1_mirror N2_k1_normalize N3_k1_kickfilter N4_k1_epoch1 L45_k1_seq45 L60_k1_seq60
V1_speed_all V2_speed_synth V3_speed_real V4_speed_synth_fr V5_speed_all_fr
W1_swapfix_kimodo W2_swapfix_cnn W3_swapfix_mlp
Z0_s Z1_s Z2_s Z3_s Z4_s Z5_s Z6_s Z7b_s Z7v_s ZR_s Zcb_s Zcv_s
S_R0_mlp S_R7_cnn S_K1_synth
G_stgcn_s G_stgcn_l G_stgcn_synth G_tf_s G_tf_l G_tf_synth
""".split()

# 2차 (2026-12-10): 1차에서 빠뜨린 예전 실험. 설정은 그대로, 데이터만 새 태권도 데이터
OLD_TAGS = """
D1_mlp_raw D2_lstm_raw D3_lstm_ours D4_mlp_ours
B0_mlp_ours_coords_std B1_mlp_ours_angles B1s_mlp_ours_angles_std B2_mlp_ours_both B2s_mlp_ours_both_std
E5_mlp_ours_kick E5b_mlp_ours_kick_ep35 E9_v1 E9_v2 E9_v3
S1b_after_clean A1_more_videos A2_more_videos_std A3_mlp_raw_18
F0_raw_17 F0o_ours_17 F1_raw_kick F1o_ours_kick
G0_raw G0_ours G1_raw_idle G1_ours_idle G2_ours_leg G2_ours_idle_leg G2m_ours_mirror G2m_ours_idle_mirror
G4_cnn G4_cnn_idle G4_cnn_idle_leg G4_lstm_idle G5_cnn_idle_mirror G5_cnn_idle_raw G5_cnn_idle_t03 G5_cnn_idle_t05
H0_mlp_raw H0_mlp_ours H1_mlp_ours_idle H2_cnn_ours H3_cnn_ours_idle H4_cnn_raw_idle H5_mlp_raw_idle H6_cnn_ours_idle_mirror
A2_mlp A2_cnn A2_k1
Z0_sj Z1_sj Z7b_sj Z7v_sj
""".split()

SKIP_KEYS = {"tag", "data_dir", "results_dir", "device"}


def to_cli(tag, args):
    cmd = [sys.executable, "s6_cv.py", "--tag", tag]
    for k, v in args.items():
        if k in SKIP_KEYS or v is None or v is False:
            continue
        flag = "--" + k.replace("_", "-")
        if v is True:
            cmd.append(flag)
        elif isinstance(v, list):
            cmd += [flag] + [str(x) for x in v]
        else:
            cmd += [flag, str(v)]
    return cmd


def run(cmd, log):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    t0 = time.time()
    with open(log, "w") as f:
        r = subprocess.run(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT, env=env)
    return r.returncode, time.time() - t0


def build_data():
    steps = [["s1b_postprocess.py"], ["s1c_swapfix.py"],
             ["s2_build_dataset.py", "--source", "raw"], ["s2_build_dataset.py", "--source", "ours"],
             ["s2_build_dataset.py", "--source", "swapfix"],
             ["s2_build_dataset.py", "--source", "raw", "--seq", "45"], ["s2_build_dataset.py", "--source", "raw", "--seq", "60"],
             ["z0_build_img.py"]]
    for s in steps:
        print("[data]", " ".join(s), flush=True)
        r = subprocess.run([sys.executable] + s, cwd=HERE)
        if r.returncode:
            raise SystemExit(f"실패: {s}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-data", action="store_true")
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--set", choices=["first", "old"], default="first", help="old = 2차 재실행 목록")
    a = ap.parse_args()
    if not a.skip_data:
        build_data()
    # 옵션은 실행 전에 한꺼번에 읽어 둔다 (실행이 json을 덮어쓰므로)
    plan = []
    done = set(DONE.read_text().split()) if DONE.exists() else set()
    for tag in (a.only or (OLD_TAGS if a.set == "old" else TAGS)):
        if tag in done:
            print("[skip]", tag)
            continue
        args = json.load(open(CV / f"{tag}.json"))["args"]
        plan.append((tag, to_cli(tag, args) + ["--device", a.device]))

    def job(item):
        tag, cmd = item
        code, sec = run(cmd, CV / f"{tag}.rerun.log")
        msg = f"[{'ok' if code == 0 else 'FAIL'}] {tag} {sec/60:.1f}분"
        print(msg, flush=True)
        if code == 0:
            with open(DONE, "a") as f:
                f.write(tag + "\n")
        return code

    with ThreadPoolExecutor(a.jobs) as ex:
        codes = list(ex.map(job, plan))
    if a.only or a.set == "old":
        print("실패:", sum(c != 0 for c in codes))
        return
    for out, tags in (("ZF_ens_s", ["Z1_s", "Zcb_s", "Zcv_s"]), ("Z7_ens_s", ["Z0_s", "Z7b_s", "Z7v_s"])):
        subprocess.run([sys.executable, "z_ens_cv.py", "--out", out, "--tags"] + tags, cwd=HERE)
    print("실패:", sum(c != 0 for c in codes))


if __name__ == "__main__":
    main()
