"""
태권도 데이터셋(2026-12-09)으로 GPU가 필요한 실험을 한 번에 다시 돌린다 (실습실 윈도우 PC, docs/gpu_rerun_all.md)
계획: docs/rerun_taekwondo.md

단계 (--steps 로 일부만 고를 수 있음, 끊기면 같은 명령을 다시 실행하면 끝난 것은 대부분 건너뜀)
  videos : sources.csv의 영상 구간 받기 (s0_download_sources.py, use=no 는 건너뜀)
  data   : s2 (원본 좌표), k2 (Kimodo 합성 변환), z0 (화면 2D 윈도우)
  z      : 예전 Z GPU 결과(Z*_g, Zc*_g)를 지우고 z_run_all.py (시드 42~54), --combo (시드 55~64), z_compare.py
           합친 설정(Zc)은 계획대로 Z1과 Z7이 둘 다 채택일 때만 판정에 쓴다. 다시 오가지 않게 미리 돌려 둔다
  stage  : 추정기 입력용으로 쓰는 영상만 data/kick_videos/{train,test}/<클래스>/ 에 복사
  gemx   : GEM-X (colab/gemx_batch.py --recursive --chunk-sec 60) → data/gemx_out/{train,test}
  gvhmr  : GVHMR (colab/gvhmr_batch.py) → data/gvhmr_out/{train,test}
  convert: s28 --kicks, s18 → data/*_keypoints_gemx, *_keypoints_hmr, 그다음 s2 --source gemx, hmr
  cv     : 같은 PC 기준(E0_S_*)과 GEM-X 입력(E_H*), GVHMR 입력(T_H*) 교차검증 (시드 10 × 겹 배정 3), 짝 비교
  mb     : (선택) Z9 MotionBERT. data/motionbert 를 먼저 준비해야 함 (docs/gpu_run_z.md 4절)

사용 (저장소 scripts 폴더에서, 저장소 가상환경으로):
  python gpu_rerun_all.py
  python gpu_rerun_all.py --steps gemx gvhmr convert cv
  python gpu_rerun_all.py --root C:/3DMoCap      (GEM-X, GVHMR, gemx_env, gvhmr_env 가 있는 폴더, 기본 C:/3DMoCap)
"""
import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from common import DATA_DIR, RESULTS_DIR

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
CV = RESULTS_DIR / "cv"
STEPS = ["videos", "data", "z", "stage", "gemx", "gvhmr", "convert", "cv"]
SPLIT_SRC = {"train": "raw_videos", "test": "test_videos"}
# (기준, GEM-X, GVHMR) — 옵션은 results/cv/<tag>.json 의 args 를 그대로 쓰고 장치만 cuda
CV_TAGS = ["E0_S_R0_mlp", "E0_S_R7_cnn", "E0_S_K1_synth",
           "E_H1_mlp_gemx", "E_H2_cnn_gemx", "E_H3_cnn_gemx_synth",
           "T_H1_mlp_hmr", "T_H2_cnn_hmr", "T_H3_cnn_hmr_synth"]
PAIRS = {"E_compare": ["E0_S_R0_mlp:E_H1_mlp_gemx", "E0_S_R7_cnn:E_H2_cnn_gemx", "E0_S_K1_synth:E_H3_cnn_gemx_synth"],
         "T_compare": ["E0_S_R0_mlp:T_H1_mlp_hmr", "E0_S_R7_cnn:T_H2_cnn_hmr", "E0_S_K1_synth:T_H3_cnn_hmr_synth"]}


def sh(cmd, cwd=HERE, log=None, env=None):
    print(">", " ".join(str(c) for c in cmd), flush=True)
    t0 = time.time()
    if log:
        with open(log, "w", encoding="utf-8") as f:
            rc = subprocess.call([str(c) for c in cmd], cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env=env)
    else:
        rc = subprocess.call([str(c) for c in cmd], cwd=cwd, env=env)
    print(f"  {'끝' if rc == 0 else '실패 rc=' + str(rc)} ({(time.time() - t0) / 60:.1f}분)", flush=True)
    if rc:
        raise SystemExit(f"멈춤: {cmd}")


def py(*args, **kw):
    sh([sys.executable, *args], **kw)


def step_videos(a):
    py("s0_download_sources.py")


def step_data(a):
    py("s2_build_dataset.py", "--source", "raw")
    py("k2_kimodo_to_mediapipe.py", "--src", "../data/kimodo_raw", "--dst", "../data/synth_keypoints", "--yaw", "0", "30", "-30", "--noise")
    py("z0_build_img.py")


def step_z(a):
    marker = CV / "z_g_rerun_started.txt"
    if not marker.exists():   # 예전 데이터의 GPU 결과를 지운다 (git 기록에는 남아 있음). 두 번째 실행부터는 이어서 함
        for p in glob.glob(str(CV / "Z*_g*")):
            os.remove(p)
        marker.write_text(time.strftime("%Y-%m-%d %H:%M"))
    py("z_run_all.py")
    py("z_run_all.py", "--combo")
    py("z_compare.py", "--suffix", "_g")


def step_mb(a):
    py("z_run_all.py", "--motionbert", "--only", "Z9")
    py("z_compare.py", "--suffix", "_g")


def used_clips():
    rows = [r for r in csv.DictReader(open(REPO / "sources.csv", encoding="utf-8"))
            if r.get("use", "yes") != "no" and r["end_s"] and r["split"] in SPLIT_SRC]
    for r in rows:
        tag = f"{r['video_id']}_{float(r['start_s'] or 0):g}-{float(r['end_s'])}"
        yield r["split"], r["class"], DATA_DIR / SPLIT_SRC[r["split"]] / r["class"] / f"{tag}.mp4"


def step_stage(a):
    n = 0
    for split, cls, src in used_clips():
        if not src.exists():
            raise SystemExit(f"영상 없음: {src} (먼저 --steps videos)")
        dst = DATA_DIR / "kick_videos" / split / cls / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(src, dst)
        n += 1
    print(f"추정기 입력 영상 {n}개: {DATA_DIR / 'kick_videos'}")


def env_py(root, name):
    p = Path(root) / f"{name}_env" / "Scripts" / "python.exe"
    if not p.exists():
        p = Path(root) / f"{name}_env" / "bin" / "python"
    if not p.exists():
        raise SystemExit(f"{name} 가상환경을 찾지 못함: {p}. --root 를 확인할 것")
    return p


def step_gemx(a):
    sh([env_py(a.root, "gemx"), REPO / "colab" / "gemx_batch.py", "--videos", DATA_DIR / "kick_videos",
        "--out", DATA_DIR / "gemx_out", "--recursive", "--chunk-sec", "60"], cwd=Path(a.root) / "GEM-X")


def step_gvhmr(a):
    sh([env_py(a.root, "gvhmr"), REPO / "colab" / "gvhmr_batch.py", "--videos", DATA_DIR / "kick_videos",
        "--out", DATA_DIR / "gvhmr_out"], cwd=Path(a.root) / "GVHMR")


def step_convert(a):
    py("s28_gemx_to_mediapipe.py", "--kicks")
    py("s18_hmr_to_mediapipe.py")
    py("s2_build_dataset.py", "--source", "gemx")
    py("s2_build_dataset.py", "--source", "hmr")


def step_cv(a):
    from rerun_cpu import to_cli
    plan = [(t, json.load(open(CV / f"{t}.json", encoding="utf-8"))["args"]) for t in CV_TAGS]
    done_file = CV / "gpu_rerun_done.txt"
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    for tag, args in plan:
        if tag in done:
            print(f"{tag}: 이미 끝남")
            continue
        cmd = to_cli(tag, args) + ["--device", "cuda"]
        sh(cmd, log=CV / f"{tag}.log")
        with open(done_file, "a") as f:
            f.write(tag + "\n")
    for out, pairs in PAIRS.items():
        py("s20_seed_compare.py", "--out", out, "--pairs", *pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", choices=STEPS + ["mb"], default=STEPS)
    ap.add_argument("--root", default="C:/3DMoCap")
    a = ap.parse_args()
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA를 못 찾음 (GPU용 torch 설치 확인)")
    print("GPU:", torch.cuda.get_device_name(0), "torch", torch.__version__)
    for s in STEPS + ["mb"]:
        if s in a.steps:
            print(f"\n===== {s} =====", flush=True)
            globals()[f"step_{s}"](a)
    print("\n전부 끝. docs/gpu_rerun_all.md 의 '결과 올리기'를 할 것")


if __name__ == "__main__":
    main()
