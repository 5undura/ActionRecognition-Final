"""
[40단계] c02~c09 영상을 GEM-X와 GVHMR로 돌린다 (docs/mocap/mocap_views.md)

colab/gemx_batch.py, colab/gvhmr_batch.py는 고치지 않고 카메라마다 그대로 부른다. 두 추정기를 동시에 돌린다(GPU 하나, VRAM 32GB 안).
두 batch 스크립트 모두 이미 있는 npz는 건너뛰므로, 끊기면 같은 명령을 다시 실행하면 이어서 한다.
  GEM-X: data/gemx_out/aist_views/c0X/  (gemx_batch.py 기본 설정, 고정 카메라)
  GVHMR: data/gvhmr_out/aist_views/c0X/ (gvhmr_batch.py 기본 설정, 고정 카메라)
카메라마다 시작·끝 시각을 data/<추정기>_out/aist_views/times.csv 에 적는다.
사용 (저장소 scripts 폴더에서, 어떤 파이썬이든):
  python s40_run_views.py --gemx-root C:/3DMoCap/GEM-X --gvhmr-root C:/3DMoCap/GVHMR
"""
import argparse
import os
import subprocess
import threading
import time
from pathlib import Path

from common import DATA_DIR

CAMS = [f"c0{i}" for i in range(2, 10)]
REPO = Path(__file__).resolve().parents[1]


def run_loop(name, cmd_of, cwd, env, out_root, cams, log_dir):
    out_root.mkdir(parents=True, exist_ok=True)
    times = out_root / "times.csv"
    for cam in cams:
        t0 = time.strftime("%H:%M:%S")
        s = time.time()
        with open(log_dir / f"{name}_{cam}.log", "a", encoding="utf-8") as log:
            rc = subprocess.call(cmd_of(cam), cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
        with open(times, "a", encoding="utf-8") as f:
            f.write(f"{cam},{t0},{time.strftime('%H:%M:%S')},{time.time() - s:.0f},{rc}\n")
        print(f"[{name}] {cam} 끝 rc={rc} {time.time() - s:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gemx-root", required=True)
    ap.add_argument("--gvhmr-root", required=True)
    ap.add_argument("--gemx-python", default=None, help="기본: <gemx-root>/../gemx_env/Scripts/python.exe")
    ap.add_argument("--gvhmr-python", default=None, help="기본: <gvhmr-root>/../gvhmr_env/Scripts/python.exe")
    ap.add_argument("--cams", nargs="*", default=CAMS)
    ap.add_argument("--only", choices=["gemx", "gvhmr"], default=None)
    ap.add_argument("--log-dir", default=None)
    a = ap.parse_args()
    gx_root, gv_root = Path(a.gemx_root), Path(a.gvhmr_root)
    gx_py = a.gemx_python or str(gx_root.parent / "gemx_env" / "Scripts" / "python.exe")
    gv_py = a.gvhmr_python or str(gv_root.parent / "gvhmr_env" / "Scripts" / "python.exe")
    vids = DATA_DIR / "gt_aist" / "videos_views"
    log_dir = Path(a.log_dir) if a.log_dir else DATA_DIR.parent / "logs_views"
    log_dir.mkdir(parents=True, exist_ok=True)

    gx_env = dict(os.environ, TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0", PYTHONUTF8="1")
    gx_env["PATH"] = str(Path(gx_py).parent) + os.pathsep + gx_env["PATH"]           # ffmpeg.exe가 gemx_env/Scripts에 있음
    gv_env = dict(os.environ, TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1", PYTHONUTF8="1")
    gx_out, gv_out = DATA_DIR / "gemx_out" / "aist_views", DATA_DIR / "gvhmr_out" / "aist_views"
    gemx = lambda cam: [gx_py, "-W", "ignore", str(REPO / "colab" / "gemx_batch.py"), "--videos", str(vids / cam),   # noqa: E731
                        "--out", str(gx_out / cam), "--work", str(gx_root.parent / "gemx_work"), "--only", f"_{cam}_"]
    gvhmr = lambda cam: [gv_py, "-W", "ignore", str(gv_root / "gvhmr_batch.py"), "--videos", str(vids / cam),        # noqa: E731
                         "--out", str(gv_out / cam), "--work", str(gv_root.parent / "gvhmr_work")]
    if not (gv_root / "gvhmr_batch.py").exists():                                      # gvhmr_batch.py는 GVHMR 폴더에서 돌아야 함
        import shutil
        shutil.copy2(REPO / "colab" / "gvhmr_batch.py", gv_root / "gvhmr_batch.py")
    threads = []
    if a.only in (None, "gemx"):
        threads.append(threading.Thread(target=run_loop, args=("gemx", gemx, gx_root, gx_env, gx_out, a.cams, log_dir)))
    if a.only in (None, "gvhmr"):
        threads.append(threading.Thread(target=run_loop, args=("gvhmr", gvhmr, gv_root, gv_env, gv_out, a.cams, log_dir)))
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
