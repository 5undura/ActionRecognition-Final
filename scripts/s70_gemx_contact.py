"""
[70단계, 사후] GEM-X의 발 접촉 값(static_conf_logits)을 저장한다 (docs/mocap/mocap_foot_slide2.md)

GEM-X 동작 네트워크는 프레임마다 접촉 로짓 6개를 낸다. 순서는 왼발목, 왼발, 오른발목, 오른발, 왼손목, 오른손목이고
(GEM-X의 gem/motion/postprocess/api.py contact_logit_order), sigmoid를 하면 0~1 확률이 된다. GEM-X 기본 추론(run_body_video)은
이 값을 결과에 담아 주지만 colab/gemx_batch.py는 저장하지 않아서 기존 data/gemx_out에는 없다.
여기서는 gemx_batch.py를 고치지 않고 그 파일의 rewrite_video(영상 다시 쓰기, 프레임 고르기)와 joints_of를 import 해서
같은 영상을 다시 돌리고 접촉 값만 저장한다.

저장 함수 save_contact(dst, result, src_frames, ...)는 다른 스크립트가 import 해서 쓰게 따로 둔다.
  저장 키: static_conf_logits (T,6) float32, contact_names (6,), src_frames (T,) 원래 영상 프레임 번호, src_fps, step
  확인용(선택): check_joint_mm_mean, check_joint_mm_max = 다시 돌린 카메라 좌표 관절과 기존 data/gemx_out 관절의 거리
쓰는 곳: scripts/s70_foot_contact.py 의 gemx_contact (사후 비교 C2), scripts/s71_foot_slide2_eval.py

AIST++ 영상은 s16_gt_fetch_aist.download 로 저장소 밖 폴더에 받는다 (로그인 필요 없음). 영상은 git에 올리지 않는다.
사용 (GEM-X 저장소 폴더에서, GEM-X 가상환경으로):
  python <...>/scripts/s70_gemx_contact.py --set aist --videos <저장소 밖 폴더> [--check 3] [--only 이름]
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "colab"))

CONTACT_NAMES = ("left_ankle", "left_foot", "right_ankle", "right_foot", "left_wrist", "right_wrist")
SETS = {"aist": "aist_gt", "aist_new": "aist_gt_new", "aist_jump": "aist_gt_jump"}


def contact_logits_of(result):
    """GEM-X run_body_video 결과 → (T,6) 접촉 로짓 numpy"""
    x = result["static_conf_logits"]
    x = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
    x = x.reshape(-1, x.shape[-1]) if x.ndim == 3 else x
    if x.shape[-1] != len(CONTACT_NAMES):
        raise ValueError(f"접촉 로짓 모양이 다름: {x.shape}")
    return x.astype(np.float32)


def save_contact(dst, result, src_frames, src_fps, step, **extra):
    """접촉 로짓을 프레임 번호와 함께 npz로 저장한다. result는 GEM-X run_body_video 결과(또는 static_conf_logits가 든 dict)."""
    logits = contact_logits_of(result)
    if len(logits) != len(src_frames):
        raise ValueError(f"접촉 로짓 {len(logits)}프레임, 영상 {len(src_frames)}프레임")
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, static_conf_logits=logits, contact_names=np.asarray(CONTACT_NAMES), src_frames=np.asarray(src_frames),
                        src_fps=float(src_fps), step=int(step), **extra)
    return dst


def load_contact_prob(path):
    """저장한 파일 → (src_frames, 확률 (T,6))"""
    z = np.load(path)
    return z["src_frames"], 1.0 / (1.0 + np.exp(-z["static_conf_logits"].astype(np.float64)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="aist", choices=list(SETS))
    ap.add_argument("--videos", required=True, help="AIST++ 영상을 받을(또는 이미 있는) 폴더, 저장소 밖")
    ap.add_argument("--work", default="gemx_contact_work")
    ap.add_argument("--config", default="weights/body_video_native77.yaml")
    ap.add_argument("--soma-assets", default="assets/soma")
    ap.add_argument("--check", type=int, default=3, help="처음 몇 시퀀스에서 관절을 기존 data/gemx_out과 비교할지")
    ap.add_argument("--only", default=None)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    import torch
    from common import DATA_DIR
    from s16_gt_fetch_aist import CAMERA, VIDEO_URL, download
    from gemx_batch import joints_of, rewrite_video
    from gem.inference.body_video import load_body_video_config, run_body_video
    from gem.motion.geometry import MotionGeometry

    config = load_body_video_config(a.config)
    config.setdefault("camera", {})["mode"] = "static"                 # gemx_batch.py와 같은 설정
    geometry = MotionGeometry(a.soma_assets, device="cuda", apply_correctives=False)
    seqs = (DATA_DIR / SETS[a.set] / "subset.txt").read_text().split()
    if a.only:
        seqs = [s for s in seqs if a.only in s]
    out_dir, ref_dir = DATA_DIR / "gemx_contact" / a.set, DATA_DIR / "gemx_out" / a.set
    video_dir, work = Path(a.videos), Path(a.work)
    for i, seq in enumerate(seqs):
        name = seq.replace("cAll", CAMERA)
        dst = out_dir / f"{name}.npz"
        if dst.exists() and not a.overwrite:
            print(f"[skip] {name}", flush=True)
            continue
        video = video_dir / f"{name}.mp4"
        download(VIDEO_URL + video.name, video)
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        src_frames, fps, n_src, step, size = rewrite_video(video, work / "clip.mp4")
        t0 = time.time()
        r = run_body_video(work / "clip.mp4", config, device="cuda")
        sec = time.time() - t0
        extra = dict(seconds=sec, gpu=torch.cuda.get_device_name(0))
        if i < a.check and (ref_dir / f"{name}.npz").exists():
            ref = np.load(ref_dir / f"{name}.npz")
            J = joints_of(geometry, r["pred_soma_params_incam"])
            if np.array_equal(ref["src_frames"], src_frames):
                d = np.linalg.norm(J - ref["joints_incam"], axis=2) * 1000
                extra.update(check_joint_mm_mean=float(d.mean()), check_joint_mm_max=float(d.max()))
            else:
                extra.update(check_frames_differ=True)
        save_contact(dst, r, src_frames, fps, step, **extra)
        p = 1 / (1 + np.exp(-contact_logits_of(r)[:, :4]))
        msg = f"[ok] {name}: {len(src_frames)}프레임, {sec:.0f}s, 발 접촉 확률>0.5 비율 {(p > 0.5).mean():.2f}"
        if "check_joint_mm_mean" in extra:
            msg += f", 기존 관절과 거리 평균 {extra['check_joint_mm_mean']:.3f} 최대 {extra['check_joint_mm_max']:.3f}mm"
        print(msg, flush=True)
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
