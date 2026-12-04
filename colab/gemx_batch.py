"""GEM-X(NVIDIA, SOMA 77관절 몸 모델)로 영상마다 3D 관절을 구해 npz로 저장한다 (docs/mocap_gemx.md)

GVHMR용 gvhmr_batch.py와 같은 역할이다. 출력 npz는 GVHMR npz와 같은 이름을 써서 s17·s22가 그대로 읽게 한다.
  joints_incam  (T,77,3) 카메라 좌표 [m] (OpenCV: x 오른쪽, y 아래, z 앞)
  joints_global (T,77,3) 세계 좌표 [m] (GEM-X 출력 그대로. 중력 방향에 맞춘 y 위)
  joint_names (77,), K (3,3), src_frames (T,) 원본 영상의 프레임 번호, src_fps, step, n_src_frames, size (w,h)
  incam_/global_ body_pose (T,76,3), global_orient (T,3), transl (T,3) 축-각 회전과 루트 이동, identity_coeffs, scale_params
  seconds (영상 하나 처리 시간, 다시 쓰기 제외, GEM-X가 영상마다 모델을 새로 읽는 시간 포함), peak_vram_gb, filled_frames (사람 상자를 보간으로 채운 프레임 수)

영상 다시 쓰기: gvhmr_batch.py의 rewrite_video와 같은 방법. OpenCV로 읽고 45fps 이상이면 두 프레임마다 하나만, libx264 crf 17, 30fps.
  그래서 src_frames가 s16의 MediaPipe 추출(--step 2)과 1:1로 맞는다. GEM-X는 이것을 다시 30fps로 맞추는데(ffmpeg fps=30),
  이미 30fps라 프레임 수가 같아야 한다. 다르면 그 영상은 저장하지 않고 멈춘다.
카메라: 고정 (camera.mode = static). 초점거리는 GEM-X 기본값(화면 대각선 길이, GVHMR과 같음).

사용 (GEM-X 저장소 폴더에서, GEM-X 가상환경으로):
  python gemx_batch.py --videos ../ActionRecognition-Final/data/gt_aist/videos --out ../ActionRecognition-Final/data/gemx_out/aist
  --only 이름 일부, --overwrite
  발차기 영상(실험 E): --recursive 를 주면 <videos> 아래 폴더까지 찾고 <out> 아래에 같은 폴더 구조로 저장한다
    (예: <videos>/train/front_kick/x.mp4 → <out>/train/front_kick/x.npz). --skip 이름에 이 글자가 든 영상은 건너뜀.
    python gemx_batch.py --videos <MoCap/videos> --out ../ActionRecognition-Final/data/gemx_out --recursive --skip vFVL81miTgQ ...
필요: weights/ (body_s240000.ckpt, vitpose.pth, motion_native77_e774_s292175.ckpt, motion_stats_raw.npz, body_video_native77.yaml,
      yolox_humanart.onnx), assets/soma/ (SOMA-X v0.3.3 SOMA_neutral.npz, SOMA_template_rig.usda, SOMA_procedural_transforms.json),
      ffmpeg (PATH)
"""
import argparse
import csv
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch

WORLD_TO_YUP = None   # GEM-X 세계 좌표를 y 위로 돌리는 3x3 행렬. 첫 영상에서 확인해 보니 이미 y 위(머리−발 = +1.2m in y)라 None(그대로)


def rewrite_video(src, dst):
    """gvhmr_batch.rewrite_video와 같은 프레임 선택. 반환: 쓴 프레임 번호, 원래 fps, 원래 프레임 수, step, (w, h)"""
    import imageio_ffmpeg
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / 30.0))) if fps >= 45 else 1
    used, i, size, writer = [], 0, None, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            if writer is None:
                size = (frame.shape[1], frame.shape[0])
                writer = imageio_ffmpeg.write_frames(str(dst), size, fps=30, codec="libx264", pix_fmt_out="yuv420p",
                                                     macro_block_size=1, output_params=["-crf", "17"])
                writer.send(None)
            writer.send(np.ascontiguousarray(frame[:, :, ::-1]))
            used.append(i)
        i += 1
    cap.release()
    if writer is not None:
        writer.close()
    return np.asarray(used), fps, i, step, size


def to_np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def joints_of(geometry, params):
    """SOMA 파라미터 (B=1) → (T,77,3) 관절 위치"""
    return to_np(geometry(params)["joints"][0]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="gemx_work", help="다시 쓴 영상을 잠깐 두는 폴더")
    ap.add_argument("--config", default="weights/body_video_native77.yaml")
    ap.add_argument("--soma-assets", default="assets/soma")
    ap.add_argument("--only", default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--recursive", action="store_true", help="E: 아래 폴더까지 찾고 같은 폴더 구조로 저장 (주지 않으면 한 폴더만)")
    ap.add_argument("--skip", nargs="*", default=[], help="E: 이름에 이 글자가 든 영상은 건너뜀 (sources.csv use=no)")
    a = ap.parse_args()

    from gem.inference.body_video import load_body_video_config, run_body_video
    from gem.motion.frontend.joint_sets import SOMA77_JOINT_NAMES
    from gem.motion.geometry import MotionGeometry

    config = load_body_video_config(a.config)
    config.setdefault("camera", {})["mode"] = "static"
    geometry = MotionGeometry(a.soma_assets, device="cuda", apply_correctives=False)
    out_dir, work = Path(a.out), Path(a.work)
    out_dir.mkdir(parents=True, exist_ok=True)
    videos = sorted(Path(a.videos).rglob("*.mp4") if a.recursive else Path(a.videos).glob("*.mp4"))
    if a.only:
        videos = [v for v in videos if a.only in v.name]
    videos = [v for v in videos if not any(k in v.name for k in a.skip)]
    log_path = out_dir / "log.csv"
    new_log = not log_path.exists()
    log = open(log_path, "a", newline="", encoding="utf-8")
    w = csv.writer(log)
    if new_log:
        w.writerow(["video", "frames", "src_fps", "step", "width", "height", "seconds", "sec_per_frame", "peak_vram_gb", "filled_frames", "gpu"])
    gpu = torch.cuda.get_device_name(0)
    for v in videos:
        dst = out_dir / (v.relative_to(a.videos).with_suffix(".npz") if a.recursive else Path(v.stem + ".npz"))
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and not a.overwrite:
            print(f"[skip] {v.name}")
            continue
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        clip = work / "clip.mp4"
        src_frames, fps, n_src, step, size = rewrite_video(v, clip)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        r = run_body_video(clip, config, device="cuda")
        p_cam, p_glob = r["pred_soma_params_incam"], r["pred_soma_params_global"]
        J_cam, J_glob = joints_of(geometry, p_cam), joints_of(geometry, p_glob)
        torch.cuda.synchronize()
        sec = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 1e9
        T = len(J_cam)
        if T != len(src_frames):
            raise SystemExit(f"{v.name}: GEM-X 프레임 {T}개, 다시 쓴 영상 {len(src_frames)}개. 1:1이 아니라 멈춤")
        if WORLD_TO_YUP is not None:
            J_glob = J_glob @ np.asarray(WORLD_TO_YUP, np.float32).T
        K = to_np(r["conditions"]["K_fullimg"]).reshape(-1, 3, 3)
        assert np.allclose(K, K[0]), "프레임마다 K가 다름"
        K = K[0]                                                       # 고정 카메라라 모든 프레임이 같다
        obs = r.get("tracking", {}).get("observed_primary")
        n_filled = int((~np.asarray(to_np(obs), bool)).sum()) if obs is not None else -1
        save = dict(joints_incam=J_cam, joints_global=J_glob, joint_names=np.asarray(SOMA77_JOINT_NAMES), K=K.astype(np.float32),
                    src_frames=src_frames, src_fps=float(fps), step=int(step), n_src_frames=int(n_src), size=np.asarray(size),
                    seconds=float(sec), peak_vram_gb=float(peak), filled_frames=n_filled, world_to_yup=np.asarray(WORLD_TO_YUP if WORLD_TO_YUP is not None else np.eye(3)))
        for tag, p in (("incam", p_cam), ("global", p_glob)):
            for k in ("body_pose", "global_orient", "transl", "identity_coeffs", "scale_params"):
                if k in p:
                    x = to_np(p[k])
                    save[f"{tag}_{k}"] = (x[0] if x.ndim >= 2 and x.shape[0] == 1 else x).astype(np.float32)
        np.savez_compressed(dst, **save)
        w.writerow([str(v.relative_to(a.videos)) if a.recursive else v.name, T, round(fps, 3), step, size[0], size[1], round(sec, 1), round(sec / T, 4), round(peak, 2), n_filled, gpu])
        log.flush()
        print(f"[ok] {v.name}: {T} frames, {sec:.0f}s ({sec / T:.3f} s/frame), 피크 VRAM {peak:.1f}GB", flush=True)
    log.close()
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
