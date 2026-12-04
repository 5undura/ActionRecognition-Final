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
  --chunk-sec 60: GEM-X는 한 번에 60초까지만 받는다. 이보다 긴 영상은 다시 쓴 30fps 영상을 60초 조각 여러 개로 나눠(조각끼리 10초 이상 겹침)
    따로 돌리고, 프레임마다 가운데가 가장 가까운 조각의 결과를 쓴다. 겹친 구간에서 두 조각의 카메라 좌표 관절 거리를 같이 저장한다(chunk_overlap_mm).
    joints_global은 조각마다 세계 좌표 원점이 달라서 이어 붙인 값의 연속성은 보장하지 않는다. 주지 않으면 지금처럼 60초 넘는 영상에서 멈춘다.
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


def run_chunks(clip, config, geometry, n, L, run_body_video, min_overlap=300):
    """n프레임(30fps) 영상을 L프레임 조각으로 나눠 돌리고 프레임마다 가운데가 가까운 조각의 결과를 고른다."""
    k = int(np.ceil((n - min_overlap) / (L - min_overlap)))
    starts = np.round(np.linspace(0, n - L, k)).astype(int)
    outs = []
    for s0 in starts:
        r = run_body_video(clip, config, device="cuda", start=s0 / 30.0, duration=L / 30.0)
        pc, pg = r["pred_soma_params_incam"], r["pred_soma_params_global"]
        jc, jg = joints_of(geometry, pc), joints_of(geometry, pg)
        if len(jc) != L:
            raise SystemExit(f"조각 {s0}: GEM-X 프레임 {len(jc)}개, 기대 {L}개. 1:1이 아니라 멈춤")
        outs.append((r, pc, pg, jc, jg))
    centers = starts + L / 2
    pick = np.argmin(np.abs(np.arange(n)[:, None] - centers[None]), axis=1)      # 프레임마다 고른 조각
    local = np.arange(n) - starts[pick]
    J_cam = np.stack([outs[c][3][i] for c, i in zip(pick, local)])
    J_glob = np.stack([outs[c][4][i] for c, i in zip(pick, local)])
    ov = []                                                                        # 이웃 조각이 겹친 프레임에서 카메라 좌표 관절 거리
    for c in range(k - 1):
        f = np.arange(starts[c + 1], starts[c] + L)
        ov.append(np.linalg.norm(outs[c][3][f - starts[c]] - outs[c + 1][3][f - starts[c + 1]], axis=2).mean(1) * 1000)
    Ks = [to_np(o[0]["conditions"]["K_fullimg"]).reshape(-1, 3, 3)[0] for o in outs]
    assert all(np.allclose(K, Ks[0]) for K in Ks), "조각마다 K가 다름"

    def merge(i):                                                                  # 프레임마다 있는 값은 고른 조각에서, 나머지는 첫 조각 값
        out = {}
        for key, x0 in outs[0][i].items():
            xs = [to_np(o[i][key]) for o in outs]
            x = xs[0]
            if x.ndim >= 2 and x.shape[0] == 1 and x.shape[1] == L:
                out[key] = np.stack([xs[c][0, j] for c, j in zip(pick, local)])[None]
            else:
                out[key] = x0
        return out

    p_cam, p_glob = merge(1), merge(2)
    obs = [o[0].get("tracking", {}).get("observed_primary") for o in outs]
    r = dict(conditions=outs[0][0]["conditions"])
    if all(x is not None for x in obs):
        r["tracking"] = {"observed_primary": np.array([np.asarray(to_np(obs[c]), bool).reshape(-1)[j] for c, j in zip(pick, local)])}
    info = dict(chunk_starts=starts, chunk_of_frame=pick.astype(np.int16), chunk_overlap_mm=np.concatenate(ov).astype(np.float32))
    return r, p_cam, p_glob, J_cam, J_glob, info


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
    ap.add_argument("--chunk-sec", type=float, default=None, help="E: 이보다 긴 영상은 겹치는 조각으로 나눠 돌림 (GEM-X 한도 60초)")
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
        n_clip = len(src_frames)
        L = int(round(a.chunk_sec * 30)) if a.chunk_sec else None
        if L is None or n_clip <= L:
            r = run_body_video(clip, config, device="cuda")
            p_cam, p_glob = r["pred_soma_params_incam"], r["pred_soma_params_global"]
            J_cam, J_glob = joints_of(geometry, p_cam), joints_of(geometry, p_glob)
            chunk_info = None
        else:
            r, p_cam, p_glob, J_cam, J_glob, chunk_info = run_chunks(clip, config, geometry, n_clip, L, run_body_video)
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
        if chunk_info is not None:
            save.update(chunk_info)
            print(f"  조각 {len(chunk_info['chunk_starts'])}개 (시작 프레임 {chunk_info['chunk_starts'].tolist()}), "
                  f"겹친 구간 관절 거리 중앙값 {np.median(chunk_info['chunk_overlap_mm']):.1f}mm", flush=True)
        np.savez_compressed(dst, **save)
        w.writerow([str(v.relative_to(a.videos)) if a.recursive else v.name, T, round(fps, 3), step, size[0], size[1], round(sec, 1), round(sec / T, 4), round(peak, 2), n_filled, gpu])
        log.flush()
        print(f"[ok] {v.name}: {T} frames, {sec:.0f}s ({sec / T:.3f} s/frame), 피크 VRAM {peak:.1f}GB", flush=True)
    log.close()
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
