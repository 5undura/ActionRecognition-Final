"""
영상 하나 → BVH. 마커 없는 RGB 모션 캡처를 한 명령으로 돌린다.

단계 (앞 단계 결과가 <out>/work 에 있으면 건너뛴다. --overwrite 로 다시)
  1. mediapipe : MediaPipe Pose로 2D 관절 (scripts/s16_gt_fetch_aist.extract, GEM-X와 같은 프레임 고르기: 45fps 이상이면 두 프레임마다 하나)
  2. track     : 사람 검출·추적 후 MediaPipe와 가장 많이 겹치는 사람을 고르고 빈 구간을 잇는다 (scripts/s60_person_track.py --rule mp --stitch)
  3. gemx      : GEM-X로 SOMA 77관절 3D (colab/gemx_batch.py --boxes-from, --save-contact, 50초 넘으면 조각으로 나누고 이어 맞추며 몸 크기는 첫 조각 값)
  4. bg        : 배경 움직임(카메라 움직임)을 프레임마다 잰다 (scripts/s83_bg_motion.py, 사람 상자 밖 SIFT 호모그래피, GPU 필요 없음).
                --no-select 면 사람 상자 대신 MediaPipe 몸 상자. 디딤 판정 --cam-contact m1~m3 이 쓴다
  5. post      : 높이 복원, 공중 판정, 디딤 판정, 발 미끄러짐 보정, BVH 쓰기 (mocap/postprocess.py)
1~3은 GEM-X 가상환경(파이썬, PyTorch, CUDA)이 필요하고 GEM-X 저장소 폴더에서 돌린다. 4는 OpenCV, 5는 numpy만 있으면 된다.

사용
  전체 (GPU 컴퓨터):
    python mocap/run.py 영상.mp4 --out 결과폴더 --gemx-dir C:/3DMoCap/GEM-X --gemx-python C:/3DMoCap/GEM-X/.venv/Scripts/python.exe \
        --detector C:/3DMoCap/yolox_coco/yolox_x.onnx
  후처리만 (GEM-X 결과가 이미 있을 때, GPU 없이):
    python mocap/run.py --from-gemx data/gemx_out/aist/x.npz --mediapipe data/aist_keypoints/fps30/y.npz --out 결과폴더
옵션
  --contact c1|c2|c3  디딤 판정. c1(기본) = 3D + MediaPipe 2D 발 속도, c2 = GEM-X 접촉 확률 (보고서 6.7에서 c1을 골랐다),
                   c3 = c1 ∪ GEM-X 접촉 확률 > postprocess.C3_P (docs/mocap/mocap_contact_recall.md)
  --no-select      사람 고르기를 건너뛰고 GEM-X 기본 검출·고르기를 쓴다 (한 사람만 나오는 영상)
  --fingers        BVH에 손가락 관절도 넣는다 (기본은 뺀다. GEM-X 몸 모델의 손가락은 거의 움직이지 않는다)
  --stages         일부 단계만, 예: --stages mediapipe track
  --skeletons      SOMA BVH와 같이 낼 뼈대. 기본 mixamo (<이름>_mixamo.bvh, Mixamo 이름 22관절, mocap/retarget.py). 빈 값이면 SOMA만
  --no-preview     확인용 영상(<이름>_preview.mp4: 원본 위에 뼈대, 디딤 발 초록·아니면 빨강, 공중 AIR)을 만들지 않음
  --track-python   사람 고르기(s60)에 쓸 python (기본: --gemx-python). s60은 검출기를 GPU(onnxruntime CUDAExecutionProvider)로
                   돌리므로 onnxruntime-gpu(CUDA 12 빌드, 1.23.x)가 깔린 환경이어야 한다. gemx_env에는 CPU 빌드만 있어서
                   그 위에 onnxruntime-gpu를 얹은 환경(예: C:/3DMoCap/gemx_ort_env)을 쓴다 (docs/mocap/mocap_person_speed.md)
  --track-providers cpu  s60 검출을 예전처럼 CPU로 (onnxruntime-gpu가 없을 때. 약 10배 느리다)
  --cam-contact m0|m1|m2|m3  움직이는 카메라 디딤 판정 (docs/mocap/mocap_cam_contact.md). m0 = 예전 그대로, m1 배경 움직임으로 고정 카메라 판정,
                   m2 2D 발 속도에서 배경 움직임 빼기, m3 = m1 + m2. 기본은 mocap/postprocess.CAM_CONTACT
  --path p0|p1|p2|p3|p4|p5|p6  골반 수평 경로 (docs/mocap/mocap_drift.md). p0 = GEM-X 세계 좌표 그대로, p1 카메라 좌표 골반, p2 느린 성분만 카메라 좌표,
                   p3 = p1 위에서 디딤 고정, p4 = F1 뒤에 P2 경로 쪽으로 옮기되 디딘 프레임에는 ε 배만 (ε는 postprocess.PATH_EPS).
                   p5 = P4(ε=1) 처럼 몸을 옮기되 디딘 발은 제자리에 두고 다리 IK 로 흡수 (docs/mocap/mocap_drift.md 10절).
                   p6 = p5 + 다리가 못 닿는 프레임은 골반을 덜 옮김 (11절).
                   배경 움직임으로 고정 카메라가 확인될 때만 p1~p6, 아니면 p0. 기본은 mocap/postprocess.PATH_MODE
  --camera static|background  GEM-X camera.mode (기본 static = 전과 같음). background는 배경 특징점으로 카메라 회전을 추정한다
                   (docs/mocap/mocap_camera.md, results/capture/mocap_camera.md). static이 아니면 GEM-X 결과를 work/gemx_<모드>에 따로 둔다
결과: <out>/<이름>.bvh, <이름>_mixamo.bvh, <이름>_joints.npz, <이름>_report.json, <이름>_preview.mp4 (mocap/postprocess.py 설명 참고)
라이선스: MediaPipe(Apache-2.0), GEM-X 코드(Apache-2.0)·가중치(NVIDIA Open Model License, SAM License), COCO YOLOX(Apache-2.0),
  SOMA-X(Apache-2.0). GVHMR·SMPL은 쓰지 않는다. 자세한 것은 THIRD_PARTY_LICENSES.md.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(HERE))

STAGES = ("mediapipe", "track", "gemx", "bg", "post")
CHUNK_SEC = 50          # GEM-X 한 번 한도 60초보다 짧게. 넘는 영상은 10초 이상 겹치는 조각으로
SHARED_SHAPE = "S2"      # 조각마다 따로 나온 몸 모양·크기를 첫 조각 값으로 (results/capture/mocap_shared_shape.md)
TRACK_PREFETCH = 4      # s60 --prefetch: 프레임 읽기·검출 전처리를 다른 스레드에서 4장 앞서 (결과는 같다)


def frame_step(fps):
    """colab/gemx_batch.rewrite_video와 같은 프레임 고르기"""
    return max(1, int(round(fps / 30.0))) if fps >= 45 else 1


def run_mediapipe(video, dst):
    import cv2
    from s16_gt_fetch_aist import extract
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    r = extract(video, frame_step(fps))
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **r)
    det = len(np.unique(r["data"][:, 0])) if len(r["data"]) else 0
    print(f"[mediapipe] {r['total_frames']}프레임 중 {det}프레임에서 사람 검출", flush=True)
    return dict(frames=int(r["total_frames"]), detected=int(det), src_fps=float(r["src_fps"]))


def place_video(video, folder):
    """s60과 gemx_batch는 폴더를 받으므로 영상 하나만 든 폴더를 만든다 (하드 링크, 안 되면 복사)"""
    folder.mkdir(parents=True, exist_ok=True)
    dst = folder / (video.stem + ".mp4")
    if not dst.exists():
        try:
            os.link(video, dst)
        except OSError:
            shutil.copy2(video, dst)
    return dst


def call(cmd, cwd, extra_path=()):
    print("[run] " + " ".join(str(c) for c in cmd), flush=True)
    t0 = time.time()
    env = dict(os.environ)                     # 가상환경을 활성화한 것처럼 그 python 폴더를 PATH 앞에 (GEM-X가 부르는 ffmpeg가 거기 있을 수 있다)
    env["PATH"] = os.pathsep.join([str(Path(cmd[0]).parent), *map(str, extra_path), env.get("PATH", "")])
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True, env=env)
    return round(time.time() - t0, 1)


def make_preview(video, gx_npz, out, name, box_npz):
    """확인용 영상 (mocap/preview.py): 원본 위에 뼈대, 디딤(초록)·안 디딤(빨강) 발, 공중 표시"""
    from preview import render
    r = render(video, gx_npz, Path(out) / f"{name}_joints.npz", Path(out) / f"{name}_preview.mp4", box_npz)
    print(f"[확인 영상] {Path(out) / r['preview']} ({r['preview_frames']}프레임)", flush=True)
    return r


def run_bg(video, dst, box_npz, gx_npz, mp_npz):
    """배경 움직임 (scripts/s83_bg_motion.py). 사람 상자가 있으면 그 상자, 없으면 MediaPipe 몸 상자를 뺀 배경에서 잰다"""
    from s83_bg_motion import measure, mp_body_boxes
    if box_npz is not None and box_npz.exists():
        with np.load(box_npz, allow_pickle=True) as b:
            src, boxes, source = np.asarray(b["src_frames"], int), np.asarray(b["boxes_xyxy"], np.float64), "s60"
    else:
        ref = gx_npz if gx_npz.exists() else mp_npz
        if not ref.exists():
            raise SystemExit("배경 움직임에는 GEM-X 결과나 MediaPipe 결과가 먼저 필요하다")
        with np.load(ref, allow_pickle=True) as z:
            src = np.asarray(z["src_frames"], int)
        boxes, source = (mp_body_boxes(mp_npz, src) if mp_npz.exists() else None), "mediapipe"
    r = measure(video, src, boxes)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **r, box_source=np.asarray(source))
    s = r["bg_shift_pct"]
    print(f"[bg] SIFT {np.mean(r['bg_method'] == 1):.0%}, Farneback {np.mean(r['bg_method'] == 2):.0%}, "
          f"배경 이동 중앙값 {np.nanmedian(s) if np.isfinite(s).any() else float('nan'):.2f} %/s", flush=True)
    return dict(boxes=source, sift=float(np.mean(r["bg_method"] == 1)), farneback=float(np.mean(r["bg_method"] == 2)))


def need_gemx(a):
    for k in ("gemx_dir", "gemx_python"):
        if not getattr(a, k):
            raise SystemExit(f"--{k.replace('_', '-')} 가 필요하다 (GEM-X 저장소 폴더와 그 가상환경의 python)")


def main():
    ap = argparse.ArgumentParser(description="영상 하나 → BVH (MediaPipe + 사람 고르기 + GEM-X + 후처리)")
    ap.add_argument("video", nargs="?", help="입력 영상 (mp4 등)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None, help="결과 파일 이름 (기본: 영상 이름)")
    ap.add_argument("--gemx-dir", default=None)
    ap.add_argument("--gemx-python", default=None)
    ap.add_argument("--track-python", default=None, help="s60용 python (기본: --gemx-python, onnxruntime-gpu 필요)")
    ap.add_argument("--track-providers", default="cuda", help="s60 검출기 provider: cuda (기본) 또는 cpu")
    ap.add_argument("--detector", default=None, help="사람 검출 YOLOX ONNX (COCO 학습본 권장, --no-select 면 필요 없음)")
    ap.add_argument("--no-select", action="store_true")
    ap.add_argument("--contact", choices=["c1", "c2", "c3"], default="c1")
    ap.add_argument("--cam-contact", choices=["m0", "m1", "m2", "m3"], default=None, help="움직이는 카메라 디딤 판정 (기본 postprocess.CAM_CONTACT)")
    ap.add_argument("--bg", default=None, help="--from-gemx 와 같이 쓸 배경 움직임 npz (s83)")
    ap.add_argument("--path", choices=["p0", "p1", "p2", "p3", "p4", "p5", "p6"], default=None, help="골반 수평 경로 (기본 postprocess.PATH_MODE)")
    ap.add_argument("--camera", choices=["static", "background"], default="static", help="GEM-X camera.mode (기본 static)")
    ap.add_argument("--fingers", action="store_true")
    ap.add_argument("--skeletons", nargs="*", default=["mixamo"], choices=["mixamo"], help="SOMA BVH와 같이 낼 뼈대 (기본 mixamo, 빈 값이면 SOMA만)")
    ap.add_argument("--no-preview", action="store_true", help="확인용 영상(<이름>_preview.mp4)을 만들지 않음")
    ap.add_argument("--preview-video", default=None, help="--from-gemx 일 때 확인용 영상을 그릴 원본 영상")
    ap.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--from-gemx", default=None, help="이미 있는 GEM-X npz로 후처리만")
    ap.add_argument("--mediapipe", default=None, help="--from-gemx 와 같이 쓸 MediaPipe npz (없으면 C1이 3D만으로 판정)")
    a = ap.parse_args()

    out = Path(a.out)
    if a.from_gemx:
        name = a.name or Path(a.from_gemx).stem
        rep = __import__("postprocess").process(a.from_gemx, out, a.mediapipe, a.contact, a.fingers, name, a.skeletons, a.bg, a.cam_contact, a.path)
        if a.preview_video and not a.no_preview:
            rep.update(make_preview(a.preview_video, a.from_gemx, out, name, None))
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        return
    if not a.video:
        raise SystemExit("영상을 주거나 --from-gemx 를 써야 한다")
    video = Path(a.video).resolve()
    if not video.exists():
        raise SystemExit(f"영상이 없다: {video}")
    name = a.name or video.stem
    work = (out / "work").resolve()
    vdir, mp_dir, box_dir = work / "video", work / "mediapipe", work / "boxes"
    gx_dir = work / ("gemx" if a.camera == "static" else f"gemx_{a.camera}")      # 모드마다 GEM-X 결과를 따로
    mp_npz, box_npz, gx_npz = mp_dir / f"{video.stem}.npz", box_dir / f"{video.stem}.npz", gx_dir / f"{video.stem}.npz"
    bg_npz = work / "bg" / f"{video.stem}.npz"
    log = dict(video=str(video), stages={})
    ov = ["--overwrite"] if a.overwrite else []

    if "mediapipe" in a.stages and (a.overwrite or not mp_npz.exists()):
        t0 = time.time()
        log["stages"]["mediapipe"] = dict(run_mediapipe(video, mp_npz), seconds=round(time.time() - t0, 1))
    select = not a.no_select
    if select and "track" in a.stages and (a.overwrite or not box_npz.exists()):
        need_gemx(a)
        if not a.detector:
            raise SystemExit("--detector 가 필요하다 (또는 --no-select)")
        if not mp_npz.exists():
            raise SystemExit("사람 고르기에는 MediaPipe 결과가 먼저 필요하다 (--stages mediapipe)")
        place_video(video, vdir)
        # 검출을 GPU로, 읽기·전처리를 미리 (docs/mocap/mocap_person_speed.md: 고른 트랙·이은 트랙은 CPU와 같고 약 10배 빠르다)
        speed = ["--providers", a.track_providers] + (["--prefetch", str(TRACK_PREFETCH)] if a.track_providers != "cpu" else [])
        sec = call([a.track_python or a.gemx_python, REPO / "scripts" / "s60_person_track.py", "--videos", vdir, "--out", box_dir, "--mp", "dir",
                    "--mp-dir", mp_dir, "--detector", Path(a.detector).resolve(), "--rule", "mp", "--stitch", "--work", work / "tmp_track",
                    *speed, *ov], a.gemx_dir, extra_path=[Path(a.gemx_python).parent])   # ffmpeg는 GEM-X 환경 쪽에 있을 수 있다
        log["stages"]["track"] = dict(seconds=sec, providers=a.track_providers)
    if "gemx" in a.stages and (a.overwrite or not gx_npz.exists()):
        need_gemx(a)
        place_video(video, vdir)
        cmd = [a.gemx_python, REPO / "colab" / "gemx_batch.py", "--videos", vdir, "--out", gx_dir, "--work", work / "tmp_gemx",
               "--chunk-sec", CHUNK_SEC, "--align-chunks", "--shared-shape", SHARED_SHAPE, "--save-contact", "--camera-mode", a.camera, *ov]
        if select:
            if not box_npz.exists():
                raise SystemExit("사람 상자가 없다 (--stages track 또는 --no-select)")
            cmd += ["--boxes-from", box_dir]
        log["stages"]["gemx"] = dict(seconds=call(cmd, a.gemx_dir), boxes=select, camera=a.camera)
    if "bg" in a.stages and (a.overwrite or not bg_npz.exists()):
        t0 = time.time()
        log["stages"]["bg"] = run_bg(video, bg_npz, box_npz if select else None, gx_npz, mp_npz)
        log["stages"]["bg"]["seconds"] = round(time.time() - t0, 1)
    if "post" in a.stages:
        if not gx_npz.exists():
            raise SystemExit(f"GEM-X 결과가 없다: {gx_npz}")
        t0 = time.time()
        rep = __import__("postprocess").process(gx_npz, out, mp_npz if mp_npz.exists() else None, a.contact, a.fingers, name, a.skeletons,
                                                bg_npz if bg_npz.exists() else None, a.cam_contact, a.path)
        with np.load(gx_npz, allow_pickle=True) as zc:                   # 예전 결과에는 camera_mode가 없다 (그때는 늘 static)
            rep["camera_mode"] = str(zc["camera_mode"]) if "camera_mode" in zc.files else "static"
            if "camera_R_w2c" in zc.files:
                Rc = zc["camera_R_w2c"].astype(np.float64)
                rep["camera_rotation_max_deg"] = float(np.degrees(np.arccos(np.clip((np.trace(Rc, axis1=1, axis2=2) - 1) / 2, -1, 1))).max())
        if box_npz.exists() and select:
            with np.load(box_npz, allow_pickle=True) as b:
                rep["person_select"] = dict(selected_frames=int((b["source"] == 1).sum()), stitched_frames=int((b["source"] == 2).sum()),
                                            interpolated_frames=int((b["source"] == 0).sum()))
        log["stages"]["post"] = dict(seconds=round(time.time() - t0, 1))
        if not a.no_preview:
            t0 = time.time()
            rep.update(make_preview(video, gx_npz, out, name, box_npz if select else None))
            log["stages"]["preview"] = dict(seconds=round(time.time() - t0, 1))
        json.dump(rep, open(out / f"{name}_report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print(f"[끝] {out / (name + '.bvh')}  디딤 왼 {rep['contact_ratio_left']:.0%} 오른 {rep['contact_ratio_right']:.0%}, "
              f"공중 {rep['air_frames']}프레임, BVH 왕복 오차 최대 {rep['bvh_roundtrip_err_max_mm']:.3f}mm", flush=True)
        for w in rep["warnings"]:
            print("[주의] " + w)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(log, open(out / f"{name}_run.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
