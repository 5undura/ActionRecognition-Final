"""
[코랩용] 영상 폴더를 GVHMR로 한꺼번에 처리해서 영상마다 작은 npz 하나로 저장한다 (실험 H)

GVHMR(Shen 등, SIGGRAPH Asia 2024)는 영상에서 사람 몸 모델(SMPL-X)의 자세와 위치를 추정한다.
MediaPipe와 달리 뼈 길이가 영상 내내 같고, 카메라 좌표와 중력에 맞춘 세계 좌표를 둘 다 준다.
공식 데모(tools/demo/demo.py)의 함수들을 그대로 불러 쓰고, 달라진 점은 세 가지다.
  1. 모델을 한 번만 올리고 영상 여러 개를 이어서 처리한다 (데모는 영상마다 새로 시작)
  2. 결과 영상 렌더링을 건너뛴다 (시간이 가장 많이 드는 부분이고 좌표만 필요함)
  3. SMPL-X 관절 127개의 3D 좌표를 여기서 계산해 저장한다 → 내 컴퓨터에서는 SMPL 파일 없이 변환만 하면 됨

프레임 맞추기
  - s1(MediaPipe)과 똑같이 OpenCV로 영상을 읽어 임시 영상을 다시 만든 뒤 GVHMR에 넣는다 → 프레임 번호가 s1의 npz와 1:1로 맞는다.
  - GVHMR은 입력을 30fps로 가정한다. 45fps 이상인 영상(AIST는 60fps)은 한 프레임씩 건너뛰어 넣고, 쓴 프레임 번호를 src_frames 에 남긴다.
  - 카메라는 고정이라고 준다 (-s). 내 영상과 AIST 모두 고정 카메라.

실행 위치: GVHMR 저장소 폴더 안에서, GVHMR을 설치한 파이썬으로
  python gvhmr_batch.py --videos /content/drive/MyDrive/MoCap/videos --out /content/drive/MyDrive/MoCap/gvhmr_out
  입력: <videos>/<split>/<class>/*.mp4  (split = train, test, test2, aist. 폴더 깊이는 상관없고 구조를 그대로 따라 저장)
  출력: <out>/<split>/<class>/<영상이름>.npz, <out>/log.csv (영상별 처리 시간)
  이미 있는 npz는 건너뛴다 (코랩이 끊겨도 다시 실행하면 이어서 함).

npz 내용
  joints_incam   (T,127,3) 카메라 좌표 [m] (x 오른쪽, y 아래, z 카메라에서 멀어지는 쪽)
  joints_global  (T,127,3) 중력에 맞춘 세계 좌표 [m] (y 위)
  joint_names    관절 이름 (smplx 패키지의 JOINT_NAMES: 몸 22 + 턱·눈 3 + 손가락 30 + 코·눈·귀·발끝·뒤꿈치·손끝 21 + 얼굴 점 51)
  K (3,3) GVHMR이 가정한 카메라 행렬, kp2d (T,17,3) ViTPose 2D 관절, bbx_xys (T,3)
  incam_*, global_*  SMPL-X 파라미터 (global_orient, body_pose, betas, transl)
  src_frames 원래 영상의 프레임 번호, src_fps, step, n_src_frames, size (w,h), seconds 처리 시간
"""
import argparse
import csv
import importlib.util
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

VIDEO_EXTS = (".mp4", ".mov", ".m4v", ".avi")


def load_demo(root):
    """공식 데모 스크립트를 모듈로 불러온다 (함수만 쓰고 main은 실행 안 함)"""
    spec = importlib.util.spec_from_file_location("gvhmr_demo", root / "tools" / "demo" / "demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rewrite_video(src, dst, demo):
    """OpenCV로 읽어서 (필요하면 건너뛰며) 다시 저장. 반환: 쓴 프레임 번호, 원래 fps, 원래 프레임 수, (w, h)"""
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / 30.0))) if fps >= 45 else 1
    writer = demo.get_writer(str(dst), fps=30, crf=17)
    used, i, size = [], 0, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            writer.write_frame(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            used.append(i)
            size = (frame.shape[1], frame.shape[0])
        i += 1
    cap.release()
    writer.close()
    return np.asarray(used), fps, i, step, size


@torch.no_grad()
def smplx_joints(body_model, params, chunk=300):
    """SMPL-X 파라미터 → 관절 좌표 (T,127,3). 메모리를 아끼려고 나눠서 계산"""
    T = len(params["body_pose"])
    out = []
    for s in range(0, T, chunk):
        part = {k: v[s:s + chunk].cuda() for k, v in params.items()}
        out.append(body_model(**part).joints.float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, help="영상 폴더 (아래의 모든 영상을 찾음)")
    ap.add_argument("--out", required=True, help="결과 폴더 (--videos 와 같은 폴더 구조로 저장)")
    ap.add_argument("--work", default="/content/gvhmr_work", help="임시 폴더 (영상마다 지움)")
    ap.add_argument("--only", default=None, help="이 글자가 경로에 들어간 영상만 (예: test2, front_kick)")
    ap.add_argument("--skip", nargs="*", default=[], help="이 글자가 이름에 들어간 영상은 건너뜀 (sources.csv에서 use=no인 영상의 id)")
    ap.add_argument("--limit", type=int, default=None, help="앞에서 몇 개만 (처음에 되는지 확인할 때)")
    a = ap.parse_args()
    root = Path.cwd()
    videos_dir, out_dir, work = Path(a.videos), Path(a.out), Path(a.work)
    videos = sorted(p for p in videos_dir.rglob("*") if p.suffix.lower() in VIDEO_EXTS and not p.name.startswith("."))
    if a.only:
        videos = [v for v in videos if a.only in str(v.relative_to(videos_dir))]
    videos = [v for v in videos if not any(k in v.name for k in a.skip)]
    todo = [v for v in videos if not (out_dir / v.relative_to(videos_dir)).with_suffix(".npz").exists()]
    print(f"영상 {len(videos)}개 중 {len(todo)}개 처리 예정 (나머지는 이미 있음)")
    todo = todo[:a.limit] if a.limit else todo
    if not todo:
        return

    demo = load_demo(root)
    from smplx.joint_names import JOINT_NAMES
    import hydra
    model, body_model = None, None
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log.csv"
    new_log = not log_path.exists()
    log_file = open(log_path, "a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["video", "frames", "src_fps", "step", "width", "height", "seconds", "gpu"])
    gpu = torch.cuda.get_device_name()

    for n, video in enumerate(todo):
        rel = video.relative_to(videos_dir)
        out = (out_dir / rel).with_suffix(".npz")
        t0 = time.time()
        shutil.rmtree(work, ignore_errors=True)
        (work / "in").mkdir(parents=True)
        tmp_video = work / "in" / "clip.mp4"                     # 이름에 점·기호가 있으면 설정 읽기가 깨져서 고정 이름을 씀
        src_frames, fps, n_src, step, size = rewrite_video(video, tmp_video, demo)
        if len(src_frames) < 10:
            print(f"[건너뜀] {rel}: 프레임 {len(src_frames)}개")
            continue
        sys.argv = ["demo.py", f"--video={tmp_video}", f"--output_root={work / 'out'}", "-s"]
        cfg = demo.parse_args_to_cfg()
        demo.run_preprocess(cfg)                                 # 사람 추적 → ViTPose 2D → 영상 특징
        data = demo.load_data_dict(cfg)
        if model is None:
            model = hydra.utils.instantiate(cfg.model, _recursive_=False)
            model.load_pretrained_model(cfg.ckpt_path)
            model = model.eval().cuda()
            body_model = demo.make_smplx("supermotion").cuda()
        with torch.no_grad():
            pred = demo.detach_to_cpu(model.predict(data, static_cam=True))
        save = dict(joints_incam=smplx_joints(body_model, pred["smpl_params_incam"]),
                    joints_global=smplx_joints(body_model, pred["smpl_params_global"]),
                    K=pred["K_fullimg"][0].numpy(), kp2d=data["kp2d"].cpu().numpy(),
                    bbx_xys=data["bbx_xys"].cpu().numpy(), src_frames=src_frames, src_fps=fps, step=step,
                    n_src_frames=n_src, size=np.asarray(size))
        for space in ("incam", "global"):
            for k, v in pred[f"smpl_params_{space}"].items():
                save[f"{space}_{k}"] = v.numpy().astype(np.float32)
        T = len(save["joints_incam"])
        save["joint_names"] = np.asarray(JOINT_NAMES[:save["joints_incam"].shape[1]])
        if T != len(src_frames):                                 # GVHMR이 읽은 프레임 수가 다르면 짧은 쪽에 맞춤
            print(f"  ⚠ 프레임 수가 다름: 넣은 것 {len(src_frames)}, GVHMR {T}")
            save["src_frames"] = src_frames[:T]
        save["seconds"] = time.time() - t0
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **save)
        tmp.rename(out)
        log.writerow([str(rel), T, round(fps, 2), step, size[0], size[1], round(save["seconds"], 1), gpu])
        log_file.flush()                                         # 중간에 끊겨도 기록이 남게
        print(f"[{n + 1}/{len(todo)}] {rel}: {T} frames ({fps:.1f}fps, step {step}), {save['seconds']:.0f}s")
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
