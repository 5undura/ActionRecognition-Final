# Derived from GVHMR (https://github.com/zju3dv/GVHMR). Distributed under the GVHMR license:
# education, research and non-profit use only; modifications must be open source; no commercial use.
# Not covered by this repository's MIT license. See THIRD_PARTY_LICENSES.md.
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

사람 고르기 (실험 T, --select 를 줄 때만. 주지 않으면 위와 똑같이 데모의 규칙만 씀)
  데모는 YOLO로 모든 사람을 추적한 뒤 화면 넓이 합이 가장 큰 트랙(area)을 쓴다. 여러 사람이 나오면 옆 사람을 잡을 수 있다.
  --select 를 주면 트랙마다 두 규칙의 점수를 계산하고 <out>/track_select.csv 에 남긴다.
    (a) mp   같은 영상의 MediaPipe 2D 관절(<mp-root>/<split 폴더>/<클래스>/<영상>.npz 의 image) 중 몸 12관절이
             그 트랙의 상자(가로세로 10% 넓힘) 안에 든 비율을 프레임마다 구해 모두 더한 값이 가장 큰 트랙
    (b) legs 프레임의 25% 이상에 나오는 트랙만, ViTPose 2D 발목의 초당 이동 거리(상자 크기로 나눔)의 90번째 백분위가 가장 큰 트랙
  고르는 규칙은 --select-rule (기본 mp). 둘이 다르면 경고. 고른 상자는 데모와 같이 빈 프레임을 채우고 다듬어서 GVHMR에 넣는다.
  --select-only  : GVHMR은 돌리지 않고 고르기 결과만 기록
  --changed-only : 고른 트랙이 area와 다른 영상만 GVHMR을 돌림
  --compare-out  : 기존 결과 폴더. area 트랙의 상자가 기존 npz의 bbx_xys와 같은지 기록 (같은 트랙인지 확인용)
  사용: python gvhmr_batch.py --videos V --out O --select --mp-root <저장소>/data --select-only --compare-out <기존 gvhmr_out>

트랙 이어 붙이기 (--stitch, --select 와 같이 줄 때만. 주지 않으면 위와 완전히 같음)
  고른 트랙이 없는 프레임 구간(빈 구간)마다, 그 구간에 나오고 고른 트랙과 같은 프레임에 한 번도 같이 나오지 않는 트랙을 후보로 한다.
  후보마다 빈 구간 안의 프레임에서 (a) mp 겹침 점수(mp_overlap)를 계산하고, 그 점수를 후보가 빈 구간에 나온 프레임 수로 나눈 값을
  겹침 비율로 한다 (MediaPipe가 사람을 못 잡은 프레임은 0). 점수가 가장 높은 후보의 겹침 비율이 0.5 이상이면 그 후보의 상자를
  그 프레임에 쓰고, 빈 구간에 아직 채우지 못한 프레임이 남으면 남은 후보로 같은 일을 되풀이한다.
  끝까지 채우지 못한 프레임은 전과 같이 보간하고 npz의 measured 배열(프레임마다 bool)에 False로 남긴다.
  --changed-only 와 같이 주면 실제로 다른 트랙을 이어 붙인 영상만 GVHMR을 돌린다.
  로그 track_select.csv 끝에 stitch 열(빈 구간, 쓴 트랙과 프레임 수·비율, 버린 후보와 비율, 보간 프레임 수)을 붙인다.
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
SPLIT_DIR = {"train": "raw_keypoints", "test": "test_keypoints", "test2": "test2_keypoints"}   # 영상 폴더 → MediaPipe npz 폴더
MP_BODY = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]    # MediaPipe 몸 12관절
BOX_GROW = 0.10        # (a) 상자를 가로세로 10% 넓힘 (양쪽 5%씩)
LEGS_MIN_COVER = 0.25  # (b) 후보: 프레임의 25% 이상에 나오는 트랙
LEGS_PCT = 90          # (b) 발목 속도의 백분위
ANKLE_CONF = 0.5
STITCH_MIN_RATIO = 0.5  # --stitch: 후보 트랙을 쓰는 최소 겹침 비율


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


def fill_track(frame_ids, boxes, n):
    """트랙 하나의 상자(잡힌 프레임만)를 데모의 get_one_track과 같은 방법으로 모든 프레임에 채우고 다듬는다 → (n,4) xyxy"""
    from hmr4d.utils.net_utils import moving_average_smooth
    from hmr4d.utils.seq_utils import frame_id_to_mask, get_frame_id_list_from_mask, linear_interpolate_frame_ids, rearrange_by_mask
    mask = frame_id_to_mask(torch.tensor(frame_ids), n)
    box = rearrange_by_mask(torch.tensor(np.asarray(boxes)), mask)
    box = linear_interpolate_frame_ids(box, get_frame_id_list_from_mask(~mask))
    box = moving_average_smooth(box, window_size=5, dim=0)
    return moving_average_smooth(box, window_size=5, dim=0).float()


def mp_overlap(frame_ids, boxes, mp_img):
    """(a) MediaPipe 몸 12관절이 상자 안에 든 비율의 합 (트랙이 잡힌 프레임마다)"""
    score = 0.0
    for f, b in zip(frame_ids, boxes):
        if f >= len(mp_img):
            continue
        p = mp_img[f, MP_BODY, :2]
        p = p[np.isfinite(p).all(1)]
        if not len(p):
            continue
        w, h = b[2] - b[0], b[3] - b[1]
        x0, y0, x1, y1 = b[0] - w * BOX_GROW / 2, b[1] - h * BOX_GROW / 2, b[2] + w * BOX_GROW / 2, b[3] + h * BOX_GROW / 2
        score += float(((p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)).sum()) / len(MP_BODY)
    return score


def runs(frames):
    """정렬된 프레임 번호 → 연속 구간 [(시작, 끝)] (끝 포함)"""
    out = []
    for f in frames:
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return [tuple(r) for r in out]


def stitch_track(chosen, id_frames, id_boxes, n, mp_img):
    """--stitch: 고른 트랙의 빈 구간을 다른 트랙의 상자로 채운다.
    반환: 프레임 번호(정렬), 상자, measured (n,) bool, 기록(dict)"""
    own = set(int(f) for f in id_frames[chosen])
    frame_box = {int(f): b for f, b in zip(id_frames[chosen], id_boxes[chosen])}
    cand_all = [k for k in id_frames if k != chosen and not own.intersection(int(f) for f in id_frames[k])]
    log = dict(gaps=[], used=[], rejected=[])
    for g0, g1 in runs([f for f in range(n) if f not in own]):
        missing = set(range(g0, g1 + 1))
        log["gaps"].append([g0, g1])
        cands = list(cand_all)
        while missing and cands:
            scored = []
            for k in cands:
                sel = [i for i, f in enumerate(id_frames[k]) if int(f) in missing]
                if not sel:
                    continue
                fr = [int(id_frames[k][i]) for i in sel]
                bx = id_boxes[k][sel]
                sc = mp_overlap(fr, bx, mp_img) if mp_img is not None else 0.0
                scored.append((sc, k, fr, bx))
            if not scored:
                break
            sc, k, fr, bx = max(scored, key=lambda t: (t[0], -int(t[1])))
            ratio = sc / len(fr)
            if ratio < STITCH_MIN_RATIO:                         # 점수가 가장 높은 후보도 0.5 미만이면 이 구간은 보간
                log["rejected"].append(dict(gap=[g0, g1], id=int(k), frames=len(fr), ratio=round(ratio, 4)))
                break
            for f, b in zip(fr, bx):
                frame_box[f] = b
                missing.discard(f)
            log["used"].append(dict(gap=[g0, g1], id=int(k), frames=len(fr), ratio=round(ratio, 4)))
            cands.remove(k)
    frames = sorted(frame_box)
    measured = np.zeros(n, bool)
    measured[frames] = True
    log["interp"] = int((~measured).sum())
    return frames, np.stack([frame_box[f] for f in frames]), measured, log


def ankle_speed(kp, frame_ids, bbx_xys, fps):
    """(b) ViTPose 발목(COCO 15, 16)의 초당 이동 거리 ÷ 상자 크기, 두 발목 중 큰 값의 LEGS_PCT 백분위. 트랙이 잡힌 연속 프레임만"""
    present = np.zeros(len(kp), bool)
    present[frame_ids] = True
    a = kp[:, [15, 16], :2].numpy()
    c = kp[:, [15, 16], 2].numpy()
    ok = present[1:] & present[:-1]
    v = np.linalg.norm(a[1:] - a[:-1], axis=2) / bbx_xys[1:, 2:3].numpy() * fps
    good = (c[1:] >= ANKLE_CONF) & (c[:-1] >= ANKLE_CONF) & ok[:, None]
    v = np.where(good, v, np.nan)
    m = np.nanmax(np.where(np.isfinite(v), v, -np.inf), axis=1)
    m = m[np.isfinite(m)]
    return float(np.percentile(m, LEGS_PCT)) if len(m) else 0.0


class Selector:
    """YOLO 추적 → 트랙마다 (a)(b) 점수 → 고른 트랙의 상자. 모델은 한 번만 올린다"""

    def __init__(self):
        from hmr4d.utils.preproc import Tracker, VitPoseExtractor
        self.tracker = Tracker()
        self.vitpose = VitPoseExtractor(tqdm_leave=False)

    @torch.no_grad()
    def run(self, video_path, mp_img, fps, rule, stitch=False):
        from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
        from hmr4d.utils.preproc import Tracker
        hist = self.tracker.track(str(video_path))
        n = len(hist)
        id_frames, id_boxes, id_sorted = Tracker.sort_track_length(hist, str(video_path))
        tracks = {}
        for rank, tid in enumerate(id_sorted):
            fr, bx = id_frames[tid], id_boxes[tid]
            t = dict(id=int(tid), area_rank=rank, cover=len(fr) / n, mp=mp_overlap(fr, bx, mp_img) if mp_img is not None else None, legs=None)
            if t["cover"] >= LEGS_MIN_COVER:
                xyxy = fill_track(fr, bx, n)
                xys = get_bbx_xys_from_xyxy(xyxy, base_enlarge=1.2).float()
                t["legs"] = ankle_speed(self.vitpose.extract(str(video_path), xys), fr, xys, fps)
            tracks[tid] = t
        area_id = id_sorted[0]
        mp_id = max(tracks, key=lambda k: (tracks[k]["mp"] or 0.0, -tracks[k]["area_rank"])) if mp_img is not None else None
        legs_c = [k for k in tracks if tracks[k]["legs"] is not None]
        legs_id = max(legs_c, key=lambda k: tracks[k]["legs"]) if legs_c else area_id
        chosen = {"mp": mp_id, "legs": legs_id, "area": area_id}[rule]
        if chosen is None:                                       # MediaPipe npz가 없으면 데모 규칙으로
            chosen, rule = area_id, "area(MediaPipe 없음)"
        boxes = {k: fill_track(id_frames[k], id_boxes[k], n) for k in {area_id, chosen}}
        res = dict(n_frames=n, tracks=tracks, area_id=area_id, mp_id=mp_id, legs_id=legs_id, chosen=chosen, rule=rule,
                   warn=(mp_id is not None and mp_id != legs_id), boxes=boxes)
        if stitch:                                               # --stitch: 빈 구간을 다른 트랙으로 채운 상자
            fr, bx, measured, slog = stitch_track(chosen, id_frames, id_boxes, n, mp_img)
            res.update(stitch_box=fill_track(fr, bx, n), measured=measured, stitch_log=slog)
        return res


def same_track(box_xyxy, old_xys):
    """area 트랙 상자와 기존 npz의 bbx_xys 비교: 중심 차이 ÷ 상자 크기, 크기 비율 (중앙값)"""
    from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
    new = get_bbx_xys_from_xyxy(box_xyxy, base_enlarge=1.2).numpy()
    n = min(len(new), len(old_xys))
    d = np.linalg.norm(new[:n, :2] - old_xys[:n, :2], axis=1) / old_xys[:n, 2]
    return float(np.median(d)), float(np.median(new[:n, 2] / old_xys[:n, 2]))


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
    ap.add_argument("--select", action="store_true", help="T: 트랙마다 (a)(b) 점수를 계산해 사람을 고름 (안 주면 데모 규칙 그대로)")
    ap.add_argument("--select-rule", default="mp", choices=["mp", "legs", "area"], help="T: 고르는 규칙 (기본 (a) mp)")
    ap.add_argument("--mp-root", default=None, help="T: MediaPipe npz가 있는 data 폴더 (raw_keypoints, test_keypoints, test2_keypoints)")
    ap.add_argument("--select-only", action="store_true", help="T: 고르기 결과만 기록하고 GVHMR은 돌리지 않음 (이미 있는 npz도 다시 봄)")
    ap.add_argument("--changed-only", action="store_true", help="T: 고른 트랙이 area와 다른 영상만 GVHMR을 돌림")
    ap.add_argument("--compare-out", default=None, help="T: 기존 결과 폴더. area 트랙이 기존 npz의 상자와 같은지 기록")
    ap.add_argument("--stitch", action="store_true", help="고른 트랙이 없는 구간을 시간이 겹치지 않는 다른 트랙의 상자로 채움 (--select 필요)")
    a = ap.parse_args()
    if a.stitch and not a.select:
        raise SystemExit("--stitch 는 --select 와 같이 줘야 함")
    root = Path.cwd()
    videos_dir, out_dir, work = Path(a.videos), Path(a.out), Path(a.work)
    videos = sorted(p for p in videos_dir.rglob("*") if p.suffix.lower() in VIDEO_EXTS and not p.name.startswith("."))
    if a.only:
        videos = [v for v in videos if a.only in str(v.relative_to(videos_dir))]
    videos = [v for v in videos if not any(k in v.name for k in a.skip)]
    todo = [v for v in videos if a.select_only or not (out_dir / v.relative_to(videos_dir)).with_suffix(".npz").exists()]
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
    selector, sel_log, sel_file = None, None, None
    if a.select:
        import json
        from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
        selector = Selector()
        sel_path = out_dir / "track_select.csv"
        new_sel = not sel_path.exists()
        sel_file = open(sel_path, "a", newline="", encoding="utf-8")
        sel_log = csv.writer(sel_file)
        if new_sel:
            sel_log.writerow(["video", "frames", "n_tracks", "area_id", "mp_id", "legs_id", "chosen", "rule", "warn",
                              "same_center", "same_size", "tracks", "gpu"] + (["stitch"] if a.stitch else []))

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
        track = None
        if selector is not None:                                 # T: 사람 고르기. 데모와 같은 영상(cfg.video_path)에서 추적
            parts = rel.parts
            mp_path = Path(a.mp_root) / SPLIT_DIR.get(parts[0], parts[0]) / Path(*parts[1:]).with_suffix(".npz") if a.mp_root else None
            mp_img = np.load(mp_path, allow_pickle=True)["image"].astype(np.float64) if mp_path and mp_path.exists() else None
            sel = selector.run(cfg.video_path, mp_img, fps / step, a.select_rule, stitch=a.stitch)
            same = (None, None)
            old = (Path(a.compare_out) / rel).with_suffix(".npz") if a.compare_out else None
            if old is not None and old.exists():
                same = same_track(sel["boxes"][sel["area_id"]], np.load(old)["bbx_xys"])
            tr = {int(k): {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in t.items()} for k, t in sel["tracks"].items()}
            sel_log.writerow([str(rel), sel["n_frames"], len(tr), sel["area_id"], sel["mp_id"], sel["legs_id"], sel["chosen"], sel["rule"],
                              "mp≠legs" if sel["warn"] else "", None if same[0] is None else round(same[0], 4),
                              None if same[1] is None else round(same[1], 4), json.dumps(tr), gpu]
                             + ([json.dumps(sel["stitch_log"])] if a.stitch else []))
            sel_file.flush()
            print(f"[고르기] {rel}: 트랙 {len(tr)}개, area {sel['area_id']} / mp {sel['mp_id']} / legs {sel['legs_id']} → {sel['chosen']} ({sel['rule']})"
                  + ("  ⚠ (a)와 (b)가 다름" if sel["warn"] else "") + ("" if same[0] is None else f", 기존 상자와 중심 {same[0]:.3f} 크기 {same[1]:.3f}"))
            if a.stitch:
                sl = sel["stitch_log"]
                print(f"  [이어 붙이기] 빈 구간 {len(sl['gaps'])}개, 쓴 트랙 "
                      + (", ".join(f"{u['id']}({u['frames']}프레임, {u['ratio']:.2f})" for u in sl["used"]) or "없음")
                      + (", 버린 후보 " + ", ".join(f"{r['id']}({r['ratio']:.2f})" for r in sl["rejected"]) if sl["rejected"] else "")
                      + f", 보간 프레임 {sl['interp']}")
                if a.select_only or (a.changed_only and not sl["used"]):
                    continue
            elif a.select_only or (a.changed_only and sel["chosen"] == sel["area_id"]):
                continue
            xyxy = sel["stitch_box"] if a.stitch else sel["boxes"][sel["chosen"]]
            torch.save({"bbx_xyxy": xyxy, "bbx_xys": get_bbx_xys_from_xyxy(xyxy, base_enlarge=1.2).float()}, cfg.paths.bbx)   # 데모는 이 파일이 있으면 추적을 건너뜀
            track = (int(sel["chosen"]), sel["rule"])
            if a.stitch:
                track = track + (sel["measured"], json.dumps(sel["stitch_log"]))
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
        if track is not None:
            save["track_id"], save["track_rule"] = track[:2]
            if len(track) > 2:                                   # --stitch: 실제 상자가 있는 프레임 True, 보간한 프레임 False
                save["measured"], save["stitch_log"] = track[2][:T], track[3]
        save["seconds"] = time.time() - t0
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **save)
        tmp.rename(out)
        log.writerow([str(rel), T, round(fps, 2), step, size[0], size[1], round(save["seconds"], 1), gpu])
        log_file.flush()                                         # 중간에 끊겨도 기록이 남게
        print(f"[{n + 1}/{len(todo)}] {rel}: {T} frames ({fps:.1f}fps, step {step}), {save['seconds']:.0f}s")
    shutil.rmtree(work, ignore_errors=True)
    if sel_file is not None:
        sel_file.close()


if __name__ == "__main__":
    main()
