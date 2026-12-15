"""GEM-X(NVIDIA, SOMA 77관절 몸 모델)로 영상마다 3D 관절을 구해 npz로 저장한다 (docs/mocap/mocap_gemx.md)

GVHMR용 gvhmr_batch.py와 같은 역할이다. 출력 npz는 GVHMR npz와 같은 이름을 써서 s17·s22가 그대로 읽게 한다.
  joints_incam  (T,77,3) 카메라 좌표 [m] (OpenCV: x 오른쪽, y 아래, z 앞)
  joints_global (T,77,3) 세계 좌표 [m] (GEM-X 출력 그대로. 중력 방향에 맞춘 y 위)
  joint_names (77,), K (3,3), src_frames (T,) 원본 영상의 프레임 번호, src_fps, step, n_src_frames, size (w,h)
  incam_/global_ body_pose (T,76,3), global_orient (T,3), transl (T,3) 축-각 회전과 루트 이동, identity_coeffs, scale_params
  seconds (영상 하나 처리 시간, 다시 쓰기 제외, GEM-X가 영상마다 모델을 새로 읽는 시간 포함), peak_vram_gb, filled_frames (사람 상자를 보간으로 채운 프레임 수)

영상 다시 쓰기: gvhmr_batch.py의 rewrite_video와 같은 방법. OpenCV로 읽고 45fps 이상이면 두 프레임마다 하나만, libx264 crf 17, 30fps.
  그래서 src_frames가 s16의 MediaPipe 추출(--step 2)과 1:1로 맞는다. GEM-X는 이것을 다시 30fps로 맞추는데(ffmpeg fps=30),
  이미 30fps라 프레임 수가 같아야 한다. 다르면 그 영상은 저장하지 않고 멈춘다.
카메라: 기본은 고정 (camera.mode = static). 초점거리는 GEM-X 기본값(화면 대각선 길이, GVHMR과 같음).
  --camera-mode background (docs/mocap/mocap_camera.md): GEM-X가 배경 SIFT 특징점의 호모그래피로 프레임 간 카메라 회전을 추정해
  동작 네트워크 조건(카메라 각속도)에 넣는다. 회전만 추정하고 줌·이동은 모른다. 추정이 실패한 영상은 저장하지 않고
  log.csv에 실패로 적은 뒤 넘어간다. 출력에 camera_mode를 늘 저장하고, background이면 camera_R_w2c (T,3,3),
  camera_skipped_frames, camera_max_gap도 저장한다 (조각으로 나눈 영상은 camera_mode만).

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
--save-contact (주지 않으면 저장하는 키가 전과 같음): GEM-X가 내는 발·손 접촉 로짓 static_conf_logits (T,6)과
  contact_names(왼발목, 왼발, 오른발목, 오른발, 왼손목, 오른손목)도 저장한다. 조각으로 돌릴 때는 관절과 같은 조각·프레임에서 고른다.
  mocap/run.py가 이 옵션을 켠다 (--contact c2 에서 씀).
--align-chunks (주지 않으면 전과 같음): 조각마다 GEM-X 세계 좌표의 원점과 방향이 달라서 이어 붙인 프레임에서 골반이
  65~200cm 튄다(발차기 60초 넘는 영상 7개). 겹친 프레임의 세계 좌표 관절로 뒤 조각을 앞 조각에 세로축 회전 + 이동으로 맞추고
  global_orient도 같이 돌린다. 맞춘 양과 남은 차이를 chunk_align_yaw_deg, chunk_align_shift_m, chunk_align_resid_mm로 저장한다.
--shared-shape S1|S2 (docs/mocap/mocap_shared_shape.md, 주지 않으면 전과 같음): 조각마다 GEM-X를 따로 돌리면 몸 모양·크기
  (identity_coeffs, scale_params)도 조각마다 달라 BVH 뼈 길이가 조각 경계에서 바뀐다. 조각 결과가 다 나온 뒤 하나로 정해
  (S1 조각마다 고른 프레임 수로 가중한 평균, S2 첫 조각 값) 모든 조각의 incam·global 파라미터에 넣고 관절을 다시 구한 다음
  --align-chunks 를 한다. 정한 방법과 조각마다 원래 값을 shared_shape, chunk_identity_coeffs, chunk_scale_params,
  shared_identity_coeffs, shared_scale_params로 저장한다.
--boxes-from <폴더> (docs/mocap/mocap_gemx_select.md, 주지 않으면 지금과 완전히 같음): GEM-X가 스스로 사람을 검출·추적·고르는 대신
  scripts/s60_person_track.py가 만든 상자 시퀀스(<폴더>/<영상 상대 경로>.npz 의 boxes_xyxy, observed, track_id)를 쓴다.
  GEM-X body_video 모듈의 YOLOXONNX와 detect_track 이름을 바꿔 끼우는 방식이고, 상자 다듬기(5프레임 이동 평균)와
  정사각 자르기(bbox_enlarge, 기본 1.2배)는 GEM-X의 smooth_boxes, square_crops를 그대로 쓴다. 상자 npz의 src_frames가
  여기서 다시 쓴 영상의 프레임 번호와 다르면 멈춘다. --chunk-sec 조각은 조각 시작 프레임만큼 밀린 상자를 쓴다.
  출력 npz에 boxes_from(상자 파일 경로)을 더한다.
"""
import argparse
import csv
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch

INJECT = {}          # --boxes-from: 지금 영상의 상자와 조각 시작 프레임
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


CONTACT_NAMES = ("left_ankle", "left_foot", "right_ankle", "right_foot", "left_wrist", "right_wrist")   # GEM-X contact_logit_order


def contact_logits(r):
    """run_body_video 결과의 static_conf_logits → (T,6) float32, 없으면 None (--save-contact 에서만 씀)"""
    x = r.get("static_conf_logits")
    if x is None:
        return None
    x = to_np(x)
    x = x.reshape(-1, x.shape[-1])
    if x.shape[-1] != len(CONTACT_NAMES):
        raise SystemExit(f"접촉 로짓 모양이 다름: {x.shape}")
    return x.astype(np.float32)


def yaw_align(A, B):
    """B (N,3)를 세로축(y) 회전 + 이동으로 A (N,3)에 가장 가깝게 맞춘다 (최소제곱). 반환: Ry (3,3), t (3,)"""
    a, b = A - A.mean(0), B - B.mean(0)
    th = np.arctan2((a[:, 0] * b[:, 2] - a[:, 2] * b[:, 0]).sum(), (a[:, 0] * b[:, 0] + a[:, 2] * b[:, 2]).sum())
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return R, A.mean(0) - R @ B.mean(0)


def aa_to_mat(aa):
    th = np.linalg.norm(aa, axis=-1, keepdims=True)
    k = aa / np.maximum(th, 1e-12)
    K = np.zeros(aa.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K = K - np.swapaxes(K, -1, -2)
    th = th[..., None]
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def mat_to_aa(R):
    cos = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    th = np.arccos(cos)
    v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    small = np.sin(th) < 1e-6
    aa = v / np.where(small, 1.0, 2 * np.sin(th))[..., None] * th[..., None]
    if small.any():                                                    # 0도 근처는 v/2, 180도 근처는 대각 성분으로
        near0 = small & (cos > 0)
        aa[near0] = v[near0] / 2
        for i in np.where(small & (cos <= 0))[0] if aa.ndim == 2 else []:
            d = np.sqrt(np.clip((np.diag(R[i]) + 1) / 2, 0, None))
            j = int(np.argmax(d))
            ax = R[i][j] / (2 * d[j]) if d[j] > 0 else np.array([1.0, 0, 0])
            ax[j] = d[j]
            aa[i] = ax / np.linalg.norm(ax) * np.pi
    return aa


def run_chunks(clip, config, geometry, n, L, run_body_video, min_overlap=300, align=False, shared_shape=None):
    """n프레임(30fps) 영상을 L프레임 조각으로 나눠 돌리고 프레임마다 가운데가 가까운 조각의 결과를 고른다.
    align: 조각마다 세계 좌표 원점·방향이 달라 이어 붙인 곳에서 몸이 튀므로, 겹친 프레임의 세계 좌표 관절로 뒤 조각을
           앞 조각에 세로축 회전 + 이동으로 맞춘다 (첫 조각 기준으로 차례로). global_orient도 같이 돌린다.
    shared_shape: None이면 전과 같다. "S1"(고른 프레임 수로 가중한 조각 평균) 또는 "S2"(첫 조각 값)로 몸 모양·크기
           (identity_coeffs, scale_params)를 하나로 정해 모든 조각의 incam·global 파라미터에 넣고 관절을 다시 구한다 (맞추기 전에)."""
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
    shape_info = {}
    if shared_shape:
        outs, shape_info = share_shape(outs, geometry, np.bincount(pick, minlength=k), shared_shape)
    align_R, align_t, align_res = [np.eye(3)], [np.zeros(3)], []
    if align:
        jgs = [outs[0][4].astype(np.float64)]
        for c in range(1, k):
            f = np.arange(starts[c], starts[c - 1] + L)
            A, B = jgs[c - 1][f - starts[c - 1]], outs[c][4][f - starts[c]].astype(np.float64)
            R, t = yaw_align(A.reshape(-1, 3), B.reshape(-1, 3))
            jgs.append(outs[c][4] @ R.T + t)
            align_res.append(float(np.linalg.norm(jgs[c][f - starts[c]] - A, axis=-1).mean() * 1000))
            align_R.append(R)
            align_t.append(t)
        outs = [(o[0], o[1], o[2], o[3], j.astype(np.float32)) for o, j in zip(outs, jgs)]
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
    if align:                                                                      # 몸 방향도 고른 조각의 회전만큼 돌림
        Rs, ts = np.stack(align_R)[pick], np.stack(align_t)[pick]
        if "global_orient" in p_glob:
            go = np.asarray(p_glob["global_orient"], np.float64)
            p_glob["global_orient"] = mat_to_aa(Rs @ aa_to_mat(go.reshape(-1, 3))).reshape(go.shape).astype(np.float32)
        if "transl" in p_glob:                                                     # 근사 (회전 중심 차이만큼 어긋날 수 있음, 아래에서 쓰지 않음)
            tr = np.asarray(p_glob["transl"], np.float64)
            p_glob["transl"] = (np.einsum("tij,tj->ti", Rs, tr.reshape(-1, 3)) + ts).reshape(tr.shape).astype(np.float32)
    obs = [o[0].get("tracking", {}).get("observed_primary") for o in outs]
    r = dict(conditions=outs[0][0]["conditions"])
    if all(x is not None for x in obs):
        r["tracking"] = {"observed_primary": np.array([np.asarray(to_np(obs[c]), bool).reshape(-1)[j] for c, j in zip(pick, local)])}
    cl = [contact_logits(o[0]) for o in outs]
    if all(x is not None and len(x) == L for x in cl):                             # 접촉 로짓도 프레임마다 고른 조각에서
        r["static_conf_logits"] = np.stack([cl[c][j] for c, j in zip(pick, local)])
    info = dict(chunk_starts=starts, chunk_of_frame=pick.astype(np.int16), chunk_overlap_mm=np.concatenate(ov).astype(np.float32))
    if align:
        info.update(chunk_align_yaw_deg=np.degrees([np.arctan2(R[0, 2], R[0, 0]) for R in align_R]).astype(np.float32),
                    chunk_align_shift_m=np.stack(align_t).astype(np.float32), chunk_align_resid_mm=np.asarray(align_res, np.float32))
    info.update(shape_info)
    return r, p_cam, p_glob, J_cam, J_glob, info


SHAPE_KEYS = ("identity_coeffs", "scale_params")


def share_shape(outs, geometry, weights, method):
    """--shared-shape: 조각마다 따로 나온 몸 모양·크기를 하나로 정해 모든 조각에 넣고 관절을 다시 구한다.
    GEM-X는 identity_coeffs (1,L,128), scale_params (1,L,57)를 프레임마다 내지만 한 번 돌린 결과 안에서는 거의 같아서
    (프레임 사이 표준편차 1e-5) 조각마다 프레임 평균을 그 조각의 값으로 본다. incam과 global 값은 같아서 incam 값으로 정한다.
    S1: 조각마다 고른 프레임 수(weights)로 가중 평균. S2: 첫 조각 값.
    반환: 바꾼 outs, info (shared_shape, chunk_<key> (조각 수, D) 조각마다 원래 값, shared_<key> (D,) 정한 값)"""
    if method not in ("S1", "S2"):
        raise SystemExit(f"--shared-shape 는 S1 또는 S2: {method}")
    info = dict(shared_shape=np.asarray(method))
    shared = {}
    for key in SHAPE_KEYS:
        if key not in outs[0][1]:
            continue
        v = np.stack([to_np(o[1][key]).reshape(-1, to_np(o[1][key]).shape[-1]).astype(np.float64).mean(0) for o in outs])
        w = np.asarray(weights, np.float64)
        shared[key] = (w[:, None] * v).sum(0) / w.sum() if method == "S1" else v[0]
        info[f"chunk_{key}"] = v.astype(np.float32)
        info[f"shared_{key}"] = shared[key].astype(np.float32)
    if not shared:
        raise SystemExit("--shared-shape 인데 GEM-X 파라미터에 identity_coeffs, scale_params가 없음")

    def fill(p):
        q = dict(p)
        for key, val in shared.items():
            x = p[key]
            if torch.is_tensor(x):
                q[key] = torch.as_tensor(val, dtype=x.dtype, device=x.device).expand(x.shape).clone()
            else:
                q[key] = np.broadcast_to(val.astype(np.asarray(x).dtype), np.shape(x)).copy()
        return q

    new = []
    for r, pc, pg, _, _ in outs:
        pc, pg = fill(pc), fill(pg)
        new.append((r, pc, pg, joints_of(geometry, pc), joints_of(geometry, pg)))
    return new, info


def install_boxes():
    """--boxes-from: GEM-X가 검출·추적 대신 INJECT의 상자를 쓰게 한다."""
    import gem.inference.body_video as bv
    from gem.common.detectors.tracks import TrackResult, smooth_boxes, square_crops

    class NoDetector:                                                  # 검출기 가중치를 읽지 않음
        def __init__(self, *args, **kwargs):
            pass

    def detect_from_boxes(frames_rgb, detector, *, bbox_enlarge=1.2, tracker_options=None):
        s, n = INJECT["offset"], len(frames_rgb)
        b = np.asarray(INJECT["boxes"][s:s + n], np.float32)
        obs = np.asarray(INJECT["observed"][s:s + n], bool)
        ids = np.asarray(INJECT["track_id"][s:s + n], np.int32)
        if len(b) != n:
            raise SystemExit(f"상자 {len(b)}개, 프레임 {n}개 (시작 {s})")
        seen = np.flatnonzero(obs)
        span = (int(seen[0]), int(seen[-1])) if len(seen) else (0, n - 1)
        empty = [np.zeros((0, 4), np.float32) for _ in range(n)]
        return TrackResult(np.arange(n), b, square_crops(smooth_boxes(b), bbox_enlarge), ids, obs, span,
                           [b[i:i + 1] for i in range(n)], empty, [b[i:i + 1] for i in range(n)],
                           [np.ones(1, np.float32) for _ in range(n)],
                           ["given" if o else "given_interpolated" for o in obs])

    bv.YOLOXONNX = NoDetector
    bv.detect_track = detect_from_boxes


def with_offset(run_body_video):
    """조각(start 초)마다 상자 시작 프레임을 맞춘다."""
    def run(clip, config, device="cuda", start=0.0, duration=None, **kw):
        INJECT["offset"] = int(round(start * 30))
        return run_body_video(clip, config, device=device, start=start, duration=duration, **kw)
    return run


def add_camera_arg(ap):
    ap.add_argument("--camera-mode", choices=["static", "background"], default="static",
                    help="GEM-X camera.mode (기본 static = 전과 같음, background = 배경 특징점으로 카메라 회전 추정)")


def set_camera_mode(config, mode):
    """GEM-X 설정 파일의 기본은 background라서 static도 늘 적어 넣는다"""
    config.setdefault("camera", {})["mode"] = mode
    return config


def camera_fields(mode, r, T, name):
    """npz에 더할 카메라 항목. static이면 camera_mode 하나뿐이라 다른 키와 값은 전과 같다.
    조각으로 돌린 영상은 run_chunks가 카메라 항목을 돌려주지 않아서 camera_mode만 남는다"""
    out = dict(camera_mode=np.asarray(mode))
    cam = r.get("camera")
    if mode == "static" or cam is None:
        return out
    Rc = to_np(cam["R_w2c"]).reshape(-1, 3, 3)
    if len(Rc) != T:
        raise SystemExit(f"{name}: 카메라 회전 {len(Rc)}개, 프레임 {T}개")
    diag = cam.get("diagnostics", {})
    acc = diag.get("accepted_keyframes", [])
    out.update(camera_R_w2c=Rc.astype(np.float32), camera_skipped_frames=int(len(diag.get("skipped_samples", []))),
               camera_max_gap=int(diag.get("maximum_interpolation_gap_frames", 1 if len(acc) else 0)))
    return out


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
    ap.add_argument("--align-chunks", action="store_true", help="--chunk-sec 조각의 세계 좌표를 겹친 구간으로 이어 맞춤 (주지 않으면 전과 같음)")
    ap.add_argument("--shared-shape", choices=("S1", "S2"), default=None,
                    help="--chunk-sec 조각의 몸 모양·크기를 하나로: S1 고른 프레임 수 가중 평균, S2 첫 조각 (주지 않으면 전과 같음)")
    ap.add_argument("--save-contact", action="store_true", help="GEM-X 발·손 접촉 로짓(static_conf_logits, T×6)도 저장 (주지 않으면 저장하는 키가 전과 같음)")
    add_camera_arg(ap)
    ap.add_argument("--boxes-from", default=None, help="s60_person_track.py가 만든 상자 폴더 (주지 않으면 GEM-X 기본 검출·고르기)")
    a = ap.parse_args()

    from gem.inference.body_video import load_body_video_config, run_body_video
    from gem.motion.frontend.joint_sets import SOMA77_JOINT_NAMES
    from gem.motion.geometry import MotionGeometry

    config = load_body_video_config(a.config)
    set_camera_mode(config, a.camera_mode)
    geometry = MotionGeometry(a.soma_assets, device="cuda", apply_correctives=False)
    if a.boxes_from:
        install_boxes()
        run_body_video = with_offset(run_body_video)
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
        if a.boxes_from:
            box_path = Path(a.boxes_from) / dst.relative_to(out_dir)
            bz = np.load(box_path, allow_pickle=True)
            if not np.array_equal(bz["src_frames"], src_frames):
                raise SystemExit(f"{v.name}: 상자 파일의 src_frames가 다시 쓴 영상과 다름 ({box_path})")
            INJECT.update(boxes=bz["boxes_xyxy"], observed=bz["observed"], track_id=bz["track_id"], offset=0)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        n_clip = len(src_frames)
        L = int(round(a.chunk_sec * 30)) if a.chunk_sec else None
        try:
            if L is None or n_clip <= L:
                r = run_body_video(clip, config, device="cuda")
                p_cam, p_glob = r["pred_soma_params_incam"], r["pred_soma_params_global"]
                J_cam, J_glob = joints_of(geometry, p_cam), joints_of(geometry, p_glob)
                chunk_info = None
            else:
                r, p_cam, p_glob, J_cam, J_glob, chunk_info = run_chunks(clip, config, geometry, n_clip, L, run_body_video, align=a.align_chunks,
                                                                            shared_shape=a.shared_shape)
        except ValueError as e:                                        # background 카메라 추정 실패 (GEM-X는 static으로 바꾸지 않고 오류를 낸다)
            if a.camera_mode == "static":
                raise
            print(f"[fail] {v.name}: {e}", flush=True)
            w.writerow([str(v.relative_to(a.videos)) if a.recursive else v.name, "fail", f"camera {a.camera_mode}: {e}"])
            log.flush()
            continue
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
        if a.boxes_from:
            save["boxes_from"] = np.asarray(str(box_path))
        save.update(camera_fields(a.camera_mode, r, T, v.name))
        if a.save_contact:
            cl = contact_logits(r)
            if cl is None or len(cl) != T:
                raise SystemExit(f"{v.name}: --save-contact 인데 접촉 로짓이 없거나 프레임 수가 다름")
            save.update(static_conf_logits=cl, contact_names=np.asarray(CONTACT_NAMES))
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
