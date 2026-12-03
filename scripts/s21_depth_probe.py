"""
[21단계] 깊이 탐침: 카메라 1대의 깊이 지도로 MediaPipe 관절의 z를 바꾸면 정답에 가까워지는지 (실험 D)

왜: 실험 C에서 MediaPipe 좌표의 약점은 깊이였다(축 상관 z 0.69, x·y는 0.97 이상). 단안 깊이 추정 모델로 깊이를 채우면
    두 번째 카메라(s20의 2뷰 상한)를 얼마나 대신할 수 있는지를 같은 지표로 잰다.

하는 일
  1. c01 영상을 받고 (data/gt_aist/videos/, 저장소에 안 올림), 실험 C에서 MediaPipe에 넣은 30fps 프레임만 골라 960×540으로 줄인다
  2. Video Depth Anything-Small (Apache-2.0, 상대 깊이)로 영상 전체의 깊이를 추정한다 (GPU)
  3. MediaPipe 2D 관절 위치 주변 9×9 화소(960×540 기준)에서 상대 역깊이(disparity)의 75번째 백분위를 읽는다 → data/aist_depth/fps30/<시퀀스>.npz
     깊이 지도 자체는 저장하지 않는다.
  4. z_깊이 = −s × (D_관절 − D_엉덩이 중심). s는 시퀀스마다 하나: x·y는 MediaPipe 그대로, z만 바꿨을 때 팔다리 뼈 8개 길이가
     MediaPipe world 뼈 길이(시퀀스 중앙값)와 가장 가까운 값 (정답은 쓰지 않음)
       depth_replace  모든 관절 z = z_깊이
       depth_fuse     z = (z_MediaPipe + z_깊이) / 2
       depth_occl     visibility 0.5 이상: z_깊이 + 관절 반지름 (표면 → 관절 중심), 미만: z_MediaPipe (가린 물체의 깊이일 수 있어서)
  5. 원본, GVHMR, 2뷰(s20), 깊이 보정 3가지를 s17과 같은 프레임·지표로 비교 → results/capture/depth_probe.json, depth_probe.md,
     results/figures/capture_depth.png

사용: python s21_depth_probe.py                       # 깊이 추정(없는 시퀀스만) + 평가 + 표·그림
      python s21_depth_probe.py --eval-only           # 저장된 깊이 샘플로 평가만
      python s21_depth_probe.py --vda-dir <경로>      # Video-Depth-Anything 저장소 위치 (기본: 이 저장소 옆 폴더)
가중치: https://huggingface.co/depth-anything/Video-Depth-Anything-Small (video_depth_anything_vits.pth) 를 <vda-dir>/checkpoints/ 에
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import s16_gt_fetch_aist as s16  # noqa: E402
import s17_gt_eval as s17  # noqa: E402
import s20_two_view as s20  # noqa: E402
from common import DATA_DIR, RESULTS_DIR  # noqa: E402

WIN, PCT = 9, 75                    # 관절 주변 창 크기(960×540 기준 화소)와 백분위
SCALE_DOWN = 2                      # 1920×1080 → 960×540
VIS_THR = 0.5
# MediaPipe 번호별 관절 반지름 [m] (보이는 표면에서 관절 중심까지)
RADIUS = {11: .05, 12: .05, 13: .04, 14: .04, 15: .03, 16: .03, 23: .09, 24: .09, 25: .05, 26: .05, 27: .04, 28: .04}
MP_BONES = [(11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28)]
HIPS = [23, 24]
NAMES = ["raw", "gvhmr", "two_view", "two_view_both", "depth_replace", "depth_fuse", "depth_occl"]
LABEL = {"raw": "MediaPipe 원본", "gvhmr": "GVHMR", "two_view": "2뷰 삼각측량 (c01+c02)",
         "two_view_both": "2뷰, 두 화면 모두 검출된 프레임만", "depth_replace": "깊이 D1 대체",
         "depth_fuse": "깊이 D2 보정 (평균)", "depth_occl": "깊이 D3 가림 감안"}
PAIRS = [("raw", n) for n in ["gvhmr", "two_view", "depth_replace", "depth_fuse", "depth_occl"]] + \
        [("gvhmr", n) for n in ["two_view", "depth_replace", "depth_fuse", "depth_occl"]] + \
        [("depth_replace", "depth_occl"), ("depth_replace", "depth_fuse")]


# ------------------------------------------------------------------ 깊이 추정
def load_vda(vda_dir, device):
    import torch
    sys.path.insert(0, str(vda_dir))
    # motion_post가 불러온 제공 코드의 utils 패키지와 이름이 겹쳐서, 불러오는 동안만 비켜 둔다
    # (VDA의 utils는 __init__.py가 없는 폴더라, 경로에 제공 코드의 utils 패키지가 있으면 그쪽이 먼저 잡힌다)
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "utils" or k.startswith("utils.")}
    old_path = list(sys.path)
    sys.path[:] = [p for p in sys.path if not (Path(p or ".") / "utils" / "__init__.py").exists()]
    from video_depth_anything.video_depth import VideoDepthAnything
    sys.path[:] = old_path
    for k in [k for k in sys.modules if k == "utils" or k.startswith("utils.")]:
        del sys.modules[k]
    sys.modules.update(saved)
    model = VideoDepthAnything(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
    model.load_state_dict(torch.load(vda_dir / "checkpoints" / "video_depth_anything_vits.pth", map_location="cpu"), strict=True)
    return model.to(device).eval()


def read_frames(video, src_frames):
    """영상에서 src_frames 번호의 프레임만, RGB, 960×540"""
    import cv2
    want = set(int(i) for i in src_frames)
    cap = cv2.VideoCapture(str(video))
    out, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i in want:
            h, w = frame.shape[:2]
            out.append(cv2.cvtColor(cv2.resize(frame, (w // SCALE_DOWN, h // SCALE_DOWN), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()
    return np.stack(out)


def sample(depth, img):
    """depth: (T,H,W) 상대 역깊이, img: (T,33,4) MediaPipe 2D (1920×1080 px). 반환 (T,33): 관절 주변 창의 PCT 백분위 (검출 안 된 프레임 NaN)"""
    T, H, W = depth.shape
    out = np.full((T, 33), np.nan, np.float32)
    r = WIN // 2
    for i in range(T):
        if not np.isfinite(img[i, 0, 0]):
            continue
        xy = np.round(img[i, :, :2] / SCALE_DOWN).astype(int)
        xs, ys = np.clip(xy[:, 0], r, W - 1 - r), np.clip(xy[:, 1], r, H - 1 - r)
        for j in range(33):
            out[i, j] = np.percentile(depth[i, ys[j] - r:ys[j] + r + 1, xs[j] - r:xs[j] + r + 1], PCT)
    return out


def run_depth(seq, data, model, device):
    out = data / "aist_depth" / "fps30" / f"{seq}.npz"
    if out.exists():
        return None
    raw_dir = data / "gt_aist"
    z = np.load(data / "aist_keypoints" / "fps30" / f"{seq}.npz", allow_pickle=True)
    video = s20.video_path(raw_dir, seq, s16.CAMERA)
    s16.download(s16.VIDEO_URL + video.name, video)
    t0 = time.time()
    frames = read_frames(video, z["src_frames"])
    t_read = time.time() - t0
    assert len(frames) == len(z["src_frames"]), (len(frames), len(z["src_frames"]))
    t0 = time.time()
    depth, _ = model.infer_video_depth(frames, 30, input_size=518, device=device)
    t_infer = time.time() - t0
    D = sample(depth, z["image"].astype(np.float64))
    np.savez_compressed(out, D=D, src_frames=z["src_frames"], depth_shape=np.asarray(depth.shape),
                        depth_range=np.asarray([float(np.percentile(depth, 1)), float(np.percentile(depth, 99))]))
    return dict(frames=len(frames), read_s=t_read, infer_s=t_infer)


def mp_recheck(seq, data):
    """이 PC의 MediaPipe가 실험 C(다른 컴퓨터)와 같은 2D 점을 내는지: c01을 다시 뽑아 저장된 값과 비교 [px]"""
    z = np.load(data / "aist_keypoints" / "fps30" / f"{seq}.npz", allow_pickle=True)
    st = s16.extract(s20.video_path(data / "gt_aist", seq, s16.CAMERA), 2)
    a, b = z["image"][:, :, :2], st["image"][:, :, :2]
    n = min(len(a), len(b))
    d = np.linalg.norm(a[:n] - b[:n], axis=2)
    return dict(seq=seq, median_px=float(np.nanmedian(d)), p95_px=float(np.nanpercentile(d, 95)),
                same_detect=float((np.isfinite(a[:n, 0, 0]) == np.isfinite(b[:n, 0, 0])).mean()))


# ------------------------------------------------------------------ 깊이로 z 바꾸기
def fit_scale(world, D, m):
    """x·y는 그대로, z = −s·(D − D_엉덩이)일 때 뼈 8개 길이가 MediaPipe 뼈 길이(시퀀스 중앙값)와 가장 가까운 s"""
    from scipy.optimize import minimize_scalar
    target = np.array([np.median(np.linalg.norm(world[m][:, a] - world[m][:, b], axis=1)) for a, b in MP_BONES])
    dxy = np.stack([world[m][:, a, :2] - world[m][:, b, :2] for a, b in MP_BONES], 1)          # (N,8,2)
    dD = np.stack([D[m][:, a] - D[m][:, b] for a, b in MP_BONES], 1)                           # (N,8)
    ok = np.isfinite(dD)
    unit = float(np.nanmedian(np.abs(dD))) or 1.0

    def loss(logs):
        s = np.exp(logs) / unit
        L = np.sqrt((dxy ** 2).sum(-1) + (s * dD) ** 2)
        return float(np.nanmean(((L - target) ** 2)[ok]))

    r = minimize_scalar(loss, bounds=(np.log(1e-4), np.log(10.0)), method="bounded")
    return float(np.exp(r.x) / unit), float(np.sqrt(r.fun))


def depth_candidates(ctx, data):
    zd = np.load(data / "aist_depth" / "fps30" / f"{ctx['seq']}.npz", allow_pickle=True)
    D = zd["D"][ctx["t"]].astype(np.float64)                     # (T,33), ctx 시간축 (t는 c01 npz의 프레임 번호)
    raw, det = ctx["raw"], ctx["det"]
    m = det & np.isfinite(D).all(1)
    s, rms = fit_scale(raw, D, m)
    zdep = -s * (D - D[:, HIPS].mean(1, keepdims=True))
    zdep = np.where(np.isfinite(zdep), zdep, raw[..., 2])
    vis = ctx["image"][..., 3]
    r = np.array([RADIUS.get(j, .04) for j in range(33)])
    z_occl = np.where(vis >= VIS_THR, zdep + r - RADIUS[23], raw[..., 2])
    out = {}
    for name, zz in (("depth_replace", zdep), ("depth_fuse", (raw[..., 2] + zdep) / 2), ("depth_occl", z_occl)):
        x = raw.copy()
        x[..., 2] = zz
        out[name] = (x, det)
    ctx["depth_scale"] = dict(s=s, bone_rms_m=rms, occluded_frac=float((vis[det][:, [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]] < VIS_THR).mean()))
    return out


# ------------------------------------------------------------------ 표와 그림
def fmt(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def fmt_p(p, nd=1):
    if p is None or not p["n"]:
        return "-"
    return f"{p['mean']:+.{nd}f} [{p['ci'][0]:+.{nd}f}, {p['ci'][1]:+.{nd}f}]"


def write_md(res, out):
    S = res["summary"]["all"]
    L = ["# D: 깊이 탐침과 2뷰 상한 (AIST++ 30시퀀스, 30fps)", "",
         "`scripts/s20_two_view.py`(2뷰), `scripts/s21_depth_probe.py`(깊이, 평가)가 만든 표. 지표와 프레임은 실험 C(`s17_gt_eval.py`)와 같다. "
         "차이는 시퀀스별 짝 차이의 평균과 부트스트랩 95% 구간(시퀀스 단위 1만 번, 시드 0). 낮을수록 좋음 (상관은 높을수록).", "",
         "| 비교 대상 | MPJPE 전체 | 발목 빠름 | 골반 회전 빠름 | PA-MPJPE 전체 | 발목 빠름 | 골반 회전 빠름 | 무릎 각도 | 엉덩이 각도 | 팔꿈치 각도 | 뼈 길이 변동 [%] | 가속도 오차 | 깊이 상관 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in NAMES:
        m = S["means"][n]
        L.append(f"| {LABEL[n]} | " + " | ".join(fmt(m[k]) for k in ["mpjpe_cam_all", "mpjpe_cam_fast", "mpjpe_cam_rot", "pa_mpjpe_all",
                                                                      "pa_mpjpe_fast", "pa_mpjpe_rot", "ang_knee_all", "ang_hip_all", "ang_elbow_all",
                                                                      "bone_cv", "accel"]) + f" | {fmt(m['corr_z'], 2)} |")
    L += ["", "짝 차이 (바꾼 것 − 기준, [95% 구간], 낮아진 시퀀스 수)", "",
          "| 기준 → 바꾼 것 | MPJPE 전체 | 발목 빠름 | 골반 회전 빠름 | PA-MPJPE 전체 | 발목 빠름 | 골반 회전 빠름 | 낮아진 시퀀스 (MPJPE / PA) |",
          "|---|---|---|---|---|---|---|---|"]
    for a, b in PAIRS:
        p = S["paired"][f"{b}-{a}"]
        L.append(f"| {LABEL[a]} → {LABEL[b]} | " + " | ".join(fmt_p(p[k]) for k in ["mpjpe_cam_all", "mpjpe_cam_fast", "mpjpe_cam_rot",
                                                                                   "pa_mpjpe_all", "pa_mpjpe_fast", "pa_mpjpe_rot"])
                 + f" | {p['mpjpe_cam_all']['n_lower']}/{p['mpjpe_cam_all']['n']} / {p['pa_mpjpe_all']['n_lower']}/{p['pa_mpjpe_all']['n']} |")
    L += ["", "장르별 (MPJPE / PA-MPJPE 전체)", "", "| 비교 대상 | 브레이크 (16) | 나머지 (14) |", "|---|---|---|"]
    for n in NAMES:
        g, o = res["summary"]["gBR"]["means"][n], res["summary"]["other"]["means"][n]
        L.append(f"| {LABEL[n]} | {fmt(g['mpjpe_cam_all'])} / {fmt(g['pa_mpjpe_all'])} | {fmt(o['mpjpe_cam_all'])} / {fmt(o['pa_mpjpe_all'])} |")
    c, e = res["checks"], res["env"]
    L += ["", "확인", "",
          f"- 구간 기준값: 발목 속도 {res['thresholds']['fast']:.2f} m/s 이상, 골반 회전 {res['thresholds']['rot']:.0f}도/s 이상.",
          f"- c02 시간 맞춤 (정답 투영 − c02 MediaPipe 2D 거리 중앙값, 정답 프레임 lag −3~+3): "
          + ", ".join(f"{k}: {v:.1f}" for k, v in c["c02_sync_px"].items()) + " px.",
          f"- 삼각측량 재투영 거리 중앙값: c01 {c['reproj_c01_px']:.1f}px, c02 {c['reproj_c02_px']:.1f}px. c02 검출 {c['c02_detected'] * 100:.1f}%, "
          f"c02가 없어 c01 원본으로 채운 프레임 {c['two_view_filled']}개 (평가 {c['n_eval']}프레임 중).",
          f"- 깊이 스케일: 뼈 길이 맞춤 잔차 중앙값 {c['depth_bone_rms_m'] * 100:.1f}cm. visibility {VIS_THR} 미만인 몸 관절 비율 {c['occluded_frac'] * 100:.1f}%.",
          f"- MediaPipe 다시 뽑기 (c01 {c['mp_recheck']['seq']}): 저장된 2D와의 거리 중앙값 {c['mp_recheck']['median_px']:.2f}px, "
          f"95% {c['mp_recheck']['p95_px']:.2f}px, 검출 여부 일치 {c['mp_recheck']['same_detect'] * 100:.1f}%." if c.get("mp_recheck") else "",
          "", "실행 환경", "",
          f"- GPU {e['gpu']}, torch {e['torch']}, MediaPipe {e['mediapipe']}, 깊이 모델 Video-Depth-Anything-Small (커밋 {e['vda_commit']}, 가중치 sha256 {e['vda_sha256'][:12]}…).",
          f"- 시간: c02 MediaPipe 추출 {e['c02_extract_min']:.1f}분 (CPU 프로세스 6개), 깊이 추정 {e['depth_infer_min']:.1f}분 (GPU, {e['depth_frames']}프레임, "
          f"영상 읽기 {e['depth_read_min']:.1f}분 별도), 평가 {e['eval_min']:.1f}분."]
    (out / "depth_probe.md").write_text("\n".join(x for x in L if x is not None) + "\n", encoding="utf-8")


def figure(res, path):
    S = res["summary"]["all"]
    names = ["raw", "depth_replace", "depth_fuse", "depth_occl", "gvhmr", "two_view"]
    short = {"raw": "원본", "depth_replace": "깊이 D1\n대체", "depth_fuse": "깊이 D2\n평균", "depth_occl": "깊이 D3\n가림 감안",
             "gvhmr": "GVHMR", "two_view": "2뷰\n삼각측량"}
    color = {"raw": "#666666", "depth_replace": "#8fbbe8", "depth_fuse": "#5a9be0", "depth_occl": "#257de0", "gvhmr": "#e08a25", "two_view": "#2a9d55"}
    plt.rcParams["font.family"] = [f for f in ["Malgun Gothic", "AppleGothic", "NanumGothic"] if any(f == x.name for x in matplotlib.font_manager.fontManager.ttflist)] + ["DejaVu Sans"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, key, title in ((axes[0], "mpjpe_cam", "MPJPE (엉덩이 중심) [mm]"), (axes[1], "pa_mpjpe", "PA-MPJPE [mm]")):
        x = np.arange(3)
        w = 0.8 / len(names)
        for i, n in enumerate(names):
            vals = [S["means"][n][f"{key}_{s}"] for s in s17.SEGMENTS]
            ax.bar(x + (i - (len(names) - 1) / 2) * w, vals, w, color=color[n], label=short[n].replace("\n", " "))
        ax.set_xticks(x, ["전체", "발목 빠름", "골반 회전 빠름"])
        ax.set_title(title, fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(names), fontsize=8, frameon=False)
    ax = axes[2]
    seqs = sorted(res["per_seq"])
    for i, n in enumerate(names):
        y = [res["per_seq"][s][n]["mpjpe_cam_all"] - res["per_seq"][s]["raw"]["mpjpe_cam_all"] for s in seqs if n in res["per_seq"][s]]
        ax.scatter(np.full(len(y), i) + np.linspace(-0.25, 0.25, len(y)), y, s=10, color=color[n])
        ax.hlines(np.mean(y), i - 0.3, i + 0.3, color="#191919")
    ax.axhline(0, color="#c2c2c2", lw=1)
    ax.set_xticks(range(len(names)), [short[n] for n in names], fontsize=8)
    ax.set_title("시퀀스별 MPJPE 차이 (− 원본) [mm]", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    ap.add_argument("--vda-dir", default=str(Path(__file__).resolve().parents[2] / "Video-Depth-Anything"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()
    import hashlib
    import subprocess

    import mediapipe
    import torch
    data, results_dir, vda_dir = Path(a.data_dir), Path(a.results_dir), Path(a.vda_dir)
    (data / "aist_depth" / "fps30").mkdir(parents=True, exist_ok=True)
    subset = (data / "aist_gt" / "subset.txt").read_text().split()
    times_path = data / "aist_depth" / "fps30" / "times.json"
    times = json.load(open(times_path, encoding="utf-8")) if times_path.exists() else {}

    if not a.eval_only:
        model = load_vda(vda_dir, a.device)
        for seq in subset:
            info = run_depth(seq, data, model, a.device)
            if info:
                times[seq] = info
                json.dump(times, open(times_path, "w", encoding="utf-8"), indent=1)
                print(f"[깊이] {seq}: {info['frames']} frames, 추론 {info['infer_s']:.1f}s, 읽기 {info['read_s']:.1f}s", flush=True)
        if "mp_recheck" not in times:
            times["mp_recheck"] = mp_recheck(subset[0], data)
            json.dump(times, open(times_path, "w", encoding="utf-8"), indent=1)
            print("[MediaPipe 다시 뽑기]", times["mp_recheck"])

    t0 = time.time()
    results, frames, extra = {}, {}, {}
    for seq in subset:
        ctx = s20.prepare(seq, data)
        cands = {**s20.base_candidates(ctx), **s20.two_view_candidates(ctx, data), **depth_candidates(ctx, data)}
        results[seq] = {n: s20.measure(ctx, x, m) for n, (x, m) in cands.items()}
        frames[seq] = s20.frame_info(ctx)
        extra[seq] = dict(two_view_filled=ctx["two_view_filled"], n_eval=int(ctx["det"].sum()), **ctx["depth_scale"])
        r = results[seq]
        print(f"[평가] {seq}: " + ", ".join(f"{n} {r[n][0]['n_eval'] and np.nanmean(r[n][1]['mpjpe_cam']):.0f}" for n in NAMES if n in r), flush=True)
    res = s20.aggregate(results, frames, NAMES, PAIRS)
    t_eval = time.time() - t0

    chk = json.load(open(data / "aist_two_view" / "fps30" / "check.json", encoding="utf-8"))
    info = chk["info"]
    res["checks"] = dict(
        n_eval=sum(e["n_eval"] for e in extra.values()),
        two_view_filled=sum(e["two_view_filled"] for e in extra.values()),
        c02_detected=float(np.mean([info[s]["c02_detected"] for s in subset])),
        c02_sync_px={k: float(np.mean([info[s]["sync_px"][k] for s in subset])) for k in info[subset[0]]["sync_px"]},
        reproj_c01_px=float(np.mean([info[s]["reproj_px"]["c01"] for s in subset])),
        reproj_c02_px=float(np.mean([info[s]["reproj_px"]["c02"] for s in subset])),
        depth_bone_rms_m=float(np.median([e["bone_rms_m"] for e in extra.values()])),
        occluded_frac=float(np.mean([e["occluded_frac"] for e in extra.values()])),
        mp_recheck=times.get("mp_recheck"), per_seq=extra)
    dt = [v for k, v in times.items() if k != "mp_recheck"]
    try:
        commit = subprocess.run(["git", "-C", str(vda_dir), "log", "-1", "--format=%h"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = "?"
    res["env"] = dict(gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, torch=torch.__version__,
                      mediapipe=mediapipe.__version__, vda_commit=commit,
                      vda_sha256=hashlib.sha256((vda_dir / "checkpoints" / "video_depth_anything_vits.pth").read_bytes()).hexdigest(),
                      depth_frames=int(sum(v["frames"] for v in dt)), depth_infer_min=sum(v["infer_s"] for v in dt) / 60,
                      depth_read_min=sum(v["read_s"] for v in dt) / 60, c02_extract_min=chk["extract_seconds"] / 60, eval_min=t_eval / 60,
                      settings=dict(window=WIN, percentile=PCT, scale_down=SCALE_DOWN, vis_thr=VIS_THR, radius=RADIUS, second_camera=s20.CAM2))
    out = results_dir / "capture"
    json.dump(res, open(out / "depth_probe.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    write_md(res, out)
    figure(res, results_dir / "figures" / "capture_depth.png")
    print((out / "depth_probe.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
