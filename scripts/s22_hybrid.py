"""
[22단계] 하이브리드: GVHMR 결과에 내 후처리(높이 복원, 디딘 발 고정, 떨림 제거)를 하나씩 붙여 본다 (실험 G)

왜: 실험 H에서 GVHMR은 자세는 훨씬 정확했지만(MPJPE 85mm 대 126mm) 골반 높이는 내 후처리가 더 정확했다(4.9 대 6.4cm).
    GVHMR의 3D 몸에 내 후처리의 단계를 붙이면 둘의 좋은 점이 합쳐지는지, AIST++ 정답으로 잰다.

좌표
  세계 좌표 W: GVHMR의 joints_global (중력에 맞춘 y 위, 몸 전체의 이동이 들어 있음). 발 고정·떨림 제거는 여기서 한다.
  카메라 좌표 C: GVHMR의 joints_incam. 자세 지표는 실험 H처럼 여기서 잰다 (y를 뒤집고 엉덩이 중심).
  W에서 고친 결과는 프레임마다 W→C 회전(같은 몸의 두 좌표를 맞춰 구함)으로 카메라 좌표로 옮겨서 잰다.
  높이 복원(motion_post.height)은 카메라 좌표의 몸 + 화면 좌표로 골반 높이를 구하고, 그 값으로 W의 수직 위치만 바꾼다.

비교 대상 (G0이 기준, 한 번에 하나만)
  G0    GVHMR 단독
  Ga    + 높이 복원 (닿음 판정·공중 높이에 MediaPipe 2D)
  Ga2   + 높이 복원 (2D를 GVHMR 관절의 화면 투영으로. Ga와 2D만 다름)
  Gb    + 디딘 발 고정 (세계 좌표, 발 닿음은 MediaPipe 2D)
  Gc    + 떨림 제거 (Butterworth 6Hz)
  Gabc  떨림 제거 → 발 고정 → 높이 (내 후처리와 같은 순서)

지표: s17과 같은 MPJPE·PA-MPJPE·관절 각도·가속도 오차(구간별), 골반 높이 RMSE, 점프 높이 오차,
      발 미끄러짐 = 정답에서 발이 디뎌져 있는 프레임의 추정 발목 세계 수평 속도 [cm/s]
출력: results/capture/hybrid.json, hybrid.md, results/figures/capture_hybrid.png
사용: python s22_hybrid.py
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import motion_post as pp  # noqa: E402
import s17_gt_eval as ev  # noqa: E402
from common import DATA_DIR, RESULTS_DIR  # noqa: E402
from s18_hmr_to_mediapipe import FLIP, project, smplx_to_mp33  # noqa: E402

VARIANTS = ["G0", "Ga", "Ga2", "Gb", "Gc", "Gabc"]
LABEL = {"G0": "GVHMR", "Ga": "+ height (MediaPipe 2D)", "Ga2": "+ height (GVHMR 2D)", "Gb": "+ foot lock",
         "Gc": "+ smoothing", "Gabc": "+ all three"}
KO = {"G0": "GVHMR 단독", "Ga": "+ 높이 복원 (MediaPipe 2D)", "Ga2": "+ 높이 복원 (GVHMR 투영 2D)", "Gb": "+ 디딘 발 고정",
      "Gc": "+ 떨림 제거", "Gabc": "+ 셋 다"}
FRAME_KEYS = ["mpjpe_cam", "pa_mpjpe", "ang_knee", "ang_hip", "ang_elbow"]
HIPS, ANKLES = [pp.L_HIP, pp.R_HIP], [pp.L_ANKLE, pp.R_ANKLE]
EXTRA_WORLDS = None  # s36_foot_slide.py가 비교 대상을 더 끼우는 자리: 함수(W, 정보) → {이름: 세계 좌표}. None이면 원래대로
HEIGHT_FN = None   # s26_flight_fix.py가 높이 복원을 바꿔 끼우는 자리. None이면 원래대로 (실험 G의 숫자가 그대로 나옴)


def world_to_cam_rot(W, C):
    """프레임마다 세계 좌표 W를 카메라 좌표 C로 보내는 회전 (같은 몸이라 오차 없이 맞음). W, C: (T,33,3)"""
    A, B = W - W.mean(1, keepdims=True), C - C.mean(1, keepdims=True)
    U, _, Vt = np.linalg.svd(np.transpose(A, (0, 2, 1)) @ B)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.stack([np.ones_like(d), np.ones_like(d), d], 1)
    return (U * D[:, None, :]) @ Vt                     # A @ R ≈ B


def to_npz_frame(W, R):
    """세계 좌표 → 카메라 방향, y 위, 엉덩이 중심 (s18과 같은 방향)"""
    q = ((W - W.mean(1, keepdims=True)) @ R) * FLIP
    return q - q[:, HIPS].mean(1, keepdims=True)


def set_pelvis_height(W, h):
    out = W.copy()
    out[:, :, 1] += (h - W[:, HIPS, 1].mean(1))[:, None]
    return out


def gt_foot_contact(gt_cm):
    """정답에서 발이 디뎌져 있는 프레임 (발마다): 발목이 서 있을 때 높이에서 5cm 안이고 수평 속도 0.5 m/s 미만. 정답의 60fps로 계산"""
    g = gt_cm / 100.0
    out = []
    for a in (ev.L_AN, ev.R_AN):
        stand = np.percentile(g[:, a, 1], 10)
        speed = np.linalg.norm(np.gradient(g[:, a][:, [0, 2]], axis=0), axis=1) * 60.0
        out.append((g[:, a, 1] < stand + 0.05) & (speed < 0.5))
    return np.stack(out, 1)


def foot_slide(ank, contact, consecutive, fps):
    """디딘 프레임에서 발목의 수평 속도 평균 [cm/s]. ank: (T,2,3) 세계 좌표, contact: (T,2), consecutive: 앞 프레임과 이어진 프레임"""
    v = np.linalg.norm(np.diff(ank[:, :, [0, 2]], axis=0), axis=2) * fps * 100
    m = contact[1:] & contact[:-1] & consecutive[1:, None]
    return float(v[m].mean()) if m.sum() >= 10 else None


def evaluate(seq, kp_dir, gt_dir, hmr_dir, thr):
    d = ev.load_sequence(seq, kp_dir, gt_dir)
    z = np.load(hmr_dir / (seq.replace("_cAll_", "_c01_") + ".npz"))
    fps, frames = d["fps"], d["frames"]
    n_gt = len(d["gt"])
    t = np.arange(frames.min(), frames.max() + 1)
    gi = np.round(d["src_frames"][t] * 60.0 / d["src_fps"]).astype(int)
    keep = gi < n_gt
    pos = np.clip(np.searchsorted(z["src_frames"], d["src_frames"][t]), 0, len(z["src_frames"]) - 1)
    assert (z["src_frames"][pos] == d["src_frames"][t]).all(), f"{seq}: GVHMR 프레임이 빠져 있음"
    det = np.isin(t, frames)[keep]
    ok3 = det.copy()
    ok3[1:] &= det[:-1]
    ok3[:-1] &= det[1:]
    ok3[[0, -1]] = False

    names = z["joint_names"]
    C = smplx_to_mp33(z["joints_incam"], names)[pos].astype(np.float64)      # 카메라 좌표 (y 아래)
    W = smplx_to_mp33(z["joints_global"], names)[pos].astype(np.float64)     # 세계 좌표 (y 위)
    R = world_to_cam_rot(W, C)
    base = to_npz_frame(W, R)
    direct = C * FLIP
    direct -= direct[:, HIPS].mean(1, keepdims=True)
    rot_resid = float(np.abs(base - direct).max() * 1000)                    # 확인: 회전으로 옮긴 것과 직접 얻은 것의 차이 [mm]

    # 화면 좌표와 닿음 판정 (실험 C와 같은 설정: 실제 영상 모드, 바닥선 3초 창)
    _, _, img_mp, _ = pp.fill_gaps(frames, d["world"], d["image"])
    img_gv = project(C, z["K"])[..., :2].astype(np.float64)

    def contact_of(img):
        pp.CONTACT.update(window_s=3.0, fps=fps, tol=0.04)
        img_s = pp.smooth(pp.hampel(img, floor=2.0)[0], fps)
        contact, ground_px, leg_px = pp.detect_contact(img_s)
        return img_s, contact, ground_px, pp.foot_contact_each(img_s, ground_px, leg_px)

    def my_height(Wx, img):
        """내 방식의 골반 높이: 카메라 좌표의 몸 + 화면 좌표"""
        if HEIGHT_FN is not None:
            return HEIGHT_FN(to_npz_frame(Wx, R), img, fps, Wx)
        img_s, contact, ground_px, _ = contact_of(img)
        out, _, _ = pp.height(to_npz_frame(Wx, R), img_s, contact, fps, ground_px)
        return out[:, HIPS, 1].mean(1)

    _, _, _, feet_mp = contact_of(img_mp)
    worlds = {"G0": W, "Ga": set_pelvis_height(W, my_height(W, img_mp)), "Ga2": set_pelvis_height(W, my_height(W, img_gv)),
              "Gb": pp.foot_lock(W, feet_mp, fps)[0], "Gc": pp.smooth(W, fps)}
    Wabc = pp.foot_lock(pp.smooth(W, fps), feet_mp, fps)[0]
    worlds["Gabc"] = set_pelvis_height(Wabc, my_height(Wabc, img_mp))
    if EXTRA_WORLDS is not None:
        worlds.update(EXTRA_WORLDS(W, dict(seq=seq, R=R, C=C, img_gv=img_gv, fps=fps, keep=keep)))

    # 정답
    flip = np.array([1.0, -1.0, 1.0])
    g_cam = ev.centered((d["gt"][gi[keep]] @ d["R"].T + d["t"]) * flip / 100.0)
    sig = ev.gt_signals(d)
    gt_h, air = sig["pelvis_h"][gi[keep]], sig["air"][gi[keep]]
    jumps = [(s, e) for s, e in ev.runs_min(air, max(3, int(round(0.1 * fps)))) if s > 0 and e < keep.sum() - 1]
    acc_g = np.zeros_like(g_cam)
    acc_g[1:-1] = (g_cam[2:] - 2 * g_cam[1:-1] + g_cam[:-2]) * fps ** 2
    gt_contact = gt_foot_contact(d["gt"])[gi[keep]]
    consecutive = det.copy()
    consecutive[1:] &= det[:-1]
    gt_ank = d["gt"][gi[keep]][:, [ev.L_AN, ev.R_AN]] / 100.0
    masks = dict(all=det, fast=det & (sig["ankle_speed"][gi[keep]] >= thr["fast"]), rot=det & (sig["yaw_rate"][gi[keep]] >= thr["rot"]))

    out = dict(seq=seq, n_eval=int(det.sum()), rot_resid_mm=rot_resid, n_jumps=len(jumps),
               gt_contact_frames=int(gt_contact.any(1).sum()), gt_slide=foot_slide(gt_ank, gt_contact, consecutive, fps),
               gt_lift=[ev.lift(gt_h, s, e) for s, e in jumps], variants={})
    for name, Wx in worlds.items():
        Wk = Wx[keep]
        p = ev.centered(to_npz_frame(Wx, R)[keep][:, ev.COCO2MP])
        fr = {"mpjpe_cam": np.linalg.norm(p[:, ev.BODY] - g_cam[:, ev.BODY], axis=2).mean(1) * 1000}
        aligned, _ = ev.procrustes(p[:, ev.BODY], g_cam[:, ev.BODY])
        fr["pa_mpjpe"] = np.linalg.norm(aligned - g_cam[:, ev.BODY], axis=2).mean(1) * 1000
        for key, triples in ev.ANGLES.items():
            fr[f"ang_{key}"] = np.mean([np.abs(ev.joint_angle(p, *tr) - ev.joint_angle(g_cam, *tr)) for tr in triples], axis=0)
        acc_p = np.zeros_like(p)
        acc_p[1:-1] = (p[2:] - 2 * p[1:-1] + p[:-2]) * fps ** 2
        v = dict(accel=float(np.linalg.norm(acc_p[ok3][:, ev.BODY] - acc_g[ok3][:, ev.BODY], axis=2).mean()),
                 foot_slide=foot_slide(Wk[:, ANKLES], gt_contact, consecutive, fps))
        v.update(ev.height_metrics(Wk[:, HIPS, 1].mean(1), gt_h, det, jumps))
        for key in fr:
            for sname, m in masks.items():
                v[f"{key}_{sname}"] = float(fr[key][m].mean()) if m.sum() >= ev.MIN_SEG_FRAMES else None
        out["variants"][name] = v
    return out


def summarize(per_seq):
    seqs = list(per_seq)
    col = lambda var, k: {s: per_seq[s]["variants"][var].get(k) for s in seqs}   # noqa: E731
    mean = lambda dct: float(np.mean([x for x in dct.values() if x is not None]))  # noqa: E731
    keys = [f"{k}_{s}" for k in FRAME_KEYS for s in ev.SEGMENTS] + ["accel", "height_rmse", "foot_slide"]
    summ = dict(n=len(seqs), means={v: {k: mean(col(v, k)) for k in keys} for v in VARIANTS}, minus_G0={})
    for v in VARIANTS[1:]:
        summ["minus_G0"][v] = {k: ev.paired(col("G0", k), col(v, k)) for k in keys}
    summ["Ga2_minus_Ga"] = {k: ev.paired(col("Ga", k), col("Ga2", k)) for k in ("height_rmse",)}
    jumps = [dict(seq=s, gt=g, **{v: per_seq[s]["variants"][v]["jump_lift"][i] for v in VARIANTS})
             for s in seqs for i, g in enumerate(per_seq[s]["gt_lift"])]
    jump = dict(n=len(jumps), n_seq=len({j["seq"] for j in jumps}))
    for v in VARIANTS:
        err = np.array([j[v] - j["gt"] for j in jumps]) * 100
        jump[v] = dict(mae_cm=float(np.abs(err).mean()), bias_cm=float(err.mean()))
    summ["jump"] = jump
    summ["gt_slide"] = float(np.mean([per_seq[s]["gt_slide"] for s in seqs if per_seq[s]["gt_slide"] is not None]))
    summ["rot_resid_mm_max"] = float(max(per_seq[s]["rot_resid_mm"] for s in seqs))
    return summ, jumps


def write_md(r, path):
    s = r["summary"]
    m, d = s["means"], s["minus_G0"]
    f, fd = ev.fmt, ev.fmt_diff
    lines = ["# 하이브리드: GVHMR + 내 후처리 (실험 G)", "",
             f"`scripts/s22_hybrid.py`가 만든 표. AIST++ {s['n']}시퀀스, 30fps, MediaPipe가 검출한 프레임. 차이는 (바꾼 것 − GVHMR 단독), [ ]는 시퀀스 단위 부트스트랩 95% 구간.",
             f"확인: 세계→카메라 회전으로 옮긴 G0과 GVHMR 카메라 좌표의 차이 최대 {s['rot_resid_mm_max']:.3f}mm.", "",
             "| 비교 대상 | MPJPE [mm] | PA-MPJPE [mm] | 가속도 오차 [m/s²] | 골반 높이 RMSE [cm] | 발 미끄러짐 [cm/s] | 점프 높이 오차 [cm] |", "|---|---|---|---|---|---|---|"]
    for v in VARIANTS:
        lines.append(f"| {v} {KO[v]} | {f(m[v]['mpjpe_cam_all'])} | {f(m[v]['pa_mpjpe_all'])} | {f(m[v]['accel'])} | {f(m[v]['height_rmse'], 2)} | "
                     f"{f(m[v]['foot_slide'])} | {f(s['jump'][v]['mae_cm'])} |")
    lines += ["", f"정답 자체의 발 미끄러짐(같은 프레임, 정답 발목): {s['gt_slide']:.1f} cm/s. 점프는 정답 체공 구간 {s['jump']['n']}개 ({s['jump']['n_seq']}시퀀스).", "",
              "| 바꾼 것 − G0 | MPJPE | MPJPE fast | MPJPE rot | PA-MPJPE | 무릎 각도 [도] | 가속도 오차 | 골반 높이 RMSE [cm] | 발 미끄러짐 [cm/s] |", "|---|---|---|---|---|---|---|---|---|"]
    for v in VARIANTS[1:]:
        x = d[v]
        lines.append(f"| {v} | {fd(x['mpjpe_cam_all'])} | {fd(x['mpjpe_cam_fast'])} | {fd(x['mpjpe_cam_rot'])} | {fd(x['pa_mpjpe_all'])} | {fd(x['ang_knee_all'], 2)} | "
                     f"{fd(x['accel'])} | {fd(x['height_rmse'], 2)} ({x['height_rmse']['n_lower']}/{x['height_rmse']['n']}) | "
                     f"{fd(x['foot_slide'])} ({x['foot_slide']['n_lower']}/{x['foot_slide']['n']}) |")
    lines += ["", f"Ga2 − Ga 골반 높이 RMSE: {fd(s['Ga2_minus_Ga']['height_rmse'], 2)} cm", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def figure(r, path):
    s = r["summary"]
    m, d = s["means"], s["minus_G0"]
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
    cols = ["#666666", "#257de0", "#7fb2ee", "#f47230", "#00b894", "#191919"]
    x = np.arange(len(VARIANTS))
    for a, key, title in ((ax[0], "pa_mpjpe_all", "PA-MPJPE (mm)"), (ax[1], "height_rmse", "Pelvis height RMSE (cm)"),
                          (ax[2], "foot_slide", "Foot sliding at GT contact (cm/s)"), (ax[3], "accel", "Acceleration error (m/s²)")):
        vals = [m[v][key] for v in VARIANTS]
        a.bar(x, vals, 0.7, color=cols)
        for i, v in enumerate(VARIANTS):
            a.text(i, vals[i], f"{vals[i]:.1f}", ha="center", va="bottom", fontsize=8, color="#191919")
            if i and not (d[v][key]["ci"][0] <= 0 <= d[v][key]["ci"][1]):
                a.text(i, vals[i] * 0.5, "*", ha="center", va="center", fontsize=14, color="white")
        a.set_xticks(x, VARIANTS, fontsize=8)
        a.set_title(title, loc="left", fontsize=10, color="#191919")
        a.set_ylim(0, max(vals) * 1.18)
    if s.get("gt_slide"):
        ax[2].axhline(s["gt_slide"], color="#c2c2c2", lw=1, ls="--")
        ax[2].text(-0.45, s["gt_slide"] - 0.5, "ground truth", ha="left", va="top", fontsize=8, color="#c2c2c2")
    fig.suptitle("AIST++ 30 sequences. G0 = GVHMR alone; * = differs from G0 (95% CI excludes 0). "
                 "Ga/Ga2 height from MediaPipe/GVHMR 2D, Gb foot lock, Gc smoothing", x=0.01, ha="left", fontsize=9, color="#666666")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    a = ap.parse_args()
    data, res = Path(a.data_dir), Path(a.results_dir)
    thr_c = json.load(open(res / "capture" / "aist_fps30.json", encoding="utf-8"))["thresholds"]
    thr = dict(fast=thr_c["fast_ankle_speed_mps"], rot=thr_c["rot_yaw_rate_dps"])       # 실험 C에서 정한 구간 기준값 그대로
    per_seq = {}
    for seq in (data / "aist_gt" / "subset.txt").read_text().split():
        per_seq[seq] = evaluate(seq, data / "aist_keypoints" / "fps30", data / "aist_gt", data / "gvhmr_out" / "aist", thr)
        v = per_seq[seq]["variants"]
        print(f"[ok] {seq}: MPJPE G0 {v['G0']['mpjpe_cam_all']:.0f} Gabc {v['Gabc']['mpjpe_cam_all']:.0f} mm, "
              f"높이 G0 {v['G0']['height_rmse']:.1f} Ga {v['Ga']['height_rmse']:.1f} cm")
    summ, jumps = summarize(per_seq)
    r = dict(thresholds=thr, summary=summ, jumps=jumps, per_seq=per_seq)
    json.dump(r, open(res / "capture" / "hybrid.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    write_md(r, res / "capture" / "hybrid.md")
    figure(r, res / "figures" / "capture_hybrid.png")


if __name__ == "__main__":
    main()
