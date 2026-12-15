"""
[81단계] GEM-X 카메라 모드 static과 background를 AIST++ 정답으로 비교한다 (계획: docs/mocap/mocap_camera.md, 결과를 보기 전에 커밋)

세트
  A          AIST++ 처음 30시퀀스 원본 c01 영상 (고정 카메라). static은 data/gemx_out/aist, background는 <work>/out/A_bg
  B_pan      s80_virtual_pan.py가 원본에서 좌우로 따라가는 창을 잘라 만든 영상. <work>/out/B_pan_static, B_pan_bg
  B_zoom     같은 방법의 줌인·줌아웃 영상. <work>/out/B_zoom_static, B_zoom_bg
시퀀스마다 GEM-X npz를 mocap/postprocess.solve(규칙 ce, C1, F1, run.py와 같은 설정)로 후처리하고 정답과 비교한다.
프레임 맞추기, 정답 카메라 좌표, 지표는 s22.evaluate, s71과 같다.
  mpjpe, pa_mpjpe [mm]  엉덩이 중심 몸 12관절, 카메라 기준. 세트 B는 정답 카메라를 가상 카메라 회전 R_v(t)로 돌린다
                        (창 가운데를 지나는 원본 광선이 광축이 되는, 기울기 없는 최소 회전)
  accel [m/s²], height_rmse [cm] (solve 뒤), foot_slide·traj_rmse (GEM-X 그대로 _raw, solve 뒤) [cm/s, cm]
  contact: C1 판정의 정밀도·재현율 개수, static_ratio: s70.static_frames가 고정 카메라로 본 프레임 비율
  w2c_spread_deg: GEM-X 세계→카메라 회전(s22.world_to_cam_rot)이 평균 회전에서 벗어난 최대 각도, cam_true_spread_deg: 같은 값의 가상 카메라 정답
  cam_err_deg: background가 추정한 프레임 간 누적 회전과 실제 가상 카메라 회전(세트 A는 단위 행렬)의 차이, 평균과 최대
  세트 B의 MediaPipe 2D는 원본 MediaPipe를 창 좌표로 옮긴 것 (u' = (u − x0)·1280/w)
짝 비교: background − static, 시퀀스 단위 부트스트랩 95% 구간 (s17.paired)
판단: A는 MPJPE 구간 상한 ≤ +1mm, 골반 높이 상한 ≤ +0.2cm. B(팬, 줌 따로)는 traj_rmse·foot_slide (solve 뒤) 상한 < 0, MPJPE 상한 ≤ +1mm
세트 C (--set-c, 참고): 움직이는 카메라 발차기 영상 5개를 run.py로 두 모드 돌린 report.json 값, 골반 기준 관절 차이, 골반 가로 경로 길이
출력: results/capture/mocap_camera.json, results/figures/mocap_camera.png
사용: python s81_camera_eval.py --work C:/3DMoCap/cam_work --set-c C:/3DMoCap/cam_work/C
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import s17_gt_eval as ev  # noqa: E402
import s22_hybrid as hy  # noqa: E402
import s36_foot_slide as s36  # noqa: E402
import s70_foot_contact as fc  # noqa: E402
from common import DATA_DIR, RESULTS_DIR  # noqa: E402
from s28_gemx_to_mediapipe import soma_names_to_mp33  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mocap"))
import postprocess  # noqa: E402

KP_DIR, GT_DIR = DATA_DIR / "aist_keypoints" / "fps30", DATA_DIR / "aist_gt"
SETS = ["A", "B_pan", "B_zoom"]
MODES = ["static", "bg"]
KEYS = ["mpjpe", "pa_mpjpe", "accel", "height_rmse", "foot_slide", "foot_slide_raw", "traj_rmse", "traj_rmse_raw", "static_ratio",
        "cam_err_mean_deg", "cam_err_max_deg", "cam_true_max_deg"]
OUT_W = 1280
FLIP = np.array([1.0, -1.0, 1.0])


def run_dir(work, set_name, mode):
    if set_name == "A" and mode == "static":
        return DATA_DIR / "gemx_out" / "aist"
    return Path(work) / "out" / f"{set_name}_{mode}"


def min_rot_to_z(a):
    """단위 벡터 a들 (N,3)을 +z로 보내는 최소 회전 (N,3,3)"""
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = np.array([0.0, 0.0, 1.0])
    v, c = np.cross(a, b), a @ b
    vx = np.zeros((len(a), 3, 3))
    vx[:, 0, 1], vx[:, 0, 2], vx[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    vx[:, 1, 0], vx[:, 2, 0], vx[:, 2, 1] = v[:, 2], -v[:, 1], v[:, 0]
    return np.eye(3) + vx + (vx @ vx) / (1 + c)[:, None, None]


def virtual_rot(crop, f):
    """원본 프레임 번호 f의 가상 카메라 회전 R_v (X_v = R_v X_원본카메라)"""
    cx, cy = crop["x0"][f] + crop["w"][f] / 2, crop["y0"][f] + crop["h"][f] / 2
    ray = np.linalg.solve(crop["K"], np.stack([cx, cy, np.ones_like(cx)]))
    return min_rot_to_z(ray.T)


def angle_deg(A, B):
    tr = np.trace(np.transpose(A, (0, 2, 1)) @ B, axis1=1, axis2=2)
    return np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))


def mp_input(z, crop):
    """GEM-X 프레임마다의 MediaPipe 2D (s72.mp_for와 같음). 세트 B는 창 좌표로 옮긴다"""
    k = np.load(KP_DIR / f"{z['_seq']}.npz", allow_pickle=True)
    idx = np.clip(np.searchsorted(k["src_frames"], z["src_frames"]), 0, len(k["image"]) - 1)
    im = k["image"].astype(np.float64)[idx]
    img = im[..., :2].copy()
    if crop is not None:
        f = z["src_frames"]
        img = (img - np.stack([crop["x0"][f], crop["y0"][f]], 1)[:, None]) * (OUT_W / crop["w"][f])[:, None, None]
    return dict(img=img, vis=im[..., 3], det=np.isin(idx, np.unique(k["data"][:, 0]).astype(int)))


def evaluate(seq, npz, crop, thr_fast, solve_kw=None):
    """solve_kw: postprocess.solve에 더 넘길 인자 (s84: bg, cam_contact, cam_thr). 없으면 예전과 같다"""
    d = ev.load_sequence(seq, KP_DIR, GT_DIR)
    z = dict(np.load(npz, allow_pickle=True))
    z["_seq"] = seq
    fps, frames = d["fps"], d["frames"]
    t = np.arange(frames.min(), frames.max() + 1)
    gi = np.round(d["src_frames"][t] * 60.0 / d["src_fps"]).astype(int)
    keep = gi < len(d["gt"])
    pos = np.clip(np.searchsorted(z["src_frames"], d["src_frames"][t]), 0, len(z["src_frames"]) - 1)
    assert (z["src_frames"][pos] == d["src_frames"][t]).all(), f"{seq}: GEM-X 프레임이 빠져 있음"
    det = np.isin(t, frames)[keep]
    ok3 = det.copy()
    ok3[1:] &= det[:-1]
    ok3[:-1] &= det[1:]
    ok3[[0, -1]] = False
    consecutive = det.copy()
    consecutive[1:] &= det[:-1]

    zz = np.load(npz, allow_pickle=True)                                # solve는 np.load 결과를 받는다
    s = postprocess.solve(zz, mp_input(z, crop), "c1", **(solve_kw or {}))
    names = z["joint_names"]
    C = soma_names_to_mp33(z["joints_incam"], names, y_down=True).astype(np.float64)[pos]
    W = s["raw"][pos]
    R = hy.world_to_cam_rot(W, C)

    src_k = d["src_frames"][t][keep]
    g_c = d["gt"][gi[keep]] @ d["R"].T + d["t"]                          # 정답 카메라 좌표 [cm] (y 아래)
    if crop is not None:
        g_c = np.einsum("tij,tkj->tki", virtual_rot(crop, src_k), g_c)
    g_cam = ev.centered(g_c * FLIP / 100.0)
    p = ev.centered(hy.to_npz_frame(W, R)[keep][:, ev.COCO2MP])
    mp = np.linalg.norm(p[:, ev.BODY] - g_cam[:, ev.BODY], axis=2).mean(1) * 1000
    aligned, _ = ev.procrustes(p[:, ev.BODY], g_cam[:, ev.BODY])
    pa = np.linalg.norm(aligned - g_cam[:, ev.BODY], axis=2).mean(1) * 1000
    acc_p, acc_g = np.zeros_like(p), np.zeros_like(g_cam)
    acc_p[1:-1] = (p[2:] - 2 * p[1:-1] + p[:-2]) * fps ** 2
    acc_g[1:-1] = (g_cam[2:] - 2 * g_cam[1:-1] + g_cam[:-2]) * fps ** 2

    sig = ev.gt_signals(d)
    gt_c = hy.gt_foot_contact(d["gt"])[gi[keep]]
    g = d["gt"][gi[keep]] / 100.0
    gt_path = g[:, [ev.L_HIP, ev.R_HIP]].mean(1)[:, [0, 2]]
    out = dict(n_eval=int(det.sum()), mpjpe=float(mp[det].mean()), pa_mpjpe=float(pa[det].mean()),
               mpjpe_fast=(float(mp[fast].mean()) if (fast := det & (sig["ankle_speed"][gi[keep]] >= thr_fast)).sum() >= ev.MIN_SEG_FRAMES else None),
               accel=float(np.linalg.norm(acc_p[ok3][:, ev.BODY] - acc_g[ok3][:, ev.BODY], axis=2).mean()),
               static_ratio=float(s["static"].mean()), air_frames=int(s["air"].sum()),
               contact=fc.counts(s["contact"][pos][keep], gt_c, det))
    out["w2c_spread_deg"] = float(angle_deg(R, np.repeat(fc.mean_rotation(R)[None], len(R), 0)).max())   # GEM-X 세계→카메라 회전이 평균에서 벗어난 최대 각도
    if crop is not None:
        Rv = virtual_rot(crop, src_k)
        out["cam_true_spread_deg"] = float(angle_deg(Rv, np.repeat(fc.mean_rotation(Rv)[None], len(Rv), 0)).max())
    for tag, Wx in (("_raw", s["raw"]), ("", s["world"])):
        Wk = Wx[pos][keep]
        out["foot_slide" + tag] = hy.foot_slide(Wk[:, hy.ANKLES], gt_c, consecutive, fps)
        out["traj_rmse" + tag] = s36.rigid2d_rmse(Wk[:, hy.HIPS].mean(1)[:, [0, 2]][det], gt_path[det]) * 100
        if tag == "":
            out["height_rmse"] = ev.height_metrics(Wk[:, hy.HIPS, 1].mean(1), sig["pelvis_h"][gi[keep]], det, [])["height_rmse"]
            out["path_trace"] = dict(gt=gt_path[det][::3].tolist(), est=Wk[:, hy.HIPS].mean(1)[:, [0, 2]][det][::3].tolist())
    if "camera_R_w2c" in z:                                              # background: 추정 회전 vs 실제 (세트 A는 단위 행렬)
        Re = z["camera_R_w2c"].astype(np.float64)
        if crop is not None:
            Rv = virtual_rot(crop, z["src_frames"])
            Rt = Rv @ np.transpose(Rv[:1], (0, 2, 1))
        else:
            Rt = np.repeat(np.eye(3)[None], len(Re), 0)
        e = angle_deg(Re, Rt)
        true = angle_deg(Rt, np.repeat(np.eye(3)[None], len(Rt), 0))
        out.update(cam_err_mean_deg=float(e.mean()), cam_err_max_deg=float(e.max()), cam_true_max_deg=float(true.max()),
                   cam_est_max_deg=float(angle_deg(Re, np.repeat(np.eye(3)[None], len(Re), 0)).max()),
                   camera_skipped_frames=int(z.get("camera_skipped_frames", -1)), camera_max_gap=int(z.get("camera_max_gap", -1)))
    if crop is not None:
        out["crop_inside"] = float(crop["inside"].mean())
    return out


def summarize(per):
    """per: 세트 → 모드 → 시퀀스 → 결과"""
    out = {}
    for set_name, by_mode in per.items():
        col = lambda m, k: {s: by_mode[m][s].get(k) for s in by_mode[m]}     # noqa: E731
        mean = lambda dct: (float(np.mean([v for v in dct.values() if v is not None])) if any(v is not None for v in dct.values()) else None)  # noqa: E731
        o = dict(n={m: len(by_mode[m]) for m in by_mode}, means={m: {k: mean(col(m, k)) for k in KEYS + ["mpjpe_fast"]} for m in by_mode})
        o["contact"] = {}
        for m in by_mode:
            tot = {k: sum(by_mode[m][s]["contact"][k] for s in by_mode[m]) for k in ("tp", "n_pred", "n_gt", "n")}
            o["contact"][m] = fc.prf(tot)
        o["bg_minus_static"] = {k: ev.paired(col("static", k), col("bg", k)) for k in KEYS[:8] + ["mpjpe_fast"]}
        d = o["bg_minus_static"]
        if set_name == "A":
            o["verdict"] = dict(mpjpe_upper=d["mpjpe"]["ci"][1], height_upper=d["height_rmse"]["ci"][1],
                                passed=bool(d["mpjpe"]["ci"][1] <= 1.0 and d["height_rmse"]["ci"][1] <= 0.2))
        else:
            o["verdict"] = dict(traj_upper=d["traj_rmse"]["ci"][1], slide_upper=d["foot_slide"]["ci"][1], mpjpe_upper=d["mpjpe"]["ci"][1],
                                passed=bool(d["traj_rmse"]["ci"][1] < 0 and d["foot_slide"]["ci"][1] < 0 and d["mpjpe"]["ci"][1] <= 1.0))
        out[set_name] = o
    return out


def figure(res, path):
    summ, per = res["summary"], res["per_seq"]
    sets = [s for s in SETS if s in summ and all(summ[s]["means"].get(m, {}).get("mpjpe") is not None for m in MODES)]
    if not sets:
        return
    keys = [("traj_rmse", "pelvis path error [cm]"), ("foot_slide", "foot slide [cm/s]"), ("mpjpe", "MPJPE [mm]"), ("height_rmse", "pelvis height RMSE [cm]")]
    fig, axes = plt.subplots(1, len(keys) + 1, figsize=(4.2 * (len(keys) + 1), 3.8))
    x = np.arange(len(sets))
    for ax, (k, label) in zip(axes, keys):
        for j, (m, c) in enumerate((("static", "#888888"), ("bg", "#1f77b4"))):
            ax.bar(x + (j - 0.5) * 0.38, [summ[s]["means"][m][k] for s in sets], 0.38, color=c, label={"static": "static", "bg": "background"}[m])
        for i, s in enumerate(sets):
            dd = summ[s]["bg_minus_static"][k]
            ax.text(i, ax.get_ylim()[1] * 0.02 + max(summ[s]["means"]["static"][k], summ[s]["means"]["bg"][k]),
                    f"{dd['mean']:+.1f}\n[{dd['ci'][0]:+.1f}, {dd['ci'][1]:+.1f}]", ha="center", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(sets)
        ax.set_title(label, fontsize=10)
        ax.margins(y=0.25)
    axes[0].legend(fontsize=8)
    ax = axes[-1]                                                       # 예시 골반 경로 (B_pan에서 경로 차이가 가장 큰 시퀀스)
    if "B_pan" in per and per["B_pan"]["static"]:
        common = [s for s in per["B_pan"]["static"] if s in per["B_pan"]["bg"]]
        if common:
            sq = max(common, key=lambda s: per["B_pan"]["static"][s]["traj_rmse"] - per["B_pan"]["bg"][s]["traj_rmse"])
            for m, c in (("static", "#888888"), ("bg", "#1f77b4")):
                tr = per["B_pan"][m][sq]["path_trace"]
                P, Q = np.asarray(tr["est"]), np.asarray(tr["gt"])
                A_, B_ = P - P.mean(0), Q - Q.mean(0)
                U, _, Vt = np.linalg.svd(A_.T @ B_)
                D = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
                fit = A_ @ (U @ D @ Vt) + Q.mean(0)
                ax.plot(fit[:, 0], fit[:, 1], color=c, lw=1, label={"static": "static", "bg": "background"}[m])
            gt = np.asarray(per["B_pan"]["static"][sq]["path_trace"]["gt"])
            ax.plot(gt[:, 0], gt[:, 1], "k--", lw=1, label="ground truth")
            ax.set_aspect("equal")
            ax.set_title(f"B_pan pelvis path (top view)\n{sq[:22]}", fontsize=9)
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def set_c(cdir):
    """세트 C (참고): run.py를 두 모드로 돌린 발차기 영상의 report.json과 관절을 나란히 놓는다. 정답이 없어서 판단하지 않는다"""
    flow = {r["video"]: r["flow_pct_width_per_s"] for r in json.load(open(RESULTS_DIR / "capture" / "mocap_camera_flow.json", encoding="utf-8"))["videos"]}
    rows = {}
    for d in sorted(Path(cdir).iterdir()):
        name, row = d.name, dict(flow_pct_width_per_s=flow.get(d.name))
        J = {}
        for mode in ("static", "background"):
            rp = d / f"{name}_{mode}_report.json"
            if not rp.exists():
                row[mode] = None
                continue
            r = json.load(open(rp, encoding="utf-8"))
            row[mode] = {k: r.get(k) for k in ("frames", "camera_mode", "camera_rotation_max_deg", "contact_ratio_left", "contact_ratio_right",
                                               "air_frames", "height_shift_cm", "horizontal_shift_max_cm", "static_camera_ratio", "warnings")}
            row[mode]["warnings"] = len(r.get("warnings", []))
            with np.load(d / f"{name}_{mode}_joints.npz", allow_pickle=True) as z:
                J[mode] = z["joints_soma"].astype(np.float64)
            p = J[mode][:, 0, [0, 2]]
            row[mode]["pelvis_path_len_m"] = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
            row[mode]["pelvis_extent_m"] = float(np.linalg.norm(p.max(0) - p.min(0)))
        if len(J) == 2 and len(J["static"]) == len(J["background"]):
            rel = {m: J[m] - J[m][:, :1] for m in J}
            row["pose_diff_mm"] = float(np.linalg.norm(rel["static"] - rel["background"], axis=-1).mean() * 1000)   # 골반 기준 관절 위치 차이
            row["pelvis_diff_max_m"] = float(np.linalg.norm(J["static"][:, 0] - J["background"][:, 0], axis=-1).max())
        rows[name] = row
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, help="GEM-X 결과(out/)와 s80 창 위치(virtual/)가 있는 작업 폴더")
    ap.add_argument("--sets", nargs="+", default=SETS, choices=SETS)
    ap.add_argument("--set-c", default=None, help="세트 C: run.py 출력 폴더들이 든 폴더 (<폴더>/<영상>/<영상>_static_report.json ...)")
    a = ap.parse_args()
    thr = json.load(open(RESULTS_DIR / "capture" / "aist_fps30.json", encoding="utf-8"))["thresholds"]["fast_ankle_speed_mps"]
    seqs, excluded = [], {}
    for s in (GT_DIR / "subset.txt").read_text().split():               # 빼는 규칙은 s32, s36, s71과 같다
        if not (KP_DIR / f"{s}.npz").exists():
            excluded[s] = "MediaPipe 키포인트 없음"
        elif len(ev.load_sequence(s, KP_DIR, GT_DIR)["frames"]) < 30:
            excluded[s] = "MediaPipe 검출 30프레임 미만"
        else:
            seqs.append(s)
    per, missing, failed = {}, {}, {}
    for set_name in a.sets:
        per[set_name] = {}
        for mode in MODES:
            per[set_name][mode] = {}
            src = run_dir(a.work, set_name, mode)
            if (src / "log.csv").exists():                              # gemx_batch가 실패로 적은 영상 (background 카메라 추정 실패)
                for row in csv.reader(open(src / "log.csv", encoding="utf-8")):
                    if len(row) >= 3 and row[1] == "fail":
                        failed.setdefault(f"{set_name}_{mode}", {})[row[0]] = row[2]
            for s in seqs:
                name = s.replace("_cAll_", "_c01_")
                npz = src / f"{name}.npz"
                if not npz.exists():
                    missing.setdefault(f"{set_name}_{mode}", []).append(s)
                    continue
                crop = None
                if set_name != "A":
                    crop = dict(np.load(Path(a.work) / "virtual" / set_name[2:] / f"{name}_crop.npz"))
                r = evaluate(s, npz, crop, thr)
                per[set_name][mode][s] = r
                print(f"[{set_name} {mode}] {s}: MPJPE {r['mpjpe']:.1f} 경로 {r['traj_rmse_raw']:.1f}→{r['traj_rmse']:.1f}cm "
                      f"미끄러짐 {r['foot_slide_raw'] or float('nan'):.1f}→{r['foot_slide'] or float('nan'):.1f} 높이 {r['height_rmse']:.2f} "
                      f"고정판정 {r['static_ratio']:.2f}" + (f" 카메라 오차 {r['cam_err_mean_deg']:.1f}° (실제 최대 {r['cam_true_max_deg']:.1f}°)"
                                                             if "cam_err_mean_deg" in r else ""), flush=True)
    summ = summarize(per)
    res = dict(sets=a.sets, n_seqs=len(seqs), excluded=excluded, missing=missing, failed=failed, summary=summ, per_seq=per)
    if a.set_c:
        res["set_C"] = set_c(a.set_c)
    figure(res, RESULTS_DIR / "figures" / "mocap_camera.png")
    for by_mode in per.values():                                       # 골반 경로 좌표는 그림에만 쓰고 json에는 넣지 않는다 (크기)
        for by_seq in by_mode.values():
            for r in by_seq.values():
                r.pop("path_trace", None)
    json.dump(res, open(RESULTS_DIR / "capture" / "mocap_camera.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for set_name, o in summ.items():
        print(set_name, json.dumps(o["verdict"], ensure_ascii=False))
        for k, v in o["bg_minus_static"].items():
            print(f"  {k}: static {o['means']['static'][k]} bg {o['means']['bg'][k]} 차이 {v['mean']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}] n{v['n']}")
        print("  contact", json.dumps(o["contact"]))


if __name__ == "__main__":
    main()
